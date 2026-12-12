//! `Graph<State>` — directed graph of named [`Node`]s with a typed shared
//! state. Each node has at most one outgoing edge: unconditional or
//! conditional. A conditional edge picks the next node from the state, so a
//! graph can branch and have cycles. `max_steps` bounds each walk.

// HANDWRITE-BEGIN reason: same gap as the parent lib — no async graph-engine
// generator yet (see lib.rs).

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use agent::{AgentError, AgentResult};
use thiserror::Error;
use tracing::{info_span, Instrument};

use crate::events::{GraphEvent, GraphEventBus};
use crate::node::{FnNode, Node, NodeRef};

/// Closure that decides which node to visit next given the running state.
/// Return `Some(name)` to jump to that node, `None` to terminate the walk.
/// Used by [`Graph::add_conditional_edge`].
pub type EdgePicker<State> = Arc<dyn Fn(&State) -> Option<String> + Send + Sync + 'static>;

/// Unconditional directed edge in a `Graph`, added with
/// [`Graph::add_edge`]. A node can be the target of many edges, but it has
/// at most one outgoing edge, unconditional or conditional.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Edge {
    /// Name of the source node.
    pub from: String,
    /// Name of the target node.
    pub to: String,
}

/// Graph wiring + execution errors. Surfaced via `AgentError::ConfigError`
/// when leaving the graph crate.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GraphError {
    /// A node with this name exists already.
    #[error("graph: duplicate node `{0}`")]
    DuplicateNode(String),
    /// An edge or the entry names a node that the graph does not have.
    #[error("graph: edge references unknown node `{0}`")]
    UnknownNode(String),
    /// The node has an outgoing edge already.
    #[error("graph: node `{0}` already has an outgoing edge — each node may have at most one (regular or conditional)")]
    MultipleOutgoing(String),
    /// A conditional picker returned the name of a node that does not exist.
    #[error("graph: conditional edge from `{from}` picked unknown target `{target}`")]
    ConditionalPickerUnknown {
        /// Name of the node that has the picker.
        from: String,
        /// Name that the picker returned.
        target: String,
    },
    /// The walk invoked more nodes than the limit set with `max_steps`.
    #[error("graph: walk exceeded max_steps={0} — likely an unintended infinite cycle")]
    MaxStepsExceeded(u32),
    /// `run` was called before `set_entry`.
    #[error("graph: no entry node set — call `set_entry` before `run`")]
    NoEntry,
}

impl From<GraphError> for AgentError {
    fn from(e: GraphError) -> Self {
        AgentError::ConfigError(e.to_string())
    }
}

/// Out-edge attached to a node. Either an unconditional jump to a named
/// target, or a closure that picks the next target from the running state
/// (`None` = terminate).
enum OutEdge<State> {
    Unconditional(String),
    Conditional(EdgePicker<State>),
}

impl<State> Clone for OutEdge<State> {
    fn clone(&self) -> Self {
        match self {
            Self::Unconditional(target) => Self::Unconditional(target.clone()),
            Self::Conditional(picker) => Self::Conditional(Arc::clone(picker)),
        }
    }
}

/// Typed state graph. Build it from nodes and edges, then call
/// `run(initial)` to walk it from the entry node.
///
/// Each node has at most one outgoing edge. [`add_edge`](Self::add_edge)
/// adds an unconditional edge, and
/// [`add_conditional_edge`](Self::add_conditional_edge) adds a picker that
/// chooses the next node from the state. Both return
/// [`GraphError::MultipleOutgoing`] when the node has an outgoing edge
/// already; `run` does not check this again.
///
/// The walk ends at a node with no outgoing edge, or when a picker returns
/// `None`. A graph can have more than one such node. Conditional edges can
/// make cycles. [`max_steps`](Self::max_steps) limits the number of node
/// calls in one walk; past the limit, `run` returns an error that wraps
/// [`GraphError::MaxStepsExceeded`].
///
/// # Examples
///
/// ```
/// use agentkit_graph::Graph;
///
/// let mut graph: Graph<i32> = Graph::new();
/// graph.add_fn("double", |n| async move { Ok(n * 2) }).unwrap();
/// graph.add_fn("inc", |n| async move { Ok(n + 1) }).unwrap();
/// graph.add_edge("double", "inc").unwrap();
/// graph.set_entry("double").unwrap();
///
/// assert_eq!(graph.run_blocking(5).unwrap(), 11);
/// ```
///
/// A conditional edge that makes a cycle. `inc` runs again until the state
/// is 3, then the walk goes to `done`, which has no outgoing edge:
///
/// ```
/// use agentkit_graph::Graph;
///
/// let mut graph: Graph<i32> = Graph::new();
/// graph.add_fn("inc", |n| async move { Ok(n + 1) }).unwrap();
/// graph.add_fn("done", |n| async move { Ok(n * 10) }).unwrap();
/// graph
///     .add_conditional_edge("inc", |n: &i32| {
///         Some(if *n < 3 { "inc" } else { "done" }.to_string())
///     })
///     .unwrap();
/// graph.set_entry("inc").unwrap();
///
/// assert_eq!(graph.run_blocking(0).unwrap(), 30);
/// // `edges` lists only unconditional edges.
/// assert!(graph.edges().is_empty());
///
/// // The walk needs 4 node calls. With a limit of 2, `run` fails.
/// graph.max_steps(2);
/// let err = graph.run_blocking(0).unwrap_err();
/// assert!(err.to_string().contains("max_steps=2"));
/// ```
pub struct Graph<State>
where
    State: Send + 'static,
{
    nodes: HashMap<String, NodeRef<State>>,
    edges: Vec<Edge>,
    out: HashMap<String, OutEdge<State>>,
    entry: Option<String>,
    max_steps: u32,
    events: Option<Arc<GraphEventBus>>,
}

impl<State> Clone for Graph<State>
where
    State: Send + 'static,
{
    fn clone(&self) -> Self {
        Self {
            nodes: self.nodes.clone(),
            edges: self.edges.clone(),
            out: self.out.clone(),
            entry: self.entry.clone(),
            max_steps: self.max_steps,
            events: self.events.clone(),
        }
    }
}

impl<State> Default for Graph<State>
where
    State: Send + 'static,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<State> Graph<State>
where
    State: Send + 'static,
{
    /// Create an empty graph. The default step limit is 1024.
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            edges: Vec::new(),
            out: HashMap::new(),
            entry: None,
            max_steps: 1024,
            events: None,
        }
    }

    /// Attach a typed event bus. Every state change during a
    /// `Graph::run` walk is published to the bus; subscribers receive
    /// [`GraphEvent`]s through their own queues. No-op when no bus is
    /// attached.
    pub fn events(&mut self, bus: Arc<GraphEventBus>) -> &mut Self {
        self.events = Some(bus);
        self
    }

    fn emit(&self, event: GraphEvent) {
        if let Some(bus) = &self.events {
            let _ = bus.emit(event);
        }
    }

    /// Cap on the number of node invocations during a single `run` walk.
    /// Default 1024 — protects against unintended infinite cycles in
    /// conditional-edge graphs. Set higher for legitimate long
    /// walks.
    pub fn max_steps(&mut self, max_steps: u32) -> &mut Self {
        self.max_steps = max_steps;
        self
    }

    /// Register a node. Duplicate names are rejected.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::DuplicateNode`] if a node has this name already.
    pub fn add_node<N>(&mut self, node: N) -> Result<(), GraphError>
    where
        N: Node<State> + 'static,
    {
        let name = node.name().to_string();
        if self.nodes.contains_key(&name) {
            return Err(GraphError::DuplicateNode(name));
        }
        self.nodes.insert(name, std::sync::Arc::new(node));
        Ok(())
    }

    /// Convenience: register a closure as a [`FnNode`].
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::DuplicateNode`] if a node has this name already.
    pub fn add_fn<F, Fut>(&mut self, name: impl Into<String>, handler: F) -> Result<(), GraphError>
    where
        F: Fn(State) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = AgentResult<State>> + Send + 'static,
    {
        self.add_node(FnNode::new(name, handler))
    }

    /// Connect two nodes. Both endpoints must already have been added.
    /// A node may have at most one outgoing edge (regular or conditional).
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownNode`] if an endpoint is not in the graph.
    /// Returns [`GraphError::MultipleOutgoing`] if `from` has an outgoing edge.
    pub fn add_edge(
        &mut self,
        from: impl Into<String>,
        to: impl Into<String>,
    ) -> Result<(), GraphError> {
        let from = from.into();
        let to = to.into();
        if !self.nodes.contains_key(&from) {
            return Err(GraphError::UnknownNode(from));
        }
        if !self.nodes.contains_key(&to) {
            return Err(GraphError::UnknownNode(to));
        }
        if self.out.contains_key(&from) {
            return Err(GraphError::MultipleOutgoing(from));
        }
        self.out
            .insert(from.clone(), OutEdge::Unconditional(to.clone()));
        self.edges.push(Edge { from, to });
        Ok(())
    }

    /// Attach a state-dependent picker to `from`. On each visit of
    /// `from`, `picker(&state)` is called — return `Some(name)` to jump to
    /// that node, `None` to terminate the walk. `from` must already exist;
    /// it must not already have an outgoing edge.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownNode`] if `from` is not in the graph.
    /// Returns [`GraphError::MultipleOutgoing`] if `from` has an outgoing edge.
    pub fn add_conditional_edge<F>(
        &mut self,
        from: impl Into<String>,
        picker: F,
    ) -> Result<(), GraphError>
    where
        F: Fn(&State) -> Option<String> + Send + Sync + 'static,
    {
        let from = from.into();
        if !self.nodes.contains_key(&from) {
            return Err(GraphError::UnknownNode(from));
        }
        if self.out.contains_key(&from) {
            return Err(GraphError::MultipleOutgoing(from));
        }
        self.out
            .insert(from, OutEdge::Conditional(Arc::new(picker)));
        Ok(())
    }

    /// Mark which node `run` should start from. Required.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownNode`] if the node is not in the graph.
    pub fn set_entry(&mut self, name: impl Into<String>) -> Result<(), GraphError> {
        let name = name.into();
        if !self.nodes.contains_key(&name) {
            return Err(GraphError::UnknownNode(name));
        }
        self.entry = Some(name);
        Ok(())
    }

    /// Walk the graph from `entry`, invoking each node in sequence with the
    /// state threaded through. Returns the final state when the walk reaches
    /// a node with no outgoing edge OR a conditional edge whose picker
    /// returns `None`. Cycles are permitted but bounded by [`Self::max_steps`].
    ///
    /// # Errors
    ///
    /// Returns an error that wraps [`GraphError::NoEntry`] if no entry is set,
    /// [`GraphError::MaxStepsExceeded`] if the walk passes the step limit, or
    /// [`GraphError::ConditionalPickerUnknown`] if a picker names a missing node.
    /// Returns the error of a node when a node fails.
    pub async fn run(&self, mut state: State) -> AgentResult<State> {
        // The span reads its fields only with a subscriber, so the count is made here. Then
        // the same lines run in each test.
        let nodes = self.nodes.len();
        let walk_span = info_span!(
            "graph.run",
            graph.entry = tracing::field::Empty,
            graph.nodes = nodes,
            graph.max_steps = self.max_steps,
            steps = tracing::field::Empty,
        );
        let entry = self.entry.clone().ok_or(GraphError::NoEntry)?;
        walk_span.record("graph.entry", entry.as_str());
        self.emit(GraphEvent::WalkStarted {
            entry: entry.clone(),
        });

        let mut current = entry;
        let mut steps: u32 = 0;
        let result: AgentResult<State> = async {
            for _ in 0..self.max_steps {
                steps += 1;
                let node = self
                    .nodes
                    .get(&current)
                    .ok_or_else(|| GraphError::UnknownNode(current.clone()))?;
                let node_name = node.name().to_string();
                self.emit(GraphEvent::NodeStarted {
                    node: node_name.clone(),
                    step: steps,
                });
                let node_span = info_span!("graph.node", node.name = %node_name);
                state = match node.call(state).instrument(node_span).await {
                    Ok(s) => {
                        self.emit(GraphEvent::NodeCompleted {
                            node: node_name.clone(),
                            step: steps,
                        });
                        s
                    }
                    Err(e) => {
                        self.emit(GraphEvent::NodeFailed {
                            node: node_name,
                            step: steps,
                            error: e.to_string(),
                        });
                        return Err(e);
                    }
                };

                current = match self.out.get(&current) {
                    None => return Ok(state),
                    Some(OutEdge::Unconditional(to)) => to.clone(),
                    Some(OutEdge::Conditional(picker)) => match picker(&state) {
                        None => return Ok(state),
                        Some(target) => {
                            if !self.nodes.contains_key(&target) {
                                return Err(GraphError::ConditionalPickerUnknown {
                                    from: current,
                                    target,
                                }
                                .into());
                            }
                            target
                        }
                    },
                };
            }
            Err(GraphError::MaxStepsExceeded(self.max_steps).into())
        }
        .instrument(walk_span.clone())
        .await;

        walk_span.record("steps", steps);
        match &result {
            Ok(_) => self.emit(GraphEvent::WalkCompleted { steps }),
            Err(e) => self.emit(GraphEvent::WalkFailed {
                steps,
                error: e.to_string(),
            }),
        }
        result
    }

    /// Synchronous facade over [`Self::run`].
    ///
    /// The graph is cloned and executed on a dedicated OS thread with a
    /// current-thread Tokio runtime. That keeps sync callers ergonomic while
    /// avoiding Tokio's nested-runtime panic when the caller already happens
    /// to be inside an async runtime.
    pub fn run_blocking(&self, state: State) -> AgentResult<State> {
        let graph = self.clone();
        run_graph_blocking(async move { graph.run(state).await })
    }

    /// Read-only view of the registered node names (for introspection /
    /// debugging tools). Order is unspecified.
    pub fn node_names(&self) -> impl Iterator<Item = &str> {
        self.nodes.keys().map(|s| s.as_str())
    }

    /// Read-only view of the unconditional edges, in the order that
    /// [`add_edge`](Self::add_edge) added them. Conditional edges are not in
    /// the list.
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }
}

fn run_graph_blocking<Fut, T>(future: Fut) -> AgentResult<T>
where
    Fut: Future<Output = AgentResult<T>> + Send + 'static,
    T: Send + 'static,
{
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(runtime_build_error)?;
        runtime.block_on(future)
    })
    .join()
    .map_err(|_| AgentError::ConfigError("graph blocking runner panicked".to_string()))?
}

fn runtime_build_error(err: std::io::Error) -> AgentError {
    AgentError::ConfigError(format!("failed to create graph runtime: {err}"))
}

// HANDWRITE-END

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq)]
    struct Counter {
        n: i32,
        trail: Vec<String>,
    }

    fn empty() -> Counter {
        Counter {
            n: 0,
            trail: Vec::new(),
        }
    }

    /// A node that returns its state unchanged.
    async fn keep(s: Counter) -> AgentResult<Counter> {
        Ok(s)
    }

    /// A node that panics.
    async fn panic_node(_s: Counter) -> AgentResult<Counter> {
        panic!("node panicked on purpose")
    }

    /// A picker that always ends the walk.
    fn pick_none(_s: &Counter) -> Option<String> {
        None
    }

    #[test]
    fn add_edge_from_unknown_node_rejected() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("a", keep).unwrap();
        let err = g.add_edge("ghost", "a").unwrap_err();
        assert!(
            matches!(&err, GraphError::UnknownNode(name) if name == "ghost"),
            "{err:?}"
        );
    }

    #[test]
    fn conditional_edge_checks_endpoints_and_blocking_run_ends_on_none() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("a", keep).unwrap();
        g.add_fn("b", keep).unwrap();
        g.add_edge("a", "b").unwrap();

        let unknown = g.add_conditional_edge("ghost", pick_none).unwrap_err();
        assert!(
            matches!(&unknown, GraphError::UnknownNode(name) if name == "ghost"),
            "{unknown:?}"
        );
        let second = g.add_conditional_edge("a", pick_none).unwrap_err();
        assert!(
            matches!(&second, GraphError::MultipleOutgoing(name) if name == "a"),
            "{second:?}"
        );
        g.add_conditional_edge("b", pick_none).unwrap();
        g.set_entry("a").unwrap();

        let out = g.run_blocking(empty()).unwrap();
        assert_eq!(out, empty());
    }

    #[test]
    fn blocking_run_with_a_panicking_node_is_config_error() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("boom", panic_node).unwrap();
        g.set_entry("boom").unwrap();

        let err = g.run_blocking(empty()).unwrap_err();
        assert!(
            matches!(&err, AgentError::ConfigError(msg) if msg == "graph blocking runner panicked"),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn linear_three_node_path_threads_state_in_order() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("inc", |mut s: Counter| async move {
            s.n += 1;
            s.trail.push("inc".into());
            Ok(s)
        })
        .unwrap();
        g.add_fn("double", |mut s: Counter| async move {
            s.n *= 2;
            s.trail.push("double".into());
            Ok(s)
        })
        .unwrap();
        g.add_fn("inc2", |mut s: Counter| async move {
            s.n += 1;
            s.trail.push("inc2".into());
            Ok(s)
        })
        .unwrap();
        g.add_edge("inc", "double").unwrap();
        g.add_edge("double", "inc2").unwrap();
        g.set_entry("inc").unwrap();

        let out = g.run(empty()).await.unwrap();
        assert_eq!(out.n, 3); // (0 + 1) * 2 + 1
        assert_eq!(out.trail, vec!["inc", "double", "inc2"]);
    }

    #[test]
    fn blocking_run_threads_state_in_order() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("inc", |mut s: Counter| async move {
            s.n += 1;
            s.trail.push("inc".into());
            Ok(s)
        })
        .unwrap();
        g.add_fn("double", |mut s: Counter| async move {
            s.n *= 2;
            s.trail.push("double".into());
            Ok(s)
        })
        .unwrap();
        g.add_edge("inc", "double").unwrap();
        g.set_entry("inc").unwrap();

        let out = g.run_blocking(empty()).unwrap();
        assert_eq!(out.n, 2);
        assert_eq!(out.trail, vec!["inc", "double"]);
    }

    #[tokio::test]
    async fn single_node_with_no_edge_runs_once_and_terminates() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("only", |mut s: Counter| async move {
            s.n = 42;
            Ok(s)
        })
        .unwrap();
        g.set_entry("only").unwrap();

        let out = g.run(empty()).await.unwrap();
        assert_eq!(out.n, 42);
    }

    /// `set_entry` refuses a name that is not a node, so the test sets the private field.
    #[tokio::test]
    async fn a_walk_from_a_node_that_does_not_exist_is_an_error() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("a", keep).unwrap();
        g.entry = Some("ghost".into());
        let err = g.run(empty()).await.unwrap_err();
        assert_eq!(
            err.to_string(),
            AgentError::from(GraphError::UnknownNode("ghost".into())).to_string()
        );
        assert!(err.to_string().contains("ghost"), "{err}");
    }

    #[tokio::test]
    async fn missing_entry_returns_typed_error() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("a", keep).unwrap();
        let err = g.run(empty()).await.unwrap_err();
        assert!(format!("{err}").contains("no entry node"));
    }

    #[tokio::test]
    async fn add_edge_rejects_second_outgoing_from_same_node() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("a", keep).unwrap();
        g.add_fn("b", keep).unwrap();
        g.add_fn("c", keep).unwrap();
        g.add_edge("a", "b").unwrap();
        let err = g.add_edge("a", "c").unwrap_err();
        assert!(matches!(err, GraphError::MultipleOutgoing(_)));
    }

    #[tokio::test]
    async fn unbounded_cycle_is_capped_by_max_steps() {
        // Two-node loop using unconditional edges. With max_steps=8, run
        // walks 8 nodes then surfaces MaxStepsExceeded — no infinite loop.
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("a", |mut s: Counter| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap();
        g.add_fn("b", |mut s: Counter| async move {
            s.n += 1;
            Ok(s)
        })
        .unwrap();
        g.add_edge("a", "b").unwrap();
        g.add_edge("b", "a").unwrap();
        g.set_entry("a").unwrap();
        g.max_steps(8);

        let err = g.run(empty()).await.unwrap_err();
        assert!(format!("{err}").contains("max_steps"));
    }

    #[tokio::test]
    async fn conditional_edge_branches_on_state() {
        // graph: start --cond--> { hot if n >= 5 else cold }
        // Each leaf tags `n` and returns; no further edges → terminate.
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("start", |mut s: Counter| async move {
            s.trail.push("start".into());
            Ok(s)
        })
        .unwrap();
        g.add_fn("hot", |mut s: Counter| async move {
            s.trail.push("hot".into());
            Ok(s)
        })
        .unwrap();
        g.add_fn("cold", |mut s: Counter| async move {
            s.trail.push("cold".into());
            Ok(s)
        })
        .unwrap();
        g.add_conditional_edge("start", |s: &Counter| {
            Some(if s.n >= 5 {
                "hot".to_string()
            } else {
                "cold".to_string()
            })
        })
        .unwrap();
        g.set_entry("start").unwrap();

        let cold = g
            .run(Counter {
                n: 0,
                trail: vec![],
            })
            .await
            .unwrap();
        assert_eq!(cold.trail, vec!["start", "cold"]);

        let hot = g
            .run(Counter {
                n: 10,
                trail: vec![],
            })
            .await
            .unwrap();
        assert_eq!(hot.trail, vec!["start", "hot"]);
    }

    #[tokio::test]
    async fn conditional_loop_until_picker_returns_none() {
        // Increment n in a tight loop, with the picker re-entering "inc"
        // until n >= 3, then returning None to terminate.
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("inc", |mut s: Counter| async move {
            s.n += 1;
            s.trail.push("inc".into());
            Ok(s)
        })
        .unwrap();
        g.add_conditional_edge("inc", |s: &Counter| {
            if s.n < 3 {
                Some("inc".to_string())
            } else {
                None
            }
        })
        .unwrap();
        g.set_entry("inc").unwrap();

        let out = g.run(empty()).await.unwrap();
        assert_eq!(out.n, 3);
        assert_eq!(out.trail.len(), 3);
    }

    #[tokio::test]
    async fn conditional_picker_unknown_target_surfaces_typed_error() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("start", keep).unwrap();
        g.add_conditional_edge("start", |_| Some("nowhere".to_string()))
            .unwrap();
        g.set_entry("start").unwrap();

        let err = g.run(empty()).await.unwrap_err();
        assert!(
            format!("{err}").contains("ConditionalPickerUnknown")
                || format!("{err}").contains("picked unknown")
        );
    }

    #[tokio::test]
    async fn node_returning_err_aborts_walk() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("a", keep).unwrap();
        g.add_fn("b", |_s| async move {
            Err(agent::AgentError::ToolError("boom".into()))
        })
        .unwrap();
        g.add_fn("c", keep).unwrap();
        g.add_edge("a", "b").unwrap();
        g.add_edge("b", "c").unwrap();
        g.set_entry("a").unwrap();

        let err = g.run(empty()).await.unwrap_err();
        assert!(matches!(err, agent::AgentError::ToolError(_)));
    }

    #[test]
    fn duplicate_node_rejected() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("a", keep).unwrap();
        let err = g.add_fn("a", keep).unwrap_err();
        assert!(matches!(err, GraphError::DuplicateNode(_)));
    }

    #[test]
    fn edge_to_unknown_node_rejected() {
        let mut g: Graph<Counter> = Graph::new();
        g.add_fn("a", keep).unwrap();
        let err = g.add_edge("a", "ghost").unwrap_err();
        assert!(matches!(err, GraphError::UnknownNode(_)));
    }

    #[test]
    fn runtime_build_error_formats_config_error() {
        let err = runtime_build_error(std::io::Error::other("no threads"));
        assert_eq!(
            err.to_string(),
            "Configuration error: failed to create graph runtime: no threads"
        );
    }
}
