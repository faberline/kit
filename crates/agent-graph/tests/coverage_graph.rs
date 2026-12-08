//! Coverage tests for `agentkit_graph`: every line of `graph.rs`,
//! `checkpoint.rs`, `node.rs` and `events.rs` that the public API reaches.
//! Each test asserts an exact value. No test calls a real provider.

use agentkit_graph::{Checkpoint, Edge, Graph, MemoryCheckpoint};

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

/// `inc` adds 1 and loops back to itself while `n < 2`, then goes to `stop`.
fn loop_graph() -> Graph<Counter> {
    let mut g: Graph<Counter> = Graph::new();
    g.add_fn("inc", |mut s: Counter| async move {
        s.n += 1;
        s.trail.push("inc".into());
        Ok(s)
    })
    .unwrap();
    g.add_fn("stop", |mut s: Counter| async move {
        s.trail.push("stop".into());
        Ok(s)
    })
    .unwrap();
    g.add_conditional_edge("inc", |s: &Counter| {
        if s.n < 2 {
            Some("inc".to_string())
        } else {
            Some("stop".to_string())
        }
    })
    .unwrap();
    g.set_entry("inc").unwrap();
    g
}

#[tokio::test]
async fn graph_default_is_empty_and_runs_after_wiring() {
    let mut g: Graph<Counter> = Graph::default();
    assert_eq!(g.node_names().count(), 0);
    assert!(g.edges().is_empty());

    g.add_fn("a", |mut s: Counter| async move {
        s.n += 1;
        Ok(s)
    })
    .unwrap();
    g.set_entry("a").unwrap();

    let out = g.run(empty()).await.unwrap();
    assert_eq!(out.n, 1);
}

#[test]
fn graph_node_names_and_edges_list_wiring() {
    let mut g: Graph<Counter> = Graph::new();
    g.add_fn("a", |s: Counter| async move { Ok(s) }).unwrap();
    g.add_fn("b", |s: Counter| async move { Ok(s) }).unwrap();
    g.add_edge("a", "b").unwrap();

    let mut names: Vec<&str> = g.node_names().collect();
    names.sort();
    assert_eq!(names, vec!["a", "b"]);

    assert_eq!(
        g.edges(),
        &[Edge {
            from: "a".to_string(),
            to: "b".to_string(),
        }]
    );
}

#[test]
fn graph_add_edge_unknown_source_errors() {
    let mut g: Graph<Counter> = Graph::new();
    g.add_fn("b", |s: Counter| async move { Ok(s) }).unwrap();

    let err = g.add_edge("ghost", "b").unwrap_err();
    assert_eq!(
        err.to_string(),
        "graph: edge references unknown node `ghost`"
    );
}

#[test]
fn graph_add_conditional_edge_unknown_source_errors() {
    let mut g: Graph<Counter> = Graph::new();

    let err = g
        .add_conditional_edge("ghost", |_: &Counter| None)
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "graph: edge references unknown node `ghost`"
    );
}

#[test]
fn graph_add_conditional_edge_second_outgoing_errors() {
    let mut g: Graph<Counter> = Graph::new();
    g.add_fn("a", |s: Counter| async move { Ok(s) }).unwrap();
    g.add_fn("b", |s: Counter| async move { Ok(s) }).unwrap();
    g.add_edge("a", "b").unwrap();

    let err = g.add_conditional_edge("a", |_: &Counter| None).unwrap_err();
    assert_eq!(
        err.to_string(),
        "graph: node `a` already has an outgoing edge — each node may have at most one (regular or conditional)"
    );

    g.add_fn("c", |s: Counter| async move { Ok(s) }).unwrap();
    g.add_conditional_edge("c", |_: &Counter| None).unwrap();
    let err = g.add_conditional_edge("c", |_: &Counter| None).unwrap_err();
    assert_eq!(
        err.to_string(),
        "graph: node `c` already has an outgoing edge — each node may have at most one (regular or conditional)"
    );
}

#[test]
fn graph_set_entry_unknown_node_errors() {
    let mut g: Graph<Counter> = Graph::new();

    let err = g.set_entry("ghost").unwrap_err();
    assert_eq!(
        err.to_string(),
        "graph: edge references unknown node `ghost`"
    );
}

#[tokio::test]
async fn graph_clone_keeps_conditional_edge() {
    let g = loop_graph();
    let copy = g.clone();

    let out = copy.run(empty()).await.unwrap();
    assert_eq!(out.n, 2);
    assert_eq!(out.trail, vec!["inc", "inc", "stop"]);
}

#[test]
fn graph_run_blocking_with_conditional_edge() {
    let g = loop_graph();

    let out = g.run_blocking(empty()).unwrap();
    assert_eq!(out.n, 2);
    assert_eq!(out.trail, vec!["inc", "inc", "stop"]);
}

#[tokio::test(flavor = "current_thread")]
async fn graph_run_with_tracing_subscriber_runs_node() {
    // An INFO subscriber makes the `graph.run` span record `graph.nodes`.
    let subscriber = tracing_subscriber::fmt()
        .with_writer(std::io::sink)
        .with_max_level(tracing::Level::INFO)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    let mut g: Graph<Counter> = Graph::new();
    g.add_fn("only", |mut s: Counter| async move {
        s.n = 7;
        Ok(s)
    })
    .unwrap();
    g.set_entry("only").unwrap();

    let out = g.run(empty()).await.unwrap();
    assert_eq!(out.n, 7);
}

#[tokio::test]
async fn graph_run_with_a_failing_node_returns_the_node_error() {
    let mut g: Graph<Counter> = Graph::new();
    g.add_fn("fail", |_s: Counter| async move {
        Err(agent::AgentError::ToolError("boom".into()))
    })
    .unwrap();
    g.set_entry("fail").unwrap();

    let err = g.run(empty()).await.unwrap_err();
    assert!(
        matches!(&err, agent::AgentError::ToolError(msg) if msg == "boom"),
        "{err:?}"
    );
}

#[tokio::test]
async fn memory_checkpoint_default_and_clone_share_storage() {
    let a: MemoryCheckpoint<Counter> = MemoryCheckpoint::default();
    let b = a.clone();

    a.save(
        "k",
        &Counter {
            n: 5,
            trail: vec![],
        },
    )
    .await
    .unwrap();

    assert_eq!(
        b.load("k").await.unwrap(),
        Some(Counter {
            n: 5,
            trail: vec![],
        })
    );
    assert_eq!(b.load("missing").await.unwrap(), None);
}
