//! Root re-export check for agent-graph. Fails to compile if a root item or a
//! public module is removed or renamed.

use agentkit_graph::{
    Checkpoint, Edge, EdgePicker, FileCheckpoint, FnNode, Graph, GraphError, GraphEvent,
    GraphEventBus, MemoryCheckpoint, Node, NodeRef,
};

fn takes<T: ?Sized>() {}

#[test]
fn root_types_exist() {
    takes::<MemoryCheckpoint<u32>>();
    takes::<FileCheckpoint<u32>>();
    takes::<dyn Checkpoint<u32>>();
    takes::<Graph<u32>>();
    takes::<Edge>();
    takes::<GraphError>();
    takes::<GraphEvent>();
    takes::<GraphEventBus>();
    takes::<EdgePicker<u32>>();
    takes::<FnNode<u32>>();
    takes::<dyn Node<u32>>();
    takes::<NodeRef<u32>>();
}

#[test]
fn public_modules_exist() {
    takes::<agentkit_graph::checkpoint::MemoryCheckpoint<u32>>();
    takes::<agentkit_graph::events::GraphEvent>();
    takes::<agentkit_graph::graph::Graph<u32>>();
    takes::<agentkit_graph::node::FnNode<u32>>();
}

fn error_label(e: &GraphError) -> &'static str {
    match e {
        GraphError::DuplicateNode(_) => "duplicate_node",
        GraphError::UnknownNode(_) => "unknown_node",
        GraphError::MultipleOutgoing(_) => "multiple_outgoing",
        GraphError::ConditionalPickerUnknown { .. } => "conditional_picker_unknown",
        GraphError::MaxStepsExceeded(_) => "max_steps_exceeded",
        GraphError::NoEntry => "no_entry",
    }
}

#[test]
fn graph_error_variants_are_exhaustive() {
    assert_eq!(error_label(&GraphError::NoEntry), "no_entry");
    assert_eq!(
        error_label(&GraphError::DuplicateNode("a".into())),
        "duplicate_node"
    );
}

fn event_label(e: &GraphEvent) -> &'static str {
    match e {
        GraphEvent::WalkStarted { .. } => "walk_started",
        GraphEvent::NodeStarted { .. } => "node_started",
        GraphEvent::NodeCompleted { .. } => "node_completed",
        GraphEvent::NodeFailed { .. } => "node_failed",
        GraphEvent::WalkCompleted { .. } => "walk_completed",
        GraphEvent::WalkFailed { .. } => "walk_failed",
    }
}

#[test]
fn graph_event_variants_are_exhaustive() {
    assert_eq!(
        event_label(&GraphEvent::WalkStarted { entry: "a".into() }),
        "walk_started"
    );
}

#[test]
fn edge_fields_are_public() {
    let e = Edge {
        from: "a".into(),
        to: "b".into(),
    };
    assert_eq!(e.from, "a");
    assert_eq!(e.to, "b");
}

#[test]
fn graph_public_methods_exist() {
    let mut g: Graph<u32> = Graph::new();
    g.add_fn("a", |s: u32| async move { Ok(s + 1) }).unwrap();
    assert_eq!(g.node_names().collect::<Vec<_>>(), vec!["a"]);
    assert!(g.edges().is_empty());
}
