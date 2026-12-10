//! Graph runtime publishes a typed event stream when an event bus is
//! attached (#2058 — graph half).

use std::sync::Arc;

use agent::AgentError;
use agentkit_graph::{Graph, GraphEvent, GraphEventBus};

#[tokio::test(flavor = "current_thread")]
async fn linear_walk_emits_typed_event_stream() {
    let bus: Arc<GraphEventBus> = Arc::new(GraphEventBus::new());
    let mut sub = bus.subscribe();

    let mut g: Graph<u32> = Graph::new();
    g.add_fn("inc", |s: u32| async move { Ok(s + 1) }).unwrap();
    g.add_fn("double", |s: u32| async move { Ok(s * 2) })
        .unwrap();
    g.add_edge("inc", "double").unwrap();
    g.set_entry("inc").unwrap();
    g.events(bus.clone());

    let out = g.run(3).await.unwrap();
    assert_eq!(out, 8);

    let events = sub.try_drain();
    let started = |node: &str, step| GraphEvent::NodeStarted {
        node: node.into(),
        step,
    };
    let completed = |node: &str, step| GraphEvent::NodeCompleted {
        node: node.into(),
        step,
    };
    assert_eq!(
        events,
        vec![
            GraphEvent::WalkStarted {
                entry: "inc".into()
            },
            started("inc", 1),
            completed("inc", 1),
            started("double", 2),
            completed("double", 2),
            GraphEvent::WalkCompleted { steps: 2 },
        ]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn node_error_emits_node_failed_and_walk_failed() {
    let bus: Arc<GraphEventBus> = Arc::new(GraphEventBus::new());
    let mut sub = bus.subscribe();

    let mut g: Graph<u32> = Graph::new();
    g.add_fn("ok", |s: u32| async move { Ok(s + 1) }).unwrap();
    g.add_fn("boom", |_: u32| async move {
        Err(AgentError::LLMError("boom".into()))
    })
    .unwrap();
    g.add_edge("ok", "boom").unwrap();
    g.set_entry("ok").unwrap();
    g.events(bus.clone());

    let err = g.run(0).await.unwrap_err();
    assert!(matches!(err, AgentError::LLMError(_)));

    let events = sub.try_drain();
    let failed = GraphEvent::NodeFailed {
        node: "boom".into(),
        step: 2,
        error: err.to_string(),
    };
    assert!(err.to_string().contains("boom"));
    assert_eq!(events[4], failed);
    // The failing node counts as a step.
    assert_eq!(
        events.last(),
        Some(&GraphEvent::WalkFailed {
            steps: 2,
            error: err.to_string()
        })
    );
}

#[tokio::test(flavor = "current_thread")]
async fn max_steps_exceeded_reports_the_limit_as_steps() {
    let bus: Arc<GraphEventBus> = Arc::new(GraphEventBus::new());
    let mut sub = bus.subscribe();

    let mut g: Graph<u32> = Graph::new();
    g.add_fn("a", |s: u32| async move { Ok(s) }).unwrap();
    g.add_fn("b", |s: u32| async move { Ok(s) }).unwrap();
    g.add_edge("a", "b").unwrap();
    g.add_edge("b", "a").unwrap();
    g.set_entry("a").unwrap();
    g.max_steps(3);
    g.events(bus.clone());

    let err = g.run(0).await.unwrap_err();
    assert!(err.to_string().contains("max_steps=3"));

    let events = sub.try_drain();
    // WalkStarted, three nodes (started + completed), WalkFailed.
    assert_eq!(events.len(), 8);
    assert_eq!(
        events.last(),
        Some(&GraphEvent::WalkFailed {
            steps: 3,
            error: err.to_string()
        })
    );
}
