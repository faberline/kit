//! Structured event log for the graph runtime (#2058 — graph half).
//!
//! Mirrors the agent-side `AgentEvent` shape from `agent::events`. Each
//! state change of `Graph::run` is published to an attached
//! `EventBus<GraphEvent>` so the local UI, an OTel exporter, or an
//! eval harness can observe the walk without re-reading the state.

// HANDWRITE-BEGIN reason: same gap as the rest of the graph crate —
// no rust-runtime generator for an event-stream module yet.

use agent::EventBus;
use serde::{Deserialize, Serialize};

/// Typed event emitted from `Graph::run`. Variant names mirror the
/// agent-side `AgentEvent` so a unified UI/exporter can switch on a
/// flat tag.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum GraphEvent {
    /// A walk starts.
    WalkStarted {
        /// Name of the entry node.
        entry: String,
    },
    /// A node starts.
    NodeStarted {
        /// Name of the node.
        node: String,
        /// Number of the step, counted from 1.
        step: u32,
    },
    /// A node finishes without an error.
    NodeCompleted {
        /// Name of the node.
        node: String,
        /// Number of the step, counted from 1.
        step: u32,
    },
    /// A node returns an error.
    NodeFailed {
        /// Name of the node.
        node: String,
        /// Number of the step, counted from 1.
        step: u32,
        /// Text of the error.
        error: String,
    },
    /// The walk ends without an error.
    WalkCompleted {
        /// Number of nodes that the walk invoked.
        steps: u32,
    },
    /// The walk ends with an error.
    WalkFailed {
        /// Number of nodes that the walk invoked, the failing node included.
        steps: u32,
        /// Text of the error.
        error: String,
    },
}

/// Re-exported helper so callers can `use agentkit_graph::GraphEventBus`
/// without reaching into the agent crate.
pub type GraphEventBus = EventBus<GraphEvent>;

// HANDWRITE-END

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_event_serde_round_trip() {
        let e = GraphEvent::NodeCompleted {
            node: "writer".into(),
            step: 3,
        };
        let json = serde_json::to_string(&e).unwrap();
        assert!(json.contains("\"event\":\"node_completed\""));
        let back: GraphEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(back, e);
    }
}
