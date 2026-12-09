//! agentkit-graph: a stateful, typed graph runtime for agents.
//!
//! The runtime is a typed `State`, a directed graph of `Node`s, and a `run` loop
//! that walks the configured edges. See [`Graph`] for the core type.
//!
//! A node has at most one outgoing edge. The edge is unconditional (a fixed
//! target) or conditional (a picker that chooses the next node from the
//! state). Conditional edges make branches and cycles. The walk ends at a
//! node with no outgoing edge or when a picker returns `None`, and
//! [`Graph::max_steps`] bounds the number of node calls in one walk.

#![deny(missing_docs)]

// HANDWRITE-BEGIN reason: no Rust-runtime generator for an async graph
// engine yet. Once a `graph-engine` section type lands that can emit
// `Graph` / `Node` / `Edge` from the lifecycle/dependency YAML, swap to
// CODEGEN markers.

/// Checkpoint stores that save and load graph states by key.
pub mod checkpoint;
/// Events that a graph walk publishes.
pub mod events;
/// The [`Graph`] type, its edges and its errors.
pub mod graph;
/// The [`Node`] trait and the closure-backed [`FnNode`].
pub mod node;

pub use checkpoint::{Checkpoint, FileCheckpoint, MemoryCheckpoint};
pub use events::{GraphEvent, GraphEventBus};
pub use graph::{Edge, EdgePicker, Graph, GraphError};
pub use node::{FnNode, Node, NodeRef};

// HANDWRITE-END
