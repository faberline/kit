//! agentkit-tools — MCP client and server tools for agents.
//!
//! Currently houses:
//!
//! | Module        | Issue  | Purpose                                  |
//! |---------------|--------|------------------------------------------|
//! | `mcp_client`  | #2063  | Consume external MCP servers as tools    |
//! | `mcp_server`  | #2064  | Publish agentkit tools as an MCP server  |
//! | stdio         | -      | Newline-delimited JSON over stdio        |
//! | `bridge`      | #150   | Use MCP tools as agent tools            |

#![deny(missing_docs)]

/// Bridge that exposes MCP tools as agent tools.
pub mod bridge;
/// MCP client and its transport trait.
pub mod mcp_client;
/// MCP server that publishes tools to MCP clients.
pub mod mcp_server;
/// Newline-delimited JSON over stdio.
pub mod stdio;

pub use bridge::McpBridgeTool;
pub use stdio::{
    serve_stdio, spawn_stdio_client, spawn_stdio_command, StdioTransport, DEFAULT_CHILD_ENV,
};

pub use mcp_client::{
    McpClient, McpTool, McpToolCallResult, McpTransport, JSONRPC_VERSION, MAX_MCP_MESSAGE_BYTES,
    MAX_MCP_TOOLS, MAX_MCP_TOOL_BYTES, MAX_MCP_TOOL_LIST_BYTES, MAX_MCP_TOOL_PAGES,
    MCP_PROTOCOL_VERSION,
};
pub use mcp_server::{
    FnHandler, McpHandlerFuture, McpServer, McpToolHandler, ERR_INTERNAL, ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ERR_PARSE, INTERNAL_ERROR_MESSAGE,
};
