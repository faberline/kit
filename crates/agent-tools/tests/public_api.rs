//! Root re-export check for agent-tools. Fails to compile if a root item or a
//! public module is removed or renamed.

use agentkit_tools::{
    serve_stdio, spawn_stdio_client, FnHandler, McpBridgeTool, McpClient, McpHandlerFuture,
    McpServer, McpTool, McpToolCallResult, McpToolHandler, McpTransport, StdioTransport,
    ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND, JSONRPC_VERSION, MCP_PROTOCOL_VERSION,
};

fn takes<T: ?Sized>() {}

fn takes_fn<F>(_: F) {}

#[test]
fn root_functions_exist() {
    takes_fn(spawn_stdio_client);
    takes_fn(serve_stdio::<tokio::io::Empty, tokio::io::Sink>);
}

#[test]
fn root_types_exist() {
    takes::<McpBridgeTool>();
    takes::<StdioTransport>();
    takes::<McpClient>();
    takes::<McpTool>();
    takes::<McpToolCallResult>();
    takes::<dyn McpTransport>();
    takes::<McpServer>();
    takes::<McpHandlerFuture>();
    takes::<dyn McpToolHandler>();
    takes::<FnHandler<()>>();
}

#[test]
fn public_modules_exist() {
    takes::<agentkit_tools::bridge::McpBridgeTool>();
    takes::<agentkit_tools::mcp_client::McpClient>();
    takes::<agentkit_tools::mcp_server::McpServer>();
    takes::<agentkit_tools::stdio::StdioTransport>();
}

#[test]
fn constants_have_exact_values() {
    assert_eq!(JSONRPC_VERSION, "2.0");
    assert_eq!(MCP_PROTOCOL_VERSION, "2024-11-05");
    assert_eq!(ERR_METHOD_NOT_FOUND, -32601);
    assert_eq!(ERR_INVALID_PARAMS, -32602);
    assert_eq!(ERR_INTERNAL, -32603);
}
