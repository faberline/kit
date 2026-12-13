//! Finding of audit round 64 (#1711): the text of an embedded resource in an error result.

use std::sync::Arc;

use agent::{AgentError, Tool};
use agentkit_tools::{
    serve_stdio, McpBridgeTool, McpClient, McpServer, McpTool, McpToolCallResult, StdioTransport,
};
use serde_json::{json, Value};

/// The error that the bridge gives for an `isError` result with these content blocks.
async fn error_of(content: Vec<Value>) -> String {
    let mut server = McpServer::new("s", "1");
    server.register_fn(McpTool::new("bad", json!({"type": "object"})), move |_| {
        let content = content.clone();
        async move { Ok(McpToolCallResult::new(content).with_is_error(true)) }
    });
    let (client, host) = tokio::io::duplex(1 << 16);
    let (read, write) = tokio::io::split(host);
    let (client_read, client_write) = tokio::io::split(client);
    let call = async move {
        let transport = StdioTransport::new(client_read, client_write);
        let client = Arc::new(McpClient::new(transport));
        let spec = McpTool::new("bad", json!({"type": "object"}));
        let tool = McpBridgeTool::new(client, "s", spec).unwrap();
        tool.execute(json!({})).await
    };
    let result = tokio::select! {
        result = call => result,
        served = serve_stdio(&server, read, write) => panic!("the server stopped: {served:?}"),
    };
    match result {
        Err(AgentError::ToolError(text)) => text,
        other => panic!("not a tool error: {other:?}"),
    }
}

fn resource(text: &str) -> Value {
    json!({"type": "resource", "resource": {"uri": "file:///log", "text": text}})
}

#[tokio::test]
async fn an_error_keeps_the_text_of_an_embedded_resource() {
    assert_eq!(error_of(vec![resource("disk full")]).await, "disk full");
}

#[tokio::test]
async fn an_error_joins_text_blocks_and_resource_texts_in_order() {
    let content = vec![
        json!({"type": "text", "text": "a"}),
        json!({"type": "image", "data": "x", "mimeType": "image/png"}),
        resource("b"),
        json!({"type": "resource", "resource": {"uri": "file:///bin", "blob": "AA=="}}),
        json!({"type": "text", "text": "c"}),
    ];
    assert_eq!(error_of(content).await, "a\nb\nc");
}
