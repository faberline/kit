//! The MCP records are `#[non_exhaustive]`. Code outside the crate builds
//! them with a constructor and sets each other public field with a setter.

use agentkit_tools::{McpTool, McpToolCallResult};
use serde_json::json;

#[test]
fn mcp_tool_sets_every_field() {
    let tool = McpTool::new("echo", json!({"type": "object"}));
    assert_eq!(tool.name, "echo");
    assert_eq!(tool.input_schema, json!({"type": "object"}));
    assert!(tool.description.is_none());
    let tool = tool.with_description("Echo the input.");
    assert_eq!(tool.description.as_deref(), Some("Echo the input."));
}

#[test]
fn mcp_tool_call_result_sets_every_field() {
    let result = McpToolCallResult::new(vec![json!({"type": "text", "text": "hi"})]);
    assert_eq!(result.content, vec![json!({"type": "text", "text": "hi"})]);
    assert!(!result.is_error);
    assert!(result.with_is_error(true).is_error);
}
