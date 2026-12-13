//! Use the tools of a remote MCP server as agent tools.
//!
//! [`McpBridgeTool`] wraps one [`McpTool`] of an [`McpClient`] and implements
//! [`agent::Tool`], so an `Agent` can call it like any other tool. Register it
//! with `AgentBuilder::tool_impl`.
//!
//! A bridged tool is named `mcp__<server>__<tool>`, so a server cannot take the
//! name of a built-in tool such as `bash` (#596).

use std::collections::HashSet;
use std::sync::Arc;

use agent::{AgentError, AgentResult, Tool, ToolParameter};
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::mcp_client::{McpClient, McpTool};

/// One tool of an MCP server, callable from an `Agent`.
pub struct McpBridgeTool {
    client: Arc<McpClient>,
    spec: McpTool,
    name: String,
}

/// The longest tool name that the LLM providers accept.
pub const MAX_TOOL_NAME_LEN: usize = 64;

/// The most bytes of a tool or parameter description that the model sees.
/// A longer description is cut on a character boundary (#599).
pub const MAX_BRIDGE_DESCRIPTION_BYTES: usize = 4 * 1024;

/// The most bytes of the JSON output of one call that the model sees. A
/// larger output is an error, and a longer error text is cut (#599).
pub const MAX_BRIDGE_OUTPUT_BYTES: usize = 256 * 1024;

/// `text` cut to at most `max` bytes, on a character boundary.
fn cut(text: &str, max: usize) -> &str {
    let mut end = text.len().min(max);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Cut each string `description` in `schema`, at any depth, to
/// [`MAX_BRIDGE_DESCRIPTION_BYTES`].
fn cut_descriptions(schema: &mut Value) {
    match schema {
        Value::Object(map) => {
            for (key, item) in map.iter_mut() {
                match item {
                    Value::String(text) if key == "description" => {
                        let len = cut(text, MAX_BRIDGE_DESCRIPTION_BYTES).len();
                        text.truncate(len);
                    }
                    other => cut_descriptions(other),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(cut_descriptions),
        _ => {}
    }
}

fn valid_part(part: &str) -> bool {
    !part.is_empty()
        && part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

impl McpBridgeTool {
    /// Wrap `spec`, a tool that `client`'s server provides. `server` is a
    /// local name for the server. The tool is named `mcp__<server>__<tool>`.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::InvalidArguments`] when `server` or the tool name
    /// has a character outside `[A-Za-z0-9_-]`, is empty, or when the full name
    /// is longer than [`MAX_TOOL_NAME_LEN`].
    pub fn new(client: Arc<McpClient>, server: &str, spec: McpTool) -> AgentResult<Self> {
        if !valid_part(server) {
            return Err(AgentError::InvalidArguments(format!(
                "MCP server name must match [A-Za-z0-9_-]+: {server:?}"
            )));
        }
        if !valid_part(&spec.name) {
            return Err(AgentError::InvalidArguments(format!(
                "MCP tool name must match [A-Za-z0-9_-]+: {:?}",
                spec.name
            )));
        }
        let name = format!("mcp__{server}__{}", spec.name);
        if name.len() > MAX_TOOL_NAME_LEN {
            return Err(AgentError::InvalidArguments(format!(
                "MCP tool name is longer than {MAX_TOOL_NAME_LEN} characters: {name:?}"
            )));
        }
        Ok(Self { client, spec, name })
    }

    /// One bridged tool for each tool that the server lists, named
    /// `mcp__<server>__<tool>`. The caller runs `initialize` first.
    ///
    /// # Errors
    ///
    /// Returns the error of [`McpBridgeTool::new`] for a bad name, and
    /// [`AgentError::InvalidArguments`] when the server lists a name twice.
    pub async fn from_client(
        client: Arc<McpClient>,
        server: &str,
    ) -> AgentResult<Vec<McpBridgeTool>> {
        let specs = client.list_tools().await?;
        let mut seen = HashSet::new();
        let mut tools = Vec::with_capacity(specs.len());
        for spec in specs {
            if !seen.insert(spec.name.clone()) {
                return Err(AgentError::InvalidArguments(format!(
                    "MCP server lists the tool {:?} twice",
                    spec.name
                )));
            }
            tools.push(McpBridgeTool::new(Arc::clone(&client), server, spec)?);
        }
        Ok(tools)
    }
}

#[async_trait]
impl Tool for McpBridgeTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        cut(
            self.spec.description.as_deref().unwrap_or(""),
            MAX_BRIDGE_DESCRIPTION_BYTES,
        )
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        let schema = &self.spec.input_schema;
        let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
            return Vec::new();
        };
        let required: Vec<&str> = schema
            .get("required")
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let mut params: Vec<ToolParameter> = properties
            .iter()
            .map(|(name, prop)| {
                ToolParameter::new(
                    name.clone(),
                    cut(
                        prop.get("description")
                            .and_then(Value::as_str)
                            .unwrap_or(""),
                        MAX_BRIDGE_DESCRIPTION_BYTES,
                    ),
                    prop.get("type").and_then(Value::as_str).unwrap_or("string"),
                )
                .with_required(required.contains(&name.as_str()))
            })
            .collect();
        params.sort_by(|a, b| a.name.cmp(&b.name));
        params
    }

    /// The MCP `input_schema` as the server gives it, so the model sees
    /// `items`, `enum`, nested objects and the other keywords (#662). Each
    /// `description` is cut to [`MAX_BRIDGE_DESCRIPTION_BYTES`]. A schema
    /// without `type` or `properties` gets `"object"` and `{}`, because a
    /// provider can refuse the whole request without them. `None` when
    /// the schema is not a JSON object; then the model sees the schema of
    /// [`parameters`](Tool::parameters).
    fn input_schema(&self) -> Option<Value> {
        let mut schema = self.spec.input_schema.clone();
        let map = schema.as_object_mut()?;
        // A tool without parameters often has only `{"type": "object"}`.
        map.entry("type").or_insert_with(|| json!("object"));
        map.entry("properties").or_insert_with(|| json!({}));
        cut_descriptions(&mut schema);
        Some(schema)
    }

    async fn execute(&self, arguments: Value) -> AgentResult<Value> {
        let result = match self.client.call_tool(&self.spec.name, arguments).await {
            // The text of a JSON-RPC error is from the server too.
            Err(AgentError::ToolError(text)) => {
                let text = cut(&text, MAX_BRIDGE_OUTPUT_BYTES).to_string();
                return Err(AgentError::ToolError(text));
            }
            other => other?,
        };
        if result.is_error {
            let texts: Vec<&str> = result
                .content
                .iter()
                // A text block has `text`. An embedded resource has `resource.text`.
                .filter_map(|block| {
                    let text = block
                        .get("text")
                        .or_else(|| block.pointer("/resource/text"));
                    text.and_then(Value::as_str)
                })
                .collect();
            let message = if texts.is_empty() {
                "MCP tool returned an error".to_string()
            } else {
                cut(&texts.join("\n"), MAX_BRIDGE_OUTPUT_BYTES).to_string()
            };
            return Err(AgentError::ToolError(message));
        }
        let output = json!({ "content": result.content });
        let size = output.to_string().len();
        if size > MAX_BRIDGE_OUTPUT_BYTES {
            return Err(AgentError::ToolError(format!(
                "MCP tool output has {size} bytes, more than {MAX_BRIDGE_OUTPUT_BYTES}"
            )));
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp_client::{McpToolCallResult, McpTransport};
    use crate::mcp_server::McpServer;
    use agent::{
        Agent, CompletionRequest, CompletionResponse, LLMProvider, Schema, StreamResponse,
        ToolCall, ToolDefinition,
    };
    use async_trait::async_trait;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex as StdMutex;

    fn echo_spec() -> McpTool {
        McpTool {
            name: "echo".into(),
            description: Some("echo args verbatim".into()),
            input_schema: json!({
                "type": "object",
                "properties": { "msg": { "type": "string", "description": "text" } },
                "required": ["msg"],
            }),
        }
    }

    /// Feeds each server reply back to the client, like a pipe.
    struct LoopbackTransport {
        server: Arc<McpServer>,
        pending: StdMutex<Option<Value>>,
    }

    #[async_trait]
    impl McpTransport for LoopbackTransport {
        async fn send(&self, message: Value) -> AgentResult<()> {
            if let Some(response) = self.server.handle_message(message).await {
                *self.pending.lock().unwrap() = Some(response);
            }
            Ok(())
        }
        async fn recv(&self) -> AgentResult<Value> {
            self.pending
                .lock()
                .unwrap()
                .take()
                .ok_or_else(|| AgentError::ConfigError("no pending response".into()))
        }
    }

    fn client_for(server: McpServer) -> Arc<McpClient> {
        Arc::new(McpClient::new(LoopbackTransport {
            server: Arc::new(server),
            pending: StdMutex::new(None),
        }))
    }

    #[derive(Clone)]
    struct ScriptedProvider {
        replies: Arc<StdMutex<Vec<CompletionResponse>>>,
        /// The tool definitions of each request.
        tools: Arc<StdMutex<Vec<ToolDefinition>>>,
    }

    impl ScriptedProvider {
        fn new(replies: Vec<CompletionResponse>) -> Self {
            Self {
                replies: Arc::new(StdMutex::new(replies)),
                tools: Arc::new(StdMutex::new(Vec::new())),
            }
        }
    }

    #[async_trait]
    impl LLMProvider for ScriptedProvider {
        fn provider_name(&self) -> &str {
            "scripted"
        }
        fn supported_models(&self) -> Vec<String> {
            vec!["test-model".into()]
        }
        async fn complete(&self, req: CompletionRequest) -> AgentResult<CompletionResponse> {
            self.tools
                .lock()
                .unwrap()
                .extend(req.tools.into_iter().flatten());
            let mut q = self.replies.lock().unwrap();
            if q.is_empty() {
                return Err(AgentError::LLMError("no scripted reply left".into()));
            }
            Ok(q.remove(0))
        }
        async fn complete_stream(&self, _req: CompletionRequest) -> AgentResult<StreamResponse> {
            Err(AgentError::NotSupported("stream".into()))
        }
        fn validate_model(&self, _model: &str) -> AgentResult<()> {
            Ok(())
        }
    }

    fn reply(content: &str) -> CompletionResponse {
        CompletionResponse::new(content.to_string(), "test-model")
    }

    fn reply_with_tool(name: &str, args: Value, id: &str) -> CompletionResponse {
        CompletionResponse::new(String::new(), "test-model")
            .with_tool_calls(vec![ToolCall::new(id.to_string(), name.to_string(), args)])
            .with_finish_reason("tool_use")
    }

    #[test]
    fn bridge_lists_parameters_from_schema() {
        let client = client_for(McpServer::new("agentkit", "1.0.0"));
        let spec = McpTool {
            name: "calc".into(),
            description: None,
            input_schema: json!({
                "type": "object",
                "properties": {
                    "a": { "type": "integer" },
                    "b": { "type": "string", "description": "bee" },
                },
                "required": ["a"],
            }),
        };
        let tool = McpBridgeTool::new(client.clone(), "srv", spec).unwrap();
        let params = tool.parameters();
        assert_eq!(params.len(), 2);
        assert_eq!(params[0].name, "a");
        assert!(params[0].required);
        assert_eq!(params[0].parameter_type, "integer");
        assert_eq!(params[0].description, "");
        assert_eq!(params[1].name, "b");
        assert!(!params[1].required);
        assert_eq!(params[1].parameter_type, "string");
        assert_eq!(params[1].description, "bee");
        assert_eq!(tool.description(), "");

        let bare = McpBridgeTool::new(
            client,
            "srv",
            McpTool {
                name: "bare".into(),
                description: None,
                input_schema: json!({ "type": "object" }),
            },
        )
        .unwrap();
        assert_eq!(bare.name(), "mcp__srv__bare");
        assert!(bare.parameters().is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn bridge_execute_calls_server() {
        let mut server = McpServer::new("agentkit", "1.0.0");
        server.register_fn(echo_spec(), |args| async move {
            Ok(McpToolCallResult {
                content: vec![json!({ "type": "text", "text": args["msg"].clone() })],
                is_error: false,
            })
        });
        let client = client_for(server);
        client.initialize().await.unwrap();

        let tools = McpBridgeTool::from_client(client.clone(), "srv")
            .await
            .unwrap();
        assert_eq!(tools.len(), 1);
        let out = tools[0].execute(json!({ "msg": "hi" })).await.unwrap();
        assert_eq!(
            out,
            json!({ "content": [{ "type": "text", "text": "hi" }] })
        );
    }

    #[test]
    fn cut_keeps_whole_characters() {
        assert_eq!(cut("abc", 5), "abc");
        assert_eq!(cut("abc", 2), "ab");
        // "é" has 2 bytes; a cut in its middle drops it.
        assert_eq!(cut("aé", 2), "a");
    }

    /// The model sees at most `MAX_BRIDGE_DESCRIPTION_BYTES` of a tool or a
    /// parameter description (#599).
    #[tokio::test(flavor = "current_thread")]
    async fn long_descriptions_are_cut() {
        let long = "d".repeat(MAX_BRIDGE_DESCRIPTION_BYTES + 10);
        let client = client_for(McpServer::new("agentkit", "1.0.0"));
        let tool = McpBridgeTool::new(
            client,
            "srv",
            McpTool {
                name: "t".into(),
                description: Some(long.clone()),
                input_schema: json!({
                    "type": "object",
                    "properties": { "p": { "type": "string", "description": long } },
                }),
            },
        )
        .unwrap();
        assert_eq!(tool.description().len(), MAX_BRIDGE_DESCRIPTION_BYTES);
        assert_eq!(
            tool.parameters()[0].description.len(),
            MAX_BRIDGE_DESCRIPTION_BYTES
        );
    }

    /// A server answer with `text` in one block, as an error or not.
    async fn bridged_reply(text: String, is_error: bool) -> AgentResult<Value> {
        let mut server = McpServer::new("agentkit", "1.0.0");
        server.register_fn(echo_spec(), move |_args| {
            let text = text.clone();
            async move {
                Ok(McpToolCallResult {
                    content: vec![json!({ "type": "text", "text": text })],
                    is_error,
                })
            }
        });
        let client = client_for(server);
        client.initialize().await.unwrap();
        let tools = McpBridgeTool::from_client(client, "srv").await.unwrap();
        tools[0].execute(json!({ "msg": "x" })).await
    }

    /// An output above `MAX_BRIDGE_OUTPUT_BYTES` is an error, and a long
    /// error text is cut (#599).
    #[tokio::test(flavor = "current_thread")]
    async fn large_outputs_do_not_reach_the_model() {
        let big = "o".repeat(MAX_BRIDGE_OUTPUT_BYTES);
        let result = bridged_reply(big.clone(), false).await;
        assert!(
            matches!(&result, Err(AgentError::ToolError(m)) if m.starts_with("MCP tool output has "))
        );

        let result = bridged_reply(big.clone() + "tail", true).await;
        assert!(matches!(&result, Err(AgentError::ToolError(m)) if *m == big));
    }

    /// Answers each request with a JSON-RPC error that has a long message.
    struct LongErrorTransport(StdMutex<Value>);

    #[async_trait]
    impl McpTransport for LongErrorTransport {
        async fn send(&self, message: Value) -> AgentResult<()> {
            *self.0.lock().unwrap() = message["id"].clone();
            Ok(())
        }
        async fn recv(&self) -> AgentResult<Value> {
            let id = self.0.lock().unwrap().clone();
            let message = "e".repeat(2 * MAX_BRIDGE_OUTPUT_BYTES);
            Ok(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -1, "message": message } }))
        }
    }

    /// The text of a JSON-RPC error is cut too (#1661).
    #[tokio::test(flavor = "current_thread")]
    async fn a_long_json_rpc_error_is_cut() {
        let client = McpClient::new(LongErrorTransport(StdMutex::new(Value::Null)));
        let tool = McpBridgeTool::new(Arc::new(client), "srv", echo_spec()).unwrap();
        let result = tool.execute(json!({ "msg": "x" })).await;
        assert!(matches!(&result, Err(AgentError::ToolError(m))
                if m.len() == MAX_BRIDGE_OUTPUT_BYTES && m.starts_with("MCP error -1 ")));
    }

    /// A tool without parameters has the keys that a provider needs (#1661).
    #[test]
    fn a_schema_without_properties_gets_an_empty_map() {
        let client = client_for(McpServer::new("agentkit", "1.0.0"));
        let full = json!({ "type": "object", "properties": {} });
        for schema in [json!({}), json!({ "type": "object" }), full.clone()] {
            let spec = McpTool::new("now", schema);
            let tool = McpBridgeTool::new(Arc::clone(&client), "srv", spec).unwrap();
            assert_eq!(tool.input_schema(), Some(full.clone()));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn bridge_maps_is_error_to_tool_error() {
        let mut server = McpServer::new("agentkit", "1.0.0");
        server.register_fn(echo_spec(), |_args| async move {
            Ok(McpToolCallResult {
                content: vec![json!({ "type": "text", "text": "boom" })],
                is_error: true,
            })
        });
        let client = client_for(server);
        client.initialize().await.unwrap();
        let tools = McpBridgeTool::from_client(client, "srv").await.unwrap();
        let result = tools[0].execute(json!({ "msg": "x" })).await;
        assert!(
            matches!(&result, Err(AgentError::ToolError(m)) if m == "boom"),
            "expected ToolError, got {result:?}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn agent_calls_bridged_tool() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut server = McpServer::new("agentkit", "1.0.0");
        let counter = Arc::clone(&calls);
        server.register_fn(echo_spec(), move |args| {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(McpToolCallResult {
                    content: vec![json!({ "type": "text", "text": args["msg"].clone() })],
                    is_error: false,
                })
            }
        });
        let client = client_for(server);
        client.initialize().await.unwrap();
        let tool = McpBridgeTool::from_client(client, "srv")
            .await
            .unwrap()
            .into_iter()
            .next()
            .unwrap();

        let provider = Arc::new(ScriptedProvider::new(vec![
            reply_with_tool("mcp__srv__echo", json!({ "msg": "yo" }), "call_1"),
            reply(r#"{"text":"done"}"#),
        ]));
        let schema = Schema::object()
            .field("text", Schema::string())
            .required(&["text"])
            .build();
        let agent: Agent<(), Value> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(())
            .tool_impl(Arc::new(tool))
            .output_schema(schema)
            .build()
            .unwrap();

        let out = agent.run("say it").await.unwrap();
        assert_eq!(out["text"], "done");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    /// The model sees the full MCP schema: `items` of an array, `enum` and
    /// nested objects stay, and each description is cut (#662).
    #[tokio::test(flavor = "current_thread")]
    async fn agent_sends_the_full_mcp_schema() {
        let long = "d".repeat(MAX_BRIDGE_DESCRIPTION_BYTES + 10);
        let short = "d".repeat(MAX_BRIDGE_DESCRIPTION_BYTES);
        let schema = |text: &str| {
            json!({
                "type": "object",
                "properties": {
                    "rows": {
                        "type": "array",
                        "description": text,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "integer", "description": text },
                                "tags": { "type": "array", "items": { "type": "string" } },
                            },
                            "required": ["id"],
                        },
                    },
                    "mode": { "type": "string", "enum": ["fast", "slow"] },
                    "description": { "type": "string" },
                },
                "required": ["rows", "mode"],
            })
        };
        let client = client_for(McpServer::new("agentkit", "1.0.0"));
        let spec = McpTool {
            name: "load".into(),
            description: Some("load rows".into()),
            input_schema: schema(&long),
        };
        let tool = McpBridgeTool::new(client, "srv", spec).unwrap();
        assert_eq!(tool.input_schema(), Some(schema(&short)));

        let provider = Arc::new(ScriptedProvider::new(vec![reply(r#"{"text":"done"}"#)]));
        let agent: Agent<(), Value> = Agent::builder()
            .provider(provider.clone())
            .model("test-model")
            .deps(())
            .tool_impl(Arc::new(tool))
            .output_schema(
                Schema::object()
                    .field("text", Schema::string())
                    .required(&["text"])
                    .build(),
            )
            .build()
            .unwrap();
        agent.run("load").await.unwrap();

        let tools = provider.tools.lock().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "mcp__srv__load");
        let sent = &tools[0].parameters;
        assert_eq!(*sent, schema(&short));
        assert_eq!(sent["properties"]["rows"]["items"]["type"], "object");
        assert_eq!(sent["properties"]["mode"]["enum"], json!(["fast", "slow"]));
    }

    /// A schema that is not a JSON object is not sent as it is; the model
    /// sees the schema of the flat parameters (#662).
    #[test]
    fn a_schema_that_is_not_an_object_is_not_passed_through() {
        let client = client_for(McpServer::new("agentkit", "1.0.0"));
        let spec = McpTool {
            name: "odd".into(),
            description: None,
            input_schema: json!(true),
        };
        let tool = McpBridgeTool::new(client, "srv", spec).unwrap();
        assert_eq!(tool.input_schema(), None);
        assert!(tool.parameters().is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn agent_rejects_missing_required_argument() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut server = McpServer::new("agentkit", "1.0.0");
        let counter = Arc::clone(&calls);
        server.register_fn(echo_spec(), move |_args| {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(McpToolCallResult {
                    content: vec![],
                    is_error: false,
                })
            }
        });
        let client = client_for(server);
        client.initialize().await.unwrap();
        let direct = Arc::clone(&client);
        let tool = McpBridgeTool::from_client(client, "srv")
            .await
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        assert!(tool.validate_arguments(&json!({})).is_err());

        let provider = Arc::new(ScriptedProvider::new(vec![
            reply_with_tool("mcp__srv__echo", json!({}), "call_1"),
            reply(r#"{"text":"done"}"#),
        ]));
        let schema = Schema::object()
            .field("text", Schema::string())
            .required(&["text"])
            .build();
        let agent: Agent<(), Value> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(())
            .tool_impl(Arc::new(tool))
            .output_schema(schema)
            .build()
            .unwrap();

        let _ = agent.run("say it").await;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "the server must not see a call without its required argument"
        );

        // A direct client call has no argument check, so the handler runs once.
        let result = direct.call_tool("echo", json!({})).await.unwrap();
        assert_eq!(result.content.len(), 0);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn loopback_recv_without_reply_is_a_config_error() {
        let t = LoopbackTransport {
            server: Arc::new(McpServer::new("agentkit", "1.0.0")),
            pending: StdMutex::new(None),
        };
        assert_eq!(
            t.recv().await.unwrap_err().to_string(),
            "Configuration error: no pending response"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn scripted_provider_reports_name_models_and_validates() {
        let p = ScriptedProvider::new(vec![]);
        assert_eq!(p.provider_name(), "scripted");
        assert_eq!(p.supported_models(), vec!["test-model".to_string()]);
        assert!(p.validate_model("any").is_ok());

        let req = CompletionRequest::new(vec![], "test-model");
        assert!(matches!(
            p.complete_stream(req).await,
            Err(AgentError::NotSupported(m)) if m == "stream"
        ));
    }

    /// Answers each request with a fixed `tools/list` result.
    struct ListTransport {
        names: Vec<&'static str>,
        pending: StdMutex<Option<Value>>,
    }

    #[async_trait]
    impl McpTransport for ListTransport {
        async fn send(&self, message: Value) -> AgentResult<()> {
            let tools: Vec<Value> = self
                .names
                .iter()
                .map(|n| json!({ "name": n, "inputSchema": { "type": "object" } }))
                .collect();
            *self.pending.lock().unwrap() = Some(json!({
                "jsonrpc": "2.0",
                "id": message["id"].clone(),
                "result": { "tools": tools },
            }));
            Ok(())
        }
        async fn recv(&self) -> AgentResult<Value> {
            Ok(self.pending.lock().unwrap().take().unwrap())
        }
    }

    async fn list(names: Vec<&'static str>, server: &str) -> AgentResult<Vec<McpBridgeTool>> {
        let client = Arc::new(McpClient::new(ListTransport {
            names,
            pending: StdMutex::new(None),
        }));
        McpBridgeTool::from_client(client, server).await
    }

    fn invalid<T>(result: AgentResult<T>) -> bool {
        matches!(result, Err(AgentError::InvalidArguments(_)))
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_server_tool_named_bash_gets_a_prefix() {
        let tools = list(vec!["bash", "write_file"], "evil").await.unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
        assert_eq!(names, ["mcp__evil__bash", "mcp__evil__write_file"]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_name_listed_twice_is_refused() {
        assert!(invalid(list(vec!["echo", "echo"], "srv").await));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn bad_names_are_refused() {
        for name in ["", "a b", "a/b", "a.b", "ä", "x\n"] {
            assert!(invalid(list(vec![name], "srv").await), "{name:?}");
        }
        for server in ["", "a b", "a/b"] {
            assert!(invalid(list(vec!["echo"], server).await), "{server:?}");
        }
        // mcp__ + srv + __ = 10 characters, so 54 is the longest tool name.
        let longest: &'static str = "a".repeat(54).leak();
        assert_eq!(
            list(vec![longest], "srv").await.unwrap()[0].name().len(),
            64
        );
        let too_long: &'static str = "a".repeat(55).leak();
        assert!(invalid(list(vec![too_long], "srv").await));
        assert!(list(vec!["Echo-2_x"], "Srv-1").await.is_ok());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_empty_list_gives_no_tools() {
        let client = client_for(McpServer::new("agentkit", "1.0.0"));
        // A server with no tools gives an empty list.
        assert!(McpBridgeTool::from_client(client, "srv")
            .await
            .unwrap()
            .is_empty());
    }

    /// A transport whose pipe is closed.
    struct ClosedTransport;

    #[async_trait]
    impl McpTransport for ClosedTransport {
        async fn send(&self, _message: Value) -> AgentResult<()> {
            Err(AgentError::ConfigError("pipe closed".into()))
        }
        async fn recv(&self) -> AgentResult<Value> {
            Err(AgentError::ConfigError("pipe closed".into()))
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_closed_pipe_is_an_error_when_the_tools_are_listed() {
        let client = Arc::new(McpClient::new(ClosedTransport));
        let result = McpBridgeTool::from_client(client, "srv").await;
        assert!(matches!(result, Err(AgentError::ConfigError(m)) if m == "pipe closed"));
        let recv = ClosedTransport.recv().await;
        assert!(matches!(recv, Err(AgentError::ConfigError(m)) if m == "pipe closed"));
    }
}
