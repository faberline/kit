//! agentkit MCP server.
//!
//! Symmetric counterpart to [`crate::mcp_client`]. Lets agentkit
//! publish its own tools to any MCP-aware client (Claude Desktop,
//! Cursor, etc.).
//!
//! A transport calls [`McpServer::handle_message`] with one JSON-RPC
//! envelope. It returns the reply, or `None` for a notification, which gets
//! no reply. [`McpServer::handle_request`] always returns a reply and is for
//! callers that know the message is a request. [`crate::serve_stdio`] is the
//! driver for newline-delimited JSON over stdio. Other transports (SSE,
//! websocket) are the concern of the caller.
//!
//! Methods implemented in this first slice:
//!
//! | Method        | Semantics                                                 |
//! |---------------|-----------------------------------------------------------|
//! | `initialize`  | Echo server info + agreed protocol version                |
//! | `tools/list`  | Return the registered tool catalog                        |
//! | `tools/call`  | Dispatch to the handler registered under `params.name`    |
//! | `ping`        | Return an empty result                                    |
//
// HANDWRITE-BEGIN reason: shares the JSON-RPC server gap with the MCP client —
// no rust-runtime generator emits a typed JSON-RPC method router yet.
// Both will move into CODEGEN markers once the `jsonrpc-server`
// section type lands.

use std::collections::HashMap;
use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;

use agent::{AgentError, AgentResult};
use serde_json::{json, Value};

use crate::mcp_client::{McpTool, McpToolCallResult, JSONRPC_VERSION, MCP_PROTOCOL_VERSION};

/// JSON-RPC error codes we emit (matching the JSON-RPC 2.0 spec for
/// the cases that have a standard code).
/// JSON-RPC error code for a message that is not JSON (`-32700`).
pub const ERR_PARSE: i64 = -32700;
/// JSON-RPC error code for an unknown method or an unknown tool (`-32601`).
pub const ERR_METHOD_NOT_FOUND: i64 = -32601;
/// JSON-RPC error code for a message that is not a valid request (`-32600`).
pub const ERR_INVALID_REQUEST: i64 = -32600;
/// JSON-RPC error code for invalid parameters (`-32602`).
pub const ERR_INVALID_PARAMS: i64 = -32602;
/// JSON-RPC error code for an internal error (`-32603`).
pub const ERR_INTERNAL: i64 = -32603;
/// The message of each `-32603` reply. The error text of the handler can
/// hold paths or other inside detail, so it does not go to the client (#599).
pub const INTERNAL_ERROR_MESSAGE: &str = "internal error";
/// The message of each `-32602` reply that a handler error causes. The text
/// of the handler error stays on the server, as for `-32603`.
const INVALID_PARAMS_MESSAGE: &str = "invalid params";

/// Future returned by an [`McpToolHandler`].
pub type McpHandlerFuture =
    Pin<Box<dyn Future<Output = AgentResult<McpToolCallResult>> + Send + 'static>>;

/// Server-side counterpart to a single MCP tool. The handler receives
/// the JSON arguments passed in `tools/call` and returns either a
/// successful [`McpToolCallResult`] or a typed [`AgentError`]. A handler that
/// panics gives a `-32603` reply, and the server goes on.
pub trait McpToolHandler: Send + Sync {
    /// Run the tool with the JSON `arguments` of a `tools/call` request.
    fn invoke(&self, arguments: Value) -> McpHandlerFuture;
}

/// Adapter that turns any `Fn(Value) -> Future` into an
/// [`McpToolHandler`].
pub struct FnHandler<F>(pub F);

impl<F, Fut> McpToolHandler for FnHandler<F>
where
    F: Fn(Value) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = AgentResult<McpToolCallResult>> + Send + 'static,
{
    fn invoke(&self, arguments: Value) -> McpHandlerFuture {
        Box::pin((self.0)(arguments))
    }
}

struct Registered {
    spec: McpTool,
    handler: Arc<dyn McpToolHandler>,
}

/// MCP server. Holds a tool catalog and dispatches JSON-RPC envelopes.
///
/// # Examples
///
/// ```
/// use agentkit_tools::{McpServer, McpTool, McpToolCallResult};
/// use serde_json::json;
///
/// let mut server = McpServer::new("demo", "0.1.0");
/// server.register_fn(
///     McpTool::new("echo", json!({ "type": "object" })).with_description("Echo the arguments."),
///     |args| async move {
///         Ok(McpToolCallResult::new(vec![
///             json!({ "type": "text", "text": args.to_string() }),
///         ]))
///     },
/// );
///
/// let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
/// let reply = rt.block_on(server.handle_request(json!({
///     "jsonrpc": "2.0",
///     "id": 1,
///     "method": "tools/call",
///     "params": { "name": "echo", "arguments": { "a": 1 } },
/// })));
/// assert_eq!(reply["id"], 1);
/// assert_eq!(reply["result"]["isError"], false);
/// ```
pub struct McpServer {
    name: String,
    version: String,
    tools: HashMap<String, Registered>,
}

impl McpServer {
    /// Build a server that identifies itself as `name @ version` in
    /// the `initialize` response.
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            tools: HashMap::new(),
        }
    }

    /// Register a tool spec + handler. Replaces any prior registration
    /// with the same name; returns the previous spec for inspection.
    pub fn register<H: McpToolHandler + 'static>(
        &mut self,
        spec: McpTool,
        handler: H,
    ) -> Option<McpTool> {
        let prev = self.tools.remove(&spec.name).map(|r| r.spec);
        self.tools.insert(
            spec.name.clone(),
            Registered {
                spec,
                handler: Arc::new(handler),
            },
        );
        prev
    }

    /// Convenience overload: register a free async function as a
    /// handler without the caller having to wrap it in [`FnHandler`].
    pub fn register_fn<F, Fut>(&mut self, spec: McpTool, f: F) -> Option<McpTool>
    where
        F: Fn(Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = AgentResult<McpToolCallResult>> + Send + 'static,
    {
        self.register(spec, FnHandler(f))
    }

    /// Handle one incoming JSON-RPC message from a transport.
    /// A message with a string `method` and no `id` (or `id: null`) is a
    /// notification: the server does nothing and returns `None`.
    /// Any other message is a request: returns `Some(reply)`.
    pub async fn handle_message(&self, message: Value) -> Option<Value> {
        let has_id = message.get("id").is_some_and(|id| !id.is_null());
        let is_notification = !has_id && message.get("method").and_then(Value::as_str).is_some();
        if is_notification {
            return None;
        }
        Some(self.handle_request(message).await)
    }

    /// Handle one JSON-RPC envelope. Always returns a JSON-RPC
    /// response envelope (success or error); transport errors raised
    /// from the carrier are the caller's problem.
    /// A transport must call `handle_message`, not this method, so that a
    /// notification gets no reply.
    pub async fn handle_request(&self, request: Value) -> Value {
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let method = match request.get("method").and_then(Value::as_str) {
            Some(m) => m,
            None => return jsonrpc_error(id, ERR_INVALID_REQUEST, "missing method"),
        };
        let params = request.get("params").cloned().unwrap_or(json!({}));

        let result = match method {
            "initialize" => Ok(self.handle_initialize()),
            "tools/list" => Ok(self.handle_tools_list()),
            "tools/call" => self.handle_tools_call(params).await,
            "ping" => Ok(json!({})),
            other => {
                return jsonrpc_error(
                    id,
                    ERR_METHOD_NOT_FOUND,
                    &format!("unknown method: {other}"),
                );
            }
        };

        match result {
            Ok(value) => json!({ "jsonrpc": JSONRPC_VERSION, "id": id, "result": value }),
            // handle_tools_call maps each argument error of a handler to
            // InvalidArguments with a fixed message.
            Err(AgentError::InvalidArguments(msg)) => jsonrpc_error(id, ERR_INVALID_PARAMS, &msg),
            Err(AgentError::ToolNotFound(msg)) => jsonrpc_error(id, ERR_METHOD_NOT_FOUND, &msg),
            Err(_) => jsonrpc_error(id, ERR_INTERNAL, INTERNAL_ERROR_MESSAGE),
        }
    }

    fn handle_initialize(&self) -> Value {
        json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": { "tools": {} },
            "serverInfo": { "name": self.name, "version": self.version },
        })
    }

    fn handle_tools_list(&self) -> Value {
        let mut tools: Vec<&McpTool> = self.tools.values().map(|r| &r.spec).collect();
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        json!({ "tools": tools })
    }

    async fn handle_tools_call(&self, params: Value) -> AgentResult<Value> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| AgentError::InvalidArguments("tools/call: missing name".into()))?;
        // Some clients send `"arguments": null` for a tool without parameters.
        let arguments = params.get("arguments").filter(|value| !value.is_null());
        let arguments = arguments.cloned().unwrap_or(json!({}));

        let registered = self
            .tools
            .get(name)
            .ok_or_else(|| AgentError::ToolNotFound(format!("tools/call: {name}")))?;

        // The text of a handler error stays on the server. The client gets a
        // fixed message, or the tool name from its own request.
        let result = catch_panic(registered.handler.as_ref(), arguments)
            .await
            .map_err(|e| match e {
                AgentError::InvalidArguments(_)
                | AgentError::ValidationFailed(_)
                | AgentError::InvalidRequest(_) => {
                    AgentError::InvalidArguments(INVALID_PARAMS_MESSAGE.into())
                }
                AgentError::ToolNotFound(_) => {
                    AgentError::ToolNotFound(format!("tools/call: {name}"))
                }
                other => other,
            })?;
        Ok(json!({ "content": result.content, "isError": result.is_error }))
    }
}

/// Run the handler. A panic in it is an error, so one bad call does not end the server.
async fn catch_panic(
    handler: &dyn McpToolHandler,
    arguments: Value,
) -> AgentResult<McpToolCallResult> {
    let panicked = |_| AgentError::ToolError("the handler panicked".into());
    let call = catch_unwind(AssertUnwindSafe(|| handler.invoke(arguments)));
    let mut call = call.map_err(panicked)?;
    // The future is dropped after a panic and not polled again.
    std::future::poll_fn(
        |cx| match catch_unwind(AssertUnwindSafe(|| call.as_mut().poll(cx))) {
            Ok(poll) => poll,
            Err(panic) => Poll::Ready(Err(panicked(panic))),
        },
    )
    .await
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": JSONRPC_VERSION,
        "id": id,
        "error": { "code": code, "message": message },
    })
}

// HANDWRITE-END

#[cfg(test)]
mod tests {
    use super::*;

    fn echo_tool() -> McpTool {
        McpTool {
            name: "echo".into(),
            description: Some("echo args verbatim".into()),
            input_schema: json!({ "type": "object" }),
        }
    }

    fn req(id: u64, method: &str, params: Value) -> Value {
        json!({ "jsonrpc": JSONRPC_VERSION, "id": id, "method": method, "params": params })
    }

    async fn empty_ok(_args: Value) -> AgentResult<McpToolCallResult> {
        Ok(McpToolCallResult {
            content: vec![],
            is_error: false,
        })
    }

    #[tokio::test(flavor = "current_thread")]
    async fn initialize_returns_protocol_and_server_info() {
        let server = McpServer::new("agentkit", "1.2.3");
        let resp = server.handle_request(req(1, "initialize", json!({}))).await;
        assert_eq!(resp["jsonrpc"], JSONRPC_VERSION);
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(resp["result"]["serverInfo"]["name"], "agentkit");
        assert_eq!(resp["result"]["serverInfo"]["version"], "1.2.3");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn the_tool_list_is_in_name_order() {
        let mut server = McpServer::new("agentkit", "1.0.0");
        for name in ["d", "b", "e", "a", "c"] {
            server.register_fn(McpTool::new(name, json!({})), empty_ok);
        }
        let reply = server.handle_request(req(1, "tools/list", json!({}))).await;
        let names: Vec<&str> = reply["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(names, ["a", "b", "c", "d", "e"]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn notification_gets_no_reply() {
        let server = McpServer::new("agentkit", "1.0.0");
        let message = json!({ "jsonrpc": JSONRPC_VERSION, "method": "notifications/initialized" });
        assert!(server.handle_message(message).await.is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unknown_notification_gets_no_reply() {
        let server = McpServer::new("agentkit", "1.0.0");
        let message = json!({ "jsonrpc": JSONRPC_VERSION, "method": "notifications/foo" });
        assert!(server.handle_message(message.clone()).await.is_none());
        // handle_request answers the same message with an error envelope.
        let err = server.handle_request(message).await;
        assert_eq!(err["error"]["code"], ERR_METHOD_NOT_FOUND);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn request_gets_reply() {
        let server = McpServer::new("agentkit", "1.0.0");
        let reply = server
            .handle_message(req(1, "tools/list", json!({})))
            .await
            .unwrap();
        assert_eq!(reply["id"], 1);
        assert!(reply["result"]["tools"].is_array());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn request_with_id_zero_is_a_request() {
        let server = McpServer::new("agentkit", "1.0.0");
        let reply = server
            .handle_message(req(0, "tools/list", json!({})))
            .await
            .unwrap();
        assert_eq!(reply["id"], 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_list_returns_registered_catalog() {
        let mut server = McpServer::new("agentkit", "0.1.0");
        server.register_fn(echo_tool(), |args| async move {
            Ok(McpToolCallResult {
                content: vec![json!({ "type": "text", "text": args.to_string() })],
                is_error: false,
            })
        });

        let resp = server.handle_request(req(2, "tools/list", json!({}))).await;
        let tools = resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], "echo");

        let call = server
            .handle_request(req(
                9,
                "tools/call",
                json!({ "name": "echo", "arguments": { "x": 1 } }),
            ))
            .await;
        assert_eq!(call["result"]["content"][0]["text"], "{\"x\":1}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_call_dispatches_to_handler() {
        let mut server = McpServer::new("agentkit", "0.1.0");
        server.register_fn(echo_tool(), |args| async move {
            Ok(McpToolCallResult {
                content: vec![json!({ "type": "text", "text": args["msg"].clone() })],
                is_error: false,
            })
        });

        let resp = server
            .handle_request(req(
                3,
                "tools/call",
                json!({ "name": "echo", "arguments": { "msg": "hi" } }),
            ))
            .await;
        assert_eq!(resp["result"]["isError"], false);
        assert_eq!(resp["result"]["content"][0]["text"], "hi");
    }

    /// `null` is the same as no arguments (#1688).
    #[tokio::test(flavor = "current_thread")]
    async fn tools_call_with_null_arguments_gives_an_empty_object() {
        let mut server = McpServer::new("agentkit", "0.1.0");
        server.register_fn(echo_tool(), |args| async move {
            Ok(McpToolCallResult::new(vec![args]))
        });
        for params in [
            json!({ "name": "echo", "arguments": null }),
            json!({ "name": "echo" }),
        ] {
            let resp = server.handle_request(req(3, "tools/call", params)).await;
            assert_eq!(resp["result"]["content"], json!([{}]));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_call_unknown_tool_yields_method_not_found() {
        let server = McpServer::new("agentkit", "0.1.0");
        let resp = server
            .handle_request(req(
                4,
                "tools/call",
                json!({ "name": "missing", "arguments": {} }),
            ))
            .await;
        assert_eq!(resp["error"]["code"], ERR_METHOD_NOT_FOUND);
        assert!(resp["error"]["message"]
            .as_str()
            .unwrap()
            .contains("missing"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn handler_error_is_mapped_to_jsonrpc_internal() {
        let mut server = McpServer::new("agentkit", "0.1.0");
        server.register_fn(echo_tool(), |_args| async move {
            Err(AgentError::ToolError("the tool exploded".into()))
        });
        let resp = server
            .handle_request(req(
                5,
                "tools/call",
                json!({ "name": "echo", "arguments": {} }),
            ))
            .await;
        assert_eq!(resp["error"]["code"], ERR_INTERNAL);
        // The handler's text stays on the server (#599).
        assert_eq!(resp["error"]["message"], INTERNAL_ERROR_MESSAGE);
        assert!(!resp.to_string().contains("exploded"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unknown_method_yields_method_not_found() {
        let server = McpServer::new("agentkit", "0.1.0");
        let resp = server
            .handle_request(req(6, "nope/please", json!({})))
            .await;
        assert_eq!(resp["error"]["code"], ERR_METHOD_NOT_FOUND);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn request_without_method_yields_invalid_request() {
        let server = McpServer::new("agentkit", "0.1.0");
        let resp = server
            .handle_request(json!({ "jsonrpc": JSONRPC_VERSION, "id": 12 }))
            .await;
        assert_eq!(resp["id"], 12);
        assert_eq!(resp["error"]["code"], ERR_INVALID_REQUEST);
        assert_eq!(resp["error"]["message"], "missing method");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn batch_message_yields_invalid_request_with_null_id() {
        let server = McpServer::new("agentkit", "0.1.0");
        let resp = server.handle_request(json!([{ "id": 1 }])).await;
        assert_eq!(resp["id"], Value::Null);
        assert_eq!(resp["error"]["code"], ERR_INVALID_REQUEST);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn ping_yields_an_empty_result() {
        let server = McpServer::new("agentkit", "0.1.0");
        let resp = server.handle_request(req(7, "ping", json!({}))).await;
        assert_eq!(resp["id"], 7);
        assert_eq!(resp["result"], json!({}));
        assert!(resp.get("error").is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_call_without_name_yields_invalid_params() {
        let server = McpServer::new("agentkit", "0.1.0");
        let resp = server.handle_request(req(7, "tools/call", json!({}))).await;
        assert_eq!(resp["error"]["code"], ERR_INVALID_PARAMS);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tools_call_validation_failed_yields_invalid_params() {
        let mut server = McpServer::new("agentkit", "0.1.0");
        server.register_fn(echo_tool(), |_args| async move {
            Err(AgentError::ValidationFailed("bad shape".into()))
        });
        let resp = server
            .handle_request(req(
                11,
                "tools/call",
                json!({ "name": "echo", "arguments": {} }),
            ))
            .await;
        assert_eq!(resp["error"]["code"], ERR_INVALID_PARAMS);
        assert_eq!(resp["error"]["message"], INVALID_PARAMS_MESSAGE);
        assert!(!resp.to_string().contains("bad shape"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn handler_error_text_does_not_reach_the_client() {
        let secret = "db password=hunter2 at /srv/x";
        let cases = [
            (
                AgentError::InvalidArguments(secret.into()),
                ERR_INVALID_PARAMS,
                INVALID_PARAMS_MESSAGE.to_string(),
            ),
            (
                AgentError::ValidationFailed(secret.into()),
                ERR_INVALID_PARAMS,
                INVALID_PARAMS_MESSAGE.to_string(),
            ),
            (
                AgentError::InvalidRequest(secret.into()),
                ERR_INVALID_PARAMS,
                INVALID_PARAMS_MESSAGE.to_string(),
            ),
            (
                AgentError::ToolNotFound(secret.into()),
                ERR_METHOD_NOT_FOUND,
                "tools/call: echo".to_string(),
            ),
        ];
        for (error, code, message) in cases {
            let mut server = McpServer::new("agentkit", "0.1.0");
            let error = std::sync::Mutex::new(Some(error));
            let error = std::sync::Arc::new(error);
            server.register_fn(echo_tool(), move |_args| {
                let error = error.clone();
                async move { Err(error.lock().unwrap().take().unwrap()) }
            });
            let resp = server
                .handle_request(req(
                    13,
                    "tools/call",
                    json!({ "name": "echo", "arguments": {} }),
                ))
                .await;
            assert_eq!(resp["error"]["code"], code);
            assert_eq!(resp["error"]["message"], message);
            assert!(!resp.to_string().contains("hunter2"));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn register_replaces_existing_tool() {
        let mut server = McpServer::new("agentkit", "0.1.0");
        let prev = server.register_fn(echo_tool(), empty_ok);
        assert!(prev.is_none());

        let mut updated = echo_tool();
        updated.description = Some("v2".into());
        let prev = server.register_fn(updated, empty_ok);
        assert_eq!(
            prev.unwrap().description.as_deref(),
            Some("echo args verbatim")
        );

        let resp = server
            .handle_request(req(
                10,
                "tools/call",
                json!({ "name": "echo", "arguments": {} }),
            ))
            .await;
        assert_eq!(resp["result"]["content"], json!([]));
        assert_eq!(resp["result"]["isError"], false);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn client_and_server_round_trip_through_in_memory_pipe() {
        // Sanity check: the server's response envelope is exactly
        // what the client expects to parse. We feed handle_request
        // output back through the McpClient's transport layer.
        use crate::mcp_client::{McpClient, McpTransport};
        use async_trait::async_trait;
        use std::sync::Mutex as StdMutex;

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

        let mut server = McpServer::new("agentkit", "1.0.0");
        server.register_fn(echo_tool(), |args| async move {
            Ok(McpToolCallResult {
                content: vec![json!({ "type": "text", "text": args["msg"].clone() })],
                is_error: false,
            })
        });

        let empty = LoopbackTransport {
            server: Arc::new(McpServer::new("agentkit", "1.0.0")),
            pending: StdMutex::new(None),
        };
        assert_eq!(
            empty.recv().await.unwrap_err().to_string(),
            "Configuration error: no pending response"
        );

        let transport = LoopbackTransport {
            server: Arc::new(server),
            pending: StdMutex::new(None),
        };
        let client = McpClient::new(transport);

        let v = client.initialize().await.unwrap();
        assert_eq!(v, MCP_PROTOCOL_VERSION);

        let tools = client.list_tools().await.unwrap();
        assert_eq!(tools[0].name, "echo");

        let r = client
            .call_tool("echo", json!({ "msg": "yo" }))
            .await
            .unwrap();
        assert_eq!(r.content[0]["text"], "yo");
    }
}
