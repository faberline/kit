//! agentkit MCP client.
//!
//! Implements the client half of the Model Context Protocol so agentkit
//! agents can consume tools published by an external MCP server as if
//! they were native `AgentTool`s.
//!
//! The wire format is JSON-RPC 2.0 over a pluggable, line-delimited
//! transport. We implement the three MCP methods the agent loop actually
//! needs in a first slice:
//!
//! | Method          | Used for                                                    |
//! |-----------------|-------------------------------------------------------------|
//! | `initialize`    | Negotiate protocol version + advertise client capabilities  |
//! | `tools/list`    | Discover the server's tool catalog                          |
//! | `tools/call`    | Invoke a discovered tool by name with JSON args             |
//!
//! Higher-level features (resources, prompts, sampling, notifications)
//! are not there yet. [`McpTransport`] is a public trait that anyone can
//! implement, so a new method of it will have a default body. A new required
//! method would break each implementor.
//
// HANDWRITE-BEGIN reason: no rust-runtime generator emits a JSON-RPC
// state machine + per-method typed wrapper yet. Closing this gap
// requires a `jsonrpc-client` section type (planned alongside the
// MCP server — both can share the same generator once it lands).

use std::collections::{HashSet, VecDeque};
use std::sync::Mutex;

use agent::{AgentError, AgentResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// JSON-RPC 2.0 protocol literal — every request/response we emit
/// carries this exact string in the `jsonrpc` field.
pub const JSONRPC_VERSION: &str = "2.0";

/// Protocol version we advertise during `initialize`. Servers that
/// don't recognize it should fall back to their newest supported
/// version, which we accept verbatim on the `initialize` response.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Largest JSON-RPC message (serialized, in bytes) that McpClient accepts from a server.
pub const MAX_MCP_MESSAGE_BYTES: usize = 4 * 1024 * 1024;

/// Most tools that [`McpClient::list_tools`] accepts, across all pages.
pub const MAX_MCP_TOOLS: usize = 1024;

/// Largest serialized tool entry (name, description and schema) that
/// [`McpClient::list_tools`] accepts, in bytes.
pub const MAX_MCP_TOOL_BYTES: usize = 64 * 1024;

/// Largest sum of the serialized tool entries that [`McpClient::list_tools`]
/// accepts across all pages, in bytes.
pub const MAX_MCP_TOOL_LIST_BYTES: usize = 4 * 1024 * 1024;

/// Most pages that [`McpClient::list_tools`] follows.
pub const MAX_MCP_TOOL_PAGES: usize = 100;

/// Most notifications that [`McpClient`] skips while it waits for one response. A server can send
/// its log and the progress of a long tool call as notifications.
const MAX_MCP_NOTIFICATIONS: usize = 100_000;

/// Most other messages that [`McpClient`] skips while it waits for one response. The response to a
/// request that the caller cancelled does not count.
const MAX_MCP_UNRELATED: usize = 100;

/// Transport for an MCP session.
///
/// Implementations move framed JSON-RPC envelopes between the client
/// and the server. The contract is intentionally minimal so a real
/// stdio child-process transport, a unit-test in-memory transport, or
/// a future SSE transport can all satisfy it.
#[async_trait]
pub trait McpTransport: Send + Sync {
    /// Send one JSON-RPC envelope to the server.
    async fn send(&self, message: Value) -> AgentResult<()>;

    /// Wait until the server emits the next JSON-RPC envelope. [`McpClient`] can call this while a
    /// `send` still waits, so one must not block the other.
    async fn recv(&self) -> AgentResult<Value>;
}

/// Tool advertised by an MCP server (subset of the MCP `Tool` schema
/// — only the fields a client needs to dispatch a call).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct McpTool {
    /// Stable name used as the `tools/call` `name` argument.
    pub name: String,
    /// Human-readable description; surfaced to the LLM as the tool
    /// description when re-published into an agentkit `ToolRegistry`.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema for the tool's input.
    #[serde(rename = "inputSchema", default = "default_schema")]
    pub input_schema: Value,
}

impl McpTool {
    /// Create a tool with a name and the JSON Schema of its input. It has no
    /// description.
    pub fn new(name: impl Into<String>, input_schema: Value) -> Self {
        Self {
            name: name.into(),
            description: None,
            input_schema,
        }
    }

    /// Set the description.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

fn default_schema() -> Value {
    json!({ "type": "object" })
}

/// Result of a `tools/call` invocation. MCP returns an array of
/// `content` blocks (text, image, resource, ...); for the first slice
/// we expose the raw array verbatim so callers can render any
/// content type, and surface the `isError` flag separately.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct McpToolCallResult {
    /// Content blocks returned by the tool. Each item is a typed MCP
    /// content envelope (`{"type":"text","text":"..."}` etc.).
    #[serde(default)]
    pub content: Vec<Value>,
    /// Server-set flag indicating the tool itself returned an error
    /// (as opposed to a transport / protocol error, which is mapped
    /// to `AgentError`).
    #[serde(rename = "isError", default)]
    pub is_error: bool,
}

impl McpToolCallResult {
    /// Create a successful result with the content blocks.
    pub fn new(content: Vec<Value>) -> Self {
        Self {
            content,
            is_error: false,
        }
    }

    /// Set whether the tool itself returned an error.
    pub fn with_is_error(mut self, is_error: bool) -> Self {
        self.is_error = is_error;
        self
    }
}

/// MCP client over a pluggable transport.
///
/// No call has a time limit: it waits until the server answers or the transport fails. Put a call
/// in `tokio::time::timeout` when the server can hang. A dropped call does not break the client.
pub struct McpClient {
    transport: Box<dyn McpTransport>,
    next_id: Mutex<u64>,
    /// The requests without a response so far: the open one, and those that a caller dropped.
    unanswered: Mutex<HashSet<u64>>,
    /// Held from the send of a request to its response, so two tasks that
    /// share the client do not read each other's response (#599).
    exchange: tokio::sync::Mutex<()>,
}

impl McpClient {
    /// Build a new client bound to `transport`. Does not yet send any
    /// bytes; the caller must call [`McpClient::initialize`] before
    /// any other method.
    pub fn new<T: McpTransport + 'static>(transport: T) -> Self {
        Self {
            transport: Box::new(transport),
            next_id: Mutex::new(1),
            unanswered: Mutex::new(HashSet::new()),
            exchange: tokio::sync::Mutex::new(()),
        }
    }

    fn next_request_id(&self) -> u64 {
        let mut g = self.next_id.lock().expect("next_id mutex poisoned");
        let id = *g;
        *g += 1;
        id
    }

    /// True for the first response to this request.
    fn is_answer(&self, id: u64) -> bool {
        let mut unanswered = self.unanswered.lock().expect("unanswered mutex poisoned");
        unanswered.remove(&id)
    }

    async fn request(&self, method: &str, params: Value) -> AgentResult<Value> {
        let _exchange = self.exchange.lock().await;
        let id = self.next_request_id();
        let unanswered = self.unanswered.lock();
        unanswered.expect("unanswered mutex poisoned").insert(id);
        let envelope = json!({
            "jsonrpc": JSONRPC_VERSION,
            "id": id,
            "method": method,
            "params": params,
        });

        // The client reads while it sends. The server can still write, for example the response to
        // a call that the caller dropped. It then reads nothing until that response is read, so
        // two large messages would wait for each other without an end (#1697).
        let mut outgoing = VecDeque::from([envelope]);
        let (mut sending, mut receiving) = (None, None);
        let (mut notifications, mut skipped) = (0usize, 0usize);
        let response = loop {
            let next = || Some(self.transport.send(outgoing.pop_front()?));
            sending = sending.or_else(next);
            // A `recv` that waits stays in use after a `send` ends, so no message is lost.
            let recv = receiving.get_or_insert_with(|| self.transport.recv());
            let msg = match &mut sending {
                Some(send) => tokio::select! {
                    biased;
                    sent = send => {
                        sent?;
                        sending = None;
                        continue;
                    }
                    msg = recv => msg,
                },
                None => recv.await,
            };
            receiving = None;
            let msg = msg?;
            if serde_json::to_vec(&msg)
                .map(|v| v.len())
                .unwrap_or(usize::MAX)
                > MAX_MCP_MESSAGE_BYTES
            {
                return Err(AgentError::ToolError(format!(
                    "MCP message from server exceeds {MAX_MCP_MESSAGE_BYTES} bytes"
                )));
            }
            if let (Some(method), Some(server_id)) =
                (msg.get("method").and_then(Value::as_str), msg.get("id"))
            {
                // A server request. Answer it, so the server does not wait.
                let reply = if method == "ping" {
                    json!({ "jsonrpc": JSONRPC_VERSION, "id": server_id, "result": {} })
                } else {
                    json!({
                        "jsonrpc": JSONRPC_VERSION,
                        "id": server_id,
                        "error": { "code": -32601, "message": "Method not found" },
                    })
                };
                outgoing.push_back(reply);
            }
            // The server could not read the id of the request. One request is open at a time, so
            // this is its answer.
            let has = |name: &str| msg.get(name).is_some_and(|value| !value.is_null());
            if !has("method") && !has("id") && has("error") {
                break msg;
            }
            let answered = msg.get("id").and_then(Value::as_u64);
            let answered = answered.filter(|_| msg.get("method").is_none());
            let is_answer = answered.is_some_and(|id| self.is_answer(id));
            if answered == Some(id) {
                break msg;
            }
            if msg.get("method").is_some() && msg.get("id").is_none() {
                notifications += 1;
            } else if !is_answer {
                skipped += 1;
            }
            if skipped >= MAX_MCP_UNRELATED || notifications >= MAX_MCP_NOTIFICATIONS {
                return Err(AgentError::InvalidRequest(
                    "MCP: too many unrelated messages".into(),
                ));
            }
        };

        if response.get("jsonrpc").and_then(Value::as_str) != Some(JSONRPC_VERSION) {
            return Err(AgentError::InvalidRequest(format!(
                "MCP response missing jsonrpc=\"{JSONRPC_VERSION}\""
            )));
        }
        // Some servers send `"error": null` with a result.
        if let Some(err) = response.get("error").filter(|e| !e.is_null()) {
            let message = err
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("<no message>");
            let code = err.get("code").and_then(Value::as_i64).unwrap_or(0);
            return Err(AgentError::ToolError(format!(
                "MCP error {code} on {method}: {message}"
            )));
        }

        response
            .get("result")
            .cloned()
            .ok_or_else(|| AgentError::MalformedLLMResponse(format!("{method} missing result")))
    }

    /// Send a JSON-RPC notification (no `id`, no reply expected).
    async fn notify(&self, method: &str, params: Value) -> AgentResult<()> {
        self.transport
            .send(json!({ "jsonrpc": JSONRPC_VERSION, "method": method, "params": params }))
            .await
    }

    /// Negotiate protocol version + capabilities with the server.
    ///
    /// Returns the protocol version the server selected (typically
    /// `MCP_PROTOCOL_VERSION`, but a polite server may downgrade).
    /// The client does not check it, because `tools/list` and `tools/call` are equal in all
    /// versions so far. Compare it yourself when you need one version.
    pub async fn initialize(&self) -> AgentResult<String> {
        let params = json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": { "tools": {} },
            "clientInfo": { "name": "agentkit", "version": env!("CARGO_PKG_VERSION") },
        });
        let result = self.request("initialize", params).await?;
        let version = result
            .get("protocolVersion")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| {
                AgentError::MalformedLLMResponse(
                    "initialize result missing protocolVersion".to_string(),
                )
            })?;
        self.notify("notifications/initialized", json!({})).await?;
        Ok(version)
    }

    /// Fetch the server's tool catalog, following `nextCursor` pages.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::InvalidRequest`] when the server gives more than
    /// [`MAX_MCP_TOOL_PAGES`] pages, more than [`MAX_MCP_TOOLS`] tools, a tool
    /// entry larger than [`MAX_MCP_TOOL_BYTES`], or more than
    /// [`MAX_MCP_TOOL_LIST_BYTES`] of tool entries in all (#598).
    pub async fn list_tools(&self) -> AgentResult<Vec<McpTool>> {
        let mut all: Vec<McpTool> = Vec::new();
        let mut total_bytes = 0usize;
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_MCP_TOOL_PAGES {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let mut result = self.request("tools/list", params).await?;
            let tools = match result.get_mut("tools") {
                Some(Value::Array(tools)) => std::mem::take(tools),
                Some(_) => {
                    return Err(AgentError::MalformedLLMResponse(
                        "tools/list: bad tool entry: tools is not an array".to_string(),
                    ))
                }
                None => {
                    return Err(AgentError::MalformedLLMResponse(
                        "tools/list missing tools array".to_string(),
                    ))
                }
            };
            if all.len() + tools.len() > MAX_MCP_TOOLS {
                return Err(AgentError::InvalidRequest(format!(
                    "MCP: more than {MAX_MCP_TOOLS} tools"
                )));
            }
            for entry in tools {
                let bytes = serde_json::to_vec(&entry).map_or(usize::MAX, |v| v.len());
                if bytes > MAX_MCP_TOOL_BYTES {
                    return Err(AgentError::InvalidRequest(format!(
                        "MCP: a tool entry is larger than {MAX_MCP_TOOL_BYTES} bytes"
                    )));
                }
                total_bytes += bytes;
                if total_bytes > MAX_MCP_TOOL_LIST_BYTES {
                    return Err(AgentError::InvalidRequest(format!(
                        "MCP: the tool list is larger than {MAX_MCP_TOOL_LIST_BYTES} bytes"
                    )));
                }
                let tool: McpTool = serde_json::from_value(entry).map_err(|e| {
                    AgentError::MalformedLLMResponse(format!("tools/list: bad tool entry: {e}"))
                })?;
                all.push(tool);
            }
            match result.get("nextCursor").and_then(Value::as_str) {
                Some(c) => cursor = Some(c.to_owned()),
                None => return Ok(all),
            }
        }
        Err(AgentError::InvalidRequest("MCP: too many pages".into()))
    }

    /// Invoke a tool by name with `arguments` as the input payload.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> AgentResult<McpToolCallResult> {
        let result = self
            .request(
                "tools/call",
                json!({ "name": name, "arguments": arguments }),
            )
            .await?;
        serde_json::from_value(result)
            .map_err(|e| AgentError::MalformedLLMResponse(format!("tools/call: bad result: {e}")))
    }
}

// HANDWRITE-END

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::Mutex as StdMutex;

    /// Scripted in-memory transport. Each `send()` records the
    /// envelope it observed; each `recv()` returns the next canned
    /// response. Lets tests drive the full JSON-RPC roundtrip
    /// without spawning a child process.
    /// A server that answers the newest open request first. `recv` yields
    /// once before it answers, so another task can run in between.
    struct NewestFirstTransport {
        open: StdMutex<Vec<Value>>,
    }

    #[async_trait]
    impl McpTransport for NewestFirstTransport {
        async fn send(&self, message: Value) -> AgentResult<()> {
            self.open.lock().unwrap().push(message["id"].clone());
            Ok(())
        }

        async fn recv(&self) -> AgentResult<Value> {
            tokio::task::yield_now().await;
            let id = self.open.lock().unwrap().pop().expect("a request is open");
            Ok(json!({ "jsonrpc": JSONRPC_VERSION, "id": id, "result": id }))
        }
    }

    /// Two tasks that share one client each get their own response. Without
    /// one lock across send and recv, each task read and dropped the other's
    /// response, and both waited forever (#599).
    #[tokio::test(flavor = "current_thread")]
    async fn two_tasks_that_share_a_client_get_their_own_responses() {
        let client = McpClient::new(NewestFirstTransport {
            open: StdMutex::new(Vec::new()),
        });
        // Poll `a` before `b` in each round. `tokio::join!` changes the order.
        // With the lock, `a` ends first, and the round in which `b` ends is
        // the last one.
        let mut a = std::pin::pin!(client.request("a", json!({})));
        let mut b = std::pin::pin!(client.request("b", json!({})));
        let mut ra = None;
        let both = std::future::poll_fn(|cx| {
            use std::future::Future as _;
            if ra.is_none() {
                if let std::task::Poll::Ready(r) = a.as_mut().poll(cx) {
                    ra = Some(r);
                }
            }
            b.as_mut().poll(cx).map(|rb| (ra.take(), rb))
        });
        let (ra, b) = tokio::time::timeout(std::time::Duration::from_secs(5), both)
            .await
            .expect("the requests hang");
        assert_eq!(ra.expect("a ends first").unwrap(), json!(1));
        assert_eq!(b.unwrap(), json!(2));
    }

    struct ScriptedTransport {
        sent: Arc<StdMutex<Vec<Value>>>,
        responses: StdMutex<VecDeque<Value>>,
    }

    impl ScriptedTransport {
        fn new(responses: Vec<Value>) -> Self {
            Self {
                sent: Arc::new(StdMutex::new(Vec::new())),
                responses: StdMutex::new(VecDeque::from(responses)),
            }
        }

        /// A handle to the `sent` log that stays valid after the
        /// transport moves into `McpClient::new`.
        fn sent_handle(&self) -> Arc<StdMutex<Vec<Value>>> {
            Arc::clone(&self.sent)
        }
    }

    #[async_trait]
    impl McpTransport for ScriptedTransport {
        async fn send(&self, message: Value) -> AgentResult<()> {
            self.sent.lock().unwrap().push(message);
            Ok(())
        }

        async fn recv(&self) -> AgentResult<Value> {
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| AgentError::ConfigError("script exhausted".into()))
        }
    }

    fn ok_response(id: u64, result: Value) -> Value {
        json!({ "jsonrpc": JSONRPC_VERSION, "id": id, "result": result })
    }

    /// A server request in flight gets a reply (a ping gets an empty result,
    /// any other method gets -32601), and the client then keeps waiting for
    /// its own response.
    #[tokio::test(flavor = "current_thread")]
    async fn server_requests_get_a_reply_while_a_request_is_in_flight() {
        let transport = ScriptedTransport::new(vec![
            json!({ "jsonrpc": JSONRPC_VERSION, "id": "s1", "method": "ping" }),
            json!({ "jsonrpc": JSONRPC_VERSION, "id": "s2", "method": "roots/list" }),
            json!({ "jsonrpc": JSONRPC_VERSION, "method": "notifications/message" }),
            ok_response(1, json!({ "ok": true })),
        ]);
        let sent = transport.sent_handle();
        let client = McpClient::new(transport);
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            client.request("tools/call", json!({})),
        )
        .await
        .expect("the request hangs")
        .unwrap();
        assert_eq!(result, json!({ "ok": true }));
        let sent = sent.lock().unwrap();
        assert_eq!(sent.len(), 3);
        assert_eq!(
            sent[1],
            json!({ "jsonrpc": JSONRPC_VERSION, "id": "s1", "result": {} })
        );
        assert_eq!(sent[2]["id"], json!("s2"));
        assert_eq!(sent[2]["error"]["code"], json!(-32601));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn initialize_list_call_drives_full_handshake() {
        let transport = ScriptedTransport::new(vec![
            ok_response(1, json!({ "protocolVersion": MCP_PROTOCOL_VERSION })),
            ok_response(
                2,
                json!({
                    "tools": [
                        {
                            "name": "echo",
                            "description": "echo the input back",
                            "inputSchema": { "type": "object" }
                        }
                    ]
                }),
            ),
            ok_response(
                3,
                json!({
                    "content": [{ "type": "text", "text": "hello" }],
                    "isError": false
                }),
            ),
        ]);

        let client = McpClient::new(transport);

        let version = client.initialize().await.unwrap();
        assert_eq!(version, MCP_PROTOCOL_VERSION);

        let tools = client.list_tools().await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo");
        assert_eq!(tools[0].description.as_deref(), Some("echo the input back"));

        let result = client
            .call_tool("echo", json!({ "msg": "hello" }))
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(result.content.len(), 1);
        assert_eq!(result.content[0]["text"], "hello");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn jsonrpc_error_response_is_mapped_to_agent_tool_error() {
        let transport = ScriptedTransport::new(vec![json!({
            "jsonrpc": JSONRPC_VERSION,
            "id": 1,
            "error": { "code": -32601, "message": "method not found" }
        })]);
        let client = McpClient::new(transport);
        let err = client.initialize().await.unwrap_err();
        assert!(
            matches!(&err, AgentError::ToolError(msg)
                if msg.contains("-32601") && msg.contains("method not found")),
            "expected ToolError, got {err:?}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_null_error_next_to_a_result_is_not_an_error() {
        let mut reply = ok_response(1, json!({ "tools": [] }));
        reply["error"] = Value::Null;
        let client = McpClient::new(ScriptedTransport::new(vec![reply]));
        assert_eq!(client.list_tools().await.unwrap(), []);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn response_id_mismatch_is_rejected() {
        // A reply with a wrong id is skipped, so the script runs dry.
        let transport = ScriptedTransport::new(vec![ok_response(
            42,
            json!({ "protocolVersion": MCP_PROTOCOL_VERSION }),
        )]);
        let client = McpClient::new(transport);
        let err = client.initialize().await.unwrap_err();
        assert!(matches!(err, AgentError::ConfigError(_)));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn initialized_notification_sent_after_initialize() {
        let transport = ScriptedTransport::new(vec![ok_response(
            1,
            json!({ "protocolVersion": MCP_PROTOCOL_VERSION }),
        )]);
        let handle = transport.sent_handle();
        let client = McpClient::new(transport);
        client.initialize().await.unwrap();

        let sent = handle.lock().unwrap();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[0]["method"], "initialize");
        assert_eq!(sent[1]["method"], "notifications/initialized");
        assert!(sent[1].get("id").is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn reply_with_other_id_is_skipped() {
        let transport = ScriptedTransport::new(vec![
            ok_response(99, json!({})),
            ok_response(1, json!({ "protocolVersion": MCP_PROTOCOL_VERSION })),
        ]);
        let client = McpClient::new(transport);
        let version = client.initialize().await.unwrap();
        assert_eq!(version, MCP_PROTOCOL_VERSION);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn server_notification_is_skipped() {
        let transport = ScriptedTransport::new(vec![
            json!({ "jsonrpc": "2.0", "method": "notifications/message", "params": {} }),
            ok_response(1, json!({ "protocolVersion": MCP_PROTOCOL_VERSION })),
        ]);
        let client = McpClient::new(transport);
        let version = client.initialize().await.unwrap();
        assert_eq!(version, MCP_PROTOCOL_VERSION);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn list_tools_follows_next_cursor() {
        let transport = ScriptedTransport::new(vec![
            ok_response(1, json!({ "protocolVersion": MCP_PROTOCOL_VERSION })),
            ok_response(
                2,
                json!({ "tools": [ { "name": "a" } ], "nextCursor": "c1" }),
            ),
            ok_response(3, json!({ "tools": [ { "name": "b" } ] })),
        ]);
        let handle = transport.sent_handle();
        let client = McpClient::new(transport);
        client.initialize().await.unwrap();
        let tools = client.list_tools().await.unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);

        // sent[1] is the initialized notification.
        let sent = handle.lock().unwrap();
        assert_eq!(sent[2]["params"], json!({}));
        assert_eq!(sent[3]["params"]["cursor"], "c1");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn too_many_unrelated_messages_is_an_error() {
        let notification =
            json!({ "jsonrpc": "2.0", "method": "notifications/message", "params": {} });
        let transport = ScriptedTransport::new(vec![notification; MAX_MCP_NOTIFICATIONS + 1]);
        let client = McpClient::new(transport);
        let err = client.initialize().await.unwrap_err();
        assert!(matches!(err, AgentError::InvalidRequest(_)));
    }

    /// A server can send many log lines during one call (#1688).
    #[tokio::test(flavor = "current_thread")]
    async fn a_call_with_many_notifications_gives_its_result() {
        let notification =
            json!({ "jsonrpc": "2.0", "method": "notifications/message", "params": {} });
        let mut messages = vec![notification; 5000];
        messages.push(ok_response(1, json!({ "content": [], "isError": false })));
        let client = McpClient::new(ScriptedTransport::new(messages));
        let result = client.call_tool("build", json!({})).await.unwrap();
        assert!(!result.is_error);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn list_tools_parses_minimal_entry_without_description() {
        let transport = ScriptedTransport::new(vec![
            ok_response(1, json!({ "protocolVersion": MCP_PROTOCOL_VERSION })),
            ok_response(2, json!({ "tools": [ { "name": "ping" } ] })),
        ]);
        let client = McpClient::new(transport);
        client.initialize().await.unwrap();
        let tools = client.list_tools().await.unwrap();
        assert_eq!(tools[0].name, "ping");
        assert!(tools[0].description.is_none());
        assert_eq!(tools[0].input_schema, json!({ "type": "object" }));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn round_trip_preserves_mcp_tool_call_result_serde() {
        let result = McpToolCallResult {
            content: vec![json!({ "type": "text", "text": "ok" })],
            is_error: true,
        };
        let s = serde_json::to_string(&result).unwrap();
        assert!(s.contains("\"isError\":true"));
        let back: McpToolCallResult = serde_json::from_str(&s).unwrap();
        assert_eq!(back, result);
    }

    /// A transport that accepts `sends_left` sends, then fails each send.
    struct SendsThenFails {
        sends_left: StdMutex<usize>,
        responses: StdMutex<VecDeque<Value>>,
    }

    #[async_trait]
    impl McpTransport for SendsThenFails {
        async fn send(&self, _message: Value) -> AgentResult<()> {
            let mut left = self.sends_left.lock().unwrap();
            if *left == 0 {
                return Err(AgentError::ConfigError("pipe closed".into()));
            }
            *left -= 1;
            Ok(())
        }

        async fn recv(&self) -> AgentResult<Value> {
            Ok(self.responses.lock().unwrap().pop_front().unwrap())
        }
    }

    fn sends_then_fails(sends: usize, responses: Vec<Value>) -> McpClient {
        McpClient::new(SendsThenFails {
            sends_left: StdMutex::new(sends),
            responses: StdMutex::new(VecDeque::from(responses)),
        })
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_reply_to_a_server_request_is_an_error() {
        let client = sends_then_fails(
            1,
            vec![json!({ "jsonrpc": JSONRPC_VERSION, "id": "s1", "method": "ping" })],
        );
        let err = client.request("tools/list", json!({})).await.unwrap_err();
        assert!(matches!(err, AgentError::ConfigError(m) if m == "pipe closed"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_initialized_notification_is_an_error() {
        let client = sends_then_fails(
            1,
            vec![ok_response(
                1,
                json!({ "protocolVersion": MCP_PROTOCOL_VERSION }),
            )],
        );
        let err = client.initialize().await.unwrap_err();
        assert!(matches!(err, AgentError::ConfigError(m) if m == "pipe closed"));
    }
}
