//! Coverage tests for `agentkit_tools`: the stdio transport, the MCP client
//! and the stdio server, through the public API only. Each test asserts an
//! exact value or an exact error text. Local child processes and in-memory
//! pipes only; no network and no key.

use std::collections::VecDeque;
use std::sync::Mutex as StdMutex;

use agent::{AgentError, AgentResult};
use agentkit_tools::{
    serve_stdio, spawn_stdio_client, spawn_stdio_command, McpClient, McpServer, McpTransport,
    StdioTransport, JSONRPC_VERSION,
};
use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt as _;

/// A transport that returns scripted replies in order and records nothing.
struct ScriptedTransport {
    responses: StdMutex<VecDeque<Value>>,
}

impl ScriptedTransport {
    fn new(responses: Vec<Value>) -> Self {
        Self {
            responses: StdMutex::new(responses.into()),
        }
    }
}

#[async_trait]
impl McpTransport for ScriptedTransport {
    async fn send(&self, _message: Value) -> AgentResult<()> {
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

#[tokio::test(flavor = "current_thread")]
async fn spawn_stdio_client_round_trips_through_cat() {
    let (transport, mut child) = spawn_stdio_client("cat", &[]).unwrap();

    transport.send(json!({ "a": 1 })).await.unwrap();
    assert_eq!(transport.recv().await.unwrap(), json!({ "a": 1 }));

    child.kill().await.unwrap();
}

/// A shell child that prints one JSON line about its environment.
const PRINT_ENV: &str = r#"printf '{"cargo":"%s","home":"%s","stderr":"%s"}\n' "${CARGO_MANIFEST_DIR-unset}" "${HOME:+set}" "$(echo noise >&2; echo ok)""#;

#[tokio::test(flavor = "current_thread")]
async fn spawn_stdio_client_gives_only_the_default_env() {
    // cargo sets CARGO_MANIFEST_DIR for this test process; the child must not see it.
    assert!(std::env::var_os("CARGO_MANIFEST_DIR").is_some());
    let (transport, mut child) = spawn_stdio_client("sh", &["-c", PRINT_ENV]).unwrap();
    assert_eq!(
        transport.recv().await.unwrap(),
        json!({ "cargo": "unset", "home": "set", "stderr": "ok" })
    );
    assert!(child.stderr.is_none());
    child.wait().await.unwrap();
    assert!(agentkit_tools::DEFAULT_CHILD_ENV.contains(&"HOME"));
}

#[tokio::test(flavor = "current_thread")]
async fn spawn_stdio_command_keeps_the_callers_env_and_stderr() {
    let mut cmd = tokio::process::Command::new("sh");
    cmd.args(["-c", PRINT_ENV])
        .env_clear()
        .env("CARGO_MANIFEST_DIR", "given")
        .stderr(std::process::Stdio::piped());
    let (transport, mut child) = spawn_stdio_command(cmd).unwrap();
    assert_eq!(
        transport.recv().await.unwrap(),
        json!({ "cargo": "given", "home": "", "stderr": "ok" })
    );
    let mut err = String::new();
    tokio::io::AsyncReadExt::read_to_string(child.stderr.as_mut().unwrap(), &mut err)
        .await
        .unwrap();
    assert_eq!(err, "noise\n");
    child.wait().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn spawn_stdio_command_missing_program_errors() {
    let cmd = tokio::process::Command::new("agentkit-no-such-command-xyz");
    match spawn_stdio_command(cmd) {
        Err(AgentError::ConfigError(m)) => assert!(
            m.starts_with("MCP stdio: cannot start agentkit-no-such-command-xyz: "),
            "{m}"
        ),
        Err(other) => panic!("expected config error, got {other:?}"),
        Ok(_) => panic!("a missing command must not start"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn spawn_stdio_client_missing_command_errors() {
    match spawn_stdio_client("agentkit-no-such-command-xyz", &[]) {
        Err(AgentError::ConfigError(m)) => assert!(
            m.starts_with("MCP stdio: cannot start agentkit-no-such-command-xyz: "),
            "{m}"
        ),
        Err(other) => panic!("expected config error, got {other:?}"),
        Ok(_) => panic!("a missing command must not start"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn serve_stdio_returns_error_on_invalid_json() {
    let (mut in_w, in_r) = tokio::io::duplex(4096);
    let (out_w, _out_r) = tokio::io::duplex(4096);
    in_w.write_all(b"not json\n").await.unwrap();
    drop(in_w);

    let err = serve_stdio(&McpServer::new("agentkit", "1.0.0"), in_r, out_w)
        .await
        .unwrap_err();
    match err {
        AgentError::MalformedLLMResponse(m) => {
            assert!(m.starts_with("MCP stdio: invalid JSON: "), "{m}")
        }
        other => panic!("expected malformed response, got {other:?}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn send_to_closed_peer_is_a_config_error() {
    let (_in_w, in_r) = tokio::io::duplex(4096);
    let (out_w, out_r) = tokio::io::duplex(4096);
    drop(out_r);
    let t = StdioTransport::new(in_r, out_w);

    let err = t.send(json!({ "x": 1 })).await.unwrap_err();
    match err {
        AgentError::ConfigError(m) => assert!(m.starts_with("MCP stdio: "), "{m}"),
        other => panic!("expected config error, got {other:?}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn list_tools_bad_entry_is_malformed_response() {
    let transport = ScriptedTransport::new(vec![json!({
        "jsonrpc": JSONRPC_VERSION,
        "id": 1,
        "result": { "tools": [ { "description": "no name" } ] }
    })]);
    let client = McpClient::new(transport);

    let err = client.list_tools().await.unwrap_err();
    match err {
        AgentError::MalformedLLMResponse(m) => {
            assert!(m.starts_with("tools/list: bad tool entry: "), "{m}")
        }
        other => panic!("expected malformed response, got {other:?}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn list_tools_stops_after_100_pages() {
    // Every page names a next cursor, so the client must stop at the limit.
    let responses: Vec<Value> = (1..=100u64)
        .map(|n| {
            json!({
                "jsonrpc": JSONRPC_VERSION,
                "id": n,
                "result": { "tools": [], "nextCursor": "c" }
            })
        })
        .collect();
    let client = McpClient::new(ScriptedTransport::new(responses));

    match client.list_tools().await {
        Err(AgentError::InvalidRequest(m)) => assert_eq!(m, "MCP: too many pages"),
        Err(other) => panic!("expected invalid request, got {other:?}"),
        Ok(tools) => panic!("expected the page limit to stop the list, got {tools:?}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn list_tools_without_tools_array_is_malformed_response() {
    let transport = ScriptedTransport::new(vec![json!({
        "jsonrpc": JSONRPC_VERSION,
        "id": 1,
        "result": {}
    })]);
    let client = McpClient::new(transport);

    let result = client.list_tools().await;
    assert!(
        matches!(&result, Err(AgentError::MalformedLLMResponse(m)) if m == "tools/list missing tools array"),
        "{result:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn list_tools_follows_a_cursor_to_the_last_page() {
    let tool = |name: &str| json!({ "name": name, "inputSchema": { "type": "object" } });
    let transport = ScriptedTransport::new(vec![
        json!({
            "jsonrpc": JSONRPC_VERSION,
            "id": 1,
            "result": { "tools": [tool("a")], "nextCursor": "c" }
        }),
        json!({
            "jsonrpc": JSONRPC_VERSION,
            "id": 2,
            "result": { "tools": [tool("b")] }
        }),
    ]);
    let client = McpClient::new(transport);

    let names: Vec<String> = client
        .list_tools()
        .await
        .unwrap()
        .into_iter()
        .map(|t| t.name)
        .collect();
    assert_eq!(names, ["a", "b"]);
}
