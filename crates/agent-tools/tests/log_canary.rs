//! The MCP server does not log the arguments of a tool or the text of its error.
//!
//! This is a standalone test binary with one test, so that no other test of the process can
//! turn a callsite off before the subscriber is there.

use std::sync::{Arc, Mutex};

use agent::AgentError;
use agentkit_tools::{McpServer, McpTool};
use serde_json::{json, Value};

const CANARY: &str = "canary-9f3c";

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn the_mcp_server_logs_no_arguments_and_no_error() {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing_subscriber::filter::LevelFilter::TRACE)
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _default = tracing_subscriber::util::SubscriberInitExt::set_default(subscriber);

    let mut server = McpServer::new("n", "1");
    let tool = McpTool::new("deploy", json!({"type": "object"}));
    let fail = |args: Value| async move { Err(AgentError::ToolError(args.to_string())) };
    server.register_fn(tool, fail);
    let call = json!({"name": "deploy", "arguments": {"token": CANARY}});
    let request = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call});
    let reply = server.handle_request(request).await;
    assert!(reply["error"].is_object(), "{reply}");

    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(
        !text.contains(CANARY) && !reply.to_string().contains(CANARY),
        "{text}"
    );
}
