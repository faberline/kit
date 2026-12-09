//! Newline-delimited JSON over stdio for the MCP client and server (#149).
//!
//! One JSON-RPC message is one line: the JSON text has no embedded newline,
//! and each message ends with `\n`. [`StdioTransport`] plugs into
//! [`crate::mcp_client::McpClient`]; [`serve_stdio`] drives an
//! [`crate::mcp_server::McpServer`] over any reader and writer pair.

use std::process::Stdio;

use agent::{AgentError, AgentResult};
use async_trait::async_trait;
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;

use crate::mcp_client::{McpTransport, MAX_MCP_MESSAGE_BYTES};
use crate::mcp_server::McpServer;

/// A line-based MCP transport over any async reader and writer.
///
/// [`McpTransport::recv`] reads at most `max_line_bytes` bytes of one line
/// (default [`MAX_MCP_MESSAGE_BYTES`]), not counting the newline. A longer
/// line is an error, and the transport then refuses every later `recv`,
/// because the rest of that line is still unread.
pub struct StdioTransport {
    reader: Mutex<BufReader<Box<dyn AsyncRead + Unpin + Send>>>,
    writer: Mutex<Box<dyn AsyncWrite + Unpin + Send>>,
    max_line_bytes: usize,
    overflowed: AtomicBool,
}

impl StdioTransport {
    /// Build a transport that reads messages from `reader` and writes them to `writer`.
    pub fn new<R, W>(reader: R, writer: W) -> Self
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let reader: Box<dyn AsyncRead + Unpin + Send> = Box::new(reader);
        let writer: Box<dyn AsyncWrite + Unpin + Send> = Box::new(writer);
        Self {
            reader: Mutex::new(BufReader::new(reader)),
            writer: Mutex::new(writer),
            max_line_bytes: MAX_MCP_MESSAGE_BYTES,
            overflowed: AtomicBool::new(false),
        }
    }

    /// Set the largest line that `recv` accepts, in bytes, without the newline.
    pub fn with_max_line_bytes(mut self, max: usize) -> Self {
        self.max_line_bytes = max;
        self
    }

    fn too_long(&self) -> AgentError {
        AgentError::ConfigError(format!(
            "MCP stdio: line exceeds {} bytes",
            self.max_line_bytes
        ))
    }
}

/// Map an I/O failure on the pipe to the crate's transport error.
fn io_err(e: std::io::Error) -> AgentError {
    AgentError::ConfigError(format!("MCP stdio: {e}"))
}

/// The error text that [`StdioTransport::recv`] returns at EOF.
const CLOSED: &str = "MCP stdio: closed";

#[async_trait]
impl McpTransport for StdioTransport {
    async fn send(&self, message: Value) -> AgentResult<()> {
        let line = message.to_string();
        let mut writer = self.writer.lock().await;
        writer.write_all(line.as_bytes()).await.map_err(io_err)?;
        writer.write_all(b"\n").await.map_err(io_err)?;
        writer.flush().await.map_err(io_err)?;
        Ok(())
    }

    async fn recv(&self) -> AgentResult<Value> {
        let mut reader = self.reader.lock().await;
        loop {
            if self.overflowed.load(Ordering::SeqCst) {
                return Err(self.too_long());
            }
            // Read one byte more than the limit: a line of exactly the limit
            // then still ends with its newline.
            let mut bytes = Vec::new();
            let read = (&mut *reader)
                .take(self.max_line_bytes as u64 + 1)
                .read_until(b'\n', &mut bytes)
                .await
                .map_err(io_err)?;
            if read == 0 {
                return Err(AgentError::ConfigError(CLOSED.into()));
            }
            if bytes.last() == Some(&b'\n') {
                bytes.pop();
            } else if bytes.len() > self.max_line_bytes {
                self.overflowed.store(true, Ordering::SeqCst);
                return Err(self.too_long());
            }
            let line = String::from_utf8(bytes).map_err(|_| {
                io_err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "stream did not contain valid UTF-8",
                ))
            })?;
            let text = line.trim();
            if text.is_empty() {
                continue;
            }
            return serde_json::from_str::<Value>(text).map_err(|e| {
                AgentError::MalformedLLMResponse(format!("MCP stdio: invalid JSON: {e}"))
            });
        }
    }
}

/// Serve MCP requests from `reader` and write the replies to `writer`, one
/// line each, until `reader` reaches EOF.
pub async fn serve_stdio<R, W>(server: &McpServer, reader: R, writer: W) -> AgentResult<()>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let transport = StdioTransport::new(reader, writer);
    loop {
        let message = match transport.recv().await {
            Ok(message) => message,
            Err(AgentError::ConfigError(m)) if m == CLOSED => return Ok(()),
            Err(e) => return Err(e),
        };
        if let Some(reply) = server.handle_message(message).await {
            transport.send(reply).await?;
        }
    }
}

/// Error for a child pipe that `Stdio::piped()` did not give.
fn missing_pipe(which: &str) -> AgentError {
    AgentError::ConfigError(format!("MCP stdio: no {which} pipe"))
}

/// The host environment variables that [`spawn_stdio_client`] gives the child.
/// Every other variable, such as an API key, stays in this process (#597).
pub const DEFAULT_CHILD_ENV: &[&str] = &[
    "PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR",
];

/// Start `command` with piped stdin and stdout and return a client transport
/// on those pipes, with the child process.
///
/// The child starts with an empty environment plus the host values of
/// [`DEFAULT_CHILD_ENV`], and its stderr goes to the null device, so a
/// third-party server binary does not get the secrets of this process. To set
/// the environment or stderr yourself, use [`spawn_stdio_command`].
///
/// # Errors
///
/// Returns [`AgentError::ConfigError`] when the command cannot start.
pub fn spawn_stdio_client(
    command: &str,
    args: &[&str],
) -> AgentResult<(StdioTransport, tokio::process::Child)> {
    let mut cmd = tokio::process::Command::new(command);
    cmd.args(args).env_clear().stderr(Stdio::null());
    for name in DEFAULT_CHILD_ENV {
        if let Some(value) = std::env::var_os(name) {
            cmd.env(name, value);
        }
    }
    spawn_stdio_command(cmd)
}

/// Start `command` with piped stdin and stdout and return a client transport
/// on those pipes, with the child process. The caller sets the program, the
/// arguments, the environment and stderr; this function does not change them.
/// The child is killed when the returned `Child` is dropped.
///
/// # Errors
///
/// Returns [`AgentError::ConfigError`] when the command cannot start.
pub fn spawn_stdio_command(
    mut command: tokio::process::Command,
) -> AgentResult<(StdioTransport, tokio::process::Child)> {
    let program = command
        .as_std()
        .get_program()
        .to_string_lossy()
        .into_owned();
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| AgentError::ConfigError(format!("MCP stdio: cannot start {program}: {e}")))?;
    let stdin = child.stdin.take().ok_or(missing_pipe("stdin"))?;
    let stdout = child.stdout.take().ok_or(missing_pipe("stdout"))?;
    Ok((StdioTransport::new(stdout, stdin), child))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp_client::{McpClient, McpTool, McpToolCallResult, MCP_PROTOCOL_VERSION};
    use serde_json::json;
    use std::sync::Arc;

    fn echo_tool() -> McpTool {
        McpTool {
            name: "echo".into(),
            description: Some("echo args verbatim".into()),
            input_schema: json!({ "type": "object" }),
        }
    }

    fn echo_server() -> McpServer {
        let mut server = McpServer::new("agentkit", "1.0.0");
        server.register_fn(echo_tool(), |args| async move {
            Ok(McpToolCallResult {
                content: vec![json!({ "type": "text", "text": args["msg"].clone() })],
                is_error: false,
            })
        });
        server
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stdio_round_trip_client_server() {
        let (c_to_s_w, c_to_s_r) = tokio::io::duplex(4096);
        let (s_to_c_w, s_to_c_r) = tokio::io::duplex(4096);
        let server = Arc::new(echo_server());
        let server_task = {
            let server = Arc::clone(&server);
            tokio::spawn(async move { serve_stdio(&server, c_to_s_r, s_to_c_w).await })
        };

        let client = McpClient::new(StdioTransport::new(s_to_c_r, c_to_s_w));

        let v = client.initialize().await.unwrap();
        assert_eq!(v, MCP_PROTOCOL_VERSION);

        let tools = client.list_tools().await.unwrap();
        assert_eq!(tools[0].name, "echo");

        let r = client
            .call_tool("echo", json!({ "msg": "yo" }))
            .await
            .unwrap();
        assert_eq!(r.content[0]["text"], "yo");

        // The client still holds the writer, so the server has not reached
        // EOF yet; the task is left running and dropped with the runtime.
        drop(server_task);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recv_skips_blank_lines() {
        let (mut w, r) = tokio::io::duplex(4096);
        let (sink_w, _sink_r) = tokio::io::duplex(4096);
        use tokio::io::AsyncWriteExt as _;
        w.write_all(b"\n  \n{\"a\":1}\n").await.unwrap();
        let t = StdioTransport::new(r, sink_w);
        let v = t.recv().await.unwrap();
        assert_eq!(v, json!({ "a": 1 }));
    }

    /// A line above the limit is an error before the rest of the input is
    /// read. Later calls give the same error.
    #[tokio::test(flavor = "current_thread")]
    async fn recv_refuses_a_line_above_the_limit() {
        use tokio::io::AsyncWriteExt as _;
        // The pipe holds 64 bytes. The writer can finish only if the reader
        // reads the whole line.
        let (mut w, r) = tokio::io::duplex(64);
        let (sink_w, _sink_r) = tokio::io::duplex(64);
        let writer = tokio::spawn(async move { w.write_all(&[b'x'; 1 << 20]).await });
        let t = StdioTransport::new(r, sink_w).with_max_line_bytes(16);
        for _ in 0..2 {
            let result = t.recv().await;
            assert!(
                matches!(&result, Err(AgentError::ConfigError(m))
                    if m == "MCP stdio: line exceeds 16 bytes"),
                "expected the size error, got {result:?}"
            );
        }
        assert!(!writer.is_finished());
        writer.abort();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recv_accepts_a_line_of_exactly_the_limit() {
        use tokio::io::AsyncWriteExt as _;
        let (mut w, r) = tokio::io::duplex(4096);
        let (sink_w, _sink_r) = tokio::io::duplex(4096);
        // 9 bytes of JSON, then a second line.
        w.write_all(b"{\"a\":123}\n{\"b\":2}\r\n").await.unwrap();
        let t = StdioTransport::new(r, sink_w).with_max_line_bytes(9);
        assert_eq!(t.recv().await.unwrap(), json!({ "a": 123 }));
        assert_eq!(t.recv().await.unwrap(), json!({ "b": 2 }));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recv_invalid_utf8_is_an_error() {
        use tokio::io::AsyncWriteExt as _;
        let (mut w, r) = tokio::io::duplex(4096);
        let (sink_w, _sink_r) = tokio::io::duplex(4096);
        w.write_all(b"\xff\n").await.unwrap();
        let t = StdioTransport::new(r, sink_w);
        let result = t.recv().await;
        assert!(
            matches!(&result, Err(AgentError::ConfigError(m))
                if m == "MCP stdio: stream did not contain valid UTF-8"),
            "expected the UTF-8 error, got {result:?}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recv_at_eof_is_an_error() {
        let (w, r) = tokio::io::duplex(4096);
        let (sink_w, _sink_r) = tokio::io::duplex(4096);
        drop(w);
        let t = StdioTransport::new(r, sink_w);
        let result = t.recv().await;
        assert!(
            matches!(&result, Err(AgentError::ConfigError(m)) if m == "MCP stdio: closed"),
            "expected closed error, got {result:?}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recv_invalid_json_is_an_error() {
        let (mut w, r) = tokio::io::duplex(4096);
        let (sink_w, _sink_r) = tokio::io::duplex(4096);
        use tokio::io::AsyncWriteExt as _;
        w.write_all(b"not json\n").await.unwrap();
        let t = StdioTransport::new(r, sink_w);
        assert!(matches!(
            t.recv().await,
            Err(AgentError::MalformedLLMResponse(_))
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn send_writes_one_line() {
        use tokio::io::AsyncReadExt as _;
        let (_in_w, in_r) = tokio::io::duplex(4096);
        let (out_w, mut out_r) = tokio::io::duplex(4096);
        let t = StdioTransport::new(in_r, out_w);
        t.send(json!({ "x": 1 })).await.unwrap();
        drop(t);
        let mut out = String::new();
        out_r.read_to_string(&mut out).await.unwrap();
        assert_eq!(out, "{\"x\":1}\n");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn serve_stdio_ignores_notifications() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let server = echo_server();
        let (mut in_w, in_r) = tokio::io::duplex(4096);
        let (out_w, mut out_r) = tokio::io::duplex(4096);
        in_w.write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
            .await
            .unwrap();
        drop(in_w);
        serve_stdio(&server, in_r, out_w).await.unwrap();
        let mut out = String::new();
        out_r.read_to_string(&mut out).await.unwrap();
        assert!(
            out.is_empty(),
            "a notification must get no reply, got {out:?}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn serve_stdio_returns_a_read_error() {
        use tokio::io::AsyncWriteExt as _;
        let server = echo_server();
        let (mut in_w, in_r) = tokio::io::duplex(4096);
        let (out_w, _out_r) = tokio::io::duplex(4096);
        in_w.write_all(b"\xff\n").await.unwrap();
        drop(in_w);
        let result = serve_stdio(&server, in_r, out_w).await;
        assert!(
            matches!(&result, Err(AgentError::ConfigError(m))
                if m == "MCP stdio: stream did not contain valid UTF-8"),
            "expected the UTF-8 error, got {result:?}"
        );
    }

    #[test]
    fn io_err_prefixes_message() {
        assert_eq!(
            io_err(std::io::Error::other("boom")).to_string(),
            "Configuration error: MCP stdio: boom"
        );
    }

    #[test]
    fn missing_pipe_names_the_pipe() {
        assert_eq!(
            missing_pipe("stdin").to_string(),
            "Configuration error: MCP stdio: no stdin pipe"
        );
        assert_eq!(
            missing_pipe("stdout").to_string(),
            "Configuration error: MCP stdio: no stdout pipe"
        );
    }
}
