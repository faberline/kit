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
use crate::mcp_server::{McpServer, ERR_PARSE};

type Reader = BufReader<Box<dyn AsyncRead + Unpin + Send>>;
type Writer = Box<dyn AsyncWrite + Unpin + Send>;

/// A line-based MCP transport over any async reader and writer.
///
/// [`McpTransport::recv`] reads at most `max_line_bytes` bytes of one line
/// (default [`MAX_MCP_MESSAGE_BYTES`]), not counting the newline. A longer
/// line is an error, and the transport then refuses every later `recv`,
/// because the rest of that line is still unread. `send` gives the same error,
/// because the server can wait for a reader and then reads no request.
///
/// `send` and `recv` are cancel safe (#599). When a call is dropped before it
/// ends, `recv` keeps the bytes that it read for the next call, and the next
/// `send` first writes the rest of the earlier line. A line on the pipe is
/// thus never cut or mixed with another line.
pub struct StdioTransport {
    /// The reader and the bytes of a line that is not complete yet.
    reader: Mutex<(Reader, Vec<u8>)>,
    /// The writer and the bytes that are not written yet.
    writer: Mutex<(Writer, Vec<u8>)>,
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
            reader: Mutex::new((BufReader::new(reader), Vec::new())),
            writer: Mutex::new((writer, Vec::new())),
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

/// The error text that [`StdioTransport::recv`] returns for a line that is
/// not UTF-8.
const INVALID_UTF8: &str = "MCP stdio: stream did not contain valid UTF-8";

#[async_trait]
impl McpTransport for StdioTransport {
    async fn send(&self, message: Value) -> AgentResult<()> {
        if self.overflowed.load(Ordering::SeqCst) {
            return Err(self.too_long());
        }
        let mut guard = self.writer.lock().await;
        let (writer, pending) = &mut *guard;
        pending.extend_from_slice(message.to_string().as_bytes());
        pending.push(b'\n');
        // `write` either writes some bytes or none, so a cancel between two
        // writes keeps the rest of the line in `pending`.
        while !pending.is_empty() {
            let n = writer.write(pending).await.map_err(io_err)?;
            if n == 0 {
                return Err(io_err(std::io::ErrorKind::WriteZero.into()));
            }
            pending.drain(..n);
        }
        writer.flush().await.map_err(io_err)?;
        Ok(())
    }

    async fn recv(&self) -> AgentResult<Value> {
        let mut guard = self.reader.lock().await;
        let (reader, partial) = &mut *guard;
        loop {
            if self.overflowed.load(Ordering::SeqCst) {
                return Err(self.too_long());
            }
            // Read one byte more than the limit: a line of exactly the limit
            // then still ends with its newline. `read_until` keeps the bytes
            // that it read in `partial` when the call is cancelled.
            let limit = self.max_line_bytes.saturating_add(1);
            let room = limit.saturating_sub(partial.len()) as u64;
            let read = (&mut *reader)
                .take(room)
                .read_until(b'\n', partial)
                .await
                .map_err(io_err)?;
            if read == 0 && partial.is_empty() {
                return Err(AgentError::ConfigError(CLOSED.into()));
            }
            let mut bytes = std::mem::take(partial);
            if bytes.last() == Some(&b'\n') {
                bytes.pop();
            } else if bytes.len() > self.max_line_bytes {
                self.overflowed.store(true, Ordering::SeqCst);
                return Err(self.too_long());
            }
            let line = String::from_utf8(bytes)
                .map_err(|_| AgentError::ConfigError(INVALID_UTF8.into()))?;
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

/// True when `recv` failed on one line that is not JSON or not UTF-8. The
/// next line can still be read.
fn is_parse_error(e: &AgentError) -> bool {
    match e {
        AgentError::MalformedLLMResponse(_) => true,
        AgentError::ConfigError(m) => m == INVALID_UTF8,
        _ => false,
    }
}

/// The JSON-RPC reply to a line that is not JSON (`-32700`, with `id: null`).
fn parse_error_reply() -> Value {
    serde_json::json!({
        "jsonrpc": crate::mcp_client::JSONRPC_VERSION,
        "id": null,
        "error": { "code": ERR_PARSE, "message": "Parse error" },
    })
}

/// Serve MCP requests from `reader` and write the replies to `writer`, one
/// line each, until `reader` reaches EOF.
///
/// A line that is not JSON or not UTF-8 gets a `-32700` error reply, and the
/// server goes on with the next line (#599). A read error or a line above
/// the limit ends the loop with that error.
pub async fn serve_stdio<R, W>(server: &McpServer, reader: R, writer: W) -> AgentResult<()>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    serve_transport(server, &StdioTransport::new(reader, writer)).await
}

/// The loop of [`serve_stdio`]. It is not generic, so each test of the loop
/// counts for the same code.
async fn serve_transport(server: &McpServer, transport: &StdioTransport) -> AgentResult<()> {
    loop {
        let message = match transport.recv().await {
            Ok(message) => message,
            Err(AgentError::ConfigError(m)) if m == CLOSED => return Ok(()),
            Err(e) if is_parse_error(&e) => {
                transport.send(parse_error_reply()).await?;
                continue;
            }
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

    /// The late responses to dropped calls do not count as unrelated messages (#1699).
    #[tokio::test]
    async fn a_call_after_many_dropped_calls_gets_its_response() {
        let mut server = McpServer::new("s", "1");
        let tool = McpTool::new("id", json!({ "type": "object" }));
        server.register_fn(tool, |args| async move {
            Ok(McpToolCallResult::new(vec![args]))
        });
        let (client, host) = tokio::io::duplex(1024 * 1024);
        let (reader, writer) = tokio::io::split(host);
        let served = tokio::spawn(async move { serve_stdio(&server, reader, writer).await });
        let (reader, writer) = tokio::io::split(client);
        let client = McpClient::new(StdioTransport::new(reader, writer));
        for i in 0..300 {
            // The first poll sends the request. Then the caller drops the call. Without
            // `unconstrained`, the work limit of tokio stops most of the sends, and the test
            // has too few late responses (#1702).
            let call = client.call_tool("id", json!({ "i": i }));
            let mut call = Box::pin(tokio::task::unconstrained(call));
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            let first = std::future::Future::poll(call.as_mut(), &mut context);
            assert!(first.is_pending());
        }
        for i in 300..303 {
            let result = client.call_tool("id", json!({ "i": i })).await.unwrap();
            assert_eq!(result.content, [json!({ "i": i })]);
        }
        drop(client);
        served.await.unwrap().unwrap();
    }

    /// The server writes the large response to a dropped call, and the client sends a large
    /// request. Before, each side waited for the other one (#1697).
    #[tokio::test]
    async fn a_large_request_after_a_dropped_call_with_a_large_response_does_not_hang() {
        let mut server = McpServer::new("s", "1");
        let tool = McpTool::new("size", json!({ "type": "object" }));
        server.register_fn(tool, |args| async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let pad = "x".repeat(args["size"].as_u64().unwrap() as usize);
            let length = args.to_string().len();
            let block = json!({ "type": "text", "text": pad, "length": length });
            Ok(McpToolCallResult::new(vec![block]))
        });
        let (client, host) = tokio::io::duplex(1024);
        let (reader, writer) = tokio::io::split(host);
        let served = tokio::spawn(async move { serve_stdio(&server, reader, writer).await });
        let (reader, writer) = tokio::io::split(client);
        let client = McpClient::new(StdioTransport::new(reader, writer));

        let ms = std::time::Duration::from_millis;
        let dropped = client.call_tool("size", json!({ "size": 50_000 }));
        assert!(tokio::time::timeout(ms(5), dropped).await.is_err());
        // The server now fills the pipe.
        tokio::time::sleep(ms(100)).await;
        let args = json!({ "size": 0, "text": "y".repeat(50_000) });
        let next = client.call_tool("size", args);
        let result = tokio::time::timeout(ms(10_000), next)
            .await
            .expect("no hang");
        assert!(result.unwrap().content[0]["length"].as_u64().unwrap() > 50_000);
        drop(client);
        served.await.unwrap().unwrap();
    }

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

    /// After a line above the limit, a request that does not fit in the pipe does not wait.
    #[tokio::test(flavor = "current_thread")]
    async fn send_fails_after_a_line_above_the_limit() {
        let (mut w, r) = tokio::io::duplex(64);
        let (client_w, _server_r) = tokio::io::duplex(8);
        w.write_all(b"0123456789").await.unwrap();
        let transport = StdioTransport::new(r, client_w).with_max_line_bytes(4);
        assert!(transport.recv().await.is_err());
        let error = transport.send(json!({"a": "long text"})).await.unwrap_err();
        assert!(
            error.to_string().contains("line exceeds 4 bytes"),
            "{error}"
        );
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

    /// A line that is not UTF-8 or not JSON gets a `-32700` reply, and the
    /// next request still gets its reply (#599).
    #[tokio::test(flavor = "current_thread")]
    async fn serve_stdio_answers_a_bad_line_and_goes_on() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let server = echo_server();
        let (mut in_w, in_r) = tokio::io::duplex(4096);
        let (out_w, mut out_r) = tokio::io::duplex(4096);
        in_w.write_all(b"\xff\nnot json\n").await.unwrap();
        in_w.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/list\"}\n")
            .await
            .unwrap();
        drop(in_w);
        serve_stdio(&server, in_r, out_w).await.unwrap();
        let mut out = String::new();
        out_r.read_to_string(&mut out).await.unwrap();
        let replies: Vec<Value> = out
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(replies.len(), 3, "{out}");
        for reply in &replies[..2] {
            assert_eq!(reply["error"]["code"], ERR_PARSE);
            assert_eq!(reply["id"], Value::Null);
        }
        assert_eq!(replies[2]["id"], 7);
        assert!(replies[2]["result"]["tools"].is_array());
    }

    /// A reader that fails on each read.
    struct FailingReader;

    impl AsyncRead for FailingReader {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Err(std::io::Error::other("boom")))
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn serve_stdio_returns_a_read_error() {
        let server = echo_server();
        let (out_w, _out_r) = tokio::io::duplex(4096);
        let result = serve_stdio(&server, FailingReader, out_w).await;
        assert!(matches!(&result, Err(AgentError::ConfigError(m)) if m == "MCP stdio: boom"));
    }

    /// A writer that fails on each write.
    struct FailingWriter;

    impl AsyncWrite for FailingWriter {
        fn poll_write(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &[u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            std::task::Poll::Ready(Err(std::io::Error::other("closed pipe")))
        }

        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }

        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failing_writer_flushes_and_shuts_down() {
        use tokio::io::AsyncWriteExt as _;
        let mut writer = FailingWriter;
        writer.flush().await.unwrap();
        writer.shutdown().await.unwrap();
        assert!(writer.write(b"x").await.is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn serve_stdio_returns_the_write_error_of_a_reply() {
        use tokio::io::AsyncWriteExt as _;
        let server = echo_server();
        let (mut in_w, in_r) = tokio::io::duplex(4096);
        in_w.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}\n")
            .await
            .unwrap();
        let result = serve_stdio(&server, in_r, FailingWriter).await;
        assert!(
            matches!(&result, Err(AgentError::ConfigError(m)) if m == "MCP stdio: closed pipe")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn serve_stdio_returns_the_write_error_of_a_parse_reply() {
        use tokio::io::AsyncWriteExt as _;
        let server = echo_server();
        let (mut in_w, in_r) = tokio::io::duplex(4096);
        in_w.write_all(b"not json\n").await.unwrap();
        let result = serve_stdio(&server, in_r, FailingWriter).await;
        assert!(
            matches!(&result, Err(AgentError::ConfigError(m)) if m == "MCP stdio: closed pipe")
        );
    }

    /// `is_parse_error` is true only for a line that is not JSON or not UTF-8.
    #[test]
    fn only_a_bad_line_is_a_parse_error() {
        assert!(is_parse_error(&AgentError::MalformedLLMResponse(
            "x".into()
        )));
        assert!(is_parse_error(&AgentError::ConfigError(
            INVALID_UTF8.into()
        )));
        assert!(!is_parse_error(&AgentError::ConfigError(CLOSED.into())));
        assert!(!is_parse_error(&AgentError::ToolError("x".into())));
    }

    /// A `recv` that is cancelled in the middle of a line keeps the bytes it
    /// read, so the next `recv` gets the whole line (#599).
    #[tokio::test(flavor = "current_thread")]
    async fn a_cancelled_recv_keeps_the_start_of_the_line() {
        use tokio::io::AsyncWriteExt as _;
        let (mut w, r) = tokio::io::duplex(4096);
        let (sink_w, _sink_r) = tokio::io::duplex(4096);
        let t = StdioTransport::new(r, sink_w);
        w.write_all(b"{\"a\":").await.unwrap();
        let first = tokio::time::timeout(std::time::Duration::from_millis(50), t.recv()).await;
        assert!(first.is_err(), "recv must wait for the newline");
        w.write_all(b"1}\n").await.unwrap();
        assert_eq!(t.recv().await.unwrap(), json!({ "a": 1 }));
    }

    /// At EOF, the start of a line that a cancelled `recv` kept is still
    /// read as the last line.
    #[tokio::test(flavor = "current_thread")]
    async fn a_kept_line_start_is_read_at_eof() {
        use tokio::io::AsyncWriteExt as _;
        let (mut w, r) = tokio::io::duplex(4096);
        let (sink_w, _sink_r) = tokio::io::duplex(4096);
        let t = StdioTransport::new(r, sink_w);
        w.write_all(b"{\"b\":2}").await.unwrap();
        let first = tokio::time::timeout(std::time::Duration::from_millis(50), t.recv()).await;
        assert!(first.is_err(), "recv must wait for the newline or EOF");
        drop(w);
        assert_eq!(t.recv().await.unwrap(), json!({ "b": 2 }));
        let closed = t.recv().await;
        assert!(matches!(&closed, Err(AgentError::ConfigError(m)) if m == CLOSED));
    }

    /// The largest limit does not overflow (#599).
    #[tokio::test(flavor = "current_thread")]
    async fn the_largest_line_limit_does_not_overflow() {
        use tokio::io::AsyncWriteExt as _;
        let (mut w, r) = tokio::io::duplex(4096);
        let (sink_w, _sink_r) = tokio::io::duplex(4096);
        let t = StdioTransport::new(r, sink_w).with_max_line_bytes(usize::MAX);
        w.write_all(b"{\"c\":3}\n").await.unwrap();
        assert_eq!(t.recv().await.unwrap(), json!({ "c": 3 }));
    }

    /// A writer that takes at most `chunk` bytes in each write, and then
    /// only `Pending` after `budget` writes. A budget of 0 bytes per write
    /// gives `Ok(0)`.
    struct SlowWriter {
        out: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
        chunk: usize,
        budget: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl AsyncWrite for SlowWriter {
        fn poll_write(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            buf: &[u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            if self.budget.load(Ordering::SeqCst) == 0 {
                return std::task::Poll::Pending;
            }
            self.budget.fetch_sub(1, Ordering::SeqCst);
            let n = buf.len().min(self.chunk);
            self.out.lock().unwrap().extend_from_slice(&buf[..n]);
            std::task::Poll::Ready(Ok(n))
        }

        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }

        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
    }

    fn slow_transport(
        chunk: usize,
        budget: usize,
    ) -> (
        StdioTransport,
        std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) {
        let (_in_w, in_r) = tokio::io::duplex(4096);
        let out = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let budget = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(budget));
        let writer = SlowWriter {
            out: out.clone(),
            chunk,
            budget: budget.clone(),
        };
        (StdioTransport::new(in_r, writer), out, budget)
    }

    /// A `send` that is cancelled in the middle of a line leaves the rest of
    /// the line for the next `send`, so the pipe holds two whole lines (#599).
    #[tokio::test(flavor = "current_thread")]
    async fn a_cancelled_send_is_finished_by_the_next_send() {
        let (t, out, budget) = slow_transport(3, 2);
        let first = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            t.send(json!({ "x": 1 })),
        )
        .await;
        assert!(first.is_err(), "send must wait for the writer");
        assert_eq!(out.lock().unwrap().as_slice(), b"{\"x\":1");
        budget.store(usize::MAX, Ordering::SeqCst);
        t.send(json!({ "y": 2 })).await.unwrap();
        assert_eq!(out.lock().unwrap().as_slice(), b"{\"x\":1}\n{\"y\":2}\n");
    }

    /// A writer that takes no bytes gives an error and does not loop.
    #[tokio::test(flavor = "current_thread")]
    async fn a_writer_that_takes_no_bytes_is_an_error() {
        let (t, _out, _budget) = slow_transport(0, usize::MAX);
        let result = t.send(json!({})).await;
        drop(t);
        // The transport never shuts its writer down; check the helper here.
        use tokio::io::AsyncWriteExt as _;
        let mut writer = SlowWriter {
            out: Default::default(),
            chunk: 0,
            budget: Default::default(),
        };
        writer.shutdown().await.unwrap();
        assert!(matches!(&result, Err(AgentError::ConfigError(m)) if m.starts_with("MCP stdio: ")));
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
