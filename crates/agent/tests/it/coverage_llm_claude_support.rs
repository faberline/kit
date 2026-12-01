//! Shared helpers for the Claude provider tests: a local server on 127.0.0.1
//! that logs each request, and small builders for Claude replies.

#![allow(dead_code)] // Used by the streaming tests (part 2 of 4).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use agent::{ClaudeProvider, ToolDefinition};
use serde_json::{json, Value};

/// Answer every connection with one fixed response built from `status`,
/// `content_type` and `body`; log each request text.
pub(crate) fn serve(status: u16, content_type: &str, body: &str) -> (u16, Arc<Mutex<Vec<String>>>) {
    let response = format!(
        "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    serve_raw(response)
}

/// Answer every connection with the full HTTP `response` text; log each request text.
pub(crate) fn serve_raw(response: String) -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log = Arc::new(Mutex::new(Vec::new()));
    let seen = log.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut raw: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&raw).to_lowercase();
                if let Some(head_end) = text.find("\r\n\r\n") {
                    let length = text[..head_end]
                        .lines()
                        .find_map(|line| line.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    if raw.len() >= head_end + 4 + length {
                        break;
                    }
                }
            }
            seen.lock()
                .unwrap()
                .push(String::from_utf8_lossy(&raw).into_owned());
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, log)
}

pub(crate) fn claude(port: u16) -> ClaudeProvider {
    ClaudeProvider::with_base_url("test-key", format!("http://127.0.0.1:{port}")).unwrap()
}

pub(crate) fn sent_body(log: &Arc<Mutex<Vec<String>>>) -> Value {
    let request = log.lock().unwrap()[0].clone();
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

pub(crate) fn msg_json(stop: Option<&str>, content: Value) -> String {
    json!({
        "id": "m1",
        "type": "message",
        "role": "assistant",
        "model": "claude-x",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": null,
        "usage": {"input_tokens": 3, "output_tokens": 4}
    })
    .to_string()
}

pub(crate) fn text_blocks() -> Value {
    json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
}

/// A server that answers one text reply with stop reason `end_turn`.
pub(crate) fn serve_text_reply() -> (u16, Arc<Mutex<Vec<String>>>) {
    serve(
        200,
        "application/json",
        &msg_json(Some("end_turn"), text_blocks()),
    )
}

pub(crate) fn tool_def(name: &str) -> ToolDefinition {
    ToolDefinition {
        name: name.into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}
