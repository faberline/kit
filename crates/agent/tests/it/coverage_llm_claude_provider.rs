//! Coverage of the Claude provider: request bodies, response mapping and errors,
//! checked against a local server on 127.0.0.1 (no real provider, no key).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use agent::{
    AgentError, ClaudeProvider, CompletionRequest, LLMProvider, Message, Role, ToolCall,
    ToolDefinition,
};
use futures::StreamExt;
use serde_json::{json, Value};

/// Answer every connection with one fixed response and log each request text.
fn serve(status: u16, content_type: &str, body: &str) -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log = Arc::new(Mutex::new(Vec::new()));
    let seen = log.clone();
    let response = format!(
        "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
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

fn claude(port: u16) -> ClaudeProvider {
    ClaudeProvider::with_base_url("test-key", format!("http://127.0.0.1:{port}")).unwrap()
}

fn sent_body(log: &Arc<Mutex<Vec<String>>>) -> Value {
    let request = log.lock().unwrap()[0].clone();
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

fn msg_json(stop: Option<&str>, content: Value) -> String {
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

fn text_blocks() -> Value {
    json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
}

/// A server that answers one text reply with stop reason `end_turn`.
fn serve_text_reply() -> (u16, Arc<Mutex<Vec<String>>>) {
    serve(
        200,
        "application/json",
        &msg_json(Some("end_turn"), text_blocks()),
    )
}

fn tool_def(name: &str) -> ToolDefinition {
    ToolDefinition {
        name: name.into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}

#[tokio::test]
async fn claude_complete_maps_text_usage_and_sends_headers() {
    let (port, log) = serve_text_reply();
    let res = claude(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "claude-x",
        ))
        .await
        .unwrap();

    assert_eq!(res.content, "a\nb");
    assert_eq!(res.finish_reason, "stop");
    assert_eq!(res.model, "claude-x");
    assert_eq!(res.usage.prompt_tokens, 3);
    assert_eq!(res.usage.completion_tokens, 4);
    assert_eq!(res.usage.total_tokens, 7);
    assert!(res.tool_calls.is_none());
    assert!(res.metadata.is_empty());

    let request = log.lock().unwrap()[0].to_lowercase();
    assert!(request.contains("post /v1/messages http/1.1"));
    assert!(request.contains("x-api-key: test-key"));
    assert!(request.contains("anthropic-version: 2023-06-01"));

    let body = sent_body(&log);
    assert_eq!(body["model"], "claude-x");
    assert_eq!(body["max_tokens"], 4096);
    assert_eq!(
        body["messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    );
    assert!(body.get("system").is_none());
    assert!(body.get("temperature").is_none());
    assert!(body.get("tools").is_none());
    assert!(body.get("tool_choice").is_none());
}

#[tokio::test]
async fn claude_complete_sends_system_temperature_and_default_model() {
    let (port, log) = serve_text_reply();
    let request = CompletionRequest::new(
        vec![
            Message::system("s1"),
            Message::system("s2"),
            Message::user("u"),
        ],
        "claude-x",
    )
    .with_temperature(0.5)
    .with_max_tokens(10);
    claude(port).complete(request).await.unwrap();

    let body = sent_body(&log);
    assert_eq!(body["system"], "s1\n\ns2");
    assert_eq!(body["temperature"], 0.5);
    assert_eq!(body["max_tokens"], 10);
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);

    let (port, log) = serve_text_reply();
    claude(port)
        .with_default_model("claude-z")
        .complete(CompletionRequest::new(vec![Message::user("u")], ""))
        .await
        .unwrap();
    assert_eq!(sent_body(&log)["model"], "claude-z");
}

#[tokio::test]
async fn claude_complete_converts_every_role() {
    let (port, log) = serve_text_reply();
    let tool_call = ToolCall {
        id: "t1".into(),
        name: "f".into(),
        arguments: json!({"a": 1}),
    };
    let request = CompletionRequest::new(
        vec![
            Message::user("u"),
            Message::assistant("").with_tool_calls(vec![tool_call]),
            Message::tool("t1", "res"),
            Message::assistant("txt"),
            Message {
                role: Role::Tool,
                content: "r".into(),
                ..Message::user("")
            },
        ],
        "claude-x",
    );
    claude(port).complete(request).await.unwrap();

    assert_eq!(
        sent_body(&log)["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "u"}]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "res"}
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "txt"}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "unknown", "content": "r"}
            ]}
        ])
    );
}

#[tokio::test]
async fn claude_complete_maps_tool_use_and_finish_reasons() {
    let tool_reply = msg_json(
        Some("tool_use"),
        json!([{"type": "tool_use", "id": "t9", "name": "f", "input": {"x": 1}}]),
    );
    let (port, _log) = serve(200, "application/json", &tool_reply);
    let res = claude(port)
        .complete(CompletionRequest::new(vec![Message::user("u")], "claude-x"))
        .await
        .unwrap();
    assert_eq!(res.content, "");
    assert_eq!(res.finish_reason, "tool_calls");
    let calls = res.tool_calls.unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "t9");
    assert_eq!(calls[0].name, "f");
    assert_eq!(calls[0].arguments, json!({"x": 1}));

    let cases = [
        (Some("max_tokens"), "length"),
        (Some("stop_sequence"), "stop"),
        (None, "unknown"),
        (Some("weird"), "unknown"),
    ];
    for (stop, expected) in cases {
        let (port, _log) = serve(200, "application/json", &msg_json(stop, text_blocks()));
        let res = claude(port)
            .complete(CompletionRequest::new(vec![Message::user("u")], "claude-x"))
            .await
            .unwrap();
        assert_eq!(res.finish_reason, expected, "stop reason {stop:?}");
    }
}

#[tokio::test]
async fn claude_complete_structured_output_injects_and_unwraps_tool() {
    let reply = msg_json(
        Some("tool_use"),
        json!([{"type": "tool_use", "id": "t1", "name": "__structured_output", "input": {"k": "v"}}]),
    );
    let (port, log) = serve(200, "application/json", &reply);
    let request = CompletionRequest::new(vec![Message::user("u")], "claude-x")
        .with_response_schema(json!({"type": "object"}));
    let res = claude(port).complete(request).await.unwrap();

    assert_eq!(res.content, r#"{"k":"v"}"#);
    assert!(res.tool_calls.is_none());
    let body = sent_body(&log);
    assert_eq!(body["tools"][0]["name"], "__structured_output");
    assert_eq!(body["tools"][0]["input_schema"], json!({"type": "object"}));
    assert_eq!(
        body["tool_choice"],
        json!({"type": "tool", "name": "__structured_output"})
    );

    let (port, log) = serve_text_reply();
    let request = CompletionRequest::new(vec![Message::user("u")], "claude-x")
        .with_response_schema(json!({"type": "object"}))
        .with_tools(vec![tool_def("f")]);
    claude(port).complete(request).await.unwrap();
    let body = sent_body(&log);
    assert_eq!(body["tools"].as_array().unwrap().len(), 2);
    assert_eq!(body["tools"][0]["name"], "f");
    assert_eq!(body["tools"][1]["name"], "__structured_output");
    assert_eq!(body["tool_choice"], json!({"type": "auto"}));
}

#[tokio::test]
async fn claude_complete_error_redacts_key() {
    let (port, _log) = serve(400, "text/plain", "bad key test-key here");
    let err = claude(port)
        .complete(CompletionRequest::new(vec![Message::user("u")], "claude-x"))
        .await
        .unwrap_err();
    match err {
        AgentError::ApiError(message) => {
            assert_eq!(message, "Claude API error (400): bad key [redacted] here");
        }
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn claude_complete_parse_and_connect_errors() {
    let (port, _log) = serve(200, "application/json", "[]");
    let err = claude(port)
        .complete(CompletionRequest::new(vec![Message::user("u")], "claude-x"))
        .await
        .unwrap_err();
    assert!(matches!(err, AgentError::SerializationError(_)));

    // Nothing listens on port 1.
    let err = claude(1)
        .complete(CompletionRequest::new(vec![Message::user("u")], "claude-x"))
        .await
        .unwrap_err();
    assert!(matches!(err, AgentError::HttpError(_)));
}

#[tokio::test]
async fn claude_complete_stream_yields_chunks_and_sends_stream_body() {
    let sse = "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n\
               event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n\
               event: message_stop\ndata: {}\n\n";
    let (port, log) = serve(200, "text/event-stream", sse);
    let request = CompletionRequest::new(vec![Message::system("s"), Message::user("u")], "")
        .with_temperature(0.2)
        .with_top_p(0.9)
        .with_stop(vec!["E".into()])
        .with_tools(vec![tool_def("f")]);
    let stream = claude(port).complete_stream(request).await.unwrap();
    let chunks: Vec<_> = stream.map(|c| c.unwrap()).collect().await;

    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].content, "hi");
    assert!(!chunks[0].is_final);
    assert!(chunks[1].is_final);
    assert_eq!(chunks[1].finish_reason.as_deref(), Some("stop"));

    let body = sent_body(&log);
    assert_eq!(body["stream"], true);
    assert_eq!(body["system"], "s");
    assert!(body["temperature"].is_number());
    assert!(body["top_p"].is_number());
    assert_eq!(body["stop_sequences"], json!(["E"]));
    assert_eq!(body["tools"][0]["name"], "f");
    assert_eq!(body["model"], "claude-sonnet-4-20250514");
}

#[tokio::test]
async fn claude_complete_stream_connect_error() {
    let err = claude(1)
        .complete_stream(CompletionRequest::new(vec![Message::user("u")], "claude-x"))
        .await
        .err()
        .unwrap();
    assert!(matches!(err, AgentError::HttpError(_)));
}

#[tokio::test]
async fn claude_complete_stream_without_system_or_tools_omits_fields() {
    let (port, log) = serve(
        200,
        "text/event-stream",
        "event: message_stop\ndata: {}\n\n",
    );
    let stream = claude(port)
        .complete_stream(CompletionRequest::new(vec![Message::user("u")], "claude-x"))
        .await
        .unwrap();
    let chunks: Vec<_> = stream.collect().await;

    let body = sent_body(&log);
    assert!(body.get("system").is_none());
    assert!(body.get("tools").is_none());
    assert!(body.get("temperature").is_none());

    assert_eq!(chunks.len(), 1);
    let chunk = chunks[0].as_ref().unwrap();
    assert!(chunk.is_final);
    assert_eq!(chunk.finish_reason.as_deref(), Some("unknown"));
}

#[tokio::test]
async fn provider_validate_model_and_builders() {
    claude(1).validate_model("claude-3-haiku-20240307").unwrap();

    match claude(1).validate_model("nope") {
        Err(AgentError::ModelNotFound(message)) => assert_eq!(
            message,
            "Model 'nope' is not supported by provider 'anthropic'"
        ),
        other => panic!("expected ModelNotFound, got {other:?}"),
    }

    assert!(ClaudeProvider::new("k").is_ok());

    let request = CompletionRequest::new(vec![], "m")
        .with_temperature(0.3)
        .with_max_tokens(7)
        .with_stream(true)
        .with_tools(vec![tool_def("t")])
        .with_response_schema(json!({"a": 1}));
    assert_eq!(request.temperature, Some(0.3));
    assert_eq!(request.max_tokens, Some(7));
    assert!(request.stream);
    assert_eq!(request.tools.as_ref().unwrap().len(), 1);
    assert_eq!(request.response_schema, Some(json!({"a": 1})));
}
