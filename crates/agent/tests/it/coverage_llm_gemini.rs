//! Integration tests that cover the lines of `src/llm/gemini.rs` that the other
//! tests do not reach: the complete path, the error paths and the request
//! shape. Each test asserts an exact value or an exact error text. Every request
//! goes to a local server on 127.0.0.1 with the fake key `test-key`.

use agent::llm::{CompletionRequest, GeminiProvider, LLMProvider, ToolDefinition};
use agent::{AgentError, Message, ToolCall};
use serde_json::json;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

type Log = Arc<Mutex<Vec<String>>>;

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Read one request (headers and a Content-Length body) from the connection.
fn read_request(stream: &mut TcpStream) -> String {
    let mut raw: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = find_subsequence(&raw, b"\r\n\r\n") {
            break pos + 4;
        }
        let n = stream.read(&mut chunk).unwrap_or(0);
        if n == 0 {
            break raw.len();
        }
        raw.extend_from_slice(&chunk[..n]);
    };

    let headers = String::from_utf8_lossy(&raw[..header_end]).to_string();
    let content_length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            if name.trim().eq_ignore_ascii_case("content-length") {
                value.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);

    while raw.len() < header_end + content_length {
        let n = stream.read(&mut chunk).unwrap_or(0);
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..n]);
    }

    String::from_utf8_lossy(&raw).to_string()
}

/// Serve every connection with the same status and body. Each raw request is
/// logged before its response is sent.
fn serve(status: u16, body: impl Into<Vec<u8>>) -> (u16, Log) {
    let body: Vec<u8> = body.into();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let log_thread = Arc::clone(&log);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let request = read_request(&mut stream);
            log_thread.lock().unwrap().push(request);
            let head = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&body);
        }
    });
    (port, log)
}

fn provider(port: u16) -> GeminiProvider {
    GeminiProvider::with_base_url("test-key", format!("http://127.0.0.1:{port}")).unwrap()
}

fn ok_body(parts: serde_json::Value, finish: &str) -> String {
    json!({
        "candidates": [{
            "content": {"role": "model", "parts": parts},
            "finishReason": finish
        }],
        "usageMetadata": {
            "promptTokenCount": 3,
            "candidatesTokenCount": 4,
            "totalTokenCount": 7
        }
    })
    .to_string()
}

/// The JSON body of the first logged request.
fn sent_body(log: &Log) -> serde_json::Value {
    let raw = log.lock().unwrap()[0].clone();
    let (_, body) = raw
        .split_once("\r\n\r\n")
        .expect("request has a header end");
    serde_json::from_str(body).expect("request body is JSON")
}

/// The request line of the first logged request.
fn first_line(log: &Log) -> String {
    log.lock().unwrap()[0]
        .lines()
        .next()
        .unwrap_or("")
        .to_string()
}

#[tokio::test]
async fn gemini_complete_maps_response() {
    let (port, log) = serve(
        200,
        ok_body(json!([{"text": "Hello"}, {"text": "World"}]), "STOP"),
    );
    // An empty model name uses the default model.
    let request = CompletionRequest::new(vec![Message::user("hi")], "");

    let response = provider(port)
        .complete(request)
        .await
        .expect("a 200 response must parse");

    assert_eq!(response.content, "Hello\nWorld");
    assert_eq!(response.finish_reason, "stop");
    assert_eq!(response.model, "gemini-2.0-flash");
    assert!(response.tool_calls.is_none());
    assert_eq!(response.usage.prompt_tokens, 3);
    assert_eq!(response.usage.completion_tokens, 4);
    assert_eq!(response.usage.total_tokens, 7);

    assert_eq!(
        first_line(&log),
        "POST /v1beta/models/gemini-2.0-flash:generateContent HTTP/1.1"
    );
    let raw = log.lock().unwrap()[0].to_ascii_lowercase();
    assert!(
        raw.contains("x-goog-api-key: test-key"),
        "raw request: {raw}"
    );
}

#[tokio::test]
async fn gemini_with_default_model_is_used() {
    let (port, log) = serve(200, ok_body(json!([{"text": "ok"}]), "STOP"));
    let provider = provider(port).with_default_model("gemini-1.5-pro");
    let request = CompletionRequest::new(vec![Message::user("hi")], "");

    let response = provider.complete(request).await.expect("must succeed");

    assert_eq!(response.model, "gemini-1.5-pro");
    assert_eq!(
        first_line(&log),
        "POST /v1beta/models/gemini-1.5-pro:generateContent HTTP/1.1"
    );
}

#[tokio::test]
async fn gemini_finish_reasons_map() {
    let max_tokens = ok_body(json!([{"text": "x"}]), "MAX_TOKENS");
    let (port, _log) = serve(200, max_tokens);
    let response = provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
        .expect("must succeed");
    assert_eq!(response.finish_reason, "length");

    let other = ok_body(json!([{"text": "x"}]), "OTHER");
    let (port, _log) = serve(200, other);
    let response = provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
        .expect("must succeed");
    assert_eq!(response.finish_reason, "unknown");

    // No finishReason and no usageMetadata: unknown reason and zero usage.
    let bare = r#"{"candidates": [{"content": {"parts": [{"text": "x"}]}}]}"#.to_string();
    let (port, _log) = serve(200, bare);
    let response = provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
        .expect("must succeed");
    assert_eq!(response.content, "x");
    assert_eq!(response.finish_reason, "unknown");
    assert_eq!(response.usage.prompt_tokens, 0);
    assert_eq!(response.usage.completion_tokens, 0);
    assert_eq!(response.usage.total_tokens, 0);
}

#[tokio::test]
async fn gemini_candidate_without_content_has_empty_text() {
    let (port, _log) = serve(
        200,
        r#"{"candidates": [{"finishReason": "STOP"}]}"#.to_string(),
    );
    let response = provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
        .expect("must succeed");
    assert_eq!(response.content, "");
    assert!(response.tool_calls.is_none());
}

#[tokio::test]
async fn gemini_function_call_parts_become_tool_calls() {
    let parts = json!([
        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}},
        {"functionCall": {"name": "get_time", "args": {}}}
    ]);
    let (port, _log) = serve(200, ok_body(parts, "STOP"));
    let response = provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
        .expect("must succeed");

    let calls = response.tool_calls.expect("two tool calls expected");
    let ids: Vec<&str> = calls.iter().map(|c| c.id.as_str()).collect();
    let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(ids, vec!["call_0", "call_1"]);
    assert_eq!(names, vec!["get_weather", "get_time"]);
    assert_eq!(calls[0].arguments, json!({"city": "Paris"}));
}

#[tokio::test]
async fn gemini_no_candidates_errors() {
    let (port, _log) = serve(200, r#"{"candidates": []}"#.to_string());
    match provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
    {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "No candidates in response"),
        other => panic!("expected ApiError, got {:?}", other.is_ok()),
    }

    let (port, _log) = serve(
        200,
        r#"{"promptFeedback": {"blockReason": "SAFETY"}}"#.to_string(),
    );
    match provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
    {
        Err(AgentError::ApiError(m)) => {
            assert_eq!(m, "Gemini blocked the prompt: blockReason=SAFETY")
        }
        other => panic!("expected ApiError, got {:?}", other.is_ok()),
    }

    let (port, _log) = serve(200, r#"{"promptFeedback": {}}"#.to_string());
    match provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
    {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "No candidates in response"),
        other => panic!("expected ApiError, got {:?}", other.is_ok()),
    }
}

#[tokio::test]
async fn gemini_complete_error_status_redacts_key() {
    let (port, _log) = serve(403, r#"{"error":"key test-key denied"}"#.to_string());
    match provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
    {
        Err(AgentError::ApiError(m)) => assert_eq!(
            m,
            "Gemini API error (403): {\"error\":\"key [redacted] denied\"}"
        ),
        other => panic!("expected ApiError, got {:?}", other.is_ok()),
    }
}

#[tokio::test]
async fn gemini_complete_invalid_json_is_serialization_error() {
    let (port, _log) = serve(200, "not json".to_string());
    match provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
    {
        Err(AgentError::SerializationError(e)) => {
            assert_eq!(e.to_string(), "expected ident at line 1 column 2")
        }
        other => panic!("expected SerializationError, got {:?}", other.is_ok()),
    }
}

#[tokio::test]
async fn gemini_complete_sends_every_role_and_config() {
    let (port, log) = serve(200, ok_body(json!([{"text": "ok"}]), "STOP"));

    let call = ToolCall::new(
        "call_1".to_string(),
        "get_weather".to_string(),
        json!({"city": "Paris"}),
    );
    let messages = vec![
        Message::system("sys1"),
        Message::system("sys2"),
        Message::user("u"),
        Message::assistant("a").with_tool_calls(vec![call]),
        Message::assistant(""),
        Message::tool("call_1", "sunny"),
        Message::tool("unknown_id", "x").with_name("named"),
        Message::tool("other_id", "y"),
    ];
    let request = CompletionRequest::new(messages, "gemini-2.0-flash")
        .with_tools(vec![ToolDefinition::new(
            "get_weather".to_string(),
            "Weather".to_string(),
            json!({"type": "object"}),
        )])
        .with_temperature(0.5)
        .with_max_tokens(10);

    provider(port)
        .complete(request)
        .await
        .expect("must succeed");

    let body = sent_body(&log);
    assert_eq!(
        body["systemInstruction"],
        json!({"parts": [{"text": "sys1"}, {"text": "sys2"}]})
    );
    assert_eq!(
        body["contents"][0],
        json!({"role": "user", "parts": [{"text": "u"}]})
    );
    assert_eq!(
        body["contents"][1],
        json!({"role": "model", "parts": [
            {"text": "a"},
            {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
        ]})
    );
    assert_eq!(body["contents"][2], json!({"role": "model", "parts": []}));
    // The three tool messages share one user content, in call order.
    assert_eq!(body["contents"].as_array().unwrap().len(), 4);
    assert_eq!(
        body["contents"][3],
        json!({"role": "user", "parts": [
            {"functionResponse": {"name": "get_weather", "response": {"result": "sunny"}}},
            {"functionResponse": {"name": "named", "response": {"result": "x"}}},
            {"functionResponse": {"name": "other_id", "response": {"result": "y"}}}
        ]})
    );
    assert_eq!(
        body["tools"],
        json!([{"functionDeclarations": [
            {"name": "get_weather", "description": "Weather", "parameters": {"type": "object"}}
        ]}])
    );
    assert_eq!(
        body["generationConfig"],
        json!({"temperature": 0.5, "maxOutputTokens": 10})
    );
}

#[tokio::test]
async fn gemini_complete_response_schema_and_extras() {
    // (a) response_schema on the request.
    let (port, log) = serve(200, ok_body(json!([{"text": "ok"}]), "STOP"));
    let mut request = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash");
    request.response_schema = Some(json!({"type": "object"}));
    provider(port)
        .complete(request)
        .await
        .expect("must succeed");
    assert_eq!(
        sent_body(&log)["generationConfig"],
        json!({"responseMimeType": "application/json", "responseSchema": {"type": "object"}})
    );

    // (b) no response_schema, but the extras hold the same two keys.
    let (port, log) = serve(200, ok_body(json!([{"text": "ok"}]), "STOP"));
    let mut request = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash");
    request
        .extras
        .insert("response_mime_type".to_string(), json!("application/json"));
    request
        .extras
        .insert("response_schema".to_string(), json!({"type": "string"}));
    provider(port)
        .complete(request)
        .await
        .expect("must succeed");
    assert_eq!(
        sent_body(&log)["generationConfig"],
        json!({"responseMimeType": "application/json", "responseSchema": {"type": "string"}})
    );

    // (c) no config at all: the body has no generationConfig key.
    let (port, log) = serve(200, ok_body(json!([{"text": "ok"}]), "STOP"));
    let request = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash");
    provider(port)
        .complete(request)
        .await
        .expect("must succeed");
    assert!(sent_body(&log).get("generationConfig").is_none());
}

#[tokio::test]
async fn gemini_complete_stream_error_status_redacts_key() {
    let (port, _log) = serve(403, "denied test-key".to_string());
    let err = match provider(port)
        .complete_stream(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
    {
        Ok(_) => panic!("expected an error for status 403"),
        Err(e) => e,
    };
    match err {
        AgentError::HttpError(m) => {
            assert_eq!(m, "HTTP status 403: denied [redacted]");
            assert!(!m.contains("test-key"), "error: {m}");
        }
        other => panic!("expected HttpError, got {other:?}"),
    }
}

#[tokio::test]
// The transport error text depends on the OS, so the test checks only that the key is not in it.
async fn gemini_complete_transport_error_is_http_error() {
    // Bind and drop the listener, so the port refuses connections.
    let port = {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let err = provider(port)
        .complete(CompletionRequest::new(vec![Message::user("hi")], ""))
        .await
        .expect_err("a refused connection is an error");
    assert!(
        matches!(&err, AgentError::HttpError(m) if !m.contains("test-key")),
        "got: {err:?}"
    );
}

#[tokio::test]
async fn gemini_complete_error_body_not_utf8_is_unknown_error() {
    let (port, _log) = serve(400, vec![0xff_u8, 0xfe]);
    let err = provider(port)
        .complete(CompletionRequest::new(vec![Message::user("hi")], ""))
        .await
        .expect_err("a 400 status is an error");
    assert!(
        matches!(&err, AgentError::ApiError(m) if m == "Gemini API error (400): Unknown error"),
        "got: {err:?}"
    );
}

#[tokio::test]
async fn gemini_complete_sends_top_p_and_stop_sequences() {
    let (port, log) = serve(200, ok_body(json!([{"text": "ok"}]), "STOP"));
    let request = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash")
        .with_top_p(0.5)
        .with_stop(vec!["END".to_string()]);

    provider(port)
        .complete(request)
        .await
        .expect("must succeed");

    let body = sent_body(&log);
    assert_eq!(body["generationConfig"]["topP"], 0.5);
    assert_eq!(body["generationConfig"]["stopSequences"], json!(["END"]));
}

#[tokio::test]
async fn gemini_complete_blocked_finish_reason_is_api_error() {
    let (port, _log) = serve(200, ok_body(json!([{"text": "x"}]), "SAFETY"));
    match provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
    {
        Err(AgentError::ApiError(m)) => {
            assert_eq!(m, "Gemini blocked the candidate: finishReason=SAFETY")
        }
        other => panic!("expected ApiError, got {:?}", other.is_ok()),
    }
}

#[tokio::test]
async fn gemini_complete_skips_parts_that_are_neither_text_nor_call() {
    let (port, _log) = serve(
        200,
        ok_body(
            json!([
                {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
                {"text": "hello"}
            ]),
            "STOP",
        ),
    );
    let response = provider(port)
        .complete(CompletionRequest::new(
            vec![Message::user("hi")],
            "gemini-2.0-flash",
        ))
        .await
        .expect("must succeed");

    assert_eq!(response.content, "hello");
    assert!(response.tool_calls.is_none());
}
