//! Integration tests that cover the lines of `src/llm/openai.rs` that the other
//! tests do not reach: the complete path, the error paths and the request
//! shape. Each test asserts an exact value or an exact error text. Every request
//! goes to a local server on 127.0.0.1 with the fake key `test-key`.

use agent::llm::{CompletionRequest, LLMProvider, OpenAIProvider, ToolDefinition};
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
fn serve(status: u16, body: String) -> (u16, Log) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let log_thread = Arc::clone(&log);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let request = read_request(&mut stream);
            log_thread.lock().unwrap().push(request);
            let response = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, log)
}

fn provider(port: u16) -> OpenAIProvider {
    OpenAIProvider::with_base_url("test-key", format!("http://127.0.0.1:{port}")).unwrap()
}

fn ok_body(content: &str) -> String {
    json!({
        "id": "x",
        "model": "gpt-4o-mini",
        "choices": [{
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
    })
    .to_string()
}

/// The JSON body of the first logged request.
fn request_json(log: &Log) -> serde_json::Value {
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

fn one_user_message(text: &str) -> Vec<Message> {
    vec![Message::user(text)]
}

#[tokio::test]
async fn openai_complete_maps_response() {
    let (port, log) = serve(200, ok_body("Hello"));
    let request = CompletionRequest::new(one_user_message("hi"), "gpt-4o-mini");

    let response = provider(port)
        .complete(request)
        .await
        .expect("a 200 response must parse");

    assert_eq!(response.content, "Hello");
    assert_eq!(response.finish_reason, "stop");
    assert_eq!(response.model, "gpt-4o-mini");
    assert!(response.tool_calls.is_none());
    assert_eq!(response.usage.prompt_tokens, 3);
    assert_eq!(response.usage.completion_tokens, 4);
    assert_eq!(response.usage.total_tokens, 7);

    assert_eq!(first_line(&log), "POST /v1/chat/completions HTTP/1.1");
    let raw = log.lock().unwrap()[0].to_ascii_lowercase();
    assert!(
        raw.contains("authorization: bearer test-key"),
        "request: {raw}"
    );
    assert_eq!(request_json(&log)["model"], "gpt-4o-mini");
}

#[tokio::test]
async fn openai_complete_empty_model_uses_default() {
    let (port, log) = serve(200, ok_body("ok"));
    provider(port)
        .with_default_model("gpt-4o-mini")
        .complete(CompletionRequest::new(one_user_message("hi"), ""))
        .await
        .expect("a 200 response must parse");
    assert_eq!(request_json(&log)["model"], "gpt-4o-mini");

    // Without `with_default_model`, the built-in default `gpt-4o` is sent.
    let (port2, log2) = serve(200, ok_body("ok"));
    provider(port2)
        .complete(CompletionRequest::new(one_user_message("hi"), ""))
        .await
        .expect("a 200 response must parse");
    assert_eq!(request_json(&log2)["model"], "gpt-4o");
}

#[tokio::test]
async fn openai_complete_error_status_has_status_and_no_key() {
    let (port, _log) = serve(401, r#"{"error":"bad key test-key"}"#.to_string());
    let request = CompletionRequest::new(one_user_message("hi"), "gpt-4o-mini");

    match provider(port).complete(request).await {
        Err(AgentError::ApiError(m)) => assert_eq!(
            m,
            "OpenAI API error (401): {\"error\":\"bad key [redacted]\"}"
        ),
        Err(_) => panic!("expected ApiError"),
        Ok(_) => panic!("a 401 response must be an error"),
    }
}

#[tokio::test]
async fn openai_complete_invalid_json_is_error() {
    let (port, _log) = serve(200, "not json".to_string());
    let request = CompletionRequest::new(one_user_message("hi"), "gpt-4o-mini");

    match provider(port).complete(request).await {
        Err(AgentError::SerializationError(e)) => {
            assert_eq!(e.to_string(), "expected ident at line 1 column 2")
        }
        Err(_) => panic!("expected SerializationError"),
        Ok(_) => panic!("invalid JSON must be an error"),
    }
}

#[tokio::test]
async fn openai_complete_no_choices() {
    let body = json!({
        "id": "x",
        "model": "m",
        "choices": [],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    })
    .to_string();
    let (port, _log) = serve(200, body);
    let request = CompletionRequest::new(one_user_message("hi"), "gpt-4o-mini");

    match provider(port).complete(request).await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "No choices in response"),
        Err(_) => panic!("expected ApiError"),
        Ok(_) => panic!("an empty choices list must be an error"),
    }
}

#[tokio::test]
async fn openai_complete_parses_tool_calls() {
    let body = json!({
        "id": "x",
        "model": "gpt-4o",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    })
    .to_string();
    let (port, _log) = serve(200, body);
    let request = CompletionRequest::new(one_user_message("weather?"), "gpt-4o");

    let response = provider(port)
        .complete(request)
        .await
        .expect("a valid tool call must parse");

    assert_eq!(response.content, "");
    let calls = response.tool_calls.expect("tool calls expected");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_1");
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, json!({"city": "Paris"}));
}

#[tokio::test]
async fn openai_complete_sends_every_role_and_tool() {
    let (port, log) = serve(200, ok_body("ok"));
    let messages = vec![
        Message::system("sys"),
        Message::user("u"),
        Message::assistant("a").with_tool_calls(vec![ToolCall {
            id: "call_1".to_string(),
            name: "get_weather".to_string(),
            arguments: json!({"city": "Paris"}),
        }]),
        Message::tool("call_1", "sunny"),
        Message::user("n").with_name("bob"),
    ];
    let tools = vec![ToolDefinition {
        name: "get_weather".to_string(),
        description: "Weather".to_string(),
        parameters: json!({"type": "object"}),
    }];
    let request = CompletionRequest::new(messages, "gpt-4o")
        .with_tools(tools)
        .with_temperature(0.5)
        .with_max_tokens(10);

    provider(port)
        .complete(request)
        .await
        .expect("a 200 response must parse");

    let body = request_json(&log);
    assert_eq!(
        body["messages"][0],
        json!({"role": "system", "content": "sys"})
    );
    assert_eq!(body["messages"][1], json!({"role": "user", "content": "u"}));
    assert_eq!(body["messages"][2]["role"], "assistant");
    assert_eq!(body["messages"][2]["content"], "a");
    assert_eq!(
        body["messages"][2]["tool_calls"],
        json!([{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
        }])
    );
    assert_eq!(
        body["messages"][3],
        json!({"role": "tool", "content": "sunny", "tool_call_id": "call_1"})
    );
    assert_eq!(body["messages"][4]["name"], "bob");
    assert_eq!(
        body["tools"],
        json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather",
                "parameters": {"type": "object"}
            }
        }])
    );
    assert_eq!(body["temperature"], json!(0.5));
    assert_eq!(body["max_tokens"], json!(10));
}

#[tokio::test]
async fn openai_complete_response_format_from_extras() {
    let (port, log) = serve(200, ok_body("ok"));
    let mut request = CompletionRequest::new(one_user_message("hi"), "gpt-4o");
    request.extras.insert(
        "response_format".to_string(),
        json!({"type": "json_object"}),
    );

    provider(port)
        .complete(request)
        .await
        .expect("a 200 response must parse");

    assert_eq!(
        request_json(&log)["response_format"],
        json!({"type": "json_object"})
    );
}

#[tokio::test]
async fn openai_complete_stream_error_status_redacts_key() {
    let (port, _log) = serve(403, "denied test-key".to_string());
    let request = CompletionRequest::new(one_user_message("hi"), "gpt-4o-mini");

    match provider(port).complete_stream(request).await {
        Err(AgentError::ApiError(m)) => {
            assert_eq!(m, "OpenAI API error (403): denied [redacted]");
            assert!(!m.contains("test-key"), "message: {m}");
        }
        Err(_) => panic!("expected ApiError"),
        Ok(_) => panic!("a 403 response must be an error"),
    }
}

#[tokio::test]
async fn openai_complete_stream_connection_refused_redacts_key() {
    let provider = OpenAIProvider::with_base_url("test-key", "http://127.0.0.1:1").unwrap();
    let request = CompletionRequest::new(one_user_message("hi"), "gpt-4o-mini");

    match provider.complete_stream(request).await {
        Err(AgentError::ApiError(m)) => {
            assert!(!m.is_empty(), "message must not be empty");
            assert!(!m.contains("test-key"), "message: {m}");
        }
        Err(_) => panic!("expected ApiError"),
        Ok(_) => panic!("a refused connection must be an error"),
    }
}

#[tokio::test]
async fn openai_complete_stream_connection_refused_empty_key() {
    let provider = OpenAIProvider::with_base_url("", "http://127.0.0.1:1").unwrap();
    let request = CompletionRequest::new(one_user_message("hi"), "gpt-4o-mini");

    match provider.complete_stream(request).await {
        Err(AgentError::ApiError(m)) => assert!(!m.is_empty(), "message must not be empty"),
        Err(_) => panic!("expected ApiError"),
        Ok(_) => panic!("a refused connection must be an error"),
    }
}

#[tokio::test]
async fn openai_api_error_empty_key_keeps_body() {
    let (port, _log) = serve(400, "plain".to_string());
    let provider = OpenAIProvider::with_base_url("", format!("http://127.0.0.1:{port}")).unwrap();
    let request = CompletionRequest::new(one_user_message("hi"), "gpt-4o-mini");

    match provider.complete(request).await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "OpenAI API error (400): plain"),
        Err(_) => panic!("expected ApiError"),
        Ok(_) => panic!("a 400 response must be an error"),
    }
}
