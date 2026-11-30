//! Integration tests that cover the uncovered branches of `src/llm/openai.rs`:
//! the request body, the response parsing, the error mapping and the key
//! redaction. Each test asserts an exact value or an exact error text. Every
//! request goes to a local server on 127.0.0.1, with the fake key `test-key`.
//! No real provider is called.

use agent::llm::{CompletionRequest, LLMProvider, OpenAIProvider, ToolDefinition};
use agent::{AgentError, Message, ToolCall};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Log = Arc<Mutex<Vec<String>>>;

/// Read one request: the headers, then the body that `Content-Length` announces.
fn read_request(stream: &mut TcpStream) -> String {
    let mut raw: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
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

/// Serve one request per connection. The first route whose text the request
/// line contains answers it; no route answers 404 with `{}`. Every raw
/// request is logged before its response is sent.
fn serve(routes: Vec<(&'static str, u16, String)>) -> (u16, Log) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let log_thread = Arc::clone(&log);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let request = read_request(&mut stream);
            let first = request.lines().next().unwrap_or("").to_string();
            log_thread.lock().unwrap().push(request);
            let (status, body) = routes
                .iter()
                .find(|(prefix, _, _)| first.contains(prefix))
                .map(|(_, status, body)| (*status, body.clone()))
                .unwrap_or((404, "{}".to_string()));
            let response = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, log)
}

/// The raw text of the first logged request.
fn raw_request(log: &Log) -> String {
    log.lock().unwrap()[0].clone()
}

/// The request line of the first logged request.
fn request_line(log: &Log) -> String {
    raw_request(log).lines().next().unwrap_or("").to_string()
}

/// The JSON body of the first logged request.
fn request_json(log: &Log) -> Value {
    let raw = raw_request(log);
    let (_, body) = raw.split_once("\r\n\r\n").expect("header end");
    serde_json::from_str(body).expect("request body is JSON")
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

/// A 200 body whose one tool call carries `arguments` as given.
fn tool_call_body(arguments: &str) -> String {
    json!({
        "id": "x",
        "model": "gpt-4o-mini",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": arguments}
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    })
    .to_string()
}

fn hi_request(model: &str) -> CompletionRequest {
    CompletionRequest::new(vec![Message::user("hi")], model)
}

#[tokio::test]
async fn openai_complete_maps_response() {
    let (port, log) = serve(vec![("/v1/chat/completions", 200, ok_body("Hello"))]);

    let resp = provider(port)
        .complete(hi_request("gpt-4o-mini"))
        .await
        .unwrap();

    assert_eq!(resp.content, "Hello");
    assert_eq!(resp.finish_reason, "stop");
    assert_eq!(resp.model, "gpt-4o-mini");
    assert!(resp.tool_calls.is_none());
    assert_eq!(resp.usage.prompt_tokens, 3);
    assert_eq!(resp.usage.completion_tokens, 4);
    assert_eq!(resp.usage.total_tokens, 7);
    assert_eq!(request_line(&log), "POST /v1/chat/completions HTTP/1.1");
    assert!(raw_request(&log)
        .to_lowercase()
        .contains("authorization: bearer test-key"));
    assert_eq!(request_json(&log)["model"], "gpt-4o-mini");
}

#[tokio::test]
async fn openai_complete_empty_model_uses_default() {
    let (port, log) = serve(vec![("/v1/chat/completions", 200, ok_body("ok"))]);
    provider(port)
        .with_default_model("gpt-4o-mini")
        .complete(hi_request(""))
        .await
        .unwrap();
    assert_eq!(request_json(&log)["model"], "gpt-4o-mini");

    // Without `with_default_model` the built-in default `gpt-4o` is sent.
    let (port, log) = serve(vec![("/v1/chat/completions", 200, ok_body("ok"))]);
    provider(port).complete(hi_request("")).await.unwrap();
    assert_eq!(request_json(&log)["model"], "gpt-4o");
}

#[tokio::test]
async fn openai_complete_error_status_has_status_and_no_key() {
    let (port, _log) = serve(vec![(
        "/v1/chat/completions",
        401,
        r#"{"error":"bad key test-key"}"#.to_string(),
    )]);

    match provider(port).complete(hi_request("gpt-4o-mini")).await {
        Err(AgentError::ApiError(m)) => assert_eq!(
            m,
            "OpenAI API error (401): {\"error\":\"bad key [redacted]\"}"
        ),
        Err(e) => panic!("unexpected error: {e}"),
        Ok(_) => panic!("expected an error for status 401"),
    }
}

#[tokio::test]
async fn openai_complete_invalid_json_is_error() {
    let (port, _log) = serve(vec![("/v1/chat/completions", 200, "not json".to_string())]);

    match provider(port).complete(hi_request("gpt-4o-mini")).await {
        Err(AgentError::SerializationError(e)) => {
            assert_eq!(e.to_string(), "expected ident at line 1 column 2")
        }
        Err(e) => panic!("unexpected error: {e}"),
        Ok(_) => panic!("expected an error for invalid JSON"),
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
    let (port, _log) = serve(vec![("/v1/chat/completions", 200, body)]);

    match provider(port).complete(hi_request("gpt-4o-mini")).await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "No choices in response"),
        Err(e) => panic!("unexpected error: {e}"),
        Ok(_) => panic!("expected an error for an empty choices list"),
    }
}

#[tokio::test]
async fn openai_complete_parses_tool_calls() {
    let (port, _log) = serve(vec![(
        "/v1/chat/completions",
        200,
        tool_call_body(r#"{"city":"Paris"}"#),
    )]);

    let resp = provider(port)
        .complete(hi_request("gpt-4o-mini"))
        .await
        .unwrap();

    assert_eq!(resp.content, "");
    assert_eq!(resp.finish_reason, "tool_calls");
    let calls = resp.tool_calls.expect("tool calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_1");
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, json!({"city": "Paris"}));
}

#[tokio::test]
async fn openai_complete_blank_tool_arguments_become_empty_object() {
    let (port, _log) = serve(vec![("/v1/chat/completions", 200, tool_call_body("  "))]);

    let resp = provider(port)
        .complete(hi_request("gpt-4o-mini"))
        .await
        .unwrap();

    let calls = resp.tool_calls.expect("tool calls");
    assert_eq!(calls[0].arguments, json!({}));
}

#[tokio::test]
async fn openai_complete_malformed_tool_arguments_is_error() {
    let (port, _log) = serve(vec![("/v1/chat/completions", 200, tool_call_body("{oops"))]);

    match provider(port).complete(hi_request("gpt-4o-mini")).await {
        Err(AgentError::MalformedLLMResponse(m)) => assert_eq!(
            m,
            "OpenAI tool call 'get_weather' (id call_1) has arguments that are not valid JSON: {oops"
        ),
        Err(e) => panic!("unexpected error: {e}"),
        Ok(_) => panic!("expected an error for malformed tool arguments"),
    }
}

#[tokio::test]
async fn openai_complete_sends_every_role_and_tool() {
    let (port, log) = serve(vec![("/v1/chat/completions", 200, ok_body("ok"))]);

    let tool_call = ToolCall {
        id: "call_1".to_string(),
        name: "get_weather".to_string(),
        arguments: json!({"city": "Paris"}),
    };
    let request = CompletionRequest::new(
        vec![
            Message::system("sys"),
            Message::user("u"),
            Message::assistant("a").with_tool_calls(vec![tool_call]),
            Message::tool("call_1", "sunny"),
            Message::user("n").with_name("bob"),
        ],
        "gpt-4o-mini",
    )
    .with_tools(vec![ToolDefinition {
        name: "get_weather".to_string(),
        description: "Weather".to_string(),
        parameters: json!({"type": "object"}),
    }])
    .with_temperature(0.5)
    .with_max_tokens(10);

    provider(port).complete(request).await.unwrap();

    let body = request_json(&log);
    let messages = &body["messages"];
    assert_eq!(messages[0], json!({"role": "system", "content": "sys"}));
    assert_eq!(messages[1], json!({"role": "user", "content": "u"}));
    assert_eq!(messages[2]["role"], "assistant");
    assert_eq!(messages[2]["content"], "a");
    assert_eq!(
        messages[2]["tool_calls"],
        json!([{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
        }])
    );
    assert_eq!(
        messages[3],
        json!({"role": "tool", "content": "sunny", "tool_call_id": "call_1"})
    );
    assert_eq!(messages[4]["name"], "bob");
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
    assert_eq!(body["max_tokens"], 10);
}

#[tokio::test]
async fn openai_complete_reasoning_model_uses_max_completion_tokens() {
    let (port, log) = serve(vec![("/v1/chat/completions", 200, ok_body("ok"))]);
    provider(port)
        .complete(hi_request("gpt-5").with_max_tokens(10))
        .await
        .unwrap();

    let body = request_json(&log);
    assert_eq!(body["max_completion_tokens"], 10);
    assert!(body.get("max_tokens").is_none());
}

#[tokio::test]
async fn openai_complete_response_format_from_extras() {
    let (port, log) = serve(vec![("/v1/chat/completions", 200, ok_body("ok"))]);

    let mut request = hi_request("gpt-4o-mini");
    request.extras.insert(
        "response_format".to_string(),
        json!({"type": "json_object"}),
    );
    provider(port).complete(request).await.unwrap();

    assert_eq!(
        request_json(&log)["response_format"],
        json!({"type": "json_object"})
    );
}

#[tokio::test]
async fn openai_complete_response_schema_strict_only_when_it_can_be() {
    // Every property is required: the schema meets strict mode.
    let strict_schema = json!({
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"]
    });
    let (port, log) = serve(vec![("/v1/chat/completions", 200, ok_body("ok"))]);
    provider(port)
        .complete(hi_request("gpt-4o-mini").with_response_schema(strict_schema))
        .await
        .unwrap();
    let format = request_json(&log)["response_format"].clone();
    assert_eq!(format["type"], "json_schema");
    assert_eq!(format["json_schema"]["name"], "structured_output");
    assert_eq!(format["json_schema"]["strict"], true);
    assert_eq!(
        format["json_schema"]["schema"]["additionalProperties"],
        false
    );

    // An optional property cannot meet strict mode: the schema goes unchanged.
    let loose_schema = json!({
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
        "required": ["a"]
    });
    let (port, log) = serve(vec![("/v1/chat/completions", 200, ok_body("ok"))]);
    provider(port)
        .complete(hi_request("gpt-4o-mini").with_response_schema(loose_schema.clone()))
        .await
        .unwrap();
    let format = request_json(&log)["response_format"].clone();
    assert_eq!(format["json_schema"]["strict"], false);
    assert_eq!(format["json_schema"]["schema"], loose_schema);
}

#[tokio::test]
async fn openai_complete_stream_error_status_redacts_key() {
    let (port, _log) = serve(vec![(
        "/v1/chat/completions",
        403,
        "denied test-key".to_string(),
    )]);

    match provider(port)
        .complete_stream(hi_request("gpt-4o-mini"))
        .await
    {
        Err(AgentError::ApiError(m)) => {
            assert!(m.starts_with("OpenAI API error (403): "), "message: {m}");
            assert!(!m.contains("test-key"), "key leaked: {m}");
        }
        Err(e) => panic!("unexpected error: {e}"),
        Ok(_) => panic!("expected an error for status 403"),
    }
}

#[tokio::test]
async fn openai_complete_stream_connection_refused_redacts_key() {
    // Port 1 on loopback has no listener: the connection is refused.
    let provider = OpenAIProvider::with_base_url("test-key", "http://127.0.0.1:1").unwrap();

    match provider.complete_stream(hi_request("gpt-4o-mini")).await {
        Err(AgentError::ApiError(m)) => {
            assert!(!m.is_empty(), "empty error text");
            assert!(!m.contains("test-key"), "key leaked: {m}");
        }
        Err(e) => panic!("unexpected error: {e}"),
        Ok(_) => panic!("expected a connection error"),
    }
}

#[tokio::test]
async fn openai_complete_stream_connection_refused_with_empty_key() {
    let provider = OpenAIProvider::with_base_url("", "http://127.0.0.1:1").unwrap();

    match provider.complete_stream(hi_request("gpt-4o-mini")).await {
        Err(AgentError::ApiError(m)) => assert!(!m.is_empty(), "empty error text"),
        Err(e) => panic!("unexpected error: {e}"),
        Ok(_) => panic!("expected a connection error"),
    }
}

#[tokio::test]
async fn openai_complete_error_with_empty_key_keeps_body() {
    let (port, _log) = serve(vec![("/v1/chat/completions", 400, "plain".to_string())]);
    let provider = OpenAIProvider::with_base_url("", format!("http://127.0.0.1:{port}")).unwrap();

    match provider.complete(hi_request("gpt-4o-mini")).await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "OpenAI API error (400): plain"),
        Err(e) => panic!("unexpected error: {e}"),
        Ok(_) => panic!("expected an error for status 400"),
    }
}

#[test]
fn openai_new_names_provider_and_lists_models() {
    let provider = OpenAIProvider::new("test-key").unwrap();
    assert_eq!(provider.provider_name(), "openai");
    assert_eq!(
        provider.supported_models(),
        vec![
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4-turbo",
            "gpt-4",
            "gpt-3.5-turbo",
            "o1",
            "o1-mini",
        ]
    );
}

#[tokio::test]
async fn openai_stream_idle_timeout_setter_is_chainable() {
    // The setter only stores the value; a request still works after it.
    let (port, log) = serve(vec![("/v1/chat/completions", 200, ok_body("ok"))]);
    provider(port)
        .with_stream_idle_timeout(Duration::from_secs(5))
        .complete(hi_request("gpt-4o-mini"))
        .await
        .unwrap();
    assert_eq!(request_json(&log)["model"], "gpt-4o-mini");
}
