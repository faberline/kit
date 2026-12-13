//! A provider sends the same body to a call with a stream and to a call without one.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc::{channel, Receiver};

use agent::llm::{
    ClaudeProvider, CompletionRequest, GeminiProvider, LLMProvider, OpenAIProvider, ToolDefinition,
};
use agent::Message;
use serde_json::{json, Value};

/// A server that refuses each request, and the bodies that it gets.
fn serve() -> (String, Receiver<Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (send, bodies) = channel();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut data = Vec::new();
            let body = loop {
                let mut part = [0; 4096];
                let n = stream.read(&mut part).unwrap();
                data.extend_from_slice(&part[..n]);
                let text = String::from_utf8_lossy(&data);
                let body = text.split_once("\r\n\r\n").map(|(_, body)| body);
                if let Some(Ok(body)) = body.map(serde_json::from_str::<Value>) {
                    break body;
                }
            };
            let reply = "HTTP/1.1 400 Bad\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            stream.write_all(reply.as_bytes()).unwrap();
            if send.send(body).is_err() {
                return;
            }
        }
    });
    (base, bodies)
}

/// The body of a call without a stream. The body of a stream differs only in `stream`.
async fn body_of(
    provider: &dyn LLMProvider,
    bodies: &Receiver<Value>,
    request: &CompletionRequest,
) -> Value {
    assert!(provider.complete(request.clone()).await.is_err());
    let body = bodies.recv().unwrap();
    assert!(provider.complete_stream(request.clone()).await.is_err());
    let mut stream = bodies.recv().unwrap();
    if provider.provider_name() != "google" {
        let flag = stream.as_object_mut().unwrap().remove("stream");
        assert_eq!(flag, Some(json!(true)));
    }
    assert_eq!(body, stream, "{}", provider.provider_name());
    assert_eq!(body.get("stream"), None);
    body
}

#[tokio::test]
async fn a_stream_has_the_same_request_body() {
    let (base, bodies) = serve();
    let claude = ClaudeProvider::with_base_url("key", base.as_str()).unwrap();
    let openai = OpenAIProvider::with_base_url("key", base.as_str()).unwrap();
    let gemini = GeminiProvider::with_base_url("key", base.as_str()).unwrap();
    let tool = ToolDefinition::new("t", "d", json!({"type": "object", "properties": {}}));
    let choice = json!({"type": "any"});
    for provider in [&claude as &dyn LLMProvider, &openai, &gemini] {
        let name = provider.provider_name();
        let plain = CompletionRequest::new(vec![Message::system("s"), Message::user("a")], "m");
        let first = body_of(provider, &bodies, &plain).await;

        // The names of the provider keep their values.
        let mut request = plain.clone();
        for own in ["model", "messages", "stream", "tools"] {
            request = request.with_extra(own, json!("x"));
        }
        assert_eq!(body_of(provider, &bodies, &request).await, first, "{name}");

        // Another name gets into the body.
        let mut request = plain
            .with_max_tokens(7)
            .with_extra("tool_choice", choice.clone())
            .with_extra("seed", json!(1));
        request.tools = Some(vec![tool.clone()]);
        request.temperature = Some(0.5);
        let body = body_of(provider, &bodies, &request).await;
        assert_eq!(body["tool_choice"], choice, "{name}");
        assert_eq!(body["seed"], 1, "{name}");
    }

    // `max_tokens` of Claude: the field of the request, the extra one, the default.
    let request = CompletionRequest::new(vec![Message::user("a")], "m");
    let default = body_of(&claude, &bodies, &request).await;
    assert!(default["max_tokens"].as_u64().unwrap() > 100);
    let request = request.with_extra("max_tokens", json!(9));
    assert_eq!(body_of(&claude, &bodies, &request).await["max_tokens"], 9);
    let request = request.with_max_tokens(7);
    assert_eq!(body_of(&claude, &bodies, &request).await["max_tokens"], 7);
}
