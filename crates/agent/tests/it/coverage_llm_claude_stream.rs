//! Coverage of the Claude provider's streaming path: the request body of a
//! stream and the chunks it yields, checked against a local server on
//! 127.0.0.1 (no real provider, no key).

use agent::{AgentError, CompletionRequest, LLMProvider, Message};
use futures::StreamExt;
use serde_json::json;

use crate::coverage_llm_claude_support::{claude, sent_body, serve, tool_def};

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
    // Nothing listens on port 1.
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
