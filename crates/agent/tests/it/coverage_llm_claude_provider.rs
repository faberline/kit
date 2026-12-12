//! Coverage of the Claude provider's non-streaming path: request bodies, response
//! mapping and errors, checked against a local server on 127.0.0.1 (no real
//! provider, no key).

use agent::{AgentError, ClaudeProvider, CompletionRequest, LLMProvider, Message, Role, ToolCall};
use serde_json::json;

use crate::coverage_llm_claude_support::{
    claude, msg_json, sent_body, serve, serve_text_reply, text_blocks, tool_def,
};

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
    assert_eq!(body["max_tokens"], 16000);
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
        "",
    )
    .with_temperature(0.5)
    .with_max_tokens(10);
    claude(port).complete(request).await.unwrap();

    let body = sent_body(&log);
    assert_eq!(body["system"], "s1\n\ns2");
    assert_eq!(body["temperature"], 0.5);
    assert_eq!(body["max_tokens"], 10);
    assert_eq!(body["model"], "claude-sonnet-5-5");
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
    let tool_call = ToolCall::new("t1", "f", json!({"a": 1}));
    let request = CompletionRequest::new(
        vec![
            Message::user("u"),
            Message::assistant("").with_tool_calls(vec![tool_call]),
            Message::tool("t1", "res"),
            Message::assistant("txt"),
            Message::new(Role::Tool, "r"),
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

/// An empty message is not sent, and parallel tool results share one message
/// (#1636).
#[tokio::test]
async fn claude_complete_leaves_out_an_empty_message() {
    let (port, log) = serve_text_reply();
    let request = CompletionRequest::new(
        vec![
            Message::user("u"),
            Message::assistant(""),
            Message::tool("t1", "1"),
            Message::tool("t2", "2"),
        ],
        "claude-x",
    );
    claude(port).complete(request).await.unwrap();

    assert_eq!(
        sent_body(&log)["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "u"}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "1"},
                {"type": "tool_result", "tool_use_id": "t2", "content": "2"}
            ]}
        ])
    );
}

/// A refusal has no useful text, so it is an error (#1636).
#[tokio::test]
async fn claude_complete_refusal_is_an_error() {
    let (port, _log) = serve(
        200,
        "application/json",
        &msg_json(Some("refusal"), json!([])),
    );
    let err = claude(port)
        .complete(CompletionRequest::new(vec![Message::user("u")], "claude-x"))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, AgentError::ApiError(m) if m.contains("refusal")),
        "{err:?}"
    );
}

#[tokio::test]
async fn claude_complete_skips_an_unknown_block() {
    let reply = msg_json(
        Some("end_turn"),
        json!([
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": "answer"}
        ]),
    );
    let (port, _log) = serve(200, "application/json", &reply);
    let res = claude(port)
        .complete(CompletionRequest::new(vec![Message::user("u")], "claude-x"))
        .await
        .unwrap();
    assert_eq!(res.content, "answer");
    assert!(res.tool_calls.is_none(), "{:?}", res.tool_calls);
    assert_eq!(res.finish_reason, "stop");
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
async fn provider_validate_model_and_builders() {
    claude(1).validate_model("claude-haiku-5-5").unwrap();

    match claude(1).validate_model("nope") {
        Err(AgentError::ModelNotFound(message)) => assert_eq!(
            message,
            "Model 'nope' is not supported by provider 'anthropic'"
        ),
        other => panic!("expected ModelNotFound, got {other:?}"),
    }

    assert_eq!(
        ClaudeProvider::new("k").unwrap().provider_name(),
        "anthropic"
    );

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
