//! Structured output and cancellation/timeout helpers: the lines of
//! `structured.rs` and `cancellation_timeout.rs` that the unit tests do not
//! reach, with exact values and exact error texts. Scripted provider; no
//! network, no paid API.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent::structured::{
    complete_structured, extract_structured_content, inject_schema_for_provider, validate_json,
};
use agent::{
    run_until_cancelled, run_with_deadline, with_timeout, AgentError, AgentResult,
    CancellationSnapshot, CancellationToken, CompletionRequest, CompletionResponse, LLMProvider,
    Message, StreamResponse, TokenUsage, ToolCall,
};
use async_trait::async_trait;
use serde_json::json;

/// Replies in order, and records every request the provider receives.
#[derive(Clone)]
struct Scripted {
    name: &'static str,
    replies: Arc<Mutex<Vec<CompletionResponse>>>,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

impl Scripted {
    fn new(name: &'static str, replies: Vec<CompletionResponse>) -> Self {
        Self {
            name,
            replies: Arc::new(Mutex::new(replies)),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[async_trait]
impl LLMProvider for Scripted {
    fn provider_name(&self) -> &str {
        self.name
    }
    fn supported_models(&self) -> Vec<String> {
        vec!["test-model".into()]
    }
    async fn complete(&self, req: CompletionRequest) -> AgentResult<CompletionResponse> {
        self.requests.lock().unwrap().push(req);
        let mut q = self.replies.lock().unwrap();
        if q.is_empty() {
            return Err(AgentError::LLMError("no scripted reply left".into()));
        }
        Ok(q.remove(0))
    }
    async fn complete_stream(&self, _req: CompletionRequest) -> AgentResult<StreamResponse> {
        Err(AgentError::NotSupported("stream".into()))
    }
}

fn reply(content: &str) -> CompletionResponse {
    CompletionResponse {
        content: content.to_string(),
        tool_calls: None,
        finish_reason: "stop".into(),
        usage: TokenUsage::default(),
        model: "test-model".into(),
        metadata: Default::default(),
    }
}

fn reply_with_tool(name: &str, args: serde_json::Value) -> CompletionResponse {
    CompletionResponse {
        content: String::new(),
        tool_calls: Some(vec![ToolCall {
            id: "1".into(),
            name: name.to_string(),
            arguments: args,
        }]),
        finish_reason: "tool_use".into(),
        usage: TokenUsage::default(),
        model: "test-model".into(),
        metadata: Default::default(),
    }
}

fn req() -> CompletionRequest {
    CompletionRequest::new(vec![Message::user("q")], "test-model")
}

fn schema() -> serde_json::Value {
    json!({"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}})
}

#[test]
fn inject_schema_unknown_provider_is_unchanged() {
    let (r, tool) = inject_schema_for_provider(req(), &schema(), "mystery");
    assert!(!tool);
    assert!(r.tools.is_none());
    assert!(r.extras.is_empty());
    assert_eq!(r.messages.len(), 1);
}

#[test]
fn extract_tool_mode_falls_back_to_content() {
    assert_eq!(
        extract_structured_content(&reply("{\"a\":1}"), true).unwrap(),
        json!({"a": 1})
    );
    // A tool call with another name is ignored; the content is used.
    let mut r = reply_with_tool("other", json!({"x": 1}));
    r.content = "{\"a\":2}".into();
    assert_eq!(
        extract_structured_content(&r, true).unwrap(),
        json!({"a": 2})
    );
}

#[test]
fn extract_tool_mode_error_text() {
    let err = extract_structured_content(&reply("not json"), true).unwrap_err();
    assert!(err
        .to_string()
        .starts_with("Schema validation failed: No structured output found: "));
}

#[test]
fn extract_plain_mode_error_text() {
    let err = extract_structured_content(&reply("not json"), false).unwrap_err();
    assert!(err
        .to_string()
        .starts_with("Schema validation failed: Invalid JSON in response: "));
}

#[tokio::test]
async fn complete_structured_retries_then_succeeds() {
    let p = Scripted::new("openai", vec![reply("{\"n\":\"x\"}"), reply("{\"n\":2}")]);
    let (resp, value) = complete_structured(&p, req(), &schema(), 1).await.unwrap();
    assert_eq!(value, json!({"n": 2}));
    assert_eq!(resp.content, "{\"n\":2}");

    let requests = p.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].messages.len(), 1);
    assert_eq!(requests[1].messages.len(), 2);
    assert!(requests[1].messages[1]
        .content
        .starts_with("Your previous response had a validation error: "));
    assert!(requests[0].extras.contains_key("response_format"));
    assert!(requests[1].extras.contains_key("response_format"));
}

#[tokio::test]
async fn complete_structured_fails_after_retries() {
    let p = Scripted::new("openai", vec![reply("bad"), reply("bad")]);
    let err = complete_structured(&p, req(), &schema(), 1)
        .await
        .unwrap_err();
    assert!(err.to_string().starts_with(
        "Schema validation failed: Failed after 1 retries. Last error: Invalid JSON in response: "
    ));
    assert_eq!(p.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn complete_structured_zero_retries_makes_one_request() {
    let p = Scripted::new("openai", vec![reply("bad")]);
    let err = complete_structured(&p, req(), &schema(), 0)
        .await
        .unwrap_err();
    assert!(err
        .to_string()
        .starts_with("Schema validation failed: Failed after 0 retries. Last error: "));
    assert_eq!(p.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn complete_structured_schema_mismatch_error_is_kept() {
    // Valid JSON with the wrong type: the schema error is kept, not a parse error.
    let p = Scripted::new("openai", vec![reply("{\"n\":\"x\"}")]);
    let err = complete_structured(&p, req(), &schema(), 0)
        .await
        .unwrap_err();
    let text = err.to_string();
    assert!(text.starts_with("Schema validation failed: Failed after 0 retries. Last error: "));
    assert!(!text.contains("Invalid JSON"));
}

#[tokio::test]
async fn complete_structured_provider_error_propagates() {
    let p = Scripted::new("openai", vec![]);
    let err = complete_structured(&p, req(), &schema(), 1)
        .await
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "LLM provider error: no scripted reply left"
    );
}

#[tokio::test]
async fn complete_structured_anthropic_tool_mode() {
    let p = Scripted::new(
        "anthropic",
        vec![reply_with_tool("__structured_output", json!({"n": 3}))],
    );
    let (resp, value) = complete_structured(&p, req(), &schema(), 0).await.unwrap();
    assert_eq!(value, json!({"n": 3}));
    assert_eq!(resp.content, "{\"n\":3}");
    let requests = p.requests.lock().unwrap();
    let tools = requests[0].tools.as_ref().expect("tools injected");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "__structured_output");
}

#[test]
fn validate_json_bad_schema_text() {
    let err = validate_json(&json!({}), &json!({"type": "nonsense"})).unwrap_err();
    assert!(err
        .to_string()
        .starts_with("Schema validation failed: Invalid schema: "));
}

#[test]
fn token_default_is_not_cancelled() {
    assert!(!CancellationToken::default().is_cancelled());
}

#[tokio::test]
async fn token_cancelled_future_resolves_after_cancel() {
    let t = CancellationToken::new();
    t.cancel();
    tokio::time::timeout(Duration::from_secs(1), t.cancelled())
        .await
        .unwrap();
}

#[tokio::test]
async fn child_token_follows_parent_not_the_reverse() {
    let parent = CancellationToken::new();
    let child = parent.child();
    parent.cancel();
    tokio::time::timeout(Duration::from_secs(1), async {
        while !child.is_cancelled() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    let parent = CancellationToken::new();
    let child = parent.child();
    child.cancel();
    assert!(child.is_cancelled());
    assert!(!parent.is_cancelled());
}

#[tokio::test]
async fn run_with_deadline_pre_cancelled() {
    let r = run_with_deadline(
        async { 1 },
        &CancellationToken::cancelled_now(),
        Duration::from_secs(5),
    )
    .await;
    assert!(matches!(r, Err(AgentError::Cancelled)));
}

#[tokio::test]
async fn run_with_deadline_returns_value() {
    let token = CancellationToken::new();
    let v = run_with_deadline(async { 7 }, &token, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(v, 7);
}

#[tokio::test(start_paused = true)]
async fn run_with_deadline_times_out() {
    let token = CancellationToken::new();
    let r = run_with_deadline(std::future::pending::<u8>(), &token, Duration::from_secs(3)).await;
    assert!(matches!(r, Err(AgentError::Timeout(3))));
    let r = run_with_deadline(
        std::future::pending::<u8>(),
        &token,
        Duration::from_millis(10),
    )
    .await;
    assert!(matches!(r, Err(AgentError::Timeout(1))));
}

#[tokio::test]
async fn run_until_cancelled_and_with_timeout_values() {
    let v = run_until_cancelled(async { 5 }, &CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(v, 5);
    let v = with_timeout(async { 6 }, Duration::from_secs(1))
        .await
        .unwrap();
    assert_eq!(v, 6);
}

#[test]
fn snapshot_serde_and_deserialize_error() {
    assert_eq!(
        serde_json::to_string(&CancellationSnapshot { cancelled: true }).unwrap(),
        "{\"cancelled\":true}"
    );
    assert!(
        serde_json::from_str::<CancellationToken>("{\"cancelled\":true}")
            .unwrap()
            .is_cancelled()
    );
    assert!(serde_json::from_str::<CancellationToken>("{}").is_err());
}
