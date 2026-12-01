//! Agent paths for `Output = String` and `Output = serde_json::Value` with no
//! output schema: builder errors, an unknown tool, the plain-text fallback, a
//! cancelled run, a static system prompt and an event bus. Scripted provider;
//! no network, no paid API.

use std::sync::{Arc, Mutex};

use agent::{
    Agent, AgentError, AgentEvent, AgentResult, CancellationToken, CompletionRequest,
    CompletionResponse, EventBus, LLMProvider, Role, StreamResponse, TokenUsage,
};
use async_trait::async_trait;

/// Replies in order, and records every request the agent sends.
#[derive(Clone)]
struct Scripted {
    replies: Arc<Mutex<Vec<CompletionResponse>>>,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

impl Scripted {
    fn new(replies: Vec<CompletionResponse>) -> Self {
        Self {
            replies: Arc::new(Mutex::new(replies)),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[async_trait]
impl LLMProvider for Scripted {
    fn provider_name(&self) -> &str {
        "scripted"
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

fn reply_with_tool(name: &str, id: &str) -> CompletionResponse {
    CompletionResponse {
        content: String::new(),
        tool_calls: Some(vec![agent::ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: serde_json::json!({}),
        }]),
        finish_reason: "tool_use".into(),
        usage: TokenUsage::default(),
        model: "test-model".into(),
        metadata: Default::default(),
    }
}

#[test]
fn builder_names_each_missing_field_for_string_output() {
    let no_provider = Agent::<(), String>::builder()
        .model("test-model")
        .deps(())
        .build()
        .err()
        .expect("provider is missing");
    assert_eq!(
        no_provider.to_string(),
        "Configuration error: Agent: provider missing"
    );

    let no_model = Agent::<(), String>::builder()
        .provider(Arc::new(Scripted::new(vec![])))
        .deps(())
        .build()
        .err()
        .expect("model is missing");
    assert_eq!(
        no_model.to_string(),
        "Configuration error: Agent: model missing"
    );

    let no_deps = Agent::<(), String>::builder()
        .provider(Arc::new(Scripted::new(vec![])))
        .model("test-model")
        .build()
        .err()
        .expect("deps are missing");
    assert_eq!(
        no_deps.to_string(),
        "Configuration error: Agent: deps missing"
    );
}

#[test]
fn builder_names_each_missing_field_for_value_output() {
    let no_provider = Agent::<(), serde_json::Value>::builder()
        .model("test-model")
        .deps(())
        .build()
        .err()
        .expect("provider is missing");
    assert_eq!(
        no_provider.to_string(),
        "Configuration error: Agent: provider missing"
    );

    let no_model = Agent::<(), serde_json::Value>::builder()
        .provider(Arc::new(Scripted::new(vec![])))
        .deps(())
        .build()
        .err()
        .expect("model is missing");
    assert_eq!(
        no_model.to_string(),
        "Configuration error: Agent: model missing"
    );

    let no_deps = Agent::<(), serde_json::Value>::builder()
        .provider(Arc::new(Scripted::new(vec![])))
        .model("test-model")
        .build()
        .err()
        .expect("deps are missing");
    assert_eq!(
        no_deps.to_string(),
        "Configuration error: Agent: deps missing"
    );
}

#[tokio::test]
async fn unknown_tool_call_reaches_the_model_as_an_error_result() {
    let provider = Scripted::new(vec![
        reply_with_tool("missing_tool", "call-1"),
        reply("done"),
    ]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(Arc::new(provider.clone()))
        .model("test-model")
        .deps(())
        .build()
        .unwrap();

    let out = agent.run("hi").await.unwrap();
    assert_eq!(out, "done");

    let requests = provider.requests.lock().unwrap();
    let last = requests.last().expect("a second LLM call was made");
    let tool_msg = last
        .messages
        .iter()
        .find(|m| m.role == Role::Tool && m.tool_call_id.as_deref() == Some("call-1"))
        .expect("the tool result is sent back to the model");
    assert_eq!(
        tool_msg.content,
        r#"{"error":"Tool not found: missing_tool"}"#
    );
}

#[tokio::test]
async fn plain_text_reply_is_the_string_output_without_a_schema() {
    let agent: Agent<(), String> = Agent::builder()
        .provider(Arc::new(Scripted::new(vec![reply("not json at all")])))
        .model("test-model")
        .deps(())
        .build()
        .unwrap();

    assert_eq!(agent.run("hi").await.unwrap(), "not json at all");
}

#[tokio::test]
async fn value_output_without_a_schema_keeps_json_and_plain_text() {
    let provider = Scripted::new(vec![reply(r#"{"city":"Taipei"}"#), reply("hi there")]);
    let agent: Agent<(), serde_json::Value> = Agent::builder()
        .provider(Arc::new(provider.clone()))
        .model("test-model")
        .deps(())
        .build()
        .unwrap();

    let json_out = agent.run("first").await.unwrap();
    assert_eq!(json_out, serde_json::json!({"city": "Taipei"}));

    let text_out = agent.run("second").await.unwrap();
    assert_eq!(text_out, serde_json::Value::String("hi there".into()));

    // No output schema: no response schema is sent to the provider.
    let requests = provider.requests.lock().unwrap();
    assert!(requests.iter().all(|r| r.response_schema.is_none()));
}

#[tokio::test]
async fn cancelled_token_stops_a_string_run_before_the_provider() {
    let provider = Scripted::new(vec![reply("never sent")]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(Arc::new(provider.clone()))
        .model("test-model")
        .deps(())
        .cancellation_token(CancellationToken::cancelled_now())
        .build()
        .unwrap();

    let err = agent.run("hi").await.unwrap_err();
    assert_eq!(err.to_string(), "Operation cancelled");
    assert!(provider.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn cancelled_token_stops_a_value_run_before_the_provider() {
    let provider = Scripted::new(vec![reply("never sent")]);
    let agent: Agent<(), serde_json::Value> = Agent::builder()
        .provider(Arc::new(provider.clone()))
        .model("test-model")
        .deps(())
        .cancellation_token(CancellationToken::cancelled_now())
        .build()
        .unwrap();

    let err = agent.run("hi").await.unwrap_err();
    assert_eq!(err.to_string(), "Operation cancelled");
    assert!(provider.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn static_system_prompt_and_event_bus_reach_a_string_run() {
    let bus: Arc<EventBus<AgentEvent>> = Arc::new(EventBus::new());
    let provider = Scripted::new(vec![reply("ok")]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(Arc::new(provider.clone()))
        .model("test-model")
        .deps(())
        .system_prompt("Be brief.")
        .events(bus)
        .build()
        .unwrap();

    assert_eq!(agent.run("hi").await.unwrap(), "ok");

    let requests = provider.requests.lock().unwrap();
    let first = requests[0].messages.first().expect("a system message");
    assert_eq!(first.role, Role::System);
    assert_eq!(first.content, "Be brief.");
}

#[tokio::test]
async fn string_run_without_revision_budget_returns_original_error() {
    let provider = Scripted::new(vec![reply("")]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(Arc::new(provider.clone()))
        .model("test-model")
        .deps(())
        .max_revisions(0)
        .system_prompt_fn(|_| "sys".into())
        .build()
        .unwrap();

    let err = agent.run("hi").await.unwrap_err();
    assert!(
        matches!(&err, AgentError::MalformedLLMResponse(m) if m == "empty final reply"),
        "expected the original MalformedLLMResponse, got {err:?}"
    );

    // The system prompt from the closure reaches the provider as the first message.
    let requests = provider.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    let first = requests[0].messages.first().expect("a system message");
    assert_eq!(first.role, Role::System);
    assert_eq!(first.content, "sys");
}

#[tokio::test]
async fn string_run_retries_then_exceeds_revision_budget() {
    let provider = Scripted::new(vec![reply(""), reply("  ")]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(Arc::new(provider.clone()))
        .model("test-model")
        .deps(())
        .max_revisions(1)
        .build()
        .unwrap();

    let err = agent.run("hi").await.unwrap_err();
    assert!(
        matches!(&err, AgentError::MaxRevisionsExceeded(1)),
        "expected MaxRevisionsExceeded(1), got {err:?}"
    );

    // One first call, one retry; the retry carries the feedback message.
    let requests = provider.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let feedback = requests[1].messages.last().expect("a feedback message");
    assert_eq!(feedback.role, Role::User);
    let cause = AgentError::MalformedLLMResponse("empty final reply".into()).to_string();
    assert_eq!(
        feedback.content,
        format!(
            "Your previous reply could not be used: {cause}. Reply with JSON that matches the response schema exactly — no prose, no code fences."
        )
    );
}
