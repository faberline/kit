//! End-to-end check that `Agent::run` publishes a typed event stream
//! to every subscriber attached via `AgentBuilder::events`.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent::{
    Agent, AgentError, AgentEvent, AgentResult, CancellationToken, CompletionRequest,
    CompletionResponse, EventBus, LLMProvider, Schema, StreamResponse, ToolCall, ToolSpec,
};
use async_trait::async_trait;
use serde::Deserialize;

#[derive(Clone)]
struct ScriptedProvider {
    replies: Arc<Mutex<Vec<CompletionResponse>>>,
}

#[async_trait]
impl LLMProvider for ScriptedProvider {
    fn provider_name(&self) -> &str {
        "scripted"
    }
    fn supported_models(&self) -> Vec<String> {
        vec!["test-model".into()]
    }
    async fn complete(&self, _req: CompletionRequest) -> AgentResult<CompletionResponse> {
        let mut q = self.replies.lock().unwrap();
        if q.is_empty() {
            return Err(AgentError::LLMError("no scripted reply left".into()));
        }
        Ok(q.remove(0))
    }
    async fn complete_stream(&self, _req: CompletionRequest) -> AgentResult<StreamResponse> {
        Err(AgentError::NotSupported("stream".into()))
    }
    fn validate_model(&self, _model: &str) -> AgentResult<()> {
        Ok(())
    }
}

fn reply(content: &str) -> CompletionResponse {
    CompletionResponse::new(content.to_string(), "test-model")
}

fn reply_with_tool(name: &str, args: serde_json::Value, id: &str) -> CompletionResponse {
    CompletionResponse::new(String::new(), "test-model")
        .with_tool_calls(vec![ToolCall::new(id.to_string(), name.to_string(), args)])
        .with_finish_reason("tool_use")
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct WeatherReport {
    city: String,
    temp_c: i32,
}

fn weather_schema() -> Schema {
    Schema::object()
        .field("city", Schema::string())
        .field("temp_c", Schema::integer())
        .required(&["city", "temp_c"])
        .build()
}

#[tokio::test(flavor = "current_thread")]
async fn happy_run_emits_typed_event_stream() {
    let bus: Arc<EventBus<AgentEvent>> = Arc::new(EventBus::new());
    let mut sub = bus.subscribe();

    let provider = Arc::new(ScriptedProvider {
        replies: Arc::new(Mutex::new(vec![
            reply_with_tool("echo", serde_json::json!({"msg": "hi"}), "call_1"),
            reply(r#"{"city":"Taipei","temp_c":24}"#),
        ])),
    });

    let tool = ToolSpec::new(
        "echo",
        "Echo a message",
        serde_json::json!({
            "type": "object",
            "properties": {"msg": {"type": "string"}},
            "required": ["msg"],
        }),
        |_: (), args: serde_json::Value| async move { Ok(serde_json::json!({"echoed": args})) },
    );

    let agent: Agent<(), WeatherReport> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .tool(tool)
        .output_schema(weather_schema())
        .events(bus.clone())
        .build()
        .unwrap();

    agent.run("trace me").await.unwrap();
    let events = sub.try_drain();

    // We expect: RunStarted, LlmCallStarted, LlmCallCompleted (with one
    // tool call), ToolCallStarted, ToolCallCompleted, LlmCallStarted,
    // LlmCallCompleted (zero tool calls), RunCompleted.
    let names: Vec<&'static str> = events
        .iter()
        .map(|e| match e {
            AgentEvent::RunStarted { .. } => "run_started",
            AgentEvent::LlmCallStarted { .. } => "llm_call_started",
            AgentEvent::LlmCallCompleted { .. } => "llm_call_completed",
            AgentEvent::ToolCallStarted { .. } => "tool_call_started",
            AgentEvent::ToolCallCompleted { .. } => "tool_call_completed",
            AgentEvent::ToolCallFailed { .. } => "tool_call_failed",
            AgentEvent::ValidationFailed { .. } => "validation_failed",
            AgentEvent::RunCompleted { .. } => "run_completed",
            AgentEvent::RunFailed { .. } => "run_failed",
            _ => "other",
        })
        .collect();

    assert_eq!(
        names,
        vec![
            "run_started",
            "llm_call_started",
            "llm_call_completed",
            "tool_call_started",
            "tool_call_completed",
            "llm_call_started",
            "llm_call_completed",
            "run_completed",
        ],
        "got: {events:#?}"
    );

    // RunCompleted should report turns_used = 2 (one tool + one final).
    let Some(AgentEvent::RunCompleted {
        turns_used,
        revisions,
    }) = events.last()
    else {
        panic!("last event must be RunCompleted, got: {events:#?}");
    };
    assert_eq!(*turns_used, 2);
    assert_eq!(*revisions, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn validation_failure_emits_run_failed_event() {
    let bus: Arc<EventBus<AgentEvent>> = Arc::new(EventBus::new());
    let mut sub = bus.subscribe();

    let provider = Arc::new(ScriptedProvider {
        replies: Arc::new(Mutex::new(vec![reply(
            r#"{"city":"Taipei","temp_c":"twenty-four"}"#,
        )])),
    });

    let agent: Agent<(), WeatherReport> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .output_schema(weather_schema())
        .max_revisions(0)
        .events(bus.clone())
        .build()
        .unwrap();

    let err = agent.run("?").await.unwrap_err();
    assert!(matches!(err, AgentError::ValidationFailed(_)));

    let events = sub.try_drain();
    assert!(events
        .iter()
        .any(|e| matches!(e, AgentEvent::ValidationFailed { revision: 0, .. })));
    assert!(matches!(events.last(), Some(AgentEvent::RunFailed { .. })));
}

/// Asks for a tool in the first turn, and never answers the second one.
struct StuckProvider;

#[async_trait]
impl LLMProvider for StuckProvider {
    fn provider_name(&self) -> &str {
        "stuck"
    }
    fn supported_models(&self) -> Vec<String> {
        vec!["test-model".into()]
    }
    async fn complete(&self, req: CompletionRequest) -> AgentResult<CompletionResponse> {
        if req.messages.len() > 1 {
            std::future::pending::<()>().await;
        }
        Ok(reply_with_tool("missing", serde_json::json!({}), "call_1"))
    }
    async fn complete_stream(&self, _req: CompletionRequest) -> AgentResult<StreamResponse> {
        Err(AgentError::NotSupported("stream".into()))
    }
}

fn last_event(events: &[AgentEvent]) -> (u32, &str) {
    match events.last() {
        Some(AgentEvent::RunFailed {
            turns_used, error, ..
        }) => (*turns_used, error),
        other => panic!("last event must be RunFailed, got: {other:?}"),
    }
}

/// Before, a run that a limit stopped had no final event (#1652).
#[tokio::test(start_paused = true)]
async fn a_timeout_or_a_cancel_emits_run_failed() {
    let bus: Arc<EventBus<AgentEvent>> = Arc::new(EventBus::new());
    let mut sub = bus.subscribe();
    let token = CancellationToken::new();
    let builder = || {
        Agent::<(), String>::builder()
            .provider(Arc::new(StuckProvider))
            .model("test-model")
            .deps(())
            .events(bus.clone())
    };

    let agent = builder().timeout(Duration::from_secs(1)).build().unwrap();
    let err = agent.run("wait").await.unwrap_err();
    assert!(matches!(err, AgentError::Timeout(_)), "{err:?}");
    let events = sub.try_drain();
    assert!(matches!(events[0], AgentEvent::RunStarted { .. }));
    assert_eq!(last_event(&events), (2, err.to_string().as_str()));

    let agent = builder().cancellation_token(token.clone()).build().unwrap();
    let cancel = async {
        tokio::time::sleep(Duration::from_secs(1)).await;
        token.cancel();
    };
    let (result, ()) = tokio::join!(agent.run("wait"), cancel);
    let err = result.unwrap_err();
    assert!(matches!(err, AgentError::Cancelled), "{err:?}");
    assert_eq!(last_event(&sub.try_drain()), (2, err.to_string().as_str()));

    // A run that never started has no events.
    let err = agent.run("wait").await.unwrap_err();
    assert!(matches!(err, AgentError::Cancelled), "{err:?}");
    assert!(sub.try_drain().is_empty());
}
