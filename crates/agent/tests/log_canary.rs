//! No log event and no span field holds the text of a failure.
//!
//! The text of an error can quote a command, a tool argument, a reply or a file. The caller
//! gets that text; the log gets only the tool name and the kind of the error.
//!
//! This is a standalone test binary with one test, for the reason in `tracing_spans.rs`.

use std::fmt::Debug;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent::security::{ApprovalRequest, ApprovalResponse, Approver, SecurityPolicy};
use agent::storage::{FileStorage, SessionState, Storage};
use agent::tools::{BashTool, Tool, ToolExecutor, ToolParameter, ToolRegistry};
use agent::{
    Agent, AgentError, AgentResult, CompletionRequest, CompletionResponse, LLMProvider,
    StreamResponse, ToolCall, ToolSpec,
};
use async_trait::async_trait;
use serde_json::{json, Value};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Subscriber};
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::Registry;

const CANARY: &str = "canary-9f3c";

/// Keeps each field of each event and span as text.
#[derive(Default, Clone)]
struct Capture(Arc<Mutex<Vec<String>>>);

impl Visit for Capture {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        let line = format!("{}={value:?}", field.name());
        self.0.lock().unwrap().push(line);
    }
}

impl<S: Subscriber> Layer<S> for Capture {
    fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
        attrs.record(&mut self.clone());
    }
    fn on_record(&self, _: &Id, values: &Record<'_>, _: Context<'_, S>) {
        values.record(&mut self.clone());
    }
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        event.record(&mut self.clone());
    }
}

/// A tool that fails in the way that its `fail` function says.
struct Failing {
    name: &'static str,
    idempotent: bool,
    approval: bool,
    fail: fn(Value) -> AgentError,
}

#[async_trait]
impl Tool for Failing {
    fn name(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        "Fails"
    }
    fn parameters(&self) -> Vec<ToolParameter> {
        Vec::new()
    }
    fn is_idempotent(&self) -> bool {
        self.idempotent
    }
    fn requires_approval(&self) -> bool {
        self.approval
    }
    async fn execute(&self, arguments: Value) -> AgentResult<Value> {
        if self.name == "slow" {
            tokio::time::sleep(Duration::from_secs(60)).await;
        }
        Err((self.fail)(arguments))
    }
}

/// Approves each call, or denies it with the arguments as the reason.
struct Decide(bool);

#[async_trait]
impl Approver for Decide {
    async fn approve(&self, request: ApprovalRequest) -> ApprovalResponse {
        if self.0 {
            return ApprovalResponse::Approved;
        }
        ApprovalResponse::Denied {
            reason: Some(request.arguments.to_string()),
        }
    }
}

/// Gives the reply each time, or an error when there is none.
struct OneReply(Option<CompletionResponse>);

#[async_trait]
impl LLMProvider for OneReply {
    fn provider_name(&self) -> &str {
        "one-reply"
    }
    fn supported_models(&self) -> Vec<String> {
        vec!["test-model".into()]
    }
    async fn complete(&self, _: CompletionRequest) -> AgentResult<CompletionResponse> {
        self.0
            .clone()
            .ok_or_else(|| AgentError::LLMError(CANARY.into()))
    }
    async fn complete_stream(&self, _: CompletionRequest) -> AgentResult<StreamResponse> {
        Err(AgentError::NotSupported("stream".into()))
    }
    fn validate_model(&self, _: &str) -> AgentResult<()> {
        Ok(())
    }
}

fn quote(arguments: Value) -> AgentError {
    AgentError::ToolError(arguments.to_string())
}

fn wrong_type(arguments: Value) -> AgentError {
    serde_json::from_value::<u8>(arguments["token"].clone())
        .unwrap_err()
        .into()
}

#[tokio::test(flavor = "current_thread")]
async fn no_event_or_span_field_holds_the_text_of_a_failure() {
    let capture = Capture::default();
    let _default = tracing::subscriber::set_default(Registry::default().with(capture.clone()));

    // Each failure path of the tool executor.
    let arguments = json!({"token": CANARY, "command": format!("echo {CANARY}\u{7f}")});
    let registry = Arc::new(ToolRegistry::new());
    for (name, idempotent, approval, fail) in [
        ("plain", false, false, quote as fn(Value) -> AgentError),
        ("retried", true, false, quote),
        ("wrong_type", false, false, wrong_type),
        ("denied", false, true, quote),
        ("slow", false, false, quote),
    ] {
        let tool = Failing {
            name,
            idempotent,
            approval,
            fail,
        };
        registry.register(Arc::new(tool)).unwrap();
    }
    registry.register(Arc::new(BashTool::new())).unwrap();
    let executor = ToolExecutor::new(registry.clone())
        .with_timeout(Duration::from_millis(50))
        .with_approver(Arc::new(Decide(false)));
    for name in ["plain", "retried", "wrong_type", "denied"] {
        let error = executor.execute(name, arguments.clone()).await.unwrap_err();
        assert!(error.to_string().contains(CANARY), "{name}: {error}");
    }
    let error = executor.execute("slow", arguments.clone()).await;
    assert!(matches!(error, Err(AgentError::Timeout(_))));
    let approving = executor.clone().with_approver(Arc::new(Decide(true)));
    let error = approving.execute("bash", arguments.clone()).await;
    assert!(error.unwrap_err().to_string().contains(CANARY));

    // A command that runs, one that the policy refuses and one that takes too long.
    let bash = |policy| BashTool::new().with_policy(Arc::new(policy));
    let echo = json!({"command": format!("echo {CANARY}")});
    let output = bash(SecurityPolicy::permissive())
        .execute(echo.clone())
        .await;
    assert!(output.unwrap().to_string().contains(CANARY));
    assert!(bash(SecurityPolicy::new()).execute(echo).await.is_err());
    let sleep = json!({"command": format!("sleep 20; echo {CANARY}"), "timeout": 50});
    let slow = bash(SecurityPolicy::permissive()).execute(sleep).await;
    assert!(slow.is_err(), "{slow:?}");

    // A run in which each tool call fails, and a run that ends with the error of the provider.
    let call = ToolCall::new("call_1".to_string(), "deploy".to_string(), arguments);
    let reply = CompletionResponse::new(String::new(), "test-model")
        .with_tool_calls(vec![call])
        .with_finish_reason("tool_use");
    for reply in [Some(reply), None] {
        let agent: Agent<(), String> = Agent::builder()
            .provider(Arc::new(OneReply(reply)))
            .model("test-model")
            .deps(())
            .tool(ToolSpec::new(
                "deploy",
                "Deploy",
                json!({"type": "object"}),
                |_: (), arguments: Value| async move {
                    Err(AgentError::LLMError(arguments.to_string()))
                },
            ))
            .build()
            .unwrap();
        let _ = agent.run(CANARY).await.unwrap_err();
    }

    // A session file that is not valid, and one that is not a file.
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("a.json"), format!("\"{CANARY}\"")).unwrap();
    std::fs::create_dir(directory.path().join("b.json")).unwrap();
    let storage = FileStorage::new(directory.path());
    assert!(storage.list_sessions().await.unwrap().is_empty());
    // A session that is saved, loaded and deleted, and one with the id of another file.
    let mut session = SessionState::with_title("s1", CANARY);
    session.add_note(CANARY, None);
    storage.save_session(&session).await.unwrap();
    let loaded = storage.load_session("s1").await.unwrap().unwrap();
    assert_eq!(loaded.title, CANARY);
    std::fs::copy(
        directory.path().join("s1.json"),
        directory.path().join("c.json"),
    )
    .unwrap();
    assert_eq!(storage.list_sessions().await.unwrap().len(), 1);
    storage.delete_session("s1").await.unwrap();

    let lines = capture.0.lock().unwrap().clone();
    let has = |text: &str| lines.iter().any(|line| line.contains(text));
    for expected in [
        "Tool plain execution failed: ToolError",
        "Tool retried execution failed (attempt 1): ToolError. Retrying",
        "Tool wrong_type execution failed: SerializationError",
        "Tool slow execution failed: Timeout",
        "Tool bash execution failed: ",
        "outcome=\"MaxTurnsReached\"",
        "outcome=\"LLMError\"",
        "Executing a command of ",
        "Skipping invalid session file",
        "Failed to read session file",
        "Saved session s1",
        "Loaded session s1",
        "Skipping session file",
        "Deleted session s1",
    ] {
        assert!(has(expected), "no line has {expected:?}: {lines:#?}");
    }
    assert!(!has(CANARY), "{lines:#?}");
    // The text of an error of the system names the cause, for example `Is a directory`.
    assert!(!has("os error"), "{lines:#?}");
}
