//! Integration tests that cover the non-test lines of
//! `src/tools/set_grouping.rs`, `registry.rs`, `tool.rs` and `text.rs`
//! that are reachable from outside the crate.
//! Each test asserts an exact value or an exact error text.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use agent::tools::ToolDefinition;
use agent::{
    AgentError, GroupingState, SetGroupingTool, Tool, ToolExecutor, ToolParameter, ToolRegistry,
};
use async_trait::async_trait;
use serde_json::json;
use tokio::sync::Mutex;

/// A tool with a configurable name and two parameters: one required, one optional.
struct NamedTool {
    name: &'static str,
}

#[async_trait]
impl Tool for NamedTool {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &str {
        "named"
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "req".to_string(),
                description: "required one".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "opt".to_string(),
                description: "optional one".to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> agent::AgentResult<serde_json::Value> {
        Ok(arguments)
    }
}

/// A tool that never finishes within a short timeout.
struct SlowTool;

#[async_trait]
impl Tool for SlowTool {
    fn name(&self) -> &str {
        "slow"
    }

    fn description(&self) -> &str {
        "slow"
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        Vec::new()
    }

    async fn execute(
        &self,
        _arguments: serde_json::Value,
    ) -> agent::AgentResult<serde_json::Value> {
        tokio::time::sleep(Duration::from_secs(60)).await;
        Ok(json!({}))
    }
}

/// An idempotent tool that counts its calls and always fails.
struct AlwaysFailingIdempotent {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Tool for AlwaysFailingIdempotent {
    fn name(&self) -> &str {
        "always_failing"
    }

    fn description(&self) -> &str {
        "always fails"
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        Vec::new()
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    async fn execute(
        &self,
        _arguments: serde_json::Value,
    ) -> agent::AgentResult<serde_json::Value> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(AgentError::ToolError("boom".into()))
    }
}

fn executor_with(tool: Arc<dyn Tool>) -> ToolExecutor {
    let registry = Arc::new(ToolRegistry::new());
    registry.register(tool).unwrap();
    ToolExecutor::new(registry)
}

// ---------- ToolRegistry ----------

#[test]
fn registry_register_duplicate_name_is_rejected() {
    let registry = ToolRegistry::new();
    registry
        .register(Arc::new(NamedTool { name: "a" }))
        .unwrap();

    let err = registry
        .register(Arc::new(NamedTool { name: "a" }))
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "Validation failed: Tool 'a' is already registered"
    );
    assert_eq!(registry.count(), 1);
}

#[test]
fn registry_unregister_unknown_name_is_rejected() {
    let registry = ToolRegistry::new();
    let err = registry.unregister("zzz").unwrap_err();
    assert_eq!(err.to_string(), "Tool not found: Tool 'zzz' not found");
}

#[test]
fn registry_get_and_contains_unknown() {
    let registry = ToolRegistry::new();
    assert!(registry.get("zzz").is_none());
    assert!(!registry.contains("zzz"));
}

#[test]
fn registry_tool_names_and_clear() {
    let registry = ToolRegistry::new();
    registry
        .register(Arc::new(NamedTool { name: "a" }))
        .unwrap();
    registry
        .register(Arc::new(NamedTool { name: "b" }))
        .unwrap();

    let mut names = registry.tool_names();
    names.sort();
    assert_eq!(names, vec!["a".to_string(), "b".to_string()]);
    assert_eq!(registry.count(), 2);

    registry.clear();
    assert_eq!(registry.count(), 0);
    assert!(registry.tool_names().is_empty());
}

#[test]
fn registry_default_is_empty() {
    assert_eq!(ToolRegistry::default().count(), 0);
}

// ---------- Tool trait and ToolDefinition ----------

#[test]
fn tool_definition_matches_tool() {
    let definition = NamedTool { name: "n" }.definition();
    assert_eq!(definition.name, "n");
    assert_eq!(definition.description, "named");
    assert_eq!(definition.parameters.len(), 2);

    assert_eq!(
        definition.to_json_schema(),
        json!({
            "type": "object",
            "properties": {
                "req": {"type": "string", "description": "required one"},
                "opt": {"type": "integer", "description": "optional one"}
            },
            "required": ["req"]
        })
    );
}

#[test]
fn tool_definition_type_is_public() {
    let definition: ToolDefinition = NamedTool { name: "t" }.definition();
    assert_eq!(definition.name, "t");
}

#[test]
fn tool_validate_arguments_accepts_required_present() {
    let tool = NamedTool { name: "v" };
    assert!(tool.validate_arguments(&json!({"req": "x"})).is_ok());
}

#[test]
fn tool_validate_arguments_rejects_non_object() {
    let tool = NamedTool { name: "v" };
    let err = tool.validate_arguments(&json!("text")).unwrap_err();
    assert_eq!(
        err.to_string(),
        AgentError::InvalidArguments("Arguments must be an object".into()).to_string()
    );
}

#[test]
fn tool_validate_arguments_rejects_missing_required() {
    let tool = NamedTool { name: "v" };
    let err = tool.validate_arguments(&json!({"opt": 1})).unwrap_err();
    assert_eq!(
        err.to_string(),
        AgentError::InvalidArguments("Missing required parameter: req".into()).to_string()
    );
}

// ---------- ToolExecutor ----------

#[tokio::test]
async fn executor_unknown_tool_error_text() {
    let executor = ToolExecutor::new(Arc::new(ToolRegistry::new()));
    let err = executor.execute("nope", json!({})).await.unwrap_err();
    assert_eq!(err.to_string(), "Tool not found: nope");
}

#[tokio::test(start_paused = true)]
async fn executor_times_out_slow_tool() {
    let executor = executor_with(Arc::new(SlowTool)).with_timeout(Duration::from_secs(2));
    let err = executor.execute("slow", json!({})).await.unwrap_err();
    assert_eq!(err.to_string(), "Timeout after 2s");
}

#[tokio::test]
async fn executor_with_max_retries_zero_does_not_retry() {
    let calls = Arc::new(AtomicUsize::new(0));
    let executor = executor_with(Arc::new(AlwaysFailingIdempotent {
        calls: calls.clone(),
    }))
    .with_max_retries(0);

    let err = executor
        .execute("always_failing", json!({}))
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "Tool execution failed: boom");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn executor_with_max_retries_three_runs_four_times() {
    let calls = Arc::new(AtomicUsize::new(0));
    let executor = executor_with(Arc::new(AlwaysFailingIdempotent {
        calls: calls.clone(),
    }))
    .with_max_retries(3);

    let err = executor
        .execute("always_failing", json!({}))
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "Tool execution failed: boom");
    assert_eq!(calls.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn executor_clone_keeps_settings() {
    let calls = Arc::new(AtomicUsize::new(0));
    let executor = executor_with(Arc::new(AlwaysFailingIdempotent {
        calls: calls.clone(),
    }))
    .with_timeout(Duration::from_secs(2))
    .with_max_retries(0);

    let cloned = executor.clone();
    let err = cloned
        .execute("always_failing", json!({}))
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "Tool execution failed: boom");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

// ---------- SetGroupingTool ----------

#[tokio::test]
async fn set_grouping_rejects_missing_groups() {
    let state = Arc::new(Mutex::new(GroupingState::default()));
    let tool = SetGroupingTool::new(state.clone());

    let err = tool.execute(json!({})).await.unwrap_err();
    assert!(matches!(err, AgentError::SerializationError(_)));
    assert_eq!(
        err.to_string(),
        "Serialization error: missing field `groups`"
    );
    assert!(state.lock().await.groups.is_none());
}

#[tokio::test]
async fn set_grouping_rejects_wrong_type() {
    let state = Arc::new(Mutex::new(GroupingState::default()));
    let tool = SetGroupingTool::new(state.clone());

    let err = tool.execute(json!({"groups": "x"})).await.unwrap_err();
    assert!(matches!(err, AgentError::SerializationError(_)));
    assert!(state.lock().await.groups.is_none());
}

#[tokio::test]
async fn set_grouping_rejects_group_without_description() {
    let state = Arc::new(Mutex::new(GroupingState::default()));
    let tool = SetGroupingTool::new(state.clone());

    let err = tool
        .execute(json!({"groups": [{"name": "a", "paths": []}]}))
        .await
        .unwrap_err();
    assert!(matches!(err, AgentError::SerializationError(_)));
    assert_eq!(
        err.to_string(),
        "Serialization error: missing field `description`"
    );
    assert!(state.lock().await.groups.is_none());
}

#[test]
fn set_grouping_metadata() {
    let tool = SetGroupingTool::new(Arc::new(Mutex::new(GroupingState::default())));
    assert_eq!(tool.name(), "set_grouping");

    let parameters = tool.parameters();
    assert_eq!(parameters.len(), 1);
    assert_eq!(parameters[0].name, "groups");
    assert!(parameters[0].required);
    assert_eq!(parameters[0].parameter_type, "array");

    assert!(tool
        .description()
        .starts_with("Finalize the codebase structural grouping."));
}

#[tokio::test]
async fn set_grouping_message_text() {
    let state = Arc::new(Mutex::new(GroupingState::default()));
    let tool = SetGroupingTool::new(state.clone());

    let result = tool
        .execute(json!({"groups": [{"name": "a", "paths": [], "description": "d"}]}))
        .await
        .unwrap();
    assert_eq!(
        result["message"],
        "Successfully stored 1 spec group(s). Grouping is complete."
    );
}
