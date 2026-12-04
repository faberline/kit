//! Root re-export check for agent. Fails to compile if a root item or a public
//! module is removed or renamed.

use agent::{AgentError, AgentResult, AgentSchema};
use serde::Deserialize;
use std::future::Ready;

fn takes<T: ?Sized>() {}

fn takes_fn<F>(_: F) {}

fn is_provider<T: agent::llm::LLMProvider>() {}

#[derive(AgentSchema, Deserialize)]
#[allow(dead_code)]
struct SchemaProbe {
    a: String,
}

#[test]
fn root_functions_exist() {
    takes_fn(agent::agent_event_to_trace_record);
    takes_fn(agent::agent_events_to_trace_records);
    takes_fn(agent::init_stdout_subscriber);
    takes_fn(agent::run_until_cancelled::<Ready<u8>, u8>);
    takes_fn(agent::run_with_deadline::<Ready<u8>, u8>);
    takes_fn(agent::with_timeout::<Ready<u8>, u8>);
}

#[test]
fn root_types_exist() {
    takes::<agent::Agent<(), String>>();
    takes::<agent::AgentBuilder<(), String>>();
    takes::<agent::RunContext<'static, ()>>();
    takes::<agent::SystemPromptFn<()>>();
    takes::<agent::ToolHandler<()>>();
    takes::<agent::ToolHandlerFuture>();
    takes::<agent::ToolSpec<()>>();
    takes::<agent::ContextManager>();
    takes::<agent::ContextStats>();
    takes::<agent::AgentError>();
    takes::<agent::AgentResult<u8>>();
    takes::<agent::TraceContext>();
    takes::<agent::TraceRecord>();
    takes::<agent::TraceRecordKind>();
    takes::<agent::AgentEvent>();
    takes::<agent::EventBus<u32>>();
    takes::<agent::EventEmitter<u32>>();
    takes::<agent::EventSubscriber<u32>>();
    takes::<agent::Dataset<u32, u32>>();
    takes::<agent::DatasetRunner<agent::ExactMatchScorer<u32>>>();
    takes::<dyn agent::Eval<u32, u32>>();
    takes::<agent::EvalCase<u32, u32>>();
    takes::<agent::EvalCaseResult>();
    takes::<agent::EvalReport>();
    takes::<agent::ExactMatchScorer<u32>>();
    takes::<agent::JsonEqScorer<u32>>();
    takes::<dyn agent::Scorer<u32>>();
    takes::<agent::Score>();
    takes::<agent::CancellationSnapshot>();
    takes::<agent::CancellationToken>();
    takes::<agent::ObjectSchemaBuilder>();
    takes::<agent::Schema>();
    takes::<agent::SchemaMetadata>();
    takes::<agent::ValidationError>();
    takes::<agent::llm::ClaudeProvider>();
    takes::<agent::llm::CompletionRequest>();
    takes::<agent::llm::CompletionResponse>();
    takes::<agent::llm::GeminiProvider>();
    takes::<dyn agent::llm::LLMProvider>();
    takes::<agent::llm::OpenAIProvider>();
    takes::<agent::llm::StreamChunk>();
    takes::<agent::llm::StreamResponse>();
    takes::<agent::llm::ToolDefinition>();
    takes::<agent::ApprovalRequest>();
    takes::<agent::ApprovalResponse>();
    takes::<agent::SecurityPolicy>();
    takes::<agent::SecurityPolicyBuilder>();
    takes::<agent::CallbackHandler<fn(agent::StreamEvent)>>();
    takes::<agent::CollectingHandler>();
    takes::<agent::NoOpHandler>();
    takes::<agent::PrintHandler>();
    takes::<agent::StreamEvent>();
    takes::<dyn agent::StreamHandler>();
    takes::<agent::BashTool>();
    takes::<agent::EditFileTool>();
    takes::<agent::GlobTool>();
    takes::<agent::GrepTool>();
    takes::<agent::ReadFileTool>();
    takes::<agent::StreamingBashTool>();
    takes::<dyn agent::Tool>();
    takes::<agent::ToolExecutor>();
    takes::<agent::ToolParameter>();
    takes::<agent::ToolRegistry>();
    takes::<agent::WriteFileTool>();
    takes::<agent::AskUserTool>();
    takes::<agent::RecordFindingTool>();
    takes::<agent::TakeNoteTool>();
    takes::<agent::WebFetchTool>();
    takes::<agent::WebSearchTool>();
    takes::<agent::EstimateTokensTool>();
    takes::<agent::GroupingState>();
    takes::<agent::ListFolderSummaryTool>();
    takes::<agent::ReadManifestTool>();
    takes::<agent::SetGroupingTool>();
    takes::<agent::SpecGroup>();
    takes::<agent::AgentId>();
    takes::<agent::Message>();
    takes::<agent::Role>();
    takes::<agent::TokenUsage>();
    takes::<agent::ToolCall>();
    takes::<agent::ToolResult>();
    takes::<agent::FileStorage>();
    takes::<agent::Finding>();
    takes::<agent::FindingSeverity>();
    takes::<agent::MemoryStorage>();
    takes::<agent::Note>();
    takes::<agent::SessionInfo>();
    takes::<agent::SessionState>();
    takes::<agent::SessionStatus>();
    takes::<dyn agent::Storage>();
    takes::<agent::CommitFile>();
    takes::<agent::CreatedBranch>();
    takes::<agent::CreatedCommit>();
    takes::<agent::CreatedPullRequest>();
    takes::<agent::GitHubIntegration>();
    takes::<agent::GitLabIntegration>();
    takes::<agent::Issue>();
    takes::<agent::IssueComment>();
    takes::<agent::IssueFilter>();
    takes::<agent::IssueState>();
    takes::<agent::IssueSummary>();
    takes::<agent::JiraIntegration>();
    takes::<dyn agent::PlatformIntegration>();
    takes::<agent::PullRequestParams>();
    takes::<agent::ChangeProtocol>();
    takes::<agent::ChangeStatus>();
    takes::<agent::CodeIndexProtocol>();
    takes::<agent::IssuePriority>();
    takes::<agent::IssueProtocol>();
    takes::<agent::IssueStatus>();
    takes::<agent::Platform>();
    takes::<agent::ProjectProtocol>();
    takes::<agent::SpecFormat>();
    takes::<agent::SpecProtocol>();
    takes::<agent::ConfluenceSyncAdapter>();
    takes::<agent::GDocsSyncAdapter>();
    takes::<agent::GitHubSyncAdapter>();
    takes::<agent::GitLabSyncAdapter>();
    takes::<agent::JiraSyncAdapter>();
    takes::<agent::SyncAction>();
    takes::<dyn agent::SyncAdapter>();
    takes::<agent::SyncResult>();
}

#[test]
fn public_modules_exist() {
    takes::<agent::agent::Agent<(), String>>();
    takes::<agent::cancellation_timeout::CancellationToken>();
    takes::<agent::context::ContextManager>();
    takes::<agent::error::AgentError>();
    takes::<agent::eval::Dataset<u32, u32>>();
    takes::<agent::events::AgentEvent>();
    takes::<agent::integrations::GitHubIntegration>();
    takes::<agent::llm::ClaudeProvider>();
    takes::<agent::observability::TraceContext>();
    takes::<agent::protocols::SpecProtocol>();
    takes::<agent::schema::Schema>();
    takes::<agent::security::SecurityPolicy>();
    takes::<agent::storage::MemoryStorage>();
    takes::<agent::stream::StreamEvent>();
    takes::<agent::tools::ToolRegistry>();
    takes::<agent::types::Message>();
    takes::<dyn agent::sync_adapter::SyncAdapter>();
    takes::<agent::tokenizer::TiktokenTokenizer>();
    takes::<agent::tokenizer::EstimateTokenizer>();
    takes::<dyn agent::tokenizer::Tokenizer>();
    takes_fn(agent::structured::validate_json);
    takes_fn(agent::structured::inject_schema_for_provider);
    takes_fn(agent::structured::extract_structured_content);
    takes_fn(agent::tokenizer::tokenizer_for_model);
    takes_fn(agent::tokenizer::count_tokens);
    takes_fn(agent::tokenizer::count_message_tokens);
}

#[test]
fn llm_provider_items() {
    takes::<agent::llm::ClaudeProvider>();
    takes::<agent::llm::OpenAIProvider>();
    takes::<agent::llm::GeminiProvider>();
    takes::<agent::llm::CompletionRequest>();
    takes::<dyn agent::llm::LLMProvider>();
    is_provider::<agent::llm::ClaudeProvider>();
    is_provider::<agent::llm::OpenAIProvider>();
    is_provider::<agent::llm::GeminiProvider>();
}

/// Exhaustive match with no wildcard arm: a variant added or removed in
/// `AgentError` is a compile error here.
fn agent_error_label(e: &AgentError) -> &'static str {
    match e {
        AgentError::LLMError(_) => "llm_error",
        AgentError::ToolError(_) => "tool_error",
        AgentError::ToolNotFound(_) => "tool_not_found",
        AgentError::ApprovalRequired(_) => "approval_required",
        AgentError::ApprovalDenied(_) => "approval_denied",
        AgentError::SecurityViolation(_) => "security_violation",
        AgentError::PathNotAllowed(_) => "path_not_allowed",
        AgentError::CommandNotAllowed(_) => "command_not_allowed",
        AgentError::MaxTurnsReached(_) => "max_turns_reached",
        AgentError::MaxRevisionsExceeded(_) => "max_revisions_exceeded",
        AgentError::MalformedLLMResponse(_) => "malformed_llm_response",
        AgentError::PlatformError(_) => "platform_error",
        AgentError::ContextOverflow => "context_overflow",
        AgentError::StreamError(_) => "stream_error",
        AgentError::ConfigError(_) => "config_error",
        AgentError::Timeout(_) => "timeout",
        AgentError::Cancelled => "cancelled",
        AgentError::NotInitialized => "not_initialized",
        AgentError::NotSupported(_) => "not_supported",
        AgentError::HttpError(_) => "http_error",
        AgentError::ApiError(_) => "api_error",
        AgentError::ModelNotFound(_) => "model_not_found",
        AgentError::InvalidRequest(_) => "invalid_request",
        AgentError::StreamingError(_) => "streaming_error",
        AgentError::InvalidArguments(_) => "invalid_arguments",
        AgentError::ValidationFailed(_) => "validation_failed",
        AgentError::FileNotFound(_) => "file_not_found",
        AgentError::FileError(_) => "file_error",
        AgentError::PatternError(_) => "pattern_error",
        AgentError::EditFailed(_) => "edit_failed",
        AgentError::SchemaValidationError(_) => "schema_validation_error",
        AgentError::CommandFailed(_) => "command_failed",
        AgentError::CommandTimeout(_) => "command_timeout",
        AgentError::SerializationError(_) => "serialization_error",
        AgentError::IoError(_) => "io_error",
        AgentError::Other(_) => "other",
    }
}

#[test]
fn agent_error_variants_are_stable() {
    let serde_err = serde_json::from_str::<u8>("x").unwrap_err();
    let io_err = std::io::Error::other("x");
    let cases: Vec<(AgentError, &str)> = vec![
        (AgentError::LLMError("x".into()), "llm_error"),
        (AgentError::ToolError("x".into()), "tool_error"),
        (AgentError::ToolNotFound("x".into()), "tool_not_found"),
        (
            AgentError::ApprovalRequired("x".into()),
            "approval_required",
        ),
        (AgentError::ApprovalDenied("x".into()), "approval_denied"),
        (
            AgentError::SecurityViolation("x".into()),
            "security_violation",
        ),
        (AgentError::PathNotAllowed("x".into()), "path_not_allowed"),
        (
            AgentError::CommandNotAllowed("x".into()),
            "command_not_allowed",
        ),
        (AgentError::MaxTurnsReached(3), "max_turns_reached"),
        (
            AgentError::MaxRevisionsExceeded(3),
            "max_revisions_exceeded",
        ),
        (
            AgentError::MalformedLLMResponse("x".into()),
            "malformed_llm_response",
        ),
        (AgentError::PlatformError("x".into()), "platform_error"),
        (AgentError::ContextOverflow, "context_overflow"),
        (AgentError::StreamError("x".into()), "stream_error"),
        (AgentError::ConfigError("x".into()), "config_error"),
        (AgentError::Timeout(5), "timeout"),
        (AgentError::Cancelled, "cancelled"),
        (AgentError::NotInitialized, "not_initialized"),
        (AgentError::NotSupported("x".into()), "not_supported"),
        (AgentError::HttpError("x".into()), "http_error"),
        (AgentError::ApiError("x".into()), "api_error"),
        (AgentError::ModelNotFound("x".into()), "model_not_found"),
        (AgentError::InvalidRequest("x".into()), "invalid_request"),
        (AgentError::StreamingError("x".into()), "streaming_error"),
        (
            AgentError::InvalidArguments("x".into()),
            "invalid_arguments",
        ),
        (
            AgentError::ValidationFailed("x".into()),
            "validation_failed",
        ),
        (AgentError::FileNotFound("x".into()), "file_not_found"),
        (AgentError::FileError("x".into()), "file_error"),
        (AgentError::PatternError("x".into()), "pattern_error"),
        (AgentError::EditFailed("x".into()), "edit_failed"),
        (
            AgentError::SchemaValidationError("x".into()),
            "schema_validation_error",
        ),
        (AgentError::CommandFailed("x".into()), "command_failed"),
        (AgentError::CommandTimeout(7), "command_timeout"),
        (
            AgentError::SerializationError(serde_err),
            "serialization_error",
        ),
        (AgentError::IoError(io_err), "io_error"),
        (AgentError::Other(anyhow::anyhow!("x")), "other"),
    ];
    assert_eq!(cases.len(), 36);
    for (value, label) in &cases {
        assert_eq!(agent_error_label(value), *label);
    }

    assert_eq!(
        AgentError::ToolError("x".into()).to_string(),
        "Tool execution failed: x"
    );
    assert_eq!(
        AgentError::ContextOverflow.to_string(),
        "Context overflow: token budget exceeded"
    );
    assert_eq!(AgentError::Cancelled.to_string(), "Operation cancelled");
    assert_eq!(AgentError::Timeout(5).to_string(), "Timeout after 5s");
    assert_eq!(
        AgentError::CommandTimeout(7).to_string(),
        "Command timed out after 7s"
    );
}

#[test]
fn agent_error_methods_have_stable_signatures() {
    let _: fn(&AgentError) -> bool = AgentError::is_retriable;
    let _: fn(&AgentError) -> bool = AgentError::requires_user_action;

    assert!(AgentError::HttpError("x".into()).is_retriable());
    assert!(!AgentError::ToolNotFound("x".into()).is_retriable());
    assert!(AgentError::ApprovalRequired("x".into()).requires_user_action());
    assert!(!AgentError::Cancelled.requires_user_action());

    let r: AgentResult<u8> = Ok(1);
    assert!(matches!(r, Ok(1)));
}

fn role_label(r: &agent::Role) -> &'static str {
    match r {
        agent::Role::System => "system",
        agent::Role::User => "user",
        agent::Role::Assistant => "assistant",
        agent::Role::Tool => "tool",
    }
}

fn session_status_label(s: &agent::SessionStatus) -> &'static str {
    match s {
        agent::SessionStatus::Active => "active",
        agent::SessionStatus::Paused => "paused",
        agent::SessionStatus::Completed => "completed",
        agent::SessionStatus::Cancelled => "cancelled",
    }
}

fn finding_severity_label(s: &agent::FindingSeverity) -> &'static str {
    match s {
        agent::FindingSeverity::Info => "info",
        agent::FindingSeverity::Low => "low",
        agent::FindingSeverity::Medium => "medium",
        agent::FindingSeverity::High => "high",
        agent::FindingSeverity::Critical => "critical",
    }
}

fn issue_state_label(s: &agent::IssueState) -> &'static str {
    match s {
        agent::IssueState::Open => "open",
        agent::IssueState::Closed => "closed",
        agent::IssueState::InProgress => "in_progress",
        agent::IssueState::Resolved => "resolved",
        agent::IssueState::Wontfix => "wontfix",
    }
}

#[test]
fn small_enums_are_exhaustive() {
    let roles = [
        (agent::Role::System, "system"),
        (agent::Role::User, "user"),
        (agent::Role::Assistant, "assistant"),
        (agent::Role::Tool, "tool"),
    ];
    for (value, label) in &roles {
        assert_eq!(role_label(value), *label);
    }

    let statuses = [
        (agent::SessionStatus::Active, "active"),
        (agent::SessionStatus::Paused, "paused"),
        (agent::SessionStatus::Completed, "completed"),
        (agent::SessionStatus::Cancelled, "cancelled"),
    ];
    for (value, label) in &statuses {
        assert_eq!(session_status_label(value), *label);
    }

    let severities = [
        (agent::FindingSeverity::Info, "info"),
        (agent::FindingSeverity::Low, "low"),
        (agent::FindingSeverity::Medium, "medium"),
        (agent::FindingSeverity::High, "high"),
        (agent::FindingSeverity::Critical, "critical"),
    ];
    for (value, label) in &severities {
        assert_eq!(finding_severity_label(value), *label);
    }

    let states = [
        (agent::IssueState::Open, "open"),
        (agent::IssueState::Closed, "closed"),
        (agent::IssueState::InProgress, "in_progress"),
        (agent::IssueState::Resolved, "resolved"),
        (agent::IssueState::Wontfix, "wontfix"),
    ];
    for (value, label) in &states {
        assert_eq!(issue_state_label(value), *label);
    }
}
