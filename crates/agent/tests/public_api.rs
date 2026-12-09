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
    takes::<agent::ClaudeProvider>();
    takes::<agent::CompletionRequest>();
    takes::<agent::CompletionResponse>();
    takes::<agent::GeminiProvider>();
    takes::<dyn agent::LLMProvider>();
    takes::<agent::OpenAIProvider>();
    takes::<agent::StreamChunk>();
    takes::<agent::StreamResponse>();
    takes::<agent::ToolDefinition>();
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

/// Names every variant of the non-exhaustive `AgentError`: a removed
/// variant is a compile error here; a new variant falls to `_`.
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
        _ => "other",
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
        _ => "other",
    }
}

fn session_status_label(s: &agent::SessionStatus) -> &'static str {
    match s {
        agent::SessionStatus::Active => "active",
        agent::SessionStatus::Paused => "paused",
        agent::SessionStatus::Completed => "completed",
        agent::SessionStatus::Cancelled => "cancelled",
        _ => "other",
    }
}

fn finding_severity_label(s: &agent::FindingSeverity) -> &'static str {
    match s {
        agent::FindingSeverity::Info => "info",
        agent::FindingSeverity::Low => "low",
        agent::FindingSeverity::Medium => "medium",
        agent::FindingSeverity::High => "high",
        agent::FindingSeverity::Critical => "critical",
        _ => "other",
    }
}

fn issue_state_label(s: &agent::IssueState) -> &'static str {
    match s {
        agent::IssueState::Open => "open",
        agent::IssueState::Closed => "closed",
        agent::IssueState::InProgress => "in_progress",
        agent::IssueState::Resolved => "resolved",
        agent::IssueState::Wontfix => "wontfix",
        _ => "other",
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

// BEGIN generated by tools/public-api/update.py. Do not edit.

/// Every public item path that the crate root reaches, with all features.
/// The import fails to compile when an item is removed, renamed or moved.
#[allow(unused_imports)]
#[rustfmt::skip]
mod every_public_item {
    use agent::Agent as _;
    use agent::AgentBuilder as _;
    use agent::AgentError as _;
    use agent::AgentEvent as _;
    use agent::AgentId as _;
    use agent::AgentResult as _;
    use agent::AgentSchema as _;
    use agent::ApprovalRequest as _;
    use agent::ApprovalResponse as _;
    use agent::Approver as _;
    use agent::AskUserTool as _;
    use agent::BashTool as _;
    use agent::CallbackHandler as _;
    use agent::CancellationSnapshot as _;
    use agent::CancellationToken as _;
    use agent::ChangeProtocol as _;
    use agent::ChangeStatus as _;
    use agent::ClaudeProvider as _;
    use agent::CodeIndexProtocol as _;
    use agent::CollectingHandler as _;
    use agent::CommitFile as _;
    use agent::CompletionRequest as _;
    use agent::CompletionResponse as _;
    use agent::ConfluenceSyncAdapter as _;
    use agent::ContextManager as _;
    use agent::ContextStats as _;
    use agent::CreatedBranch as _;
    use agent::CreatedCommit as _;
    use agent::CreatedPullRequest as _;
    use agent::Dataset as _;
    use agent::DatasetRunner as _;
    use agent::EditFileTool as _;
    use agent::EstimateTokensTool as _;
    use agent::Eval as _;
    use agent::EvalCase as _;
    use agent::EvalCaseResult as _;
    use agent::EvalReport as _;
    use agent::EventBus as _;
    use agent::EventEmitter as _;
    use agent::EventSubscriber as _;
    use agent::ExactMatchScorer as _;
    use agent::FileStorage as _;
    use agent::Finding as _;
    use agent::FindingSeverity as _;
    use agent::GDocsSyncAdapter as _;
    use agent::GeminiProvider as _;
    use agent::GitHubIntegration as _;
    use agent::GitHubSyncAdapter as _;
    use agent::GitLabIntegration as _;
    use agent::GitLabSyncAdapter as _;
    use agent::GlobTool as _;
    use agent::GrepTool as _;
    use agent::GroupingState as _;
    use agent::Issue as _;
    use agent::IssueComment as _;
    use agent::IssueFilter as _;
    use agent::IssuePriority as _;
    use agent::IssueProtocol as _;
    use agent::IssueState as _;
    use agent::IssueStatus as _;
    use agent::IssueSummary as _;
    use agent::JiraIntegration as _;
    use agent::JiraSyncAdapter as _;
    use agent::JsonEqScorer as _;
    use agent::LLMProvider as _;
    use agent::ListFolderSummaryTool as _;
    use agent::MemoryStorage as _;
    use agent::Message as _;
    use agent::NoOpHandler as _;
    use agent::Note as _;
    use agent::ObjectSchemaBuilder as _;
    use agent::OpenAIProvider as _;
    use agent::Platform as _;
    use agent::PlatformIntegration as _;
    use agent::PrintHandler as _;
    use agent::ProjectProtocol as _;
    use agent::PullRequestParams as _;
    use agent::ReadFileTool as _;
    use agent::ReadManifestTool as _;
    use agent::RecordFindingTool as _;
    use agent::Role as _;
    use agent::Schema as _;
    use agent::SchemaMetadata as _;
    use agent::Score as _;
    use agent::Scorer as _;
    use agent::SecurityPolicy as _;
    use agent::SecurityPolicyBuilder as _;
    use agent::SessionInfo as _;
    use agent::SessionState as _;
    use agent::SessionStatus as _;
    use agent::SetGroupingTool as _;
    use agent::SpecFormat as _;
    use agent::SpecGroup as _;
    use agent::SpecProtocol as _;
    use agent::Storage as _;
    use agent::StreamChunk as _;
    use agent::StreamEvent as _;
    use agent::StreamHandler as _;
    use agent::StreamResponse as _;
    use agent::StreamingBashTool as _;
    use agent::SyncAction as _;
    use agent::SyncAdapter as _;
    use agent::SyncResult as _;
    use agent::SystemPromptFn as _;
    use agent::TakeNoteTool as _;
    use agent::TokenUsage as _;
    use agent::Tool as _;
    use agent::ToolCall as _;
    use agent::ToolDefinition as _;
    use agent::ToolExecutor as _;
    use agent::ToolHandler as _;
    use agent::ToolHandlerFuture as _;
    use agent::ToolParameter as _;
    use agent::ToolRegistry as _;
    use agent::ToolResult as _;
    use agent::ToolSpec as _;
    use agent::TraceContext as _;
    use agent::TraceRecord as _;
    use agent::TraceRecordKind as _;
    use agent::ValidationError as _;
    use agent::WebFetchTool as _;
    use agent::WebSearchTool as _;
    use agent::WriteFileTool as _;
    use agent::agent::Agent as _;
    use agent::agent::AgentBuilder as _;
    use agent::agent::SystemPromptFn as _;
    use agent::agent::ToolHandler as _;
    use agent::agent::ToolHandlerFuture as _;
    use agent::agent::ToolSpec as _;
    use agent::agent_event_to_trace_record as _;
    use agent::agent_events_to_trace_records as _;
    use agent::cancellation_timeout::CancellationSnapshot as _;
    use agent::cancellation_timeout::CancellationToken as _;
    use agent::cancellation_timeout::run_until_cancelled as _;
    use agent::cancellation_timeout::run_with_deadline as _;
    use agent::cancellation_timeout::with_timeout as _;
    use agent::context::ContextManager as _;
    use agent::context::ContextStats as _;
    use agent::error::AgentError as _;
    use agent::error::AgentResult as _;
    use agent::eval::Dataset as _;
    use agent::eval::DatasetRunner as _;
    use agent::eval::Eval as _;
    use agent::eval::EvalCase as _;
    use agent::eval::EvalCaseResult as _;
    use agent::eval::EvalReport as _;
    use agent::eval::ExactMatchScorer as _;
    use agent::eval::JsonEqScorer as _;
    use agent::eval::Score as _;
    use agent::eval::Scorer as _;
    use agent::events::AgentEvent as _;
    use agent::events::EVENT_BUS_CAPACITY as _;
    use agent::events::EventBus as _;
    use agent::events::EventEmitter as _;
    use agent::events::Subscriber as _;
    use agent::init_stdout_subscriber as _;
    use agent::integrations::ClarificationQuestionOption as _;
    use agent::integrations::CommitFile as _;
    use agent::integrations::CreatedBranch as _;
    use agent::integrations::CreatedCommit as _;
    use agent::integrations::CreatedPullRequest as _;
    use agent::integrations::GitHubIntegration as _;
    use agent::integrations::GitLabIntegration as _;
    use agent::integrations::Issue as _;
    use agent::integrations::IssueComment as _;
    use agent::integrations::IssueFilter as _;
    use agent::integrations::IssueState as _;
    use agent::integrations::IssueSummary as _;
    use agent::integrations::JiraIntegration as _;
    use agent::integrations::ParsedClarificationResponse as _;
    use agent::integrations::PlatformIntegration as _;
    use agent::integrations::PostedComment as _;
    use agent::integrations::PullRequestParams as _;
    use agent::integrations::format_clarification_comment as _;
    use agent::integrations::parse_clarification_response as _;
    use agent::llm::ClaudeProvider as _;
    use agent::llm::CompletionRequest as _;
    use agent::llm::CompletionResponse as _;
    use agent::llm::GeminiProvider as _;
    use agent::llm::LLMProvider as _;
    use agent::llm::OpenAIProvider as _;
    use agent::llm::StreamChunk as _;
    use agent::llm::StreamResponse as _;
    use agent::llm::ToolDefinition as _;
    use agent::observability::TraceContext as _;
    use agent::observability::TraceRecord as _;
    use agent::observability::TraceRecordKind as _;
    use agent::observability::agent_event_to_trace_record as _;
    use agent::observability::agent_events_to_trace_records as _;
    use agent::observability::init_stdout_subscriber as _;
    use agent::protocols::ChangeProtocol as _;
    use agent::protocols::ChangeStatus as _;
    use agent::protocols::CodeIndexProtocol as _;
    use agent::protocols::IssuePriority as _;
    use agent::protocols::IssueProtocol as _;
    use agent::protocols::IssueStatus as _;
    use agent::protocols::Platform as _;
    use agent::protocols::ProjectProtocol as _;
    use agent::protocols::SpecFormat as _;
    use agent::protocols::SpecProtocol as _;
    use agent::run_until_cancelled as _;
    use agent::run_with_deadline as _;
    use agent::schema::ObjectSchemaBuilder as _;
    use agent::schema::Schema as _;
    use agent::schema::SchemaMetadata as _;
    use agent::schema::ValidationError as _;
    use agent::security::ApprovalRequest as _;
    use agent::security::ApprovalResponse as _;
    use agent::security::Approver as _;
    use agent::security::SecurityPolicy as _;
    use agent::security::SecurityPolicyBuilder as _;
    use agent::storage::ClarificationOption as _;
    use agent::storage::FileStorage as _;
    use agent::storage::Finding as _;
    use agent::storage::FindingSeverity as _;
    use agent::storage::MemoryStorage as _;
    use agent::storage::Note as _;
    use agent::storage::PendingClarification as _;
    use agent::storage::SessionInfo as _;
    use agent::storage::SessionState as _;
    use agent::storage::SessionStatus as _;
    use agent::storage::Storage as _;
    use agent::stream::CallbackHandler as _;
    use agent::stream::CollectingHandler as _;
    use agent::stream::NoOpHandler as _;
    use agent::stream::PrintHandler as _;
    use agent::stream::StreamEvent as _;
    use agent::stream::StreamHandler as _;
    use agent::structured::complete_structured as _;
    use agent::structured::extract_structured_content as _;
    use agent::structured::inject_schema_for_provider as _;
    use agent::structured::validate_json as _;
    use agent::sync_adapter::ConfluenceSyncAdapter as _;
    use agent::sync_adapter::GDocsSyncAdapter as _;
    use agent::sync_adapter::GitHubSyncAdapter as _;
    use agent::sync_adapter::GitLabSyncAdapter as _;
    use agent::sync_adapter::JiraSyncAdapter as _;
    use agent::sync_adapter::SyncAction as _;
    use agent::sync_adapter::SyncAdapter as _;
    use agent::sync_adapter::SyncResult as _;
    use agent::tokenizer::EstimateTokenizer as _;
    use agent::tokenizer::TiktokenTokenizer as _;
    use agent::tokenizer::Tokenizer as _;
    use agent::tokenizer::count_message_tokens as _;
    use agent::tokenizer::count_tokens as _;
    use agent::tokenizer::estimate_cost as _;
    use agent::tokenizer::tokenizer_for_model as _;
    use agent::tokenizer::truncate as _;
    use agent::tools::AskUserTool as _;
    use agent::tools::BashTool as _;
    use agent::tools::DEFAULT_INHERITED_ENV as _;
    use agent::tools::EditFileTool as _;
    use agent::tools::EstimateTokensTool as _;
    use agent::tools::GlobTool as _;
    use agent::tools::GrepTool as _;
    use agent::tools::GroupingState as _;
    use agent::tools::ListFolderSummaryTool as _;
    use agent::tools::ReadFileTool as _;
    use agent::tools::ReadManifestTool as _;
    use agent::tools::RecordFindingTool as _;
    use agent::tools::SetGroupingTool as _;
    use agent::tools::SpecGroup as _;
    use agent::tools::StreamOutput as _;
    use agent::tools::StreamingBashTool as _;
    use agent::tools::TakeNoteTool as _;
    use agent::tools::Tool as _;
    use agent::tools::ToolDefinition as _;
    use agent::tools::ToolExecutor as _;
    use agent::tools::ToolParameter as _;
    use agent::tools::ToolRegistry as _;
    use agent::tools::WebFetchTool as _;
    use agent::tools::WebSearchTool as _;
    use agent::tools::WriteFileTool as _;
    use agent::tools::set_grouping::GroupingState as _;
    use agent::tools::set_grouping::SetGroupingTool as _;
    use agent::tools::set_grouping::SpecGroup as _;
    use agent::types::AgentId as _;
    use agent::types::AgentRole as _;
    use agent::types::AgentTeam as _;
    use agent::types::Message as _;
    use agent::types::ReviewTicket as _;
    use agent::types::Role as _;
    use agent::types::TokenUsage as _;
    use agent::types::ToolCall as _;
    use agent::types::ToolResult as _;
    use agent::with_timeout as _;
}

// END generated by tools/public-api/update.py.
