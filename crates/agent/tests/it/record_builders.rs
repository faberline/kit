//! The data records are `#[non_exhaustive]`. Code outside the crate builds
//! them with a constructor and sets each other public field with a setter.

use agent::integrations::{
    ClarificationQuestionOption, ParsedClarificationResponse, PostedComment,
};
use agent::storage::{ClarificationOption, PendingClarification};
use agent::types::{AgentRole, AgentTeam, ReviewTicket};
use agent::{
    ApprovalRequest, ChangeProtocol, ChangeStatus, CodeIndexProtocol, CommitFile,
    CompletionRequest, CompletionResponse, ContextStats, CreatedBranch, CreatedCommit,
    CreatedPullRequest, EvalCaseResult, EvalReport, Finding, FindingSeverity, GroupingState, Issue,
    IssueComment, IssuePriority, IssueProtocol, IssueState, IssueStatus, IssueSummary, Message,
    Note, Platform, ProjectProtocol, PullRequestParams, Role, SchemaMetadata, Score, SessionInfo,
    SessionStatus, SpecFormat, SpecGroup, SpecProtocol, StreamChunk, SyncAction, SyncResult,
    TokenUsage, ToolCall, ToolParameter, ToolResult, TraceContext, TraceRecord, TraceRecordKind,
    ValidationError,
};
use serde_json::json;
use time::OffsetDateTime;

fn at(seconds: i64) -> OffsetDateTime {
    OffsetDateTime::from_unix_timestamp(seconds).unwrap()
}

#[test]
fn chat_records_build_with_setters() {
    let call = ToolCall::new("c1", "add", json!({"a": 1}));
    assert_eq!(call.id, "c1");
    assert_eq!(call.name, "add");
    assert_eq!(call.arguments, json!({"a": 1}));

    let ok = ToolResult::new("c1", json!(2));
    assert_eq!(ok.tool_call_id, "c1");
    assert_eq!(ok.output, json!(2));
    assert!(ok.error.is_none());
    assert_eq!(
        ToolResult::new("c1", json!(null))
            .with_error("bad")
            .error
            .as_deref(),
        Some("bad")
    );

    let message = Message::new(Role::Assistant, "hi")
        .with_name("bot")
        .with_tool_calls(vec![call.clone()])
        .with_tool_call_id("c0")
        .with_metadata("k", json!(1))
        .with_timestamp(at(10));
    assert_eq!(message.role, Role::Assistant);
    assert_eq!(message.content, "hi");
    assert_eq!(message.name.as_deref(), Some("bot"));
    assert_eq!(message.tool_calls.as_ref().map(Vec::len), Some(1));
    assert_eq!(message.tool_call_id.as_deref(), Some("c0"));
    assert_eq!(message.metadata["k"], json!(1));
    assert_eq!(message.timestamp, at(10));
    assert_eq!(
        Message::tool("c2", "out").tool_call_id.as_deref(),
        Some("c2")
    );

    let usage = TokenUsage::new(3, 4, 8);
    assert_eq!(
        (
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens
        ),
        (3, 4, 8)
    );

    let team = AgentTeam::new(vec![AgentRole::Dev]);
    assert_eq!(team.roles, vec![AgentRole::Dev]);

    let ticket = ReviewTicket::new()
        .with_workspace("w")
        .with_app("a")
        .with_resource("r")
        .with_risk("k")
        .with_environment("e")
        .with_data_scope("d")
        .with_output("o")
        .with_rationale("why");
    assert_eq!(
        [
            ticket.workspace.as_str(),
            &ticket.app,
            &ticket.resource,
            &ticket.risk,
            &ticket.environment,
            &ticket.data_scope,
            &ticket.output,
            &ticket.rationale,
        ],
        ["w", "a", "r", "k", "e", "d", "o", "why"]
    );
}

#[test]
fn llm_records_build_with_setters() {
    let request =
        CompletionRequest::new(vec![Message::user("q")], "m").with_extra("seed", json!(7));
    assert_eq!(request.extras["seed"], json!(7));

    let tool = agent::llm::ToolDefinition::new("add", "Add", json!({"type": "object"}));
    assert_eq!(tool.name, "add");
    assert_eq!(tool.description, "Add");
    assert_eq!(tool.parameters, json!({"type": "object"}));

    let plain = CompletionResponse::new("text", "m");
    assert_eq!(plain.content, "text");
    assert_eq!(plain.model, "m");
    assert_eq!(plain.finish_reason, "stop");
    assert!(plain.tool_calls.is_none());
    assert_eq!(plain.usage.total_tokens, 0);
    assert!(plain.metadata.is_empty());

    let full = CompletionResponse::new("", "m")
        .with_tool_calls(vec![ToolCall::new("c", "t", json!({}))])
        .with_finish_reason("tool_calls")
        .with_usage(TokenUsage::new(1, 2, 3))
        .with_metadata("id", json!("r1"));
    assert_eq!(full.tool_calls.as_ref().map(Vec::len), Some(1));
    assert_eq!(full.finish_reason, "tool_calls");
    assert_eq!(full.usage.total_tokens, 3);
    assert_eq!(full.metadata["id"], json!("r1"));

    let chunk = StreamChunk::new("part");
    assert_eq!(chunk.content, "part");
    assert!(chunk.tool_calls.is_none() && chunk.finish_reason.is_none() && !chunk.is_final);
    let last = StreamChunk::new("")
        .with_tool_calls(vec![ToolCall::new("c", "t", json!({}))])
        .with_finish_reason("stop")
        .with_is_final(true);
    assert_eq!(last.tool_calls.as_ref().map(Vec::len), Some(1));
    assert_eq!(last.finish_reason.as_deref(), Some("stop"));
    assert!(last.is_final);
}

#[test]
fn trace_and_approval_records_build_with_setters() {
    let context = TraceContext::new("t", "r")
        .with_user_id("u")
        .with_session_id("s")
        .with_metadata("env", "test");
    let record = TraceRecord::new(&context, TraceRecordKind::Tool, "tool.call")
        .with_timestamp_ms(5)
        .with_input(json!({"a": 1}))
        .with_output(json!(2))
        .with_metadata("turn", 1)
        .with_error("boom");
    assert_eq!(record.trace_id, "t");
    assert_eq!(record.run_id, "r");
    assert_eq!(record.user_id.as_deref(), Some("u"));
    assert_eq!(record.session_id.as_deref(), Some("s"));
    assert_eq!(record.kind, TraceRecordKind::Tool);
    assert_eq!(record.name, "tool.call");
    assert_eq!(record.timestamp_ms, Some(5));
    assert_eq!(record.input, Some(json!({"a": 1})));
    assert_eq!(record.output, Some(json!(2)));
    assert_eq!(record.metadata["env"], json!("test"));
    assert_eq!(record.metadata["turn"], json!(1));
    assert_eq!(record.error.as_deref(), Some("boom"));

    let approval = ApprovalRequest::new("bash", json!({"c": "ls"}), "list");
    assert_eq!(approval.tool_name, "bash");
    assert_eq!(approval.arguments, json!({"c": "ls"}));
    assert_eq!(approval.description, "list");
    assert!(approval.risks.is_empty());
    assert_eq!(
        approval.with_risks(vec!["r".into()]).risks,
        vec!["r".to_string()]
    );
}

#[test]
fn integration_records_build_with_setters() {
    let comment = IssueComment::new("c", "ann", "text").with_created_at(at(1));
    assert_eq!((comment.id.as_str(), comment.author.as_str()), ("c", "ann"));
    assert_eq!(comment.body, "text");
    assert_eq!(comment.created_at, at(1));

    let fresh = Issue::new("1", "Title");
    assert_eq!(fresh.state, IssueState::Open);
    assert_eq!(fresh.created_at, fresh.updated_at);
    assert!(fresh.body.is_empty() && fresh.labels.is_empty() && fresh.metadata.is_null());

    let issue = Issue::new("1", "Title")
        .with_body("b")
        .with_state(IssueState::Closed)
        .with_author("a")
        .with_labels(vec!["l".into()])
        .with_assignees(vec!["p".into()])
        .with_created_at(at(2))
        .with_updated_at(at(3))
        .with_url("u")
        .with_comments(vec![comment])
        .with_metadata(json!({"k": 1}));
    assert_eq!((issue.id.as_str(), issue.title.as_str()), ("1", "Title"));
    assert_eq!(issue.body, "b");
    assert_eq!(issue.state, IssueState::Closed);
    assert_eq!(issue.author, "a");
    assert_eq!(issue.labels, vec!["l".to_string()]);
    assert_eq!(issue.assignees, vec!["p".to_string()]);
    assert_eq!((issue.created_at, issue.updated_at), (at(2), at(3)));
    assert_eq!(issue.url, "u");
    assert_eq!(issue.comments.len(), 1);
    assert_eq!(issue.metadata, json!({"k": 1}));

    let summary = IssueSummary::new("2", "S")
        .with_state(IssueState::Resolved)
        .with_labels(vec!["x".into()])
        .with_created_at(at(4))
        .with_url("v");
    assert_eq!((summary.id.as_str(), summary.title.as_str()), ("2", "S"));
    assert_eq!(summary.state, IssueState::Resolved);
    assert_eq!(summary.labels, vec!["x".to_string()]);
    assert_eq!(summary.created_at, at(4));
    assert_eq!(summary.url, "v");
    assert_eq!(IssueSummary::new("3", "T").state, IssueState::Open);

    let posted = PostedComment::new("p", "pu");
    assert_eq!((posted.id.as_str(), posted.url.as_str()), ("p", "pu"));
    let file = CommitFile::new("a.rs", "fn a() {}");
    assert_eq!(
        (file.path.as_str(), file.content.as_str()),
        ("a.rs", "fn a() {}")
    );
    let branch = CreatedBranch::new("b", "s1");
    assert_eq!((branch.name.as_str(), branch.sha.as_str()), ("b", "s1"));
    let commit = CreatedCommit::new("s2", "cu");
    assert_eq!((commit.sha.as_str(), commit.url.as_str()), ("s2", "cu"));
    let params = PullRequestParams::new("t", "b", "h", "m");
    assert_eq!(
        [params.title, params.body, params.head, params.base],
        ["t", "b", "h", "m"]
    );
    let pr = CreatedPullRequest::new("id", "pr", 9);
    assert_eq!(
        (pr.id.as_str(), pr.url.as_str(), pr.number),
        ("id", "pr", 9)
    );

    let empty = ParsedClarificationResponse::new();
    assert!(empty.selected_options.is_empty() && empty.reply_text.is_none());
    let parsed = ParsedClarificationResponse::new()
        .with_selected_options(vec!["A".into()])
        .with_reply_text("ok");
    assert_eq!(parsed.selected_options, vec!["A".to_string()]);
    assert_eq!(parsed.reply_text.as_deref(), Some("ok"));

    let option = ClarificationQuestionOption::new("A");
    assert_eq!(option.label, "A");
    assert!(!option.recommended);
    assert!(
        ClarificationQuestionOption::new("B")
            .with_recommended(true)
            .recommended
    );

    let synced = SyncResult::no_change("e").with_url("su");
    assert_eq!(synced.external_id, "e");
    assert_eq!(synced.url.as_deref(), Some("su"));
    assert_eq!(synced.action, SyncAction::NoChange);
}

#[test]
fn schema_and_eval_records_build_with_setters() {
    assert_eq!(SchemaMetadata::new(), SchemaMetadata::default());
    let metadata = SchemaMetadata::new()
        .with_description("d")
        .with_min_length(1)
        .with_max_length(2)
        .with_minimum(0.5)
        .with_maximum(9.5);
    assert_eq!(metadata.description.as_deref(), Some("d"));
    assert_eq!(
        (metadata.min_length, metadata.max_length),
        (Some(1), Some(2))
    );
    assert_eq!((metadata.minimum, metadata.maximum), (Some(0.5), Some(9.5)));

    let error = ValidationError::new(vec!["a".into()], "bad");
    assert_eq!(error.path, vec!["a".to_string()]);
    assert_eq!(error.message, "bad");

    let case = EvalCaseResult::new("c", Score::pass());
    assert_eq!(case.id, "c");
    assert_eq!(case.score, Score::pass());
    assert!(case.error.is_none());
    let failed = EvalCaseResult::new("d", Score::fail("no")).with_error("boom");
    assert_eq!(failed.error.as_deref(), Some("boom"));

    let report = EvalReport::new("set", vec![case, failed]);
    assert_eq!(report.dataset, "set");
    assert_eq!(report.cases.len(), 2);
    assert_eq!(report.pass_rate(), 0.5);
}

#[test]
fn storage_records_build_with_setters() {
    let option = ClarificationOption::new("A");
    assert_eq!(option.label, "A");
    assert!(!option.recommended);

    let fresh = PendingClarification::new("github", "1", "c", "Which?");
    assert!(fresh.options.is_empty() && !fresh.multi_select);
    let pending = PendingClarification::new("github", "1", "c", "Which?")
        .with_options(vec![option.with_recommended(true)])
        .with_multi_select(true)
        .with_requested_at(at(5));
    assert_eq!(
        [
            &pending.platform,
            &pending.issue_id,
            &pending.comment_id,
            &pending.question
        ],
        ["github", "1", "c", "Which?"]
    );
    assert!(pending.options[0].recommended);
    assert!(pending.multi_select);
    assert_eq!(pending.requested_at, at(5));

    let note = Note::new("n");
    assert_eq!(note.content, "n");
    assert!(note.category.is_none());
    let note = note.with_category("cat").with_created_at(at(6));
    assert_eq!(note.category.as_deref(), Some("cat"));
    assert_eq!(note.created_at, at(6));

    let finding = Finding::new("t", "d", FindingSeverity::High).with_created_at(at(7));
    assert_eq!(finding.created_at, at(7));

    let fresh = SessionInfo::new("s", "T", SessionStatus::Paused);
    assert_eq!((fresh.id.as_str(), fresh.title.as_str()), ("s", "T"));
    assert_eq!(fresh.status, SessionStatus::Paused);
    assert_eq!((fresh.note_count, fresh.finding_count), (0, 0));
    let info = fresh
        .with_created_at(at(8))
        .with_updated_at(at(9))
        .with_note_count(2)
        .with_finding_count(3);
    assert_eq!((info.created_at, info.updated_at), (at(8), at(9)));
    assert_eq!((info.note_count, info.finding_count), (2, 3));
}

#[test]
fn tool_and_context_records_build_with_setters() {
    let stats = ContextStats::new(2, 10, 100, 90);
    assert_eq!(
        (
            stats.message_count,
            stats.estimated_tokens,
            stats.max_tokens,
            stats.available_tokens
        ),
        (2, 10, 100, 90)
    );
    assert!(!stats.compression_triggered);
    assert!(stats.with_compression_triggered(true).compression_triggered);

    let group = SpecGroup::new("g", vec!["src".into()], "desc");
    assert_eq!(group.name, "g");
    assert_eq!(group.paths, vec!["src".to_string()]);
    assert_eq!(group.description, "desc");
    assert!(group.estimated_tokens.is_none());
    let group = group.with_estimated_tokens(30);
    assert_eq!(group.estimated_tokens, Some(30));

    let state = GroupingState::default().with_groups(vec![group.clone()]);
    assert_eq!(state.groups, Some(vec![group]));

    let parameter = ToolParameter::new("path", "File path", "string");
    assert_eq!(parameter.name, "path");
    assert_eq!(parameter.description, "File path");
    assert_eq!(parameter.parameter_type, "string");
    assert!(!parameter.required);
    let parameter = parameter.with_required(true);
    assert!(parameter.required);

    let definition = agent::tools::ToolDefinition::new("read", "Read a file");
    assert_eq!(definition.name, "read");
    assert_eq!(definition.description, "Read a file");
    assert!(definition.parameters.is_empty());
    let definition = definition.with_parameters(vec![parameter]);
    assert_eq!(definition.to_json_schema()["required"], json!(["path"]));
}

#[test]
fn protocol_records_build_with_setters() {
    let spec = SpecProtocol::new("s", "p.md", "text")
        .with_format(SpecFormat::Yaml)
        .with_version("1.0.0")
        .with_sync_target("https://example.test/doc");
    assert_eq!(spec.format, SpecFormat::Yaml);
    assert_eq!(spec.version, "1.0.0");
    assert_eq!(
        spec.sync_target.as_deref(),
        Some("https://example.test/doc")
    );

    let index = CodeIndexProtocol::new("src/lib.rs")
        .with_endpoints(vec!["run".into()])
        .with_models(vec!["Agent".into()])
        .with_dependencies(vec!["serde".into()]);
    assert_eq!(index.endpoints, vec!["run".to_string()]);
    assert_eq!(index.models, vec!["Agent".to_string()]);
    assert_eq!(index.dependencies, vec!["serde".to_string()]);

    let change = ChangeProtocol::new("c", "p", vec!["1".into()])
        .with_spec_ids(vec!["s".into()])
        .with_branch("feature")
        .with_status(ChangeStatus::Review);
    assert_eq!(change.spec_ids, vec!["s".to_string()]);
    assert_eq!(change.branch.as_deref(), Some("feature"));
    assert_eq!(change.status, ChangeStatus::Review);

    let project = ProjectProtocol::new("p", "n", "u", Platform::GitLab);
    assert_eq!(
        (
            project.id.as_str(),
            project.name.as_str(),
            project.repo_url.as_str()
        ),
        ("p", "n", "u")
    );
    assert_eq!(project.platform, Platform::GitLab);

    let issue = IssueProtocol::new("1", "T")
        .with_description("d")
        .with_status(IssueStatus::InProgress)
        .with_priority(IssuePriority::High)
        .with_labels(vec!["l".into()])
        .with_acceptance_criteria(vec!["done".into()]);
    assert_eq!(issue.description, "d");
    assert_eq!(issue.status, IssueStatus::InProgress);
    assert_eq!(issue.priority, IssuePriority::High);
    assert_eq!(issue.labels, vec!["l".to_string()]);
    assert_eq!(issue.acceptance_criteria, vec!["done".to_string()]);
}
