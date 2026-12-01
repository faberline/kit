//! Tests that cover the builders of `IssueFilter`, the clarification comment
//! helpers and the default source-control methods of `PlatformIntegration`.
//! Each test asserts an exact value or an exact error text. No network, no key.

use agent::integrations::{
    format_clarification_comment, parse_clarification_response, ClarificationQuestionOption,
};
use agent::{
    AgentResult, CommitFile, Issue, IssueComment, IssueFilter, IssueState, IssueSummary,
    PlatformIntegration, PullRequestParams,
};
use async_trait::async_trait;

/// A platform that implements only the required methods. The source-control
/// methods keep their defaults, which these tests exercise.
struct FakePlatform;

#[async_trait]
impl PlatformIntegration for FakePlatform {
    fn name(&self) -> &str {
        "fake"
    }

    async fn get_issue(&self, _id: &str) -> AgentResult<Issue> {
        Err(agent::AgentError::PlatformError("unused".into()))
    }

    async fn list_issues(&self, _filter: &IssueFilter) -> AgentResult<Vec<IssueSummary>> {
        Ok(vec![])
    }

    async fn get_comments(&self, _issue_id: &str) -> AgentResult<Vec<IssueComment>> {
        Ok(vec![])
    }

    async fn post_comment(
        &self,
        _issue_id: &str,
        _body: &str,
    ) -> AgentResult<agent::integrations::PostedComment> {
        Err(agent::AgentError::PlatformError("unused".into()))
    }

    fn into_tools(self: Box<Self>) -> Vec<Box<dyn agent::Tool>> {
        Vec::new()
    }
}

#[test]
fn filter_with_assignee_and_query() {
    let filter = IssueFilter::new()
        .with_assignee("alice")
        .with_query("crash");

    assert_eq!(filter.assignee, Some("alice".to_string()));
    assert_eq!(filter.query, Some("crash".to_string()));
    assert_eq!(filter.state, None);
    assert_eq!(filter.labels, None);
    assert_eq!(filter.limit, None);
}

#[test]
fn filter_all_builders_chain() {
    let filter = IssueFilter::new()
        .with_state(IssueState::Closed)
        .with_labels(vec!["a".into()])
        .with_assignee("b")
        .with_query("c")
        .with_limit(5);

    assert_eq!(filter.state, Some(IssueState::Closed));
    assert_eq!(filter.labels, Some(vec!["a".to_string()]));
    assert_eq!(filter.assignee, Some("b".to_string()));
    assert_eq!(filter.query, Some("c".to_string()));
    assert_eq!(filter.limit, Some(5));
}

#[test]
fn format_comment_without_options_has_no_checkbox_block() {
    let body = format_clarification_comment("Why?", &[], false);

    assert_eq!(
        body,
        "## 🤖 需要您的輸入\n\n**問題**: Why?\n\n---\n*如果以上都不適合，請直接回覆說明。*\n"
    );
}

#[test]
fn format_comment_with_options_exact_text() {
    let options = vec![
        ClarificationQuestionOption {
            label: "A".into(),
            recommended: true,
        },
        ClarificationQuestionOption {
            label: "B".into(),
            recommended: false,
        },
    ];
    let body = format_clarification_comment("Q", &options, true);

    assert_eq!(
        body,
        "## 🤖 需要您的輸入\n\n**問題**: Q\n\n請勾選（可多選）:\n- [ ] A ⭐ 推薦\n- [ ] B\n\n---\n*如果以上都不適合，請直接回覆說明。*\n"
    );
}

#[test]
fn parse_capital_x_checkbox() {
    let parsed = parse_clarification_response("- [X] Alpha");

    assert_eq!(parsed.selected_options, vec!["Alpha".to_string()]);
    assert_eq!(parsed.reply_text, None);
}

#[test]
fn parse_strips_each_recommended_suffix() {
    for line in [
        "- [x] Opt ⭐ 推薦",
        "- [x] Opt ⭐ Recommended",
        "- [x] Opt (Recommended)",
        "- [x] Opt (推薦)",
    ] {
        let parsed = parse_clarification_response(line);
        assert_eq!(
            parsed.selected_options,
            vec!["Opt".to_string()],
            "line: {line}"
        );
    }
}

#[test]
fn parse_empty_label_is_skipped() {
    let parsed = parse_clarification_response("- [x]");

    assert!(parsed.selected_options.is_empty());
    assert_eq!(parsed.reply_text, None);
}

#[test]
fn parse_template_lines_are_not_reply_text() {
    let body = "## h\n**問題**: q\n請勾選（單選）:\n---\n*如果以上都不適合，請直接回覆說明。*\n";
    let parsed = parse_clarification_response(body);

    assert!(parsed.selected_options.is_empty());
    assert_eq!(parsed.reply_text, None);
}

#[test]
fn parse_dash_line_after_checkbox_is_not_reply() {
    let parsed = parse_clarification_response("- [ ] A\n- note after box");

    assert_eq!(parsed.reply_text, None);
}

#[test]
fn parse_dash_line_before_checkbox_is_reply() {
    let parsed = parse_clarification_response("- note\n- [x] A");

    assert_eq!(parsed.reply_text, Some("- note".to_string()));
    assert_eq!(parsed.selected_options, vec!["A".to_string()]);
}

#[test]
fn parse_multi_line_reply_is_joined_with_newline() {
    let parsed = parse_clarification_response("first\n\n  second  ");

    assert_eq!(parsed.reply_text, Some("first\nsecond".to_string()));
}

#[test]
fn parse_empty_body() {
    let parsed = parse_clarification_response("");

    assert!(parsed.selected_options.is_empty());
    assert_eq!(parsed.reply_text, None);
}

#[tokio::test]
async fn default_create_branch_is_unsupported() {
    let err = FakePlatform
        .create_branch("b", "main")
        .await
        .expect_err("default create_branch must fail");

    assert_eq!(
        err.to_string(),
        "Platform integration error: fake does not support source control"
    );
}

#[tokio::test]
async fn default_create_commit_is_unsupported() {
    let files = [CommitFile {
        path: "a.txt".into(),
        content: "x".into(),
    }];
    let err = FakePlatform
        .create_commit("b", "msg", &files)
        .await
        .expect_err("default create_commit must fail");

    assert_eq!(
        err.to_string(),
        "Platform integration error: fake does not support source control"
    );
}

#[tokio::test]
async fn default_create_pull_request_is_unsupported() {
    let params = PullRequestParams {
        title: "t".into(),
        body: "b".into(),
        head: "h".into(),
        base: "m".into(),
    };
    let err = FakePlatform
        .create_pull_request(&params)
        .await
        .expect_err("default create_pull_request must fail");

    assert_eq!(
        err.to_string(),
        "Platform integration error: fake does not support pull requests"
    );
}

#[test]
fn fake_platform_into_tools_is_empty() {
    assert!(Box::new(FakePlatform).into_tools().is_empty());
}
