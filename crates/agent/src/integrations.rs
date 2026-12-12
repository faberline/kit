//! Platform integrations for issue tracking and project management.
//!
//! This module provides integrations with external platforms like GitHub,
//! GitLab, and Jira for fetching issues and project information.

mod github;
pub(crate) mod gitlab;
mod jira;

pub use github::GitHubIntegration;
pub use gitlab::GitLabIntegration;
pub use jira::JiraIntegration;

use crate::error::{AgentError, AgentResult};
use crate::tools::Tool;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;

/// An issue from an external platform.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Issue {
    /// Issue ID or number.
    pub id: String,
    /// Issue title.
    pub title: String,
    /// Issue description/body.
    pub body: String,
    /// Issue state (open, closed, etc.).
    pub state: IssueState,
    /// Issue author.
    pub author: String,
    /// Labels/tags.
    pub labels: Vec<String>,
    /// Assigned users.
    pub assignees: Vec<String>,
    /// When the issue was created.
    #[serde(with = "crate::timestamp")]
    pub created_at: OffsetDateTime,
    /// When the issue was last updated.
    #[serde(with = "crate::timestamp")]
    pub updated_at: OffsetDateTime,
    /// URL to the issue.
    pub url: String,
    /// Comments on the issue.
    pub comments: Vec<IssueComment>,
    /// Platform-specific metadata.
    pub metadata: serde_json::Value,
}

impl Issue {
    /// Create an issue with an identifier and a title. The state is open, the
    /// creation and update times are now, the text fields and lists are empty,
    /// and `metadata` is `null`.
    pub fn new(id: impl Into<String>, title: impl Into<String>) -> Self {
        let now = OffsetDateTime::now_utc();
        Self {
            id: id.into(),
            title: title.into(),
            body: String::new(),
            state: IssueState::Open,
            author: String::new(),
            labels: Vec::new(),
            assignees: Vec::new(),
            created_at: now,
            updated_at: now,
            url: String::new(),
            comments: Vec::new(),
            metadata: serde_json::Value::Null,
        }
    }

    /// Set the body.
    pub fn with_body(mut self, body: impl Into<String>) -> Self {
        self.body = body.into();
        self
    }

    /// Set the state.
    pub fn with_state(mut self, state: IssueState) -> Self {
        self.state = state;
        self
    }

    /// Set the author.
    pub fn with_author(mut self, author: impl Into<String>) -> Self {
        self.author = author.into();
        self
    }

    /// Set the labels.
    pub fn with_labels(mut self, labels: Vec<String>) -> Self {
        self.labels = labels;
        self
    }

    /// Set the assigned users.
    pub fn with_assignees(mut self, assignees: Vec<String>) -> Self {
        self.assignees = assignees;
        self
    }

    /// Set the creation time.
    pub fn with_created_at(mut self, created_at: OffsetDateTime) -> Self {
        self.created_at = created_at;
        self
    }

    /// Set the time of the last update.
    pub fn with_updated_at(mut self, updated_at: OffsetDateTime) -> Self {
        self.updated_at = updated_at;
        self
    }

    /// Set the URL.
    pub fn with_url(mut self, url: impl Into<String>) -> Self {
        self.url = url.into();
        self
    }

    /// Set the comments.
    pub fn with_comments(mut self, comments: Vec<IssueComment>) -> Self {
        self.comments = comments;
        self
    }

    /// Set the platform-specific metadata.
    pub fn with_metadata(mut self, metadata: serde_json::Value) -> Self {
        self.metadata = metadata;
        self
    }
}

/// Issue state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum IssueState {
    /// The issue is open.
    #[default]
    Open,
    /// The issue is closed.
    Closed,
    /// Work on the issue is in progress.
    InProgress,
    /// The issue is resolved.
    Resolved,
    /// The issue is closed and will not be fixed.
    Wontfix,
}

/// A comment on an issue.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IssueComment {
    /// Comment ID.
    pub id: String,
    /// Comment author.
    pub author: String,
    /// Comment body.
    pub body: String,
    /// When the comment was created.
    #[serde(with = "crate::timestamp")]
    pub created_at: OffsetDateTime,
}

impl IssueComment {
    /// Create a comment with an identifier, an author and a body. The creation
    /// time is now.
    pub fn new(id: impl Into<String>, author: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            author: author.into(),
            body: body.into(),
            created_at: OffsetDateTime::now_utc(),
        }
    }

    /// Set the creation time.
    pub fn with_created_at(mut self, created_at: OffsetDateTime) -> Self {
        self.created_at = created_at;
        self
    }
}

/// Summary information about an issue for listing.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IssueSummary {
    /// Issue ID or number.
    pub id: String,
    /// Issue title.
    pub title: String,
    /// Issue state.
    pub state: IssueState,
    /// Labels.
    pub labels: Vec<String>,
    /// When the issue was created.
    #[serde(with = "crate::timestamp")]
    pub created_at: OffsetDateTime,
    /// URL to the issue.
    pub url: String,
}

impl IssueSummary {
    /// Create a summary with an identifier and a title. The state is open, the
    /// creation time is now, and the labels and the URL are empty.
    pub fn new(id: impl Into<String>, title: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            state: IssueState::Open,
            labels: Vec::new(),
            created_at: OffsetDateTime::now_utc(),
            url: String::new(),
        }
    }

    /// Set the state.
    pub fn with_state(mut self, state: IssueState) -> Self {
        self.state = state;
        self
    }

    /// Set the labels.
    pub fn with_labels(mut self, labels: Vec<String>) -> Self {
        self.labels = labels;
        self
    }

    /// Set the creation time.
    pub fn with_created_at(mut self, created_at: OffsetDateTime) -> Self {
        self.created_at = created_at;
        self
    }

    /// Set the URL.
    pub fn with_url(mut self, url: impl Into<String>) -> Self {
        self.url = url.into();
        self
    }
}

impl From<&Issue> for IssueSummary {
    fn from(issue: &Issue) -> Self {
        Self {
            id: issue.id.clone(),
            title: issue.title.clone(),
            state: issue.state,
            labels: issue.labels.clone(),
            created_at: issue.created_at,
            url: issue.url.clone(),
        }
    }
}

/// Filter for listing issues.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IssueFilter {
    /// Filter by state.
    pub state: Option<IssueState>,
    /// Filter by labels (all must match).
    pub labels: Option<Vec<String>>,
    /// Filter by assignee.
    pub assignee: Option<String>,
    /// Search query.
    pub query: Option<String>,
    /// Maximum number of results.
    pub limit: Option<usize>,
}

impl IssueFilter {
    /// Create a new empty filter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Filter by state.
    pub fn with_state(mut self, state: IssueState) -> Self {
        self.state = Some(state);
        self
    }

    /// Filter by labels.
    pub fn with_labels(mut self, labels: Vec<String>) -> Self {
        self.labels = Some(labels);
        self
    }

    /// Filter by assignee.
    pub fn with_assignee(mut self, assignee: impl Into<String>) -> Self {
        self.assignee = Some(assignee.into());
        self
    }

    /// Search query.
    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query = Some(query.into());
        self
    }

    /// Maximum results. An integration reads one page of at most 100 issues.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }
}

/// Pages of 100 comments that `get_comments` reads at most.
const MAX_COMMENT_PAGES: usize = 100;

fn too_many_comments() -> AgentError {
    AgentError::ApiError(format!(
        "the issue has more than {} comments",
        MAX_COMMENT_PAGES * 100
    ))
}

/// Result of posting a comment.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PostedComment {
    /// The comment ID assigned by the platform.
    pub id: String,
    /// URL to the comment.
    pub url: String,
}

impl PostedComment {
    /// Create the result with the comment identifier and its URL.
    pub fn new(id: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            url: url.into(),
        }
    }
}

// ============================================================
// Source control types
// ============================================================

/// A file to include in a commit.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CommitFile {
    /// Repository-relative path (e.g. `src/lib.rs`).
    pub path: String,
    /// Full file content (UTF-8).
    pub content: String,
}

impl CommitFile {
    /// Create a file with a repository-relative path and its content.
    pub fn new(path: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            content: content.into(),
        }
    }
}

/// Result of creating a branch.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CreatedBranch {
    /// Branch name.
    pub name: String,
    /// Commit SHA the branch points at.
    pub sha: String,
}

impl CreatedBranch {
    /// Create the result with the branch name and the commit SHA.
    pub fn new(name: impl Into<String>, sha: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            sha: sha.into(),
        }
    }
}

/// Result of creating a commit.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CreatedCommit {
    /// Commit SHA.
    pub sha: String,
    /// URL to the commit on the platform.
    pub url: String,
}

impl CreatedCommit {
    /// Create the result with the commit SHA and its URL.
    pub fn new(sha: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            sha: sha.into(),
            url: url.into(),
        }
    }
}

/// Parameters for opening a pull / merge request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PullRequestParams {
    /// PR/MR title.
    pub title: String,
    /// PR/MR body / description.
    pub body: String,
    /// Source branch (head).
    pub head: String,
    /// Target branch (base).
    pub base: String,
}

impl PullRequestParams {
    /// Create the parameters with a title, a body, the source branch and the
    /// target branch.
    pub fn new(
        title: impl Into<String>,
        body: impl Into<String>,
        head: impl Into<String>,
        base: impl Into<String>,
    ) -> Self {
        Self {
            title: title.into(),
            body: body.into(),
            head: head.into(),
            base: base.into(),
        }
    }
}

/// Result of creating a pull / merge request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CreatedPullRequest {
    /// Platform-assigned ID string.
    pub id: String,
    /// URL to view the PR/MR.
    pub url: String,
    /// PR/MR number on the platform.
    pub number: u64,
}

impl CreatedPullRequest {
    /// Create the result with the identifier, the URL and the number.
    pub fn new(id: impl Into<String>, url: impl Into<String>, number: u64) -> Self {
        Self {
            id: id.into(),
            url: url.into(),
            number,
        }
    }
}

/// Parsed response from a clarification comment.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ParsedClarificationResponse {
    /// Selected checkbox options (labels).
    pub selected_options: Vec<String>,
    /// Free-form text reply (if any).
    pub reply_text: Option<String>,
}

impl ParsedClarificationResponse {
    /// Create an empty response: no option is selected and there is no text.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the labels of the selected options.
    pub fn with_selected_options(mut self, selected_options: Vec<String>) -> Self {
        self.selected_options = selected_options;
        self
    }

    /// Set the free-form text reply.
    pub fn with_reply_text(mut self, reply_text: impl Into<String>) -> Self {
        self.reply_text = Some(reply_text.into());
        self
    }
}

/// Option for a clarification question.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ClarificationQuestionOption {
    /// The option label.
    pub label: String,
    /// Whether this is the recommended option.
    pub recommended: bool,
}

impl ClarificationQuestionOption {
    /// Create an option with a label. It is not the recommended option.
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            recommended: false,
        }
    }

    /// Set whether this is the recommended option.
    pub fn with_recommended(mut self, recommended: bool) -> Self {
        self.recommended = recommended;
        self
    }
}

/// The lines of `text` with one space between them. A checkbox of markdown has one line.
pub(crate) fn one_line(text: &str) -> String {
    let lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    lines.collect::<Vec<_>>().join(" ")
}

/// Format a clarification question as a markdown comment.
///
/// Creates a comment with checkboxes that users can select. A line break in a label becomes a
/// space, because a checkbox has one line.
pub fn format_clarification_comment(
    question: &str,
    options: &[ClarificationQuestionOption],
    multi_select: bool,
) -> String {
    let mut comment = String::new();
    comment.push_str("## 🤖 需要您的輸入\n\n");
    comment.push_str(&format!("**問題**: {}\n\n", question));

    if !options.is_empty() {
        if multi_select {
            comment.push_str("請勾選（可多選）:\n");
        } else {
            comment.push_str("請勾選（單選）:\n");
        }

        for opt in options {
            let label = one_line(&opt.label);
            if opt.recommended {
                comment.push_str(&format!("- [ ] {label} ⭐ 推薦\n"));
            } else {
                comment.push_str(&format!("- [ ] {label}\n"));
            }
        }
        comment.push('\n');
    }

    comment.push_str("---\n");
    comment.push_str("*如果以上都不適合，請直接回覆說明。*\n");

    comment
}

/// Parse a markdown comment to extract selected checkboxes and reply text.
///
/// Handles both edited checkbox selections (`[x]`) and reply comments.
///
/// In a comment made by [`format_clarification_comment`], the question and the other lines of
/// the template are not reply text, and a checkbox in the question is not an option. All other
/// lines below the question are reply text. A text between the question and the line above the
/// checkboxes counts as a part of the question.
///
/// After a checkbox, and before the last line of the template, a list item (`- `) is
/// not reply text. The reply text has no blank lines and no spaces around a line, so the
/// indentation of a list or of code is lost. Read the comment itself when you need it.
pub fn parse_clarification_response(comment_body: &str) -> ParsedClarificationResponse {
    let mut response = ParsedClarificationResponse::default();

    let lines: Vec<&str> = comment_body.lines().map(str::trim).collect();
    let template = TemplateLines::find(&lines);
    let mut in_checkbox_section = false;
    let mut reply_lines = Vec::new();

    for (index, &line) in lines.iter().enumerate() {
        if template.contains(index) {
            if template.footer == Some(index) {
                in_checkbox_section = false;
            }
            continue;
        }

        // Check for checked checkbox: - [x] or - [X]
        if line.starts_with("- [x]") || line.starts_with("- [X]") {
            in_checkbox_section = true;
            // Extract the label (remove checkbox, recommended marker, and trim)
            let label = line[5..]
                .trim()
                .trim_end_matches("⭐ 推薦")
                .trim_end_matches("⭐ Recommended")
                .trim_end_matches("(Recommended)")
                .trim_end_matches("(推薦)")
                .trim();
            if !label.is_empty() {
                response.selected_options.push(label.to_string());
            }
        } else if line.starts_with("- [ ]") {
            // Unchecked checkbox, just mark we're in checkbox section
            in_checkbox_section = true;
        } else if !line.is_empty() && !(in_checkbox_section && line.starts_with("- ")) {
            reply_lines.push(line);
        }
    }

    if !reply_lines.is_empty() {
        response.reply_text = Some(reply_lines.join("\n"));
    }

    response
}

/// The indexes of the lines that [`format_clarification_comment`] wrote, without the options.
/// All are empty for a comment that is not made from the template.
#[derive(Default)]
struct TemplateLines {
    /// The line with the title.
    title: Option<usize>,
    /// The question and the line above the options.
    question: std::ops::Range<usize>,
    /// The rule above the last line.
    rule: Option<usize>,
    /// The last line.
    footer: Option<usize>,
}

impl TemplateLines {
    fn find(lines: &[&str]) -> Self {
        let Some(start) = lines.iter().position(|line| line.starts_with("**問題**")) else {
            return Self::default();
        };
        let last = |range: std::ops::Range<usize>, test: &dyn Fn(&str) -> bool| {
            range.rev().find(|&index| test(lines[index]))
        };
        // The question can have each line of the template in its text, so the last one counts.
        let footer = last(start..lines.len(), &|l| l.starts_with("*如果以上都不適合"));
        let end = footer.unwrap_or(lines.len());
        let rule = last(start..end, &|line| !line.is_empty()).filter(|&i| lines[i] == "---");
        let header = last(start..end, &|line| line.starts_with("請勾選（"));
        let question_end = match header {
            Some(header) => header + 1,
            None if footer.is_some() => rule.unwrap_or(end),
            // Someone removed the last line.
            None => (start..end)
                .find(|&i| lines[i].starts_with("- [") || lines[i] == "---")
                .unwrap_or(end),
        };
        Self {
            title: last(0..start, &|line| line.starts_with("##")),
            question: start..question_end,
            rule,
            footer,
        }
    }

    fn contains(&self, index: usize) -> bool {
        self.question.contains(&index)
            || [self.title, self.rule, self.footer].contains(&Some(index))
    }
}

/// Trait for platform integrations.
///
/// Platform integrations provide access to external issue tracking,
/// project management, and source control systems.
#[async_trait]
pub trait PlatformIntegration: Send + Sync {
    /// Get the platform name.
    fn name(&self) -> &str;

    /// Get a single issue by ID.
    async fn get_issue(&self, id: &str) -> AgentResult<Issue>;

    /// List issues matching a filter.
    async fn list_issues(&self, filter: &IssueFilter) -> AgentResult<Vec<IssueSummary>>;

    /// Get comments for an issue. The integrations of this crate read every
    /// page, and return an error for an issue with more than 10 000 comments.
    async fn get_comments(&self, issue_id: &str) -> AgentResult<Vec<IssueComment>>;

    /// Post a comment to an issue.
    async fn post_comment(&self, issue_id: &str, body: &str) -> AgentResult<PostedComment>;

    // ---- Source control ----

    /// Create a new branch from `from_ref` (branch name or commit SHA).
    ///
    /// Default implementation returns [`AgentError::PlatformError`].
    /// Override in platforms that support source control.
    async fn create_branch(
        &self,
        _branch_name: &str,
        _from_ref: &str,
    ) -> AgentResult<CreatedBranch> {
        Err(AgentError::PlatformError(format!(
            "{} does not support source control",
            self.name()
        )))
    }

    /// Create a single commit on `branch` containing all `files`.
    ///
    /// GitHub creates or replaces each file, and gives it the mode 100644, also when the old
    /// file was executable. GitLab only creates: a file that is on the branch already gives
    /// an error.
    ///
    /// Default implementation returns [`AgentError::PlatformError`].
    async fn create_commit(
        &self,
        _branch: &str,
        _message: &str,
        _files: &[CommitFile],
    ) -> AgentResult<CreatedCommit> {
        Err(AgentError::PlatformError(format!(
            "{} does not support source control",
            self.name()
        )))
    }

    /// Open a pull request (GitHub) or merge request (GitLab).
    ///
    /// Default implementation returns [`AgentError::PlatformError`].
    async fn create_pull_request(
        &self,
        _params: &PullRequestParams,
    ) -> AgentResult<CreatedPullRequest> {
        Err(AgentError::PlatformError(format!(
            "{} does not support pull requests",
            self.name()
        )))
    }

    /// Convert this integration into a set of tools.
    fn into_tools(self: Box<Self>) -> Vec<Box<dyn Tool>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_issue_filter_builder() {
        let filter = IssueFilter::new()
            .with_state(IssueState::Open)
            .with_labels(vec!["bug".to_string()])
            .with_limit(10);

        assert_eq!(filter.state, Some(IssueState::Open));
        assert_eq!(filter.labels, Some(vec!["bug".to_string()]));
        assert_eq!(filter.limit, Some(10));
    }

    #[test]
    fn test_issue_summary_from_issue() {
        let issue = Issue {
            id: "123".to_string(),
            title: "Test Issue".to_string(),
            body: "Description".to_string(),
            state: IssueState::Open,
            author: "user".to_string(),
            labels: vec!["bug".to_string()],
            assignees: vec![],
            created_at: OffsetDateTime::now_utc(),
            updated_at: OffsetDateTime::now_utc(),
            url: "https://example.com/issue/123".to_string(),
            comments: vec![],
            metadata: serde_json::json!({}),
        };

        let summary = IssueSummary::from(&issue);
        assert_eq!(summary.id, "123");
        assert_eq!(summary.title, "Test Issue");
        assert_eq!(summary.state, IssueState::Open);
    }

    #[test]
    fn test_format_clarification_comment() {
        let options = vec![
            ClarificationQuestionOption {
                label: "OAuth 2.0".to_string(),
                recommended: true,
            },
            ClarificationQuestionOption {
                label: "API Key".to_string(),
                recommended: false,
            },
        ];

        let comment = format_clarification_comment("Which auth method?", &options, false);

        assert!(comment.contains("🤖 需要您的輸入"));
        assert!(comment.contains("Which auth method?"));
        assert!(comment.contains("- [ ] OAuth 2.0 ⭐ 推薦"));
        assert!(comment.contains("- [ ] API Key"));
        assert!(comment.contains("單選"));
    }

    #[test]
    fn test_format_clarification_comment_multiselect() {
        let options = vec![
            ClarificationQuestionOption {
                label: "Feature A".to_string(),
                recommended: false,
            },
            ClarificationQuestionOption {
                label: "Feature B".to_string(),
                recommended: true,
            },
        ];

        let comment = format_clarification_comment("Which features?", &options, true);
        assert!(comment.contains("可多選"));
    }

    #[test]
    fn test_parse_clarification_response_checkbox() {
        let comment = r#"## 🤖 需要您的輸入

**問題**: Which auth method?

請勾選（單選）:
- [ ] OAuth 2.0 ⭐ 推薦
- [x] API Key

---
*如果以上都不適合，請直接回覆說明。*
"#;

        let response = parse_clarification_response(comment);
        assert_eq!(response.selected_options, vec!["API Key"]);
        assert!(response.reply_text.is_none());
    }

    #[test]
    fn test_parse_clarification_response_with_reply() {
        let comment = "I think we should use JWT tokens instead.";

        let response = parse_clarification_response(comment);
        assert!(response.selected_options.is_empty());
        assert_eq!(
            response.reply_text,
            Some("I think we should use JWT tokens instead.".to_string())
        );
    }

    /// A reply keeps its bold text and its headings (#1680).
    #[test]
    fn a_reply_with_markdown_is_kept() {
        let reply = "**No**, keep it\n## Why\n---\n- cost";
        let parsed = parse_clarification_response(reply);
        assert_eq!(parsed.reply_text.as_deref(), Some(reply));

        let options = [ClarificationQuestionOption::new("A")];
        let comment = format_clarification_comment("Q\nsecond line", &options, false);
        assert_eq!(parse_clarification_response(&comment).reply_text, None);
        let parsed = parse_clarification_response(&format!("{comment}{reply}"));
        assert_eq!(parsed.reply_text.as_deref(), Some(reply));
    }

    /// A checkbox in the question is not an option, and no line of the reply is lost (#1684).
    #[test]
    fn only_the_options_of_the_template_count() {
        let parse = parse_clarification_response;
        let options = [
            ClarificationQuestionOption::new("A"),
            ClarificationQuestionOption::new("B\n- [x] fake"),
        ];
        let inner = format_clarification_comment("inner\n- [x] fake", &options, false);
        for question in ["Q\n- [x] fake\n---\n## h", inner.as_str()] {
            let comment = format_clarification_comment(question, &options, true);
            let parsed = parse(&comment);
            assert!(parsed.selected_options.is_empty(), "{parsed:?}");
            assert_eq!(parsed.reply_text, None);

            // The person selects B, writes below the options and below the last line.
            let at = comment.rfind("- [ ] B").unwrap();
            let (above, options) = comment.split_at(at);
            let options = options.replace("- [ ] B - [x] fake\n", "- [X] B\n## Why\n---\ncost\n");
            let parsed = parse(&format!("{above}{options}after"));
            assert_eq!(parsed.selected_options, ["B"]);
            let reply = parsed.reply_text.unwrap();
            assert_eq!(reply, "## Why\n---\ncost\nafter");
        }
        // No options: the question goes to the rule above the last line.
        let comment = format_clarification_comment("Q\n- [x] fake", &[], false);
        assert_eq!(parse(&comment).reply_text, None);
        assert!(parse(&comment).selected_options.is_empty());
        // A text above the title is a reply, and someone can remove the last line.
        let parsed = parse("hi\n## t\n**問題**: Q\nmore\n- [x] A\nyes\n");
        assert_eq!(parsed.selected_options, ["A"]);
        assert_eq!(parsed.reply_text.as_deref(), Some("hi\nyes"));
        assert_eq!(parse("**問題**: Q\nmore").reply_text, None);
    }

    #[test]
    fn test_parse_clarification_response_multiple_selected() {
        let comment = r#"- [x] Feature A
- [x] Feature B
- [ ] Feature C

Additional context here."#;

        let response = parse_clarification_response(comment);
        assert_eq!(response.selected_options.len(), 2);
        assert!(response.selected_options.contains(&"Feature A".to_string()));
        assert!(response.selected_options.contains(&"Feature B".to_string()));
        assert_eq!(
            response.reply_text,
            Some("Additional context here.".to_string())
        );
    }
}
