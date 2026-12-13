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

/// The labels of a comma-separated list. A model can send an empty text for "no labels".
fn label_list(text: &str) -> Option<Vec<String>> {
    let labels = text.split(',').map(str::trim).filter(|l| !l.is_empty());
    let labels: Vec<String> = labels.map(str::to_string).collect();
    (!labels.is_empty()).then_some(labels)
}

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

/// The title that [`format_clarification_comment`] writes.
const TITLE: &str = "## 🤖 需要您的輸入";
/// The start of the question.
const QUESTION: &str = "**問題**";
/// The line above the options when one of them can be selected.
const SINGLE: &str = "請勾選（單選）:";
/// The line above the options when more than one of them can be selected.
const MULTI: &str = "請勾選（可多選）:";
/// The line below the options.
const RULE: &str = "---";
/// The last line.
const FOOTER: &str = "*如果以上都不適合，請直接回覆說明。*";
/// The end of the line of a recommended option.
const RECOMMENDED: &str = " ⭐ 推薦";
/// The end of the line of an option whose own label ends like [`RECOMMENDED`] or like this text.
/// Markdown does not show it.
const PLAIN: &str = " <!-- -->";

/// Format a clarification question as a markdown comment.
///
/// Creates a comment with checkboxes that users can select. A line break in a label becomes a
/// space, because a checkbox has one line. [`parse_clarification_response`] does not return an
/// option with an empty label.
///
/// A line of the question that looks like a checkbox or like another line of this template gets a
/// backslash, for example `\- [x] a`. Markdown shows it as plain text, so nobody can select it, and
/// [`parse_clarification_response`] does not take it for an option. In a code block a reader sees
/// the backslash. A code block that the question does not close gets its last line here, so the
/// options stay outside of it.
pub fn format_clarification_comment(
    question: &str,
    options: &[ClarificationQuestionOption],
    multi_select: bool,
) -> String {
    let mut comment = format!("{TITLE}\n\n{QUESTION}: {}\n\n", plain_lines(question));

    if !options.is_empty() {
        comment.push_str(if multi_select { MULTI } else { SINGLE });
        comment.push('\n');

        for opt in options {
            let label = one_line(&opt.label);
            let end = if label.is_empty() {
                ""
            } else if opt.recommended {
                RECOMMENDED
            } else if label.ends_with(RECOMMENDED) || label.ends_with(PLAIN) {
                PLAIN
            } else {
                ""
            };
            comment.push_str(&format!("- [ ] {label}{end}\n"));
        }
        comment.push('\n');
    }

    comment.push_str(&format!("{RULE}\n{FOOTER}\n"));

    comment
}

/// The question with a backslash in each line that looks like a line of the template. The first
/// line is safe, because it is behind [`QUESTION`].
///
/// A code block at the start of the question gets its own line, and an open code block is closed.
fn plain_lines(question: &str) -> String {
    let mut text = String::new();
    let starts_with_fence = fence(question.lines().next().unwrap_or_default()).is_some();
    if starts_with_fence {
        text.push_str("\n\n");
    }
    // The mark and the length of the open code block.
    let mut open: Option<(char, usize)> = None;
    for (n, line) in question.split('\n').enumerate() {
        if n > 0 {
            text.push('\n');
        } else if !starts_with_fence {
            text.push_str(line);
            continue;
        }
        open = match (open, fence(line)) {
            (None, Some((mark, len, _))) => Some((mark, len)),
            (Some((mark, len)), Some((m, l, ""))) if m == mark && l >= len => None,
            (open, _) => open,
        };
        let trimmed = line.trim();
        if trimmed.starts_with(QUESTION) {
            text.push_str(&line.replacen("**", "\\*\\*", 2));
        } else if is_header(trimmed) {
            text.push_str(&line.replacen(':', "\\:", 1));
        } else if is_option(trimmed) || [TITLE, RULE, FOOTER].contains(&trimmed) {
            let start = line.len() - line.trim_start().len();
            text.push_str(&line[..start]);
            text.push('\\');
            text.push_str(&line[start..]);
        } else {
            text.push_str(line);
        }
    }
    if let Some((mark, len)) = open {
        text.push('\n');
        text.extend(std::iter::repeat_n(mark, len));
    }
    text
}

/// The mark, its length and the text after it, when `line` starts or ends a code block of markdown.
fn fence(line: &str) -> Option<(char, usize, &str)> {
    let text = line.trim_start_matches(' ');
    let mark = text.chars().next().filter(|c| "`~".contains(*c))?;
    let rest = text.trim_start_matches(mark);
    let len = text.len() - rest.len();
    let is_fence = len >= 3 && line.len() - text.len() <= 3 && !(mark == '`' && rest.contains('`'));
    is_fence.then(|| (mark, len, rest.trim()))
}

/// Parse a markdown comment to extract selected checkboxes and reply text.
///
/// Handles both edited checkbox selections (`[x]`) and reply comments. A comment can hold more
/// than one template of [`format_clarification_comment`], and text of a person in each place.
///
/// # Selected options
///
/// Each line that starts with `- [x]` or `- [X]` and has a label is a selected option. The result
/// has all of them, in their order. It does not matter where the line is, or which lines of the
/// template someone removed, so a selection is never lost. The label is the one that
/// [`format_clarification_comment`] got, with its lines in one line. It stays equal when it ends
/// with a mark of its own, such as `(Recommended)`. This has two effects:
///
/// - The result does not say which template an option belongs to. When two templates have an equal
///   label, parse their comments one by one.
/// - A selected checkbox that a person wrote in the question or in the reply counts too. One in
///   the `question` of [`format_clarification_comment`] does not, because it has a backslash.
///
/// # Reply text
///
/// The reply text has all other lines without these:
///
/// - The lines of the template: the title, the line above the options, the rule below them and
///   the last line.
/// - The question: from its line to the next line of the template or to the next checkbox. A text
///   that a person writes there counts as a part of the question.
/// - A list item (`- `) between a checkbox and the rule below the options.
///
/// A line that starts as a question does is a reply when the comment has another question and no
/// title is above this one and no options are below it. The heading above a question counts as
/// its title.
///
/// The reply text has no blank lines and no spaces around a line, so the indentation of a list or
/// of code is lost. Read the comment itself when you need it.
pub fn parse_clarification_response(comment_body: &str) -> ParsedClarificationResponse {
    let mut response = ParsedClarificationResponse::default();

    // A blank line has no meaning.
    let lines = comment_body.lines().map(str::trim);
    let lines: Vec<&str> = lines.filter(|line| !line.is_empty()).collect();
    let is_template = template_lines(&lines);
    let mut in_checkbox_section = false;
    let mut reply_lines = Vec::new();

    for (&line, is_template) in lines.iter().zip(is_template) {
        if is_option(line) {
            in_checkbox_section = true;
            // One space belongs to the checkbox. A second one is the start of an end: kit before
            // #1692 wrote it also for an empty label.
            let label = line[5..].strip_prefix(' ').unwrap_or(&line[5..]);
            // The template writes one of the two ends, so remove only one.
            let plain = label.strip_suffix(PLAIN);
            let plain = plain.or_else(|| label.strip_suffix(RECOMMENDED));
            let label = plain.unwrap_or(label).trim();
            if !line.starts_with("- [ ]") && !label.is_empty() {
                response.selected_options.push(label.to_string());
            }
        } else if is_template {
            in_checkbox_section = false;
        } else if !in_checkbox_section || !line.starts_with("- ") || line.starts_with("- [") {
            reply_lines.push(line);
        }
    }

    if !reply_lines.is_empty() {
        response.reply_text = Some(reply_lines.join("\n"));
    }

    response
}

/// Says for each line whether it is a line of a template. An option is not.
fn template_lines(lines: &[&str]) -> Vec<bool> {
    let is_part = |line: &str| is_header(line) || line == TITLE || line == FOOTER;
    let mut marks: Vec<bool> = lines.iter().map(|line| is_part(line)).collect();
    let is_question = |&i: &usize| lines[i].starts_with(QUESTION);
    let questions: Vec<usize> = (0..lines.len()).filter(is_question).collect();

    for (n, &start) in questions.iter().enumerate() {
        let next = questions.get(n + 1).copied().unwrap_or(lines.len());
        let is_end = |line: &str| is_part(line) || is_option(line) || line == RULE;
        let end = (start + 1..next).find(|&i| is_end(lines[i]));
        let end = end.unwrap_or(next);
        let has_options = end < next && (is_header(lines[end]) || is_option(lines[end]));
        let has_title = start > 0 && lines[start - 1] == TITLE;
        if has_title || has_options || questions.len() == 1 {
            marks[start..end].fill(true);
            if start > 0 && lines[start - 1].starts_with("##") {
                marks[start - 1] = true;
            }
        }
    }
    // The rule is above the last line. Someone can remove that line: then the rule is directly
    // below the options or the question.
    for i in (0..lines.len()).filter(|&i| lines[i] == RULE) {
        let is_below = i > 0 && (marks[i - 1] || is_option(lines[i - 1])) && lines[i - 1] != FOOTER;
        marks[i] = is_below || lines.get(i + 1) == Some(&FOOTER);
    }
    marks
}

/// The line above the options.
fn is_header(line: &str) -> bool {
    line == SINGLE || line == MULTI
}

/// An option, selected or not.
fn is_option(line: &str) -> bool {
    ["- [ ]", "- [x]", "- [X]"]
        .iter()
        .any(|mark| line.starts_with(mark))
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
        // Kit before #1692 wrote a mark behind an empty label. A label can be equal to the mark.
        let old =
            "- [x]  ⭐ 推薦\n- [x]  <!-- -->\n- [x] ⭐ 推薦\n- [x]a\n- [x]   b ⭐ 推薦\n- [x]\n";
        let selected = parse_clarification_response(old).selected_options;
        assert_eq!(selected, ["⭐ 推薦", "a", "b"]);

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

    /// Each template in a comment keeps its options, and a reply cannot hide them (#1686).
    #[test]
    fn each_template_in_a_comment_counts() {
        let parse = parse_clarification_response;
        let option = ClarificationQuestionOption::new;
        let footer = "*如果以上都不適合，請直接回覆說明。*\n";
        let first = format_clarification_comment("Q1", &[option("A"), option("B")], false);
        let second = format_clarification_comment("Q2", &[option("X"), option("Y")], true);
        let first = first.replace("[ ] A", "[x] A");
        let second = second.replace("[ ] Y", "[X] Y");

        let parsed = parse(&format!("{first}{second}"));
        assert_eq!(parsed.selected_options, ["A", "Y"]);
        assert_eq!(parsed.reply_text, None);
        let parsed = parse(&format!("top\n{first}- between\n## Why\n{second}below"));
        assert_eq!(parsed.selected_options, ["A", "Y"]);
        let reply = parsed.reply_text.unwrap();
        assert_eq!(reply, "top\n- between\n## Why\nbelow");

        // Without one or both of the last lines.
        let cut = |text: &str| text.replace(footer, "");
        for both in [
            format!("{}{second}", cut(&first)),
            format!("{first}{}", cut(&second)),
            cut(&format!("{first}{second}")),
        ] {
            let parsed = parse(&both);
            assert_eq!(parsed.selected_options, ["A", "Y"], "{both}");
            assert_eq!(parsed.reply_text, None, "{both}");
        }

        // A reply with the words of the template.
        for text in [cut(&first), first.clone()] {
            let parsed = parse(&format!(
                "{text}請勾選（單選） is not clear\n**問題**: cost"
            ));
            assert_eq!(parsed.selected_options, ["A"]);
            let reply = parsed.reply_text.unwrap();
            assert_eq!(reply, "請勾選（單選） is not clear\n**問題**: cost");
        }
        // The second one has no title, or a reply that looks like a question is between the two.
        let untitled = second.replace("## 🤖 需要您的輸入\n", "");
        let parsed = parse(&format!("{first}{untitled}"));
        assert_eq!(parsed.selected_options, ["A", "Y"]);
        assert_eq!(parsed.reply_text, None);
        let parsed = parse(&format!("{first}**問題**: cost\n{second}"));
        assert_eq!(parsed.selected_options, ["A", "Y"]);
        assert_eq!(parsed.reply_text.as_deref(), Some("**問題**: cost"));
        // The question has the last line, or the options and the last line, in its text.
        let options = "請勾選（單選）:\n- [x] fake\n\n---\n";
        for text in [footer.to_string(), format!("{options}{footer}")] {
            let third = format_clarification_comment(&text, &[option("Z")], true);
            let third = third.replace("[ ] Z", "[x] Z");
            let parsed = parse(&format!("{third}{second}"));
            assert_eq!(parsed.selected_options, ["Z", "Y"], "{third}");
            assert_eq!(parsed.reply_text, None, "{third}");
        }
        // A reply can quote the last line too.
        let parsed = parse(&format!("{first}**問題**: cost\n{footer}"));
        assert_eq!(parsed.selected_options, ["A"]);
        // A line above that only looks like a question.
        let parsed = parse(&format!("**問題**: cost\n{first}{second}"));
        assert_eq!(parsed.selected_options, ["A", "Y"]);
        assert_eq!(parsed.reply_text.as_deref(), Some("**問題**: cost"));

        // Both templates are in the question of a third one, with the last line or without it.
        let third = format_clarification_comment(&format!("{first}{second}"), &[option("Z")], true);
        let third = third.replace("[ ] Z", "[x] Z");
        let parsed = parse(&format!("{third}{second}"));
        assert_eq!(parsed.selected_options, ["Z", "Y"]);
        assert_eq!(parsed.reply_text, None);
        let parsed = parse(third.strip_suffix(footer).unwrap());
        assert_eq!(parsed.selected_options, ["Z"]);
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
