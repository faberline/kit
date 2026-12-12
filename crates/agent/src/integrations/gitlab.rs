//! GitLab integration for issue tracking.

use super::{
    too_many_comments, CommitFile, CreatedBranch, CreatedCommit, CreatedPullRequest, Issue,
    IssueComment, IssueFilter, IssueState, IssueSummary, PlatformIntegration, PostedComment,
    PullRequestParams, MAX_COMMENT_PAGES,
};
use crate::error::{AgentError, AgentResult};
use crate::tools::{Tool, ToolParameter};
use crate::url_path;
use async_trait::async_trait;
use kit_http::client::{HttpClient, HttpMethod, RequestBuilder};
use serde::Deserialize;
use std::sync::Arc;
use time::OffsetDateTime;

/// Map the `state` tool argument to the `state` query value.
fn parse_state_arg(state: &str) -> AgentResult<&'static str> {
    match state {
        "opened" | "open" => Ok("opened"),
        "closed" => Ok("closed"),
        "all" => Ok("all"),
        other => Err(AgentError::InvalidArguments(format!(
            "unknown state `{other}`: use opened, closed or all"
        ))),
    }
}

/// Map a filter state to the `state` query value. The issue list has no query
/// value for the other states.
fn state_query(state: &IssueState) -> AgentResult<&'static str> {
    match state {
        IssueState::Open => Ok("opened"),
        IssueState::Closed => Ok("closed"),
        _ => Err(AgentError::NotSupported(
            "the issue list filters only open and closed issues".to_string(),
        )),
    }
}

/// GitLab integration for fetching issues.
pub struct GitLabIntegration {
    client: HttpClient,
    token: String,
    base_url: String,
    project_id: String,
}

/// Decode a project path that the caller already URL-encoded, so `api_url` encodes it once.
pub(crate) fn decode_project_id(project_id: String) -> String {
    urlencoding::decode(&project_id)
        .map(|decoded| decoded.into_owned())
        .unwrap_or(project_id)
}

impl GitLabIntegration {
    /// Create a new GitLab integration.
    ///
    /// # Arguments
    /// * `token` - GitLab personal access token
    /// * `base_url` - GitLab instance URL (e.g., `https://gitlab.com`)
    /// * `project_id` - Project ID or path (e.g., "group/project"). A path that is
    ///   already URL-encoded (e.g., "group%2Fproject") is decoded once, so both forms work.
    ///   GitLab does not return the URL of a comment: with a numeric ID,
    ///   [`PostedComment::url`] is not a page that a browser can open.
    pub fn new(
        token: impl Into<String>,
        base_url: impl Into<String>,
        project_id: impl Into<String>,
    ) -> AgentResult<Self> {
        let base_url = base_url.into();
        let base_url = base_url.trim_end_matches('/').to_string();
        let client = crate::llm::base_url::token_client(Some(&base_url))?;

        Ok(Self {
            client,
            token: token.into(),
            base_url,
            project_id: decode_project_id(project_id.into()),
        })
    }

    /// Build the issue list URL for a filter. Filter values are URL-encoded.
    fn list_url(&self, state: Option<&str>, filter: &IssueFilter) -> String {
        let mut url = self.api_url("issues");
        let mut params = vec![];

        if let Some(state) = state {
            params.push(format!("state={state}"));
        }

        if let Some(labels) = &filter.labels {
            params.push(format!(
                "labels={}",
                labels
                    .iter()
                    .map(|l| urlencoding::encode(l).into_owned())
                    .collect::<Vec<_>>()
                    .join(",")
            ));
        }

        if let Some(assignee) = &filter.assignee {
            params.push(format!(
                "assignee_username={}",
                urlencoding::encode(assignee)
            ));
        }

        if let Some(query) = &filter.query {
            params.push(format!("search={}", urlencoding::encode(query)));
        }

        if let Some(limit) = filter.limit {
            params.push(format!("per_page={}", limit.min(100)));
        }

        if !params.is_empty() {
            url = format!("{}?{}", url, params.join("&"));
        }
        url
    }

    /// List issues with a `state` query value.
    async fn list_issues_in(
        &self,
        state: Option<&str>,
        filter: &IssueFilter,
    ) -> AgentResult<Vec<IssueSummary>> {
        let url = self.list_url(state, filter);

        let issues: Vec<GitLabIssue> = self.get(&url).await?;

        Ok(issues
            .into_iter()
            .map(|i| IssueSummary {
                id: i.iid.to_string(),
                title: i.title,
                state: Self::parse_state(&i.state),
                labels: i.labels,
                created_at: i.created_at,
                url: i.web_url,
            })
            .collect())
    }

    /// Get the API base URL for the project.
    fn api_url(&self, path: &str) -> String {
        let encoded_project = urlencoding::encode(&self.project_id);
        format!(
            "{}/api/v4/projects/{}/{}",
            self.base_url, encoded_project, path
        )
    }

    /// Make an authenticated GET request.
    async fn get<T: for<'de> Deserialize<'de>>(&self, url: &str) -> AgentResult<T> {
        let request = RequestBuilder::new(HttpMethod::Get, url)
            .header("PRIVATE-TOKEN", &self.token)
            .header("Accept", "application/json");

        let response = self
            .client
            .execute_builder(request)
            .await
            .map_err(|e| AgentError::HttpError(format!("GitLab API request failed: {}", e)))?;

        if !response.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(AgentError::ApiError(format!(
                "GitLab API error {}: {}",
                response.status_code, body
            )));
        }

        response
            .json_as()
            .map_err(|e| AgentError::ApiError(format!("Failed to parse GitLab response: {}", e)))
    }

    /// Make an authenticated POST request.
    async fn post<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: serde_json::Value,
    ) -> AgentResult<T> {
        let request = RequestBuilder::new(HttpMethod::Post, url)
            .header("PRIVATE-TOKEN", &self.token)
            .json_value(body);

        let response = self
            .client
            .execute_builder(request)
            .await
            .map_err(|e| AgentError::HttpError(format!("GitLab API request failed: {}", e)))?;

        if !response.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(AgentError::ApiError(format!(
                "GitLab API error {}: {}",
                response.status_code, body
            )));
        }

        response
            .json_as()
            .map_err(|e| AgentError::ApiError(format!("Failed to parse GitLab response: {}", e)))
    }

    fn parse_state(state: &str) -> IssueState {
        match state {
            "opened" => IssueState::Open,
            "closed" => IssueState::Closed,
            _ => IssueState::Open,
        }
    }
}

#[async_trait]
impl PlatformIntegration for GitLabIntegration {
    fn name(&self) -> &str {
        "gitlab"
    }

    async fn get_issue(&self, id: &str) -> AgentResult<Issue> {
        let url = self.api_url(&format!("issues/{}", url_path::issue_number(id)?));
        let gl_issue: GitLabIssue = self.get(&url).await?;

        let comments = self.get_comments(id).await?;

        Ok(Issue {
            id: gl_issue.iid.to_string(),
            title: gl_issue.title,
            body: gl_issue.description.unwrap_or_default(),
            state: Self::parse_state(&gl_issue.state),
            author: gl_issue.author.username,
            labels: gl_issue.labels,
            assignees: gl_issue
                .assignees
                .unwrap_or_default()
                .into_iter()
                .map(|a| a.username)
                .collect(),
            created_at: gl_issue.created_at,
            updated_at: gl_issue.updated_at,
            url: gl_issue.web_url,
            comments,
            metadata: serde_json::json!({
                "gitlab": {
                    "id": gl_issue.id,
                    "project_id": gl_issue.project_id,
                    "milestone": gl_issue.milestone.map(|m| m.title),
                    "weight": gl_issue.weight
                }
            }),
        })
    }

    async fn list_issues(&self, filter: &IssueFilter) -> AgentResult<Vec<IssueSummary>> {
        let state = filter.state.as_ref().map(state_query).transpose()?;
        self.list_issues_in(state, filter).await
    }

    async fn get_comments(&self, issue_id: &str) -> AgentResult<Vec<IssueComment>> {
        let url = self.api_url(&format!(
            "issues/{}/notes",
            url_path::issue_number(issue_id)?
        ));
        let mut comments = Vec::new();
        for page in 1..=MAX_COMMENT_PAGES {
            let notes: Vec<GitLabNote> = self
                .get(&format!("{url}?sort=asc&per_page=100&page={page}"))
                .await?;
            let last = notes.len() < 100;
            // Filter out system notes
            comments.extend(
                notes
                    .into_iter()
                    .filter(|n| !n.system)
                    .map(|n| IssueComment {
                        id: n.id.to_string(),
                        author: n.author.username,
                        body: n.body,
                        created_at: n.created_at,
                    }),
            );
            if last {
                return Ok(comments);
            }
        }
        Err(too_many_comments())
    }

    async fn post_comment(&self, issue_id: &str, body: &str) -> AgentResult<PostedComment> {
        let url = self.api_url(&format!(
            "issues/{}/notes",
            url_path::issue_number(issue_id)?
        ));
        let request_body = serde_json::json!({
            "body": body
        });

        let response: GitLabNoteResponse = self.post(&url, request_body).await?;

        // GitLab gives no URL for a note. The page of the issue has the path of the project in its
        // URL, so a numeric project ID needs the URL that GitLab returns. The comment is there
        // already, so an error here must not look like a failed post.
        let mut page = format!(
            "{}/{}/-/issues/{}",
            self.base_url, self.project_id, issue_id
        );
        if self.project_id.bytes().all(|b| b.is_ascii_digit()) {
            let issue_url = self.api_url(&format!("issues/{issue_id}"));
            if let Ok(issue) = self.get::<GitLabIssuePage>(&issue_url).await {
                page = issue.web_url;
            }
        }
        let note_url = format!("{page}#note_{}", response.id);

        Ok(PostedComment {
            id: response.id.to_string(),
            url: note_url,
        })
    }

    async fn create_branch(&self, branch_name: &str, from_ref: &str) -> AgentResult<CreatedBranch> {
        let url = self.api_url("repository/branches");
        let body = serde_json::json!({
            "branch": branch_name,
            "ref": from_ref
        });

        let branch: GitLabBranch = self.post(&url, body).await?;

        Ok(CreatedBranch {
            name: branch.name,
            sha: branch.commit.id,
        })
    }

    async fn create_commit(
        &self,
        branch: &str,
        message: &str,
        files: &[CommitFile],
    ) -> AgentResult<CreatedCommit> {
        let url = self.api_url("repository/commits");

        let actions: Vec<serde_json::Value> = files
            .iter()
            .map(|f| {
                serde_json::json!({
                    "action": "create",
                    "file_path": f.path,
                    "content": f.content
                })
            })
            .collect();

        let body = serde_json::json!({
            "branch": branch,
            "commit_message": message,
            "actions": actions
        });

        let commit: GitLabCommitResponse = self.post(&url, body).await?;

        // The URL that GitLab returns is right for a numeric project ID too.
        let commit_url = commit.web_url.unwrap_or_else(|| {
            format!(
                "{}/{}/-/commit/{}",
                self.base_url, self.project_id, commit.id
            )
        });

        Ok(CreatedCommit {
            sha: commit.id,
            url: commit_url,
        })
    }

    async fn create_pull_request(
        &self,
        params: &PullRequestParams,
    ) -> AgentResult<CreatedPullRequest> {
        let url = self.api_url("merge_requests");
        let body = serde_json::json!({
            "title":         params.title,
            "description":   params.body,
            "source_branch": params.head,
            "target_branch": params.base
        });

        let mr: GitLabMergeRequest = self.post(&url, body).await?;

        Ok(CreatedPullRequest {
            id: mr.id.to_string(),
            url: mr.web_url,
            number: mr.iid,
        })
    }

    fn into_tools(self: Box<Self>) -> Vec<Box<dyn Tool>> {
        let integration = Arc::new(*self);

        vec![
            Box::new(GetGitLabIssueTool {
                integration: integration.clone(),
            }),
            Box::new(ListGitLabIssuesTool { integration }),
        ]
    }
}

// GitLab API response types

#[derive(Debug, Deserialize)]
struct GitLabIssue {
    id: u64,
    iid: u64,
    project_id: u64,
    title: String,
    description: Option<String>,
    state: String,
    author: GitLabUser,
    labels: Vec<String>,
    assignees: Option<Vec<GitLabUser>>,
    milestone: Option<GitLabMilestone>,
    weight: Option<u32>,
    #[serde(with = "crate::timestamp")]
    created_at: OffsetDateTime,
    #[serde(with = "crate::timestamp")]
    updated_at: OffsetDateTime,
    web_url: String,
}

/// The part of an issue that holds its URL.
#[derive(Debug, Deserialize)]
struct GitLabIssuePage {
    web_url: String,
}

#[derive(Debug, Deserialize)]
struct GitLabUser {
    username: String,
}

#[derive(Debug, Deserialize)]
struct GitLabMilestone {
    title: String,
}

#[derive(Debug, Deserialize)]
struct GitLabNote {
    id: u64,
    author: GitLabUser,
    body: String,
    system: bool,
    #[serde(with = "crate::timestamp")]
    created_at: OffsetDateTime,
}

#[derive(Debug, Deserialize)]
struct GitLabNoteResponse {
    id: u64,
}

// Source control response types

#[derive(Debug, Deserialize)]
struct GitLabBranchCommit {
    id: String,
}

#[derive(Debug, Deserialize)]
struct GitLabBranch {
    name: String,
    commit: GitLabBranchCommit,
}

#[derive(Debug, Deserialize)]
struct GitLabCommitResponse {
    id: String,
    web_url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GitLabMergeRequest {
    id: u64,
    iid: u64,
    web_url: String,
}

// GitLab tools

struct GetGitLabIssueTool {
    integration: Arc<GitLabIntegration>,
}

#[async_trait]
impl Tool for GetGitLabIssueTool {
    fn name(&self) -> &str {
        "gitlab_get_issue"
    }

    fn description(&self) -> &str {
        "Get details of a GitLab issue including comments."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![ToolParameter {
            name: "issue_iid".to_string(),
            description: "The issue IID (project-specific ID)".to_string(),
            required: true,
            parameter_type: "string".to_string(),
        }]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        #[derive(Deserialize)]
        struct Args {
            issue_iid: String,
        }

        let args: Args = serde_json::from_value(arguments)?;
        let issue = self.integration.get_issue(&args.issue_iid).await?;

        Ok(serde_json::to_value(issue)?)
    }
}

struct ListGitLabIssuesTool {
    integration: Arc<GitLabIntegration>,
}

#[async_trait]
impl Tool for ListGitLabIssuesTool {
    fn name(&self) -> &str {
        "gitlab_list_issues"
    }

    fn description(&self) -> &str {
        "List GitLab issues with optional filters."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "state".to_string(),
                description: "Filter by state: opened, closed, or all".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "labels".to_string(),
                description: "Comma-separated list of labels".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "assignee".to_string(),
                description: "Filter by assignee username".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "search".to_string(),
                description: "Search query".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "limit".to_string(),
                description: "Maximum number of issues to return".to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        #[derive(Deserialize)]
        struct Args {
            state: Option<String>,
            labels: Option<String>,
            assignee: Option<String>,
            search: Option<String>,
            limit: Option<usize>,
        }

        let args: Args = serde_json::from_value(arguments)?;

        let mut filter = IssueFilter::new();
        let state = args.state.as_deref().map(parse_state_arg).transpose()?;

        if let Some(labels) = args.labels {
            filter = filter.with_labels(labels.split(',').map(|s| s.trim().to_string()).collect());
        }

        if let Some(assignee) = args.assignee {
            filter = filter.with_assignee(assignee);
        }

        if let Some(search) = args.search {
            filter = filter.with_query(search);
        }

        if let Some(limit) = args.limit {
            filter = filter.with_limit(limit);
        }

        let issues = self.integration.list_issues_in(state, &filter).await?;

        Ok(serde_json::json!({
            "issues": issues,
            "count": issues.len()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_url_encodes_filter_values() {
        let gl = GitLabIntegration::new("tok", "https://gitlab.example.com", "1").unwrap();
        let filter = IssueFilter::new()
            .with_labels(vec!["a&b".to_string(), "c d".to_string()])
            .with_assignee("x&per_page=1#");
        let url = gl.list_url(None, &filter);
        assert!(
            url.ends_with("?labels=a%26b,c%20d&assignee_username=x%26per_page%3D1%23"),
            "{url}"
        );
    }

    #[test]
    fn state_argument_all_lists_every_state() {
        let gl = GitLabIntegration::new("tok", "https://gitlab.example.com", "1").unwrap();
        let url = |arg: &str| gl.list_url(Some(parse_state_arg(arg).unwrap()), &IssueFilter::new());
        assert!(url("all").ends_with("?state=all"));
        assert!(url("open").ends_with("?state=opened"));
        assert!(url("closed").ends_with("?state=closed"));
        let err = parse_state_arg("bogus").unwrap_err();
        assert!(matches!(err, AgentError::InvalidArguments(_)), "{err:?}");
    }

    #[test]
    fn test_gitlab_integration_creation() {
        let integration = GitLabIntegration::new("token", "https://gitlab.com", "group/project");
        assert!(integration.is_ok());
    }

    #[test]
    fn test_gitlab_api_url() {
        let integration =
            GitLabIntegration::new("token", "https://gitlab.com", "group/project").unwrap();
        let url = integration.api_url("issues/1");
        assert_eq!(
            url,
            "https://gitlab.com/api/v4/projects/group%2Fproject/issues/1"
        );
    }

    #[test]
    fn test_gitlab_api_url_encoded_path_is_not_encoded_twice() {
        for id in ["group/project", "group%2Fproject"] {
            let gl = GitLabIntegration::new("token", "https://gitlab.com", id).unwrap();
            assert_eq!(
                gl.api_url("issues"),
                "https://gitlab.com/api/v4/projects/group%2Fproject/issues"
            );
        }
    }

    #[test]
    fn test_gitlab_api_url_numeric_id() {
        let gl = GitLabIntegration::new("token", "https://gitlab.com", "123").unwrap();
        assert_eq!(
            gl.api_url("issues"),
            "https://gitlab.com/api/v4/projects/123/issues"
        );
    }

    #[test]
    fn test_decode_project_id_keeps_invalid_utf8_input() {
        assert_eq!(decode_project_id("a%FFb".into()), "a%FFb");
    }

    #[test]
    fn test_gitlab_api_url_trailing_slash() {
        let integration =
            GitLabIntegration::new("token", "https://gitlab.com/", "group/project").unwrap();
        let url = integration.api_url("issues");
        assert!(url.starts_with("https://gitlab.com/api/v4"));
    }
}
