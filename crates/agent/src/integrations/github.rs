//! GitHub integration for issue tracking.

use super::{
    label_list, too_many_comments, CommitFile, CreatedBranch, CreatedCommit, CreatedPullRequest,
    Issue, IssueComment, IssueFilter, IssueState, IssueSummary, PlatformIntegration, PostedComment,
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

const USER_AGENT: &str = "kit-agent";

/// Map the `state` tool argument to the `state` query value.
fn parse_state_arg(state: &str) -> AgentResult<&'static str> {
    match state {
        "open" => Ok("open"),
        "closed" => Ok("closed"),
        "all" => Ok("all"),
        other => Err(AgentError::InvalidArguments(format!(
            "unknown state `{other}`: use open, closed or all"
        ))),
    }
}

/// Map a filter state to the `state` query value. The issue list has no query
/// value for the other states.
fn state_query(state: &IssueState) -> AgentResult<&'static str> {
    match state {
        IssueState::Open => Ok("open"),
        IssueState::Closed => Ok("closed"),
        _ => Err(AgentError::NotSupported(
            "the issue list filters only open and closed issues".to_string(),
        )),
    }
}

/// The number of items that GitHub gives without `per_page`.
const DEFAULT_PAGE: usize = 30;

fn without_pull_requests(items: Vec<GitHubIssue>) -> Vec<IssueSummary> {
    let issues = items.into_iter().filter(|i| i.pull_request.is_none());
    let summary = |i: GitHubIssue| IssueSummary {
        id: i.number.to_string(),
        title: i.title,
        state: match i.state.as_str() {
            "open" => IssueState::Open,
            "closed" => IssueState::Closed,
            _ => IssueState::Open,
        },
        labels: i.labels.into_iter().map(|l| l.name).collect(),
        created_at: i.created_at,
        url: i.html_url,
    };
    issues.map(summary).collect()
}

/// GitHub integration for fetching issues and pull requests.
pub struct GitHubIntegration {
    client: HttpClient,
    token: String,
    owner: String,
    repo: String,
    api_base: String,
}

impl GitHubIntegration {
    /// Create a new GitHub integration.
    pub fn new(
        token: impl Into<String>,
        owner: impl Into<String>,
        repo: impl Into<String>,
    ) -> AgentResult<Self> {
        let client = crate::llm::base_url::token_client(None)?;

        Ok(Self {
            client,
            token: token.into(),
            owner: owner.into(),
            repo: repo.into(),
            api_base: "https://api.github.com".to_string(),
        })
    }

    /// Get the API base URL.
    fn api_url(&self, path: &str) -> String {
        format!(
            "{}/repos/{}/{}/{}",
            self.api_base, self.owner, self.repo, path
        )
    }

    /// Make an authenticated GET request.
    async fn get<T: for<'de> Deserialize<'de>>(&self, url: &str) -> AgentResult<T> {
        let request = RequestBuilder::new(HttpMethod::Get, url)
            .header("Authorization", format!("Bearer {}", self.token))
            .header("Accept", "application/vnd.github.v3+json")
            .header("User-Agent", USER_AGENT);

        let response = self
            .client
            .execute_builder(request)
            .await
            .map_err(|e| AgentError::HttpError(format!("GitHub API request failed: {}", e)))?;

        if !response.is_success() {
            let body = String::from_utf8_lossy(&response.body);
            return Err(AgentError::ApiError(format!(
                "GitHub API error {}: {}",
                response.status_code, body
            )));
        }

        response
            .json_as()
            .map_err(|e| AgentError::ApiError(format!("Failed to parse GitHub response: {}", e)))
    }

    /// Resolve a branch name or SHA to a commit SHA.
    async fn resolve_ref_sha(&self, git_ref: &str) -> AgentResult<String> {
        // If it already looks like a SHA (40 hex chars), use it directly.
        if git_ref.len() == 40 && git_ref.chars().all(|c| c.is_ascii_hexdigit()) {
            return Ok(git_ref.to_string());
        }
        let url = self.api_url(&format!("git/ref/heads/{}", url_path::segments(git_ref)?));
        let data: GitHubRef = self.get(&url).await?;
        Ok(data.object.sha)
    }

    /// Make an authenticated POST request.
    async fn post<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: serde_json::Value,
    ) -> AgentResult<T> {
        let request = RequestBuilder::new(HttpMethod::Post, url)
            .header("Authorization", format!("Bearer {}", self.token))
            .header("Accept", "application/vnd.github.v3+json")
            .header("User-Agent", USER_AGENT)
            .json_value(body);

        let response = self
            .client
            .execute_builder(request)
            .await
            .map_err(|e| AgentError::HttpError(format!("GitHub API request failed: {}", e)))?;

        if !response.is_success() {
            let body = String::from_utf8_lossy(&response.body);
            return Err(AgentError::ApiError(format!(
                "GitHub API error {}: {}",
                response.status_code, body
            )));
        }

        response
            .json_as()
            .map_err(|e| AgentError::ApiError(format!("Failed to parse GitHub response: {}", e)))
    }

    /// Make an authenticated PATCH request (used for updating refs).
    async fn patch<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: serde_json::Value,
    ) -> AgentResult<T> {
        let request = RequestBuilder::new(HttpMethod::Patch, url)
            .header("Authorization", format!("Bearer {}", self.token))
            .header("Accept", "application/vnd.github.v3+json")
            .header("User-Agent", USER_AGENT)
            .json_value(body);

        let response = self
            .client
            .execute_builder(request)
            .await
            .map_err(|e| AgentError::HttpError(format!("GitHub API request failed: {}", e)))?;

        if !response.is_success() {
            let body = String::from_utf8_lossy(&response.body);
            return Err(AgentError::ApiError(format!(
                "GitHub API error {}: {}",
                response.status_code, body
            )));
        }

        response
            .json_as()
            .map_err(|e| AgentError::ApiError(format!("Failed to parse GitHub response: {}", e)))
    }

    /// List issues with a `state` query value. The issue list endpoint has no
    /// text query, so a filter with a query returns `NotSupported`.
    ///
    /// GitHub gives pull requests in the same list. They are left out, and when issues are
    /// missing for that reason, the next pages are read.
    async fn list_issues_in(
        &self,
        state: Option<&str>,
        filter: &IssueFilter,
    ) -> AgentResult<Vec<IssueSummary>> {
        if filter.query.is_some() {
            return Err(AgentError::NotSupported(
                "the issue list does not support a text query".to_string(),
            ));
        }
        let base = self.api_url("issues");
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
            params.push(format!("assignee={}", urlencoding::encode(assignee)));
        }

        let url = |size: Option<String>| {
            let params: Vec<String> = params.iter().cloned().chain(size).collect();
            let mark = if params.is_empty() { "" } else { "?" };
            format!("{base}{mark}{}", params.join("&"))
        };

        let want = filter.limit.unwrap_or(DEFAULT_PAGE).min(100);
        let size = filter.limit.map(|_| format!("per_page={want}"));
        let first: Vec<GitHubIssue> = self.get(&url(size)).await?;
        let is_last = first.len() < want;
        let mut issues = without_pull_requests(first);
        issues.truncate(want);
        if is_last || issues.len() == want {
            return Ok(issues);
        }

        // Pull requests took the place of issues. Start again with large pages.
        issues.clear();
        for page in 1..=MAX_COMMENT_PAGES {
            let size = format!("per_page=100&page={page}");
            let items: Vec<GitHubIssue> = self.get(&url(Some(size))).await?;
            let is_last = items.len() < 100;
            issues.extend(without_pull_requests(items));
            issues.truncate(want);
            if is_last || issues.len() == want {
                return Ok(issues);
            }
        }
        let limit = MAX_COMMENT_PAGES * 100;
        let next = format!("per_page=1&page={}", limit + 1);
        let rest: Vec<GitHubIssue> = self.get(&url(Some(next))).await?;
        if rest.is_empty() {
            return Ok(issues);
        }
        Err(AgentError::ApiError(format!(
            "the first {limit} items of the list are almost only pull requests and hold only {} \
             of {want} issues: use a filter or a lower limit",
            issues.len()
        )))
    }
}

#[async_trait]
impl PlatformIntegration for GitHubIntegration {
    fn name(&self) -> &str {
        "github"
    }

    async fn get_issue(&self, id: &str) -> AgentResult<Issue> {
        let url = self.api_url(&format!("issues/{}", url_path::issue_number(id)?));
        let gh_issue: GitHubIssue = self.get(&url).await?;
        if gh_issue.pull_request.is_some() {
            return Err(AgentError::InvalidArguments(format!(
                "{} is a pull request, not an issue",
                gh_issue.number
            )));
        }

        // Fetch comments
        let comments = self.get_comments(id).await?;

        Ok(Issue {
            id: gh_issue.number.to_string(),
            title: gh_issue.title,
            body: gh_issue.body.unwrap_or_default(),
            state: match gh_issue.state.as_str() {
                "open" => IssueState::Open,
                "closed" => IssueState::Closed,
                _ => IssueState::Open,
            },
            author: gh_issue.user.map(|u| u.login).unwrap_or_default(),
            labels: gh_issue.labels.into_iter().map(|l| l.name).collect(),
            assignees: gh_issue.assignees.into_iter().map(|a| a.login).collect(),
            created_at: gh_issue.created_at,
            updated_at: gh_issue.updated_at,
            url: gh_issue.html_url,
            comments,
            metadata: serde_json::json!({
                "github": {
                    "id": gh_issue.id,
                    "node_id": gh_issue.node_id,
                    "milestone": gh_issue.milestone.map(|m| m.title)
                }
            }),
        })
    }

    /// List issues. A filter with a query returns `NotSupported`, as does a
    /// state other than open and closed.
    async fn list_issues(&self, filter: &IssueFilter) -> AgentResult<Vec<IssueSummary>> {
        let state = filter.state.as_ref().map(state_query).transpose()?;
        self.list_issues_in(state, filter).await
    }

    async fn get_comments(&self, issue_id: &str) -> AgentResult<Vec<IssueComment>> {
        let url = self.api_url(&format!(
            "issues/{}/comments",
            url_path::issue_number(issue_id)?
        ));
        let mut comments = Vec::new();
        for page in 1..=MAX_COMMENT_PAGES {
            let items: Vec<GitHubComment> =
                self.get(&format!("{url}?per_page=100&page={page}")).await?;
            let last = items.len() < 100;
            comments.extend(items.into_iter().map(|c| IssueComment {
                id: c.id.to_string(),
                author: c.user.map(|u| u.login).unwrap_or_default(),
                body: c.body.unwrap_or_default(),
                created_at: c.created_at,
            }));
            if last {
                return Ok(comments);
            }
        }
        Err(too_many_comments())
    }

    async fn post_comment(&self, issue_id: &str, body: &str) -> AgentResult<PostedComment> {
        let url = self.api_url(&format!(
            "issues/{}/comments",
            url_path::issue_number(issue_id)?
        ));
        let request_body = serde_json::json!({
            "body": body
        });

        let response: GitHubCommentResponse = self.post(&url, request_body).await?;

        Ok(PostedComment {
            id: response.id.to_string(),
            url: response.html_url,
        })
    }

    async fn create_branch(&self, branch_name: &str, from_ref: &str) -> AgentResult<CreatedBranch> {
        // Resolve from_ref to a SHA.
        let sha = self.resolve_ref_sha(from_ref).await?;

        let url = self.api_url("git/refs");
        let body = serde_json::json!({
            "ref": format!("refs/heads/{}", branch_name),
            "sha": sha
        });

        let _: serde_json::Value = self.post(&url, body).await?;

        Ok(CreatedBranch {
            name: branch_name.to_string(),
            sha,
        })
    }

    async fn create_commit(
        &self,
        branch: &str,
        message: &str,
        files: &[CommitFile],
    ) -> AgentResult<CreatedCommit> {
        // 1. Get the current commit SHA on the branch.
        let branch_path = url_path::segments(branch)?;
        let ref_url = self.api_url(&format!("git/ref/heads/{}", branch_path));
        let ref_data: GitHubRef = self.get(&ref_url).await?;
        let parent_sha = ref_data.object.sha.clone();

        // 2. Get the tree SHA of the parent commit.
        let commit_url = self.api_url(&format!("git/commits/{}", parent_sha));
        let parent_commit: GitHubCommitObject = self.get(&commit_url).await?;
        let base_tree_sha = parent_commit.tree.sha;

        // 3. Create blobs for each file.
        let mut tree_entries: Vec<serde_json::Value> = Vec::new();
        for file in files {
            let blob_url = self.api_url("git/blobs");
            let blob_body = serde_json::json!({
                "content": file.content,
                "encoding": "utf-8"
            });
            let blob: GitHubBlob = self.post(&blob_url, blob_body).await?;
            tree_entries.push(serde_json::json!({
                "path": file.path,
                "mode": "100644",
                "type": "blob",
                "sha": blob.sha
            }));
        }

        // 4. Create a new tree.
        let tree_url = self.api_url("git/trees");
        let tree_body = serde_json::json!({
            "base_tree": base_tree_sha,
            "tree": tree_entries
        });
        let new_tree: GitHubTree = self.post(&tree_url, tree_body).await?;

        // 5. Create the commit.
        let commits_url = self.api_url("git/commits");
        let commit_body = serde_json::json!({
            "message": message,
            "tree": new_tree.sha,
            "parents": [parent_sha]
        });
        let new_commit: GitHubCommitCreated = self.post(&commits_url, commit_body).await?;

        // 6. Update the branch ref.
        let patch_url = self.api_url(&format!("git/refs/heads/{}", branch_path));
        let patch_body = serde_json::json!({ "sha": new_commit.sha });
        self.patch::<serde_json::Value>(&patch_url, patch_body)
            .await?;

        Ok(CreatedCommit {
            sha: new_commit.sha,
            url: new_commit.html_url,
        })
    }

    async fn create_pull_request(
        &self,
        params: &PullRequestParams,
    ) -> AgentResult<CreatedPullRequest> {
        let url = self.api_url("pulls");
        let body = serde_json::json!({
            "title": params.title,
            "body":  params.body,
            "head":  params.head,
            "base":  params.base
        });

        let pr: GitHubPullRequest = self.post(&url, body).await?;

        Ok(CreatedPullRequest {
            id: pr.id.to_string(),
            url: pr.html_url,
            number: pr.number,
        })
    }

    fn into_tools(self: Box<Self>) -> Vec<Box<dyn Tool>> {
        let integration = Arc::new(*self);

        vec![
            Box::new(GetGitHubIssueTool {
                integration: integration.clone(),
            }),
            Box::new(ListGitHubIssuesTool { integration }),
        ]
    }
}

// GitHub API response types

#[derive(Debug, Deserialize)]
struct GitHubIssue {
    id: u64,
    node_id: String,
    number: u64,
    title: String,
    body: Option<String>,
    state: String,
    /// Null when the account no longer exists.
    user: Option<GitHubUser>,
    labels: Vec<GitHubLabel>,
    assignees: Vec<GitHubUser>,
    milestone: Option<GitHubMilestone>,
    #[serde(with = "crate::timestamp")]
    created_at: OffsetDateTime,
    #[serde(with = "crate::timestamp")]
    updated_at: OffsetDateTime,
    html_url: String,
    /// Present only when the item is a pull request.
    #[serde(default)]
    pull_request: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct GitHubUser {
    login: String,
}

#[derive(Debug, Deserialize)]
struct GitHubLabel {
    name: String,
}

#[derive(Debug, Deserialize)]
struct GitHubMilestone {
    title: String,
}

#[derive(Debug, Deserialize)]
struct GitHubComment {
    id: u64,
    /// Null when the account no longer exists.
    user: Option<GitHubUser>,
    body: Option<String>,
    #[serde(with = "crate::timestamp")]
    created_at: OffsetDateTime,
}

#[derive(Debug, Deserialize)]
struct GitHubCommentResponse {
    id: u64,
    html_url: String,
}

// Git database / source control response types

#[derive(Debug, Deserialize)]
struct GitHubRef {
    object: GitHubRefObject,
}

#[derive(Debug, Deserialize)]
struct GitHubRefObject {
    sha: String,
}

#[derive(Debug, Deserialize)]
struct GitHubCommitObject {
    tree: GitHubTreeRef,
}

#[derive(Debug, Deserialize)]
struct GitHubTreeRef {
    sha: String,
}

#[derive(Debug, Deserialize)]
struct GitHubBlob {
    sha: String,
}

#[derive(Debug, Deserialize)]
struct GitHubTree {
    sha: String,
}

#[derive(Debug, Deserialize)]
struct GitHubCommitCreated {
    sha: String,
    #[serde(default)]
    html_url: String,
}

#[derive(Debug, Deserialize)]
struct GitHubPullRequest {
    id: u64,
    number: u64,
    html_url: String,
}

// GitHub tools

struct GetGitHubIssueTool {
    integration: Arc<GitHubIntegration>,
}

#[async_trait]
impl Tool for GetGitHubIssueTool {
    fn name(&self) -> &str {
        "github_get_issue"
    }

    fn description(&self) -> &str {
        "Get details of a GitHub issue including comments."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![ToolParameter {
            name: "issue_number".to_string(),
            description: "The issue number".to_string(),
            required: true,
            parameter_type: "string".to_string(),
        }]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        #[derive(Deserialize)]
        struct Args {
            issue_number: String,
        }

        let args: Args = serde_json::from_value(arguments)?;
        let issue = self.integration.get_issue(&args.issue_number).await?;

        Ok(serde_json::to_value(issue)?)
    }
}

struct ListGitHubIssuesTool {
    integration: Arc<GitHubIntegration>,
}

#[async_trait]
impl Tool for ListGitHubIssuesTool {
    fn name(&self) -> &str {
        "github_list_issues"
    }

    fn description(&self) -> &str {
        "List GitHub issues with optional filters."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "state".to_string(),
                description: "Filter by state: open, closed, or all".to_string(),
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
                name: "limit".to_string(),
                description: "Maximum number of issues to return, at most 100. The default is 30"
                    .to_string(),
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
            limit: Option<usize>,
        }

        let args: Args = serde_json::from_value(arguments)?;

        let mut filter = IssueFilter::new();
        let state = args.state.as_deref().map(parse_state_arg).transpose()?;

        filter.labels = args.labels.as_deref().and_then(label_list);

        if let Some(assignee) = args.assignee {
            filter = filter.with_assignee(assignee);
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
    fn user_agent_is_kit_agent() {
        assert_eq!(USER_AGENT, "kit-agent");
    }

    #[test]
    fn test_github_integration_creation() {
        let integration = GitHubIntegration::new("token", "owner", "repo");
        assert!(integration.is_ok());
    }

    #[test]
    fn test_github_api_url() {
        let integration = GitHubIntegration::new("token", "owner", "repo").unwrap();
        let url = integration.api_url("issues/1");
        assert_eq!(url, "https://api.github.com/repos/owner/repo/issues/1");
    }
}

#[cfg(test)]
mod coverage_tests {
    use super::*;
    use serde_json::json;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Mutex;

    type Log = Arc<Mutex<Vec<String>>>;

    /// Index of the blank line that ends the request headers.
    fn header_end(data: &[u8]) -> Option<usize> {
        data.windows(4).position(|w| w == b"\r\n\r\n")
    }

    /// Read one request: its headers, then the body that `Content-Length` announces.
    fn read_request(stream: &mut TcpStream) -> Vec<u8> {
        let mut data = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            let n = match stream.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            data.extend_from_slice(&buf[..n]);
            if let Some(end) = header_end(&data) {
                let headers = String::from_utf8_lossy(&data[..end]).to_lowercase();
                let len = headers
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if data.len() >= end + 4 + len {
                    break;
                }
            }
        }
        data
    }

    /// `"<METHOD> <path>"` of a raw request, with the query string cut off.
    fn request_key(request: &str) -> String {
        let first = request.lines().next().unwrap_or("");
        let line = first.strip_suffix(" HTTP/1.1").unwrap_or(first);
        line.split('?').next().unwrap_or(line).to_string()
    }

    /// Serve one request per connection. A route matches when its key equals the
    /// request key exactly; no match gives 404 with `{}`. Each raw request is
    /// logged before its response is sent.
    /// Serve `routes` on 127.0.0.1. A route with status 0 closes the
    /// connection without a reply.
    fn serve(routes: Vec<(&'static str, u16, String)>) -> (u16, Log) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let log_thread = Arc::clone(&log);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let request = String::from_utf8_lossy(&read_request(&mut stream)).to_string();
                let key = request_key(&request);
                log_thread.lock().unwrap().push(request);
                let (status, body) = routes
                    .iter()
                    .find(|(k, _, _)| *k == key)
                    .map(|(_, status, body)| (*status, body.clone()))
                    .unwrap_or((404, "{}".to_string()));
                if status == 0 {
                    continue;
                }
                let response = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        (port, log)
    }

    /// The first line of each logged request, as sent.
    fn request_lines(log: &Log) -> Vec<String> {
        log.lock()
            .unwrap()
            .iter()
            .map(|r| r.lines().next().unwrap_or("").to_string())
            .collect()
    }

    fn gh(port: u16) -> GitHubIntegration {
        let mut g = GitHubIntegration::new("tok", "o", "r").unwrap();
        g.api_base = format!("http://127.0.0.1:{port}");
        g
    }

    fn issue_json(number: u64, state: &str) -> serde_json::Value {
        json!({
            "id": 11,
            "node_id": "N1",
            "number": number,
            "title": "T",
            "body": "B",
            "state": state,
            "user": {"login": "u1"},
            "labels": [{"name": "l1"}, {"name": "l2"}],
            "assignees": [{"login": "a1"}],
            "milestone": {"title": "M1"},
            "created_at": "2024-01-02T03:04:05Z",
            "updated_at": "2024-01-03T03:04:05Z",
            "html_url": format!("http://127.0.0.1/o/r/issues/{number}")
        })
    }

    fn comments_json() -> serde_json::Value {
        json!([{
            "id": 5,
            "user": {"login": "c1"},
            "body": "hi",
            "created_at": "2024-02-01T00:00:00Z"
        }])
    }

    // PlatformIntegration

    #[tokio::test]
    async fn get_issue_maps_all_fields() {
        let (port, log) = serve(vec![
            (
                "GET /repos/o/r/issues/1",
                200,
                issue_json(1, "open").to_string(),
            ),
            (
                "GET /repos/o/r/issues/1/comments",
                200,
                comments_json().to_string(),
            ),
        ]);

        let issue = gh(port).get_issue("1").await.unwrap();

        assert_eq!(issue.id, "1");
        assert_eq!(issue.title, "T");
        assert_eq!(issue.body, "B");
        assert_eq!(issue.state, IssueState::Open);
        assert_eq!(issue.author, "u1");
        assert_eq!(issue.labels, vec!["l1", "l2"]);
        assert_eq!(issue.assignees, vec!["a1"]);
        assert_eq!(issue.url, "http://127.0.0.1/o/r/issues/1");
        assert_eq!(issue.comments.len(), 1);
        assert_eq!(issue.comments[0].id, "5");
        assert_eq!(issue.comments[0].author, "c1");
        assert_eq!(issue.comments[0].body, "hi");
        assert_eq!(
            issue.metadata,
            json!({"github": {"id": 11, "node_id": "N1", "milestone": "M1"}})
        );

        let raw = log.lock().unwrap();
        assert!(raw[0].to_lowercase().contains("authorization: bearer tok"));
        assert!(raw[0].to_lowercase().contains("user-agent: kit-agent"));
    }

    #[tokio::test]
    async fn get_issue_closed_unknown_state_and_nulls() {
        let (port, _log) = serve(vec![
            (
                "GET /repos/o/r/issues/1",
                200,
                issue_json(1, "closed").to_string(),
            ),
            ("GET /repos/o/r/issues/1/comments", 200, "[]".to_string()),
        ]);
        let closed = gh(port).get_issue("1").await.unwrap();
        assert_eq!(closed.state, IssueState::Closed);

        let mut weird = issue_json(1, "weird");
        weird["body"] = json!(null);
        weird["milestone"] = json!(null);
        let (port, _log) = serve(vec![
            ("GET /repos/o/r/issues/1", 200, weird.to_string()),
            ("GET /repos/o/r/issues/1/comments", 200, "[]".to_string()),
        ]);
        let issue = gh(port).get_issue("1").await.unwrap();
        assert_eq!(issue.state, IssueState::Open);
        assert_eq!(issue.body, "");
        assert!(issue.metadata["github"]["milestone"].is_null());
    }

    #[tokio::test]
    async fn get_issue_http_error_exact() {
        let (port, _log) = serve(vec![(
            "GET /repos/o/r/issues/9",
            404,
            "{\"message\":\"Not Found\"}".to_string(),
        )]);

        let result = gh(port).get_issue("9").await;
        assert!(
            matches!(&result, Err(AgentError::ApiError(m)) if m == "GitHub API error 404: {\"message\":\"Not Found\"}"),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn get_issue_bad_json() {
        let (port, _log) = serve(vec![("GET /repos/o/r/issues/1", 200, "[]".to_string())]);

        let result = gh(port).get_issue("1").await;
        assert!(
            matches!(&result, Err(AgentError::ApiError(m)) if m.starts_with("Failed to parse GitHub response:")),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn get_issue_connection_refused() {
        let result = gh(1).get_issue("1").await;
        assert!(
            matches!(&result, Err(AgentError::HttpError(m)) if m.starts_with("GitHub API request failed:")),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn get_issue_comments_error_propagates() {
        let (port, _log) = serve(vec![
            (
                "GET /repos/o/r/issues/1",
                200,
                issue_json(1, "open").to_string(),
            ),
            ("GET /repos/o/r/issues/1/comments", 500, "boom".to_string()),
        ]);

        let result = gh(port).get_issue("1").await;
        assert!(
            matches!(&result, Err(AgentError::ApiError(m)) if m == "GitHub API error 500: boom"),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn get_comments_maps_fields() {
        let (port, _log) = serve(vec![(
            "GET /repos/o/r/issues/1/comments",
            200,
            comments_json().to_string(),
        )]);

        let comments = gh(port).get_comments("1").await.unwrap();

        assert_eq!(comments.len(), 1);
        assert_eq!(comments[0].id, "5");
        assert_eq!(comments[0].author, "c1");
        assert_eq!(comments[0].body, "hi");
        assert_eq!(
            crate::timestamp::format(comments[0].created_at),
            "2024-02-01T00:00:00Z"
        );
    }

    /// Serves `pages[n - 1]` for a request with `page=n`, and the last page after it.
    fn serve_pages(pages: Vec<String>) -> (u16, Log) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let log_thread = Arc::clone(&log);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let request = String::from_utf8_lossy(&read_request(&mut stream)).to_string();
                let (_, rest) = request.split_once("&page=").unwrap();
                let page: usize = rest.split(' ').next().unwrap().parse().unwrap();
                log_thread.lock().unwrap().push(request);
                let body = &pages[page.min(pages.len()) - 1];
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (port, log)
    }

    /// Serves a list of `total` items as GitHub does, with `per_page` and `page`.
    fn serve_list(total: u64, is_issue: fn(u64) -> bool) -> (u16, Log) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let log_thread = Arc::clone(&log);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let request = String::from_utf8_lossy(&read_request(&mut stream)).to_string();
                let number = |name: &str, default: u64| {
                    let rest = request.split_once(name).map(|(_, rest)| rest);
                    let text = rest.and_then(|rest| rest.split(['&', ' ']).next());
                    text.map_or(default, |text| text.parse().unwrap())
                };
                let (size, page) = (number("per_page=", 30), number("&page=", 1));
                log_thread.lock().unwrap().push(request.clone());
                let item = |n: u64| {
                    let mut item = issue_json(n, "open");
                    if !is_issue(n) {
                        item["pull_request"] = json!({});
                    }
                    item
                };
                let items = (page - 1) * size + 1..(page * size).min(total) + 1;
                let body = json!(items.map(item).collect::<Vec<_>>()).to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK
Content-Length: {}
Connection: close

{body}",
                    body.len()
                );
            }
        });
        (port, log)
    }

    /// Before, the list was short or empty when the newest items were pull requests.
    #[tokio::test]
    async fn list_issues_reads_past_pull_requests() {
        let is_issue = |n: u64| n == 90 || n.is_multiple_of(100);
        for (limit, want, requests) in [
            (Some(0), vec![], 1),
            (Some(2), vec!["90", "100"], 2),
            (Some(3), vec!["90", "100", "200"], 3),
            (None, vec!["90", "100", "200"], 4),
        ] {
            let (port, log) = serve_list(250, is_issue);
            let mut filter = IssueFilter::new().with_state(IssueState::Open);
            filter.limit = limit;
            let issues = gh(port).list_issues(&filter).await.unwrap();
            let ids: Vec<&str> = issues.iter().map(|i| i.id.as_str()).collect();
            assert_eq!(ids, want, "{limit:?}");
            let lines = request_lines(&log);
            assert_eq!(lines.len(), requests, "{lines:?}");
            for (n, line) in lines.iter().enumerate().skip(1) {
                let query = format!("?state=open&per_page=100&page={n} ");
                assert!(line.contains(&query), "{line}");
            }
        }
    }

    /// The list does not read without an end, and does not look complete when it is not.
    #[tokio::test]
    async fn list_issues_with_too_many_pull_requests_is_an_error() {
        let (port, log) = serve_list(1_000_000, |_| false);
        let err = gh(port).list_issues(&IssueFilter::new()).await.unwrap_err();
        assert!(err.to_string().contains("10000"), "{err}");
        assert!(err.to_string().contains(" 0 of 30 issues"), "{err}");
        assert_eq!(request_lines(&log).len(), 102);

        // A list of exactly that length is complete.
        let (port, _log) = serve_list(10_000, |n| n == 9_999);
        let issues = gh(port).list_issues(&IssueFilter::new()).await.unwrap();
        assert_eq!(issues.len(), 1);
    }

    /// Before, only the first page was read (#1652).
    #[tokio::test]
    async fn get_comments_reads_each_page() {
        // A comment of an account that no longer exists has no user.
        let comment = json!({
            "id": 5,
            "user": null,
            "body": null,
            "created_at": "2024-02-01T00:00:00Z"
        });
        let page = |count: usize| json!(vec![comment.clone(); count]).to_string();

        let (port, log) = serve_pages(vec![page(100), page(3)]);
        let comments = gh(port).get_comments("1").await.unwrap();
        assert_eq!(comments.len(), 103);
        assert_eq!(
            (comments[0].author.as_str(), comments[0].body.as_str()),
            ("", "")
        );
        assert_eq!(
            request_lines(&log),
            [
                "GET /repos/o/r/issues/1/comments?per_page=100&page=1 HTTP/1.1",
                "GET /repos/o/r/issues/1/comments?per_page=100&page=2 HTTP/1.1",
            ]
        );

        let (port, log) = serve_pages(vec![page(100)]);
        let err = gh(port).get_comments("1").await.unwrap_err();
        assert_eq!(
            err.to_string(),
            AgentError::ApiError("the issue has more than 10000 comments".into()).to_string()
        );
        assert_eq!(request_lines(&log).len(), 100);
    }

    #[tokio::test]
    async fn list_issues_builds_query_from_every_filter() {
        let (port, log) = serve(vec![(
            "GET /repos/o/r/issues",
            200,
            json!([issue_json(2, "closed")]).to_string(),
        )]);
        let filter = IssueFilter::new()
            .with_state(IssueState::Closed)
            .with_labels(vec!["a".to_string(), "b".to_string()])
            .with_assignee("zed")
            .with_limit(500);

        let issues = gh(port).list_issues(&filter).await.unwrap();

        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].id, "2");
        assert_eq!(issues[0].title, "T");
        assert_eq!(issues[0].state, IssueState::Closed);
        assert_eq!(issues[0].labels, vec!["l1", "l2"]);
        assert_eq!(issues[0].url, "http://127.0.0.1/o/r/issues/2");

        let lines = request_lines(&log);
        let first = &lines[0];
        assert!(
            first.contains("?state=closed&labels=a,b&assignee=zed&per_page=100"),
            "{first}"
        );
    }

    #[tokio::test]
    async fn list_issues_encodes_labels_and_assignee() {
        let (port, log) = serve(vec![("GET /repos/o/r/issues", 200, "[]".to_string())]);
        let filter = IssueFilter::new()
            .with_labels(vec!["a&b".to_string(), "c d".to_string()])
            .with_assignee("x&per_page=1#");

        gh(port).list_issues(&filter).await.unwrap();

        let first = request_lines(&log).remove(0);
        let want = "?labels=a%26b,c%20d&assignee=x%26per_page%3D1%23 ";
        assert!(first.contains(want), "{first}");
    }

    #[tokio::test]
    async fn list_issues_state_all_and_no_params() {
        let (port, log) = serve(vec![("GET /repos/o/r/issues", 200, "[]".to_string())]);
        let client = gh(port);

        let closed = client
            .list_issues(
                &IssueFilter::new()
                    .with_state(IssueState::Closed)
                    .with_limit(5),
            )
            .await
            .unwrap();
        let none = client.list_issues(&IssueFilter::new()).await.unwrap();
        let open = client
            .list_issues(&IssueFilter::new().with_state(IssueState::Open))
            .await
            .unwrap();
        assert!(closed.is_empty());
        assert!(none.is_empty());
        assert!(open.is_empty());

        let lines = request_lines(&log);
        let first = &lines[0];
        assert!(first.contains("?state=closed&per_page=5"), "{first}");
        assert_eq!(lines[1], "GET /repos/o/r/issues HTTP/1.1");
        assert!(lines[2].contains("?state=open"), "{}", lines[2]);

        let (port, _log) = serve(vec![(
            "GET /repos/o/r/issues",
            200,
            json!([issue_json(3, "weird")]).to_string(),
        )]);
        let weird = gh(port).list_issues(&IssueFilter::new()).await.unwrap();
        assert_eq!(weird[0].state, IssueState::Open);
    }

    #[tokio::test]
    async fn list_issues_error() {
        let (port, _log) = serve(vec![("GET /repos/o/r/issues", 500, "x".to_string())]);

        let result = gh(port).list_issues(&IssueFilter::new()).await;
        assert!(
            matches!(&result, Err(AgentError::ApiError(m)) if m == "GitHub API error 500: x"),
            "unexpected result: {result:?}"
        );
    }

    // Tools

    #[tokio::test]
    async fn name_and_into_tools_metadata() {
        assert_eq!(gh(1).name(), "github");

        let tools = Box::new(gh(1)).into_tools();
        let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
        assert_eq!(names, vec!["github_get_issue", "github_list_issues"]);
        assert_eq!(
            tools[0].description(),
            "Get details of a GitHub issue including comments."
        );
        assert_eq!(
            tools[1].description(),
            "List GitHub issues with optional filters."
        );
        assert!(tools.iter().all(|t| t.is_idempotent()));

        let get: Vec<(String, bool, String)> = tools[0]
            .parameters()
            .into_iter()
            .map(|p| (p.name, p.required, p.parameter_type))
            .collect();
        assert_eq!(
            get,
            vec![("issue_number".to_string(), true, "string".to_string())]
        );

        let list: Vec<(String, bool, String)> = tools[1]
            .parameters()
            .into_iter()
            .map(|p| (p.name, p.required, p.parameter_type))
            .collect();
        assert_eq!(
            list,
            vec![
                ("state".to_string(), false, "string".to_string()),
                ("labels".to_string(), false, "string".to_string()),
                ("assignee".to_string(), false, "string".to_string()),
                ("limit".to_string(), false, "integer".to_string()),
            ]
        );
    }

    #[tokio::test]
    async fn tool_get_issue_executes() {
        let (port, _log) = serve(vec![
            (
                "GET /repos/o/r/issues/1",
                200,
                issue_json(1, "open").to_string(),
            ),
            ("GET /repos/o/r/issues/1/comments", 200, "[]".to_string()),
        ]);
        let tools = Box::new(gh(port)).into_tools();

        let value = tools[0]
            .execute(json!({"issue_number": "1"}))
            .await
            .unwrap();
        assert_eq!(value["id"], "1");
        assert_eq!(value["title"], "T");

        assert!(tools[0].execute(json!({})).await.is_err());
    }

    #[tokio::test]
    async fn tool_list_issues_maps_arguments() {
        let (port, log) = serve(vec![(
            "GET /repos/o/r/issues",
            200,
            json!([issue_json(2, "closed")]).to_string(),
        )]);
        let tools = Box::new(gh(port)).into_tools();
        let list = &tools[1];

        let value = list
            .execute(json!({"state": "closed", "labels": "a, b", "assignee": "zed", "limit": 7}))
            .await
            .unwrap();
        assert_eq!(value["count"], 1);
        assert_eq!(value["issues"][0]["id"], "2");

        list.execute(json!({"state": "all"})).await.unwrap();
        list.execute(json!({"state": "open"})).await.unwrap();
        list.execute(json!({})).await.unwrap();

        let lines = request_lines(&log);
        let first = &lines[0];
        assert!(
            first.contains("?state=closed&labels=a,b&assignee=zed&per_page=7"),
            "{first}"
        );
        assert!(lines[1].contains("?state=all"), "{}", lines[1]);
        assert!(lines[2].contains("?state=open"), "{}", lines[2]);
        assert_eq!(lines[3], "GET /repos/o/r/issues HTTP/1.1");
    }

    /// Before, an empty text was sent as one label with no name.
    #[tokio::test]
    async fn tool_list_issues_leaves_out_empty_labels() {
        let (port, log) = serve(vec![("GET /repos/o/r/issues", 200, "[]".to_string())]);
        let tools = Box::new(gh(port)).into_tools();
        for labels in ["", " , ", "a,,b,"] {
            tools[1].execute(json!({ "labels": labels })).await.unwrap();
        }
        let want = ["", "", "?labels=a,b"].map(|q| format!("GET /repos/o/r/issues{q} HTTP/1.1"));
        assert_eq!(request_lines(&log), want);
    }

    #[tokio::test]
    async fn list_issues_skips_pull_requests() {
        let mut pr = issue_json(2, "open");
        pr["pull_request"] = json!({});
        let (port, _log) = serve(vec![(
            "GET /repos/o/r/issues",
            200,
            json!([issue_json(1, "open"), pr]).to_string(),
        )]);
        let issues = gh(port).list_issues(&IssueFilter::new()).await.unwrap();
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].id, "1");
    }

    #[tokio::test]
    async fn get_issue_rejects_pull_request() {
        let mut pr = issue_json(2, "open");
        pr["pull_request"] = json!({});
        let (port, _log) = serve(vec![
            ("GET /repos/o/r/issues/2", 200, pr.to_string()),
            ("GET /repos/o/r/issues/2/comments", 200, "[]".to_string()),
        ]);
        let err = gh(port).get_issue("2").await.unwrap_err();
        assert!(matches!(err, AgentError::InvalidArguments(_)), "{err:?}");
    }

    #[tokio::test]
    async fn list_issues_with_query_is_not_supported() {
        let (port, log) = serve(vec![]);
        let err = gh(port)
            .list_issues(&IssueFilter::new().with_query("crash"))
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::NotSupported(_)), "{err:?}");
        assert!(request_lines(&log).is_empty());
    }

    #[tokio::test]
    async fn list_issues_state_without_a_query_value_is_not_supported() {
        let (port, log) = serve(vec![]);
        for state in [
            IssueState::InProgress,
            IssueState::Resolved,
            IssueState::Wontfix,
        ] {
            let err = gh(port)
                .list_issues(&IssueFilter::new().with_state(state))
                .await
                .unwrap_err();
            assert!(matches!(err, AgentError::NotSupported(_)), "{err:?}");
        }
        assert!(request_lines(&log).is_empty());
    }

    #[tokio::test]
    async fn tool_list_issues_rejects_unknown_state() {
        let (port, _log) = serve(vec![]);
        let tools = Box::new(gh(port)).into_tools();
        let err = tools[1]
            .execute(json!({"state": "bogus"}))
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::InvalidArguments(_)), "{err:?}");
    }

    /// Parsed JSON body of logged request `i`.
    fn body_of(log: &Log, i: usize) -> serde_json::Value {
        let raw = log.lock().unwrap()[i].clone();
        let (_, body) = raw.split_once("\r\n\r\n").expect("request has a body");
        serde_json::from_str(body).expect("body is JSON")
    }

    /// Routes for the six requests of `create_commit` with one file.
    fn commit_routes() -> Vec<(&'static str, u16, String)> {
        vec![
            (
                "GET /repos/o/r/git/ref/heads/feat",
                200,
                json!({"object": {"sha": "p1"}}).to_string(),
            ),
            (
                "GET /repos/o/r/git/commits/p1",
                200,
                json!({"tree": {"sha": "t0"}}).to_string(),
            ),
            (
                "POST /repos/o/r/git/blobs",
                201,
                json!({"sha": "b1"}).to_string(),
            ),
            (
                "POST /repos/o/r/git/trees",
                201,
                json!({"sha": "t1"}).to_string(),
            ),
            (
                "POST /repos/o/r/git/commits",
                201,
                json!({"sha": "c9", "html_url": "http://127.0.0.1/c9"}).to_string(),
            ),
            (
                "PATCH /repos/o/r/git/refs/heads/feat",
                200,
                "{}".to_string(),
            ),
        ]
    }

    /// `commit_routes` without the route `key`.
    fn commit_routes_without(key: &str) -> Vec<(&'static str, u16, String)> {
        commit_routes()
            .into_iter()
            .filter(|(k, _, _)| *k != key)
            .collect()
    }

    /// `commit_routes` with the route `key` answering `status` and `body`.
    fn commit_routes_with(key: &str, status: u16, body: &str) -> Vec<(&'static str, u16, String)> {
        commit_routes()
            .into_iter()
            .map(|(k, s, b)| {
                if k == key {
                    (k, status, body.to_string())
                } else {
                    (k, s, b)
                }
            })
            .collect()
    }

    fn one_file() -> Vec<CommitFile> {
        vec![CommitFile {
            path: "a.txt".into(),
            content: "x".into(),
        }]
    }

    /// The error that `create_commit` returns for these routes.
    async fn commit_error(routes: Vec<(&'static str, u16, String)>) -> AgentError {
        let (port, _log) = serve(routes);
        gh(port)
            .create_commit("feat", "msg", &one_file())
            .await
            .expect_err("expected an error")
    }

    #[tokio::test]
    async fn post_comment_returns_id_and_url() {
        let (port, log) = serve(vec![(
            "POST /repos/o/r/issues/3/comments",
            201,
            r#"{"id":77,"html_url":"http://127.0.0.1/c/77"}"#.to_string(),
        )]);

        let posted = gh(port).post_comment("3", "hello").await.unwrap();

        assert_eq!(posted.id, "77");
        assert_eq!(posted.url, "http://127.0.0.1/c/77");
        assert_eq!(body_of(&log, 0), json!({"body": "hello"}));
        let raw = log.lock().unwrap()[0].to_ascii_lowercase();
        assert!(raw.contains("authorization: bearer tok"), "request: {raw}");
    }

    #[tokio::test]
    async fn post_comment_error_and_bad_json() {
        let (port, _log) = serve(vec![(
            "POST /repos/o/r/issues/3/comments",
            422,
            "bad".to_string(),
        )]);
        let result = gh(port).post_comment("3", "x").await;
        assert!(
            matches!(&result, Err(AgentError::ApiError(m)) if m == "GitHub API error 422: bad"),
            "unexpected result: {result:?}"
        );

        let (port, _log) = serve(vec![(
            "POST /repos/o/r/issues/3/comments",
            201,
            "[]".to_string(),
        )]);
        let result = gh(port).post_comment("3", "x").await;
        assert!(
            matches!(&result, Err(AgentError::ApiError(m)) if m.starts_with("Failed to parse GitHub response:")),
            "unexpected result: {result:?}"
        );

        let result = gh(1).post_comment("3", "x").await;
        assert!(
            matches!(&result, Err(AgentError::HttpError(m)) if m.starts_with("GitHub API request failed:")),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn create_branch_resolves_branch_name() {
        let (port, log) = serve(vec![
            (
                "GET /repos/o/r/git/ref/heads/main",
                200,
                json!({"object": {"sha": "abc"}}).to_string(),
            ),
            ("POST /repos/o/r/git/refs", 201, "{}".to_string()),
        ]);

        let created = gh(port).create_branch("feat", "main").await.unwrap();

        assert_eq!(created.name, "feat");
        assert_eq!(created.sha, "abc");
        assert_eq!(
            body_of(&log, 1),
            json!({"ref": "refs/heads/feat", "sha": "abc"})
        );
        assert_eq!(log.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn create_branch_sha_ref_skips_lookup() {
        let sha = "a".repeat(40);
        let (port, log) = serve(vec![("POST /repos/o/r/git/refs", 201, "{}".to_string())]);

        let created = gh(port).create_branch("feat", &sha).await.unwrap();

        assert_eq!(created.sha, sha);
        assert_eq!(
            request_lines(&log),
            vec!["POST /repos/o/r/git/refs HTTP/1.1".to_string()]
        );
    }

    #[tokio::test]
    async fn create_branch_non_hex_ref_does_lookup() {
        let name = "g".repeat(40);
        let (port, log) = serve(vec![]);

        let result = gh(port).create_branch("feat", &name).await;
        assert!(
            matches!(&result, Err(AgentError::ApiError(m)) if m.starts_with("GitHub API error 404:")),
            "unexpected result: {result:?}"
        );
        assert_eq!(
            request_lines(&log),
            vec![format!("GET /repos/o/r/git/ref/heads/{name} HTTP/1.1")]
        );
    }

    #[tokio::test]
    async fn create_commit_runs_all_six_steps() {
        let (port, log) = serve(commit_routes());

        let created = gh(port)
            .create_commit("feat", "msg", &one_file())
            .await
            .unwrap();

        assert_eq!(created.sha, "c9");
        assert_eq!(created.url, "http://127.0.0.1/c9");
        assert_eq!(
            request_lines(&log),
            vec![
                "GET /repos/o/r/git/ref/heads/feat HTTP/1.1",
                "GET /repos/o/r/git/commits/p1 HTTP/1.1",
                "POST /repos/o/r/git/blobs HTTP/1.1",
                "POST /repos/o/r/git/trees HTTP/1.1",
                "POST /repos/o/r/git/commits HTTP/1.1",
                "PATCH /repos/o/r/git/refs/heads/feat HTTP/1.1",
            ]
        );
        assert_eq!(
            body_of(&log, 2),
            json!({"content": "x", "encoding": "utf-8"})
        );
        assert_eq!(
            body_of(&log, 3),
            json!({
                "base_tree": "t0",
                "tree": [{"path": "a.txt", "mode": "100644", "type": "blob", "sha": "b1"}]
            })
        );
        assert_eq!(
            body_of(&log, 4),
            json!({"message": "msg", "tree": "t1", "parents": ["p1"]})
        );
        assert_eq!(body_of(&log, 5), json!({"sha": "c9"}));
    }

    #[tokio::test]
    async fn create_commit_no_html_url_defaults_empty() {
        let mut routes = commit_routes();
        routes[4].2 = json!({"sha": "c9"}).to_string();
        let (port, log) = serve(routes);

        let created = gh(port).create_commit("feat", "msg", &[]).await.unwrap();

        assert_eq!(created.sha, "c9");
        assert_eq!(created.url, "");
        assert_eq!(log.lock().unwrap().len(), 5);
        // With no files there is no blob request: the tree request is index 2.
        assert_eq!(body_of(&log, 2), json!({"base_tree": "t0", "tree": []}));
    }

    #[tokio::test]
    async fn create_commit_ref_update_connection_error() {
        let result = commit_error(commit_routes_with(
            "PATCH /repos/o/r/git/refs/heads/feat",
            0,
            "",
        ))
        .await;
        assert!(
            matches!(&result, AgentError::HttpError(m) if m.starts_with("GitHub API request failed:")),
            "unexpected result: {result:?}"
        );
    }

    /// The test server reads a request that arrives in parts, and it stops
    /// at the end of the input when the request is not complete.
    #[test]
    fn serve_reads_a_partial_request_to_the_end() {
        let (port, log) = serve(vec![]);
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.write_all(b"GET /partial HTTP/1.1\r\n").unwrap();
        stream.flush().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        stream.write_all(b"Content-Length: 10\r\n\r\nabc").unwrap();
        stream.shutdown(std::net::Shutdown::Write).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 404 X\r\n"), "{reply}");
        assert_eq!(request_lines(&log), ["GET /partial HTTP/1.1"]);
    }

    #[tokio::test]
    async fn create_commit_step_errors() {
        let result = commit_error(commit_routes_without("GET /repos/o/r/git/ref/heads/feat")).await;
        assert!(
            matches!(&result, AgentError::ApiError(m) if m.starts_with("GitHub API error 404:")),
            "unexpected result: {result:?}"
        );
        let result = commit_error(commit_routes_without("GET /repos/o/r/git/commits/p1")).await;
        assert!(
            matches!(&result, AgentError::ApiError(m) if m.starts_with("GitHub API error 404:")),
            "unexpected result: {result:?}"
        );
        let result =
            commit_error(commit_routes_with("POST /repos/o/r/git/blobs", 500, "blob")).await;
        assert!(
            matches!(&result, AgentError::ApiError(m) if m == "GitHub API error 500: blob"),
            "unexpected result: {result:?}"
        );
        let result = commit_error(commit_routes_without("POST /repos/o/r/git/trees")).await;
        assert!(
            matches!(&result, AgentError::ApiError(m) if m.starts_with("GitHub API error 404:")),
            "unexpected result: {result:?}"
        );
        let result = commit_error(commit_routes_without("POST /repos/o/r/git/commits")).await;
        assert!(
            matches!(&result, AgentError::ApiError(m) if m.starts_with("GitHub API error 404:")),
            "unexpected result: {result:?}"
        );
        let result = commit_error(commit_routes_with(
            "PATCH /repos/o/r/git/refs/heads/feat",
            500,
            "p",
        ))
        .await;
        assert!(
            matches!(&result, AgentError::ApiError(m) if m == "GitHub API error 500: p"),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn patch_bad_json() {
        // `patch` parses into a JSON value, so only text that is not JSON fails.
        let routes = commit_routes_with("PATCH /repos/o/r/git/refs/heads/feat", 200, "not json");
        let result = commit_error(routes).await;
        assert!(
            matches!(&result, AgentError::ApiError(m) if m.starts_with("Failed to parse GitHub response:")),
            "unexpected result: {result:?}"
        );
    }

    #[tokio::test]
    async fn create_pull_request_returns_ids() {
        let (port, log) = serve(vec![(
            "POST /repos/o/r/pulls",
            201,
            r#"{"id":5,"number":12,"html_url":"http://127.0.0.1/pr/12"}"#.to_string(),
        )]);
        let params = PullRequestParams {
            title: "T".into(),
            body: "B".into(),
            head: "feat".into(),
            base: "main".into(),
        };

        let pr = gh(port).create_pull_request(&params).await.unwrap();

        assert_eq!(pr.id, "5");
        assert_eq!(pr.number, 12);
        assert_eq!(pr.url, "http://127.0.0.1/pr/12");
        assert_eq!(
            body_of(&log, 0),
            json!({"title": "T", "body": "B", "head": "feat", "base": "main"})
        );

        let (port, _log) = serve(vec![("POST /repos/o/r/pulls", 422, "nope".to_string())]);
        let result = gh(port).create_pull_request(&params).await;
        assert!(
            matches!(&result, Err(AgentError::ApiError(m)) if m == "GitHub API error 422: nope"),
            "unexpected result: {result:?}"
        );
    }
}
