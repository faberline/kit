//! GitHub sync adapter — syncs IssueProtocol, ChangeProtocol, and CodeIndexProtocol
//! to and from GitHub via its REST API v3.
//!
//! Supported: push_issue, pull_issue, push_change (PR), pull_code_index.
//! Not supported: push_spec — use [`GDocsSyncAdapter`] instead.

use super::{SyncAdapter, SyncResult};
use crate::error::{AgentError, AgentResult};
use crate::protocols::{
    ChangeProtocol, CodeIndexProtocol, IssuePriority, IssueProtocol, IssueStatus, SpecProtocol,
};
use crate::url_path;
use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use kit_http::client::{HttpClient, HttpMethod, RequestBuilder};
use serde::Deserialize;

const USER_AGENT: &str = "kit-agent";

/// GitHub sync adapter.
///
/// Supports: Issue (push + pull), Change via PR (push), Code index (pull).
/// `push_spec` returns `NotSupported` — use `GDocsSyncAdapter` instead.
///
/// Auth credentials are injected at construction time via a GitHub personal
/// access token.
pub struct GitHubSyncAdapter {
    client: HttpClient,
    token: String,
    owner: String,
    repo: String,
    api_base: String,
}

impl GitHubSyncAdapter {
    /// Create a new GitHub sync adapter.
    ///
    /// # Arguments
    /// * `token` — GitHub personal access token
    /// * `owner` — Repository owner (user or organisation)
    /// * `repo` — Repository name
    ///
    /// # Errors
    /// Returns an error when the HTTP client cannot be built.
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

    /// Point the adapter at another API host (for example a local test server).
    /// A trailing `/` is removed; the default is `https://api.github.com`.
    ///
    /// # Errors
    /// Returns [`AgentError::ConfigError`] when `api_base` is not a valid URL,
    /// or when it is not `https` and its host is not `localhost`, `127.0.0.1`
    /// or `::1`. The token must not travel over plain http to a remote host.
    pub fn with_api_base(mut self, api_base: impl Into<String>) -> AgentResult<Self> {
        let api_base = api_base.into();
        crate::llm::base_url::check_base_url(&api_base)?;
        self.api_base = api_base.trim_end_matches('/').to_string();
        Ok(self)
    }

    fn api_url(&self, path: &str) -> String {
        format!(
            "{}/repos/{}/{}/{}",
            self.api_base, self.owner, self.repo, path
        )
    }

    async fn get<T: for<'de> Deserialize<'de>>(&self, url: &str) -> AgentResult<T> {
        let req = RequestBuilder::new(HttpMethod::Get, url)
            .header("Authorization", format!("Bearer {}", self.token))
            .header("Accept", "application/vnd.github.v3+json")
            .header("User-Agent", USER_AGENT);

        let resp = self
            .client
            .execute_builder(req)
            .await
            .map_err(|e| AgentError::HttpError(e.to_string()))?;

        if !resp.is_success() {
            let body = String::from_utf8_lossy(&resp.body);
            return Err(AgentError::ApiError(format!(
                "GitHub {} {}: {}",
                resp.status_code, url, body
            )));
        }

        resp.json_as()
            .map_err(|e| AgentError::ApiError(format!("GitHub parse error: {}", e)))
    }

    async fn post<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: serde_json::Value,
    ) -> AgentResult<T> {
        let req = RequestBuilder::new(HttpMethod::Post, url)
            .header("Authorization", format!("Bearer {}", self.token))
            .header("Accept", "application/vnd.github.v3+json")
            .header("User-Agent", USER_AGENT)
            .json_value(body);

        let resp = self
            .client
            .execute_builder(req)
            .await
            .map_err(|e| AgentError::HttpError(e.to_string()))?;

        if !resp.is_success() {
            let body_text = String::from_utf8_lossy(&resp.body);
            return Err(AgentError::ApiError(format!(
                "GitHub {} {}: {}",
                resp.status_code, url, body_text
            )));
        }

        resp.json_as()
            .map_err(|e| AgentError::ApiError(format!("GitHub parse error: {}", e)))
    }
}

#[async_trait]
impl SyncAdapter for GitHubSyncAdapter {
    async fn push_issue(&self, issue: &IssueProtocol) -> AgentResult<SyncResult> {
        let url = self.api_url("issues");
        let body = serde_json::json!({
            "title": issue.title,
            "body": issue.body_text(),
            "labels": issue.labels,
        });

        let created: GitHubIssueResponse = self.post(&url, body).await?;
        Ok(SyncResult::created(
            created.number.to_string(),
            created.html_url,
        ))
    }

    async fn pull_issue(&self, external_id: &str) -> AgentResult<IssueProtocol> {
        let url = self.api_url(&format!("issues/{}", url_path::issue_number(external_id)?));
        let gh: GitHubIssueResponse = self.get(&url).await?;
        if gh.pull_request.is_some() {
            return Err(AgentError::InvalidArguments(format!(
                "{} is a pull request, not an issue",
                gh.number
            )));
        }

        Ok(IssueProtocol {
            id: gh.number.to_string(),
            title: gh.title,
            description: gh.body.unwrap_or_default(),
            status: match gh.state.as_str() {
                "closed" => IssueStatus::Closed,
                _ => IssueStatus::Open,
            },
            priority: IssuePriority::default(),
            labels: gh.labels.into_iter().map(|l| l.name).collect(),
            acceptance_criteria: Vec::new(),
        })
    }

    async fn push_spec(&self, _spec: &SpecProtocol) -> AgentResult<SyncResult> {
        Err(AgentError::NotSupported(
            "GitHubSyncAdapter does not support spec sync; use GDocsSyncAdapter".into(),
        ))
    }

    async fn push_change(&self, change: &ChangeProtocol) -> AgentResult<SyncResult> {
        let branch = change.branch.as_deref().ok_or_else(|| {
            AgentError::InvalidArguments("ChangeProtocol.branch is required for push_change".into())
        })?;

        let url = self.api_url("pulls");
        let body = serde_json::json!({
            "title": format!("feat: {}", change.id),
            "head": branch,
            "base": "main",
            "body": format!(
                "Change: {}\nIssues: {}",
                change.id,
                change.issue_ids.join(", ")
            ),
        });

        let pr: GitHubPRResponse = self.post(&url, body).await?;
        Ok(SyncResult::created(pr.number.to_string(), pr.html_url))
    }

    async fn pull_code_index(&self, path: &str) -> AgentResult<CodeIndexProtocol> {
        let url = self.api_url(&format!("contents/{}", url_path::segments(path)?));

        let req = RequestBuilder::new(HttpMethod::Get, &url)
            .header("Authorization", format!("Bearer {}", self.token))
            .header("Accept", "application/vnd.github.v3+json")
            .header("User-Agent", USER_AGENT);

        let resp = self
            .client
            .execute_builder(req)
            .await
            .map_err(|e| AgentError::HttpError(e.to_string()))?;

        if !resp.is_success() {
            let body = String::from_utf8_lossy(&resp.body);
            return Err(AgentError::ApiError(format!(
                "GitHub contents {} {}: {}",
                resp.status_code, path, body
            )));
        }

        let file: GitHubContentsResponse = resp
            .json_as()
            .map_err(|e| AgentError::ApiError(format!("GitHub parse error: {}", e)))?;

        // GitHub sends no content for a file of more than 1 MB.
        if file.encoding == "none" {
            return Err(AgentError::ApiError(format!(
                "GitHub sends no content for {path}: the file is too large"
            )));
        }

        let content_bytes = BASE64
            .decode(file.content.replace('\n', ""))
            .map_err(|e| AgentError::ApiError(format!("Base64 decode error: {}", e)))?;
        let content = String::from_utf8(content_bytes)
            .map_err(|e| AgentError::ApiError(format!("UTF-8 decode error: {}", e)))?;

        // Try to deserialise as CodeIndexProtocol JSON; fall back to a minimal entry.
        if let Ok(index) = serde_json::from_str::<CodeIndexProtocol>(&content) {
            return Ok(index);
        }

        Ok(CodeIndexProtocol::new(path))
    }
}

// --- GitHub API response types ---

#[derive(Debug, Deserialize)]
struct GitHubLabel {
    name: String,
}

#[derive(Debug, Deserialize)]
struct GitHubIssueResponse {
    number: u64,
    title: String,
    body: Option<String>,
    state: String,
    html_url: String,
    labels: Vec<GitHubLabel>,
    #[serde(default)]
    pull_request: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct GitHubPRResponse {
    number: u64,
    html_url: String,
}

#[derive(Debug, Deserialize)]
struct GitHubContentsResponse {
    content: String,
    #[serde(default)]
    encoding: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_adapter_user_agent_is_kit_agent() {
        assert_eq!(USER_AGENT, "kit-agent");
    }

    #[test]
    fn test_github_sync_adapter_new() {
        let adapter = GitHubSyncAdapter::new("token", "owner", "repo");
        assert!(adapter.is_ok());
    }

    #[test]
    fn test_github_api_url() {
        let adapter = GitHubSyncAdapter::new("token", "myorg", "myrepo").unwrap();
        let url = adapter.api_url("issues");
        assert_eq!(url, "https://api.github.com/repos/myorg/myrepo/issues");
    }

    #[test]
    fn github_with_api_base_replaces_host_and_trims_slash() {
        let adapter = GitHubSyncAdapter::new("t", "o", "r")
            .unwrap()
            .with_api_base("http://127.0.0.1:9/")
            .unwrap();
        assert_eq!(
            adapter.api_url("issues"),
            "http://127.0.0.1:9/repos/o/r/issues"
        );
    }

    /// The token must not travel over plain http to a remote host.
    #[test]
    fn github_with_api_base_refuses_plain_http_to_a_remote_host() {
        let adapter = GitHubSyncAdapter::new("t", "o", "r").unwrap();
        let err = adapter
            .with_api_base("http://example.com")
            .err()
            .expect("a remote http base must fail");
        assert!(matches!(err, AgentError::ConfigError(_)), "{err:?}");

        let adapter = GitHubSyncAdapter::new("t", "o", "r").unwrap();
        assert!(adapter.with_api_base("https://ghe.example.com/api").is_ok());
    }

    #[tokio::test]
    async fn test_push_spec_returns_not_supported() {
        let adapter = GitHubSyncAdapter::new("token", "owner", "repo").unwrap();
        let spec = SpecProtocol::new("spec-1", "docs/foo.md", "# Spec");
        let result = adapter.push_spec(&spec).await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }

    #[tokio::test]
    async fn test_push_change_without_branch_returns_error() {
        let adapter = GitHubSyncAdapter::new("token", "owner", "repo").unwrap();
        let change = ChangeProtocol::new("my-change", "proj", vec!["1".into()]);
        let result = adapter.push_change(&change).await;
        assert!(matches!(result, Err(AgentError::InvalidArguments(_))));
    }
}
