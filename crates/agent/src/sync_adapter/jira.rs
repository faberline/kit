//! Jira sync adapter — syncs IssueProtocol to and from Jira Cloud (REST API v3).
//!
//! Supported: push_issue, pull_issue.
//! Not supported: push_spec, push_change, pull_code_index.

use super::{SyncAdapter, SyncResult};
use crate::error::{AgentError, AgentResult};
use crate::integrations::JiraIntegration;
use crate::protocols::{
    ChangeProtocol, CodeIndexProtocol, IssuePriority, IssueProtocol, IssueStatus, SpecProtocol,
};
use crate::url_path;
use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use kit_http::client::{HttpClient, HttpMethod, RequestBuilder};
use serde::Deserialize;

/// Jira sync adapter.
///
/// Supports: Issue (push + pull) only.
/// Other operations return `NotSupported`.
///
/// Auth is HTTP Basic (`email:api_token`) injected at construction time.
pub struct JiraSyncAdapter {
    client: HttpClient,
    base_url: String,
    auth_header: String,
    project_key: String,
    issue_type: String,
}

impl JiraSyncAdapter {
    /// Create a new Jira sync adapter.
    ///
    /// # Arguments
    /// * `base_url` — Jira Cloud base URL (e.g. `"https://org.atlassian.net"`)
    /// * `email` — Jira account email
    /// * `api_token` — Jira API token
    /// * `project_key` — Target project key (e.g. `"PROJ"`)
    /// * `issue_type` — Default issue type name (e.g. `"Story"`)
    ///
    /// # Errors
    /// Returns [`AgentError::ConfigError`] when `base_url` is not a valid URL,
    /// or when it is not `https` and its host is not `localhost`,
    /// `127.0.0.1` or `::1`. Returns an error too when the HTTP client cannot
    /// be built.
    pub fn new(
        base_url: impl Into<String>,
        email: impl AsRef<str>,
        api_token: impl AsRef<str>,
        project_key: impl Into<String>,
        issue_type: impl Into<String>,
    ) -> AgentResult<Self> {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let client = crate::llm::base_url::token_client(Some(&base_url))?;

        let credentials = format!("{}:{}", email.as_ref(), api_token.as_ref());
        let auth_header = format!("Basic {}", BASE64.encode(credentials));

        Ok(Self {
            client,
            base_url,
            auth_header,
            project_key: project_key.into(),
            issue_type: issue_type.into(),
        })
    }

    fn api_url(&self, path: &str) -> String {
        format!("{}/rest/api/3/{}", self.base_url, path)
    }

    async fn get<T: for<'de> Deserialize<'de>>(&self, url: &str) -> AgentResult<T> {
        let req = RequestBuilder::new(HttpMethod::Get, url)
            .header("Authorization", &self.auth_header)
            .header("Accept", "application/json");

        let resp = self
            .client
            .execute_builder(req)
            .await
            .map_err(|e| AgentError::HttpError(e.to_string()))?;

        if !resp.is_success() {
            let body = String::from_utf8_lossy(&resp.body);
            return Err(AgentError::ApiError(format!(
                "Jira {} {}: {}",
                resp.status_code, url, body
            )));
        }

        resp.json_as()
            .map_err(|e| AgentError::ApiError(format!("Jira parse error: {}", e)))
    }

    async fn post<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: serde_json::Value,
    ) -> AgentResult<T> {
        let req = RequestBuilder::new(HttpMethod::Post, url)
            .header("Authorization", &self.auth_header)
            .json_value(body);

        let resp = self
            .client
            .execute_builder(req)
            .await
            .map_err(|e| AgentError::HttpError(e.to_string()))?;

        if !resp.is_success() {
            let body_text = String::from_utf8_lossy(&resp.body);
            return Err(AgentError::ApiError(format!(
                "Jira {} {}: {}",
                resp.status_code, url, body_text
            )));
        }

        resp.json_as()
            .map_err(|e| AgentError::ApiError(format!("Jira parse error: {}", e)))
    }
}

#[async_trait]
impl SyncAdapter for JiraSyncAdapter {
    async fn push_issue(&self, issue: &IssueProtocol) -> AgentResult<SyncResult> {
        let url = self.api_url("issue");
        let mut fields = serde_json::json!({
            "project": { "key": self.project_key },
            "summary": issue.title,
            "issuetype": { "name": self.issue_type }
        });
        // Jira refuses a text node with no text, and a project can have no
        // label field, so an empty value is not sent (#1659).
        let description = issue.body_text();
        if !description.trim().is_empty() {
            fields["description"] = JiraIntegration::markdown_to_adf(&description);
        }
        if !issue.labels.is_empty() {
            // Jira refuses the whole issue when a label has a space (#1663).
            let words = |l: &String| l.split_whitespace().collect::<Vec<_>>().join("_");
            let labels: Vec<String> = issue.labels.iter().map(words).collect();
            fields["labels"] = serde_json::json!(labels);
        }
        let body = serde_json::json!({ "fields": fields });

        let created: JiraCreateResponse = self.post(&url, body).await?;
        let issue_url = format!("{}/browse/{}", self.base_url, created.key);

        Ok(SyncResult::created(created.key, issue_url))
    }

    async fn pull_issue(&self, external_id: &str) -> AgentResult<IssueProtocol> {
        let url = self.api_url(&format!("issue/{}", url_path::jira_issue(external_id)?));
        let jira: JiraIssue = self.get(&url).await?;

        let description = jira
            .fields
            .description
            .as_ref()
            .map(JiraIntegration::extract_text_from_adf)
            .unwrap_or_default();

        // The name is in the language of the account, and a project can have its
        // own names. The key of the category is always the same (#1659).
        let status = &jira.fields.status;
        let key = status.category.as_ref().and_then(|c| c.key.as_deref());
        let status = match key.unwrap_or(&status.name) {
            "done" | "Done" | "Closed" | "Resolved" => IssueStatus::Resolved,
            "indeterminate" | "In Progress" => IssueStatus::InProgress,
            _ => IssueStatus::Open,
        };

        Ok(IssueProtocol {
            id: jira.key,
            title: jira.fields.summary,
            description,
            status,
            priority: IssuePriority::default(),
            labels: jira.fields.labels.unwrap_or_default(),
            acceptance_criteria: Vec::new(),
        })
    }

    async fn push_spec(&self, _spec: &SpecProtocol) -> AgentResult<SyncResult> {
        Err(AgentError::NotSupported(
            "JiraSyncAdapter does not support spec sync; use ConfluenceSyncAdapter".into(),
        ))
    }

    async fn push_change(&self, _change: &ChangeProtocol) -> AgentResult<SyncResult> {
        Err(AgentError::NotSupported(
            "JiraSyncAdapter does not support change sync".into(),
        ))
    }

    async fn pull_code_index(&self, _path: &str) -> AgentResult<CodeIndexProtocol> {
        Err(AgentError::NotSupported(
            "JiraSyncAdapter does not support code index pull".into(),
        ))
    }
}

// --- Jira API response types ---

#[derive(Debug, Deserialize)]
struct JiraCreateResponse {
    key: String,
}

#[derive(Debug, Deserialize)]
struct JiraIssue {
    key: String,
    fields: JiraIssueFields,
}

#[derive(Debug, Deserialize)]
struct JiraIssueFields {
    summary: String,
    description: Option<serde_json::Value>,
    status: JiraStatus,
    labels: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct JiraStatus {
    name: String,
    #[serde(rename = "statusCategory")]
    category: Option<JiraStatusCategory>,
}

#[derive(Debug, Deserialize)]
struct JiraStatusCategory {
    key: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_adapter() -> JiraSyncAdapter {
        JiraSyncAdapter::new(
            "https://org.atlassian.net",
            "user@example.com",
            "api-token",
            "PROJ",
            "Story",
        )
        .unwrap()
    }

    #[test]
    fn test_jira_sync_adapter_new() {
        let adapter = JiraSyncAdapter::new(
            "https://org.atlassian.net",
            "user@example.com",
            "api-token",
            "PROJ",
            "Story",
        );
        assert!(adapter.is_ok());
    }

    /// The constructor returns an error, not a panic, for a remote http base URL.
    #[test]
    fn jira_new_refuses_plain_http_to_a_remote_host() {
        let result = JiraSyncAdapter::new("http://jira.example.com", "u", "t", "P", "Story");
        assert!(matches!(result, Err(AgentError::ConfigError(_))));
    }

    #[test]
    fn test_jira_api_url() {
        let adapter = make_adapter();
        let url = adapter.api_url("issue");
        assert_eq!(url, "https://org.atlassian.net/rest/api/3/issue");
    }

    #[tokio::test]
    async fn test_push_spec_returns_not_supported() {
        let spec = SpecProtocol::new("spec-1", "docs/foo.md", "# Spec");
        let result = make_adapter().push_spec(&spec).await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }

    #[tokio::test]
    async fn test_push_change_returns_not_supported() {
        let change = ChangeProtocol::new("my-change", "proj", vec![]);
        let result = make_adapter().push_change(&change).await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }

    #[tokio::test]
    async fn test_pull_code_index_returns_not_supported() {
        let result = make_adapter().pull_code_index("src/lib.rs").await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }
}
