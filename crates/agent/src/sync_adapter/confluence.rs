//! Confluence sync adapter — syncs SpecProtocol to Confluence Cloud (REST API v2).
//!
//! Supported: push_spec.
//! Not supported: push_issue, pull_issue, push_change, pull_code_index.

use super::{SyncAdapter, SyncResult};
use crate::error::{AgentError, AgentResult};
use crate::protocols::{ChangeProtocol, CodeIndexProtocol, IssueProtocol, SpecProtocol};
use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use kit_http::client::{HttpClient, HttpMethod, RequestBuilder};
use serde::Deserialize;

/// Confluence sync adapter.
///
/// Supports: Spec (push) only.
/// Other operations return `NotSupported`.
///
/// Auth is HTTP Basic (`email:api_token`) injected at construction time.
pub struct ConfluenceSyncAdapter {
    client: HttpClient,
    base_url: String,
    auth_header: String,
    space_key: String,
}

impl ConfluenceSyncAdapter {
    /// Create a new Confluence sync adapter.
    ///
    /// # Arguments
    /// * `base_url` — Confluence base URL (e.g. `"https://org.atlassian.net/wiki"`)
    /// * `email` — Atlassian account email
    /// * `api_token` — Atlassian API token
    /// * `space_key` — Target Confluence space key (e.g. `"ENG"`)
    pub fn new(
        base_url: impl Into<String>,
        email: impl AsRef<str>,
        api_token: impl AsRef<str>,
        space_key: impl Into<String>,
    ) -> AgentResult<Self> {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let client = crate::llm::base_url::token_client(Some(&base_url))?;

        let credentials = format!("{}:{}", email.as_ref(), api_token.as_ref());
        let auth_header = format!("Basic {}", BASE64.encode(credentials));

        Ok(Self {
            client,
            base_url,
            auth_header,
            space_key: space_key.into(),
        })
    }

    fn api_url(&self, path: &str) -> String {
        format!("{}/api/v2/{}", self.base_url, path)
    }

    async fn send<T: for<'de> Deserialize<'de>>(
        &self,
        req: RequestBuilder,
        url: &str,
    ) -> AgentResult<T> {
        let resp = self
            .client
            .execute_builder(req.header("Authorization", &self.auth_header))
            .await
            .map_err(|e| AgentError::HttpError(e.to_string()))?;

        if !resp.is_success() {
            let body_text = String::from_utf8_lossy(&resp.body);
            return Err(AgentError::ApiError(format!(
                "Confluence {} {}: {}",
                resp.status_code, url, body_text
            )));
        }

        resp.json_as()
            .map_err(|e| AgentError::ApiError(format!("Confluence parse error: {}", e)))
    }

    /// The ID of the space: a page takes the ID, not the key.
    async fn space_id(&self) -> AgentResult<String> {
        let key = urlencoding::encode(&self.space_key);
        let url = self.api_url(&format!("spaces?keys={key}"));
        let spaces: ConfluenceSpaces = self
            .send(RequestBuilder::new(HttpMethod::Get, &url), &url)
            .await?;
        let first = spaces.results.into_iter().next();
        first.map(|space| space.id).ok_or_else(|| {
            AgentError::ApiError(format!("Confluence has no space {:?}", self.space_key))
        })
    }
}

#[async_trait]
impl SyncAdapter for ConfluenceSyncAdapter {
    async fn push_issue(&self, _issue: &IssueProtocol) -> AgentResult<SyncResult> {
        Err(AgentError::NotSupported(
            "ConfluenceSyncAdapter does not support issue sync; use JiraSyncAdapter".into(),
        ))
    }

    async fn pull_issue(&self, _external_id: &str) -> AgentResult<IssueProtocol> {
        Err(AgentError::NotSupported(
            "ConfluenceSyncAdapter does not support issue pull".into(),
        ))
    }

    async fn push_spec(&self, spec: &SpecProtocol) -> AgentResult<SyncResult> {
        let title = spec
            .id
            .split('/')
            .next_back()
            .unwrap_or(&spec.id)
            .replace(['-', '_'], " ");
        if title.trim().is_empty() {
            return Err(AgentError::InvalidArguments(format!(
                "the spec id {:?} gives no page title",
                spec.id
            )));
        }

        // Each line is a paragraph: the storage format joins the lines of one.
        let paragraphs: String = spec
            .content
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                // The storage format is XML, which has no other control character than the tab.
                let line = line.replace(|c: char| c.is_ascii_control() && c != '\t', "");
                format!("<p>{}</p>", html_escape::encode_text(&line))
            })
            .collect();
        let body = serde_json::json!({
            "spaceId": self.space_id().await?,
            "status": "current",
            "title": title,
            "body": { "representation": "storage", "value": paragraphs }
        });

        let url = self.api_url("pages");
        let req = RequestBuilder::new(HttpMethod::Post, &url).json_value(body);
        let created: ConfluencePageResponse = self.send(req, &url).await?;
        let page_url = match (created.links.base, created.links.webui) {
            (Some(base), Some(page)) => base + &page,
            _ => format!(
                "{}/pages/viewpage.action?pageId={}",
                self.base_url, created.id
            ),
        };

        Ok(SyncResult::created(created.id, page_url))
    }

    async fn push_change(&self, _change: &ChangeProtocol) -> AgentResult<SyncResult> {
        Err(AgentError::NotSupported(
            "ConfluenceSyncAdapter does not support change sync".into(),
        ))
    }

    async fn pull_code_index(&self, _path: &str) -> AgentResult<CodeIndexProtocol> {
        Err(AgentError::NotSupported(
            "ConfluenceSyncAdapter does not support code index pull".into(),
        ))
    }
}

// --- Confluence API response types ---

#[derive(Debug, Deserialize)]
struct ConfluenceSpaces {
    results: Vec<ConfluenceSpace>,
}

#[derive(Debug, Deserialize)]
struct ConfluenceSpace {
    id: String,
}

#[derive(Debug, Deserialize)]
struct ConfluencePageResponse {
    id: String,
    #[serde(default, rename = "_links")]
    links: ConfluenceLinks,
}

#[derive(Debug, Default, Deserialize)]
struct ConfluenceLinks {
    base: Option<String>,
    webui: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_adapter() -> ConfluenceSyncAdapter {
        ConfluenceSyncAdapter::new(
            "https://org.atlassian.net/wiki",
            "user@example.com",
            "api-token",
            "ENG",
        )
        .unwrap()
    }

    #[test]
    fn test_confluence_sync_adapter_new() {
        let adapter = ConfluenceSyncAdapter::new(
            "https://org.atlassian.net/wiki",
            "user@example.com",
            "api-token",
            "ENG",
        );
        assert!(adapter.is_ok());
    }

    #[test]
    fn test_confluence_api_url() {
        let adapter = make_adapter();
        let url = adapter.api_url("pages");
        assert_eq!(url, "https://org.atlassian.net/wiki/api/v2/pages");
    }

    #[tokio::test]
    async fn test_push_issue_returns_not_supported() {
        let issue = IssueProtocol::new("1", "Test issue");
        let result = make_adapter().push_issue(&issue).await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }

    #[tokio::test]
    async fn test_pull_issue_returns_not_supported() {
        let result = make_adapter().pull_issue("123").await;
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
