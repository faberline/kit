//! Google Docs sync adapter — syncs SpecProtocol to Google Docs.
//!
//! Supported: push_spec.
//! Not supported: push_issue, pull_issue, push_change, pull_code_index.

use super::{SyncAdapter, SyncResult};
use crate::error::{AgentError, AgentResult};
use crate::protocols::{ChangeProtocol, CodeIndexProtocol, IssueProtocol, SpecProtocol};
use async_trait::async_trait;
use kit_http::client::{HttpClient, HttpMethod, RequestBuilder};
use serde::Deserialize;

const GDOCS_API_BASE: &str = "https://docs.googleapis.com/v1";

/// Google Docs sync adapter.
///
/// Supports: Spec (push) only.
/// Other operations return `NotSupported`.
///
/// Auth is an OAuth 2.0 bearer token injected at construction time.
pub struct GDocsSyncAdapter {
    client: HttpClient,
    token: String,
    /// Not used yet: the adapter does not move a created doc into this folder.
    folder_id: Option<String>,
    base_url: String,
}

impl GDocsSyncAdapter {
    /// Create a new Google Docs sync adapter.
    ///
    /// # Arguments
    /// * `token` — OAuth 2.0 bearer token with Google Docs / Drive write scope
    /// * `folder_id` — A Google Drive folder ID. It is not used yet: the adapter
    ///   does not move the created doc, so the doc is made in the Drive root.
    pub fn new(token: impl Into<String>, folder_id: Option<String>) -> AgentResult<Self> {
        let client = crate::llm::base_url::token_client(None)?;

        Ok(Self {
            client,
            token: token.into(),
            folder_id,
            base_url: GDOCS_API_BASE.to_string(),
        })
    }

    async fn post<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: serde_json::Value,
    ) -> AgentResult<T> {
        let req = RequestBuilder::new(HttpMethod::Post, url)
            .header("Authorization", format!("Bearer {}", self.token))
            .json_value(body);

        let resp = self
            .client
            .execute_builder(req)
            .await
            .map_err(|e| AgentError::HttpError(e.to_string()))?;

        if !resp.is_success() {
            let body_text = String::from_utf8_lossy(&resp.body);
            return Err(AgentError::ApiError(format!(
                "Google Docs API {} {}: {}",
                resp.status_code, url, body_text
            )));
        }

        resp.json_as()
            .map_err(|e| AgentError::ApiError(format!("Google Docs parse error: {}", e)))
    }
}

#[async_trait]
impl SyncAdapter for GDocsSyncAdapter {
    async fn push_issue(&self, _issue: &IssueProtocol) -> AgentResult<SyncResult> {
        Err(AgentError::NotSupported(
            "GDocsSyncAdapter does not support issue sync; use JiraSyncAdapter".into(),
        ))
    }

    async fn pull_issue(&self, _external_id: &str) -> AgentResult<IssueProtocol> {
        Err(AgentError::NotSupported(
            "GDocsSyncAdapter does not support issue pull".into(),
        ))
    }

    async fn push_spec(&self, spec: &SpecProtocol) -> AgentResult<SyncResult> {
        let title = spec
            .id
            .split('/')
            .next_back()
            .unwrap_or(&spec.id)
            .replace(['-', '_'], " ");

        // Step 1: create the document via Docs API.
        let create_url = format!("{}/documents", self.base_url);
        let doc: GDocsDocument = self
            .post(&create_url, serde_json::json!({ "title": title }))
            .await?;

        // Step 2: `folder_id` is not used yet. A Drive move would need a PATCH
        // to the Drive files endpoint, which this adapter does not send.
        let _ = &self.folder_id;

        // Step 3: insert the spec content via batchUpdate. Google refuses an empty text.
        if !spec.content.is_empty() {
            let batch_url = format!(
                "{}/documents/{}:batchUpdate",
                self.base_url, doc.document_id
            );
            let insert_body = serde_json::json!({
                "requests": [{
                    "insertText": {
                        "location": { "index": 1 },
                        "text": spec.content
                    }
                }]
            });
            let inserted: AgentResult<serde_json::Value> = self.post(&batch_url, insert_body).await;
            inserted.map_err(|e| {
                // The caller can then find the document.
                AgentError::ApiError(format!(
                    "Google Docs made the document {}, but not its text: {e}",
                    doc.document_id
                ))
            })?;
        }

        let doc_url = format!("https://docs.google.com/document/d/{}", doc.document_id);

        Ok(SyncResult::created(doc.document_id, doc_url))
    }

    async fn push_change(&self, _change: &ChangeProtocol) -> AgentResult<SyncResult> {
        Err(AgentError::NotSupported(
            "GDocsSyncAdapter does not support change sync".into(),
        ))
    }

    async fn pull_code_index(&self, _path: &str) -> AgentResult<CodeIndexProtocol> {
        Err(AgentError::NotSupported(
            "GDocsSyncAdapter does not support code index pull".into(),
        ))
    }
}

// --- Google Docs API response types ---

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GDocsDocument {
    document_id: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync_adapter::SyncAction;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// Connection n gets responses[min(n, len-1)] as (status, body). Returns the
    /// port and a log of the raw requests received.
    fn serve_seq(responses: Vec<(u16, String)>) -> (u16, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let log_thread = Arc::clone(&log);
        std::thread::spawn(move || {
            let mut n = 0usize;
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let request = read_request(&mut stream);
                log_thread.lock().unwrap().push(request);
                let (status, body) = &responses[n.min(responses.len() - 1)];
                n += 1;
                let response = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        (port, log)
    }

    /// Read one HTTP request: the headers, then `Content-Length` body bytes.
    fn read_request(stream: &mut std::net::TcpStream) -> String {
        let mut data: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        while let Ok(n @ 1..) = stream.read(&mut chunk) {
            data.extend_from_slice(&chunk[..n]);
            if let Some(head_end) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&data[..head_end]).to_lowercase();
                let len = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if data.len() >= head_end + 4 + len {
                    break;
                }
            }
        }
        String::from_utf8_lossy(&data).into_owned()
    }

    fn spec() -> SpecProtocol {
        SpecProtocol::new("docs/my-spec_name", "p.md", "hello")
    }

    fn adapter_at(port: u16, folder: Option<String>) -> GDocsSyncAdapter {
        let mut a = GDocsSyncAdapter::new("oauth-token", folder).unwrap();
        a.base_url = format!("http://127.0.0.1:{port}");
        a
    }

    const DOC1: &str = r#"{"documentId":"doc1"}"#;
    const PARSE_ERROR_TEXT: &str = "Google Docs parse error: JSON error: Failed to deserialize JSON: missing field `documentId` at line 1 column 7";

    /// The test server reads a request that arrives in parts, and it stops
    /// at the end of the input when the request is not complete.
    #[test]
    fn serve_seq_reads_a_partial_request_to_the_end() {
        let (port, log) = serve_seq(vec![(404, "{}".to_string())]);
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.write_all(b"GET /partial HTTP/1.1\r\n").unwrap();
        stream.flush().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        stream.write_all(b"Content-Length: 10\r\n\r\nabc").unwrap();
        stream.shutdown(std::net::Shutdown::Write).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 404 X\r\n"), "{reply}");
        assert_eq!(
            *log.lock().unwrap(),
            ["GET /partial HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc"]
        );
    }

    #[test]
    fn test_gdocs_sync_adapter_new() {
        let adapter = GDocsSyncAdapter::new("oauth-token", None);
        assert!(adapter.is_ok());
    }

    #[test]
    fn test_gdocs_sync_adapter_with_folder() {
        let adapter = GDocsSyncAdapter::new("oauth-token", Some("folder-id".to_string()));
        assert!(adapter.is_ok());
    }

    #[tokio::test]
    async fn test_push_issue_returns_not_supported() {
        let adapter = GDocsSyncAdapter::new("oauth-token", None).unwrap();
        let issue = IssueProtocol::new("1", "Test");
        let result = adapter.push_issue(&issue).await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }

    #[tokio::test]
    async fn test_pull_issue_returns_not_supported() {
        let adapter = GDocsSyncAdapter::new("oauth-token", None).unwrap();
        let result = adapter.pull_issue("DOC123").await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }

    #[tokio::test]
    async fn test_push_change_returns_not_supported() {
        let adapter = GDocsSyncAdapter::new("oauth-token", None).unwrap();
        let change = ChangeProtocol::new("my-change", "proj", vec![]);
        let result = adapter.push_change(&change).await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }

    #[tokio::test]
    async fn test_pull_code_index_returns_not_supported() {
        let adapter = GDocsSyncAdapter::new("oauth-token", None).unwrap();
        let result = adapter.pull_code_index("src/lib.rs").await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }

    /// Google refuses an empty text, so an empty spec is only a doc (#1663).
    #[tokio::test]
    async fn gdocs_push_spec_without_content_creates_only_the_doc() {
        let (port, log) = serve_seq(vec![(200, DOC1.into()), (400, "{}".into())]);
        let empty = SpecProtocol::new("docs/a", "p.md", "");

        let result = adapter_at(port, None).push_spec(&empty).await.unwrap();

        assert_eq!(result.external_id, "doc1");
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn gdocs_push_spec_creates_doc_then_inserts_text() {
        let (port, log) = serve_seq(vec![(200, DOC1.into()), (200, "{}".into())]);

        let result = adapter_at(port, None).push_spec(&spec()).await.unwrap();

        assert_eq!(result.external_id, "doc1");
        assert_eq!(
            result.url,
            Some("https://docs.google.com/document/d/doc1".to_string())
        );
        assert_eq!(result.action, SyncAction::Created);
        let requests = log.lock().unwrap().clone();
        assert_eq!(requests.len(), 2);
        let create = requests[0].to_lowercase();
        assert!(create.contains("post /documents http/1.1"));
        assert!(create.contains("authorization: bearer oauth-token"));
        assert!(requests[0].contains(r#""title":"my spec name""#));
        let batch = requests[1].to_lowercase();
        assert!(batch.contains("post /documents/doc1:batchupdate http/1.1"));
        assert!(requests[1].contains(r#""insertText""#));
        assert!(requests[1].contains(r#""index":1"#));
        assert!(requests[1].contains(r#""text":"hello""#));
    }

    /// `folder_id` has no effect, so the limits list must say it (#1022).
    #[test]
    fn folder_id_limit_is_documented() {
        let limits = include_str!("../../../../docs/limits.md");
        assert!(limits.contains("`GDocsSyncAdapter`"));
        assert!(limits.contains("`folder_id`"));
        assert!(limits.contains("not used yet"));
    }

    #[tokio::test]
    async fn gdocs_push_spec_folder_id_changes_nothing() {
        let (port, _log) = serve_seq(vec![(200, DOC1.into()), (200, "{}".into())]);

        let result = adapter_at(port, Some("folder".into()))
            .push_spec(&spec())
            .await
            .unwrap();

        assert_eq!(result.external_id, "doc1");
        assert_eq!(
            result.url,
            Some("https://docs.google.com/document/d/doc1".to_string())
        );
        assert_eq!(result.action, SyncAction::Created);
    }

    #[tokio::test]
    async fn gdocs_push_spec_create_http_error_exact() {
        let (port, _log) = serve_seq(vec![(401, "bad".into())]);

        let err = adapter_at(port, None)
            .push_spec(&spec())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(&err, AgentError::ApiError(m) if m == &format!("Google Docs API 401 http://127.0.0.1:{port}/documents: bad")),
            "got: {err:?}"
        );
    }

    #[tokio::test]
    async fn gdocs_push_spec_batch_http_error_exact() {
        let (port, _log) = serve_seq(vec![(200, DOC1.into()), (500, "oops".into())]);

        let err = adapter_at(port, None)
            .push_spec(&spec())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(&err, AgentError::ApiError(m) if m == &format!("Google Docs made the document doc1, but not its text: API error: Google Docs API 500 http://127.0.0.1:{port}/documents/doc1:batchUpdate: oops")),
            "got: {err:?}"
        );
    }

    #[tokio::test]
    async fn gdocs_push_spec_parse_error() {
        // The create response has no `documentId`: the parse fails.
        let (port, _log) = serve_seq(vec![(200, r#"{"x":1}"#.into())]);

        let err = adapter_at(port, None)
            .push_spec(&spec())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(&err, AgentError::ApiError(m) if m == PARSE_ERROR_TEXT),
            "got: {err:?}"
        );
    }

    #[tokio::test]
    async fn gdocs_push_spec_connection_refused() {
        // Nothing listens on port 1: the connection is refused.
        let err = adapter_at(1, None).push_spec(&spec()).await.err().unwrap();
        assert!(matches!(err, AgentError::HttpError(_)), "got: {err:?}");
    }
}
