//! GitHub sync adapter: every path of the adapter, checked against a local
//! HTTP server on 127.0.0.1 with exact values. No real provider, no key.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use agent::{
    AgentError, ChangeProtocol, GitHubSyncAdapter, IssuePriority, IssueProtocol, IssueStatus,
    SyncAction, SyncAdapter,
};
use serde_json::{json, Value};

/// Serve every connection with `status` and `body`; return the port and a
/// log of the raw requests received.
fn serve(status: u16, body: &str) -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let log_thread = Arc::clone(&log);
    let body = body.to_string();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let request = read_request(&mut stream);
            log_thread.lock().unwrap().push(request);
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
    loop {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => data.extend_from_slice(&chunk[..n]),
        }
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

fn lc(log: &Arc<Mutex<Vec<String>>>) -> String {
    log.lock().unwrap().join("\n").to_lowercase()
}

fn sent_json(log: &Arc<Mutex<Vec<String>>>) -> Value {
    let request = log.lock().unwrap()[0].clone();
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

fn github(port: u16) -> GitHubSyncAdapter {
    GitHubSyncAdapter::new("test-token", "o", "r")
        .unwrap()
        .with_api_base(format!("http://127.0.0.1:{port}"))
}

fn issue() -> IssueProtocol {
    IssueProtocol {
        id: "1".into(),
        title: "T".into(),
        description: "D".into(),
        status: IssueStatus::Open,
        priority: IssuePriority::Medium,
        labels: vec!["a".into(), "b".into()],
        acceptance_criteria: Vec::new(),
    }
}

#[tokio::test]
async fn github_push_issue_creates_and_sends_request() {
    let (p, log) = serve(
        200,
        r#"{"number":7,"title":"t","body":null,"state":"open","html_url":"http://x/7","labels":[]}"#,
    );
    let result = github(p).push_issue(&issue()).await.unwrap();
    assert_eq!(result.external_id, "7");
    assert_eq!(result.url, Some("http://x/7".to_string()));
    assert_eq!(result.action, SyncAction::Created);
    let sent = lc(&log);
    assert!(sent.contains("post /repos/o/r/issues http/1.1"));
    assert!(sent.contains("authorization: bearer test-token"));
    assert!(sent.contains("accept: application/vnd.github.v3+json"));
    assert!(sent.contains("user-agent: kit-agent"));
    assert_eq!(
        sent_json(&log),
        json!({"title": "T", "body": "D", "labels": ["a", "b"]})
    );
}

#[tokio::test]
async fn github_push_issue_api_error_has_status_url_and_body() {
    let (p, _log) = serve(422, "bad");
    let r = github(p).push_issue(&issue()).await;
    let Err(AgentError::ApiError(m)) = r else {
        panic!("expected ApiError");
    };
    assert_eq!(
        m,
        format!("GitHub 422 http://127.0.0.1:{p}/repos/o/r/issues: bad")
    );
}

#[tokio::test]
async fn github_push_issue_parse_error() {
    let (p, _log) = serve(200, "[]");
    let r = github(p).push_issue(&issue()).await;
    let Err(AgentError::ApiError(m)) = r else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("GitHub parse error: "));
}

#[tokio::test]
async fn github_push_issue_connect_error() {
    let r = github(1).push_issue(&issue()).await;
    assert!(matches!(r, Err(AgentError::HttpError(_))));
}

#[tokio::test]
async fn github_pull_issue_maps_closed_issue() {
    let (p, log) = serve(
        200,
        r#"{"number":7,"title":"t","body":"text","state":"closed","html_url":"http://x/7","labels":[{"name":"bug"},{"name":"p1"}]}"#,
    );
    let got = github(p).pull_issue("7").await.unwrap();
    assert_eq!(got.id, "7");
    assert_eq!(got.title, "t");
    assert_eq!(got.description, "text");
    assert_eq!(got.status, IssueStatus::Closed);
    assert_eq!(got.priority, IssuePriority::Medium);
    assert_eq!(got.labels, vec!["bug".to_string(), "p1".to_string()]);
    assert!(got.acceptance_criteria.is_empty());
    assert!(lc(&log).contains("get /repos/o/r/issues/7 http/1.1"));
}

#[tokio::test]
async fn github_pull_issue_open_without_body() {
    let (p, _log) = serve(
        200,
        r#"{"number":8,"title":"u","body":null,"state":"open","html_url":"http://x/8","labels":[]}"#,
    );
    let got = github(p).pull_issue("8").await.unwrap();
    assert_eq!(got.description, "");
    assert_eq!(got.status, IssueStatus::Open);
    assert!(got.labels.is_empty());
}

#[tokio::test]
async fn github_pull_issue_errors() {
    let (p, _log) = serve(404, "nope");
    let r = github(p).pull_issue("9").await;
    let Err(AgentError::ApiError(m)) = r else {
        panic!("expected ApiError");
    };
    assert_eq!(
        m,
        format!("GitHub 404 http://127.0.0.1:{p}/repos/o/r/issues/9: nope")
    );
    let r = github(1).pull_issue("9").await;
    assert!(matches!(r, Err(AgentError::HttpError(_))));
}

#[tokio::test]
async fn github_pull_issue_parse_error() {
    let (p, _log) = serve(200, "[]");
    let r = github(p).pull_issue("9").await;
    let Err(AgentError::ApiError(m)) = r else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("GitHub parse error: "));
}

#[tokio::test]
async fn github_push_change_creates_pull_request() {
    let (p, log) = serve(200, r#"{"number":3,"html_url":"http://x/pull/3"}"#);
    let mut change = ChangeProtocol::new("c1", "proj", vec!["1".to_string(), "2".to_string()]);
    change.branch = Some("feat-b".to_string());
    let result = github(p).push_change(&change).await.unwrap();
    assert_eq!(result.external_id, "3");
    assert_eq!(result.url, Some("http://x/pull/3".to_string()));
    assert_eq!(result.action, SyncAction::Created);
    assert!(lc(&log).contains("post /repos/o/r/pulls http/1.1"));
    assert_eq!(
        sent_json(&log),
        json!({
            "title": "feat: c1",
            "head": "feat-b",
            "base": "main",
            "body": "Change: c1\nIssues: 1, 2"
        })
    );
}

#[tokio::test]
async fn github_pull_code_index_decodes_index_with_line_breaks() {
    let body = json!({
        "content": "eyJtb2R1bGVfcGF0aCI6Im0iLCJlbmRwb2ludHMiOlsiZSJdLCJt\nb2RlbHMiOlsiTSJdLCJkZXBlbmRlbmNpZXMiOlsiZCJdfQ=="
    })
    .to_string();
    let (p, log) = serve(200, &body);
    let got = github(p).pull_code_index("src/lib.rs").await.unwrap();
    assert_eq!(got.module_path, "m");
    assert_eq!(got.endpoints, vec!["e".to_string()]);
    assert_eq!(got.models, vec!["M".to_string()]);
    assert_eq!(got.dependencies, vec!["d".to_string()]);
    assert!(lc(&log).contains("get /repos/o/r/contents/src/lib.rs http/1.1"));
}

#[tokio::test]
async fn github_pull_code_index_falls_back_to_minimal_entry() {
    // base64 of `not json`
    let (p, _log) = serve(200, r#"{"content":"bm90IGpzb24="}"#);
    let got = github(p).pull_code_index("src/lib.rs").await.unwrap();
    assert_eq!(got.module_path, "src/lib.rs");
    assert!(got.endpoints.is_empty());
    assert!(got.models.is_empty());
    assert!(got.dependencies.is_empty());
}

#[tokio::test]
async fn github_pull_code_index_errors() {
    let (p, _log) = serve(404, "gone");
    let r = github(p).pull_code_index("src/lib.rs").await;
    let Err(AgentError::ApiError(m)) = r else {
        panic!("expected ApiError");
    };
    assert_eq!(m, "GitHub contents 404 src/lib.rs: gone");

    let (p, _log) = serve(200, "[]");
    let r = github(p).pull_code_index("src/lib.rs").await;
    let Err(AgentError::ApiError(m)) = r else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("GitHub parse error: "));

    let (p, _log) = serve(200, r#"{"content":"!!!"}"#);
    let r = github(p).pull_code_index("src/lib.rs").await;
    let Err(AgentError::ApiError(m)) = r else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("Base64 decode error: "));

    // base64 of the bytes 0xFF 0xFE, which are not UTF-8
    let (p, _log) = serve(200, r#"{"content":"//4="}"#);
    let r = github(p).pull_code_index("src/lib.rs").await;
    let Err(AgentError::ApiError(m)) = r else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("UTF-8 decode error: "));

    let r = github(1).pull_code_index("src/lib.rs").await;
    assert!(matches!(r, Err(AgentError::HttpError(_))));
}
