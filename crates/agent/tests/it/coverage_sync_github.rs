//! GitHub sync adapter: every path of `push_issue`, `pull_issue`,
//! `push_change` and `pull_code_index`, checked against a local HTTP server
//! on 127.0.0.1 with exact values.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use agent::{
    AgentError, ChangeProtocol, GitHubSyncAdapter, IssuePriority, IssueProtocol, IssueStatus,
    SyncAction, SyncAdapter,
};
use serde_json::{json, Value};

use crate::closed_port::closed_port;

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

/// The JSON body of the first request received.
fn sent_json(log: &Arc<Mutex<Vec<String>>>) -> Value {
    let request = log.lock().unwrap()[0].clone();
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

fn gh(port: u16) -> GitHubSyncAdapter {
    GitHubSyncAdapter::new("test-token", "o", "r")
        .unwrap()
        .with_api_base(format!("http://127.0.0.1:{port}"))
        .unwrap()
}

fn issue() -> IssueProtocol {
    let mut issue = IssueProtocol::new("1", "T");
    issue.description = "D".into();
    issue.labels = vec!["a".to_string(), "b".to_string()];
    issue
}

#[tokio::test]
async fn github_push_issue_creates_and_sends_request() {
    let (port, log) = serve(
        200,
        r#"{"number":7,"title":"t","body":null,"state":"open","html_url":"http://x/7","labels":[]}"#,
    );

    let result = gh(port).push_issue(&issue()).await.unwrap();

    assert_eq!(result.external_id, "7");
    assert_eq!(result.url, Some("http://x/7".to_string()));
    assert_eq!(result.action, SyncAction::Created);
    let sent = lc(&log);
    assert!(sent.contains("post /repos/o/r/issues http/1.1"), "{sent}");
    assert!(sent.contains("authorization: bearer test-token"), "{sent}");
    assert!(
        sent.contains("accept: application/vnd.github.v3+json"),
        "{sent}"
    );
    assert!(sent.contains("user-agent: kit-agent"), "{sent}");
    assert_eq!(
        sent_json(&log),
        json!({"title": "T", "body": "D", "labels": ["a", "b"]})
    );
}

#[tokio::test]
async fn github_push_issue_api_error_has_status_url_and_body() {
    let (port, _log) = serve(422, "bad");

    let result = gh(port).push_issue(&issue()).await;

    let Err(AgentError::ApiError(m)) = result else {
        panic!("expected ApiError");
    };
    assert_eq!(
        m,
        format!("GitHub 422 http://127.0.0.1:{port}/repos/o/r/issues: bad")
    );
}

#[tokio::test]
async fn github_push_issue_parse_error() {
    let (port, _log) = serve(200, "[]");

    let result = gh(port).push_issue(&issue()).await;

    let Err(AgentError::ApiError(m)) = result else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("GitHub parse error: "), "{m}");
}

#[tokio::test]
async fn github_push_issue_connect_error() {
    let closed = closed_port();
    let result = gh(closed.port()).push_issue(&issue()).await;

    assert!(matches!(result, Err(AgentError::HttpError(_))));
}

#[tokio::test]
async fn github_push_issue_twice_creates_two_issues() {
    let (port, log) = serve(
        201,
        r#"{"number":5,"title":"T","body":"D","state":"open","html_url":"http://x/5","labels":[]}"#,
    );
    let adapter = gh(port);
    let issue = issue();

    let first = adapter.push_issue(&issue).await.unwrap();
    let second = adapter.push_issue(&issue).await.unwrap();

    assert_eq!(first.action, SyncAction::Created);
    assert_eq!(second.action, SyncAction::Created);
    let sent = lc(&log);
    assert_eq!(sent.matches("post /repos/o/r/issues http/1.1").count(), 2);
}

#[tokio::test]
async fn github_pull_issue_maps_closed_issue() {
    let (port, log) = serve(
        200,
        r#"{"number":7,"title":"t","body":"text","state":"closed","html_url":"http://x/7","labels":[{"name":"bug"},{"name":"p1"}]}"#,
    );

    let issue = gh(port).pull_issue("7").await.unwrap();

    assert_eq!(issue.id, "7");
    assert_eq!(issue.title, "t");
    assert_eq!(issue.description, "text");
    assert_eq!(issue.status, IssueStatus::Closed);
    assert_eq!(issue.priority, IssuePriority::Medium);
    assert_eq!(issue.labels, vec!["bug".to_string(), "p1".to_string()]);
    assert!(issue.acceptance_criteria.is_empty());
    let sent = lc(&log);
    assert!(sent.contains("get /repos/o/r/issues/7 http/1.1"), "{sent}");
}

#[tokio::test]
async fn github_pull_issue_rejects_a_pull_request() {
    let (port, _log) = serve(
        200,
        r#"{"number":9,"title":"p","body":null,"state":"open","html_url":"http://x/9","labels":[],"pull_request":{"url":"x"}}"#,
    );

    let err = gh(port).pull_issue("9").await.unwrap_err();

    match err {
        AgentError::InvalidArguments(m) => assert_eq!(m, "9 is a pull request, not an issue"),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn github_pull_issue_open_without_body() {
    let (port, _log) = serve(
        200,
        r#"{"number":8,"title":"u","body":null,"state":"open","html_url":"http://x/8","labels":[]}"#,
    );

    let issue = gh(port).pull_issue("8").await.unwrap();

    assert_eq!(issue.id, "8");
    assert_eq!(issue.description, "");
    assert_eq!(issue.status, IssueStatus::Open);
    assert!(issue.labels.is_empty());
}

#[tokio::test]
async fn github_pull_issue_non_success_exact_error() {
    let (port, _log) = serve(404, "nope");

    let result = gh(port).pull_issue("9").await;

    let Err(AgentError::ApiError(m)) = result else {
        panic!("expected ApiError");
    };
    assert_eq!(
        m,
        format!("GitHub 404 http://127.0.0.1:{port}/repos/o/r/issues/9: nope")
    );
}

#[tokio::test]
async fn github_pull_issue_parse_error() {
    let (port, _log) = serve(200, "[]");

    let result = gh(port).pull_issue("9").await;

    let Err(AgentError::ApiError(m)) = result else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("GitHub parse error: "), "{m}");
}

#[tokio::test]
async fn github_pull_issue_connect_error() {
    let closed = closed_port();
    let result = gh(closed.port()).pull_issue("9").await;

    assert!(matches!(result, Err(AgentError::HttpError(_))));
}

#[tokio::test]
async fn github_push_change_creates_pull_request() {
    let (port, log) = serve(200, r#"{"number":3,"html_url":"http://x/pull/3"}"#);
    let mut change = ChangeProtocol::new("c1", "proj", vec!["1".to_string(), "2".to_string()]);
    change.branch = Some("feat-b".to_string());

    let result = gh(port).push_change(&change).await.unwrap();

    assert_eq!(result.external_id, "3");
    assert_eq!(result.url, Some("http://x/pull/3".to_string()));
    assert_eq!(result.action, SyncAction::Created);
    let sent = lc(&log);
    assert!(sent.contains("post /repos/o/r/pulls http/1.1"), "{sent}");
    assert_eq!(
        sent_json(&log),
        json!({
            "title": "feat: c1",
            "head": "feat-b",
            "base": "main",
            "body": "Change: c1\nIssues: 1, 2",
        })
    );
}

#[tokio::test]
async fn github_pull_code_index_decodes_index_with_line_breaks() {
    // Base64 of {"module_path":"m","endpoints":["e"],"models":["M"],"dependencies":["d"]}
    // with a line break in the middle, as GitHub returns it.
    let body = json!({
        "content": "eyJtb2R1bGVfcGF0aCI6Im0iLCJlbmRwb2ludHMiOlsiZSJdLCJt\nb2RlbHMiOlsiTSJdLCJkZXBlbmRlbmNpZXMiOlsiZCJdfQ=="
    })
    .to_string();
    let (port, log) = serve(200, &body);

    let index = gh(port).pull_code_index("src/lib.rs").await.unwrap();

    assert_eq!(index.module_path, "m");
    assert_eq!(index.endpoints, vec!["e".to_string()]);
    assert_eq!(index.models, vec!["M".to_string()]);
    assert_eq!(index.dependencies, vec!["d".to_string()]);
    let sent = lc(&log);
    assert!(
        sent.contains("get /repos/o/r/contents/src/lib.rs http/1.1"),
        "{sent}"
    );
}

/// GitHub leaves the content out for a file of more than 1 MB (#1663).
#[tokio::test]
async fn github_pull_code_index_refuses_a_file_without_content() {
    let (port, _log) = serve(200, r#"{"content":"","encoding":"none"}"#);

    let err = gh(port).pull_code_index("big.json").await.unwrap_err();

    assert!(matches!(err, AgentError::ApiError(_)), "{err:?}");
    assert!(err.to_string().contains("big.json: the file is too large"));
}

#[tokio::test]
async fn github_pull_code_index_falls_back_to_minimal_entry() {
    // Base64 of "not json".
    let (port, _log) = serve(200, r#"{"content":"bm90IGpzb24="}"#);

    let index = gh(port).pull_code_index("src/lib.rs").await.unwrap();

    assert_eq!(index.module_path, "src/lib.rs");
    assert!(index.endpoints.is_empty());
    assert!(index.models.is_empty());
    assert!(index.dependencies.is_empty());
}

#[tokio::test]
async fn github_pull_code_index_non_success_exact_error() {
    let (port, _log) = serve(404, "gone");

    let result = gh(port).pull_code_index("src/lib.rs").await;

    let Err(AgentError::ApiError(m)) = result else {
        panic!("expected ApiError");
    };
    assert_eq!(m, "GitHub contents 404 src/lib.rs: gone");
}

#[tokio::test]
async fn github_pull_code_index_parse_error() {
    let (port, _log) = serve(200, "[]");

    let result = gh(port).pull_code_index("src/lib.rs").await;

    let Err(AgentError::ApiError(m)) = result else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("GitHub parse error: "), "{m}");
}

#[tokio::test]
async fn github_pull_code_index_bad_base64_is_error() {
    let (port, _log) = serve(200, r#"{"content":"!!!"}"#);

    let result = gh(port).pull_code_index("src/lib.rs").await;

    let Err(AgentError::ApiError(m)) = result else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("Base64 decode error: "), "{m}");
}

#[tokio::test]
async fn github_pull_code_index_bad_utf8_is_error() {
    // Base64 of the bytes 0xFF 0xFE, which are not UTF-8.
    let (port, _log) = serve(200, r#"{"content":"//4="}"#);

    let result = gh(port).pull_code_index("src/lib.rs").await;

    let Err(AgentError::ApiError(m)) = result else {
        panic!("expected ApiError");
    };
    assert!(m.starts_with("UTF-8 decode error: "), "{m}");
}

#[tokio::test]
async fn github_pull_code_index_connect_error() {
    let closed = closed_port();
    let result = gh(closed.port()).pull_code_index("src/lib.rs").await;

    assert!(matches!(result, Err(AgentError::HttpError(_))));
}
