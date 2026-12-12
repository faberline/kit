//! GitLab sync adapter: every path of `push_issue`, `pull_issue`,
//! `push_change`, `push_spec` and `pull_code_index`, checked against a
//! local HTTP server on 127.0.0.1 with exact values.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use agent::{
    AgentError, ChangeProtocol, CodeIndexProtocol, GitLabSyncAdapter, IssuePriority, IssueProtocol,
    IssueStatus, SpecProtocol, SyncAction, SyncAdapter,
};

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

fn raw(log: &Arc<Mutex<Vec<String>>>) -> String {
    log.lock().unwrap().join("\n")
}

fn gl(port: u16) -> GitLabSyncAdapter {
    GitLabSyncAdapter::new("tok", format!("http://127.0.0.1:{port}/"), "group/project").unwrap()
}

#[tokio::test]
async fn gitlab_push_issue_posts_json_and_returns_created() {
    let (port, log) = serve(
        201,
        r#"{"iid":5,"title":"T","description":null,"state":"opened","labels":[]}"#,
    );
    let mut issue = IssueProtocol::new("1", "T");
    issue.description = "D".into();
    issue.labels = vec!["a".to_string(), "b".to_string()];

    let result = gl(port).push_issue(&issue).await.unwrap();

    assert_eq!(result.external_id, "5");
    assert_eq!(result.action, SyncAction::Created);
    assert_eq!(
        result.url,
        Some(format!("http://127.0.0.1:{port}/group/project/-/issues/5"))
    );
    let sent = lc(&log);
    assert!(
        sent.contains("post /api/v4/projects/group%2fproject/issues http/1.1"),
        "{sent}"
    );
    assert!(sent.contains("private-token: tok"), "{sent}");
    let body = raw(&log);
    assert!(body.contains(r#""title":"T""#), "{body}");
    assert!(body.contains(r#""description":"D""#), "{body}");
    assert!(body.contains(r#""labels":"a,b""#), "{body}");
}

#[tokio::test]
async fn gitlab_push_issue_non_success_exact_error() {
    let (port, _log) = serve(403, "nope");
    let issue = IssueProtocol::new("1", "T");

    let err = gl(port).push_issue(&issue).await.err().unwrap();

    match err {
        AgentError::ApiError(m) => assert_eq!(
            m,
            format!(
                "GitLab 403 http://127.0.0.1:{port}/api/v4/projects/group%2Fproject/issues: nope"
            )
        ),
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_push_issue_invalid_json_is_parse_error() {
    let (port, _log) = serve(201, "not json");
    let issue = IssueProtocol::new("1", "T");

    match gl(port).push_issue(&issue).await.err().unwrap() {
        AgentError::ApiError(m) => assert!(m.starts_with("GitLab parse error: "), "{m}"),
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_push_issue_connection_refused_is_http_error() {
    let issue = IssueProtocol::new("1", "T");

    let closed = closed_port();
    match gl(closed.port()).push_issue(&issue).await.err().unwrap() {
        AgentError::HttpError(m) => assert!(!m.is_empty()),
        other => panic!("expected HttpError, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_pull_issue_open_maps_fields() {
    let (port, log) = serve(
        200,
        r#"{"iid":9,"title":"Fix","description":"Body","state":"opened","labels":["x","y"]}"#,
    );

    let issue = gl(port).pull_issue("9").await.unwrap();

    assert_eq!(issue.id, "9");
    assert_eq!(issue.title, "Fix");
    assert_eq!(issue.description, "Body");
    assert_eq!(issue.status, IssueStatus::Open);
    assert_eq!(issue.priority, IssuePriority::Medium);
    assert_eq!(issue.labels, vec!["x".to_string(), "y".to_string()]);
    assert!(issue.acceptance_criteria.is_empty());
    let sent = lc(&log);
    assert!(
        sent.contains("get /api/v4/projects/group%2fproject/issues/9 http/1.1"),
        "{sent}"
    );
    assert!(sent.contains("accept: application/json"), "{sent}");
}

#[tokio::test]
async fn gitlab_pull_issue_closed_and_null_description() {
    let (port, _log) = serve(
        200,
        r#"{"iid":3,"title":"T","description":null,"state":"closed","labels":[]}"#,
    );

    let issue = gl(port).pull_issue("3").await.unwrap();

    assert_eq!(issue.status, IssueStatus::Closed);
    assert_eq!(issue.description, "");
}

#[tokio::test]
async fn gitlab_pull_issue_non_success_exact_error() {
    let (port, _log) = serve(404, "gone");

    match gl(port).pull_issue("5").await.err().unwrap() {
        AgentError::ApiError(m) => assert_eq!(
            m,
            format!(
                "GitLab 404 http://127.0.0.1:{port}/api/v4/projects/group%2Fproject/issues/5: gone"
            )
        ),
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_pull_issue_invalid_json_is_parse_error() {
    let (port, _log) = serve(200, "[]");

    match gl(port).pull_issue("5").await.err().unwrap() {
        AgentError::ApiError(m) => assert!(m.starts_with("GitLab parse error: "), "{m}"),
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_pull_issue_connection_refused_is_http_error() {
    let closed = closed_port();
    match gl(closed.port()).pull_issue("5").await.err().unwrap() {
        AgentError::HttpError(m) => assert!(!m.is_empty()),
        other => panic!("expected HttpError, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_push_change_posts_merge_request() {
    let (port, log) = serve(201, r#"{"iid":12,"web_url":"https://example.test/mr/12"}"#);
    let mut change = ChangeProtocol::new("chg-1", "proj", vec!["1".to_string(), "2".to_string()]);
    change.branch = Some("feature/x".to_string());

    let result = gl(port).push_change(&change).await.unwrap();

    assert_eq!(result.external_id, "12");
    assert_eq!(result.url, Some("https://example.test/mr/12".to_string()));
    assert_eq!(result.action, SyncAction::Created);
    let sent = lc(&log);
    assert!(
        sent.contains("post /api/v4/projects/group%2fproject/merge_requests http/1.1"),
        "{sent}"
    );
    let body = raw(&log);
    assert!(body.contains(r#""title":"feat: chg-1""#), "{body}");
    assert!(body.contains(r#""source_branch":"feature/x""#), "{body}");
    assert!(body.contains(r#""target_branch":"main""#), "{body}");
    assert!(body.contains(r#"Change: chg-1\nIssues: 1, 2"#), "{body}");
}

#[tokio::test]
async fn gitlab_push_change_missing_branch_exact_error() {
    let change = ChangeProtocol::new("c", "p", vec![]);

    match gl(1).push_change(&change).await.err().unwrap() {
        AgentError::InvalidArguments(m) => {
            assert_eq!(m, "ChangeProtocol.branch is required for push_change")
        }
        other => panic!("expected InvalidArguments, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_push_change_non_success_exact_error() {
    let (port, _log) = serve(500, "boom");
    let mut change = ChangeProtocol::new("c", "p", vec![]);
    change.branch = Some("feature/x".to_string());

    match gl(port).push_change(&change).await.err().unwrap() {
        AgentError::ApiError(m) => assert_eq!(
            m,
            format!("GitLab 500 http://127.0.0.1:{port}/api/v4/projects/group%2Fproject/merge_requests: boom")
        ),
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_push_spec_exact_error() {
    let spec = SpecProtocol::new("s", "p.md", "c");

    match gl(1).push_spec(&spec).await.err().unwrap() {
        AgentError::NotSupported(m) => assert_eq!(
            m,
            "GitLabSyncAdapter does not support spec sync; use ConfluenceSyncAdapter"
        ),
        other => panic!("expected NotSupported, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_pull_code_index_parses_json_body() {
    let (port, log) = serve(
        200,
        r#"{"module_path":"src/lib.rs","endpoints":["GET /a"],"models":["M"],"dependencies":["d"]}"#,
    );

    let index = gl(port).pull_code_index("src/lib.rs").await.unwrap();

    assert_eq!(index.module_path, "src/lib.rs");
    assert_eq!(index.endpoints, vec!["GET /a".to_string()]);
    assert_eq!(index.models, vec!["M".to_string()]);
    assert_eq!(index.dependencies, vec!["d".to_string()]);
    let sent = lc(&log);
    assert!(
        sent.contains(
            "get /api/v4/projects/group%2fproject/repository/files/src%2flib.rs/raw?ref=main http/1.1"
        ),
        "{sent}"
    );
    assert!(sent.contains("private-token: tok"), "{sent}");
}

#[tokio::test]
async fn gitlab_pull_code_index_plain_text_falls_back_to_minimal_entry() {
    let (port, _log) = serve(200, "fn main() {}");

    let index = gl(port).pull_code_index("src/main.rs").await.unwrap();

    let expected = CodeIndexProtocol::new("src/main.rs");
    assert_eq!(index.module_path, expected.module_path);
    assert!(index.endpoints.is_empty());
    assert!(index.models.is_empty());
    assert!(index.dependencies.is_empty());
}

/// A file that is not UTF-8 is an error, not an empty index (#1680).
#[tokio::test]
async fn gitlab_pull_code_index_refuses_a_file_that_is_not_utf8() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        read_request(&mut stream);
        let head = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n";
        stream
            .write_all(&[head.as_slice(), &[0xff, 0xfe]].concat())
            .unwrap();
    });
    let err = gl(port).pull_code_index("src/a.bin").await.err().unwrap();
    assert!(
        matches!(&err, AgentError::ApiError(m) if m.starts_with("UTF-8 decode error")),
        "{err:?}"
    );
}

#[tokio::test]
async fn gitlab_pull_code_index_non_success_exact_error() {
    let (port, _log) = serve(404, "missing");

    match gl(port).pull_code_index("a b.rs").await.err().unwrap() {
        AgentError::ApiError(m) => assert_eq!(m, "GitLab file fetch 404 a b.rs: missing"),
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn gitlab_pull_code_index_connection_refused_is_http_error() {
    let closed = closed_port();
    match gl(closed.port())
        .pull_code_index("src/lib.rs")
        .await
        .err()
        .unwrap()
    {
        AgentError::HttpError(m) => assert!(!m.is_empty()),
        other => panic!("expected HttpError, got {other:?}"),
    }
}
