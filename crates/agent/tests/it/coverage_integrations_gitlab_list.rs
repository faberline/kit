//! Integration tests that cover `list_issues` and `post_comment` of
//! `src/integrations/gitlab.rs`. Each test asserts an exact value or an exact
//! error text. Every request goes to a local server on 127.0.0.1.

use agent::{AgentError, GitLabIntegration, IssueFilter, IssueState, PlatformIntegration};
use serde_json::json;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

type Log = Arc<Mutex<Vec<String>>>;

/// Read one whole HTTP request: the headers, then the body whose length the
/// `Content-Length` header names (0 when absent).
fn read_request(stream: &mut TcpStream) -> String {
    let mut data: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        data.extend_from_slice(&chunk[..n]);
        if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&data[..pos]).to_lowercase();
            let len = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if data.len() >= pos + 4 + len {
                break;
            }
        }
    }
    String::from_utf8_lossy(&data).to_string()
}

/// Serve one request per connection. The first route whose text the request
/// line contains answers it; no route answers 404 with `{}`. Every raw
/// request is logged before its response is sent.
fn serve(routes: Vec<(&'static str, u16, String)>) -> (u16, Log) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let log_thread = Arc::clone(&log);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let request = read_request(&mut stream);
            let first = request.lines().next().unwrap_or("").to_string();
            log_thread.lock().unwrap().push(request);
            let (status, body) = routes
                .iter()
                .find(|(prefix, _, _)| first.contains(prefix))
                .map(|(_, status, body)| (*status, body.clone()))
                .unwrap_or((404, "{}".to_string()));
            let response = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, log)
}

/// The first line of the first logged request, raw (not decoded).
fn first_line(log: &Log) -> String {
    log.lock().unwrap()[0]
        .lines()
        .next()
        .unwrap_or("")
        .to_string()
}

fn gl(port: u16) -> GitLabIntegration {
    GitLabIntegration::new("tok", format!("http://127.0.0.1:{port}/"), "42").unwrap()
}

fn summaries_json() -> serde_json::Value {
    json!([
        {
            "id": 9001,
            "iid": 7,
            "project_id": 42,
            "title": "Crash",
            "description": "Body A",
            "state": "opened",
            "author": {"username": "rita"},
            "labels": ["bug", "p1"],
            "assignees": [],
            "milestone": null,
            "weight": null,
            "created_at": "2024-01-02T03:04:05Z",
            "updated_at": "2024-01-03T03:04:05Z",
            "web_url": "http://gitlab.invalid/g/p/-/issues/7"
        },
        {
            "id": 9002,
            "iid": 8,
            "project_id": 42,
            "title": "Typo",
            "description": "Body B",
            "state": "closed",
            "author": {"username": "rita"},
            "labels": [],
            "assignees": [],
            "milestone": null,
            "weight": null,
            "created_at": "2024-03-04T05:06:07Z",
            "updated_at": "2024-03-05T05:06:07Z",
            "web_url": "http://gitlab.invalid/g/p/-/issues/8"
        }
    ])
}

// PlatformIntegration: list_issues

#[tokio::test]
async fn list_issues_without_filter_maps_summaries() {
    let (port, log) = serve(vec![("/issues", 200, summaries_json().to_string())]);

    let issues = gl(port).list_issues(&IssueFilter::new()).await.unwrap();

    assert_eq!(issues.len(), 2);
    assert_eq!(issues[0].id, "7");
    assert_eq!(issues[0].title, "Crash");
    assert_eq!(issues[0].state, IssueState::Open);
    assert_eq!(issues[0].labels, vec!["bug", "p1"]);
    assert_eq!(issues[0].url, "http://gitlab.invalid/g/p/-/issues/7");
    assert_eq!(
        issues[0].created_at,
        time::OffsetDateTime::parse(
            "2024-01-02T03:04:05Z",
            &time::format_description::well_known::Rfc3339
        )
        .unwrap()
    );
    assert_eq!(issues[1].id, "8");
    assert_eq!(issues[1].title, "Typo");
    assert_eq!(issues[1].state, IssueState::Closed);
    assert!(issues[1].labels.is_empty());
    assert_eq!(issues[1].url, "http://gitlab.invalid/g/p/-/issues/8");

    assert_eq!(first_line(&log), "GET /api/v4/projects/42/issues HTTP/1.1");
    let raw = log.lock().unwrap()[0].to_lowercase();
    assert!(raw.contains("private-token: tok"));
}

#[tokio::test]
async fn list_issues_full_filter_builds_exact_query() {
    let (port, log) = serve(vec![("/issues", 200, "[]".to_string())]);
    let filter = IssueFilter::new()
        .with_state(IssueState::Open)
        .with_labels(vec!["bug".to_string(), "p1".to_string()])
        .with_assignee("al")
        .with_query("crash & burn")
        .with_limit(250);

    let issues = gl(port).list_issues(&filter).await.unwrap();

    assert!(issues.is_empty());
    let line = first_line(&log);
    let target = line
        .strip_prefix("GET ")
        .and_then(|s| s.strip_suffix(" HTTP/1.1"))
        .unwrap();
    let (path, query) = target.split_once('?').unwrap();
    assert_eq!(path, "/api/v4/projects/42/issues");
    let parts: Vec<&str> = query.split('&').collect();
    assert_eq!(
        parts,
        vec![
            "state=opened",
            "labels=bug,p1",
            "assignee_username=al",
            "search=crash%20%26%20burn",
            "per_page=100",
        ]
    );
}

#[tokio::test]
async fn list_issues_state_closed() {
    let (port_closed, log_closed) = serve(vec![("/issues", 200, "[]".to_string())]);
    gl(port_closed)
        .list_issues(
            &IssueFilter::new()
                .with_state(IssueState::Closed)
                .with_limit(5),
        )
        .await
        .unwrap();
    let line = first_line(&log_closed);
    let query = line.split_once('?').unwrap().1;
    assert_eq!(
        query.split(" HTTP/1.1").next().unwrap(),
        "state=closed&per_page=5"
    );
}

#[tokio::test]
async fn list_issues_state_without_a_query_value_is_not_supported() {
    let (port, log) = serve(vec![("/issues", 200, "[]".to_string())]);
    for state in [
        IssueState::InProgress,
        IssueState::Resolved,
        IssueState::Wontfix,
    ] {
        let err = gl(port)
            .list_issues(&IssueFilter::new().with_state(state))
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::NotSupported(_)), "{err:?}");
    }
    assert!(log.lock().unwrap().is_empty());
}

#[tokio::test]
async fn list_issues_empty_array() {
    let (port, _log) = serve(vec![("/issues", 200, "[]".to_string())]);

    let issues = gl(port).list_issues(&IssueFilter::new()).await.unwrap();

    assert!(issues.is_empty());
}

#[tokio::test]
async fn list_issues_http_error_exact() {
    // Negative test: fails if the error mapping of `get` changes.
    let (port, _log) = serve(vec![("/issues", 401, "unauthorized".to_string())]);

    match gl(port).list_issues(&IssueFilter::new()).await {
        Err(AgentError::ApiError(m)) => {
            assert_eq!(m, "GitLab API error 401: unauthorized");
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn list_issues_bad_json() {
    let (port, _log) = serve(vec![("/issues", 200, "{}".to_string())]);

    match gl(port).list_issues(&IssueFilter::new()).await {
        Err(AgentError::ApiError(m)) => {
            assert!(
                m.starts_with("Failed to parse GitLab response:"),
                "got: {m}"
            );
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn list_issues_connection_refused() {
    match gl(1).list_issues(&IssueFilter::new()).await {
        Err(AgentError::HttpError(m)) => {
            assert!(m.starts_with("GitLab API request failed:"), "got: {m}");
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

// PlatformIntegration: post_comment

#[tokio::test]
async fn post_comment_returns_id_and_note_url() {
    let (port, log) = serve(vec![("/issues/7/notes", 201, "{\"id\":555}".to_string())]);

    let posted = gl(port).post_comment("7", "Hello \"world\"").await.unwrap();

    assert_eq!(posted.id, "555");
    assert_eq!(
        posted.url,
        format!("http://127.0.0.1:{port}/42/-/issues/7#note_555")
    );
    assert_eq!(
        first_line(&log),
        "POST /api/v4/projects/42/issues/7/notes HTTP/1.1"
    );
    let raw = log.lock().unwrap()[0].clone();
    let body = raw.split("\r\n\r\n").nth(1).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(parsed, json!({"body": "Hello \"world\""}));
    let lower = raw.to_lowercase();
    assert!(lower.contains("private-token: tok"));
    assert!(lower.contains("content-type: application/json"));
}

/// A web address with a numeric project ID does not open the issue.
#[tokio::test]
async fn post_comment_with_a_numeric_project_takes_the_url_of_the_issue() {
    let page = "https://gitlab.example.com/group/project/-/issues/7";
    let (port, _log) = serve(vec![
        ("/issues/7/notes", 201, "{\"id\":555}".to_string()),
        ("/issues/7 ", 200, json!({"web_url": page}).to_string()),
    ]);

    let posted = gl(port).post_comment("7", "x").await.unwrap();
    assert_eq!(posted.url, format!("{page}#note_555"));

    let named =
        GitLabIntegration::new("tok", format!("http://127.0.0.1:{port}"), "group/project").unwrap();
    let posted = named.post_comment("7", "x").await.unwrap();
    assert_eq!(
        posted.url,
        format!("http://127.0.0.1:{port}/group/project/-/issues/7#note_555")
    );
}

#[tokio::test]
async fn post_comment_http_error_exact() {
    // Negative test: fails if the error mapping of `post` changes.
    let (port, _log) = serve(vec![("/issues/7/notes", 400, "bad".to_string())]);

    match gl(port).post_comment("7", "x").await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "GitLab API error 400: bad"),
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn post_comment_bad_json() {
    let (port, _log) = serve(vec![("/issues/7/notes", 201, "[]".to_string())]);

    match gl(port).post_comment("7", "x").await {
        Err(AgentError::ApiError(m)) => {
            assert!(
                m.starts_with("Failed to parse GitLab response:"),
                "got: {m}"
            );
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn post_comment_connection_refused() {
    match gl(1).post_comment("7", "x").await {
        Err(AgentError::HttpError(m)) => {
            assert!(m.starts_with("GitLab API request failed:"), "got: {m}");
        }
        other => panic!("unexpected result: {other:?}"),
    }
}
