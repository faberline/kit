//! Integration tests that cover the get paths of `src/integrations/gitlab.rs`:
//! `new`, `api_url`, `get`, `parse_state`, `name`, `get_issue` and
//! `get_comments`. Each test asserts an exact value or an exact error text.
//! Every request goes to a local server on 127.0.0.1.

use agent::{AgentError, GitLabIntegration, IssueState, PlatformIntegration};
use serde_json::json;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

type Log = Arc<Mutex<Vec<String>>>;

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
            let mut buf = [0u8; 8192];
            let n = stream.read(&mut buf).unwrap_or(0);
            let request = String::from_utf8_lossy(&buf[..n]).to_string();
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

/// The first line of each logged request, URL-decoded.
fn decoded(log: &Log) -> Vec<String> {
    log.lock()
        .unwrap()
        .iter()
        .map(|r| {
            let first = r.lines().next().unwrap_or("");
            urlencoding::decode(first).unwrap().into_owned()
        })
        .collect()
}

fn gl(port: u16) -> GitLabIntegration {
    GitLabIntegration::new("tok", format!("http://127.0.0.1:{port}/"), "42").unwrap()
}

fn issue_json() -> serde_json::Value {
    json!({
        "id": 9001,
        "iid": 7,
        "project_id": 42,
        "title": "Crash",
        "description": "Body text",
        "state": "opened",
        "author": {"username": "rita"},
        "labels": ["bug", "p1"],
        "assignees": [{"username": "al"}, {"username": "bo"}],
        "milestone": {"title": "v1"},
        "weight": 3,
        "created_at": "2024-01-02T03:04:05Z",
        "updated_at": "2024-01-03T03:04:05Z",
        "web_url": "http://gitlab.invalid/g/p/-/issues/7"
    })
}

fn notes_json() -> serde_json::Value {
    json!([
        {
            "id": 101,
            "author": {"username": "cy"},
            "body": "Hi",
            "system": false,
            "created_at": "2024-02-01T00:00:00Z"
        },
        {
            "id": 102,
            "author": {"username": "sys"},
            "body": "changed label",
            "system": true,
            "created_at": "2024-02-02T00:00:00Z"
        },
        {
            "id": 103,
            "author": {"username": "di"},
            "body": "Bye",
            "system": false,
            "created_at": "2024-02-03T00:00:00Z"
        }
    ])
}

// PlatformIntegration: name and get paths

#[tokio::test]
async fn name_is_gitlab() {
    assert_eq!(gl(1).name(), "gitlab");
}

#[tokio::test]
async fn get_issue_maps_all_fields() {
    let (port, log) = serve(vec![
        ("/issues/7/notes", 200, notes_json().to_string()),
        ("/issues/7", 200, issue_json().to_string()),
    ]);

    let issue = gl(port).get_issue("7").await.unwrap();

    assert_eq!(issue.id, "7");
    assert_eq!(issue.title, "Crash");
    assert_eq!(issue.body, "Body text");
    assert_eq!(issue.state, IssueState::Open);
    assert_eq!(issue.author, "rita");
    assert_eq!(issue.labels, vec!["bug", "p1"]);
    assert_eq!(issue.assignees, vec!["al", "bo"]);
    assert_eq!(issue.url, "http://gitlab.invalid/g/p/-/issues/7");
    assert_eq!(
        issue.created_at,
        time::OffsetDateTime::parse(
            "2024-01-02T03:04:05Z",
            &time::format_description::well_known::Rfc3339
        )
        .unwrap()
    );
    assert_eq!(
        issue.updated_at,
        time::OffsetDateTime::parse(
            "2024-01-03T03:04:05Z",
            &time::format_description::well_known::Rfc3339
        )
        .unwrap()
    );
    assert_eq!(issue.comments.len(), 2);
    assert_eq!(issue.comments[0].id, "101");
    assert_eq!(issue.comments[0].author, "cy");
    assert_eq!(issue.comments[0].body, "Hi");
    assert_eq!(issue.comments[1].id, "103");
    assert_eq!(
        issue.metadata,
        json!({"gitlab": {"id": 9001, "project_id": 42, "milestone": "v1", "weight": 3}})
    );

    let requests = decoded(&log);
    assert_eq!(requests[0], "GET /api/v4/projects/42/issues/7 HTTP/1.1");
    assert_eq!(
        requests[1],
        "GET /api/v4/projects/42/issues/7/notes?sort=asc&per_page=100&page=1 HTTP/1.1"
    );
    let raw = log.lock().unwrap()[0].to_lowercase();
    assert!(raw.contains("private-token: tok"));
    assert!(raw.contains("accept: application/json"));
}

#[tokio::test]
async fn get_issue_without_optional_fields_and_closed() {
    let mut issue = issue_json();
    issue["description"] = json!(null);
    issue["assignees"] = json!(null);
    issue["milestone"] = json!(null);
    issue["weight"] = json!(null);
    issue["state"] = json!("closed");
    let (port, _log) = serve(vec![
        ("/issues/7/notes", 200, "[]".to_string()),
        ("/issues/7", 200, issue.to_string()),
    ]);

    let result = gl(port).get_issue("7").await.unwrap();

    assert_eq!(result.body, "");
    assert!(result.assignees.is_empty());
    assert_eq!(result.state, IssueState::Closed);
    assert!(result.comments.is_empty());
    assert_eq!(
        result.metadata,
        json!({"gitlab": {"id": 9001, "project_id": 42, "milestone": null, "weight": null}})
    );
}

#[tokio::test]
async fn get_issue_unknown_state_is_open() {
    let mut issue = issue_json();
    issue["state"] = json!("locked");
    let (port, _log) = serve(vec![
        ("/issues/7/notes", 200, "[]".to_string()),
        ("/issues/7", 200, issue.to_string()),
    ]);

    let result = gl(port).get_issue("7").await.unwrap();

    assert_eq!(result.state, IssueState::Open);
}

#[tokio::test]
async fn get_issue_http_error_exact() {
    let (port, _log) = serve(vec![(
        "/issues/7",
        404,
        r#"{"message":"404 Not Found"}"#.to_string(),
    )]);

    match gl(port).get_issue("7").await {
        Err(AgentError::ApiError(m)) => {
            assert_eq!(m, "GitLab API error 404: {\"message\":\"404 Not Found\"}");
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn get_issue_bad_json() {
    let (port, _log) = serve(vec![("/issues/7", 200, "[]".to_string())]);

    match gl(port).get_issue("7").await {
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
async fn get_issue_connection_refused() {
    match gl(1).get_issue("7").await {
        Err(AgentError::HttpError(m)) => {
            assert!(m.starts_with("GitLab API request failed:"), "got: {m}");
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn get_issue_comments_error_propagates() {
    let (port, _log) = serve(vec![
        ("/issues/7/notes", 500, "boom".to_string()),
        ("/issues/7", 200, issue_json().to_string()),
    ]);

    match gl(port).get_issue("7").await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "GitLab API error 500: boom"),
        other => panic!("unexpected result: {other:?}"),
    }
}

// PlatformIntegration: get_comments

#[tokio::test]
async fn get_comments_filters_system_notes() {
    let (port, log) = serve(vec![("/issues/7/notes", 200, notes_json().to_string())]);

    let comments = gl(port).get_comments("7").await.unwrap();

    let ids: Vec<&str> = comments.iter().map(|c| c.id.as_str()).collect();
    let authors: Vec<&str> = comments.iter().map(|c| c.author.as_str()).collect();
    let bodies: Vec<&str> = comments.iter().map(|c| c.body.as_str()).collect();
    assert_eq!(ids, vec!["101", "103"]);
    assert_eq!(authors, vec!["cy", "di"]);
    assert_eq!(bodies, vec!["Hi", "Bye"]);
    assert_eq!(
        decoded(&log)[0],
        "GET /api/v4/projects/42/issues/7/notes?sort=asc&per_page=100&page=1 HTTP/1.1"
    );
}

#[tokio::test]
async fn get_comments_empty_list() {
    let (port, _log) = serve(vec![("/issues/7/notes", 200, "[]".to_string())]);

    let comments = gl(port).get_comments("7").await.unwrap();

    assert!(comments.is_empty());
}

#[tokio::test]
async fn get_comments_http_error_exact() {
    let (port, _log) = serve(vec![("/issues/7/notes", 403, "denied".to_string())]);

    match gl(port).get_comments("7").await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "GitLab API error 403: denied"),
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn project_path_is_url_encoded() {
    let (port, log) = serve(vec![(
        "/projects/grp%2Fproj/issues/7/notes",
        200,
        "[]".to_string(),
    )]);
    let integration =
        GitLabIntegration::new("tok", format!("http://127.0.0.1:{port}"), "grp/proj").unwrap();

    let comments = integration.get_comments("7").await.unwrap();

    assert!(comments.is_empty());
    let raw_first = log.lock().unwrap()[0].lines().next().unwrap().to_string();
    assert!(
        raw_first.starts_with("GET /api/v4/projects/grp%2Fproj/issues/7/notes?"),
        "got: {raw_first}"
    );
}

/// Before, only the first page was read (#1652).
#[tokio::test]
async fn get_comments_reads_each_page() {
    let page = |count: usize| {
        let note = json!({
            "id": 1,
            "author": {"username": "cy"},
            "body": "Hi",
            "system": false,
            "created_at": "2024-02-01T00:00:00Z"
        });
        json!(vec![note; count]).to_string()
    };
    let (port, log) = serve(vec![
        ("&page=1 ", 200, page(100)),
        ("&page=2 ", 200, page(5)),
    ]);
    let comments = gl(port).get_comments("7").await.unwrap();
    assert_eq!(comments.len(), 105);
    assert_eq!(decoded(&log).len(), 2);

    let (port, log) = serve(vec![("/notes", 200, page(100))]);
    match gl(port).get_comments("7").await {
        Err(AgentError::ApiError(m)) => {
            assert_eq!(m, "the issue has more than 10000 comments");
        }
        other => panic!("unexpected result: {other:?}"),
    }
    assert_eq!(decoded(&log).len(), 100);
}
