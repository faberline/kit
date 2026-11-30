//! Integration tests that cover the post comment, ADF text and URL paths of
//! `src/integrations/jira.rs`. Each test asserts an exact value or an exact
//! error text. Every request goes to a local server on 127.0.0.1.

use agent::{AgentError, JiraIntegration, PlatformIntegration};
use serde_json::json;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

type Log = Arc<Mutex<Vec<String>>>;

/// Read one whole HTTP request: the headers, then the body that
/// `Content-Length` announces. The client may send the body in a later write.
fn read_request(stream: &mut TcpStream) -> String {
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0u8; 8192];
    while let Ok(n @ 1..) = stream.read(&mut buf) {
        data.extend_from_slice(&buf[..n]);
        if let Some(end) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&data[..end]).to_lowercase();
            let want = head
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if data.len() >= end + 4 + want {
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

fn jira(port: u16) -> JiraIntegration {
    JiraIntegration::new(format!("http://127.0.0.1:{port}/"), "tester", "tok", None).unwrap()
}

fn issue_with_description(desc: serde_json::Value) -> String {
    json!({
        "id": "10001",
        "key": "PRJ-1",
        "fields": {
            "summary": "Sum",
            "description": desc,
            "status": {"name": "S", "statusCategory": {"name": "To Do"}},
            "issuetype": {"name": "Bug"},
            "priority": {"name": "High"},
            "project": {"key": "PRJ"},
            "labels": ["l1", "l2"],
            "reporter": {"displayName": "Rita"},
            "assignee": {"displayName": "Al"},
            "created": "2024-01-02T03:04:05.000Z",
            "updated": "2024-01-03T03:04:05.000Z"
        }
    })
    .to_string()
}

fn empty_comments() -> String {
    r#"{"comments":[]}"#.to_string()
}

/// The JSON body of the single logged request.
fn sent_body(log: &Log) -> serde_json::Value {
    let requests = log.lock().unwrap();
    assert_eq!(requests.len(), 1, "expected exactly one request");
    let raw = &requests[0];
    let (_, body) = raw
        .split_once("\r\n\r\n")
        .expect("request has a header end");
    serde_json::from_str(body).expect("request body is JSON")
}

// post_comment

#[tokio::test]
async fn post_comment_sends_adf_and_returns_url() {
    let (port, log) = serve(vec![(
        "/rest/api/3/issue/PRJ-3/comment",
        201,
        r#"{"id":"900"}"#.to_string(),
    )]);

    let posted = jira(port)
        .post_comment("PRJ-3", "line one\n\n  \n- [ ] line two")
        .await
        .unwrap();

    assert_eq!(posted.id, "900");
    assert_eq!(
        posted.url,
        format!("http://127.0.0.1:{port}/browse/PRJ-3?focusedCommentId=900")
    );

    let requests = log.lock().unwrap();
    assert_eq!(requests.len(), 1);
    let first = requests[0].lines().next().unwrap_or("");
    assert!(
        first.starts_with("POST /rest/api/3/issue/PRJ-3/comment "),
        "request line: {first}"
    );
    assert!(
        requests[0]
            .to_lowercase()
            .contains("authorization: basic dgvzdgvyonrvaw=="),
        "request: {}",
        requests[0]
    );
    drop(requests);

    assert_eq!(
        sent_body(&log),
        json!({
            "body": {
                "type": "doc",
                "version": 1,
                "content": [
                    {"type": "paragraph", "content": [{"type": "text", "text": "line one"}]},
                    {"type": "paragraph", "content": [{"type": "text", "text": "- [ ] line two"}]}
                ]
            }
        })
    );
}

#[tokio::test]
async fn post_comment_empty_body_sends_empty_doc() {
    let (port, log) = serve(vec![(
        "/rest/api/3/issue/PRJ-3/comment",
        201,
        r#"{"id":"901"}"#.to_string(),
    )]);

    let posted = jira(port).post_comment("PRJ-3", "").await.unwrap();

    assert_eq!(posted.id, "901");
    assert_eq!(
        sent_body(&log),
        json!({"body": {"type": "doc", "version": 1, "content": []}})
    );
}

#[tokio::test]
async fn post_comment_error_status_is_exact() {
    // Negative test: the error text must hold the status and the body exactly.
    let (port, _log) = serve(vec![(
        "/rest/api/3/issue/PRJ-3/comment",
        400,
        "bad".to_string(),
    )]);

    match jira(port).post_comment("PRJ-3", "x").await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "Jira API error 400: bad"),
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn post_comment_bad_json_is_parse_error() {
    let (port, _log) = serve(vec![(
        "/rest/api/3/issue/PRJ-3/comment",
        201,
        "[]".to_string(),
    )]);

    match jira(port).post_comment("PRJ-3", "x").await {
        Err(AgentError::ApiError(m)) => {
            assert!(
                m.starts_with("Failed to parse Jira response:"),
                "message: {m}"
            )
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn post_comment_connection_refused_is_http_error() {
    // Port 1 on loopback has no listener: the connection is refused.
    match jira(1).post_comment("PRJ-3", "x").await {
        Err(AgentError::HttpError(m)) => {
            assert!(m.starts_with("Jira API request failed:"), "message: {m}")
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

// ADF text (extract_text_from_node)

#[tokio::test]
async fn extract_text_via_nested_blocks() {
    let description = json!({
        "type": "doc",
        "content": [
            {"type": "heading", "content": [{"type": "text", "text": "H"}]},
            {
                "type": "bulletList",
                "content": [{
                    "type": "listItem",
                    "content": [{"type": "paragraph", "content": [{"type": "text", "text": "x"}]}]
                }]
            },
            {"type": "orderedList", "content": []},
            {"type": "codeBlock", "content": [{"type": "text", "text": "c"}]}
        ]
    });
    let (port, _log) = serve(vec![
        ("/rest/api/3/issue/PRJ-1/comment", 200, empty_comments()),
        (
            "/rest/api/3/issue/PRJ-1",
            200,
            issue_with_description(description),
        ),
    ]);

    let issue = jira(port).get_issue("PRJ-1").await.unwrap();

    assert_eq!(issue.body, "H\nx\n\n\nc");
}

#[tokio::test]
async fn extract_text_without_content_array_is_empty() {
    let (port, _log) = serve(vec![
        ("/rest/api/3/issue/PRJ-1/comment", 200, empty_comments()),
        (
            "/rest/api/3/issue/PRJ-1",
            200,
            issue_with_description(json!({"type": "doc"})),
        ),
    ]);

    let issue = jira(port).get_issue("PRJ-1").await.unwrap();

    assert_eq!(issue.body, "");
}

// new

#[tokio::test]
async fn new_trims_trailing_slash() {
    let (port, log) = serve(vec![
        ("/rest/api/3/issue/PRJ-1/comment", 200, empty_comments()),
        (
            "/rest/api/3/issue/PRJ-1",
            200,
            issue_with_description(json!({"type": "doc"})),
        ),
    ]);

    let integration =
        JiraIntegration::new(format!("http://127.0.0.1:{port}///"), "tester", "tok", None).unwrap();
    integration.get_issue("PRJ-1").await.unwrap();

    let requests = log.lock().unwrap();
    assert!(!requests.is_empty(), "no request was logged");
    for raw in requests.iter() {
        let first = raw.lines().next().unwrap_or("");
        assert!(
            first.starts_with("GET /rest/api/3/issue/PRJ-1"),
            "request line: {first}"
        );
        assert!(!first.contains("//rest"), "request line: {first}");
    }
}
