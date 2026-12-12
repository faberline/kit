//! Jira sync adapter: every path of `push_issue` and `pull_issue`, checked
//! against a local HTTP server on 127.0.0.1 with exact values.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use agent::{
    AgentError, IssuePriority, IssueProtocol, IssueStatus, JiraSyncAdapter, SyncAction, SyncAdapter,
};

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

fn jira(port: u16) -> JiraSyncAdapter {
    JiraSyncAdapter::new(
        format!("http://127.0.0.1:{port}/"),
        "jira-user",
        "tok",
        "PROJ",
        "Story",
    )
    .unwrap()
}

fn pull_body(name: &str) -> String {
    format!(
        r#"{{"key":"PROJ-7","fields":{{"summary":"S","description":null,"status":{{"name":"{name}"}}}}}}"#
    )
}

#[tokio::test]
async fn jira_push_issue_posts_fields_and_returns_browse_url() {
    let (port, log) = serve(201, r#"{"key":"PROJ-7"}"#);
    let mut issue = IssueProtocol::new("1", "T");
    issue.description = "D".into();

    let result = jira(port).push_issue(&issue).await.unwrap();

    assert_eq!(result.external_id, "PROJ-7");
    assert_eq!(
        result.url,
        Some(format!("http://127.0.0.1:{port}/browse/PROJ-7"))
    );
    assert_eq!(result.action, SyncAction::Created);
    let sent = lc(&log);
    assert!(sent.contains("post /rest/api/3/issue http/1.1"));
    assert!(sent.contains("authorization: basic amlyys11c2vyonrvaw=="));
    let body = raw(&log);
    assert!(body.contains(r#""summary":"T""#));
    assert!(body.contains(r#""key":"PROJ""#));
    assert!(body.contains(r#""name":"Story""#));
    assert!(body.contains(r#""text":"D""#));
}

/// Each line of the description is a paragraph, and the labels are sent (#1659).
#[tokio::test]
async fn jira_push_issue_sends_the_labels_and_each_line() {
    let (port, log) = serve(201, r#"{"key":"PROJ-7"}"#);
    let mut issue = IssueProtocol::new("1", "T").with_description("one\n\ntwo");
    issue.labels = vec!["bug".into(), "good first issue".into()];

    jira(port).push_issue(&issue).await.unwrap();

    let body = raw(&log);
    assert!(
        body.contains(r#""labels":["bug","good_first_issue"]"#),
        "{body}"
    );
    assert!(body.contains(r#""text":"one""#), "{body}");
    assert!(body.contains(r#""text":"two""#), "{body}");
}

/// Jira refuses a text node with no text: an empty description is not sent (#1659).
#[tokio::test]
async fn jira_push_issue_leaves_out_empty_fields() {
    for description in ["", " \n"] {
        let (port, log) = serve(201, r#"{"key":"PROJ-7"}"#);
        let issue = IssueProtocol::new("1", "T").with_description(description);

        jira(port).push_issue(&issue).await.unwrap();

        let body = raw(&log);
        assert!(body.contains(r#""summary":"T""#), "{body}");
        assert!(!body.contains("description"), "{body}");
        assert!(!body.contains("labels"), "{body}");
    }
}

/// The category decides the status, also for a name in another language (#1659).
#[tokio::test]
async fn jira_pull_issue_reads_the_status_category() {
    let cases = [
        ("Erledigt", "done", IssueStatus::Resolved),
        ("In Review", "indeterminate", IssueStatus::InProgress),
        ("Zu erledigen", "new", IssueStatus::Open),
    ];
    for (name, key, expected) in cases {
        let body = format!(
            r#"{{"key":"PROJ-7","fields":{{"summary":"S","status":{{"name":"{name}","statusCategory":{{"key":"{key}"}}}}}}}}"#
        );
        let (port, _log) = serve(200, &body);
        let issue = jira(port).pull_issue("PROJ-7").await.unwrap();
        assert_eq!(issue.status, expected, "{name}");
    }
}

#[tokio::test]
async fn jira_push_issue_http_error_exact() {
    let (port, _log) = serve(400, r#"{"errors":1}"#);
    let issue = IssueProtocol::new("1", "T");

    let err = jira(port).push_issue(&issue).await.err().unwrap();

    match err {
        AgentError::ApiError(m) => assert_eq!(
            m,
            format!(r#"Jira 400 http://127.0.0.1:{port}/rest/api/3/issue: {{"errors":1}}"#)
        ),
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn jira_push_issue_parse_and_connect_errors() {
    let (port, _log) = serve(201, "[]");
    let issue = IssueProtocol::new("1", "T");

    match jira(port).push_issue(&issue).await.err().unwrap() {
        AgentError::ApiError(m) => assert!(m.starts_with("Jira parse error:"), "{m}"),
        other => panic!("expected ApiError, got {other:?}"),
    }
    // Nothing listens on port 1: the connection is refused.
    match jira(1).push_issue(&issue).await.err().unwrap() {
        AgentError::HttpError(_) => {}
        other => panic!("expected HttpError, got {other:?}"),
    }
}

#[tokio::test]
async fn jira_pull_issue_maps_every_field() {
    let body = r#"{"key":"PROJ-7","fields":{"summary":"S","description":{"type":"doc","content":[{"type":"paragraph","content":[{"type":"text","text":"Body"}]}]},"status":{"name":"Done"},"labels":["x","y"]}}"#;
    let (port, log) = serve(200, body);

    let issue = jira(port).pull_issue("PROJ-7").await.unwrap();

    assert_eq!(issue.id, "PROJ-7");
    assert_eq!(issue.title, "S");
    assert_eq!(issue.description, "Body");
    assert_eq!(issue.status, IssueStatus::Resolved);
    assert_eq!(issue.priority, IssuePriority::default());
    assert_eq!(issue.labels, vec!["x".to_string(), "y".to_string()]);
    assert!(issue.acceptance_criteria.is_empty());
    let sent = lc(&log);
    assert!(sent.contains("get /rest/api/3/issue/proj-7 http/1.1"));
    assert!(sent.contains("accept: application/json"));
}

#[tokio::test]
async fn jira_pull_issue_reads_the_whole_description() {
    let body = r#"{"key":"PROJ-1","fields":{"summary":"s","status":{"name":"To Do"},"labels":[],"description":{"type":"doc","version":1,"content":[{"type":"paragraph","content":[{"type":"text","text":"First "},{"type":"text","text":"bold","marks":[{"type":"strong"}]}]},{"type":"paragraph","content":[{"type":"text","text":"Second paragraph"}]}]}}}"#;
    let (port, _log) = serve(200, body);

    let issue = jira(port).pull_issue("PROJ-1").await.unwrap();

    assert_eq!(issue.description, "First bold\nSecond paragraph");
}

#[tokio::test]
async fn jira_pull_issue_status_mapping() {
    let cases = [
        ("Closed", IssueStatus::Resolved),
        ("Resolved", IssueStatus::Resolved),
        ("In Progress", IssueStatus::InProgress),
        ("To Do", IssueStatus::Open),
    ];
    for (name, expected) in cases {
        let (port, _log) = serve(200, &pull_body(name));
        let issue = jira(port).pull_issue("PROJ-7").await.unwrap();
        assert_eq!(issue.status, expected, "status name {name}");
    }
}

#[tokio::test]
async fn jira_pull_issue_null_and_empty_defaults() {
    // `description: null` and no `labels` key: empty description and labels.
    let (port, _log) = serve(200, &pull_body("To Do"));
    let issue = jira(port).pull_issue("PROJ-7").await.unwrap();
    assert_eq!(issue.description, "");
    assert!(issue.labels.is_empty());

    // An object without `content` gives an empty description.
    let body =
        r#"{"key":"PROJ-7","fields":{"summary":"S","description":{},"status":{"name":"To Do"}}}"#;
    let (port, _log) = serve(200, body);
    let issue = jira(port).pull_issue("PROJ-7").await.unwrap();
    assert_eq!(issue.description, "");
}

#[tokio::test]
async fn jira_pull_issue_error_paths() {
    let (port, _log) = serve(404, "nf");
    match jira(port).pull_issue("PROJ-9").await.err().unwrap() {
        AgentError::ApiError(m) => assert_eq!(
            m,
            format!("Jira 404 http://127.0.0.1:{port}/rest/api/3/issue/PROJ-9: nf")
        ),
        other => panic!("expected ApiError, got {other:?}"),
    }

    let (port, _log) = serve(200, "[]");
    match jira(port).pull_issue("PROJ-9").await.err().unwrap() {
        AgentError::ApiError(m) => assert!(m.starts_with("Jira parse error:"), "{m}"),
        other => panic!("expected ApiError, got {other:?}"),
    }

    match jira(1).pull_issue("PROJ-9").await.err().unwrap() {
        AgentError::HttpError(_) => {}
        other => panic!("expected HttpError, got {other:?}"),
    }
}
