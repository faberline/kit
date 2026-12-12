//! Integration tests that cover `create_branch`, `create_commit`,
//! `create_pull_request`, `into_tools` and the two GitLab tools of
//! `src/integrations/gitlab.rs`. Each test asserts an exact value or an exact
//! error text. Every request goes to a local server on 127.0.0.1.

use agent::{
    AgentError, CommitFile, GitLabIntegration, PlatformIntegration, PullRequestParams, Tool,
};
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

/// The JSON body of the logged request at `index`.
fn body_of(log: &Log, index: usize) -> serde_json::Value {
    let request = log.lock().unwrap()[index].clone();
    let body = request.split_once("\r\n\r\n").map(|x| x.1).unwrap_or("");
    serde_json::from_str(body).unwrap()
}

fn gl(port: u16) -> GitLabIntegration {
    GitLabIntegration::new("tok", format!("http://127.0.0.1:{port}/"), "42").unwrap()
}

fn tools_of(port: u16) -> Vec<Box<dyn Tool>> {
    Box::new(gl(port)).into_tools()
}

fn issue_json(state: &str) -> serde_json::Value {
    json!({
        "id": 9001,
        "iid": 7,
        "project_id": 42,
        "title": "Crash",
        "description": "Body",
        "state": state,
        "author": {"username": "rita"},
        "labels": ["bug"],
        "assignees": null,
        "milestone": null,
        "weight": null,
        "created_at": "2024-01-02T03:04:05Z",
        "updated_at": "2024-01-03T03:04:05Z",
        "web_url": "http://gitlab.invalid/g/p/-/issues/7"
    })
}

// PlatformIntegration: create_branch

#[tokio::test]
async fn create_branch_returns_name_and_sha() {
    let (port, log) = serve(vec![(
        "/repository/branches",
        201,
        r#"{"name":"feat/x","commit":{"id":"abc123"}}"#.to_string(),
    )]);

    let branch = gl(port).create_branch("feat/x", "main").await.unwrap();

    assert_eq!(branch.name, "feat/x");
    assert_eq!(branch.sha, "abc123");
    assert_eq!(
        first_line(&log),
        "POST /api/v4/projects/42/repository/branches HTTP/1.1"
    );
    assert_eq!(body_of(&log, 0), json!({"branch": "feat/x", "ref": "main"}));
    assert!(log.lock().unwrap()[0]
        .to_lowercase()
        .contains("private-token: tok"));
}

#[tokio::test]
async fn create_branch_http_error_exact() {
    let (port, _log) = serve(vec![("/repository/branches", 400, "exists".to_string())]);

    match gl(port).create_branch("feat/x", "main").await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "GitLab API error 400: exists"),
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn create_branch_bad_json() {
    let (port, _log) = serve(vec![("/repository/branches", 201, "{}".to_string())]);

    match gl(port).create_branch("feat/x", "main").await {
        Err(AgentError::ApiError(m)) => {
            assert!(
                m.starts_with("Failed to parse GitLab response:"),
                "unexpected text: {m}"
            );
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

// PlatformIntegration: create_commit

/// The URL that GitLab returns wins: a numeric project ID is not a page (#1659).
#[tokio::test]
async fn create_commit_returns_the_url_of_the_reply() {
    let url = "https://gitlab.com/group/project/-/commit/deadbeef";
    let reply = json!({"id": "deadbeef", "web_url": url}).to_string();
    let (port, _log) = serve(vec![("/repository/commits", 201, reply)]);
    let files = [CommitFile::new("a.txt".to_string(), "hello".to_string())];

    let commit = gl(port).create_commit("main", "add", &files).await.unwrap();

    assert_eq!(commit.url, url);
}

#[tokio::test]
async fn create_commit_returns_sha_and_url() {
    let (port, log) = serve(vec![(
        "/repository/commits",
        201,
        r#"{"id":"deadbeef"}"#.to_string(),
    )]);
    let files = vec![
        CommitFile::new("a.txt".to_string(), "hello".to_string()),
        CommitFile::new("dir/b.rs".to_string(), "fn main() {}".to_string()),
    ];

    let commit = gl(port)
        .create_commit("feat/x", "add files", &files)
        .await
        .unwrap();

    assert_eq!(commit.sha, "deadbeef");
    assert_eq!(
        commit.url,
        format!("http://127.0.0.1:{port}/42/-/commit/deadbeef")
    );
    assert_eq!(
        first_line(&log),
        "POST /api/v4/projects/42/repository/commits HTTP/1.1"
    );
    assert_eq!(
        body_of(&log, 0),
        json!({
            "branch": "feat/x",
            "commit_message": "add files",
            "actions": [
                {"action": "create", "file_path": "a.txt", "content": "hello"},
                {"action": "create", "file_path": "dir/b.rs", "content": "fn main() {}"}
            ]
        })
    );
}

#[tokio::test]
async fn create_commit_with_no_files_sends_empty_actions() {
    let (port, log) = serve(vec![(
        "/repository/commits",
        201,
        r#"{"id":"cafe01"}"#.to_string(),
    )]);

    let commit = gl(port)
        .create_commit("feat/x", "empty", &[])
        .await
        .unwrap();

    assert_eq!(commit.sha, "cafe01");
    assert_eq!(body_of(&log, 0)["actions"], json!([]));
}

#[tokio::test]
async fn create_commit_http_error_exact() {
    let (port, _log) = serve(vec![("/repository/commits", 500, "boom".to_string())]);

    match gl(port).create_commit("feat/x", "m", &[]).await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "GitLab API error 500: boom"),
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn create_commit_connection_refused() {
    match gl(1).create_commit("b", "m", &[]).await {
        Err(AgentError::HttpError(m)) => {
            assert!(
                m.starts_with("GitLab API request failed:"),
                "unexpected text: {m}"
            );
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

// PlatformIntegration: create_pull_request

#[tokio::test]
async fn create_pull_request_maps_merge_request() {
    let (port, log) = serve(vec![(
        "/merge_requests",
        201,
        r#"{"id":777,"iid":12,"web_url":"http://gitlab.invalid/g/p/-/merge_requests/12"}"#
            .to_string(),
    )]);
    let params = PullRequestParams::new(
        "T".to_string(),
        "B".to_string(),
        "feat/x".to_string(),
        "main".to_string(),
    );

    let pr = gl(port).create_pull_request(&params).await.unwrap();

    assert_eq!(pr.id, "777");
    assert_eq!(pr.number, 12);
    assert_eq!(pr.url, "http://gitlab.invalid/g/p/-/merge_requests/12");
    assert_eq!(
        first_line(&log),
        "POST /api/v4/projects/42/merge_requests HTTP/1.1"
    );
    assert_eq!(
        body_of(&log, 0),
        json!({
            "title": "T",
            "description": "B",
            "source_branch": "feat/x",
            "target_branch": "main"
        })
    );
}

#[tokio::test]
async fn create_pull_request_http_error_exact() {
    let (port, _log) = serve(vec![("/merge_requests", 409, "conflict".to_string())]);
    let params = PullRequestParams::new(
        "T".to_string(),
        "B".to_string(),
        "feat/x".to_string(),
        "main".to_string(),
    );

    match gl(port).create_pull_request(&params).await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "GitLab API error 409: conflict"),
        other => panic!("unexpected result: {other:?}"),
    }
}

// into_tools and the two tools

#[test]
fn into_tools_names_and_metadata() {
    let tools = tools_of(1);

    let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
    assert_eq!(names, vec!["gitlab_get_issue", "gitlab_list_issues"]);
    assert_eq!(
        tools[0].description(),
        "Get details of a GitLab issue including comments."
    );
    assert_eq!(
        tools[1].description(),
        "List GitLab issues with optional filters."
    );
    assert!(tools[0].is_idempotent());
    assert!(tools[1].is_idempotent());

    let get_params: Vec<(String, bool, String)> = tools[0]
        .parameters()
        .into_iter()
        .map(|p| (p.name, p.required, p.parameter_type))
        .collect();
    assert_eq!(
        get_params,
        vec![("issue_iid".to_string(), true, "string".to_string())]
    );

    let list_params: Vec<(String, bool, String)> = tools[1]
        .parameters()
        .into_iter()
        .map(|p| (p.name, p.required, p.parameter_type))
        .collect();
    assert_eq!(
        list_params,
        vec![
            ("state".to_string(), false, "string".to_string()),
            ("labels".to_string(), false, "string".to_string()),
            ("assignee".to_string(), false, "string".to_string()),
            ("search".to_string(), false, "string".to_string()),
            ("limit".to_string(), false, "integer".to_string()),
        ]
    );
}

#[tokio::test]
async fn get_issue_tool_returns_issue_json() {
    // The notes route comes first: "/issues/7/notes" also contains "/issues/7".
    let (port, _log) = serve(vec![
        ("/issues/7/notes", 200, "[]".to_string()),
        ("/issues/7", 200, issue_json("opened").to_string()),
    ]);

    let tools = tools_of(port);
    let value = tools[0].execute(json!({"issue_iid": "7"})).await.unwrap();

    assert_eq!(value["id"], "7");
    assert_eq!(value["title"], "Crash");
    assert_eq!(value["body"], "Body");
    assert_eq!(value["author"], "rita");
    assert_eq!(value["labels"], json!(["bug"]));
    assert_eq!(value["comments"], json!([]));
}

#[tokio::test]
async fn get_issue_tool_missing_argument_is_error() {
    let tools = tools_of(1);

    match tools[0].execute(json!({})).await {
        Err(AgentError::SerializationError(e)) => {
            assert!(e.to_string().contains("issue_iid"), "unexpected text: {e}");
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn get_issue_tool_api_error_propagates() {
    let (port, _log) = serve(vec![("/issues/7", 404, "nope".to_string())]);

    let tools = tools_of(port);
    match tools[0].execute(json!({"issue_iid": "7"})).await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "GitLab API error 404: nope"),
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn list_issues_tool_maps_all_arguments() {
    let list = json!([issue_json("closed")]).to_string();
    let (port, log) = serve(vec![("/issues", 200, list)]);

    let tools = tools_of(port);
    let value = tools[1]
        .execute(json!({
            "state": "closed",
            "labels": "bug, p1",
            "assignee": "al",
            "search": "crash",
            "limit": 3
        }))
        .await
        .unwrap();

    assert_eq!(value["count"], 1);
    assert_eq!(value["issues"][0]["id"], "7");
    assert_eq!(value["issues"][0]["title"], "Crash");

    let line = first_line(&log);
    let path = line.split(' ').nth(1).unwrap_or("");
    let query = path.split_once('?').map(|(_, q)| q).unwrap_or("");
    assert_eq!(
        query.split('&').collect::<Vec<_>>(),
        vec![
            "state=closed",
            "labels=bug,p1",
            "assignee_username=al",
            "search=crash",
            "per_page=3"
        ]
    );
}

#[tokio::test]
async fn list_issues_tool_open_and_unknown_state() {
    // "opened" and "open" map to the open state.
    for state in ["opened", "open"] {
        let (port, log) = serve(vec![("/issues", 200, "[]".to_string())]);

        let tools = tools_of(port);
        let value = tools[1].execute(json!({ "state": state })).await.unwrap();

        assert_eq!(value, json!({"issues": [], "count": 0}), "state {state}");
        let line = first_line(&log);
        assert!(
            line.ends_with("?state=opened HTTP/1.1"),
            "state {state}: {line}"
        );
    }
}

#[tokio::test]
async fn list_issues_tool_all_state_sends_state_all() {
    let (port, log) = serve(vec![("/issues", 200, "[]".to_string())]);

    let tools = tools_of(port);
    tools[1].execute(json!({ "state": "all" })).await.unwrap();

    let line = first_line(&log);
    assert!(line.ends_with("?state=all HTTP/1.1"), "{line}");
}

#[tokio::test]
async fn list_issues_tool_unknown_state_is_invalid_arguments() {
    let tools = tools_of(1);
    let err = tools[1]
        .execute(json!({ "state": "weird" }))
        .await
        .unwrap_err();
    assert!(matches!(err, AgentError::InvalidArguments(_)), "{err:?}");
}

#[tokio::test]
async fn list_issues_tool_no_arguments() {
    let (port, log) = serve(vec![("/issues", 200, "[]".to_string())]);

    let tools = tools_of(port);
    let value = tools[1].execute(json!({})).await.unwrap();

    assert_eq!(value, json!({"issues": [], "count": 0}));
    assert_eq!(first_line(&log), "GET /api/v4/projects/42/issues HTTP/1.1");
}

#[tokio::test]
async fn list_issues_tool_wrong_argument_type_is_error() {
    let tools = tools_of(1);

    match tools[1].execute(json!({"limit": "ten"})).await {
        Err(AgentError::SerializationError(_)) => {}
        other => panic!("unexpected result: {other:?}"),
    }
}
