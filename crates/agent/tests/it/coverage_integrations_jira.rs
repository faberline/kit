//! Integration tests that cover the get, list and tool paths of
//! `src/integrations/jira.rs`. Each test asserts an exact value or an exact
//! error text. Every request goes to a local server on 127.0.0.1.

use agent::{AgentError, IssueFilter, IssueState, JiraIntegration, PlatformIntegration, Tool};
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

fn jira(port: u16, project: Option<&str>) -> JiraIntegration {
    JiraIntegration::new(
        format!("http://127.0.0.1:{port}/"),
        "tester",
        "tok",
        project.map(String::from),
    )
    .unwrap()
}

fn issue_json(key: &str, category: &str) -> serde_json::Value {
    json!({
        "id": "10001",
        "key": key,
        "fields": {
            "summary": "Sum",
            "description": {
                "type": "doc",
                "content": [{
                    "type": "paragraph",
                    "content": [{"type": "text", "text": "Body text"}]
                }]
            },
            "status": {"name": "S", "statusCategory": {"name": category}},
            "issuetype": {"name": "Bug"},
            "priority": {"name": "High"},
            "project": {"key": "PRJ"},
            "labels": ["l1", "l2"],
            "reporter": {"displayName": "Rita"},
            "assignee": {"displayName": "Al"},
            "created": "2024-01-02T03:04:05.000+0000",
            "updated": "2024-01-03T03:04:05.000+0000"
        }
    })
}

fn comments_json() -> serde_json::Value {
    json!({
        "comments": [{
            "id": "c1",
            "author": {"displayName": "Cy"},
            "body": {
                "type": "doc",
                "content": [{
                    "type": "paragraph",
                    "content": [{"type": "text", "text": "Hi"}]
                }]
            },
            "created": "2024-02-01T00:00:00.000+0000"
        }]
    })
}

fn search_json(issues: serde_json::Value) -> String {
    json!({"issues": issues, "isLast": true}).to_string()
}

// PlatformIntegration

#[tokio::test]
async fn name_is_jira() {
    assert_eq!(jira(1, None).name(), "jira");
}

#[tokio::test]
async fn get_issue_maps_all_fields() {
    let (port, log) = serve(vec![
        (
            "/rest/api/3/issue/PRJ-1/comment",
            200,
            comments_json().to_string(),
        ),
        (
            "/rest/api/3/issue/PRJ-1",
            200,
            issue_json("PRJ-1", "In Progress").to_string(),
        ),
    ]);

    let issue = jira(port, None).get_issue("PRJ-1").await.unwrap();

    assert_eq!(issue.id, "PRJ-1");
    assert_eq!(issue.title, "Sum");
    assert_eq!(issue.body, "Body text");
    assert_eq!(issue.state, IssueState::InProgress);
    assert_eq!(issue.author, "Rita");
    assert_eq!(issue.labels, vec!["l1", "l2"]);
    assert_eq!(issue.assignees, vec!["Al"]);
    assert_eq!(issue.url, format!("http://127.0.0.1:{port}/browse/PRJ-1"));
    assert_eq!(issue.comments.len(), 1);
    assert_eq!(issue.comments[0].id, "c1");
    assert_eq!(issue.comments[0].author, "Cy");
    assert_eq!(issue.comments[0].body, "Hi");
    assert_eq!(
        issue.metadata["jira"],
        json!({
            "id": "10001",
            "key": "PRJ-1",
            "type": "Bug",
            "priority": "High",
            "project": "PRJ"
        })
    );

    let lines = decoded(&log);
    assert_eq!(
        lines[0],
        "GET /rest/api/3/issue/PRJ-1?expand=renderedFields HTTP/1.1"
    );
    let raw = log.lock().unwrap();
    assert!(raw[0].contains("Basic dGVzdGVyOnRvaw=="));
}

#[tokio::test]
async fn get_issue_without_optional_fields() {
    let mut issue = issue_json("PRJ-3", "Done");
    issue["fields"]["description"] = json!(null);
    issue["fields"]["priority"] = json!(null);
    issue["fields"]["reporter"] = json!(null);
    issue["fields"]["assignee"] = json!(null);
    let (port, _log) = serve(vec![
        (
            "/rest/api/3/issue/PRJ-3/comment",
            200,
            json!({"comments": []}).to_string(),
        ),
        ("/rest/api/3/issue/PRJ-3", 200, issue.to_string()),
    ]);

    let result = jira(port, None).get_issue("PRJ-3").await.unwrap();

    assert_eq!(result.body, "");
    assert_eq!(result.author, "");
    assert!(result.assignees.is_empty());
    assert_eq!(result.state, IssueState::Closed);
    assert!(result.comments.is_empty());
    assert!(result.metadata["jira"]["priority"].is_null());
}

#[tokio::test]
async fn get_issue_http_error_exact() {
    let (port, _log) = serve(vec![(
        "/rest/api/3/issue/PRJ-9",
        404,
        "{\"errorMessages\":[\"nope\"]}".to_string(),
    )]);

    match jira(port, None).get_issue("PRJ-9").await {
        Err(AgentError::ApiError(m)) => {
            assert_eq!(m, "Jira API error 404: {\"errorMessages\":[\"nope\"]}")
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn get_issue_bad_json() {
    let (port, _log) = serve(vec![("/rest/api/3/issue/PRJ-8", 200, "[]".to_string())]);

    match jira(port, None).get_issue("PRJ-8").await {
        Err(AgentError::ApiError(m)) => {
            assert!(m.starts_with("Failed to parse Jira response:"), "{m}")
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn get_issue_connection_refused() {
    match jira(1, None).get_issue("PRJ-1").await {
        Err(AgentError::HttpError(m)) => {
            assert!(m.starts_with("Jira API request failed:"), "{m}")
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn get_issue_comments_error_propagates() {
    let (port, _log) = serve(vec![
        ("/rest/api/3/issue/PRJ-5/comment", 500, "boom".to_string()),
        (
            "/rest/api/3/issue/PRJ-5",
            200,
            issue_json("PRJ-5", "To Do").to_string(),
        ),
    ]);

    match jira(port, None).get_issue("PRJ-5").await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "Jira API error 500: boom"),
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn get_comments_maps_fields() {
    let (port, _log) = serve(vec![(
        "/rest/api/3/issue/PRJ-1/comment",
        200,
        comments_json().to_string(),
    )]);

    let comments = jira(port, None).get_comments("PRJ-1").await.unwrap();

    assert_eq!(comments.len(), 1);
    assert_eq!(comments[0].id, "c1");
    assert_eq!(comments[0].author, "Cy");
    assert_eq!(comments[0].body, "Hi");
    assert_eq!(
        comments[0].created_at,
        time::OffsetDateTime::parse(
            "2024-02-01T00:00:00Z",
            &time::format_description::well_known::Rfc3339
        )
        .unwrap()
    );

    // No route: the server answers 404 with `{}`.
    let (empty_port, _log) = serve(vec![]);
    match jira(empty_port, None).get_comments("PRJ-1").await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "Jira API error 404: {}"),
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn list_issues_builds_jql_from_every_filter() {
    let (port, log) = serve(vec![(
        "/rest/api/3/search/jql",
        200,
        search_json(json!([issue_json("PRJ-2", "To Do")])),
    )]);
    let filter = IssueFilter::new()
        .with_state(IssueState::Open)
        .with_labels(vec!["a".to_string(), "b".to_string()])
        .with_assignee("zed")
        .with_query("crash")
        .with_limit(500);

    let issues = jira(port, Some("PRJ")).list_issues(&filter).await.unwrap();

    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].id, "PRJ-2");
    assert_eq!(issues[0].title, "Sum");
    assert_eq!(issues[0].state, IssueState::Open);
    assert_eq!(issues[0].labels, vec!["l1", "l2"]);
    assert_eq!(
        issues[0].url,
        format!("http://127.0.0.1:{port}/browse/PRJ-2")
    );

    let line = &decoded(&log)[0];
    assert!(
        line.contains("jql=project = \"PRJ\" AND statusCategory = \"To Do\" AND labels = \"a\" AND labels = \"b\" AND assignee = \"zed\" AND text ~ \"crash\" ORDER BY created DESC"),
        "{line}"
    );
    assert!(line.contains("maxResults=100"), "{line}");
    assert!(
        line.contains("&fields=summary,status,labels,created "),
        "{line}"
    );
}

#[tokio::test]
async fn list_issues_empty_filter_default_limit() {
    let (port, log) = serve(vec![(
        "/rest/api/3/search/jql",
        200,
        search_json(json!([])),
    )]);

    let issues = jira(port, None)
        .list_issues(&IssueFilter::new())
        .await
        .unwrap();

    assert!(issues.is_empty());
    let line = &decoded(&log)[0];
    assert!(
        line.contains("jql=created >= \"1970-01-01\" ORDER BY created DESC&"),
        "{line}"
    );
    assert!(line.contains("maxResults=50"), "{line}");
}

#[tokio::test]
async fn list_issues_state_mapping() {
    let (port, log) = serve(vec![(
        "/rest/api/3/search/jql",
        200,
        search_json(json!([])),
    )]);
    let client = jira(port, None);

    client
        .list_issues(&IssueFilter::new().with_state(IssueState::InProgress))
        .await
        .unwrap();
    client
        .list_issues(&IssueFilter::new().with_state(IssueState::Closed))
        .await
        .unwrap();

    let lines = decoded(&log);
    assert!(
        lines[0].contains("statusCategory = \"In Progress\""),
        "{}",
        lines[0]
    );
    assert!(
        lines[1].contains("statusCategory = \"Done\""),
        "{}",
        lines[1]
    );
    assert_eq!(lines.len(), 2);
}

#[tokio::test]
async fn list_issues_state_without_a_status_category_is_not_supported() {
    let (port, log) = serve(vec![(
        "/rest/api/3/search/jql",
        200,
        search_json(json!([])),
    )]);
    let client = jira(port, None);

    for state in [IssueState::Resolved, IssueState::Wontfix] {
        let err = client
            .list_issues(&IssueFilter::new().with_state(state))
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::NotSupported(_)), "{err:?}");
    }
    assert!(decoded(&log).is_empty());
}

#[tokio::test]
async fn parse_state_by_category_name() {
    let no_comments = json!({"comments": []}).to_string();
    // Comment routes come first: route matching is by prefix.
    let (port, _log) = serve(vec![
        ("/rest/api/3/issue/PRJ-10/comment", 200, no_comments.clone()),
        (
            "/rest/api/3/issue/PRJ-10",
            200,
            issue_json("PRJ-10", "New").to_string(),
        ),
        ("/rest/api/3/issue/PRJ-11/comment", 200, no_comments.clone()),
        (
            "/rest/api/3/issue/PRJ-11",
            200,
            issue_json("PRJ-11", "Done").to_string(),
        ),
        ("/rest/api/3/issue/PRJ-12/comment", 200, no_comments),
        (
            "/rest/api/3/issue/PRJ-12",
            200,
            issue_json("PRJ-12", "Whatever").to_string(),
        ),
    ]);
    let client = jira(port, None);

    assert_eq!(
        client.get_issue("PRJ-10").await.unwrap().state,
        IssueState::Open
    );
    assert_eq!(
        client.get_issue("PRJ-11").await.unwrap().state,
        IssueState::Closed
    );
    assert_eq!(
        client.get_issue("PRJ-12").await.unwrap().state,
        IssueState::Open
    );
}

#[tokio::test]
async fn list_issues_error_exact() {
    let (port, _log) = serve(vec![("/rest/api/3/search/jql", 500, "boom".to_string())]);

    match jira(port, None).list_issues(&IssueFilter::new()).await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "Jira API error 500: boom"),
        other => panic!("unexpected result: {other:?}"),
    }
}

// Tools

fn tools_of(port: u16) -> Vec<Box<dyn Tool>> {
    Box::new(jira(port, None)).into_tools()
}

#[tokio::test]
async fn into_tools_names_and_metadata() {
    let tools = tools_of(1);

    let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
    assert_eq!(
        names,
        vec!["jira_get_issue", "jira_list_issues", "jira_search"]
    );

    assert_eq!(
        tools[0].description(),
        "Get details of a Jira issue including comments."
    );
    assert_eq!(
        tools[1].description(),
        "List Jira issues with optional filters."
    );
    assert_eq!(
        tools[2].description(),
        "Search Jira issues using text search."
    );

    for tool in &tools {
        assert!(tool.is_idempotent());
    }

    let get_params: Vec<(String, bool)> = tools[0]
        .parameters()
        .into_iter()
        .map(|p| (p.name, p.required))
        .collect();
    assert_eq!(get_params, vec![("issue_key".to_string(), true)]);

    let list_params: Vec<(String, bool)> = tools[1]
        .parameters()
        .into_iter()
        .map(|p| (p.name, p.required))
        .collect();
    assert_eq!(
        list_params,
        vec![
            ("status".to_string(), false),
            ("labels".to_string(), false),
            ("assignee".to_string(), false),
            ("limit".to_string(), false),
        ]
    );

    let search_params: Vec<(String, bool)> = tools[2]
        .parameters()
        .into_iter()
        .map(|p| (p.name, p.required))
        .collect();
    assert_eq!(
        search_params,
        vec![("query".to_string(), true), ("limit".to_string(), false)]
    );
}

#[tokio::test]
async fn tool_get_issue_executes() {
    let (port, _log) = serve(vec![
        (
            "/rest/api/3/issue/PRJ-1/comment",
            200,
            comments_json().to_string(),
        ),
        (
            "/rest/api/3/issue/PRJ-1",
            200,
            issue_json("PRJ-1", "In Progress").to_string(),
        ),
    ]);
    let tools = tools_of(port);

    let value = tools[0]
        .execute(json!({"issue_key": "PRJ-1"}))
        .await
        .unwrap();
    assert_eq!(value["id"], "PRJ-1");
    assert_eq!(value["title"], "Sum");

    assert!(tools[0].execute(json!({})).await.is_err());
}

#[tokio::test]
async fn tool_list_issues_status_aliases() {
    let (port, log) = serve(vec![(
        "/rest/api/3/search/jql",
        200,
        search_json(json!([issue_json("PRJ-2", "To Do")])),
    )]);
    let tools = tools_of(port);
    let list = &tools[1];

    let mut first = None;
    for status in [
        "todo",
        "open",
        "inprogress",
        "in_progress",
        "done",
        "CLOSED",
    ] {
        let value = list.execute(json!({"status": status})).await.unwrap();
        if first.is_none() {
            first = Some(value);
        }
    }

    let lines = decoded(&log);
    let expected = [
        "To Do",
        "To Do",
        "In Progress",
        "In Progress",
        "Done",
        "Done",
    ];
    assert_eq!(lines.len(), expected.len());
    for (line, category) in lines.iter().zip(expected) {
        assert!(
            line.contains(&format!("statusCategory = \"{category}\"")),
            "{line}"
        );
    }

    let first = first.unwrap();
    assert_eq!(first["count"], 1);
    assert_eq!(first["issues"][0]["id"], "PRJ-2");
}

#[tokio::test]
async fn tool_list_issues_rejects_unknown_status() {
    let (port, log) = serve(vec![(
        "/rest/api/3/search/jql",
        200,
        search_json(json!([])),
    )]);
    let tools = tools_of(port);

    for status in ["resolved", "all", "in progress", "weird"] {
        let err = tools[1]
            .execute(json!({"status": status}))
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::InvalidArguments(_)), "{err:?}");
    }
    assert!(decoded(&log).is_empty());
}

#[tokio::test]
async fn tool_list_issues_labels_assignee_limit() {
    let (port, log) = serve(vec![(
        "/rest/api/3/search/jql",
        200,
        search_json(json!([])),
    )]);
    let tools = tools_of(port);

    tools[1]
        .execute(json!({"labels": "a, b", "assignee": "zed", "limit": 7}))
        .await
        .unwrap();

    let line = &decoded(&log)[0];
    assert!(
        line.contains("labels = \"a\" AND labels = \"b\" AND assignee = \"zed\""),
        "{line}"
    );
    assert!(line.contains("maxResults=7"), "{line}");
}

#[tokio::test]
async fn tool_search_default_and_explicit_limit() {
    let (port, log) = serve(vec![(
        "/rest/api/3/search/jql",
        200,
        search_json(json!([issue_json("PRJ-4", "To Do")])),
    )]);
    let tools = tools_of(port);
    let search = &tools[2];

    let value = search.execute(json!({"query": "q"})).await.unwrap();
    assert_eq!(value["query"], "q");
    assert_eq!(value["count"], 1);

    search
        .execute(json!({"query": "q", "limit": 3}))
        .await
        .unwrap();

    let lines = decoded(&log);
    assert!(lines[0].contains("maxResults=20"), "{}", lines[0]);
    assert!(lines[0].contains("text ~ \"q\""), "{}", lines[0]);
    assert!(lines[1].contains("maxResults=3"), "{}", lines[1]);

    assert!(search.execute(json!({})).await.is_err());
}

#[tokio::test]
async fn tool_error_propagates() {
    let (port, _log) = serve(vec![("/rest/api/3/search/jql", 500, "boom".to_string())]);
    let tools = tools_of(port);

    match tools[2].execute(json!({"query": "q"})).await {
        Err(AgentError::ApiError(m)) => assert_eq!(m, "Jira API error 500: boom"),
        other => panic!("unexpected result: {other:?}"),
    }
}

/// The search gives only the fields that the request names (#1652).
#[tokio::test]
async fn list_issues_reads_an_issue_with_only_the_requested_fields() {
    let issue = json!({
        "id": "10002",
        "key": "PRJ-5",
        "fields": {
            "summary": "Sum",
            // An account in a different language: only the key is fixed.
            "status": {"name": "完成", "statusCategory": {"key": "done", "name": "完成"}},
            "labels": [],
            "created": "2021-01-17T12:34:00.000+0000"
        }
    });
    let (port, _log) = serve(vec![(
        "/rest/api/3/search/jql",
        200,
        search_json(json!([issue])),
    )]);

    let issues = jira(port, None)
        .list_issues(&IssueFilter::new())
        .await
        .unwrap();

    assert_eq!(issues[0].state, IssueState::Closed);
    assert_eq!(issues[0].created_at.unix_timestamp(), 1_610_886_840);
}

fn comment_page(count: usize, total: usize) -> String {
    let comment = json!({
        "id": "c",
        "body": {"type": "doc", "content": []},
        "created": "2024-02-01T00:00:00.000+0000"
    });
    json!({"comments": vec![comment; count], "total": total}).to_string()
}

/// Before, only the first page was read (#1652).
#[tokio::test]
async fn get_comments_reads_each_page() {
    let (port, log) = serve(vec![
        ("startAt=0&", 200, comment_page(100, 130)),
        ("startAt=100&", 200, comment_page(30, 130)),
    ]);

    let comments = jira(port, None).get_comments("PRJ-1").await.unwrap();

    assert_eq!(comments.len(), 130);
    // A comment of an account that no longer exists has no author.
    assert_eq!(comments[0].author, "");
    assert_eq!(decoded(&log).len(), 2);
}

#[tokio::test]
async fn get_comments_stops_at_an_empty_page_and_at_the_limit() {
    let (port, log) = serve(vec![
        ("startAt=0&", 200, comment_page(1, 9)),
        ("startAt=1&", 200, comment_page(0, 9)),
    ]);
    let comments = jira(port, None).get_comments("PRJ-1").await.unwrap();
    assert_eq!(comments.len(), 1);
    assert_eq!(decoded(&log).len(), 2);

    let (port, log) = serve(vec![("startAt=", 200, comment_page(1, 999))]);
    match jira(port, None).get_comments("PRJ-1").await {
        Err(AgentError::ApiError(m)) => {
            assert_eq!(m, "the issue has more than 10000 comments");
        }
        other => panic!("unexpected result: {other:?}"),
    }
    assert_eq!(decoded(&log).len(), 100);
}
