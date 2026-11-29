//! Coverage for the Jira sync adapter and the agent's error and reply paths.
//! Jira tests run against a local server on 127.0.0.1; agent tests use a
//! recording fake LLM. No paid API and no key.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use agent::{
    Agent, AgentError, AgentResult, CompletionRequest, CompletionResponse, IssuePriority,
    IssueProtocol, IssueStatus, JiraSyncAdapter, LLMProvider, Role, Schema, StreamResponse,
    SyncAction, SyncAdapter, ToolCall, ToolSpec,
};
use async_trait::async_trait;
use serde::Deserialize;

type Log = Arc<Mutex<Vec<String>>>;

// --- local HTTP server for Jira ---

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Reads one request: the head, then `Content-Length` body bytes.
fn read_request(stream: &mut TcpStream) -> String {
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
        }
        if let Some(head_end) = find_subslice(&data, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&data[..head_end]).to_lowercase();
            let need = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if data.len() >= head_end + 4 + need {
                break;
            }
        }
    }
    String::from_utf8_lossy(&data).into_owned()
}

/// Starts a server on 127.0.0.1 that answers every request with `status`
/// and `body`, and records each request it gets.
fn serve(status: u16, body: &str) -> (u16, Log) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let log_for_thread = log.clone();
    let body = body.to_string();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let request = read_request(&mut stream);
            log_for_thread.lock().unwrap().push(request);
            let response = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, log)
}

/// All recorded requests, lower-cased, joined into one string.
fn lc(log: &Log) -> String {
    log.lock().unwrap().join("\n").to_lowercase()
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

/// A Jira issue JSON body. `description` is raw JSON; `labels` is either
/// empty or a full `,"labels":[...]` member.
fn pull_body(status: &str, description: &str, labels: &str) -> String {
    format!(
        r#"{{"key":"PROJ-7","fields":{{"summary":"S","description":{description},"status":{{"name":"{status}"}}{labels}}}}}"#
    )
}

// --- Jira: push_issue ---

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

    let seen = lc(&log);
    assert!(seen.contains("post /rest/api/3/issue http/1.1"));
    assert!(seen.contains(&"authorization: basic amlyYS11c2VyOnRvaw==".to_lowercase()));

    let raw = log.lock().unwrap().join("\n");
    assert!(raw.contains(r#""summary":"T""#));
    assert!(raw.contains(r#""key":"PROJ""#));
    assert!(raw.contains(r#""name":"Story""#));
    assert!(raw.contains(r#""text":"D""#));
}

#[tokio::test]
async fn jira_push_issue_http_error_exact() {
    let (port, _log) = serve(400, r#"{"errors":1}"#);

    let err = jira(port)
        .push_issue(&IssueProtocol::new("1", "T"))
        .await
        .err()
        .unwrap();
    match err {
        AgentError::ApiError(m) => assert_eq!(
            m,
            format!("Jira 400 http://127.0.0.1:{port}/rest/api/3/issue: {{\"errors\":1}}")
        ),
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[tokio::test]
async fn jira_push_issue_parse_and_connect_errors() {
    let (port, _log) = serve(201, "[]");
    let err = jira(port)
        .push_issue(&IssueProtocol::new("1", "T"))
        .await
        .err()
        .unwrap();
    assert!(
        matches!(&err, AgentError::ApiError(m) if m.starts_with("Jira parse error:")),
        "got {err:?}"
    );

    // Nothing listens on port 1: the connection is refused.
    let err = jira(1)
        .push_issue(&IssueProtocol::new("1", "T"))
        .await
        .err()
        .unwrap();
    assert!(matches!(err, AgentError::HttpError(_)), "got {err:?}");
}

// --- Jira: pull_issue ---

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

    let seen = lc(&log);
    assert!(seen.contains("get /rest/api/3/issue/proj-7 http/1.1"));
    assert!(seen.contains("accept: application/json"));
}

#[tokio::test]
async fn jira_pull_issue_status_mapping_and_defaults() {
    let cases = [
        ("Done", IssueStatus::Resolved),
        ("Closed", IssueStatus::Resolved),
        ("Resolved", IssueStatus::Resolved),
        ("In Progress", IssueStatus::InProgress),
        ("To Do", IssueStatus::Open),
    ];
    for (name, want) in cases {
        let (port, _log) = serve(200, &pull_body(name, "null", ""));
        let issue = jira(port).pull_issue("PROJ-7").await.unwrap();
        assert_eq!(issue.status, want, "status {name}");
    }

    // A null description and no labels key give an empty description and no labels.
    let (port, _log) = serve(200, &pull_body("To Do", "null", ""));
    let issue = jira(port).pull_issue("PROJ-7").await.unwrap();
    assert_eq!(issue.description, "");
    assert!(issue.labels.is_empty());

    // A description object with no content gives an empty description.
    let (port, _log) = serve(200, &pull_body("To Do", "{}", ""));
    let issue = jira(port).pull_issue("PROJ-7").await.unwrap();
    assert_eq!(issue.description, "");
}

#[tokio::test]
async fn jira_pull_issue_error_paths() {
    let (port, _log) = serve(404, "nf");
    let err = jira(port).pull_issue("PROJ-9").await.err().unwrap();
    match err {
        AgentError::ApiError(m) => assert_eq!(
            m,
            format!("Jira 404 http://127.0.0.1:{port}/rest/api/3/issue/PROJ-9: nf")
        ),
        other => panic!("expected ApiError, got {other:?}"),
    }

    let (port, _log) = serve(200, "[]");
    let err = jira(port).pull_issue("PROJ-9").await.err().unwrap();
    assert!(
        matches!(&err, AgentError::ApiError(m) if m.starts_with("Jira parse error:")),
        "got {err:?}"
    );

    let err = jira(1).pull_issue("PROJ-9").await.err().unwrap();
    assert!(matches!(err, AgentError::HttpError(_)), "got {err:?}");
}

// --- Agent: fake LLM ---

/// Replies in order, and records every request the agent sends.
#[derive(Clone)]
struct RecordingProvider {
    replies: Arc<Mutex<Vec<CompletionResponse>>>,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

#[async_trait]
impl LLMProvider for RecordingProvider {
    fn provider_name(&self) -> &str {
        "recording"
    }
    fn supported_models(&self) -> Vec<String> {
        vec!["test-model".into()]
    }
    async fn complete(&self, req: CompletionRequest) -> AgentResult<CompletionResponse> {
        self.requests.lock().unwrap().push(req);
        let mut q = self.replies.lock().unwrap();
        if q.is_empty() {
            return Err(AgentError::LLMError("no scripted reply left".into()));
        }
        Ok(q.remove(0))
    }
    async fn complete_stream(&self, _req: CompletionRequest) -> AgentResult<StreamResponse> {
        Err(AgentError::NotSupported("stream".into()))
    }
    fn validate_model(&self, _model: &str) -> AgentResult<()> {
        Ok(())
    }
}

fn provider(
    replies: Vec<CompletionResponse>,
) -> (Arc<RecordingProvider>, Arc<Mutex<Vec<CompletionRequest>>>) {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let provider = Arc::new(RecordingProvider {
        replies: Arc::new(Mutex::new(replies)),
        requests: requests.clone(),
    });
    (provider, requests)
}

fn reply(content: &str) -> CompletionResponse {
    CompletionResponse {
        content: content.to_string(),
        tool_calls: None,
        finish_reason: "stop".into(),
        usage: Default::default(),
        model: "test-model".into(),
        metadata: Default::default(),
    }
}

fn reply_with_tool(name: &str, args: serde_json::Value, id: &str) -> CompletionResponse {
    CompletionResponse {
        content: String::new(),
        tool_calls: Some(vec![ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: args,
        }]),
        finish_reason: "tool_use".into(),
        usage: Default::default(),
        model: "test-model".into(),
        metadata: Default::default(),
    }
}

/// The raw content of the tool message with `call_id` in a recorded request.
fn tool_content(req: &CompletionRequest, call_id: &str) -> String {
    req.messages
        .iter()
        .find(|m| m.role == Role::Tool && m.tool_call_id.as_deref() == Some(call_id))
        .unwrap_or_else(|| panic!("no tool message for {call_id}"))
        .content
        .clone()
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct WeatherReport {
    city: String,
    temp_c: i32,
}

fn weather_schema() -> Schema {
    Schema::object()
        .field("city", Schema::string())
        .field("temp_c", Schema::integer())
        .required(&["city", "temp_c"])
        .build()
}

// --- Agent: error and reply paths ---

#[tokio::test]
async fn agent_unknown_tool_goes_back_to_model_as_error() {
    let (provider, requests) = provider(vec![
        reply_with_tool("nope", serde_json::json!({}), "c1"),
        reply("done"),
    ]);

    let agent: Agent<(), String> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .max_turns(5)
        .build()
        .unwrap();

    assert_eq!(agent.run("go").await.unwrap(), "done");

    let requests = requests.lock().unwrap();
    let content = tool_content(&requests[1], "c1");
    let value: serde_json::Value = serde_json::from_str(&content).unwrap();
    assert_eq!(value, serde_json::json!({"error": "Tool not found: nope"}));
}

#[test]
fn agent_build_names_each_missing_part() {
    let err = Agent::<(), String>::builder().build().err().unwrap();
    assert!(
        matches!(&err, AgentError::ConfigError(m) if m == "Agent: provider missing"),
        "got {err:?}"
    );

    let (p, _) = provider(vec![]);
    let err = Agent::<(), String>::builder()
        .provider(p)
        .build()
        .err()
        .unwrap();
    assert!(
        matches!(&err, AgentError::ConfigError(m) if m == "Agent: model missing"),
        "got {err:?}"
    );

    let (p, _) = provider(vec![]);
    let err = Agent::<(), String>::builder()
        .provider(p)
        .model("m")
        .build()
        .err()
        .unwrap();
    assert!(
        matches!(&err, AgentError::ConfigError(m) if m == "Agent: deps missing"),
        "got {err:?}"
    );
}

#[tokio::test]
async fn agent_static_system_prompt_comes_first() {
    let (provider, requests) = provider(vec![reply("ok")]);

    let agent: Agent<(), String> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .system_prompt("be brief")
        .build()
        .unwrap();

    assert_eq!(agent.run("hi").await.unwrap(), "ok");

    let requests = requests.lock().unwrap();
    let messages = &requests[0].messages;
    assert!(messages[0].role == Role::System);
    assert_eq!(messages[0].content, "be brief");
    assert!(messages[1].role == Role::User);
    assert_eq!(messages[1].content, "hi");
}

#[tokio::test]
async fn agent_empty_reply_is_malformed_when_no_retry_budget() {
    let (provider, _requests) = provider(vec![reply("  ")]);

    let agent: Agent<(), String> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .max_revisions(0)
        .build()
        .unwrap();

    let err = agent.run("x").await.err().unwrap();
    assert!(
        matches!(&err, AgentError::MalformedLLMResponse(m) if m == "empty final reply"),
        "got {err:?}"
    );
}

#[tokio::test]
async fn agent_non_json_reply_for_typed_output_is_malformed() {
    let (provider, _requests) = provider(vec![reply("not json")]);

    let agent: Agent<(), WeatherReport> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .max_revisions(0)
        .build()
        .unwrap();

    let err = agent.run("x").await.err().unwrap();
    assert!(
        matches!(&err, AgentError::MalformedLLMResponse(m) if m.starts_with("final reply is not valid JSON:")),
        "got {err:?}"
    );
}

#[tokio::test]
async fn agent_wrong_shape_for_typed_output_fails_deserialize() {
    let (provider, _requests) = provider(vec![reply(r#"{"city":"Oslo"}"#)]);

    let agent: Agent<(), WeatherReport> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .max_revisions(0)
        .build()
        .unwrap();

    let err = agent.run("x").await.err().unwrap();
    assert!(
        matches!(&err, AgentError::ValidationFailed(m) if m.starts_with("structured output failed to deserialize into target type:")),
        "got {err:?}"
    );
}

#[tokio::test]
async fn agent_schema_violation_without_retry_budget_returns_validation_error() {
    let (provider, _requests) = provider(vec![reply(r#"{"city":1,"temp_c":"x"}"#)]);

    let agent: Agent<(), WeatherReport> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .output_schema(weather_schema())
        .max_revisions(0)
        .build()
        .unwrap();

    let err = agent.run("x").await.err().unwrap();
    assert!(
        matches!(err, AgentError::ValidationFailed(_)),
        "got {err:?}"
    );
}

#[tokio::test]
async fn agent_tool_result_is_the_json_text_of_the_handler_value() {
    let echo = ToolSpec::new(
        "echo",
        "d",
        serde_json::json!({"type": "object"}),
        |_: (), _args: serde_json::Value| async move {
            Ok::<serde_json::Value, AgentError>(serde_json::json!({"a": [1, "x"]}))
        },
    );
    let (provider, requests) = provider(vec![
        reply_with_tool("echo", serde_json::json!({}), "c1"),
        reply("done"),
    ]);

    let agent: Agent<(), String> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .tool(echo)
        .build()
        .unwrap();

    assert_eq!(agent.run("go").await.unwrap(), "done");

    let requests = requests.lock().unwrap();
    assert_eq!(tool_content(&requests[1], "c1"), r#"{"a":[1,"x"]}"#);
}
