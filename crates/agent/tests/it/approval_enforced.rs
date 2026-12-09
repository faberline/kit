//! `approval_required` is enforced (#590): the agent loop and `ToolExecutor`
//! do not run a tool that needs approval unless an `Approver` allows the call.

use std::path::Path;
use std::sync::{Arc, Mutex};

use agent::tools::{
    BashTool, EditFileTool, GlobTool, GrepTool, ReadFileTool, Tool, ToolExecutor, ToolRegistry,
    WebFetchTool, WriteFileTool,
};
use agent::{
    Agent, AgentError, AgentResult, ApprovalRequest, ApprovalResponse, Approver, CompletionRequest,
    CompletionResponse, LLMProvider, Role, SecurityPolicy, StreamResponse, ToolCall, ToolSpec,
};
use async_trait::async_trait;
use serde_json::json;

/// Replies in order, and records every request the agent sends.
struct Scripted {
    replies: Mutex<Vec<CompletionResponse>>,
    requests: Mutex<Vec<CompletionRequest>>,
}

#[async_trait]
impl LLMProvider for Scripted {
    fn provider_name(&self) -> &str {
        "scripted"
    }
    fn supported_models(&self) -> Vec<String> {
        vec!["m".into()]
    }
    async fn complete(&self, req: CompletionRequest) -> AgentResult<CompletionResponse> {
        self.requests.lock().unwrap().push(req);
        Ok(self.replies.lock().unwrap().remove(0))
    }
    async fn complete_stream(&self, _req: CompletionRequest) -> AgentResult<StreamResponse> {
        Err(AgentError::NotSupported("stream".into()))
    }
}

fn response(content: &str, tool_calls: Option<Vec<ToolCall>>) -> CompletionResponse {
    CompletionResponse {
        content: content.to_string(),
        tool_calls,
        finish_reason: "stop".into(),
        usage: Default::default(),
        model: "m".into(),
        metadata: Default::default(),
    }
}

/// A provider that calls `tool` once with `args`, then replies "done".
fn one_call(tool: &str, args: serde_json::Value) -> Arc<Scripted> {
    Arc::new(Scripted {
        replies: Mutex::new(vec![
            response(
                "",
                Some(vec![ToolCall {
                    id: "c1".into(),
                    name: tool.into(),
                    arguments: args,
                }]),
            ),
            response("done", None),
        ]),
        requests: Mutex::new(Vec::new()),
    })
}

/// The text of the tool result that the agent sent back to the model.
fn tool_result(provider: &Scripted) -> String {
    let requests = provider.requests.lock().unwrap();
    let last = requests.last().expect("a second request");
    let msg = last
        .messages
        .iter()
        .find(|m| m.role == Role::Tool)
        .expect("a tool message");
    msg.content.clone()
}

/// Gives the scripted answers in order and records each request.
struct Recorder {
    answers: Mutex<Vec<ApprovalResponse>>,
    seen: Mutex<Vec<ApprovalRequest>>,
}

impl Recorder {
    fn new(answers: Vec<ApprovalResponse>) -> Arc<Self> {
        Arc::new(Self {
            answers: Mutex::new(answers),
            seen: Mutex::new(Vec::new()),
        })
    }
}

#[async_trait]
impl Approver for Recorder {
    async fn approve(&self, request: ApprovalRequest) -> ApprovalResponse {
        self.seen.lock().unwrap().push(request);
        self.answers.lock().unwrap().remove(0)
    }
}

fn tempdir() -> tempfile::TempDir {
    if cfg!(unix) {
        tempfile::tempdir_in("/tmp").unwrap()
    } else {
        tempfile::tempdir().unwrap()
    }
}

/// A policy that allows `dir` and keeps the default `approval_required` list.
fn policy(dir: &Path) -> Arc<SecurityPolicy> {
    Arc::new(
        SecurityPolicy::builder()
            .with_allowed_paths(vec![dir.to_path_buf()])
            .build(),
    )
}

/// Run an agent that has `write_file` and calls it once for `target`.
async fn run_write(target: &Path, approver: Option<Arc<Recorder>>) -> (String, Arc<Scripted>) {
    let dir = target.parent().unwrap();
    let provider = one_call(
        "write_file",
        json!({"file_path": target.to_string_lossy(), "content": "from model"}),
    );
    let mut builder = Agent::<(), String>::builder()
        .provider(provider.clone())
        .model("m")
        .deps(())
        .tool_impl(Arc::new(WriteFileTool::new().with_policy(policy(dir))));
    if let Some(a) = approver {
        builder = builder.approver(a);
    }
    let out = builder.build().unwrap().run("go").await.unwrap();
    (out, provider)
}

#[tokio::test]
async fn agent_without_approver_refuses_write_file() {
    let dir = tempdir();
    let target = dir.path().join("out.txt");

    let (out, provider) = run_write(&target, None).await;

    assert_eq!(out, "done");
    assert!(!target.exists(), "the tool must not run");
    assert_eq!(
        tool_result(&provider),
        r#"{"error":"Tool requires approval: write_file"}"#
    );
}

#[tokio::test]
async fn agent_runs_write_file_when_approved() {
    let dir = tempdir();
    let target = dir.path().join("out.txt");
    let approver = Recorder::new(vec![ApprovalResponse::Approved]);

    let (out, _) = run_write(&target, Some(approver.clone())).await;

    assert_eq!(out, "done");
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "from model");
    let seen = approver.seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].tool_name, "write_file");
    assert_eq!(
        seen[0].arguments,
        json!({"file_path": target.to_string_lossy(), "content": "from model"})
    );
    assert_eq!(seen[0].description, WriteFileTool::new().description());
    assert!(seen[0].risks.is_empty());
}

#[tokio::test]
async fn agent_runs_write_file_on_always_approve() {
    let dir = tempdir();
    let target = dir.path().join("out.txt");
    let approver = Recorder::new(vec![ApprovalResponse::AlwaysApprove]);

    run_write(&target, Some(approver)).await;

    assert_eq!(std::fs::read_to_string(&target).unwrap(), "from model");
}

#[tokio::test]
async fn agent_runs_write_file_with_modified_arguments() {
    let dir = tempdir();
    let target = dir.path().join("out.txt");
    let approver = Recorder::new(vec![ApprovalResponse::ApprovedWithModifications {
        modifications: json!({"file_path": target.to_string_lossy(), "content": "from user"}),
    }]);

    run_write(&target, Some(approver)).await;

    assert_eq!(std::fs::read_to_string(&target).unwrap(), "from user");
}

#[tokio::test]
async fn agent_does_not_run_write_file_when_denied_with_reason() {
    let dir = tempdir();
    let target = dir.path().join("out.txt");
    let approver = Recorder::new(vec![ApprovalResponse::Denied {
        reason: Some("not now".into()),
    }]);

    let (_, provider) = run_write(&target, Some(approver)).await;

    assert!(!target.exists());
    assert_eq!(
        tool_result(&provider),
        r#"{"error":"Approval denied by user: write_file: not now"}"#
    );
}

#[tokio::test]
async fn agent_does_not_run_write_file_when_denied() {
    for answer in [
        ApprovalResponse::Denied { reason: None },
        ApprovalResponse::AlwaysDeny,
    ] {
        let dir = tempdir();
        let target = dir.path().join("out.txt");

        let (_, provider) = run_write(&target, Some(Recorder::new(vec![answer]))).await;

        assert!(!target.exists());
        assert_eq!(
            tool_result(&provider),
            r#"{"error":"Approval denied by user: write_file"}"#
        );
    }
}

/// A `ToolSpec` that counts its calls.
fn counting_spec(calls: Arc<Mutex<u32>>) -> ToolSpec<()> {
    ToolSpec::new(
        "count",
        "Count calls",
        json!({"type": "object"}),
        move |_, _| {
            let calls = calls.clone();
            async move {
                *calls.lock().unwrap() += 1;
                Ok(json!("counted"))
            }
        },
    )
}

#[tokio::test]
async fn tool_spec_new_needs_no_approval() {
    let calls = Arc::new(Mutex::new(0));
    let spec = counting_spec(calls.clone());
    assert!(!spec.requires_approval);
    let approver = Recorder::new(vec![]);
    let provider = one_call("count", json!({}));

    Agent::<(), String>::builder()
        .provider(provider.clone())
        .model("m")
        .deps(())
        .tool(spec)
        .approver(approver.clone())
        .build()
        .unwrap()
        .run("go")
        .await
        .unwrap();

    assert_eq!(*calls.lock().unwrap(), 1);
    assert!(approver.seen.lock().unwrap().is_empty());
    assert_eq!(tool_result(&provider), r#""counted""#);
}

#[tokio::test]
async fn tool_spec_with_requires_approval_is_refused_without_approver() {
    let calls = Arc::new(Mutex::new(0));
    let spec = counting_spec(calls.clone()).with_requires_approval(true);
    assert!(spec.requires_approval);
    let provider = one_call("count", json!({}));

    Agent::<(), String>::builder()
        .provider(provider.clone())
        .model("m")
        .deps(())
        .tool(spec)
        .build()
        .unwrap()
        .run("go")
        .await
        .unwrap();

    assert_eq!(*calls.lock().unwrap(), 0);
    assert_eq!(
        tool_result(&provider),
        r#"{"error":"Tool requires approval: count"}"#
    );
}

#[tokio::test]
async fn tool_registry_keeps_requires_approval() {
    let dir = tempdir();
    let target = dir.path().join("out.txt");
    let registry = ToolRegistry::new();
    registry
        .register(Arc::new(
            WriteFileTool::new().with_policy(policy(dir.path())),
        ))
        .unwrap();
    let provider = one_call(
        "write_file",
        json!({"file_path": target.to_string_lossy(), "content": "x"}),
    );

    Agent::<(), String>::builder()
        .provider(provider.clone())
        .model("m")
        .deps(())
        .tool_registry(&registry)
        .build()
        .unwrap()
        .run("go")
        .await
        .unwrap();

    assert!(!target.exists());
    assert_eq!(
        tool_result(&provider),
        r#"{"error":"Tool requires approval: write_file"}"#
    );
}

fn executor_with_write(dir: &Path) -> ToolExecutor {
    let registry = Arc::new(ToolRegistry::new());
    registry
        .register(Arc::new(WriteFileTool::new().with_policy(policy(dir))))
        .unwrap();
    ToolExecutor::new(registry)
}

#[tokio::test]
async fn executor_without_approver_refuses_write_file() {
    let dir = tempdir();
    let target = dir.path().join("out.txt");

    let result = executor_with_write(dir.path())
        .execute(
            "write_file",
            json!({"file_path": target.to_string_lossy(), "content": "x"}),
        )
        .await;

    assert!(
        matches!(&result, Err(AgentError::ApprovalRequired(name)) if name == "write_file"),
        "{result:?}"
    );
    assert!(!target.exists());
}

#[tokio::test]
async fn executor_asks_its_approver() {
    let dir = tempdir();
    let target = dir.path().join("out.txt");
    let args = json!({"file_path": target.to_string_lossy(), "content": "x"});
    let approver = Recorder::new(vec![
        ApprovalResponse::Denied { reason: None },
        ApprovalResponse::Approved,
    ]);
    let executor = executor_with_write(dir.path()).with_approver(approver.clone());

    let denied = executor.clone().execute("write_file", args.clone()).await;
    assert!(
        matches!(&denied, Err(AgentError::ApprovalDenied(name)) if name == "write_file"),
        "{denied:?}"
    );
    assert!(!target.exists());

    executor.execute("write_file", args).await.unwrap();
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "x");
    assert_eq!(approver.seen.lock().unwrap().len(), 2);
}

#[test]
fn default_policy_marks_the_tools_that_change_state() {
    assert!(BashTool::new().requires_approval());
    assert!(WriteFileTool::new().requires_approval());
    assert!(EditFileTool::new().requires_approval());
    assert!(!ReadFileTool::new().requires_approval());
    assert!(!GlobTool::new().requires_approval());
    assert!(!GrepTool::new().requires_approval());
    assert!(!WebFetchTool::new().unwrap().requires_approval());
}

#[test]
fn permissive_policy_needs_no_approval() {
    let permissive = Arc::new(SecurityPolicy::permissive());
    assert!(!BashTool::new()
        .with_policy(permissive.clone())
        .requires_approval());
    assert!(!WriteFileTool::new()
        .with_policy(permissive.clone())
        .requires_approval());
    assert!(!EditFileTool::new()
        .with_policy(permissive)
        .requires_approval());
}

#[test]
fn custom_policy_can_mark_read_only_tools() {
    let strict = Arc::new(
        SecurityPolicy::builder()
            .with_approval_required(
                ["read_file", "glob", "grep", "web_fetch"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            )
            .build(),
    );
    assert!(ReadFileTool::new()
        .with_policy(strict.clone())
        .requires_approval());
    assert!(GlobTool::new()
        .with_policy(strict.clone())
        .requires_approval());
    assert!(GrepTool::new()
        .with_policy(strict.clone())
        .requires_approval());
    assert!(WebFetchTool::new()
        .unwrap()
        .with_policy(strict.clone())
        .requires_approval());
    assert!(!BashTool::new().with_policy(strict).requires_approval());
}
