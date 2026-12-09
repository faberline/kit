//! Run an agent that calls a tool and returns a typed answer.
//!
//! The example uses a scripted LLM provider, so it needs no network and no
//! API key. The provider first asks for the `add` tool, then returns the
//! final JSON answer. The agent runs the tool, checks the answer against the
//! schema from `#[derive(AgentSchema)]`, and returns a typed value.
//!
//! Run with `cargo run -p faberline-agent --example tool_agent`.

use std::sync::{Arc, Mutex};

use agent::{
    Agent, AgentError, AgentResult, AgentSchema, CompletionRequest, CompletionResponse,
    LLMProvider, StreamResponse, ToolCall, ToolSpec,
};
use async_trait::async_trait;
use serde::Deserialize;

/// The typed answer of the agent.
#[derive(Debug, AgentSchema, Deserialize)]
struct Sum {
    total: i64,
}

/// A provider that gives the replies in the list, one for each call.
struct ScriptedProvider {
    replies: Mutex<Vec<CompletionResponse>>,
    calls: Mutex<Vec<CompletionRequest>>,
}

#[async_trait]
impl LLMProvider for ScriptedProvider {
    fn provider_name(&self) -> &str {
        "scripted"
    }

    fn supported_models(&self) -> Vec<String> {
        vec!["scripted-model".into()]
    }

    async fn complete(&self, req: CompletionRequest) -> AgentResult<CompletionResponse> {
        self.calls.lock().expect("lock").push(req);
        let mut replies = self.replies.lock().expect("lock");
        if replies.is_empty() {
            return Err(AgentError::LLMError("no scripted reply left".into()));
        }
        Ok(replies.remove(0))
    }

    async fn complete_stream(&self, _req: CompletionRequest) -> AgentResult<StreamResponse> {
        Err(AgentError::NotSupported("stream".into()))
    }

    fn validate_model(&self, _model: &str) -> AgentResult<()> {
        Ok(())
    }
}

fn response(content: &str, tool_calls: Option<Vec<ToolCall>>) -> CompletionResponse {
    CompletionResponse {
        content: content.to_string(),
        tool_calls,
        finish_reason: "stop".into(),
        usage: Default::default(),
        model: "scripted-model".into(),
        metadata: Default::default(),
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let provider = Arc::new(ScriptedProvider {
        replies: Mutex::new(vec![
            response(
                "",
                Some(vec![ToolCall {
                    id: "call_1".into(),
                    name: "add".into(),
                    arguments: serde_json::json!({"a": 19, "b": 23}),
                }]),
            ),
            response(r#"{"total": 42}"#, None),
        ]),
        calls: Mutex::new(Vec::new()),
    });

    let add = ToolSpec::new(
        "add",
        "Add two integers",
        serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        }),
        |_: (), args: serde_json::Value| async move {
            let a = args["a"].as_i64().unwrap_or(0);
            let b = args["b"].as_i64().unwrap_or(0);
            Ok(serde_json::json!({"sum": a + b}))
        },
    );

    let agent: Agent<(), Sum> = Agent::builder()
        .provider(provider.clone())
        .model("scripted-model")
        .deps(())
        .tool(add)
        .output_schema(Sum::schema())
        .build()
        .expect("agent configuration is valid");

    let answer = agent.run("What is 19 + 23?").await.expect("agent run");
    println!("answer: {answer:?}");
    assert_eq!(answer.total, 42);

    // The second LLM call must carry the tool result back to the model.
    let calls = provider.calls.lock().expect("lock");
    assert_eq!(calls.len(), 2);
    let second = serde_json::to_string(&calls[1].messages).expect("messages serialize");
    assert!(second.contains("42"), "tool result missing: {second}");

    println!("ok");
}
