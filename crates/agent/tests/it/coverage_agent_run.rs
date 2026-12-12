//! Agent run paths not reached by the other tests: a static system prompt,
//! a timeout that does not fire, LLM errors, and each reply-validation error
//! with exact error text.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent::{
    Agent, AgentError, AgentResult, CompletionRequest, CompletionResponse, LLMProvider, Role,
    Schema, StreamResponse, ToolSpec,
};
use async_trait::async_trait;
use serde::Deserialize;

/// Replies in order, and records every request the agent sends. An empty
/// reply list makes `complete` fail with a known error.
#[derive(Clone)]
struct Scripted {
    replies: Arc<Mutex<Vec<CompletionResponse>>>,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

impl Scripted {
    fn new(replies: Vec<CompletionResponse>) -> Arc<Self> {
        Arc::new(Self {
            replies: Arc::new(Mutex::new(replies)),
            requests: Arc::new(Mutex::new(Vec::new())),
        })
    }
}

#[async_trait]
impl LLMProvider for Scripted {
    fn provider_name(&self) -> &str {
        "scripted"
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
}

fn reply(content: &str) -> CompletionResponse {
    CompletionResponse::new(content.to_string(), "test-model")
}

fn reply_with_tool(name: &str, args: serde_json::Value, id: &str) -> CompletionResponse {
    CompletionResponse::new(String::new(), "test-model")
        .with_tool_calls(vec![agent::ToolCall::new(
            id.to_string(),
            name.to_string(),
            args,
        )])
        .with_finish_reason("tool_use")
}

#[derive(Debug, Deserialize, PartialEq)]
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

#[tokio::test]
async fn static_system_prompt_is_the_first_message() {
    let provider = Scripted::new(vec![reply("ok")]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(provider.clone())
        .model("test-model")
        .deps(())
        .system_prompt("be brief")
        .build()
        .unwrap();

    assert_eq!(agent.run("hi").await.unwrap(), "ok");

    let requests = provider.requests.lock().unwrap();
    let messages = &requests[0].messages;
    assert_eq!(messages[0].role, Role::System);
    assert_eq!(messages[0].content, "be brief");
    assert_eq!(messages[1].role, Role::User);
    assert_eq!(messages[1].content, "hi");
}

#[tokio::test]
async fn timeout_that_does_not_fire_returns_the_reply() {
    let provider = Scripted::new(vec![reply("quick")]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap();

    assert_eq!(agent.run("go").await.unwrap(), "quick");
}

/// A call that the token limit cut can hold half of its arguments, so the
/// agent does not run it (#1636).
#[tokio::test]
async fn a_tool_call_cut_by_the_token_limit_is_not_run() {
    let cut = reply_with_tool("write", serde_json::json!({"text": "half"}), "c1")
        .with_finish_reason("length");
    let provider = Scripted::new(vec![cut, reply("done")]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(provider.clone())
        .model("test-model")
        .deps(())
        .build()
        .unwrap();

    let err = agent.run("go").await.unwrap_err();
    assert!(matches!(err, AgentError::MalformedLLMResponse(m)
        if m == "the token limit cut the reply in a tool call"));
    assert_eq!(provider.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn llm_error_goes_straight_to_the_caller() {
    // No reply scripted: the provider fails on the first call.
    let provider = Scripted::new(vec![]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .build()
        .unwrap();

    let err = agent.run("go").await.err().unwrap();
    match err {
        AgentError::LLMError(m) => assert_eq!(m, "no scripted reply left"),
        other => panic!("expected LLMError, got {other:?}"),
    }
}

#[tokio::test]
async fn plain_text_reply_is_the_string_output() {
    // Output = String without a schema: text that is not JSON is the output.
    let provider = Scripted::new(vec![reply("hello there")]);
    let agent: Agent<(), String> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .build()
        .unwrap();

    assert_eq!(agent.run("hi").await.unwrap(), "hello there");
}

#[tokio::test]
async fn empty_final_reply_is_malformed_without_retry_budget() {
    let provider = Scripted::new(vec![reply("  ")]);
    let agent: Agent<(), WeatherReport> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .output_schema(weather_schema())
        .max_revisions(0)
        .build()
        .unwrap();

    match agent.run("x").await.err().unwrap() {
        AgentError::MalformedLLMResponse(m) => assert_eq!(m, "empty final reply"),
        other => panic!("expected MalformedLLMResponse, got {other:?}"),
    }
}

#[tokio::test]
async fn empty_final_reply_is_revised_without_an_empty_assistant_message() {
    let provider = Scripted::new(vec![reply(""), reply(r#"{"city":"Oslo","temp_c":3}"#)]);
    let agent: Agent<(), WeatherReport> = Agent::builder()
        .provider(provider.clone())
        .model("test-model")
        .deps(())
        .output_schema(weather_schema())
        .max_revisions(2)
        .build()
        .unwrap();

    let report = agent.run("x").await.unwrap();
    assert_eq!(
        report,
        WeatherReport {
            city: "Oslo".into(),
            temp_c: 3
        }
    );
    let requests = provider.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    for message in &requests[1].messages {
        if matches!(message.role, Role::Assistant) {
            assert!(
                !message.content.trim().is_empty() || message.tool_calls.is_some(),
                "empty assistant message sent to the provider"
            );
        }
    }
}

#[tokio::test]
async fn non_json_reply_for_typed_output_is_malformed() {
    let provider = Scripted::new(vec![reply("not json")]);
    let agent: Agent<(), WeatherReport> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .max_revisions(0)
        .build()
        .unwrap();

    match agent.run("x").await.err().unwrap() {
        AgentError::MalformedLLMResponse(m) => {
            assert!(
                m.starts_with("final reply is not valid JSON:"),
                "unexpected text: {m}"
            )
        }
        other => panic!("expected MalformedLLMResponse, got {other:?}"),
    }
}

#[tokio::test]
async fn wrong_shape_for_typed_output_fails_deserialize() {
    let provider = Scripted::new(vec![reply(r#"{"city":"Oslo"}"#)]);
    let agent: Agent<(), WeatherReport> = Agent::builder()
        .provider(provider)
        .model("test-model")
        .deps(())
        .max_revisions(0)
        .build()
        .unwrap();

    match agent.run("x").await.err().unwrap() {
        AgentError::ValidationFailed(m) => assert!(
            m.starts_with("structured output failed to deserialize into target type:"),
            "unexpected text: {m}"
        ),
        other => panic!("expected ValidationFailed, got {other:?}"),
    }
}

#[tokio::test]
async fn schema_violation_without_retry_budget_is_a_validation_error() {
    let provider = Scripted::new(vec![reply(r#"{"city":1,"temp_c":"x"}"#)]);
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
        "expected ValidationFailed, got {err:?}"
    );
}

/// The order of the tools is the same in each process, so the prompt cache of
/// the provider stays valid. A quoted reply is read as a JSON string (#1636).
#[tokio::test]
async fn tools_are_sent_in_name_order() {
    let provider = Scripted::new(vec![reply("\"hi\"")]);
    let mut builder = Agent::<(), String>::builder()
        .provider(provider.clone())
        .model("test-model")
        .deps(());
    for name in ["d", "b", "e", "a", "c"] {
        builder = builder.tool(ToolSpec::new(
            name,
            "d",
            serde_json::json!({"type": "object"}),
            |_: (), a: serde_json::Value| async move { Ok(a) },
        ));
    }
    assert_eq!(builder.build().unwrap().run("go").await.unwrap(), "hi");

    let requests = provider.requests.lock().unwrap();
    let tools = requests[0].tools.as_ref().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a", "b", "c", "d", "e"]);
}

#[tokio::test]
async fn tool_result_is_the_json_text_of_the_handler_value() {
    let provider = Scripted::new(vec![
        reply_with_tool("echo", serde_json::json!({}), "c1"),
        reply("done"),
    ]);
    let tool = ToolSpec::new(
        "echo",
        "d",
        serde_json::json!({"type": "object"}),
        |_: (), _a: serde_json::Value| async move { Ok(serde_json::json!({"a": [1, "x"]})) },
    );
    let agent: Agent<(), String> = Agent::builder()
        .provider(provider.clone())
        .model("test-model")
        .deps(())
        .tool(tool)
        .max_turns(5)
        .build()
        .unwrap();

    assert_eq!(agent.run("go").await.unwrap(), "done");

    let requests = provider.requests.lock().unwrap();
    let tool_msg = requests[1]
        .messages
        .iter()
        .find(|m| m.role == Role::Tool)
        .expect("tool message sent back to the model");
    assert_eq!(tool_msg.content, r#"{"a":[1,"x"]}"#);
}

#[test]
fn build_names_each_missing_part() {
    let config_text = |err: AgentError| match err {
        AgentError::ConfigError(m) => m,
        other => panic!("expected ConfigError, got {other:?}"),
    };

    let err = Agent::<(), String>::builder().build().err().unwrap();
    assert_eq!(config_text(err), "Agent: provider missing");

    let provider = Scripted::new(vec![]);
    let err = Agent::<(), String>::builder()
        .provider(provider.clone())
        .build()
        .err()
        .unwrap();
    assert_eq!(config_text(err), "Agent: model missing");

    let err = Agent::<(), String>::builder()
        .provider(provider)
        .model("test-model")
        .build()
        .err()
        .unwrap();
    assert_eq!(config_text(err), "Agent: deps missing");
}
