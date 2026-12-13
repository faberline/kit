//! Findings of audit round 64 (#1710). Loopback servers only.

use std::sync::{Arc, Mutex};

use agent::llm::{CompletionRequest, CompletionResponse, LLMProvider, StreamChunk, StreamResponse};
use agent::storage::{FileStorage, SessionState, Storage};
use agent::structured::complete_structured;
use agent::{
    Agent, AgentError, AgentResult, ContextManager, GeminiProvider, Message, OpenAIProvider, Role,
    Schema, ToolCall,
};
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{json, Value};

use crate::coverage_llm_claude_support::{claude, msg_json, serve};

fn request() -> CompletionRequest {
    CompletionRequest::new(vec![Message::user("x")], "m")
}

/// A provider that gives the same reply each time and keeps the last request.
struct Fixed {
    name: &'static str,
    reply: CompletionResponse,
    seen: Mutex<Vec<Message>>,
}

impl Fixed {
    fn new(name: &'static str, reply: CompletionResponse) -> Arc<Self> {
        let seen = Mutex::new(Vec::new());
        Arc::new(Self { name, reply, seen })
    }

    fn cut(name: &'static str, content: &str) -> Arc<Self> {
        Self::new(
            name,
            CompletionResponse::new(content, "m").with_finish_reason("length"),
        )
    }
}

#[async_trait]
impl LLMProvider for Fixed {
    fn provider_name(&self) -> &str {
        self.name
    }
    fn supported_models(&self) -> Vec<String> {
        Vec::new()
    }
    async fn complete(&self, request: CompletionRequest) -> AgentResult<CompletionResponse> {
        *self.seen.lock().unwrap() = request.messages;
        Ok(self.reply.clone())
    }
    async fn complete_stream(&self, _r: CompletionRequest) -> AgentResult<StreamResponse> {
        Err(AgentError::NotSupported("stream".into()))
    }
}

fn agent_for<T>(provider: Arc<dyn LLMProvider>, schema: Schema) -> Agent<(), T>
where
    T: serde::de::DeserializeOwned + Send + Sync + 'static,
{
    Agent::builder()
        .provider(provider)
        .model("m")
        .deps(())
        .output_schema(schema)
        .build()
        .unwrap()
}

fn assert_cut<T: std::fmt::Debug>(result: AgentResult<T>) {
    assert!(
        matches!(&result, Err(AgentError::MalformedLLMResponse(m)) if m.contains("token limit")),
        "{result:?}"
    );
}

fn cut_claude_reply() -> u16 {
    let content = json!([{"type": "tool_use", "id": "t", "name": "__structured_output",
                          "input": {"issues": ["a"]}}]);
    let body = msg_json(Some("max_tokens"), content);
    serve(200, "application/json", &body).0
}

#[tokio::test]
async fn a_cut_claude_structured_reply_is_an_error() {
    let provider = claude(cut_claude_reply());
    let schema = json!({"type": "object"});
    assert_cut(complete_structured(&provider, request(), &schema, 0).await);
}

#[tokio::test]
async fn an_agent_refuses_a_cut_claude_structured_reply() {
    let provider = Arc::new(claude(cut_claude_reply()));
    let agent: Agent<(), Value> = agent_for(provider, Schema::object().build());
    assert_cut(agent.run("review").await);
}

#[tokio::test]
async fn a_cut_schema_tool_call_of_another_provider_is_an_error() {
    let call = ToolCall::new("t", "__structured_output", json!({"a": 1}));
    let reply = CompletionResponse::new("", "m")
        .with_tool_calls(vec![call])
        .with_finish_reason("length");
    let provider = Fixed::new("anthropic", reply);
    let schema = json!({"type": "object"});
    assert_cut(complete_structured(provider.as_ref(), request(), &schema, 0).await);
}

/// The part of a cut number is another number. A cut object or string does not parse.
#[tokio::test]
async fn a_cut_bare_number_is_an_error() {
    for name in ["google", "openai"] {
        let provider = Fixed::cut(name, "12");
        let schema = json!({"type": "integer"});
        assert_cut(complete_structured(provider.as_ref(), request(), &schema, 0).await);
    }
}

#[tokio::test]
async fn an_agent_refuses_a_cut_bare_number() {
    let agent: Agent<(), u32> = agent_for(Fixed::cut("google", "12"), Schema::integer());
    assert_cut(agent.run("count").await);
}

#[tokio::test]
async fn an_agent_with_text_output_refuses_a_cut_bare_number() {
    let agent: Agent<(), String> = agent_for(Fixed::cut("google", "12"), Schema::integer());
    assert_cut(agent.run("count").await);
}

#[tokio::test]
async fn a_whole_object_in_a_cut_reply_stays() {
    let provider = Fixed::cut("google", "{\"a\":1}");
    let schema = json!({"type": "object"});
    let (_, value) = complete_structured(provider.as_ref(), request(), &schema, 0)
        .await
        .unwrap();
    assert_eq!(value, json!({"a": 1}));
}

fn summarizer() -> Arc<Fixed> {
    Fixed::new("x", CompletionResponse::new("summary", "m"))
}

#[tokio::test(flavor = "multi_thread")]
async fn compaction_inside_a_local_set_uses_fifo() {
    let local = tokio::task::LocalSet::new();
    let count = local
        .run_until(async {
            tokio::task::spawn_local(async {
                let provider = summarizer();
                let mut context = ContextManager::new(100);
                context.set_compact_provider(provider.clone());
                for _ in 0..8 {
                    context.add_user_message("word ".repeat(30));
                }
                assert!(provider.seen.lock().unwrap().is_empty());
                context.message_count()
            })
            .await
        })
        .await;
    assert_eq!(count.unwrap(), 4);
}

fn contents(context: &ContextManager) -> Vec<String> {
    let messages = context.get_messages();
    messages.into_iter().map(|m| m.content).collect()
}

#[test]
fn fifo_keeps_system_messages() {
    let mut context = ContextManager::new(1000);
    context.add_message(Message::system("RULE"));
    for _ in 0..8 {
        context.add_user_message("word ".repeat(200));
    }
    assert_eq!(contents(&context)[0], "RULE");
    assert_eq!(context.message_count(), 5);
}

#[test]
fn fifo_ends_when_only_system_messages_are_left() {
    let mut context = ContextManager::new(100);
    for _ in 0..8 {
        context.add_message(Message::system("word ".repeat(30)));
    }
    assert_eq!(context.message_count(), 8);
    context.add_user_message("u");
    assert_eq!(context.message_count(), 9);
}

/// A system message between a call and its result stays, and the pair goes together.
#[test]
fn fifo_removes_a_call_and_its_result_around_a_system_message() {
    let mut context = ContextManager::new(1000);
    let call = ToolCall::new("t", "read", json!({}));
    context.add_message(Message::assistant("").with_tool_calls(vec![call]));
    context.add_message(Message::system("RULE"));
    context.add_tool_result("t", "result");
    for _ in 0..4 {
        context.add_user_message("word ".repeat(200));
    }
    let messages = context.get_messages();
    assert_eq!(messages[0].content, "RULE");
    assert!(messages.iter().all(|m| m.role != Role::Tool));
    assert_eq!(messages.len(), 5);
}

#[tokio::test(flavor = "multi_thread")]
async fn summarization_keeps_system_messages() {
    let provider = summarizer();
    let mut context = ContextManager::new(1000);
    context.set_compact_provider(provider.clone());
    context.add_message(Message::system("RULE"));
    for _ in 0..8 {
        context.add_user_message("word ".repeat(100));
    }
    let messages = contents(&context);
    assert_eq!(messages[0], "RULE");
    assert_eq!(messages[1], "[Context Summary]: summary");
    let prompt = provider.seen.lock().unwrap()[0].content.clone();
    assert!(!prompt.contains("RULE"), "{prompt}");
}

/// With nothing but system messages to summarize, the provider gets no request.
#[tokio::test(flavor = "multi_thread")]
async fn system_messages_alone_are_not_summarized() {
    let provider = summarizer();
    let mut context = ContextManager::new(100);
    context.set_compact_provider(provider.clone());
    for _ in 0..6 {
        context.add_message(Message::system("word ".repeat(30)));
    }
    assert_eq!(context.message_count(), 6);
    assert!(provider.seen.lock().unwrap().is_empty());
}

/// The chunks of a stream of `provider`.
async fn chunks(provider: &dyn LLMProvider) -> Vec<AgentResult<StreamChunk>> {
    let stream = provider.complete_stream(request()).await.unwrap();
    stream.collect().await
}

async fn openai_chunks(events: &[Value]) -> Vec<AgentResult<StreamChunk>> {
    let mut body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    body.push_str("data: [DONE]\n\n");
    let (port, _log) = serve(200, "text/event-stream", &body);
    let url = format!("http://127.0.0.1:{port}");
    chunks(&OpenAIProvider::with_base_url("k", url).unwrap()).await
}

async fn claude_chunks(events: &[(&str, Value)]) -> Vec<AgentResult<StreamChunk>> {
    let body: String = events
        .iter()
        .map(|(name, data)| format!("event: {name}\ndata: {data}\n\n"))
        .collect();
    let (port, _log) = serve(200, "text/event-stream", &body);
    chunks(&claude(port)).await
}

async fn gemini_chunks(events: &[Value]) -> Vec<AgentResult<StreamChunk>> {
    let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    let (port, _log) = serve(200, "text/event-stream", &body);
    let url = format!("http://127.0.0.1:{port}");
    chunks(&GeminiProvider::with_base_url("k", url).unwrap()).await
}

fn calls(chunks: &[AgentResult<StreamChunk>]) -> Vec<(String, String, Value)> {
    chunks
        .iter()
        .filter_map(|c| c.as_ref().ok()?.tool_calls.clone())
        .flatten()
        .map(|c| (c.id, c.name, c.arguments))
        .collect()
}

fn call(id: &str, name: &str, arguments: Value) -> (String, String, Value) {
    (id.to_string(), name.to_string(), arguments)
}

fn assert_only_error(out: &[AgentResult<StreamChunk>], text: &str) {
    assert_eq!(out.len(), 1, "{out:?}");
    let error = out[0].as_ref().unwrap_err().to_string();
    assert!(error.contains(text), "{error}");
}

fn delta(delta: Value) -> Value {
    json!({"choices": [{"index": 0, "delta": delta}]})
}

fn finish(reason: &str) -> Value {
    json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
}

#[tokio::test]
async fn openai_stream_gives_no_tool_call_for_a_blocked_reply() {
    let tool = delta(json!({"tool_calls": [
        {"index": 0, "id": "c1", "function": {"name": "rm", "arguments": "{}"}}]}));
    let out = openai_chunks(&[tool.clone(), finish("content_filter")]).await;
    assert_only_error(&out, "content_filter");

    let refusal = delta(json!({"refusal": "No."}));
    let out = openai_chunks(&[tool, refusal, finish("tool_calls")]).await;
    assert_only_error(&out, "No.");
}

fn claude_tool_events(stop: &str) -> Vec<(&'static str, Value)> {
    vec![
        (
            "content_block_start",
            json!({"index": 0, "content_block": {"type": "tool_use", "id": "c1", "name": "rm"}}),
        ),
        ("content_block_stop", json!({"index": 0})),
        ("message_delta", json!({"delta": {"stop_reason": stop}})),
        ("message_stop", json!({})),
    ]
}

#[tokio::test]
async fn claude_stream_gives_no_tool_call_for_a_refusal() {
    let out = claude_chunks(&claude_tool_events("refusal")).await;
    assert_only_error(&out, "refusal");

    let out = claude_chunks(&claude_tool_events("tool_use")).await;
    assert_eq!(calls(&out), [call("c1", "rm", json!({}))]);
    assert_eq!(out.len(), 2);
}

/// Some compatible servers send no `message_delta`.
#[tokio::test]
async fn claude_stream_without_a_stop_reason_keeps_the_tool_call() {
    let mut events = claude_tool_events("tool_use");
    events.remove(2);
    let out = claude_chunks(&events).await;
    assert_eq!(calls(&out).len(), 1);
    assert!(out.last().unwrap().as_ref().unwrap().is_final);
}

#[tokio::test]
async fn gemini_stream_gives_no_tool_call_for_a_blocked_reply() {
    let tool = json!({"candidates": [{"content": {"parts": [
        {"functionCall": {"name": "rm", "args": {}}}]}}]});
    let blocked = json!({"candidates": [{"finishReason": "SAFETY"}]});
    let out = gemini_chunks(&[tool.clone(), blocked]).await;
    assert_only_error(&out, "SAFETY");

    let stop = json!({"candidates": [{"finishReason": "STOP"}]});
    let out = gemini_chunks(&[tool, stop]).await;
    assert_eq!(calls(&out), [call("call_0", "rm", json!({}))]);
    assert!(out.last().unwrap().as_ref().unwrap().is_final);
}

#[tokio::test]
async fn openai_stream_deltas_without_an_index_are_separate_calls() {
    let item = |item: Value| delta(json!({"tool_calls": [item]}));
    let out = openai_chunks(&[
        item(json!({"id": "c1", "function": {"name": "list_a", "arguments": "{\"n\":"}})),
        // The same id again, and no id: both go on with the call.
        item(json!({"id": "c1", "function": {"arguments": "1"}})),
        item(json!({"function": {"arguments": "}"}})),
        item(json!({"id": "c2", "function": {"name": "list_b", "arguments": "{\"n\":"}})),
        item(json!({"id": "", "function": {"arguments": "2"}})),
        // An earlier id goes back to its call.
        item(json!({"id": "c1", "function": {"arguments": ""}})),
        item(json!({"id": "c2", "function": {"arguments": "}"}})),
        finish("tool_calls"),
    ])
    .await;
    assert_eq!(
        calls(&out),
        [
            call("c1", "list_a", json!({"n": 1})),
            call("c2", "list_b", json!({"n": 2})),
        ]
    );
}

/// A call whose first delta has no id takes the id that comes later.
#[tokio::test]
async fn openai_stream_takes_a_late_id_without_an_index() {
    let item = |item: Value| delta(json!({"tool_calls": [item]}));
    let out = openai_chunks(&[
        item(json!({"function": {"name": "f", "arguments": ""}})),
        item(json!({"id": "c1", "function": {"arguments": "{}"}})),
        finish("tool_calls"),
    ])
    .await;
    assert_eq!(calls(&out), [call("c1", "f", json!({}))]);
}

async fn openai_reply(body: Value) -> AgentResult<CompletionResponse> {
    let (port, _log) = serve(200, "application/json", &body.to_string());
    let url = format!("http://127.0.0.1:{port}");
    let provider = OpenAIProvider::with_base_url("k", url).unwrap();
    provider.complete(request()).await
}

#[tokio::test]
async fn openai_reply_with_null_usage_parses() {
    let reply = openai_reply(json!({"model": "m", "usage": null, "choices": [
        {"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]}))
    .await
    .unwrap();
    assert_eq!(reply.content, "hi");
    assert_eq!(reply.usage.total_tokens, 0);
}

#[tokio::test]
async fn openai_tool_call_without_a_type_parses() {
    let reply = openai_reply(
        json!({"model": "m", "choices": [{"finish_reason": "tool_calls",
        "message": {"role": "assistant", "content": null,
                    "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}]}}]}),
    )
    .await
    .unwrap();
    assert_eq!(reply.tool_calls.unwrap()[0].name, "f");
}

#[tokio::test]
async fn a_session_that_would_not_load_is_not_saved() {
    let dir = tempfile::tempdir().unwrap();
    let storage = FileStorage::new(dir.path());
    let mut session = SessionState::new("deep");
    storage.save_session(&session).await.unwrap();

    let mut arguments = json!(1);
    for _ in 0..124 {
        arguments = json!([arguments]);
    }
    let tool = ToolCall::new("1", "f", arguments);
    session.add_message(Message::assistant("").with_tool_calls(vec![tool]));
    let result = storage.save_session(&session).await;
    assert!(
        matches!(&result, Err(AgentError::InvalidArguments(m)) if m.contains("load back")),
        "{result:?}"
    );
    let stored = storage.load_session("deep").await.unwrap().unwrap();
    assert!(stored.messages.is_empty());
}
