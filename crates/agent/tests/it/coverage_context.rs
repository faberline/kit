//! Exact-output tests for `ContextManager`: budgets, FIFO compaction with
//! tool-call pairing, and LLM summarization with its FIFO fallback.
//! The mock provider makes no network call.

use std::sync::{Arc, Mutex};

use agent::{
    AgentError, AgentResult, CompletionRequest, CompletionResponse, ContextManager, LLMProvider,
    Role, StreamResponse, ToolCall,
};
use async_trait::async_trait;
use serde_json::json;

/// Replies with a fixed result and records every request it receives.
struct Mock {
    name: &'static str,
    reply: Result<String, String>,
    seen: Mutex<Vec<CompletionRequest>>,
}

impl Mock {
    fn with(reply: Result<&str, &str>) -> Arc<Self> {
        Self::named("mock", reply)
    }

    fn named(name: &'static str, reply: Result<&str, &str>) -> Arc<Self> {
        Arc::new(Self {
            name,
            reply: reply.map(str::to_string).map_err(str::to_string),
            seen: Mutex::new(Vec::new()),
        })
    }

    fn take(&self) -> Vec<CompletionRequest> {
        std::mem::take(&mut *self.seen.lock().unwrap())
    }
}

#[async_trait]
impl LLMProvider for Mock {
    fn provider_name(&self) -> &str {
        self.name
    }
    fn supported_models(&self) -> Vec<String> {
        vec![]
    }
    async fn complete(&self, request: CompletionRequest) -> AgentResult<CompletionResponse> {
        self.seen.lock().unwrap().push(request);
        match &self.reply {
            Ok(content) => Ok(CompletionResponse::new(content.clone(), "m")),
            Err(msg) => Err(AgentError::LLMError(msg.clone())),
        }
    }
    async fn complete_stream(&self, _request: CompletionRequest) -> AgentResult<StreamResponse> {
        Err(AgentError::NotSupported("stream".into()))
    }
}

/// Adds `n` user messages of 36 `x` each. Each one costs 13 tokens.
fn fill(ctx: &mut ContextManager, n: usize) {
    for _ in 0..n {
        ctx.add_user_message("x".repeat(36));
    }
}

#[test]
fn context_constructors_and_metadata() {
    assert_eq!(ContextManager::default_128k().stats().max_tokens, 128_000);
    assert_eq!(ContextManager::default_32k().stats().max_tokens, 32_000);
    assert_eq!(
        ContextManager::for_model("claude-3", 1000).model(),
        "claude-3"
    );
    assert_eq!(ContextManager::for_model("gpt-4o", 1000).model(), "gpt-4o");

    let mut ctx = ContextManager::new(10000);
    ctx.set_metadata("k", json!(1));
    assert_eq!(ctx.get_metadata("k"), Some(&json!(1)));
    assert_eq!(ctx.get_metadata("none"), None);
}

#[test]
fn context_stats_and_available_tokens() {
    let mut ctx = ContextManager::new(10000);
    ctx.add_user_message("x".repeat(36));

    let stats = ctx.stats();
    assert_eq!(stats.message_count, 1);
    assert_eq!(stats.estimated_tokens, 13);
    assert_eq!(stats.max_tokens, 10000);
    assert_eq!(stats.available_tokens, 10000 - 13 - 4096);
    assert!(!stats.compression_triggered);

    // The reserve is larger than the limit: the budget saturates at zero.
    assert_eq!(ContextManager::new(100).available_tokens(), 0);
}

#[test]
fn context_system_prompt_tokens_and_clear() {
    let mut ctx = ContextManager::new(10000);
    ctx.set_system_prompt("abcdefgh");
    assert_eq!(ctx.current_token_count(), 2);

    ctx.set_system_prompt("abcdefghijkl");
    assert_eq!(ctx.current_token_count(), 3);

    ctx.add_assistant_message("x".repeat(36));
    assert_eq!(ctx.current_token_count(), 16);

    ctx.clear();
    assert_eq!(ctx.message_count(), 0);
    assert_eq!(ctx.current_token_count(), 3);
    let messages = ctx.get_messages();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, Role::System);
    assert_eq!(messages[0].content, "abcdefghijkl");
}

#[test]
fn context_add_tool_result_message() {
    let mut ctx = ContextManager::new(10000);
    ctx.add_tool_result("c1", "out");

    let messages = ctx.get_messages();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, Role::Tool);
    assert_eq!(messages[0].tool_call_id.as_deref(), Some("c1"));
    assert_eq!(messages[0].content, "out");
}

#[test]
fn context_fifo_compaction_without_provider() {
    let mut ctx = ContextManager::new(100);
    fill(&mut ctx, 7);
    assert_eq!(ctx.message_count(), 4);
    assert_eq!(ctx.current_token_count(), 52);
}

#[test]
fn context_fifo_removes_tool_call_pair_together() {
    // Assistant with a tool call (15 tokens), its tool result (13 tokens),
    // then five user messages. The seventh message compacts.
    let mut ctx = ContextManager::new(100);
    let mut assistant = agent::Message::assistant("x".repeat(36));
    assistant.tool_calls = Some(vec![ToolCall::new("c1", "t", json!({}))]);
    ctx.add_message(assistant);
    ctx.add_tool_result("c1", "y".repeat(36));
    fill(&mut ctx, 5);

    assert_eq!(ctx.message_count(), 4);
    assert_eq!(ctx.current_token_count(), 52);
    assert!(ctx.get_messages().iter().all(|m| m.role == Role::User));

    // A tool result whose call id matches no assistant message is removed alone.
    let mut ctx = ContextManager::new(100);
    ctx.add_tool_result("zz", "y".repeat(36));
    fill(&mut ctx, 6);

    assert_eq!(ctx.message_count(), 4);
    assert_eq!(ctx.current_token_count(), 52);
    assert!(ctx.get_messages().iter().all(|m| m.role == Role::User));
}

#[test]
fn context_compaction_keeps_short_history() {
    // 100 `x` cost 29 tokens: over the 16-token threshold of a 20-token budget.
    // With 1 message (<= keep_recent) nothing is removed and no summary is asked.
    let mock = Mock::with(Ok("S"));
    let mut ctx = ContextManager::new(20);
    ctx.set_compact_provider(mock.clone());
    ctx.add_user_message("x".repeat(100));

    assert_eq!(ctx.message_count(), 1);
    assert_eq!(ctx.current_token_count(), 29);
    assert!(mock.take().is_empty());

    let mut ctx = ContextManager::new(20);
    ctx.add_user_message("x".repeat(100));
    assert_eq!(ctx.message_count(), 1);
    assert_eq!(ctx.current_token_count(), 29);
}

#[tokio::test(flavor = "multi_thread")]
async fn context_summarization_replaces_old_messages() {
    let mock = Mock::with(Ok("S"));
    let mut ctx = ContextManager::new(100);
    ctx.set_compact_provider(mock.clone());
    fill(&mut ctx, 7);

    // Three oldest messages become one summary (9 tokens), four remain (52).
    assert_eq!(ctx.message_count(), 5);
    let messages = ctx.get_messages();
    assert_eq!(messages[0].role, Role::User);
    assert_eq!(messages[0].content, "[Context Summary]: S");
    assert_eq!(ctx.current_token_count(), 61);

    let requests = mock.take();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.model, "claude-haiku-5-5");
    assert_eq!(request.max_tokens, Some(4096));
    assert_eq!(request.messages.len(), 1);
    let prompt = &request.messages[0].content;
    assert!(prompt.contains("Summarize this conversation concisely"));
    assert!(prompt.contains("[User]: xxxxxxxxxx"));

    let other = Mock::with(Ok("S"));
    let mut ctx = ContextManager::new(100);
    ctx.set_compact_provider(other.clone());
    ctx.set_compact_model("other");
    fill(&mut ctx, 7);
    let requests = other.take();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].model, "other");
}

/// Another provider does not know a Claude model, so it uses its default
/// model, unless the caller names one (#1636).
#[tokio::test(flavor = "multi_thread")]
async fn context_summarization_names_a_model_that_the_provider_has() {
    for (name, set, sent) in [
        ("openai", None, ""),
        ("google", None, ""),
        ("openai", Some("gpt-x"), "gpt-x"),
        ("anthropic", None, "claude-haiku-5-5"),
    ] {
        let mock = Mock::named(name, Ok("S"));
        let mut ctx = ContextManager::new(100);
        ctx.set_compact_provider(mock.clone());
        if let Some(model) = set {
            ctx.set_compact_model(model);
        }
        fill(&mut ctx, 7);
        assert_eq!(mock.take()[0].model, sent, "{name}");
    }
}

/// An empty summary does not replace the old messages (#1636).
#[tokio::test(flavor = "multi_thread")]
async fn context_summarization_with_an_empty_summary_falls_back_to_fifo() {
    let mock = Mock::with(Ok(" "));
    let mut ctx = ContextManager::new(100);
    ctx.set_compact_provider(mock.clone());
    fill(&mut ctx, 7);
    assert_eq!(mock.take().len(), 1);
    assert!(ctx.get_messages().iter().all(|m| m.role == Role::User));
}

#[tokio::test(flavor = "multi_thread")]
async fn context_summarization_error_falls_back_to_fifo() {
    let mock = Mock::with(Err("down"));
    let mut ctx = ContextManager::new(100);
    ctx.set_compact_provider(mock.clone());
    fill(&mut ctx, 7);

    assert_eq!(ctx.message_count(), 4);
    assert_eq!(ctx.current_token_count(), 52);
    assert_eq!(mock.take().len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn context_summarization_counts_system_prompt() {
    let mock = Mock::with(Ok("S"));
    let mut ctx = ContextManager::new(100);
    ctx.set_system_prompt("abcdefgh");
    ctx.set_compact_provider(mock.clone());
    fill(&mut ctx, 7);

    // The prompt (2 tokens) is counted in the recount: the summary (9) and four
    // kept messages (52) remain, so the total is 2 + 9 + 52 = 63.
    assert_eq!(ctx.message_count(), 5);
    assert_eq!(ctx.current_token_count(), 63);
    let messages = ctx.get_messages();
    assert_eq!(messages.len(), 6);
    assert_eq!(messages[0].role, Role::System);
    assert_eq!(messages[0].content, "abcdefgh");
    assert_eq!(messages[1].content, "[Context Summary]: S");

    // The prompt text is exact: three user messages of 36 "x" each.
    let requests = mock.take();
    assert_eq!(requests.len(), 1);
    let conversation = vec!["[User]: ".to_string() + &"x".repeat(36); 3].join("\n");
    let expected = format!(
        "Summarize this conversation concisely, preserving:\n\
         - Key decisions made\n\
         - Important variables/values mentioned\n\
         - Goals and current state\n\
         - Tool call results (outcomes only, not full output)\n\n\
         Conversation:\n{conversation}\n\n\
         Provide a concise summary:"
    );
    assert_eq!(requests[0].messages[0].content, expected);
}

#[test]
fn context_summarization_without_runtime_falls_back_to_fifo() {
    // No Tokio runtime: summarization must not panic. FIFO removes the three
    // oldest messages and the provider gets no request.
    let mock = Mock::with(Ok("S"));
    let mut ctx = ContextManager::new(100);
    ctx.set_compact_provider(mock.clone());
    fill(&mut ctx, 7);

    assert_eq!(ctx.message_count(), 4);
    assert_eq!(ctx.current_token_count(), 52);
    assert!(mock.take().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn context_summarization_on_current_thread_runtime_falls_back_to_fifo() {
    // `block_in_place` panics on a current-thread runtime: FIFO runs instead.
    let mock = Mock::with(Ok("S"));
    let mut ctx = ContextManager::new(100);
    ctx.set_compact_provider(mock.clone());
    fill(&mut ctx, 7);

    assert_eq!(ctx.message_count(), 4);
    assert_eq!(ctx.current_token_count(), 52);
    assert!(mock.take().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn context_summarization_keeps_tool_call_pair_together() {
    // Two users (26), an assistant with tool call c1 (15), its tool result
    // (13), then three users (39). The seventh message compacts. The plain
    // cut (7 - 4 = 3) falls on the tool result, so the cut moves back to 2.
    let mock = Mock::with(Ok("S"));
    let mut ctx = ContextManager::new(100);
    ctx.set_compact_provider(mock.clone());
    fill(&mut ctx, 2);
    let mut assistant = agent::Message::assistant("x".repeat(36));
    assistant.tool_calls = Some(vec![ToolCall::new("c1", "t", json!({}))]);
    ctx.add_message(assistant);
    ctx.add_tool_result("c1", "y".repeat(36));
    fill(&mut ctx, 3);

    // Summary (9) + assistant (15) + tool result (13) + three users (39).
    assert_eq!(ctx.message_count(), 6);
    assert_eq!(ctx.current_token_count(), 76);
    let messages = ctx.get_messages();
    assert_eq!(messages[0].content, "[Context Summary]: S");
    assert_eq!(messages[1].role, Role::Assistant);
    assert_eq!(messages[1].tool_calls.as_ref().unwrap()[0].id, "c1");
    assert_eq!(messages[2].role, Role::Tool);
    assert_eq!(messages[2].tool_call_id.as_deref(), Some("c1"));

    // Only the two oldest user messages go into the summary.
    let requests = mock.take();
    assert_eq!(requests.len(), 1);
    let conversation = vec!["[User]: ".to_string() + &"x".repeat(36); 2].join("\n");
    assert!(requests[0].messages[0].content.contains(&conversation));
    assert!(!requests[0].messages[0].content.contains("[Assistant]"));
    assert!(!requests[0].messages[0].content.contains("[Tool]"));
}

#[tokio::test(flavor = "multi_thread")]
async fn context_summarization_with_only_tool_results_falls_back_to_fifo() {
    // Seven tool results with no assistant message: no cut is valid, so
    // nothing is summarized and FIFO removes the three oldest results.
    let mock = Mock::with(Ok("S"));
    let mut ctx = ContextManager::new(100);
    ctx.set_compact_provider(mock.clone());
    for i in 0..7 {
        ctx.add_tool_result(format!("c{i}"), "y".repeat(36));
    }

    assert_eq!(ctx.message_count(), 4);
    assert_eq!(ctx.current_token_count(), 52);
    assert!(mock.take().is_empty());
}

/// The summary gets the name and the arguments of each old tool call (#1684).
#[tokio::test(flavor = "multi_thread")]
async fn context_summarization_sends_the_tool_calls() {
    let mock = Mock::with(Ok("S"));
    let mut ctx = ContextManager::new(100);
    ctx.set_compact_provider(mock.clone());
    let call = ToolCall::new("c1", "read", json!({"path": "a.txt"}));
    ctx.add_message(agent::Message::assistant("look").with_tool_calls(vec![call]));
    ctx.add_tool_result("c1", "y".repeat(36));
    fill(&mut ctx, 5);

    let requests = mock.take();
    assert_eq!(requests.len(), 1);
    let expected = "[Assistant]: look\n[Tool call]: read {\"path\":\"a.txt\"}\n[Tool]: yyy";
    assert!(requests[0].messages[0].content.contains(expected));
}
