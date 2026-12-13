use crate::error::{AgentError, AgentResult};
use crate::llm::{CompletionRequest, LLMProvider};
use crate::tokenizer::{self, Tokenizer};
use crate::types::{Message, Role};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

const DEFAULT_RESERVED_TOKENS: u32 = 4096;
const DEFAULT_COMPACT_THRESHOLD: f64 = 0.80;
const DEFAULT_KEEP_RECENT: usize = 4;
const DEFAULT_COMPACT_MODEL: &str = "claude-haiku-5-5";
/// Limit for the summary. The tokens that a model thinks with count too.
const COMPACT_MAX_TOKENS: u32 = 4096;
/// Stands for the messages that FIFO removal took away before an assistant message.
const REMOVED_NOTE: &str = "[Earlier messages were removed to save space.]";

/// Context manager for conversation history and token budget tracking
///
/// When the history is too long, it removes the oldest messages, or replaces them with a summary
/// (see [`ContextManager::set_compact_provider`]). Messages with [`Role::System`] stay. After
/// them, the history then starts with a user message: the summary, or a short note when an
/// assistant message would be the first one. Gemini refuses a tool call that does not come after
/// a user message.
pub struct ContextManager {
    messages: Vec<Message>,
    system_prompt: Option<String>,
    max_tokens: u32,
    current_tokens: u32,
    reserved_tokens: u32,
    metadata: HashMap<String, serde_json::Value>,
    tokenizer: Box<dyn Tokenizer>,
    /// Model name that the manager counts tokens for. It is set only by `for_model`.
    model: String,
    /// Provider for LLM-based summarization during compaction
    compact_provider: Option<Arc<dyn LLMProvider>>,
    /// Model to use for summarization, when the caller set one
    compact_model: Option<String>,
    /// Fraction of max_tokens that triggers compaction (default: 0.80)
    compact_threshold: f64,
    /// Number of recent messages to always keep (default: 4)
    keep_recent: usize,
}

impl ContextManager {
    /// Create a new context manager for the given model
    pub fn new(max_tokens: u32) -> Self {
        Self {
            messages: Vec::new(),
            system_prompt: None,
            max_tokens,
            current_tokens: 0,
            reserved_tokens: DEFAULT_RESERVED_TOKENS,
            metadata: HashMap::new(),
            tokenizer: Box::new(tokenizer::EstimateTokenizer::new()),
            model: String::new(),
            compact_provider: None,
            compact_model: None,
            compact_threshold: DEFAULT_COMPACT_THRESHOLD,
            keep_recent: DEFAULT_KEEP_RECENT,
        }
    }

    /// Create for a specific model (uses accurate tokenizer if available)
    pub fn for_model(model: &str, max_tokens: u32) -> Self {
        Self {
            tokenizer: tokenizer::tokenizer_for_model(model),
            model: model.to_string(),
            ..Self::new(max_tokens)
        }
    }

    /// The model name that the manager counts tokens for.
    ///
    /// It is empty for a manager that `new` made. `for_model` sets it.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Create with default token limit (128k)
    pub fn default_128k() -> Self {
        Self::new(128_000)
    }

    /// Create with smaller token limit (32k)
    pub fn default_32k() -> Self {
        Self::new(32_000)
    }

    /// Set the LLM provider for smart compaction summarization.
    ///
    /// Summarization runs only inside a multi-thread Tokio runtime. With no
    /// runtime, on a current-thread runtime, or in a `LocalSet`, compaction uses
    /// FIFO removal. In a `LocalSet`, the panic hook prints the message of the
    /// panic that the manager catches.
    pub fn set_compact_provider(&mut self, provider: Arc<dyn LLMProvider>) {
        self.compact_provider = Some(provider);
    }

    /// Set the model used for summarization.
    ///
    /// Without it, the OpenAI and Gemini providers use their default model, and
    /// each other provider gets `claude-haiku-5-5`.
    pub fn set_compact_model(&mut self, model: impl Into<String>) {
        self.compact_model = Some(model.into());
    }

    /// Set the system prompt
    pub fn set_system_prompt(&mut self, prompt: impl Into<String>) {
        let prompt = prompt.into();
        let new_tokens = self.tokenizer.count(&prompt);
        let old_tokens = self
            .system_prompt
            .as_ref()
            .map_or(0, |p| self.tokenizer.count(p));
        self.current_tokens =
            (self.current_tokens as i64 + new_tokens as i64 - old_tokens as i64) as u32;
        self.system_prompt = Some(prompt);
    }

    /// Add a message to the context
    pub fn add_message(&mut self, message: Message) {
        let tokens = self.estimate_message_tokens(&message);
        self.current_tokens += tokens;
        self.messages.push(message);

        if self.needs_compression() {
            self.compress();
        }
    }

    /// Add a user message
    pub fn add_user_message(&mut self, content: impl Into<String>) {
        self.add_message(Message::user(content));
    }

    /// Add an assistant message
    pub fn add_assistant_message(&mut self, content: impl Into<String>) {
        self.add_message(Message::assistant(content));
    }

    /// Add a tool result message
    pub fn add_tool_result(&mut self, tool_call_id: impl Into<String>, content: impl Into<String>) {
        self.add_message(Message::tool(tool_call_id, content));
    }

    /// Get all messages for LLM request
    pub fn get_messages(&self) -> Vec<Message> {
        let mut messages = Vec::new();
        if let Some(ref prompt) = self.system_prompt {
            messages.push(Message::system(prompt.clone()));
        }
        messages.extend(self.messages.clone());
        messages
    }

    /// Get available token budget for response
    pub fn available_tokens(&self) -> u32 {
        self.max_tokens
            .saturating_sub(self.current_tokens)
            .saturating_sub(self.reserved_tokens)
    }

    fn needs_compression(&self) -> bool {
        let threshold = (self.max_tokens as f64 * self.compact_threshold) as u32;
        self.current_tokens > threshold
    }

    /// Compress context. Tries LLM summarization first, falls back to FIFO.
    fn compress(&mut self) {
        if self.compact_provider.is_some() {
            if let Ok(()) = self.compress_with_summarization() {
                return;
            }
        }
        self.compress_fifo();
    }

    /// FIFO compression: remove oldest messages, respecting tool-call pairing
    fn compress_fifo(&mut self) {
        // Target 60% of max to leave headroom after compaction
        let target_tokens = (self.max_tokens as f64 * 0.60) as u32;
        let before = self.messages.len();

        while self.current_tokens > target_tokens {
            // The system messages stay: they hold the rules of the conversation.
            let Some(start) = self.messages.iter().position(|m| m.role != Role::System) else {
                break;
            };
            // Find the next removable chunk (respecting tool-call pairing)
            let end = start + self.paired_remove_count(start);
            // The recent messages stay. Without this, a call with many results could go
            // before its last result arrives, and that result would have no call.
            if end > self.messages.len().saturating_sub(self.keep_recent) {
                break;
            }
            let chunk: Vec<Message> = self.messages.drain(start..end).collect();
            let (system, removed): (Vec<_>, Vec<_>) =
                chunk.into_iter().partition(|m| m.role == Role::System);
            for message in &removed {
                let tokens = self.estimate_message_tokens(message);
                self.current_tokens = self.current_tokens.saturating_sub(tokens);
            }
            self.messages.splice(start..start, system);
        }
        let removed = self.messages.len() < before;
        // A provider sends the system messages apart, so they do not count.
        let first = self.messages.iter().position(|m| m.role != Role::System);
        let first = first.filter(|&i| removed && self.messages[i].role == Role::Assistant);
        if let Some(first) = first {
            let note = Message::user(REMOVED_NOTE);
            self.current_tokens += self.estimate_message_tokens(&note);
            self.messages.insert(first, note);
        }
    }

    /// The length of the chunk at `idx` that keeps tool-call pairs intact. A system
    /// message between a call and its results is inside the chunk.
    fn paired_remove_count(&self, idx: usize) -> usize {
        if idx >= self.messages.len() {
            return 0;
        }
        let msg = &self.messages[idx];

        // If this is an assistant message with tool_calls, also remove subsequent tool results
        if let (Role::Assistant, Some(tool_calls)) = (&msg.role, &msg.tool_calls) {
            let tool_call_ids: Vec<&str> = tool_calls.iter().map(|c| c.id.as_str()).collect();

            let mut count = 1; // the assistant message itself
            for j in (idx + 1)..self.messages.len() {
                if self.messages[j].role == Role::System {
                    continue;
                }
                if self.messages[j].role == Role::Tool {
                    if let Some(ref tcid) = self.messages[j].tool_call_id {
                        if tool_call_ids.contains(&tcid.as_str()) {
                            count = j - idx + 1;
                            continue;
                        }
                    }
                }
                break;
            }
            count
        } else if msg.role == Role::Tool {
            // Don't remove a tool result without its assistant message
            // (this shouldn't happen if we always start from the oldest)
            1
        } else {
            1
        }
    }

    /// LLM-based summarization compression
    fn compress_with_summarization(&mut self) -> AgentResult<()> {
        let provider = self.compact_provider.as_ref().unwrap().clone();
        let model = match &self.compact_model {
            Some(model) => model.clone(),
            // An empty name asks the provider for its default model.
            None if matches!(provider.provider_name(), "openai" | "google") => String::new(),
            None => DEFAULT_COMPACT_MODEL.to_string(),
        };

        // Identify compressible messages (skip recent, keep system prompt separate)
        // Move the cut back so that no tool result is kept without the
        // assistant message that holds its tool call.
        let mut compress_end = self.messages.len().saturating_sub(self.keep_recent);
        while compress_end > 0
            && matches!(self.messages.get(compress_end), Some(m) if m.role == Role::Tool)
        {
            compress_end -= 1;
        }
        // The system messages stay as they are, so they are not in the summary.
        let (system, to_summarize): (Vec<&Message>, Vec<&Message>) = self.messages[..compress_end]
            .iter()
            .partition(|m| m.role == Role::System);
        if to_summarize.is_empty() {
            return Err(AgentError::ContextOverflow);
        }

        // `block_in_place` panics outside a multi-thread runtime, and in a `LocalSet` on
        // one. No Tokio function tells the second case, so try it. Use FIFO there.
        let handle = tokio::runtime::Handle::try_current()
            .ok()
            .filter(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
            .filter(|_| std::panic::catch_unwind(|| tokio::task::block_in_place(|| ())).is_ok())
            .ok_or_else(|| {
                AgentError::ConfigError(
                    "LLM summarization needs a multi-thread Tokio runtime".into(),
                )
            })?;

        // Build summarization prompt
        let conversation_text: String = to_summarize
            .iter()
            .map(|m| {
                let mut text = format!("[{:?}]: {}", m.role, m.content);
                for call in m.tool_calls.iter().flatten() {
                    text.push_str(&format!("\n[Tool call]: {} {}", call.name, call.arguments));
                }
                text
            })
            .collect::<Vec<_>>()
            .join("\n");

        let summary_prompt = format!(
            concat!(
                "Summarize this conversation concisely, preserving:\n",
                "- Key decisions made\n",
                "- Important variables/values mentioned\n",
                "- Goals and current state\n",
                "- Tool call results (outcomes only, not full output)\n\n",
                "Conversation:\n{}\n\n",
                "Provide a concise summary:"
            ),
            conversation_text
        );

        // Execute summarization synchronously using tokio
        let request = CompletionRequest::new(vec![Message::user(summary_prompt)], &model)
            .with_max_tokens(COMPACT_MAX_TOKENS);

        let response = tokio::task::block_in_place(|| handle.block_on(provider.complete(request)))?;
        // An empty summary would lose the old messages with no trace: use FIFO.
        if response.content.trim().is_empty() {
            return Err(AgentError::MalformedLLMResponse(
                "the summary is empty".into(),
            ));
        }

        // Replace old messages with summary. It is a user message: it holds text of the
        // conversation, so it must not have the authority of the system prompt.
        let summary_message = Message::user(format!("[Context Summary]: {}", response.content));

        let mut messages: Vec<Message> = system.into_iter().cloned().collect();
        messages.push(summary_message);
        messages.extend_from_slice(&self.messages[compress_end..]);
        self.messages = messages;

        // Recalculate tokens
        self.recalculate_tokens();

        Ok(())
    }

    fn recalculate_tokens(&mut self) {
        self.current_tokens = self
            .system_prompt
            .as_ref()
            .map_or(0, |p| self.tokenizer.count(p));
        for msg in &self.messages {
            self.current_tokens += self.estimate_message_tokens(msg);
        }
    }

    fn estimate_message_tokens(&self, message: &Message) -> u32 {
        let base = self.tokenizer.count(&message.content);
        let tool_calls = message
            .tool_calls
            .as_ref()
            .map(|calls| {
                calls
                    .iter()
                    .map(|c| {
                        self.tokenizer.count(&c.name)
                            + self.tokenizer.count(&c.arguments.to_string())
                    })
                    .sum::<u32>()
            })
            .unwrap_or(0);

        base + tool_calls + 4 // 4 = per-message overhead (role, separators)
    }

    /// Clear all messages (keep system prompt)
    pub fn clear(&mut self) {
        self.messages.clear();
        self.current_tokens = self
            .system_prompt
            .as_ref()
            .map_or(0, |p| self.tokenizer.count(p));
    }

    /// Get message count
    pub fn message_count(&self) -> usize {
        self.messages.len()
    }

    /// Get estimated current token count
    pub fn current_token_count(&self) -> u32 {
        self.current_tokens
    }

    /// Set metadata
    pub fn set_metadata(&mut self, key: impl Into<String>, value: serde_json::Value) {
        self.metadata.insert(key.into(), value);
    }

    /// Get metadata
    pub fn get_metadata(&self, key: &str) -> Option<&serde_json::Value> {
        self.metadata.get(key)
    }

    /// Get current context statistics
    pub fn stats(&self) -> ContextStats {
        ContextStats {
            message_count: self.messages.len(),
            estimated_tokens: self.current_tokens,
            max_tokens: self.max_tokens,
            available_tokens: self.available_tokens(),
            compression_triggered: false,
        }
    }
}

/// Statistics about context usage
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ContextStats {
    /// Number of messages in the context.
    pub message_count: usize,
    /// Estimated number of tokens that the messages use.
    pub estimated_tokens: u32,
    /// Token limit of the context.
    pub max_tokens: u32,
    /// Tokens that remain for the reply.
    pub available_tokens: u32,
    /// `true` when compression ran. [`ContextManager::stats`] always sets this to `false`.
    pub compression_triggered: bool,
}

impl ContextStats {
    /// Create statistics from the message count and the token counts.
    /// `compression_triggered` is `false`.
    pub fn new(
        message_count: usize,
        estimated_tokens: u32,
        max_tokens: u32,
        available_tokens: u32,
    ) -> Self {
        Self {
            message_count,
            estimated_tokens,
            max_tokens,
            available_tokens,
            compression_triggered: false,
        }
    }

    /// Set whether compression ran.
    pub fn with_compression_triggered(mut self, compression_triggered: bool) -> Self {
        self.compression_triggered = compression_triggered;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// System messages are never removed, and one between a call and its result stays in
    /// the chunk of the call.
    #[test]
    fn fifo_stops_at_system_messages_and_counts_one_inside_a_chunk() {
        let mut ctx = ContextManager::new(10);
        ctx.add_message(Message::system("word ".repeat(100)));
        assert_eq!(ctx.message_count(), 1);

        let call = crate::types::ToolCall::new("t", "read", serde_json::json!({}));
        ctx.messages = vec![
            Message::assistant("").with_tool_calls(vec![call]),
            Message::system("rules"),
            Message::tool("t", "r"),
        ];
        assert_eq!(ctx.paired_remove_count(0), 3);
    }

    /// Many large results of one parallel call: the call stays with its results (#1659).
    #[test]
    fn fifo_keeps_the_call_of_the_recent_results() {
        let mut ctx = ContextManager::new(1000);
        ctx.add_user_message("word ".repeat(300));
        let calls = (0..7)
            .map(|i| crate::types::ToolCall::new(format!("t{i}"), "read", serde_json::json!({})))
            .collect();
        ctx.add_message(Message::assistant("").with_tool_calls(calls));
        for i in 0..7 {
            ctx.add_tool_result(format!("t{i}"), "word ".repeat(150));
            let messages = ctx.get_messages();
            let call = messages.iter().position(|m| m.tool_calls.is_some());
            let result = messages.iter().position(|m| m.role == Role::Tool);
            assert!(call.is_some() && call < result, "after result {i}");
            assert!(messages.len() >= DEFAULT_KEEP_RECENT.min(i + 2));
        }
    }

    #[test]
    fn test_context_manager_creation() {
        let ctx = ContextManager::new(10000);
        assert_eq!(ctx.message_count(), 0);
        assert!(ctx.available_tokens() > 0);
    }

    #[test]
    fn test_add_messages() {
        let mut ctx = ContextManager::new(10000);
        ctx.add_user_message("Hello");
        ctx.add_assistant_message("Hi there!");

        assert_eq!(ctx.message_count(), 2);
        let messages = ctx.get_messages();
        assert_eq!(messages.len(), 2);
    }

    #[test]
    fn test_system_prompt() {
        let mut ctx = ContextManager::new(10000);
        ctx.set_system_prompt("You are a helpful assistant.");
        ctx.add_user_message("Hello");

        let messages = ctx.get_messages();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, Role::System);
    }

    #[test]
    fn test_clear() {
        let mut ctx = ContextManager::new(10000);
        ctx.set_system_prompt("System");
        ctx.add_user_message("Hello");
        ctx.add_assistant_message("Hi");

        ctx.clear();
        assert_eq!(ctx.message_count(), 0);

        let messages = ctx.get_messages();
        assert_eq!(messages.len(), 1); // system prompt only
    }

    #[test]
    fn test_for_model_openai() {
        let ctx = ContextManager::for_model("gpt-4o", 128_000);
        assert_eq!(ctx.model(), "gpt-4o");
    }

    #[test]
    fn test_compress_fifo_keeps_recent() {
        // Use a budget small enough to trigger compression but > reserved_tokens
        let mut ctx = ContextManager::new(10_000);
        ctx.reserved_tokens = 100;

        // Add many large messages to exceed 80% threshold (8000 tokens)
        // Each message ~250 chars = ~62 tokens + 4 overhead = ~66 tokens
        // 130 messages * 66 tokens ≈ 8580 tokens, exceeding 8000 threshold
        let big_msg = "x".repeat(250);
        for _ in 0..130 {
            ctx.add_user_message(&big_msg);
        }

        // After compression, should have fewer than 130 messages
        let count = ctx.message_count();
        assert!(count < 130, "expected <130 but got {}", count);
        // Should keep at least keep_recent messages
        assert!(ctx.message_count() >= ctx.keep_recent);
    }

    #[test]
    fn test_tool_call_pairing() {
        let _ctx = ContextManager::new(10000);

        // Create an assistant message with tool calls
        let mut assistant_msg = Message::assistant("Let me check.");
        assistant_msg.tool_calls = Some(vec![crate::types::ToolCall {
            id: "call_1".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({"path": "test.txt"}),
            thought_signature: None,
        }]);

        let messages = vec![
            Message::user("Hello"),
            assistant_msg,
            Message::tool("call_1", "file contents here"),
            Message::user("Thanks"),
        ];

        // Check paired_remove_count
        let mut test_ctx = ContextManager::new(10000);
        for m in messages {
            test_ctx.messages.push(m);
        }

        // At idx 1 (assistant with tool_calls), should remove 2 (assistant + tool result)
        assert_eq!(test_ctx.paired_remove_count(1), 2);
        // At idx 0 (plain user message), should remove 1
        assert_eq!(test_ctx.paired_remove_count(0), 1);
    }

    #[test]
    fn paired_remove_count_out_of_range_and_unmatched_tool_result() {
        let mut ctx = ContextManager::new(10000);
        ctx.add_user_message("u");

        // Index past the end removes nothing.
        assert_eq!(ctx.paired_remove_count(5), 0);

        // The tool result has another call id, so the chunk stops at the assistant.
        let mut assistant = Message::assistant("");
        assistant.tool_calls = Some(vec![crate::types::ToolCall {
            id: "c1".to_string(),
            name: "t".to_string(),
            arguments: serde_json::json!({}),
            thought_signature: None,
        }]);
        ctx.messages.push(assistant);
        ctx.messages.push(Message::tool("other", "r"));
        assert_eq!(ctx.paired_remove_count(1), 1);
    }

    #[test]
    fn paired_remove_count_stops_at_tool_result_without_id() {
        let mut ctx = ContextManager::new(10000);

        // An assistant message with a tool call, followed by a tool result with no tool_call_id.
        let mut assistant = Message::assistant("");
        assistant.tool_calls = Some(vec![crate::types::ToolCall {
            id: "c1".to_string(),
            name: "t".to_string(),
            arguments: serde_json::json!({}),
            thought_signature: None,
        }]);
        let mut orphan = Message::tool("c1", "r");
        orphan.tool_call_id = None;
        ctx.messages.push(assistant);
        ctx.messages.push(orphan);

        // The tool result cannot be matched, so the chunk is only the assistant message.
        assert_eq!(ctx.paired_remove_count(0), 1);
    }

    /// A system message at the start does not hide the missing user message (#1686).
    #[test]
    fn fifo_puts_a_user_message_after_a_system_message() {
        let mut ctx = ContextManager::new(1000);
        ctx.keep_recent = 3;
        ctx.add_user_message("word ".repeat(900));
        ctx.add_message(Message::system("rules"));
        let call = crate::types::ToolCall::new("t", "read", serde_json::json!({}));
        ctx.add_message(Message::assistant("").with_tool_calls(vec![call]));
        ctx.add_tool_result("t", "word ".repeat(200));
        let roles: Vec<_> = ctx.get_messages().iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [Role::System, Role::User, Role::Assistant, Role::Tool]
        );
        assert_eq!(ctx.get_messages()[1].content, REMOVED_NOTE);
    }

    #[test]
    fn paired_remove_count_orphan_tool_result_at_front_is_removed_alone() {
        let mut ctx = ContextManager::new(10000);
        ctx.messages.push(Message::tool("c9", "r"));

        // A tool result at the front has no assistant message to pair with: one message.
        assert_eq!(ctx.paired_remove_count(0), 1);
        assert_eq!(ctx.messages[0].role, Role::Tool);
    }

    /// A loop of tool calls: the history never starts with a call after a removal (#1684).
    #[test]
    fn fifo_puts_a_user_message_before_the_first_call() {
        let mut ctx = ContextManager::new(1000);
        ctx.add_user_message("word ".repeat(100));
        for i in 0..20 {
            let call =
                crate::types::ToolCall::new(format!("t{i}"), "read", serde_json::json!({"n": i}));
            ctx.add_message(Message::assistant("").with_tool_calls(vec![call]));
            ctx.add_tool_result(format!("t{i}"), "word ".repeat(100));
            let messages = ctx.get_messages();
            assert_eq!(messages[0].role, Role::User, "after call {i}");
            let notes = messages.iter().filter(|m| m.content == REMOVED_NOTE);
            assert!(notes.count() <= 1);
            let counted = ctx.current_token_count();
            ctx.recalculate_tokens();
            assert_eq!(ctx.current_token_count(), counted);
        }
        assert_eq!(ctx.get_messages()[0].content, REMOVED_NOTE);
    }
}
