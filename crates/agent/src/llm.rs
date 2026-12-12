//! LLM provider interface

pub(crate) mod base_url;
mod claude;
mod gemini;
mod gemini_stream;
mod openai;
mod openai_stream;
mod provider;
mod sse;
#[cfg(test)]
mod test_server;

/// Limit in seconds for one request without a stream. A model that thinks can
/// need minutes for a long reply.
const REQUEST_TIMEOUT_SECS: f64 = 600.0;

pub use claude::ClaudeProvider;
pub use gemini::GeminiProvider;
pub(crate) use openai::gpt_generation;
pub use openai::OpenAIProvider;
pub use provider::{
    CompletionRequest, CompletionResponse, LLMProvider, StreamChunk, StreamResponse, ToolDefinition,
};
