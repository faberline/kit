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

pub use claude::ClaudeProvider;
pub use gemini::GeminiProvider;
pub use openai::OpenAIProvider;
pub use provider::{
    CompletionRequest, CompletionResponse, LLMProvider, StreamChunk, StreamResponse, ToolDefinition,
};
