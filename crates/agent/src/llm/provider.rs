use crate::error::{AgentError, AgentResult};
use crate::types::{Message, TokenUsage, ToolCall};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// LLM completion request
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CompletionRequest {
    /// Conversation so far, oldest message first.
    pub messages: Vec<Message>,
    /// Model identifier the provider sends to its API.
    pub model: String,

    /// Sampling temperature. `None` leaves the provider default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Upper limit of tokens in the reply. `None` leaves the provider default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,

    /// Nucleus sampling value. `None` leaves the provider default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Sequences that end the reply. `None` sets no stop sequence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,

    /// `true` when the caller asks for a streamed reply. Defaults to `false`.
    #[serde(default)]
    pub stream: bool,

    /// Tools the model can call. `None` offers no tools.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,

    /// JSON Schema for structured output. Provider-specific handling:
    /// - OpenAI: response_format with json_schema
    /// - Claude: tool-use with schema as single tool; `complete_stream` returns
    ///   `AgentError::NotSupported` when a schema is set
    /// - Gemini: response_mime_type + response_schema
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_schema: Option<serde_json::Value>,

    /// Provider-specific extra request fields, keyed by field name.
    ///
    /// The built-in providers add each one to the top level of the request body, for example
    /// `output_config` for Claude, `seed` for OpenAI or `safetySettings` for Gemini. A field that
    /// the provider makes from the other fields of this struct does not change, but an extra
    /// object such as `generationConfig` adds its other inner fields. Gemini reads
    /// `response_mime_type` and `response_schema` as a part of `generationConfig`.
    #[serde(default)]
    pub extras: HashMap<String, serde_json::Value>,
}

/// Tool definition for LLM function calling
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolDefinition {
    /// Tool name. The model uses this name in a tool call.
    pub name: String,
    /// Plain-text description that tells the model what the tool does.
    pub description: String,
    /// JSON Schema of the tool arguments.
    pub parameters: serde_json::Value,
}

/// LLM completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CompletionResponse {
    /// Text of the reply.
    pub content: String,

    /// Tool calls the model asks for. `None` when the reply has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,

    /// Reason the provider gave for the end of the reply, for example `stop`.
    ///
    /// `ClaudeProvider` gives `unknown` for a reason that it does not know and for `pause_turn`,
    /// and the reply has the text up to there. `GeminiProvider` returns an error for a reason that
    /// it does not know, because Gemini then sends no usable text.
    ///
    /// A reply with tool calls has `tool_calls` from Claude and OpenAI, but `stop` from Gemini, in
    /// a stream too. Read `tool_calls` to know if the model calls a tool.
    pub finish_reason: String,
    /// Token counts for this call.
    pub usage: TokenUsage,
    /// Model that made the reply.
    pub model: String,

    /// Provider-specific extra response fields, keyed by field name.
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

/// Adds the `extras` of the request to `body`. A field that `body` has, or a name in `own`, stays.
/// When both are objects, the extra one adds the inner fields that `body` does not have.
pub(super) fn add_extras(body: &mut serde_json::Value, request: &CompletionRequest, own: &[&str]) {
    for (name, value) in &request.extras {
        if own.contains(&name.as_str()) {
            continue;
        }
        match (body.get_mut(name), value) {
            (None, _) => body[name] = value.clone(),
            (Some(serde_json::Value::Object(own)), serde_json::Value::Object(extra)) => {
                for (name, value) in extra {
                    own.entry(name).or_insert_with(|| value.clone());
                }
            }
            _ => {}
        }
    }
}

/// Streaming chunk from LLM
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StreamChunk {
    /// Text of this chunk.
    pub content: String,

    /// Tool calls in this chunk. `None` when the chunk has none. The built-in providers
    /// give a call only after they read why the reply stopped, so a reply that was
    /// refused or blocked gives no call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,

    /// Reason the stream ended. `None` until the provider reports one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,

    /// `true` for the last chunk of the stream. A stream of the built-in providers that
    /// ends with no such chunk gives an error: the server cut the reply.
    pub is_final: bool,
}

/// Unified streaming response wrapper
pub type StreamResponse =
    std::pin::Pin<Box<dyn futures::Stream<Item = AgentResult<StreamChunk>> + Send>>;

/// Unified LLM provider trait
///
/// # Examples
///
/// ```
/// use agent::llm::{CompletionRequest, CompletionResponse, LLMProvider, StreamResponse};
/// use agent::{AgentError, AgentResult};
/// use async_trait::async_trait;
///
/// struct Offline;
///
/// #[async_trait]
/// impl LLMProvider for Offline {
///     fn provider_name(&self) -> &str {
///         "offline"
///     }
///     fn supported_models(&self) -> Vec<String> {
///         vec!["m1".to_string()]
///     }
///     async fn complete(&self, _r: CompletionRequest) -> AgentResult<CompletionResponse> {
///         Err(AgentError::LLMError("offline".to_string()))
///     }
///     async fn complete_stream(&self, _r: CompletionRequest) -> AgentResult<StreamResponse> {
///         Err(AgentError::NotSupported("stream".to_string()))
///     }
/// }
///
/// assert!(Offline.validate_model("m1").is_ok());
/// assert!(matches!(
///     Offline.validate_model("other"),
///     Err(AgentError::ModelNotFound(_))
/// ));
/// ```
#[async_trait]
pub trait LLMProvider: Send + Sync {
    /// Short name of the provider, for example `openai`.
    fn provider_name(&self) -> &str;
    /// Model identifiers this provider accepts.
    fn supported_models(&self) -> Vec<String>;
    /// Send one request and wait for the whole reply.
    ///
    /// # Errors
    ///
    /// Returns an [`AgentError`] when the call fails. The error kind depends on
    /// the provider.
    async fn complete(&self, request: CompletionRequest) -> AgentResult<CompletionResponse>;
    /// Send one request and return the reply as a stream of chunks.
    ///
    /// # Errors
    ///
    /// Returns an [`AgentError`] when the call cannot start. A provider that has no
    /// streaming support returns an error.
    async fn complete_stream(&self, request: CompletionRequest) -> AgentResult<StreamResponse>;

    /// Check that `model` is in [`supported_models`](Self::supported_models).
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::ModelNotFound`] when the model is not in the list.
    fn validate_model(&self, model: &str) -> AgentResult<()> {
        if self.supported_models().contains(&model.to_string()) {
            Ok(())
        } else {
            Err(AgentError::ModelNotFound(format!(
                "Model '{}' is not supported by provider '{}'",
                model,
                self.provider_name()
            )))
        }
    }
}

impl CompletionRequest {
    /// Create a request with the given messages and model.
    ///
    /// All optional fields are unset, `stream` is `false`, and `extras` is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::llm::CompletionRequest;
    /// use agent::types::Message;
    ///
    /// let request = CompletionRequest::new(vec![Message::user("Hi")], "my-model");
    /// assert_eq!(request.model, "my-model");
    /// assert_eq!(request.messages.len(), 1);
    /// assert!(request.temperature.is_none());
    /// assert!(!request.stream);
    /// ```
    pub fn new(messages: Vec<Message>, model: impl Into<String>) -> Self {
        Self {
            messages,
            model: model.into(),
            temperature: None,
            max_tokens: None,
            top_p: None,
            stop: None,
            stream: false,
            tools: None,
            response_schema: None,
            extras: HashMap::new(),
        }
    }

    /// Set the sampling temperature.
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Set the limit of tokens in the reply.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Set the nucleus sampling value.
    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Set the stop sequences.
    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Set the tools the model can call.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Set whether the caller asks for a streamed reply.
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Set the JSON Schema that the reply must match.
    pub fn with_response_schema(mut self, schema: serde_json::Value) -> Self {
        self.response_schema = Some(schema);
        self
    }

    /// Add one provider-specific extra field. An existing entry with the same key is replaced.
    pub fn with_extra(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.extras.insert(key.into(), value);
        self
    }
}

impl ToolDefinition {
    /// Create a tool definition with a name, a description and the JSON Schema
    /// of the arguments.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

impl CompletionResponse {
    /// Create a reply with a text and the model that made it.
    ///
    /// The reply has no tool calls, `finish_reason` is `stop`, the token counts
    /// are zero and `metadata` is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::llm::CompletionResponse;
    /// use agent::types::{TokenUsage, ToolCall};
    ///
    /// let call = ToolCall::new("call_1", "add", serde_json::json!({"a": 1}));
    /// let response = CompletionResponse::new("", "my-model")
    ///     .with_tool_calls(vec![call])
    ///     .with_finish_reason("tool_calls")
    ///     .with_usage(TokenUsage::new(10, 5, 15));
    /// assert_eq!(response.model, "my-model");
    /// assert_eq!(response.finish_reason, "tool_calls");
    /// assert_eq!(response.usage.total_tokens, 15);
    /// ```
    pub fn new(content: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            tool_calls: None,
            finish_reason: "stop".to_string(),
            usage: TokenUsage::default(),
            model: model.into(),
            metadata: HashMap::new(),
        }
    }

    /// Set the tool calls that the model asks for.
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = Some(tool_calls);
        self
    }

    /// Set the reason for the end of the reply.
    pub fn with_finish_reason(mut self, finish_reason: impl Into<String>) -> Self {
        self.finish_reason = finish_reason.into();
        self
    }

    /// Set the token counts.
    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = usage;
        self
    }

    /// Add one metadata entry. An existing entry with the same key is replaced.
    pub fn with_metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }
}

impl StreamChunk {
    /// Create a chunk with a text. It is not the final chunk.
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            tool_calls: None,
            finish_reason: None,
            is_final: false,
        }
    }

    /// Set the tool calls in this chunk.
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = Some(tool_calls);
        self
    }

    /// Set the reason the stream ended.
    pub fn with_finish_reason(mut self, finish_reason: impl Into<String>) -> Self {
        self.finish_reason = Some(finish_reason.into());
        self
    }

    /// Set whether this is the last chunk of the stream.
    pub fn with_is_final(mut self, is_final: bool) -> Self {
        self.is_final = is_final;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builders_set_top_p_and_stop() {
        let request = CompletionRequest::new(vec![], "m")
            .with_top_p(0.5)
            .with_stop(vec!["END".to_string()]);
        assert_eq!(request.top_p, Some(0.5));
        assert_eq!(request.stop, Some(vec!["END".to_string()]));
    }
}
