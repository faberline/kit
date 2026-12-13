use super::provider::{
    add_extras, CompletionRequest, CompletionResponse, LLMProvider, StreamChunk, StreamResponse,
    ToolDefinition,
};
use super::sse::{parse_sse_stream, EventParser, SseFramer, MAX_SSE_EVENT_BYTES};
use crate::error::{AgentError, AgentResult};
use crate::types::{Message, Role, TokenUsage, ToolCall};
use async_trait::async_trait;
use futures::StreamExt;
use kit_http::client::{HttpClient, HttpClientConfig, HttpError, HttpMethod, RequestBuilder};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tracing::debug;

/// Anthropic Claude LLM provider
pub struct ClaudeProvider {
    client: Arc<HttpClient>,
    /// Client for streams: a long ceiling, because the idle timeout is the real limit.
    stream_client: Arc<HttpClient>,
    api_key: String,
    default_model: String,
    stream_idle_timeout: std::time::Duration,
}

impl ClaudeProvider {
    /// Create a provider for the Anthropic API with the given API key.
    ///
    /// This call makes no network request.
    ///
    /// # Errors
    ///
    /// Returns an error when the HTTP client cannot be built.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::llm::{ClaudeProvider, LLMProvider};
    ///
    /// let provider = ClaudeProvider::new("test-key").unwrap();
    /// assert_eq!(provider.provider_name(), "anthropic");
    /// ```
    pub fn new(api_key: impl Into<String>) -> AgentResult<Self> {
        Self::with_base_url(api_key, "https://api.anthropic.com")
    }

    /// Create with a custom base URL (e.g., internal gateway).
    /// Returns an error when the URL scheme is not `https`, unless the host is `localhost`, `127.0.0.1` or `::1`. Redirects are not followed.
    pub fn with_base_url(
        api_key: impl Into<String>,
        base_url: impl Into<String>,
    ) -> AgentResult<Self> {
        let base_url: String = base_url.into();
        super::base_url::check_base_url(&base_url)?;
        let config = HttpClientConfig::new()
            .base_url(base_url.clone())
            .timeout_secs(super::REQUEST_TIMEOUT_SECS)
            .follow_redirects(false)
            .retry(kit_http::client::config::RetryConfig::default());
        let stream_config = HttpClientConfig::new()
            .base_url(base_url)
            .timeout_secs(3600.0)
            .follow_redirects(false);

        let client = HttpClient::new(config)?;
        let stream_client = HttpClient::new(stream_config)?;

        Ok(Self {
            client: Arc::new(client),
            stream_client: Arc::new(stream_client),
            api_key: api_key.into(),
            default_model: "claude-sonnet-5-5".to_string(),
            stream_idle_timeout: std::time::Duration::from_secs(60),
        })
    }

    /// Set the model that the provider uses when a request names none.
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    /// Set the longest time without a byte from the server in a stream.
    ///
    /// A `ping` event counts as a byte, so a model can think for longer.
    pub fn with_stream_idle_timeout(mut self, d: std::time::Duration) -> Self {
        self.stream_idle_timeout = d;
        self
    }

    fn convert_message(&self, msg: &Message) -> AgentResult<ClaudeMessage> {
        match msg.role {
            Role::System => Err(AgentError::InvalidRequest(
                "System messages should be passed as system parameter".to_string(),
            )),
            Role::User => {
                let text = msg.content.clone();
                let has_text = !text.trim().is_empty();
                let content = has_text.then_some(ClaudeContent::Text { text });
                Ok(ClaudeMessage {
                    role: "user".to_string(),
                    content: content.into_iter().collect(),
                })
            }
            Role::Assistant => {
                let mut content = vec![];

                // Claude can write only a line break before a tool call, but refuses a request that
                // has a text of white space.
                if !msg.content.trim().is_empty() {
                    content.push(ClaudeContent::Text {
                        text: msg.content.clone(),
                    });
                }

                if let Some(tool_calls) = &msg.tool_calls {
                    for tool_call in tool_calls {
                        content.push(ClaudeContent::ToolUse {
                            id: tool_call.id.clone(),
                            name: tool_call.name.clone(),
                            input: tool_call.arguments.clone(),
                        });
                    }
                }

                Ok(ClaudeMessage {
                    role: "assistant".to_string(),
                    content,
                })
            }
            Role::Tool => Ok(ClaudeMessage {
                role: "user".to_string(),
                content: vec![ClaudeContent::ToolResult {
                    tool_use_id: msg
                        .tool_call_id
                        .clone()
                        .unwrap_or_else(|| "unknown".to_string()),
                    content: msg.content.clone(),
                }],
            }),
        }
    }

    fn convert_tool(&self, tool: &ToolDefinition) -> ClaudeTool {
        ClaudeTool {
            name: tool.name.clone(),
            description: tool.description.clone(),
            input_schema: tool.parameters.clone(),
        }
    }

    fn build_request(&self, url: &str, body: serde_json::Value) -> RequestBuilder {
        RequestBuilder::new(HttpMethod::Post, url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .json_value(body)
    }

    /// Split `messages` into the system text and the Claude messages.
    ///
    /// The results of parallel tool calls go into one user message. A message that is empty or only
    /// white space is left out, because Claude refuses such content. It is an error when no message
    /// is left, or when an assistant message becomes the last one, because Claude then continues
    /// that message.
    fn convert_messages(&self, messages: &[Message]) -> AgentResult<(String, Vec<ClaudeMessage>)> {
        let mut system = String::new();
        let mut out: Vec<ClaudeMessage> = Vec::new();
        let mut after_tool = false;
        let mut user_left_out = false;
        for msg in messages {
            if msg.role == Role::System {
                if !system.is_empty() {
                    system.push_str("\n\n");
                }
                system.push_str(&msg.content);
                continue;
            }
            let converted = self.convert_message(msg)?;
            if converted.content.is_empty() {
                user_left_out |= msg.role == Role::User;
                continue;
            }
            user_left_out = false;
            let is_tool = msg.role == Role::Tool;
            match out.last_mut() {
                Some(last) if is_tool && after_tool => last.content.extend(converted.content),
                _ => out.push(converted),
            }
            after_tool = is_tool;
        }
        if out.is_empty() && !messages.is_empty() {
            return Err(AgentError::InvalidRequest(
                "no user or assistant message has text".to_string(),
            ));
        }
        if user_left_out && out.last().is_some_and(|last| last.role == "assistant") {
            return Err(AgentError::InvalidRequest(
                "the last user message has no text".to_string(),
            ));
        }
        Ok((system, out))
    }

    fn build_completion_body(
        &self,
        request: &CompletionRequest,
        model: &str,
    ) -> AgentResult<(serde_json::Value, bool)> {
        let (system_content, claude_messages) = self.convert_messages(&request.messages)?;

        // Build tools list; optionally inject __structured_output for schema requests.
        let mut all_tools: Vec<ClaudeTool> = request
            .tools
            .as_ref()
            .map(|tools| tools.iter().map(|t| self.convert_tool(t)).collect())
            .unwrap_or_default();

        // Detect if structured output is requested
        let is_structured = request.response_schema.is_some()
            || all_tools.iter().any(|t| t.name == "__structured_output");

        // If response_schema set and tool not yet injected, inject it now.
        if let Some(ref schema) = request.response_schema {
            if !all_tools.iter().any(|t| t.name == "__structured_output") {
                all_tools.push(ClaudeTool {
                    name: "__structured_output".to_string(),
                    description: "Extract structured data matching the required JSON schema. \
                        You MUST call this tool with all extracted data."
                        .to_string(),
                    input_schema: schema.clone(),
                });
            }
        }

        let mut body = serde_json::json!({
            "model": model,
            "messages": claude_messages,
        });

        if !system_content.is_empty() {
            body["system"] = serde_json::Value::String(system_content);
        }

        if let Some(temp) = request.temperature {
            body["temperature"] = serde_json::json!(temp);
        }
        apply_sampling_options(&mut body, request);
        add_body_extras(&mut body, request);

        if !all_tools.is_empty() {
            body["tools"] = serde_json::json!(all_tools);
        }

        // Force the structured output tool when structured output is requested
        if is_structured {
            // Force the schema tool only when it is the only tool; otherwise let
            // the model call the agent's tools too. Some models refuse a forced
            // tool: there the tool description asks for the call, and a text
            // reply is checked against the schema like any other reply.
            let only_structured =
                all_tools.len() == 1 && all_tools[0].name == "__structured_output";
            body["tool_choice"] = if only_structured && accepts_forced_tool(model) {
                serde_json::json!({"type": "tool", "name": "__structured_output"})
            } else {
                serde_json::json!({"type": "auto"})
            };
        }

        Ok((body, is_structured))
    }
}

/// Adds `max_tokens` and the extra fields. Claude refuses a request without `max_tokens`.
fn add_body_extras(body: &mut serde_json::Value, request: &CompletionRequest) {
    if let Some(max_tokens) = request.max_tokens {
        body["max_tokens"] = serde_json::json!(max_tokens);
    }
    add_extras(body, request, &["tools", "system", "stream"]);
    if body.get("max_tokens").is_none() {
        body["max_tokens"] = serde_json::json!(DEFAULT_MAX_TOKENS);
    }
}

#[async_trait]
impl LLMProvider for ClaudeProvider {
    fn provider_name(&self) -> &str {
        "anthropic"
    }

    fn supported_models(&self) -> Vec<String> {
        [
            "claude-fable-5-2",
            "claude-fable-5-1",
            "claude-fable-5",
            "claude-opus-5-5",
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-opus-4-6",
            "claude-sonnet-5-5",
            "claude-sonnet-5",
            "claude-sonnet-4-6",
            "claude-haiku-5-5",
            "claude-haiku-4-5",
        ]
        .map(String::from)
        .to_vec()
    }

    async fn complete(&self, request: CompletionRequest) -> AgentResult<CompletionResponse> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };

        debug!("Claude completion request: model={}", model);

        let (body, is_structured) = self.build_completion_body(&request, &model)?;

        let builder = self.build_request("/v1/messages", body);
        let response = self
            .client
            .execute_builder(builder)
            .await
            .map_err(|e| AgentError::HttpError(redact(&e.to_string(), &self.api_key)))?;

        if !response.is_success() {
            let error_text = error_body_text(response.text());
            let error_text = redact(&error_text, &self.api_key);
            return Err(AgentError::ApiError(format!(
                "Claude API error ({}): {}",
                response.status_code, error_text
            )));
        }

        let response_text = response.text()?;
        let claude_response: ClaudeResponse = serde_json::from_str(&response_text)?;

        map_response(claude_response, is_structured)
    }

    async fn complete_stream(&self, request: CompletionRequest) -> AgentResult<StreamResponse> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };

        // The stream parser does not turn the schema tool into text, so it cannot
        // honor a schema. Say so, and do not stream free text without the schema.
        if request.response_schema.is_some() {
            return Err(AgentError::NotSupported(
                "response_schema with complete_stream on Claude".to_string(),
            ));
        }

        debug!("Claude streaming request: model={}", model);

        let (system_content, claude_messages) = self.convert_messages(&request.messages)?;

        let tools: Option<Vec<ClaudeTool>> = request
            .tools
            .as_ref()
            .map(|tools| tools.iter().map(|t| self.convert_tool(t)).collect());

        let mut body = serde_json::json!({
            "model": model,
            "messages": claude_messages,
            "stream": true,
        });

        if !system_content.is_empty() {
            body["system"] = serde_json::Value::String(system_content);
        }

        if let Some(temp) = request.temperature {
            body["temperature"] = serde_json::json!(temp);
        }
        apply_sampling_options(&mut body, &request);
        add_body_extras(&mut body, &request);

        if let Some(tools) = tools {
            body["tools"] = serde_json::json!(tools);
        }

        let builder = self.build_request("/v1/messages", body);
        let byte_stream = self
            .stream_client
            .execute_builder_stream(builder)
            .await
            .map_err(|e| match e {
                HttpError::Status { code, message } => AgentError::ApiError(format!(
                    "Claude API error ({code}): {}",
                    redact(&message, &self.api_key)
                )),
                other => AgentError::HttpError(redact(&other.to_string(), &self.api_key)),
            })?;

        let chunk_stream = Box::pin(parse_claude_sse_stream(
            byte_stream,
            self.stream_idle_timeout,
        ));
        let chunk_stream = redact_stream_errors(chunk_stream, self.api_key.clone());

        Ok(Box::pin(chunk_stream))
    }
}

/// The limit of tokens in a reply when the request sets none. Claude needs a
/// limit, and the tokens that a model thinks with count too.
const DEFAULT_MAX_TOKENS: u32 = 16_000;

/// The error for a reply that the safety checks of Claude stopped.
const REFUSAL: &str = "Claude refused the request: stop_reason=refusal";

/// False for a model that answers HTTP 400 to a forced `tool_choice`.
fn accepts_forced_tool(model: &str) -> bool {
    ![
        "fable-5-1",
        "fable-5-2",
        "mythos-5-1",
        "mythos-5-2",
        "opus-5-5",
        "sonnet-5-5",
    ]
    .iter()
    .any(|name| model.contains(name))
}

/// Send `top_p` and `stop_sequences` when the request sets them.
fn apply_sampling_options(body: &mut serde_json::Value, request: &CompletionRequest) {
    if let Some(top_p) = request.top_p {
        body["top_p"] = serde_json::json!(top_p);
    }
    if let Some(stop) = &request.stop {
        body["stop_sequences"] = serde_json::json!(stop);
    }
}

fn map_response(
    claude_response: ClaudeResponse,
    is_structured: bool,
) -> AgentResult<CompletionResponse> {
    if claude_response.stop_reason.as_deref() == Some("refusal") {
        return Err(AgentError::ApiError(REFUSAL.to_string()));
    }

    // The server sends the counts. A large count must not overflow (#595).
    let input = claude_response.usage.input_tokens;
    let output = claude_response.usage.output_tokens;
    let mut content = String::new();
    let mut structured = None;
    let mut tool_calls = Vec::new();

    for content_block in claude_response.content {
        match content_block {
            ClaudeContent::Text { text } => {
                // The blocks are pieces of one text, as in a stream. Claude puts the line breaks
                // in the text itself.
                content.push_str(&text);
            }
            ClaudeContent::ToolUse { id, name, input } => {
                if is_structured && name == "__structured_output" {
                    // Structured output: serialise the tool input as content
                    structured = Some(serde_json::to_string(&input).unwrap_or_default());
                } else {
                    tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments: input,
                        thought_signature: None,
                    });
                }
            }
            _ => {}
        }
    }

    let finish_reason = match claude_response.stop_reason.as_deref() {
        Some("end_turn") => "stop",
        Some("max_tokens" | "model_context_window_exceeded") => "length",
        Some("tool_use") => "tool_calls",
        Some("stop_sequence") => "stop",
        _ => "unknown",
    }
    .to_string();

    // The limit can cut the input of the schema tool. What is left looks like a whole value.
    if structured.is_some() && finish_reason == "length" {
        return Err(AgentError::MalformedLLMResponse(
            crate::structured::CUT_REPLY.into(),
        ));
    }

    Ok(CompletionResponse {
        content: structured.unwrap_or(content),
        finish_reason,
        model: claude_response.model,
        tool_calls: if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls)
        },
        usage: TokenUsage {
            prompt_tokens: saturating_u32(input),
            completion_tokens: saturating_u32(output),
            total_tokens: saturating_u32(input.saturating_add(output)),
        },
        metadata: HashMap::new(),
    })
}

/// Text of an error body; an unreadable (non-UTF-8) body gives "Unknown error".
fn error_body_text(result: kit_http::client::HttpResult<String>) -> String {
    result.unwrap_or_else(|_| "Unknown error".to_string())
}

/// Replace every occurrence of `secret` in `text` (an empty secret changes nothing).
pub(super) fn redact(text: &str, secret: &str) -> String {
    if secret.is_empty() {
        return text.to_string();
    }
    text.replace(secret, "[redacted]")
}

/// Redact `secret` in the text of every streaming error of `stream`.
pub(super) fn redact_stream_errors<S>(
    stream: S,
    secret: String,
) -> impl futures::Stream<Item = AgentResult<StreamChunk>> + Send
where
    S: futures::Stream<Item = AgentResult<StreamChunk>> + Send,
{
    stream.map(move |item| match item {
        Err(AgentError::StreamingError(text)) => {
            Err(AgentError::StreamingError(redact(&text, &secret)))
        }
        other => other,
    })
}

fn parse_claude_sse_stream(
    byte_stream: std::pin::Pin<
        Box<dyn futures::Stream<Item = Result<bytes::Bytes, kit_http::client::HttpError>> + Send>,
    >,
    idle: std::time::Duration,
) -> impl futures::Stream<Item = AgentResult<StreamChunk>> + Send {
    parse_sse_stream(byte_stream, SseParser::new(), idle, |e| {
        AgentError::StreamingError(e.to_string())
    })
}

/// Stateful parser for the Claude SSE stream.
///
/// Network chunks can split an event, or a UTF-8 character, at any byte.
/// The parser keeps the raw bytes until an event separator arrives.
struct SseParser {
    /// Splits the bytes into events, up to the size limit.
    sse: SseFramer,
    /// Streamed tool calls by content block index: (id, name, partial JSON).
    tools: std::collections::BTreeMap<usize, (String, String, String)>,
    /// The first stop reason from `message_delta`.
    stop_reason: Option<String>,
    /// Whole tool calls. They wait for the stop reason, which can be a refusal.
    calls: Vec<ToolCall>,
    /// Set after an error event: later events are ignored.
    failed: bool,
}

impl SseParser {
    fn new() -> Self {
        Self {
            sse: SseFramer::new(MAX_SSE_EVENT_BYTES),
            tools: std::collections::BTreeMap::new(),
            stop_reason: None,
            calls: Vec::new(),
            failed: false,
        }
    }

    fn on_event(&mut self, event: &str) -> Vec<AgentResult<StreamChunk>> {
        if self.failed {
            return Vec::new();
        }
        let mut name = None;
        let mut data = None;
        for line in event.lines() {
            if let Some(value) = line.strip_prefix("event:") {
                name = Some(value.trim());
            } else if let Some(value) = line.strip_prefix("data:") {
                data = Some(value.trim());
            }
        }

        let (Some(name), Some(data)) = (name, data) else {
            return Vec::new();
        };
        let json: serde_json::Value = serde_json::from_str(data).unwrap_or(serde_json::Value::Null);
        let index = json["index"].as_u64().unwrap_or(0) as usize;

        match name {
            "content_block_start" => {
                let block = &json["content_block"];
                if block["type"].as_str() == Some("tool_use") {
                    let id = block["id"].as_str().unwrap_or_default().to_string();
                    let tool_name = block["name"].as_str().unwrap_or_default().to_string();
                    self.tools.insert(index, (id, tool_name, String::new()));
                }
                Vec::new()
            }
            "content_block_delta" => match json["delta"]["type"].as_str() {
                Some("text_delta") => match json["delta"]["text"].as_str() {
                    Some(text) => vec![Ok(StreamChunk {
                        content: text.to_string(),
                        tool_calls: None,
                        finish_reason: None,
                        is_final: false,
                    })],
                    None => Vec::new(),
                },
                Some("input_json_delta") => {
                    if let Some(tool) = self.tools.get_mut(&index) {
                        tool.2
                            .push_str(json["delta"]["partial_json"].as_str().unwrap_or_default());
                    }
                    Vec::new()
                }
                _ => Vec::new(),
            },
            "content_block_stop" => match self.tools.remove(&index) {
                Some((id, tool_name, partial)) => {
                    let parsed = if partial.is_empty() {
                        Ok(serde_json::json!({}))
                    } else {
                        serde_json::from_str::<serde_json::Value>(&partial)
                    };
                    match parsed {
                        Ok(arguments) => {
                            self.calls.push(ToolCall {
                                id,
                                name: tool_name,
                                arguments,
                                thought_signature: None,
                            });
                            Vec::new()
                        }
                        Err(e) => vec![Err(AgentError::StreamingError(format!(
                            "invalid tool call arguments: {e}"
                        )))],
                    }
                }
                None => Vec::new(),
            },
            "message_delta" => {
                if self.stop_reason.is_none() {
                    if let Some(reason) = json["delta"]["stop_reason"].as_str() {
                        self.stop_reason = Some(reason.to_string());
                    }
                }
                match self.stop_reason.as_deref() {
                    Some("refusal") | None => Vec::new(),
                    Some(_) => self.take_calls(),
                }
            }
            "message_stop" => {
                let finish_reason = match self.stop_reason.as_deref() {
                    Some("refusal") => {
                        return vec![Err(AgentError::ApiError(REFUSAL.to_string()))];
                    }
                    Some("end_turn") | Some("stop_sequence") => "stop",
                    Some("max_tokens" | "model_context_window_exceeded") => "length",
                    Some("tool_use") => "tool_calls",
                    _ => "unknown",
                };
                // A server that sends no stop reason: its calls come here.
                let mut out = self.take_calls();
                out.push(Ok(StreamChunk {
                    content: String::new(),
                    tool_calls: None,
                    finish_reason: Some(finish_reason.to_string()),
                    is_final: true,
                }));
                out
            }
            "error" => {
                self.failed = true;
                let message = json["error"]["message"].as_str().unwrap_or("unknown error");
                vec![Err(AgentError::StreamingError(format!(
                    "Claude stream error: {message}"
                )))]
            }
            _ => Vec::new(),
        }
    }
}

impl SseParser {
    /// One chunk for each waiting tool call.
    fn take_calls(&mut self) -> Vec<AgentResult<StreamChunk>> {
        std::mem::take(&mut self.calls)
            .into_iter()
            .map(|call| {
                Ok(StreamChunk {
                    content: String::new(),
                    tool_calls: Some(vec![call]),
                    finish_reason: None,
                    is_final: false,
                })
            })
            .collect()
    }
}

impl EventParser for SseParser {
    fn framer(&mut self) -> &mut SseFramer {
        &mut self.sse
    }

    fn handle_event(&mut self, event: &str) -> Vec<AgentResult<StreamChunk>> {
        self.on_event(event)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ClaudeMessage {
    role: String,
    content: Vec<ClaudeContent>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClaudeContent {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
    },
    /// Any other block type (for example `thinking`). Built only when reading.
    #[serde(other)]
    #[allow(dead_code)]
    Unknown,
}

#[derive(Debug, Serialize, Deserialize)]
struct ClaudeTool {
    name: String,
    description: String,
    input_schema: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct ClaudeResponse {
    #[allow(dead_code)]
    id: String,
    model: String,
    #[allow(dead_code)]
    #[serde(rename = "type")]
    response_type: String,
    #[allow(dead_code)]
    role: String,
    content: Vec<ClaudeContent>,
    stop_reason: Option<String>,
    #[allow(dead_code)]
    stop_sequence: Option<String>,
    usage: ClaudeUsage,
}

/// `n`, or `u32::MAX` when `n` is larger.
fn saturating_u32(n: u64) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

#[derive(Debug, Deserialize)]
struct ClaudeUsage {
    input_tokens: u64,
    output_tokens: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "sk-ant-secret-key";

    fn key_request() -> CompletionRequest {
        CompletionRequest::new(vec![Message::user("hi")], "claude-x")
    }

    fn assert_redacted(err: &AgentError) {
        let text = err.to_string();
        assert!(!text.contains(KEY), "key leaked: {text}");
        assert!(text.contains("[redacted]"), "no redaction: {text}");
    }

    #[tokio::test]
    async fn complete_stream_status_error_redacts_key() {
        let url = super::super::test_server::serve(
            401,
            "application/json",
            Some(format!("bad key {KEY}")),
        )
        .await;
        let provider = ClaudeProvider::with_base_url(KEY, url).unwrap();
        let err = provider.complete_stream(key_request()).await.err().unwrap();
        assert_redacted(&err);
    }

    #[tokio::test]
    async fn complete_stream_error_event_redacts_key() {
        let body = format!(
            "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"message\":\"bad {KEY}\"}}}}\n\n"
        );
        let url = super::super::test_server::serve(200, "text/event-stream", Some(body)).await;
        let provider = ClaudeProvider::with_base_url(KEY, url).unwrap();
        let mut stream = provider.complete_stream(key_request()).await.unwrap();
        let err = stream.next().await.unwrap().unwrap_err();
        assert_redacted(&err);
    }

    #[tokio::test]
    async fn redact_stream_errors_keeps_other_items() {
        let chunk = StreamChunk {
            content: "hi".to_string(),
            tool_calls: None,
            finish_reason: None,
            is_final: false,
        };
        let items: Vec<AgentResult<StreamChunk>> = vec![
            Ok(chunk),
            Err(AgentError::ApiError(format!("api {KEY}"))),
            Err(AgentError::StreamingError(format!("bad {KEY}"))),
        ];
        let out: Vec<_> = redact_stream_errors(futures::stream::iter(items), KEY.to_string())
            .collect()
            .await;
        assert_eq!(out[0].as_ref().unwrap().content, "hi");
        assert!(matches!(&out[1], Err(AgentError::ApiError(m)) if m.contains(KEY)));
        assert!(matches!(&out[2], Err(AgentError::StreamingError(m)) if m == "bad [redacted]"));
    }

    #[tokio::test]
    async fn transport_errors_are_mapped_for_both_calls() {
        let url = super::super::test_server::serve(200, "text/plain", None).await;
        let provider = ClaudeProvider::with_base_url(KEY, url).unwrap();
        let err = provider.complete(key_request()).await.unwrap_err();
        assert!(matches!(err, AgentError::HttpError(_)), "got {err:?}");
        let err = provider.complete_stream(key_request()).await.err().unwrap();
        assert!(matches!(err, AgentError::HttpError(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn complete_stream_with_a_response_schema_is_not_supported() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "claude-x")
            .with_response_schema(serde_json::json!({"type": "object"}));
        let result = provider.complete_stream(request).await;
        assert!(matches!(result, Err(AgentError::NotSupported(_))));
    }

    #[test]
    fn test_provider_name() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        assert_eq!(provider.provider_name(), "anthropic");
    }

    #[test]
    fn test_supported_models() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        let models = provider.supported_models();
        assert!(models.contains(&"claude-sonnet-5-5".to_string()));
    }

    #[test]
    fn test_completion_body_tools_json() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        let request = CompletionRequest {
            messages: vec![Message::user("hi")],
            model: "m".to_string(),
            temperature: None,
            max_tokens: None,
            top_p: None,
            stop: None,
            stream: false,
            tools: Some(vec![ToolDefinition {
                name: "get_time".to_string(),
                description: "Get the time".to_string(),
                parameters: serde_json::json!({"type": "object"}),
            }]),
            response_schema: None,
            extras: Default::default(),
        };
        let (body, is_structured) = provider.build_completion_body(&request, "m").unwrap();
        assert_eq!(
            body["tools"],
            serde_json::json!([{
                "name": "get_time",
                "description": "Get the time",
                "input_schema": {"type": "object"}
            }])
        );
        assert!(!is_structured);
        assert_eq!(body["messages"][0]["role"], "user");
    }

    #[test]
    fn test_error_body_text_fallback() {
        assert_eq!(
            error_body_text(Ok("bad request".to_string())),
            "bad request"
        );
        let unreadable =
            kit_http::client::HttpError::ResponseError("Invalid UTF-8 in response".to_string());
        assert_eq!(error_body_text(Err(unreadable)), "Unknown error");
    }

    /// One SSE event with a blank line after it.
    fn ev(name: &str, data: &str) -> Vec<u8> {
        format!("event: {name}\ndata: {data}\n\n").into_bytes()
    }

    #[test]
    fn stream_text_delta_unchanged() {
        let mut parser = SseParser::new();
        let out = parser.push(&ev(
            "content_block_delta",
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#,
        ));
        assert_eq!(out.len(), 1);
        let chunk = out[0].as_ref().expect("unexpected error");
        assert_eq!(chunk.content, "Hello");
        assert!(!chunk.is_final);
    }

    #[test]
    fn stream_tool_call_assembled() {
        let mut bytes = ev(
            "content_block_start",
            r#"{"index":1,"content_block":{"type":"tool_use","id":"t1","name":"get_weather","input":{}}}"#,
        );
        bytes.extend(ev(
            "content_block_delta",
            r#"{"index":1,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}"#,
        ));
        bytes.extend(ev(
            "content_block_delta",
            r#"{"index":1,"delta":{"type":"input_json_delta","partial_json":"\"Paris\"}"}}"#,
        ));
        bytes.extend(ev("content_block_stop", r#"{"index":1}"#));
        // The call waits for the stop reason (#1710).
        bytes.extend(ev(
            "message_delta",
            r#"{"delta":{"stop_reason":"tool_use"}}"#,
        ));

        let mut parser = SseParser::new();
        let out = parser.push(&bytes);
        assert_eq!(out.len(), 1);
        let chunk = out[0].as_ref().expect("unexpected error");
        assert!(!chunk.is_final);
        let calls = chunk.tool_calls.as_ref().expect("tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "t1");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, serde_json::json!({"city": "Paris"}));
    }

    #[test]
    fn stream_stop_reason_kept() {
        let mut bytes = ev(
            "message_delta",
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
        );
        bytes.extend(ev(
            "message_delta",
            r#"{"type":"message_delta","delta":{"stop_reason":null}}"#,
        ));
        bytes.extend(ev("message_stop", r#"{"type":"message_stop"}"#));

        let mut parser = SseParser::new();
        let out = parser.push(&bytes);
        assert_eq!(out.len(), 1);
        let finals = out
            .iter()
            .filter(|item| matches!(item, Ok(chunk) if chunk.is_final))
            .count();
        assert_eq!(finals, 1);
        let chunk = out[0].as_ref().expect("unexpected error");
        assert!(chunk.is_final);
        assert_eq!(chunk.finish_reason, Some("tool_calls".to_string()));
    }

    #[test]
    fn stream_error_event_is_err() {
        let mut parser = SseParser::new();
        let out = parser.push(&ev(
            "error",
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        ));
        assert_eq!(out.len(), 1);
        let e = out[0].as_ref().expect_err("expected an error");
        assert!(e.to_string().contains("Overloaded"));
    }

    #[test]
    fn stream_utf8_split_across_chunks() {
        let bytes = ev(
            "content_block_delta",
            r#"{"index":0,"delta":{"type":"text_delta","text":"héllo"}}"#,
        );
        // Cut after the first byte (0xC3) of the two-byte character "é".
        let cut = bytes.iter().position(|&b| b == 0xC3).expect("é") + 1;

        let mut parser = SseParser::new();
        assert!(parser.push(&bytes[..cut]).is_empty());
        let out = parser.push(&bytes[cut..]);
        assert_eq!(out.len(), 1);
        let chunk = out[0].as_ref().expect("unexpected error");
        assert_eq!(chunk.content, "héllo");
    }

    #[test]
    fn stream_crlf_separator() {
        let raw = "event: content_block_delta\r\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\r\n\r\n";
        let mut parser = SseParser::new();
        let out = parser.push(raw.as_bytes());
        assert_eq!(out.len(), 1);
        let chunk = out[0].as_ref().expect("unexpected error");
        assert_eq!(chunk.content, "Hi");
    }

    #[test]
    fn sse_push_invalid_utf8_is_streaming_error() {
        let mut parser = SseParser::new();
        let out = parser.push(b"data: \xff\xfe\n\n");
        assert_eq!(out.len(), 1);
        let e = out[0].as_ref().expect_err("expected an error");
        assert!(matches!(e, AgentError::StreamingError(m) if m == "invalid UTF-8 in stream"));
    }

    #[test]
    fn sse_push_both_separators_in_order() {
        const D1: &str = r#"{"index":0,"delta":{"type":"text_delta","text":"one"}}"#;
        const D2: &str = r#"{"index":0,"delta":{"type":"text_delta","text":"two"}}"#;

        // An LF event first, then a CRLF event: `\n\n` comes before `\r\n\r\n`.
        let mut bytes = ev("content_block_delta", D1);
        bytes.extend(b"event: content_block_delta\r\ndata: ".iter());
        bytes.extend(format!("{D2}\r\n\r\n").bytes());
        let out = SseParser::new().push(&bytes);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].as_ref().expect("unexpected error").content, "one");
        assert_eq!(out[1].as_ref().expect("unexpected error").content, "two");

        // The reverse order: `\r\n\r\n` comes before `\n\n`.
        let mut reversed = format!("event: content_block_delta\r\ndata: {D2}\r\n\r\n").into_bytes();
        reversed.extend(ev("content_block_delta", D1));
        let out = SseParser::new().push(&reversed);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].as_ref().expect("unexpected error").content, "two");
        assert_eq!(out[1].as_ref().expect("unexpected error").content, "one");
    }

    #[test]
    fn sse_text_delta_without_text_gives_no_chunk() {
        let out = SseParser::new().push(&ev(
            "content_block_delta",
            r#"{"index":0,"delta":{"type":"text_delta"}}"#,
        ));
        assert!(out.is_empty());
    }

    #[test]
    fn sse_tool_stop_without_json_delta_gives_empty_object() {
        let mut bytes = ev(
            "content_block_start",
            r#"{"index":2,"content_block":{"type":"tool_use","id":"t2","name":"f","input":{}}}"#,
        );
        bytes.extend(ev("content_block_stop", r#"{"index":2}"#));
        bytes.extend(ev(
            "message_delta",
            r#"{"delta":{"stop_reason":"tool_use"}}"#,
        ));

        let out = SseParser::new().push(&bytes);
        assert_eq!(out.len(), 1);
        let chunk = out[0].as_ref().expect("unexpected error");
        assert_eq!(chunk.content, "");
        let calls = chunk.tool_calls.as_ref().expect("tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "t2");
        assert_eq!(calls[0].name, "f");
        assert_eq!(calls[0].arguments, serde_json::json!({}));
    }

    #[test]
    fn sse_tool_stop_with_invalid_json_is_streaming_error() {
        let mut bytes = ev(
            "content_block_start",
            r#"{"index":3,"content_block":{"type":"tool_use","id":"t3","name":"f","input":{}}}"#,
        );
        bytes.extend(ev(
            "content_block_delta",
            r#"{"index":3,"delta":{"type":"input_json_delta","partial_json":"{\"a\":"}}"#,
        ));
        bytes.extend(ev("content_block_stop", r#"{"index":3}"#));

        let out = SseParser::new().push(&bytes);
        assert_eq!(out.len(), 1);
        let e = out[0].as_ref().expect_err("expected an error");
        assert!(
            matches!(e, AgentError::StreamingError(m) if m.starts_with("invalid tool call arguments:"))
        );
    }

    #[test]
    fn sse_stop_for_unknown_index_gives_no_chunk() {
        let out = SseParser::new().push(&ev("content_block_stop", r#"{"index":9}"#));
        assert!(out.is_empty());
    }

    #[tokio::test]
    async fn parse_claude_sse_stream_maps_byte_error() {
        use futures::StreamExt;

        let byte_stream: std::pin::Pin<
            Box<
                dyn futures::Stream<Item = Result<bytes::Bytes, kit_http::client::HttpError>>
                    + Send,
            >,
        > = Box::pin(futures::stream::iter(vec![Err::<bytes::Bytes, _>(
            kit_http::client::HttpError::Network("boom".to_string()),
        )]));

        let items: Vec<AgentResult<StreamChunk>> =
            parse_claude_sse_stream(byte_stream, std::time::Duration::from_secs(5))
                .collect()
                .await;
        assert_eq!(items.len(), 1);
        let e = items[0].as_ref().expect_err("expected an error");
        assert!(matches!(e, AgentError::StreamingError(m) if m == "Network error: boom"));
    }

    const TEST_MODEL: &str = "claude-sonnet-4-20250514";

    fn request(with_tool: bool, with_schema: bool) -> CompletionRequest {
        let mut req = CompletionRequest::new(vec![Message::user("hi")], TEST_MODEL);
        if with_tool {
            req = req.with_tools(vec![ToolDefinition {
                name: "get_weather".to_string(),
                description: "Weather".to_string(),
                parameters: serde_json::json!({"type": "object"}),
            }]);
        }
        if with_schema {
            req = req.with_response_schema(serde_json::json!({"type": "object"}));
        }
        req
    }

    #[test]
    fn tool_choice_forced_when_only_schema() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        let (body, is_structured) = provider
            .build_completion_body(&request(false, true), TEST_MODEL)
            .unwrap();
        assert!(is_structured);
        assert_eq!(
            body["tool_choice"],
            serde_json::json!({"type": "tool", "name": "__structured_output"})
        );
        assert_eq!(body["tools"].as_array().unwrap().len(), 1);
    }

    /// These models answer HTTP 400 to a forced tool (#1636).
    #[test]
    fn tool_choice_is_auto_for_a_model_that_refuses_a_forced_tool() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        for (model, forced) in [
            ("claude-opus-5-5", false),
            ("claude-sonnet-5-5", false),
            ("claude-fable-5-1", false),
            ("claude-fable-5-2", false),
            ("claude-mythos-5-2", false),
            ("anthropic.claude-opus-5-5", false),
            ("claude-opus-5", true),
            ("claude-fable-5", true),
            ("claude-haiku-5-5", true),
            ("claude-sonnet-4-6", true),
        ] {
            let (body, _) = provider
                .build_completion_body(&request(false, true), model)
                .unwrap();
            let expected = if forced { "tool" } else { "auto" };
            assert_eq!(body["tool_choice"]["type"], expected, "{model}");
        }
    }

    /// The results of parallel calls are one user message, and a message
    /// without content is not sent (#1636).
    #[test]
    fn tool_results_share_a_message_and_empty_messages_are_left_out() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        let calls = vec![
            ToolCall::new("a", "f", serde_json::json!({})),
            ToolCall::new("b", "f", serde_json::json!({})),
        ];
        let messages = [
            Message::user("u"),
            // Claude refuses a text of white space (#1688).
            Message::assistant("\n\n").with_tool_calls(calls),
            Message::tool("a", "1"),
            Message::tool("b", "2"),
            Message::assistant(""),
            Message::assistant(" \n"),
            Message::user("again"),
        ];
        let (_, out) = provider.convert_messages(&messages).unwrap();
        let out = serde_json::to_value(out).unwrap();
        assert_eq!(out.as_array().unwrap().len(), 4);
        assert_eq!(out[1]["content"].as_array().unwrap().len(), 2);
        assert_eq!(
            out[2],
            serde_json::json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "1"},
                {"type": "tool_result", "tool_use_id": "b", "content": "2"}
            ]})
        );
        assert_eq!(out[3]["content"][0]["text"], "again");
    }

    /// Claude refuses a user message without text too.
    #[test]
    fn a_user_message_without_text_is_left_out() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        let messages = [
            Message::system("s"),
            Message::system("t"),
            Message::user(""),
            Message::user(" \n"),
            Message::user("a"),
        ];
        let (system, out) = provider.convert_messages(&messages).unwrap();
        assert_eq!(system, "s\n\nt");
        assert_eq!(out.len(), 1);

        let messages = [Message::system("s"), Message::user(" ")];
        let error = provider.convert_messages(&messages).unwrap_err();
        assert!(matches!(error, AgentError::InvalidRequest(_)), "{error}");

        // Without its text, the last message is the one of the assistant.
        let mut messages = vec![
            Message::user("a"),
            Message::assistant("b"),
            Message::user(""),
        ];
        let error = provider.convert_messages(&messages).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("the last user message has no text"),
            "{error}"
        );
        messages.push(Message::user("c"));
        assert_eq!(provider.convert_messages(&messages).unwrap().1.len(), 3);
        // The caller wants that the model continues the text.
        messages.push(Message::assistant("d"));
        assert_eq!(provider.convert_messages(&messages).unwrap().1.len(), 4);
        let messages = [Message::user("a"), Message::user(" ")];
        assert_eq!(provider.convert_messages(&messages).unwrap().1.len(), 1);
    }

    #[test]
    fn an_extra_field_goes_into_the_body() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        let effort = serde_json::json!({"effort": "low"});
        let request = CompletionRequest::new(vec![Message::user("hi")], TEST_MODEL)
            .with_extra("output_config", effort.clone())
            .with_extra("model", "other".into())
            .with_extra("system", "other".into());
        let (body, _) = provider
            .build_completion_body(&request, TEST_MODEL)
            .unwrap();
        assert_eq!(body["output_config"], effort);
        assert_eq!(body["model"], TEST_MODEL);
        assert!(body.get("system").is_none());
    }

    #[test]
    fn no_chunk_comes_after_an_error_event() {
        let mut parser = SseParser::new();
        let out = parser.push(
            b"event: error\ndata: {\"error\":{\"message\":\"m\"}}\n\nevent: message_stop\ndata: {}\n\n",
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].is_err());
    }

    /// A refusal has no useful text, so it is an error and not an empty reply (#1636).
    #[test]
    fn a_refusal_is_an_error_in_both_calls() {
        let raw = r#"{"id":"m","type":"message","role":"assistant","model":"x","content":[],"stop_reason":"refusal","usage":{"input_tokens":1,"output_tokens":2}}"#;
        let err = map_response(serde_json::from_str(raw).unwrap(), false).unwrap_err();
        assert!(matches!(err, AgentError::ApiError(m) if m == REFUSAL));

        let mut parser = SseParser::new();
        let mut out = parser
            .push(b"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"refusal\"}}\n\n");
        out.extend(parser.push(b"event: message_stop\ndata: {}\n\n"));
        assert_eq!(out.len(), 1);
        assert!(matches!(&out[0], Err(AgentError::ApiError(m)) if m == REFUSAL));
    }

    /// A full context window cuts the reply as `max_tokens` does, so a tool call
    /// in it can be half of a call (#1661).
    #[test]
    fn a_reply_cut_by_a_limit_has_the_length_reason_in_both_calls() {
        for reason in ["max_tokens", "model_context_window_exceeded"] {
            let raw = format!(
                r#"{{"id":"m","type":"message","role":"assistant","model":"x","content":[],"stop_reason":"{reason}","usage":{{"input_tokens":1,"output_tokens":2}}}}"#
            );
            let out = map_response(serde_json::from_str(&raw).unwrap(), false).unwrap();
            assert_eq!(out.finish_reason, "length");

            let mut parser = SseParser::new();
            let delta = format!(r#"{{"delta":{{"stop_reason":"{reason}"}}}}"#);
            let mut out = parser.push(&ev("message_delta", &delta));
            out.extend(parser.push(&ev("message_stop", "{}")));
            let last = out.pop().unwrap().unwrap();
            assert_eq!(last.finish_reason.as_deref(), Some("length"));
        }
    }

    #[test]
    fn tool_choice_auto_with_tools_and_schema() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        let (body, is_structured) = provider
            .build_completion_body(&request(true, true), TEST_MODEL)
            .unwrap();
        assert!(is_structured);
        assert_eq!(body["tool_choice"], serde_json::json!({"type": "auto"}));
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert!(tools.iter().any(|t| t["name"] == "__structured_output"));
    }

    #[test]
    fn no_tool_choice_without_schema() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        let (body, is_structured) = provider
            .build_completion_body(&request(true, false), TEST_MODEL)
            .unwrap();
        assert!(!is_structured);
        assert!(body.get("tool_choice").is_none());
    }

    /// A reply and its stream give the same text. A text next to a structured output is not a
    /// part of it (#1684).
    #[test]
    fn text_blocks_have_nothing_between_them() {
        let raw = r#"{"id":"m","type":"message","role":"assistant","model":"x","content":[{"type":"text","text":"a "},{"type":"tool_use","id":"t","name":"__structured_output","input":{"k":1}},{"type":"text","text":"b"}],"stop_reason":"pause_turn","usage":{"input_tokens":1,"output_tokens":2}}"#;
        let parse = || serde_json::from_str::<ClaudeResponse>(raw).unwrap();
        let out = map_response(parse(), false).unwrap();
        assert_eq!(out.content, "a b");
        assert_eq!(out.finish_reason, "unknown");
        assert_eq!(map_response(parse(), true).unwrap().content, r#"{"k":1}"#);

        let mut parser = SseParser::new();
        let mut text = String::new();
        for (index, piece) in ["a ", "b"].into_iter().enumerate() {
            let event = format!(
                "event: content_block_delta\ndata: {{\"index\":{index},\"delta\":{{\"type\":\"text_delta\",\"text\":\"{piece}\"}}}}\n\n"
            );
            for chunk in parser.push(event.as_bytes()) {
                text.push_str(&chunk.unwrap().content);
            }
        }
        assert_eq!(text, "a b");
    }

    #[test]
    fn unknown_content_block_is_skipped() {
        let raw = r#"{"id":"m","type":"message","role":"assistant","model":"x","content":[{"type":"thinking","thinking":"..."},{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":2}}"#;
        let resp: ClaudeResponse = serde_json::from_str(raw).unwrap();
        let out = map_response(resp, false).unwrap();
        assert_eq!(out.content, "hi");
        assert_eq!(out.finish_reason, "stop");
        assert_eq!(out.usage.total_tokens, 3);
    }

    /// Token counts from the server that are too large for `u32`, or whose
    /// sum is too large for `u64`, stop at `u32::MAX` (#595).
    #[test]
    fn large_token_counts_saturate() {
        let max = u64::MAX;
        let raw = format!(
            r#"{{"id":"m","type":"message","role":"assistant","model":"x","content":[],"stop_reason":"end_turn","usage":{{"input_tokens":{max},"output_tokens":5}}}}"#
        );
        let resp: ClaudeResponse = serde_json::from_str(&raw).unwrap();
        let out = map_response(resp, false).unwrap();
        assert_eq!(out.usage.prompt_tokens, u32::MAX);
        assert_eq!(out.usage.completion_tokens, 5);
        assert_eq!(out.usage.total_tokens, u32::MAX);
    }

    #[test]
    fn stream_idle_timeout_default_and_builder() {
        let provider = ClaudeProvider::new("test-key").unwrap();
        assert_eq!(
            provider.stream_idle_timeout,
            std::time::Duration::from_secs(60)
        );
        let provider = provider.with_stream_idle_timeout(std::time::Duration::from_secs(7));
        assert_eq!(
            provider.stream_idle_timeout,
            std::time::Duration::from_secs(7)
        );
    }

    #[test]
    fn sampling_options_are_sent() {
        let mut body = serde_json::json!({"model": "m"});
        let request = CompletionRequest::new(vec![Message::user("hi")], "m")
            .with_top_p(0.5)
            .with_stop(vec!["END".to_string()]);
        apply_sampling_options(&mut body, &request);
        assert_eq!(body["top_p"], 0.5);
        assert_eq!(body["stop_sequences"], serde_json::json!(["END"]));
    }

    #[test]
    fn sampling_options_are_absent_when_none() {
        let mut body = serde_json::json!({"model": "m"});
        let request = CompletionRequest::new(vec![Message::user("hi")], "m");
        apply_sampling_options(&mut body, &request);
        assert!(body.get("top_p").is_none());
        assert!(body.get("stop_sequences").is_none());
    }

    #[test]
    fn redact_removes_key() {
        assert_eq!(
            redact("bad key sk-test-123 here", "sk-test-123"),
            "bad key [redacted] here"
        );
        assert_eq!(redact("abc", ""), "abc");
    }

    #[test]
    fn convert_message_maps_each_other_role() {
        let p = ClaudeProvider::new("k").unwrap();
        let json = |m: Message| serde_json::to_value(p.convert_message(&m).unwrap()).unwrap();

        assert_eq!(
            json(Message::user("u")),
            serde_json::json!({"role": "user", "content": [{"type": "text", "text": "u"}]})
        );
        assert_eq!(
            json(Message::assistant("a").with_tool_calls(vec![ToolCall {
                id: "t1".into(),
                name: "f".into(),
                arguments: serde_json::json!({"x": 1}),
                thought_signature: None,
            }])),
            serde_json::json!({"role": "assistant", "content": [
                {"type": "text", "text": "a"},
                {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1}}
            ]})
        );
        assert_eq!(
            json(Message::assistant("")),
            serde_json::json!({"role": "assistant", "content": []})
        );
        assert_eq!(
            json(Message::tool("t1", "r")),
            serde_json::json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "r"}
            ]})
        );
        let mut no_id = Message::tool("t1", "r");
        no_id.tool_call_id = None;
        assert_eq!(
            json(no_id),
            serde_json::json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "unknown", "content": "r"}
            ]})
        );
    }

    #[test]
    fn convert_message_rejects_system_role() {
        let p = ClaudeProvider::new("k").unwrap();
        let err = p.convert_message(&Message::system("s")).unwrap_err();
        assert!(
            matches!(err, AgentError::InvalidRequest(ref m) if m == "System messages should be passed as system parameter")
        );
    }
}

#[cfg(test)]
mod prop_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// The parser never panics on any text of up to 2000 characters.
        #[test]
        fn parse_sse_event_never_panics_on_arbitrary_text(s in ".{0,2000}") {
            let _ = SseParser::new().handle_event(&s);
        }

        /// A well-formed text delta keeps its text, with no control characters.
        #[test]
        fn content_block_delta_keeps_random_text(text in "\\PC{1,100}") {
            let data = serde_json::json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text}
            })
            .to_string();
            let event = format!("event: content_block_delta\ndata: {data}");
            let out = SseParser::new().handle_event(&event);
            prop_assert_eq!(out.len(), 1);
            let chunk = out[0].as_ref().expect("chunk");
            prop_assert_eq!(&chunk.content, &text);
            prop_assert!(!chunk.is_final);
            prop_assert!(chunk.tool_calls.is_none());
        }

        /// Garbage after `data: ` never panics, whatever the event name.
        #[test]
        fn parse_sse_event_garbage_data_never_panics(
            garbage in ".{0,500}",
            kind in prop::sample::select(vec![
                "content_block_delta",
                "message_delta",
                "message_stop",
                "content_block_start",
                "ping",
                "error",
            ]),
        ) {
            let event = format!("event: {kind}\ndata: {garbage}");
            let _ = SseParser::new().handle_event(&event);
        }
    }
}
