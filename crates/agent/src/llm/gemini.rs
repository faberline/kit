use super::gemini_stream::parse_gemini_sse_stream;
use super::provider::{
    add_extras, CompletionRequest, CompletionResponse, LLMProvider, StreamResponse, ToolDefinition,
};
use crate::error::{AgentError, AgentResult};
use crate::types::{Message, Role, TokenUsage, ToolCall};
use async_trait::async_trait;
use kit_http::client::{HttpClient, HttpClientConfig, HttpMethod, RequestBuilder};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tracing::debug;

/// Google Gemini LLM provider
pub struct GeminiProvider {
    client: Arc<HttpClient>,
    /// Client for streams: a long ceiling, because the idle timeout is the real limit.
    stream_client: Arc<HttpClient>,
    api_key: String,
    default_model: String,
    _base_url: String,
    stream_idle_timeout: std::time::Duration,
}

impl GeminiProvider {
    /// Create a provider for the Google Gemini API with the given API key.
    ///
    /// This call makes no network request.
    ///
    /// # Errors
    ///
    /// Returns an error when the HTTP client cannot be built.
    pub fn new(api_key: impl Into<String>) -> AgentResult<Self> {
        Self::with_base_url(api_key, "https://generativelanguage.googleapis.com")
    }

    /// Create with a custom base URL (e.g., internal gateway).
    /// Returns an error when the URL scheme is not `https`, unless the host is `localhost`, `127.0.0.1` or `::1`. Redirects are not followed.
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use agent::llm::GeminiProvider;
    ///
    /// let provider = GeminiProvider::with_base_url(
    ///     "test-key",
    ///     "https://gateway.example.invalid/v1",
    /// )?;
    /// # let _ = provider;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_base_url(
        api_key: impl Into<String>,
        base_url: impl Into<String>,
    ) -> AgentResult<Self> {
        let base = base_url.into();
        super::base_url::check_base_url(&base)?;
        let config = HttpClientConfig::new()
            .base_url(&base)
            .timeout_secs(super::REQUEST_TIMEOUT_SECS)
            .follow_redirects(false)
            .retry(kit_http::client::config::RetryConfig::default());

        let stream_config = HttpClientConfig::new()
            .base_url(&base)
            .timeout_secs(3600.0)
            .follow_redirects(false);

        let client = HttpClient::new(config)?;
        let stream_client = HttpClient::new(stream_config)?;

        Ok(Self {
            client: Arc::new(client),
            stream_client: Arc::new(stream_client),
            api_key: api_key.into(),
            default_model: "gemini-3.8-flash".to_string(),
            _base_url: base,
            stream_idle_timeout: std::time::Duration::from_secs(60),
        })
    }

    /// Set the model that the provider uses when a request names none.
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    /// Set the longest time without a byte from the server in a stream.
    pub fn with_stream_idle_timeout(mut self, d: std::time::Duration) -> Self {
        self.stream_idle_timeout = d;
        self
    }

    fn convert_messages(
        &self,
        messages: &[Message],
    ) -> (Option<GeminiSystemInstruction>, Vec<GeminiContent>) {
        let mut system_parts: Vec<GeminiPart> = Vec::new();
        let mut contents = Vec::new();
        // Function name of each tool call, by call id, for functionResponse.name.
        let mut call_names: HashMap<String, String> = HashMap::new();

        for msg in messages {
            match msg.role {
                Role::System => {
                    system_parts.push(GeminiPart::Text {
                        text: msg.content.clone(),
                    });
                }
                Role::User => {
                    contents.push(GeminiContent {
                        role: "user".to_string(),
                        parts: vec![GeminiPart::Text {
                            text: msg.content.clone(),
                        }],
                    });
                }
                Role::Assistant => {
                    let mut parts = vec![];

                    if !msg.content.is_empty() {
                        parts.push(GeminiPart::Text {
                            text: msg.content.clone(),
                        });
                    }

                    if let Some(tool_calls) = &msg.tool_calls {
                        for tool_call in tool_calls {
                            call_names.insert(tool_call.id.clone(), tool_call.name.clone());
                            parts.push(GeminiPart::FunctionCall {
                                function_call: GeminiFunctionCall {
                                    name: tool_call.name.clone(),
                                    args: tool_call.arguments.clone(),
                                },
                                thought_signature: tool_call.thought_signature.clone(),
                            });
                        }
                    }

                    // Gemini refuses a content without parts.
                    if !parts.is_empty() {
                        contents.push(GeminiContent {
                            role: "model".to_string(),
                            parts,
                        });
                    }
                }
                Role::Tool => {
                    let id = msg.tool_call_id.clone().unwrap_or_default();
                    let name = call_names
                        .get(&id)
                        .cloned()
                        .or_else(|| msg.name.clone())
                        .unwrap_or_else(|| id.clone());
                    let part = GeminiPart::FunctionResponse {
                        function_response: GeminiFunctionResponse {
                            name,
                            response: serde_json::json!({ "result": msg.content }),
                        },
                    };
                    // Gemini wants the responses to one model turn in one content.
                    match contents.last_mut() {
                        Some(GeminiContent { role, parts })
                            if role == "user"
                                && parts
                                    .iter()
                                    .all(|p| matches!(p, GeminiPart::FunctionResponse { .. })) =>
                        {
                            parts.push(part);
                        }
                        _ => contents.push(GeminiContent {
                            role: "user".to_string(),
                            parts: vec![part],
                        }),
                    }
                }
            }
        }

        let system_instruction = if system_parts.is_empty() {
            None
        } else {
            Some(GeminiSystemInstruction {
                parts: system_parts,
            })
        };

        (system_instruction, contents)
    }

    fn convert_tools(&self, tools: &[ToolDefinition]) -> Vec<GeminiTool> {
        vec![GeminiTool {
            function_declarations: tools
                .iter()
                .map(|t| {
                    let schema = Some(t.parameters.clone());
                    let (parameters, parameters_json_schema) = if is_gemini_schema(&t.parameters) {
                        (schema, None)
                    } else {
                        (None, schema)
                    };
                    GeminiFunctionDeclaration {
                        name: t.name.clone(),
                        description: t.description.clone(),
                        parameters,
                        parameters_json_schema,
                    }
                })
                .collect(),
        }]
    }

    /// Build the JSON body of a generateContent request.
    fn build_body(&self, request: &CompletionRequest) -> AgentResult<serde_json::Value> {
        let (system_instruction, contents) = self.convert_messages(&request.messages);

        let mut body = serde_json::json!({
            "contents": contents,
        });

        if let Some(system) = system_instruction {
            body["systemInstruction"] = serde_json::to_value(system)?;
        }

        let mut generation_config = serde_json::Map::new();

        if let Some(temp) = request.temperature {
            generation_config.insert("temperature".to_string(), serde_json::json!(temp));
        }

        if let Some(top_p) = request.top_p {
            generation_config.insert("topP".to_string(), serde_json::json!(top_p));
        }

        if let Some(stop) = &request.stop {
            generation_config.insert("stopSequences".to_string(), serde_json::json!(stop));
        }

        if let Some(max_tokens) = request.max_tokens {
            generation_config.insert("maxOutputTokens".to_string(), serde_json::json!(max_tokens));
        }

        // Structured output: map response_schema → responseMimeType + responseSchema.
        // Gemini refuses a JSON response mime type together with function calls, and
        // a model that kept both could not call a tool. So with tools the schema is
        // not sent; the caller validates the reply instead.
        let has_tools = request.tools.as_ref().is_some_and(|t| !t.is_empty());
        if has_tools {
            // No JSON mode.
        } else if let Some(schema) = &request.response_schema {
            generation_config.insert(
                "responseMimeType".to_string(),
                serde_json::json!("application/json"),
            );
            generation_config.insert(response_schema_key(schema).to_string(), schema.clone());
        } else {
            // Fallback: check extras injected by complete_structured helper
            if let Some(mime_type) = request.extras.get("response_mime_type") {
                generation_config.insert("responseMimeType".to_string(), mime_type.clone());
            }
            if let Some(resp_schema) = request.extras.get("response_schema") {
                let key = response_schema_key(resp_schema);
                generation_config.insert(key.to_string(), resp_schema.clone());
            }
        }

        if !generation_config.is_empty() {
            body["generationConfig"] = serde_json::Value::Object(generation_config);
        }

        if let Some(tools) = request.tools.as_ref().filter(|tools| !tools.is_empty()) {
            body["tools"] = serde_json::to_value(self.convert_tools(tools))?;
        }
        // The two schema names are fields of `generationConfig`, see above. The URL has the model
        // and the kind of the reply, and `contents` has the messages.
        let own = [
            "model",
            "messages",
            "stream",
            "tools",
            "systemInstruction",
            "response_mime_type",
            "response_schema",
        ];
        add_extras(&mut body, request, &own);

        Ok(body)
    }
}

/// The keys of the `Schema` type of the Gemini API that hold no schema.
const GEMINI_SCHEMA_KEYS: [&str; 17] = [
    "default",
    "description",
    "example",
    "format",
    "maxItems",
    "maxLength",
    "maxProperties",
    "maximum",
    "minItems",
    "minLength",
    "minProperties",
    "minimum",
    "nullable",
    "pattern",
    "propertyOrdering",
    "required",
    "title",
];

/// True when `schema` uses only the part of JSON Schema that the `Schema` type
/// of the Gemini API has. Gemini refuses a request with any other key in that
/// type, such as `$schema`, `additionalProperties` or `$ref`. Such a schema goes
/// into `parametersJsonSchema` or `responseJsonSchema` (#1661).
fn is_gemini_schema(schema: &serde_json::Value) -> bool {
    let Some(map) = schema.as_object() else {
        return false;
    };
    map.iter().all(|(key, value)| match key.as_str() {
        "type" => value.is_string(),
        "enum" => value
            .as_array()
            .is_some_and(|values| values.iter().all(|v| v.is_string())),
        "items" => is_gemini_schema(value),
        "anyOf" => value
            .as_array()
            .is_some_and(|schemas| schemas.iter().all(is_gemini_schema)),
        "properties" => value
            .as_object()
            .is_some_and(|schemas| schemas.values().all(is_gemini_schema)),
        other => GEMINI_SCHEMA_KEYS.contains(&other),
    })
}

/// The field of `generationConfig` that takes `schema`.
fn response_schema_key(schema: &serde_json::Value) -> &'static str {
    if is_gemini_schema(schema) {
        "responseSchema"
    } else {
        "responseJsonSchema"
    }
}

/// Replace every occurrence of `key` in `text` with `[redacted]`.
pub(super) fn redact_key(text: &str, key: &str) -> String {
    if key.is_empty() {
        text.to_string()
    } else {
        text.replace(key, "[redacted]")
    }
}

/// Finish reasons that mean the candidate was blocked.
const BLOCKED_FINISH_REASONS: [&str; 5] = [
    "SAFETY",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "RECITATION",
];

/// The error for a finish reason that means the reply is not usable: a blocked candidate, or a
/// failure such as `MALFORMED_FUNCTION_CALL`, for which Gemini sends no text. A reason that this
/// crate does not know is an error too.
pub(super) fn finish_error(reason: &str) -> Option<AgentError> {
    if BLOCKED_FINISH_REASONS.contains(&reason) {
        return Some(AgentError::ApiError(format!(
            "Gemini blocked the candidate: finishReason={reason}"
        )));
    }
    let usable = ["STOP", "MAX_TOKENS", "OTHER", "FINISH_REASON_UNSPECIFIED"];
    (!usable.contains(&reason))
        .then(|| AgentError::ApiError(format!("Gemini stopped the reply: finishReason={reason}")))
}

/// Parse a generateContent response body.
fn parse_response(response_text: &str, model: String) -> AgentResult<CompletionResponse> {
    let gemini_response: GeminiResponse = serde_json::from_str(response_text)?;

    let candidate = match gemini_response.candidates.into_iter().next() {
        Some(candidate) => candidate,
        None => {
            return Err(
                match gemini_response
                    .prompt_feedback
                    .and_then(|feedback| feedback.block_reason)
                {
                    Some(reason) => AgentError::ApiError(format!(
                        "Gemini blocked the prompt: blockReason={reason}"
                    )),
                    None => AgentError::ApiError("No candidates in response".to_string()),
                },
            );
        }
    };

    if let Some(reason) = candidate.finish_reason.as_deref() {
        if let Some(error) = finish_error(reason) {
            return Err(error);
        }
    }

    let parts = candidate
        .content
        .map(|content| content.parts)
        .unwrap_or_default();

    let mut content = String::new();
    let mut tool_calls = Vec::new();

    for part in parts {
        match part {
            GeminiPart::Text { text } => {
                // The parts are pieces of one text, as in the SDKs of Google and in a stream.
                content.push_str(&text);
            }
            GeminiPart::FunctionCall {
                function_call,
                thought_signature,
            } => {
                tool_calls.push(ToolCall {
                    id: format!("call_{}", tool_calls.len()),
                    name: function_call.name,
                    arguments: function_call.args,
                    thought_signature,
                });
            }
            _ => {}
        }
    }

    let finish_reason = match candidate.finish_reason.as_deref() {
        Some("STOP") => "stop",
        Some("MAX_TOKENS") => "length",
        _ => "unknown",
    }
    .to_string();

    let usage = gemini_response.usage_metadata.unwrap_or_default();

    Ok(CompletionResponse {
        content,
        finish_reason,
        model,
        tool_calls: if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls)
        },
        usage: TokenUsage {
            prompt_tokens: usage.prompt_token_count,
            // The tokens of the thoughts are output tokens. Gemini counts them apart.
            completion_tokens: usage
                .candidates_token_count
                .saturating_add(usage.thoughts_token_count),
            total_tokens: usage.total_token_count,
        },
        metadata: HashMap::new(),
    })
}

#[async_trait]
impl LLMProvider for GeminiProvider {
    fn provider_name(&self) -> &str {
        "google"
    }

    fn supported_models(&self) -> Vec<String> {
        [
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.1-pro-preview",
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

        debug!("Gemini completion request: model={}", model);

        let body = self.build_body(&request)?;

        // The key goes in a header, never in the URL, so it cannot reach an error string.
        let url = format!("/v1beta/models/{}:generateContent", model);

        let builder = RequestBuilder::new(HttpMethod::Post, &url)
            .header("x-goog-api-key", self.api_key.clone())
            .header("Content-Type", "application/json")
            .json_value(body);

        let response = self
            .client
            .execute_builder(builder)
            .await
            .map_err(|e| AgentError::HttpError(redact_key(&e.to_string(), &self.api_key)))?;

        if !response.is_success() {
            let error_text = response
                .text()
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(AgentError::ApiError(redact_key(
                &format!(
                    "Gemini API error ({}): {}",
                    response.status_code, error_text
                ),
                &self.api_key,
            )));
        }

        parse_response(&response.text()?, model)
    }

    async fn complete_stream(&self, request: CompletionRequest) -> AgentResult<StreamResponse> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };

        debug!("Gemini streaming request: model={}", model);

        let body = self.build_body(&request)?;

        // The key goes in a header, never in the URL, so it cannot reach an error string.
        let url = format!("/v1beta/models/{}:streamGenerateContent?alt=sse", model);

        let builder = RequestBuilder::new(HttpMethod::Post, &url)
            .header("x-goog-api-key", self.api_key.clone())
            .header("Content-Type", "application/json")
            .json_value(body);

        let byte_stream = self
            .stream_client
            .execute_builder_stream(builder)
            .await
            .map_err(|e| AgentError::HttpError(redact_key(&e.to_string(), &self.api_key)))?;

        let chunk_stream = Box::pin(parse_gemini_sse_stream(
            byte_stream,
            self.api_key.clone(),
            self.stream_idle_timeout,
        ));

        Ok(Box::pin(chunk_stream))
    }
}

#[derive(Debug, Serialize)]
struct GeminiSystemInstruction {
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Serialize)]
struct GeminiContent {
    role: String,
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub(super) enum GeminiPart {
    Text {
        text: String,
    },
    FunctionCall {
        #[serde(rename = "functionCall")]
        function_call: GeminiFunctionCall,
        /// Gemini 3 models need the signature back on the same part.
        #[serde(
            rename = "thoughtSignature",
            default,
            skip_serializing_if = "Option::is_none"
        )]
        thought_signature: Option<String>,
    },
    FunctionResponse {
        #[serde(rename = "functionResponse")]
        function_response: GeminiFunctionResponse,
    },
    /// Any other part (for example `inlineData`). Skipped in responses.
    /// Keep this variant last: untagged parsing tries variants in order.
    Other(serde_json::Value),
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct GeminiFunctionCall {
    pub(super) name: String,
    /// A function with no parameters comes without `args`.
    #[serde(default = "empty_args")]
    pub(super) args: serde_json::Value,
}

fn empty_args() -> serde_json::Value {
    serde_json::json!({})
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct GeminiFunctionResponse {
    pub(super) name: String,
    pub(super) response: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct GeminiTool {
    #[serde(rename = "functionDeclarations")]
    function_declarations: Vec<GeminiFunctionDeclaration>,
}

#[derive(Debug, Serialize)]
struct GeminiFunctionDeclaration {
    name: String,
    description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    parameters: Option<serde_json::Value>,
    #[serde(
        rename = "parametersJsonSchema",
        skip_serializing_if = "Option::is_none"
    )]
    parameters_json_schema: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub(super) struct GeminiResponse {
    #[serde(default)]
    pub(super) candidates: Vec<GeminiCandidate>,
    #[serde(rename = "usageMetadata")]
    usage_metadata: Option<GeminiUsageMetadata>,
    #[serde(rename = "promptFeedback", default)]
    pub(super) prompt_feedback: Option<GeminiPromptFeedback>,
    /// The error of a stream. A response without a stream has an HTTP status for it.
    #[serde(default)]
    pub(super) error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub(super) struct GeminiPromptFeedback {
    #[serde(rename = "blockReason")]
    pub(super) block_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct GeminiCandidate {
    #[serde(default)]
    pub(super) content: Option<GeminiCandidateContent>,
    #[serde(rename = "finishReason")]
    pub(super) finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct GeminiCandidateContent {
    #[serde(default)]
    pub(super) parts: Vec<GeminiPart>,
}

#[derive(Debug, Deserialize, Default)]
struct GeminiUsageMetadata {
    #[serde(rename = "promptTokenCount", default)]
    prompt_token_count: u32,
    #[serde(rename = "candidatesTokenCount", default)]
    candidates_token_count: u32,
    #[serde(rename = "thoughtsTokenCount", default)]
    thoughts_token_count: u32,
    #[serde(rename = "totalTokenCount", default)]
    total_token_count: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Response with a function call, an inline image and text, used by several tests.
    const MIXED_PARTS_RESPONSE: &str = r#"{"candidates":[{"content":{"role":"model","parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"}},{"text":"hello"},{"functionCall":{"name":"get_weather","args":{"city":"Paris"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"totalTokenCount":3}}"#;

    #[test]
    fn build_body_sends_top_p_and_stop_sequences() {
        let provider = GeminiProvider::new("k").unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash")
            .with_top_p(0.5)
            .with_stop(vec!["END".to_string()]);
        let body = provider.build_body(&request).unwrap();
        assert_eq!(body["generationConfig"]["topP"], 0.5);
        assert_eq!(
            body["generationConfig"]["stopSequences"],
            serde_json::json!(["END"])
        );
    }

    #[test]
    fn build_body_with_tools_does_not_force_json_output() {
        let provider = GeminiProvider::new("k").unwrap();
        let schema = serde_json::json!({"type": "object"});
        let tool = ToolDefinition {
            name: "t".to_string(),
            description: "d".to_string(),
            parameters: serde_json::json!({"type": "object"}),
        };
        let request = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash")
            .with_tools(vec![tool])
            .with_response_schema(schema.clone());
        let body = provider.build_body(&request).unwrap();
        assert!(body["tools"].is_array());
        assert!(body.get("generationConfig").is_none());

        // The extras path of complete_structured follows the same rule.
        let mut extra = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash");
        extra.tools = request.tools.clone();
        extra
            .extras
            .insert("response_mime_type".to_string(), "application/json".into());
        extra
            .extras
            .insert("response_schema".to_string(), schema.clone());
        let body = provider.build_body(&extra).unwrap();
        assert!(body.get("generationConfig").is_none());

        // Another extra field goes into the body, and an object keeps what the request sets.
        let config = serde_json::json!({"maxOutputTokens": 1, "seed": 7});
        let more = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash")
            .with_max_tokens(5)
            .with_extra("generationConfig", config)
            .with_extra("safetySettings", serde_json::json!([]));
        let body = provider.build_body(&more).unwrap();
        let config = serde_json::json!({"maxOutputTokens": 5, "seed": 7});
        assert_eq!(body["generationConfig"], config);
        assert_eq!(body["safetySettings"], serde_json::json!([]));

        // Without tools the schema is still sent.
        let plain = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash")
            .with_response_schema(schema);
        let body = provider.build_body(&plain).unwrap();
        assert_eq!(
            body["generationConfig"]["responseMimeType"],
            "application/json"
        );
    }

    #[test]
    fn build_body_omits_top_p_and_stop_sequences_when_none() {
        let provider = GeminiProvider::new("k").unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash");
        let body = provider.build_body(&request).unwrap();
        assert!(body.get("generationConfig").is_none());
    }

    #[test]
    fn test_provider_name() {
        let provider = GeminiProvider::new("test-key").unwrap();
        assert_eq!(provider.provider_name(), "google");
    }

    #[test]
    fn test_supported_models() {
        let provider = GeminiProvider::new("test-key").unwrap();
        let models = provider.supported_models();
        assert!(models.contains(&"gemini-3.8-flash".to_string()));
    }

    #[test]
    fn tool_response_name_is_the_function_name() {
        let provider = GeminiProvider::new("k").unwrap();
        let messages = vec![
            Message::user("w?"),
            Message::assistant("").with_tool_calls(vec![ToolCall {
                id: "call_0".into(),
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Paris"}),
                thought_signature: None,
            }]),
            Message::tool("call_0", "18C"),
        ];
        let (_, contents) = provider.convert_messages(&messages);
        let value = serde_json::to_value(&contents).unwrap();
        assert_eq!(
            value[2]["parts"][0]["functionResponse"]["name"],
            "get_weather"
        );

        let (_, alone) =
            provider.convert_messages(&[Message::tool("zzz", "x").with_name("lookup")]);
        let value = serde_json::to_value(&alone).unwrap();
        assert_eq!(value[0]["parts"][0]["functionResponse"]["name"], "lookup");

        let (_, bare) = provider.convert_messages(&[Message::tool("zzz", "x")]);
        let value = serde_json::to_value(&bare).unwrap();
        assert_eq!(value[0]["parts"][0]["functionResponse"]["name"], "zzz");
    }

    #[test]
    fn parallel_tool_responses_share_one_user_content() {
        let provider = GeminiProvider::new("k").unwrap();
        let call = |id: &str, name: &str| ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: serde_json::json!({}),
            thought_signature: None,
        };
        let messages = vec![
            Message::user("go"),
            Message::assistant("").with_tool_calls(vec![call("call_0", "a"), call("call_1", "b")]),
            Message::tool("call_0", "ra"),
            Message::tool("call_1", "rb"),
            Message::user("next"),
        ];
        let (_, contents) = provider.convert_messages(&messages);
        let value = serde_json::to_value(&contents).unwrap();
        assert_eq!(value.as_array().unwrap().len(), 4);
        assert_eq!(value[1]["parts"].as_array().unwrap().len(), 2);
        let parts = value[2]["parts"].as_array().unwrap();
        assert_eq!(value[2]["role"], "user");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["functionResponse"]["name"], "a");
        assert_eq!(parts[1]["functionResponse"]["name"], "b");
        // A user text turn after the responses stays a separate content.
        assert_eq!(value[3]["parts"][0]["text"], "next");
    }

    #[test]
    fn two_system_messages_are_both_sent() {
        let provider = GeminiProvider::new("k").unwrap();
        let request = CompletionRequest::new(
            vec![
                Message::system("A"),
                Message::user("hi"),
                Message::system("B"),
            ],
            "gemini-2.0-flash",
        );
        let body = provider.build_body(&request).unwrap();
        assert_eq!(
            body["systemInstruction"]["parts"],
            serde_json::json!([{"text": "A"}, {"text": "B"}])
        );
        assert_eq!(body["contents"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn blocked_candidate_returns_error_with_reason() {
        let err = parse_response(r#"{"candidates":[{"finishReason":"SAFETY"}]}"#, "m".into())
            .expect_err("a blocked candidate is an error");
        assert!(
            matches!(&err, AgentError::ApiError(m) if m == "Gemini blocked the candidate: finishReason=SAFETY"),
            "got: {err:?}"
        );
    }

    /// Gemini sends no text with these reasons. An empty reply is not a success (#1680).
    #[test]
    fn a_failed_candidate_returns_error_with_reason() {
        for reason in [
            "MALFORMED_FUNCTION_CALL",
            "TOO_MANY_TOOL_CALLS",
            "NEW_REASON",
        ] {
            let body = format!(r#"{{"candidates":[{{"finishReason":"{reason}"}}]}}"#);
            let err = parse_response(&body, "m".into()).unwrap_err();
            let want = format!("Gemini stopped the reply: finishReason={reason}");
            assert!(
                matches!(&err, AgentError::ApiError(m) if *m == want),
                "{err:?}"
            );
        }
    }

    /// The parts of a reply are one text, and the last one can be empty (#1680).
    #[test]
    fn text_parts_join_without_a_separator_and_thoughts_count_as_output() {
        let body = r#"{"candidates":[{"content":{"parts":[{"text":"{\"a\":\"b"},{"text":"c\"}"},{"text":"","thoughtSignature":"s"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"thoughtsTokenCount":5,"totalTokenCount":8}}"#;
        let out = parse_response(body, "m".into()).unwrap();
        assert_eq!(out.content, r#"{"a":"bc"}"#);
        assert_eq!(out.usage.completion_tokens, 7);
        assert_eq!(out.usage.total_tokens, 8);
    }

    #[test]
    fn an_empty_tool_list_is_not_sent() {
        let provider = GeminiProvider::new("k").unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "m").with_tools(vec![]);
        assert!(provider
            .build_body(&request)
            .unwrap()
            .get("tools")
            .is_none());
    }

    #[test]
    fn blocked_prompt_returns_error_with_reason() {
        let err = parse_response(
            r#"{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"}}"#,
            "m".into(),
        )
        .expect_err("a blocked prompt is an error");
        assert!(
            matches!(&err, AgentError::ApiError(m) if m == "Gemini blocked the prompt: blockReason=PROHIBITED_CONTENT"),
            "got: {err:?}"
        );
        let err = parse_response(r#"{"candidates":[]}"#, "m".into())
            .expect_err("no candidates is an error");
        assert!(
            matches!(&err, AgentError::ApiError(m) if m == "No candidates in response"),
            "got: {err:?}"
        );
    }

    #[test]
    fn non_text_parts_are_skipped_and_function_calls_kept() {
        let response = parse_response(MIXED_PARTS_RESPONSE, "gemini-2.0-flash".into())
            .expect("mixed parts must parse");
        assert_eq!(response.content, "hello");
        let calls = response.tool_calls.expect("one tool call expected");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, serde_json::json!({"city": "Paris"}));
        assert_eq!(response.finish_reason, "stop");
        assert_eq!(response.usage.total_tokens, 3);
    }

    /// A schema outside the `Schema` type of Gemini goes into the JSON Schema
    /// fields, and each other schema stays where it was (#1661).
    #[test]
    fn a_full_json_schema_goes_into_the_json_schema_fields() {
        let provider = GeminiProvider::new("k").unwrap();
        let body = |schema: &serde_json::Value| {
            let tool = ToolDefinition {
                name: "t".to_string(),
                description: "d".to_string(),
                parameters: schema.clone(),
            };
            let mut request = CompletionRequest::new(vec![Message::user("hi")], "gemini");
            request.tools = Some(vec![tool]);
            let with_tool = provider.build_body(&request).unwrap();
            request.tools = None;
            request.response_schema = Some(schema.clone());
            let with_schema = provider.build_body(&request).unwrap();
            // The path of `complete_structured` gives the same fields.
            request.response_schema = None;
            let (request, _) =
                crate::structured::inject_schema_for_provider(request, schema, "google");
            let injected = provider.build_body(&request).unwrap();
            assert_eq!(
                injected["generationConfig"],
                with_schema["generationConfig"]
            );
            (
                with_tool["tools"][0]["functionDeclarations"][0].clone(),
                with_schema["generationConfig"].clone(),
            )
        };
        let object = |prop: serde_json::Value| serde_json::json!({"type": "object", "properties": {"a": prop}});
        for schema in [
            object(serde_json::json!({"type": "string", "enum": ["x"], "minLength": 1})),
            object(serde_json::json!({"type": "array", "items": {"type": "integer"}})),
            object(serde_json::json!({"anyOf": [{"type": "string"}, {"type": "null"}]})),
        ] {
            let (tool, config) = body(&schema);
            assert_eq!(tool["parameters"], schema);
            assert!(tool.get("parametersJsonSchema").is_none());
            assert_eq!(config["responseSchema"], schema);
            assert!(config.get("responseJsonSchema").is_none());
        }
        for schema in [
            serde_json::json!({"$schema": "x", "type": "object"}),
            serde_json::json!({"type": "object", "additionalProperties": false}),
            serde_json::json!({"type": "object", "properties": {"a": true}}),
            object(serde_json::json!({"type": ["string", "null"]})),
            object(serde_json::json!({"enum": [1, 2]})),
            object(serde_json::json!({"items": {"$ref": "#/$defs/X"}})),
            object(serde_json::json!({"anyOf": [{"const": 1}]})),
        ] {
            let (tool, config) = body(&schema);
            assert_eq!(tool["parametersJsonSchema"], schema);
            assert!(tool.get("parameters").is_none());
            assert_eq!(config["responseJsonSchema"], schema);
            assert!(config.get("responseSchema").is_none());
        }
    }

    /// A function with no parameters comes without `args`. It is still a tool call.
    #[test]
    fn function_call_without_args_is_a_tool_call_with_empty_arguments() {
        let raw = r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"get_time"}}]},"finishReason":"STOP"}]}"#;
        let response = parse_response(raw, "gemini-2.0-flash".into()).unwrap();
        let calls = response.tool_calls.expect("one tool call expected");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments, serde_json::json!({}));
    }

    /// The thought signature of a function call goes back unchanged (Gemini 3).
    #[test]
    fn thought_signature_of_a_function_call_goes_back_on_the_same_part() {
        let raw = r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"a","args":{}},"thoughtSignature":"sig"},{"functionCall":{"name":"b","args":{}}}]},"finishReason":"STOP"}]}"#;
        let response = parse_response(raw, "gemini-3-pro-preview".into()).unwrap();
        let calls = response.tool_calls.expect("two calls");
        assert_eq!(calls[0].thought_signature.as_deref(), Some("sig"));
        assert_eq!(calls[1].thought_signature, None);

        let provider = GeminiProvider::new("k").unwrap();
        let messages = vec![
            Message::user("go"),
            Message::assistant("").with_tool_calls(calls),
        ];
        let (_, contents) = provider.convert_messages(&messages);
        let value = serde_json::to_value(&contents).unwrap();
        assert_eq!(value[1]["parts"][0]["thoughtSignature"], "sig");
        assert_eq!(value[1]["parts"][0]["functionCall"]["name"], "a");
        assert!(value[1]["parts"][1].get("thoughtSignature").is_none());
    }

    #[test]
    fn tool_round_trip_request_and_response() {
        let provider = GeminiProvider::new("k").unwrap();
        let tools = vec![ToolDefinition {
            name: "get_weather".into(),
            description: "d".into(),
            parameters: serde_json::json!({"type": "object"}),
        }];
        let request =
            CompletionRequest::new(vec![Message::user("w?")], "gemini-2.0-flash").with_tools(tools);
        let body = provider.build_body(&request).unwrap();
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["name"],
            "get_weather"
        );

        let response = parse_response(MIXED_PARTS_RESPONSE, "gemini-2.0-flash".into()).unwrap();
        let call = response.tool_calls.expect("tool call expected").remove(0);
        let call_id = call.id.clone();
        let messages = vec![
            Message::assistant("").with_tool_calls(vec![call]),
            Message::tool(call_id, "18C"),
        ];
        let (_, contents) = provider.convert_messages(&messages);
        let value = serde_json::to_value(&contents).unwrap();
        assert_eq!(
            value[1]["parts"][0]["functionResponse"]["name"],
            "get_weather"
        );
        assert_eq!(
            value[1]["parts"][0]["functionResponse"]["response"],
            serde_json::json!({"result": "18C"})
        );
    }

    #[test]
    fn redact_key_replaces_every_occurrence() {
        assert_eq!(redact_key("a K b K", "K"), "a [redacted] b [redacted]");
        assert_eq!(redact_key("a K b", ""), "a K b");
    }

    #[test]
    fn gemini_stream_idle_timeout_default_and_builder() {
        let provider = GeminiProvider::new("test-key").unwrap();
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
}
