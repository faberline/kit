use super::openai_stream;
use super::provider::{
    add_extras, CompletionRequest, CompletionResponse, LLMProvider, StreamResponse, ToolDefinition,
};
use crate::error::{AgentError, AgentResult};
use crate::types::{Message, Role, TokenUsage, ToolCall};
use async_trait::async_trait;
use kit_http::client::{HttpClient, HttpClientConfig, HttpError, HttpMethod, RequestBuilder};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tracing::debug;

/// OpenAI LLM provider
pub struct OpenAIProvider {
    client: Arc<HttpClient>,
    /// Client for streams: a long ceiling, because the idle timeout is the real limit.
    stream_client: Arc<HttpClient>,
    api_key: String,
    default_model: String,
    stream_idle_timeout: std::time::Duration,
}

impl OpenAIProvider {
    /// Create a provider for the OpenAI API with the given API key.
    ///
    /// This call makes no network request.
    ///
    /// # Errors
    ///
    /// Returns an error when the HTTP client cannot be built.
    pub fn new(api_key: impl Into<String>) -> AgentResult<Self> {
        Self::with_base_url(api_key, "https://api.openai.com")
    }

    /// Create with a custom base URL (e.g., internal gateway, Azure OpenAI).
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
            default_model: "gpt-6-luna".to_string(),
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

    fn convert_message(&self, msg: &Message) -> OpenAIMessage {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
        .to_string();

        OpenAIMessage {
            role,
            content: Some(msg.content.clone()),
            name: msg.name.clone(),
            // OpenAI refuses an empty list.
            tool_calls: msg
                .tool_calls
                .as_ref()
                .filter(|c| !c.is_empty())
                .map(|calls| {
                    calls
                        .iter()
                        .map(|c| OpenAIToolCall {
                            id: c.id.clone(),
                            r#type: "function".to_string(),
                            function: OpenAIFunctionCall {
                                name: c.name.clone(),
                                arguments: c.arguments.to_string(),
                            },
                        })
                        .collect()
                }),
            tool_call_id: msg.tool_call_id.clone(),
            refusal: None,
        }
    }

    fn convert_tool(&self, tool: &ToolDefinition) -> OpenAITool {
        OpenAITool {
            r#type: "function".to_string(),
            function: OpenAIFunction {
                name: tool.name.clone(),
                description: tool.description.clone(),
                parameters: tool.parameters.clone(),
            },
        }
    }

    fn build_request(&self, url: &str, body: serde_json::Value) -> RequestBuilder {
        RequestBuilder::new(HttpMethod::Post, url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json_value(body)
    }

    /// Build the JSON body of a chat completion request.
    fn build_body(
        &self,
        request: &CompletionRequest,
        model: &str,
    ) -> AgentResult<serde_json::Value> {
        let messages: Vec<OpenAIMessage> = request
            .messages
            .iter()
            .map(|m| self.convert_message(m))
            .collect();

        let tools: Option<Vec<OpenAITool>> = request
            .tools
            .as_ref()
            .filter(|tools| !tools.is_empty())
            .map(|tools| tools.iter().map(|t| self.convert_tool(t)).collect());

        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
        });

        if let Some(temp) = request.temperature {
            body["temperature"] = serde_json::json!(temp);
        }

        if let Some(top_p) = request.top_p {
            body["top_p"] = serde_json::json!(top_p);
        }

        if let Some(stop) = &request.stop {
            body["stop"] = serde_json::json!(stop);
        }

        if let Some(max_tokens) = request.max_tokens {
            let key = if uses_max_completion_tokens(model) {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            body[key] = serde_json::json!(max_tokens);
        }

        // The gpt-6 models accept tools on this endpoint only without reasoning.
        if let Some(effort) = request.extras.get("reasoning_effort") {
            body["reasoning_effort"] = effort.clone();
        } else if tools.is_some() && gpt_generation(model) >= 6 {
            body["reasoning_effort"] = serde_json::json!("none");
        }

        if let Some(tools) = tools {
            body["tools"] = serde_json::to_value(tools)?;
        }

        // Structured output: map response_schema → response_format (native) or extras fallback.
        // A schema that cannot meet strict mode is sent unchanged with strict: false.
        if let Some(schema) = &request.response_schema {
            let (strict, schema_value) = match strict_root(schema) {
                Some(strict_schema) => (true, strict_schema),
                None => (false, schema.clone()),
            };
            body["response_format"] = serde_json::json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "strict": strict,
                    "schema": schema_value
                }
            });
        } else if let Some(rf) = request.extras.get("response_format") {
            body["response_format"] = rf.clone();
        }
        add_extras(&mut body, request, &["tools", "stream"]);

        Ok(body)
    }
}

/// True when the model needs `max_completion_tokens` instead of `max_tokens`
/// (the o-series, and gpt-5 and later).
fn uses_max_completion_tokens(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    if matches!(m.as_str(), "o1" | "o3" | "o4") {
        return true;
    }
    gpt_generation(&m) >= 5
        || ["o1-", "o3-", "o4-", "o1.", "o3.", "o4."]
            .iter()
            .any(|prefix| m.starts_with(prefix))
}

/// The number after `gpt-`: 6 for `gpt-6-luna`. 0 for another name. Azure
/// writes 3.5 as `35`, which counts as 3.
pub(crate) fn gpt_generation(model: &str) -> u32 {
    let m = model.to_ascii_lowercase();
    let digits = m
        .strip_prefix("gpt-")
        .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
        .unwrap_or_default();
    match digits.parse() {
        Ok(35) => 3,
        Ok(n) => n,
        Err(_) => 0,
    }
}

/// The error for a reply that holds a refusal in place of content.
pub(super) fn refusal_error(text: &str) -> AgentError {
    AgentError::ApiError(format!("OpenAI refused the request: {text}"))
}

/// The finish reason of a reply from which the content filter removed text.
pub(super) const CONTENT_FILTER: &str = "content_filter";

/// The error for such a reply. The other providers give an error for a blocked reply too.
pub(super) fn content_filter_error() -> AgentError {
    AgentError::ApiError("OpenAI blocked the reply: finish_reason=content_filter".to_string())
}

/// The keywords that OpenAI strict mode accepts. One other keyword in a schema
/// makes OpenAI refuse the whole request.
const STRICT_KEYS: &[&str] = &[
    "$defs",
    "$ref",
    "$schema",
    "additionalProperties",
    "anyOf",
    "const",
    "definitions",
    "description",
    "enum",
    "exclusiveMaximum",
    "exclusiveMinimum",
    "format",
    "items",
    "maxItems",
    "maxLength",
    "maximum",
    "minItems",
    "minLength",
    "minimum",
    "multipleOf",
    "pattern",
    "properties",
    "required",
    "title",
    "type",
];

/// The values of `format` that OpenAI strict mode accepts.
const STRICT_FORMATS: &[&str] = &[
    "date",
    "date-time",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "time",
    "uuid",
];

/// `true` when `type` of a schema is `name`, or a list that has `name`.
fn has_type(map: &serde_json::Map<String, serde_json::Value>, name: &str) -> bool {
    match map.get("type") {
        Some(serde_json::Value::Array(types)) => types.iter().any(|t| t == name),
        Some(t) => t == name,
        None => false,
    }
}

/// Return the strict form of a whole response schema, or `None` when it has none.
/// The root must be one object: strict mode accepts no other root.
fn strict_root(schema: &serde_json::Value) -> Option<serde_json::Value> {
    let map = schema.as_object()?;
    if map.get("type")? != "object" || map.contains_key("anyOf") {
        return None;
    }
    strictify_schema(schema)
}

/// Return a copy of `schema` that meets OpenAI strict mode, or `None` when it cannot.
fn strictify_schema(schema: &serde_json::Value) -> Option<serde_json::Value> {
    let map = schema.as_object()?;
    if map.keys().any(|key| !STRICT_KEYS.contains(&key.as_str())) {
        return None;
    }
    if let Some(format) = map.get("format") {
        if !STRICT_FORMATS.contains(&format.as_str()?) {
            return None;
        }
    }
    // Strict mode needs a type for each value, and an item schema for each array.
    if !["type", "anyOf", "$ref"]
        .iter()
        .any(|key| map.contains_key(*key))
        || (has_type(map, "array") && !map.contains_key("items"))
    {
        return None;
    }
    // A reference must have no other keyword next to it.
    if map.contains_key("$ref") && map.len() > 1 {
        return None;
    }
    let mut out = map.clone();

    // Every object in a definition must meet strict mode too.
    for key in ["$defs", "definitions"] {
        if let Some(defs) = map.get(key) {
            let mut strict_defs = serde_json::Map::new();
            for (name, def) in defs.as_object()? {
                strict_defs.insert(name.clone(), strictify_schema(def)?);
            }
            out.insert(key.to_string(), serde_json::Value::Object(strict_defs));
        }
    }

    let is_object = has_type(map, "object") || map.contains_key("properties");
    if is_object {
        let properties = map.get("properties")?.as_object()?;
        let required: Vec<&str> = match map.get("required") {
            None => Vec::new(),
            Some(value) => value
                .as_array()?
                .iter()
                .map(|v| v.as_str())
                .collect::<Option<Vec<&str>>>()?,
        };
        // Every property must be required; making an optional one required would change its meaning.
        if properties
            .keys()
            .any(|key| !required.contains(&key.as_str()))
        {
            return None;
        }

        // Strict mode needs `additionalProperties: false`; an open map would change its meaning.
        if map
            .get("additionalProperties")
            .is_some_and(|v| v != &serde_json::Value::Bool(false))
        {
            return None;
        }

        let mut strict_properties = serde_json::Map::new();
        for (key, value) in properties {
            strict_properties.insert(key.clone(), strictify_schema(value)?);
        }
        out.insert(
            "properties".to_string(),
            serde_json::Value::Object(strict_properties),
        );
        out.insert(
            "additionalProperties".to_string(),
            serde_json::Value::Bool(false),
        );
    }

    if let Some(items) = map.get("items") {
        out.insert("items".to_string(), strictify_schema(items)?);
    }

    if let Some(variants) = map.get("anyOf").and_then(|v| v.as_array()) {
        let mut strict_variants = Vec::with_capacity(variants.len());
        for variant in variants {
            strict_variants.push(strictify_schema(variant)?);
        }
        out.insert(
            "anyOf".to_string(),
            serde_json::Value::Array(strict_variants),
        );
    }

    Some(serde_json::Value::Object(out))
}

/// Build the API error. The API key never appears in the message.
fn api_error(status: u16, body: &str, api_key: &str) -> AgentError {
    let text = if api_key.is_empty() {
        body.to_string()
    } else {
        body.replace(api_key, "[redacted]")
    };
    AgentError::ApiError(format!("OpenAI API error ({status}): {text}"))
}

/// Parse a chat completion response body.
fn parse_response(response_text: &str) -> AgentResult<CompletionResponse> {
    let openai_response: OpenAIResponse = serde_json::from_str(response_text)?;

    let choice = openai_response
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| AgentError::ApiError("No choices in response".to_string()))?;

    if let Some(text) = choice.message.refusal.filter(|t| !t.is_empty()) {
        return Err(refusal_error(&text));
    }
    if choice.finish_reason == CONTENT_FILTER {
        return Err(content_filter_error());
    }

    let tool_calls = choice.message.tool_calls.filter(|c| !c.is_empty());
    let tool_calls: Option<Vec<ToolCall>> = match tool_calls {
        None => None,
        Some(calls) => {
            let mut parsed = Vec::with_capacity(calls.len());
            for c in calls {
                let arguments = if c.function.arguments.trim().is_empty() {
                    serde_json::json!({})
                } else {
                    serde_json::from_str(&c.function.arguments).map_err(|_| {
                        AgentError::MalformedLLMResponse(format!(
                            "OpenAI tool call '{}' (id {}) has arguments that are not valid JSON: {}",
                            c.function.name, c.id, c.function.arguments
                        ))
                    })?
                };
                parsed.push(ToolCall {
                    id: c.id,
                    name: c.function.name,
                    arguments,
                    thought_signature: None,
                });
            }
            Some(parsed)
        }
    };

    let usage = openai_response.usage.unwrap_or_default();

    Ok(CompletionResponse {
        content: choice.message.content.unwrap_or_default(),
        finish_reason: choice.finish_reason,
        model: openai_response.model,
        tool_calls,
        usage: TokenUsage {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            total_tokens: usage.total_tokens,
        },
        metadata: HashMap::new(),
    })
}

#[async_trait]
impl LLMProvider for OpenAIProvider {
    fn provider_name(&self) -> &str {
        "openai"
    }

    fn supported_models(&self) -> Vec<String> {
        [
            "gpt-6.3-astra",
            "gpt-6.2-sol",
            "gpt-6.1-terra",
            "gpt-6-luna",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-4o",
            "gpt-4o-mini",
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

        debug!("OpenAI completion request: model={}", model);

        let body = self.build_body(&request, &model)?;

        let builder = self.build_request("/v1/chat/completions", body);
        let response = self.client.execute_builder(builder).await.map_err(|e| {
            AgentError::HttpError(super::claude::redact(&e.to_string(), &self.api_key))
        })?;

        if !response.is_success() {
            let error_text = response
                .text()
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(api_error(response.status_code, &error_text, &self.api_key));
        }

        parse_response(&response.text()?)
    }

    async fn complete_stream(&self, request: CompletionRequest) -> AgentResult<StreamResponse> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };

        debug!("OpenAI streaming request: model={}", model);

        let mut body = self.build_body(&request, &model)?;
        body["stream"] = serde_json::json!(true);

        let builder = self.build_request("/v1/chat/completions", body);
        let byte_stream = self
            .stream_client
            .execute_builder_stream(builder)
            .await
            .map_err(|e| match e {
                HttpError::Status { code, message } => api_error(code, &message, &self.api_key),
                other => {
                    AgentError::HttpError(super::claude::redact(&other.to_string(), &self.api_key))
                }
            })?;

        let chunk_stream = Box::pin(openai_stream::parse_openai_sse_stream(
            byte_stream,
            self.stream_idle_timeout,
        ));
        let chunk_stream = super::claude::redact_stream_errors(chunk_stream, self.api_key.clone());

        Ok(Box::pin(chunk_stream))
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAIMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAIToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    /// Only in a reply: the text of a refusal.
    #[serde(default, skip_serializing)]
    refusal: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAIToolCall {
    id: String,
    /// Some compatible servers leave it out of a reply.
    #[serde(default)]
    r#type: String,
    function: OpenAIFunctionCall,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAIFunctionCall {
    name: String,
    arguments: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAITool {
    r#type: String,
    function: OpenAIFunction,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAIFunction {
    name: String,
    description: String,
    parameters: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct OpenAIResponse {
    model: String,
    choices: Vec<OpenAIChoice>,
    /// Some compatible servers leave it out, or send `null`.
    #[serde(default)]
    usage: Option<OpenAIUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAIChoice {
    message: OpenAIMessage,
    finish_reason: String,
}

#[derive(Debug, Default, Deserialize)]
struct OpenAIUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Schema;

    /// Optional property `b`: cannot meet strict mode.
    fn optional_property_schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["a"]
        })
    }

    fn tool_call_response(arguments: &str) -> String {
        serde_json::json!({
            "id": "x",
            "model": "gpt-4o",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": arguments}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        })
        .to_string()
    }

    #[test]
    fn build_body_sends_temperature_and_extras_response_format() {
        let provider = OpenAIProvider::new("k").unwrap();
        let mut request =
            CompletionRequest::new(vec![Message::user("hi")], "gpt-4o").with_temperature(0.5);
        request.extras.insert(
            "response_format".to_string(),
            serde_json::json!({"type": "json_object"}),
        );
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        assert_eq!(body["temperature"], serde_json::json!(0.5));
        assert_eq!(
            body["response_format"],
            serde_json::json!({"type": "json_object"})
        );
    }

    #[test]
    fn text_response_has_no_tool_calls() {
        let text = serde_json::json!({
            "id": "x",
            "model": "gpt-4o",
            "choices": [{
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        })
        .to_string();
        let response = parse_response(&text).expect("a text reply must parse");
        assert!(response.tool_calls.is_none(), "{response:?}");
        assert_eq!(response.content, "hello");
        assert_eq!(response.finish_reason, "stop");
    }

    #[test]
    fn test_provider_name() {
        let provider = OpenAIProvider::new("test-key").unwrap();
        assert_eq!(provider.provider_name(), "openai");
    }

    #[test]
    fn test_supported_models() {
        let provider = OpenAIProvider::new("test-key").unwrap();
        let models = provider.supported_models();
        assert!(models.contains(&"gpt-4o".to_string()));
    }

    #[test]
    fn uses_max_completion_tokens_matches_o_series_and_gpt5() {
        for model in [
            "o1",
            "o1-mini",
            "o3-mini",
            "o4-mini",
            "gpt-5",
            "gpt-5-mini",
            "gpt-5.6-terra",
            "gpt-6-luna",
            "gpt-10",
            "O3-mini",
        ] {
            assert!(
                uses_max_completion_tokens(model),
                "expected true for {model}"
            );
        }
        for model in [
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4-turbo",
            "gpt-3.5-turbo",
            "gpt-35-turbo",
            "gpt-oss-20b",
            "ft:gpt-4o:x",
            "omni",
            "",
        ] {
            assert!(
                !uses_max_completion_tokens(model),
                "expected false for {model}"
            );
        }
    }

    #[test]
    fn build_body_uses_max_completion_tokens_for_o3() {
        let provider = OpenAIProvider::new("k").unwrap();
        let request =
            CompletionRequest::new(vec![Message::user("hi")], "o3-mini").with_max_tokens(100);
        let body = provider.build_body(&request, "o3-mini").unwrap();
        assert_eq!(body["max_completion_tokens"], 100);
        assert!(body.get("max_tokens").is_none());
    }

    /// gpt-6 refuses tools with reasoning on this endpoint (#1636).
    #[test]
    fn build_body_turns_reasoning_off_for_gpt6_with_tools() {
        let provider = OpenAIProvider::new("k").unwrap();
        let tool = ToolDefinition {
            name: "f".to_string(),
            description: "d".to_string(),
            parameters: serde_json::json!({"type": "object"}),
        };
        let plain = CompletionRequest::new(vec![Message::user("hi")], "m");
        let body = provider.build_body(&plain, "gpt-6-luna").unwrap();
        assert!(body.get("reasoning_effort").is_none());

        let mut request = plain.clone().with_tools(vec![tool]);
        let body = provider.build_body(&request, "gpt-6-luna").unwrap();
        assert_eq!(body["reasoning_effort"], "none");
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        assert!(body.get("reasoning_effort").is_none());

        let low = serde_json::json!("low");
        request.extras.insert("reasoning_effort".to_string(), low);
        let body = provider.build_body(&request, "gpt-6-luna").unwrap();
        assert_eq!(body["reasoning_effort"], "low");
    }

    /// OpenAI answers HTTP 400 to an empty list (#1636).
    #[test]
    fn build_body_leaves_out_empty_lists() {
        let provider = OpenAIProvider::new("k").unwrap();
        let message = Message::assistant("hi").with_tool_calls(vec![]);
        let request = CompletionRequest::new(vec![message], "gpt-4o").with_tools(vec![]);
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        assert!(body.get("tools").is_none());
        assert!(body["messages"][0].get("tool_calls").is_none());
    }

    /// The filter removed a part of the text, so the rest is not a reply (#1680).
    #[test]
    fn a_filtered_reply_is_an_error() {
        let body = serde_json::json!({"model": "m", "choices": [{
            "message": {"role": "assistant", "content": "a"}, "finish_reason": "content_filter"
        }]});
        let err = parse_response(&body.to_string()).unwrap_err();
        assert!(matches!(&err, AgentError::ApiError(m) if m.contains("content_filter")));
    }

    #[test]
    fn a_refusal_is_an_error_and_an_empty_call_list_is_none() {
        let reply = |message: serde_json::Value| {
            let choice = serde_json::json!({"message": message, "finish_reason": "stop"});
            parse_response(&serde_json::json!({"model": "m", "choices": [choice]}).to_string())
        };
        let refused = serde_json::json!({"role": "assistant", "content": null, "refusal": "No."});
        let err = reply(refused).unwrap_err();
        assert!(matches!(err, AgentError::ApiError(m) if m == "OpenAI refused the request: No."));

        let text = serde_json::json!({
            "role": "assistant", "content": "a", "refusal": null, "tool_calls": []
        });
        let response = reply(text).unwrap();
        assert_eq!(response.content, "a");
        assert!(response.tool_calls.is_none());
        assert_eq!(response.usage.total_tokens, 0);
    }

    #[test]
    fn build_body_sends_top_p_and_stop() {
        let provider = OpenAIProvider::new("k").unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o")
            .with_top_p(0.5)
            .with_stop(vec!["END".to_string()]);
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        assert_eq!(body["top_p"], 0.5);
        assert_eq!(body["stop"], serde_json::json!(["END"]));
    }

    #[test]
    fn build_body_omits_top_p_and_stop_when_none() {
        let provider = OpenAIProvider::new("k").unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o");
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        assert!(body.get("top_p").is_none());
        assert!(body.get("stop").is_none());
    }

    #[test]
    fn build_body_uses_max_tokens_for_gpt4o() {
        let provider = OpenAIProvider::new("k").unwrap();
        let request =
            CompletionRequest::new(vec![Message::user("hi")], "gpt-4o").with_max_tokens(100);
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        assert_eq!(body["max_tokens"], 100);
        assert!(body.get("max_completion_tokens").is_none());
    }

    #[test]
    fn strictify_adds_additional_properties_false_to_nested_objects() {
        let input = serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "address": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            },
            "required": ["name", "address"]
        });
        let out = strictify_schema(&input).expect("schema must be strict-compatible");
        assert_eq!(out["additionalProperties"], serde_json::Value::Bool(false));
        assert_eq!(
            out["properties"]["address"]["additionalProperties"],
            serde_json::Value::Bool(false)
        );
        assert_eq!(
            out["properties"]["address"]["required"],
            serde_json::json!(["city"])
        );
        let mut root_required: Vec<String> = out["required"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        root_required.sort();
        assert_eq!(
            root_required,
            vec!["address".to_string(), "name".to_string()]
        );
    }

    #[test]
    fn strictify_handles_array_items() {
        let input = serde_json::json!({
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"k": {"type": "string"}},
                        "required": ["k"]
                    }
                }
            },
            "required": ["tags"]
        });
        let out = strictify_schema(&input).expect("schema must be strict-compatible");
        assert_eq!(
            out["properties"]["tags"]["items"]["additionalProperties"],
            serde_json::Value::Bool(false)
        );
    }

    #[test]
    fn strictify_handles_any_of() {
        let input = serde_json::json!({
            "type": "object",
            "properties": {
                "v": {
                    "anyOf": [
                        {"type": "null"},
                        {
                            "type": "object",
                            "properties": {"a": {"type": "string"}},
                            "required": ["a"]
                        }
                    ]
                }
            },
            "required": ["v"]
        });
        let out = strictify_schema(&input).expect("schema must be strict-compatible");
        assert_eq!(
            out["properties"]["v"]["anyOf"][0],
            serde_json::json!({"type": "null"})
        );
        assert_eq!(
            out["properties"]["v"]["anyOf"][1]["additionalProperties"],
            serde_json::Value::Bool(false)
        );
    }

    #[test]
    fn strictify_any_of_with_optional_variant_is_none() {
        let input = serde_json::json!({
            "type": "object",
            "properties": {
                "v": {
                    "anyOf": [
                        {"type": "null"},
                        {
                            "type": "object",
                            "properties": {"a": {"type": "string"}},
                            "required": []
                        }
                    ]
                }
            },
            "required": ["v"]
        });
        assert!(strictify_schema(&input).is_none());
    }

    #[test]
    fn strictify_object_without_required() {
        let input = serde_json::json!({"type": "object", "properties": {}});
        assert_eq!(
            strictify_schema(&input),
            Some(serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }))
        );
    }

    #[test]
    fn strictify_returns_none_for_optional_property() {
        assert!(strictify_schema(&optional_property_schema()).is_none());
        assert!(strictify_schema(&serde_json::json!({"type": "object"})).is_none());
    }

    #[test]
    fn build_body_strict_schema_request_shape() {
        let provider = OpenAIProvider::new("k").unwrap();
        let schema = Schema::object()
            .field("name", Schema::string())
            .required(&["name"])
            .build()
            .to_json_schema();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o")
            .with_response_schema(schema);
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        assert_eq!(body["response_format"]["type"], "json_schema");
        assert_eq!(body["response_format"]["json_schema"]["strict"], true);
        assert_eq!(
            body["response_format"]["json_schema"]["schema"]["additionalProperties"],
            serde_json::Value::Bool(false)
        );
    }

    #[test]
    fn strictify_recurses_into_defs_and_definitions() {
        for key in ["$defs", "definitions"] {
            let input = serde_json::json!({
                "type": "object",
                "properties": {"a": {"$ref": format!("#/{key}/X")}},
                "required": ["a"],
                key: {"X": {
                    "type": "object",
                    "properties": {"b": {"type": "string"}},
                    "required": ["b"]
                }}
            });
            let out = strictify_schema(&input).expect("schema must be strict-compatible");
            assert_eq!(out[key]["X"]["additionalProperties"], false);
        }
    }

    #[test]
    fn strictify_returns_none_for_unsupported_keywords_and_bad_defs() {
        for key in ["oneOf", "allOf", "not"] {
            let input = serde_json::json!({key: [{"type": "string"}]});
            assert!(strictify_schema(&input).is_none(), "{key}");
        }
        // A definition that cannot meet strict mode, and a malformed $defs.
        let bad_def = serde_json::json!({"$defs": {"X": {"type": "object"}}});
        assert!(strictify_schema(&bad_def).is_none());
        assert!(strictify_schema(&serde_json::json!({"$defs": 1})).is_none());
    }

    /// Only the keywords, formats and shapes that strict mode accepts are sent with
    /// `strict: true`. OpenAI refuses the whole request for any other one.
    #[test]
    fn build_body_is_strict_only_for_a_schema_that_strict_mode_accepts() {
        let provider = OpenAIProvider::new("k").unwrap();
        let strict_of = |schema: serde_json::Value| {
            let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o")
                .with_response_schema(schema.clone());
            let body = provider.build_body(&request, "gpt-4o").unwrap();
            let sent = &body["response_format"]["json_schema"];
            let strict = sent["strict"].as_bool().unwrap();
            assert!(strict || sent["schema"] == schema, "{schema}");
            strict
        };
        let with_value = |value: serde_json::Value| {
            strict_of(serde_json::json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {"v": value},
                "required": ["v"]
            }))
        };
        for value in [
            serde_json::json!({"type": "string", "format": "date-time", "title": "When"}),
            serde_json::json!({"type": "integer", "minimum": 0, "maximum": 9}),
            serde_json::json!({"type": ["string", "null"], "enum": ["a", null]}),
            serde_json::json!({"type": "array", "items": {"type": "string"}, "minItems": 1}),
            serde_json::json!({"type": ["object", "null"], "properties": {}}),
        ] {
            assert!(with_value(value.clone()), "{value}");
        }
        for value in [
            serde_json::json!({"type": "array", "items": {"type": "string"}, "uniqueItems": true}),
            serde_json::json!({"type": "integer", "format": "uint32"}),
            serde_json::json!({"type": "string", "format": 1}),
            serde_json::json!({"type": "string", "default": "x"}),
            serde_json::json!({"type": "string", "if": {"const": "x"}, "then": {}}),
            serde_json::json!({"type": "array"}),
            serde_json::json!({"type": ["object", "null"]}),
            serde_json::json!({"description": "any value"}),
            serde_json::json!({"$ref": "#", "description": "the parent"}),
            serde_json::json!(true),
        ] {
            assert!(!with_value(value.clone()), "{value}");
        }
        // The root must be one object.
        for root in [
            serde_json::json!({"type": "string"}),
            serde_json::json!({"anyOf": [{"type": "string"}]}),
            serde_json::json!({"type": "object", "properties": {}, "anyOf": [{"type": "string"}]}),
            serde_json::json!(true),
        ] {
            assert!(!strict_of(root.clone()), "{root}");
        }
    }

    #[test]
    fn build_body_schema_with_defs_is_strict_valid() {
        let provider = OpenAIProvider::new("k").unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/X"}},
            "required": ["a"],
            "$defs": {"X": {
                "type": "object",
                "properties": {"b": {"type": "string"}},
                "required": ["b"]
            }}
        });
        let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o")
            .with_response_schema(schema);
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        let rf = &body["response_format"]["json_schema"];
        assert_eq!(rf["strict"], true);
        assert_eq!(rf["schema"]["$defs"]["X"]["additionalProperties"], false);
    }

    #[test]
    fn build_body_non_strict_schema_falls_back() {
        let provider = OpenAIProvider::new("k").unwrap();
        let schema = optional_property_schema();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o")
            .with_response_schema(schema.clone());
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        assert_eq!(body["response_format"]["json_schema"]["strict"], false);
        assert_eq!(body["response_format"]["json_schema"]["schema"], schema);
    }

    #[test]
    fn build_body_schema_with_open_additional_properties_falls_back() {
        let provider = OpenAIProvider::new("k").unwrap();
        let flattened = serde_json::json!({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": {"type": "integer"}
        });
        let map = serde_json::json!({
            "type": "object",
            "properties": {},
            "additionalProperties": {"type": "integer"}
        });
        for schema in [flattened, map] {
            let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o")
                .with_response_schema(schema.clone());
            let body = provider.build_body(&request, "gpt-4o").unwrap();
            assert_eq!(body["response_format"]["json_schema"]["strict"], false);
            assert_eq!(body["response_format"]["json_schema"]["schema"], schema);
        }
        let nested = serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "object", "properties": {}, "additionalProperties": true}},
            "required": ["a"],
            "additionalProperties": false
        });
        assert!(strictify_schema(&nested).is_none());
    }

    #[test]
    fn bad_tool_arguments_return_error_with_tool_name_and_raw_text() {
        let text = tool_call_response("{\"city\": Paris");
        let result = parse_response(&text);
        assert!(
            matches!(&result, Err(AgentError::MalformedLLMResponse(m))
                if m.contains("get_weather")
                    && m.contains("call_1")
                    && m.contains("{\"city\": Paris")),
            "expected MalformedLLMResponse, got {result:?}"
        );
    }

    #[test]
    fn empty_tool_arguments_become_empty_object() {
        let text = tool_call_response("");
        let response = parse_response(&text).expect("empty arguments must parse");
        let calls = response.tool_calls.expect("tool calls expected");
        assert_eq!(calls[0].arguments, serde_json::json!({}));
    }

    #[test]
    fn tool_round_trip_request_and_response() {
        let provider = OpenAIProvider::new("k").unwrap();
        let messages = vec![
            Message::user("weather in Paris?"),
            Message::assistant("").with_tool_calls(vec![ToolCall {
                id: "call_1".into(),
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Paris"}),
                thought_signature: None,
            }]),
            Message::tool("call_1", "18C"),
        ];
        let tools = vec![ToolDefinition {
            name: "get_weather".into(),
            description: "d".into(),
            parameters: serde_json::json!({"type": "object"}),
        }];
        let request = CompletionRequest::new(messages, "gpt-4o").with_tools(tools);
        let body = provider.build_body(&request, "gpt-4o").unwrap();
        assert_eq!(
            body["messages"][1]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        assert_eq!(
            body["messages"][1]["tool_calls"][0]["function"]["arguments"],
            "{\"city\":\"Paris\"}"
        );
        assert_eq!(body["messages"][2]["role"], "tool");
        assert_eq!(body["messages"][2]["tool_call_id"], "call_1");
        assert_eq!(body["tools"][0]["function"]["name"], "get_weather");

        let text = tool_call_response("{\"city\":\"Paris\"}");
        let response = parse_response(&text).expect("valid tool call must parse");
        let calls = response.tool_calls.expect("tool calls expected");
        assert_eq!(calls[0].arguments, serde_json::json!({"city": "Paris"}));
        assert_eq!(response.finish_reason, "tool_calls");
        assert_eq!(response.usage.total_tokens, 3);
        assert_eq!(response.content, "");
    }

    #[test]
    fn api_error_redacts_the_key() {
        let err = api_error(401, "bad key sk-secret-123 given", "sk-secret-123");
        assert!(
            matches!(&err, AgentError::ApiError(m)
                if !m.contains("sk-secret-123") && m.contains("[redacted]") && m.contains("401")),
            "expected ApiError, got {err:?}"
        );
        let err = api_error(500, "x", "");
        assert!(
            matches!(&err, AgentError::ApiError(m) if m.contains('x')),
            "expected ApiError, got {err:?}"
        );
    }

    #[tokio::test]
    async fn error_body_with_invalid_utf8_gives_unknown_error_text() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut buf = [0u8; 8192];
                let _ = stream.read(&mut buf);
                let mut reply =
                    b"HTTP/1.1 400 Bad Request\r\nContent-Length: 2\r\nConnection: close\r\n\r\n"
                        .to_vec();
                reply.extend_from_slice(&[0xFF, 0xFE]);
                let _ = stream.write_all(&reply);
            }
        });

        let provider =
            OpenAIProvider::with_base_url("test-key", format!("http://127.0.0.1:{port}")).unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o-mini");
        let err = provider.complete(request).await.unwrap_err();

        assert!(
            matches!(&err, AgentError::ApiError(m) if m == "OpenAI API error (400): Unknown error"),
            "expected ApiError, got {err:?}"
        );
    }

    #[tokio::test]
    async fn complete_stream_error_event_redacts_key() {
        let body = "data: {\"error\":{\"message\":\"bad sk-secret-key\"}}\n\n".to_string();
        let url = super::super::test_server::serve(200, "text/event-stream", Some(body)).await;
        let provider = OpenAIProvider::with_base_url("sk-secret-key", url).unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o-mini");
        let mut stream = provider.complete_stream(request).await.unwrap();
        use futures::StreamExt;
        let text = stream.next().await.unwrap().unwrap_err().to_string();
        assert!(!text.contains("sk-secret-key"), "key leaked: {text}");
        assert!(text.contains("[redacted]"), "no redaction: {text}");
    }

    #[tokio::test]
    async fn complete_transport_error_is_an_http_error() {
        let url = super::super::test_server::serve(200, "text/plain", None).await;
        let provider = OpenAIProvider::with_base_url("sk-secret-key", url).unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o-mini");
        let err = provider.complete(request).await.unwrap_err();
        assert!(matches!(err, AgentError::HttpError(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn complete_stream_transport_error_is_a_retriable_http_error() {
        let provider =
            OpenAIProvider::with_base_url("sk-secret-key", "http://127.0.0.1:1").unwrap();
        let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o-mini");
        let err = provider.complete_stream(request).await.err().unwrap();
        assert!(matches!(err, AgentError::HttpError(_)), "got {err:?}");
        assert!(err.is_retriable());
    }
}
