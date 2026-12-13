use crate::error::{AgentError, AgentResult};
use crate::llm::{CompletionRequest, CompletionResponse, LLMProvider, ToolDefinition};
use crate::types::Message;
use serde_json::Value;

/// Validate a JSON value against a JSON Schema.
///
/// The schema is resolved with no network access and no file access. A `$ref`
/// to a place inside the schema (`#/$defs/...`, an `$id` of a subschema) and a
/// reference to a JSON Schema meta-schema (draft 4 to 2020-12) resolve. A
/// reference to other external schema, for example an `http:`, `https:` or
/// `file:` URL, returns [`AgentError::SchemaValidationError`] with the text
/// `external schema reference`.
pub fn validate_json(value: &Value, schema: &Value) -> AgentResult<()> {
    validate_message(value, schema).map_err(AgentError::SchemaValidationError)
}

/// A retriever that gets nothing. `jsonschema` asks it for each schema that is
/// not in the document and is not a bundled meta-schema.
///
/// It is set for each validator, so the result does not depend on the Cargo
/// features of `jsonschema` (another crate in the build can turn its HTTP and
/// file resolvers on).
struct RefuseExternal;

/// The text of each refused reference. It does not hold the target.
const EXTERNAL_REF: &str = "external schema reference is not allowed";

impl jsonschema::Retrieve for RefuseExternal {
    fn retrieve(
        &self,
        _uri: &jsonschema::Uri<String>,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        Err(EXTERNAL_REF.into())
    }
}

/// The check of [`validate_json`], with the bare message: `complete_structured`
/// sends it back to the model as it is.
fn validate_message(value: &Value, schema: &Value) -> Result<(), String> {
    let validator = jsonschema::options()
        .with_retriever(RefuseExternal)
        .build(schema)
        .map_err(|e| format!("Invalid schema: {}", e))?;
    validator.validate(value).map_err(|err| err.to_string())
}

/// Inject response_schema into a CompletionRequest based on provider type.
/// Returns the modified request and whether tool extraction is needed.
pub fn inject_schema_for_provider(
    mut request: CompletionRequest,
    schema: &Value,
    provider_name: &str,
) -> (CompletionRequest, bool) {
    match provider_name {
        "openai" => {
            // OpenAI: the provider builds response_format from response_schema.
            // It makes the schema strict, or sends strict: false when it cannot.
            request.response_schema = Some(schema.clone());
            (request, false)
        }
        "anthropic" => {
            // Claude: inject schema as a single tool definition
            let tool = ToolDefinition {
                name: "__structured_output".to_string(),
                description: "Extract structured data matching the required schema. \
                    You MUST call this tool with the extracted data."
                    .to_string(),
                parameters: schema.clone(),
            };
            let mut tools = request.tools.unwrap_or_default();
            tools.push(tool);
            request.tools = Some(tools);
            (request, true) // need to extract from tool_use
        }
        "google" => {
            // Gemini: set response_mime_type + response_schema in generationConfig
            request.extras.insert(
                "response_mime_type".to_string(),
                serde_json::json!("application/json"),
            );
            request
                .extras
                .insert("response_schema".to_string(), schema.clone());
            (request, false)
        }
        _ => (request, false),
    }
}

/// Extract structured output from a response (handles Claude tool-use pattern)
pub fn extract_structured_content(
    response: &CompletionResponse,
    use_tool_extraction: bool,
) -> AgentResult<Value> {
    extract_message(response, use_tool_extraction).map_err(AgentError::SchemaValidationError)
}

/// The extraction of [`extract_structured_content`], with the bare message.
fn extract_message(
    response: &CompletionResponse,
    use_tool_extraction: bool,
) -> Result<Value, String> {
    if use_tool_extraction {
        // Claude: extract from tool_use block
        if let Some(tool_calls) = &response.tool_calls {
            for call in tool_calls {
                if call.name == "__structured_output" {
                    return Ok(call.arguments.clone());
                }
            }
        }
        // Fallback: try parsing content as JSON
        serde_json::from_str(&response.content)
            .map_err(|e| format!("No structured output found: {}", e))
    } else {
        // OpenAI/Gemini: parse content directly
        serde_json::from_str(&response.content)
            .map_err(|e| format!("Invalid JSON in response: {}", e))
    }
}

/// The error text for structured output that the token limit cut.
pub(crate) const CUT_REPLY: &str = "the token limit cut the structured reply";

/// True when `value` can be a part of the answer that looks whole. The limit
/// cuts the input of the schema tool of Claude, or the digits of a bare number.
/// A cut JSON object, array or string does not parse.
pub(crate) fn is_cut(value: &Value, finish_reason: &str, from_tool: bool) -> bool {
    finish_reason == "length" && (from_tool || value.is_number())
}

/// Complete with structured output, with auto-retry on validation failure
///
/// A reply that the token limit cut gives
/// [`AgentError::MalformedLLMResponse`], with no retry, when its value comes
/// from the schema tool of Claude or is a bare number.
pub async fn complete_structured(
    provider: &dyn LLMProvider,
    request: CompletionRequest,
    schema: &Value,
    max_retries: u32,
) -> AgentResult<(CompletionResponse, Value)> {
    let (injected_request, use_tool_extraction) =
        inject_schema_for_provider(request.clone(), schema, provider.provider_name());

    let mut current_request = injected_request;
    let mut last_error = String::new();

    for attempt in 0..=max_retries {
        let response = provider.complete(current_request.clone()).await?;
        // Extract, then validate against the schema; either failure is sent back.
        let extracted = extract_message(&response, use_tool_extraction);
        let mut calls = response.tool_calls.iter().flatten();
        let from_tool = use_tool_extraction && calls.any(|call| call.name == "__structured_output");
        if matches!(&extracted, Ok(value) if is_cut(value, &response.finish_reason, from_tool)) {
            return Err(AgentError::MalformedLLMResponse(CUT_REPLY.into()));
        }
        let checked = extracted.and_then(|value| validate_message(&value, schema).map(|()| value));

        match checked {
            Ok(value) => {
                let mut final_response = response;
                final_response.content = serde_json::to_string(&value).unwrap_or_default();
                return Ok((final_response, value));
            }
            Err(msg) => last_error = msg,
        }

        if attempt < max_retries {
            // Append error feedback for retry
            current_request.messages.push(Message::user(format!(
                "Your previous response had a validation error: {}. \
                 Please fix and try again. The output must conform to the JSON schema.",
                last_error
            )));
        }
    }

    Err(AgentError::SchemaValidationError(format!(
        "Failed after {} retries. Last error: {}",
        max_retries, last_error
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inject_schema_for_unknown_provider_keeps_request() {
        let request = CompletionRequest::new(vec![], "m");
        let schema = serde_json::json!({"type": "object"});
        let (out, extract) = inject_schema_for_provider(request, &schema, "other");
        assert!(!extract);
        assert!(out.extras.is_empty(), "{:?}", out.extras);
        assert!(out.tools.is_none(), "{:?}", out.tools);
    }

    #[test]
    fn test_validate_json_pass() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" }
            },
            "required": ["name"]
        });
        let value = serde_json::json!({"name": "John"});
        assert!(validate_json(&value, &schema).is_ok());
    }

    #[test]
    fn test_validate_json_fail() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" }
            },
            "required": ["name"]
        });
        let value = serde_json::json!({"age": 30});
        assert!(validate_json(&value, &schema).is_err());
    }

    #[test]
    fn test_inject_schema_openai() {
        let request = CompletionRequest::new(vec![], "gpt-4o");
        let schema = serde_json::json!({"type": "object"});
        let (req, extract) = inject_schema_for_provider(request, &schema, "openai");
        assert!(!extract);
        assert_eq!(req.response_schema, Some(schema));
        assert!(!req.extras.contains_key("response_format"));
    }

    #[test]
    fn test_inject_schema_claude() {
        let request = CompletionRequest::new(vec![], "claude-sonnet-4-20250514");
        let schema = serde_json::json!({"type": "object"});
        let (req, extract) = inject_schema_for_provider(request, &schema, "anthropic");
        assert!(extract);
        assert!(req.tools.is_some());
        let tools = req.tools.unwrap();
        assert!(tools.iter().any(|t| t.name == "__structured_output"));
    }

    #[test]
    fn test_inject_schema_gemini() {
        let request = CompletionRequest::new(vec![], "gemini-2.0-flash");
        let schema = serde_json::json!({"type": "object"});
        let (req, extract) = inject_schema_for_provider(request, &schema, "google");
        assert!(!extract);
        assert!(req.extras.contains_key("response_mime_type"));
        assert!(req.extras.contains_key("response_schema"));
    }

    #[test]
    fn test_extract_from_tool_call() {
        let response = CompletionResponse {
            content: String::new(),
            tool_calls: Some(vec![crate::types::ToolCall {
                id: "1".to_string(),
                name: "__structured_output".to_string(),
                arguments: serde_json::json!({"name": "John"}),
                thought_signature: None,
            }]),
            finish_reason: "tool_calls".to_string(),
            usage: crate::types::TokenUsage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            },
            model: "test".to_string(),
            metadata: Default::default(),
        };
        let result = extract_structured_content(&response, true).unwrap();
        assert_eq!(result["name"], "John");
    }
}
