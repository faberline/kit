//! Parser for the Gemini SSE stream.

use super::claude::redact_stream_errors;
use super::gemini::{finish_error, GeminiPart, GeminiResponse};
use super::provider::StreamChunk;
use super::sse::{parse_sse_stream, EventParser, SseFramer, MAX_SSE_EVENT_BYTES};
use crate::error::{AgentError, AgentResult};
use crate::types::ToolCall;

pub(super) fn parse_gemini_sse_stream(
    byte_stream: std::pin::Pin<
        Box<dyn futures::Stream<Item = Result<bytes::Bytes, kit_http::client::HttpError>> + Send>,
    >,
    api_key: String,
    idle: std::time::Duration,
) -> impl futures::Stream<Item = AgentResult<StreamChunk>> + Send {
    let chunks = parse_sse_stream(byte_stream, GeminiSseParser::new(), idle, |e| {
        AgentError::StreamingError(e.to_string())
    });
    redact_stream_errors(chunks, api_key)
}

/// Stateful parser for the Gemini SSE stream.
///
/// Network chunks can split an event, or a UTF-8 character, at any byte.
/// The parser keeps the raw bytes until an event separator arrives.
struct GeminiSseParser {
    /// Splits the bytes into events, up to the size limit.
    sse: SseFramer,
    /// Number of function calls so far, for unique ids over the whole stream.
    call_count: usize,
    /// Function calls that wait for the finish reason, which can block the reply.
    calls: Vec<ToolCall>,
    /// Set after the final chunk, an error event or a blocked candidate.
    finished: bool,
}

impl GeminiSseParser {
    fn new() -> Self {
        Self {
            sse: SseFramer::new(MAX_SSE_EVENT_BYTES),
            call_count: 0,
            calls: Vec::new(),
            finished: false,
        }
    }

    fn on_event(&mut self, event: &str) -> Vec<AgentResult<StreamChunk>> {
        if self.finished {
            return Vec::new();
        }

        // A Gemini event has only `data:` lines. Join them into one payload.
        let mut payload: Option<String> = None;
        for line in event.lines() {
            if let Some(value) = line.strip_prefix("data:") {
                let value = value
                    .strip_prefix(' ')
                    .unwrap_or(value)
                    .trim_end_matches('\r');
                match payload.as_mut() {
                    Some(text) => {
                        text.push('\n');
                        text.push_str(value);
                    }
                    None => payload = Some(value.to_string()),
                }
            }
        }

        let Some(payload) = payload.filter(|text| !text.trim().is_empty()) else {
            return Vec::new();
        };

        let response: GeminiResponse = match serde_json::from_str(&payload) {
            Ok(response) => response,
            Err(e) => {
                return vec![Err(AgentError::StreamingError(format!(
                    "invalid Gemini stream event: {e}"
                )))]
            }
        };

        // The status of the response is 200, so an error can only come as an event.
        if let Some(error) = response.error {
            self.finished = true;
            let text = error["message"].as_str().map(str::to_string);
            let text = text.unwrap_or_else(|| error.to_string());
            return vec![Err(AgentError::StreamingError(format!(
                "Gemini stream error: {text}"
            )))];
        }

        let Some(candidate) = response.candidates.into_iter().next() else {
            return match response.prompt_feedback.and_then(|f| f.block_reason) {
                Some(reason) => {
                    self.finished = true;
                    vec![Err(AgentError::ApiError(format!(
                        "Gemini blocked the prompt: blockReason={reason}"
                    )))]
                }
                None => Vec::new(),
            };
        };

        if let Some(reason) = candidate.finish_reason.as_deref() {
            if let Some(error) = finish_error(reason) {
                self.finished = true;
                return vec![Err(error)];
            }
        }

        let mut out = Vec::new();
        let parts = candidate
            .content
            .map(|content| content.parts)
            .unwrap_or_default();

        for part in parts {
            match part {
                GeminiPart::Text { text } => {
                    if !text.is_empty() {
                        out.push(Ok(StreamChunk {
                            content: text,
                            tool_calls: None,
                            finish_reason: None,
                            is_final: false,
                        }));
                    }
                }
                GeminiPart::FunctionCall {
                    function_call,
                    thought_signature,
                } => {
                    // Gemini sends a whole function call in one part.
                    let id = format!("call_{}", self.call_count);
                    self.call_count += 1;
                    self.calls.push(ToolCall {
                        id,
                        name: function_call.name,
                        arguments: function_call.args,
                        thought_signature,
                    });
                }
                _ => {}
            }
        }

        if let Some(reason) = candidate.finish_reason.as_deref() {
            let mapped = match reason {
                "STOP" => "stop",
                "MAX_TOKENS" => "length",
                _ => "unknown",
            };
            out.extend(self.calls.drain(..).map(|call| {
                Ok(StreamChunk {
                    content: String::new(),
                    tool_calls: Some(vec![call]),
                    finish_reason: None,
                    is_final: false,
                })
            }));
            out.push(Ok(StreamChunk {
                content: String::new(),
                tool_calls: None,
                finish_reason: Some(mapped.to_string()),
                is_final: true,
            }));
            self.finished = true;
        }

        out
    }
}

impl EventParser for GeminiSseParser {
    fn framer(&mut self) -> &mut SseFramer {
        &mut self.sse
    }

    fn handle_event(&mut self, event: &str) -> Vec<AgentResult<StreamChunk>> {
        self.on_event(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    const IDLE: std::time::Duration = std::time::Duration::from_secs(5);

    fn sse(json: &str) -> String {
        format!("data: {json}\r\n\r\n")
    }

    #[test]
    fn gemini_sse_text_chunks_then_final() {
        let mut parser = GeminiSseParser::new();
        let mut out = parser.push(
            sse(r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}]}"#)
                .as_bytes(),
        );
        out.extend(parser.push(
            sse(r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"lo"}]},"finishReason":"STOP"}]}"#)
                .as_bytes(),
        ));
        let chunks: Vec<StreamChunk> = out.into_iter().map(|c| c.unwrap()).collect();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].content, "Hel");
        assert!(!chunks[0].is_final);
        assert_eq!(chunks[1].content, "lo");
        assert!(!chunks[1].is_final);
        assert_eq!(chunks[2].content, "");
        assert!(chunks[2].is_final);
        assert_eq!(chunks[2].finish_reason.as_deref(), Some("stop"));
    }

    /// An error event gives its message, without the key (#1688).
    #[tokio::test]
    async fn gemini_sse_error_event_is_an_error() {
        let event = sse(r#"{"error":{"code":503,"message":"overloaded, key test-key"}}"#);
        let bytes = futures::stream::iter([Ok(bytes::Bytes::from(event))]);
        let stream = parse_gemini_sse_stream(Box::pin(bytes), "test-key".into(), IDLE);
        let out: Vec<_> = stream.collect().await;
        assert_eq!(out.len(), 1, "{out:?}");
        let error = out[0].as_ref().unwrap_err().to_string();
        assert!(error.contains("overloaded, key [redacted]"), "{error}");
    }

    /// An error without a message is still an error, and no final chunk comes after it.
    #[tokio::test]
    async fn gemini_sse_error_event_ends_the_reply() {
        let last = r#"{"candidates":[{"content":{"parts":[{"text":"x"}]},"finishReason":"STOP"}]}"#;
        for (event, text) in [
            (r#"{"error":{"code":500}}"#, r#"{"code":500}"#),
            (r#"{"error":"broken"}"#, r#""broken""#),
            (
                r#"{"candidates":[{"finishReason":"STOP"}],"error":{"message":"m"}}"#,
                "error: m",
            ),
        ] {
            let events = [event, last].map(|json| Ok(bytes::Bytes::from(sse(json))));
            let bytes = Box::pin(futures::stream::iter(events));
            let out: Vec<_> = parse_gemini_sse_stream(bytes, "test-key".into(), IDLE)
                .collect()
                .await;
            assert_eq!(out.len(), 1, "{out:?}");
            let error = out[0].as_ref().unwrap_err().to_string();
            assert!(error.ends_with(text), "{error}");
        }
    }

    #[test]
    fn gemini_sse_function_call_is_one_chunk() {
        let mut parser = GeminiSseParser::new();
        let out = parser.push(
            sse(r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"get_weather","args":{"city":"Paris"}}}]},"finishReason":"STOP"}]}"#)
                .as_bytes(),
        );
        let chunks: Vec<StreamChunk> = out.into_iter().map(|c| c.unwrap()).collect();
        assert_eq!(chunks.len(), 2);
        let calls = chunks[0].tool_calls.as_ref().expect("a tool call chunk");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, serde_json::json!({"city": "Paris"}));
        assert!(chunks[1].is_final);
    }

    /// A function with no parameters comes without `args`. It is still a tool call.
    #[test]
    fn gemini_sse_function_call_without_args_is_one_chunk() {
        let mut parser = GeminiSseParser::new();
        let out = parser.push(
            sse(r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"get_time"}}]},"finishReason":"STOP"}]}"#)
                .as_bytes(),
        );
        let chunks: Vec<StreamChunk> = out.into_iter().map(|c| c.unwrap()).collect();
        let calls = chunks[0].tool_calls.as_ref().expect("a tool call chunk");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments, serde_json::json!({}));
    }

    #[test]
    fn gemini_sse_function_call_keeps_its_thought_signature() {
        let mut parser = GeminiSseParser::new();
        // The call waits for the finish reason (#1710).
        let out = parser.push(
            sse(r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"a","args":{}},"thoughtSignature":"sig"}]},"finishReason":"STOP"}]}"#)
                .as_bytes(),
        );
        let chunks: Vec<StreamChunk> = out.into_iter().map(|c| c.unwrap()).collect();
        let calls = chunks[0].tool_calls.as_ref().expect("a tool call chunk");
        assert_eq!(calls[0].thought_signature.as_deref(), Some("sig"));
    }

    #[test]
    fn gemini_sse_utf8_split_across_pushes() {
        let mut parser = GeminiSseParser::new();
        let event = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"é\"}]}}]}\n\n";
        let bytes = event.as_bytes();
        let split = bytes.iter().position(|b| *b == 0xC3).unwrap() + 1;
        assert!(parser.push(&bytes[..split]).is_empty());
        let out = parser.push(&bytes[split..]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].as_ref().unwrap().content, "é");
    }

    #[test]
    fn gemini_sse_crlf_and_lf_separators() {
        let mut parser = GeminiSseParser::new();
        let input = concat!(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}]}\r\n\r\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"b\"}]}}]}\n\n",
        );
        let out = parser.push(input.as_bytes());
        let texts: Vec<String> = out.into_iter().map(|c| c.unwrap().content).collect();
        assert_eq!(texts, vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn gemini_sse_blocked_candidate_is_err() {
        let mut parser = GeminiSseParser::new();
        let out = parser.push(sse(r#"{"candidates":[{"finishReason":"SAFETY"}]}"#).as_bytes());
        assert_eq!(out.len(), 1);
        let item = &out[0];
        assert!(
            matches!(item, Err(AgentError::ApiError(m)) if m.contains("finishReason=SAFETY")),
            "expected ApiError, got {item:?}"
        );
    }

    #[test]
    fn gemini_sse_blocked_prompt_is_err() {
        let mut parser = GeminiSseParser::new();
        let out = parser
            .push(sse(r#"{"candidates":[],"promptFeedback":{"blockReason":"OTHER"}}"#).as_bytes());
        assert_eq!(out.len(), 1);
        let item = &out[0];
        assert!(
            matches!(item, Err(AgentError::ApiError(m)) if m.contains("blockReason=OTHER")),
            "expected ApiError, got {item:?}"
        );
    }

    #[test]
    fn gemini_sse_usage_only_event_gives_nothing() {
        let mut parser = GeminiSseParser::new();
        let out = parser
            .push(sse(r#"{"candidates":[],"usageMetadata":{"promptTokenCount":1}}"#).as_bytes());
        assert!(out.is_empty());
    }

    #[test]
    fn gemini_sse_invalid_json_is_streaming_error() {
        let mut parser = GeminiSseParser::new();
        let out = parser.push(b"data: {not json\n\n");
        assert_eq!(out.len(), 1);
        assert!(matches!(out[0], Err(AgentError::StreamingError(_))));
    }

    fn text_json(t: &str) -> String {
        serde_json::json!({"candidates":[{"content":{"parts":[{"text":t}]}}]}).to_string()
    }

    #[tokio::test]
    async fn gemini_stream_transport_error_redacts_key() {
        let items: Vec<Result<bytes::Bytes, kit_http::client::HttpError>> = vec![
            Ok(bytes::Bytes::from(sse(&text_json("a")))),
            Err(kit_http::client::HttpError::Connection(
                "fail key123".to_string(),
            )),
        ];
        let out: Vec<AgentResult<StreamChunk>> = parse_gemini_sse_stream(
            Box::pin(futures::stream::iter(items)),
            "key123".to_string(),
            IDLE,
        )
        .collect()
        .await;
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].as_ref().expect("chunk is Ok").content, "a");
        let item = &out[1];
        assert!(
            matches!(item, Err(AgentError::StreamingError(m))
                if m == "Connection error: fail [redacted]"),
            "expected a StreamingError, got {item:?}"
        );

        let items: Vec<Result<bytes::Bytes, kit_http::client::HttpError>> = vec![Err(
            kit_http::client::HttpError::Connection("fail key123".to_string()),
        )];
        let out: Vec<AgentResult<StreamChunk>> =
            parse_gemini_sse_stream(Box::pin(futures::stream::iter(items)), String::new(), IDLE)
                .collect()
                .await;
        assert_eq!(out.len(), 1);
        let item = &out[0];
        assert!(
            matches!(item, Err(AgentError::StreamingError(m))
                if m == "Connection error: fail key123"),
            "expected a StreamingError, got {item:?}"
        );
    }

    #[test]
    fn gemini_stream_invalid_utf8_is_err() {
        let mut parser = GeminiSseParser::new();
        let out = parser.push(b"data: \xff\n\n");
        assert_eq!(out.len(), 1);
        let item = &out[0];
        assert!(
            matches!(item, Err(AgentError::StreamingError(m)) if m == "invalid UTF-8 in stream"),
            "expected a StreamingError, got {item:?}"
        );
    }

    #[test]
    fn gemini_stream_multiple_data_lines_are_joined() {
        let mut parser = GeminiSseParser::new();
        let input =
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\ndata: \"x\"}]}}]}\n\n";
        let out = parser.push(input.as_bytes());
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].as_ref().expect("chunk is Ok").content, "x");
    }

    #[test]
    fn gemini_stream_blank_or_comment_events_ignored() {
        let mut parser = GeminiSseParser::new();
        assert!(parser.push(b": ping\n\n").is_empty());
        assert!(parser.push(b"data:   \n\n").is_empty());
        assert!(parser.push(b"data:\n\n").is_empty());
    }

    #[test]
    fn gemini_stream_candidate_without_content_gives_nothing() {
        let mut parser = GeminiSseParser::new();
        assert!(parser
            .push(sse(r#"{"candidates":[{}]}"#).as_bytes())
            .is_empty());
    }

    #[test]
    fn gemini_stream_other_part_and_empty_text_skipped() {
        let mut parser = GeminiSseParser::new();
        let json = r#"{"candidates":[{"content":{"parts":[{"text":""},{"inlineData":{"mimeType":"a","data":"b"}}]}}]}"#;
        assert!(parser.push(sse(json).as_bytes()).is_empty());
    }

    #[test]
    fn gemini_stream_no_candidates_and_empty_feedback() {
        let mut parser = GeminiSseParser::new();
        let out = parser.push(sse(r#"{"candidates":[],"promptFeedback":{}}"#).as_bytes());
        assert!(out.is_empty());
        let out = parser.push(sse(&text_json("z")).as_bytes());
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].as_ref().expect("chunk is Ok").content, "z");
    }

    #[test]
    fn gemini_stream_finish_reason_mapping() {
        for (reason, expected) in [
            ("MAX_TOKENS", "length"),
            ("OTHER", "unknown"),
            ("STOP", "stop"),
        ] {
            let mut parser = GeminiSseParser::new();
            let event = sse(&format!(
                r#"{{"candidates":[{{"finishReason":"{reason}"}}]}}"#
            ));
            let out = parser.push(event.as_bytes());
            assert_eq!(out.len(), 1);
            let chunk = out[0].as_ref().expect("chunk is Ok");
            assert_eq!(chunk.content, "");
            assert!(chunk.is_final);
            assert_eq!(chunk.finish_reason.as_deref(), Some(expected));
        }
    }

    #[test]
    fn gemini_stream_failed_candidate_is_an_error() {
        let mut parser = GeminiSseParser::new();
        let event = sse(r#"{"candidates":[{"finishReason":"MALFORMED_FUNCTION_CALL"}]}"#);
        let out = parser.push(event.as_bytes());
        assert_eq!(out.len(), 1);
        let text = out[0].as_ref().unwrap_err().to_string();
        assert!(
            text.contains("finishReason=MALFORMED_FUNCTION_CALL"),
            "{text}"
        );
    }

    #[test]
    fn gemini_stream_events_after_finish_are_ignored() {
        let mut parser = GeminiSseParser::new();
        let first = parser.push(sse(r#"{"candidates":[{"finishReason":"STOP"}]}"#).as_bytes());
        assert_eq!(first.len(), 1);
        assert!(first[0].as_ref().expect("chunk is Ok").is_final);
        assert!(parser.push(sse(&text_json("late")).as_bytes()).is_empty());
    }

    #[test]
    fn gemini_stream_function_call_ids_are_unique() {
        let mut parser = GeminiSseParser::new();
        let call =
            r#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","args":{}}}]}}]}"#;
        let first = parser.push(sse(call).as_bytes());
        let second = parser.push(sse(call).as_bytes());
        // The calls wait for the finish reason (#1710).
        let last = parser.push(sse(r#"{"candidates":[{"finishReason":"STOP"}]}"#).as_bytes());
        let ids: Vec<String> = first
            .iter()
            .chain(second.iter())
            .chain(last.iter())
            .filter_map(|c| c.as_ref().expect("chunk is Ok").tool_calls.as_ref())
            .map(|calls| calls[0].id.clone())
            .collect();
        assert_eq!(ids, vec!["call_0".to_string(), "call_1".to_string()]);
    }
}
