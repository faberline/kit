//! Streaming for the Gemini provider: the SSE parser and the idle timeout.

use super::gemini::{redact_key, GeminiPart, GeminiResponse, BLOCKED_FINISH_REASONS};
use super::provider::StreamChunk;
use super::sse::{parse_sse_stream, EventParser, SseFramer, MAX_SSE_EVENT_BYTES};
use crate::error::{AgentError, AgentResult};
use crate::types::ToolCall;
use futures::StreamExt;

/// Wrap a stream so that silence longer than `idle` ends it with one error.
pub(super) fn with_idle_timeout<S>(
    stream: S,
    idle: std::time::Duration,
) -> impl futures::Stream<Item = AgentResult<StreamChunk>> + Send
where
    S: futures::Stream<Item = AgentResult<StreamChunk>> + Send + Unpin + 'static,
{
    futures::stream::unfold((stream, false), move |(mut stream, done)| async move {
        if done {
            return None;
        }
        match tokio::time::timeout(idle, stream.next()).await {
            Ok(Some(item)) => Some((item, (stream, false))),
            Ok(None) => None,
            Err(_) => Some((
                Err(AgentError::StreamingError(format!(
                    "stream idle for {} s",
                    idle.as_secs()
                ))),
                (stream, true),
            )),
        }
    })
}

pub(super) fn parse_gemini_sse_stream(
    byte_stream: std::pin::Pin<
        Box<dyn futures::Stream<Item = Result<bytes::Bytes, kit_http::client::HttpError>> + Send>,
    >,
    api_key: String,
) -> impl futures::Stream<Item = AgentResult<StreamChunk>> + Send {
    parse_sse_stream(byte_stream, GeminiSseParser::new(), move |e| {
        AgentError::StreamingError(redact_key(&e.to_string(), &api_key))
    })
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
    /// Set after the final chunk or a blocked candidate.
    finished: bool,
}

impl GeminiSseParser {
    fn new() -> Self {
        Self {
            sse: SseFramer::new(MAX_SSE_EVENT_BYTES),
            call_count: 0,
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
            if BLOCKED_FINISH_REASONS.contains(&reason) {
                self.finished = true;
                return vec![Err(AgentError::ApiError(format!(
                    "Gemini blocked the candidate: finishReason={reason}"
                )))];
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
                    out.push(Ok(StreamChunk {
                        content: String::new(),
                        tool_calls: Some(vec![ToolCall {
                            id,
                            name: function_call.name,
                            arguments: function_call.args,
                            thought_signature,
                        }]),
                        finish_reason: None,
                        is_final: false,
                    }));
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
        let out = parser.push(
            sse(r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"a","args":{}},"thoughtSignature":"sig"}]}}]}"#)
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

    #[tokio::test(start_paused = true)]
    async fn gemini_idle_timeout_ends_stream_with_error() {
        // The boxed type is the same as in the test below, so one instance
        // of `with_idle_timeout` runs each branch.
        let inner: futures::stream::BoxStream<'static, AgentResult<StreamChunk>> =
            Box::pin(futures::stream::unfold(0u8, |state| async move {
                if state == 0 {
                    Some((
                        Ok(StreamChunk {
                            content: "a".to_string(),
                            tool_calls: None,
                            finish_reason: None,
                            is_final: false,
                        }),
                        1u8,
                    ))
                } else {
                    // The inner stream stays silent for ever.
                    std::future::pending().await
                }
            }));
        let mut stream = Box::pin(with_idle_timeout(inner, std::time::Duration::from_secs(5)));

        assert!(matches!(stream.next().await, Some(Ok(_))));
        let item = stream.next().await;
        assert!(
            matches!(&item, Some(Err(e)) if e.to_string().contains("idle")),
            "expected an idle error, got {item:?}"
        );
        assert!(stream.next().await.is_none());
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
        let out: Vec<AgentResult<StreamChunk>> =
            parse_gemini_sse_stream(Box::pin(futures::stream::iter(items)), "key123".to_string())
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
            parse_gemini_sse_stream(Box::pin(futures::stream::iter(items)), String::new())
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
        let ids: Vec<String> = first
            .iter()
            .chain(second.iter())
            .map(|c| {
                let calls = c
                    .as_ref()
                    .expect("chunk is Ok")
                    .tool_calls
                    .as_ref()
                    .expect("a tool call chunk");
                calls[0].id.clone()
            })
            .collect();
        assert_eq!(ids, vec!["call_0".to_string(), "call_1".to_string()]);
    }

    #[tokio::test]
    async fn gemini_idle_timeout_passes_items_and_ends_with_inner() {
        fn chunk(content: &str) -> AgentResult<StreamChunk> {
            Ok(StreamChunk {
                content: content.to_string(),
                tool_calls: None,
                finish_reason: None,
                is_final: false,
            })
        }
        let inner: futures::stream::BoxStream<'static, AgentResult<StreamChunk>> =
            Box::pin(futures::stream::iter(vec![chunk("a"), chunk("b")]));
        let mut stream = Box::pin(with_idle_timeout(inner, std::time::Duration::from_secs(5)));
        assert_eq!(
            stream
                .next()
                .await
                .expect("item a")
                .expect("chunk is Ok")
                .content,
            "a"
        );
        assert_eq!(
            stream
                .next()
                .await
                .expect("item b")
                .expect("chunk is Ok")
                .content,
            "b"
        );
        assert!(stream.next().await.is_none());
    }
}
