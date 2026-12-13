//! Parser for the OpenAI chat completion SSE stream.

use super::provider::StreamChunk;
use super::sse::{parse_sse_stream, EventParser, SseFramer, MAX_SSE_EVENT_BYTES};
use crate::error::{AgentError, AgentResult};
use crate::types::ToolCall;
use futures::Stream;
use std::collections::BTreeMap;
use std::pin::Pin;

/// Turn the byte stream of an OpenAI streaming response into chunks.
pub(super) fn parse_openai_sse_stream(
    byte_stream: Pin<
        Box<dyn Stream<Item = Result<bytes::Bytes, kit_http::client::HttpError>> + Send>,
    >,
    idle: std::time::Duration,
) -> impl Stream<Item = AgentResult<StreamChunk>> + Send {
    parse_sse_stream(byte_stream, OpenAiSseParser::new(), idle, |e| {
        AgentError::StreamingError(e.to_string())
    })
}

/// Stateful parser for the OpenAI SSE stream.
///
/// Network chunks can split an event, or a UTF-8 character, at any byte.
/// The parser keeps the raw bytes until an event separator arrives.
struct OpenAiSseParser {
    /// Splits the bytes into events, up to the size limit.
    sse: SseFramer,
    /// Streamed tool calls by index: (id, name, partial JSON arguments).
    tools: BTreeMap<usize, (String, String, String)>,
    /// The first finish reason; it arrives before `[DONE]`.
    finish_reason: Option<String>,
    /// The text of a refusal, which the model sends in place of content.
    refusal: String,
    /// Set after `[DONE]` or an error event: later events are ignored.
    done: bool,
}

impl OpenAiSseParser {
    fn new() -> Self {
        Self {
            sse: SseFramer::new(MAX_SSE_EVENT_BYTES),
            tools: BTreeMap::new(),
            finish_reason: None,
            refusal: String::new(),
            done: false,
        }
    }

    fn on_event(&mut self, event: &str) -> Vec<AgentResult<StreamChunk>> {
        if self.done {
            return Vec::new();
        }

        // OpenAI sends no `event:` line; comments start with `:`.
        let data: Vec<&str> = event
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim)
            .collect();
        if data.is_empty() {
            return Vec::new();
        }
        let data = data.join("\n");

        if data == "[DONE]" {
            return self.finish();
        }

        // Text that is not JSON is ignored, as the Claude parser does.
        let Ok(json) = serde_json::from_str::<serde_json::Value>(&data) else {
            return Vec::new();
        };

        // Some compatible servers send `"error": null` in each event.
        if json.get("error").is_some_and(|e| !e.is_null()) {
            self.done = true;
            let message = json["error"]["message"].as_str().unwrap_or("unknown error");
            return vec![Err(AgentError::StreamingError(format!(
                "OpenAI stream error: {message}"
            )))];
        }

        let mut out = Vec::new();
        let choice = &json["choices"][0];

        if let Some(text) = choice["delta"]["content"].as_str() {
            if !text.is_empty() {
                out.push(Ok(StreamChunk {
                    content: text.to_string(),
                    tool_calls: None,
                    finish_reason: None,
                    is_final: false,
                }));
            }
        }

        if let Some(text) = choice["delta"]["refusal"].as_str() {
            self.refusal.push_str(text);
        }

        if let Some(items) = choice["delta"]["tool_calls"].as_array() {
            for item in items {
                let index = match item["index"].as_u64() {
                    Some(index) => index as usize,
                    None => self.slot_of(item["id"].as_str().unwrap_or_default()),
                };
                let entry = self.tools.entry(index).or_default();
                // Some compatible servers repeat the id and the name as empty text.
                if let Some(id) = item["id"].as_str().filter(|s| !s.is_empty()) {
                    entry.0 = id.to_string();
                }
                let name = item["function"]["name"].as_str();
                if let Some(name) = name.filter(|s| !s.is_empty()) {
                    entry.1 = name.to_string();
                }
                if let Some(fragment) = item["function"]["arguments"].as_str() {
                    entry.2.push_str(fragment);
                }
            }
        }

        if let Some(reason) = choice["finish_reason"].as_str() {
            if self.finish_reason.is_none() {
                self.finish_reason = Some(reason.to_string());
            }
            out.extend(self.emit_tool_calls());
        }

        out
    }

    /// The slot of a delta without an `index`. It is the slot with the same id, or a new
    /// slot for a new id, or else the last slot.
    fn slot_of(&self, id: &str) -> usize {
        let Some((&last, (last_id, ..))) = self.tools.last_key_value() else {
            return 0;
        };
        if id.is_empty() || last_id.is_empty() {
            return last;
        }
        let same = self.tools.iter().find(|(_, tool)| tool.0 == id);
        same.map_or(last + 1, |(&index, _)| index)
    }

    /// `[DONE]`: flush any tool call still open, then send the final chunk once.
    fn finish(&mut self) -> Vec<AgentResult<StreamChunk>> {
        self.done = true;
        if !self.refusal.is_empty() {
            return vec![Err(super::openai::refusal_error(&self.refusal))];
        }
        if self.finish_reason.as_deref() == Some(super::openai::CONTENT_FILTER) {
            return vec![Err(super::openai::content_filter_error())];
        }
        let mut out = self.emit_tool_calls();
        out.push(Ok(StreamChunk {
            content: String::new(),
            tool_calls: None,
            finish_reason: Some(
                self.finish_reason
                    .clone()
                    .unwrap_or_else(|| "unknown".to_string()),
            ),
            is_final: true,
        }));
        out
    }

    /// Emit every assembled tool call in index order, and clear the buffer. A reply that
    /// ends in a refusal or `content_filter` gives no call.
    fn emit_tool_calls(&mut self) -> Vec<AgentResult<StreamChunk>> {
        let filtered = self.finish_reason.as_deref() == Some(super::openai::CONTENT_FILTER);
        if filtered || !self.refusal.is_empty() {
            self.tools.clear();
        }
        std::mem::take(&mut self.tools)
            .into_values()
            .map(|(id, name, partial)| {
                let parsed = if partial.is_empty() {
                    Ok(serde_json::json!({}))
                } else {
                    serde_json::from_str::<serde_json::Value>(&partial)
                };
                match parsed {
                    Ok(arguments) => Ok(StreamChunk {
                        content: String::new(),
                        tool_calls: Some(vec![ToolCall {
                            id,
                            name,
                            arguments,
                            thought_signature: None,
                        }]),
                        finish_reason: None,
                        is_final: false,
                    }),
                    Err(e) => Err(AgentError::StreamingError(format!(
                        "invalid tool call arguments: {e}"
                    ))),
                }
            })
            .collect()
    }
}

impl EventParser for OpenAiSseParser {
    fn framer(&mut self) -> &mut SseFramer {
        &mut self.sse
    }

    fn handle_event(&mut self, event: &str) -> Vec<AgentResult<StreamChunk>> {
        self.on_event(event)
    }

    /// Some compatible servers send a finish reason and no `[DONE]`.
    fn at_end(&mut self) -> Vec<AgentResult<StreamChunk>> {
        if self.done || self.finish_reason.is_none() {
            return Vec::new();
        }
        self.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    fn ev(data: &str) -> Vec<u8> {
        format!("data: {data}\n\n").into_bytes()
    }

    fn text_event(text: &str) -> String {
        serde_json::json!({"choices": [{"index": 0, "delta": {"content": text}}]}).to_string()
    }

    fn tool_event(index: u64, id: Option<&str>, name: Option<&str>, args: &str) -> String {
        let mut function = serde_json::json!({ "arguments": args });
        if let Some(n) = name {
            function["name"] = serde_json::json!(n);
        }
        let mut call = serde_json::json!({ "index": index, "function": function });
        if let Some(i) = id {
            call["id"] = serde_json::json!(i);
        }
        serde_json::json!({"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}).to_string()
    }

    fn finish_event(reason: &str) -> String {
        serde_json::json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
            .to_string()
    }

    fn feed(parser: &mut OpenAiSseParser, events: &[Vec<u8>]) -> Vec<AgentResult<StreamChunk>> {
        events.iter().flat_map(|e| parser.push(e)).collect()
    }

    fn ok_chunks(items: Vec<AgentResult<StreamChunk>>) -> Vec<StreamChunk> {
        items.into_iter().map(|r| r.expect("chunk is Ok")).collect()
    }

    #[test]
    fn stream_text_deltas() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(&text_event("Hel")),
            ev(&text_event("lo")),
            ev(&text_event(" there")),
        ];
        let chunks = ok_chunks(feed(&mut p, &events));
        let texts: Vec<&str> = chunks.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(texts, vec!["Hel", "lo", " there"]);
        assert!(chunks.iter().all(|c| !c.is_final));
    }

    #[test]
    fn stream_tool_call_assembled() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(&tool_event(0, Some("call_1"), Some("get_weather"), "")),
            ev(&tool_event(0, None, None, "{\"city\":")),
            ev(&tool_event(0, None, None, "\"Paris\"}")),
            ev(&finish_event("tool_calls")),
            ev("[DONE]"),
        ];
        let chunks = ok_chunks(feed(&mut p, &events));

        let calls: Vec<ToolCall> = chunks
            .iter()
            .filter_map(|c| c.tool_calls.clone())
            .flatten()
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, serde_json::json!({"city": "Paris"}));

        let last = chunks.last().unwrap();
        assert!(last.is_final);
        assert_eq!(last.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn stream_two_tool_calls_by_index() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(&tool_event(1, Some("call_b"), Some("second"), "{\"n\":2}")),
            ev(&tool_event(0, Some("call_a"), Some("first"), "{\"n\":")),
            ev(&tool_event(0, None, None, "1}")),
            ev(&finish_event("tool_calls")),
            ev("[DONE]"),
        ];
        let chunks = ok_chunks(feed(&mut p, &events));
        let calls: Vec<ToolCall> = chunks
            .iter()
            .filter_map(|c| c.tool_calls.clone())
            .flatten()
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "first");
        assert_eq!(calls[0].arguments, serde_json::json!({"n": 1}));
        assert_eq!(calls[1].name, "second");
        assert_eq!(calls[1].arguments, serde_json::json!({"n": 2}));
    }

    #[test]
    fn stream_stop_reason_kept() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(&text_event("cut")),
            ev(&finish_event("length")),
            ev("[DONE]"),
        ];
        let chunks = ok_chunks(feed(&mut p, &events));
        let last = chunks.last().unwrap();
        assert!(last.is_final);
        assert_eq!(last.finish_reason.as_deref(), Some("length"));
    }

    #[test]
    fn done_without_finish_reason_is_unknown() {
        let mut p = OpenAiSseParser::new();
        let chunks = ok_chunks(feed(&mut p, &[ev("[DONE]")]));
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].is_final);
        assert_eq!(chunks[0].finish_reason.as_deref(), Some("unknown"));
    }

    #[test]
    fn stream_error_event_is_err() {
        let mut p = OpenAiSseParser::new();
        let items = p.push(b"data: {\"error\":{\"message\":\"overloaded\"}}\n\n");
        assert_eq!(items.len(), 1);
        let item = &items[0];
        assert!(
            matches!(item, Err(AgentError::StreamingError(m)) if m.contains("overloaded")),
            "expected a StreamingError, got {item:?}"
        );
    }

    #[test]
    fn stream_utf8_split_across_chunks() {
        let mut p = OpenAiSseParser::new();
        let event = ev(&text_event("café"));
        // Split inside the two-byte "é" (the last two bytes before the separator).
        let split = event.len() - 5;
        let mut items = p.push(&event[..split]);
        items.extend(p.push(&event[split..]));
        let chunks = ok_chunks(items);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content, "café");
    }

    #[test]
    fn stream_crlf_separator() {
        let mut p = OpenAiSseParser::new();
        let raw = format!(
            "data: {}\r\n\r\ndata: {}\r\n\r\n",
            text_event("a"),
            text_event("b")
        );
        let chunks = ok_chunks(p.push(raw.as_bytes()));
        let texts: Vec<&str> = chunks.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(texts, vec!["a", "b"]);
    }

    #[test]
    fn stream_empty_choices_ignored() {
        let mut p = OpenAiSseParser::new();
        let items = p.push(b"data: {\"choices\":[]}\n\n");
        assert!(items.is_empty());
    }

    #[test]
    fn stream_invalid_tool_arguments_is_err() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(&tool_event(0, Some("call_1"), Some("broken"), "{bad")),
            ev(&finish_event("tool_calls")),
        ];
        let items = feed(&mut p, &events);
        assert!(items
            .iter()
            .any(|r| matches!(r, Err(AgentError::StreamingError(_)))));
    }

    #[test]
    fn events_after_done_are_ignored() {
        let mut p = OpenAiSseParser::new();
        let events = vec![ev("[DONE]"), ev(&text_event("late"))];
        let chunks = ok_chunks(feed(&mut p, &events));
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].is_final);
    }

    #[tokio::test]
    async fn openai_stream_transport_error_and_data() {
        let items: Vec<Result<bytes::Bytes, kit_http::client::HttpError>> = vec![
            Ok(bytes::Bytes::from(ev(&text_event("a")))),
            Err(kit_http::client::HttpError::Connection("boom".to_string())),
        ];
        let out: Vec<AgentResult<StreamChunk>> = parse_openai_sse_stream(
            Box::pin(futures::stream::iter(items)),
            std::time::Duration::from_secs(5),
        )
        .collect()
        .await;
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].as_ref().expect("chunk is Ok").content, "a");
        let item = &out[1];
        assert!(
            matches!(item, Err(AgentError::StreamingError(m)) if m == "Connection error: boom"),
            "expected a StreamingError, got {item:?}"
        );
    }

    /// The finish reason ends the reply, also when the server sends no `[DONE]` or no
    /// blank line after it. A stream without both is cut (#1655).
    #[tokio::test]
    async fn the_end_of_a_stream_without_done() {
        let finish = finish_event("stop");
        let done = format!("data: {finish}\n\ndata: [DONE]");
        let no_done = format!("data: {finish}\n\n");
        let no_blank_line = format!("data: {finish}");
        for (end, complete) in [(done, true), (no_done, true), (no_blank_line, true)]
            .into_iter()
            .chain([(String::new(), false)])
        {
            let mut bytes = ev(&text_event("a"));
            bytes.extend(end.as_bytes());
            let items = futures::stream::iter(vec![Ok(bytes.into())]);
            let idle = std::time::Duration::from_secs(5);
            let out: Vec<_> = parse_openai_sse_stream(Box::pin(items), idle)
                .collect()
                .await;
            assert_eq!(out.len(), 2, "{end:?}");
            assert_eq!(out[0].as_ref().unwrap().content, "a");
            match &out[1] {
                Ok(chunk) => {
                    assert!(complete && chunk.is_final, "{end:?}");
                    assert_eq!(chunk.finish_reason.as_deref(), Some("stop"));
                }
                Err(e) => assert!(!complete, "{end:?}: {e}"),
            }
        }
    }

    #[test]
    fn openai_stream_invalid_utf8_is_err_then_recovers() {
        let mut p = OpenAiSseParser::new();
        let items = p.push(b"data: \xff\xfe\n\n");
        assert_eq!(items.len(), 1);
        let item = &items[0];
        assert!(
            matches!(item, Err(AgentError::StreamingError(m)) if m == "invalid UTF-8 in stream"),
            "expected a StreamingError, got {item:?}"
        );
        let chunks = ok_chunks(p.push(&ev(&text_event("ok"))));
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content, "ok");
    }

    #[test]
    fn openai_stream_comment_and_non_data_lines_ignored() {
        let mut p = OpenAiSseParser::new();
        assert!(p.push(b": keep-alive\n\n").is_empty());
        assert!(p.push(b"event: ping\n\n").is_empty());
    }

    #[test]
    fn openai_stream_non_json_data_ignored() {
        let mut p = OpenAiSseParser::new();
        assert!(p.push(&ev("not json")).is_empty());
    }

    #[test]
    fn openai_stream_error_without_message() {
        let mut p = OpenAiSseParser::new();
        let items = p.push(&ev(r#"{"error":{}}"#));
        assert_eq!(items.len(), 1);
        let item = &items[0];
        assert!(
            matches!(item, Err(AgentError::StreamingError(m))
                if m == "OpenAI stream error: unknown error"),
            "expected a StreamingError, got {item:?}"
        );
    }

    #[test]
    fn openai_stream_empty_text_delta_skipped() {
        let mut p = OpenAiSseParser::new();
        assert!(p.push(&ev(&text_event(""))).is_empty());
    }

    #[test]
    fn openai_stream_tool_call_without_index_id_or_name() {
        let mut p = OpenAiSseParser::new();
        let first =
            ev(r#"{"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{}"}}]}}]}"#);
        let mut items = p.push(&first);
        items.extend(p.push(&ev(&finish_event("tool_calls"))));
        let chunks = ok_chunks(items);
        assert_eq!(chunks.len(), 1);
        let calls = chunks[0].tool_calls.as_ref().expect("a tool call chunk");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "");
        assert_eq!(calls[0].name, "");
        assert_eq!(calls[0].arguments, serde_json::json!({}));
    }

    #[test]
    fn openai_stream_empty_arguments_become_empty_object() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(&tool_event(0, Some("c1"), Some("f"), "")),
            ev(&finish_event("stop")),
        ];
        let chunks = ok_chunks(feed(&mut p, &events));
        assert_eq!(chunks.len(), 1);
        let calls = chunks[0].tool_calls.as_ref().expect("a tool call chunk");
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].name, "f");
        assert_eq!(calls[0].arguments, serde_json::json!({}));
    }

    /// Servers that are compatible with OpenAI send a null error and repeat the
    /// id and the name as empty text (#1636).
    #[test]
    fn openai_stream_reads_the_events_of_compatible_servers() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(r#"{"error":null,"choices":[{"delta":{"content":"a"}}]}"#),
            ev(&tool_event(0, Some("c1"), Some("f"), "{\"x\":")),
            ev(&tool_event(0, Some(""), Some(""), "1}")),
            ev(&finish_event("tool_calls")),
        ];
        let chunks = ok_chunks(feed(&mut p, &events));
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].content, "a");
        let calls = chunks[1].tool_calls.as_ref().expect("a tool call chunk");
        assert_eq!((calls[0].id.as_str(), calls[0].name.as_str()), ("c1", "f"));
        assert_eq!(calls[0].arguments, serde_json::json!({"x": 1}));
    }

    #[test]
    fn openai_stream_refusal_is_an_error() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(r#"{"choices":[{"delta":{"refusal":"I can"}}]}"#),
            ev(r#"{"choices":[{"delta":{"refusal":"not."}}]}"#),
            ev(&finish_event("stop")),
            ev("[DONE]"),
        ];
        let out = feed(&mut p, &events);
        assert_eq!(out.len(), 1);
        assert!(matches!(&out[0], Err(AgentError::ApiError(m))
            if m == "OpenAI refused the request: I cannot."));
    }

    #[test]
    fn openai_stream_first_finish_reason_wins() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(&finish_event("stop")),
            ev(&finish_event("length")),
            ev("[DONE]"),
        ];
        let chunks = ok_chunks(feed(&mut p, &events));
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].is_final);
        assert_eq!(chunks[0].finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn openai_stream_done_flushes_open_tool_call() {
        let mut p = OpenAiSseParser::new();
        let events = vec![
            ev(&tool_event(0, Some("c1"), Some("f"), "{\"a\":1}")),
            ev("[DONE]"),
        ];
        let chunks = ok_chunks(feed(&mut p, &events));
        assert_eq!(chunks.len(), 2);
        let calls = chunks[0].tool_calls.as_ref().expect("a tool call chunk");
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].arguments, serde_json::json!({"a": 1}));
        assert!(chunks[1].is_final);
        assert_eq!(chunks[1].finish_reason.as_deref(), Some("unknown"));
    }

    #[test]
    fn openai_stream_mixed_separators_in_one_push() {
        let mut p = OpenAiSseParser::new();
        let raw = format!(
            "data: {}\n\ndata: {}\r\n\r\n",
            text_event("a"),
            text_event("b")
        );
        let texts: Vec<String> = ok_chunks(p.push(raw.as_bytes()))
            .into_iter()
            .map(|c| c.content)
            .collect();
        assert_eq!(texts, vec!["a".to_string(), "b".to_string()]);

        let mut p = OpenAiSseParser::new();
        let raw = format!(
            "data: {}\r\n\r\ndata: {}\n\n",
            text_event("c"),
            text_event("d")
        );
        let texts: Vec<String> = ok_chunks(p.push(raw.as_bytes()))
            .into_iter()
            .map(|c| c.content)
            .collect();
        assert_eq!(texts, vec!["c".to_string(), "d".to_string()]);
    }

    #[test]
    fn openai_stream_filtered_reply_ends_with_an_error() {
        let mut p = OpenAiSseParser::new();
        let events = [
            ev(&text_event("a")),
            ev(&finish_event("content_filter")),
            ev("[DONE]"),
        ];
        let mut out = feed(&mut p, &events);
        let last = out.pop().unwrap().unwrap_err().to_string();
        assert!(last.contains("content_filter"), "{last}");
        assert_eq!(ok_chunks(out).len(), 1);
    }

    #[test]
    fn openai_stream_keeps_a_partial_event() {
        let mut p = OpenAiSseParser::new();
        assert!(p.push(b"data: x").is_empty());
    }

    #[test]
    fn no_chunk_comes_after_an_error_event() {
        let mut parser = OpenAiSseParser::new();
        let out = parser.push(
            b"data: {\"error\":{\"message\":\"m\"}}\n\ndata: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        );
        assert_eq!(out.len(), 1);
        assert!(out[0].is_err());
        assert!(parser.at_end().is_empty());
    }
}
