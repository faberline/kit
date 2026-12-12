//! Event framing shared by the SSE stream parsers of the providers.

use super::provider::StreamChunk;
use crate::error::{AgentError, AgentResult};
use futures::{Stream, StreamExt};
use kit_http::client::HttpError;
use std::pin::Pin;
use std::time::Duration;

/// The largest SSE event that a provider stream parser keeps in memory, in
/// bytes. It is the default `HttpClientConfig::max_body_bytes` (16 MiB).
/// An event above it ends the stream with an error (issue #519).
pub(super) const MAX_SSE_EVENT_BYTES: usize = 16 * 1024 * 1024;

/// The byte stream that `HttpClient::execute_stream` returns.
pub(super) type ByteStream = Pin<Box<dyn Stream<Item = Result<bytes::Bytes, HttpError>> + Send>>;

/// Splits a byte stream into SSE events.
///
/// Network chunks can split an event, or a UTF-8 character, at any byte. The
/// framer keeps the raw bytes until an event separator (`\n\n` or
/// `\r\n\r\n`) arrives. It keeps at most `max_event_bytes` of one event.
pub(super) struct SseFramer {
    /// Raw bytes that do not yet form a complete event.
    buf: Vec<u8>,
    /// The length of the start of `buf` that has no separator. The next
    /// search starts near its end, so each byte is scanned about once.
    scanned: usize,
    max_event_bytes: usize,
    overflowed: bool,
}

impl SseFramer {
    pub(super) fn new(max_event_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            scanned: 0,
            max_event_bytes,
            overflowed: false,
        }
    }

    /// True after an event passed the limit. The framer then gives no more events.
    pub(super) fn overflowed(&self) -> bool {
        self.overflowed
    }

    /// Append `bytes` and return each event that is now complete, without its
    /// separator. An event that is not UTF-8 gives an error. An event longer
    /// than `max_event_bytes` gives an error, and the framer stops.
    pub(super) fn push(&mut self, bytes: &[u8]) -> Vec<AgentResult<String>> {
        if self.overflowed {
            return Vec::new();
        }
        self.buf.extend_from_slice(bytes);

        let mut out = Vec::new();
        // `start` is the start of the event in `buf`. The search goes on from
        // the end of the last separator, so each byte is scanned about once.
        let mut start = 0;
        let mut from = self.scanned.saturating_sub(3).min(self.buf.len());
        while let Some((pos, sep_len)) = find_separator(&self.buf, from) {
            if pos - start > self.max_event_bytes {
                return self.overflow(out);
            }
            out.push(
                String::from_utf8(self.buf[start..pos].to_vec())
                    .map_err(|_| AgentError::StreamingError("invalid UTF-8 in stream".to_string())),
            );
            start = pos + sep_len;
            from = start;
        }
        // One move of the tail for all events of this push.
        self.buf.drain(..start);
        self.scanned = self.buf.len();
        // A separator has at most 4 bytes, so the last 3 bytes can be the
        // start of one. The other bytes all belong to the next event.
        if self.buf.len().saturating_sub(3) > self.max_event_bytes {
            return self.overflow(out);
        }
        out
    }

    fn overflow(&mut self, mut out: Vec<AgentResult<String>>) -> Vec<AgentResult<String>> {
        self.overflowed = true;
        self.buf = Vec::new();
        out.push(Err(AgentError::StreamingError(format!(
            "SSE event exceeds limit of {} bytes",
            self.max_event_bytes
        ))));
        out
    }
}

/// A provider parser that turns SSE events into stream chunks.
pub(super) trait EventParser {
    fn framer(&mut self) -> &mut SseFramer;

    fn handle_event(&mut self, event: &str) -> Vec<AgentResult<StreamChunk>>;

    /// The chunks that are still open when the server ends the stream.
    fn at_end(&mut self) -> Vec<AgentResult<StreamChunk>> {
        Vec::new()
    }

    /// Append `bytes` and return every chunk or error from the events that are now complete.
    fn push(&mut self, bytes: &[u8]) -> Vec<AgentResult<StreamChunk>> {
        let mut out = Vec::new();
        for event in self.framer().push(bytes) {
            match event {
                Ok(event) => out.extend(self.handle_event(&event)),
                Err(e) => out.push(Err(e)),
            }
        }
        out
    }
}

/// Turn a byte stream into chunks with `parser`. A byte stream error becomes
/// `map_err(error)`, and the stream goes on. After an event above the limit,
/// the stream ends and reads no more bytes.
///
/// When no byte arrives for `idle`, the stream ends with one error. Each byte
/// counts, also a comment or a `ping` event that gives no chunk: a server sends
/// them while a model thinks.
///
/// When the server ends the stream with no final chunk and no error, the reply
/// is cut, so the stream ends with one error. The last event needs no separator.
pub(super) fn parse_sse_stream<P, F>(
    byte_stream: ByteStream,
    parser: P,
    idle: Duration,
    map_err: F,
) -> impl Stream<Item = AgentResult<StreamChunk>> + Send
where
    P: EventParser + Send + 'static,
    F: Fn(HttpError) -> AgentError + Send + 'static,
{
    futures::stream::unfold(
        (byte_stream, parser, map_err, false, false),
        move |(mut byte_stream, mut parser, map_err, ended, complete)| async move {
            if ended || parser.framer().overflowed() {
                return None;
            }
            let (chunks, ended) = match tokio::time::timeout(idle, byte_stream.next()).await {
                Ok(Some(Ok(bytes))) => (parser.push(&bytes), false),
                Ok(Some(Err(e))) => (vec![Err(map_err(e))], false),
                // After the final chunk, a server that keeps the connection open is no error.
                Ok(None) | Err(_) if complete => return None,
                Ok(None) => {
                    let mut chunks = match parser.framer().buf.is_empty() {
                        true => Vec::new(),
                        false => parser.push(b"\n\n"),
                    };
                    chunks.extend(parser.at_end());
                    if !ends_reply(&chunks) {
                        let text = "the stream ended before the reply was complete";
                        chunks.push(Err(AgentError::StreamingError(text.to_string())));
                    }
                    (chunks, true)
                }
                Err(_) => {
                    let text = format!("stream idle for {idle:?}");
                    (vec![Err(AgentError::StreamingError(text))], true)
                }
            };
            let complete = complete || ends_reply(&chunks);
            Some((
                futures::stream::iter(chunks),
                (byte_stream, parser, map_err, ended, complete),
            ))
        },
    )
    .flatten()
}

/// True when `chunks` has the final chunk of the reply or an error.
fn ends_reply(chunks: &[AgentResult<StreamChunk>]) -> bool {
    chunks
        .iter()
        .any(|chunk| chunk.as_ref().map_or(true, |c| c.is_final))
}

/// The earliest event separator in `buf` that starts at or after `from`:
/// its start and its length. One pass over the bytes finds `\n\n` and `\r\n\r\n`.
fn find_separator(buf: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i < buf.len() {
        #[cfg(test)]
        SCANNED.with(|c| c.set(c.get() + 1));
        match buf[i] {
            b'\n' if buf.get(i + 1) == Some(&b'\n') => return Some((i, 2)),
            b'\r' if buf[i + 1..].starts_with(b"\n\r\n") => return Some((i, 4)),
            _ => i += 1,
        }
    }
    None
}

#[cfg(test)]
thread_local! {
    /// The number of bytes that `find_separator` looked at in this thread.
    static SCANNED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn events(out: Vec<AgentResult<String>>) -> Vec<Result<String, String>> {
        out.into_iter()
            .map(|r| r.map_err(|e| e.to_string()))
            .collect()
    }

    /// One chunk with many events costs a few scans for each byte, not one
    /// scan of the tail for each event (#595).
    #[test]
    fn one_chunk_with_many_events_is_scanned_about_once() {
        let chunk = b"data:x\n\n".repeat(10_000);
        let mut framer = SseFramer::new(1000);
        SCANNED.with(|c| c.set(0));
        let got = framer.push(&chunk);
        assert_eq!(got.len(), 10_000);
        assert!(SCANNED.with(|c| c.get()) <= 2 * chunk.len());
        assert!(framer.buf.is_empty());
    }

    #[test]
    fn find_separator_finds_the_earliest_one() {
        assert_eq!(find_separator(b"abc", 0), None);
        assert_eq!(find_separator(b"a\r\n\r\nb\n\n", 0), Some((1, 4)));
        assert_eq!(find_separator(b"a\n\nb\r\n\r\n", 0), Some((1, 2)));
        assert_eq!(find_separator(b"a\n\nb", 2), None);
        assert_eq!(find_separator(b"a\r\nb", 0), None);
    }

    #[test]
    fn max_event_bytes_is_the_http_client_default() {
        assert_eq!(
            MAX_SSE_EVENT_BYTES,
            kit_http::client::HttpClientConfig::default().max_body_bytes
        );
    }

    /// Each byte arrives alone. The separators are split over pushes, and
    /// the search goes on from the scanned part, not from the start (#595).
    #[test]
    fn one_byte_pushes_find_split_separators_and_scan_each_byte_once() {
        let mut framer = SseFramer::new(1000);
        let mut got = Vec::new();
        for byte in b"data: a\r\n\r\nb\n\nccc".iter() {
            got.extend(events(framer.push(&[*byte])));
            assert!(framer.scanned <= framer.buf.len());
        }
        assert_eq!(got, vec![Ok("data: a".to_string()), Ok("b".to_string())]);
        assert_eq!(framer.buf, b"ccc");
        assert_eq!(framer.scanned, 3);
    }

    #[test]
    fn splits_events_on_both_separators() {
        let mut framer = SseFramer::new(100);
        assert_eq!(
            events(framer.push(b"a\n\nb\r\n\r\nc")),
            vec![Ok("a".to_string()), Ok("b".to_string())]
        );
        assert_eq!(events(framer.push(b"\n\n")), vec![Ok("c".to_string())]);
    }

    #[test]
    fn an_event_of_exactly_the_limit_passes() {
        let mut framer = SseFramer::new(4);
        // The pending bytes may hold up to 3 bytes of a separator.
        assert!(framer.push(b"abcd\r\n\r").is_empty());
        assert_eq!(events(framer.push(b"\n")), vec![Ok("abcd".to_string())]);
        assert!(!framer.overflowed());
    }

    #[test]
    fn a_complete_event_above_the_limit_is_an_error() {
        let mut framer = SseFramer::new(4);
        assert_eq!(
            events(framer.push(b"ok\n\nabcde\n\nlater\n\n")),
            vec![
                Ok("ok".to_string()),
                Err("Streaming error: SSE event exceeds limit of 4 bytes".to_string())
            ]
        );
        assert!(framer.overflowed());
        assert!(framer.push(b"x\n\n").is_empty());
    }

    #[test]
    fn a_pending_event_above_the_limit_is_an_error() {
        let mut framer = SseFramer::new(4);
        assert!(framer.push(b"abcd\n\r\n").is_empty());
        assert_eq!(
            events(framer.push(b"x")),
            vec![Err(
                "Streaming error: SSE event exceeds limit of 4 bytes".to_string()
            )]
        );
        assert!(framer.overflowed());
    }

    const IDLE: Duration = Duration::from_secs(5);

    struct Echo(SseFramer);

    impl EventParser for Echo {
        fn framer(&mut self) -> &mut SseFramer {
            &mut self.0
        }

        fn handle_event(&mut self, event: &str) -> Vec<AgentResult<StreamChunk>> {
            vec![Ok(StreamChunk {
                content: event.to_string(),
                tool_calls: None,
                finish_reason: None,
                is_final: false,
            })]
        }
    }

    /// Map a byte stream error. The two tests below share this function, so
    /// one instance of `parse_sse_stream` runs each branch.
    fn mapped(e: HttpError) -> AgentError {
        AgentError::StreamingError(format!("mapped: {e}"))
    }

    /// An endless event without a separator ends the stream with one error,
    /// and the stream stops reading after the limit.
    #[tokio::test]
    async fn an_endless_event_stops_the_read() {
        let polled = Arc::new(AtomicUsize::new(0));
        let counter = polled.clone();
        let endless: ByteStream = Box::pin(
            futures::stream::repeat_with(|| Ok(bytes::Bytes::from_static(&[b'a'; 10]))).inspect(
                move |_| {
                    counter.fetch_add(1, Ordering::SeqCst);
                },
            ),
        );

        let items: Vec<_> = parse_sse_stream(endless, Echo(SseFramer::new(25)), IDLE, mapped)
            .collect()
            .await;

        assert_eq!(items.len(), 1);
        assert_eq!(
            items[0].as_ref().unwrap_err().to_string(),
            "Streaming error: SSE event exceeds limit of 25 bytes"
        );
        // 28 bytes pass the limit (3 may be a separator): the third chunk.
        assert_eq!(polled.load(Ordering::SeqCst), 3);
    }

    /// Silence longer than the limit ends the stream with one error.
    #[tokio::test(start_paused = true)]
    async fn a_silent_stream_ends_with_an_idle_error() {
        let items: ByteStream = Box::pin(
            futures::stream::iter(vec![Ok(bytes::Bytes::from_static(b"a\n\n"))])
                .chain(futures::stream::pending()),
        );
        let mut stream = Box::pin(parse_sse_stream(
            items,
            Echo(SseFramer::new(25)),
            IDLE,
            mapped,
        ));
        assert_eq!(stream.next().await.unwrap().unwrap().content, "a");
        let err = stream.next().await.unwrap().unwrap_err();
        assert_eq!(err.to_string(), "Streaming error: stream idle for 5s");
        assert!(stream.next().await.is_none());
    }

    /// The reply is complete, but the server keeps the connection open (#1680).
    #[tokio::test(start_paused = true)]
    async fn silence_after_the_final_chunk_is_no_error() {
        struct Final(SseFramer);
        impl EventParser for Final {
            fn framer(&mut self) -> &mut SseFramer {
                &mut self.0
            }
            fn handle_event(&mut self, event: &str) -> Vec<AgentResult<StreamChunk>> {
                vec![Ok(StreamChunk {
                    content: event.to_string(),
                    tool_calls: None,
                    finish_reason: Some("stop".to_string()),
                    is_final: true,
                })]
            }
        }
        let items: ByteStream = Box::pin(
            futures::stream::iter(vec![Ok(bytes::Bytes::from_static(b"a\n\n"))])
                .chain(futures::stream::pending()),
        );
        let out: Vec<_> = parse_sse_stream(items, Final(SseFramer::new(25)), IDLE, mapped)
            .collect()
            .await;
        assert_eq!(out.len(), 1);
        assert!(out[0].as_ref().unwrap().is_final);
    }

    /// Bytes that give no chunk, such as a `ping`, show that the server is
    /// alive. A model can think longer than the limit (#1636).
    #[tokio::test(start_paused = true)]
    async fn bytes_without_a_chunk_keep_the_stream_alive() {
        let items: ByteStream = Box::pin(futures::stream::unfold(0, |n| async move {
            tokio::time::sleep(Duration::from_secs(4)).await;
            match n {
                0..=9 => Some((Ok(bytes::Bytes::from_static(b".")), n + 1)),
                10 => Some((Ok(bytes::Bytes::from_static(b"a\n\n")), n + 1)),
                _ => None,
            }
        }));
        let out: Vec<_> = parse_sse_stream(items, Echo(SseFramer::new(25)), IDLE, mapped)
            .collect()
            .await;
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].as_ref().unwrap().content, "..........a");
        // `Echo` sends no final chunk, so the reply is cut.
        assert_eq!(out[1].as_ref().unwrap_err().to_string(), CUT);
    }

    const CUT: &str = "Streaming error: the stream ended before the reply was complete";

    /// The last event needs no separator. A reply with no final chunk is an error (#1655).
    #[tokio::test]
    async fn a_stream_that_ends_early_is_an_error() {
        let cases = [
            ("a\n\nb", vec!["a", "b"]),
            ("a\n\n", vec!["a"]),
            ("", vec![]),
        ];
        for (text, want) in cases {
            let items: ByteStream = Box::pin(futures::stream::iter(vec![Ok(text.into())]));
            let out: Vec<_> = parse_sse_stream(items, Echo(SseFramer::new(25)), IDLE, mapped)
                .collect()
                .await;
            let (last, chunks) = out.split_last().unwrap();
            let got: Vec<_> = chunks
                .iter()
                .map(|c| &c.as_ref().unwrap().content)
                .collect();
            assert_eq!(got, want, "{text:?}");
            assert_eq!(last.as_ref().unwrap_err().to_string(), CUT, "{text:?}");
        }
    }

    #[tokio::test]
    async fn a_byte_stream_error_is_mapped_and_the_stream_goes_on() {
        let items: ByteStream = Box::pin(futures::stream::iter(vec![
            Err(HttpError::Network("boom".to_string())),
            Ok(bytes::Bytes::from_static(b"a\n\n")),
        ]));

        let out: Vec<_> = parse_sse_stream(items, Echo(SseFramer::new(25)), IDLE, mapped)
            .collect()
            .await;

        assert_eq!(out.len(), 2);
        assert_eq!(
            out[0].as_ref().unwrap_err().to_string(),
            "Streaming error: mapped: Network error: boom"
        );
        assert_eq!(out[1].as_ref().unwrap().content, "a");
    }
}
