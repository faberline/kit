//! When the three built-in streams give their tool calls (#1710): a cut reply, a reply with
//! several calls, a reply without a stop reason and a cancelled read.
//! Loopback servers only; no network, no paid API.

use std::time::Duration;

use agent::llm::{CompletionRequest, GeminiProvider, LLMProvider, OpenAIProvider};
use agent::{
    run_until_cancelled, AgentError, AgentResult, CancellationToken, ClaudeProvider, Message,
    StreamChunk, ToolCall,
};
use futures::StreamExt;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Api {
    Claude,
    Gemini,
    OpenAi,
}

const APIS: [Api; 3] = [Api::Claude, Api::Gemini, Api::OpenAi];

/// What the server does after it sent the body.
enum After {
    /// It closes. The body has no length, so this is a normal end of the connection.
    Close,
    /// It closes before the length that it announced.
    Break,
    /// It keeps the connection open, and reports when the client closes it.
    Hold(oneshot::Sender<()>),
}

/// Answer one request with `body`, then do `after`. Gives the base URL.
async fn serve(body: String, after: After) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 16384];
        let _ = socket.read(&mut buf).await;
        let length = match after {
            After::Break => format!("Content-Length: {}\r\n", body.len() + 100),
            _ => String::new(),
        };
        let head = format!("HTTP/1.1 200 OK\r\n{length}Connection: close\r\n\r\n");
        let _ = socket.write_all(head.as_bytes()).await;
        let _ = socket.write_all(body.as_bytes()).await;
        let _ = socket.flush().await;
        if let After::Hold(closed) = after {
            while socket.read(&mut buf).await.is_ok_and(|n| n > 0) {}
            let _ = closed.send(());
        }
        let _ = socket.shutdown().await;
    });
    url
}

fn provider(api: Api, url: String) -> Box<dyn LLMProvider> {
    match api {
        Api::Claude => Box::new(ClaudeProvider::with_base_url("k", url).unwrap()),
        Api::Gemini => Box::new(GeminiProvider::with_base_url("k", url).unwrap()),
        Api::OpenAi => Box::new(OpenAIProvider::with_base_url("k", url).unwrap()),
    }
}

fn request() -> CompletionRequest {
    CompletionRequest::new(vec![Message::user("hi")], "m")
}

/// The calls of each reply in these tests: (id, name, arguments). Gemini sends no id.
fn calls_of(api: Api) -> Vec<(String, &'static str, Value)> {
    let ids = match api {
        Api::Gemini => ["call_0", "call_1", "call_2"],
        // Ids that do not sort in the order of the calls.
        _ => ["t_c", "t_a", "t_b"],
    };
    let calls = [
        ("alpha", json!({"n": 1})),
        ("beta", json!({})),
        ("alpha", json!({"n": 3})),
    ];
    ids.iter()
        .zip(calls)
        .map(|(id, (name, args))| (id.to_string(), name, args))
        .collect()
}

fn claude_event(name: &str, data: Value) -> String {
    format!("event: {name}\ndata: {data}\n\n")
}

fn data_event(data: Value) -> String {
    format!("data: {data}\n\n")
}

/// The events that carry all calls, each call complete, and no stop reason.
fn call_events(api: Api) -> String {
    let calls = calls_of(api).into_iter().enumerate();
    match api {
        Api::Claude => calls
            .map(|(index, (id, name, args))| {
                let block = json!({"type": "tool_use", "id": id, "name": name, "input": {}});
                let delta = json!({"type": "input_json_delta", "partial_json": args.to_string()});
                [
                    claude_event(
                        "content_block_start",
                        json!({"index": index, "content_block": block}),
                    ),
                    claude_event(
                        "content_block_delta",
                        json!({"index": index, "delta": delta}),
                    ),
                    claude_event("content_block_stop", json!({"index": index})),
                ]
                .concat()
            })
            .collect(),
        Api::Gemini => calls_of(api)
            .into_iter()
            .map(|(_, name, args)| {
                let part = json!({"functionCall": {"name": name, "args": args}});
                data_event(json!({"candidates": [{"content": {"parts": [part]}}]}))
            })
            .collect(),
        Api::OpenAi => calls
            .map(|(index, (id, name, args))| {
                let function = json!({"name": name, "arguments": args.to_string()});
                let call = json!({"index": index, "id": id, "function": function});
                data_event(json!({"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}))
            })
            .collect(),
    }
}

/// A piece of text.
fn text_event(api: Api, text: &str) -> String {
    match api {
        Api::Claude => claude_event(
            "content_block_delta",
            json!({"index": 9, "delta": {"type": "text_delta", "text": text}}),
        ),
        Api::Gemini => {
            data_event(json!({"candidates": [{"content": {"parts": [{"text": text}]}}]}))
        }
        Api::OpenAi => data_event(json!({"choices": [{"index": 0, "delta": {"content": text}}]})),
    }
}

/// The normal end of a reply that has tool calls.
fn end_events(api: Api) -> String {
    match api {
        Api::Claude => [
            claude_event(
                "message_delta",
                json!({"delta": {"stop_reason": "tool_use"}}),
            ),
            claude_event("message_stop", json!({})),
        ]
        .concat(),
        Api::Gemini => data_event(json!({"candidates": [{"finishReason": "STOP"}]})),
        Api::OpenAi => {
            let reason = json!({"index": 0, "delta": {}, "finish_reason": "tool_calls"});
            data_event(json!({ "choices": [reason] })) + "data: [DONE]\n\n"
        }
    }
}

async fn stream(api: Api, body: String, after: After) -> Vec<AgentResult<StreamChunk>> {
    let url = serve(body, after).await;
    let stream = provider(api, url).complete_stream(request()).await.unwrap();
    tokio::time::timeout(Duration::from_secs(20), stream.collect())
        .await
        .expect("the stream ends")
}

fn as_json(calls: &[ToolCall]) -> Value {
    serde_json::to_value(calls).unwrap()
}

fn given(chunks: &[AgentResult<StreamChunk>]) -> Vec<ToolCall> {
    let chunks = chunks.iter().filter_map(|c| c.as_ref().ok());
    chunks
        .filter_map(|c| c.tool_calls.clone())
        .flatten()
        .collect()
}

fn expected(api: Api) -> Value {
    let calls: Vec<ToolCall> = calls_of(api)
        .into_iter()
        .map(|(id, name, arguments)| ToolCall::new(id, name, arguments))
        .collect();
    as_json(&calls)
}

/// The stream gave each call once, then one final chunk, and no error.
fn assert_all_calls(api: Api, chunks: &[AgentResult<StreamChunk>], reason: &str) {
    assert!(chunks.iter().all(Result::is_ok), "{api:?}: {chunks:?}");
    assert_eq!(as_json(&given(chunks)), expected(api), "{api:?}");
    let finals: Vec<_> = chunks
        .iter()
        .flatten()
        .filter(|c| c.is_final)
        .map(|c| c.finish_reason.as_deref())
        .collect();
    assert_eq!(finals, [Some(reason)], "{api:?}");
    assert!(chunks.last().unwrap().as_ref().unwrap().is_final, "{api:?}");
}

/// The last item is an error, and there is no call and no final chunk.
fn assert_cut(api: Api, chunks: &[AgentResult<StreamChunk>]) {
    let last = chunks.last().expect("an item");
    assert!(
        matches!(last, Err(AgentError::StreamingError(_))),
        "{api:?}: {chunks:?}"
    );
    assert!(given(chunks).is_empty(), "{api:?}: {chunks:?}");
    assert!(chunks.iter().flatten().all(|c| !c.is_final), "{api:?}");
}

/// Each call is complete, then the connection ends before a stop reason.
#[tokio::test]
async fn complete_calls_and_no_stop_reason_at_the_end_of_the_connection_is_an_error() {
    for api in APIS {
        let chunks = stream(api, call_events(api), After::Close).await;
        assert_cut(api, &chunks);
        let error = chunks.last().unwrap().as_ref().unwrap_err().to_string();
        assert!(error.contains("before the reply was complete"), "{error}");

        // The last event needs no empty line after it.
        let body = call_events(api).trim_end().to_string();
        assert_cut(api, &stream(api, body, After::Close).await);

        assert_cut(api, &stream(api, call_events(api), After::Break).await);
    }
}

/// The reply that `complete` reads, with the same calls.
fn whole_reply(api: Api) -> Value {
    let calls = calls_of(api).into_iter();
    match api {
        Api::Claude => {
            let blocks: Vec<Value> = calls
                .map(|(id, name, args)| {
                    json!({"type": "tool_use", "id": id, "name": name, "input": args})
                })
                .collect();
            json!({"id": "m", "type": "message", "role": "assistant", "model": "m",
                "content": blocks, "stop_reason": "tool_use", "stop_sequence": null,
                "usage": {"input_tokens": 1, "output_tokens": 1}})
        }
        Api::Gemini => {
            let parts: Vec<Value> = calls
                .map(|(_, name, args)| json!({"functionCall": {"name": name, "args": args}}))
                .collect();
            json!({"candidates": [{"content": {"role": "model", "parts": parts},
                "finishReason": "STOP"}]})
        }
        Api::OpenAi => {
            let calls: Vec<Value> = calls
                .map(|(id, name, args)| {
                    let function = json!({"name": name, "arguments": args.to_string()});
                    json!({"id": id, "type": "function", "function": function})
                })
                .collect();
            let message = json!({"role": "assistant", "content": null, "tool_calls": calls});
            let choice = json!({"index": 0, "message": message, "finish_reason": "tool_calls"});
            json!({"model": "m", "choices": [choice]})
        }
    }
}

#[tokio::test]
async fn a_stream_gives_several_calls_with_the_order_and_ids_of_complete() {
    for api in APIS {
        let body = call_events(api) + &end_events(api);
        let chunks = stream(api, body, After::Close).await;
        // Gemini has no stop reason for tool calls.
        let reason = match api {
            Api::Gemini => "stop",
            _ => "tool_calls",
        };
        assert_all_calls(api, &chunks, reason);

        let url = serve(whole_reply(api).to_string(), After::Close).await;
        let response = provider(api, url).complete(request()).await.unwrap();
        let complete = response.tool_calls.expect("tool calls");
        assert_eq!(as_json(&given(&chunks)), as_json(&complete), "{api:?}");
    }
}

/// `message_stop` and `[DONE]` are normal ends also when no stop reason came.
#[tokio::test]
async fn an_end_event_without_a_stop_reason_gives_the_calls() {
    let stop = claude_event("message_stop", json!({}));
    let null_reason = claude_event("message_delta", json!({"delta": {"stop_reason": null}}));
    let cases = [
        (Api::Claude, stop.clone()),
        (Api::Claude, null_reason + &stop),
        (Api::OpenAi, "data: [DONE]\n\n".to_string()),
    ];
    for (api, end) in cases {
        let chunks = stream(api, call_events(api) + &end, After::Close).await;
        assert_all_calls(api, &chunks, "unknown");
    }
}

/// Some compatible servers send a finish reason and no `[DONE]`.
#[tokio::test]
async fn an_openai_finish_reason_without_done_gives_the_calls() {
    let end = end_events(Api::OpenAi).replace("data: [DONE]\n\n", "");
    let chunks = stream(Api::OpenAi, call_events(Api::OpenAi) + &end, After::Close).await;
    assert_all_calls(Api::OpenAi, &chunks, "tool_calls");
}

/// Gemini has no end event. A last chunk without `finishReason` is a cut reply, also when it
/// has text after the calls.
#[tokio::test]
async fn a_gemini_reply_without_a_finish_reason_is_an_error() {
    let body = call_events(Api::Gemini) + &text_event(Api::Gemini, "last");
    let chunks = stream(Api::Gemini, body, After::Close).await;
    assert_cut(Api::Gemini, &chunks);
}

/// The reader cancels while the stream holds complete calls and no stop reason.
#[tokio::test]
async fn a_cancel_with_a_waiting_call_gives_no_call_and_closes_the_connection() {
    for api in APIS {
        let (closed, server) = oneshot::channel();
        let body = call_events(api) + &text_event(api, "after");
        let url = serve(body, After::Hold(closed)).await;
        let mut stream = provider(api, url).complete_stream(request()).await.unwrap();

        // The text comes after the calls, so the parser has read them.
        let first = tokio::time::timeout(Duration::from_secs(20), stream.next())
            .await
            .expect("a chunk in time")
            .expect("a chunk")
            .unwrap();
        assert_eq!(first.content, "after", "{api:?}");
        assert!(first.tool_calls.is_none(), "{api:?}");

        let token = CancellationToken::new();
        let canceller = token.clone();
        let (next, ()) = tokio::join!(run_until_cancelled(stream.next(), &token), async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            canceller.cancel();
        });
        assert!(
            matches!(next, Err(AgentError::Cancelled)),
            "{api:?}: {next:?}"
        );

        drop(stream);
        tokio::time::timeout(Duration::from_secs(20), server)
            .await
            .expect("the client closes the connection")
            .unwrap();
    }
}
