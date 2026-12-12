//! Integration tests that cover the lines of `src/error.rs`, `src/stream.rs`,
//! `src/tokenizer.rs` and `src/types.rs` that the other tests do not reach.
//! Each test asserts an exact value, an exact error text or an exact output.
//! No network, no key and no paid API is used.

use agent::error::AgentError;
use agent::stream::{
    CallbackHandler, CollectingHandler, NoOpHandler, PrintHandler, StreamEvent, StreamHandler,
};
use agent::tokenizer::{
    count_message_tokens, count_tokens, estimate_cost, EstimateTokenizer, TiktokenTokenizer,
    Tokenizer,
};
use agent::types::{
    AgentId, AgentRole, AgentTeam, Message, ReviewTicket, Role, TokenUsage, ToolCall, ToolResult,
};
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------- error.rs

#[test]
fn error_display_every_variant() {
    let cases: Vec<(AgentError, &str)> = vec![
        (AgentError::LLMError("x".into()), "LLM provider error: x"),
        (
            AgentError::ToolError("x".into()),
            "Tool execution failed: x",
        ),
        (AgentError::ToolNotFound("x".into()), "Tool not found: x"),
        (
            AgentError::ApprovalRequired("x".into()),
            "Tool requires approval: x",
        ),
        (
            AgentError::ApprovalDenied("x".into()),
            "Approval denied by user: x",
        ),
        (
            AgentError::SecurityViolation("x".into()),
            "Security policy violation: x",
        ),
        (
            AgentError::PathNotAllowed("x".into()),
            "Path not allowed: x",
        ),
        (
            AgentError::CommandNotAllowed("x".into()),
            "Command not allowed: x",
        ),
        (AgentError::MaxTurnsReached(3), "Maximum turns reached: 3"),
        (
            AgentError::MaxRevisionsExceeded(2),
            "Maximum revisions exceeded: 2",
        ),
        (
            AgentError::MalformedLLMResponse("x".into()),
            "Malformed LLM response: x",
        ),
        (
            AgentError::PlatformError("x".into()),
            "Platform integration error: x",
        ),
        (
            AgentError::ContextOverflow,
            "Context overflow: token budget exceeded",
        ),
        (
            AgentError::ConfigError("x".into()),
            "Configuration error: x",
        ),
        (AgentError::Timeout(5), "Timeout after 5s"),
        (AgentError::Cancelled, "Operation cancelled"),
        (AgentError::NotInitialized, "Agent not initialized"),
        (
            AgentError::NotSupported("x".into()),
            "Operation not supported by this adapter: x",
        ),
        (AgentError::HttpError("x".into()), "HTTP error: x"),
        (AgentError::ApiError("x".into()), "API error: x"),
        (AgentError::ModelNotFound("x".into()), "Model not found: x"),
        (AgentError::InvalidRequest("x".into()), "Invalid request: x"),
        (AgentError::StreamingError("x".into()), "Streaming error: x"),
        (
            AgentError::InvalidArguments("x".into()),
            "Invalid arguments: x",
        ),
        (
            AgentError::ValidationFailed("x".into()),
            "Validation failed: x",
        ),
        (AgentError::FileNotFound("x".into()), "File not found: x"),
        (
            AgentError::FileError("x".into()),
            "File operation failed: x",
        ),
        (AgentError::PatternError("x".into()), "Pattern error: x"),
        (AgentError::EditFailed("x".into()), "Edit failed: x"),
        (
            AgentError::SchemaValidationError("x".into()),
            "Schema validation failed: x",
        ),
        (AgentError::CommandFailed("x".into()), "Command failed: x"),
        (AgentError::CommandTimeout(7), "Command timed out after 7s"),
    ];
    for (error, expected) in cases {
        assert_eq!(error.to_string(), expected);
    }
}

#[test]
fn error_display_from_variants_keep_inner_text() {
    let serde_err = serde_json::from_str::<u8>("x").unwrap_err();
    let text = AgentError::from(serde_err).to_string();
    assert!(text.starts_with("Serialization error: "), "got: {text}");

    let other = AgentError::from(anyhow::anyhow!("boom"));
    assert_eq!(other.to_string(), "boom");
}

#[test]
fn error_is_retriable() {
    assert!(AgentError::LLMError("x".into()).is_retriable());
    assert!(AgentError::Timeout(1).is_retriable());
    assert!(AgentError::HttpError("x".into()).is_retriable());
    assert!(!AgentError::ToolError("x".into()).is_retriable());
    assert!(!AgentError::Cancelled.is_retriable());
    assert!(AgentError::StreamingError("x".into()).is_retriable());
}

#[test]
fn error_requires_user_action() {
    assert!(AgentError::ApprovalRequired("x".into()).requires_user_action());
    assert!(AgentError::ApprovalDenied("x".into()).requires_user_action());
    assert!(AgentError::SecurityViolation("x".into()).requires_user_action());
    assert!(!AgentError::LLMError("x".into()).requires_user_action());
    assert!(!AgentError::Cancelled.requires_user_action());
}

#[test]
fn error_from_http_error() {
    let http = kit_http::client::HttpError::ResponseError("bad".into());
    let err = AgentError::from(http);
    assert!(matches!(err, AgentError::HttpError(_)));
    assert_eq!(err.to_string(), "HTTP error: Response error: bad");

    let io = std::io::Error::new(std::io::ErrorKind::NotFound, "gone");
    assert_eq!(AgentError::from(io).to_string(), "IO error: gone");
}

// ---------------------------------------------------------------- stream.rs

fn every_stream_event() -> Vec<StreamEvent> {
    vec![
        StreamEvent::Started,
        StreamEvent::Thinking {
            model: "m".to_string(),
        },
        StreamEvent::TextChunk {
            content: "a".to_string(),
        },
        StreamEvent::ToolCallRequested {
            tool_name: "t".to_string(),
            arguments: serde_json::json!({"a": 1}),
        },
        StreamEvent::ToolExecutionStarted {
            tool_name: "t".to_string(),
        },
        StreamEvent::ToolExecutionCompleted {
            tool_name: "t".to_string(),
            result: serde_json::json!("ok"),
            duration_ms: 9,
        },
        StreamEvent::ToolExecutionFailed {
            tool_name: "t".to_string(),
            error: "e".to_string(),
        },
        StreamEvent::ApprovalRequested {
            tool_name: "t".to_string(),
            description: "d".to_string(),
        },
        StreamEvent::ApprovalReceived { approved: true },
        StreamEvent::TurnCompleted { turn_number: 2 },
        StreamEvent::Completed {
            content: "done".to_string(),
        },
        StreamEvent::Error {
            message: "bad".to_string(),
        },
    ]
}

#[test]
fn stream_event_serde_roundtrip_every_variant() {
    let events = every_stream_event();
    assert_eq!(events.len(), 12);
    for event in events {
        let json = serde_json::to_string(&event).unwrap();
        let back: StreamEvent = serde_json::from_str(&json).unwrap();
        assert_eq!(format!("{back:?}"), format!("{event:?}"));
    }
    assert_eq!(
        serde_json::to_value(StreamEvent::Started).unwrap(),
        serde_json::json!("Started")
    );
}

#[tokio::test]
async fn collecting_handler_collects_in_order() {
    let handler = CollectingHandler::default();
    handler.on_event(StreamEvent::Started).await.unwrap();
    handler
        .on_event(StreamEvent::TextChunk {
            content: "a".to_string(),
        })
        .await
        .unwrap();

    let events = handler.events();
    assert_eq!(events.len(), 2);
    assert_eq!(format!("{:?}", events[1]), "TextChunk { content: \"a\" }");
}

#[test]
fn default_should_cancel_is_false() {
    assert!(!NoOpHandler.should_cancel());
    assert!(!CollectingHandler::new().should_cancel());
}

#[tokio::test]
async fn print_handler_all_events_verbose_and_quiet() {
    let handlers = [
        PrintHandler::new(true),
        PrintHandler::new(false),
        PrintHandler::default(),
    ];
    for handler in &handlers {
        for event in every_stream_event() {
            handler.on_event(event).await.expect("print must succeed");
        }
    }
}

#[tokio::test]
async fn callback_handler_calls_closure() {
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let handler = CallbackHandler::new(move |e| sink.lock().unwrap().push(format!("{e:?}")));

    handler.on_event(StreamEvent::Started).await.unwrap();

    assert_eq!(*seen.lock().unwrap(), vec!["Started".to_string()]);
    assert!(!handler.should_cancel());
}

// ------------------------------------------------------------ tokenizer.rs

#[test]
fn tiktoken_for_model_ok_and_unknown_model_error() {
    let tokenizer = TiktokenTokenizer::for_model("gpt-4o").unwrap();
    assert_eq!(tokenizer.count("Hello, world!"), 4);

    match TiktokenTokenizer::for_model("no-such-model") {
        Err(e) => assert!(
            e.to_string().starts_with(
                "Configuration error: Failed to load tokenizer for model 'no-such-model': "
            ),
            "got: {e}"
        ),
        Ok(_) => panic!("an unknown model must not load a tokenizer"),
    }
}

#[test]
fn tiktoken_cl100k_and_o200k_count_and_truncate() {
    for tokenizer in [
        TiktokenTokenizer::cl100k_base().unwrap(),
        TiktokenTokenizer::o200k_base().unwrap(),
    ] {
        assert_eq!(tokenizer.count("Hello, world!"), 4);
        assert_eq!(tokenizer.truncate("Hello, world!", 2), "Hello,");
        assert_eq!(tokenizer.truncate("Hello, world!", 100), "Hello, world!");
    }
}

#[test]
fn estimate_tokenizer_truncate() {
    let tokenizer = EstimateTokenizer::default();
    // Two tokens count as 8 to 11 bytes. A text that fits stays whole (#1004).
    assert_eq!(tokenizer.truncate("abcdefghij", 2), "abcdefghij");
    assert_eq!(tokenizer.truncate("abcdefghijklm", 2), "abcdefghijk");
    assert_eq!(tokenizer.truncate("abc", 5), "abc");
    // 7 bytes fall inside the first multi-byte char, so the cut goes back to 6.
    assert_eq!(tokenizer.truncate("aaaaaa\u{e9}\u{e9}", 1), "aaaaaa");
    assert_eq!(tokenizer.count(""), 1);
    assert_eq!(tokenizer.count("abcdefgh"), 2);
}

#[test]
fn tiktoken_truncate_inside_multibyte_char_gives_empty() {
    let tokenizer = TiktokenTokenizer::cl100k_base().unwrap();
    // The emoji is two tokens. Keeping one of them cuts a UTF-8 character in
    // half. No whole character fits, so truncate gives an empty string.
    assert_eq!(tokenizer.count("\u{1f642}"), 2);
    assert_eq!(tokenizer.truncate("\u{1f642}", 1), "");
}

#[test]
fn tokenizer_for_model_dispatch() {
    assert_eq!(count_tokens("Hello, world!", "gpt-4o"), 4);
    assert_eq!(count_tokens("abcdefgh", "claude-sonnet-4-20250514"), 2);
    // tiktoken does not know the names after gpt-5. They use its vocabulary.
    assert_eq!(count_tokens("Hello, world!", "gpt-6-luna"), 4);
    // Starts with `gpt-`, tiktoken refuses it, so the estimate is used.
    assert_eq!(count_tokens("abcdefgh", "gpt-not-a-model"), 2);
}

#[test]
fn count_message_tokens_counts_tool_calls() {
    assert_eq!(count_message_tokens(&[Message::user("ab")], "claude-x"), 5);

    let call = ToolCall::new("c1", "abcd", serde_json::json!({"a": 1}));
    let assistant = Message::assistant("abcdefgh").with_tool_calls(vec![call]);
    assert_eq!(count_message_tokens(&[assistant], "claude-x"), 8);

    assert_eq!(count_message_tokens(&[], "claude-x"), 0);
}

#[test]
fn truncate_function_uses_model() {
    assert_eq!(
        agent::tokenizer::truncate("abcdefghijklm", 2, "claude-x"),
        "abcdefghijk"
    );
}

#[test]
fn estimate_cost_every_model() {
    let cases: [(&str, f64); 22] = [
        ("claude-fable-5-2", 48.0),
        ("claude-opus-5-5", 24.0),
        ("claude-opus-5", 30.0),
        ("claude-sonnet-5-5", 12.0),
        ("claude-haiku-5-5", 0.6),
        ("claude-haiku-4-5", 6.0),
        ("gpt-6-luna", 0.6),
        ("gpt-6.2-sol", 12.0),
        ("gemini-3.8-flash", 9.0),
        ("gemini-3.5-flash-lite", 2.8),
        ("claude-sonnet-4-20250514", 18.0),
        ("claude-opus-4-20250514", 90.0),
        ("claude-3-5-sonnet-20241022", 18.0),
        ("claude-3-5-sonnet-20240620", 18.0),
        ("claude-3-opus-20240229", 90.0),
        ("claude-3-haiku-20240307", 1.5),
        ("gpt-4o", 12.5),
        ("gpt-4o-mini", 0.75),
        ("gpt-4-turbo", 40.0),
        ("gemini-2.0-flash", 0.5),
        ("gemini-1.5-pro", 6.25),
        // Unknown model: the default price, 1.0 in and 3.0 out.
        ("mystery", 4.0),
    ];
    for (model, expected) in cases {
        let cost = estimate_cost(1_000_000, 1_000_000, model);
        assert!(
            (cost - expected).abs() < 1e-9,
            "{model}: got {cost}, expected {expected}"
        );
    }
    // Negative: the unknown model must not get the gpt-4o price.
    assert!((estimate_cost(1_000_000, 1_000_000, "mystery") - 12.5).abs() > 1e-9);
}

// ------------------------------------------------------------- types.rs

#[test]
fn agent_id_conversions() {
    assert_eq!(AgentId::new("a").as_str(), "a");
    assert_eq!(AgentId::from("b".to_string()).0, "b");
    assert_eq!(AgentId::from("c"), AgentId::new("c"));
    assert_eq!(serde_json::to_string(&AgentId::new("a")).unwrap(), "\"a\"");
}

#[test]
fn message_constructors_and_builders() {
    assert_eq!(Message::system("s").role, Role::System);
    assert_eq!(Message::assistant("a").role, Role::Assistant);

    let tool = Message::tool("id1", "out");
    assert_eq!(tool.role, Role::Tool);
    assert_eq!(tool.tool_call_id, Some("id1".to_string()));
    assert_eq!(tool.content, "out");

    let user = Message::user("u")
        .with_name("bob")
        .with_metadata("k", serde_json::json!(1));
    assert_eq!(user.name, Some("bob".to_string()));
    assert_eq!(user.metadata["k"], serde_json::json!(1));
}

#[test]
fn role_serde_lowercase() {
    assert_eq!(serde_json::to_string(&Role::System).unwrap(), "\"system\"");
    assert_eq!(serde_json::to_string(&Role::User).unwrap(), "\"user\"");
    assert_eq!(
        serde_json::to_string(&Role::Assistant).unwrap(),
        "\"assistant\""
    );
    assert_eq!(serde_json::to_string(&Role::Tool).unwrap(), "\"tool\"");
    assert_eq!(
        serde_json::from_str::<Role>("\"tool\"").unwrap(),
        Role::Tool
    );
}

#[test]
fn message_serde_defaults_and_skips() {
    let msg: Message = serde_json::from_str(r#"{"role":"user","content":"x"}"#).unwrap();
    assert_eq!(msg.name, None);
    assert!(msg.tool_calls.is_none());
    assert!(msg.metadata.is_empty());

    let value = serde_json::to_value(&msg).unwrap();
    assert!(value.get("name").is_none());
    assert!(value.get("tool_calls").is_none());
    assert!(value.get("tool_call_id").is_none());
}

#[test]
fn tool_result_roundtrip() {
    let original = ToolResult::new("1", serde_json::json!({"ok": true})).with_error("e");
    let json = serde_json::to_value(&original).unwrap();
    let back: ToolResult = serde_json::from_value(json).unwrap();
    assert_eq!(back.tool_call_id, "1");
    assert_eq!(back.output, serde_json::json!({"ok": true}));
    assert_eq!(back.error, Some("e".to_string()));
}

#[test]
fn token_usage_default_is_zero() {
    let usage = TokenUsage::default();
    assert_eq!(usage.prompt_tokens, 0);
    assert_eq!(usage.completion_tokens, 0);
    assert_eq!(usage.total_tokens, 0);
}

#[test]
fn agent_role_serde_lowercase_and_team() {
    assert_eq!(serde_json::to_string(&AgentRole::PM).unwrap(), "\"pm\"");
    assert_eq!(
        serde_json::to_string(&AgentRole::Designer).unwrap(),
        "\"designer\""
    );
    assert_eq!(serde_json::to_string(&AgentRole::Dev).unwrap(), "\"dev\"");
    assert_eq!(serde_json::to_string(&AgentRole::Data).unwrap(), "\"data\"");
    assert_eq!(serde_json::to_string(&AgentRole::QA).unwrap(), "\"qa\"");
    assert_eq!(
        serde_json::to_string(&AgentRole::Release).unwrap(),
        "\"release\""
    );

    assert!(AgentTeam::default().roles.is_empty());

    let team = AgentTeam::new(vec![AgentRole::Dev, AgentRole::QA]);
    let back: AgentTeam = serde_json::from_str(&serde_json::to_string(&team).unwrap()).unwrap();
    assert_eq!(back.roles, vec![AgentRole::Dev, AgentRole::QA]);
}

#[test]
fn review_ticket_roundtrip() {
    let ticket = ReviewTicket::new()
        .with_workspace("w")
        .with_app("a")
        .with_resource("r")
        .with_risk("low")
        .with_environment("test")
        .with_data_scope("none")
        .with_output("o")
        .with_rationale("why");
    let value = serde_json::to_value(&ticket).unwrap();
    let mut keys: Vec<&str> = value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "app",
            "data_scope",
            "environment",
            "output",
            "rationale",
            "resource",
            "risk",
            "workspace",
        ]
    );

    let back: ReviewTicket = serde_json::from_value(value).unwrap();
    assert_eq!(back.workspace, "w");
    assert_eq!(back.app, "a");
    assert_eq!(back.resource, "r");
    assert_eq!(back.risk, "low");
    assert_eq!(back.environment, "test");
    assert_eq!(back.data_scope, "none");
    assert_eq!(back.output, "o");
    assert_eq!(back.rationale, "why");
}

#[test]
fn tiktoken_truncate_inside_multibyte_char_keeps_valid_prefix() {
    // The cut falls inside the last character: the result is the text before
    // that character, not an empty string.
    let o200k = TiktokenTokenizer::o200k_base().unwrap();
    let cl100k = TiktokenTokenizer::cl100k_base().unwrap();
    for tokenizer in [&o200k, &cl100k] {
        let text = "hello \u{1f980}";
        let n = tokenizer.count(text);
        assert!(
            tokenizer.count("hello ") < n - 1,
            "the emoji must span tokens"
        );
        assert_eq!(tokenizer.truncate(text, n - 1), "hello ");
    }
    // Rare CJK characters also span several byte-level tokens.
    let text = "\u{4f60}\u{597d}\u{9c7b}\u{9f98}";
    let n = cl100k.count(text);
    assert!(n > 4);
    let cut = cl100k.truncate(text, n - 1);
    assert!(!cut.is_empty());
    assert!(text.starts_with(&cut));
    assert!(cut.len() < text.len());
}

#[test]
fn tiktoken_truncate_gives_prefix_within_limit() {
    // For every limit, the result is a prefix of the input, has at most `max`
    // tokens, and does not get shorter when the limit grows.
    let tokenizer = TiktokenTokenizer::o200k_base().unwrap();
    let text = "ab \u{1f980}\u{1f642} \u{4f60}\u{597d}\u{9c7b}\u{9f98} \u{e9}t\u{e9}";
    let n = tokenizer.count(text);
    let mut previous = 0;
    for max in 0..=n {
        let cut = tokenizer.truncate(text, max);
        assert!(text.starts_with(&cut), "max {max}: {cut:?}");
        assert!(tokenizer.count(&cut) <= max, "max {max}: {cut:?}");
        assert!(cut.len() >= previous, "max {max}: {cut:?}");
        previous = cut.len();
    }
    assert_eq!(tokenizer.truncate(text, n), text);
}

#[test]
fn estimate_tokenizer_truncate_with_huge_budget_keeps_text() {
    let tokenizer = EstimateTokenizer::new();
    for budget in [0x4000_0000, 0x4000_0001, u32::MAX] {
        assert_eq!(tokenizer.truncate("hello world", budget), "hello world");
    }
}
