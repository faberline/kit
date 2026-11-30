//! Exact-output tests for the trace record mapping of agent events.

use agent::{
    agent_event_to_trace_record, agent_events_to_trace_records, init_stdout_subscriber, AgentError,
    AgentEvent, TraceContext, TraceRecord, TraceRecordKind,
};
use serde_json::{json, Value};

fn ctx() -> TraceContext {
    TraceContext::new("t1", "r1").with_metadata("env", "test")
}

#[test]
fn trace_record_run_started() {
    let record = agent_event_to_trace_record(
        &ctx(),
        &AgentEvent::RunStarted {
            model: "m".into(),
            timestamp_ms: 1234,
        },
    );
    assert_eq!(record.kind, TraceRecordKind::Trace);
    assert_eq!(record.name, "agent.run");
    assert_eq!(record.timestamp_ms, Some(1234));
    assert_eq!(record.metadata.len(), 2);
    assert_eq!(record.metadata["env"], json!("test"));
    assert_eq!(record.metadata["model"], json!("m"));
    assert_eq!(record.error, None);
    assert_eq!(record.trace_id, "t1");
    assert_eq!(record.run_id, "r1");
}

#[test]
fn trace_record_llm_events() {
    let started = agent_event_to_trace_record(
        &ctx(),
        &AgentEvent::LlmCallStarted {
            turn: 2,
            message_count: 4,
        },
    );
    assert_eq!(started.kind, TraceRecordKind::Generation);
    assert_eq!(started.name, "llm.call");
    assert_eq!(started.metadata["turn"], json!(2));
    assert_eq!(started.metadata["message_count"], json!(4));
    assert_eq!(started.timestamp_ms, None);

    let completed = agent_event_to_trace_record(
        &ctx(),
        &AgentEvent::LlmCallCompleted {
            turn: 2,
            tool_calls: 1,
        },
    );
    assert_eq!(completed.kind, TraceRecordKind::Generation);
    assert_eq!(completed.name, "llm.call.completed");
    assert_eq!(completed.metadata["turn"], json!(2));
    assert_eq!(completed.metadata["tool_calls"], json!(1));
    assert_eq!(completed.error, None);
}

#[test]
fn trace_record_tool_events() {
    let started = agent_event_to_trace_record(
        &ctx(),
        &AgentEvent::ToolCallStarted {
            tool: "s".into(),
            call_id: "c".into(),
        },
    );
    assert_eq!(started.kind, TraceRecordKind::Tool);
    assert_eq!(started.name, "tool.s.started");
    assert_eq!(started.metadata["tool"], json!("s"));
    assert_eq!(started.metadata["call_id"], json!("c"));
    assert_eq!(started.error, None);

    let completed = agent_event_to_trace_record(
        &ctx(),
        &AgentEvent::ToolCallCompleted {
            tool: "s".into(),
            call_id: "c".into(),
        },
    );
    assert_eq!(completed.kind, TraceRecordKind::Tool);
    assert_eq!(completed.name, "tool.s.completed");
    assert_eq!(completed.error, None);

    let failed = agent_event_to_trace_record(
        &ctx(),
        &AgentEvent::ToolCallFailed {
            tool: "s".into(),
            call_id: "c".into(),
            error: "bad".into(),
        },
    );
    assert_eq!(failed.kind, TraceRecordKind::Tool);
    assert_eq!(failed.name, "tool.s.failed");
    assert_eq!(failed.metadata["tool"], json!("s"));
    assert_eq!(failed.metadata["call_id"], json!("c"));
    assert_eq!(failed.error, Some("bad".to_string()));
}

#[test]
fn trace_record_validation_and_run_end_events() {
    let validation = agent_event_to_trace_record(
        &ctx(),
        &AgentEvent::ValidationFailed {
            revision: 1,
            error: "v".into(),
        },
    );
    assert_eq!(validation.kind, TraceRecordKind::Event);
    assert_eq!(validation.name, "validation.failed");
    assert_eq!(validation.metadata["revision"], json!(1));
    assert_eq!(validation.error, Some("v".to_string()));

    let completed = agent_event_to_trace_record(
        &ctx(),
        &AgentEvent::RunCompleted {
            turns_used: 3,
            revisions: 1,
        },
    );
    assert_eq!(completed.kind, TraceRecordKind::Trace);
    assert_eq!(completed.name, "agent.run.completed");
    assert_eq!(completed.metadata["turns_used"], json!(3));
    assert_eq!(completed.metadata["revisions"], json!(1));
    assert_eq!(completed.error, None);

    let failed = agent_event_to_trace_record(
        &ctx(),
        &AgentEvent::RunFailed {
            turns_used: 3,
            revisions: 1,
            error: "e".into(),
        },
    );
    assert_eq!(failed.kind, TraceRecordKind::Trace);
    assert_eq!(failed.name, "agent.run.failed");
    assert_eq!(failed.metadata["turns_used"], json!(3));
    assert_eq!(failed.metadata["revisions"], json!(1));
    assert_eq!(failed.error, Some("e".to_string()));
}

#[test]
fn trace_context_builders_and_serialization() {
    let context = TraceContext::new("t", "r")
        .with_user_id("u")
        .with_session_id("s")
        .with_metadata("k", 1);
    assert_eq!(context.user_id.as_deref(), Some("u"));
    assert_eq!(context.session_id.as_deref(), Some("s"));
    assert_eq!(context.metadata["k"], json!(1));

    let with_ids = agent_event_to_trace_record(
        &context,
        &AgentEvent::ToolCallCompleted {
            tool: "s".into(),
            call_id: "c".into(),
        },
    );
    assert_eq!(with_ids.user_id.as_deref(), Some("u"));
    assert_eq!(with_ids.session_id.as_deref(), Some("s"));

    let plain = agent_event_to_trace_record(
        &TraceContext::new("t", "r"),
        &AgentEvent::ToolCallCompleted {
            tool: "s".into(),
            call_id: "c".into(),
        },
    );
    let json_value: Value = serde_json::to_value(&plain).unwrap();
    assert!(json_value.get("user_id").is_none());
    assert!(json_value.get("session_id").is_none());
    assert_eq!(json_value["kind"], json!("tool"));

    assert_eq!(
        serde_json::to_value(TraceRecordKind::Generation).unwrap(),
        json!("generation")
    );

    let round_trip: TraceRecord = serde_json::from_value(json_value).unwrap();
    assert_eq!(round_trip, plain);

    // An event key overrides a context key with the same name.
    let overridden = TraceContext::new("t", "r").with_metadata("turn", "ctx");
    let record = agent_event_to_trace_record(
        &overridden,
        &AgentEvent::LlmCallStarted {
            turn: 9,
            message_count: 1,
        },
    );
    assert_eq!(record.metadata["turn"], json!(9));
}

#[test]
fn trace_records_batch_keeps_order() {
    let events = [
        AgentEvent::RunStarted {
            model: "m".into(),
            timestamp_ms: 5,
        },
        AgentEvent::RunCompleted {
            turns_used: 1,
            revisions: 0,
        },
    ];
    let records = agent_events_to_trace_records(&ctx(), &events);
    let names: Vec<&str> = records.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, vec!["agent.run", "agent.run.completed"]);

    assert!(agent_events_to_trace_records(&ctx(), &[]).is_empty());
}

#[test]
fn init_stdout_subscriber_second_call_is_config_error() {
    // The first call may succeed or fail; only the second call is asserted.
    let _ = init_stdout_subscriber();
    match init_stdout_subscriber() {
        Err(AgentError::ConfigError(message)) => {
            assert!(message.starts_with("tracing subscriber already set:"));
        }
        other => panic!("expected ConfigError, got {other:?}"),
    }
}
