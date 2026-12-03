//! Eval datasets, scorers, reports and the event bus: every line of
//! `eval.rs` and `events.rs` that the unit tests do not reach, with exact values.

use agent::{
    AgentError, AgentEvent, AgentResult, Dataset, DatasetRunner, Eval, EvalCase, EvalCaseResult,
    EvalReport, EventBus, ExactMatchScorer, JsonEqScorer, Score, Scorer,
};
use async_trait::async_trait;
use serde::{Serialize, Serializer};
use serde_json::json;

struct Flaky(bool);

impl Serialize for Flaky {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0 {
            Err(serde::ser::Error::custom("nope"))
        } else {
            serializer.serialize_u8(1)
        }
    }
}

struct Fixed;

#[async_trait]
impl Eval<String, serde_json::Value> for Fixed {
    async fn run(&self, _input: String) -> AgentResult<serde_json::Value> {
        Ok(json!({"a": 2}))
    }
}

struct Boom;

#[async_trait]
impl Eval<String, String> for Boom {
    async fn run(&self, _input: String) -> AgentResult<String> {
        Err(AgentError::ConfigError("boom".into()))
    }
}

struct Echo;

#[async_trait]
impl Eval<String, String> for Echo {
    async fn run(&self, input: String) -> AgentResult<String> {
        Ok(input)
    }
}

#[test]
fn dataset_push_len_is_empty() {
    let mut d: Dataset<String, String> = Dataset::new("d");
    assert!(d.is_empty());
    assert_eq!(d.len(), 0);
    d.push(EvalCase::new("c1", "in".to_string(), "out".to_string()));
    assert_eq!(d.len(), 1);
    assert!(!d.is_empty());
    assert_eq!(d.cases[0].id, "c1");
    assert_eq!(d.cases[0].input, "in");
    assert_eq!(d.cases[0].expected, "out");
}

#[test]
fn scorer_defaults_score_like_new() {
    assert_eq!(
        ExactMatchScorer::<i32>::default().score(&1, &1),
        Score::pass()
    );
    assert_eq!(
        ExactMatchScorer::<i32>::default().score(&1, &2),
        Score::fail("expected 1, got 2")
    );
    assert_eq!(JsonEqScorer::<i32>::default().score(&1, &1), Score::pass());
}

#[test]
fn json_eq_scorer_mismatch_and_serialize_errors() {
    assert_eq!(
        JsonEqScorer::<serde_json::Value>::new().score(&json!({"a": 1}), &json!({"a": 2})),
        Score::fail("json mismatch: expected={\"a\":1}, actual={\"a\":2}")
    );
    assert_eq!(
        JsonEqScorer::<Flaky>::new().score(&Flaky(true), &Flaky(false)),
        Score::fail("serialize expected: nope")
    );
    assert_eq!(
        JsonEqScorer::<Flaky>::new().score(&Flaky(false), &Flaky(true)),
        Score::fail("serialize actual: nope")
    );
}

#[test]
fn eval_report_pass_rate_empty_is_zero() {
    let empty = EvalReport {
        dataset: "d".into(),
        cases: Vec::new(),
    };
    assert_eq!(empty.pass_rate(), 0.0);

    let report = EvalReport {
        dataset: "d".into(),
        cases: vec![
            EvalCaseResult {
                id: "a".into(),
                score: Score::pass(),
                error: None,
            },
            EvalCaseResult {
                id: "b".into(),
                score: Score::fail("x"),
                error: None,
            },
        ],
    };
    assert_eq!(report.pass_rate(), 0.5);
    let failing: Vec<&str> = report.failures().map(|c| c.id.as_str()).collect();
    assert_eq!(failing, vec!["b"]);
}

#[tokio::test]
async fn dataset_runner_with_json_scorer_scores_mismatch() {
    let ds = Dataset::new("j").with_case(EvalCase::new("c", "x".to_string(), json!({"a": 1})));
    let report = DatasetRunner::new(JsonEqScorer::<serde_json::Value>::new())
        .run(&Fixed, &ds)
        .await
        .unwrap();
    assert_eq!(report.cases.len(), 1);
    assert_eq!(report.cases[0].id, "c");
    assert_eq!(report.cases[0].error, None);
    assert_eq!(
        report.cases[0].score,
        Score::fail("json mismatch: expected={\"a\":1}, actual={\"a\":2}")
    );
    assert_eq!(report.pass_rate(), 0.0);
}

#[tokio::test]
async fn dataset_runner_scores_ok_and_err_and_empty() {
    // Ok result: scored by the scorer, no error text.
    let ok_ds =
        Dataset::new("ok").with_case(EvalCase::new("y", "same".to_string(), "same".to_string()));
    let ok = DatasetRunner::new(ExactMatchScorer::<String>::new())
        .run(&Echo, &ok_ds)
        .await
        .unwrap();
    assert_eq!(ok.cases[0].score, Score::pass());
    assert_eq!(ok.cases[0].error, None);

    // Err result: stock reason and the exact error text.
    let err_ds =
        Dataset::new("err").with_case(EvalCase::new("z", "in".to_string(), "out".to_string()));
    let err = DatasetRunner::new(ExactMatchScorer::<String>::new())
        .run(&Boom, &err_ds)
        .await
        .unwrap();
    assert_eq!(err.cases[0].score, Score::fail("eval returned Err"));
    assert_eq!(
        err.cases[0].error,
        Some("Configuration error: boom".to_string())
    );

    // Empty dataset: typed error with the exact text.
    let empty: Dataset<String, String> = Dataset::new("empty");
    let r = DatasetRunner::new(ExactMatchScorer::<String>::new())
        .run(&Echo, &empty)
        .await;
    let Err(AgentError::ConfigError(m)) = r else {
        panic!("expected ConfigError");
    };
    assert_eq!(m, "dataset has no cases — nothing to evaluate");
}

#[tokio::test]
async fn event_bus_default_is_empty_bus() {
    let bus: EventBus<AgentEvent> = EventBus::default();
    assert_eq!(bus.subscriber_count(), 0);
    assert_eq!(bus.emit(AgentEvent::run_started("m")).unwrap(), 0);

    let mut s = bus.subscribe();
    assert_eq!(bus.subscriber_count(), 1);
    assert_eq!(bus.emit(AgentEvent::run_started("m")).unwrap(), 1);
    match s.recv().await.unwrap() {
        AgentEvent::RunStarted {
            model,
            timestamp_ms,
        } => {
            assert_eq!(model, "m");
            assert!(timestamp_ms > 0);
        }
        other => panic!("unexpected event: {other:?}"),
    }
}

#[tokio::test]
async fn event_subscriber_try_drain_returns_buffered_events_in_order() {
    let bus: EventBus<AgentEvent> = EventBus::new();
    let mut s = bus.subscribe();
    bus.emit(AgentEvent::LlmCallStarted {
        turn: 1,
        message_count: 2,
    })
    .unwrap();
    bus.emit(AgentEvent::RunCompleted {
        turns_used: 1,
        revisions: 0,
    })
    .unwrap();

    assert_eq!(
        s.try_drain(),
        vec![
            AgentEvent::LlmCallStarted {
                turn: 1,
                message_count: 2,
            },
            AgentEvent::RunCompleted {
                turns_used: 1,
                revisions: 0,
            },
        ]
    );
    assert!(s.try_drain().is_empty());
}

#[tokio::test]
async fn event_bus_zero_capacity_is_coerced_to_one() {
    let bus: EventBus<AgentEvent> = EventBus::with_capacity(0);
    let mut s = bus.subscribe();
    let event = AgentEvent::LlmCallCompleted {
        turn: 1,
        tool_calls: 0,
    };
    bus.emit(event.clone()).unwrap();
    assert_eq!(s.recv().await.unwrap(), event);
}
