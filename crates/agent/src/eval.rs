//! Eval trait + dataset runner.
//!
//! Deterministic testing harness for any async "system under test"
//! shaped like `Input -> Output`. A typical use is wiring an
//! [`Agent`](crate::Agent) (or a `Step`/`Graph`) behind the [`Eval`]
//! trait, then running it across a labelled [`Dataset`]; the runner
//! captures each case's actual output, scores it against the
//! ground-truth label, and produces a typed [`EvalReport`].
//!
//! Scoring is pluggable through the [`Scorer`] trait. Two built-in
//! scorers ship in this slice:
//!
//! * [`ExactMatchScorer`] — `==` between expected and actual.
//! * [`JsonEqScorer`]    — `Output: Serialize` round-tripped through
//!   `serde_json::Value` then compared, useful
//!   for typed structured outputs where field
//!   order shouldn't matter.

// HANDWRITE-BEGIN reason: no rust-runtime generator for an eval
// harness yet. Same Epic-3 gap as the rest of agentkit-core.

use std::marker::PhantomData;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::{AgentError, AgentResult};

/// System under evaluation. Implementors are typed to a single
/// `Input`/`Output` shape so the runner can drive them deterministically.
#[async_trait]
pub trait Eval<Input, Output>: Send + Sync
where
    Input: Send + 'static,
    Output: Send + 'static,
{
    /// Drive the system once with `input`. The runner captures the
    /// result (Ok or Err) and records it on the report — a single case
    /// failing does not abort the whole run.
    async fn run(&self, input: Input) -> AgentResult<Output>;
}

/// A single labelled input/expected pair.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct EvalCase<Input, Output> {
    /// Stable identifier — used for filtering, retries, and report
    /// rows. Caller's responsibility to keep unique within a dataset.
    pub id: String,
    /// Input that the eval gets.
    pub input: Input,
    /// Output that the scorer compares with the actual output.
    pub expected: Output,
}

impl<Input, Output> EvalCase<Input, Output> {
    /// Create a case from an identifier, an input and the expected output.
    pub fn new(id: impl Into<String>, input: Input, expected: Output) -> Self {
        Self {
            id: id.into(),
            input,
            expected,
        }
    }
}

/// Labelled collection of [`EvalCase`]s. Pure data — the runner does
/// the work.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct Dataset<Input, Output> {
    /// Name of the dataset.
    pub name: String,
    /// Cases of the dataset, in run order.
    pub cases: Vec<EvalCase<Input, Output>>,
}

impl<Input, Output> Dataset<Input, Output> {
    /// Create an empty dataset with the given name.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::eval::{Dataset, EvalCase};
    ///
    /// let dataset = Dataset::new("greetings")
    ///     .with_case(EvalCase::new("c1", "hi".to_string(), "hello".to_string()));
    /// assert_eq!(dataset.len(), 1);
    /// assert!(!dataset.is_empty());
    /// ```
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            cases: Vec::new(),
        }
    }

    /// Add a case at the end and return the dataset.
    pub fn with_case(mut self, case: EvalCase<Input, Output>) -> Self {
        self.cases.push(case);
        self
    }

    /// Add a case at the end.
    pub fn push(&mut self, case: EvalCase<Input, Output>) {
        self.cases.push(case);
    }

    /// Return the number of cases.
    pub fn len(&self) -> usize {
        self.cases.len()
    }

    /// Return `true` when the dataset has no case.
    pub fn is_empty(&self) -> bool {
        self.cases.is_empty()
    }
}

/// Normalised score in `0.0..=1.0` plus an optional human-readable
/// reason. `1.0` is a perfect match; `0.0` is a complete miss.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct Score {
    /// Score between 0.0 (fail) and 1.0 (pass).
    pub value: f32,
    /// Reason for the score. `None` for a pass.
    pub reason: Option<String>,
}

impl Score {
    /// Create a score of 1.0 with no reason.
    pub fn pass() -> Self {
        Self {
            value: 1.0,
            reason: None,
        }
    }
    /// Create a score of 0.0 with the given reason.
    pub fn fail(reason: impl Into<String>) -> Self {
        Self {
            value: 0.0,
            reason: Some(reason.into()),
        }
    }
    /// Create a score with the given reason. The value is clamped to the range 0.0 to 1.0.
    /// A NaN value becomes 0.0.
    pub fn partial(value: f32, reason: impl Into<String>) -> Self {
        Self {
            // `f32::max` returns the other value when one is NaN, so NaN becomes 0.0.
            value: value.max(0.0).clamp(0.0, 1.0),
            reason: Some(reason.into()),
        }
    }
}

/// Strategy for grading a single case's output against its expected
/// label.
pub trait Scorer<Output>: Send + Sync {
    /// Compare the `expected` output with the `actual` output and return a [`Score`].
    fn score(&self, expected: &Output, actual: &Output) -> Score;
}

/// Default scorer: `==`. Requires `Output: PartialEq`.
pub struct ExactMatchScorer<Output> {
    _marker: PhantomData<fn() -> Output>,
}

impl<Output> ExactMatchScorer<Output> {
    /// Create the scorer.
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<Output> Default for ExactMatchScorer<Output> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Output> Scorer<Output> for ExactMatchScorer<Output>
where
    Output: PartialEq + std::fmt::Debug + Send + Sync,
{
    fn score(&self, expected: &Output, actual: &Output) -> Score {
        if expected == actual {
            Score::pass()
        } else {
            Score::fail(format!("expected {expected:?}, got {actual:?}"))
        }
    }
}

/// Scorer for structured outputs: `serde_json::Value` equality after
/// a round-trip. Field order is therefore irrelevant.
pub struct JsonEqScorer<Output> {
    _marker: PhantomData<fn() -> Output>,
}

impl<Output> JsonEqScorer<Output> {
    /// Create the scorer.
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<Output> Default for JsonEqScorer<Output> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Output> Scorer<Output> for JsonEqScorer<Output>
where
    Output: Serialize + Send + Sync,
{
    fn score(&self, expected: &Output, actual: &Output) -> Score {
        let e = match serde_json::to_value(expected) {
            Ok(v) => v,
            Err(e) => return Score::fail(format!("serialize expected: {e}")),
        };
        let a = match serde_json::to_value(actual) {
            Ok(v) => v,
            Err(e) => return Score::fail(format!("serialize actual: {e}")),
        };
        if e == a {
            Score::pass()
        } else {
            Score::fail(format!("json mismatch: expected={e}, actual={a}"))
        }
    }
}

/// One row in the [`EvalReport`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct EvalCaseResult {
    /// Identifier of the case.
    pub id: String,
    /// Score of the case.
    pub score: Score,
    /// Error message when the system under test returned `Err`. When
    /// set, `score` is forced to `0.0` with a stock reason.
    pub error: Option<String>,
}

impl EvalCaseResult {
    /// Create a result for the case `id` with a score and no error.
    pub fn new(id: impl Into<String>, score: Score) -> Self {
        Self {
            id: id.into(),
            score,
            error: None,
        }
    }

    /// Set the error message of a case that returned `Err`.
    pub fn with_error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }
}

/// Aggregate result of running a [`Dataset`] through an [`Eval`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub struct EvalReport {
    /// Name of the dataset that the report covers.
    pub dataset: String,
    /// Results of the cases, in run order.
    pub cases: Vec<EvalCaseResult>,
}

impl EvalReport {
    /// Create a report for the dataset `dataset` with the case results in run order.
    pub fn new(dataset: impl Into<String>, cases: Vec<EvalCaseResult>) -> Self {
        Self {
            dataset: dataset.into(),
            cases,
        }
    }

    /// Return the mean score of all cases.
    ///
    /// Return 0.0 when the report has no case.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::eval::{EvalCaseResult, EvalReport, Score};
    ///
    /// let report = EvalReport::new(
    ///     "d",
    ///     vec![
    ///         EvalCaseResult::new("a", Score::pass()),
    ///         EvalCaseResult::new("b", Score::fail("no")),
    ///     ],
    /// );
    /// assert_eq!(report.pass_rate(), 0.5);
    /// assert_eq!(report.failures().count(), 1);
    /// ```
    pub fn pass_rate(&self) -> f32 {
        if self.cases.is_empty() {
            return 0.0;
        }
        // `f32::max` maps a NaN value to 0.0.
        // `f64`: an `f32` sum loses digits with many cases.
        let values = self.cases.iter().map(|c| f64::from(c.score.value.max(0.0)));
        (values.sum::<f64>() / self.cases.len() as f64) as f32
    }

    /// Iterate over the cases whose score is below 1.0.
    /// A NaN score counts as a failure.
    pub fn failures(&self) -> impl Iterator<Item = &EvalCaseResult> {
        self.cases
            .iter()
            .filter(|c| c.score.value.is_nan() || c.score.value < 1.0)
    }
}

/// Driver that runs an [`Eval`] across a [`Dataset`] and scores each
/// case with the provided [`Scorer`]. Cases run sequentially in this
/// slice; the runner has no parallel fan-out.
pub struct DatasetRunner<S> {
    scorer: S,
}

impl<S> DatasetRunner<S> {
    /// Create a runner that scores each case with `scorer`.
    pub fn new(scorer: S) -> Self {
        Self { scorer }
    }
}

impl<S> DatasetRunner<S> {
    /// Run `eval` on every case of `dataset` in order and score the outputs.
    ///
    /// An eval that returns an error for one case does not stop the run.
    /// That case gets a score of 0.0 and the error text.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::ConfigError`] when the dataset has no case.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::eval::{Dataset, DatasetRunner, Eval, EvalCase, ExactMatchScorer};
    /// use agent::AgentResult;
    /// use async_trait::async_trait;
    ///
    /// struct Upper;
    ///
    /// #[async_trait]
    /// impl Eval<String, String> for Upper {
    ///     async fn run(&self, input: String) -> AgentResult<String> {
    ///         Ok(input.to_uppercase())
    ///     }
    /// }
    ///
    /// let dataset = Dataset::new("upper")
    ///     .with_case(EvalCase::new("a", "x".to_string(), "X".to_string()))
    ///     .with_case(EvalCase::new("b", "y".to_string(), "Z".to_string()));
    /// let runner = DatasetRunner::new(ExactMatchScorer::new());
    /// let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    /// let report = rt.block_on(runner.run(&Upper, &dataset)).unwrap();
    /// assert_eq!(report.pass_rate(), 0.5);
    /// assert_eq!(report.failures().count(), 1);
    /// ```
    pub async fn run<E, Input, Output>(
        &self,
        eval: &E,
        dataset: &Dataset<Input, Output>,
    ) -> AgentResult<EvalReport>
    where
        E: Eval<Input, Output> + ?Sized,
        S: Scorer<Output>,
        Input: Clone + Send + 'static,
        Output: Send + 'static,
    {
        let mut cases = Vec::with_capacity(dataset.cases.len());
        for case in &dataset.cases {
            match eval.run(case.input.clone()).await {
                Ok(actual) => {
                    let score = self.scorer.score(&case.expected, &actual);
                    cases.push(EvalCaseResult {
                        id: case.id.clone(),
                        score,
                        error: None,
                    });
                }
                Err(e) => {
                    cases.push(EvalCaseResult {
                        id: case.id.clone(),
                        score: Score::fail("eval returned Err"),
                        error: Some(e.to_string()),
                    });
                }
            }
        }
        if cases.is_empty() {
            return Err(AgentError::ConfigError(
                "dataset has no cases — nothing to evaluate".into(),
            ));
        }
        Ok(EvalReport {
            dataset: dataset.name.clone(),
            cases,
        })
    }
}

// HANDWRITE-END

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct Echo;

    #[async_trait]
    impl Eval<String, String> for Echo {
        async fn run(&self, input: String) -> AgentResult<String> {
            Ok(input)
        }
    }

    #[test]
    fn partial_maps_nan_to_zero() {
        assert_eq!(Score::partial(f32::NAN, "x").value, 0.0);
    }

    #[test]
    fn nan_score_is_a_failure_and_pass_rate_is_finite() {
        let mut nan = Score::pass();
        nan.value = f32::NAN;
        let report = EvalReport::new(
            "d",
            vec![
                EvalCaseResult::new("a", Score::pass()),
                EvalCaseResult::new("b", nan),
            ],
        );
        assert_eq!(report.failures().count(), 1);
        assert_eq!(report.pass_rate(), 0.5);
    }

    #[tokio::test]
    async fn happy_path_all_cases_match() {
        let ds: Dataset<String, String> = Dataset::new("echo")
            .with_case(EvalCase::new("a", "hello".into(), "hello".into()))
            .with_case(EvalCase::new("b", "world".into(), "world".into()));

        let runner = DatasetRunner::new(ExactMatchScorer::<String>::new());
        let report = runner.run(&Echo, &ds).await.unwrap();

        assert_eq!(report.dataset, "echo");
        assert_eq!(report.cases.len(), 2);
        assert_eq!(report.pass_rate(), 1.0);
        assert!(report.failures().next().is_none());
    }

    #[tokio::test]
    async fn mismatch_is_recorded_as_zero_score_with_reason() {
        let ds: Dataset<String, String> = Dataset::new("echo")
            .with_case(EvalCase::new("ok", "x".into(), "x".into()))
            .with_case(EvalCase::new("bad", "x".into(), "y".into()));

        let runner = DatasetRunner::new(ExactMatchScorer::<String>::new());
        let report = runner.run(&Echo, &ds).await.unwrap();

        assert_eq!(report.pass_rate(), 0.5);
        let failures: Vec<_> = report.failures().collect();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].id, "bad");
        assert!(failures[0].score.reason.as_ref().unwrap().contains("\"x\""));
    }

    #[tokio::test]
    async fn err_from_eval_is_captured_per_case() {
        #[derive(Clone)]
        struct Boom;
        #[async_trait]
        impl Eval<u32, u32> for Boom {
            async fn run(&self, _: u32) -> AgentResult<u32> {
                Err(AgentError::LLMError("upstream is down".into()))
            }
        }
        let ds: Dataset<u32, u32> = Dataset::new("boom").with_case(EvalCase::new("only", 1, 1));
        let runner = DatasetRunner::new(ExactMatchScorer::<u32>::new());
        let report = runner.run(&Boom, &ds).await.unwrap();

        assert_eq!(report.cases.len(), 1);
        assert_eq!(report.cases[0].score.value, 0.0);
        assert_eq!(
            report.cases[0].error.as_deref().unwrap(),
            "LLM provider error: upstream is down"
        );
    }

    #[tokio::test]
    async fn empty_dataset_returns_typed_error() {
        let ds: Dataset<String, String> = Dataset::new("empty");
        let runner = DatasetRunner::new(ExactMatchScorer::<String>::new());
        let err = runner.run(&Echo, &ds).await.unwrap_err();
        assert!(matches!(err, AgentError::ConfigError(m) if m.contains("no cases")));
    }

    #[tokio::test]
    async fn json_eq_scorer_ignores_field_order() {
        #[derive(Clone, Serialize)]
        struct Out {
            a: u32,
            b: u32,
        }
        #[derive(Clone)]
        struct Mk;
        #[async_trait]
        impl Eval<(), Out> for Mk {
            async fn run(&self, _: ()) -> AgentResult<Out> {
                Ok(Out { a: 1, b: 2 })
            }
        }
        let ds: Dataset<(), Out> =
            Dataset::new("json").with_case(EvalCase::new("c1", (), Out { a: 1, b: 2 }));
        let runner = DatasetRunner::new(JsonEqScorer::<Out>::new());
        let report = runner.run(&Mk, &ds).await.unwrap();
        assert_eq!(report.pass_rate(), 1.0);
    }

    #[test]
    fn score_clamps_partial_into_unit_interval() {
        assert_eq!(Score::partial(-0.5, "x").value, 0.0);
        assert_eq!(Score::partial(1.5, "x").value, 1.0);
        assert_eq!(Score::partial(0.42, "x").value, 0.42);
    }
}
