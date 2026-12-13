//! `Agent<Deps, Output>` — generic typed agent runtime with a tool-dispatch
//! run loop.
//!
//! The agent is parameterised over a `Deps` bag (typed dependency
//! injection) and an `Output` type (typed structured result). One call to
//! `Agent::run(input)` drives the loop:
//!
//! 1. build the message list (system prompt + user input + accumulated tool
//!    turns)
//! 2. call the configured `LLMProvider`
//! 3. if the reply carries `tool_calls`, dispatch each handler with the
//!    shared `Deps` and append the result; loop back to step 2
//! 4. otherwise parse the reply as JSON, validate against `Output`'s schema,
//!    deserialize into `Output`, and return
//!
//! The validator-retry loop and structured-output coercion are
//! layered on top of this base. The agent also supports cancellation and an
//! overall timeout: set them on the builder and they bound one whole
//! run. `run_with_usage` returns the token usage summed over all LLM turns.

// HANDWRITE-BEGIN reason: codegen has no Rust generator for `changes`-section
// targets yet (the `cb gen-code` pipeline emits marker-only stubs for Rust
// modules). Once a `rust-runtime` section type + emitter lands that can
// reproduce this struct + impl from the lifecycle/dependency/test-plan
// graphs, let the generator own the file. Until then this file is handwritten.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use serde::de::DeserializeOwned;
use tracing::{info_span, Instrument};

use crate::cancellation_timeout::{run_until_cancelled, CancellationToken};
use crate::error::{AgentError, AgentResult};
use crate::events::{AgentEvent, EventEmitter};
use crate::llm::{CompletionRequest, CompletionResponse, LLMProvider, ToolDefinition};
use crate::schema::Schema;
use crate::security::{approve_call, Approver};
use crate::tools::{Tool, ToolRegistry};
use crate::types::{Message, TokenUsage, ToolCall};

/// Boxed async handler returned by [`ToolSpec`] handlers. The handler is
/// invoked once per LLM `tool_call`, with the shared [`Deps`](Agent) bag and
/// the parsed JSON arguments.
pub type ToolHandlerFuture = Pin<Box<dyn Future<Output = AgentResult<serde_json::Value>> + Send>>;

/// Function-pointer handler over `Deps`. Built via [`ToolSpec::new`] from a
/// closure that receives the deps bag plus the JSON arguments.
pub type ToolHandler<Deps> =
    Arc<dyn Fn(Deps, serde_json::Value) -> ToolHandlerFuture + Send + Sync>;

/// Tool descriptor bundled with its handler — the unit the [`Agent`] builder
/// stores per registered tool.
#[non_exhaustive]
pub struct ToolSpec<Deps> {
    /// Tool name that the model uses in a tool call.
    pub name: String,
    /// Description that tells the model what the tool does.
    pub description: String,
    /// JSON Schema of the tool arguments.
    pub parameters: serde_json::Value,
    /// Async function that runs the tool.
    pub handler: ToolHandler<Deps>,
    /// When true, the agent asks its [`Approver`] before each call,
    /// and refuses the call when it has none. [`ToolSpec::new`] sets false;
    /// [`ToolSpec::from_tool`] copies [`Tool::requires_approval`].
    pub requires_approval: bool,
}

/// The assistant message that the revision loop sends back. Claude and Gemini
/// reject an empty assistant turn, so an empty reply becomes a short placeholder.
fn revised_reply_message(content: String) -> Message {
    if content.trim().is_empty() {
        Message::assistant("(empty reply)")
    } else {
        Message::assistant(content)
    }
}

impl<Deps> ToolSpec<Deps>
where
    Deps: Clone + Send + Sync + 'static,
{
    /// Build a tool spec from a closure. The closure receives a clone of the
    /// agent's `Deps` bag and the JSON-shaped tool arguments.
    pub fn new<F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
        handler: F,
    ) -> Self
    where
        F: Fn(Deps, serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = AgentResult<serde_json::Value>> + Send + 'static,
    {
        let handler: ToolHandler<Deps> = Arc::new(move |deps, args| {
            let fut = handler(deps, args);
            Box::pin(fut) as ToolHandlerFuture
        });
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
            handler,
            requires_approval: false,
        }
    }

    /// Set [`Self::name`].
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set [`Self::description`].
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Set [`Self::parameters`], the JSON Schema of the tool arguments.
    pub fn with_parameters(mut self, parameters: serde_json::Value) -> Self {
        self.parameters = parameters;
        self
    }

    /// Set [`Self::handler`] from a closure, as [`ToolSpec::new`] does.
    pub fn with_handler<F, Fut>(mut self, handler: F) -> Self
    where
        F: Fn(Deps, serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = AgentResult<serde_json::Value>> + Send + 'static,
    {
        self.handler = Arc::new(move |deps, args| {
            let fut = handler(deps, args);
            Box::pin(fut) as ToolHandlerFuture
        });
        self
    }

    /// Set whether each call of this tool needs approval.
    pub fn with_requires_approval(mut self, requires_approval: bool) -> Self {
        self.requires_approval = requires_approval;
        self
    }

    /// Build a tool spec from a [`Tool`]. The tool is described to the model
    /// with its own definition and executed with the call arguments; it does
    /// not use the `Deps` bag. Missing required arguments fail with
    /// `AgentError::InvalidArguments` before `execute`.
    ///
    /// The argument schema is [`Tool::input_schema`] when it is `Some`, and
    /// the schema of the tool's [`ToolDefinition`] otherwise.
    pub fn from_tool(tool: Arc<dyn Tool>) -> Self {
        let definition = tool.definition();
        let requires_approval = tool.requires_approval();
        let parameters = tool
            .input_schema()
            .unwrap_or_else(|| definition.to_json_schema());
        ToolSpec::new(
            definition.name.clone(),
            definition.description.clone(),
            parameters,
            move |_deps: Deps, args: serde_json::Value| {
                let tool = tool.clone();
                async move {
                    tool.validate_arguments(&args)?;
                    tool.execute(args).await
                }
            },
        )
        .with_requires_approval(requires_approval)
    }
}

/// Closure type for dynamic system prompts. The closure is invoked
/// once at the start of `run` with a borrow of the agent's `Deps` bag, so
/// callers can interpolate per-instance configuration (user id, locale, …)
/// into the system message.
pub type SystemPromptFn<Deps> = Arc<dyn Fn(&Deps) -> String + Send + Sync + 'static>;

enum SystemPrompt<Deps> {
    Static(String),
    Dynamic(SystemPromptFn<Deps>),
}

/// Typed agent runtime — generic over a dependency bag and a structured
/// output type. Construct via [`Agent::builder`].
pub struct Agent<Deps, Output> {
    provider: Arc<dyn LLMProvider>,
    model: String,
    system_prompt: Option<SystemPrompt<Deps>>,
    deps: Deps,
    tools: HashMap<String, ToolSpec<Deps>>,
    output_schema: Option<Schema>,
    max_turns: u32,
    max_revisions: u32,
    events: Option<EventEmitter<AgentEvent>>,
    timeout: Option<Duration>,
    cancellation: Option<CancellationToken>,
    approver: Option<Arc<dyn Approver>>,
    _output: std::marker::PhantomData<fn() -> Output>,
}

/// Builder for [`Agent`].
pub struct AgentBuilder<Deps, Output> {
    provider: Option<Arc<dyn LLMProvider>>,
    model: Option<String>,
    system_prompt: Option<SystemPrompt<Deps>>,
    deps: Option<Deps>,
    tools: HashMap<String, ToolSpec<Deps>>,
    output_schema: Option<Schema>,
    max_turns: u32,
    max_revisions: u32,
    events: Option<EventEmitter<AgentEvent>>,
    timeout: Option<Duration>,
    cancellation: Option<CancellationToken>,
    approver: Option<Arc<dyn Approver>>,
    duplicate_tools: Vec<String>,
    _output: std::marker::PhantomData<fn() -> Output>,
}

impl<Deps, Output> Default for AgentBuilder<Deps, Output> {
    fn default() -> Self {
        Self {
            provider: None,
            model: None,
            system_prompt: None,
            deps: None,
            tools: HashMap::new(),
            output_schema: None,
            max_turns: 10,
            max_revisions: 2,
            events: None,
            timeout: None,
            cancellation: None,
            approver: None,
            duplicate_tools: Vec::new(),
            _output: std::marker::PhantomData,
        }
    }
}

/// What a run has done so far. It stays when a limit drops the run.
#[derive(Default)]
struct RunProgress {
    started: bool,
    turns_used: u32,
    revisions: u32,
    usage: TokenUsage,
}

impl RunProgress {
    /// Records the outcome in the span of the run and gives the last event. A
    /// run that did not start has no event.
    fn end(&self, span: &tracing::Span, error: Option<&AgentError>) -> Option<AgentEvent> {
        let (turns_used, revisions) = (self.turns_used, self.revisions);
        span.record("turns_used", turns_used);
        span.record("revisions", revisions);
        match error {
            None => {
                span.record("outcome", "ok");
                Some(AgentEvent::RunCompleted {
                    turns_used,
                    revisions,
                })
            }
            Some(e) => {
                // The text of the error can hold an argument or a reply, so the span gets
                // only the kind. The event and the caller get the text.
                span.record("outcome", e.kind());
                self.started.then(|| AgentEvent::RunFailed {
                    turns_used,
                    revisions,
                    error: e.to_string(),
                })
            }
        }
    }
}

impl<Deps, Output> Agent<Deps, Output>
where
    Deps: Clone + Send + Sync + 'static,
    Output: DeserializeOwned + Send + 'static,
{
    /// Start an [`AgentBuilder`] with default limits.
    ///
    /// The defaults are 10 turns, 2 revisions, no timeout and no cancellation token.
    /// Set the provider, the model and the deps before you call
    /// [`build`](AgentBuilder::build).
    pub fn builder() -> AgentBuilder<Deps, Output> {
        AgentBuilder::default()
    }

    /// Drive the run loop for a single user turn. Returns the typed
    /// `Output` on success, or a `AgentError` on the first hard failure
    /// (max turns reached, max revisions reached, LLM error).
    ///
    /// A tool error is not a hard failure. The agent emits
    /// [`AgentEvent::ToolCallFailed`] and sends the error to the model as the
    /// tool result, so the model can react to it.
    ///
    /// On validation failure, the agent feeds the error back to the LLM and
    /// asks for a corrected reply, up to [`max_revisions`](AgentBuilder::max_revisions)
    /// attempts (validator + retry-with-feedback).
    ///
    /// # Errors
    ///
    /// Returns the first hard failure: [`AgentError::MaxTurnsReached`],
    /// [`AgentError::MaxRevisionsExceeded`], [`AgentError::Timeout`],
    /// [`AgentError::Cancelled`], or an error from the provider.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use agent::llm::{
    ///     CompletionRequest, CompletionResponse, LLMProvider, StreamResponse,
    /// };
    /// use agent::{Agent, AgentError, AgentResult};
    /// use async_trait::async_trait;
    ///
    /// struct Canned;
    ///
    /// #[async_trait]
    /// impl LLMProvider for Canned {
    ///     fn provider_name(&self) -> &str {
    ///         "canned"
    ///     }
    ///     fn supported_models(&self) -> Vec<String> {
    ///         vec!["m".to_string()]
    ///     }
    ///     async fn complete(&self, _r: CompletionRequest) -> AgentResult<CompletionResponse> {
    ///         Ok(CompletionResponse::new("hello", "m"))
    ///     }
    ///     async fn complete_stream(&self, _r: CompletionRequest) -> AgentResult<StreamResponse> {
    ///         Err(AgentError::NotSupported("stream".to_string()))
    ///     }
    /// }
    ///
    /// let agent: Agent<(), String> = Agent::builder()
    ///     .provider(Arc::new(Canned))
    ///     .model("m")
    ///     .deps(())
    ///     .build()
    ///     .unwrap();
    /// let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    /// let reply = rt.block_on(agent.run("Say hello")).unwrap();
    /// assert_eq!(reply, "hello");
    /// ```
    ///
    /// Without an output schema, a reply that is valid JSON for `Output` is
    /// read as JSON. So a `String` agent gets `hi` for the reply `"hi"`, with
    /// its quotes, and each other text as it is.
    ///
    /// A text reply that the token limit of the model cut is not an error: `run` returns the
    /// part that came. Call [`LLMProvider::complete`] and read `finish_reason` to see a cut.
    /// With an output schema, a cut bare number and a cut reply of the schema tool of
    /// [`ClaudeProvider`](crate::ClaudeProvider) give [`AgentError::MalformedLLMResponse`].
    pub async fn run(&self, input: impl Into<String>) -> AgentResult<Output> {
        self.run_with_usage(input).await.map(|(out, _usage)| out)
    }

    /// Like [`run`](Self::run), but also returns the token usage summed over
    /// all LLM turns of the run (a tool-call turn plus the final turn, and any
    /// validator-feedback turns). On error the usage is dropped.
    pub async fn run_with_usage(
        &self,
        input: impl Into<String>,
    ) -> AgentResult<(Output, TokenUsage)> {
        // A span reads its fields only when a subscriber listens. Compute them outside, so that
        // the same code runs with and without one.
        let tools = self.tools.len();
        let span = info_span!(
            "agent.run",
            agent.model = %self.model,
            agent.tools = tools,
            agent.max_turns = self.max_turns,
            agent.max_revisions = self.max_revisions,
            turns_used = tracing::field::Empty,
            revisions = tracing::field::Empty,
            outcome = tracing::field::Empty,
        );
        let mut progress = RunProgress::default();
        let result = self
            .with_limits(self.run_inner(input.into(), &mut progress))
            .instrument(span.clone())
            .await;

        // A cancel or a timeout drops `run_inner`, so the end of the run is
        // reported here.
        if let Some(event) = progress.end(&span, result.as_ref().err()) {
            self.emit(event);
        }
        result.map(|out| (out, progress.usage))
    }

    /// Bound a whole run by the configured cancellation token and timeout.
    /// Dropping the run future cancels any pending LLM or tool call.
    async fn with_limits<T>(&self, fut: impl Future<Output = AgentResult<T>>) -> AgentResult<T> {
        if let Some(token) = &self.cancellation {
            if token.is_cancelled() {
                return Err(AgentError::Cancelled);
            }
        }
        let limited = async {
            match self.timeout {
                Some(d) => match tokio::time::timeout(d, fut).await {
                    Ok(r) => r,
                    Err(_) => Err(AgentError::Timeout(
                        crate::cancellation_timeout::timeout_secs(d),
                    )),
                },
                None => fut.await,
            }
        };
        match &self.cancellation {
            Some(token) => run_until_cancelled(limited, token).await?,
            None => limited.await,
        }
    }

    fn emit(&self, event: AgentEvent) {
        if let Some(bus) = &self.events {
            let _ = bus.emit(event);
        }
    }

    async fn run_inner(&self, input: String, progress: &mut RunProgress) -> AgentResult<Output> {
        progress.started = true;
        self.emit(AgentEvent::run_started(self.model.clone()));
        let mut messages: Vec<Message> = Vec::new();
        if let Some(prompt) = &self.system_prompt {
            let rendered = match prompt {
                SystemPrompt::Static(s) => s.clone(),
                SystemPrompt::Dynamic(f) => f(&self.deps),
            };
            messages.push(Message::system(rendered));
        }
        messages.push(Message::user(input));

        loop {
            // Tool-dispatch loop: keep calling the LLM until it returns a
            // reply with no tool_calls. `turns_used` is cumulative across
            // revision rounds — total LLM calls are bounded by max_turns.
            let content = loop {
                if progress.turns_used >= self.max_turns {
                    return Err(AgentError::MaxTurnsReached(self.max_turns));
                }
                progress.turns_used += 1;

                self.emit(AgentEvent::LlmCallStarted {
                    turn: progress.turns_used,
                    message_count: messages.len(),
                });
                let response = self.call_llm(&messages).await?;
                progress.usage.add(&response.usage);
                let tool_calls = response.tool_calls.clone().unwrap_or_default();
                self.emit(AgentEvent::LlmCallCompleted {
                    turn: progress.turns_used,
                    tool_calls: tool_calls.len(),
                });
                if tool_calls.is_empty() {
                    if self.output_schema.is_some()
                        && serde_json::from_str(&response.content).is_ok_and(|value| {
                            crate::structured::is_cut(&value, &response.finish_reason, false)
                        })
                    {
                        return Err(AgentError::MalformedLLMResponse(
                            crate::structured::CUT_REPLY.into(),
                        ));
                    }
                    break response.content;
                }

                // A reply that the token limit cut can hold half a call, for
                // example half of a file to write. Do not run it.
                if response.finish_reason == "length" {
                    return Err(AgentError::MalformedLLMResponse(
                        "the token limit cut the reply in a tool call".into(),
                    ));
                }

                messages.push(
                    Message::assistant(response.content.clone())
                        .with_tool_calls(tool_calls.clone()),
                );
                for call in tool_calls {
                    self.emit(AgentEvent::ToolCallStarted {
                        tool: call.name.clone(),
                        call_id: call.id.clone(),
                    });
                    let output = match self.dispatch_tool(&call).await {
                        Ok(v) => {
                            self.emit(AgentEvent::ToolCallCompleted {
                                tool: call.name.clone(),
                                call_id: call.id.clone(),
                            });
                            v
                        }
                        Err(e) => {
                            self.emit(AgentEvent::ToolCallFailed {
                                tool: call.name.clone(),
                                call_id: call.id.clone(),
                                error: e.to_string(),
                            });
                            // The model sees the error as the tool result and can react to it.
                            serde_json::json!({ "error": e.to_string() })
                        }
                    };
                    // `Value::to_string` cannot fail, so no error arm is needed.
                    let serialized = output.to_string();
                    messages.push(Message::tool(call.id.clone(), serialized));
                }
            };

            match self.finalize(&content) {
                Ok(out) => return Ok(out),
                // `finalize` fails only with ValidationFailed or
                // MalformedLLMResponse, so every error here is bounced back
                // to the LLM through the revision loop.
                Err(err) => {
                    // max_revisions = 0 means "no retry budget" — surface the
                    // original error instead of a synthetic budget-exceeded.
                    if self.max_revisions == 0 {
                        self.emit(AgentEvent::ValidationFailed {
                            revision: progress.revisions,
                            error: err.to_string(),
                        });
                        return Err(err);
                    }
                    if progress.revisions >= self.max_revisions {
                        return Err(AgentError::MaxRevisionsExceeded(self.max_revisions));
                    }
                    self.emit(AgentEvent::ValidationFailed {
                        revision: progress.revisions,
                        error: err.to_string(),
                    });
                    progress.revisions += 1;
                    let feedback = format!(
                        "Your previous reply could not be used: {err}. Reply with JSON that matches the response schema exactly — no prose, no code fences."
                    );
                    messages.push(revised_reply_message(content));
                    messages.push(Message::user(feedback));
                }
            }
        }
    }

    async fn call_llm(&self, messages: &[Message]) -> AgentResult<CompletionResponse> {
        let (message_count, tool_count) = (messages.len(), self.tools.len());
        let span = info_span!(
            "llm.call",
            llm.model = %self.model,
            llm.message_count = message_count,
            llm.tool_count = tool_count,
        );
        async move {
            let mut request = CompletionRequest::new(messages.to_vec(), self.model.clone());

            if !self.tools.is_empty() {
                let mut defs: Vec<ToolDefinition> = self
                    .tools
                    .values()
                    .map(|t| ToolDefinition {
                        name: t.name.clone(),
                        description: t.description.clone(),
                        parameters: t.parameters.clone(),
                    })
                    .collect();
                // A fixed order keeps the prompt cache of the provider valid.
                defs.sort_by(|a, b| a.name.cmp(&b.name));
                request = request.with_tools(defs);
            }

            if let Some(schema) = &self.output_schema {
                request = request.with_response_schema(schema.to_json_schema());
            }

            self.provider.complete(request).await
        }
        .instrument(span)
        .await
    }

    async fn dispatch_tool(&self, call: &ToolCall) -> AgentResult<serde_json::Value> {
        let span = info_span!(
            "tool.call",
            tool.name = %call.name,
            tool.call_id = %call.id,
        );
        async move {
            let tool = self
                .tools
                .get(&call.name)
                .ok_or_else(|| AgentError::ToolNotFound(call.name.clone()))?;
            let arguments = if tool.requires_approval {
                approve_call(
                    self.approver.as_deref(),
                    &call.name,
                    &tool.description,
                    call.arguments.clone(),
                )
                .await?
            } else {
                call.arguments.clone()
            };
            (tool.handler)(self.deps.clone(), arguments).await
        }
        .instrument(span)
        .await
    }

    /// Turn the final reply into `Output`.
    ///
    /// With an output schema the reply must be JSON that matches it; a bad
    /// reply goes to the revision loop. Without a schema, a reply that does
    /// not fit `Output` is also tried as a plain JSON string, so `Output =
    /// String` gets the text as it is.
    fn finalize(&self, raw: &str) -> AgentResult<Output> {
        if raw.trim().is_empty() {
            return Err(AgentError::MalformedLLMResponse(
                "empty final reply".to_string(),
            ));
        }

        let first = match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(value) => self.parse_reply(value),
            Err(e) => Err(AgentError::MalformedLLMResponse(format!(
                "final reply is not valid JSON: {e}"
            ))),
        };

        match first {
            Err(original) if self.output_schema.is_none() => {
                serde_json::from_value(serde_json::Value::String(raw.to_string()))
                    .map_err(|_| original)
            }
            other => other,
        }
    }

    fn parse_reply(&self, value: serde_json::Value) -> AgentResult<Output> {
        if let Some(schema) = &self.output_schema {
            schema
                .validate(&value)
                .map_err(|e| AgentError::ValidationFailed(e.to_string()))?;
        }

        serde_json::from_value(value).map_err(|e| {
            AgentError::ValidationFailed(format!(
                "structured output failed to deserialize into target type: {e}"
            ))
        })
    }
}

impl<Deps, Output> AgentBuilder<Deps, Output>
where
    Deps: Clone + Send + Sync + 'static,
    Output: DeserializeOwned + Send + 'static,
{
    /// Set the LLM provider. Required.
    pub fn provider(mut self, provider: Arc<dyn LLMProvider>) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Set the model name that the agent sends in each request. Required.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set a fixed system prompt. It replaces any previous static or dynamic prompt.
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(SystemPrompt::Static(prompt.into()));
        self
    }

    /// Dynamic system prompt — the closure runs once per `run` call with a
    /// borrow of the agent's `Deps` bag, so callers can interpolate
    /// per-instance state (user id, locale, …) into the system message.
    /// Replaces any previous static or dynamic prompt.
    pub fn system_prompt_fn<F>(mut self, f: F) -> Self
    where
        F: Fn(&Deps) -> String + Send + Sync + 'static,
    {
        self.system_prompt = Some(SystemPrompt::Dynamic(Arc::new(f)));
        self
    }

    /// Set the dependency bag. Each tool handler gets a clone of it. Required.
    pub fn deps(mut self, deps: Deps) -> Self {
        self.deps = Some(deps);
        self
    }

    /// Registers a tool. A second tool with the same name makes
    /// [`build`](Self::build) fail with [`AgentError::ConfigError`] (#596).
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::{AgentError, ToolSpec};
    /// use agent::Agent;
    /// use serde_json::json;
    ///
    /// let spec = ToolSpec::<()>::new(
    ///     "echo",
    ///     "Return the arguments",
    ///     json!({"type": "object"}),
    ///     |_deps, args| async move { Ok::<_, AgentError>(args) },
    /// );
    /// assert_eq!(spec.name, "echo");
    /// let _builder = Agent::<(), String>::builder().tool(spec);
    /// ```
    pub fn tool(mut self, spec: ToolSpec<Deps>) -> Self {
        if self.tools.contains_key(&spec.name) {
            self.duplicate_tools.push(spec.name.clone());
        }
        self.tools.insert(spec.name.clone(), spec);
        self
    }

    /// Add a [`Tool`]: the model is told about it and the agent runs it.
    pub fn tool_impl(self, tool: Arc<dyn Tool>) -> Self {
        self.tool(ToolSpec::from_tool(tool))
    }

    /// Add every tool of a [`ToolRegistry`], in name order.
    pub fn tool_registry(mut self, registry: &ToolRegistry) -> Self {
        for tool in registry.tools() {
            self = self.tool(ToolSpec::from_tool(tool));
        }
        self
    }

    /// Set the schema that the final reply must match.
    ///
    /// The agent sends the schema to the provider and validates the reply against it.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::{Agent, AgentSchema};
    /// use serde::Deserialize;
    ///
    /// #[derive(AgentSchema, Deserialize)]
    /// struct Weather {
    ///     city: String,
    ///     temp_c: i32,
    /// }
    ///
    /// let schema = Weather::schema();
    /// let json = schema.to_json_schema();
    /// assert_eq!(json["type"], "object");
    /// assert!(schema
    ///     .validate(&serde_json::json!({"city": "Taipei", "temp_c": 24}))
    ///     .is_ok());
    /// let _builder = Agent::<(), Weather>::builder().output_schema(schema);
    /// ```
    pub fn output_schema(mut self, schema: Schema) -> Self {
        self.output_schema = Some(schema);
        self
    }

    /// Set the limit of LLM calls in one run. The default is 10.
    pub fn max_turns(mut self, max_turns: u32) -> Self {
        self.max_turns = max_turns;
        self
    }

    /// Cap on validator-feedback rounds. When the LLM's final reply
    /// fails schema validation, the agent feeds the error back and asks for a
    /// corrected reply up to this many times before failing with
    /// `AgentError::MaxRevisionsExceeded`. Default: 2.
    pub fn max_revisions(mut self, max_revisions: u32) -> Self {
        self.max_revisions = max_revisions;
        self
    }

    /// Attach a typed event bus. Every state change during
    /// `Agent::run` is published to the bus; subscribers receive
    /// [`AgentEvent`]s through their own queues. Publishing is
    /// fire-and-forget — if no subscriber is listening the events are
    /// dropped without error.
    pub fn events(mut self, bus: EventEmitter<AgentEvent>) -> Self {
        self.events = Some(bus);
        self
    }

    /// Overall time limit for one `run`. When it expires the run returns
    /// `AgentError::Timeout`. Default: no limit.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Cancellation token for one `run`. When it is cancelled the run returns
    /// `AgentError::Cancelled`, also while an LLM or tool call is pending.
    /// Default: none.
    pub fn cancellation_token(mut self, token: CancellationToken) -> Self {
        self.cancellation = Some(token);
        self
    }

    /// Set the [`Approver`] that decides on tools that need approval
    /// ([`ToolSpec::requires_approval`]). Without one, the agent refuses each
    /// such call with [`AgentError::ApprovalRequired`], and the model gets the
    /// error as the tool result. Default: none.
    pub fn approver(mut self, approver: Arc<dyn Approver>) -> Self {
        self.approver = Some(approver);
        self
    }

    /// Build the [`Agent`].
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::ConfigError`] when the provider, the model or the deps
    /// are not set, or when two tools have the same name.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::{Agent, AgentError};
    ///
    /// let result = Agent::<(), String>::builder().build();
    /// assert!(matches!(result, Err(AgentError::ConfigError(_))));
    /// ```
    pub fn build(self) -> AgentResult<Agent<Deps, Output>> {
        if !self.duplicate_tools.is_empty() {
            return Err(AgentError::ConfigError(format!(
                "Agent: tool registered twice: {}",
                self.duplicate_tools.join(", ")
            )));
        }
        Ok(Agent {
            provider: self
                .provider
                .ok_or_else(|| AgentError::ConfigError("Agent: provider missing".into()))?,
            model: self
                .model
                .ok_or_else(|| AgentError::ConfigError("Agent: model missing".into()))?,
            system_prompt: self.system_prompt,
            deps: self
                .deps
                .ok_or_else(|| AgentError::ConfigError("Agent: deps missing".into()))?,
            tools: self.tools,
            output_schema: self.output_schema,
            max_turns: self.max_turns,
            max_revisions: self.max_revisions,
            events: self.events,
            timeout: self.timeout,
            cancellation: self.cancellation,
            approver: self.approver,
            _output: std::marker::PhantomData,
        })
    }
}

// HANDWRITE-END

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revised_reply_message_replaces_an_empty_reply() {
        assert_eq!(revised_reply_message(" \n".into()).content, "(empty reply)");
        assert_eq!(revised_reply_message("text".into()).content, "text");
    }

    use crate::llm::StreamResponse;
    use crate::types::{TokenUsage, ToolCall};
    use async_trait::async_trait;
    use serde::Deserialize;
    use std::sync::Mutex;

    #[derive(Clone)]
    struct ScriptedProvider {
        replies: Arc<Mutex<Vec<CompletionResponse>>>,
    }

    impl ScriptedProvider {
        fn new(replies: Vec<CompletionResponse>) -> Self {
            Self {
                replies: Arc::new(Mutex::new(replies)),
            }
        }
    }

    #[async_trait]
    impl LLMProvider for ScriptedProvider {
        fn provider_name(&self) -> &str {
            "scripted"
        }
        fn supported_models(&self) -> Vec<String> {
            vec!["test-model".into()]
        }
        async fn complete(&self, _req: CompletionRequest) -> AgentResult<CompletionResponse> {
            let mut q = self.replies.lock().unwrap();
            if q.is_empty() {
                return Err(AgentError::LLMError("no scripted reply left".into()));
            }
            Ok(q.remove(0))
        }
        async fn complete_stream(&self, _req: CompletionRequest) -> AgentResult<StreamResponse> {
            Err(AgentError::NotSupported("stream".into()))
        }
    }

    fn reply(content: &str) -> CompletionResponse {
        CompletionResponse {
            content: content.to_string(),
            tool_calls: None,
            finish_reason: "stop".into(),
            usage: TokenUsage::default(),
            model: "test-model".into(),
            metadata: Default::default(),
        }
    }

    fn reply_with_tool(name: &str, args: serde_json::Value, id: &str) -> CompletionResponse {
        CompletionResponse {
            content: String::new(),
            tool_calls: Some(vec![ToolCall {
                id: id.to_string(),
                name: name.to_string(),
                arguments: args,
                thought_signature: None,
            }]),
            finish_reason: "tool_use".into(),
            usage: TokenUsage::default(),
            model: "test-model".into(),
            metadata: Default::default(),
        }
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct WeatherReport {
        city: String,
        temp_c: i32,
    }

    fn weather_schema() -> Schema {
        Schema::object()
            .field("city", Schema::string())
            .field("temp_c", Schema::integer())
            .required(&["city", "temp_c"])
            .build()
    }

    #[tokio::test]
    async fn happy_path_direct_reply_matches_schema() {
        let provider = Arc::new(ScriptedProvider::new(vec![reply(
            r#"{"city":"Taipei","temp_c":24}"#,
        )]));

        let agent: Agent<(), WeatherReport> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(())
            .output_schema(weather_schema())
            .build()
            .unwrap();

        let out = agent.run("how's Taipei?").await.unwrap();
        assert_eq!(
            out,
            WeatherReport {
                city: "Taipei".into(),
                temp_c: 24
            }
        );
    }

    #[derive(Clone)]
    struct CounterDeps {
        seen: Arc<Mutex<Vec<String>>>,
    }

    #[tokio::test]
    async fn tool_call_path_deps_reachable_inside_handler() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            reply_with_tool(
                "lookup_city",
                serde_json::json!({"city": "Taipei"}),
                "call_1",
            ),
            reply(r#"{"city":"Taipei","temp_c":24}"#),
        ]));

        let deps = CounterDeps {
            seen: Arc::new(Mutex::new(Vec::new())),
        };

        let tool = ToolSpec::new(
            "lookup_city",
            "Look up a city",
            serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }),
            |deps: CounterDeps, args: serde_json::Value| async move {
                let city = args["city"].as_str().unwrap_or("").to_string();
                deps.seen.lock().unwrap().push(city.clone());
                Ok(serde_json::json!({"found": city}))
            },
        );

        let agent: Agent<CounterDeps, WeatherReport> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(deps.clone())
            .tool(tool)
            .output_schema(weather_schema())
            .build()
            .unwrap();

        let out = agent.run("weather?").await.unwrap();
        assert_eq!(out.city, "Taipei");
        assert_eq!(
            deps.seen.lock().unwrap().as_slice(),
            &["Taipei".to_string()]
        );
    }

    #[tokio::test]
    async fn validation_failure_returns_typed_error() {
        let provider = Arc::new(ScriptedProvider::new(vec![reply(
            r#"{"city":"Taipei","temp_c":"twenty-four"}"#,
        )]));

        let agent: Agent<(), WeatherReport> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(())
            .output_schema(weather_schema())
            .max_revisions(0) // disable retry loop so first failure surfaces
            .build()
            .unwrap();

        let err = agent.run("?").await.unwrap_err();
        assert!(
            err.to_string().starts_with("Validation failed: "),
            "expected ValidationFailed, got {err:?}"
        );
    }

    #[tokio::test]
    async fn dynamic_system_prompt_sees_deps_at_run_time() {
        // Provider that records the messages it received so we can assert
        // the rendered system prompt was interpolated from Deps.
        #[derive(Clone, Default)]
        struct Recorder(Arc<Mutex<Vec<Message>>>);
        #[async_trait]
        impl LLMProvider for Recorder {
            fn provider_name(&self) -> &str {
                "recorder"
            }
            fn supported_models(&self) -> Vec<String> {
                vec!["m".into()]
            }
            async fn complete(&self, req: CompletionRequest) -> AgentResult<CompletionResponse> {
                *self.0.lock().unwrap() = req.messages.clone();
                Ok(reply(r#"{"city":"X","temp_c":0}"#))
            }
            async fn complete_stream(&self, _r: CompletionRequest) -> AgentResult<StreamResponse> {
                Err(AgentError::NotSupported("stream".into()))
            }
        }

        #[derive(Clone)]
        struct UserDeps {
            user_id: String,
        }

        let recorder = Arc::new(Recorder::default());
        let agent: Agent<UserDeps, WeatherReport> = Agent::builder()
            .provider(recorder.clone())
            .model("m")
            .deps(UserDeps {
                user_id: "u42".into(),
            })
            .system_prompt_fn(|d: &UserDeps| format!("You are assisting user {}.", d.user_id))
            .output_schema(weather_schema())
            .build()
            .unwrap();

        agent.run("hi").await.unwrap();

        let msgs = recorder.0.lock().unwrap().clone();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, crate::types::Role::System);
        assert_eq!(msgs[0].content, "You are assisting user u42.");

        // The recorder's metadata and stream methods, called with exact values.
        assert_eq!(recorder.provider_name(), "recorder");
        assert_eq!(recorder.supported_models(), vec!["m".to_string()]);
        let stream = recorder.complete_stream(empty_request()).await;
        assert!(matches!(stream, Err(AgentError::NotSupported(ref m)) if m == "stream"));
    }

    /// A request with no messages, for calls to the test doubles.
    fn empty_request() -> CompletionRequest {
        serde_json::from_value(serde_json::json!({"messages": [], "model": "test-model"}))
            .expect("minimal request")
    }

    #[tokio::test]
    async fn test_doubles_report_metadata_and_refuse_streaming() {
        let scripted = ScriptedProvider::new(vec![]);
        assert_eq!(scripted.provider_name(), "scripted");
        assert_eq!(scripted.supported_models(), vec!["test-model".to_string()]);
        let stream = scripted.complete_stream(empty_request()).await;
        assert!(matches!(stream, Err(AgentError::NotSupported(ref m)) if m == "stream"));

        assert_eq!(SlowProvider.provider_name(), "slow");
        assert_eq!(
            SlowProvider.supported_models(),
            vec!["test-model".to_string()]
        );
        let stream = SlowProvider.complete_stream(empty_request()).await;
        assert!(matches!(stream, Err(AgentError::NotSupported(ref m)) if m == "stream"));
    }

    #[tokio::test]
    async fn validator_retry_recovers_after_one_bad_reply() {
        // First reply fails validation (temp_c is a string). Second reply
        // is well-formed → should succeed without surfacing the first error.
        let provider = Arc::new(ScriptedProvider::new(vec![
            reply(r#"{"city":"Taipei","temp_c":"twenty"}"#),
            reply(r#"{"city":"Taipei","temp_c":24}"#),
        ]));

        let agent: Agent<(), WeatherReport> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(())
            .output_schema(weather_schema())
            .max_revisions(2)
            .build()
            .unwrap();

        let out = agent.run("weather?").await.unwrap();
        assert_eq!(out.temp_c, 24);
    }

    #[tokio::test]
    async fn validator_retry_gives_up_after_max_revisions() {
        // Every reply fails validation — the loop should bail with
        // MaxRevisionsExceeded after exhausting the budget, not with the
        // last ValidationFailed (so callers can distinguish the two paths).
        let provider = Arc::new(ScriptedProvider::new(vec![
            reply(r#"{"city":"Taipei","temp_c":"a"}"#),
            reply(r#"{"city":"Taipei","temp_c":"b"}"#),
            reply(r#"{"city":"Taipei","temp_c":"c"}"#),
        ]));

        let agent: Agent<(), WeatherReport> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(())
            .output_schema(weather_schema())
            .max_revisions(2)
            .build()
            .unwrap();

        let err = agent.run("?").await.unwrap_err();
        assert_eq!(err.to_string(), "Maximum revisions exceeded: 2");
    }

    #[tokio::test]
    async fn max_turns_reached_when_tool_loop_does_not_settle() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            reply_with_tool("noop", serde_json::json!({}), "a"),
            reply_with_tool("noop", serde_json::json!({}), "b"),
            reply_with_tool("noop", serde_json::json!({}), "c"),
        ]));

        let tool = ToolSpec::new(
            "noop",
            "Noop tool",
            serde_json::json!({"type": "object", "properties": {}}),
            |_d: (), _a: serde_json::Value| async move { Ok(serde_json::json!({})) },
        );

        let agent: Agent<(), serde_json::Value> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(())
            .tool(tool)
            .max_turns(2)
            .build()
            .unwrap();

        let err = agent.run("loop").await.unwrap_err();
        assert_eq!(err.to_string(), "Maximum turns reached: 2");
    }

    /// Provider that answers only after a long sleep, so a timeout or a
    /// cancellation must cut the LLM call short.
    struct SlowProvider;

    #[async_trait]
    impl LLMProvider for SlowProvider {
        fn provider_name(&self) -> &str {
            "slow"
        }
        fn supported_models(&self) -> Vec<String> {
            vec!["test-model".into()]
        }
        async fn complete(&self, _req: CompletionRequest) -> AgentResult<CompletionResponse> {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            Ok(reply(r#"{"city":"Taipei","temp_c":24}"#))
        }
        async fn complete_stream(&self, _req: CompletionRequest) -> AgentResult<StreamResponse> {
            Err(AgentError::NotSupported("stream".into()))
        }
    }

    fn weather_agent(
        provider: Arc<dyn LLMProvider>,
        tool: Option<ToolSpec<CounterDeps>>,
    ) -> Agent<CounterDeps, WeatherReport> {
        let deps = CounterDeps {
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let mut builder = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(deps)
            .output_schema(weather_schema());
        if let Some(tool) = tool {
            builder = builder.tool(tool);
        }
        builder.build().unwrap()
    }

    fn lookup_tool() -> ToolSpec<CounterDeps> {
        ToolSpec::new(
            "lookup_city",
            "Look up a city",
            serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }),
            |deps: CounterDeps, args: serde_json::Value| async move {
                let city = args["city"].as_str().unwrap_or("").to_string();
                deps.seen.lock().unwrap().push(city.clone());
                Ok(serde_json::json!({"found": city}))
            },
        )
    }

    #[tokio::test]
    async fn run_with_usage_sums_two_turns() {
        let mut tool_turn = reply_with_tool(
            "lookup_city",
            serde_json::json!({"city": "Taipei"}),
            "call_1",
        );
        tool_turn.usage = TokenUsage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
        };
        let mut final_turn = reply(r#"{"city":"Taipei","temp_c":24}"#);
        final_turn.usage = TokenUsage {
            prompt_tokens: 20,
            completion_tokens: 7,
            total_tokens: 27,
        };
        let provider = Arc::new(ScriptedProvider::new(vec![tool_turn, final_turn]));
        let agent = weather_agent(provider, Some(lookup_tool()));

        let (out, usage) = agent.run_with_usage("weather?").await.unwrap();
        assert_eq!(out.city, "Taipei");
        assert_eq!(usage.prompt_tokens, 30);
        assert_eq!(usage.completion_tokens, 12);
        assert_eq!(usage.total_tokens, 42);
    }

    #[tokio::test]
    async fn run_still_returns_output_only() {
        let provider = Arc::new(ScriptedProvider::new(vec![reply(
            r#"{"city":"Taipei","temp_c":24}"#,
        )]));
        let agent = weather_agent(provider, None);

        let out = agent.run("how's Taipei?").await.unwrap();
        assert_eq!(
            out,
            WeatherReport {
                city: "Taipei".into(),
                temp_c: 24
            }
        );
    }

    #[tokio::test]
    async fn timeout_returns_timeout_error() {
        let agent: Agent<CounterDeps, WeatherReport> = {
            let deps = CounterDeps {
                seen: Arc::new(Mutex::new(Vec::new())),
            };
            Agent::builder()
                .provider(Arc::new(SlowProvider))
                .model("test-model")
                .deps(deps)
                .output_schema(weather_schema())
                .timeout(std::time::Duration::from_millis(50))
                .build()
                .unwrap()
        };

        // Outer guard: the run must end long before the provider's 5 s sleep.
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            agent.run("how's Taipei?"),
        )
        .await
        .expect("run must stop at the agent timeout, not wait for the provider");
        let err = result.unwrap_err();
        assert!(
            err.to_string().starts_with("Timeout after "),
            "expected Timeout, got {err:?}"
        );
    }

    #[tokio::test]
    async fn run_finishes_inside_timeout() {
        let provider = Arc::new(ScriptedProvider::new(vec![reply(
            r#"{"city":"Taipei","temp_c":24}"#,
        )]));
        let deps = CounterDeps {
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let agent: Agent<CounterDeps, WeatherReport> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(deps)
            .output_schema(weather_schema())
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();

        let out = agent.run("how's Taipei?").await.unwrap();
        assert_eq!(
            out,
            WeatherReport {
                city: "Taipei".into(),
                temp_c: 24
            }
        );
    }

    #[tokio::test]
    async fn cancelled_token_returns_cancelled() {
        let provider = Arc::new(ScriptedProvider::new(vec![reply(
            r#"{"city":"Taipei","temp_c":24}"#,
        )]));
        let deps = CounterDeps {
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let agent: Agent<CounterDeps, WeatherReport> = Agent::builder()
            .provider(provider)
            .model("test-model")
            .deps(deps)
            .output_schema(weather_schema())
            .cancellation_token(CancellationToken::cancelled_now())
            .build()
            .unwrap();

        let err = agent.run("how's Taipei?").await.unwrap_err();
        assert_eq!(err.to_string(), "Operation cancelled");
    }

    #[tokio::test]
    async fn cancel_during_llm_call_returns_cancelled() {
        let token = CancellationToken::new();
        let deps = CounterDeps {
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let agent: Agent<CounterDeps, WeatherReport> = Agent::builder()
            .provider(Arc::new(SlowProvider))
            .model("test-model")
            .deps(deps)
            .output_schema(weather_schema())
            .cancellation_token(token.clone())
            .build()
            .unwrap();

        let canceller = {
            let token = token.clone();
            async move {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                token.cancel();
            }
        };
        let (result, ()) = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            tokio::join!(agent.run("how's Taipei?"), canceller)
        })
        .await
        .expect("cancel must stop the in-flight LLM call");
        let err = result.unwrap_err();
        assert_eq!(err.to_string(), "Operation cancelled");
    }

    // Tracing-span emission is verified in `tests/tracing_spans.rs`
    // (separate test binary so its callsite cache isn't shared with
    // the parallel unit tests in this binary, which is what kept
    // `set_default` from re-enabling cached callsites).

    fn named(name: &str) -> ToolSpec<()> {
        ToolSpec::new(
            name,
            "A tool",
            serde_json::json!({"type": "object"}),
            |_: (), args: serde_json::Value| async move { Ok(args) },
        )
    }

    #[test]
    fn a_tool_name_registered_twice_fails_the_build() {
        let provider = Arc::new(ScriptedProvider::new(vec![]));
        let result = Agent::<(), serde_json::Value>::builder()
            .provider(provider.clone())
            .model("test-model")
            .deps(())
            .tool(named("bash"))
            .tool(named("other"))
            .tool(named("bash"))
            .build();
        assert_eq!(
            result.err().map(|e| e.to_string()),
            Some(AgentError::ConfigError("Agent: tool registered twice: bash".into()).to_string())
        );

        let ok = Agent::<(), serde_json::Value>::builder()
            .provider(provider)
            .model("test-model")
            .deps(())
            .tool(named("bash"))
            .tool(named("other"))
            .build();
        assert!(ok.is_ok());
    }

    #[tokio::test]
    async fn the_named_test_tool_echoes_its_arguments() {
        let args = serde_json::json!({"a": 1});
        let out = (named("echo").handler)((), args.clone()).await.unwrap();
        assert_eq!(out, args);
    }
}
