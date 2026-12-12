use crate::error::{AgentError, AgentResult};
use crate::tools::registry::ToolRegistry;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::timeout;
use tracing::{debug, error, warn};

/// Tool parameter definition
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolParameter {
    /// Name of the parameter.
    pub name: String,
    /// Description that tells the model what the parameter means.
    pub description: String,
    /// `true` when the caller must give the parameter.
    pub required: bool,
    /// JSON Schema type name of the parameter, for example `string` or `integer`.
    pub parameter_type: String,
}

impl ToolParameter {
    /// Create an optional parameter with a name, a description and a JSON
    /// Schema type name, for example `string`.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameter_type: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            required: false,
            parameter_type: parameter_type.into(),
        }
    }

    /// Set whether the caller must give the parameter.
    pub fn with_required(mut self, required: bool) -> Self {
        self.required = required;
        self
    }
}

/// Tool definition with metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolDefinition {
    /// Name of the tool.
    pub name: String,
    /// Description that tells the model what the tool does.
    pub description: String,
    /// Parameters of the tool, in order.
    pub parameters: Vec<ToolParameter>,
}

impl ToolDefinition {
    /// Create a definition with a name and a description. It has no parameters.
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters: Vec::new(),
        }
    }

    /// Set the parameters of the tool, in order.
    pub fn with_parameters(mut self, parameters: Vec<ToolParameter>) -> Self {
        self.parameters = parameters;
        self
    }

    /// The tool's parameters as a JSON Schema object. `required` keeps the parameter order.
    /// A parameter of type `array` gets `items` of type `string`. A tool with other items
    /// overrides [`Tool::input_schema`].
    pub fn to_json_schema(&self) -> serde_json::Value {
        let mut properties = serde_json::Map::new();
        let mut required = Vec::new();
        for param in &self.parameters {
            let mut property = serde_json::json!({
                "type": param.parameter_type,
                "description": param.description,
            });
            if param.parameter_type == "array" {
                // OpenAI and Gemini refuse an array schema with no `items`.
                property["items"] = serde_json::json!({"type": "string"});
            }
            properties.insert(param.name.clone(), property);
            if param.required {
                required.push(param.name.clone());
            }
        }
        serde_json::json!({
            "type": "object",
            "properties": properties,
            "required": required,
        })
    }
}

/// Tool trait - all tools must implement this
#[async_trait]
pub trait Tool: Send + Sync {
    /// Name of the tool. The registry and the model use it to find the tool.
    fn name(&self) -> &str;
    /// Description that tells the model what the tool does.
    fn description(&self) -> &str;
    /// Parameters that the tool accepts.
    fn parameters(&self) -> Vec<ToolParameter>;

    /// The full JSON Schema of the tool arguments, when the flat
    /// [`parameters`](Tool::parameters) cannot describe them (for example
    /// `items` of an array, `enum` or a nested object).
    ///
    /// [`ToolSpec::from_tool`](crate::ToolSpec::from_tool) sends this schema
    /// to the model when it is `Some`. Otherwise it sends the schema of
    /// [`ToolDefinition::to_json_schema`]. Default: `None`.
    fn input_schema(&self) -> Option<serde_json::Value> {
        None
    }

    /// Run the tool with JSON `arguments` and return a JSON result.
    ///
    /// # Errors
    ///
    /// Returns an [`AgentError`] when the tool fails.
    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value>;

    /// True when calling the tool again with the same arguments is safe, so
    /// `ToolExecutor` may retry it after an error. Default: false.
    fn is_idempotent(&self) -> bool {
        false
    }

    /// True when the tool must not run without approval.
    ///
    /// [`Agent`](crate::Agent) and [`ToolExecutor`] ask their [`Approver`](crate::Approver)
    /// before they run such a tool, and refuse the call when they have none.
    /// The built-in tools that hold a [`SecurityPolicy`](crate::SecurityPolicy)
    /// return [`SecurityPolicy::requires_approval`](crate::SecurityPolicy::requires_approval)
    /// for their name. Default: false.
    fn requires_approval(&self) -> bool {
        false
    }

    /// Return the name, description and parameters of the tool as a [`ToolDefinition`].
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name().to_string(),
            description: self.description().to_string(),
            parameters: self.parameters(),
        }
    }

    /// Check that `arguments` is a JSON object that has every required parameter.
    ///
    /// This method does not check types.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::InvalidArguments`] when `arguments` is not an object
    /// or a required parameter is missing.
    fn validate_arguments(&self, arguments: &serde_json::Value) -> AgentResult<()> {
        let args = arguments
            .as_object()
            .ok_or_else(|| AgentError::InvalidArguments("Arguments must be an object".into()))?;

        for param in self.parameters() {
            if param.required && !args.contains_key(&param.name) {
                return Err(AgentError::InvalidArguments(format!(
                    "Missing required parameter: {}",
                    param.name
                )));
            }
        }

        Ok(())
    }
}

/// Tool executor with timeout and retry support
pub struct ToolExecutor {
    registry: Arc<ToolRegistry>,
    timeout_duration: Duration,
    max_retries: u32,
    approver: Option<Arc<dyn crate::security::Approver>>,
}

impl ToolExecutor {
    /// Create an executor over `registry`. The defaults are a 30 second timeout and 1 retry.
    pub fn new(registry: Arc<ToolRegistry>) -> Self {
        Self {
            registry,
            timeout_duration: Duration::from_secs(30),
            max_retries: 1,
            approver: None,
        }
    }

    /// Set the [`Approver`](crate::Approver) that decides on tools that need approval.
    pub fn with_approver(mut self, approver: Arc<dyn crate::security::Approver>) -> Self {
        self.approver = Some(approver);
        self
    }

    /// Set the time limit of one tool call.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout_duration = timeout;
        self
    }

    /// Set how many times the executor retries a failed idempotent tool.
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Find the tool `tool_name` and run it with `arguments`.
    ///
    /// Each attempt has the time limit of the executor. The executor retries a failed
    /// attempt only when the tool is idempotent ([`Tool::is_idempotent`]), up to the
    /// retry limit. It does not validate the arguments.
    ///
    /// When the tool needs approval ([`Tool::requires_approval`]), the executor asks
    /// its approver once, before the first attempt.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::ToolNotFound`] when the tool is not registered,
    /// [`AgentError::ApprovalRequired`] when the tool needs approval and the executor
    /// has no approver, [`AgentError::ApprovalDenied`] when the approver denies the call,
    /// [`AgentError::Timeout`] when an attempt ends by timeout, or the error of the tool.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use agent::tools::{Tool, ToolExecutor, ToolParameter, ToolRegistry};
    /// use agent::AgentResult;
    /// use async_trait::async_trait;
    /// use serde_json::json;
    ///
    /// struct Echo;
    ///
    /// #[async_trait]
    /// impl Tool for Echo {
    ///     fn name(&self) -> &str {
    ///         "echo"
    ///     }
    ///     fn description(&self) -> &str {
    ///         "Return the arguments"
    ///     }
    ///     fn parameters(&self) -> Vec<ToolParameter> {
    ///         vec![]
    ///     }
    ///     async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
    ///         Ok(arguments)
    ///     }
    /// }
    ///
    /// let registry = Arc::new(ToolRegistry::new());
    /// registry.register(Arc::new(Echo)).unwrap();
    /// let executor = ToolExecutor::new(registry);
    /// let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
    /// let out = rt.block_on(executor.execute("echo", json!({"a": 1}))).unwrap();
    /// assert_eq!(out, json!({"a": 1}));
    /// ```
    pub async fn execute(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
    ) -> AgentResult<serde_json::Value> {
        // The arguments can hold a secret, so they do not go into the log.
        debug!("Executing tool: {tool_name}");

        let tool = self
            .registry
            .get(tool_name)
            .ok_or_else(|| AgentError::ToolNotFound(tool_name.to_string()))?;

        let arguments = if tool.requires_approval() {
            crate::security::approve_call(
                self.approver.as_deref(),
                tool_name,
                tool.description(),
                arguments,
            )
            .await?
        } else {
            arguments
        };

        let mut attempt = 0;
        loop {
            let result = self
                .execute_with_timeout(tool.clone(), arguments.clone())
                .await;

            match result {
                Ok(output) => {
                    debug!("Tool {} executed successfully", tool_name);
                    return Ok(output);
                }
                Err(e) if tool.is_idempotent() && attempt < self.max_retries => {
                    attempt += 1;
                    // The text of an error can hold an argument, so only its kind goes into
                    // the log. The caller gets the text.
                    let kind = e.kind();
                    warn!(
                        "Tool {tool_name} execution failed (attempt {attempt}): {kind}. Retrying..."
                    );
                }
                Err(e) => {
                    let kind = e.kind();
                    error!("Tool {tool_name} execution failed: {kind}");
                    return Err(e);
                }
            }
        }
    }

    async fn execute_with_timeout(
        &self,
        tool: Arc<dyn Tool>,
        arguments: serde_json::Value,
    ) -> AgentResult<serde_json::Value> {
        timeout(self.timeout_duration, tool.execute(arguments))
            .await
            .map_err(|_| {
                AgentError::Timeout(crate::cancellation_timeout::timeout_secs(
                    self.timeout_duration,
                ))
            })?
    }
}

impl Clone for ToolExecutor {
    fn clone(&self) -> Self {
        Self {
            registry: self.registry.clone(),
            timeout_duration: self.timeout_duration,
            approver: self.approver.clone(),
            max_retries: self.max_retries,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_array_parameter_schema_has_items() {
        let definition = ToolDefinition::new("t", "d").with_parameters(vec![ToolParameter {
            name: "list".to_string(),
            description: "A list".to_string(),
            required: false,
            parameter_type: "array".to_string(),
        }]);
        let schema = definition.to_json_schema();
        assert_eq!(
            schema["properties"]["list"]["items"],
            serde_json::json!({"type": "string"})
        );
    }
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct EchoTool;

    #[async_trait]
    impl Tool for EchoTool {
        fn name(&self) -> &str {
            "echo"
        }

        fn description(&self) -> &str {
            "Echo the input"
        }

        fn parameters(&self) -> Vec<ToolParameter> {
            vec![ToolParameter {
                name: "message".to_string(),
                description: "Message to echo".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            }]
        }

        async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
            Ok(arguments)
        }
    }

    struct SlowTool;

    #[async_trait]
    impl Tool for SlowTool {
        fn name(&self) -> &str {
            "slow"
        }

        fn description(&self) -> &str {
            "Sleep for two seconds"
        }

        fn parameters(&self) -> Vec<ToolParameter> {
            Vec::new()
        }

        async fn execute(&self, _arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
            tokio::time::sleep(Duration::from_secs(2)).await;
            Ok(serde_json::Value::Null)
        }
    }

    /// A limit under one second is rounded up in the error (#1072).
    #[tokio::test]
    async fn sub_second_limit_reports_one_second() {
        let executor = ToolExecutor::new(Arc::new(ToolRegistry::new()))
            .with_timeout(Duration::from_millis(100));
        let definition = SlowTool.definition();
        assert_eq!(definition.name, "slow");
        assert!(definition.description.contains("two seconds"));
        assert!(definition.parameters.is_empty());
        let err = executor
            .execute_with_timeout(Arc::new(SlowTool), serde_json::Value::Null)
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::Timeout(1)), "got {err:?}");
    }

    #[test]
    fn default_input_schema_is_none() {
        assert_eq!(EchoTool.input_schema(), None);
    }

    #[test]
    fn definition_to_json_schema_lists_properties_and_required() {
        assert_eq!(
            EchoTool.definition().to_json_schema(),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "Message to echo"}
                },
                "required": ["message"]
            })
        );
    }

    #[test]
    fn definition_to_json_schema_without_required_has_empty_array() {
        let definition = ToolDefinition {
            name: "optional".to_string(),
            description: "Optional only".to_string(),
            parameters: vec![ToolParameter {
                name: "note".to_string(),
                description: "A note".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            }],
        };
        let schema = definition.to_json_schema();
        assert_eq!(schema["required"], serde_json::json!([]));
        assert_eq!(schema["properties"]["note"]["type"], "string");
    }

    #[tokio::test]
    async fn test_tool_executor() {
        let registry = Arc::new(ToolRegistry::new());
        registry.register(Arc::new(EchoTool)).unwrap();

        let executor = ToolExecutor::new(registry);
        let result = executor
            .execute("echo", serde_json::json!({"message": "hello"}))
            .await
            .unwrap();

        assert_eq!(result["message"], "hello");
    }

    #[tokio::test]
    async fn test_tool_not_found() {
        let registry = Arc::new(ToolRegistry::new());
        let executor = ToolExecutor::new(registry);

        let result = executor.execute("nonexistent", serde_json::json!({})).await;
        assert!(result.is_err());
    }

    struct CountingTool {
        calls: Arc<AtomicUsize>,
        idempotent: bool,
        fail_first_only: bool,
    }

    #[async_trait]
    impl Tool for CountingTool {
        fn name(&self) -> &str {
            "counting"
        }

        fn description(&self) -> &str {
            "Count calls and fail"
        }

        fn parameters(&self) -> Vec<ToolParameter> {
            Vec::new()
        }

        fn is_idempotent(&self) -> bool {
            self.idempotent
        }

        async fn execute(&self, _arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if !self.fail_first_only || n == 0 {
                Err(AgentError::ToolError("boom".into()))
            } else {
                Ok(serde_json::json!({"ok": true}))
            }
        }
    }

    #[test]
    fn counting_tool_definition_metadata() {
        let tool = CountingTool {
            calls: Arc::new(AtomicUsize::new(0)),
            idempotent: true,
            fail_first_only: false,
        };
        let definition = tool.definition();
        assert_eq!(definition.name, "counting");
        assert_eq!(definition.description, "Count calls and fail");
        assert!(definition.parameters.is_empty());
    }

    fn counting_executor(tool: CountingTool) -> ToolExecutor {
        let registry = Arc::new(ToolRegistry::new());
        registry.register(Arc::new(tool)).unwrap();
        ToolExecutor::new(registry)
    }

    #[tokio::test]
    async fn non_idempotent_tool_runs_once() {
        let calls = Arc::new(AtomicUsize::new(0));
        let executor = counting_executor(CountingTool {
            calls: calls.clone(),
            idempotent: false,
            fail_first_only: false,
        });

        let result = executor.execute("counting", serde_json::json!({})).await;
        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn idempotent_tool_is_retried_once() {
        let calls = Arc::new(AtomicUsize::new(0));
        let executor = counting_executor(CountingTool {
            calls: calls.clone(),
            idempotent: true,
            fail_first_only: false,
        });

        let result = executor.execute("counting", serde_json::json!({})).await;
        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn idempotent_tool_recovers_after_one_failure() {
        let calls = Arc::new(AtomicUsize::new(0));
        let executor = counting_executor(CountingTool {
            calls: calls.clone(),
            idempotent: true,
            fail_first_only: true,
        });

        let result = executor.execute("counting", serde_json::json!({})).await;
        assert!(result.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn file_tools_declare_idempotency() {
        use crate::tools::bash::BashTool;
        use crate::tools::file::{EditFileTool, GlobTool, GrepTool, ReadFileTool, WriteFileTool};

        assert!(!WriteFileTool::new().is_idempotent());
        assert!(!EditFileTool::new().is_idempotent());
        assert!(ReadFileTool::new().is_idempotent());
        assert!(GlobTool::new().is_idempotent());
        assert!(GrepTool::new().is_idempotent());
        assert!(!BashTool::new().is_idempotent());
    }
}
