use thiserror::Error;

/// Unified error type for the agent crate
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum AgentError {
    // Agent errors
    /// The LLM provider reported an error.
    #[error("LLM provider error: {0}")]
    LLMError(String),

    /// A tool failed while it ran.
    #[error("Tool execution failed: {0}")]
    ToolError(String),

    /// The model called a tool that is not registered. The value is the tool name.
    #[error("Tool not found: {0}")]
    ToolNotFound(String),

    /// The tool needs user approval before it runs.
    #[error("Tool requires approval: {0}")]
    ApprovalRequired(String),

    /// The user denied approval.
    #[error("Approval denied by user: {0}")]
    ApprovalDenied(String),

    /// A security policy blocked the operation.
    #[error("Security policy violation: {0}")]
    SecurityViolation(String),

    /// The security policy does not allow the path.
    #[error("Path not allowed: {0}")]
    PathNotAllowed(String),

    /// The security policy does not allow the command.
    #[error("Command not allowed: {0}")]
    CommandNotAllowed(String),

    /// The run used all its LLM turns. The value is the limit.
    #[error("Maximum turns reached: {0}")]
    MaxTurnsReached(u32),

    /// The run used all its validator-feedback rounds. The value is the limit.
    #[error("Maximum revisions exceeded: {0}")]
    MaxRevisionsExceeded(u32),

    /// The final reply is empty or is not valid JSON.
    #[error("Malformed LLM response: {0}")]
    MalformedLLMResponse(String),

    /// A platform integration (GitHub, GitLab, Jira, and others) reported an error.
    #[error("Platform integration error: {0}")]
    PlatformError(String),

    /// The conversation does not fit in the token budget.
    #[error("Context overflow: token budget exceeded")]
    ContextOverflow,

    /// A stream failed.
    #[error("Streaming error: {0}")]
    StreamError(String),

    /// A required setting is missing or wrong.
    #[error("Configuration error: {0}")]
    ConfigError(String),

    /// The operation ran out of time. The value is the limit in seconds.
    #[error("Timeout after {0}s")]
    Timeout(u64),

    /// The operation was cancelled.
    #[error("Operation cancelled")]
    Cancelled,

    /// The agent is not initialized.
    #[error("Agent not initialized")]
    NotInitialized,

    /// The adapter does not support the operation.
    #[error("Operation not supported by this adapter: {0}")]
    NotSupported(String),

    // LLM errors
    /// An HTTP request failed.
    #[error("HTTP error: {0}")]
    HttpError(String),

    /// A remote API returned an error.
    #[error("API error: {0}")]
    ApiError(String),

    /// The provider does not support the model.
    #[error("Model not found: {0}")]
    ModelNotFound(String),

    /// The request is not valid.
    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    /// A streamed reply failed.
    #[error("Streaming error: {0}")]
    StreamingError(String),

    // Tool errors
    /// The tool arguments are not valid.
    #[error("Invalid arguments: {0}")]
    InvalidArguments(String),

    /// The reply did not pass validation.
    #[error("Validation failed: {0}")]
    ValidationFailed(String),

    /// A file does not exist.
    #[error("File not found: {0}")]
    FileNotFound(String),

    /// A file operation failed.
    #[error("File operation failed: {0}")]
    FileError(String),

    /// A glob or regular expression pattern is not valid.
    #[error("Pattern error: {0}")]
    PatternError(String),

    /// A file edit failed.
    #[error("Edit failed: {0}")]
    EditFailed(String),

    /// A value did not match its schema.
    #[error("Schema validation failed: {0}")]
    SchemaValidationError(String),

    /// A shell command failed.
    #[error("Command failed: {0}")]
    CommandFailed(String),

    /// A shell command ran out of time. The value is the limit in seconds.
    #[error("Command timed out after {0}s")]
    CommandTimeout(u64),

    // Generic errors
    /// A JSON serialization or parse error.
    #[error("Serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),

    /// An I/O error.
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    /// Any other error.
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

/// Result type for agent operations
pub type AgentResult<T> = Result<T, AgentError>;

impl AgentError {
    /// Check if the error is retriable
    pub fn is_retriable(&self) -> bool {
        matches!(
            self,
            AgentError::LLMError(_)
                | AgentError::Timeout(_)
                | AgentError::StreamError(_)
                | AgentError::HttpError(_)
        )
    }

    /// Check if the error requires user intervention
    pub fn requires_user_action(&self) -> bool {
        matches!(
            self,
            AgentError::ApprovalRequired(_)
                | AgentError::ApprovalDenied(_)
                | AgentError::SecurityViolation(_)
        )
    }
}

impl From<kit_http::client::HttpError> for AgentError {
    fn from(e: kit_http::client::HttpError) -> Self {
        AgentError::HttpError(e.to_string())
    }
}
