use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use time::OffsetDateTime;

/// Unique identifier for an agent
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AgentId(pub String);

impl AgentId {
    /// Create an agent identifier from any string-like value.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Return the identifier as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<String> for AgentId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for AgentId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

/// Message role in the conversation
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Role {
    /// Instructions that set the behavior of the model.
    System,
    /// Input from the user.
    User,
    /// Reply from the model.
    Assistant,
    /// Result of a tool call.
    Tool,
}

/// Tool call request from LLM
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Identifier of the call. The tool result message repeats it.
    pub id: String,
    /// Name of the tool to call.
    pub name: String,
    /// Arguments of the call, as JSON.
    pub arguments: serde_json::Value,
}

/// Tool call result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    /// Identifier of the call that this result answers.
    pub tool_call_id: String,
    /// Value the tool returned.
    pub output: serde_json::Value,
    /// Error text when the tool failed. `None` on success.
    pub error: Option<String>,
}

/// Message in the conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// Author role of the message.
    pub role: Role,
    /// Text of the message.
    pub content: String,

    /// Optional name of the author.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// Tool calls that an assistant message asks for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,

    /// For a tool message, the identifier of the call that it answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,

    /// Extra data attached to the message, keyed by name.
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,

    /// Time the message was created, in UTC.
    #[serde(default = "OffsetDateTime::now_utc")]
    #[serde(with = "crate::timestamp")]
    pub timestamp: OffsetDateTime,
}

impl Message {
    /// Create a message with the [`Role::System`] role.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            metadata: HashMap::new(),
            timestamp: OffsetDateTime::now_utc(),
        }
    }

    /// Create a message with the [`Role::User`] role.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::types::{Message, Role};
    ///
    /// let message = Message::user("Hello");
    /// assert_eq!(message.role, Role::User);
    /// assert_eq!(message.content, "Hello");
    /// assert!(message.tool_calls.is_none());
    /// ```
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            metadata: HashMap::new(),
            timestamp: OffsetDateTime::now_utc(),
        }
    }

    /// Create a message with the [`Role::Assistant`] role.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            metadata: HashMap::new(),
            timestamp: OffsetDateTime::now_utc(),
        }
    }

    /// Create a message with the [`Role::Tool`] role that answers the call `tool_call_id`.
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            metadata: HashMap::new(),
            timestamp: OffsetDateTime::now_utc(),
        }
    }

    /// Set the author name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set the tool calls of an assistant message.
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = Some(tool_calls);
        self
    }

    /// Add one metadata entry. An existing entry with the same key is replaced.
    pub fn with_metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }
}

/// Token usage statistics
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    /// Tokens in the prompt.
    pub prompt_tokens: u32,
    /// Tokens in the reply.
    pub completion_tokens: u32,
    /// Total tokens, as the provider reports it.
    pub total_tokens: u32,
}

impl TokenUsage {
    /// Add `other` into `self`, field by field. Saturates at `u32::MAX`.
    pub fn add(&mut self, other: &TokenUsage) {
        self.prompt_tokens = self.prompt_tokens.saturating_add(other.prompt_tokens);
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(other.completion_tokens);
        self.total_tokens = self.total_tokens.saturating_add(other.total_tokens);
    }
}

/// Role within a governed agent team (#1545). Distinct from the chat-level
/// `Role` enum above, which models message authorship in a single
/// conversation. `AgentRole` models which functional seat in a multi-agent
/// SDD pipeline a given agent fills.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum AgentRole {
    /// Product manager.
    PM,
    /// Designer.
    Designer,
    /// Developer.
    Dev,
    /// Data engineer or analyst.
    Data,
    /// Quality assurance.
    QA,
    /// Release manager.
    Release,
}

/// A governed agent team — an ordered set of roles that collaborate on one
/// SDD workflow run. Used by the cue backend to invoke `kit-agent`
/// for end-to-end Prompt-to-Governed-App execution (#1545).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentTeam {
    /// Roles of the team, in order.
    pub roles: Vec<AgentRole>,
}

/// Admin review-ticket payload emitted when an agent run touches a
/// governance-flagged surface (deployment tests, SaaS API usage, costly
/// resources, PII access, high-risk capabilities). Carries the eight fields
/// required by #1545 acceptance criterion #3.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewTicket {
    /// Workspace that the run belongs to.
    pub workspace: String,
    /// Application that the run touches.
    pub app: String,
    /// Resource that needs review.
    pub resource: String,
    /// Risk description.
    pub risk: String,
    /// Environment of the run.
    pub environment: String,
    /// Scope of the data that the run reads or writes.
    pub data_scope: String,
    /// Output that the run produces.
    pub output: String,
    /// Reason for the review request.
    pub rationale: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_message_creation() {
        let msg = Message::user("Hello");
        assert_eq!(msg.role, Role::User);
        assert_eq!(msg.content, "Hello");
    }

    #[test]
    fn test_message_with_tool_calls() {
        let msg = Message::assistant("I'll read the file").with_tool_calls(vec![ToolCall {
            id: "call_1".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({"path": "/tmp/test.txt"}),
        }]);
        assert!(msg.tool_calls.is_some());
        assert_eq!(msg.tool_calls.unwrap().len(), 1);
    }

    #[test]
    fn token_usage_add_sums_fields() {
        let mut a = TokenUsage {
            prompt_tokens: 1,
            completion_tokens: 2,
            total_tokens: 3,
        };
        a.add(&TokenUsage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
        });
        assert_eq!(
            (a.prompt_tokens, a.completion_tokens, a.total_tokens),
            (11, 22, 33)
        );

        let mut max = TokenUsage {
            prompt_tokens: u32::MAX,
            completion_tokens: 0,
            total_tokens: 0,
        };
        max.add(&TokenUsage {
            prompt_tokens: 1,
            completion_tokens: 0,
            total_tokens: 0,
        });
        assert_eq!(max.prompt_tokens, u32::MAX);
    }
}
