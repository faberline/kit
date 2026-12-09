use crate::error::AgentResult;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Events emitted during agent execution
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum StreamEvent {
    /// The run started.
    Started,
    /// The model starts to think.
    Thinking {
        /// Model name.
        model: String,
    },
    /// The model sent a piece of reply text.
    TextChunk {
        /// The text of this piece.
        content: String,
    },
    /// The model asks for a tool call.
    ToolCallRequested {
        /// Name of the tool.
        tool_name: String,
        /// Arguments of the call, as JSON.
        arguments: serde_json::Value,
    },
    /// A tool starts to run.
    ToolExecutionStarted {
        /// Name of the tool.
        tool_name: String,
    },
    /// A tool finished.
    ToolExecutionCompleted {
        /// Name of the tool.
        tool_name: String,
        /// Value that the tool returned.
        result: serde_json::Value,
        /// Run time of the tool, in milliseconds.
        duration_ms: u64,
    },
    /// A tool failed.
    ToolExecutionFailed {
        /// Name of the tool.
        tool_name: String,
        /// Error text.
        error: String,
    },
    /// A tool needs user approval.
    ApprovalRequested {
        /// Name of the tool.
        tool_name: String,
        /// Description of the call.
        description: String,
    },
    /// The user answered an approval request.
    ApprovalReceived {
        /// `true` when the user approved.
        approved: bool,
    },
    /// One turn is complete.
    TurnCompleted {
        /// Number of the turn.
        turn_number: u32,
    },
    /// The run finished with a reply.
    Completed {
        /// Text of the final reply.
        content: String,
    },
    /// The run failed.
    Error {
        /// Error text.
        message: String,
    },
}

/// Handler for stream events
#[async_trait]
pub trait StreamHandler: Send + Sync {
    /// Handle one event.
    ///
    /// # Errors
    ///
    /// A handler returns an error when it cannot process the event.
    async fn on_event(&self, event: StreamEvent) -> AgentResult<()>;

    /// Return `true` to ask the caller to stop the run. The default returns `false`.
    fn should_cancel(&self) -> bool {
        false
    }
}

/// Default stream handler that does nothing
pub struct NoOpHandler;

#[async_trait]
impl StreamHandler for NoOpHandler {
    async fn on_event(&self, _event: StreamEvent) -> AgentResult<()> {
        Ok(())
    }
}

/// Stream handler that collects all events
pub struct CollectingHandler {
    events: std::sync::Mutex<Vec<StreamEvent>>,
}

impl CollectingHandler {
    /// Create a handler with an empty event list.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::stream::{CollectingHandler, StreamEvent, StreamHandler};
    ///
    /// let handler = CollectingHandler::new();
    /// let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    /// rt.block_on(handler.on_event(StreamEvent::Started)).unwrap();
    /// assert_eq!(handler.events().len(), 1);
    /// ```
    pub fn new() -> Self {
        Self {
            events: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Return a copy of the events that the handler received, in order.
    ///
    /// # Panics
    ///
    /// Panics when the internal lock is poisoned.
    pub fn events(&self) -> Vec<StreamEvent> {
        self.events.lock().unwrap().clone()
    }
}

impl Default for CollectingHandler {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl StreamHandler for CollectingHandler {
    async fn on_event(&self, event: StreamEvent) -> AgentResult<()> {
        self.events.lock().unwrap().push(event);
        Ok(())
    }
}

/// Stream handler that prints events to stdout
pub struct PrintHandler {
    verbose: bool,
}

impl PrintHandler {
    /// Create a handler. With `verbose` set to `true` it also prints tool and other events.
    pub fn new(verbose: bool) -> Self {
        Self { verbose }
    }
}

impl Default for PrintHandler {
    fn default() -> Self {
        Self::new(false)
    }
}

#[async_trait]
impl StreamHandler for PrintHandler {
    async fn on_event(&self, event: StreamEvent) -> AgentResult<()> {
        match event {
            StreamEvent::TextChunk { content } => {
                print!("{}", content);
            }
            StreamEvent::ToolCallRequested { tool_name, .. } => {
                if self.verbose {
                    println!("\n[Calling tool: {}]", tool_name);
                }
            }
            StreamEvent::ToolExecutionCompleted {
                tool_name,
                duration_ms,
                ..
            } => {
                if self.verbose {
                    println!("[Tool {} completed in {}ms]", tool_name, duration_ms);
                }
            }
            StreamEvent::ToolExecutionFailed { tool_name, error } => {
                eprintln!("\n[Tool {} failed: {}]", tool_name, error);
            }
            StreamEvent::Completed { .. } => {
                println!();
            }
            StreamEvent::Error { message } => {
                eprintln!("\n[Error: {}]", message);
            }
            _ if self.verbose => {
                println!("[Event: {:?}]", event);
            }
            _ => {}
        }
        Ok(())
    }
}

/// Callback-based stream handler
pub struct CallbackHandler<F>
where
    F: Fn(StreamEvent) + Send + Sync,
{
    callback: F,
}

impl<F> CallbackHandler<F>
where
    F: Fn(StreamEvent) + Send + Sync,
{
    /// Create a handler that calls `callback` for each event.
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

#[async_trait]
impl<F> StreamHandler for CallbackHandler<F>
where
    F: Fn(StreamEvent) + Send + Sync,
{
    async fn on_event(&self, event: StreamEvent) -> AgentResult<()> {
        (self.callback)(event);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_collecting_handler() {
        let handler = CollectingHandler::new();

        handler.on_event(StreamEvent::Started).await.unwrap();
        handler
            .on_event(StreamEvent::TextChunk {
                content: "Hello".to_string(),
            })
            .await
            .unwrap();
        handler
            .on_event(StreamEvent::Completed {
                content: "Hello".to_string(),
            })
            .await
            .unwrap();

        let events = handler.events();
        assert_eq!(events.len(), 3);
    }

    #[tokio::test]
    async fn test_noop_handler() {
        let handler = NoOpHandler;
        handler.on_event(StreamEvent::Started).await.unwrap();
    }
}
