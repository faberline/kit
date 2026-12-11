use crate::error::{AgentError, AgentResult};
use crate::tools::tool::Tool;
use dashmap::mapref::entry::Entry;
use dashmap::DashMap;
use std::sync::Arc;

/// Global tool registry (thread-safe)
pub struct ToolRegistry {
    tools: DashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self {
            tools: DashMap::new(),
        }
    }

    /// Add a tool under its name.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::ValidationFailed`] when a tool with the same name exists.
    pub fn register(&self, tool: Arc<dyn Tool>) -> AgentResult<()> {
        let name = tool.name().to_string();

        match self.tools.entry(name) {
            Entry::Occupied(entry) => Err(AgentError::ValidationFailed(format!(
                "Tool '{}' is already registered",
                entry.key()
            ))),
            Entry::Vacant(entry) => {
                entry.insert(tool);
                Ok(())
            }
        }
    }

    /// Remove the tool with the given name.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::ToolNotFound`] when no tool has the name.
    pub fn unregister(&self, name: &str) -> AgentResult<()> {
        self.tools
            .remove(name)
            .ok_or_else(|| AgentError::ToolNotFound(format!("Tool '{}' not found", name)))?;
        Ok(())
    }

    /// Return the tool with the given name, or `None`.
    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).map(|entry| entry.value().clone())
    }

    /// Return `true` when a tool with the given name is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// Return the names of all tools, in no fixed order.
    pub fn tool_names(&self) -> Vec<String> {
        self.tools.iter().map(|entry| entry.key().clone()).collect()
    }

    /// Every registered tool, sorted by name.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        let mut tools: Vec<Arc<dyn Tool>> = self
            .tools
            .iter()
            .map(|entry| entry.value().clone())
            .collect();
        tools.sort_by(|a, b| a.name().cmp(b.name()));
        tools
    }

    /// Return the number of registered tools.
    pub fn count(&self) -> usize {
        self.tools.len()
    }

    /// Remove every tool from the registry.
    pub fn clear(&self) {
        self.tools.clear();
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::tool::ToolParameter;
    use async_trait::async_trait;

    struct TestTool;

    #[async_trait]
    impl Tool for TestTool {
        fn name(&self) -> &str {
            "test"
        }

        fn description(&self) -> &str {
            "Test tool"
        }

        fn parameters(&self) -> Vec<ToolParameter> {
            vec![]
        }

        async fn execute(
            &self,
            _arguments: serde_json::Value,
        ) -> crate::error::AgentResult<serde_json::Value> {
            Ok(serde_json::json!({}))
        }
    }

    struct NamedTool {
        name: &'static str,
    }

    #[async_trait]
    impl Tool for NamedTool {
        fn name(&self) -> &str {
            self.name
        }

        fn description(&self) -> &str {
            "Named test tool"
        }

        fn parameters(&self) -> Vec<ToolParameter> {
            vec![]
        }

        async fn execute(
            &self,
            _arguments: serde_json::Value,
        ) -> crate::error::AgentResult<serde_json::Value> {
            Ok(serde_json::json!({}))
        }
    }

    struct IdTool {
        id: usize,
    }

    #[async_trait]
    impl Tool for IdTool {
        fn name(&self) -> &str {
            "dup"
        }

        fn description(&self) -> &str {
            "Tool with an id"
        }

        fn parameters(&self) -> Vec<ToolParameter> {
            vec![]
        }

        async fn execute(
            &self,
            _arguments: serde_json::Value,
        ) -> crate::error::AgentResult<serde_json::Value> {
            Ok(serde_json::json!({ "id": self.id }))
        }
    }

    #[tokio::test]
    async fn concurrent_register_of_one_name_lets_one_call_win() {
        const THREADS: usize = 8;
        for _ in 0..1000 {
            let registry = ToolRegistry::new();
            let barrier = std::sync::Barrier::new(THREADS);
            let results: Vec<(usize, AgentResult<()>)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..THREADS)
                    .map(|id| {
                        let registry = &registry;
                        let barrier = &barrier;
                        scope.spawn(move || {
                            barrier.wait();
                            (id, registry.register(Arc::new(IdTool { id })))
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let winners: Vec<usize> = results
                .iter()
                .filter(|(_, r)| r.is_ok())
                .map(|(id, _)| *id)
                .collect();
            assert_eq!(winners.len(), 1);
            for (_, r) in results.iter().filter(|(_, r)| r.is_err()) {
                assert!(matches!(r, Err(AgentError::ValidationFailed(_))));
            }
            let stored = registry.get("dup").unwrap();
            assert_eq!(stored.description(), "Tool with an id");
            assert!(stored.parameters().is_empty());
            let out = stored.execute(serde_json::json!({})).await.unwrap();
            assert_eq!(out["id"], serde_json::json!(winners[0]));
        }
    }

    #[tokio::test]
    async fn test_tools_metadata_and_execute() {
        let test_tool = TestTool;
        assert_eq!(test_tool.description(), "Test tool");
        assert!(test_tool.parameters().is_empty());
        assert_eq!(
            test_tool.execute(serde_json::json!({})).await.unwrap(),
            serde_json::json!({})
        );

        let named = NamedTool { name: "x" };
        assert_eq!(named.description(), "Named test tool");
        assert!(named.parameters().is_empty());
        assert_eq!(
            named.execute(serde_json::json!({})).await.unwrap(),
            serde_json::json!({})
        );
    }

    #[test]
    fn tools_are_sorted_by_name() {
        let registry = ToolRegistry::new();
        registry
            .register(Arc::new(NamedTool { name: "b" }))
            .unwrap();
        registry
            .register(Arc::new(NamedTool { name: "a" }))
            .unwrap();

        let names: Vec<String> = registry
            .tools()
            .iter()
            .map(|tool| tool.name().to_string())
            .collect();
        assert_eq!(names, vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn test_registry() {
        let registry = ToolRegistry::new();

        assert_eq!(registry.count(), 0);

        registry.register(Arc::new(TestTool)).unwrap();
        assert_eq!(registry.count(), 1);
        assert!(registry.contains("test"));

        let retrieved = registry.get("test").unwrap();
        assert_eq!(retrieved.name(), "test");

        registry.unregister("test").unwrap();
        assert_eq!(registry.count(), 0);
    }
}
