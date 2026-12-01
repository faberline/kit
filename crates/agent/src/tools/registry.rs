use crate::error::{AgentError, AgentResult};
use crate::tools::tool::Tool;
use dashmap::DashMap;
use std::sync::Arc;

/// Global tool registry (thread-safe)
pub struct ToolRegistry {
    tools: DashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self {
            tools: DashMap::new(),
        }
    }

    pub fn register(&self, tool: Arc<dyn Tool>) -> AgentResult<()> {
        let name = tool.name().to_string();

        if self.tools.contains_key(&name) {
            return Err(AgentError::ValidationFailed(format!(
                "Tool '{}' is already registered",
                name
            )));
        }

        self.tools.insert(name, tool);
        Ok(())
    }

    pub fn unregister(&self, name: &str) -> AgentResult<()> {
        self.tools
            .remove(name)
            .ok_or_else(|| AgentError::ToolNotFound(format!("Tool '{}' not found", name)))?;
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).map(|entry| entry.value().clone())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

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

    pub fn count(&self) -> usize {
        self.tools.len()
    }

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
