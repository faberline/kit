//! EstimateTokensTool — heuristic token count for a file or directory.
//!
//! Calculates an approximate token count by counting total lines in a path
//! and multiplying by `TOKENS_PER_LINE` (3). The result informs
//! [`RestructureCodebaseAgent`]'s budget-constrained grouping loop.
//!
//! [`RestructureCodebaseAgent`]: crate::agents::restructure_codebase::RestructureCodebaseAgent

use crate::error::AgentResult;
use crate::security::SecurityPolicy;
use crate::tools::tool::{Tool, ToolParameter};
use crate::tools::walk::{self, Budget, MAX_DEPTH, MAX_ENTRIES};
use async_trait::async_trait;
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;

/// Heuristic multiplier: tokens per line.
const TOKENS_PER_LINE: u64 = 3;

/// Tool that returns an estimated token count for a path.
///
/// The path must pass `SecurityPolicy::checked_path`. The walk does not follow
/// a symbolic link and stops at a depth and an entry limit; then the result has
/// `"truncated": true` (#592).
pub struct EstimateTokensTool {
    policy: Arc<SecurityPolicy>,
}

impl EstimateTokensTool {
    /// Create the tool with the default [`SecurityPolicy`].
    pub fn new() -> Self {
        Self {
            policy: Arc::new(SecurityPolicy::default()),
        }
    }

    /// Set the security policy that checks the path.
    pub fn with_policy(mut self, policy: Arc<SecurityPolicy>) -> Self {
        self.policy = policy;
        self
    }
}

impl Default for EstimateTokensTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct EstimateTokensArgs {
    path: String,
}

#[async_trait]
impl Tool for EstimateTokensTool {
    fn name(&self) -> &str {
        "estimate_tokens"
    }

    fn description(&self) -> &str {
        "Estimate the number of tokens for a file or directory by counting total lines \
         and applying a heuristic multiplier (lines × 3). Use this to determine whether \
         a directory fits within the token budget before assigning it to a spec group."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn requires_approval(&self) -> bool {
        self.policy.requires_approval(self.name())
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![ToolParameter {
            name: "path".to_string(),
            description: "File or directory path to estimate tokens for".to_string(),
            required: true,
            parameter_type: "string".to_string(),
        }]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: EstimateTokensArgs = serde_json::from_value(arguments)?;
        let path = self.policy.checked_path(Path::new(&args.path))?;

        if !path.exists() {
            return Ok(serde_json::json!({
                "path": args.path,
                "error": format!("Path does not exist: {}", args.path)
            }));
        }

        let policy = Arc::clone(&self.policy);
        let ((file_count, line_count), truncated) = walk::blocking(move || {
            let mut budget = Budget::new(MAX_ENTRIES);
            let counts = walk::count(&path, &policy, MAX_DEPTH, &mut budget);
            (counts, budget.truncated)
        })
        .await?;
        let estimated_tokens = line_count * TOKENS_PER_LINE;

        Ok(serde_json::json!({
            "path": args.path,
            "file_count": file_count,
            "line_count": line_count,
            "estimated_tokens": estimated_tokens,
            "heuristic": format!("lines × {}", TOKENS_PER_LINE),
            "truncated": truncated
        }))
    }
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::AgentError;
    use std::fs;
    use tempfile::TempDir;

    fn tool() -> EstimateTokensTool {
        EstimateTokensTool::new().with_policy(Arc::new(SecurityPolicy::permissive()))
    }

    #[tokio::test]
    async fn test_execute_returns_estimate() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}\nfn foo() {}\n").unwrap();
        fs::write(dir.path().join(".hidden"), "secret\n").unwrap();

        let result = tool()
            .execute(serde_json::json!({ "path": dir.path().to_str().unwrap() }))
            .await
            .unwrap();

        assert_eq!(result["file_count"], 1);
        assert_eq!(result["line_count"], 2);
        assert_eq!(result["estimated_tokens"], 6); // 2 × 3
        assert_eq!(result["truncated"], false);
    }

    #[tokio::test]
    async fn test_execute_nonexistent_path() {
        let result = tool()
            .execute(serde_json::json!({ "path": "/nonexistent/xyz/abc" }))
            .await
            .unwrap();
        assert!(result["error"].as_str().is_some());
    }

    #[tokio::test]
    async fn test_execute_single_file() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("code.py");
        fs::write(&file, "def foo():\n    pass\n").unwrap();

        let result = tool()
            .execute(serde_json::json!({ "path": file.to_str().unwrap() }))
            .await
            .unwrap();

        assert_eq!(result["file_count"], 1);
        assert_eq!(result["line_count"], 2);
        assert_eq!(result["estimated_tokens"], 6);
    }

    #[tokio::test]
    async fn the_default_policy_refuses_the_path() {
        let dir = TempDir::new().unwrap();
        let result = EstimateTokensTool::new()
            .execute(serde_json::json!({ "path": dir.path().to_str().unwrap() }))
            .await;
        assert!(
            matches!(result, Err(AgentError::PathNotAllowed(_))),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn a_parent_dir_component_is_refused() {
        let result = tool()
            .execute(serde_json::json!({ "path": "a/../../etc" }))
            .await;
        assert!(
            matches!(result, Err(AgentError::PathNotAllowed(_))),
            "{result:?}"
        );
    }

    #[test]
    fn the_tool_follows_the_approval_list() {
        assert!(!tool().requires_approval());
        let mut policy = SecurityPolicy::permissive();
        policy.approval_required.insert("estimate_tokens".into());
        assert!(EstimateTokensTool::new()
            .with_policy(Arc::new(policy))
            .requires_approval());
    }

    fn guarded(dir: &Path, max_file_bytes: usize) -> Arc<SecurityPolicy> {
        Arc::new(
            SecurityPolicy::builder()
                .with_allowed_paths(vec![dir.to_path_buf()])
                .with_blocked_paths(vec![dir.join("secrets")])
                .with_max_file_bytes(max_file_bytes)
                .build(),
        )
    }

    #[tokio::test]
    async fn a_blocked_directory_below_the_root_is_not_walked() {
        let dir = TempDir::new().unwrap();
        fs::create_dir(dir.path().join("secrets")).unwrap();
        fs::write(dir.path().join("secrets/key.txt"), "k1\nk2\nk3\n").unwrap();
        fs::write(dir.path().join("a.txt"), "a\n").unwrap();

        let result = EstimateTokensTool::new()
            .with_policy(guarded(dir.path(), 1024))
            .execute(serde_json::json!({ "path": dir.path().to_str().unwrap() }))
            .await
            .unwrap();
        let text = result.to_string();
        assert!(!text.contains("secrets"), "{text}");
        assert!(!text.contains("key.txt"), "{text}");
        assert_eq!(result["file_count"], 1, "{text}");
        assert_eq!(result["line_count"], 1, "{text}");
    }

    #[tokio::test]
    async fn a_file_above_max_file_bytes_is_not_read() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("big.txt"), "1\n2\n3\n4\n").unwrap();

        let result = EstimateTokensTool::new()
            .with_policy(guarded(dir.path(), 4))
            .execute(serde_json::json!({ "path": dir.path().to_str().unwrap() }))
            .await
            .unwrap();
        assert_eq!(result["line_count"], 0, "{result}");
        assert_eq!(result["truncated"], true, "{result}");
    }
}
