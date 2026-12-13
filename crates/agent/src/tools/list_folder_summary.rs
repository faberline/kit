//! ListFolderSummaryTool — summarizes directory structure, file counts, and line counts.
//!
//! Provides a high-level structural view of a directory up to a given depth,
//! accumulating file counts and line counts per subtree without reading full
//! file contents. An agent can use it to check the size of a component
//! before it commits to a grouping.

use crate::error::{AgentError, AgentResult};
use crate::security::SecurityPolicy;
use crate::tools::file::within;
use crate::tools::tool::{Tool, ToolParameter};
use crate::tools::walk::{self, Budget, Kind, MAX_DEPTH, MAX_ENTRIES};
use async_trait::async_trait;
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;

/// Tool that returns a folder tree summary up to a given depth.
///
/// The path must pass `SecurityPolicy::checked_path`. When the path is a
/// symbolic link, the walk starts at its target, which must pass the check too,
/// and the tree shows the given path. The walk does not follow a symbolic link
/// below the path, uses a `depth` of at most 32, and stops at a depth and an
/// entry limit; then the result has `"truncated": true` (#592).
pub struct ListFolderSummaryTool {
    policy: Arc<SecurityPolicy>,
}

impl ListFolderSummaryTool {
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

impl Default for ListFolderSummaryTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct ListFolderSummaryArgs {
    path: String,
    depth: Option<u32>,
}

/// A single node in the folder summary tree.
#[derive(Debug, serde::Serialize)]
struct TreeNode {
    name: String,
    path: String,
    is_dir: bool,
    file_count: u64,
    line_count: u64,
    children: Vec<TreeNode>,
}

#[async_trait]
impl Tool for ListFolderSummaryTool {
    fn name(&self) -> &str {
        "list_folder_summary"
    }

    fn description(&self) -> &str {
        "Return a folder tree summary for the given path up to the specified depth. \
         Reports file count and line count per directory node to enable token \
         budget estimation without reading full file contents."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn requires_approval(&self) -> bool {
        self.policy.requires_approval(self.name())
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "path".to_string(),
                description: "Directory path to summarize".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "depth".to_string(),
                description: "Maximum depth to traverse (default: 2)".to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: ListFolderSummaryArgs = serde_json::from_value(arguments)?;
        let depth = args.depth.unwrap_or(2).min(MAX_DEPTH);
        let shown = self.policy.checked_path(Path::new(&args.path))?;
        let base = walk::root(&self.policy, shown.clone())?;

        if !base.exists() {
            return Err(AgentError::FileNotFound(args.path));
        }

        if !base.is_dir() {
            // A FIFO or a device blocks `open` without an end.
            if walk::kind(&base) != Kind::File {
                return Err(AgentError::InvalidArguments(
                    "Path is not a regular file or a directory".to_string(),
                ));
            }
            let max_bytes = self.policy.max_file_bytes;
            let (line_count, truncated) = within(self.policy.file_timeout, async {
                walk::blocking(move || {
                    let mut budget = Budget::new(MAX_ENTRIES);
                    let lines = walk::count_lines(&base, max_bytes, &mut budget);
                    (lines, budget.truncated)
                })
                .await
            })
            .await?;
            return Ok(serde_json::json!({
                "path": args.path,
                "is_dir": false,
                "file_count": 1,
                "line_count": line_count,
                "truncated": truncated
            }));
        }

        let policy = Arc::clone(&self.policy);
        let (node, truncated) = walk::blocking(move || {
            let mut budget = Budget::new(MAX_ENTRIES);
            let node = build_tree(&base, &shown, &policy, 0, depth, &mut budget);
            (node, budget.truncated)
        })
        .await?;

        Ok(serde_json::json!({
            "path": args.path,
            "depth": depth,
            "total_file_count": node.file_count,
            "total_line_count": node.line_count,
            "truncated": truncated,
            "tree": node
        }))
    }
}

// ============================================================
// Tree builder
// ============================================================

/// Build a `TreeNode` for `path` up to `max_depth`. The node and its children
/// show the names below `shown`, the path that the caller gave for `path`.
///
/// At `max_depth`, directories are still counted (file_count / line_count)
/// but children are not expanded. Symbolic links are not followed.
fn build_tree(
    path: &Path,
    shown: &Path,
    policy: &SecurityPolicy,
    current_depth: u32,
    max_depth: u32,
    budget: &mut Budget,
) -> TreeNode {
    let name = shown
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| shown.to_string_lossy().to_string());
    let path_str = shown.to_string_lossy().to_string();

    let kind = walk::kind(path);
    if kind != Kind::Dir {
        let (file_count, line_count) = walk::count(path, policy, 0, budget);
        return TreeNode {
            name,
            path: path_str,
            is_dir: false,
            file_count,
            line_count,
            children: vec![],
        };
    }

    let mut children: Vec<TreeNode> = Vec::new();
    let mut total_files: u64 = 0;
    let mut total_lines: u64 = 0;

    for entry_path in walk::entries(path, policy, budget) {
        if current_depth < max_depth {
            // `entries` gives paths below `path`, so each has a name.
            let child_shown = shown.join(entry_path.file_name().unwrap_or_default());
            let child = build_tree(
                &entry_path,
                &child_shown,
                policy,
                current_depth + 1,
                max_depth,
                budget,
            );
            total_files += child.file_count;
            total_lines += child.line_count;
            children.push(child);
        } else {
            // At max depth: count, but do not expand.
            let (fc, lc) = walk::count(&entry_path, policy, MAX_DEPTH - current_depth, budget);
            total_files += fc;
            total_lines += lc;
        }
    }

    TreeNode {
        name,
        path: path_str,
        is_dir: true,
        file_count: total_files,
        line_count: total_lines,
        children,
    }
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn tool() -> ListFolderSummaryTool {
        ListFolderSummaryTool::new().with_policy(Arc::new(SecurityPolicy::permissive()))
    }

    fn tree(path: &Path, max_depth: u32) -> TreeNode {
        build_tree(
            path,
            path,
            &SecurityPolicy::permissive(),
            0,
            max_depth,
            &mut Budget::new(MAX_ENTRIES),
        )
    }

    fn make_temp_tree() -> TempDir {
        let dir = TempDir::new().unwrap();
        let root = dir.path();

        // root/
        //   src/
        //     main.rs      (3 lines)
        //     lib.rs       (2 lines)
        //   README.md      (1 line)
        fs::create_dir(root.join("src")).unwrap();
        fs::write(
            root.join("src/main.rs"),
            "fn main() {\n    println!();\n}\n",
        )
        .unwrap();
        fs::write(root.join("src/lib.rs"), "pub mod foo;\n// comment\n").unwrap();
        fs::write(root.join("README.md"), "# Hello\n").unwrap();

        dir
    }

    /// A FIFO has no writer, so `open` on it blocks. The tool refuses it (#1543).
    #[cfg(unix)]
    #[tokio::test]
    async fn a_fifo_path_is_refused_and_does_not_hang() {
        let dir = TempDir::new().unwrap();
        let fifo = dir.path().join("p");
        let made = std::process::Command::new("mkfifo").arg(&fifo).status();
        assert!(made.unwrap().success());
        let tool = tool();
        let run = tool.execute(serde_json::json!({ "path": fifo.to_string_lossy() }));
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), run)
            .await
            .expect("the call must not hang");
        assert!(
            matches!(result, Err(AgentError::InvalidArguments(_))),
            "{result:?}"
        );
    }

    #[test]
    fn test_build_tree_depth_0() {
        let dir = make_temp_tree();
        let node = tree(dir.path(), 0);
        assert_eq!(node.file_count, 3);
        assert_eq!(node.line_count, 6);
        assert!(node.children.is_empty());
    }

    #[test]
    fn test_build_tree_depth_1() {
        let dir = make_temp_tree();
        let node = tree(dir.path(), 1);
        assert!(node.is_dir);
        assert_eq!(node.file_count, 3);
        assert_eq!(node.line_count, 6);
        // At depth 1 we have src/ and README.md as children
        assert_eq!(node.children.len(), 2);
        let src = node.children.iter().find(|c| c.name == "src").unwrap();
        assert!(src.is_dir);
        // src/ children not expanded at depth 1
        assert!(src.children.is_empty());
        assert_eq!(src.file_count, 2);
    }

    #[test]
    fn test_build_tree_depth_2() {
        let dir = make_temp_tree();
        let node = tree(dir.path(), 2);
        let src = node.children.iter().find(|c| c.name == "src").unwrap();
        // At depth 2, src children ARE expanded
        assert_eq!(src.children.len(), 2);
    }

    #[tokio::test]
    async fn test_execute_returns_summary() {
        let dir = make_temp_tree();
        let result = tool()
            .execute(serde_json::json!({
                "path": dir.path().to_str().unwrap(),
                "depth": 2
            }))
            .await
            .unwrap();

        assert_eq!(result["total_file_count"], 3);
        assert_eq!(result["total_line_count"], 6);
        assert_eq!(result["depth"], 2);
        assert_eq!(result["truncated"], false);
    }

    #[tokio::test]
    async fn a_large_depth_is_capped() {
        let dir = make_temp_tree();
        let result = tool()
            .execute(serde_json::json!({
                "path": dir.path().to_str().unwrap(),
                "depth": u32::MAX
            }))
            .await
            .unwrap();
        assert_eq!(result["depth"], MAX_DEPTH);
        assert_eq!(result["total_file_count"], 3);
    }

    #[tokio::test]
    async fn test_execute_nonexistent_path() {
        let result = tool()
            .execute(serde_json::json!({ "path": "/nonexistent/path/xyz" }))
            .await;
        assert!(matches!(result, Err(AgentError::FileNotFound(_))));
    }

    #[tokio::test]
    async fn test_execute_file_path() {
        let dir = TempDir::new().unwrap();
        let file_path = dir.path().join("test.rs");
        fs::write(&file_path, "a\nb\nc\n").unwrap();

        let result = tool()
            .execute(serde_json::json!({ "path": file_path.to_str().unwrap() }))
            .await
            .unwrap();

        assert_eq!(result["is_dir"], false);
        assert_eq!(result["file_count"], 1);
        assert_eq!(result["line_count"], 3);
    }

    #[tokio::test]
    async fn the_default_policy_refuses_the_path() {
        let dir = make_temp_tree();
        let result = ListFolderSummaryTool::new()
            .execute(serde_json::json!({ "path": dir.path().to_str().unwrap() }))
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
        policy
            .approval_required
            .insert("list_folder_summary".into());
        assert!(ListFolderSummaryTool::new()
            .with_policy(Arc::new(policy))
            .requires_approval());
    }

    #[test]
    fn build_tree_skips_hidden_entries() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join(".hidden.txt"), "x\n").unwrap();
        fs::write(dir.path().join("a.txt"), "1\n2\n").unwrap();

        let node = tree(dir.path(), 1);
        assert_eq!(node.file_count, 1);
        assert_eq!(node.line_count, 2);
        assert_eq!(node.children.len(), 1);
        assert_eq!(node.children[0].name, "a.txt");
    }

    #[test]
    fn build_tree_path_without_file_name_uses_full_path() {
        // `x/..` has no file name, so the node name is the full path.
        let node = tree(Path::new("does-not-exist/.."), 1);
        assert_eq!(node.name, "does-not-exist/..");
        assert_eq!(node.file_count, 0);
    }

    #[cfg(unix)]
    #[test]
    fn build_tree_does_not_follow_links() {
        let dir = make_temp_tree();
        std::os::unix::fs::symlink(".", dir.path().join("loop")).unwrap();
        std::os::unix::fs::symlink("missing-target", dir.path().join("dangling")).unwrap();

        let node = tree(dir.path(), 3);
        assert_eq!(node.file_count, 3);
        assert_eq!(node.line_count, 6);
        let link = node.children.iter().find(|c| c.name == "loop").unwrap();
        assert!(!link.is_dir);
        assert_eq!(link.file_count, 0);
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

        let result = ListFolderSummaryTool::new()
            .with_policy(guarded(dir.path(), 1024))
            .execute(serde_json::json!({ "path": dir.path().to_str().unwrap() }))
            .await
            .unwrap();
        let text = result.to_string();
        assert!(!text.contains("secrets"), "{text}");
        assert!(!text.contains("key.txt"), "{text}");
        assert_eq!(result["total_file_count"], 1, "{text}");
        assert_eq!(result["total_line_count"], 1, "{text}");
    }

    #[tokio::test]
    async fn a_file_above_max_file_bytes_is_not_read() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("big.txt"), "1\n2\n3\n4\n").unwrap();

        let result = ListFolderSummaryTool::new()
            .with_policy(guarded(dir.path(), 4))
            .execute(serde_json::json!({ "path": dir.path().to_str().unwrap() }))
            .await
            .unwrap();
        assert_eq!(result["total_line_count"], 0, "{result}");
        assert_eq!(result["truncated"], true, "{result}");
    }

    #[tokio::test]
    async fn a_single_file_above_max_file_bytes_is_not_read() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("big.txt");
        fs::write(&file, "1\n2\n3\n4\n").unwrap();

        let result = ListFolderSummaryTool::new()
            .with_policy(guarded(dir.path(), 4))
            .execute(serde_json::json!({ "path": file.to_str().unwrap() }))
            .await
            .unwrap();
        assert_eq!(result["line_count"], 0, "{result}");
        assert_eq!(result["truncated"], true, "{result}");
    }
}
