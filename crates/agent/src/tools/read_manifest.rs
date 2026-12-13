//! ReadManifestTool — parses workspace manifest files.
//!
//! Reads known workspace manifest files (`Cargo.toml`, `package.json`,
//! `pyproject.toml`) at a given directory path, extracting top-level components
//! and workspace members. An agent can use them to plan how to group a codebase.

use crate::error::{AgentError, AgentResult};
use crate::security::SecurityPolicy;
use crate::tools::file::{read_regular_file, without_bom};
use crate::tools::tool::{Tool, ToolParameter};
use crate::tools::walk::{self, Kind};
use async_trait::async_trait;
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;

/// Tool that reads workspace manifest files and extracts component information.
///
/// The path must pass `SecurityPolicy::checked_path`. A manifest that is a
/// symbolic link, or a directory with the name of a manifest, is not read
/// (#592). The tool reads at most `SecurityPolicy::max_file_bytes` of a
/// manifest, within `SecurityPolicy::file_timeout`. A manifest that it cannot
/// read gives an entry with an `error` field.
pub struct ReadManifestTool {
    policy: Arc<SecurityPolicy>,
}

impl ReadManifestTool {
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

impl Default for ReadManifestTool {
    fn default() -> Self {
        Self::new()
    }
}

/// A manifest parser: the file content in, a JSON summary or an error text out.
type Parser = fn(&str) -> Result<serde_json::Value, String>;

#[derive(Debug, Deserialize)]
struct ReadManifestArgs {
    path: String,
}

#[async_trait]
impl Tool for ReadManifestTool {
    fn name(&self) -> &str {
        "read_manifest"
    }

    fn description(&self) -> &str {
        "Read workspace manifest files (Cargo.toml, package.json, pyproject.toml) \
         at the given directory path. Returns workspace members and package \
         information to identify top-level codebase components."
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
            description: "Directory path to search for manifest files".to_string(),
            required: true,
            parameter_type: "string".to_string(),
        }]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: ReadManifestArgs = serde_json::from_value(arguments)?;
        let base = self.policy.checked_path(Path::new(&args.path))?;
        if !base.exists() {
            return Err(AgentError::FileNotFound(args.path));
        }

        let mut manifests: Vec<serde_json::Value> = Vec::new();

        let manifest_files: [(&str, Parser); 3] = [
            ("Cargo.toml", parse_cargo_toml),
            ("package.json", parse_package_json),
            ("pyproject.toml", parse_pyproject_toml),
        ];
        for (file, parse) in manifest_files {
            let path = base.join(file);
            if walk::kind(&path) != Kind::File {
                continue;
            }
            let entry = match read_regular_file(
                &path,
                self.policy.max_file_bytes,
                self.policy.file_timeout,
                "Manifest too large",
            )
            .await
            {
                Ok(content) => parse(without_bom(&content))
                    .unwrap_or_else(|e| serde_json::json!({ "file": file, "error": e })),
                Err(e) => serde_json::json!({ "file": file, "error": e.to_string() }),
            };
            manifests.push(entry);
        }

        if manifests.is_empty() {
            return Ok(serde_json::json!({
                "path": args.path,
                "manifests": [],
                "message": "No manifest files found (Cargo.toml, package.json, pyproject.toml). \
                            Proceed with directory structure analysis."
            }));
        }

        Ok(serde_json::json!({
            "path": args.path,
            "manifests": manifests
        }))
    }
}

// ============================================================
// Private parsers
// ============================================================

/// Parse `Cargo.toml` content and return a JSON summary.
fn parse_cargo_toml(content: &str) -> Result<serde_json::Value, String> {
    let parsed: toml::Value =
        toml::from_str(content).map_err(|e| format!("TOML parse error: {}", e))?;

    let package_name = parsed
        .get("package")
        .and_then(|p| p.get("name"))
        .and_then(|n| n.as_str())
        .map(|s| s.to_string());

    let mut workspace_members: Vec<String> = Vec::new();
    if let Some(workspace) = parsed.get("workspace") {
        if let Some(members) = workspace.get("members").and_then(|m| m.as_array()) {
            for member in members {
                if let Some(s) = member.as_str() {
                    workspace_members.push(s.to_string());
                }
            }
        }
    }

    let is_workspace = !workspace_members.is_empty();

    Ok(serde_json::json!({
        "file": "Cargo.toml",
        "type": "cargo",
        "package_name": package_name,
        "workspace_members": workspace_members,
        "is_workspace": is_workspace
    }))
}

/// Parse `package.json` content and return a JSON summary.
fn parse_package_json(content: &str) -> Result<serde_json::Value, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(content).map_err(|e| format!("JSON parse error: {}", e))?;

    let package_name = parsed
        .get("name")
        .and_then(|n| n.as_str())
        .map(|s| s.to_string());

    let mut workspace_members: Vec<String> = Vec::new();
    if let Some(ws) = parsed.get("workspaces") {
        // workspaces can be an array of globs or {"packages": [...]}
        if let Some(arr) = ws.as_array() {
            for w in arr {
                if let Some(s) = w.as_str() {
                    workspace_members.push(s.to_string());
                }
            }
        } else if let Some(packages) = ws.get("packages").and_then(|p| p.as_array()) {
            for p in packages {
                if let Some(s) = p.as_str() {
                    workspace_members.push(s.to_string());
                }
            }
        }
    }

    let is_workspace = !workspace_members.is_empty();

    Ok(serde_json::json!({
        "file": "package.json",
        "type": "npm",
        "package_name": package_name,
        "workspace_members": workspace_members,
        "is_workspace": is_workspace
    }))
}

/// Parse `pyproject.toml` content and return a JSON summary.
fn parse_pyproject_toml(content: &str) -> Result<serde_json::Value, String> {
    let parsed: toml::Value =
        toml::from_str(content).map_err(|e| format!("TOML parse error: {}", e))?;

    let package_name = parsed
        .get("project")
        .and_then(|p| p.get("name"))
        .and_then(|n| n.as_str())
        .map(|s| s.to_string());

    // Python projects rarely have workspace members in pyproject.toml,
    // but hatch build targets are surfaced as sub-packages.
    let mut workspace_members: Vec<String> = Vec::new();
    if let Some(tool) = parsed.get("tool") {
        if let Some(hatch) = tool.get("hatch") {
            if let Some(build) = hatch.get("build") {
                if let Some(targets) = build.get("targets").and_then(|t| t.as_table()) {
                    for key in targets.keys() {
                        workspace_members.push(key.clone());
                    }
                }
            }
        }
    }

    Ok(serde_json::json!({
        "file": "pyproject.toml",
        "type": "python",
        "package_name": package_name,
        "workspace_members": workspace_members,
        "is_workspace": false
    }))
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_manifest_can_start_with_a_byte_order_mark() {
        let dir = tempfile::tempdir().unwrap();
        for (file, text) in [
            ("Cargo.toml", "\u{feff}[package]\r\nname = \"a\"\r\n"),
            ("package.json", "\u{feff}{\"name\": \"a\"}"),
            ("pyproject.toml", "\u{feff}[project]\r\nname = \"a\"\r\n"),
        ] {
            std::fs::write(dir.path().join(file), text).unwrap();
        }
        let tool = ReadManifestTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let args = serde_json::json!({"path": dir.path()});
        let found = tool.execute(args).await.unwrap();
        for i in 0..3 {
            assert_eq!(found["manifests"][i]["package_name"], "a", "{found}");
        }
    }

    #[test]
    fn test_parse_cargo_toml_workspace() {
        let content = r#"
[workspace]
members = ["crates/agent", "crates/cli"]

[workspace.dependencies]
serde = "1"
"#;
        let result = parse_cargo_toml(content).unwrap();
        assert_eq!(result["type"], "cargo");
        assert_eq!(result["is_workspace"], true);
        let members = result["workspace_members"].as_array().unwrap();
        assert_eq!(members.len(), 2);
        assert_eq!(members[0], "crates/agent");
        assert_eq!(members[1], "crates/cli");
    }

    #[test]
    fn test_parse_cargo_toml_package() {
        let content = r#"
[package]
name = "my-crate"
version = "0.1.0"
edition = "2021"
"#;
        let result = parse_cargo_toml(content).unwrap();
        assert_eq!(result["package_name"], "my-crate");
        assert_eq!(result["is_workspace"], false);
        let members = result["workspace_members"].as_array().unwrap();
        assert!(members.is_empty());
    }

    #[test]
    fn test_parse_package_json_workspace() {
        let content = r#"{
  "name": "my-monorepo",
  "workspaces": ["packages/*", "apps/*"]
}"#;
        let result = parse_package_json(content).unwrap();
        assert_eq!(result["type"], "npm");
        assert_eq!(result["package_name"], "my-monorepo");
        assert_eq!(result["is_workspace"], true);
        let members = result["workspace_members"].as_array().unwrap();
        assert_eq!(members.len(), 2);
    }

    #[test]
    fn test_parse_package_json_workspace_object() {
        let content = r#"{
  "name": "root",
  "workspaces": { "packages": ["packages/a", "packages/b"] }
}"#;
        let result = parse_package_json(content).unwrap();
        let members = result["workspace_members"].as_array().unwrap();
        assert_eq!(members.len(), 2);
    }

    #[test]
    fn test_parse_pyproject_toml() {
        let content = r#"
[project]
name = "mylib"
version = "1.0.0"
"#;
        let result = parse_pyproject_toml(content).unwrap();
        assert_eq!(result["type"], "python");
        assert_eq!(result["package_name"], "mylib");
        assert_eq!(result["is_workspace"], false);
    }

    #[test]
    fn test_parse_cargo_toml_invalid() {
        let result = parse_cargo_toml("not valid toml !@#");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_package_json_invalid() {
        let result = parse_package_json("not valid json");
        assert!(result.is_err());
    }

    /// A wrong path is not a directory without a manifest (#1680).
    #[tokio::test]
    async fn a_path_that_does_not_exist_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("none").to_string_lossy().into_owned();
        let tool = ReadManifestTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let result = tool.execute(serde_json::json!({"path": path})).await;
        assert!(matches!(result, Err(AgentError::FileNotFound(p)) if p == path));
    }

    #[tokio::test]
    async fn test_execute_no_manifests() {
        let tool = ReadManifestTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let dir = tempfile::tempdir().unwrap();

        let result = tool
            .execute(serde_json::json!({ "path": dir.path() }))
            .await
            .unwrap();
        let manifests = result["manifests"].as_array().unwrap();
        assert!(manifests.is_empty());
        assert!(result["message"].as_str().is_some());
    }

    #[tokio::test]
    async fn the_default_policy_refuses_the_path() {
        let dir = tempfile::tempdir().unwrap();
        let result = ReadManifestTool::new()
            .execute(serde_json::json!({ "path": dir.path() }))
            .await;
        assert!(
            matches!(result, Err(crate::error::AgentError::PathNotAllowed(_))),
            "{result:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_linked_manifest_is_not_read() {
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(
            outside.path().join("Cargo.toml"),
            "[package]\nname = \"x\"\n",
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("Cargo.toml"),
            dir.path().join("Cargo.toml"),
        )
        .unwrap();

        let result = ReadManifestTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute(serde_json::json!({ "path": dir.path() }))
            .await
            .unwrap();
        assert!(result["manifests"].as_array().unwrap().is_empty());
    }

    #[test]
    fn the_tool_follows_the_approval_list() {
        let mut policy = SecurityPolicy::permissive();
        assert!(!ReadManifestTool::new()
            .with_policy(Arc::new(policy.clone()))
            .requires_approval());
        policy.approval_required.insert("read_manifest".into());
        assert!(ReadManifestTool::new()
            .with_policy(Arc::new(policy))
            .requires_approval());
    }

    #[tokio::test]
    async fn a_directory_named_like_a_manifest_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("Cargo.toml")).unwrap();
        std::fs::write(dir.path().join("package.json"), "{\"name\": \"web\"}").unwrap();

        let result = ReadManifestTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute(serde_json::json!({ "path": dir.path() }))
            .await
            .unwrap();
        let manifests = result["manifests"].as_array().unwrap();
        assert_eq!(manifests.len(), 1, "{result}");
        assert_eq!(manifests[0]["package_name"], "web");
    }

    #[tokio::test]
    async fn a_manifest_above_max_file_bytes_is_not_read() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Cargo.toml"), "[package]\nname = \"big\"\n").unwrap();
        std::fs::write(dir.path().join("package.json"), "{}").unwrap();
        let policy = SecurityPolicy::builder()
            .with_allowed_paths(vec![dir.path().to_path_buf()])
            .with_blocked_paths(vec![])
            .with_max_file_bytes(8)
            .build();

        let result = ReadManifestTool::new()
            .with_policy(Arc::new(policy))
            .execute(serde_json::json!({ "path": dir.path() }))
            .await
            .unwrap();
        let manifests = result["manifests"].as_array().unwrap();
        assert_eq!(manifests.len(), 2, "{result}");
        assert_eq!(manifests[0]["file"], "Cargo.toml");
        assert!(manifests[0]["error"]
            .as_str()
            .unwrap()
            .contains("too large"));
        assert!(manifests[0].get("package_name").is_none());
        assert_eq!(manifests[1]["file"], "package.json");
        assert!(manifests[1].get("error").is_none());
    }
}
