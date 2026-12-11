//! Integration tests that cover every non-test line of `list_folder_summary.rs`,
//! `read_manifest.rs` and `estimate_tokens.rs`. Each test asserts an exact value.

use std::fs;
use std::path::Path;

use std::sync::Arc;

use agent::{
    AgentError, EstimateTokensTool, ListFolderSummaryTool, ReadManifestTool, SecurityPolicy, Tool,
};

/// A policy that allows the temp dirs of these tests.
fn open() -> Arc<SecurityPolicy> {
    Arc::new(SecurityPolicy::permissive())
}
use serde_json::json;
use tempfile::tempdir;

fn p(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Write `body` to `path`, creating parent directories first.
fn put(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, body).unwrap();
}

async fn run_manifest(dir: &Path) -> serde_json::Value {
    ReadManifestTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(dir) }))
        .await
        .unwrap()
}

/// Create one manifest file in a fresh temp dir and return its first entry.
async fn first_entry(name: &str, body: &str) -> serde_json::Value {
    let dir = tempdir().unwrap();
    put(&dir.path().join(name), body);
    let result = run_manifest(dir.path()).await;
    result["manifests"][0].clone()
}

// ---------- metadata ----------

#[test]
fn list_folder_summary_metadata() {
    let tool = <ListFolderSummaryTool as Default>::default();
    assert_eq!(tool.name(), "list_folder_summary");
    assert_eq!(
        tool.description(),
        "Return a folder tree summary for the given path up to the specified depth. \
         Reports file count and line count per directory node to enable token \
         budget estimation without reading full file contents."
    );
    assert!(tool.is_idempotent());
    let params = tool.parameters();
    assert_eq!(params.len(), 2);
    assert_eq!(params[0].name, "path");
    assert_eq!(params[0].description, "Directory path to summarize");
    assert!(params[0].required);
    assert_eq!(params[0].parameter_type, "string");
    assert_eq!(params[1].name, "depth");
    assert_eq!(
        params[1].description,
        "Maximum depth to traverse (default: 2)"
    );
    assert!(!params[1].required);
    assert_eq!(params[1].parameter_type, "integer");
    assert_eq!(
        ListFolderSummaryTool::new().with_policy(open()).name(),
        "list_folder_summary"
    );
}

#[test]
fn read_manifest_metadata() {
    let tool = <ReadManifestTool as Default>::default();
    assert_eq!(tool.name(), "read_manifest");
    assert_eq!(
        tool.description(),
        "Read workspace manifest files (Cargo.toml, package.json, pyproject.toml) \
         at the given directory path. Returns workspace members and package \
         information to identify top-level codebase components."
    );
    assert!(tool.is_idempotent());
    let params = tool.parameters();
    assert_eq!(params.len(), 1);
    assert_eq!(params[0].name, "path");
    assert_eq!(
        params[0].description,
        "Directory path to search for manifest files"
    );
    assert!(params[0].required);
    assert_eq!(params[0].parameter_type, "string");
    assert_eq!(
        ReadManifestTool::new().with_policy(open()).name(),
        "read_manifest"
    );
}

#[test]
fn estimate_tokens_metadata() {
    let tool = <EstimateTokensTool as Default>::default();
    assert_eq!(tool.name(), "estimate_tokens");
    assert_eq!(
        tool.description(),
        "Estimate the number of tokens for a file or directory by counting total lines \
         and applying a heuristic multiplier (lines × 3). Use this to determine whether \
         a directory fits within the token budget before assigning it to a spec group."
    );
    assert!(tool.is_idempotent());
    let params = tool.parameters();
    assert_eq!(params.len(), 1);
    assert_eq!(params[0].name, "path");
    assert_eq!(
        params[0].description,
        "File or directory path to estimate tokens for"
    );
    assert!(params[0].required);
    assert_eq!(params[0].parameter_type, "string");
    assert_eq!(
        EstimateTokensTool::new().with_policy(open()).name(),
        "estimate_tokens"
    );
}

// ---------- bad arguments ----------

#[tokio::test]
async fn list_folder_summary_missing_path() {
    let result = ListFolderSummaryTool::new()
        .with_policy(open())
        .execute(json!({}))
        .await;
    assert!(matches!(&result, Err(AgentError::SerializationError(_))));
}

#[tokio::test]
async fn list_folder_summary_bad_depth_type() {
    let result = ListFolderSummaryTool::new()
        .with_policy(open())
        .execute(json!({ "path": "x", "depth": "two" }))
        .await;
    assert!(matches!(&result, Err(AgentError::SerializationError(_))));
}

#[tokio::test]
async fn read_manifest_missing_path() {
    let result = ReadManifestTool::new()
        .with_policy(open())
        .execute(json!({}))
        .await;
    assert!(matches!(&result, Err(AgentError::SerializationError(_))));
}

#[tokio::test]
async fn estimate_tokens_missing_path() {
    let result = EstimateTokensTool::new()
        .with_policy(open())
        .execute(json!({}))
        .await;
    assert!(matches!(&result, Err(AgentError::SerializationError(_))));
}

// ---------- read_manifest ----------

#[tokio::test]
async fn read_manifest_all_three_files() {
    let dir = tempdir().unwrap();
    put(
        &dir.path().join("Cargo.toml"),
        "[workspace]\nmembers = [\"a\", \"b\"]\n",
    );
    put(
        &dir.path().join("package.json"),
        r#"{"name":"web","workspaces":["x/*"]}"#,
    );
    put(
        &dir.path().join("pyproject.toml"),
        "[project]\nname = \"pylib\"\n\n[tool.hatch.build.targets.wheel]\n\
         packages = [\"src\"]\n\n[tool.hatch.build.targets.sdist]\n",
    );
    let result = run_manifest(dir.path()).await;
    assert_eq!(result["path"], p(dir.path()));
    assert!(result.get("message").is_none());

    let m = result["manifests"].as_array().unwrap();
    assert_eq!(m.len(), 3);
    assert_eq!(
        m[0],
        json!({
            "file": "Cargo.toml",
            "type": "cargo",
            "package_name": null,
            "workspace_members": ["a", "b"],
            "is_workspace": true
        })
    );
    assert_eq!(
        m[1],
        json!({
            "file": "package.json",
            "type": "npm",
            "package_name": "web",
            "workspace_members": ["x/*"],
            "is_workspace": true
        })
    );
    assert_eq!(m[2]["package_name"], "pylib");
    assert_eq!(m[2]["is_workspace"], false);
    assert_eq!(m[2]["type"], "python");
    let mut targets: Vec<String> = m[2]["workspace_members"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    targets.sort();
    assert_eq!(targets, vec!["sdist", "wheel"]);
}

#[tokio::test]
async fn read_manifest_invalid_files_give_error_entries() {
    let dir = tempdir().unwrap();
    put(&dir.path().join("Cargo.toml"), "not valid toml !@#");
    put(&dir.path().join("package.json"), "not valid json");
    put(&dir.path().join("pyproject.toml"), "= nope");
    let result = run_manifest(dir.path()).await;
    let m = result["manifests"].as_array().unwrap();
    assert_eq!(m.len(), 3);
    assert_eq!(m[0]["file"], "Cargo.toml");
    assert!(m[0]["error"]
        .as_str()
        .unwrap()
        .starts_with("TOML parse error:"));
    assert_eq!(m[1]["file"], "package.json");
    assert!(m[1]["error"]
        .as_str()
        .unwrap()
        .starts_with("JSON parse error:"));
    assert_eq!(m[2]["file"], "pyproject.toml");
    assert!(m[2]["error"]
        .as_str()
        .unwrap()
        .starts_with("TOML parse error:"));
}

#[tokio::test]
async fn read_manifest_cargo_members_skip_non_strings() {
    let entry = first_entry("Cargo.toml", "[workspace]\nmembers = [\"a\", 7]\n").await;
    assert_eq!(entry["workspace_members"], json!(["a"]));
    assert_eq!(entry["is_workspace"], true);
}

#[tokio::test]
async fn read_manifest_npm_array_members_skip_non_strings() {
    let entry = first_entry("package.json", r#"{"workspaces":["p",3]}"#).await;
    assert_eq!(entry["workspace_members"], json!(["p"]));
    assert_eq!(entry["is_workspace"], true);
    assert!(entry["package_name"].is_null());
}

#[tokio::test]
async fn read_manifest_npm_object_members_skip_non_strings() {
    let entry = first_entry(
        "package.json",
        r#"{"name":"o","workspaces":{"packages":["q",5]}}"#,
    )
    .await;
    assert_eq!(entry["package_name"], "o");
    assert_eq!(entry["workspace_members"], json!(["q"]));
    assert_eq!(entry["is_workspace"], true);
}

#[tokio::test]
async fn read_manifest_package_without_workspace() {
    let entry = first_entry("Cargo.toml", "[package]\nname = \"solo\"\n").await;
    assert_eq!(entry["package_name"], "solo");
    assert_eq!(entry["workspace_members"], json!([]));
    assert_eq!(entry["is_workspace"], false);
}

#[tokio::test]
async fn read_manifest_npm_string_workspaces_is_not_a_workspace() {
    let entry = first_entry("package.json", r#"{"name":"solo","workspaces":"bad"}"#).await;
    assert_eq!(entry["workspace_members"], json!([]));
    assert_eq!(entry["is_workspace"], false);
}

#[tokio::test]
async fn read_manifest_pyproject_without_targets() {
    let hatch = first_entry("pyproject.toml", "[tool.hatch]\n").await;
    assert_eq!(hatch["workspace_members"], json!([]));
    let build = first_entry("pyproject.toml", "[tool.hatch.build]\n").await;
    assert_eq!(build["workspace_members"], json!([]));
    assert_eq!(build["is_workspace"], false);
}

#[tokio::test]
async fn read_manifest_skips_a_directory_named_cargo() {
    let dir = tempdir().unwrap();
    fs::create_dir(dir.path().join("Cargo.toml")).unwrap();
    let result = ReadManifestTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(dir.path()) }))
        .await
        .unwrap();
    assert!(result["manifests"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn read_manifest_skips_a_directory_named_package_json() {
    let dir = tempdir().unwrap();
    fs::create_dir(dir.path().join("package.json")).unwrap();
    let result = ReadManifestTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(dir.path()) }))
        .await
        .unwrap();
    assert!(result["manifests"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn read_manifest_skips_a_directory_named_pyproject() {
    let dir = tempdir().unwrap();
    fs::create_dir(dir.path().join("pyproject.toml")).unwrap();
    let result = ReadManifestTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(dir.path()) }))
        .await
        .unwrap();
    assert!(result["manifests"].as_array().unwrap().is_empty());
}

// ---------- list_folder_summary ----------

#[tokio::test]
async fn list_folder_summary_skips_hidden_entries() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    put(&root.join(".hidden/inner.txt"), "a\nb\n");
    put(&root.join(".secret"), "s\n");
    put(&root.join("vis/x.txt"), "1\n");
    put(&root.join("vis/.dot"), "d\n");
    put(&root.join("top.txt"), "t\n");

    let r = ListFolderSummaryTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(root), "depth": 1 }))
        .await
        .unwrap();
    assert_eq!(r["total_file_count"], 2);
    assert_eq!(r["total_line_count"], 2);
    let kids = r["tree"]["children"].as_array().unwrap();
    assert_eq!(kids.len(), 2);
    assert_eq!(kids[0]["name"], "top.txt");
    assert_eq!(kids[1]["name"], "vis");
    assert!(kids[1]["children"].as_array().unwrap().is_empty());
    assert_eq!(kids[1]["file_count"], 1);
}

#[tokio::test]
async fn list_folder_summary_default_depth_is_two() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    put(&root.join("a/b/c.txt"), "1\n2\n");

    let r = ListFolderSummaryTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(root) }))
        .await
        .unwrap();
    assert_eq!(r["depth"], 2);
    let a = &r["tree"]["children"][0];
    assert_eq!(a["name"], "a");
    let b = &a["children"][0];
    assert_eq!(b["name"], "b");
    assert!(b["children"].as_array().unwrap().is_empty());
    assert_eq!(r["total_file_count"], 1);
    assert_eq!(r["total_line_count"], 2);
}

#[tokio::test]
async fn list_folder_summary_depth_zero() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    put(&root.join("a/b/c.txt"), "1\n2\n");

    let r = ListFolderSummaryTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(root), "depth": 0 }))
        .await
        .unwrap();
    assert!(r["tree"]["children"].as_array().unwrap().is_empty());
    assert_eq!(r["total_file_count"], 1);
}

#[tokio::test]
async fn list_folder_summary_missing_path_exact_error() {
    let dir = tempdir().unwrap();
    let missing = dir.path().join("missing");
    let r = ListFolderSummaryTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(&missing) }))
        .await
        .unwrap();
    assert_eq!(
        r,
        json!({
            "path": p(&missing),
            "error": format!("Path does not exist: {}", p(&missing))
        })
    );
}

#[tokio::test]
async fn list_folder_summary_single_file() {
    let dir = tempdir().unwrap();
    let file = dir.path().join("f.txt");
    put(&file, "a\nb\n");

    let r = ListFolderSummaryTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(&file) }))
        .await
        .unwrap();
    assert_eq!(
        r,
        json!({
            "path": p(&file),
            "is_dir": false,
            "file_count": 1,
            "line_count": 2,
            "truncated": false
        })
    );
}

#[tokio::test]
async fn list_folder_summary_empty_dir() {
    let dir = tempdir().unwrap();
    let r = ListFolderSummaryTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(dir.path()) }))
        .await
        .unwrap();
    assert_eq!(r["total_file_count"], 0);
    assert_eq!(r["total_line_count"], 0);
    assert_eq!(r["tree"]["is_dir"], true);
    assert_eq!(r["tree"]["children"], json!([]));
}

// ---------- estimate_tokens ----------

#[tokio::test]
async fn estimate_tokens_exact_result() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    put(&root.join("a.txt"), "1\n2\n3\n");
    put(&root.join("sub/b.txt"), "x\n");
    put(&root.join(".h"), "y\n");

    let r = EstimateTokensTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(root) }))
        .await
        .unwrap();
    assert_eq!(r["path"], p(root));
    assert_eq!(r["file_count"], 2);
    assert_eq!(r["line_count"], 4);
    assert_eq!(r["estimated_tokens"], 12);
    assert_eq!(r["heuristic"], "lines × 3");
}

#[tokio::test]
async fn estimate_tokens_missing_path_exact_error() {
    let dir = tempdir().unwrap();
    let missing = dir.path().join("missing");
    let r = EstimateTokensTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(&missing) }))
        .await
        .unwrap();
    assert_eq!(
        r,
        json!({
            "path": p(&missing),
            "error": format!("Path does not exist: {}", p(&missing))
        })
    );
}

#[tokio::test]
async fn estimate_tokens_empty_dir() {
    let dir = tempdir().unwrap();
    let r = EstimateTokensTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(dir.path()) }))
        .await
        .unwrap();
    assert_eq!(r["file_count"], 0);
    assert_eq!(r["line_count"], 0);
    assert_eq!(r["estimated_tokens"], 0);
}

// ---------- manifest branches without members ----------

#[tokio::test]
async fn read_manifest_cargo_workspace_without_members() {
    let entry = first_entry(
        "Cargo.toml",
        "[package]\nname = \"p\"\n[workspace]\nresolver = \"2\"\n",
    )
    .await;
    assert_eq!(entry["workspace_members"], json!([]));
    assert_eq!(entry["is_workspace"], false);
}

#[tokio::test]
async fn read_manifest_npm_workspaces_object_without_packages() {
    let entry = first_entry(
        "package.json",
        r#"{"name": "n", "workspaces": {"nohoist": ["x"]}}"#,
    )
    .await;
    assert_eq!(entry["workspace_members"], json!([]));
    assert_eq!(entry["is_workspace"], false);
}

#[tokio::test]
async fn read_manifest_pyproject_tool_without_hatch() {
    let entry = first_entry(
        "pyproject.toml",
        "[project]\nname = \"py\"\n[tool.black]\nline-length = 88\n",
    )
    .await;
    assert_eq!(entry["workspace_members"], json!([]));
}

#[tokio::test]
async fn read_manifest_pyproject_without_tool_table() {
    let entry = first_entry("pyproject.toml", "[project]\nname = \"py\"\n").await;
    assert_eq!(
        entry,
        json!({
            "file": "pyproject.toml",
            "type": "python",
            "package_name": "py",
            "workspace_members": [],
            "is_workspace": false
        })
    );
}

// ---------- hidden entry below the depth limit ----------

#[tokio::test]
async fn list_folder_summary_hidden_entry_below_depth_is_skipped() {
    let dir = tempdir().unwrap();
    let root = dir.path().join("d");
    put(&root.join("sub").join(".hidden.txt"), "1\n2\n");
    put(&root.join("sub").join("a.txt"), "1\n2\n3\n");

    let r = ListFolderSummaryTool::new()
        .with_policy(open())
        .execute(json!({ "path": p(&root), "depth": 0 }))
        .await
        .unwrap();
    assert_eq!(r["total_file_count"], 1);
    assert_eq!(r["total_line_count"], 3);
}

#[tokio::test]
async fn read_manifest_npm_without_workspaces_key() {
    let entry = first_entry("package.json", r#"{"name": "solo"}"#).await;
    assert_eq!(entry["package_name"], "solo");
    assert_eq!(entry["workspace_members"], json!([]));
    assert_eq!(entry["is_workspace"], false);
}
