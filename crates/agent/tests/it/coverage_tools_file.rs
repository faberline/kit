//! Integration tests that cover every non-test line of `src/tools/file.rs`.
//! Each test asserts an exact value or an exact error text.

use std::path::Path;
use std::sync::Arc;

use agent::{
    AgentError, EditFileTool, GlobTool, GrepTool, ReadFileTool, SecurityPolicy, Tool, WriteFileTool,
};
use serde_json::json;

fn allow_dir(dir: &Path) -> Arc<SecurityPolicy> {
    Arc::new(
        SecurityPolicy::builder()
            .with_allowed_paths(vec![dir.to_path_buf()])
            .build(),
    )
}

fn small_policy(dir: &Path, max: usize) -> Arc<SecurityPolicy> {
    Arc::new(
        SecurityPolicy::builder()
            .with_allowed_paths(vec![dir.to_path_buf()])
            .with_max_file_bytes(max)
            .build(),
    )
}

fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

// ---------- metadata ----------

#[tokio::test]
async fn read_file_tool_metadata() {
    let tool = ReadFileTool::default();
    assert_eq!(tool.name(), "read_file");
    assert_eq!(
        tool.description(),
        "Read the contents of a file. Returns content with line numbers."
    );
    assert!(tool.is_idempotent());
    let params = tool.parameters();
    assert_eq!(params.len(), 3);
    assert_eq!(params[0].name, "file_path");
    assert!(params[0].required);
    assert_eq!(params[0].parameter_type, "string");
    assert_eq!(params[1].name, "offset");
    assert!(!params[1].required);
    assert_eq!(params[1].parameter_type, "integer");
    assert_eq!(params[2].name, "limit");
    assert!(!params[2].required);
    assert_eq!(params[2].parameter_type, "integer");
    assert_eq!(ReadFileTool::new().name(), "read_file");
}

#[tokio::test]
async fn write_file_tool_metadata() {
    let tool = WriteFileTool::default();
    assert_eq!(tool.name(), "write_file");
    assert_eq!(
        tool.description(),
        "Write content to a file. Creates the file if it doesn't exist."
    );
    assert!(!tool.is_idempotent());
    let params = tool.parameters();
    let names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, vec!["file_path", "content"]);
    assert!(params.iter().all(|p| p.required));
    assert_eq!(WriteFileTool::new().name(), "write_file");
}

#[tokio::test]
async fn edit_file_tool_metadata() {
    let tool = EditFileTool::default();
    assert_eq!(tool.name(), "edit_file");
    assert_eq!(
        tool.description(),
        "Edit a file by replacing old_string with new_string."
    );
    let params = tool.parameters();
    let names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["file_path", "old_string", "new_string", "replace_all"]
    );
    assert!(!params[3].required);
    assert_eq!(params[3].parameter_type, "boolean");
    assert_eq!(EditFileTool::new().name(), "edit_file");
}

#[tokio::test]
async fn glob_tool_metadata() {
    let tool = GlobTool::default();
    assert_eq!(tool.name(), "glob");
    assert_eq!(tool.description(), "Find files matching a glob pattern.");
    assert!(tool.is_idempotent());
    let params = tool.parameters();
    let names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, vec!["pattern", "path"]);
    assert!(params[0].required);
    assert!(!params[1].required);
    assert_eq!(GlobTool::new().name(), "glob");
}

#[tokio::test]
async fn grep_tool_metadata() {
    let tool = GrepTool::default();
    assert_eq!(tool.name(), "grep");
    assert_eq!(
        tool.description(),
        "Search file contents using a regex pattern."
    );
    assert!(tool.is_idempotent());
    let params = tool.parameters();
    let names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, vec!["pattern", "path", "file_type", "context"]);
    assert!(params[0].required);
    assert_eq!(GrepTool::new().name(), "grep");
}

// ---------- ReadFileTool ----------

#[tokio::test]
async fn read_file_offset_and_limit() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "a\nb\nc\nd\ne").unwrap();
    let tool = ReadFileTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"file_path": path_string(&path), "offset": 1, "limit": 2}))
        .await
        .unwrap();

    assert_eq!(out["content"], "     2\tb\n     3\tc");
    assert_eq!(out["total_lines"], 5);
    assert_eq!(out["offset"], 1);
    assert_eq!(out["limit"], 2);
    assert_eq!(out["truncated"], true);
}

#[tokio::test]
async fn read_file_offset_past_end() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "a\nb\nc\nd\ne").unwrap();
    let tool = ReadFileTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"file_path": path_string(&path), "offset": 99}))
        .await
        .unwrap();

    assert_eq!(out["content"], "");
    assert_eq!(out["offset"], 5);
    assert_eq!(out["limit"], 0);
    assert_eq!(out["truncated"], false);
}

#[tokio::test]
async fn read_file_missing_file() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("missing.txt");
    let tool = ReadFileTool::new().with_policy(allow_dir(dir.path()));

    let err = tool
        .execute(json!({"file_path": path_string(&path)}))
        .await
        .unwrap_err();

    match err {
        AgentError::FileNotFound(p) => assert_eq!(p, path_string(&path)),
        other => panic!("expected FileNotFound, got {other:?}"),
    }
}

#[tokio::test]
async fn read_file_too_large_exact_error() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("big.txt");
    std::fs::write(&path, "a".repeat(20)).unwrap();
    let tool = ReadFileTool::new()
        .with_max_file_size(10)
        .with_policy(allow_dir(dir.path()));

    let err = tool
        .execute(json!({"file_path": path_string(&path)}))
        .await
        .unwrap_err();

    assert_eq!(
        err.to_string(),
        "Invalid arguments: File too large: 20 bytes (max: 10 bytes)"
    );
}

#[tokio::test]
async fn read_file_bad_arguments() {
    let tool = ReadFileTool::new();
    // `file_path` is required, so this must fail to deserialize.
    assert!(tool.execute(json!({"offset": 1})).await.is_err());
}

// ---------- WriteFileTool ----------

#[tokio::test]
async fn write_file_creates_parent_dirs_and_reports_counts() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("sub").join("deep").join("f.txt");
    let tool = WriteFileTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"file_path": path_string(&path), "content": "a\nb\n"}))
        .await
        .unwrap();

    assert_eq!(out["success"], true);
    assert_eq!(out["file_path"], path_string(&path));
    assert_eq!(out["lines_written"], 2);
    assert_eq!(out["bytes_written"], 4);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "a\nb\n");
}

#[tokio::test]
async fn write_file_over_limit_exact_error() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("big.txt");
    let tool = WriteFileTool::new().with_policy(small_policy(dir.path(), 10));

    let err = tool
        .execute(json!({"file_path": path_string(&path), "content": "x".repeat(11)}))
        .await
        .unwrap_err();

    assert_eq!(
        err.to_string(),
        "Invalid arguments: Content too large: 11 bytes (max: 10 bytes)"
    );
    assert!(!path.exists());
}

// ---------- EditFileTool ----------

#[tokio::test]
async fn edit_file_missing_file() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("nope.txt");
    let tool = EditFileTool::new().with_policy(allow_dir(dir.path()));

    let err = tool
        .execute(json!({
            "file_path": path_string(&path),
            "old_string": "a",
            "new_string": "b"
        }))
        .await
        .unwrap_err();

    match err {
        AgentError::FileNotFound(p) => assert_eq!(p, path_string(&path)),
        other => panic!("expected FileNotFound, got {other:?}"),
    }
}

#[tokio::test]
async fn edit_file_old_string_not_found_short() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "hello").unwrap();
    let tool = EditFileTool::new().with_policy(allow_dir(dir.path()));

    let err = tool
        .execute(json!({
            "file_path": path_string(&path),
            "old_string": "zzz",
            "new_string": "y"
        }))
        .await
        .unwrap_err();

    assert_eq!(
        err.to_string(),
        "Edit failed: old_string not found in file: 'zzz'"
    );
}

#[tokio::test]
async fn edit_file_old_string_not_found_long_ascii() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "hello").unwrap();
    let tool = EditFileTool::new().with_policy(allow_dir(dir.path()));
    let long = "a".repeat(60);

    let err = tool
        .execute(json!({
            "file_path": path_string(&path),
            "old_string": long,
            "new_string": "y"
        }))
        .await
        .unwrap_err();

    assert_eq!(
        err.to_string(),
        format!(
            "Edit failed: old_string not found in file: '{}...'",
            "a".repeat(50)
        )
    );
}

#[tokio::test]
async fn edit_file_multiple_matches_refused() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "x x x").unwrap();
    let tool = EditFileTool::new().with_policy(allow_dir(dir.path()));

    let err = tool
        .execute(json!({
            "file_path": path_string(&path),
            "old_string": "x",
            "new_string": "y"
        }))
        .await
        .unwrap_err();

    assert_eq!(
        err.to_string(),
        "Edit failed: old_string found 3 times. Use replace_all=true or provide more context."
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "x x x");
}

#[tokio::test]
async fn edit_file_replace_all() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "x x x").unwrap();
    let tool = EditFileTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({
            "file_path": path_string(&path),
            "old_string": "x",
            "new_string": "y",
            "replace_all": true
        }))
        .await
        .unwrap();

    assert_eq!(out["success"], true);
    assert_eq!(out["replacements"], 3);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "y y y");
}

#[tokio::test]
async fn edit_file_single_replacement_reports_one() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "x y").unwrap();
    let tool = EditFileTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({
            "file_path": path_string(&path),
            "old_string": "x",
            "new_string": "z"
        }))
        .await
        .unwrap();

    assert_eq!(out["replacements"], 1);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "z y");
}

#[tokio::test]
async fn edit_file_existing_content_too_large() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "a".repeat(20)).unwrap();
    let tool = EditFileTool::new().with_policy(small_policy(dir.path(), 10));

    let err = tool
        .execute(json!({
            "file_path": path_string(&path),
            "old_string": "a",
            "new_string": "b"
        }))
        .await
        .unwrap_err();

    assert_eq!(
        err.to_string(),
        "Invalid arguments: Content too large: 20 bytes (max: 10 bytes)"
    );
}

#[tokio::test]
async fn edit_file_result_too_large() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "abc").unwrap();
    let tool = EditFileTool::new().with_policy(small_policy(dir.path(), 10));

    let err = tool
        .execute(json!({
            "file_path": path_string(&path),
            "old_string": "abc",
            "new_string": "x".repeat(11)
        }))
        .await
        .unwrap_err();

    assert_eq!(
        err.to_string(),
        "Invalid arguments: Content too large: 11 bytes (max: 10 bytes)"
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "abc");
}

// ---------- GlobTool ----------

#[tokio::test]
async fn glob_matches_sorted() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("b.rs"), "").unwrap();
    std::fs::write(dir.path().join("a.rs"), "").unwrap();
    std::fs::write(dir.path().join("c.txt"), "").unwrap();
    let tool = GlobTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"pattern": "*.rs", "path": path_string(dir.path())}))
        .await
        .unwrap();

    let a = path_string(&dir.path().join("a.rs"));
    let b = path_string(&dir.path().join("b.rs"));
    assert_eq!(out["matches"], json!([a, b]));
    assert_eq!(out["count"], 2);
    assert_eq!(out["truncated"], false);
}

// Linux file systems accept a file name that is not UTF-8. APFS on macOS
// refuses it, so this test runs only on Linux (the CI coverage job).
#[cfg(target_os = "linux")]
#[tokio::test]
async fn glob_skips_a_path_that_is_not_utf8() {
    use std::os::unix::ffi::OsStrExt;
    let dir = tempdir().unwrap();
    let bad = std::ffi::OsStr::from_bytes(b"bad\xff.rs");
    std::fs::write(dir.path().join(bad), "").unwrap();
    std::fs::write(dir.path().join("ok.rs"), "").unwrap();
    let tool = GlobTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"pattern": "*.rs", "path": path_string(dir.path())}))
        .await
        .unwrap();

    let ok = path_string(&dir.path().join("ok.rs"));
    assert_eq!(out["matches"], json!([ok]));
    assert_eq!(out["count"], 1);
}

#[tokio::test]
async fn glob_truncates_at_max_results() {
    let dir = tempdir().unwrap();
    for name in ["1.rs", "2.rs", "3.rs"] {
        std::fs::write(dir.path().join(name), "").unwrap();
    }
    let tool = GlobTool::new()
        .with_max_results(2)
        .with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"pattern": "*.rs", "path": path_string(dir.path())}))
        .await
        .unwrap();

    assert_eq!(out["count"], 2);
    assert_eq!(out["truncated"], true);
}

#[tokio::test]
async fn glob_invalid_pattern() {
    let dir = tempdir().unwrap();
    let tool = GlobTool::new().with_policy(allow_dir(dir.path()));

    let err = tool
        .execute(json!({"pattern": "[abc", "path": path_string(dir.path())}))
        .await
        .unwrap_err();

    assert!(matches!(err, AgentError::PatternError(_)));
}

#[tokio::test]
async fn glob_default_path_is_current_dir() {
    // cargo runs integration tests in the crate directory, which has Cargo.toml.
    let out = GlobTool::new()
        .with_policy(allow_dir(&std::env::current_dir().unwrap()))
        .execute(json!({"pattern": "Cargo.toml"}))
        .await
        .unwrap();

    assert!(out["count"].as_u64().unwrap() >= 1);
}

// ---------- GrepTool ----------

#[tokio::test]
async fn grep_finds_match_with_context() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "l1\nl2\nl3\nl4\nl5").unwrap();
    let tool = GrepTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({
            "pattern": "l3",
            "path": path_string(dir.path()),
            "context": 1
        }))
        .await
        .unwrap();

    assert_eq!(out["count"], 1);
    let m = &out["matches"][0];
    assert_eq!(m["line_number"], 3);
    assert_eq!(m["content"], "l3");
    let ctx = m["context"].as_array().unwrap();
    assert_eq!(ctx.len(), 3);
    assert_eq!(ctx[0]["line_number"], 2);
    assert_eq!(ctx[0]["is_match"], false);
    assert_eq!(ctx[1]["line_number"], 3);
    assert_eq!(ctx[1]["is_match"], true);
    assert_eq!(ctx[2]["line_number"], 4);
    assert_eq!(ctx[2]["is_match"], false);
}

#[tokio::test]
async fn grep_default_context_is_two() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "l1\nl2\nl3\nl4\nl5").unwrap();
    let tool = GrepTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"pattern": "l1", "path": path_string(dir.path())}))
        .await
        .unwrap();

    let ctx = out["matches"][0]["context"].as_array().unwrap();
    assert_eq!(ctx.len(), 3);
    assert_eq!(ctx[0]["line_number"], 1);
    assert_eq!(ctx[2]["line_number"], 3);
}

#[tokio::test]
async fn grep_truncates_at_max_matches() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "m\nm\nm").unwrap();
    let tool = GrepTool::new()
        .with_max_matches(2)
        .with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"pattern": "m", "path": path_string(dir.path())}))
        .await
        .unwrap();

    assert_eq!(out["count"], 2);
    assert_eq!(out["truncated"], true);
}

#[tokio::test]
async fn grep_stops_walk_at_max_matches() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "m").unwrap();
    std::fs::write(dir.path().join("b.txt"), "m").unwrap();
    let tool = GrepTool::new()
        .with_max_matches(1)
        .with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"pattern": "m", "path": path_string(dir.path())}))
        .await
        .unwrap();

    assert_eq!(out["count"], 1);
    assert_eq!(out["truncated"], true);
}

#[tokio::test]
async fn grep_invalid_regex() {
    let dir = tempdir().unwrap();
    let tool = GrepTool::new().with_policy(allow_dir(dir.path()));

    let err = tool
        .execute(json!({"pattern": "(", "path": path_string(dir.path())}))
        .await
        .unwrap_err();

    assert!(matches!(err, AgentError::PatternError(_)));
}

/// Writes one file per name, each holding the word `needle`, and returns the
/// number of matches when `file_type` filters the search.
async fn grep_count(names: &[&str], file_type: &str) -> u64 {
    let dir = tempdir().unwrap();
    for name in names {
        std::fs::write(dir.path().join(name), "needle\n").unwrap();
    }
    let out = GrepTool::new()
        .with_policy(allow_dir(dir.path()))
        .execute(json!({
            "pattern": "needle",
            "path": path_string(dir.path()),
            "file_type": file_type
        }))
        .await
        .unwrap();
    out["count"].as_u64().unwrap()
}

#[tokio::test]
async fn grep_file_type_rust_aliases() {
    assert_eq!(grep_count(&["a.rs", "b.txt"], "rs").await, 1);
    assert_eq!(grep_count(&["a.rs", "b.txt"], "rust").await, 1);
}

#[tokio::test]
async fn grep_file_type_typescript_aliases() {
    assert_eq!(grep_count(&["a.ts", "b.tsx", "c.js"], "ts").await, 2);
    assert_eq!(
        grep_count(&["a.ts", "b.tsx", "c.js"], "typescript").await,
        2
    );
}

#[tokio::test]
async fn grep_file_type_javascript_aliases() {
    assert_eq!(grep_count(&["a.js", "b.jsx", "c.ts"], "js").await, 2);
    assert_eq!(
        grep_count(&["a.js", "b.jsx", "c.ts"], "javascript").await,
        2
    );
}

#[tokio::test]
async fn grep_file_type_python_aliases() {
    assert_eq!(grep_count(&["a.py", "b.rs"], "py").await, 1);
    assert_eq!(grep_count(&["a.py", "b.rs"], "python").await, 1);
}

#[tokio::test]
async fn grep_file_type_go() {
    assert_eq!(grep_count(&["a.go", "b.rs"], "go").await, 1);
}

#[tokio::test]
async fn grep_file_type_java() {
    assert_eq!(grep_count(&["A.java", "b.rs"], "java").await, 1);
}

#[tokio::test]
async fn grep_file_type_c_and_cpp_aliases() {
    let names = ["a.c", "b.cpp", "c.h", "d.hpp", "e.rs"];
    assert_eq!(grep_count(&names, "c").await, 4);
    assert_eq!(grep_count(&names, "cpp").await, 4);
}

#[tokio::test]
async fn grep_file_type_falls_back_to_exact_extension() {
    assert_eq!(grep_count(&["a.md", "b.txt"], "md").await, 1);
}

#[tokio::test]
async fn grep_file_type_skips_file_without_extension() {
    assert_eq!(grep_count(&["README"], "md").await, 0);
}

#[tokio::test]
async fn grep_skips_binary_file() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("bin.dat"), [0xff, 0xfe, 0x00]).unwrap();
    std::fs::write(dir.path().join("ok.txt"), "needle\n").unwrap();
    let tool = GrepTool::new().with_policy(allow_dir(dir.path()));

    let out = tool
        .execute(json!({"pattern": "needle", "path": path_string(dir.path())}))
        .await
        .unwrap();

    assert_eq!(out["count"], 1);
}

#[tokio::test]
async fn grep_default_path_is_current_dir() {
    // cargo runs integration tests in the crate directory, which has Cargo.toml.
    let out = GrepTool::new()
        .with_policy(allow_dir(&std::env::current_dir().unwrap()))
        .execute(json!({"pattern": "^name = ", "file_type": "toml"}))
        .await
        .unwrap();

    assert!(out["count"].as_u64().unwrap() >= 1);
}

// ---------- GlobTool and GrepTool policy (issue #518) ----------

/// Allows `allowed` and blocks `blocked`.
fn allow_and_block(allowed: &Path, blocked: &Path) -> Arc<SecurityPolicy> {
    Arc::new(
        SecurityPolicy::builder()
            .with_allowed_paths(vec![allowed.to_path_buf()])
            .with_blocked_paths(vec![blocked.to_path_buf()])
            .build(),
    )
}

#[tokio::test]
async fn glob_refuses_root_outside_allowed_paths() {
    let allowed = tempdir().unwrap();
    let other = tempdir().unwrap();
    std::fs::write(other.path().join("secret.rs"), "").unwrap();

    let err = GlobTool::new()
        .with_policy(allow_dir(allowed.path()))
        .execute(json!({"pattern": "*.rs", "path": path_string(other.path())}))
        .await
        .unwrap_err();

    assert_eq!(
        err.to_string(),
        format!(
            "Path not allowed: Absolute path '{}' outside working directory not allowed",
            other.path().display()
        )
    );
}

#[tokio::test]
async fn grep_refuses_root_outside_allowed_paths() {
    let allowed = tempdir().unwrap();
    let other = tempdir().unwrap();
    std::fs::write(other.path().join("secret.txt"), "needle\n").unwrap();

    let err = GrepTool::new()
        .with_policy(allow_dir(allowed.path()))
        .execute(json!({"pattern": "needle", "path": path_string(other.path())}))
        .await
        .unwrap_err();

    assert_eq!(
        err.to_string(),
        format!(
            "Path not allowed: Absolute path '{}' outside working directory not allowed",
            other.path().display()
        )
    );
}

#[tokio::test]
async fn glob_and_grep_default_policy_refuse_root() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "needle\n").unwrap();
    let root = path_string(dir.path());

    let glob = GlobTool::new()
        .execute(json!({"pattern": "*.rs", "path": root}))
        .await
        .unwrap_err();
    let grep = GrepTool::new()
        .execute(json!({"pattern": "needle", "path": root}))
        .await
        .unwrap_err();

    assert!(matches!(glob, AgentError::PathNotAllowed(_)), "{glob:?}");
    assert!(matches!(grep, AgentError::PathNotAllowed(_)), "{grep:?}");
}

#[cfg(unix)]
#[tokio::test]
async fn glob_skips_entries_the_policy_refuses() {
    let dir = tempdir().unwrap();
    let outside = tempdir().unwrap();
    let blocked = dir.path().join("blocked");
    std::fs::create_dir(&blocked).unwrap();
    std::fs::write(dir.path().join("in.rs"), "").unwrap();
    std::fs::write(blocked.join("hidden.rs"), "").unwrap();
    std::fs::write(outside.path().join("secret.rs"), "").unwrap();
    std::os::unix::fs::symlink(outside.path().join("secret.rs"), dir.path().join("link.rs"))
        .unwrap();

    let out = GlobTool::new()
        .with_policy(allow_and_block(dir.path(), &blocked))
        .execute(json!({"pattern": "*.rs", "path": path_string(dir.path())}))
        .await
        .unwrap();

    // Without the policy, link.rs and blocked/hidden.rs also match.
    assert_eq!(
        out["matches"],
        json!([path_string(&dir.path().join("in.rs"))])
    );
    assert_eq!(out["count"], 1);
}

#[cfg(unix)]
#[tokio::test]
async fn grep_skips_entries_the_policy_refuses() {
    let dir = tempdir().unwrap();
    let outside = tempdir().unwrap();
    let blocked = dir.path().join("blocked");
    std::fs::create_dir(&blocked).unwrap();
    std::fs::write(dir.path().join("in.txt"), "needle\n").unwrap();
    std::fs::write(blocked.join("hidden.txt"), "needle\n").unwrap();
    std::fs::write(outside.path().join("secret.txt"), "needle\n").unwrap();
    std::os::unix::fs::symlink(
        outside.path().join("secret.txt"),
        dir.path().join("link.txt"),
    )
    .unwrap();

    let out = GrepTool::new()
        .with_policy(allow_and_block(dir.path(), &blocked))
        .execute(json!({"pattern": "needle", "path": path_string(dir.path())}))
        .await
        .unwrap();

    // Without the policy, the symlink is read through and blocked/hidden.txt is searched.
    assert_eq!(out["count"], 1);
    assert_eq!(
        out["matches"][0]["file"],
        path_string(&dir.path().join("in.txt"))
    );
}

// ---------- relative paths and working_directory (issue #528) ----------

/// Allows `dir` and makes it the working directory. The process current
/// directory stays the crate directory, which holds `Cargo.toml`.
fn work_in(dir: &Path) -> Arc<SecurityPolicy> {
    Arc::new(
        SecurityPolicy::builder()
            .with_allowed_paths(vec![dir.to_path_buf()])
            .with_working_directory(dir.to_path_buf())
            .build(),
    )
}

#[tokio::test]
async fn read_and_edit_open_a_relative_path_under_working_directory() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("f.txt"), "inside").unwrap();
    let policy = work_in(dir.path());

    let out = ReadFileTool::new()
        .with_policy(policy.clone())
        .execute(json!({"file_path": "f.txt"}))
        .await
        .unwrap();
    assert_eq!(out["content"], "     1\tinside");

    // Before issue #528, the check passed for <dir>/Cargo.toml, and the tool
    // then read Cargo.toml of the process current directory.
    let err = ReadFileTool::new()
        .with_policy(policy.clone())
        .execute(json!({"file_path": "Cargo.toml"}))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, AgentError::FileNotFound(p) if p == "Cargo.toml"),
        "{err:?}"
    );

    EditFileTool::new()
        .with_policy(policy)
        .execute(json!({"file_path": "./f.txt", "old_string": "inside", "new_string": "edited"}))
        .await
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("f.txt")).unwrap(),
        "edited"
    );
}

#[tokio::test]
async fn write_creates_a_relative_path_under_working_directory() {
    let dir = tempdir().unwrap();
    let name = format!("kit-528-{}.txt", std::process::id());

    WriteFileTool::new()
        .with_policy(work_in(dir.path()))
        .execute(json!({"file_path": name, "content": "x"}))
        .await
        .unwrap();

    assert_eq!(
        std::fs::read_to_string(dir.path().join(&name)).unwrap(),
        "x"
    );
    assert!(!Path::new(&name).exists());
}

#[tokio::test]
async fn glob_and_grep_walk_the_working_directory() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("f.toml"), "needle = 1\n").unwrap();
    let policy = work_in(dir.path());

    // Before issue #528, both walked the process current directory.
    let out = GlobTool::new()
        .with_policy(policy.clone())
        .execute(json!({"pattern": "*.toml"}))
        .await
        .unwrap();
    assert_eq!(out["matches"], json!(["./f.toml"]));

    let out = GrepTool::new()
        .with_policy(policy)
        .execute(json!({"pattern": "^needle", "path": "."}))
        .await
        .unwrap();
    assert_eq!(out["count"], 1);
    assert_eq!(out["matches"][0]["file"], "./f.toml");
}

/// A temporary directory outside the default `blocked_paths`. On macOS the
/// system temp directory is under `/var` (real path `/private/var`), which the
/// default policy blocks. `/tmp` resolves to `/private/tmp`, which it does not.
fn tempdir() -> std::io::Result<tempfile::TempDir> {
    if cfg!(unix) {
        tempfile::tempdir_in("/tmp")
    } else {
        tempfile::tempdir()
    }
}

// ---------- non-regular files and file_timeout ----------

#[cfg(unix)]
fn make_fifo(path: &Path) {
    let status = std::process::Command::new("mkfifo")
        .arg(path)
        .status()
        .unwrap();
    assert!(status.success());
}

#[cfg(unix)]
#[tokio::test]
async fn read_and_edit_refuse_a_fifo() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("pipe");
    make_fifo(&path);
    let policy = allow_dir(dir.path());
    let read = ReadFileTool::new().with_policy(policy.clone());
    let edit = EditFileTool::new().with_policy(policy);

    let outer = std::time::Duration::from_secs(5);
    let err = tokio::time::timeout(
        outer,
        read.execute(json!({"file_path": path_string(&path)})),
    )
    .await
    .expect("read_file must not block on a FIFO")
    .unwrap_err();
    assert!(err.to_string().contains("not a regular file"), "{err}");

    let err = tokio::time::timeout(
        outer,
        edit.execute(json!({
            "file_path": path_string(&path), "old_string": "a", "new_string": "b"
        })),
    )
    .await
    .expect("edit_file must not block on a FIFO")
    .unwrap_err();
    assert!(err.to_string().contains("not a regular file"), "{err}");
}

#[cfg(unix)]
#[tokio::test]
async fn write_file_refuses_a_fifo() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("pipe");
    make_fifo(&path);
    let tool = WriteFileTool::new().with_policy(allow_dir(dir.path()));
    let err = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        tool.execute(json!({"file_path": path_string(&path), "content": "x"})),
    )
    .await
    .expect("write_file must not block on a FIFO")
    .unwrap_err();
    assert!(err.to_string().contains("not a regular file"), "{err}");
}

#[tokio::test]
async fn read_file_rejects_invalid_utf8() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("bin");
    std::fs::write(&path, [0xff, 0xfe]).unwrap();
    let tool = ReadFileTool::new().with_policy(allow_dir(dir.path()));
    let err = tool
        .execute(json!({"file_path": path_string(&path)}))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("valid UTF-8"), "{err}");
}
