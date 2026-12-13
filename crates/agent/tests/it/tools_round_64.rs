//! Findings of audit round 64 in the file and shell tools (#1712).
//!
//! - A symbolic link given as the path of a search or a summary gave an
//!   empty result. The tools now walk its target and keep the given name.
//! - `StreamingBashTool::execute_streaming` returned `CommandTimeout` for a
//!   shell that ended in time, when `on_output` was slow.

#![cfg(unix)]

use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use agent::tools::StreamOutput;
use agent::{
    AgentError, EstimateTokensTool, GlobTool, GrepTool, ListFolderSummaryTool, SecurityPolicy,
    StreamingBashTool, Tool,
};
use serde_json::{json, Value};

/// A project with links:
///
/// ```text
/// proj/real/b.rs          "needle\nx\n"
/// proj/real/sub/a.txt     "needle\n"
/// proj/real/away  -> ../../secret   (a link met during the walk, out of the root)
/// proj/real/again -> .              (a link met during the walk, a loop)
/// proj/link       -> real
/// proj/flink      -> real/b.rs
/// proj/chain      -> link
/// proj/escape     -> ../secret      (out of the allowed root)
/// proj/blink      -> real/sub       (a blocked directory)
/// proj/dangling   -> missing
/// secret/s.txt    "needle\n"
/// ```
struct Project {
    _dir: tempfile::TempDir,
    proj: PathBuf,
}

fn project() -> Project {
    let dir = tempfile::tempdir().unwrap();
    let top = dir.path().canonicalize().unwrap();
    let (proj, secret) = (top.join("proj"), top.join("secret"));
    std::fs::create_dir_all(proj.join("real/sub")).unwrap();
    std::fs::create_dir_all(&secret).unwrap();
    std::fs::write(proj.join("real/b.rs"), "needle\nx\n").unwrap();
    std::fs::write(proj.join("real/sub/a.txt"), "needle\n").unwrap();
    std::fs::write(secret.join("s.txt"), "needle\n").unwrap();
    symlink("../../secret", proj.join("real/away")).unwrap();
    symlink(".", proj.join("real/again")).unwrap();
    symlink("real", proj.join("link")).unwrap();
    symlink("real/b.rs", proj.join("flink")).unwrap();
    symlink("link", proj.join("chain")).unwrap();
    symlink("../secret", proj.join("escape")).unwrap();
    symlink("real/sub", proj.join("blink")).unwrap();
    symlink("missing", proj.join("dangling")).unwrap();
    Project { _dir: dir, proj }
}

fn policy(project: &Project) -> Arc<SecurityPolicy> {
    Arc::new(
        SecurityPolicy::builder()
            .with_allowed_paths(vec![project.proj.clone()])
            .with_blocked_paths(vec![project.proj.join("real/sub")])
            .with_working_directory(project.proj.clone())
            .build(),
    )
}

fn files(result: &Value) -> Vec<String> {
    let mut files: Vec<String> = result["matches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["file"].as_str().unwrap().to_string())
        .collect();
    files.sort();
    files
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

fn refused(result: Result<Value, AgentError>, path: &str) {
    assert!(
        matches!(result, Err(AgentError::PathNotAllowed(_))),
        "{path}: {result:?}"
    );
}

/// The policy of these tests without the blocked directory.
fn open_policy(project: &Project) -> Arc<SecurityPolicy> {
    Arc::new(
        SecurityPolicy::builder()
            .with_allowed_paths(vec![project.proj.clone()])
            .with_blocked_paths(vec![])
            .with_working_directory(project.proj.clone())
            .build(),
    )
}

#[tokio::test]
async fn grep_searches_the_target_of_a_linked_root_and_keeps_its_name() {
    let project = project();
    let grep = GrepTool::new().with_policy(open_policy(&project));
    let absolute = project.proj.join("link").to_string_lossy().into_owned();
    for (path, want) in [
        ("link", vec!["link/b.rs", "link/sub/a.txt"]),
        ("chain", vec!["chain/b.rs", "chain/sub/a.txt"]),
        ("flink", vec!["flink"]),
        ("real", vec!["real/b.rs", "real/sub/a.txt"]),
    ] {
        let result = grep
            .execute(json!({"pattern": "needle", "path": path}))
            .await
            .unwrap();
        assert_eq!(files(&result), want, "{path}");
        assert_eq!(result["truncated"], false, "{path}");
    }
    let result = grep
        .execute(json!({"pattern": "needle", "path": absolute}))
        .await
        .unwrap();
    assert_eq!(
        files(&result),
        [format!("{absolute}/b.rs"), format!("{absolute}/sub/a.txt")]
    );
}

#[tokio::test]
async fn glob_finds_files_under_a_linked_root_and_keeps_its_name() {
    let project = project();
    let glob = GlobTool::new().with_policy(open_policy(&project));
    for (path, pattern, want) in [
        ("link", "**/*.txt", vec!["link/sub/a.txt"]),
        ("chain", "*.rs", vec!["chain/b.rs"]),
        // The pattern matches the given name of a linked file.
        ("flink", "fl*", vec!["flink"]),
    ] {
        let result = glob
            .execute(json!({"pattern": pattern, "path": path}))
            .await
            .unwrap();
        assert_eq!(strings(&result["matches"]), want, "{path}");
    }
}

#[tokio::test]
async fn summaries_count_the_target_of_a_linked_root() {
    let project = project();
    let policy = open_policy(&project);
    let summary = ListFolderSummaryTool::new().with_policy(Arc::clone(&policy));
    let tokens = EstimateTokensTool::new().with_policy(policy);
    let shown = |name: &str| project.proj.join(name).to_string_lossy().into_owned();

    for name in ["link", "chain"] {
        let result = summary.execute(json!({"path": name})).await.unwrap();
        assert_eq!(result["path"], name);
        assert_eq!(result["total_file_count"], 2, "{name}");
        assert_eq!(result["total_line_count"], 3, "{name}");
        assert_eq!(result["truncated"], false, "{name}");
        let tree = &result["tree"];
        assert_eq!(tree["name"], name);
        assert_eq!(tree["path"], shown(name));
        let children: Vec<(String, String)> = tree["children"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let path = c["path"].as_str().unwrap().to_string();
                (c["name"].as_str().unwrap().to_string(), path)
            })
            .collect();
        // `again` is a link met during the walk: it counts nothing. `away`
        // points out of the allowed root, so the policy leaves it out.
        assert_eq!(
            children,
            [
                ("again".to_string(), format!("{}/again", shown(name))),
                ("b.rs".to_string(), format!("{}/b.rs", shown(name))),
                ("sub".to_string(), format!("{}/sub", shown(name))),
            ]
        );
        assert_eq!(
            tree["children"][2]["children"][0]["path"],
            format!("{}/sub/a.txt", shown(name))
        );

        let result = tokens.execute(json!({"path": name})).await.unwrap();
        assert_eq!(result["path"], name);
        assert_eq!(result["file_count"], 2, "{name}");
        assert_eq!(result["line_count"], 3, "{name}");
        assert_eq!(result["estimated_tokens"], 9, "{name}");
    }

    let result = summary.execute(json!({"path": "flink"})).await.unwrap();
    assert_eq!(result["path"], "flink");
    assert_eq!(result["is_dir"], false);
    assert_eq!(result["file_count"], 1);
    assert_eq!(result["line_count"], 2);
    let result = tokens.execute(json!({"path": "flink"})).await.unwrap();
    assert_eq!(result["file_count"], 1);
    assert_eq!(result["line_count"], 2);
}

/// The policy checks the target of a linked root: out of the allowed root,
/// or in a blocked directory, the tools refuse it.
#[tokio::test]
async fn a_linked_root_whose_target_the_policy_refuses_is_refused() {
    let project = project();
    let policy = policy(&project);
    let grep = GrepTool::new().with_policy(Arc::clone(&policy));
    let glob = GlobTool::new().with_policy(Arc::clone(&policy));
    let summary = ListFolderSummaryTool::new().with_policy(Arc::clone(&policy));
    let tokens = EstimateTokensTool::new().with_policy(policy);
    let escape = project.proj.join("escape").to_string_lossy().into_owned();
    for path in ["escape", "blink", escape.as_str()] {
        refused(
            grep.execute(json!({"pattern": "needle", "path": path}))
                .await,
            path,
        );
        refused(
            glob.execute(json!({"pattern": "*", "path": path})).await,
            path,
        );
        refused(summary.execute(json!({"path": path})).await, path);
        refused(tokens.execute(json!({"path": path})).await, path);
    }
    // The blocked directory stays out of a walk through the link too.
    let result = grep
        .execute(json!({"pattern": "needle", "path": "link"}))
        .await
        .unwrap();
    assert_eq!(files(&result), ["link/b.rs"]);
}

/// The policy checks the target itself, as an absolute path. With all paths
/// allowed but no absolute path outside the working directory, the relative
/// link passes `checked_path`, and its target outside does not.
#[tokio::test]
async fn the_target_of_a_linked_root_gets_its_own_check() {
    let project = project();
    let policy = Arc::new(
        SecurityPolicy::builder()
            .allow_all_paths(true)
            .with_blocked_paths(vec![])
            .with_working_directory(project.proj.clone())
            .build(),
    );
    let grep = GrepTool::new().with_policy(Arc::clone(&policy));
    let glob = GlobTool::new().with_policy(Arc::clone(&policy));
    let summary = ListFolderSummaryTool::new().with_policy(Arc::clone(&policy));
    let tokens = EstimateTokensTool::new().with_policy(policy);
    refused(
        grep.execute(json!({"pattern": "needle", "path": "escape"}))
            .await,
        "escape",
    );
    refused(
        glob.execute(json!({"pattern": "*", "path": "escape"}))
            .await,
        "escape",
    );
    refused(summary.execute(json!({"path": "escape"})).await, "escape");
    refused(tokens.execute(json!({"path": "escape"})).await, "escape");
    // A link inside the working directory passes.
    let result = tokens.execute(json!({"path": "link"})).await.unwrap();
    assert_eq!(result["file_count"], 2);
}

#[tokio::test]
async fn glob_refuses_an_absolute_pattern_below_a_relative_root_and_a_missing_root() {
    let glob = GlobTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
    let result = glob.execute(json!({"pattern": "/x/*"})).await;
    assert!(
        matches!(result, Err(AgentError::InvalidArguments(_))),
        "{result:?}"
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("none");
    let result = glob.execute(json!({"pattern": "*", "path": path})).await;
    assert!(
        matches!(result, Err(AgentError::FileNotFound(_))),
        "{result:?}"
    );
}

#[tokio::test]
async fn a_dangling_linked_root_is_not_found() {
    let project = project();
    let policy = open_policy(&project);
    let grep = GrepTool::new().with_policy(Arc::clone(&policy));
    let summary = ListFolderSummaryTool::new().with_policy(Arc::clone(&policy));
    let tokens = EstimateTokensTool::new().with_policy(policy);
    let missing = |r: Result<Value, AgentError>| {
        assert!(
            matches!(&r, Err(AgentError::FileNotFound(p)) if p == "dangling"),
            "{r:?}"
        )
    };
    missing(
        grep.execute(json!({"pattern": "needle", "path": "dangling"}))
            .await,
    );
    missing(summary.execute(json!({"path": "dangling"})).await);
    missing(tokens.execute(json!({"path": "dangling"})).await);
}

/// Run `command` with `limit_ms` and an `on_output` that sleeps `per_line`.
async fn stream_slowly(
    command: &str,
    limit_ms: u64,
    per_line: Duration,
) -> (Result<i32, AgentError>, Vec<String>) {
    let tool = StreamingBashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
    let mut lines = Vec::new();
    let code = tool
        .execute_streaming(command, Some(limit_ms), |output| {
            let (StreamOutput::Stdout(line) | StreamOutput::Stderr(line)) = output;
            lines.push(line);
            std::thread::sleep(per_line);
        })
        .await;
    (code, lines)
}

#[tokio::test]
async fn a_streaming_call_gives_stderr_and_reports_a_shell_that_does_not_start() {
    let (code, lines) = stream_slowly("echo err >&2", 20_000, Duration::ZERO).await;
    assert_eq!(code.unwrap(), 0);
    assert_eq!(lines, ["err"]);
    // No process can get an argument with a NUL byte.
    let (code, lines) = stream_slowly("echo a\0b", 20_000, Duration::ZERO).await;
    assert!(
        matches!(code, Err(AgentError::CommandFailed(_))),
        "{code:?}"
    );
    assert!(lines.is_empty());
}

/// A shell that ends in time is not a timeout, also when `on_output` needs
/// more time than the limit for all lines (#1712). A runtime with more
/// threads turns the timer between two lines of the pipe.
#[tokio::test(flavor = "multi_thread")]
async fn a_slow_reader_of_a_shell_that_ended_in_time_gets_its_exit_code() {
    let start = std::time::Instant::now();
    let (code, lines) = stream_slowly("seq 1 9000", 2000, Duration::from_millis(1)).await;
    assert_eq!(code.unwrap(), 0);
    assert!(start.elapsed() > Duration::from_millis(2000));
    assert_eq!(lines.len(), 9000);
    assert_eq!(lines[8999], "9000");
}

/// The same with a background process that holds the pipes: the shell
/// ended in time, so the limit no longer applies (#1712).
#[tokio::test(flavor = "multi_thread")]
async fn a_slow_reader_of_a_shell_with_a_background_process_gets_its_exit_code() {
    for _ in 0..3 {
        let (code, lines) =
            stream_slowly("seq 1 200; sleep 60 &", 500, Duration::from_millis(5)).await;
        assert_eq!(code.unwrap(), 0);
        assert_eq!(lines.len(), 200);
        assert_eq!(lines[199], "200");
    }
}

/// The shell exits, and the limit ends, while `on_output` holds the loop.
/// Then the loop sees the end of the time first or the exit first, by
/// chance. Both give the exit code (#1712). A runtime with more threads
/// turns the timer while `on_output` holds one thread.
#[tokio::test(flavor = "multi_thread")]
async fn a_limit_that_ends_after_the_exit_while_on_output_runs_is_no_timeout() {
    for _ in 0..20 {
        let (code, lines) =
            stream_slowly("echo a; sleep 0.05", 100, Duration::from_millis(200)).await;
        assert_eq!(code.unwrap(), 0);
        assert_eq!(lines, ["a"]);
    }
}

/// A shell that runs past the limit is still a timeout when `on_output` is slow.
#[tokio::test(flavor = "multi_thread")]
async fn a_slow_reader_of_a_shell_that_runs_on_gets_a_timeout() {
    let start = std::time::Instant::now();
    let (code, _) = stream_slowly("seq 1 50; sleep 30", 300, Duration::from_millis(20)).await;
    assert!(
        matches!(code, Err(AgentError::CommandTimeout(_))),
        "{code:?}"
    );
    assert!(start.elapsed() < Duration::from_secs(10));
}

/// A shell that writes without a pause is still a timeout: each turn of the
/// loop has a line to read, and the limit must end the loop all the same.
#[tokio::test]
async fn a_shell_that_writes_without_a_pause_gets_a_timeout() {
    for flavor in [false, true] {
        let start = std::time::Instant::now();
        let tool = StreamingBashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let code = if flavor {
            tool.execute_streaming("yes", Some(300), |_| {}).await
        } else {
            tool.execute_streaming("yes >&2", Some(300), |_| {}).await
        };
        assert!(
            matches!(code, Err(AgentError::CommandTimeout(_))),
            "{code:?}"
        );
        assert!(start.elapsed() < Duration::from_secs(10));
    }
}

/// A shell that closes its output and runs on is a timeout too.
#[tokio::test]
async fn a_shell_that_closes_its_output_and_runs_on_gets_a_timeout() {
    let start = std::time::Instant::now();
    let (code, lines) = stream_slowly("echo a; exec >&- 2>&-; sleep 30", 300, Duration::ZERO).await;
    assert!(
        matches!(code, Err(AgentError::CommandTimeout(_))),
        "{code:?}"
    );
    assert_eq!(lines, ["a"]);
    assert!(start.elapsed() < Duration::from_secs(10));
}
