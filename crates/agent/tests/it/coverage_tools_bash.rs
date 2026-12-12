//! Integration tests that cover every non-test line of `src/tools/bash.rs`
//! that is reachable from outside the crate.
//! Each test asserts an exact value or an exact error text.

use std::sync::Arc;
use std::time::Duration;

use agent::tools::StreamOutput;
use agent::{AgentError, BashTool, SecurityPolicy, StreamingBashTool, Tool};
use serde_json::json;
use tempfile::tempdir;

/// A policy that allows only the given first words of a command.
fn allow(commands: &[&str]) -> Arc<SecurityPolicy> {
    Arc::new(
        SecurityPolicy::builder()
            .with_allowed_commands(commands.iter().map(|c| c.to_string()).collect())
            .build(),
    )
}

// ---------- metadata ----------

#[test]
fn bash_tool_metadata() {
    let tool = BashTool::default();
    assert_eq!(tool.name(), "bash");
    assert_eq!(
        tool.description(),
        "Execute a bash command and return its output."
    );

    let params = tool.parameters();
    assert_eq!(params.len(), 2);
    assert_eq!(params[0].name, "command");
    assert_eq!(params[0].description, "The bash command to execute");
    assert!(params[0].required);
    assert_eq!(params[0].parameter_type, "string");
    assert_eq!(params[1].name, "timeout");
    assert_eq!(
        params[1].description,
        "Timeout in milliseconds. The policy sets the largest value."
    );
    assert!(!params[1].required);
    assert_eq!(params[1].parameter_type, "integer");
}

// ---------- argument handling ----------

#[tokio::test]
async fn bash_execute_missing_command_argument() {
    let result = BashTool::new().execute(json!({})).await;

    // Negative test: fails if `command` stops being required.
    assert!(
        matches!(result, Err(AgentError::SerializationError(_))),
        "got {result:?}"
    );
}

// ---------- working directory and spawn failure ----------

#[cfg(unix)]
#[tokio::test]
async fn bash_execute_working_dir() {
    let dir = tempdir().unwrap();
    let tool = BashTool::new()
        .with_policy(allow(&["pwd"]))
        .with_working_dir(dir.path().to_string_lossy().into_owned());

    let result = tool.execute(json!({ "command": "pwd" })).await.unwrap();

    assert_eq!(result["exit_code"], 0);
    assert_eq!(result["success"], true);
    assert_eq!(result["stderr"], "");
    assert_eq!(result["stdout_truncated"], false);
    assert_eq!(result["stderr_truncated"], false);
    let printed = result["stdout"].as_str().unwrap().trim();
    assert_eq!(
        std::fs::canonicalize(printed).unwrap(),
        std::fs::canonicalize(dir.path()).unwrap()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn bash_execute_spawn_failure_with_missing_working_dir() {
    let tool = BashTool::new()
        .with_policy(allow(&["echo"]))
        .with_working_dir("/nonexistent-aw-test-dir");

    let result = tool.execute(json!({ "command": "echo hi" })).await;

    // Negative test: fails if the spawn error stops being mapped.
    match result {
        Err(AgentError::CommandFailed(m)) => {
            assert!(m.starts_with("Failed to spawn command:"), "got {m:?}");
        }
        other => panic!("expected CommandFailed, got {other:?}"),
    }
}

// ---------- timeout from the builder ----------

#[cfg(unix)]
#[tokio::test]
async fn bash_execute_with_timeout_builder() {
    let tool = BashTool::new()
        .with_policy(allow(&["sleep"]))
        .with_timeout(Duration::from_millis(300));

    let started = std::time::Instant::now();
    let result = tool.execute(json!({ "command": "sleep 5" })).await;

    assert!(
        started.elapsed() < Duration::from_secs(3),
        "timeout took {:?}",
        started.elapsed()
    );
    // 300 ms is rounded up to 1 s (#1072).
    assert!(
        matches!(result, Err(AgentError::CommandTimeout(1))),
        "got {result:?}"
    );
}

// ---------- exit code and output ----------

#[cfg(unix)]
#[tokio::test]
async fn bash_execute_stderr_only() {
    let result = BashTool::new()
        .with_policy(Arc::new(SecurityPolicy::permissive()))
        .execute(json!({ "command": "echo oops >&2" }))
        .await
        .unwrap();

    assert_eq!(result["exit_code"], 0);
    assert_eq!(result["success"], true);
    assert_eq!(result["stdout"], "");
    assert_eq!(result["stderr"], "oops\n");
}

#[cfg(unix)]
#[tokio::test]
async fn bash_execute_nonzero_exit() {
    let result = BashTool::new()
        .with_policy(allow(&["exit"]))
        .execute(json!({ "command": "exit 3" }))
        .await
        .unwrap();

    assert_eq!(result["exit_code"], 3);
    assert_eq!(result["success"], false);
    assert_eq!(result["stdout"], "");
    assert_eq!(result["stderr"], "");
}

// ---------- output truncation ----------

#[cfg(unix)]
#[tokio::test]
async fn bash_execute_truncates_stderr() {
    let result = BashTool::new()
        .with_policy(Arc::new(SecurityPolicy::permissive()))
        .with_max_output_size(5)
        .execute(json!({ "command": "echo 1234567890 >&2" }))
        .await
        .unwrap();

    // Negative test: fails if the stderr cut is dropped.
    assert_eq!(result["stderr"], "12345\n... [output truncated]");
    assert_eq!(result["stderr_truncated"], true);
    assert_eq!(result["stdout"], "");
    assert_eq!(result["stdout_truncated"], false);
}

#[cfg(unix)]
#[tokio::test]
async fn bash_execute_truncates_stdout_exactly() {
    let result = BashTool::new()
        .with_policy(allow(&["echo"]))
        .with_max_output_size(5)
        .execute(json!({ "command": "echo 1234567890" }))
        .await
        .unwrap();

    assert_eq!(result["stdout"], "12345\n... [output truncated]");
    assert_eq!(result["stdout_truncated"], true);
    assert_eq!(result["stderr_truncated"], false);
}

// ---------- streaming ----------

#[cfg(unix)]
#[tokio::test]
async fn streaming_bash_default_streams_stderr_and_stdout() {
    let mut collected: Vec<StreamOutput> = Vec::new();
    let exit_code = StreamingBashTool::default()
        .with_policy(Arc::new(SecurityPolicy::permissive()))
        .execute_streaming("echo out; echo err >&2", Some(5000), |output| {
            collected.push(output);
        })
        .await
        .unwrap();

    // The order of one stdout line and one stderr line is not fixed.
    assert_eq!(exit_code, 0);
    assert_eq!(collected.len(), 2, "got {collected:?}");
    assert!(
        collected
            .iter()
            .any(|o| matches!(o, StreamOutput::Stdout(s) if s == "out")),
        "got {collected:?}"
    );
    assert!(
        collected
            .iter()
            .any(|o| matches!(o, StreamOutput::Stderr(s) if s == "err")),
        "got {collected:?}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn streaming_bash_exit_code_is_returned() {
    let mut count = 0;
    let exit_code = StreamingBashTool::new()
        .with_policy(Arc::new(SecurityPolicy::permissive()))
        .execute_streaming("exit 7", Some(5000), |_| count += 1)
        .await
        .unwrap();

    assert_eq!(exit_code, 7);
    assert_eq!(count, 0);
}

#[cfg(unix)]
#[tokio::test]
async fn streaming_bash_invalid_utf8_on_stdout() {
    let mut collected: Vec<StreamOutput> = Vec::new();
    // One line of bytes that are not UTF-8, then a good line. The tool
    // decodes the bad line lossily and goes on reading.
    let exit_code = StreamingBashTool::new()
        .with_policy(Arc::new(SecurityPolicy::permissive()))
        .execute_streaming("printf '\\377\\nok\\n'", Some(5000), |output| {
            collected.push(output);
        })
        .await
        .unwrap();

    assert_eq!(exit_code, 0);
    let lines: Vec<&str> = collected
        .iter()
        .filter_map(|o| match o {
            StreamOutput::Stdout(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(lines, ["\u{FFFD}", "ok"]);
}

/// A bad line must not stop the read of a large output: the pipe stays
/// drained, so the command ends before the time limit.
#[cfg(unix)]
#[tokio::test]
async fn streaming_bash_invalid_utf8_does_not_stall_large_output() {
    let mut count = 0usize;
    let exit_code = StreamingBashTool::new()
        .with_policy(Arc::new(SecurityPolicy::permissive()))
        .execute_streaming(
            "printf '\\377\\n'; yes | head -c 200000",
            Some(5000),
            |_| count += 1,
        )
        .await
        .unwrap();

    assert_eq!(exit_code, 0);
    assert_eq!(count, 1 + 100_000);
}

#[cfg(unix)]
#[tokio::test]
async fn streaming_bash_invalid_utf8_on_stderr() {
    let mut collected: Vec<StreamOutput> = Vec::new();
    // The stderr line is decoded lossily; stdout still arrives.
    let exit_code = StreamingBashTool::new()
        .with_policy(Arc::new(SecurityPolicy::permissive()))
        .execute_streaming("printf '\\377\\n' >&2; echo ok", Some(5000), |output| {
            collected.push(output);
        })
        .await
        .unwrap();

    assert_eq!(exit_code, 0);
    assert!(
        collected
            .iter()
            .any(|o| matches!(o, StreamOutput::Stdout(s) if s == "ok")),
        "got {collected:?}"
    );
}

// ---------- stdin ----------

/// The shell must not read the stdin of the host. The outer run starts this
/// test again as a child whose stdin is an open pipe that never gets data.
/// A shell that inherits that pipe would wait for the time limit.
#[cfg(unix)]
#[tokio::test]
async fn bash_child_reads_eof_not_host_stdin() {
    const INNER: &str = "KIT_BASH_STDIN_INNER";
    if std::env::var_os(INNER).is_some() {
        let started = std::time::Instant::now();
        let result = BashTool::new()
            .with_policy(allow(&["cat"]))
            .execute(json!({"command": "cat", "timeout": 5000}))
            .await
            .unwrap();
        assert_eq!(result["exit_code"], 0);
        assert_eq!(result["stdout"], "");

        let mut collected = 0;
        let exit_code = StreamingBashTool::new()
            .with_policy(allow(&["cat"]))
            .execute_streaming("cat", Some(5000), |_| collected += 1)
            .await
            .unwrap();
        assert_eq!(exit_code, 0);
        assert_eq!(collected, 0);
        assert!(started.elapsed() < Duration::from_secs(4));
        return;
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["bash_child_reads_eof_not_host_stdin", "--nocapture"])
        .env(INNER, "1")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let stdin = child.stdin.take().unwrap();
    let output = child.wait_with_output().unwrap();
    drop(stdin);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[cfg(unix)]
#[tokio::test]
async fn bash_execute_refuses_expansion_that_runs_a_command() {
    let dir = tempdir().unwrap();
    let tool = BashTool::new()
        .with_policy(allow(&["echo"]))
        .with_working_dir(dir.path().to_string_lossy().into_owned());
    let command = "echo ${x:=$'b[\\x24\\x28touch pwned\\x29]'} ${a[x]}";

    let result = tool.execute(json!({ "command": command })).await;

    assert!(
        matches!(result, Err(AgentError::CommandNotAllowed(_))),
        "got {result:?}"
    );
    assert!(!dir.path().join("pwned").exists());
}

#[cfg(unix)]
#[tokio::test]
async fn bash_execute_refuses_payload_built_at_run_time() {
    let dir = tempdir().unwrap();
    let tool = BashTool::new()
        .with_policy(allow(&["printf", "declare", "let"]))
        .with_working_dir(dir.path().to_string_lossy().into_owned());
    for command in [
        "printf -v x 'b[\\x24\\x28touch pwned\\x29]'; declare -i y=x",
        "printf -v x 'b[\\x24\\x28touch pwned\\x29]'; let x",
    ] {
        let result = tool.execute(json!({ "command": command })).await;

        assert!(
            matches!(result, Err(AgentError::CommandNotAllowed(_))),
            "got {result:?}"
        );
        assert!(!dir.path().join("pwned").exists());
    }
}
