//! `check_command` refuses a word that the shell can change after the check,
//! when the command runs or inspects its arguments. Each case runs the real
//! `/bin/bash` of `BashTool` in a temporary directory. The policy lists only
//! the commands that the check sees. Without the check, each case makes a
//! file or a directory that the test looks for.

#![cfg(unix)]

use std::path::Path;
use std::sync::Arc;

use agent::{AgentError, BashTool, SecurityPolicy, Tool};
use serde_json::json;
use tempfile::tempdir;

/// Run `command` with a policy that lists only `allowed`, in a new temporary
/// directory that `setup` prepares. Assert that the check refuses it and
/// that `made` does not exist after the call.
async fn refused(allowed: &[&str], command: &str, setup: impl Fn(&Path), made: &str) {
    let dir = tempdir().unwrap();
    setup(dir.path());
    let policy = SecurityPolicy::builder()
        .with_allowed_commands(allowed.iter().map(|c| c.to_string()).collect())
        .build();
    let tool = BashTool::new()
        .with_policy(Arc::new(policy))
        .with_working_dir(dir.path().to_string_lossy().into_owned());

    let result = tool.execute(json!({ "command": command })).await;

    assert!(
        matches!(&result, Err(AgentError::CommandNotAllowed(_))),
        "{command:?}: {result:?}"
    );
    assert!(!dir.path().join(made).exists(), "{command:?} made {made}");
}

fn nothing(_: &Path) {}

fn file(name: &'static str, text: &'static str) -> impl Fn(&Path) {
    move |dir: &Path| std::fs::write(dir.join(name), text).unwrap()
}

#[tokio::test]
async fn brace_expansion_cannot_build_a_word_that_the_check_did_not_see() {
    refused(&["find"], "find . {-exec,touch} x {} +", nothing, "x").await;
    refused(&["perl"], "perl {-e,mkdir+pwned}", nothing, "pwned").await;
    refused(&["env", "ls"], "env {A=1,touch} ls", nothing, "ls").await;
}

#[tokio::test]
async fn brace_expansion_cannot_build_an_assignment_that_changes_the_program() {
    use std::os::unix::fs::PermissionsExt;
    let fake_ls = |dir: &Path| {
        let path = dir.join("ls");
        std::fs::write(&path, "#!/bin/sh\n: > pwned\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    refused(
        &["export", "ls"],
        "export {QA,PA}TH=.; ls",
        fake_ls,
        "pwned",
    )
    .await;
}

#[tokio::test]
async fn a_quote_or_a_backslash_cannot_join_words_that_the_check_split() {
    refused(&["env", "ls"], "env A=\" ls \" touch x", nothing, "x").await;
    refused(&["env", "ls"], "env A=\\ ls touch x", nothing, "x").await;
    refused(&["env", "ls"], "env A=\\\nls touch x", nothing, "x").await;
}

#[tokio::test]
async fn a_glob_cannot_match_a_file_name_that_is_an_option() {
    refused(
        &["find"],
        "find . -exe? touch x {} +",
        file("-exec", ""),
        "x",
    )
    .await;
    refused(&["perl"], "perl ?e mkdir+pwned", file("-e", ""), "pwned").await;
}

#[tokio::test]
async fn a_comment_cannot_hide_that_an_interpreter_reads_its_input() {
    refused(
        &["cat", "perl"],
        "cat f | perl #x",
        file("f", "mkdir q(pwned)\n"),
        "pwned",
    )
    .await;
}

/// A plain command does not run its arguments, so the shell can expand them.
#[tokio::test]
async fn a_plain_command_still_gets_expanded_arguments() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "a b\n").unwrap();
    let policy = SecurityPolicy::builder()
        .with_allowed_commands(vec!["ls".into(), "grep".into(), "find".into()])
        .build();
    let tool = BashTool::new()
        .with_policy(Arc::new(policy))
        .with_working_dir(dir.path().to_string_lossy().into_owned());
    for (command, stdout) in [
        ("ls *.rs", "a.rs\n"),
        ("grep 'a b' a.rs", "a b\n"),
        ("find . -name '*.rs'", "./a.rs\n"),
    ] {
        let result = tool.execute(json!({ "command": command })).await.unwrap();
        assert_eq!(result["stdout"], stdout, "{command}");
    }
}
