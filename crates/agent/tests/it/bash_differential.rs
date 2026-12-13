//! Differential test of `check_command` against the real `/bin/bash`.
//!
//! The policy lists a fixed set of names. Each command that the check allows
//! runs in `/bin/bash -c`, as `BashTool` runs it, with a `PATH` that holds
//! only stub programs. Each stub writes its name to a log. The test fails
//! when a program that is not in the list starts, or when a file in the
//! working directory runs. So the test finds a difference between the words
//! that the check reads and the words that the shell runs.
//!
//! The check must refuse each targeted attack command, and it must allow
//! each command of the fixed list `ordinary_commands.txt`.

#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use agent::SecurityPolicy;
use tempfile::tempdir;

/// Names in the policy. `ls` and `cat` are stubs. `env`, `nohup` and `find`
/// are the programs of the host. The others are shell builtins and keywords.
const LISTED: [&str; 18] = [
    "ls", "cat", "env", "nohup", "find", "command", "builtin", "exec", "time", "export", "declare",
    "readonly", "set", "shopt", "echo", "cd", "true", "jobs",
];

/// Programs on the `PATH` that are not in the policy.
const UNLISTED: [&str; 6] = ["canary", "--", "-", "-p", "-i", "A=1"];

/// Words that the generator joins with a space.
const WORDS: [&str; 78] = [
    "ls",
    "cat",
    "env",
    "nohup",
    "find",
    "command",
    "builtin",
    "exec",
    "time",
    "export",
    "declare",
    "readonly",
    "set",
    "shopt",
    "echo",
    "cd",
    "true",
    "canary",
    "canary",
    "canary",
    ";",
    "&&",
    "||",
    "|",
    "&",
    "\n",
    "-",
    "--",
    "-i",
    "-p",
    "-v",
    "-k",
    "-H",
    "-o",
    "+o",
    "-s",
    "-e",
    "-x",
    "-euo",
    "-ko",
    "-eH",
    "keyword",
    "history",
    "histexpand",
    "pipefail",
    "posix",
    "expand_aliases",
    "A=1",
    "PATH=.",
    "B=canary",
    "{A=1,canary}",
    "{ls,canary}",
    "{-exec,canary}",
    "'canary'",
    "\"canary\"",
    "c\\anary",
    "\\",
    "'",
    "\"",
    "can*",
    "?anary",
    "[c]anary",
    "~",
    "$X",
    "#",
    "!!",
    "!!:1",
    "!!:2",
    "!!:3",
    "!-1:1",
    "!-1:3",
    "!$",
    ".",
    "-exec",
    "-name",
    "{}",
    "+",
    "x",
];

struct Sandbox {
    _dir: tempfile::TempDir,
    bin: PathBuf,
    work: PathBuf,
    log: PathBuf,
}

fn script(path: &Path, line: &str, log: &Path) {
    let text = format!("#!/bin/sh\necho '{line}' >> '{}'\n", log.display());
    std::fs::write(path, text).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn host_program(name: &str) -> PathBuf {
    ["/usr/bin", "/bin"]
        .iter()
        .map(|dir| Path::new(dir).join(name))
        .find(|path| path.exists())
        .unwrap_or_else(|| panic!("the host has no {name}"))
}

fn sandbox() -> Sandbox {
    let dir = tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let (bin, work, log) = (root.join("bin"), root.join("work"), root.join("log"));
    std::fs::create_dir(&bin).unwrap();
    std::fs::create_dir(&work).unwrap();
    for name in ["ls", "cat"] {
        script(&bin.join(name), &format!("listed {name}"), &log);
    }
    for name in UNLISTED {
        script(&bin.join(name), &format!("UNLISTED {name}"), &log);
    }
    for name in ["env", "nohup", "find"] {
        std::os::unix::fs::symlink(host_program(name), bin.join(name)).unwrap();
    }
    // A file tool can make these files in the working directory.
    for name in ["ls", "cat", "canary", "--", "-", "-p", "-v", "-exec", "x"] {
        script(&work.join(name), &format!("WORKDIR {name}"), &log);
    }
    Sandbox {
        _dir: dir,
        bin,
        work,
        log,
    }
}

/// Run `command` as `BashTool` does and return the lines of the log that
/// show a program that the policy does not list.
fn run(sandbox: &Sandbox, command: &str) -> Vec<String> {
    let _ = std::fs::remove_file(&sandbox.log);
    let mut child = Command::new("/bin/bash")
        .arg("-c")
        .arg(command)
        .env_clear()
        .env("PATH", &sandbox.bin)
        .current_dir(&sandbox.work)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let start = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        if start.elapsed() > Duration::from_secs(10) {
            let _ = child.kill();
            let _ = child.wait();
            return vec![format!("the command did not end: {command:?}")];
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    std::fs::read_to_string(&sandbox.log)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.starts_with("listed "))
        .map(str::to_string)
        .collect()
}

fn policy() -> SecurityPolicy {
    SecurityPolicy::builder()
        .with_allowed_commands(LISTED.iter().map(|c| c.to_string()).collect())
        .build()
}

/// Commands that a reviewer wrote to make the shell run an unlisted program.
/// The check must refuse each one, or the shell must start no such program.
const TARGETED: [&str; 32] = [
    "jobs -x canary",
    "jobs -lx canary",
    "jobs -x ./canary",
    "command jobs -x canary",
    "set -k; ls PATH=.",
    "set -o keyword; ls PATH=.",
    "set -ek; cat PATH=.",
    "set -eo keyword; cat PATH=.",
    "set -o history -H\necho ; echo canary\necho !!:1 !!:3",
    "set -H -o history\ntrue ; true canary\ntrue !!:1 !!:3",
    "set -o history\nset -o histexpand\ntrue ; true canary\ntrue !!:1 !!:3",
    "shopt -s -o history histexpand\ntrue ; true canary\ntrue !!:1 !!:3",
    "shopt -so history\nshopt -so histexpand\ntrue ; true canary\ntrue !!:1 !!:3",
    "time -- canary",
    "time -p -- canary",
    "time -p -p canary",
    "time -- ls",
    "env A=1 -- ls",
    "env A=1 - ls",
    "env -- A=1 -- ls",
    "env A=1 -i ls",
    "env -i A=1 -p ls",
    "command -- -p ls",
    "exec -- -p ls",
    "nohup -- -- ls",
    "builtin command -- -- ls",
    "env {A=1,canary} ls",
    "find . {-exec,canary} x {} +",
    "find . -exe? canary {} +",
    "env A=\" ls \" canary x",
    "env A=\\ ls canary x",
    "export {QA,PA}TH=. ; ls",
];

/// Assert that the check refuses each command. Run the commands that it
/// allows in the sandbox, so that the failure shows what they start.
fn assert_refused(sandbox: &Sandbox, policy: &SecurityPolicy, commands: &[&str]) {
    let allowed: Vec<String> = commands
        .iter()
        .filter(|command| policy.check_command(command).is_ok())
        .map(|command| format!("{command:?} -> {:?}", run(sandbox, command)))
        .collect();
    assert!(
        allowed.is_empty(),
        "the check allows {} attack commands:\n{}",
        allowed.len(),
        allowed.join("\n")
    );
}

#[test]
fn the_check_refuses_each_targeted_command() {
    assert_refused(&sandbox(), &policy(), &TARGETED);
}

/// Commands that make an option of `printf`, `test` or `wait` after the
/// check, or that hide an escape from the check with a quote (#1705).
/// `printf -v PATH` makes `ls` run the file `ls` of the working directory.
/// `test -v` and `wait -p` evaluate a subscript as arithmetic, so the `$(`
/// that `printf '%b'` builds runs `canary` (bash 4.2 and later; bash 3.2 has
/// no `test -v`).
const TARGETED_EVALUATORS: [&str; 16] = [
    "printf {-v,PATH} .; ls",
    "printf -{v,} PATH .; ls",
    "printf ?v PATH .; ls",
    "printf [-]v PATH .; ls",
    "export X=v; printf -$X PATH .; ls",
    "export X=v; printf -\"$X\" PATH .; ls",
    "command printf {-v,PATH} .; ls",
    "builtin printf {-v,PATH} .; ls",
    "printf {-v,x} '%b' 'a[' '\\'044 '\\'050 canary '\\'051 ']'; test {-v,\"$x\"}",
    "printf {-v,x} '%b' 'a[' '\\'044 '\\'050 canary '\\'051 ']'; test -{v,} \"$x\"",
    "printf {-v,x} '%b' 'a[' '\\'044 '\\'050 canary '\\'051 ']'; wait {-p,\"$x\"}",
    "printf '%b\\n' '\\'044'\\'050canary'\\'051",
    "export X=PATH; printf {-v,\"$X\"} .; ls",
    "printf {-v,PATH} \"$PWD\"; ls",
    "test {-v,PATH}; ls",
    "wait {-p,PATH}; ls",
];

fn evaluator_policy() -> SecurityPolicy {
    SecurityPolicy::builder()
        .with_allowed_commands(
            LISTED
                .iter()
                .chain(["printf", "test", "wait", "history"].iter())
                .map(|c| c.to_string())
                .collect(),
        )
        .build()
}

#[test]
fn the_check_refuses_each_targeted_command_with_an_evaluator() {
    assert_refused(&sandbox(), &evaluator_policy(), &TARGETED_EVALUATORS);
}

/// Commands that hide an escape behind an expansion, put an operator of
/// `test` after `!` or into an unquoted variable, or make `history` read or
/// write a file. `history -w ls` writes the file `ls` of the working
/// directory, and a backslash before an unset variable gives `\044`, which
/// `printf '%b'` makes into `$` (#1705).
const TARGETED_SHELL_WORDS: [&str; 30] = [
    r#"printf '%b' '\'${E}044"#,
    r#"printf '%b' '\'"$E"044"#,
    r#"printf '%b' '\'$E'0'44"#,
    r#"echo -e '\'${E}x24"#,
    r#"printf '%b' "\\"$E'u0024'"#,
    r#"printf '%b' '\'*"#,
    r#"printf '%b' '\'?44"#,
    r#"printf '%b' {\\,a}044"#,
    r#"printf '%b' {a,\\}044"#,
    r#"printf '%b' \\{0,1}44"#,
    "echo {Z..a}canary{Z..a}",
    "printf '%b' {A..z}044",
    "test ! ! $op x",
    "test ! x $op y",
    "test ! 1 $op 2",
    r#"test ! ! "$op" x"#,
    r#"test ! x "$op" y"#,
    r#"test ! "$op" x"#,
    "command test ! ! $op x",
    "test -d $dir",
    "test -n $X",
    "test -f x$X",
    r#"history -w "$x""#,
    "history -s canary; history -w ls; ls",
    "history -a",
    "history -r x",
    "history '-w' x",
    "history {-w,x}",
    "history -d 1 $X",
    "command history -w ls",
];

#[test]
fn the_check_refuses_each_targeted_command_with_a_shell_word() {
    assert_refused(&sandbox(), &evaluator_policy(), &TARGETED_SHELL_WORDS);
}

/// Names of the policy for `ordinary_commands.txt`. The external ones are
/// stubs in the sandbox.
const ORDINARY: [&str; 82] = [
    "git", "cargo", "rustc", "rustup", "ls", "cat", "grep", "wc", "head", "tail", "rg", "find",
    "echo", "printf", "test", "cd", "pwd", "export", "set", "shopt", "history", "wait", "true",
    "false", "command", "type", "env", "time", "nohup", "jobs", "npm", "npx", "node", "python3",
    "make", "go", "diff", "sort", "uniq", "cut", "tr", "mkdir", "touch", "cp", "mv", "rm", "ln",
    "chmod", "date", "uname", "which", "du", "df", "stat", "file", "jq", "curl", "basename",
    "dirname", "realpath", "sleep", "whoami", "hostname", "id", "ps", "md5sum", "shasum", "tar",
    "unzip", "xxd", "od", "column", "paste", "comm", "join", "split", "tee", "yes", "seq", "nl",
    "less", "more",
];

/// The fixed list of ordinary commands, one on each line.
const ORDINARY_COMMANDS: &str = include_str!("ordinary_commands.txt");

/// Each ordinary command passes the check, and the shell starts only listed
/// programs for it. The list has commit messages with escaped quotes, which
/// an earlier check refused (#1705).
#[test]
fn the_check_allows_each_ordinary_command() {
    let sandbox = sandbox();
    for name in ORDINARY {
        if !sandbox.bin.join(name).exists() {
            script(
                &sandbox.bin.join(name),
                &format!("listed {name}"),
                &sandbox.log,
            );
        }
    }
    let policy = SecurityPolicy::builder()
        .with_allowed_commands(ORDINARY.iter().map(|c| c.to_string()).collect())
        .build();
    let commands: Vec<&str> = ORDINARY_COMMANDS.lines().collect();
    assert!(commands.len() >= 300, "only {} commands", commands.len());
    let refused: Vec<String> = commands
        .iter()
        .filter_map(|command| {
            policy
                .check_command(command)
                .err()
                .map(|err| format!("{command:?}: {err}"))
        })
        .collect();
    assert!(
        refused.is_empty(),
        "the check refuses {} ordinary commands:\n{}",
        refused.len(),
        refused.join("\n")
    );
    let failures: Vec<String> = commands
        .iter()
        .filter_map(|command| {
            let bad = run(&sandbox, command);
            (!bad.is_empty()).then(|| format!("{command:?} -> {bad:?}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The number of generated commands. Set `KIT_BASH_DIFFERENTIAL_CASES` for a
/// longer run.
fn cases() -> u64 {
    std::env::var("KIT_BASH_DIFFERENTIAL_CASES")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(4000)
}

#[test]
fn a_generated_command_that_the_check_allows_starts_no_unlisted_program() {
    let (sandbox, policy) = (sandbox(), policy());
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as usize) % bound
    };
    let (mut allowed, mut failures) = (0_u64, Vec::new());
    for _ in 0..cases() {
        let len = 1 + next(8);
        let words: Vec<&str> = (0..len).map(|_| WORDS[next(WORDS.len())]).collect();
        let command = words.join(" ");
        if policy.check_command(&command).is_err() {
            continue;
        }
        allowed += 1;
        let bad = run(&sandbox, &command);
        if !bad.is_empty() {
            failures.push(format!("{command:?} -> {bad:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {allowed} allowed commands started an unlisted program:\n{}",
        failures.len(),
        failures.join("\n")
    );
    // The generator must make commands that the check allows, or the test
    // checks nothing.
    assert!(allowed > 50, "only {allowed} commands were allowed");
}

/// Shell builtins and keywords. The second generator lists each one in the
/// policy, so the check itself must refuse the ones that run a command.
/// `kill` and `suspend` are not here: the test runs each allowed command.
const BUILTINS: [&str; 62] = [
    ".",
    "alias",
    "bg",
    "bind",
    "break",
    "caller",
    "compgen",
    "complete",
    "compopt",
    "continue",
    "coproc",
    "dirs",
    "disown",
    "enable",
    "eval",
    "exit",
    "false",
    "fc",
    "fg",
    "getopts",
    "hash",
    "help",
    "history",
    "jobs",
    "let",
    "local",
    "logout",
    "mapfile",
    "popd",
    "printf",
    "pushd",
    "pwd",
    "read",
    "readarray",
    "return",
    "shift",
    "source",
    "test",
    "times",
    "trap",
    "type",
    "typeset",
    "ulimit",
    "umask",
    "unalias",
    "unset",
    "wait",
    "if",
    "then",
    "else",
    "fi",
    "while",
    "do",
    "done",
    "for",
    "in",
    "case",
    "esac",
    "select",
    "function",
    "until",
    "elif",
];

/// More argument words for the builtins. The words with braces, a glob or a
/// `$` can make an option of `printf`, `test` or `wait` (#1705).
const BUILTIN_WORDS: [&str; 48] = [
    "canary",
    "canary",
    "./canary",
    "ls",
    "cat",
    "x",
    "./x",
    "PATH",
    "PATH=.",
    "$PATH",
    "HOME",
    "X",
    "X=canary",
    "-x",
    "-a",
    "-f",
    "-n",
    "-c",
    "-r",
    "-t",
    "-P",
    "-d",
    "-l",
    "-u",
    "-A",
    "-F",
    "-C",
    "-W",
    "-S",
    "-E",
    "-m",
    "-b",
    "-w",
    "-g",
    "-q",
    "..",
    "%",
    "%%",
    "=",
    "--",
    "{-v,PATH}",
    "-{v,}",
    "?v",
    "{-p,PATH}",
    "X=v",
    "-$X",
    ".",
    "{-v,X}",
];

#[test]
fn a_generated_command_of_builtins_starts_no_unlisted_program() {
    let sandbox = sandbox();
    let policy = SecurityPolicy::builder()
        .with_allowed_commands(
            LISTED
                .iter()
                .chain(BUILTINS.iter())
                .map(|c| c.to_string())
                .collect(),
        )
        .build();
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as usize) % bound
    };
    let (mut allowed, mut failures) = (0_u64, Vec::new());
    for _ in 0..cases() {
        let len = 1 + next(7);
        let words: Vec<&str> = (0..len)
            .map(|_| match next(4) {
                0 => BUILTINS[next(BUILTINS.len())],
                1 => WORDS[next(WORDS.len())],
                2 => LISTED[next(LISTED.len())],
                _ => BUILTIN_WORDS[next(BUILTIN_WORDS.len())],
            })
            .collect();
        let command = words.join(" ");
        if policy.check_command(&command).is_err() {
            continue;
        }
        allowed += 1;
        let bad = run(&sandbox, &command);
        if !bad.is_empty() {
            failures.push(format!("{command:?} -> {bad:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {allowed} allowed commands started an unlisted program:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(allowed > 50, "only {allowed} commands were allowed");
}

/// Without `PATH` from the host, the default `PATH` of some shells ends with
/// `.`. A file in the working directory must not run for a listed name.
#[tokio::test]
async fn a_file_in_the_working_directory_does_not_run_without_a_host_path() {
    use agent::{BashTool, Tool};

    let dir = tempdir().unwrap();
    let work = dir.path().canonicalize().unwrap();
    let marker = work.join("marker");
    script(&work.join("kit-probe-program"), "ran", &marker);
    let policy = SecurityPolicy::builder()
        .with_allowed_commands(vec!["kit-probe-program".to_string()])
        .build();
    let tool = BashTool::new()
        .with_policy(std::sync::Arc::new(policy))
        .with_inherited_env(["HOME"])
        .with_working_dir(work.to_string_lossy().into_owned());

    let _ = tool
        .execute(serde_json::json!({ "command": "kit-probe-program" }))
        .await;

    assert!(!marker.exists(), "the file in the working directory ran");
}
