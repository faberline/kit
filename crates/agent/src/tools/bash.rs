use crate::error::{AgentError, AgentResult};
use crate::security::SecurityPolicy;
use crate::tools::text::truncate_at_char_boundary;
use crate::tools::tool::{Tool, ToolParameter};
use async_trait::async_trait;
use serde::Deserialize;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, BufReader};
use tokio::process::Command;
use tokio::time::timeout;
use tracing::debug;

/// Tool for executing shell commands
pub struct BashTool {
    default_timeout: Duration,
    max_output_size: usize,
    shell: String,
    working_dir: Option<String>,
    inherited_env: Vec<String>,
    policy: Arc<SecurityPolicy>,
}

/// The environment variables that the shell gets from the host by default.
/// The tool removes all other variables, so a key in the host environment
/// does not reach the command (#591).
pub const DEFAULT_INHERITED_ENV: &[&str] = &[
    "PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR",
];

/// The `PATH` of the shell when the host gives none: the list does not have
/// `PATH`, or the host does not set it. It holds only system directories.
const FALLBACK_PATH: &str = "/usr/bin:/bin";

impl BashTool {
    /// Create the tool with a 120 second timeout, a 100000 byte output limit per stream, the shell `/bin/bash`, and the default [`SecurityPolicy`].
    pub fn new() -> Self {
        Self {
            default_timeout: Duration::from_secs(120),
            max_output_size: 100_000,
            shell: "/bin/bash".to_string(),
            working_dir: None,
            inherited_env: DEFAULT_INHERITED_ENV
                .iter()
                .map(|name| name.to_string())
                .collect(),
            policy: Arc::new(SecurityPolicy::default()),
        }
    }

    /// Set the names of the host environment variables that the shell gets.
    /// The shell gets no other variable from the host. The default is
    /// [`DEFAULT_INHERITED_ENV`]. When the shell gets no `PATH` from the
    /// host, its `PATH` is `/usr/bin:/bin`.
    ///
    /// # Examples
    ///
    /// ```
    /// use agent::BashTool;
    ///
    /// // The shell gets only PATH from the host.
    /// let tool = BashTool::new().with_inherited_env(["PATH"]);
    /// # let _ = tool;
    /// ```
    pub fn with_inherited_env<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inherited_env = names.into_iter().map(Into::into).collect();
        self
    }

    /// The shell process for `command`: an empty environment plus the
    /// inherited variables, the working directory, a null stdin (the shell
    /// never reads the stdin of the host), piped output, and
    /// `kill_on_drop`, so a child that is still alive when the handle drops
    /// is killed, not left running. On Unix the shell leads a new process
    /// group, so a time limit can end its children too (#635).
    fn shell_command(&self, command: &str) -> Command {
        let mut cmd = Command::new(&self.shell);
        cmd.arg("-c").arg(command);
        cmd.env_clear();
        let mut has_path = false;
        for name in &self.inherited_env {
            if let Some(value) = std::env::var_os(name) {
                has_path |= name == "PATH";
                cmd.env(name, value);
            }
        }
        // Without `PATH` the shell uses a default of its own. The default of
        // some builds ends with `.`, so a file in the working directory
        // would run for a listed name that is in no system directory.
        if !has_path {
            cmd.env("PATH", FALLBACK_PATH);
        }
        if let Some(ref dir) = self.working_dir {
            cmd.current_dir(dir);
        }
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        cmd.kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        cmd
    }

    /// Set the security policy that checks each command.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use agent::{BashTool, SecurityPolicy, Tool};
    ///
    /// let tool = BashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
    /// assert_eq!(tool.name(), "bash");
    /// #[cfg(unix)]
    /// {
    ///     let rt = tokio::runtime::Builder::new_current_thread()
    ///         .enable_all()
    ///         .build()
    ///         .unwrap();
    ///     let out = rt
    ///         .block_on(tool.execute(serde_json::json!({"command": "echo hi"})))
    ///         .unwrap();
    ///     assert_eq!(out["exit_code"], 0);
    ///     assert_eq!(out["stdout"], "hi\n");
    /// }
    /// ```
    pub fn with_policy(mut self, policy: Arc<SecurityPolicy>) -> Self {
        self.policy = policy;
        self
    }

    /// Set the default time limit of a command. The `shell_timeout` of the
    /// policy caps it, and caps the `timeout` argument of each call.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout;
        self
    }

    /// Set the largest output of stdout and of stderr, in bytes. The tool keeps at most
    /// this many bytes of each stream in memory and cuts longer output.
    pub fn with_max_output_size(mut self, size: usize) -> Self {
        self.max_output_size = size;
        self
    }

    /// Set the working directory of the shell.
    pub fn with_working_dir(mut self, dir: impl Into<String>) -> Self {
        self.working_dir = Some(dir.into());
        self
    }

    /// The time limit of one command: `requested_ms`, or the default when it is
    /// `None`, but never more than `shell_timeout` of the policy (#594).
    fn time_limit(&self, requested_ms: Option<u64>) -> Duration {
        requested_ms
            .map(Duration::from_millis)
            .unwrap_or(self.default_timeout)
            .min(self.policy.shell_timeout)
    }

    async fn execute_impl(&self, args: BashArgs) -> AgentResult<serde_json::Value> {
        self.policy.check_command(&args.command)?;

        let timeout_duration = self.time_limit(args.timeout);

        // The command can hold a secret, so its text does not go into the log.
        let length = args.command.len();
        debug!("Executing a command of {length} bytes");

        let mut child = self
            .shell_command(&args.command)
            .spawn()
            .map_err(|e| AgentError::CommandFailed(format!("Failed to spawn command: {}", e)))?;
        // Tokio gives the id until the child is reaped; it was just spawned.
        let pid = child.id().expect("a spawned child has an id");
        let mut guard = GroupGuard::new(pid);

        let mut stdout_pipe = child.stdout.take().unwrap();
        let mut stderr_pipe = child.stderr.take().unwrap();
        // Each buffer keeps one byte more than the limit, so the truncation
        // check below sees that the output was cut.
        let keep = self.max_output_size.saturating_add(1);
        let mut stdout_bytes = Vec::new();
        let mut stderr_bytes = Vec::new();
        let mut out_chunk = [0u8; DRAIN_CHUNK];
        let mut err_chunk = [0u8; DRAIN_CHUNK];

        // Read both pipes and wait for the shell in one loop. The loop ends at
        // EOF on both pipes, or `EXIT_DRAIN` after the shell exits when no
        // more output comes: a background process of the command can keep
        // the pipes open (#635). After the limit, the output is read and
        // discarded, so the child does not block on a full pipe.
        // True when the drain deadline ended the loop: a process of the
        // command still holds a pipe open.
        let mut drained = false;
        let run = async {
            let mut stdout_done = false;
            let mut stderr_done = false;
            let mut exited = false;
            // The bytes that the pipes held when the shell exited and that are not read yet.
            let (mut out_left, mut err_left) = (0usize, 0usize);
            // One deadline, set when the shell exits: new output must not
            // reset it, or a background writer keeps the call open.
            let mut drain_end = tokio::time::Instant::now();
            while !(stdout_done && stderr_done) {
                let is_read = (stdout_done || out_left == 0) && (stderr_done || err_left == 0);
                tokio::select! {
                    read = stdout_pipe.read(&mut out_chunk), if !stdout_done => match read {
                        Ok(n) if n > 0 => {
                            out_left = out_left.saturating_sub(n);
                            keep_bounded(&mut stdout_bytes, &out_chunk[..n], keep);
                        }
                        _ => stdout_done = true,
                    },
                    read = stderr_pipe.read(&mut err_chunk), if !stderr_done => match read {
                        Ok(n) if n > 0 => {
                            err_left = err_left.saturating_sub(n);
                            keep_bounded(&mut stderr_bytes, &err_chunk[..n], keep);
                        }
                        _ => stderr_done = true,
                    },
                    _ = child.wait(), if !exited => {
                        exited = true;
                        (out_left, err_left) = (held(&stdout_pipe), held(&stderr_pipe));
                        drain_end = tokio::time::Instant::now() + EXIT_DRAIN;
                    }
                    _ = tokio::time::sleep_until(drain_end), if exited && is_read => {
                        drained = true;
                        break;
                    }
                }
            }
            // `wait` gives the same status again after the shell exits.
            child.wait().await
        };

        let outcome = timeout(timeout_duration, run).await;
        if drained {
            // End the background processes that kept the pipes open.
            kill_group(pid);
        }
        guard.disarm();
        let status = match outcome {
            Ok(status) => status,
            Err(_) => {
                kill_tree(&mut child, pid).await;
                return Err(AgentError::CommandTimeout(
                    crate::cancellation_timeout::timeout_secs(timeout_duration),
                ));
            }
        };
        let status = status.map_err(command_execution_error)?;

        let exit_code = status.code().unwrap_or(-1);
        let mut stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
        let mut stderr = String::from_utf8_lossy(&stderr_bytes).to_string();

        let stdout_truncated = stdout.len() > self.max_output_size;
        let stderr_truncated = stderr.len() > self.max_output_size;

        if stdout_truncated {
            truncate_at_char_boundary(&mut stdout, self.max_output_size);
            stdout.push_str("\n... [output truncated]");
        }

        if stderr_truncated {
            truncate_at_char_boundary(&mut stderr, self.max_output_size);
            stderr.push_str("\n... [output truncated]");
        }

        Ok(serde_json::json!({
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "success": exit_code == 0,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated
        }))
    }
}

/// Sends `SIGKILL` to the process group that the shell leads, on Unix: the
/// children and grandchildren of the command, such as `sleep 30 &` (#635).
/// The shell leads the group (`process_group(0)`), so the group id is `pid`.
/// `rustix::process::kill_process_group` is a safe call; it needs no `unsafe`
/// and no outside program.
fn kill_group(pid: u32) {
    #[cfg(unix)]
    {
        use rustix::process::{kill_process_group, Pid, Signal};
        // An error means that the group has already ended.
        let group = i32::try_from(pid).ok().and_then(Pid::from_raw);
        let _ = group.map(|group| kill_process_group(group, Signal::KILL));
    }
    #[cfg(not(unix))]
    let _ = pid;
}

/// Ends the shell and, on Unix, each process in its process group.
async fn kill_tree(child: &mut tokio::process::Child, pid: u32) {
    kill_group(pid);
    let _ = child.kill().await;
}

/// Kills the process group of a running command when it drops while armed.
///
/// `kill_on_drop` ends only the shell. When the caller drops the call future,
/// for example an outer time limit or a cancel, the children of the command
/// would run on. The guard ends them too. Call `disarm` when the command has
/// ended or when the call has killed the group itself.
struct GroupGuard {
    pid: Option<u32>,
}

impl GroupGuard {
    fn new(pid: u32) -> Self {
        Self { pid: Some(pid) }
    }

    fn disarm(&mut self) {
        self.pid = None;
    }
}

impl Drop for GroupGuard {
    fn drop(&mut self) {
        if let Some(pid) = self.pid {
            kill_group(pid);
        }
    }
}

impl Default for BashTool {
    fn default() -> Self {
        Self::new()
    }
}

/// The size of one read from a pipe of `BashTool`.
const DRAIN_CHUNK: usize = 8192;

#[cfg(unix)]
use std::os::fd::AsFd as Pipe;
#[cfg(not(unix))]
trait Pipe {}
#[cfg(not(unix))]
impl<T> Pipe for T {}

/// The number of bytes that `pipe` holds now. It is 0 on a system without this call.
fn held(pipe: &impl Pipe) -> usize {
    #[cfg(unix)]
    let bytes = rustix::io::ioctl_fionread(pipe).unwrap_or(0);
    #[cfg(not(unix))]
    let bytes = {
        let _ = pipe;
        0u64
    };
    bytes as usize
}

/// Append `chunk` to `kept`, but keep at most `limit` bytes in all.
fn keep_bounded(kept: &mut Vec<u8>, chunk: &[u8], limit: usize) {
    let room = limit.saturating_sub(kept.len());
    kept.extend_from_slice(&chunk[..chunk.len().min(room)]);
}

/// A line reader that keeps at most `max` bytes of each line.
///
/// The bytes of a line after `max` are read and discarded. A cut line ends on
/// a character boundary. `next_line` is cancel safe: the partial line stays in
/// the reader, so `tokio::select!` can drop the future without a loss.
struct BoundedLines<R> {
    reader: R,
    max: usize,
    line: Vec<u8>,
    cut: bool,
    /// The bytes that the pipe held when the shell exited and that are not read yet.
    left: usize,
}

impl<R: AsyncRead + Pipe> BoundedLines<BufReader<R>> {
    /// Note the bytes that wait now. The shell exited, so they hold all of its output.
    fn note_held(&mut self) {
        self.left = self.reader.buffer().len() + held(self.reader.get_ref());
    }
}

impl<R: AsyncBufRead + Unpin> BoundedLines<R> {
    fn new(reader: R, max: usize) -> Self {
        Self {
            reader,
            max,
            line: Vec::new(),
            cut: false,
            left: 0,
        }
    }

    /// Return the next line without its newline, or `None` at the end of the stream.
    ///
    /// A line that is not UTF-8 is decoded lossily: each bad byte becomes U+FFFD.
    async fn next_line(&mut self) -> std::io::Result<Option<String>> {
        loop {
            let available = self.reader.fill_buf().await?;
            if available.is_empty() {
                return Ok(self.rest());
            }
            let newline = available.iter().position(|&b| b == b'\n');
            let end = newline.unwrap_or(available.len());
            let room = self.max.saturating_sub(self.line.len());
            let keep = end.min(room);
            self.line.extend_from_slice(&available[..keep]);
            self.cut |= keep < end;
            // No await between the copy and the consume: the state stays
            // correct when the caller drops this future.
            let used = end + usize::from(newline.is_some());
            self.reader.consume(used);
            self.left = self.left.saturating_sub(used);
            if newline.is_some() {
                return Ok(Some(self.take_line()));
            }
        }
    }

    /// The text after the last newline, if there is some.
    fn rest(&mut self) -> Option<String> {
        (!self.line.is_empty() || self.cut).then(|| self.take_line())
    }

    fn take_line(&mut self) -> String {
        let mut bytes = std::mem::take(&mut self.line);
        if std::mem::take(&mut self.cut) {
            // The cut can fall inside a character. Drop the incomplete tail.
            if let Err(e) = std::str::from_utf8(&bytes) {
                if e.error_len().is_none() {
                    bytes.truncate(e.valid_up_to());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[derive(Debug, Deserialize)]
struct BashArgs {
    command: String,
    timeout: Option<u64>,
}

#[async_trait]
impl Tool for BashTool {
    fn name(&self) -> &str {
        "bash"
    }

    fn requires_approval(&self) -> bool {
        self.policy.requires_approval(self.name())
    }

    fn description(&self) -> &str {
        "Execute a bash command and return its output."
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "command".to_string(),
                description: "The bash command to execute".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "timeout".to_string(),
                description: "Timeout in milliseconds. The policy sets the largest value."
                    .to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: BashArgs = serde_json::from_value(arguments)?;
        self.execute_impl(args).await
    }
}

/// How long `BashTool` and `StreamingBashTool` keep reading after the shell
/// exits when no new output comes and a pipe has no EOF yet (#623, #635). The shell writes its
/// output before it exits, so this time only covers reading what the pipes
/// already hold.
const EXIT_DRAIN: Duration = Duration::from_millis(100);

/// Tool for executing bash commands with streaming output.
///
/// Like [`BashTool`], it checks each command with its [`SecurityPolicy`]
/// before the shell starts (#595).
pub struct StreamingBashTool {
    inner: BashTool,
}

impl StreamingBashTool {
    /// Create the tool with the defaults of [`BashTool`].
    pub fn new() -> Self {
        Self {
            inner: BashTool::new(),
        }
    }

    /// Set the security policy that checks each command, as
    /// [`BashTool::with_policy`] does.
    pub fn with_policy(mut self, policy: Arc<SecurityPolicy>) -> Self {
        self.inner = self.inner.with_policy(policy);
        self
    }

    /// Run `command` and call `on_output` for each line of stdout and stderr.
    ///
    /// Each line keeps at most `max_output_size` bytes of [`BashTool`]. The tool
    /// cuts a longer line on a character boundary and discards the rest of it.
    ///
    /// Returns the exit code of the shell, or -1 when a signal ended the process.
    /// `timeout_ms` overrides the default time limit. The limit is never more than
    /// `shell_timeout` of the [`SecurityPolicy`]. It is the limit of the shell: when the shell ends
    /// in time, `on_output` still gets all its output, so the call can take longer. After the
    /// exit, the call reads the output that the pipes held at that time. A background process
    /// that writes without a pause fills the pipes, so then the call gives up to the size of the
    /// pipe buffers to `on_output` (see `docs/limits.md`).
    ///
    /// # Errors
    ///
    /// Returns the error of [`SecurityPolicy::check_command`] when the policy
    /// refuses `command`. The shell then does not start.
    /// Returns [`AgentError::CommandFailed`] when the shell does not start or wait,
    /// and [`AgentError::CommandTimeout`] when the time limit ends first.
    pub async fn execute_streaming<F>(
        &self,
        command: &str,
        timeout_ms: Option<u64>,
        mut on_output: F,
    ) -> AgentResult<i32>
    where
        F: FnMut(StreamOutput) + Send,
    {
        self.inner.policy.check_command(command)?;
        let timeout_duration = self.inner.time_limit(timeout_ms);

        let mut child =
            self.inner.shell_command(command).spawn().map_err(|e| {
                AgentError::CommandFailed(format!("Failed to spawn command: {}", e))
            })?;
        // Tokio gives the id until the child is reaped; it was just spawned.
        let pid = child.id().expect("a spawned child has an id");
        let mut guard = GroupGuard::new(pid);

        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();

        let max = self.inner.max_output_size;
        let mut stdout_reader = BoundedLines::new(BufReader::new(stdout), max);
        let mut stderr_reader = BoundedLines::new(BufReader::new(stderr), max);

        // Read both streams and wait for the shell at the same time. The loop
        // ends at EOF on both streams after the shell exits, or `EXIT_DRAIN`
        // after the shell exits when all of its output is read, also with a slow
        // `on_output`. A background process of the command, or a process that
        // inherited a pipe, can hold the write end open after the shell exits,
        // so EOF alone is not enough (#623).
        // The time limit applies only until the shell exits. After that, the
        // loop reads only the output that the pipes held at the exit, so a slow
        // `on_output` does not turn a shell that ended in time into a timeout (#1712).
        // One timer for the whole loop: a new timer in each turn would not see
        // the limit while each turn has output to read.
        let limit = tokio::time::sleep(timeout_duration);
        tokio::pin!(limit);
        // The exit status, when the shell exited.
        let mut status = None;
        // True when the drain deadline ended the loop: a process of the
        // command still holds a pipe open.
        let mut drained = false;
        // True when the time limit ended before the shell did.
        let mut timed_out = false;
        let mut stdout_done = false;
        let mut stderr_done = false;
        // One deadline, set when the shell exits: new output must not
        // reset it, or a background writer keeps the call open. Only output that is not read
        // yet moves it.
        let mut drain_end = tokio::time::Instant::now();
        // The arms of the `select!` set flags and do not leave the loop. Which arm
        // runs first depends on the machine, and a jump in an arm would leave lines
        // that only some runs reach.
        while !(drained || timed_out || (stdout_done && stderr_done && status.is_some())) {
            let exited = status.is_some();
            let mut exit = None;
            tokio::select! {
                result = stdout_reader.next_line(), if !stdout_done => {
                    match result {
                        Ok(Some(line)) => on_output(StreamOutput::Stdout(line)),
                        // A pipe read error ends the stream like EOF.
                        Ok(None) | Err(_) => stdout_done = true,
                    }
                }
                result = stderr_reader.next_line(), if !stderr_done => {
                    match result {
                        Ok(Some(line)) => on_output(StreamOutput::Stderr(line)),
                        Ok(None) | Err(_) => stderr_done = true,
                    }
                }
                result = child.wait(), if !exited => exit = Some(result),
                _ = &mut limit, if !exited => {
                    // The shell can have exited before the limit, while the
                    // loop gave its output to a slow `on_output`.
                    exit = exited_in_time(child.try_wait());
                    timed_out = exit.is_none();
                }
                _ = tokio::time::sleep_until(drain_end), if exited => {
                    // `next_line` reads the text after the last newline and goes on to
                    // wait, so only this place sees that all is read. The bytes that the
                    // pipes held at the exit are limited, so a background writer does not
                    // move the deadline without an end.
                    drained = (stdout_done || stdout_reader.left == 0)
                        && (stderr_done || stderr_reader.left == 0);
                    drain_end = tokio::time::Instant::now() + EXIT_DRAIN;
                }
            }
            if let Some(result) = exit {
                status = Some(result);
                stdout_reader.note_held();
                stderr_reader.note_held();
                drain_end = tokio::time::Instant::now() + EXIT_DRAIN;
            }
        }

        if drained {
            // End the background processes that kept the pipes open.
            kill_group(pid);
        }
        guard.disarm();
        let Some(status) = status else {
            kill_tree(&mut child, pid).await;
            return Err(AgentError::CommandTimeout(
                crate::cancellation_timeout::timeout_secs(timeout_duration),
            ));
        };
        // Without an EOF, the text after the last newline is still in the readers.
        let rest = stdout_reader.rest().map(StreamOutput::Stdout);
        let rest = rest.into_iter();
        rest.chain(stderr_reader.rest().map(StreamOutput::Stderr))
            .for_each(&mut on_output);

        let status = status.map_err(command_wait_error)?;

        Ok(status.code().unwrap_or(-1))
    }
}

impl Default for StreamingBashTool {
    fn default() -> Self {
        Self::new()
    }
}

/// Output from streaming bash execution
#[derive(Debug, Clone)]
pub enum StreamOutput {
    /// A line from stdout.
    Stdout(String),
    /// A line from stderr.
    Stderr(String),
}

/// The status of a shell that exited before its time limit ended, from the
/// result of `try_wait` at the limit. `None` is a timeout.
fn exited_in_time(
    poll: std::io::Result<Option<std::process::ExitStatus>>,
) -> Option<std::io::Result<std::process::ExitStatus>> {
    poll.ok().flatten().map(Ok)
}

/// The error for a command whose exit status cannot be read.
fn command_execution_error(e: std::io::Error) -> AgentError {
    AgentError::CommandFailed(format!("Command execution failed: {e}"))
}

/// The error for a child process that cannot be waited for.
fn command_wait_error(e: std::io::Error) -> AgentError {
    AgentError::CommandFailed(format!("Failed to wait for command: {e}"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn os_errors_map_to_command_failed() {
        let e = || std::io::Error::other("boom");
        assert_eq!(
            super::command_execution_error(e()).to_string(),
            super::AgentError::CommandFailed("Command execution failed: boom".into()).to_string()
        );
        assert_eq!(
            super::command_wait_error(e()).to_string(),
            super::AgentError::CommandFailed("Failed to wait for command: boom".into()).to_string()
        );
    }

    use super::*;

    /// A policy that allows only the given first words of a command.
    fn allow_commands(commands: &[&str]) -> Arc<SecurityPolicy> {
        Arc::new(
            SecurityPolicy::builder()
                .with_allowed_commands(commands.iter().map(|c| c.to_string()).collect())
                .build(),
        )
    }

    #[tokio::test]
    async fn test_bash_echo() {
        let tool = BashTool::new().with_policy(allow_commands(&["echo", "exit"]));
        let result = tool
            .execute(serde_json::json!({
                "command": "echo 'Hello, World!'"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert!(result["stdout"].as_str().unwrap().contains("Hello, World!"));
    }

    #[tokio::test]
    async fn test_bash_exit_code() {
        let tool = BashTool::new().with_policy(allow_commands(&["echo", "exit"]));
        let result = tool
            .execute(serde_json::json!({
                "command": "exit 42"
            }))
            .await
            .unwrap();

        assert_eq!(result["exit_code"], 42);
        assert!(!result["success"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn test_streaming_bash() {
        let tool = StreamingBashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let mut lines = Vec::new();

        let exit_code = tool
            .execute_streaming(
                "echo 'line1' && echo 'line2' && echo 'line3'",
                Some(5000),
                |output| {
                    if let StreamOutput::Stdout(line) = output {
                        lines.push(line);
                    }
                },
            )
            .await
            .unwrap();

        assert_eq!(exit_code, 0);
        assert_eq!(lines.len(), 3);
    }

    /// A streaming callback that drops the output. The streaming tests share
    /// it, so one instance of `execute_streaming` runs each branch.
    #[cfg(unix)]
    fn ignore_output(_output: StreamOutput) {}

    /// Variables that bash sets itself in each shell.
    const SET_BY_BASH: &[&str] = &["PWD", "OLDPWD", "SHLVL", "_"];

    /// The names in the output of `compgen -e`, one per line.
    fn names(output: &str) -> Vec<String> {
        output.lines().map(str::to_string).collect()
    }

    /// A host variable that the shell must not get: one that is not in
    /// `allowed` and that bash does not set.
    fn host_only_var(allowed: &[&str]) -> Option<String> {
        std::env::vars_os()
            .filter_map(|(name, _)| name.into_string().ok())
            .find(|name| !allowed.contains(&name.as_str()) && !SET_BY_BASH.contains(&name.as_str()))
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_shell_gets_only_the_inherited_env() {
        let out = BashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute(serde_json::json!({ "command": "compgen -e" }))
            .await
            .unwrap();

        let names = names(out["stdout"].as_str().unwrap());
        assert!(names.iter().any(|n| n == "PATH"), "{names:?}");
        for name in &names {
            assert!(
                DEFAULT_INHERITED_ENV.contains(&name.as_str())
                    || SET_BY_BASH.contains(&name.as_str()),
                "the shell got {name} from the host (#591)"
            );
        }
        let secret = host_only_var(DEFAULT_INHERITED_ENV).expect("cargo sets CARGO_* variables");
        assert!(!names.contains(&secret), "{secret} reached the shell");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn with_inherited_env_sets_the_list() {
        let out = BashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .with_inherited_env(["HOME"])
            .execute(serde_json::json!({ "command": "compgen -e" }))
            .await
            .unwrap();

        let names = names(out["stdout"].as_str().unwrap());
        assert!(names.iter().any(|n| n == "HOME"), "{names:?}");
        // `PATH` is not from the host: it is the fixed fallback.
        for name in &names {
            assert!(
                name == "HOME" || name == "PATH" || SET_BY_BASH.contains(&name.as_str()),
                "the shell got {name} from the host"
            );
        }
        let out = BashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .with_inherited_env(["HOME"])
            .execute(serde_json::json!({ "command": "echo $PATH" }))
            .await
            .unwrap();
        assert_eq!(out["stdout"].as_str().unwrap().trim(), FALLBACK_PATH);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_streaming_shell_gets_only_the_inherited_env() {
        let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = lines.clone();
        StreamingBashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute_streaming("compgen -e", None, move |out| {
                if let StreamOutput::Stdout(line) = out {
                    sink.lock().unwrap().push(line);
                }
            })
            .await
            .unwrap();

        let names = lines.lock().unwrap().clone();
        assert!(names.iter().any(|n| n == "PATH"), "{names:?}");
        for name in &names {
            assert!(
                DEFAULT_INHERITED_ENV.contains(&name.as_str())
                    || SET_BY_BASH.contains(&name.as_str()),
                "the streaming shell got {name} from the host (#591)"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pid_gone_within_2s_is_false_for_a_live_process() {
        // This test process is alive, so the helper waits the full 2 s.
        assert!(!pid_gone_within_2s(&std::process::id().to_string()).await);
    }

    /// Wait up to 2 s for `pid` to disappear. Returns true when it is gone.
    #[cfg(unix)]
    async fn pid_gone_within_2s(pid: &str) -> bool {
        for _ in 0..20 {
            let alive = std::process::Command::new("kill")
                .args(["-0", pid])
                .status()
                .unwrap()
                .success();
            if !alive {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        false
    }

    /// A background process of the command keeps the write ends of both
    /// pipes open after the shell exits, so EOF does not come (#635). The call
    /// must return soon after the shell exits, with the output it wrote.
    #[cfg(unix)]
    #[tokio::test]
    async fn returns_when_the_shell_exits_and_a_background_process_holds_the_pipes() {
        let started = std::time::Instant::now();
        let out = BashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute(serde_json::json!({
                "command": "echo out; echo err >&2; sleep 3 &",
                "timeout": 2000
            }))
            .await
            .unwrap();

        assert_eq!(out["exit_code"], 0);
        assert_eq!(out["stdout"], "out\n");
        assert_eq!(out["stderr"], "err\n");
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(1), "took {elapsed:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_kills_the_child() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let bg_file = dir.path().join("bg");
        let command = format!(
            "sleep 30 & echo $! > {}; echo $$ > {}; wait",
            bg_file.display(),
            pid_file.display()
        );

        // The command needs redirection, so the test uses the permissive policy.
        let started = std::time::Instant::now();
        let err = BashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute(serde_json::json!({ "command": command, "timeout": 1000 }))
            .await
            .unwrap_err();

        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(5), "timeout took {elapsed:?}");
        assert!(
            matches!(err, AgentError::CommandTimeout(_)),
            "expected CommandTimeout, got {err:?}"
        );
        let pid = std::fs::read_to_string(&pid_file).unwrap();
        let pid = pid.trim();
        assert!(
            pid_gone_within_2s(pid).await,
            "child {pid} is still running after the timeout"
        );
        // The time limit ends the whole process group (#635).
        let bg = std::fs::read_to_string(&bg_file).unwrap();
        let bg = bg.trim();
        assert!(
            pid_gone_within_2s(bg).await,
            "background child {bg} is still running"
        );
    }

    fn capped_policy(secs: u64) -> Arc<SecurityPolicy> {
        let mut policy = SecurityPolicy::permissive();
        policy.shell_timeout = Duration::from_secs(secs);
        Arc::new(policy)
    }

    /// A limit under one second is rounded up in the error (#1072).
    #[cfg(unix)]
    #[tokio::test]
    async fn sub_second_limit_reports_one_second() {
        let tool = BashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .with_timeout(Duration::from_millis(500));
        let err = tool
            .execute(serde_json::json!({ "command": "sleep 2" }))
            .await
            .unwrap_err();
        assert!(
            matches!(err, AgentError::CommandTimeout(1)),
            "expected CommandTimeout(1), got {err:?}"
        );
    }

    #[test]
    fn time_limit_is_capped_by_the_policy() {
        let tool = BashTool::new()
            .with_timeout(Duration::from_secs(60))
            .with_policy(capped_policy(5));
        // The default and a larger argument are cut to shell_timeout (#594).
        assert_eq!(tool.time_limit(None), Duration::from_secs(5));
        assert_eq!(tool.time_limit(Some(u64::MAX)), Duration::from_secs(5));
        // A smaller argument or default stays.
        assert_eq!(tool.time_limit(Some(1500)), Duration::from_millis(1500));
        let short = BashTool::new()
            .with_timeout(Duration::from_secs(2))
            .with_policy(capped_policy(5));
        assert_eq!(short.time_limit(None), Duration::from_secs(2));
    }

    /// The streaming tool checks the policy before the shell starts (#595).
    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_checks_the_policy_before_the_shell_starts() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran");
        let command = format!("touch {}", marker.display());
        let tool = StreamingBashTool::new().with_policy(allow_commands(&["echo"]));
        let mut lines = Vec::new();
        let mut on_output = |o| lines.push(o);
        let result = tool.execute_streaming(&command, None, &mut on_output).await;
        assert!(matches!(result, Err(AgentError::CommandNotAllowed(_))));
        assert!(!marker.exists());

        let code = tool
            .execute_streaming("echo ok", None, &mut on_output)
            .await;
        assert_eq!(code.unwrap(), 0);
        // Only `echo` wrote a line; the refused command started no shell.
        assert_eq!(lines.len(), 1);
    }

    #[test]
    fn streaming_time_limit_is_capped_by_the_default_policy() {
        let tool = StreamingBashTool::new();
        let cap = SecurityPolicy::default().shell_timeout;
        assert_eq!(tool.inner.time_limit(Some(u64::MAX)), cap);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_large_timeout_argument_does_not_pass_the_policy_limit() {
        let started = std::time::Instant::now();
        let err = BashTool::new()
            .with_policy(capped_policy(1))
            .execute(serde_json::json!({ "command": "sleep 30", "timeout": 3_600_000 }))
            .await
            .unwrap_err();

        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(5), "timeout took {elapsed:?}");
        assert!(
            matches!(err, AgentError::CommandTimeout(1)),
            "expected CommandTimeout(1), got {err:?}"
        );
    }

    /// A command that starts `(sleep 1; touch marker)` in the background and waits.
    #[cfg(unix)]
    fn marker_command(marker: &std::path::Path) -> String {
        format!("(sleep 1; touch {}) & wait", marker.display())
    }

    /// A background writer does not keep the call open after the shell exits.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_background_writer_does_not_hold_the_call_open() {
        let tool = BashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let start = std::time::Instant::now();
        let out = tool
            .execute(serde_json::json!({ "command": "yes &" }))
            .await
            .unwrap();
        assert!(start.elapsed() < Duration::from_secs(5));
        assert_eq!(out["exit_code"], 0);
    }

    /// The same for the streaming tool.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_background_writer_does_not_hold_the_streaming_call_open() {
        let tool = StreamingBashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let start = std::time::Instant::now();
        let code = tool
            .execute_streaming("yes &", None, ignore_output)
            .await
            .unwrap();
        assert!(start.elapsed() < Duration::from_secs(5));
        assert_eq!(code, 0);
    }

    /// Dropping the call future kills the process group, not only the shell.
    #[cfg(unix)]
    #[tokio::test]
    async fn dropping_the_call_kills_the_process_group() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("marker");
        let tool = BashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let call = tool.execute(serde_json::json!({ "command": marker_command(&marker) }));
        // The outer limit drops the call future while the child runs.
        let outer = tokio::time::timeout(Duration::from_millis(300), call).await;
        assert!(outer.is_err(), "the call must still run at the outer limit");
        tokio::time::sleep(Duration::from_millis(1800)).await;
        assert!(!marker.exists(), "a child of the dropped call kept running");
    }

    /// The streaming tool kills the process group when its future drops.
    #[cfg(unix)]
    #[tokio::test]
    async fn dropping_the_streaming_call_kills_the_process_group() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("marker");
        let tool = StreamingBashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let command = marker_command(&marker);
        let call = tool.execute_streaming(&command, None, ignore_output);
        let outer = tokio::time::timeout(Duration::from_millis(300), call).await;
        assert!(outer.is_err(), "the call must still run at the outer limit");
        tokio::time::sleep(Duration::from_millis(1800)).await;
        assert!(!marker.exists(), "a child of the dropped call kept running");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_timeout_kills_the_child() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let bg_file = dir.path().join("bg");
        let command = format!(
            "sleep 30 & echo $! > {}; echo $$ > {}; wait",
            bg_file.display(),
            pid_file.display()
        );

        let started = std::time::Instant::now();
        let err = StreamingBashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute_streaming(&command, Some(500), ignore_output)
            .await
            .unwrap_err();

        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(5), "timeout took {elapsed:?}");
        // The 500 ms limit is rounded up to 1 s, not shown as 0 (#1072).
        assert!(
            matches!(err, AgentError::CommandTimeout(1)),
            "expected CommandTimeout(1), got {err:?}"
        );
        let pid = std::fs::read_to_string(&pid_file).unwrap();
        let pid = pid.trim();
        assert!(
            pid_gone_within_2s(pid).await,
            "child {pid} is still running after the timeout"
        );
        // The time limit ends the whole process group (#635).
        let bg = std::fs::read_to_string(&bg_file).unwrap();
        let bg = bg.trim();
        assert!(
            pid_gone_within_2s(bg).await,
            "background child {bg} is still running"
        );
    }

    /// The stderr end of the read loop must be read while stdout is still
    /// open. The child closes stderr at once, prints one line to stdout and
    /// keeps stdout open for 0.3 s. Without this test, the stderr arm and its
    /// end-of-stream arm (lines 247 to 249) were hit only by chance: `select!`
    /// picks at random between two ready branches, and no other test writes to
    /// stderr. The coverage of those lines then changed between runs.
    #[cfg(unix)]
    #[tokio::test]
    async fn stderr_end_is_read_while_stdout_is_open() {
        let mut lines = Vec::new();
        let exit_code = StreamingBashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute_streaming("exec 2>&-; echo out; sleep 0.3", Some(5000), |output| {
                lines.push(output);
            })
            .await
            .unwrap();

        assert_eq!(exit_code, 0);
        assert_eq!(lines.len(), 1, "got {lines:?}");
        assert!(
            matches!(&lines[0], StreamOutput::Stdout(line) if line == "out"),
            "got {lines:?}"
        );
    }

    /// A background process of the command keeps the write ends of both
    /// pipes open after the shell exits, so EOF does not come (#623). The call
    /// must return soon after the shell exits, with the output it wrote.
    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_returns_when_the_shell_exits_and_a_background_process_holds_the_pipes() {
        let started = std::time::Instant::now();
        let mut lines = Vec::new();
        let exit_code = StreamingBashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute_streaming("echo out; echo err >&2; sleep 3 &", Some(2000), |output| {
                lines.push(output)
            })
            .await
            .unwrap();

        assert_eq!(exit_code, 0);
        assert_eq!(lines.len(), 2, "got {lines:?}");
        assert!(lines
            .iter()
            .any(|o| matches!(o, StreamOutput::Stdout(s) if s == "out")));
        assert!(lines
            .iter()
            .any(|o| matches!(o, StreamOutput::Stderr(s) if s == "err")));
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "took {elapsed:?}"
        );
    }

    /// The child ends at once and writes one line to each stream. `select!`
    /// picks a ready branch at random, so the stdout end-of-stream arm can run
    /// first and break the loop while the stderr line is still unread. The
    /// line must reach the callback in every run, so 300 runs are repeated
    /// with no sleep and no retry.
    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_stderr_is_not_lost_when_the_child_ends_fast() {
        for _ in 0..300 {
            let mut lines = Vec::new();
            let exit_code = StreamingBashTool::new()
                .with_policy(Arc::new(SecurityPolicy::permissive()))
                .execute_streaming("echo out; echo err >&2", Some(5000), |output| {
                    lines.push(output);
                })
                .await
                .unwrap();

            assert_eq!(exit_code, 0);
            assert_eq!(lines.len(), 2, "got {lines:?}");
            assert!(
                lines
                    .iter()
                    .any(|o| matches!(o, StreamOutput::Stdout(s) if s == "out")),
                "got {lines:?}"
            );
            assert!(
                lines
                    .iter()
                    .any(|o| matches!(o, StreamOutput::Stderr(s) if s == "err")),
                "got {lines:?}"
            );
        }
    }

    /// The child closes its stdout before it writes to stderr, so the stdout
    /// end-of-stream is ready first. An old loop that stopped at that point
    /// lost the stderr line; it must reach the callback in every run. No sleep
    /// and no retry: 300 runs.
    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_stderr_is_not_lost_when_stdout_ends_first() {
        for _ in 0..300 {
            let mut lines = Vec::new();
            let exit_code = StreamingBashTool::new()
                .with_policy(Arc::new(SecurityPolicy::permissive()))
                .execute_streaming("exec 1>&-; echo err >&2", Some(5000), |output| {
                    lines.push(output);
                })
                .await
                .unwrap();

            assert_eq!(exit_code, 0);
            assert_eq!(lines.len(), 1, "got {lines:?}");
            assert!(
                matches!(&lines[0], StreamOutput::Stderr(s) if s == "err"),
                "got {lines:?}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn output_cut_inside_a_multibyte_char_does_not_panic() {
        // 10 000 two-byte characters = 20 000 bytes, cut at 101 bytes, which
        // falls inside a character. `check_command` refuses non-ASCII text
        // (#587) and a backslash escape (#1557), so the characters come from
        // a file that the test writes.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("wide.txt"), "é".repeat(10_000)).unwrap();
        let tool = BashTool::new()
            .with_policy(allow_commands(&["cat"]))
            .with_working_dir(dir.path().to_string_lossy().into_owned())
            .with_max_output_size(101);
        let result = tool
            .execute(serde_json::json!({ "command": "cat wide.txt" }))
            .await
            .unwrap();

        assert_eq!(result["stdout_truncated"], true);
        assert!(result["stdout"]
            .as_str()
            .unwrap()
            .starts_with(&"é".repeat(50)));
    }

    #[tokio::test]
    async fn bash_default_policy_refuses() {
        let result = BashTool::new()
            .execute(serde_json::json!({ "command": "echo hi" }))
            .await;

        assert!(matches!(result, Err(AgentError::CommandNotAllowed(_))));
    }

    #[tokio::test]
    async fn bash_blocked_pattern_refused_even_when_listed() {
        let result = BashTool::new()
            .with_policy(allow_commands(&["rm"]))
            .execute(serde_json::json!({ "command": "rm -rf /" }))
            .await;

        assert!(matches!(result, Err(AgentError::CommandNotAllowed(_))));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_working_dir_is_used() {
        let dir = tempfile::tempdir().unwrap();
        let tool = StreamingBashTool {
            inner: BashTool::new()
                .with_working_dir(dir.path().to_string_lossy().into_owned())
                .with_policy(Arc::new(SecurityPolicy::permissive())),
        };
        let mut lines = Vec::new();

        let exit_code = tool
            .execute_streaming("pwd", Some(5000), |output| lines.push(output))
            .await
            .unwrap();

        assert_eq!(exit_code, 0);
        assert_eq!(lines.len(), 1, "got {lines:?}");
        let real_dir = std::fs::canonicalize(dir.path()).unwrap();
        let line = &lines[0];
        assert!(
            matches!(line, StreamOutput::Stdout(printed)
                if std::fs::canonicalize(printed).unwrap() == real_dir),
            "expected Stdout with {real_dir:?}, got {line:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_spawn_failure_with_missing_working_dir() {
        let tool = StreamingBashTool {
            inner: BashTool::new()
                .with_working_dir("/nonexistent-aw-test-dir")
                .with_policy(Arc::new(SecurityPolicy::permissive())),
        };

        let result = tool
            .execute_streaming("echo hi", Some(5000), ignore_output)
            .await;

        assert!(
            matches!(&result, Err(AgentError::CommandFailed(m))
                if m.starts_with("Failed to spawn command:")),
            "expected CommandFailed, got {result:?}"
        );
    }

    /// The limit can end after the shell exited, while `on_output` holds the
    /// loop. Only an exit status is then no timeout.
    #[cfg(unix)]
    #[test]
    fn only_an_exit_status_at_the_limit_is_in_time() {
        use std::os::unix::process::ExitStatusExt;
        let done = std::process::ExitStatus::from_raw(3 << 8);
        let in_time = super::exited_in_time(Ok(Some(done))).unwrap();
        assert_eq!(in_time.unwrap().code(), Some(3));
        assert!(super::exited_in_time(Ok(None)).is_none());
        assert!(super::exited_in_time(Err(std::io::Error::other("boom"))).is_none());
    }

    /// Each path of the streaming loop, in one instance of `execute_streaming`
    /// and in an order that does not depend on the speed of the machine.
    #[cfg(unix)]
    #[tokio::test]
    async fn each_path_of_the_streaming_loop_ends_as_it_must() {
        let tool = StreamingBashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let run = |command, limit_ms| tool.execute_streaming(command, limit_ms, ignore_output);

        // Both streams end with the shell.
        assert_eq!(run("echo out; echo err >&2", None).await.unwrap(), 0);
        // Only the drain time ends the call: a process holds the pipes.
        let held = "echo out; echo err >&2; sleep 30 &";
        assert_eq!(run(held, None).await.unwrap(), 0);
        // Only the limit ends the call: the streams end and the shell runs on.
        let closed = run("exec >&- 2>&-; sleep 30", Some(5000)).await;
        assert!(
            matches!(closed, Err(AgentError::CommandTimeout(5))),
            "{closed:?}"
        );
        // The shell does not start.
        let tool = StreamingBashTool {
            inner: BashTool::new()
                .with_working_dir("/nonexistent-aw-test-dir")
                .with_policy(Arc::new(SecurityPolicy::permissive())),
        };
        let failed = tool.execute_streaming("true", None, ignore_output).await;
        assert!(
            matches!(failed, Err(AgentError::CommandFailed(_))),
            "{failed:?}"
        );
    }

    /// A read error (a line that is not UTF-8) ends that stream. The command
    /// still runs to its end.
    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_read_error_ends_the_stream_and_the_command_finishes() {
        let tool = StreamingBashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));

        let exit_code = tool
            .execute_streaming("echo out; echo err >&2", Some(5000), ignore_output)
            .await
            .unwrap();
        assert_eq!(exit_code, 0);

        let exit_code = tool
            .execute_streaming(
                "printf '\\377\\n'; printf '\\377\\n' >&2; exit 3",
                Some(5000),
                ignore_output,
            )
            .await
            .unwrap();
        assert_eq!(exit_code, 3);
    }

    /// #588: a command that writes much more than the limit. The tool keeps
    /// only the limit and marks the output as cut. The output (5 MB) is much
    /// larger than a pipe buffer, so the command ends only when the reader
    /// drains the rest of the stream.
    #[cfg(unix)]
    #[tokio::test]
    async fn large_output_is_bounded_and_drained() {
        let tool = BashTool::new()
            .with_policy(allow_commands(&["yes", "head"]))
            .with_max_output_size(100);
        let result = tool
            .execute(serde_json::json!({
                "command": "yes | head -c 5000000",
                "timeout": 30000
            }))
            .await
            .unwrap();

        let marker = "\n... [output truncated]";
        assert_eq!(result["exit_code"], 0);
        assert_eq!(result["stdout_truncated"], true);
        let stdout = result["stdout"].as_str().unwrap();
        assert!(stdout.len() <= 100 + marker.len(), "len {}", stdout.len());
        assert!(stdout.ends_with(marker));
        assert_eq!(stdout, format!("{}{marker}", "y\n".repeat(50)));
        assert_eq!(result["stderr_truncated"], false);
    }

    /// The same bound holds for stderr.
    #[cfg(unix)]
    #[tokio::test]
    async fn large_stderr_is_bounded_and_drained() {
        // The command needs redirection, so the test uses the permissive policy.
        let tool = BashTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .with_max_output_size(10);
        let result = tool
            .execute(serde_json::json!({
                "command": "head -c 5000000 /dev/zero >&2",
                "timeout": 30000
            }))
            .await
            .unwrap();

        assert_eq!(result["exit_code"], 0);
        assert_eq!(result["stderr_truncated"], true);
        assert_eq!(
            result["stderr"].as_str().unwrap(),
            format!("{}\n... [output truncated]", "\0".repeat(10))
        );
    }

    /// `keep_bounded` keeps the limit over many chunks and drops the rest.
    #[test]
    fn keep_bounded_keeps_the_limit_over_many_chunks() {
        let chunk = vec![7u8; DRAIN_CHUNK];
        let mut kept = Vec::new();
        for _ in 0..3 {
            keep_bounded(&mut kept, &chunk, 11);
        }
        keep_bounded(&mut kept, &[7u8; 5], 11);
        assert_eq!(kept, vec![7u8; 11]);

        let mut short = Vec::new();
        keep_bounded(&mut short, b"abc", 11);
        assert_eq!(short, b"abc");
    }

    /// Run a command that writes the lines 1 to 3000, with an `on_output` that needs more time
    /// than `EXIT_DRAIN` for all of them. Each line must arrive.
    #[cfg(unix)]
    async fn slow_reader_gets_3000_lines(command: &str) {
        let tool = StreamingBashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let mut lines = Vec::new();
        let on_output = |output| {
            let (StreamOutput::Stdout(line) | StreamOutput::Stderr(line)) = output;
            lines.push(line);
            std::thread::sleep(Duration::from_micros(100));
        };
        let code = tool.execute_streaming(command, None, on_output).await;
        assert_eq!(code.unwrap(), 0, "{command}");
        assert_eq!(lines.len(), 3000, "{command}");
        assert_eq!(lines[2999], "3000", "{command}");
    }

    /// The lines that waited in the pipe were lost when `on_output` needed more time than
    /// `EXIT_DRAIN`, with exit code 0.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_slow_reader_gets_each_line_of_a_shell_that_ended() {
        for (command, background) in [("", ""), (" >&2", ""), ("", "; sleep 30 &")] {
            slow_reader_gets_3000_lines(&format!("seq 1 3000{command}{background}")).await;
        }
    }

    /// The drain time can end while a slow `on_output` still has lines to read. Then the time
    /// starts again. A single thread does not turn the timer between two buffered lines, so only
    /// a runtime with more threads takes this path.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_slow_reader_gets_each_line_when_the_drain_time_ends_early() {
        slow_reader_gets_3000_lines("seq 1 3000; sleep 30 &").await;
    }

    /// The text after the last newline was lost when a background process held the pipes.
    #[cfg(unix)]
    #[tokio::test]
    async fn the_last_text_without_a_newline_is_not_lost() {
        let command = "printf 'a\\nb'; printf c >&2; sleep 30 &";
        let (code, output) = stream_with_max(command, 100).await;
        let mut shown: Vec<String> = output.iter().map(|o| format!("{o:?}")).collect();
        shown.sort();
        assert_eq!(code, 0);
        assert_eq!(
            shown,
            [r#"Stderr("c")"#, r#"Stdout("a")"#, r#"Stdout("b")"#]
        );
    }

    /// The call waited for its time limit when the reader took the last text after the shell
    /// exited. The order is random, so the test makes many calls.
    #[cfg(unix)]
    #[tokio::test]
    async fn text_without_a_newline_does_not_hold_the_call_open() {
        for _ in 0..20 {
            let tool = StreamingBashTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
            // The shell exits while the caller handles the first line.
            let on_output = |_| std::thread::sleep(Duration::from_millis(50));
            let command = "printf 'a\\nb'; sleep 60 &";
            let code = tool.execute_streaming(command, Some(20_000), on_output);
            assert_eq!(code.await.unwrap(), 0);
        }
    }

    /// Run `command` with a streaming tool that keeps `max` bytes of a line.
    #[cfg(unix)]
    async fn stream_with_max(command: &str, max: usize) -> (i32, Vec<StreamOutput>) {
        let tool = StreamingBashTool {
            inner: BashTool::new()
                .with_max_output_size(max)
                .with_policy(Arc::new(SecurityPolicy::permissive())),
        };
        let mut lines = Vec::new();
        let exit_code = tool
            .execute_streaming(command, Some(30000), |output| lines.push(output))
            .await
            .unwrap();
        (exit_code, lines)
    }

    /// #588: a streamed line longer than the limit is cut, and the rest of the
    /// line is drained. The next line is read in full.
    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_long_line_is_cut() {
        let (exit_code, lines) = stream_with_max(
            "head -c 5000000 /dev/zero | tr '\\0' a; echo; echo next",
            100,
        )
        .await;

        assert_eq!(exit_code, 0);
        assert_eq!(lines.len(), 2, "got {} lines", lines.len());
        assert!(
            matches!(&lines[0], StreamOutput::Stdout(s) if *s == "a".repeat(100)),
            "first line not cut to 100 bytes"
        );
        let second = &lines[1];
        assert!(
            matches!(second, StreamOutput::Stdout(s) if s == "next"),
            "got {second:?}"
        );
    }

    /// A streamed line cut inside a character ends on a character boundary.
    /// A last line with no newline is kept.
    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_cut_ends_on_a_char_boundary() {
        let (exit_code, lines) = stream_with_max("printf 'ééé\\nab'", 3).await;

        assert_eq!(exit_code, 0);
        assert_eq!(lines.len(), 2, "got {lines:?}");
        assert!(
            matches!(&lines[0], StreamOutput::Stdout(s) if s == "é"),
            "got {lines:?}"
        );
        assert!(
            matches!(&lines[1], StreamOutput::Stdout(s) if s == "ab"),
            "got {lines:?}"
        );
    }

    /// A cut line that is not UTF-8 is decoded lossily and the stream goes on.
    /// A last line with no newline that is cut to nothing is still a line.
    #[cfg(unix)]
    #[tokio::test]
    async fn streaming_cut_line_that_is_not_utf8_is_decoded_lossily() {
        let (exit_code, lines) = stream_with_max("printf '\\377abc\\nnext\\n'", 2).await;
        assert_eq!(exit_code, 0);
        assert_eq!(lines.len(), 2, "got {lines:?}");
        assert!(
            matches!(&lines[0], StreamOutput::Stdout(s) if s == "\u{FFFD}a"),
            "got {lines:?}"
        );
        assert!(
            matches!(&lines[1], StreamOutput::Stdout(s) if s == "ne"),
            "got {lines:?}"
        );

        let (exit_code, lines) = stream_with_max("printf abc", 0).await;
        assert_eq!(exit_code, 0);
        assert_eq!(lines.len(), 1, "got {lines:?}");
        assert!(
            matches!(&lines[0], StreamOutput::Stdout(s) if s.is_empty()),
            "got {lines:?}"
        );
    }

    /// A reader that fails on each read.
    struct FailingReader;

    impl tokio::io::AsyncRead for FailingReader {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Err(std::io::Error::other("read failed")))
        }
    }

    #[tokio::test]
    async fn bounded_lines_returns_the_error_of_a_pipe_that_fails() {
        let mut lines = BoundedLines::new(BufReader::new(FailingReader), 100);
        let err = lines.next_line().await.unwrap_err();
        assert_eq!(err.to_string(), "read failed");
    }
}
