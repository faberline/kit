use crate::error::{AgentError, AgentResult};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Security policy for the coding agent
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SecurityPolicy {
    /// Directories that file tools can reach. A path is allowed only under one of them, unless `allow_all_paths` is set. A relative entry is joined to `working_directory`.
    pub allowed_paths: Vec<PathBuf>,
    /// Directories that file tools can never reach. This list wins over the allowed paths. A relative entry is joined to `working_directory`, also when it does not exist yet.
    pub blocked_paths: Vec<PathBuf>,
    /// Names of the tools that need user approval before they run.
    pub approval_required: HashSet<String>,
    /// Command patterns that are always refused. The match ignores case and the run length of whitespace.
    pub blocked_commands: Vec<String>,
    /// Largest time limit of a shell command. The bash tools cap their default
    /// and the `timeout` argument of each call to this value.
    pub shell_timeout: Duration,
    /// Time limit for a file operation.
    pub file_timeout: Duration,
    /// When true, an absolute path outside the working directory is not refused for being absolute.
    pub allow_absolute_paths: bool,
    /// Directory against which relative paths are resolved.
    pub working_directory: PathBuf,
    /// When true, `check_path` allows every path that is not blocked.
    pub allow_all_paths: bool,
    /// A command is allowed only when its first word is in this list.
    pub allowed_commands: Vec<String>,
    /// When true, `check_command` allows every command that is not blocked.
    pub allow_all_commands: bool,
    /// Largest file that a file tool reads or writes, in bytes.
    pub max_file_bytes: usize,
    /// Largest body that the web fetch child reads, in bytes.
    pub max_fetch_bytes: usize,
    /// Hosts that a web fetch may reach. Compared without case; no wildcard.
    pub allowed_hosts: Vec<String>,
    /// When true, `check_url` allows every host.
    pub allow_all_hosts: bool,
    /// When true, a web fetch may reach a loopback, private, link-local or
    /// other non-public address (see `kit_http::client::is_blocked_address`).
    /// When false, `check_url` refuses such an IP literal, and `WebFetchTool`
    /// refuses a host name that resolves only to such addresses (#607).
    pub allow_private_addresses: bool,
}

impl Default for SecurityPolicy {
    fn default() -> Self {
        Self {
            allowed_paths: vec![],
            allow_all_paths: false,
            allowed_commands: vec![],
            allow_all_commands: false,
            max_file_bytes: 1_048_576,
            max_fetch_bytes: 1_048_576,
            allowed_hosts: vec![],
            allow_all_hosts: false,
            allow_private_addresses: false,
            blocked_paths: vec![
                PathBuf::from("/etc"),
                PathBuf::from("/var"),
                PathBuf::from("/usr"),
                PathBuf::from("/bin"),
                PathBuf::from("/sbin"),
                PathBuf::from("/root"),
                PathBuf::from("/System"),
            ],
            approval_required: HashSet::from_iter([
                "write_file".to_string(),
                "edit_file".to_string(),
                "bash".to_string(),
                "git_commit".to_string(),
            ]),
            blocked_commands: vec![
                "rm -rf /".to_string(),
                "rm -rf /*".to_string(),
                ":(){ :|:& };:".to_string(),
                "dd if=/dev/zero".to_string(),
                "mkfs".to_string(),
                "chmod 777 /".to_string(),
            ],
            shell_timeout: Duration::from_secs(120),
            file_timeout: Duration::from_secs(30),
            allow_absolute_paths: false,
            working_directory: std::env::current_dir().unwrap_or(PathBuf::from(".")),
        }
    }
}

impl SecurityPolicy {
    /// Return the default policy. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new security policy builder
    pub fn builder() -> SecurityPolicyBuilder {
        SecurityPolicyBuilder::default()
    }

    /// Create a permissive policy (for development/testing)
    pub fn permissive() -> Self {
        Self {
            allowed_paths: vec![],
            blocked_paths: vec![],
            approval_required: HashSet::new(),
            blocked_commands: vec![],
            shell_timeout: Duration::from_secs(600),
            file_timeout: Duration::from_secs(60),
            allow_absolute_paths: true,
            working_directory: std::env::current_dir().unwrap_or(PathBuf::from(".")),
            allow_all_paths: true,
            allowed_commands: vec![],
            allow_all_commands: true,
            max_file_bytes: 1_048_576,
            max_fetch_bytes: 1_048_576,
            allowed_hosts: vec![],
            allow_all_hosts: true,
            allow_private_addresses: true,
        }
    }

    /// Check if a URL is allowed for a web fetch.
    ///
    /// Deny by default: the scheme must be `http` or `https`, and the host
    /// must equal one of `allowed_hosts` (compared without case), or
    /// `allow_all_hosts` must be set. The port is not checked.
    ///
    /// Unless `allow_private_addresses` is set, an IP-literal host that is not
    /// public is refused, also with `allow_all_hosts`. A host name is not
    /// resolved here: `WebFetchTool` checks the resolved address when it
    /// connects (#607).
    pub fn check_url(&self, url: &str) -> AgentResult<url::Url> {
        let parsed = url::Url::parse(url)
            .map_err(|e| AgentError::SecurityViolation(format!("invalid URL: {e}")))?;

        if parsed.scheme() != "http" && parsed.scheme() != "https" {
            return Err(AgentError::SecurityViolation(format!(
                "scheme not allowed: {}",
                parsed.scheme()
            )));
        }

        if !self.allow_private_addresses {
            let literal = match parsed.host() {
                Some(url::Host::Ipv4(ip)) => Some(std::net::IpAddr::V4(ip)),
                Some(url::Host::Ipv6(ip)) => Some(std::net::IpAddr::V6(ip)),
                _ => None,
            };
            if let Some(ip) = literal.filter(|ip| kit_http::client::is_blocked_address(*ip)) {
                return Err(AgentError::SecurityViolation(format!(
                    "address not allowed: {ip}"
                )));
            }
        }

        if self.allow_all_hosts {
            return Ok(parsed);
        }

        let host = parsed.host_str().unwrap_or_default().to_ascii_lowercase();
        if self
            .allowed_hosts
            .iter()
            .any(|allowed| allowed.to_ascii_lowercase() == host)
        {
            return Ok(parsed);
        }

        Err(AgentError::SecurityViolation(format!(
            "host not allowed: {host}"
        )))
    }

    /// Check `path` as [`check_path`](Self::check_path) does, and return the
    /// path to open.
    ///
    /// A relative path is joined to `working_directory`, because `check_path`
    /// checks it there. Open the returned path, not the given one: the process
    /// current directory can be another directory (issue #528). An absolute
    /// path is returned as given. `.` components are removed.
    pub fn checked_path(&self, path: &Path) -> AgentResult<PathBuf> {
        self.check_path(path)?;
        let full = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.working_directory.join(path)
        };
        Ok(full.components().collect())
    }

    /// Check if a path is allowed for file operations.
    ///
    /// Deny by default: a path is allowed only when it is under one of
    /// `allowed_paths`, or when `allow_all_paths` is set.
    pub fn check_path(&self, path: &Path) -> AgentResult<()> {
        if path
            .components()
            .any(|c| c == std::path::Component::ParentDir)
        {
            return Err(AgentError::PathNotAllowed(format!(
                "Path '{}' contains '..'",
                path.display()
            )));
        }

        let normalized = self.normalize_path(path)?;

        for blocked in &self.blocked_paths {
            let blocked = self.root(blocked);
            if normalized.starts_with(&blocked) || normalized.starts_with(resolve(&blocked)) {
                return Err(AgentError::PathNotAllowed(format!(
                    "Path '{}' is in blocked directory '{}'",
                    normalized.display(),
                    blocked.display()
                )));
            }
        }

        if self.allow_all_paths {
            return Ok(());
        }

        for allowed in &self.allowed_paths {
            if normalized.starts_with(resolve(&self.root(allowed))) {
                return Ok(());
            }
        }

        Err(AgentError::PathNotAllowed(format!(
            "Path '{}' is not in any allowed directory",
            normalized.display()
        )))
    }

    /// Check if a shell command is allowed.
    ///
    /// A blocked pattern refuses the command in every case. The match ignores
    /// case, and each run of whitespace counts as one space.
    ///
    /// When `allow_all_commands` is set, every other command is allowed.
    /// Otherwise (deny by default):
    ///
    /// - A command that has a character that is not printable ASCII is
    ///   refused. Only space, tab and newline are allowed as other
    ///   characters. This refuses Unicode whitespace (for example U+00A0),
    ///   `\r`, `\x0b` and `\x0c`, which the shell does not split on (#587).
    /// - The command is split on the shell control operators `;`, `&`, `|`
    ///   and newline (this covers `&&`, `||` and `|&`). Each part is split
    ///   into words on space and tab only, as the shell does. The first word
    ///   of each part must be a plain command name (only `A-Z`, `a-z`, `0-9`,
    ///   `.`, `_`, `+` and `-`, so no `/`), and it must be in
    ///   `allowed_commands`.
    /// - Command substitution (`$(` and a backtick) and redirection (`<`, `>`,
    ///   also process substitution) are refused.
    /// - Parentheses (`(` and `)`) are refused. They can define a shell
    ///   function with the name of an allowed command (`ls () ( cat x ); ls`)
    ///   or start a subshell. A brace group is refused too, because its
    ///   inner command is not an allowed command or its `}` is not a plain
    ///   command name.
    ///
    /// The check does not parse quotes. A control character inside quotes
    /// also splits the command, so such a command can be refused although
    /// the shell would run only allowed commands. It is never allowed by
    /// mistake for that reason.
    pub fn check_command(&self, command: &str) -> AgentResult<()> {
        let normalized = collapse_whitespace(&command.to_lowercase());

        for blocked in &self.blocked_commands {
            if normalized.contains(&collapse_whitespace(&blocked.to_lowercase())) {
                return Err(AgentError::CommandNotAllowed(format!(
                    "Command contains blocked pattern: {}",
                    blocked
                )));
            }
        }

        if self.allow_all_commands {
            return Ok(());
        }

        if command.contains("$(") || command.contains(['`', '<', '>']) {
            return Err(AgentError::CommandNotAllowed(format!(
                "Command substitution and redirection are not allowed: '{}'",
                command
            )));
        }

        if let Some(bad) = unsafe_expansion(command) {
            return Err(AgentError::CommandNotAllowed(format!(
                "Shell expansion in '{}' is not allowed: only a plain $NAME or ${{NAME}} is allowed",
                bad
            )));
        }

        if command.contains(['(', ')']) {
            return Err(AgentError::CommandNotAllowed(format!(
                "Parentheses are not allowed, because they can define a shell function or start a subshell: '{}'",
                command
            )));
        }

        if let Some(bad) = command
            .chars()
            .find(|&c| !matches!(c, ' '..='~' | '\t' | '\n'))
        {
            return Err(AgentError::CommandNotAllowed(format!(
                "Command contains character {:?}, which is not printable ASCII: {:?}",
                bad, command
            )));
        }

        if command
            .as_bytes()
            .windows(2)
            .any(|w| w[0] == b'\\' && matches!(w[1], b'x' | b'u' | b'U' | b'0'..=b'9'))
        {
            return Err(AgentError::CommandNotAllowed(format!(
                "A backslash escape that can build a shell metacharacter at run time is not allowed: '{}'",
                command
            )));
        }

        for part in command.split([';', '&', '|', '\n']) {
            if let Some(reason) = evaluates_variable(part) {
                return Err(AgentError::CommandNotAllowed(format!(
                    "{} evaluates the value of a variable as arithmetic and can run a command: '{}'",
                    reason, command
                )));
            }
        }

        let mut words = command
            .split([';', '&', '|', '\n'])
            .filter_map(|part| part.split([' ', '\t']).find(|word| !word.is_empty()))
            .peekable();
        if words.peek().is_none() {
            return Err(AgentError::CommandNotAllowed(
                "Command '' is not in the allowed list".to_string(),
            ));
        }
        for word in words {
            if !is_plain_command_name(word) {
                return Err(AgentError::CommandNotAllowed(format!(
                    "Command '{}' is not a plain command name",
                    word
                )));
            }
            if !self.allowed_commands.iter().any(|c| c == word) {
                return Err(AgentError::CommandNotAllowed(format!(
                    "Command '{}' is not in the allowed list",
                    word
                )));
            }
        }
        Ok(())
    }

    /// Check if a tool requires approval
    pub fn requires_approval(&self, tool_name: &str) -> bool {
        self.approval_required.contains(tool_name)
    }

    /// A relative `allowed_paths` or `blocked_paths` entry is joined to
    /// `working_directory`, as a relative tool path is. The process current
    /// directory does not change what an entry means.
    fn root(&self, entry: &Path) -> PathBuf {
        if entry.is_absolute() {
            entry.to_path_buf()
        } else {
            self.working_directory.join(entry)
        }
    }

    fn normalize_path(&self, path: &Path) -> AgentResult<PathBuf> {
        let normalized = if path.is_absolute() {
            let resolved = resolve(path);
            let under = |root: &Path| path.starts_with(root) || resolved.starts_with(resolve(root));
            let under_allowed_root = self.allowed_paths.iter().any(|a| under(&self.root(a)));
            if !self.allow_absolute_paths && !under(&self.working_directory) && !under_allowed_root
            {
                return Err(AgentError::PathNotAllowed(format!(
                    "Absolute path '{}' outside working directory not allowed",
                    path.display()
                )));
            }
            path.to_path_buf()
        } else {
            self.working_directory.join(path)
        };

        Ok(resolve(&normalized))
    }
}

/// True when `word` has only `A-Z`, `a-z`, `0-9`, `.`, `_`, `+` and `-` (#587).
/// Find a word with a shell expansion that can run code: a `$` that is not a
/// plain `$NAME` or `${NAME}`, or a `[` in a word that also has a `$`
/// (an arithmetic subscript evaluates the value of a variable).
fn unsafe_expansion(command: &str) -> Option<&str> {
    let is_name = |s: &str| {
        s.chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    command
        .split([' ', '\t', '\n'])
        .filter(|word| word.contains('$'))
        .find(|word| {
            if word.contains('[') {
                return true;
            }
            word.split('$').skip(1).any(|part| {
                let name = match part.strip_prefix('{') {
                    Some(braced) => braced.split('}').next().filter(|_| braced.contains('}')),
                    None => Some(
                        part.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .next()
                            .unwrap_or(""),
                    ),
                };
                !name.is_some_and(is_name)
            })
        })
}

/// Words that start a wrapper around another command. `evaluates_variable`
/// looks past them.
const WRAPPERS: [&str; 10] = [
    "builtin", "command", "exec", "env", "time", "nohup", "nice", "sudo", "xargs", "timeout",
];

/// Builtins that take a variable name or value and evaluate it as arithmetic
/// when a flag asks for it (a subscript such as `a[$(cmd)]` runs `cmd`).
const DECLARE_LIKE: [&str; 5] = ["declare", "typeset", "local", "export", "readonly"];

/// Find a builtin that evaluates the value of a variable as arithmetic in one
/// command part. A `$(` built at run time (see the escape check in
/// `check_command`) would run there (#1557). Quotes and backslashes do not
/// hide the word, because the shell removes them.
fn evaluates_variable(part: &str) -> Option<&'static str> {
    let words: Vec<String> = part
        .split([' ', '\t'])
        .filter(|w| !w.is_empty())
        .map(|w| w.replace(['\'', '"', '\\'], ""))
        .collect();
    let mut at = 0;
    while words
        .get(at)
        .is_some_and(|w| WRAPPERS.contains(&w.as_str()))
    {
        at += 1;
        while words
            .get(at)
            .is_some_and(|w| w.starts_with('-') || w.contains('='))
        {
            at += 1;
        }
    }
    let name = words.get(at)?.as_str();
    let args = &words[at + 1..];
    // The options of a builtin end at `--` or at the first other word.
    let options = || {
        args.iter()
            .take_while(|a| a.as_str() != "--")
            .take_while(|a| a.starts_with(['-', '+', '$']))
    };
    match name {
        "let" => Some("let"),
        "read" | "mapfile" | "readarray" | "unset" => {
            Some("A builtin that sets a variable by name")
        }
        n if DECLARE_LIKE.contains(&n) => options()
            .any(|a| a.starts_with('$') || a.contains(['i', 'a', 'A', 'n']))
            .then_some("declare with -i, -a, -A or -n"),
        "printf" => {
            let first_is_variable = args.first().is_some_and(|a| a.starts_with('$'));
            (first_is_variable || options().any(|a| a.contains('v'))).then_some("printf -v")
        }
        "test" => {
            let operator = |a: &String| {
                matches!(
                    a.as_str(),
                    "-v" | "-R" | "-eq" | "-ne" | "-lt" | "-le" | "-gt" | "-ge" | "-a" | "-o"
                )
            };
            let variable_operator = (args.len() >= 2 && args[0].starts_with('$'))
                || (args.len() >= 3 && args[1].starts_with('$'));
            (args.iter().any(operator) || variable_operator).then_some("test -v or a numeric test")
        }
        _ => None,
    }
}

fn is_plain_command_name(word: &str) -> bool {
    word.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-'))
}

/// Replace each run of whitespace with one space (issue #517).
fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The most dangling links that `resolve` follows before it gives up.
const MAX_LINK_DEPTH: usize = 40;

/// Resolve symlinks in `path`, also for a path that does not exist yet.
///
/// The nearest ancestor that exists is canonicalized, and the components
/// below it are appended as written. `check_path` refuses `..` before this
/// runs, so the appended components cannot leave the resolved ancestor.
/// A dangling symlink is not an existing ancestor, but a write through it
/// creates its target. So `resolve` reads such a link and resolves the
/// target instead (#991).
fn resolve(path: &Path) -> PathBuf {
    resolve_at(path, 0)
}

fn resolve_at(path: &Path, depth: usize) -> PathBuf {
    let mut existing = path;
    let mut rest = Vec::new();
    loop {
        if let Ok(real) = existing.canonicalize() {
            return rest.iter().rev().fold(real, |acc, c| acc.join(c));
        }
        if depth < MAX_LINK_DEPTH {
            if let (Ok(link), Some(parent)) = (std::fs::read_link(existing), existing.parent()) {
                let real = resolve_at(&parent.join(link), depth + 1);
                return rest.iter().rev().fold(real, |acc, c| acc.join(c));
            }
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                existing = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

/// Builder for SecurityPolicy
#[derive(Default)]
pub struct SecurityPolicyBuilder {
    policy: SecurityPolicy,
}

impl SecurityPolicyBuilder {
    /// Set the directories that file tools can reach.
    pub fn with_allowed_paths(mut self, paths: Vec<PathBuf>) -> Self {
        self.policy.allowed_paths = paths;
        self
    }

    /// Set the commands that the agent can run. A command is allowed by its first word.
    pub fn with_allowed_commands(mut self, commands: Vec<String>) -> Self {
        self.policy.allowed_commands = commands;
        self
    }

    /// Set the largest file that a file tool reads or writes, in bytes.
    pub fn with_max_file_bytes(mut self, bytes: usize) -> Self {
        self.policy.max_file_bytes = bytes;
        self
    }

    /// Set the largest body that a web fetch reads, in bytes.
    pub fn with_max_fetch_bytes(mut self, bytes: usize) -> Self {
        self.policy.max_fetch_bytes = bytes;
        self
    }

    /// Set the hosts that a web fetch can reach.
    pub fn with_allowed_hosts(mut self, hosts: Vec<String>) -> Self {
        self.policy.allowed_hosts = hosts;
        self
    }

    /// Set whether a web fetch may reach a non-public address. See
    /// [`SecurityPolicy::allow_private_addresses`].
    pub fn allow_private_addresses(mut self, allow: bool) -> Self {
        self.policy.allow_private_addresses = allow;
        self
    }

    /// Set the directories that file tools can never reach.
    pub fn with_blocked_paths(mut self, paths: Vec<PathBuf>) -> Self {
        self.policy.blocked_paths = paths;
        self
    }

    /// Set the names of the tools that need user approval.
    pub fn with_approval_required(mut self, tools: HashSet<String>) -> Self {
        self.policy.approval_required = tools;
        self
    }

    /// Set the command patterns that are always refused.
    pub fn with_blocked_commands(mut self, commands: Vec<String>) -> Self {
        self.policy.blocked_commands = commands;
        self
    }

    /// Set the time limit for a shell command.
    pub fn with_shell_timeout(mut self, timeout: Duration) -> Self {
        self.policy.shell_timeout = timeout;
        self
    }

    /// Set the time limit for a file operation.
    pub fn with_file_timeout(mut self, timeout: Duration) -> Self {
        self.policy.file_timeout = timeout;
        self
    }

    /// Set whether `check_path` allows every path that is not blocked.
    pub fn allow_all_paths(mut self, allow: bool) -> Self {
        self.policy.allow_all_paths = allow;
        self
    }

    /// Set whether `check_command` allows every command that is not blocked.
    pub fn allow_all_commands(mut self, allow: bool) -> Self {
        self.policy.allow_all_commands = allow;
        self
    }

    /// Set whether `check_url` allows every host.
    pub fn allow_all_hosts(mut self, allow: bool) -> Self {
        self.policy.allow_all_hosts = allow;
        self
    }

    /// Set the directory against which relative paths are resolved.
    pub fn with_working_directory(mut self, dir: PathBuf) -> Self {
        self.policy.working_directory = dir;
        self
    }

    /// Set whether an absolute path outside the working directory is accepted.
    pub fn allow_absolute_paths(mut self, allow: bool) -> Self {
        self.policy.allow_absolute_paths = allow;
        self
    }

    /// Return the finished [`SecurityPolicy`].
    pub fn build(self) -> SecurityPolicy {
        self.policy
    }
}

/// Request for user approval
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ApprovalRequest {
    /// Name of the tool that asks for approval.
    pub tool_name: String,
    /// Arguments of the tool call.
    pub arguments: serde_json::Value,
    /// Description of what the call does.
    pub description: String,
    /// Risks that the user must know before approval.
    pub risks: Vec<String>,
}

impl ApprovalRequest {
    /// Create a request for the call of `tool_name` with its arguments and a
    /// description. The list of risks starts empty.
    pub fn new(
        tool_name: impl Into<String>,
        arguments: serde_json::Value,
        description: impl Into<String>,
    ) -> Self {
        Self {
            tool_name: tool_name.into(),
            arguments,
            description: description.into(),
            risks: Vec::new(),
        }
    }

    /// Set the risks that the user must know before approval.
    pub fn with_risks(mut self, risks: Vec<String>) -> Self {
        self.risks = risks;
        self
    }
}

/// User's response to an approval request
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ApprovalResponse {
    /// The user approves the call.
    Approved,
    /// The user denies the call.
    Denied {
        /// Optional reason that the user gives.
        reason: Option<String>,
    },
    /// The user approves the call with changed arguments.
    ApprovedWithModifications {
        /// The changed arguments, as JSON.
        modifications: serde_json::Value,
    },
    /// The user approves the call and wants to approve this tool every time.
    /// The crate only carries this answer. The caller must apply it.
    AlwaysApprove,
    /// The user denies the call and wants to deny this tool every time.
    /// The crate only carries this answer. The caller must apply it.
    AlwaysDeny,
}

/// Decides on a tool call that needs approval.
///
/// [`Agent`](crate::Agent) and [`ToolExecutor`](crate::tools::ToolExecutor)
/// call it before they run a tool whose [`Tool::requires_approval`](crate::tools::Tool::requires_approval)
/// is true. Without an approver, they refuse such a call with
/// [`AgentError::ApprovalRequired`].
///
/// # Examples
///
/// ```
/// use agent::{ApprovalRequest, ApprovalResponse, Approver};
/// use async_trait::async_trait;
///
/// /// Approves every call except `bash`.
/// struct NoShell;
///
/// #[async_trait]
/// impl Approver for NoShell {
///     async fn approve(&self, request: ApprovalRequest) -> ApprovalResponse {
///         if request.tool_name == "bash" {
///             ApprovalResponse::Denied { reason: Some("no shell".to_string()) }
///         } else {
///             ApprovalResponse::Approved
///         }
///     }
/// }
/// ```
#[async_trait::async_trait]
pub trait Approver: Send + Sync {
    /// Answer one approval request.
    async fn approve(&self, request: ApprovalRequest) -> ApprovalResponse;
}

/// Ask `approver` about one tool call and return the arguments to run it with.
///
/// `Approved` and `AlwaysApprove` keep the arguments.
/// `ApprovedWithModifications` gives the changed arguments.
/// `Denied` and `AlwaysDeny` give [`AgentError::ApprovalDenied`].
/// No approver gives [`AgentError::ApprovalRequired`].
pub(crate) async fn approve_call(
    approver: Option<&dyn Approver>,
    tool_name: &str,
    description: &str,
    arguments: serde_json::Value,
) -> AgentResult<serde_json::Value> {
    let Some(approver) = approver else {
        return Err(AgentError::ApprovalRequired(tool_name.to_string()));
    };
    let request = ApprovalRequest {
        tool_name: tool_name.to_string(),
        arguments: arguments.clone(),
        description: description.to_string(),
        risks: Vec::new(),
    };
    match approver.approve(request).await {
        ApprovalResponse::Approved | ApprovalResponse::AlwaysApprove => Ok(arguments),
        ApprovalResponse::ApprovedWithModifications { modifications } => Ok(modifications),
        ApprovalResponse::Denied {
            reason: Some(reason),
        } => Err(AgentError::ApprovalDenied(format!("{tool_name}: {reason}"))),
        ApprovalResponse::Denied { reason: None } | ApprovalResponse::AlwaysDeny => {
            Err(AgentError::ApprovalDenied(tool_name.to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A temporary directory outside the default `blocked_paths`. On macOS the
    /// system temp directory is under `/var` (real path `/private/var`), which the
    /// default policy blocks. `/tmp` resolves to `/private/tmp`, which it does not.
    #[cfg(unix)]
    fn tempdir() -> std::io::Result<tempfile::TempDir> {
        tempfile::tempdir_in("/tmp")
    }

    /// On other systems the system temp directory is not blocked.
    #[cfg(not(unix))]
    fn tempdir() -> std::io::Result<tempfile::TempDir> {
        tempfile::tempdir()
    }

    #[test]
    fn resolve_keeps_a_relative_path_without_an_existing_ancestor() {
        let path = Path::new("no-such-dir-555/x.txt");
        assert_eq!(resolve(path), path.to_path_buf());
    }

    #[test]
    fn test_default_policy() {
        let policy = SecurityPolicy::default();
        assert!(!policy.blocked_paths.is_empty());
        assert!(policy.approval_required.contains("write_file"));
        assert!(policy.approval_required.contains("bash"));
    }

    #[test]
    fn test_path_blocked() {
        let policy = SecurityPolicy::default();
        let result = policy.check_path(Path::new("/etc/passwd"));
        assert!(result.is_err());
    }

    #[test]
    fn test_command_blocked() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["rm".into()])
            .build();
        let result = policy.check_command("rm -rf /");
        assert!(result.is_err());
    }

    #[test]
    fn default_policy_refuses_any_path() {
        let result = SecurityPolicy::default().check_path(Path::new("some_file.txt"));
        assert!(matches!(result, Err(AgentError::PathNotAllowed(_))));
    }

    #[test]
    fn allowed_root_allows_inside_and_refuses_outside() {
        let dir = tempdir().unwrap();
        let other = tempdir().unwrap();
        let policy = SecurityPolicy::builder()
            .with_allowed_paths(vec![dir.path().to_path_buf()])
            .build();

        assert!(policy.check_path(&dir.path().join("a.txt")).is_ok());
        assert!(matches!(
            policy.check_path(&other.path().join("a.txt")),
            Err(AgentError::PathNotAllowed(_))
        ));
    }

    #[test]
    fn relative_blocked_entry_is_joined_to_working_directory_when_missing() {
        let wd = tempdir().unwrap();
        let policy = SecurityPolicy::builder()
            .with_working_directory(wd.path().to_path_buf())
            .with_allowed_paths(vec![wd.path().to_path_buf()])
            .with_blocked_paths(vec![PathBuf::from("secrets")])
            .build();
        assert!(matches!(
            policy.check_path(Path::new("secrets/key.pem")),
            Err(AgentError::PathNotAllowed(_))
        ));
        assert!(policy.check_path(Path::new("other/key.pem")).is_ok());
        assert!(!wd.path().join("secrets").exists());
    }

    #[test]
    fn relative_blocked_entry_ignores_process_cwd() {
        // The process cwd (the crate dir) has a `src` directory; the entry
        // must still mean `<working_directory>/src`.
        let wd = tempdir().unwrap();
        std::fs::create_dir(wd.path().join("src")).unwrap();
        let policy = SecurityPolicy::builder()
            .with_working_directory(wd.path().to_path_buf())
            .with_allowed_paths(vec![wd.path().to_path_buf()])
            .with_blocked_paths(vec![PathBuf::from("src")])
            .build();
        assert!(matches!(
            policy.check_path(Path::new("src/config")),
            Err(AgentError::PathNotAllowed(_))
        ));
    }

    #[test]
    fn relative_allowed_entry_is_joined_to_working_directory() {
        let wd = tempdir().unwrap();
        let policy = SecurityPolicy::builder()
            .with_working_directory(wd.path().to_path_buf())
            .with_allowed_paths(vec![PathBuf::from("sub")])
            .with_blocked_paths(vec![])
            .build();
        assert!(policy.check_path(Path::new("sub/a.txt")).is_ok());
        assert!(matches!(
            policy.check_path(Path::new("other/a.txt")),
            Err(AgentError::PathNotAllowed(_))
        ));
    }

    #[test]
    fn parent_dir_component_is_refused() {
        let dir = tempdir().unwrap();
        let policy = SecurityPolicy::builder()
            .with_allowed_paths(vec![dir.path().to_path_buf()])
            .build();

        assert!(matches!(
            policy.check_path(&dir.path().join("..").join("x")),
            Err(AgentError::PathNotAllowed(_))
        ));
        assert!(matches!(
            policy.check_path(&dir.path().join("sub/../a.txt")),
            Err(AgentError::PathNotAllowed(_))
        ));
    }

    /// A blocked directory given through a symlink still blocks the real
    /// path, for an existing file and for a new file (issue #516).
    #[cfg(unix)]
    #[test]
    fn blocked_directory_through_symlink_blocks_real_path() {
        let real = tempdir().unwrap();
        let links = tempdir().unwrap();
        let secret = real.path().join("secret");
        std::fs::create_dir(&secret).unwrap();
        std::fs::write(secret.join("k.txt"), "k").unwrap();
        let link = links.path().join("link");
        std::os::unix::fs::symlink(real.path(), &link).unwrap();
        let policy = SecurityPolicy::builder()
            .with_allowed_paths(vec![real.path().to_path_buf()])
            .with_blocked_paths(vec![link.join("secret")])
            .build();

        for path in [secret.join("k.txt"), secret.join("new.txt")] {
            let shown = path.display();
            assert!(
                matches!(policy.check_path(&path), Err(AgentError::PathNotAllowed(_))),
                "{shown} must be blocked"
            );
        }
        assert!(policy.check_path(&real.path().join("ok.txt")).is_ok());
    }

    /// A new file under a symlinked directory is checked against the real
    /// target of the link (issue #516).
    #[cfg(unix)]
    #[test]
    fn new_file_under_symlink_out_of_root_is_refused() {
        let root = tempdir().unwrap();
        let outside = tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join("out")).unwrap();
        let policy = SecurityPolicy::builder()
            .with_allowed_paths(vec![root.path().to_path_buf()])
            .with_blocked_paths(vec![])
            .build();

        assert!(matches!(
            policy.check_path(&root.path().join("out").join("new.txt")),
            Err(AgentError::PathNotAllowed(_))
        ));
        assert!(matches!(
            policy.check_path(&root.path().join("out").join("sub").join("new.txt")),
            Err(AgentError::PathNotAllowed(_))
        ));
        assert!(policy.check_path(&root.path().join("in.txt")).is_ok());
    }

    /// A dangling symlink whose target is outside the allowed root is refused,
    /// also through a relative link, a chain of links and a link loop (#991).
    #[cfg(unix)]
    #[test]
    fn dangling_symlink_out_of_root_is_refused() {
        let root = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let target = outside.path().join("new_file");
        std::os::unix::fs::symlink(&target, root.path().join("link")).unwrap();
        std::os::unix::fs::symlink(root.path().join("link"), root.path().join("chain")).unwrap();
        std::os::unix::fs::symlink("link", root.path().join("rel")).unwrap();
        std::os::unix::fs::symlink("inside", root.path().join("ok")).unwrap();
        std::os::unix::fs::symlink("loop", root.path().join("loop")).unwrap();
        let policy = SecurityPolicy::builder()
            .with_allowed_paths(vec![root.path().to_path_buf()])
            .with_blocked_paths(vec![])
            .build();

        let refused =
            |p: PathBuf| matches!(policy.check_path(&p), Err(AgentError::PathNotAllowed(_)));
        for name in ["link", "chain", "rel"] {
            assert!(refused(root.path().join(name)), "{name}");
        }
        assert!(refused(
            root.path().join("link").join("sub").join("new.txt")
        ));
        assert!(policy.check_path(&root.path().join("ok")).is_ok());
        assert!(!target.exists());
        // A loop ends after a fixed number of steps.
        let _ = policy.check_path(&root.path().join("loop"));
    }

    /// An allowed root given through a symlink allows the real path.
    #[cfg(unix)]
    #[test]
    fn allowed_root_through_symlink_allows_real_path() {
        let real = tempdir().unwrap();
        let links = tempdir().unwrap();
        let link = links.path().join("link");
        std::os::unix::fs::symlink(real.path(), &link).unwrap();
        let policy = SecurityPolicy::builder()
            .with_allowed_paths(vec![link.clone()])
            .with_blocked_paths(vec![])
            .build();

        assert!(policy.check_path(&link.join("new.txt")).is_ok());
        assert!(policy.check_path(&real.path().join("new.txt")).is_ok());
    }

    #[test]
    fn default_policy_refuses_any_command() {
        let result = SecurityPolicy::default().check_command("echo hi");
        assert!(matches!(result, Err(AgentError::CommandNotAllowed(_))));
    }

    #[test]
    fn allowed_command_is_accepted() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["echo".into()])
            .build();

        assert!(policy.check_command("echo hi").is_ok());
        assert!(policy.check_command("ls").is_err());
        assert!(policy.check_command("rm -rf /").is_err());
    }

    /// Each case passed before issue #517: the first word is allowed, and
    /// the shell would then run a command that is not.
    #[test]
    fn a_second_command_must_also_be_allowed() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["ls".into(), "echo".into()])
            .build();

        for command in [
            "ls && cat secret",
            "ls || cat secret",
            "ls; cat secret",
            "ls | cat",
            "ls & cat secret",
            "ls |& cat",
            "ls\ncat secret",
            "ls;cat secret",
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m == "Command 'cat' is not in the allowed list"),
                "{command:?}: {err:?}"
            );
        }

        assert!(policy.check_command("ls && echo done").is_ok());
        assert!(policy.check_command("ls -la | echo; echo x &").is_ok());
    }

    #[test]
    fn shell_function_definitions_are_refused() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["ls".into()])
            .build();

        for command in [
            "ls () ( cat /etc/hosts ); ls",
            "ls ()(cat x);ls",
            "ls () { cat x; }; ls",
            "(cat x)",
            "ls (",
            "ls )",
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(err, AgentError::CommandNotAllowed(_)),
                "{command:?}: {err:?}"
            );
        }
        assert!(policy.check_command("ls -la").is_ok());
        assert!(SecurityPolicy::permissive()
            .check_command("ls () ( cat x ); ls")
            .is_ok());
    }

    #[test]
    fn substitution_and_redirection_are_refused() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["echo".into()])
            .build();

        for command in [
            "echo $(cat secret)",
            "echo `cat secret`",
            "echo hi > file",
            "echo hi >> file",
            "echo < file",
            "echo <(cat secret)",
            "echo hi 2>&1",
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m.starts_with("Command substitution and redirection are not allowed")),
                "{command:?}: {err:?}"
            );
        }

        // The permissive policy allows them.
        assert!(SecurityPolicy::permissive()
            .check_command("echo $(date) > file")
            .is_ok());
    }

    #[test]
    fn extra_whitespace_does_not_avoid_a_blocked_pattern() {
        let policy = SecurityPolicy {
            allow_all_commands: true,
            ..Default::default()
        };

        let spaced = ["rm  -rf /", "rm\t-rf   /", " RM -RF\n/", "rm -rf  /*"];
        for command in spaced {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m.starts_with("Command contains blocked pattern")),
                "{command:?}: {err:?}"
            );
        }
    }

    #[test]
    fn only_operators_or_spaces_is_refused() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["echo".into()])
            .build();
        for command in ["", "   ", ";", "&& ||"] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m == "Command '' is not in the allowed list"),
                "{command:?}: {err:?}"
            );
        }
    }

    /// Each case passed before issue #587: `split_whitespace` split the first
    /// word on a character that the shell does not split on.
    #[test]
    fn non_ascii_and_odd_whitespace_are_refused() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["echo".into()])
            .build();

        for command in [
            "echo\u{a0}/../../bin/sh -c id",
            "echo\u{2028}/../../bin/sh -c id",
            "echo\u{85}/../../bin/sh -c id",
            "echo\r/../../bin/sh -c id",
            "echo\x0b/../../bin/sh -c id",
            "echo\x0c/../../bin/sh -c id",
            "echo h\u{e9}llo",
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m.contains("which is not printable ASCII")),
                "{command:?}: {err:?}"
            );
        }

        // The permissive policy allows them.
        assert!(SecurityPolicy::permissive()
            .check_command("echo h\u{e9}llo")
            .is_ok());
    }

    #[test]
    fn words_are_split_on_space_and_tab_only() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["echo".into()])
            .build();

        assert!(policy.check_command("echo\thi").is_ok());
        assert!(policy.check_command("\t echo  hi\tthere").is_ok());
        assert!(policy.check_command("echo hi;\techo there").is_ok());
    }

    #[test]
    fn first_word_must_be_a_plain_command_name() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["echo".into(), "/bin/echo".into(), "./echo".into()])
            .build();

        for (command, word) in [
            ("/bin/echo hi", "/bin/echo"),
            ("./echo hi", "./echo"),
            ("echo/../../bin/sh -c id", "echo/../../bin/sh"),
            ("echo hi; /bin/echo x", "/bin/echo"),
            ("$HOME hi", "$HOME"),
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if *m == format!("Command '{word}' is not a plain command name")),
                "{command:?}: {err:?}"
            );
        }

        let names = SecurityPolicy::builder()
            .with_allowed_commands(vec!["g++".into(), "python3.12".into(), "my_tool-2".into()])
            .build();
        assert!(names.check_command("g++ -v").is_ok());
        assert!(names.check_command("python3.12 -V").is_ok());
        assert!(names.check_command("my_tool-2").is_ok());
    }

    #[test]
    fn permissive_allows_everything() {
        let policy = SecurityPolicy::permissive();
        assert!(policy.check_command("anything --flag").is_ok());
        assert!(policy.check_path(Path::new("some_file.txt")).is_ok());
    }

    #[test]
    fn default_limits() {
        let policy = SecurityPolicy::default();
        assert_eq!(policy.max_file_bytes, 1_048_576);
        assert_eq!(policy.max_fetch_bytes, 1_048_576);
    }

    #[test]
    fn test_permissive_policy() {
        let policy = SecurityPolicy::permissive();
        assert!(policy.blocked_paths.is_empty());
        assert!(policy.approval_required.is_empty());
    }

    #[test]
    fn check_url_refuses_all_hosts_by_default() {
        let result = SecurityPolicy::default().check_url("http://127.0.0.1:1/");
        assert!(matches!(result, Err(AgentError::SecurityViolation(_))));
    }

    #[test]
    fn check_url_allows_listed_host_case_insensitive() {
        let policy = SecurityPolicy::builder()
            .with_allowed_hosts(vec!["Example.com".into()])
            .build();

        assert!(policy.check_url("https://example.COM/x").is_ok());
        assert!(policy.check_url("https://evil.example.com/").is_err());
        assert!(policy.check_url("ftp://example.com/").is_err());
        assert!(policy.check_url("not a url").is_err());
    }

    #[test]
    fn check_url_refuses_non_public_ip_literals_unless_allowed() {
        let all = SecurityPolicy::builder()
            .with_allowed_hosts(vec!["127.0.0.1".into(), "[::1]".into(), "8.8.8.8".into()])
            .build();
        let mut all_hosts = all.clone();
        all_hosts.allow_all_hosts = true;
        for policy in [&all, &all_hosts] {
            for url in [
                "http://127.0.0.1:8080/",
                "http://[::1]/",
                "http://169.254.169.254/",
                "http://[64:ff9b::a9fe:a9fe]/",
                "http://[2002:7f00:1::]/",
            ] {
                let err = policy.check_url(url).unwrap_err();
                assert!(
                    matches!(&err, AgentError::SecurityViolation(m) if m.starts_with("address not allowed: ")),
                    "{url}: {err:?}"
                );
            }
            assert!(policy.check_url("http://8.8.8.8/").is_ok());
        }
        let open = SecurityPolicy::builder()
            .with_allowed_hosts(vec!["127.0.0.1".into(), "[::1]".into()])
            .allow_private_addresses(true)
            .build();
        assert!(open.check_url("http://127.0.0.1:8080/").is_ok());
        assert!(open.check_url("http://[::1]/").is_ok());
        assert!(SecurityPolicy::permissive().allow_private_addresses);
        assert!(!SecurityPolicy::default().allow_private_addresses);
    }

    #[test]
    fn permissive_allows_any_host() {
        assert!(SecurityPolicy::permissive()
            .check_url("http://anything.test/")
            .is_ok());
    }

    #[test]
    fn test_requires_approval() {
        let policy = SecurityPolicy::default();
        assert!(policy.requires_approval("write_file"));
        assert!(policy.requires_approval("bash"));
        assert!(!policy.requires_approval("read_file"));
    }

    #[test]
    fn check_command_refuses_expansion_that_runs_code() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["echo".into()])
            .build();
        for command in [
            "echo ${x:=$'b[\\x24\\x28touch pwned\\x29]'} ${a[x]}",
            "echo ${x:=y}",
            "echo $'a'",
            "echo $\"a\"",
            "echo $[1+1]",
            "echo $((1+1))",
            "echo a[$x]",
            "echo $",
            "echo $1",
            "echo ${x",
            "echo ${}",
            "echo ${x-y}",
            "echo $x$",
            "echo ok; echo $?",
        ] {
            let error = policy.check_command(command).unwrap_err();
            assert!(
                matches!(error, AgentError::CommandNotAllowed(_)),
                "{command}"
            );
        }
    }

    fn refused(allowed: &[&str], command: &str) {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(allowed.iter().map(|c| c.to_string()).collect())
            .build();
        let error = policy.check_command(command).unwrap_err();
        assert!(
            matches!(error, AgentError::CommandNotAllowed(_)),
            "{command}"
        );
    }

    #[test]
    fn check_command_refuses_escape_that_builds_a_metacharacter() {
        for command in [
            "printf -v x 'b[\\x24\\x28touch pwned\\x29]'; declare -i y=x",
            "printf 'b[\\u0024]'",
            "printf 'b[\\U00000024]'",
            "printf 'b[\\044\\050]'",
            "printf 'b[\\0440]'",
            "printf '%b' 'a\\1b'",
        ] {
            refused(&["printf", "declare", "let"], command);
        }
    }

    #[test]
    fn check_command_refuses_arithmetic_evaluators() {
        for command in [
            "let x",
            "printf -v x 1",
            "printf -vx 1",
            "printf $f x 1",
            "printf '-v' x 1",
            "declare -i y=x",
            "declare -ai y",
            "declare -A y",
            "declare -n y",
            "declare $f y",
            "typeset -i y",
            "local -a y",
            "export -a y",
            "readonly -i y",
            "test -v a",
            "test 1 -eq 2",
            "test 1 -ne 2",
            "test 1 -lt 2",
            "test 1 -le 2",
            "test 1 -gt 2",
            "test 1 -ge 2",
            "test -R a",
            "test a -a b",
            "test a -o b",
            "test $op 1",
            "test 1 $op 2",
            "read -a x",
            "read x",
            "mapfile x",
            "readarray x",
            "unset x",
            "echo ok; let x",
            "command let x",
            "builtin -- declare -i x",
            "env A=1 let x",
        ] {
            refused(
                &[
                    "printf",
                    "declare",
                    "typeset",
                    "local",
                    "export",
                    "readonly",
                    "test",
                    "read",
                    "mapfile",
                    "readarray",
                    "unset",
                    "let",
                    "echo",
                    "command",
                    "builtin",
                    "env",
                ],
                command,
            );
        }
    }

    #[test]
    fn check_command_allows_builtins_without_an_evaluator() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(
                ["printf", "declare", "export", "test", "echo", "command"]
                    .map(String::from)
                    .to_vec(),
            )
            .build();
        for command in [
            "printf '%s\\n' a b",
            "printf '%d' 5",
            "printf -- '%s' $x",
            "declare -x y",
            "declare -p",
            "export A=1",
            "export -p",
            "test -f a",
            "test a = b",
            "test -d $dir",
            "echo let read unset",
            "command echo x",
            "command -- echo x",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    #[test]
    fn check_command_allows_a_plain_variable() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["echo".into()])
            .build();
        for command in [
            "echo $HOME",
            "echo ${HOME}",
            "echo $a_1 ${_b}/x \"$x\"",
            "echo $x$y",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }
}
