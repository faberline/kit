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
    /// Directories that file tools can never reach. This list wins over the allowed paths. A relative entry is joined to `working_directory`, also when it does not exist yet. On macOS and Windows the case of a name does not count.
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
    /// The allow-list of `check_command`. A command passes only when each
    /// command word in it is in this list. Some names are refused also when
    /// they are in the list, because they run a command that the check cannot
    /// see (see [`SecurityPolicy::check_command`]). The default is empty, so
    /// the default policy refuses every command. [`SecurityPolicy::READ_ONLY_COMMANDS`]
    /// is a small preset.
    pub allowed_commands: Vec<String>,
    /// When true, `check_command` turns the allow-list check off: every
    /// command that is not blocked runs. Use it only in a sandbox.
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
    /// A small preset for `allowed_commands`: commands that read files or
    /// print text and cannot run another command. Set it with
    /// [`SecurityPolicyBuilder::with_read_only_commands`]. The default policy
    /// does not use it: it allows no command.
    ///
    /// - `cat`, `head`, `tail`: print a file or a part of it.
    /// - `echo`, `pwd`: print text or the working directory.
    /// - `grep`: find text in files.
    /// - `ls`: list a directory.
    /// - `wc`: count lines, words and bytes.
    ///
    /// These commands read every file that the host user can read:
    /// `check_path` does not apply to the bash tools. Build commands such as
    /// `cargo`, `make`, `npm` and `git` are not in the preset, because they run
    /// project files (build scripts, tests, hooks, aliases) and a file tool
    /// can change those files. Add them to the list only when that is
    /// acceptable.
    pub const READ_ONLY_COMMANDS: [&'static str; 8] =
        ["cat", "echo", "grep", "head", "ls", "pwd", "tail", "wc"];

    /// Return the default policy. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new security policy builder
    pub fn builder() -> SecurityPolicyBuilder {
        SecurityPolicyBuilder::default()
    }

    /// Create a permissive policy (for development/testing).
    ///
    /// It turns the checks off: `allow_all_commands`, `allow_all_paths`,
    /// `allow_all_hosts` and `allow_private_addresses` are set, and no
    /// pattern is blocked. So `check_command` allows every command. Use it
    /// only in a sandbox.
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
            let resolved = resolve(&blocked);
            // `resolve` gives an existing name as it is on the disk. It cannot do so for a
            // blocked path that does not exist yet.
            if normalized.starts_with(&blocked)
                || normalized.starts_with(&resolved)
                || (FOLDS_NAMES && fold_names(&normalized).starts_with(fold_names(&resolved)))
            {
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
    /// A command whose text has a blocked pattern is refused, also when
    /// `allow_all_commands` is set. The match ignores case, and each run of
    /// whitespace counts as one space. It is done on the text as written and
    /// on the text without quotes and backslashes, which the shell removes
    /// (#1705). It is a match of the text: the shell can still build a
    /// blocked pattern at run time from a variable, brace expansion or a glob
    /// (`m${E}kfs`, `m{k,}fs`). So a blocked pattern is not a security
    /// boundary; the allow-list is.
    ///
    /// When `allow_all_commands` is set, the check is off and every other
    /// command is allowed. Otherwise the check is an allow-list: only the
    /// commands in `allowed_commands` pass, and every command position is
    /// checked. When the check cannot parse a construct with certainty, it
    /// refuses it (fail closed):
    ///
    /// - A command longer than 65,536 bytes, or with more than 32 wrapper
    ///   commands nested in each other (`command command ... ls`), is
    ///   refused, so the check ends soon and uses little stack (#1705).
    /// - A command that has a character that is not printable ASCII is
    ///   refused. Only space, tab and newline are allowed as other
    ///   characters. This refuses Unicode whitespace (for example U+00A0),
    ///   `\r`, `\x0b` and `\x0c`, which the shell does not split on (#587).
    /// - The command is split on the shell control operators `;`, `&`, `|`
    ///   and newline (this covers `&&`, `||` and `|&`). Each part is split
    ///   into words on space and tab only, as the shell does. The first word
    ///   of each part must be a plain command name (only `A-Z`, `a-z`, `0-9`,
    ///   `.`, `_`, `+` and `-`, so no `/`, quote or `$`), and it must be in
    ///   `allowed_commands`.
    /// - A listed command that runs another command is checked further
    ///   (#1587). `command`, `builtin`, `exec`, `env`, `time` and `nohup`
    ///   are skipped with their known options, and the command that they run
    ///   must pass the same check. An option that the check does not know is
    ///   refused. These are refused also when they are listed: `eval`,
    ///   `source`, `.`, `xargs`, `trap`, `alias`, `hash`, `enable`, `fc`,
    ///   `compgen`, `complete`, `bind`, `coproc`, `busybox`, the shells
    ///   (`sh`, `bash`, `zsh`, ...), `awk` and `sed`, the shell reserved
    ///   words (`if`, `while`, `for`, ...), and programs that run a program
    ///   from their arguments (`sudo`, `nice`, `timeout`, `ssh`, ...).
    /// - An interpreter (`python`, `perl`, `ruby`, `node`, `php`, ...) is
    ///   refused with an inline script (an option or `eval` as its first
    ///   word), with no script file (its input, for example a pipe, is the
    ///   script), and with a script that can be the input (`/dev/stdin`). For `deno` and
    ///   `bun` a first word without `.` and `/` is a subcommand: only the
    ///   subcommands and options that the check knows pass, and a script that
    ///   is a URL or a package is refused.
    /// - `find` is refused with `-exec`, `-execdir`, `-ok` or `-okdir`.
    /// - The `declare` family and `env` are refused with a `$` in a name or
    ///   value, and with an assignment that can change the program that runs
    ///   (`PATH`, `BASH_ENV`, `LD_PRELOAD`, `IFS`, ...).
    /// - The shell changes a word after the check: brace expansion, a glob
    ///   that matches file names, a tilde, a `$`, a quote or a backslash that
    ///   joins words over a space or a newline, and a comment that drops the
    ///   words after it. So the wrappers above, the interpreters, `find` and
    ///   the `declare` family are refused when one of their own words has
    ///   `{`, `}`, `*`, `?`, `[`, `~`, `'`, `"`, `\`, `$` or `#` (#1621).
    ///   A word that is fully inside one pair of single quotes, such as
    ///   `'*.rs'`, is literal and passes. The words of other commands, for
    ///   example `ls *.rs`, do not change.
    /// - `set` and `shopt` are refused with an option that the check does
    ///   not know. Some options change how the shell reads a later command:
    ///   `set -k` makes an argument `NAME=VALUE` an assignment, and history
    ///   expansion replaces a `!` word with words of an earlier line.
    /// - `jobs` is refused with `-x`, which runs its arguments as a command.
    /// - `history` is refused with an option that reads or writes a file
    ///   (`-a`, `-n`, `-r`, `-w`), with an option letter other than `c`, `d`,
    ///   `p` and `s`, and with a word whose text the shell can change, because
    ///   it can become such an option (`history $X`) (#1705).
    /// - The builtins that evaluate the value of a variable as arithmetic are
    ///   refused (#1557): `let`, `read`, `mapfile`, `readarray`, `unset`,
    ///   `getopts`, the `declare` family with `-i`, `-a`, `-A` or `-n`,
    ///   `printf -v`, `wait -p`, and `test` with `-v`, `-R`, a numeric
    ///   operator, `-a` or `-o`. `printf` and `wait` are refused also when the
    ///   shell can make an option or their first operand into an option after
    ///   the check: brace expansion, a glob, a tilde or a `$` with no text or
    ///   only `-` or `+` in front of it (`printf {-v,x}`, `printf ?v`,
    ///   `wait -$X`) (#1705).
    /// - `test` is refused when the shell can make a word into one of these
    ///   operators at a place where `test` reads an operator (#1705). The
    ///   check follows the rules of bash for 2, 3 and 4 words, also after
    ///   `!`: a word after a unary operator or around a binary operator is an
    ///   operand, so `test -d ~`, `test -f "$file"` and `test "$a" = "$b"`
    ///   pass, and `test ! x "$op" y` is refused. With 4 words that are not
    ///   `! a b c` or `( a b )`, and with 5 or more words, test reads an
    ///   expression, where each word is at an operator place. An unquoted variable, a glob or brace
    ///   expansion can change the number of words, so then each word is at an
    ///   operator place too: `test -d $dir` is refused, `test -d "$dir"`
    ///   passes.
    /// - The check reads each word as the shell does: quotes, backslashes,
    ///   variables, globs, a tilde and brace expansion (#1705). A backslash in
    ///   a word is refused before `x`, `u`, `U` or a digit, and before an
    ///   expansion, because the check does not know the text of the expansion
    ///   (`'\'${E}044`, `'\'*`, `{\\,a}044`). `printf` and `echo -e` build a
    ///   `$` or `(` from such an escape at run time. The text as written is
    ///   checked too, also in a comment. A backslash that quotes a quote is
    ///   not in the word, so `git commit -m "bump to \"1.0\""` passes. The
    ///   check does not see the value of a variable or the names that a glob
    ///   finds: an escape that is fully inside them is not refused. The rules
    ///   for the builtins that evaluate a variable keep such a `$(` from
    ///   running.
    /// - Brace expansion of a sequence of letters that passes the characters
    ///   between `Z` and `a` (`{Z..a}`) is refused: it gives a backslash and a
    ///   backtick without quotes (#1705).
    /// - Command substitution (`$(` and a backtick) and redirection (`<`, `>`,
    ///   also process substitution) are refused.
    /// - Parentheses (`(` and `)`) are refused. They can define a shell
    ///   function with the name of an allowed command (`ls () ( cat x ); ls`)
    ///   or start a subshell. A brace group is refused too, because its
    ///   inner command is not an allowed command or its `}` is not a plain
    ///   command name. Command substitution, process substitution and
    ///   here-documents are refused by the rules above, so a command inside
    ///   them never runs.
    ///
    /// The split into commands for the allow-list does not parse quotes. A
    /// control character inside quotes also splits the command, so such a
    /// command can be refused although the shell would run only allowed
    /// commands. It is never allowed by mistake for that reason. The checks
    /// of escapes, `test` and `history` read the words as the shell does, and
    /// also each part of that split.
    pub fn check_command(&self, command: &str) -> AgentResult<()> {
        let normalized = collapse_whitespace(&command.to_lowercase());
        // The shell removes quotes and backslashes, so they do not hide a pattern.
        let unquoted = collapse_whitespace(&unquote(&command.to_lowercase()));

        for blocked in &self.blocked_commands {
            let blocked_text = collapse_whitespace(&blocked.to_lowercase());
            if normalized.contains(&blocked_text) || unquoted.contains(&blocked_text) {
                return Err(AgentError::CommandNotAllowed(format!(
                    "Command contains blocked pattern: {}",
                    blocked
                )));
            }
        }

        if self.allow_all_commands {
            return Ok(());
        }

        if command.len() > MAX_COMMAND_BYTES {
            return Err(AgentError::CommandNotAllowed(format!(
                "Command has {} bytes, more than the limit of {MAX_COMMAND_BYTES} bytes",
                command.len()
            )));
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

        // The text as written, and the words that the shell gives: a quote
        // between the backslash and the letter or digit hides the escape from
        // the text, and the shell removes the quote (#1705).
        let in_text = command
            .as_bytes()
            .windows(2)
            .any(|w| w[0] == b'\\' && matches!(w[1], b'x' | b'u' | b'U' | b'0'..=b'9'));
        if in_text || builds_an_escape(command) {
            return Err(AgentError::CommandNotAllowed(format!(
                "A backslash escape that can build a shell metacharacter at run time is not allowed: '{}'",
                command
            )));
        }

        if sequence_gives_a_metacharacter(command) {
            return Err(AgentError::CommandNotAllowed(format!(
                "Brace expansion that gives a backslash or a backtick is not allowed: '{}'",
                command
            )));
        }

        let raw_parts = command.split([';', '&', '|', '\n']);
        for part in raw_parts.clone() {
            if let Some(reason) = evaluates_variable(part) {
                return Err(AgentError::CommandNotAllowed(format!(
                    "{} evaluates the value of a variable as arithmetic and can run a command: '{}'",
                    reason, command
                )));
            }
        }

        // The commands that the shell reads, and each part as written, because
        // the check of the other rules reads the parts (#1705).
        let commands = shell_words(command, true)
            .into_iter()
            .chain(raw_parts.flat_map(|part| shell_words(part, false)));
        for words in commands {
            if let Some(reason) = reads_a_file_or_an_operator(&words) {
                return Err(AgentError::CommandNotAllowed(format!(
                    "{reason} is not allowed: '{command}'"
                )));
            }
        }

        let parts: Vec<Vec<&str>> = command
            .split([';', '&', '|', '\n'])
            .map(|part| part.split([' ', '\t']).filter(|w| !w.is_empty()).collect())
            .filter(|words: &Vec<&str>| !words.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(AgentError::CommandNotAllowed(
                "Command '' is not in the allowed list".to_string(),
            ));
        }
        for words in &parts {
            self.check_simple_command(words, 0)?;
        }
        Ok(())
    }

    /// Check one simple command. Its name must be a plain command name in
    /// `allowed_commands`, and it must not hide a command (see
    /// `inner_command`). The command that it runs, if any, must pass this
    /// check too, one level deeper. More than `MAX_WRAPPER_DEPTH` levels are
    /// refused (#1705).
    fn check_simple_command(&self, words: &[&str], depth: usize) -> AgentResult<()> {
        let Some((&name, args)) = words.split_first() else {
            return Ok(());
        };
        if depth > MAX_WRAPPER_DEPTH {
            return Err(AgentError::CommandNotAllowed(format!(
                "Command nests more than {MAX_WRAPPER_DEPTH} wrapper commands"
            )));
        }
        if !is_plain_command_name(name) {
            return Err(AgentError::CommandNotAllowed(format!(
                "Command '{name}' is not a plain command name"
            )));
        }
        if !self.allowed_commands.iter().any(|c| c == name) {
            return Err(AgentError::CommandNotAllowed(format!(
                "Command '{name}' is not in the allowed list"
            )));
        }
        let inner = inner_command(name, args).map_err(|reason| {
            AgentError::CommandNotAllowed(format!("Command '{name}' is not allowed: {reason}"))
        })?;
        self.check_simple_command(inner, depth + 1)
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
    let raw: Vec<&str> = part.split([' ', '\t']).filter(|w| !w.is_empty()).collect();
    let words: Vec<String> = raw.iter().map(|w| unquote(w)).collect();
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
    let raw_args = &raw[at + 1..];
    // An option or the first operand that the shell can make into an option
    // after the check (#1705).
    let made_option = || option_words(raw_args).any(can_make_option);
    // The options of a builtin end at `--` or at the first other word.
    let options = || {
        args.iter()
            .take_while(|a| a.as_str() != "--")
            .take_while(|a| a.starts_with(['-', '+', '$']))
    };
    match name {
        "let" => Some("let"),
        "read" | "mapfile" | "readarray" | "unset" | "getopts" => {
            Some("A builtin that sets a variable by name")
        }
        "wait" => (options().any(|a| a.contains('p')) || made_option()).then_some("wait -p"),
        n if DECLARE_LIKE.contains(&n) => options()
            .any(|a| a.starts_with('$') || a.contains(['i', 'a', 'A', 'n']))
            .then_some("declare with -i, -a, -A or -n"),
        "printf" => {
            let first_is_variable = args.first().is_some_and(|a| a.starts_with('$'));
            (first_is_variable || options().any(|a| a.contains('v')) || made_option())
                .then_some("printf -v")
        }
        // `reads_a_file_or_an_operator` checks the words that the shell can
        // change at the places where `test` reads an operator (#1705).
        "test" | "[" | "[[" => args
            .iter()
            .any(|a| TEST_REFUSED.contains(&a.as_str()))
            .then_some("test -v or a numeric test"),
        _ => None,
    }
}

/// The options of a builtin and its first operand, as written. `--` ends
/// the options and is not given.
fn option_words<'a>(args: &'a [&'a str]) -> impl Iterator<Item = &'a str> + 'a {
    let mut more = true;
    args.iter().copied().take_while(move |word| {
        let plain = unquote(word);
        let take = more && plain != "--";
        more = plain.starts_with('-');
        take
    })
}

/// True when the shell can change `word` of `printf` or `wait` after the
/// check into an option (`-v`) or into more words. That is the case when
/// brace expansion, a glob, a tilde or a `$` (also inside double quotes) has
/// no literal text in front of it, or only text that starts with `-` or `+`:
/// `{-v,x}`, `?v`, `-[v]`, `$X`, `-"$X"`. A backslash and quotes make the
/// next characters literal text. A word that a quote leaves open goes on
/// after a space, so its text is not empty (#1705).
fn can_make_option(word: &str) -> bool {
    let mut text = String::new();
    let mut quote = None;
    let mut chars = word.chars();
    let option_like = |text: &str| text.starts_with(['-', '+']);
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some(q), _) if c == q => quote = None,
            (Some('"') | None, '$') => return text.is_empty() || option_like(&text),
            (Some(_), _) => text.push(c),
            (None, '\'' | '"') => quote = Some(c),
            (None, '\\') => text.extend(chars.next()),
            (None, '{' | '}' | '*' | '?' | '[' | '~') => {
                return text.is_empty() || option_like(&text);
            }
            (None, _) => text.push(c),
        }
    }
    false
}

fn is_plain_command_name(word: &str) -> bool {
    word.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-'))
}

/// The longest command that the allow-list check reads, in bytes. A longer
/// command is refused, so the check ends soon (#1705).
const MAX_COMMAND_BYTES: usize = 65_536;

/// The most wrapper commands (`command`, `env`, `time`, ...) that one
/// command can nest. The check of a wrapper calls itself for the command
/// that the wrapper runs, so a deeper chain is refused before it uses much
/// stack (#1705).
const MAX_WRAPPER_DEPTH: usize = 32;

/// A piece of a word as the shell reads it (#1705).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piece {
    /// A character that the shell gives as it is, after quote removal.
    Char(char),
    /// An unquoted character that makes the shell expand the word: a glob
    /// (`*`, `?`, `[`), a tilde, or a brace of brace expansion (`{`, and `,`
    /// and `}` inside it). The check does not know the text that it gives.
    Pattern(char),
    /// A variable (`$NAME`, `${NAME}`, `$1`, ...). The check does not know
    /// its value. Inside double quotes (`quoted`) the value stays in one
    /// word; without them the shell can split it into more words or none.
    Variable { quoted: bool },
}

/// The words of the simple commands that the shell is building.
#[derive(Default)]
struct Words {
    commands: Vec<Vec<Vec<Piece>>>,
    command: Vec<Vec<Piece>>,
    word: Option<Vec<Piece>>,
    braces: usize,
}

impl Words {
    fn push(&mut self, piece: Piece) {
        self.word.get_or_insert_with(Vec::new).push(piece);
    }

    fn end_word(&mut self) {
        self.command.extend(self.word.take());
        self.braces = 0;
    }

    fn end_command(&mut self) {
        self.end_word();
        if !self.command.is_empty() {
            self.commands.push(std::mem::take(&mut self.command));
        }
    }
}

/// The index after the variable that starts after a `$` at `at`, or `None`
/// when the `$` starts no variable.
fn variable_end(chars: &[char], at: usize) -> Option<usize> {
    let name = |c: &&char| c.is_ascii_alphanumeric() || **c == '_';
    match chars.get(at)? {
        '{' => Some(
            chars[at..]
                .iter()
                .position(|&c| c == '}')
                .map_or(chars.len(), |end| at + end + 1),
        ),
        c if c.is_ascii_alphabetic() || *c == '_' => {
            Some(at + chars[at..].iter().take_while(name).count())
        }
        c if c.is_ascii_digit() || "@*#?$!-".contains(*c) => Some(at + 1),
        _ => None,
    }
}

/// Read `text` as the shell reads the words of its simple commands: quotes,
/// backslashes, a backslash before a newline, variables, globs, a tilde and
/// brace expansion (#1705). An unquoted `;`, `&`, `|` or newline ends a
/// command. `(`, `)`, `<` and `>` end one too; the check refuses them
/// before. With `comments`, an unquoted `#` at the start of a word starts a
/// comment up to the newline, as in the shell; without it, `#` is a
/// character, so the words of a comment count too. A quote that is not
/// closed goes on to the end of the text.
fn shell_words(text: &str, comments: bool) -> Vec<Vec<Vec<Piece>>> {
    let chars: Vec<char> = text.chars().collect();
    let mut words = Words::default();
    let mut at = 0;
    while let Some(&c) = chars.get(at) {
        at += 1;
        match c {
            ' ' | '\t' => words.end_word(),
            '\n' | ';' | '&' | '|' | '(' | ')' | '<' | '>' => words.end_command(),
            '#' if comments && words.word.is_none() => {
                while chars.get(at).is_some_and(|&c| c != '\n') {
                    at += 1;
                }
            }
            // A backslash before a newline, or at the end, gives nothing.
            '\\' => {
                if let Some(&next) = chars.get(at) {
                    at += 1;
                    if next != '\n' {
                        words.push(Piece::Char(next));
                    }
                }
            }
            '\'' => {
                words.word.get_or_insert_with(Vec::new);
                while let Some(&inner) = chars.get(at).filter(|&&inner| inner != '\'') {
                    words.push(Piece::Char(inner));
                    at += 1;
                }
                at += 1;
            }
            '"' => {
                words.word.get_or_insert_with(Vec::new);
                while let Some(&inner) = chars.get(at).filter(|&&inner| inner != '"') {
                    at += 1;
                    match (inner, chars.get(at)) {
                        ('\\', Some('\n')) => at += 1,
                        ('\\', Some(&next)) if "$`\"\\".contains(next) => {
                            words.push(Piece::Char(next));
                            at += 1;
                        }
                        ('$', _) if variable_end(&chars, at).is_some() => {
                            at = variable_end(&chars, at).unwrap_or(at);
                            words.push(Piece::Variable { quoted: true });
                        }
                        _ => words.push(Piece::Char(inner)),
                    }
                }
                at += 1;
            }
            '$' if variable_end(&chars, at).is_some() => {
                at = variable_end(&chars, at).unwrap_or(at);
                words.push(Piece::Variable { quoted: false });
            }
            '*' | '?' | '[' | '~' => words.push(Piece::Pattern(c)),
            '{' => {
                words.braces += 1;
                words.push(Piece::Pattern(c));
            }
            '}' | ',' if words.braces > 0 => {
                words.braces -= usize::from(c == '}');
                words.push(Piece::Pattern(c));
            }
            _ => words.push(Piece::Char(c)),
        }
    }
    words.end_command();
    words.commands
}

/// True when a word that the shell gives has a backslash that `printf` and
/// `echo -e` can read as an escape (#1557, #1705): a backslash before `x`,
/// `u`, `U` or a digit, or before an expansion. The check does not know the
/// text of an expansion, so it can start with such a letter or digit
/// (`'\'${E}044`, `'\'*`, `{\\,a}044`). The words of a comment count too.
fn builds_an_escape(command: &str) -> bool {
    shell_words(command, false).iter().flatten().any(|word| {
        word.windows(2).any(|pair| {
            matches!(
                pair,
                [
                    Piece::Char('\\'),
                    Piece::Char('x' | 'u' | 'U' | '0'..='9')
                        | Piece::Pattern(_)
                        | Piece::Variable { .. }
                ]
            )
        })
    })
}

/// True when a word has brace expansion of a sequence of letters that
/// passes the characters between `Z` and `a`: `[`, `\`, `]`, `^`, `_` and a
/// backtick (`{Z..a}`, `{a..Z}`). The shell gives them without quotes, so
/// they can build an escape or a command substitution that the check does
/// not see in the text (#1705).
fn sequence_gives_a_metacharacter(command: &str) -> bool {
    shell_words(command, false).iter().flatten().any(|word| {
        word.windows(5).any(|five| match five {
            [Piece::Pattern('{'), Piece::Char(a), Piece::Char('.'), Piece::Char('.'), Piece::Char(b)] => {
                a.is_ascii_alphabetic() && b.is_ascii_alphabetic() && a.min(b) <= &'Z' && a.max(b) >= &'a'
            }
            _ => false,
        })
    })
}

/// The text of `word` when the shell gives it as it is: each piece is a
/// character.
fn known(word: &[Piece]) -> Option<String> {
    word.iter()
        .map(|piece| match piece {
            Piece::Char(c) => Some(*c),
            _ => None,
        })
        .collect()
}

/// Find a builtin in one simple command, after the wrappers, that the shell
/// can make read or write a file or evaluate a variable from words that the
/// check reads (#1705):
///
/// - `test` with an operator of `TEST_REFUSED` at a place where it reads an
///   operator (see `test_reads_a_refused_operator`).
/// - `history` with an option that reads or writes a file (see
///   `history_uses_a_file`).
fn reads_a_file_or_an_operator(words: &[Vec<Piece>]) -> Option<&'static str> {
    let mut at = 0;
    let text = |at: usize| words.get(at).and_then(|word| known(word));
    while text(at).is_some_and(|w| WRAPPERS.contains(&w.as_str())) {
        at += 1;
        while text(at).is_some_and(|w| w.starts_with('-') || w.contains('=')) {
            at += 1;
        }
    }
    let args = words.get(at + 1..)?;
    match text(at)?.as_str() {
        "test" => test_reads_a_refused_operator(args)
            .then_some("test with a word that the shell can make into -v or a numeric operator"),
        "history" => history_uses_a_file(args)
            .then_some("history with an option that reads or writes a file"),
        _ => None,
    }
}

/// The operators of `test` that the check refuses: `-v` and `-R` evaluate a
/// subscript as arithmetic, and the numeric operators, `-a` and `-o` follow
/// the same rule (#1557).
const TEST_REFUSED: [&str; 10] = [
    "-v", "-R", "-eq", "-ne", "-lt", "-le", "-gt", "-ge", "-a", "-o",
];

/// True when the shell can give `word` as one of `texts`, or as more words
/// of which one is in `texts`. A character must be equal. Other pieces can
/// give any text: a quoted variable, a `*` or a `?`; brace expansion from
/// the first brace to the last one; a bracket expression (`[-]v`) to the end
/// of the word; a tilde up to the next `/` (`~user`). An unquoted variable
/// can split into words with any text.
fn may_give(word: &[Piece], texts: &[&str]) -> bool {
    if word.contains(&Piece::Variable { quoted: false }) {
        return true;
    }
    let close = word.iter().rposition(|p| *p == Piece::Pattern('}'));
    let mut pattern: Vec<Option<char>> = Vec::new();
    let mut at = 0;
    while let Some(piece) = word.get(at) {
        at = match piece {
            Piece::Pattern('{') => close
                .filter(|&close| close > at)
                .map_or(word.len(), |close| close + 1),
            Piece::Pattern('[') => word.len(),
            Piece::Pattern('~') => {
                at + 1
                    + word[at + 1..]
                        .iter()
                        .take_while(|p| **p != Piece::Char('/'))
                        .count()
            }
            _ => at + 1,
        };
        let next = match piece {
            Piece::Char(c) => Some(*c),
            _ => None,
        };
        if next.is_some() || pattern.last() != Some(&None) {
            pattern.push(next);
        }
    }
    texts.iter().any(|text| matches_pattern(&pattern, text))
}

/// True when `text` matches `pattern`, where `None` matches any text. Each
/// `None` is alone (no two follow each other), and the search stops when
/// `pattern` has more characters than `text`, so a long word ends soon.
fn matches_pattern(pattern: &[Option<char>], text: &str) -> bool {
    if pattern.iter().flatten().count() > text.len() {
        return false;
    }
    match pattern.split_first() {
        None => text.is_empty(),
        Some((None, rest)) => (0..=text.len()).any(|at| matches_pattern(rest, &text[at..])),
        Some((Some(c), rest)) => text
            .strip_prefix(*c)
            .is_some_and(|rest_text| matches_pattern(rest, rest_text)),
    }
}

/// True when `test` with the words `args` can read an operator of
/// `TEST_REFUSED` at a place where it reads an operator (#1705). The rules
/// of bash for each number of words:
///
/// - 0 or 1 word: no operator.
/// - 2 words: the first is `!` or a unary operator.
/// - 3 words: the second is a binary operator, or the second is a unary
///   operator after `!`. The first and the last are operands.
/// - 4 words: after a first `!`, the third word is the operator of the 3
///   words that follow; between `(` and `)`, the second word is. Otherwise
///   test reads all 4 words as an expression.
/// - 5 or more words: an expression, where each word can be an operator.
///
/// When the shell can change the number of words (an unquoted variable, a
/// glob or brace expansion), each word can be at each place.
fn test_reads_a_refused_operator(args: &[Vec<Piece>]) -> bool {
    let refused = |word: &Vec<Piece>| may_give(word, &TEST_REFUSED);
    let any_refused = || args.iter().any(refused);
    let one_word = |word: &Vec<Piece>| {
        word.iter().all(|piece| {
            matches!(
                piece,
                Piece::Char(_) | Piece::Pattern('~') | Piece::Variable { quoted: true }
            )
        })
    };
    if !args.iter().all(one_word) {
        return any_refused();
    }
    match args {
        [] | [_] => false,
        [first, _] => refused(first),
        [_, second, _] => refused(second),
        [first, second, third, fourth] => {
            let is = |word: &Vec<Piece>, text: &str| known(word).as_deref() == Some(text);
            let expression = !is(first, "!") && !(is(first, "(") && is(fourth, ")"));
            (may_give(first, &["!"]) && refused(third))
                || (may_give(first, &["("]) && may_give(fourth, &[")"]) && refused(second))
                || (expression && any_refused())
        }
        _ => any_refused(),
    }
}

/// True when `history` with the words `args` can read or write a file: an
/// option with `a`, `n`, `r` or `w`, or a letter that the check does not
/// know (#1705). Only `-c`, `-d`, `-p`, `-s` and `--` pass. A word whose
/// text the check does not know is refused, because the shell can make it
/// into such an option (`history $X`, `history -d 1 $X`).
fn history_uses_a_file(args: &[Vec<Piece>]) -> bool {
    args.iter().any(|word| match known(word) {
        None => true,
        Some(text) => text
            .strip_prefix('-')
            .is_some_and(|letters| letters != "-" && !letters.chars().all(|c| "cdps".contains(c))),
    })
}

/// Commands that `check_command` refuses also when they are in
/// `allowed_commands`, with the reason. Each one runs a command, or changes
/// the program that a name runs, and the check cannot see that command (#1587).
const HIDERS: [(&str, &str); 15] = [
    ("eval", "it runs its arguments as a command"),
    ("source", "it runs the commands in a file"),
    (".", "it runs the commands in a file"),
    ("xargs", "it runs a command with arguments from its input"),
    ("trap", "it runs a command when a signal comes"),
    ("alias", "it changes the program that a command name runs"),
    ("hash", "it changes the program that a command name runs"),
    ("enable", "it changes the program that a command name runs"),
    ("fc", "it runs commands from the history"),
    ("compgen", "it can run a command from its arguments"),
    ("complete", "it can run a command from its arguments"),
    ("bind", "it can run a command from its arguments"),
    ("coproc", "it runs a command that the check does not parse"),
    ("busybox", "it runs a shell and other programs by name"),
    ("toybox", "it runs a shell and other programs by name"),
];

/// Shells. A shell runs a script from `-c`, from a file or from its input
/// (a pipe to a shell). The check cannot see that script.
const SHELLS: [&str; 13] = [
    "sh", "bash", "zsh", "dash", "ksh", "mksh", "oksh", "pdksh", "yash", "fish", "csh", "tcsh",
    "rbash",
];

/// Tools whose script is always given inline and can start a command:
/// `awk` has `system()`, and GNU `sed` has the `e` command.
const SCRIPT_TOOLS: [&str; 6] = ["awk", "gawk", "mawk", "nawk", "sed", "gsed"];

/// Shell reserved words. They start or end a compound command, which can
/// hold a command after the word (`while touch x; do ...`). The check does
/// not parse compound commands.
const RESERVED_WORDS: [&str; 15] = [
    "if", "then", "elif", "else", "fi", "while", "until", "do", "done", "for", "in", "case",
    "esac", "select", "function",
];

/// Programs that run another program given in their arguments. The check
/// does not read their options, so it cannot find that program.
const RUNNERS: [&str; 28] = [
    "sudo",
    "doas",
    "su",
    "runuser",
    "pkexec",
    "nice",
    "ionice",
    "chrt",
    "taskset",
    "timeout",
    "stdbuf",
    "setsid",
    "chroot",
    "flock",
    "watch",
    "strace",
    "ltrace",
    "script",
    "ssh",
    "parallel",
    "nsenter",
    "unshare",
    "caffeinate",
    "unbuffer",
    "gdb",
    "lldb",
    "valgrind",
    "systemd-run",
];

/// Interpreters that take an inline script (`-c`, `-e`, `eval`) or read
/// their script from the input. A version suffix is allowed
/// (`python3.12`, `perl5.30`).
const INTERPRETERS: [&str; 17] = [
    "python",
    "pypy",
    "perl",
    "ruby",
    "irb",
    "node",
    "nodejs",
    "deno",
    "bun",
    "php",
    "lua",
    "luajit",
    "tclsh",
    "wish",
    "expect",
    "rscript",
    "osascript",
];

/// `find` primaries that run a command.
const FIND_RUNS: [&str; 4] = ["-exec", "-execdir", "-ok", "-okdir"];

/// True when `name` is `base`, or `base` with a version suffix of digits,
/// `.` and `-` (`python3.12`).
fn is_version_of(name: &str, base: &str) -> bool {
    name.strip_prefix(base).is_some_and(|rest| {
        rest.bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b'-')
    })
}

/// A word as the shell sees it after quote removal. Each quote and each
/// backslash is removed, so `'-c'` and `-\c` give `-c`.
fn unquote(word: &str) -> String {
    word.replace(['\'', '"', '\\'], "")
}

/// Return the command that the allowed command `name` runs with `args`. It
/// is empty when `name` runs no other command. Return the reason when `name`
/// can run a command that the check cannot see (#1587).
///
/// - `command`, `builtin`, `exec`, `env`, `time` and `nohup` run the next
///   word as a command. Their known options are skipped. An option that the
///   check does not know is refused, because it can take the next word as
///   its value (`exec -a ls touch x` runs `touch`).
/// - The names in `HIDERS`, `SHELLS`, `SCRIPT_TOOLS`, `RESERVED_WORDS` and
///   `RUNNERS` are refused.
/// - An interpreter is refused with an option, `eval` or `inspect` as its first
///   word, with no script file, and with a script that can be the input.
///   `deno` and `bun` get a check of their subcommand too (see `runtime_script`).
/// - `find` is refused with `-exec`, `-execdir`, `-ok`, `-okdir` or `$`.
/// - The `declare` family is refused with `$` or with an assignment that can
///   change the program that runs (see `changes_the_program`).
/// - `set` and `shopt` are refused with an option that the check does not
///   know (see `set_options` and `shopt_options`).
/// - `jobs` is refused with `-x`, which runs its arguments as a command.
/// - For the wrappers, the interpreters, `find`, `set`, `shopt`, `jobs` and
///   the `declare` family, a
///   word of the name itself is refused when the shell can change it after
///   the check (see `is_sure`). The words of the command that a wrapper runs
///   get the check of that command.
///
/// The names are compared without case: a file system without case finds
/// `/bin/sh` for `SH`.
fn inner_command<'a>(name: &str, args: &'a [&'a str]) -> Result<&'a [&'a str], String> {
    let name = name.to_ascii_lowercase();
    let n = name.as_str();
    let any = |list: &[&str]| list.iter().any(|base| is_version_of(n, base));
    if let Some((_, reason)) = HIDERS.iter().find(|(hider, _)| *hider == n) {
        return Err(reason.to_string());
    }
    if any(&SHELLS) {
        return Err("a shell runs a script that the check cannot see".to_string());
    }
    if any(&SCRIPT_TOOLS) {
        return Err("its script can start a command".to_string());
    }
    if RESERVED_WORDS.contains(&n) {
        return Err(
            "it is a shell reserved word, and the check does not parse compound commands"
                .to_string(),
        );
    }
    if any(&RUNNERS) {
        return Err("it runs another command, and the check does not read its options".to_string());
    }
    let inner = if any(&INTERPRETERS) {
        interpreter_script(args)?;
        if any(&["deno", "bun"]) {
            runtime_script(args)?;
        }
        &args[args.len()..]
    } else {
        let args_unquoted: Vec<String> = args.iter().map(|a| unquote(a)).collect();
        match n {
            "command" | "builtin" => skip_options(args, &["-p", "-v", "-V"])?,
            "exec" => skip_options(args, &["-c", "-l", "-cl", "-lc"])?,
            // `time` takes `-p` once, and no `--`: an old shell runs the
            // word after it as the command name.
            "time" => {
                let at = usize::from(args_unquoted.first().is_some_and(|a| a == "-p"));
                if let Some(option) = args_unquoted.get(at).filter(|a| a.starts_with('-')) {
                    return Err(format!("the check does not know the option {option}"));
                }
                &args[at..]
            }
            "nohup" => skip_options(args, &[])?,
            "env" => env_command(args)?,
            "find" => {
                if args_unquoted
                    .iter()
                    .any(|a| FIND_RUNS.contains(&a.as_str()) || a.contains('$'))
                {
                    return Err(
                        "-exec, -execdir, -ok, -okdir or a $ word can run a command".to_string()
                    );
                }
                &args[args.len()..]
            }
            "set" => {
                set_options(&args_unquoted)?;
                &args[args.len()..]
            }
            "shopt" => {
                shopt_options(&args_unquoted)?;
                &args[args.len()..]
            }
            // `jobs -x` runs its arguments as a command.
            "jobs" => {
                if args_unquoted
                    .iter()
                    .any(|a| a.starts_with('-') && a.contains('x'))
                {
                    return Err("jobs -x runs its arguments as a command".to_string());
                }
                &args[args.len()..]
            }
            n if DECLARE_LIKE.contains(&n) => {
                for arg in args_unquoted.iter().filter(|a| !a.starts_with(['-', '+'])) {
                    if arg.contains('$') {
                        return Err("a word with $ can make an assignment at run time".to_string());
                    }
                    changes_the_program(arg)?;
                }
                &args[args.len()..]
            }
            _ => return Ok(&args[args.len()..]),
        }
    };
    // The words of `name` itself. The command that it runs gets the same
    // check for its own name.
    let own = &args[..args.len() - inner.len()];
    if let Some(word) = own.iter().find(|w| !is_sure(w)) {
        return Err(format!(
            "the shell can change the word {word} after the check, and {n} runs or inspects its arguments"
        ));
    }
    Ok(inner)
}

/// Characters that tell the shell to change a word, or to drop it, after
/// the check (#1621): brace expansion (`{`, `}`), a glob (`*`, `?`, `[`), a
/// tilde, a quote or a backslash (they can join words that the check split,
/// also over a newline), a `$`, and a comment (`#`).
const UNSURE: [char; 11] = ['{', '}', '*', '?', '[', '~', '\'', '"', '\\', '$', '#'];

/// True when the shell gives `word` to the command as the check sees it: the
/// word has no character in `UNSURE`, or it is fully inside one pair of
/// single quotes (`'*.rs'`), and the shell gives the text between them.
fn is_sure(word: &str) -> bool {
    let quoted = word
        .strip_prefix('\'')
        .and_then(|w| w.strip_suffix('\''))
        .is_some_and(|inside| !inside.contains('\''));
    quoted || !word.contains(UNSURE)
}

/// Skip the options of a wrapper and return the command that it runs. An
/// option must be in `known`; `--` ends the options.
fn skip_options<'a>(args: &'a [&'a str], known: &[&str]) -> Result<&'a [&'a str], String> {
    for (at, arg) in args.iter().enumerate() {
        let arg = unquote(arg);
        if arg == "--" {
            return Ok(&args[at + 1..]);
        }
        if !arg.starts_with('-') {
            return Ok(&args[at..]);
        }
        if !known.contains(&arg.as_str()) {
            return Err(format!("the check does not know the option {arg}"));
        }
    }
    Ok(&args[args.len()..])
}

/// Skip the options and assignments of `env` and return the command that it
/// runs. Only `-i`, `-`, `--ignore-environment` and `--` are known options.
/// The options come first: `--`, `-` or the first assignment ends them, as
/// `env` reads them. A later word without `=` is the command name, also when
/// it starts with `-` (`env A=1 -- ls` runs a program with the name `--`).
fn env_command<'a>(args: &'a [&'a str]) -> Result<&'a [&'a str], String> {
    let mut options = true;
    for (at, arg) in args.iter().enumerate() {
        let arg = unquote(arg);
        if arg.contains('$') {
            return Err(
                "a word with $ can make an option or an assignment at run time".to_string(),
            );
        }
        if options {
            match arg.as_str() {
                "-i" | "--ignore-environment" => continue,
                "--" | "-" => {
                    options = false;
                    continue;
                }
                _ if arg.starts_with('-') => {
                    return Err(format!("the check does not know the option {arg}"));
                }
                _ => {}
            }
        }
        if !arg.contains('=') {
            return Ok(&args[at..]);
        }
        options = false;
        changes_the_program(&arg)?;
    }
    Ok(&args[args.len()..])
}

/// Option letters of `set` that do not change how the shell reads the words
/// of a later command.
const SET_LETTERS: &str = "abefhmnptuvxBCEPT";

/// Option names of `set -o` with the same property.
const SET_NAMES: [&str; 17] = [
    "allexport",
    "braceexpand",
    "errexit",
    "errtrace",
    "functrace",
    "hashall",
    "monitor",
    "noclobber",
    "noexec",
    "noglob",
    "notify",
    "nounset",
    "onecmd",
    "physical",
    "pipefail",
    "verbose",
    "xtrace",
];

/// Refuse an option of `set` that the check does not know. Some options
/// change how the shell reads the words of a later command, so the command
/// that runs is not the command that the check read: `-k` (`keyword`) makes
/// an argument `NAME=VALUE` an assignment for that command, and `-H`
/// (`histexpand`) with `-o history` replaces a `!` word with words of an
/// earlier line. `posix` changes more rules. `-o` must be the last letter of
/// its word, and the next word is its name.
fn set_options(args: &[String]) -> Result<(), String> {
    let unknown = |word: &str| {
        format!(
            "the check does not know the option {word}, and it can change how the shell reads a command"
        )
    };
    let mut words = args.iter();
    while let Some(word) = words.next() {
        let Some(letters) = word.strip_prefix(['-', '+']) else {
            break;
        };
        if letters.is_empty() || letters == "-" {
            break;
        }
        for (at, letter) in letters.char_indices() {
            if letter == 'o' && at + 1 == letters.len() {
                if let Some(name) = words.next().filter(|n| !SET_NAMES.contains(&n.as_str())) {
                    return Err(unknown(name));
                }
            } else if !SET_LETTERS.contains(letter) {
                return Err(unknown(word));
            }
        }
    }
    Ok(())
}

/// Option names of `shopt` that do not change how the shell reads the words
/// of a later command.
const SHOPT_NAMES: [&str; 11] = [
    "checkwinsize",
    "dotglob",
    "extglob",
    "failglob",
    "globasciiranges",
    "globstar",
    "inherit_errexit",
    "lastpipe",
    "nocaseglob",
    "nocasematch",
    "nullglob",
];

/// Refuse a word of `shopt` that the check does not know. `-o` gives the
/// option names of `set` (`history`, `histexpand`, `keyword`), and a name
/// such as `expand_aliases` changes how the shell reads a command.
fn shopt_options(args: &[String]) -> Result<(), String> {
    for word in args {
        let known = match word.strip_prefix('-') {
            Some(letters) => letters.chars().all(|c| "supq".contains(c)),
            None => SHOPT_NAMES.contains(&word.as_str()),
        };
        if !known {
            return Err(format!(
                "the check does not know the word {word}, and it can change how the shell reads a command"
            ));
        }
    }
    Ok(())
}

/// Refuse the assignment `NAME=VALUE` (or a bare `NAME`) when `NAME` can
/// change the program that runs or the code that it loads. The names are
/// compared without case:
///
/// - `IFS` and `PS4`, and every name that has `PATH`, `ENV`, `OPT`,
///   `COMMAND`, `PAGER`, `EDITOR`, `SHELL`, `PRELOAD`, `LIBRAR`, `STARTUP`
///   or `POSIX` (`PATH`, `BASH_ENV`, `ENV`, `PERL5OPT`, `GIT_SSH_COMMAND`,
///   `DYLD_INSERT_LIBRARIES`, `PYTHONSTARTUP`, `POSIXLY_CORRECT`);
/// - every name that starts with `LD_`, `DYLD_`, `BASH`, `GIT_`, `PROMPT`,
///   `PYTHON`, `PERL`, `NODE_`, `RUBY` or `LESS`.
///
/// This list is not complete. An allowed program can read another variable.
fn changes_the_program(assignment: &str) -> Result<(), String> {
    let name = assignment.split(['=', '[']).next().unwrap_or_default();
    let name = name.trim_end_matches('+');
    let upper = name.to_ascii_uppercase();
    let has = [
        "PATH", "ENV", "OPT", "COMMAND", "PAGER", "EDITOR", "SHELL", "PRELOAD", "LIBRAR",
        "STARTUP", "POSIX",
    ];
    let starts = [
        "LD_", "DYLD_", "BASH", "GIT_", "PROMPT", "PYTHON", "PERL", "NODE_", "RUBY", "LESS",
    ];
    if matches!(upper.as_str(), "IFS" | "PS4")
        || has.iter().any(|h| upper.contains(h))
        || starts.iter().any(|s| upper.starts_with(s))
    {
        return Err(format!(
            "the assignment of {name} can change the program that runs"
        ));
    }
    Ok(())
}

/// Refuse an interpreter call whose script the check cannot see: an option
/// or `eval` as the first word (`-c`, `-e`, `-p`, `--eval`), a `$` in it,
/// no script file (the script comes from the input, for example a pipe),
/// or a script that can be the input (see `script_is_a_file`). Only `-V`,
/// `--version`, `-h` and `--help` alone are allowed as options.
fn interpreter_script(args: &[&str]) -> Result<(), String> {
    let Some(first) = args.first().map(|a| unquote(a)) else {
        return Err("with no script file, it reads its script from the input".to_string());
    };
    if args.len() == 1 && matches!(first.as_str(), "-V" | "--version" | "-h" | "--help") {
        return Ok(());
    }
    if first.starts_with('-') || first.contains('$') || matches!(first.as_str(), "eval" | "inspect")
    {
        return Err(format!("the first word {first} can give an inline script"));
    }
    script_is_a_file(&first)
}

/// Refuse a script that can be the input: each path below `/dev` and `/proc`, and a path with the
/// names of the input there (`dev/fd`, `proc/self`, `stdin`, a number) at any place, because the
/// check does not know the working directory or the links. A directory of the project with the name
/// `dev` passes. The names are compared without case.
fn script_is_a_file(script: &str) -> Result<(), String> {
    let lower = script.to_ascii_lowercase();
    let parts = lower.split('/').filter(|c| !matches!(*c, "" | "."));
    let parts: Vec<&str> = parts.collect();
    // The path without `..`.
    let mut plain = Vec::new();
    for part in &parts {
        if *part == ".." {
            plain.pop();
        } else {
            plain.push(*part);
        }
    }
    let is_number = |name: &str| name.bytes().all(|b| b.is_ascii_digit());
    let is_input = |path: &[&str]| {
        path.last().is_some_and(|c| *c == "stdin" || is_number(c))
            || path.windows(2).any(|pair| match pair[0] {
                "dev" => matches!(pair[1], "fd" | "pts" | "console" | "tty"),
                "proc" => matches!(pair[1], "self" | "thread-self") || is_number(pair[1]),
                _ => false,
            })
    };
    let is_device = script.starts_with('/') && matches!(plain.first(), Some(&("dev" | "proc")));
    if is_device || is_input(&parts) || is_input(&plain) {
        return Err(format!("the script {script} can be the input"));
    }
    Ok(())
}

/// Subcommands of `deno` and `bun` that run the one script after them.
const RUNTIME_RUN: [&str; 2] = ["run", "serve"];

/// Subcommands of `deno` and `bun` that work on the files of the project.
const RUNTIME_FILES: [&str; 10] = [
    "test", "bench", "check", "fmt", "lint", "info", "doc", "build", "compile", "task",
];

/// Subcommands of `deno` and `bun` that take packages.
const RUNTIME_PACKAGES: [&str; 5] = ["add", "install", "remove", "outdated", "update"];

/// Options of `deno` and `bun` that give no script and do not take the next word as a value.
const RUNTIME_OPTIONS: [&str; 10] = [
    "-A", "-q", "--quiet", "--silent", "--watch", "--hot", "--smol", "--check", "--frozen", "--dev",
];

/// Refuse a call of `deno` or `bun` whose script the check cannot see. `interpreter_script`
/// has checked the first word. It is a script when it has a `.` or a `/`, and a subcommand
/// otherwise. A subcommand and an option must be known, and a script must be a file, not a URL
/// or a package.
fn runtime_script(args: &[&str]) -> Result<(), String> {
    let file = |word: &str| {
        let lower = word.to_ascii_lowercase();
        let other = [
            "data:", "blob:", "file:", "http:", "https:", "npm:", "jsr:", "node:",
        ];
        if other.iter().any(|scheme| lower.starts_with(scheme)) {
            return Err(format!("the script {word} is not a file"));
        }
        if word.contains('$') {
            return Err(format!("the check does not know the script {word}"));
        }
        script_is_a_file(word)
    };
    let words: Vec<String> = args.iter().map(|a| unquote(a)).collect();
    let first = words[0].as_str();
    // `--version` or `--help` alone: `interpreter_script` refuses each other option.
    if first.starts_with('-') {
        return Ok(());
    }
    if first.contains(['.', '/', ':']) {
        return file(first);
    }
    let runs = RUNTIME_RUN.contains(&first);
    let packages = RUNTIME_PACKAGES.contains(&first);
    if !runs && !packages && !RUNTIME_FILES.contains(&first) {
        return Err(format!("the check does not know the subcommand {first}"));
    }
    for word in &words[1..] {
        if word.starts_with('-') {
            let name = word.split('=').next().unwrap_or_default();
            let groups = ["--allow-", "--deny-", "--no-"];
            if !RUNTIME_OPTIONS.contains(&name) && !groups.iter().any(|g| name.starts_with(g)) {
                return Err(format!("the check does not know the option {word}"));
            }
            continue;
        }
        if !packages {
            file(word)?;
        }
        if runs {
            // The other words are for the script.
            return Ok(());
        }
    }
    if runs {
        return Err(format!("{first} has no script file"));
    }
    Ok(())
}

/// Replace each run of whitespace with one space (issue #517).
fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// True on a system whose file systems usually ignore the case of a name.
const FOLDS_NAMES: bool = cfg!(any(target_vendor = "apple", windows));

/// `path` with one spelling for all names that such a file system can see as equal: the case,
/// the Unicode normal form and characters that print nothing do not count.
fn fold_names(path: &Path) -> PathBuf {
    let nfd = icu_normalizer::DecomposingNormalizer::new_nfd();
    let text = path.to_string_lossy().to_uppercase().to_lowercase();
    let mut folded = nfd.normalize(&text).into_owned();
    folded.retain(
        |c| !matches!(c, '\u{200c}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{206a}'..='\u{206f}' | '\u{feff}'),
    );
    PathBuf::from(folded)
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

    /// Set the allow-list of commands that the agent can run. See
    /// [`SecurityPolicy::allowed_commands`].
    pub fn with_allowed_commands(mut self, commands: Vec<String>) -> Self {
        self.policy.allowed_commands = commands;
        self
    }

    /// Set the allow-list to [`SecurityPolicy::READ_ONLY_COMMANDS`].
    pub fn with_read_only_commands(mut self) -> Self {
        self.policy.allowed_commands = SecurityPolicy::READ_ONLY_COMMANDS
            .map(String::from)
            .to_vec();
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
    /// `true` turns the allow-list check off. Use it only in a sandbox.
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

/// Request for user approval.
///
/// `Debug` does not print the arguments, because they can hold a secret. An approver reads
/// the field [`arguments`](Self::arguments).
#[derive(Clone, Serialize, Deserialize)]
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

/// The text that replaces tool arguments in `Debug` output.
const HIDDEN_ARGUMENTS: &str = "[REDACTED]";

impl std::fmt::Debug for ApprovalRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApprovalRequest")
            .field("tool_name", &self.tool_name)
            .field("arguments", &HIDDEN_ARGUMENTS)
            .field("description", &self.description)
            .field("risks", &self.risks)
            .finish()
    }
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

/// User's response to an approval request.
///
/// `Debug` does not print the changed arguments, because they can hold a secret.
#[derive(Clone, Serialize, Deserialize)]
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

impl std::fmt::Debug for ApprovalResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Approved => f.write_str("Approved"),
            Self::Denied { reason } => f.debug_struct("Denied").field("reason", reason).finish(),
            Self::ApprovedWithModifications { .. } => f
                .debug_struct("ApprovedWithModifications")
                .field("modifications", &HIDDEN_ARGUMENTS)
                .finish(),
            Self::AlwaysApprove => f.write_str("AlwaysApprove"),
            Self::AlwaysDeny => f.write_str("AlwaysDeny"),
        }
    }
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

    #[test]
    fn debug_of_the_approval_types_hides_the_arguments() {
        let arguments = serde_json::json!({"token": "canary-text"});
        let request = ApprovalRequest::new("deploy", arguments.clone(), "Deploy it")
            .with_risks(vec!["cost".into()]);
        assert_eq!(
            format!("{request:?}"),
            "ApprovalRequest { tool_name: \"deploy\", arguments: \"[REDACTED]\", \
             description: \"Deploy it\", risks: [\"cost\"] }"
        );
        let changed = ApprovalResponse::ApprovedWithModifications {
            modifications: arguments,
        };
        let denied = ApprovalResponse::Denied {
            reason: Some("no".into()),
        };
        for (response, text) in [
            (ApprovalResponse::Approved, "Approved"),
            (denied, "Denied { reason: Some(\"no\") }"),
            (
                changed,
                "ApprovedWithModifications { modifications: \"[REDACTED]\" }",
            ),
            (ApprovalResponse::AlwaysApprove, "AlwaysApprove"),
            (ApprovalResponse::AlwaysDeny, "AlwaysDeny"),
        ] {
            assert_eq!(format!("{response:?}"), text);
        }
    }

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
    fn fold_names_gives_one_spelling() {
        let fold = |s: &str| fold_names(Path::new(s));
        for (a, b) in [
            ("/A/Later/x", "/a/later/X"),
            ("/a/caf\u{e9}", "/a/CAFE\u{301}"),
            ("/a/.s\u{200c}sh", "/a/.ssh"),
            ("/a/.\u{17f}sh", "/a/.SSH"),
        ] {
            assert_eq!(fold(a), fold(b), "{a} {b}");
        }
        assert_ne!(fold("/a/later"), fold("/a/late"));
        assert!(!fold("/a/later2").starts_with(fold("/a/later")));
    }

    /// The blocked directory does not exist yet, so the disk does not give its name.
    #[test]
    fn a_blocked_path_that_does_not_exist_yet_ignores_the_case_of_the_system() {
        let dir = tempdir().unwrap();
        let policy = SecurityPolicy::builder()
            .with_working_directory(dir.path().to_path_buf())
            .with_allowed_paths(vec![dir.path().to_path_buf()])
            .with_blocked_paths(vec![PathBuf::from("later")])
            .build();
        assert!(policy.check_path(Path::new("later/x")).is_err());
        assert!(policy.check_path(Path::new("later2/x")).is_ok());
        for other in ["LATER/x", "Later"] {
            let allowed = policy.check_path(Path::new(other)).is_ok();
            assert_eq!(allowed, !FOLDS_NAMES, "{other}");
        }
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
            "test -d \"$dir\"",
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

    /// Every name that the tests below put in the list. Each one is listed,
    /// so a refusal comes from the hidden-command rules, not from the list.
    const LISTED: &[&str] = &[
        "eval",
        "source",
        ".",
        "xargs",
        "trap",
        "alias",
        "hash",
        "enable",
        "fc",
        "compgen",
        "complete",
        "bind",
        "coproc",
        "sh",
        "bash",
        "zsh",
        "dash",
        "busybox",
        "BASH",
        "awk",
        "gawk",
        "sed",
        "if",
        "while",
        "until",
        "for",
        "case",
        "function",
        "sudo",
        "nice",
        "timeout",
        "ssh",
        "python3",
        "python3.12",
        "perl",
        "ruby",
        "node",
        "nodejs",
        "php",
        "osascript",
        "deno",
        "luajit",
        "find",
        "command",
        "builtin",
        "exec",
        "env",
        "time",
        "nohup",
        "export",
        "declare",
        "local",
        "readonly",
        "typeset",
        "getopts",
        "wait",
        "echo",
        "ls",
        "cat",
        "touch",
        "printf",
        "true",
    ];

    fn listed() -> SecurityPolicy {
        SecurityPolicy::builder()
            .with_allowed_commands(LISTED.iter().map(|c| c.to_string()).collect())
            .build()
    }

    /// Each case passed before #1587 when its words were in the list: an
    /// allowed word ran a command that the check never saw.
    #[test]
    fn check_command_refuses_a_listed_word_that_hides_a_command() {
        let policy = listed();
        for (command, word) in [
            ("eval touch x", "eval"),
            ("source f", "source"),
            (". f", "."),
            ("echo x; . f", "."),
            ("xargs touch", "xargs"),
            ("cat f | xargs touch", "xargs"),
            ("trap 'touch x' EXIT", "trap"),
            ("alias ls=touch", "alias"),
            ("hash -p /tmp/x ls", "hash"),
            ("enable -f x.so ls", "enable"),
            ("fc -s", "fc"),
            ("compgen -C touch x", "compgen"),
            ("complete -C touch ls", "complete"),
            ("bind -x x", "bind"),
            ("coproc touch x", "coproc"),
            ("sh -c 'touch x'", "sh"),
            ("bash f", "bash"),
            ("BASH f", "BASH"),
            ("cat f | sh", "sh"),
            ("cat f | zsh", "zsh"),
            ("dash", "dash"),
            ("busybox sh", "busybox"),
            ("awk 'BEGIN{system}'", "awk"),
            ("gawk x", "gawk"),
            ("sed s/x/y/e f", "sed"),
            ("if touch x; then echo; fi", "if"),
            ("while touch x; do echo; done", "while"),
            ("until touch x; do echo; done", "until"),
            ("for x in a; do echo; done", "for"),
            ("case x in a", "case"),
            ("function ls", "function"),
            ("sudo touch x", "sudo"),
            ("nice -n 5 touch x", "nice"),
            ("timeout 5 touch x", "timeout"),
            ("ssh host touch x", "ssh"),
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m.starts_with(&format!("Command '{word}' is not allowed: "))),
                "{command:?}: {err:?}"
            );
        }
    }

    #[test]
    fn check_command_refuses_an_interpreter_with_an_inline_script() {
        let policy = listed();
        for (command, word) in [
            ("python3 -c x", "python3"),
            ("python3 '-c' x", "python3"),
            ("python3 -Ic x", "python3"),
            ("python3", "python3"),
            ("cat f | python3", "python3"),
            ("python3 -", "python3"),
            ("python3 /dev/stdin", "python3"),
            ("python3 ../../dev/fd/0", "python3"),
            ("python3 /proc/self/fd/0", "python3"),
            ("python3 $X", "python3"),
            ("python3.12 -c x", "python3.12"),
            ("python3.12 -V x", "python3.12"),
            ("perl -e x", "perl"),
            ("perl -ne x f", "perl"),
            ("ruby -e x", "ruby"),
            ("node -e x", "node"),
            ("node -p x", "node"),
            ("nodejs --eval x", "nodejs"),
            ("php -r x", "php"),
            ("osascript -e x", "osascript"),
            ("deno eval x", "deno"),
            ("luajit -e x", "luajit"),
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m.starts_with(&format!("Command '{word}' is not allowed: "))),
                "{command:?}: {err:?}"
            );
        }
        for command in [
            "python3 script.py -c x",
            "python3.12 -V",
            "python3 --version",
            "perl -h",
            "node --help",
            "ruby tools/x.rb",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// Only a path that can be the input is refused, not each directory with the name `dev`.
    #[test]
    fn check_command_tells_a_device_from_a_directory_of_the_project() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(["deno", "bun", "node"].map(String::from).to_vec())
            .build();
        for script in [
            "/dev/stdin",
            "//dev//stdin",
            "/./dev/./stdin",
            "/DEV/stdin",
            "/Dev/FD/0",
            "/usr/../dev/stdin",
            "/dev/../dev/stdin",
            "/dev/shm/x.js",
            "/proc/self/fd/0",
            "/proc/1/fd/0",
            "/proc/thread-self/fd/0",
            "/tmp/../proc/x",
            "dev/stdin",
            "./dev/fd/0",
            "../../dev/fd/0",
            "../../dev/stdin",
            "../dev/shm/../stdin",
            "bin/../dev/tty",
            "../proc/self/fd/0",
            "'/dev/stdin'",
            "stdin",
            "fd/0",
            "0",
        ] {
            for command in ["node", "bun run", "deno run -A"] {
                let command = format!("{command} {script}");
                assert!(policy.check_command(&command).is_err(), "{command}");
            }
        }
        for command in [
            "bun run dev",
            "deno task dev",
            "node src/dev/server.js",
            "node dev/server.js",
            "node ../dev/server.js",
            "node ./dev",
            "node /home/me/dev/app.js",
            "node src/proc/main.js",
            "node src/fd/open.js",
            "node src/dev/tty.js",
            "node src/stdin.js",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// A subcommand of a runtime does not hide its script (#1688).
    #[test]
    fn check_command_reads_the_subcommand_of_a_runtime() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(["deno", "bun", "node"].map(String::from).to_vec())
            .build();
        for command in [
            "deno run -",
            "deno run -A -",
            "deno run",
            "deno run --ext ts -",
            "deno run /dev/stdin",
            "deno run $SCRIPT",
            "deno run DATA:text/javascript,x",
            "deno https://example.com/x.ts",
            "deno data:text/javascript,x",
            "deno test data:text/javascript,x",
            "deno repl",
            "deno task --eval x",
            "bun run -e x",
            "bun exec x",
            "bun x pkg",
            "bun add --global pkg",
            "node inspect -e x",
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m.contains("' is not allowed: ")),
                "{command:?}: {err:?}"
            );
        }
        for command in [
            "deno --version",
            "deno main.ts - x",
            "deno run --allow-read=. --no-prompt -A main.ts - data:x",
            "deno test --allow-read tests/a.ts tests/b.ts",
            "deno fmt",
            "deno add npm:chalk",
            "bun ./main.ts",
            "bun run build:prod",
            "bun install",
            "bun test --watch",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    #[test]
    fn check_command_refuses_find_that_runs_a_command() {
        let policy = listed();
        for command in [
            "find . -exec touch {} ;",
            "find . -name x -execdir touch {} +",
            "find . -ok touch {} ;",
            "find . -okdir touch {} ;",
            "find . '-exec' touch {} ;",
            "find . -exe\\c touch {} ;",
            "find . $X",
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m.starts_with("Command 'find' is not allowed: ")),
                "{command:?}: {err:?}"
            );
        }
        assert!(policy.check_command("find . -name '*.rs' -type f").is_ok());
    }

    /// A wrapper runs the next command. That command must be allowed too.
    #[test]
    fn check_command_checks_the_command_that_a_wrapper_runs() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(
                [
                    "command", "builtin", "exec", "env", "time", "nohup", "echo", "eval",
                ]
                .map(String::from)
                .to_vec(),
            )
            .build();
        for command in [
            "command touch x",
            "command -p touch x",
            "command -- touch x",
            "builtin touch x",
            "exec touch x",
            "exec -c touch x",
            "env touch x",
            "env -i A=1 touch x",
            "env -- touch x",
            "time touch x",
            "time -p touch x",
            "nohup touch x",
            "command command touch x",
            "env echo x; nohup touch x",
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m == "Command 'touch' is not in the allowed list"),
                "{command:?}: {err:?}"
            );
        }
        for (command, word, reason) in [
            (
                "command eval touch x",
                "eval",
                "it runs its arguments as a command",
            ),
            (
                "exec -a ls touch x",
                "exec",
                "the check does not know the option -a",
            ),
            (
                "exec '-a' ls touch x",
                "exec",
                "the check does not know the option -a",
            ),
            (
                "env -u ls touch x",
                "env",
                "the check does not know the option -u",
            ),
            (
                "env -S 'touch x'",
                "env",
                "the check does not know the option -S",
            ),
            (
                "env --split-string=x",
                "env",
                "the check does not know the option --split-string=x",
            ),
            (
                "env PATH=. echo",
                "env",
                "the assignment of PATH can change the program that runs",
            ),
            (
                "env 'LD_PRELOAD=x' echo",
                "env",
                "the assignment of LD_PRELOAD can change the program that runs",
            ),
            (
                "env A=$B echo",
                "env",
                "a word with $ can make an option or an assignment at run time",
            ),
            (
                "nohup --help",
                "nohup",
                "the check does not know the option --help",
            ),
            (
                "time -v echo",
                "time",
                "the check does not know the option -v",
            ),
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if *m == format!("Command '{word}' is not allowed: {reason}")),
                "{command:?}: {err:?}"
            );
        }
        for command in [
            "command echo x",
            "command -v echo",
            "builtin echo x",
            "exec echo x",
            "exec -l echo x",
            "exec",
            "env",
            "env -i A=1 B=2 echo x",
            "env - echo x",
            "time",
            "time -p echo x",
            "nohup echo x",
            "command",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
        assert!(matches!(
            policy.check_command("command 'echo' x"),
            Err(AgentError::CommandNotAllowed(m)) if m == "Command ''echo'' is not a plain command name"
        ));
    }

    #[test]
    fn check_command_refuses_an_assignment_that_changes_the_program() {
        let policy = listed();
        for (command, word, name) in [
            ("export PATH=.", "export", "PATH"),
            ("export PATH=.; ls", "export", "PATH"),
            ("export 'PATH'=.", "export", "PATH"),
            ("export PATH+=:.", "export", "PATH"),
            ("declare -x BASH_ENV=f", "declare", "BASH_ENV"),
            ("export ENV=f", "export", "ENV"),
            ("export IFS=x", "export", "IFS"),
            ("export PROMPT_COMMAND=x", "export", "PROMPT_COMMAND"),
            ("export PS4=x", "export", "PS4"),
            ("export SHELLOPTS=x", "export", "SHELLOPTS"),
            ("export LD_PRELOAD=x", "export", "LD_PRELOAD"),
            (
                "export DYLD_INSERT_LIBRARIES=x",
                "export",
                "DYLD_INSERT_LIBRARIES",
            ),
            ("export GIT_SSH_COMMAND=x", "export", "GIT_SSH_COMMAND"),
            ("export PAGER=x", "export", "PAGER"),
            ("export PYTHONSTARTUP=x", "export", "PYTHONSTARTUP"),
            ("local PERL5OPT=x", "local", "PERL5OPT"),
            ("readonly NODE_OPTIONS=x", "readonly", "NODE_OPTIONS"),
            ("typeset -x path=x", "typeset", "path"),
        ] {
            let err = policy.check_command(command).unwrap_err();
            let reason = format!("the assignment of {name} can change the program that runs");
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if *m == format!("Command '{word}' is not allowed: {reason}")),
                "{command:?}: {err:?}"
            );
        }
        for command in ["export A=1 $X", "export $X", "declare -x A=$B"] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(_)),
                "{command:?}: {err:?}"
            );
        }
        for command in [
            "export A=1",
            "declare -x y",
            "export -p",
            "declare -p",
            "local a=b",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// `getopts` and `wait -p` set a variable by name, so a subscript in
    /// the name is evaluated as arithmetic (#1587).
    #[test]
    fn check_command_refuses_getopts_and_wait_with_a_variable() {
        for command in ["getopts a 'a[x]'", "wait -p 'a[x]'", "wait -fp x"] {
            refused(&["getopts", "wait"], command);
        }
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["wait".into()])
            .build();
        assert!(policy.check_command("wait").is_ok());
        assert!(policy.check_command("wait -n").is_ok());
    }

    #[test]
    fn read_only_commands_are_a_preset_that_the_caller_sets() {
        assert!(SecurityPolicy::default().allowed_commands.is_empty());
        let policy = SecurityPolicy::builder().with_read_only_commands().build();
        assert_eq!(
            policy.allowed_commands,
            SecurityPolicy::READ_ONLY_COMMANDS
                .map(String::from)
                .to_vec()
        );
        for name in SecurityPolicy::READ_ONLY_COMMANDS {
            assert!(policy.check_command(&format!("{name} x")).is_ok(), "{name}");
        }
        let err = policy.check_command("touch x").unwrap_err();
        assert!(
            matches!(&err, AgentError::CommandNotAllowed(m) if m == "Command 'touch' is not in the allowed list"),
            "{err:?}"
        );
    }

    /// The shell changes these words after the check, so the words that
    /// the command gets differ from the words that the check read (#1621).
    #[test]
    fn check_command_refuses_a_word_that_the_shell_changes_for_a_command_that_reads_it() {
        let policy = listed();
        for (command, name, word) in [
            // Brace expansion.
            ("find . {-exec,touch} x {} +", "find", "{-exec,touch}"),
            ("python3 {-c,x}", "python3", "{-c,x}"),
            ("perl {-e,x}", "perl", "{-e,x}"),
            ("env {A=1,touch} ls", "env", "{A=1,touch}"),
            ("export {QA,PA}TH=.", "export", "{QA,PA}TH=."),
            ("declare -x {QA,PA}TH=.", "declare", "{QA,PA}TH=."),
            ("command -\\p ls", "command", "-\\p"),
            // A lone `{}` of find has no use without `-exec`.
            ("find . -name x {}", "find", "{}"),
            ("find . -name x }", "find", "}"),
            // A quote or a backslash that joins words over a space.
            ("env A=\" ls \" touch x", "env", "A=\""),
            ("env A=\\ ls touch x", "env", "A=\\"),
            ("env A=' ls ' touch x", "env", "A='"),
            ("export A=\"x\"", "export", "A=\"x\""),
            ("exec -c\\ ls touch x", "exec", "-c\\"),
            ("time -p\\ ls touch x", "time", "-p\\"),
            // A backslash and a newline join two lines into one word.
            ("env A=\\\nls touch x", "env", "A=\\"),
            ("find . -name x \\\n-delete", "find", "\\"),
            // A glob can match a file name that is an option.
            ("find . -exe? touch x {} +", "find", "-exe?"),
            ("find . -ex[e]c touch x {} +", "find", "-ex[e]c"),
            ("find *", "find", "*"),
            ("python3 ?c x", "python3", "?c"),
            ("perl script.pl *", "perl", "*"),
            ("env A=* ls", "env", "A=*"),
            ("export *=x", "export", "*=x"),
            // A tilde.
            ("find ~ -name x", "find", "~"),
            ("env A=~ ls", "env", "A=~"),
            // A `$` after the first word of an interpreter.
            ("python3 script.py $X", "python3", "$X"),
            // A comment drops the words after it: the interpreter then reads
            // its script from the input.
            ("cat f | perl #x", "perl", "#x"),
            ("python3 #x", "python3", "#x"),
            ("find . #x", "find", "#x"),
        ] {
            let err = policy.check_command(command).unwrap_err();
            let reason = format!(
                "the shell can change the word {word} after the check, and {name} runs or inspects its arguments"
            );
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if *m == format!("Command '{name}' is not allowed: {reason}")),
                "{command:?}: {err:?}"
            );
        }
        // A wrapper passes the words of the command that it runs to the
        // check of that command.
        let err = policy.check_command("env A=1 find . -exe?").unwrap_err();
        assert!(
            matches!(&err, AgentError::CommandNotAllowed(m) if m.starts_with("Command 'find' is not allowed: the shell can change the word -exe? ")),
            "{err:?}"
        );
        // ANSI-C quoting and locale quoting are refused before, by the rule
        // for a `$` that is not a plain variable.
        for command in ["find . $'-exec'", "python3 $\"-c\" x", "env A=$'x' ls"] {
            assert!(
                matches!(policy.check_command(command), Err(AgentError::CommandNotAllowed(m)) if m.starts_with("Shell expansion in ")),
                "{command}"
            );
        }
    }

    /// A word fully inside one pair of single quotes is literal, and the
    /// words of a command that does not read its arguments are not checked.
    #[test]
    fn check_command_allows_a_literal_word_and_the_words_of_a_plain_command() {
        let policy = listed();
        for command in [
            "find . -name '*.rs'",
            "find . -name '*.rs' -type f",
            "find . -name '{a,b}'",
            "find . -name ''",
            "python3 script.py 'a*'",
            "env 'A=1' ls",
            "export 'A=x'",
            "env A=1 ls *.rs",
            "command ls ~/x",
            "ls *.rs",
            "ls {a,b}",
            "cat ~/x",
            "cat \"a b\"",
            "echo a\\ b #c",
            "touch [ab]",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
        let plain = SecurityPolicy::builder().with_read_only_commands().build();
        for command in [
            "ls *.rs",
            "grep 'a b' f",
            "grep \"a b\" f",
            "cat ~/x",
            "head -n 1 f?",
            "tail [ab]",
            "wc -l {a,b}",
            "echo 'x' \"y\" z\\ w",
        ] {
            assert!(plain.check_command(command).is_ok(), "{command}");
        }
    }

    /// `set` and `shopt` are refused with an option that changes how the
    /// shell reads a later command, and with an option that the check does
    /// not know.
    #[test]
    fn check_command_refuses_set_and_shopt_options_that_change_how_the_shell_reads() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(
                ["set", "shopt", "ls", "builtin", "command"]
                    .map(String::from)
                    .to_vec(),
            )
            .build();
        for command in [
            "set -k",
            "set -k; ls PATH=.",
            "set -ek",
            "set -H",
            "set +H",
            "set -o keyword",
            "set -o history",
            "set -o histexpand",
            "set -o posix",
            "set -eo keyword",
            "set -e -o history",
            "set -oe pipefail",
            "set -o -k",
            "set '-k'",
            "set -\\k",
            "set -e $X",
            "set -- *",
            "builtin set -k",
            "command set -o history",
            "shopt -o history",
            "shopt -so history",
            "shopt -s expand_aliases",
            "shopt -s sourcepath",
            "shopt -s unknown_name",
            "shopt -x nullglob",
        ] {
            let result = policy.check_command(command);
            let refused = matches!(result, Err(AgentError::CommandNotAllowed(_)));
            assert!(refused, "{command}");
        }
        for command in [
            "set -e",
            "set -euo pipefail",
            "set -eux",
            "set +e",
            "set -o errexit -o nounset",
            "set -o",
            "set",
            "set -- a b",
            "set - a",
            "set a -k",
            "shopt -s nullglob",
            "shopt -s globstar dotglob",
            "shopt -u nullglob",
            "shopt -q extglob",
            "shopt -p",
            "shopt",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// `time` and `env` read their options only at the start. The check
    /// takes the same word as the command name as they do.
    #[test]
    fn check_command_reads_the_options_of_time_and_env_as_they_do() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(["time", "env", "ls"].map(String::from).to_vec())
            .build();
        for (command, name) in [
            ("env A=1 -- ls", "--"),
            ("env A=1 - ls", "-"),
            ("env A=1 -i ls", "-i"),
            ("env -- -i ls", "-i"),
            ("env -- A=1 -- ls", "--"),
            ("env - - ls", "-"),
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if *m == format!("Command '{name}' is not in the allowed list")),
                "{command:?}: {err:?}"
            );
        }
        for (command, option) in [
            ("time -- ls", "--"),
            ("time -p -- ls", "--"),
            ("time -p -p ls", "-p"),
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if *m == format!("Command 'time' is not allowed: the check does not know the option {option}")),
                "{command:?}: {err:?}"
            );
        }
        for command in [
            "time ls",
            "time -p ls",
            "env ls",
            "env -i ls",
            "env - ls",
            "env -i -- A=1 ls",
            "env -- ls",
            "env A=1 B=2 ls -l",
            "env --ignore-environment A=1 ls",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// `POSIXLY_CORRECT` starts the POSIX mode of the shell, which changes
    /// how it reads a command.
    /// `jobs -x` runs its arguments as a command (#1626).
    #[test]
    fn check_command_refuses_jobs_with_the_option_that_runs_a_command() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["jobs".to_string(), "ls".to_string()])
            .build();
        for command in [
            "jobs -x touch x",
            "jobs -x ls",
            "jobs -lx touch x",
            "jobs '-x' touch x",
            "jobs -\\x touch x",
            "jobs -{x,l} touch x",
            "jobs $X touch x",
            "ls; jobs -x touch x",
        ] {
            let result = policy.check_command(command);
            let refused = matches!(result, Err(AgentError::CommandNotAllowed(_)));
            assert!(refused, "{command}");
        }
        for command in ["jobs", "jobs -l", "jobs -p", "jobs -r -s", "jobs -n; ls"] {
            policy.check_command(command).expect(command);
        }
    }

    #[test]
    fn check_command_refuses_an_assignment_that_starts_posix_mode() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(
                ["export", "declare", "env", "ls"]
                    .map(String::from)
                    .to_vec(),
            )
            .build();
        for command in [
            "export POSIXLY_CORRECT=1",
            "export POSIXLY_CORRECT",
            "declare -x POSIXLY_CORRECT=1",
            "env POSIXLY_CORRECT=1 ls",
        ] {
            assert!(
                matches!(
                    policy.check_command(command),
                    Err(AgentError::CommandNotAllowed(m)) if m.contains("POSIXLY_CORRECT")
                ),
                "{command}"
            );
        }
    }

    /// The names of the builtins that evaluate a variable, and the commands
    /// that run them, for the tests of #1705.
    const EVALUATORS: &[&str] = &[
        "printf", "test", "wait", "command", "builtin", "env", "time", "echo", "ls",
    ];

    /// Brace expansion, a glob, a tilde or a `$` can make an option of
    /// `printf`, `test` or `wait` after the check, which reads the words as
    /// they are written (#1705).
    #[test]
    fn check_command_refuses_an_option_that_the_shell_makes() {
        for command in [
            // Brace expansion.
            "printf {-v,PATH} .; ls",
            "printf {-v,x} '%b' 'a[' 1 ']'",
            "printf {-v,\"x\"} 1",
            "printf {\"-v\",x} 1",
            "printf -{v,} x 1",
            "printf {--,-v} x 1",
            "test {-v,x}",
            "test {-v,\"$x\"}",
            "test 1 {-eq,} 1",
            "test x -{a,} y",
            "test x y{,} {-o,} z",
            "wait {-p,x}",
            "wait -n {-p,x}",
            // A glob can match a file whose name is an option.
            "printf * x 1",
            "printf ?v x 1",
            "printf [-]v x 1",
            "printf -[v] x 1",
            "test * x",
            "test x ?eq y",
            "wait -? x",
            // A tilde.
            "printf ~ x",
            // A variable in an option.
            "printf -$X x 1",
            "printf -\"$X\" x 1",
            "printf -${X} x 1",
            "test x -$op y",
            "test x -\"$op\" y",
            "wait $X",
            "wait -\"$X\" x",
            "wait -n \"$X\"",
            // A wrapper runs the builtin.
            "command printf {-v,x} 1",
            "builtin printf {-v,x} 1",
            "env printf {-v,x} 1",
            "time printf {-v,x} 1",
            "command test {-v,x}",
            "builtin wait {-p,x}",
            // `[` and `[[` are not plain command names.
            "[ -v x ]",
            "[[ -v x ]]",
            "command [ {-v,x} ]",
        ] {
            refused(EVALUATORS, command);
        }
    }

    /// The usual forms of `printf`, `test` and `wait` still pass (#1705).
    #[test]
    fn check_command_allows_the_usual_forms_of_printf_test_and_wait() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(EVALUATORS.iter().map(|c| c.to_string()).collect())
            .build();
        for command in [
            "printf '%s\\n' a b",
            "printf \"%s\\n\" a",
            "printf \"%s %s\\n\" a b",
            "printf \"Hello, %s\\n\" \"$USER\"",
            "printf '%d' 5",
            "printf -- '%s' $x",
            "printf -- {-v,x}",
            "printf \"a$X\"",
            "printf 'x' *",
            "printf '%s\\n' *.rs",
            "printf %s {a,b}",
            "printf a{-v,x}",
            "printf '%s\\n' ~",
            "printf ./* x",
            "printf '%s' x | ls",
            "command printf '%s' x",
            "test -f a",
            "test a = b",
            "test -d \"$dir\"",
            "test -f \"$file\"",
            "test -n \"$X\"",
            "test -z \"${X}\"",
            "test -f a{,b}",
            "test -f ./*.rs",
            "test -e x.{a,b}",
            "test x = \"$b\"",
            "test ! -f a",
            "wait",
            "wait -n",
            "wait 123",
            "wait %1",
            "wait -f 1",
            "wait -- 1",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// The escape check reads the command with the quotes removed too: a
    /// quote between the backslash and the digit hides the escape from a
    /// check of the text, but the shell removes it (#1705).
    #[test]
    fn check_command_refuses_an_escape_that_quotes_split() {
        let policy = SecurityPolicy::builder()
            .with_allowed_commands(vec!["printf".into(), "echo".into()])
            .build();
        for command in [
            "printf '%b\\n' '\\'044'\\'050",
            "printf '%b' \"\\\\\"044",
            "printf '%b' \\\\'0'44",
            "printf '%b' '\\'x24",
            "printf '%b' '\\'u0024",
            "printf '%b' '\\'U00000024",
            "echo -e '\\'\"0\"44",
        ] {
            assert!(
                matches!(policy.check_command(command), Err(AgentError::CommandNotAllowed(m)) if m.starts_with("A backslash escape")),
                "{command}"
            );
        }
        for command in [
            "printf '%s\\n' \"it's\" a",
            "echo \"a\\\\\" 'b'",
            "echo 'x\\n' 0",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// Quotes and backslashes do not hide a blocked pattern: the shell
    /// removes them before the command runs (#1705).
    #[test]
    fn a_word_can_make_an_option_only_where_the_shell_changes_it() {
        for word in ["{-v,x}", "?v", "-[v]", "-$X", "-\"$X\"", "$X", "\"$X\""] {
            assert!(can_make_option(word), "{word}");
        }
        for word in ["abc", "a{b}", "'{-v}'", "\\{-v,x}", "a$X"] {
            assert!(!can_make_option(word), "{word}");
        }
    }

    #[test]
    fn quotes_and_backslashes_do_not_avoid_a_blocked_pattern() {
        let policy = SecurityPolicy {
            allow_all_commands: true,
            blocked_commands: vec!["mkfs".into(), "chmod 777 /".into()],
            ..Default::default()
        };
        for command in [
            "m''kfs x",
            "mk\\fs x",
            "\"mkfs\" x",
            "chmod 7'7'7 /",
            "chmod 777 '/'",
            "chmod \\777 /",
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m.starts_with("Command contains blocked pattern")),
                "{command:?}: {err:?}"
            );
        }
        assert!(policy.check_command("chmod 777 ./x").is_ok());
    }

    /// The names that the tests of the shell words list.
    const SHELL_WORDS: &[&str] = &[
        "printf", "echo", "git", "grep", "test", "wait", "history", "command", "builtin", "env",
        "time", "ls",
    ];

    fn word_policy() -> SecurityPolicy {
        SecurityPolicy::builder()
            .with_allowed_commands(SHELL_WORDS.iter().map(|c| c.to_string()).collect())
            .build()
    }

    /// A backslash that quotes a quote is not in the word that the shell
    /// gives, so it cannot start an escape.
    #[test]
    fn check_command_allows_an_escaped_quote_before_a_letter_or_a_digit() {
        let policy = word_policy();
        for command in [
            r#"git commit -m "bump to \"1.0\"""#,
            r#"echo "say \"x\" y""#,
            r#"grep -rn "\"x" src"#,
            r#"grep -rn "\"u8\"" src"#,
            r#"git commit -m "fix: \"u\" and \"U\" keys""#,
            r#"echo "\"x24\"""#,
            r#"echo \"0"#,
            r#"echo \'1"#,
            r#"git commit -m 'it'\''s 2'"#,
            r#"echo "a\\" "b\"9""#,
            r#"printf '%s\n' "say \"x\"""#,
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// The shell joins a backslash in a word with the value of an expansion
    /// after it: an unset variable, a glob, brace expansion or a tilde. The
    /// check does not know that value, so it refuses the backslash (#1705).
    #[test]
    fn check_command_refuses_a_backslash_before_an_expansion() {
        let policy = word_policy();
        for command in [
            r#"printf '%b' '\'${E}044"#,
            r#"printf '%b' '\'"$E"044"#,
            r#"printf '%b' '\'$E'0'44"#,
            r#"echo -e '\'${E}x24"#,
            r#"printf '%b' "\\"$E'u0024'"#,
            r#"printf '%b' \\$E'U00000024'"#,
            r#"printf '%b' x"\\${E}"050"#,
            r#"printf '%b' '\'*"#,
            r#"printf '%b' '\'?44"#,
            r#"printf '%b' '\'[0]44"#,
            r#"printf '%b' {\\,a}044"#,
            r#"printf '%b' {a,\\}044"#,
            r#"printf '%b' \\{0,1}44"#,
            r#"printf '%b' '\'~"#,
            r#"echo ok # '\'044"#,
        ] {
            assert!(
                matches!(policy.check_command(command), Err(AgentError::CommandNotAllowed(m)) if m.starts_with("A backslash escape")),
                "{command}"
            );
        }
        // A backslash before a plain character, or a variable without a
        // backslash in front of it, passes.
        for command in [
            r#"echo "$E\\n""#,
            r#"printf '%s\n' "$HOME"/x"#,
            r#"echo '\'a$E"#,
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// A sequence of letters in brace expansion can give a backslash or a
    /// backtick, which the check does not see in the text (#1705).
    #[test]
    fn check_command_refuses_a_brace_sequence_that_gives_a_backslash() {
        let policy = word_policy();
        for command in [
            "echo {Z..a}touch{Z..a}",
            "printf '%b' {A..z}044",
            "echo {a..Z}",
            "echo x{Y..b..2}y",
        ] {
            let err = policy.check_command(command).unwrap_err();
            assert!(
                matches!(&err, AgentError::CommandNotAllowed(m) if m.starts_with("Brace expansion")),
                "{command}: {err:?}"
            );
        }
        for command in ["echo {a..z}", "echo {A..Z}", "echo {1..10}", "echo {a,Z}"] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// `test` reads an operator at each place, also after `!` (#1705).
    #[test]
    fn check_command_refuses_a_test_operator_after_not() {
        for command in [
            "test ! ! $op x",
            "test ! x $op y",
            "test ! 1 $op 2",
            "test ! ! \"$op\" x",
            "test ! x \"$op\" y",
            "test ! \"$op\" x",
            "test ! 1 -\"$op\" 2",
            "test ! ! ! \"$op\" x",
            "command test ! ! $op x",
            "env test ! x \"$op\" y",
            // An unquoted variable can split into more words, and each one
            // can be an operator.
            "test -d $dir",
            "test -n $X",
            "test -f x$X",
            "test \"$a\" = $b",
        ] {
            refused(SHELL_WORDS, command);
        }
    }

    /// `test` gives a word after a unary operator, or around a binary
    /// operator, as an operand. The shell can change such a word, but it
    /// stays one operand (#1705).
    #[test]
    fn check_command_allows_a_test_operand_that_the_shell_changes() {
        let policy = word_policy();
        for command in [
            "test -d ~",
            "test -e ~/x",
            "test ~",
            "test ~ -ef x",
            "test -f -\"$X\"",
            "test ! -f \"$X\"",
            "test ! -e ~/x",
            "test \"$a\" != \"$b\"",
            "test ! \"$a\" = \"$b\"",
            "test -f ~/x && ls",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// `history -a`, `-n`, `-r` and `-w` read or write a file (#1705).
    #[test]
    fn check_command_refuses_history_that_reads_or_writes_a_file() {
        for command in [
            "history -w \"$x\"",
            "history -w",
            "history -w x",
            "history -a",
            "history -n",
            "history -r x",
            "history -cw",
            "history -s x -w y",
            "history '-w' x",
            "history -\\w x",
            "history {-w,x}",
            "history -? x",
            "history $X",
            "history -d 1 $X",
            "history -x",
            "command history -w x",
            "ls; history -r",
        ] {
            refused(SHELL_WORDS, command);
        }
        let policy = word_policy();
        for command in [
            "history",
            "history 20",
            "history -c",
            "history -s ok",
            "history -d 5",
            "history -p x",
            "history -- 5",
        ] {
            assert!(policy.check_command(command).is_ok(), "{command}");
        }
    }

    /// A long command or a deep chain of wrappers is refused, so the check
    /// ends soon and uses little stack (#1705).
    #[test]
    fn check_command_refuses_a_command_above_the_limits() {
        let policy = word_policy();
        let deep = format!("{}ls", "command ".repeat(100_000));
        let err = policy.check_command(&deep).unwrap_err();
        assert!(matches!(err, AgentError::CommandNotAllowed(_)), "{err:?}");
        let nested = format!("{}ls", "command ".repeat(40));
        let err = policy.check_command(&nested).unwrap_err();
        assert!(
            matches!(&err, AgentError::CommandNotAllowed(m) if m.contains("wrapper")),
            "{err:?}"
        );
        let long = format!("echo {}", "a".repeat(70_000));
        let err = policy.check_command(&long).unwrap_err();
        assert!(
            matches!(&err, AgentError::CommandNotAllowed(m) if m.contains("bytes")),
            "{err:?}"
        );
        assert!(policy
            .check_command(&format!("{}ls", "command ".repeat(16)))
            .is_ok());
        assert!(policy
            .check_command(&format!("echo {}", "a".repeat(60_000)))
            .is_ok());
    }

    /// The words of `shell_words`, with `<c>` for a pattern, `<$>` for a
    /// variable and `<"$>` for a quoted variable.
    fn rendered(text: &str, comments: bool) -> Vec<Vec<String>> {
        shell_words(text, comments)
            .iter()
            .map(|command| {
                command
                    .iter()
                    .map(|word| {
                        word.iter()
                            .map(|piece| match piece {
                                Piece::Char(c) => c.to_string(),
                                Piece::Pattern(c) => format!("<{c}>"),
                                Piece::Variable { quoted: false } => "<$>".to_string(),
                                Piece::Variable { quoted: true } => "<\"$>".to_string(),
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn shell_words_reads_quotes_and_expansions_as_the_shell_does() {
        for (text, comments, words) in [
            ("a  b\tc", true, vec![vec!["a", "b", "c"]]),
            (
                "a;b&c|d\ne(f)g<h>i",
                true,
                vec![
                    vec!["a"],
                    vec!["b"],
                    vec!["c"],
                    vec!["d"],
                    vec!["e"],
                    vec!["f"],
                    vec!["g"],
                    vec!["h"],
                    vec!["i"],
                ],
            ),
            (";; a ;", true, vec![vec!["a"]]),
            (
                "'a b' \"c d\" '' \"\"",
                true,
                vec![vec!["a b", "c d", "", ""]],
            ),
            ("a\\ b \\'c \\\\", true, vec![vec!["a b", "'c", "\\"]]),
            ("a\\\nb c\\", true, vec![vec!["ab", "c"]]),
            (
                "\"\\$ \\` \\\" \\\\ \\x \\\n.\"",
                true,
                vec![vec!["$ ` \" \\ \\x ."]],
            ),
            (
                "$X ${X} $1 $? \"$X\" \"${X}x\" $ \"$\" $'a' ${X",
                true,
                vec![vec![
                    "<$>", "<$>", "<$>", "<$>", "<\"$>", "<\"$>x", "$", "$", "$a", "<$>",
                ]],
            ),
            (
                "* ? [a] ~ ~/x a~",
                true,
                vec![vec!["<*>", "<?>", "<[>a]", "<~>", "<~>/x", "a<~>"]],
            ),
            (
                "{a,b} a,b } {a{b,c}} x",
                true,
                vec![vec!["<{>a<,>b<}>", "a,b", "}", "<{>a<{>b<,>c<}><}>", "x"]],
            ),
            ("a #b c\nd", true, vec![vec!["a"], vec!["d"]]),
            ("a #b c\nd", false, vec![vec!["a", "#b", "c"], vec!["d"]]),
            ("a#b ''#c", true, vec![vec!["a#b", "#c"]]),
            ("'open", true, vec![vec!["open"]]),
            ("\"open $X", true, vec![vec!["open <\"$>"]]),
        ] {
            let expected: Vec<Vec<String>> = words
                .iter()
                .map(|command| command.iter().map(|w| w.to_string()).collect())
                .collect();
            assert_eq!(rendered(text, comments), expected, "{text:?}");
        }
        assert!(shell_words("", true).is_empty());
        assert!(shell_words("# only a comment", true).is_empty());
    }

    #[test]
    fn variable_end_finds_the_end_of_each_form() {
        let chars: Vec<char> = "${AB}c".chars().collect();
        assert_eq!(variable_end(&chars, 1), Some(5));
        let chars: Vec<char> = "$AB_1-".chars().collect();
        assert_eq!(variable_end(&chars, 1), Some(5));
        let chars: Vec<char> = "$12".chars().collect();
        assert_eq!(variable_end(&chars, 1), Some(2));
        let chars: Vec<char> = "${AB".chars().collect();
        assert_eq!(variable_end(&chars, 1), Some(4));
        for text in ["$", "$'", "$ ", "$\""] {
            let chars: Vec<char> = text.chars().collect();
            assert_eq!(variable_end(&chars, 1), None, "{text:?}");
        }
    }

    fn word(text: &str) -> Vec<Piece> {
        shell_words(&format!("x {text}"), true)[0][1].clone()
    }

    #[test]
    fn may_give_matches_the_text_that_the_shell_can_give() {
        for (text, gives) in [
            ("-v", true),
            ("x", false),
            ("\"$X\"", true),
            ("-\"$X\"", true),
            ("a\"$X\"", false),
            ("\"$X\"/x", false),
            ("x$X", true),
            ("*", true),
            ("./*", false),
            ("?v", true),
            ("[-]v", true),
            ("a[-]v", false),
            ("~", true),
            ("~-v", true),
            ("~/x", false),
            ("{-v,x}", true),
            ("a{-v,x}", false),
            ("{a,b}-v", true),
            ("{a,b}x", false),
            ("{x", true),
            ("-\"$X\"\"$X\"v", true),
            ("-\"$X\"\"$X\"q", false),
        ] {
            assert_eq!(may_give(&word(text), &["-v"]), gives, "{text}");
        }
        let long = "\"$X\"a".repeat(10_000);
        assert!(!may_give(&word(&long), &["-v", "-eq"]));
        assert!(matches_pattern(&[None, Some('q'), None], "-eq"));
        assert!(!matches_pattern(&[Some('a')], ""));
        assert!(!matches_pattern(&[Some('a'), Some('b')], "a"));
        assert!(matches_pattern(&[], ""));
        assert!(!matches_pattern(&[], "a"));
    }

    fn words(text: &str) -> Vec<Vec<Piece>> {
        shell_words(text, true).remove(0)
    }

    #[test]
    fn test_reads_an_operator_at_the_places_of_bash() {
        for (args, reads) in [
            ("", false),
            ("\"$X\"", false),
            ("-f \"$X\"", false),
            ("\"$X\" x", true),
            ("x \"$X\" y", true),
            ("\"$X\" = ~", false),
            ("! \"$X\" x", true),
            ("! -f \"$X\"", false),
            ("! x \"$X\" y", true),
            ("! \"$X\" = y", false),
            ("\"$X\" x y z", true),
            ("x -f y z", false),
            ("\"$X\" -f y \"$X\"", true),
            ("-f x -a -f y", true),
            ("-f x = -f y", false),
            ("-d $X", true),
            ("-f ./*", false),
            ("* x", true),
        ] {
            let words = words(&format!("test {args}"));
            assert_eq!(test_reads_a_refused_operator(&words[1..]), reads, "{args}");
        }
    }

    #[test]
    fn history_uses_a_file_with_the_options_that_read_or_write_one() {
        for (args, uses) in [
            ("", false),
            ("-c", false),
            ("-d 5", false),
            ("-ps x y", false),
            ("--", false),
            ("-", false),
            ("x -w", true),
            ("-w", true),
            ("-a", true),
            ("-cn", true),
            ("-r", true),
            ("-x", true),
            ("\"$X\"", true),
            ("~", true),
        ] {
            let words = words(&format!("history {args}"));
            assert_eq!(history_uses_a_file(&words[1..]), uses, "{args}");
        }
    }

    #[test]
    fn reads_a_file_or_an_operator_looks_past_the_wrappers() {
        for (command, refused) in [
            ("history -w", true),
            ("command history -w", true),
            ("env A=1 -i history -w", true),
            ("time -p test ! x \"$X\" y", true),
            ("command", false),
            ("command -v", false),
            ("ls -w", false),
            ("\"$X\" -w", false),
            ("test -f x", false),
            ("history", false),
        ] {
            assert_eq!(
                reads_a_file_or_an_operator(&words(command)).is_some(),
                refused,
                "{command}"
            );
        }
        assert_eq!(known(&word("a'b'")), Some("ab".to_string()));
        assert_eq!(known(&word("a*")), None);
    }

    #[test]
    fn the_escape_and_sequence_checks_read_the_words() {
        for (command, escape) in [
            ("printf '\\'${E}0", true),
            ("echo \\\\x", true),
            ("echo '\\'*", true),
            ("echo {\\\\,a}0", true),
            ("echo \\\"0", false),
            ("echo '\\'a$E", false),
            ("echo x # '\\'1", true),
        ] {
            assert_eq!(builds_an_escape(command), escape, "{command}");
        }
        for (command, sequence) in [
            ("echo {Z..a}", true),
            ("echo {a..Z}", true),
            ("echo {A..z}x", true),
            ("echo {a..z}", false),
            ("echo {A..Z}", false),
            ("echo {1..9}", false),
            ("echo {Z,a}", false),
            ("echo {Z..1}", false),
            ("echo {1..a}", false),
        ] {
            assert_eq!(
                sequence_gives_a_metacharacter(command),
                sequence,
                "{command}"
            );
        }
    }
}
