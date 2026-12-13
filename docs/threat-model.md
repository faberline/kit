# Threat model

This page covers the agent tools, the HTTP client, the MCP code and secret handling in this repository. It names the code that enforces each control. It also lists the gaps that the code has today. It is a review aid, not a promise: a control applies only where the named code path runs.

## 1. Agent bash tool

### Assets

- The host shell and the files it can reach.
- Output the model reads back, which can hold secrets from the host.

### Threats

- Command injection from model output. The shell runs `/bin/bash -c` on the whole command string.
- A command that runs forever.
- A command with very large output.
- A path escape through the working directory.

### Controls (code path)

- `SecurityPolicy::check_command` in `crates/agent/src/security.rs` runs before each command of `BashTool` and `StreamingBashTool` (`crates/agent/src/tools/bash.rs`). A refused command does not start a shell (#595).
- `check_command` is an allow-list. The default policy is deny by default: `SecurityPolicy::default` allows no command. The caller sets the list with `SecurityPolicyBuilder::with_allowed_commands`. `SecurityPolicy::READ_ONLY_COMMANDS` is a small preset of read-only commands (`cat`, `echo`, `grep`, `head`, `ls`, `pwd`, `tail`, `wc`); set it with `SecurityPolicyBuilder::with_read_only_commands`. `allow_all_commands` and `SecurityPolicy::permissive()` are the explicit opt-out: they turn the check off.
- A command whose text has a blocked pattern is refused, also when the policy allows all commands. The match ignores case, and each run of whitespace counts as one space (#517). The check reads the text as written and the text without quotes and backslashes, which the shell removes, so `m''kfs` matches `mkfs` (#1705). It is a match of the text, not of the command that runs: the shell can still build a blocked pattern from a variable, brace expansion or a glob (`m${E}kfs`, `m{k,}fs`). A blocked pattern is not a security boundary; the allow-list is.
- Unless the policy allows all commands, `check_command` refuses a command longer than 65,536 bytes, and a command with more than 32 wrapper commands nested in each other (`command command ... ls`). The check of a wrapper calls itself for the command that it runs, so a deeper chain used much stack and time (#1705).
- Unless the policy allows all commands, `check_command` splits the command on `;`, `&`, `|` and newline, and the first word of each part must be allowed. Command substitution (`$(`, backtick) and redirection (`<`, `>`) are refused (#517). Parentheses are refused too, because `ls () ( cat x ); ls` defines a shell function with the name of an allowed command (#1282).
- Unless the policy allows all commands, `check_command` refuses every `$` that is not a plain `$NAME` or `${NAME}`. It refuses `${x:=...}`, `${x-y}`, `$'...'`, `$"..."`, `$[...]`, `$((...))`, `$1`, `$?` and `$$`. It refuses `[` in a word that has a `$`. This closes an arithmetic subscript that holds a literal `$(`. It does not close a `$(` that the command builds at run time, which the next two rules close (#1445, #1557).
- Unless the policy allows all commands, `check_command` refuses a backslash followed by `x`, `u`, `U` or a digit, in any word. `printf` and `echo -e` use these escapes (`\x24`, `$`, `\044`) to build `$`, `(`, `)` or a backtick at run time, which the text check cannot see (#1557). The check reads the text as written, also in a comment, and each word as the shell reads it: it removes the quotes and backslashes as the shell does, because a quote between the backslash and the digit (`'\'044`) hides the escape from the text (#1705). In a word, a backslash before an expansion is refused too, because the check does not know the text of the expansion: an unset variable (`'\'${E}044`), a glob (`'\'*` can match a file `\044`), brace expansion (`{\\,a}044` gives `\044`) and a tilde. A backslash that quotes a quote is not in the word, so `git commit -m "bump to \"1.0\""` and `grep -rn "\"x" src` pass.
- Unless the policy allows all commands, `check_command` refuses brace expansion of a sequence of letters that passes the characters between `Z` and `a` (`{Z..a}`, `{a..Z}`). The shell gives `[`, `\`, `]`, `^`, `_` and a backtick from it without quotes, so it can build an escape or a command substitution that the text check cannot see (#1705).
- Unless the policy allows all commands, `check_command` refuses the builtins that evaluate the value of a variable as arithmetic, because a subscript such as `a[$(cmd)]` runs `cmd` (#1557). It looks at the first word of each part, also after a wrapper (`builtin`, `command`, `env`, `time`, `nohup`, `nice`, `xargs`, `timeout`), and ignores quotes and backslashes. The rule covers:
  - `let`.
  - `read`, `mapfile`, `readarray` and `unset`, which use a variable name.
  - `declare`, `typeset`, `local`, `export` and `readonly` with an option that has `i`, `a`, `A` or `n`, or an option that starts with `$`.
  - `printf` with an option that has `v` (`printf -v x` and `printf -v 'a[x]'`), or a first word that starts with `$`.
  - `test` with `-v`, `-R`, `-eq`, `-ne`, `-lt`, `-le`, `-gt`, `-ge`, `-a` or `-o`.
  - The check reads these words as they are written, but the shell can change a word into an option after the check (#1705). So `printf` and `wait` are refused when an option or the first operand has brace expansion, a glob, a tilde or a `$` with no text, or only text that starts with `-` or `+`, in front of it: `printf {-v,x} ...`, `printf ?v x` (a file with the name `-v`), `printf -$X x`, `wait {-p,x}`, `wait $X`. A literal text in front keeps the word from being an option, so `printf '%s\n' *.rs` and `printf "%s %s\n" a b` pass.
  - `test` is refused when the shell can make a word into one of its operators above at a place where `test` reads an operator (#1705). The check reads the words as the shell does and follows the rules of bash for the number of words: with 2 words the first is the operator, with 3 words the second, with 4 words after `!` the third, and between `(` and `)` the second. Other 4 words are an expression, where each word is at an operator place. The other words are operands, so `test -d ~`, `test -e ~/x`, `test -f "$file"`, `test "$a" = "$b"` and `test ! -f "$x"` pass, and `test ! x "$op" y` and `test ! ! $op x` are refused. With 5 words or more each word is at an operator place. An unquoted variable can split into more words or none, and a glob or brace expansion can make more words, so then each word is at an operator place too, and a word with an unquoted variable can be any word: `test -d $dir` is refused, and `test -d "$dir"` and `test -f ./*.rs` pass.
  - `((`, `[`, `[[` and `$((` are refused by the other rules.
  - The rules follow bash 5. Bash 3.2 has fewer of these builtins and options (no `test -v`, `test -R`, `wait -p`, `mapfile` or `declare -n`), so a form that bash 3.2 does not evaluate can be refused too.
- Unless the policy allows all commands, `check_command` refuses `history` with an option that reads or writes a file (`-a`, `-n`, `-r`, `-w`), with an option letter other than `c`, `d`, `p` and `s`, and with a word whose text the shell can change, because it can become such an option (`history $X`, `history -d 1 $X`). `history -s x; history -w f` writes the history to the file `f` (#1705).
- Unless the policy allows all commands, `check_command` refuses a character that is not printable ASCII (other than tab and newline), splits words only on space and tab, and requires each first word to be a plain command name without `/` (#587). So a quote, a backslash, a `$`, a glob or a brace in a command word (`'r'm`, `r\m`, `$X`, `${X}`) refuses the command. Subshells, groups, command substitution, process substitution and here-documents are refused by the rules above, so a command inside them never runs.
- Unless the policy allows all commands, `check_command` checks the command that a listed command runs (#1587):
  - `command`, `builtin`, `exec`, `env`, `time` and `nohup` run the next word. The check skips their known options, and the command that they run must pass the same check. An option that the check does not know is refused, because it can take the next word as its value (`exec -a ls touch x` runs `touch`).
  - These names are refused also when they are in the list: `eval`, `source`, `.`, `xargs`, `trap`, `alias`, `hash`, `enable`, `fc`, `compgen`, `complete`, `bind`, `coproc`, `busybox`, `toybox`, the shells (`sh`, `bash`, `zsh`, `dash`, `ksh`, `fish`, `csh`, ...), `awk` and `sed`, the shell reserved words (`if`, `while`, `for`, `case`, `function`, ...), and programs that run a program from their arguments (`sudo`, `nice`, `timeout`, `ssh`, `setsid`, `strace`, ...). A shell is refused in every form, so `sh -c`, `bash file` and a pipe to a shell are refused. The names are compared without case, so `SH` is refused too.
  - An interpreter (`python`, `perl`, `ruby`, `node`, `php`, `lua`, `osascript`, ...) is refused with an option or `eval` as its first word (`-c`, `-e`, `--eval`), with no script file (its input, for example a pipe, is the script), and with a script that can be the input (`/dev/stdin`, each path below `/dev` and `/proc`). A directory of the project with the name `dev` passes (#1690).
  - `deno` and `bun` get a check of their subcommand too (#1688). Only the subcommands and the options that the check knows pass, and the script must be a file, not a URL or a package. `inspect` as the first word of an interpreter (`node inspect`) is refused.
  - `find` is refused with `-exec`, `-execdir`, `-ok` or `-okdir`.
  - The `declare` family (`declare`, `typeset`, `local`, `export`, `readonly`) and `env` are refused with a `$` in a name or value, and with an assignment to a name that can change the program that runs: `IFS`, `PS4`, a name that has `PATH`, `ENV`, `OPT`, `COMMAND`, `PAGER`, `EDITOR`, `SHELL`, `PRELOAD`, `LIBRAR` or `STARTUP`, and a name that starts with `LD_`, `DYLD_`, `BASH`, `GIT_`, `PROMPT`, `PYTHON`, `PERL`, `NODE_`, `RUBY` or `LESS`.
  - `getopts` and `wait -p` are refused, because they set a variable by name, and a subscript in the name is evaluated as arithmetic.
  - `set` and `shopt` are refused with an option that the check does not know (#1624). Some options change how the shell reads a later command, so the command that runs is not the command that the check read: `set -k` (`keyword`) makes an argument `NAME=VALUE` an assignment for that command, history expansion (`-H`, `-o history`) replaces a `!` word with words of an earlier line, and `posix` and `expand_aliases` change more rules. `set` passes with the letters `abefhmnptuvxBCEPT` and with `-o` and one of `allexport`, `braceexpand`, `errexit`, `errtrace`, `functrace`, `hashall`, `monitor`, `noclobber`, `noexec`, `noglob`, `notify`, `nounset`, `onecmd`, `physical`, `pipefail`, `verbose`, `xtrace`. `shopt` passes with `-s`, `-u`, `-p`, `-q` and one of `checkwinsize`, `dotglob`, `extglob`, `failglob`, `globasciiranges`, `globstar`, `inherit_errexit`, `lastpipe`, `nocaseglob`, `nocasematch`, `nullglob`. An assignment to a name that has `POSIX` (`POSIXLY_CORRECT`) is refused for the same reason.
  - `jobs` is refused with `-x`, which runs its arguments as a command (#1626).
  - `time` and `env` read their options only at the start, and the check reads them in the same way (#1624). `time` takes `-p` once; another word that starts with `-`, also `--`, is refused. For `env`, `--`, `-` or the first assignment ends the options, and the next word without `=` is the command name, also when it starts with `-`.
  - `crates/agent/tests/it/bash_differential.rs` runs each generated command that the check allows in the real `/bin/bash`, with a `PATH` of stub programs, and fails when a program that the policy does not list starts. A second generator has each shell builtin and keyword in the policy. The test also asserts that the check refuses each targeted attack command, and that it allows each command of the fixed list `ordinary_commands.txt` (more than 300 commands, with commit messages that have escaped quotes) and the shell then starts only listed programs.
  - The check splits words on space and tab, but the shell changes a word before the command gets it. Brace expansion makes more words, a glob becomes the names of files (a file tool can make a file whose name is an option), a quote or a backslash joins words over a space or a newline, a tilde becomes a path, a `$` becomes a value, and a comment drops the words after it. So the wrappers above, the interpreters, `find` and the `declare` family are refused when one of their own words has `{`, `}`, `*`, `?`, `[`, `~`, `'`, `"`, `\`, `$` or `#` (#1621). A lone `{}` of `find` is refused too, because it has no use without `-exec`. A word that is fully inside one pair of single quotes is literal and passes, for example `find . -name '*.rs'`. The words of a command that a wrapper runs get the check of that command. The words of other commands, for example `ls *.rs` or `grep 'a b' f`, do not change. ANSI-C quoting (`$'...'`) and locale quoting (`$"..."`) are refused by the `$` rule above. History expansion is off in a shell that runs a command string, and `IFS` changes only the result of an expansion, which these rules refuse for these names.
- The timeout kills the child process, and `kill_on_drop` is set (issue #68). On Unix the shell leads its own process group, and the timeout kills the whole group, so a background child such as `sleep 30 &` ends too (#635).
- The tool returns soon after the shell exits (`EXIT_DRAIN`), also when a background process keeps the output pipes open (#623, #635).
- `SecurityPolicy::shell_timeout` caps the default time limit and the `timeout` argument from the model (#594).
- The shell starts with an empty environment plus the variables in `DEFAULT_INHERITED_ENV` (`PATH`, `HOME`, locale, `TERM`, `TMPDIR`), or the list from `BashTool::with_inherited_env`. A key in the host environment does not reach the command, so `echo $KEY` prints nothing (#591).
- The tool keeps at most `max_output_size` bytes of each output stream in memory. It reads and discards the rest, and cuts the kept output on a character boundary with `truncate_at_char_boundary` (#588).
- `bash` is in the default `approval_required` list. `Agent` and `ToolExecutor` do not run a tool in this list unless an `Approver` allows the call. With no approver they refuse it with `ApprovalRequired` (#590).

### Gaps

- The check knows a fixed set of programs that run another program. Other programs can do it through an option, a configuration file or a project file, for example `git` (aliases, hooks, `core.pager`), `make`, `cargo` (build scripts), `npm` (scripts), `rg --pre` and `tar --to-command`. An interpreter that is in the list runs any script file, also one that the agent wrote with a file tool. The check reads the path of a script and not the file system, so it does not follow a link. `bun run NAME` and `deno task NAME` run a script of the project file. Allow only commands that cannot run another program, or keep `write_file` and `edit_file` behind an approver.
- The check does not see the value of a variable or the names that a glob finds. A backslash escape that is fully inside them passes, for example `printf '%b' $X$Y` when `X` ends with a backslash and `Y` is `044`. The rules for the builtins that evaluate a variable keep a `$(` that such an escape builds from running (#1705).
- The list of variable names that the `declare` family and `env` refuse is not complete. An allowed program can read another variable to find a program or a configuration file, for example `HOME` or `XDG_CONFIG_HOME`.
- When the inherited `PATH` has `.` or an empty entry, a file in the working directory can take the name of an allowed command. When the shell gets no `PATH` from the host, the tool sets `PATH` to `/usr/bin:/bin` (#1624): the default `PATH` of some shell builds ends with `.`.
- With `allow_all_commands`, the blocked list is the only control. It is a deny list of text patterns: quoting (`rm -rf "/"`) or a variable avoids it. Use `allow_all_commands` only in a sandbox.
- The working directory is not a sandbox. A command can read or write any path that the host user can reach.
- The arithmetic rule is a list of builtin names. An allowed command that is not in the list but evaluates a variable value as arithmetic is not covered. A `$(` can also come from a file or from the environment that an allowed command reads. Allow only commands that do not do this.
- No issue for these gaps: they are limits of a text check, not defects. A real sandbox is out of scope for kit 1.0.
- When the shell exits before the time limit, a background child of the command keeps running. A process can also leave the group (`setsid`). Use a sandbox when this matters.

## 2. Agent file tools

### Assets

- Files in and around the working directory.
- Files outside it that the host user can read or write.

### Threats

- Path traversal with `..`.
- A symlink that points outside the allowed root.
- A write outside the work directory.
- A very large file read or written.

### Controls (code path)

- `SecurityPolicy::check_path` in `crates/agent/src/security.rs` runs in `ReadFileTool`, `WriteFileTool` and `EditFileTool` (`crates/agent/src/tools/file.rs`). It refuses any `..` component.
- `GlobTool` and `GrepTool` hold a `SecurityPolicy` (issue #518). The search root must pass `check_path`. The walk skips each entry that `check_path` refuses and does not descend into a refused directory. A symlink whose target is outside the allowed roots is not listed and not read. Their walk uses the bounded walker of `walk.rs`: at most 32 levels, at most 50000 entries, on a blocking thread. A walk that stops at a limit returns `"truncated": true`.
- The policy allows a path only under `allowed_paths`, unless `allow_all_paths` is set. `blocked_paths` refuses a listed directory in every case. A relative `allowed_paths` or `blocked_paths` entry is joined to `working_directory`, as a relative tool path is.
- `check_path` resolves symlinks in the path and in each allowed and blocked root before it compares them. For a path that does not exist yet, it resolves the nearest existing ancestor (issue #516). A blocked directory given through a symlink therefore blocks its real path, and a new file under a symlinked directory is checked against its real target. A symlink in the path that points to a missing target is read, and its target is checked too (#991). On macOS `/var` is `/private/var`, so the default policy blocks the system temp directory (`/var/folders/...`).
- An absolute path outside the working directory is refused unless `allow_absolute_paths` is set.
- The file tools open the path that `SecurityPolicy::checked_path` returns: a relative path joined to `working_directory`, where `check_path` checked it. The process current directory does not change which file is opened (issue #528).
- `max_file_bytes` limits reads and writes. The default is 1 MiB.
- `edit_file` and `read_file` check the file size with metadata before they read the file. `edit_file` refuses an empty `old_string` and computes the result size before it replaces text. `grep` skips each file above `max_file_bytes`, clamps `context` to 20 lines and stops at `max_file_bytes` of output with `truncated: true` (issue #589).
- `write_file` and `edit_file` are in the default `approval_required` list, so they run only when an `Approver` allows the call (#590).
- The file storage of sessions (`crates/agent/src/storage/file.rs`) takes a session id of 1 to 128 ASCII letters, digits, `-`, `_` or `.` that does not start with `.`. Other ids fail with `InvalidArguments`, so an id cannot name a file outside the directory (#595).
- `read_manifest`, `list_folder_summary` and `estimate_tokens` hold a `SecurityPolicy` and open the path that `checked_path` returns. Their walk (`crates/agent/src/tools/walk.rs`) does not follow a symlink, goes at most 32 levels down, visits at most 50000 entries and runs on a blocking thread. A walk that stops at a limit returns `"truncated": true` (#592).

### Gaps

- A hard link inside an allowed directory can name the data of a file outside it. Its path is inside, so the file tools read and write it. Someone who can make such a link can already read that file or write to the allowed directory (#1688).
- The file tools do not read `.gitignore`. `glob` and `grep` show a file that git ignores, such as `.env`. Put such a file outside `allowed_paths`, or its directory into `blocked_paths` (#1688).
- A symlink can change between the check and the open (time of check to time of use). The check does not hold the directory open. No issue: a fix needs `openat`-style access, which is out of scope for kit 1.0.

## 3. web_fetch tool

### Assets

- The internal network that the host can reach.
- The host's memory and time.

### Threats

- Server-side request forgery (SSRF) to a private or local address.
- A redirect to a host that the policy blocks.
- A very large response body.

### Controls (code path)

- `SecurityPolicy::check_url` in `crates/agent/src/security.rs` allows only the `http` and `https` schemes.
- The default allows no host. A host must be in `allowed_hosts`, or `allow_all_hosts` must be set.
- `WebFetchTool` (`crates/agent/src/tools/analysis.rs`) builds its client with `follow_redirects(false)`. It follows redirects itself, up to `MAX_REDIRECTS` (3), and it checks each hop with `check_url`. A blocked redirect target is returned as data and is not requested.
- The body is cut to the smaller of `max_fetch_bytes` and the tool's content limit. The client stops reading at that size, so a large page is not read into memory. The result has `truncated: true` and the content ends with `... [truncated]` (#716).
- Unless `allow_private_addresses` is set, `check_url` refuses an IP-literal host that is not public (loopback, private, link-local, unspecified, shared, broadcast, multicast, IETF protocol assignments `192.0.0.0/24`, benchmarking `198.18.0.0/15`, reserved `240.0.0.0/4`, deprecated site-local `fec0::/10`, the IPv4-mapped IPv6 forms, NAT64 `64:ff9b::/96`, Teredo `2001::/32` and 6to4 `2002::/16` with a non-public embedded IPv4 address, the local-use NAT64 prefix `64:ff9b:1::/48`, IPv6 IETF protocol assignments `2001::/23` and IPv6 documentation `2001:db8::/32`), also with `allow_all_hosts`. `WebFetchTool` then connects through a client with `HttpClientConfig::block_private_addresses`: its resolver drops these addresses, so a name in `allowed_hosts` that resolves (or is changed by DNS to resolve) to such an address is not fetched. That client uses no system proxy (#607).
- The issue clients (`crates/agent/src/integrations/`) and the sync adapters (`crates/agent/src/sync_adapter/`) check each id and path from the model before it goes into a URL path (`crates/agent/src/url_path.rs`). A GitHub or GitLab issue id must be a number, a Jira issue must be a key like `PROJ-12` or a number, and a branch or file path is encoded per segment with no empty, `.` or `..` segment. Other input fails with `InvalidArguments` before a request is sent (#593).
- These clients do not follow redirects, so a redirect does not take the token header to another host. A base URL must use `https`; `http` is allowed only for `localhost`, `127.0.0.1` and `::1`. Other base URLs fail with `ConfigError` (`token_client` in `crates/agent/src/llm/base_url.rs`, #595).

### Gaps

- `allow_all_hosts` removes the host name check. The address check stays.
- With `allow_private_addresses` set (and in `SecurityPolicy::permissive`), a fetch can reach loopback and private addresses.

## 4. HTTP client and LLM providers

### Assets

- The API keys for the LLM providers.
- The request and response data sent to each provider.

### Threats

- A plain `http://` base URL sends the key without encryption.
- A redirect sends the key to another host.
- A retry storm against a provider.
- A request that hangs.

### Controls (code path)

- `HttpClientConfig` in `crates/kit-http/src/client/config.rs` sets a total timeout of 30 seconds, a connect timeout of 10 seconds, and a maximum of 10 redirects.
- `RetryConfig` in the same file retries responses with status 429 and 5xx, with backoff. Retry is off by default. `HttpClient` and `RetryMiddleware` (`middleware.rs`) send a `POST` or `PATCH` request only once. `RetryMiddleware` retries an error only for a connection or timeout error (#603). `HttpClient` retries a timeout when `retry_on_timeout` is set and a connection error when `retry_on_connection_error` is set, only for a retry-safe method, with the same backoff and `max_retries` (#671).
- A `reqwest` error in `HttpError::Transport` has no URL (`without_url`), and `LoggingMiddleware` logs the URL without its query, fragment and user (`url_for_log`) and the category and the status of the error, not its text (#1680). A token in the query does not reach a log or an error text (#603).
- A URL with a port, no path and an `@` in its query prints as a whole as `[REDACTED]` after the scheme, because a part of a password can look like the port. The output then has no host.
- The app types `App`, `Middleware`, `RouteParameter` and `BackgroundTask` print the names of options and metadata, and the size of a JSON value (#1680).
- `sanitized_message` calls `sanitize_error_message`. It uses the redaction rules of kit-core `sanitize_error`: there is one implementation, in `crates/kit-core/src/error_utils.rs` (#1586). Only the rules for addresses and plain words differ: kit-http keeps public addresses, ports, the host of a MongoDB connection string and the bare words `username` and `password`. The test `crates/kit-http/tests/it/sanitize_parity_test.rs` sends one table of secrets through both functions. The time of both functions is linear in the length of the text.
- The next section says what these rules cover.
- `HttpClientConfig::read_timeout` is passed to `reqwest` and ends a silent read (#603).
- `HttpClient::send`, `send_stream`, `execute` and `execute_stream` refuse a request cookie with a bad name or value (`check_cookie`, RFC 6265) before they connect. This includes a `MiddlewareChain` whose last step calls `execute`. A value such as `x; admin=1` cannot add a cookie (#603).
- TLS uses `rustls` with the system roots. The workspace `Cargo.toml` enables `rustls-tls-native-roots` in `reqwest`. The crates do not use `native-tls`.
- `ClaudeProvider`, `OpenAIProvider` and `GeminiProvider` in `crates/agent/src/llm/` each take a base URL with `with_base_url`. The default base URL is the provider's `https` endpoint.
- The three providers call `check_base_url` (`crates/agent/src/llm/base_url.rs`) in `with_base_url` and refuse a non-`https` base URL, except for the loopback hosts `localhost`, `127.0.0.1` and `::1`.
- The provider clients are built with `follow_redirects(false)`, so a redirect response is returned as an error and the key header is not sent to another host.
- The kit-http types `Auth`, `ExtractedAuth`, `AuthMiddleware`, `Request`, `ExtractedRequest`, `Response`, the two `Cookie` types, the schema `Request` and `Response`, `NativeRequestHead`, `NativeResponseHead`, `HTTPException`, `HttpResponseBuilder`, `StreamingResponse`, `HttpClient` and `HttpClientConfig` have a manual `Debug` (`crates/kit-http/src/redact.rs`). A password, a token and a cookie value print as `[REDACTED]` (#602). A header prints its value only when it is in the list `PLAIN_HEADERS`; each other header value prints as `[REDACTED]`. A body, also in `RequestBody`, `ExtractedBody` and `MultipartField`, prints as its kind and its size, and a path parameter prints with its name only (#1678). A URL or a path that has the value of a path parameter prints without it, also in the events of `LoggingMiddleware` (#1692). Each value of a query and the user info and the fragment of a URL print as `[REDACTED]` too; the names of the query parameters stay (#1675). The `url` crate reads a URL before it prints, so the hidden parts are the parts that the client uses. A text that it does not read as an `http` or `https` URL or as a path prints as `[REDACTED]` (#1678).
- The place of a path parameter is known only in the request that `HttpClient` made from the `Request`. A middleware that makes a new one with `ExtractedRequest::new(method, url)` loses it, and the later log events and `Debug` outputs show the whole path. Change the fields of the request that the middleware gets instead. A path parameter in the host name is also in the `debug` events of `hyper` and `reqwest`, which kit does not control: do not put a secret there.
- With `follow_redirects` on, `HttpClient` follows a redirect only to the same origin (scheme, host and port), up to `max_redirects`. A redirect to another origin, or from `https` to `http`, is not followed: the caller gets the 3xx response, so a header such as `x-api-key` does not go to another host (#600).
- The `App` preflight validation (`crates/kit-http/src/app/validation.rs`) checks `uniqueItems` with a hash set of canonical values, compiles each `pattern` once for each call, and stops after `MAX_SCHEMA_ERRORS` (100) errors with a last "stopped after" line (#601).
- `HttpClientConfig::max_body_bytes` (16 MiB by default) limits a buffered response body. `from_reqwest_limited` in `crates/kit-http/src/client/response.rs` enforces it by the `Content-Length` header and while it reads chunks.
- `execute_stream` reads the error body of a non-2xx status with the same limit (issue #519). A longer body gives `response body exceeds limit of N bytes` as the message of `HttpError::Status`.
- The provider stream parsers keep at most `MAX_SSE_EVENT_BYTES` (16 MiB, the default `max_body_bytes`) of one SSE event (`SseFramer` in `crates/agent/src/llm/sse.rs`, issue #519). A longer event ends the stream with an error, and the stream reads no more bytes. The framer scans each byte for a separator about once, also when the bytes arrive in small chunks (#595).
- The Claude provider stops each token count of a response at `u32::MAX`, so a large count from the server does not overflow (#595).

### Scope of the error sanitizer

The sanitizer is a best-effort last line of defence. It reads an error text and removes the values that its rules find. It does not prove that a text is safe. Do not put a secret in an error text.

Guaranteed keys: `password`, `passwd`, `pwd`, `secret`, `token`, `api_key` (also `api-key` and `apikey`), `authorization`, `bearer`, `private_key`, `access_key`, `credential`, `cookie` (also `Set-Cookie`), `session_id` and `passphrase`. Each key can have a prefix, a plural `s` and a suffix, in snake, kebab or camelCase form. With a space in the name, `API key`, `access key`, `private key`, `secret key` and `session ID` are keys too.

Guaranteed forms:

- `key=value`, `key: value` and JSON or escaped JSON (`"key":"value"`), also with a quoted value that has spaces, a wrapper such as `Some("value")`, a JSON array or object, and an auth word (`key: Bearer value`).
- A value after white space for `bearer`, `token` and `api_key`.
- A command line option: `--key value`, `--key=value`, `--key 'value'`, `--key'value'`, an auth word after the option, and the two-item list forms `"--key", "value"` and `'--key' 'value'`.
- A PEM private key block, also without a key name. A block without its END line goes to the end of the text.
- The user info of a URL.

`crates/kit-core/src/error_utils.rs::sanitize_knows_each_key_in_each_form` and the tests next to it check the keys and forms. A form does not leave this list.

What stays in the text, by design:

- A value of digits only after a plural or suffixed token key with `=` or `:`, because it is a count: `tokens=98712345678` stays. After a command line option, digits stay only when the name tells a number of tokens, such as `--max-tokens 4096`.
- An option that ends in `-file`, `-path` or `-stdin`, and a placeholder such as `<PASSWORD>`.
- A value that starts with `--`, also in quotes, because it looks like the next option.
- A word after an option when a quote touches the option name and no quoted value follows (`unexpected '--password' found`).
- The names `key`, `session`, `access`, `public_key`, `primary_key`, `foreign_key` and `key_id` are not secret keys, and the tests check that their values stay.

Not covered:

- A key name that is not in the list, for example `pin=1234` or `API key provided: value`.
- A percent-encoded key or separator, such as `password%3Dvalue`.
- A separator other than `:`, `=` or the forms above, such as `"password" => "value"`.
- A value of more than one word without quotes. Only the first word goes, except for `cookie` and `passphrase`, and for `authorization` in an option.
- Shell quoting such as `$'a b'` or `'it'\''s'`. A part of the value stays.
- The options `-u user:password`, `--user` and `--basic-auth`.
- A key without a name, such as a GitHub token (`ghp_`), an `sk-` key or a JWT.

Also:

- An unquoted `cookie` or `passphrase` value goes to the end of the line.
- The word after an option in a sentence goes, because it looks like a value (`--password requires a value`).
- Compact JSON such as `{"a":1,"password":true,"b":2}` is redacted up to the next space, so the other fields go too.
- Run the function one time on a text. A second pass reads `[REDACTED]` as a value and can remove characters next to it.
- The time is linear in the length of the text. ASCII text is fast. 10 MB of text that is not ASCII takes about 8 to 10 s of processor time.

### Gaps

- The error sanitizer reads text, not JSON or a URL grammar. The user info of a URL goes to the last `@` before white space, so in JSON without spaces it can take other fields with it. A value without quotes ends at white space, also in the user info of a URL, so the text after the space stays. Encode a password in a URL, and do not depend on the sanitizer alone.
- The whole stream has no size limit, and the arguments of one streamed tool call can grow over many events. The idle timeout of each provider ends a silent stream, but not a slow one. A caller that needs a total bound must count the chunks.
- `kit_http::protocol::ProtocolLimits::max_body_bytes` is for the server and is only the source of the default.
- No issue for these gaps: a stream is open-ended by design.
- `HttpError::Status` keeps the text of the error response, so that the caller can read the reason, and `Debug` and `Display` print it. A server can put a secret in that text. `HttpError::sanitized_message` removes only the values that its rules find. The rest of the reply of the server stays, so this text is not safe for a log that other people read. For such a log, use `HttpError::category` and `HttpError::status`, as `LoggingMiddleware` does. The path of a URL also prints as it is, and can hold an id or a token.
- The value of the `user-agent` header prints, also in the `Debug` output of `HttpClientConfig`. Do not put a secret or personal data in it.
- kit-http has no server. `HostConfig::limits` (`ProtocolLimits`), `CORSMiddleware` and the `secure` and `http_only` fields of `Cookie` are data for a host outside this repo, and the crate does not enforce them. That host must apply the limits, must not send `Access-Control-Allow-Origin: *` together with credentials, and must set `Secure` and `HttpOnly` on a session cookie. `Cookie::new` keeps both flags off, because the same type is also a request cookie, where the flags have no meaning (#603).

## 5. MCP client and server

### Assets

- The local tools that the MCP server exposes.
- The messages that the client sends and receives.

### Threats

- A hostile server sends a huge or malformed message.
- A server answers a request with the wrong id, or floods the client with unrelated messages.
- A caller runs a server tool with no check of who the caller is.
- The transport has no encryption.

### Controls (code path)

- `McpClient` in `crates/agent-tools/src/mcp_client.rs` checks the `jsonrpc` version of each reply. An error reply becomes a `ToolError`.
- The client stops after 100 unrelated messages, or after 100,000 notifications, during one request (`too many unrelated messages`) and after too many result pages (`too many pages`).
- `McpClient` refuses one message larger than `MAX_MCP_MESSAGE_BYTES` (4 MiB) with a `ToolError`.
- The stdio transport (`crates/agent-tools/src/stdio.rs`) reads at most `MAX_MCP_MESSAGE_BYTES` of one line (`with_max_line_bytes` changes it). A longer line is an error before the rest is read, and every later `recv` gives the same error (issue #519).
- `McpServer` in `crates/agent-tools/src/mcp_server.rs` sends a fixed message for each handler error. `InvalidArguments`, `ValidationFailed` and `InvalidRequest` give `-32602` with `invalid params`. `ToolNotFound` gives `-32601` with the tool name of the request. Every other error gives `-32603` with `INTERNAL_ERROR_MESSAGE`. The error text of the handler stays on the server (#599, #785). A notification gets no reply.
- An error reply without an id ends the open request of `McpClient` with that error. A handler of `McpServer` that panics gives `-32603`, and the server goes on. After a line above the limit, `StdioTransport::send` gives the same error as `recv` (#1690).
- `McpClient` holds one lock from the send of a request to its response, so two tasks that share a client do not read each other's response (#599).
- `StdioTransport::send` and `recv` are cancel safe: a cancelled `recv` keeps the bytes it read, and the next `send` first writes the rest of a cancelled line. The line limit uses `saturating_add`. `serve_stdio` answers a line that is not JSON or not UTF-8 with a `-32700` error and goes on (#599).
- `McpBridgeTool` cuts a tool or parameter description to `MAX_BRIDGE_DESCRIPTION_BYTES` (4 KiB). A call output above `MAX_BRIDGE_OUTPUT_BYTES` (256 KiB) is a `ToolError`, and a longer error text is cut (#599).
- `McpTransport` is a trait with `send` and `recv`. The caller supplies the transport.
- `McpBridgeTool` (`crates/agent-tools/src/bridge.rs`) names each bridged tool `mcp__<server>__<tool>` and refuses a name outside `[A-Za-z0-9_-]`, a full name longer than 64 characters and a name listed twice. `AgentBuilder::build` refuses two tools with the same name. A server cannot take the name of a built-in tool such as `bash` (#596).
- `spawn_stdio_client` starts the server binary with an empty environment plus `DEFAULT_CHILD_ENV` (`PATH`, `HOME`, locale, `TERM`, `TMPDIR`), and sends its stderr to the null device. `spawn_stdio_command` takes a `Command`, so the caller sets the environment and stderr (#597).
- `McpClient::list_tools` stops at `MAX_MCP_TOOL_PAGES` (100) pages, `MAX_MCP_TOOLS` (1024) tools, `MAX_MCP_TOOL_BYTES` (64 KiB) for one tool entry and `MAX_MCP_TOOL_LIST_BYTES` (4 MiB) for all entries. It takes each page by value and does not copy it (#598).

### Gaps

- A call of `McpClient` has no time limit. Use `tokio::time::timeout` for a server that can hang. The client does not check the protocol version that the server selects.
- A transport that the caller supplies must bound its own reads. `McpClient` checks the size only after `recv` returns.
- The protocol layer has no authentication. `McpServer` runs any registered tool for any caller.
- `register` replaces an existing tool with the same name, without a warning.
- The transport encryption is the caller's job. No code in the crates sets it.

## 6. Secret handling

### Assets

- The API keys for the LLM providers.

### Threats

- A key appears in an error message, a log line or a `Debug` print.
- A key appears in a URL, where a proxy or a log can record it.

### Controls (code path)

- `redact` in `crates/agent/src/llm/claude.rs` replaces the key in the error text of a failed Claude request.
- `api_error` in `crates/agent/src/llm/openai.rs` replaces the key in the body of a failed OpenAI request. Its test `api_error_redacts_the_key` checks the replacement.
- `redact_key` in `crates/agent/src/llm/gemini.rs` replaces the key in the transport error and the error body. The Gemini key goes in the `x-goog-api-key` header, not in the URL. The test `crates/agent/tests/it/gemini_key_header.rs` checks the header.
- `ClaudeProvider`, `OpenAIProvider` and `GeminiProvider` do not derive `Debug`. A `{:?}` print of a provider cannot show `api_key`.
- The log events and span fields of `agent`, `agent-graph` and `kit-http` hold no error text. They hold names, ids, counts and the kind of an error (`AgentError::kind`, `HttpErrorCategory`) (#1680). The test `tests/log_canary.rs` of `agent`, `agent-graph`, `agent-tools` and `kit-http` checks it. The error that the caller gets has its full text.
- `ApprovalRequest` and `ApprovalResponse` do not print the tool arguments in `Debug` (#1680). An approver reads the field.

### Gaps

- The key is a `String`, not a type that clears its memory on drop.
- The types that carry a conversation print their content in `Debug`: `Message`, `ToolCall`, `ToolResult`, `StreamEvent`, `SessionState`, `ContextManager`, the request and response types of a provider, and the field `metadata` of `CompletionResponse` and `TraceRecord`. An event of `EventBus` and `GraphEvent` has the text of an error, and `PrintHandler` prints it to the terminal. kit does not log them. Do not put them in a log that other people read.
- The log has the names of tools, graph nodes, models and session files. The caller chooses them, and a model can ask for a tool with any name. Do not put a secret in a name.
- The redaction is a text replace. It works only when the error text holds the key as the same string.
- The `redact` in `claude.rs` covers the error body. The phase 4 review (#515) checked the other paths. Its findings, a handler error text in `McpServer` (#599) and the URL in kit-http errors and logs (#603), are fixed.
- The key is sent as a header value, for example `Bearer` in `openai.rs`. A header value is not in a URL. Do not add it to a URL or a log.

## 7. Columnar reader (frame)

### Assets

- The memory of the process that reads a `CCLF` file with `read_columnar`, `load_columnar` or `DataFrame::from_columnar_bytes`.

### Threats

- A header claims many rows. The reader builds one 32-byte `Value` for each row, but a null column needs 1 bit of input for a row and a bool column needs 2 bits. A 125 MB file with 10^9 rows made the reader allocate about 32 GB (#1101).

### Controls (code path)

- `read_columnar` in `crates/frame/src/frame/io/binary.rs` refuses a row count above 2^26 (about 67 million) before it reads a column. `write_columnar` refuses the same count, so a file that the writer makes can be read.
- `read_block` reads only the bytes that the input holds, so a long name, bitmap or string length cannot make a large allocation (#675).

### Gaps

- A file with 2^26 rows and many columns still builds `ncols * 2^26` values. The caller must limit the size of the input file.

## Review

Reviewed on 2026-12-09, after an independent security review of `agent`, `agent-tools` and `kit-http` (phase 4 of #515). Each high finding of the review is fixed: #587 (command check and Unicode whitespace), #588 (bash output in memory) and #589 (`edit_file`, `read_file` and `grep` sizes). Each medium and low finding has an open issue, named in the gaps above.
