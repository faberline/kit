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

- `SecurityPolicy::check_command` in `crates/agent/src/security.rs` runs before every shell command (`BashTool` in `crates/agent/src/tools/bash.rs`).
- The default policy is deny by default: `SecurityPolicy::default` allows no command. `SecurityPolicy::permissive()` is the explicit opt-out.
- A blocked pattern is refused in every case. The match ignores case, and each run of whitespace counts as one space (#517).
- Unless the policy allows all commands, `check_command` splits the command on `;`, `&`, `|` and newline, and the first word of each part must be allowed. Command substitution (`$(`, backtick) and redirection (`<`, `>`) are refused (#517).
- The timeout kills the child process, and `kill_on_drop` is set (issue #68).
- Output is cut to `max_output_size` on a character boundary with `truncate_at_char_boundary`.
- `bash` is in the default `approval_required` list.

### Gaps

- An allowed command can run another command through its arguments, for example `find -exec`, `xargs`, `env` or `sh -c`. Allow only commands that cannot do this.
- With `allow_all_commands`, the blocked list is the only control. It is a deny list of text patterns: quoting (`rm -rf "/"`) or a variable avoids it. Use `allow_all_commands` only in a sandbox.
- The working directory is not a sandbox. A command can read or write any path that the host user can reach.
- No issue for these gaps: they are limits of a text check, not defects. A real sandbox is out of scope for kit 1.0.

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
- `GlobTool` and `GrepTool` hold a `SecurityPolicy` (issue #518). The search root must pass `check_path`. The walk skips each entry that `check_path` refuses and does not descend into a refused directory. A symlink whose target is outside the allowed roots is not listed and not read.
- The policy allows a path only under `allowed_paths`, unless `allow_all_paths` is set. `blocked_paths` refuses a listed directory in every case.
- `check_path` resolves symlinks in the path and in each allowed and blocked root before it compares them. For a path that does not exist yet, it resolves the nearest existing ancestor (issue #516). A blocked directory given through a symlink therefore blocks its real path, and a new file under a symlinked directory is checked against its real target. On macOS `/var` is `/private/var`, so the default policy blocks the system temp directory (`/var/folders/...`).
- An absolute path outside the working directory is refused unless `allow_absolute_paths` is set.
- `max_file_bytes` limits reads and writes. The default is 1 MiB.
- `write_file` requires approval by default.

### Gaps

- A symlink can change between the check and the open (time of check to time of use). The check does not hold the directory open. No issue: a fix needs `openat`-style access, which is out of scope for kit 1.0.
- `check_path` checks a relative path under `working_directory`, but the tools open it under the process current directory. Issue #528 covers this.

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
- The body is cut to the smaller of `max_fetch_bytes` and the tool's content limit.

### Gaps

- `check_url` compares the host name as text. It does not resolve the name. A host name that resolves to a private address is not blocked when the name is in `allowed_hosts`.
- `allow_all_hosts` removes the host check entirely.
- No issue yet.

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
- `RetryConfig` in the same file retries responses with status 429 and 5xx, with backoff. `middleware.rs` applies it.
- TLS uses `rustls` with the system roots. The workspace `Cargo.toml` enables `rustls-tls-native-roots` in `reqwest`. The crates do not use `native-tls`.
- `ClaudeProvider`, `OpenAIProvider` and `GeminiProvider` in `crates/agent/src/llm/` each take a base URL with `with_base_url`. The default base URL is the provider's `https` endpoint.
- The three providers call `check_base_url` (`crates/agent/src/llm/base_url.rs`) in `with_base_url` and refuse a non-`https` base URL, except for the loopback hosts `localhost`, `127.0.0.1` and `::1`.
- The provider clients are built with `follow_redirects(false)`, so a redirect response is returned as an error and the key header is not sent to another host.
- `HttpClientConfig::max_body_bytes` (16 MiB by default) limits a buffered response body. `from_reqwest_limited` in `crates/kit-http/src/client/response.rs` enforces it by the `Content-Length` header and while it reads chunks.

### Gaps

- The limit does not apply to `execute_stream` (SSE streams), nor to the error text that `execute_stream` reads for a non-2xx status. `kit_http::protocol::ProtocolLimits::max_body_bytes` is for the server and is only the source of the default.
- No issue yet.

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
- The client stops after 100 unrelated messages (`too many unrelated messages`) and after too many result pages (`too many pages`).
- `McpClient` refuses one message larger than `MAX_MCP_MESSAGE_BYTES` (4 MiB) with a `ToolError`.
- `McpServer` in `crates/agent-tools/src/mcp_server.rs` maps a handler error to a JSON-RPC internal error. A notification gets no reply.
- `McpTransport` is a trait with `send` and `recv`. The caller supplies the transport.

### Gaps

- The size check runs after the transport has read the message. The stdio transport (`crates/agent-tools/src/stdio.rs`, `read_line`) still reads a line of any size into memory. No issue yet.
- The protocol layer has no authentication. `McpServer` runs any registered tool for any caller.
- `register` replaces an existing tool with the same name, without a warning.
- The transport encryption is the caller's job. No code in the crates sets it.
- Open issues #149 (stdio transport for client and server) and #150 (bridge MCP tools into `Agent` tools) cover the missing parts of the transport and the bridge.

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

### Gaps

- The key is a `String`, not a type that clears its memory on drop.
- The redaction is a text replace. It works only when the error text holds the key as the same string.
- The `redact` in `claude.rs` covers the error body. Other error paths were not checked for the key.
- The key is sent as a header value, for example `Bearer` in `openai.rs`. A header value is not in a URL. Do not add it to a URL or a log.

## Review

Reviewed on 2026-11-17.
