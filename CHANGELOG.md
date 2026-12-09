# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

- agent: `TiktokenTokenizer::truncate` returns the longest whole-character prefix of the kept tokens. Before, a cut inside a character that spans several tokens (an emoji or a rare CJK character) returned an empty string, for example `"hello \u{1F980}"` cut one token short gave `""` and not `"hello "` (#685).
- agent: `ContextManager` LLM summarization does not panic outside a multi-thread Tokio runtime. With no runtime, or on a current-thread runtime, compaction falls back to FIFO. Summarization also moves its cut back so that a tool result stays with the assistant message that holds its tool call. Before, `add_message` panicked in `block_in_place`, and a cut on a tool result left an orphan `tool_result`, so the next Claude request failed (#683).
- plotkit: a `Theme` sets the font, the axis color and the palette of the output. `ChartStyle` has the new fields `font_family`, `axis_color` and `palette` with `with_*` setters, and `Theme::to_chart_style` and `Chart::theme` fill them. The SVG renderer writes the escaped font family on every text element, draws the axis lines in `axis_color` and takes the pie, donut, stacked bar, violin and polar colors from `palette`. Before, `font_family`, `axis_color` and `colors` had no effect, and `ThemeName::Publication` rendered sans-serif text (#681).
- scikit: `stats::mode` sorts the data and counts runs of equal values. It returns the right value for |x| above about 9.2e8, and on a tie it returns the smallest value, as `scipy.stats.mode` does. Before, it cast each value to an `i64` key, so `mode(&[1e9, 2e9, 2e9])` returned `1e9`, and the result on a tie depended on `HashMap` order (#679).
- arraykit: `Shape::with_strides` is `pub(crate)`. Code outside the crate can build only a row-major `Shape`, so `NdArray::get` and `set` read the right cell and do not panic. Before, `NdArray::new(data, Shape::with_strides(vec![2, 2], vec![2, 2])?)?.get(&[1, 1])` panicked with an index out of bounds. Breaking: see `docs/stability.md` (#677).
- frame: `read_columnar` and `DataFrame::from_columnar_bytes` do not reserve memory from the header counts. A header that claims more rows, columns or bytes than the input holds gives `FrameError::IoError`. Before, a 20-byte header with `nrows = u64::MAX` aborted the process. `write_columnar` returns `FrameError::InvalidOperation` for a column name longer than 65535 bytes, a string longer than `u32::MAX` bytes or more than `u32::MAX` columns. Before, it truncated the length and wrote a corrupt file (#675).
- kit-http: `is_blocked_address` checks the IPv4 address in a NAT64 address (`64:ff9b::/96`) and a 6to4 address (`2002::/16`), and blocks the local-use NAT64 prefix `64:ff9b:1::/48`. `block_private_addresses` and agent `SecurityPolicy::check_url` now refuse, for example, `64:ff9b::a9fe:a9fe` (169.254.169.254). Before, these addresses passed (#673).
- kit-http: `HttpClient` honours `RetryConfig::retry_on_timeout` and `retry_on_connection_error`. It retries a timeout or a connection error for a retry-safe method with the same backoff and `max_retries` as a status retry. It still sends a `POST` or `PATCH` only once. Before, the two flags had no effect and a transport error returned at once (#671).
- all crates: the public data records that can grow are `#[non_exhaustive]`, for example agent `Message`, `ToolCall`, `CompletionRequest`, `CompletionResponse`, kit-http `http::Request`, `http::Response` and the `app` types, and plotkit `Chart`, `Palette` and the annotation structs. Build a record with its constructor and setters, not with a literal: `CompletionResponse::new("text", "model").with_finish_reason("stop")`, not `CompletionResponse { content: .., model: .., .. }`. New constructors: `new` on `ToolCall`, `ToolResult`, `Message`, `TokenUsage`, `AgentTeam`, `ReviewTicket`, `llm::ToolDefinition`, `CompletionResponse`, `StreamChunk`, `TraceRecord`, `ApprovalRequest`, `Issue`, `IssueComment`, `IssueSummary`, `PostedComment`, `CommitFile`, `CreatedBranch`, `CreatedCommit`, `PullRequestParams`, `CreatedPullRequest`, `ParsedClarificationResponse`, `ClarificationQuestionOption`, `PendingClarification`, `ClarificationOption`, `Note`, `SessionInfo`, `SchemaMetadata`, `ValidationError`, `EvalCaseResult`, `EvalReport`, `ContextStats`, `SpecGroup`, `ToolParameter`, `tools::ToolDefinition`, `ProjectProtocol`, `McpTool`, `McpToolCallResult`, `HostCapabilities`, `MultipartField`, `ExtractedRequest`, `app::Middleware`, `CORSMiddleware`, `StaticFiles`, `Parameter`, `StreamingResponse`, `Palette` and `TickInfo`, with a `with_*` setter for each optional field. Other new setters: `CompletionRequest::with_extra`, `SyncResult::with_url`, `Finding::with_created_at`, `GroupingState::with_groups`, `with_*` on the five protocol structs, `NativeRequestHead` and `NativeResponseHead`, `App::with_middleware` and `with_mounts`, `http::Request::path_param`, `with_*` on `http::Response`, `ArrowAnnotation::head_size` and `ReferenceLineAnnotation::dash`. `docs/stability.md` lists the changed types (#669).
- all crates: the public config structs, the public error enums, most other public enums and the result structs that the library builds are `#[non_exhaustive]`. Build a config struct with `new()` or `default()` and its setters, not with a literal: `RetryConfig::new().with_max_retries(2)`, not `RetryConfig { max_retries: 2, ..RetryConfig::default() }`. A `match` on such an enum needs a `_` arm. New setters: `HttpClientConfig::danger_accept_invalid_hostnames`, `with_*` on each config struct, `SecurityPolicyBuilder::with_file_timeout`, `allow_all_paths`, `allow_all_commands` and `allow_all_hosts`, `ToolSpec::with_name`, `with_description`, `with_parameters` and `with_handler`. New constructors: `new()` on each config struct, `HoltWintersParams::new`, `LjungBoxResult::new`, `Default` for `StftOptions` (`nperseg = 256`) and `Theme` (light). `docs/stability.md` lists the changed types and the types that stay exhaustive (#667).
- agent-graph: `FileCheckpoint` encodes a key reversibly in the file name: each byte outside `[A-Za-z0-9_-]` becomes `%XX`. Different keys (for example `a/b` and `a_b`) now use different files, and `list()` returns the saved keys. `list()` skips a file whose name is not the encoding of a key, for example a file of the old scheme with a `.` in its name. Before, `/`, `\` and `:` became `_`, so keys overwrote each other and `list()` returned the changed names (#664).
- agent-tools: `McpBridgeTool` sends the full MCP input schema to the model, so `items` of an array, `enum` and nested objects stay. Each description in it is cut to `MAX_BRIDGE_DESCRIPTION_BYTES`. The new default method `Tool::input_schema` gives this schema, and `ToolSpec::from_tool` uses it when it is `Some`. Before, the bridge sent only flat parameters, so an array parameter had no `items` (#662).
- agent: the doc of `AgentBuilder::tool` says that a second tool with the same name makes `build` fail with `ConfigError`. Before, it said that the second tool replaces the first (#660).
- agent-derive: `#[derive(AgentSchema)]` uses the serde names of the fields: `#[serde(rename)]` on a field and `#[serde(rename_all)]` on the struct. A serde attribute that changes the JSON shape (for example `flatten` or `tag`) gives a compile error. Before, the schema used the Rust field names, so a reply that followed the schema did not deserialize (#658).
- agent: a time limit of the bash tools kills the process group with `rustix::process::kill_process_group`, not with the `kill` program, so it does not depend on `PATH` (#635).
- kit-core: the default methods `HttpResponseLike::header` and `HttpRequestLike::header` find a header key in any letter case, so `content_type` and `content_length` work on `kit_http::http::Response` with a `Content-Type` key (#646).
- kit-core: `sanitize_error` removes the values of `password`, `passwd`, `pwd` and `secret` keys and of an `Authorization:` header with any scheme, as the docs say. Before, `password=hunter2` kept `hunter2` (#648).
- frame: `DataFrame::join` returns `FrameError::InvalidOperation` when a left column has the name `<col>_right` of a clashing right column. Before, it panicked (#650).
- frame: `write_csv_with_options` quotes a field or a column name that contains the delimiter, the quote character, `\n` or `\r`, so the file reads back with the same options. Before, a `;` delimiter in a value or any special character in a column name was not quoted (#652).
- scikit: `CsrMatrix::new`, `CsrMatrix::from_coo` and `CscMatrix::new` return `Result<_, SparseError>` and refuse a row or column index out of range. Before, `to_dense` put such a value into the wrong cell or panicked (#654).
- plotkit: `to_svg` and `to_html` escape the `dash` value of a reference line in the `stroke-dasharray` attribute. Before, a value with `"` added attributes to the SVG (#656).

## 1.0.0-rc.1 - 2026-12-09

Release candidate for kit 1.0.0 (#515). The five `examples/` programs of `v0.5.0` build and run against this version without a change (`tools/upgrade/check.py`). `docs/stability.md` lists the breaking changes since 0.5.0.

- agent: `BashTool` returns soon after the shell exits, also when a background process keeps the pipes open. On Unix the shell leads its own process group, and a time limit of `BashTool` or `StreamingBashTool` kills the whole group (#635).
- kit-http: low findings of the security review (#603). `HttpError::Reqwest` has no URL, and `LoggingMiddleware` logs the URL without its query (new `url_for_log`) and the sanitized error. `HttpClient` and `RetryMiddleware` do not retry `POST` or `PATCH`, and `RetryMiddleware` retries only connection and timeout errors. `HttpClientConfig::read_timeout` takes effect. `send` and `send_stream` refuse a cookie with a bad name or value (new `check_cookie`).
- agent-tools: low findings of the security review (#599). `McpClient` holds one lock across the send and the response of a request, so two tasks can share a client. `serve_stdio` answers a line that is not JSON or not UTF-8 with `-32700` (new `ERR_PARSE`) and goes on. `McpServer` sends `INTERNAL_ERROR_MESSAGE` for an internal error, not the handler text. `StdioTransport::send` and `recv` are cancel safe, and `with_max_line_bytes(usize::MAX)` does not overflow. `McpBridgeTool` cuts descriptions to `MAX_BRIDGE_DESCRIPTION_BYTES` and refuses an output above `MAX_BRIDGE_OUTPUT_BYTES`.
- ci: the coverage job fails when an uncovered line has no row in `docs/coverage.md`, or a row matches no uncovered line. The rows name the line by its text, not its number (#560).
- agent: low findings of the security review (#595). `StreamingBashTool` checks each command with its `SecurityPolicy` (new `with_policy`) before the shell starts; the default policy refuses every command, like `BashTool`. `FileStorage` refuses a session id that could name a file outside its directory (`MAX_SESSION_ID_LEN`). The GitHub, GitLab, Jira, Confluence and Google Docs clients and sync adapters do not follow redirects, and a GitLab, Jira or Confluence base URL must use `https` (or `http` to a loopback host). The SSE framer does not scan the whole buffer on each push. Claude token counts stop at `u32::MAX`.
- ci: the coverage job fails when the uncovered line count is not the value in `tools/coverage/uncovered-lines`, with no tolerance. The record only goes down (#636).
- agent: `StreamingBashTool::execute_streaming` returns soon after the shell exits, also when a background process of the command holds stdout or stderr open. Before, it waited for the time limit and gave `CommandTimeout` (#623).
- plotkit: each `SubplotGrid` cell draws the axis labels and annotations of its chart, like `Chart::to_svg` (#579).
- agent: `TiktokenTokenizer::cl100k_base` and `o200k_base` return `ConfigError` and do not panic when the vocabulary fails to load. The unused public `RunContext` is removed (#581).
- kit-http: `Debug` of the auth, request, response and cookie types prints `[REDACTED]` for a password, a token, a cookie value and a secret header value. Header maps print sorted by name (#602).
- kit-http: the `App` preflight validation checks `uniqueItems` in linear time, compiles each `pattern` once for each call, and reports at most 100 errors, then one `<path>: stopped after 100 errors` line (#601).
- kit-http: new `HttpClientConfig::block_private_addresses` and `is_blocked_address`. With the option on, the client resolves names through a resolver that drops non-public addresses, refuses a non-public IP-literal host, and uses no system proxy (#607).
- agent: new `SecurityPolicy::allow_private_addresses` (default `false`). `check_url` refuses a non-public IP literal, and `WebFetchTool` refuses a host name that resolves only to non-public addresses (#607).
- agent-tools: a bridged MCP tool is named `mcp__<server>__<tool>`, so a server cannot take the name of a built-in tool. Bad names and names listed twice are refused. `AgentBuilder::build` refuses two tools with the same name (#596).
- agent-tools: `spawn_stdio_client` gives the child only the variables in `DEFAULT_CHILD_ENV` and sends its stderr to the null device. New `spawn_stdio_command` takes a `Command` for full control (#597).
- agent-tools: `McpClient::list_tools` limits the tool count, the size of one tool entry and the total size across pages (`MAX_MCP_TOOLS`, `MAX_MCP_TOOL_BYTES`, `MAX_MCP_TOOL_LIST_BYTES`, `MAX_MCP_TOOL_PAGES`) (#598).
- kit-http: `HttpClient` follows a redirect only to the same origin (scheme, host and port). For another origin, or an `https` to `http` hop, it returns the 3xx response, so custom secret headers do not go to another host (#600).
- agent: `ReadManifestTool`, `ListFolderSummaryTool` and `EstimateTokensTool` check the path with a `SecurityPolicy` (`with_policy`), do not follow symlinks, stop at a depth and an entry limit, and walk on a blocking thread (#592).
- agent: the GitHub, GitLab and Jira clients and sync adapters refuse an issue id or a path that could change the API path. Issue ids must be numbers (Jira: a key or a number), and branch and file paths are encoded per segment (#593).

- agent: `approval_required` is enforced. `Agent` and `ToolExecutor` ask an `Approver` before they run a tool whose `Tool::requires_approval` is true, and refuse the call when they have no approver. `edit_file` joins the default list (#590).
- agent: `SecurityPolicy::shell_timeout` caps the time limit of `BashTool` and `StreamingBashTool`. A larger `timeout` argument or default is cut to it (#594).
- agent: `BashTool` and `StreamingBashTool` clear the environment of the shell and pass only `DEFAULT_INHERITED_ENV`. `BashTool::with_inherited_env` sets another list (#591).

## 0.5.0 - 2026-12-09

- docs: the threat model lists each gap found in the phase 4 security review of `agent`, `agent-tools` and `kit-http`, with its issue (#515).
- Each crate manifest sets `publish = false`. `cargo publish` refuses every crate; releases are git tags only. CI lists the package files of each crate (#585).
- kit-http: `Request::timeout_secs`, `HttpClientConfig::timeout_secs` and `HttpClientConfig::connect_timeout_secs` do not panic. A negative value or NaN gives a zero timeout. A value too large for a `Duration` gives `Duration::MAX` (#580).
- agent: `edit_file`, `read_file` and `grep` check sizes before they read or build a result (#589).
- CI: the job "test: public API list" checks that each generated `public_api.rs` block is current (#582).
- agent: timestamps are `time::OffsetDateTime` instead of `chrono::DateTime<Utc>`; chrono is removed (RUSTSEC-2026-0543). The JSON format (RFC 3339) does not change. Changed fields: `Message::timestamp`, `SessionState::{created_at, updated_at}`, `PendingClarification::requested_at`, `Note::created_at`, `Finding::created_at`, `SessionInfo::{created_at, updated_at}`, `Issue::{created_at, updated_at}`, `IssueComment::created_at` and `IssueSummary::created_at`.
- agent: `check_command` refuses non-ASCII characters and splits words only on space and tab (#587).
- agent: the bash tool keeps at most `max_output_size` bytes of output in memory (#588).
- Each crate sets `rust-version = "1.99.1"` (the workspace value). An older compiler refuses to build kit with a clear message.

## 0.4.0 - 2026-12-09

- API: each crate has a generated `tests/public_api.rs` block that names every public item path (all features). `tools/public-api/update.py` makes it again (#572).
- Docs: each of the ten library crates denies `missing_docs`. Each public item has a doc comment, and the main entry points have doctests (#573, #574, #575, #576, #577).
- Examples: `arraykit` `linear_system`, `frame` `sales_report`, `scikit` `science_tour`, `plotkit` `charts` and `agent` `tool_agent`. CI runs them (#578).
- Docs: README, `docs/stability.md`, `docs/limits.md` and `docs/release.md` match the code. Releases are git tags only (#583).

## 0.3.0 - 2026-12-09

- Coverage: tests cover each reachable line with all features; `docs/coverage.md` lists the 41 lines that no test reaches, each with a reason (#561).
- scikit: `pdist` of no points gives an empty result, as SciPy does. Before, it panicked in a debug build (#538).
- scikit: `pdist` and `cdist` panic on an unknown metric name, as SciPy raises `ValueError`. Before, they used the Euclidean distance without a warning (#537).
- scikit: `solve_ivp` with `RK45` sets `success` only when it reaches the end time. Before, a `max_step` below `1e-15` stopped at once with `success == true` (#539).
- scikit: `pacf_from_acf` gives NaN for each lag after a degenerate step (a zero denominator), as statsmodels does. Before, it gave 0 (#542).
- scikit: the doc of `CscMatrix::from_dense` says that the input is row-major, as the code reads it. Before, it said column-major (#543).
- scikit: `CsrMatrix` and `CscMatrix` drop only entries that are exactly `0.0`, and keep NaN and small values, as SciPy does. `CsrMatrix::from_coo` sums the values of a duplicate position. Before, NaN and values up to `1e-15` became 0, and a duplicate was stored twice (#549).
- scikit: `simps` with an odd interval count uses the Cartwright correction for the last interval, as `scipy.integrate.simpson` does. Before, it used a trapezoid there, so `x^2` on `0..3` gave 9.1667 instead of 9 (#541).
- scikit: `linprog` uses Bland's rule after the first degenerate pivot, so it cannot cycle. Before, it cycled on a degenerate problem such as Beale's example and stopped at the iteration limit (#540).
- frame: `write_csv` and `write_csv_with_options` flush the file and return a write error that the flush finds. Before, the drop of the buffer ignored that error, so a full disk gave `Ok` and a short file (#561).
- kit-http: `sanitize_error_message` redacts a whole `10.x.y.z` address. Before, the last octet stayed in the text (#535).

## 0.2.0 - 2026-12-08

- agent: new `SecurityPolicy::checked_path` returns the path to open. The file tools (`read_file`, `write_file`, `edit_file`, `glob`, `grep`) open a relative path under `working_directory`, where the policy checked it. Before, they opened it under the process current directory, so a relative path could reach a file outside the allowed roots when the two directories differ (#528).
- agent: `GlobTool` and `GrepTool` have `with_policy` and check the search root and each walked entry with `SecurityPolicy::check_path`. The default policy allows no path, as for the other file tools. Before, they listed and searched any path, also through a symlink (#518).
- agent, kit-http, agentkit-tools: size limits for streams (#519). The Claude, OpenAI and Gemini stream parsers keep at most 16 MiB of one SSE event; a longer event ends the stream with an error. `HttpClient::execute_stream` reads the error body of a non-2xx status up to `max_body_bytes`. `StdioTransport::recv` reads at most `MAX_MCP_MESSAGE_BYTES` of one line (new `with_max_line_bytes`); a longer line is an error. Before, each of these read any size into memory.
- scikit: property tests for numeric invariants (#521). Fixes found by them: `median`, `percentile`, `mode` and `describe` give NaN when the data has a NaN, as NumPy and SciPy do (before, the result depended on where the NaN sorted); `KdTree::new` panics on a NaN or infinite coordinate, and `query` and `query_ball` panic on a NaN query point, as `scipy.spatial.KDTree` refuses them (before, queries dropped points); the downsample `Median` gives NaN for a group with a NaN. Sorts in `nelder_mead`, `convex_hull`, `KdTree` and `find_peaks` no longer panic on NaN.
- frame: property tests for group-by, join, sort, filter and concat (#522). Fix found by them: the sum of no values (`Series::sum`, group-by `sum`, rolling and expanding `sum`) is `0.0`, not `-0.0`. The null policy in the frame module docs now states the sort, group-by and join rules that the code follows.
- agent: `SecurityPolicy::check_command` checks every command of a compound command (`;`, `&&`, `||`, `|`, `&`, newline), and refuses command substitution and redirection, unless `allow_all_commands` is set. Each run of whitespace counts as one space in the blocked-pattern match. Before, only the first word was checked, so `ls && cat secret` passed when `ls` was allowed (#517).
- agent: `SecurityPolicy::check_path` resolves symlinks in the path and in the allowed and blocked roots, also for a new file. A blocked directory given through a symlink now blocks its real path. On macOS the default policy now blocks the system temp directory, because `/var` is `/private/var` (#516).
- arraykit: property tests for numeric invariants (#520). Fixes found by them: `argsort` puts NaN last and no longer panics on NaN input; `argmin` and `argmax` return the index of the first NaN, as NumPy does; `norm(Some(0.0))` counts the non-zero entries, as `numpy.linalg.norm(x, 0)` does.

## 0.1.0 - 2026-12-08

- Renamed four packages: kit-core to faberline-kit-core, frame to faberline-frame, plotkit to faberline-plotkit, agent to faberline-agent. The library names did not change.
- serde_json is 1.0.157 or later (RUSTSEC-2026-0649).
- README Install lines use `package =` for the four renamed packages.
- kit-http, agent-tools: HttpClient refuses a response body above HttpClientConfig::max_body_bytes (new public field, default 16 MiB) with HttpError::ResponseError; McpClient refuses a message above MAX_MCP_MESSAGE_BYTES (4 MiB) with a ToolError.
- agent, agent-graph: FileStorage and FileCheckpoint save through a temporary file and a rename.
- frame: new `Column` type (typed values with a null mask), re-exported from the crate root.
- arraykit: `ArrayView::reshape` and `ArrayView::slice` return views without a copy.
- Added crate metadata, the release checklist in docs/release.md and a packaging check in CI.
- Added SECURITY.md and a cargo audit step in CI.
- Added the stability promise and the public API test.
- Added the coverage job and the coverage ratchet in aw.toml.
- Added criterion benchmarks for arraykit matmul, sum and sort (`cargo bench -p arraykit`).
- Added criterion benchmarks for frame group-by, inner join and read_csv (`cargo bench -p frame`).
- Added criterion benchmarks for scikit fft and stats (`cargo bench -p scikit --features fft`).
- Plain READMEs for frame and kit-core, and no private tracker ids in manifests and the listed comments.
- Added CONTRIBUTING.md and docs/architecture.md, and removed the crate CONTRIBUTING files.
- frame: the I/O files sheets.rs and columnar.rs are now workbook.rs and binary.rs. The old module paths frame::frame::io::sheets and frame::frame::io::columnar still work.
- Added an Install section, a consumer build test and an Upgrade note.
