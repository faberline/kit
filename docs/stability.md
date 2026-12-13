# Stability promise

## Versioning

kit follows Semantic Versioning. The crates are at the release candidate `1.0.0-rc.5`. A breaking change before `1.0.0` is still possible; it is listed below. From `1.0.0` no breaking change comes before `2.0.0`.

## What is public API

Every `pub` item reachable from a crate root is public API. Each crate has a public API test in `crates/<crate>/tests/public_api.rs`.

- A generated block, `mod every_public_item`, imports each public item path that the crate root reaches with all features: structs, enums, traits, functions, type aliases, constants, macros and re-exports. If an item is removed, renamed or moved, the test does not compile.
- The hand-written tests above the block check some signatures and some behaviour.
- The block does not name methods, fields or enum variants. The unit tests, the integration tests and the doc tests use them.

When the public API changes, make the block again:

```sh
RUSTDOCFLAGS="-Z unstable-options --output-format json" \
    cargo +nightly doc --ignore-rust-version --no-deps --workspace --all-features
python3 tools/public-api/update.py "${CARGO_TARGET_DIR:-target}/doc"
```

The script needs the nightly rustdoc only for its JSON output. The crates build with the stable toolchain. `--check` reports a stale file and changes nothing. The CI job "test: public API list" runs `--check` with a pinned nightly, and `gate` needs it.

Some dependency types are public API too. The kit-http client methods `HttpClient::execute_stream`, `send_stream` and `execute_builder_stream` return a `Pin<Box<dyn futures::Stream<Item = Result<bytes::Bytes, HttpError>> + Send>>`. `futures` re-exports `futures_core::Stream`. So `bytes` 1.x and `futures` 0.3 are public dependencies of kit-http. A major version bump of either one is a breaking change of kit-http. The test `crates/kit-http/tests/stream_api.rs` fails to compile when one of these signatures changes.

The agent-tools functions `spawn_stdio_command` and `spawn_stdio_client` take or return `tokio::process::Command` and `tokio::process::Child`. `StdioTransport::new` and `serve_stdio` take `tokio::io::AsyncRead` and `tokio::io::AsyncWrite` types. So these `tokio` 1.x types are public dependencies of agent-tools. A major version bump of `tokio` is a breaking change of agent-tools.

Cargo feature names and package names are public API too. [release.md](release.md) lists the package names.

## Rust version

The minimum supported Rust version is `1.99.1`. It is the `rust-version` key of the workspace, and each crate inherits it. It is also the version in `rust-toolchain.toml`, so every CI job builds with it. CI tests no older compiler. A move to a newer version is a minor change.

## How a breaking change is made

Change the item, make the public API block again in the same pull request, and add a line under `Unreleased` in `CHANGELOG.md`.

## Breaking changes after 1.0.0-rc.5

- frame: a join of a text key with a number key returns `FrameError::TypeMismatch`; `read_csv` and the workbook reader end a line at a lone CR, and the workbook reader reads quotes as `read_csv` does; an empty unquoted CSV header name is `Unnamed: n`; `round` and `clip` keep a bool; `write_csv` writes `NaN` for a one-column frame without values and quotes a number that holds the delimiter; `insert` after the drop of the last column and `concat` with a frame without rows keep the row labels (#1709).
- plotkit: a line, scatter, area, bar or polar series with inputs of different lengths is an error, as are too many stacked bar values or too many pie, donut or heatmap labels (#1707). Before, the chart dropped values without an error. A caller must give inputs of equal length.
- scikit: `convex_hull` gives the hull of exact arithmetic (#1713). For nearly collinear points the list of vertices can differ: a vertex that was lost is there, and a point inside is not. `convex_hull_area` is exact up to its last rounding. `linprog` optimises a small cost next to a large one, so it can give another solution. `ttest_1samp`, `ttest_ind`, `pearsonr`, `kstest_normal`, `skew`, `kurtosis`, `zscore`, `moment`, `sem`, `variation`, `describe` and `acf` use the deviations from the exact mean, so the last digits can differ, and values far from 0 can give very different results. `acf` and `ArimaModel::fit` do not take a long series far from 0 as constant.
- kit-http: `App::openapi_json` and `App::preflight_request_json` put the prefix of `App::router` before each path (#1711). Preflight does not match the path without the prefix. A relative request of `HttpClient` through a base URL with a query puts the path before that query, and does not use the fragment of the base (#1711).
- agent: the streams of `ClaudeProvider` and `GeminiProvider` give the tool calls when the reason that the reply stopped arrives, not as each call is complete (#1710). A refused or blocked reply gives no call, also with `OpenAIProvider`. A stream that is cut before the reason gives no call. A caller that ran a tool as soon as the call arrived now starts it only when the reply ends.
- agent: a structured reply that the token limit cut returns `AgentError::MalformedLLMResponse`, when it comes from the schema tool of Claude or is a bare number (#1710). This holds for `ClaudeProvider::complete`, `complete_structured` and `Agent::run`.
- agent: `ContextManager` keeps each `Role::System` message, also when it compacts the history (#1710). The history can then stay above the limit.
- agent: `FileStorage::save_session` returns `AgentError::InvalidArguments` for a session that does not load back from its JSON, such as tool arguments that are nested too deep (#1710).
- agent: `SecurityPolicy::check_command` refuses more commands when the policy does not allow all commands (#1705). It refuses `printf` and `wait` when the shell can make an option or the first operand into an option (`printf {-v,x}`, `printf ?v x`, `printf -$X x`, `printf ~`, `wait $X`), and `test` when the shell can make any word into an operator (`test {-v,x}`, `test * x`, `test x -$op y`). It refuses a backslash escape that quotes split (`'\'044`). A blocked pattern also matches the text without quotes and backslashes, also when the policy allows all commands (`m''kfs`). A command that uses them now returns `CommandNotAllowed`. Upgrade: put literal text in front of a glob or a variable (`./*`, `"a$X"`), or quote it.
- agent-tools: `McpClient` calls `McpTransport::recv` while a `send` still waits (#1697). A transport of your own that has one lock for both can block. Use one lock for each.
- kit-core, kit-http: the redaction of error texts takes the value of a command line option such as `--password X` (#1697, #1699). The word after such an option in a sentence goes too.
- agent: `glob` with `path` `./src` and the pattern `src/*.rs` finds the files (#1697). A pattern with a wildcard never finds the root directory itself (#1699). The empty pattern and `./` do not find it too (#1699).
- agent: `list_issues` of GitHub gives a result for a list of exactly 10,000 items (#1697). Before, it was an error.
- agent: `ConfluenceSyncAdapter::push_spec` leaves out control characters (#1697).
- agent: `get_comments` and `get_issue` of the GitHub, GitLab and Jira integrations read every page of comments, oldest first (#1652). Before, they read only the first page.
- agent: `GeminiProvider` sends no model message for an assistant message without text and tool calls. Before, the request had `{"role": "model", "parts": []}`, which Gemini refuses. A test that reads `contents` by index sees one item less.
- kit-core, kit-http: the redaction of error texts removes more: the digits after a command line option that does not tell a number of tokens, a quoted value that touches its option, and the value after `API key:` (#1702).
- agent: `FileStorage::list_sessions` logs a file that it leaves out as a warning (#1699). `delete_session` gives no error when another process deleted the file first.
- arraykit: `sum`, `sum_axis`, `checked_sum`, `cumsum`, `trace`, `dot`, `var`, `std`, `var_pop`, `std_pop`, `var_axis`, `std_axis`, `sem`, `coefficient_of_variation`, `zscore` and the rolling sum of floats keep the rounding error of each addition (#1697). The last digits can differ from NumPy, and an `f32` result of many values is much nearer to the exact one. The largest error is smaller, but the last digit of one result can be worse than before. The rolling sum takes up to three times as long.
- arraykit: `matmul` adds more than 128 products of a cell in blocks of 128, and keeps the rounding error of the additions of the block sums (#1697). The last digits of such a cell can differ.
- agent: `glob` takes the case of a pattern into account (#1697). A pattern that starts with a wildcard, except `**`, does not match the path with the search root in front.
- agent: `GDocsSyncAdapter::push_spec` returns `AgentError::ApiError` with the document ID when the document exists and its text failed (#1697). `ConfluenceSyncAdapter::push_spec` returns `AgentError::InvalidArguments` for an id without a title.
- agent: `parse_clarification_response` counts each selected checkbox of the comment, also when a line of the template is not there (#1688). `format_clarification_comment` writes a backslash before a line of the question that looks like a checkbox or a line of the template. A selected checkbox in the question of a comment that an older version wrote counts now.
- agent: `web_fetch` decodes a page with the encoding that the page names (#1688). Its result has the new fields `charset` and `has_replacement_characters`. Bytes that are not text give U+FFFD, not an error. An image, a PDF file or another body that is not text gives an error, also when it is truncated.
- agent, agent-graph: a save or a delete of `FileStorage` or `FileCheckpoint` that the caller cancels is done fully or not at all, and never changes what a later call did (#1688). Before, it could leave a temporary file, or undo a later save.
- agent: `FileStorage::list_sessions` gives an id one time when a link gives its file two names (#1688).
- agent: `parse_clarification_response` gives the selected options of all templates in a comment, not only those of the last one (#1686).
- agent: `GitLabIntegration::post_comment` with a numeric project ID gives another URL, which opens (#1686).
- agent: `ContextManager` puts its note about removed messages after the system messages at the start (#1686).
- agent: the result of `grep` has the new field `skipped_files` (#1686).
- agent: `StreamingBashTool` gives all output that the shell wrote before it exited, also to a slow `on_output`, and the text after the last newline (#1695).
- agent: `GitHubIntegration::list_issues` reads more pages when pull requests take the place of issues, and returns an error when 10 000 items do not hold enough issues (#1695). Before, the list was shorter.
- agent: `JiraIntegration` puts quotes around the project key in JQL (#1695).
- scikit: `convex_hull_area`, `LinearRegression` and `Ridge` do not depend on the place of the points or of the columns, so the last digits can differ (#1695). With no more rows than columns, the coefficients of columns far from 0 can be very different: they are now the smallest ones. `Ridge` with `alpha` 0 returns an error for a singular matrix at each place of the columns.
- agent: the issue list tools of GitHub, GitLab and Jira send no filter for an empty label (#1695).
- kit-http: the `Debug` output of `http::Request` and of the schema `Request` hides the value of each path parameter also in the path of a server request (#1695).
- agent: `GeminiProvider` does not send the extra fields `model`, `messages` and `stream` (#1692).
- agent: `format_clarification_comment` writes no mark behind an empty label (#1692), and `parse_clarification_response` gives no option for such a line of an older kit (#1695).
- kit-http: the `Debug` output of `ExtractedRequest`, `Response` and the schema `Request`, and the URL in the events of `LoggingMiddleware`, do not show the value of a path parameter (#1692). `Response` then shows nothing of `final_url`. Use the public fields to read the values.
- kit-http: `App::openapi_json` has a path parameter for each `{name}` in a path, the type of the default value for a parameter without a schema, and the first of two endpoints with the same method and path (#1692). Before, it had no path parameter, the type `string`, and the last endpoint.
- agent: `ClaudeProvider` sends the extra fields `tool_choice` and `max_tokens` in `complete` as in `complete_stream`, when the request does not set them (#1692). Before, `complete` did not send `tool_choice`.
- agent: `ClaudeProvider` returns `AgentError::InvalidRequest` for a last user message without text after an assistant message (#1692). Before, it sent the rest, and the model continued the assistant message.
- agent: in a file with both line breaks, `edit_file` finds `old_string` with each of them, and the new text gets the line break of its place (#1692). Before, `replace_all` left the places with the other line break.
- frame, arraykit: the rolling mean is finite when the sum of the window is, also when the sum of a part of it is not (#1692).
- frame: `Expanding::mean` has no rounding error of the sum (#1692), as `expanding_mean` of scikit. The last digits can differ.
- frame, scikit, arraykit: a quantile or a percentile is never outside of its two neighbour values (#1692). It uses the formula of NumPy, so the last digit can differ.
- scikit: `LinearRegression`, `Ridge`, `holt_winters` and the first step of `ArimaModel` use the mean without the rounding error of the sum (#1692). The last digits can differ.
- frame: the CSV writer puts quotes around a text that is a spelling of NaN, such as `NAN` (#1690).
- agent: `edit_file` takes a `\n` in `old_string` and `new_string` as `\r\n` in a file that has only this line break (#1690). Before, it did not find a text of more than one line there.
- agent: `read_file` and `grep` leave out the byte order mark at the start of a file (#1690).
- agent: in a pattern of `glob`, `*` and `?` do not match a `/`, and `{a,b}` matches `a` or `b` (#1690). Before, `src/*.rs` also gave the files in the directories below `src`, and a pattern with braces gave an empty result. An absolute pattern without an absolute `path` is an error, not an empty result.
- agent: `file_type` of `grep` knows more names, such as `markdown`, `csharp` and `yaml`, and accepts `.rs` and `*.rs` (#1690).
- agent: `read_manifest` reads a `package.json` with a byte order mark (#1690).
- agent: `parse_clarification_response` gives each label as `format_clarification_comment` got it (#1690). Before, it removed `(Recommended)`, `(推薦)`, `⭐ Recommended` and `⭐ 推薦` from the end of a label. Now it removes only the mark that the template adds.
- agent: `format_clarification_comment` closes a code block that the question leaves open, so the options stay outside of it (#1690).
- kit-http: the client puts each `Request::path_param` in the place of `{name}` in the URL, and percent-encodes it (#1690). Before, it sent the text `{name}`. A parameter without a place in the URL, or with the value `.`, `..` or no text, is `HttpError::InvalidRequest`.
- agent: the built-in providers add each field of `CompletionRequest::extras` to the request body (#1690). Before, Claude ignored all of them, and OpenAI and Gemini all but two. A field that the provider sets itself does not change, but an extra object adds its other inner fields.
- agent: an interpreter runs a script in a directory of the project with the name `dev`, `proc` or `fd`, and `bun run dev` passes (#1690). A script named `stdin` or with a name of digits only is refused.
- agent: each error event of a Gemini stream is an error, also without a message (#1690), and no chunk comes after an error event of a provider. The error text has the message of the event (#1688).
- agent: `ClaudeProvider` leaves out a user message that is empty or only white space, as it does for an assistant message (#1690). When no message is left, the request is `AgentError::InvalidRequest`.
- agent: `EstimateTokenizer`, which counts for Claude and Gemini, counts 1.5 tokens for a character of 3 or 4 bytes (#1690). Before, a Chinese character was 0.75, so the context was compacted too late.
- agent-tools: `McpClient` returns an error reply that has no id (#1690). Before, it waited for another message. `StdioTransport::send` fails after a line above the limit.
- agent-tools: a handler of `McpServer` that panics gives a `-32603` reply (#1690). Before, it ended the server.
- agent: an error body for a platform integration or a sync adapter that is not UTF-8 text gives its text with U+FFFD (#1688).
- agent-derive: `#[derive(AgentSchema)]` accepts `char`, `i128` and `u128` fields (#1688).
- arraykit, frame, scikit: the mean uses a compensated sum (#1690). The mean of values that cancel, such as `[1e16, -1e16, 1.0, 0.5]`, is correct again: since #1688 it was not. The time of a rolling mean no longer grows with the window.
- frame: `read_json` and `read_json_str` read a list of lists, as `JsonOrient::Values` writes it (#1690). Before, they gave an error.
- plotkit: `nice_ticks` does not panic for fewer than 2 ticks and a range near the largest `f64` (#1690).
- plotkit: `nice_ticks` with a reversed range, such as `nice_ticks(10.0, 0.0, 5)`, gives decreasing ticks, here 10, 5 and 0 with a step of -5 (#1635). Before, it gave no ticks, and `min`, `max` and `step` were NaN.
- scikit: `Beta` and `FDistribution` have a density above 0 for a tiny `x`, where `x^a` is too small for an `f64` (#1690).
- frame: `read_json` and `read_json_str` accept a byte order mark at the start (#1690). Before, they gave an error.
- agent-tools: `McpClient` skips up to 100,000 notifications while it waits for one response (#1688). Before, 100 of them were an error.
- agent: `ClaudeProvider` leaves out an assistant text that is only white space (#1688), because Claude refuses it.
- agent-tools: an `McpServer` handler gets `{}` for `"arguments": null` (#1688), as for a call without arguments. Before, it got `null`.
- scikit: `solve_ivp` with Euler or RK4 gives `success = false` when it needs more than 10 million steps (#1688). Before, it took all memory.
- scikit: `ArimaModel::fit` with `q > 0` starts its search at more points, so some series give other coefficients with a smaller sum of squares (#1688).
- scikit, frame, arraykit: the mean of floats has no rounding error of the sum (#1688). The last digits of a mean, a variance and the statistics made from them can differ.
- scikit: `interp1d` with `Linear` gives the value of a data point when the next value is NaN or infinite (#1686). Before, it gave NaN.
- kit-core: `sanitize_error` removes the user info of a URL also when the password holds a `/` (#1688). A URL with a port and an `@` in its path loses its host.
- agent: for the runtimes `deno` and `bun`, `SecurityPolicy::check_command` reads the subcommand (#1688). It refuses each one that is not in a short list, and `inspect` as the first word of an interpreter.
- frame: `read_csv` and the workbook reader read only `NaN`, `nan`, `-NaN` and `-nan` as `Null`, as pandas does (#1688). Another case, such as the name `Nan`, is text.
- frame: `pivot_table` gives `FrameError::TypeMismatch` for the sum or the mean of text (#1688). `Min`, `Max`, `First` and `Last` give the value as it is, so a text stays text and an integer stays an integer. Before, text was lost and an integer became a float.
- scikit: the methods of `SeriesTimeSeriesExt` read a text as a missing value (#1688). Before, it was 0.
- scikit: `seasonal_decompose` gives NaN for the seasonal part of a place in the period that has no data (#1688). Before, it was 0 and the other places moved.
- agent: `FileStorage::list_sessions` leaves out a file whose name is not the id in it (#1686), for example a copy. `load_session` cannot find the id of such a file.
- agent: `FileStorage::load_session`, `session_exists` and `delete_session` treat an id that differs only in case from the stored one as not stored (#1684).
- agent-graph: on a file system that does not see case, `FileCheckpoint::save` returns `AgentError::InvalidArguments` when a stored key differs only in case, and `load` gives `None` for such a key (#1686). Before, the two keys had one file.
- agent: `format_clarification_comment` writes a line break in the label of an option as a space (#1684).
- agent: the text of a Jira task starts with `[ ]` or `[x]` (#1686).
- agent: a checkbox line in an acceptance criterion is an item of its own in the description of a pushed issue (#1686).
- agent: the tools `glob`, `grep`, `estimate_tokens` and `list_folder_summary` give `truncated: true` when they cannot read a directory (#1686).
- kit-http: the body check of `App::preflight_request_json` reads a size with a zero fraction, such as `minLength` 2.0, as a limit (#1684). A size that is not an integer of 0 or more is an error for each body (#1686). Before, the check ignored the two.
- scikit: `solve_ivp` with RK45 estimates its first step, and a step grows to at most 10 times its size (#1686), as in SciPy. A step is never longer than 1/10 of the span. Before, the first step was `max_step`. The points of the result and `nfev` are different. `max_step` can be infinite for RK45.
- scikit: `solve_ivp` with RK45 gives `success = false` for an `rtol` or `atol` that is negative, NaN or infinite (#1684).
- scikit: `ln_gamma` is exactly 0 at 1 and 2 (#1684), and has a small relative error near them (#1686). `lower_incomplete_gamma(1, inf)` is 1.
- frame: `Series::clip` with `lower` above `upper` uses the two in the other order (#1686), as pandas does.
- scikit: `solve_ivp` has a new last argument `atol`, the absolute error of a step in the unit of the state (#1684). The limit of a step is `atol + rtol * |y|`, as in SciPy. Before, it was `rtol` for each state below 1, so a small state gave a wrong result with `success = true`. Give 1e-6 for the default of SciPy, or a value far below the smallest state that matters.
- frame: `Series::min`, the `min` of a group, the `min` of `describe` and `pivot_table` with `AggFunc::Min` are NaN when the data holds a Float NaN, as `max` and `mean` are (#1684).
- frame: a sort in descending order puts a Float NaN after the numbers (#1684), as pandas does. Before, it was first. This applies to `Series::sort`, `sort_values`, `sort_values_by` and `nlargest`.
- frame: `Series::astype("bool")` gives true for the texts `true` and `1`, and false for `false` and `0` (#1684). Before, each text was Null.
- agent: `ClaudeProvider::complete` joins the text blocks of a reply without a line break (#1684), as its stream does.
- agent: `parse_clarification_response` does not count a checkbox in the question as an option (#1684). It keeps each line of a reply that starts with bold text, a heading or a rule (#1680, #1684).
- agent: the text of a Jira description or comment has more content: each block is on its own line, and dates, titles, the text of an image and the address of a link are in it (#1680, #1684). A node without a text shows as its type, for example `[media]`.
- agent: `ListFolderSummaryTool` and `EstimateTokensTool` return `AgentError::FileNotFound` for a path that does not exist, not a result with the field `error` (#1684).
- agent: an acceptance criterion in the description of a pushed issue has one line, and one that is a checkbox already keeps its state (#1684).
- kit-http: the `Debug` output of `Endpoint` and `RouteParameter` shows less (#1684).
- agent: `GitLabSyncAdapter::pull_code_index` returns an error for a file that is not UTF-8 (#1680).
- agent: `GeminiProvider` sends no `tools` for an empty list of tools (#1680).
- agent: a server that keeps the connection open after the last chunk of a stream gives no idle error (#1680).
- agent: the new function `AgentError::kind` gives the name of the variant (#1680).
- agent: the summary of `ContextManager` has `Role::User`, not `Role::System` (#1684). After a removal without a summary, a short user message is the first one when an assistant message would be.
- agent: `FileStorage::save_session` returns `AgentError::InvalidArguments` when a stored session has an id that differs only in case and the file system does not see case (#1684).
- frame: the results of `Expanding` and `Ewm` have the row labels and the name of their series (#1684). Before, they had the labels 0, 1, 2 and so on, and no name. Call `reset_index` for these labels.
- scikit: `FDistribution::mean` is infinite for a `d2` of 2 or less, and `variance` for a `d2` of 4 or less (#1682). Before, they were NaN.
- frame: each Float NaN is equal to each other NaN as a `Value`, and is above each number (#1682). Before, a NaN with a negative sign was a different value, below each number.
- frame: `Series::median`, `Series::quantile`, the percentiles of `DataFrame::describe` and the median of a group are NaN when the data holds a Float NaN (#1682). `pivot_table` with `AggFunc::Max` gives NaN for such a group. Before, they gave a number.
- agent: a log event or a span field holds the kind of an error, not its text (#1680). This applies to `ToolExecutor`, `FileStorage` and the field `outcome` of the span `agent.run`. The `Debug` output of `ApprovalRequest` and `ApprovalResponse` does not show the arguments.
- kit-http: the field `error` of the event of `LoggingMiddleware` is the `HttpErrorCategory`, and a field `status` has the status (#1680). The `Debug` output of `App`, `Middleware`, `RouteParameter` and `BackgroundTask` shows names and sizes in place of values.
- frame: `Series::astype("str")` gives Null for a Float NaN, `astype("float")` gives Null for the text `NaN`, and a Float NaN in a column that also has text or booleans is Null (#1680), as a missing value in pandas. Before, the results were the text `NaN` and a Float NaN.
- frame: `join`, `merge`, `left_join`, `right_join`, `outer_join`, `groupby`, `GroupBy::new`, `stack`, and `duplicated` and `drop_duplicates` with `Some(&[])`, return `FrameError::InvalidOperation` for an empty list of columns (#1680), as pandas raises an error. Before, a join gave each pair of rows, `groupby` gave one group, `stack` gave no rows, and `drop_duplicates` kept one row.
- frame: the JSON reader gives a column with the text `{}` for an empty nested object (#1680). Before, the value was lost.
- scikit: `seasonal_decompose` returns `TsError::InvalidParameter` for an infinite value (#1680).
- agent: `GlobTool`, `GrepTool` and `ReadManifestTool` return `AgentError::FileNotFound` for a path that does not exist, not an empty result (#1680).
- agent: `SyncAdapter::push_issue` of the GitHub, GitLab and Jira adapters adds the acceptance criteria to the description (#1680).
- agent: `GeminiProvider` returns `AgentError::ApiError` for each finish reason except `STOP`, `MAX_TOKENS` and `OTHER`, and `OpenAIProvider` does so for `content_filter` (#1680). Before, only the safety reasons of Gemini were errors, and the others gave an empty or cut reply.
- agent: the text parts of a Gemini reply have no line break between them, and `completion_tokens` holds the tokens of the thoughts (#1680).
- frame: `MultiIndex::argsort` puts a Null after the other values of its level, as pandas does (#1680). Before, a Null was first.
- scikit: `tol` of `curve_fit` is relative to the size of each parameter (#1680). Before, it was an absolute limit, so a fit with parameters below `tol` stopped early and reported success.
- frame: `Series::astype`, `Series::duplicated`, `Series::drop_duplicates` and `Series::interpolate_method` return a `Result` (#1678). They and the two functions of `DataFrame` return `FrameError::InvalidOperation` for an unknown option name, as pandas raises an error. Before, an unknown name gave a default.
- frame: `Series::astype("str")` keeps a Null (#1678), as pandas does. Before, the result had the text `null`.
- frame: the JSON reader returns `FrameError::InvalidOperation` for a record in which a nested name and a name with a dot are the same (#1678). Before, one of the two values was lost.
- kit-http: the `Debug` output of the request and response types shows less (#1678). A body prints as its kind and its size, and the parameters of a path print with their names only. A header prints its value only when it is in a short list of plain headers, such as `Content-Type`, `Content-Length`, `Accept`, `User-Agent`, `Date`, `ETag` and `Cache-Control`. A URL prints in the form that the `url` crate gives, for example with a `/` after the host, and a text that is not an `http` or `https` URL or a path prints as `[REDACTED]`. `url_for_log` hides a URL with another scheme too. Use the public fields to read the values.
- scikit: `trim_mean` gives NaN for data with a NaN, as SciPy does (#1678). Before, a cut at the place of the NaN removed it.
- scikit: `interp1d` with `Linear` or `Nearest` panics when `x` is not sorted or holds a NaN (#1678), as it did with `CubicSpline`. Before, the result had no meaning.
- scikit: `bfgs` returns `OptimizeError::InvalidInput` for a gradient whose length is not the length of `x0`, and `ArimaModel::fit` returns `TsError::InvalidParameter` for data that is not finite also with `q = 0` (#1678). Before, `bfgs` did not move the other variables and reported success.
- scikit: `lower_incomplete_gamma` gives NaN for a negative `s` or `x`, and `incomplete_beta` for a negative `a` or `b` and for an `x` outside 0 to 1 (#1678), as SciPy does. Before, an `x` outside the domain gave 0 or 1.
- arraykit: `NdArray::trim_mean` gives NaN for a NaN proportion (#1678).
- frame: the workbook reader gives a column the same type and text as `read_csv` (#1678). In a column of text, a number keeps the spaces around it, and the spaces around an unquoted column name go. `TRUE` and `False` are booleans. Integers outside the `i64` range stay text. An unquoted `NaN` in a column of text is null. A blank line before the header is skipped. Before, the sheet lost its data.
- frame: `Workbook::load`, `Workbook::from_string` and `load_workbook` return `FrameError::InvalidOperation` for two sheets with one name, and for data before the first sheet (#1678). Before, they dropped the earlier sheet and the data.
- frame: `MultiIndex::get_level_index` and `get_level_values_by_name` return `FrameError::InvalidOperation` for a name that more than one level has (#1678), as pandas does. Before, they used the first level.
- scikit: `seasonal_decompose` returns `TsError::InvalidParameter` for a multiplicative model of data that is 0 or negative (#1678), as statsmodels does.
- plotkit: `ColumnData::add_f64` and `ColumnData::add_string` replace a column that has the same name (#1678). Before, the data had two columns, and each read gave the first one.
- frame: `DataFrame::sample` and `sample_seeded` give other rows for each seed (#1675), because the seed goes through a mixing function first and the rows come from a partial Fisher-Yates shuffle (#1678). Before, the samples of near seeds were related: with 100 rows, the first row moved by one of four distances from one seed to the next.
- frame: `DataFrame::melt` returns `FrameError::ColumnNotFound` for an unknown id column also when the frame has no rows or no value columns (#1675). Before, the result had an empty column with that name.
- kit-http: the `Debug` output of `Request`, `ExtractedRequest`, `Response`, `HttpResponseBuilder`, `NativeRequestHead`, the schema `Request`, `HttpClient` and `HttpClientConfig` prints `[REDACTED]` for each value of a query and for the user info and the fragment of a URL (#1675). The names of the query parameters stay. Use the public fields to read the values.
- frame: `read_csv` and the workbook reader return `FrameError::ShapeMismatch` for a row with more fields than the header, when an extra field is not empty (#1675), as pandas raises an error. Before, it dropped the extra fields.
- scikit: `fitted` of `SesResult`, `HoltResult` and `HoltWintersResult` holds the one-step prediction of each point from the points before it (#1675), as `fittedvalues` of statsmodels does. Before, value `i` was the prediction of point `i + 1` (for `ses`, the level after point `i`), so `data[i] - fitted[i]` was not the error of a prediction. The level, the trend and the forecasts do not change. For the smoothed series, use `ewma`.
- frame: `DataFrame::loc` gives all rows of a repeated index label (#1675), as pandas does. `Index::get_loc`, `Series::loc` and `DataFrame::loc_row` return `FrameError::InvalidOperation` for a repeated label. Before, all of them used the first row only.
- frame: `read_csv` and the workbook reader keep the spaces around an unquoted text (#1675), as RFC 4180 and pandas do. Before, they removed them. Numbers, booleans and column names can still have spaces around them.
- arraykit: `KitRng` gives other values for each seed and stream (#1673), because the seed and the stream go through a mixing function first. Before, the first value was almost the same for each stream of one seed.
- frame: `DataFrame::pivot`, `DataFrame::unstack` and `reshape::unstack` return `FrameError::InvalidOperation` when two rows have the same index and column (#1673), as pandas does. Before, the result had only the last row. `pivot_table` combines such rows.
- frame: `wide_to_long` gives a column to the longest stub name that fits, has a row for each suffix of any stub, and keeps the columns that belong to no stub (#1673). Before, a stub that is a prefix of another one got wrong rows, and the other columns were not in the result.
- scikit: `ArimaModel::fit` with `q > 0` gives other coefficients, so `fitted_values`, `forecast` and `aic` change too (#1669). One fit gives the AR and the MA coefficients together. Before, the AR part came from Yule-Walker without the MA part, and each MA coefficient was at most 0.99, so a long series did not give the true coefficients. `fit` returns `TsError::ConvergenceFailed` when the search finds no optimum, and `TsError::InvalidParameter` for a value that is not finite. A model with `q = 0` does not change.
- scikit: `kstest_normal` gives the p-value of the Lilliefors test, because the mean and the standard deviation come from the data (#1669). Before, the p-value was far too large: at the level 0.05 the test refused 1 of 5000 normal samples.
- agent: `ConfluenceSyncAdapter` sends its requests to `/api/v2` below the base URL (#1663), so the token needs access to the spaces and the pages. Before, it sent them to `/rest/api/content`, which the API has no more.
- agent: `JiraSyncAdapter::pull_issue` reads the status from the category of the Jira status (#1659). A status of the category "In Progress", for example `In Review`, is now `InProgress`. Before, a name that the adapter did not know was `Open`.
- plotkit: the bar series of one chart share one y axis and are side by side, and the histograms of one chart share one pair of axes (#1659). Before, each series had its own scale in the same place. A histogram of equal values draws a bar. Before, it drew nothing.
- agent: the stream of `ClaudeProvider`, `OpenAIProvider` and `GeminiProvider` gives `AgentError::StreamingError` when the server ends it before the reply is complete (#1655). Before, the stream ended with no error and no chunk with `is_final`.
- frame: `Value::as_int` gives `None`, and `Series::to_i64` gives `FrameError::TypeMismatch`, for a float that is NaN, infinite or outside the `i64` range (#1651), as pandas raises an error. Before, NaN gave 0 and the other values gave the nearest end of the range.
- kit-core, kit-http: `sanitize_error` and kit-http `sanitize_error_message` redact more (#1640). The value of a `private_key`, `access_key`, `credential`, `cookie`, `session_id` or `passphrase` key goes, with the same affixes as `token`, when `:` or `=` comes after the key. An unquoted `cookie` or `passphrase` value goes to the end of the line. A PEM private key block goes, also without a key name. Before, these values stayed. When the values of two keys touch, one `[REDACTED]` takes the place of both, and the key name of the second can go. The list of key names is closed; `docs/threat-model.md` has it.
- agent: the default models of `ClaudeProvider`, `OpenAIProvider` and `GeminiProvider`, the default summary model of `ContextManager` and the lists of `supported_models` are the current ones (#1636). Before, they were models that the providers retired. A default model can change in a minor version when its provider retires it. Set the model in your code to keep one.
- agent: `ClaudeProvider` and `OpenAIProvider` return `AgentError::ApiError` for a reply that the model refused (#1636). Before, the reply was empty.
- agent: `Agent::run` returns `AgentError::MalformedLLMResponse` when the token limit cut a reply with a tool call (#1636). Before, it ran the call.
- frame: `read_csv` keeps a column of integers as text when a value is outside the `i64` range (#1632). Before, the column became float and lost digits.
- frame: `read_csv` reads a quoted empty field as Null in a column of numbers or booleans (#1632). Before, the whole column became text. In a column of text it is still an empty string.
- arraykit, plotkit: `NdArray::histogram` and the histogram chart count a value on a bin edge in the bin that starts there (#1630). Before, rounding could put it in the bin before. The last edge is exactly the maximum.
- frame: an outer join puts rows with a Null key last (#1630). Before, they came first.
- scikit: `ttest_1samp`, `ttest_ind` and `ttest_rel` return an infinite statistic and the p-value 0 for samples without variance and with different means (#1630). Before, they returned NaN for both. Equal means still give NaN.
- scikit: `optimize::linprog` returns `OptimizeError::InvalidInput` for a NaN or infinite value in `c`, `a_ub` or `b_ub` (#1628). Before, it could return `success: true`.
- arraykit: `eigh` returns an error for a matrix that is not symmetric also when its entries are small: the tolerance is 1e-12 times the largest entry (#1628). Before, entries below 1e-12 always passed.
- agent: `SecurityPolicy::check_command` refuses `jobs` with `-x`, also when `jobs` is in the list, and refuses a word of `jobs` that the shell can change after the check (#1626). `jobs`, `jobs -l` and `jobs -p` still pass.
- agent: `SecurityPolicy::check_command` refuses `set` and `shopt` with an option that it does not know, for example `set -k`, `set -H`, `set -o history`, `set -o posix` and `shopt -s expand_aliases` (#1624). `set -euo pipefail` and `shopt -s nullglob` still pass. It refuses `time` with a word that starts with `-` other than one `-p`, also `time -- ls`. For `env`, an option after `--`, `-` or an assignment is the command name, so `env A=1 -i ls` is refused unless `-i` is in the list. It refuses an assignment to a name that has `POSIX`.
- agent: `BashTool` and `StreamingBashTool` set `PATH` to `/usr/bin:/bin` when the shell gets no `PATH` from the host: `with_inherited_env` without `PATH`, or a host without `PATH` (#1624). Before, the shell used its own default, which ends with `.` in some builds.
- scikit: `optimize::bisect` returns `OptimizeError::ConvergenceFailed(max_iter)` when `max_iter` halvings do not reach `tol` (#1618). Before, it returned `Ok` with the midpoint of the last bracket. This matches `brentq` and `newton`.
- agent: `SecurityPolicy::check_command` refuses a word that the shell can change after the check, when the command runs or inspects its arguments (#1621). For `command`, `builtin`, `exec`, `env`, `time`, `nohup`, the interpreters, `find` and the `declare` family, it refuses an own word that has `{`, `}`, `*`, `?`, `[`, `~`, `'`, `"`, `\`, `$` or `#`, unless the word is fully inside one pair of single quotes. Before, brace expansion, a glob, a quote or backslash that joins words, or a comment could give such a command a word that the check did not see, and so run a command that was not in the list. Commands such as `find *.rs`, `export A="x"`, `python3 tool.py "a b"` and `python3 tool.py $X` now return `CommandNotAllowed`. Upgrade: put a pattern or a value in single quotes (`find . -name '*.rs'`, `export A='x'`). A word with a space cannot pass, because the check splits it. Run such a command with a policy that allows all commands, only in a sandbox. The words of other commands, for example `ls *.rs`, do not change.
- agent: `JiraIntegration::list_issues` returns `AgentError::NotSupported` for the filter states `Resolved` and `Wontfix` (#1613). Before, it sent no state clause and returned issues of every state.
- agent: `GitHubIntegration::list_issues` and `GitLabIntegration::list_issues` return `AgentError::NotSupported` for the filter states `InProgress`, `Resolved` and `Wontfix` (#1613). Before, they sent `state=all` and returned issues of every state. The tool value `all` still lists every state.
- agent: the tool `jira_list_issues` returns `AgentError::InvalidArguments` for a `status` that is not `todo`, `open`, `inprogress`, `in_progress`, `done` or `closed` (#1612). Before, it listed the To Do issues.
- scikit: `seasonal_decompose` with `DecomposeModel::Multiplicative` does not depend on the scale of the data (#1582). Before, a trend, a seasonal mean or a trend times seasonal value below 1e-15 gave NaN or skipped the normalisation, so data near 1e-16 returned a zero seasonal pattern and NaN residuals. Now only an exact zero gives NaN.
- scikit: `signal::butter` panics with `order must be <= 65536` for an order above 65536 (#1581). Before, a huge order overflowed in a debug build and allocated without limit in a release build. The `# Panics` section lists the cap.
- plotkit: `DataFramePlotter::heatmap` makes each selected column a column of the matrix (#1594). Before, each column was a row, so the chart was the transpose of the documented matrix. A column shorter than the longest one has missing cells that the chart does not fill.
- scikit: `curve_fit` returns `OptimizeError::InvalidInput` when a residual is not finite at the current parameters, for example a NaN in `ydata` or a model that is NaN at `p0` (#1604). Before, it returned `Ok` with `success = true`, `nit = 0` and a NaN cost.
- kit-http: `HttpClientConfig::pool_idle_timeout` counts a value above one year as one year (#1578). Before, a value such as `Duration::MAX` made a runtime task panic after the first request.
- agent: `OpenAIProvider::complete_stream` returns `AgentError::HttpError` for a transport failure (#1583). Before, it returned `AgentError::ApiError`, so `is_retriable()` was false. A caller that matched `ApiError` for a refused connection must match `HttpError`.
- agent: `SecurityPolicy::check_command` checks the command that a listed command runs (#1587). It refuses these names also when they are in `allowed_commands`: `eval`, `source`, `.`, `xargs`, `trap`, `alias`, `hash`, `enable`, `fc`, `compgen`, `complete`, `bind`, `coproc`, `busybox`, `toybox`, the shells, `awk`, `sed`, the shell reserved words and programs that run a program from their arguments (`sudo`, `nice`, `timeout`, `ssh`, ...). The command after `command`, `builtin`, `exec`, `env`, `time` and `nohup` must be in the list too, and an unknown option of these wrappers is refused. It refuses an interpreter with an inline script or with no script file, `find` with `-exec`, `-execdir`, `-ok` or `-okdir`, an assignment in the `declare` family or in `env` that can change the program that runs (`PATH`, `LD_PRELOAD`, ...), `getopts` and `wait -p`. Before, a listed word such as `eval`, `sh`, `xargs` or `env` ran a command that was not in the list. A command that uses them now returns `CommandNotAllowed`. Upgrade: put each command that runs in `allowed_commands` with `SecurityPolicyBuilder::with_allowed_commands`, or start from the new read-only preset with `SecurityPolicyBuilder::with_read_only_commands` (`SecurityPolicy::READ_ONLY_COMMANDS`). Run a script file with its interpreter (`python3 tool.py`), not with an inline script. To turn the check off, set `allow_all_commands(true)` or use `SecurityPolicy::permissive()`, only in a sandbox.
- agent: `structured::validate_json` and `complete_structured` return `AgentError::SchemaValidationError` for a schema with a `$ref` to an external schema, for example an `http:`, `https:` or `file:` URL (#1576). They resolve a schema with no network access and no file access. Before, the validator got the target of the reference. Put the referenced schema in `$defs` of the schema. References inside the schema and the JSON Schema meta-schemas work as before.
- kit-core, kit-http: `sanitize_error` and kit-http `sanitize_error_message` use one implementation of the redaction rules (#1586). The output changes in these cases. A value after an auth scheme or another token key (`token: Bearer X`, `Bearer token: X`) is redacted. Before, the scheme word or the key word took the place of the value, and the secret stayed. A pretty-printed Debug value (`Some(\n    "x",\n)`) is redacted. The value of a `token` or `api_key` key with a suffix (`token_id=X`) is redacted. A JSON object or array after `token`, `bearer` or `api_key` with only white space before it is redacted whole. In kit-core, the user info of a URL runs to the last `@` before `/` or white space, also over `?` and `#`. In kit-http, the JSON or Debug struct value of an `authorization` key is redacted whole, and the text after a word that only starts with a key word (`tokenizer=bpe`) stays, as in kit-core. The value of a `token`, `api_key`, `apikey`, `authorization` or `bearer` key with a plural `s` or a camelCase, snake or kebab suffix (`api_keys=X`, `access_tokens=X`, `tokenValue=X`, `apiKeyValue: X`, `refreshTokens: X`) is redacted in both crates (#1620). Before, kit-core kept these values, and kit-http kept some of them. A value of such a key that is only digits stays (`max_tokens: 4096`, `total_tokens=12`). In kit-http, a digit value after `tokens=` or `api_keys=` stays now; before, it was redacted.

## Breaking changes in 1.0.0-rc.5

These changes are in the tag `v1.0.0-rc.5`. [CHANGELOG.md](../CHANGELOG.md) lists them under `1.0.0-rc.5`.

- scikit: the fields of `ArimaModel` are private (#1283). Read them with `p`, `d`, `q`, `ar_coeffs`, `ma_coeffs` and `intercept`. `ar_coeffs` and `ma_coeffs` return `&[f64]`. Before, the fields were public and writable, so a caller could set `p` above the length of `ar_coeffs`, and `forecast`, `fitted_values` and `aic` then panicked with an index out of bounds.
- scikit: the fields of `HoltWintersResult` are private (#1317). Read them with `fitted`, `params`, `level`, `trend` and `seasonal_components`. `fitted` and `seasonal_components` return `&[f64]`, and `params` returns `&HoltWintersParams`. Before, the fields were public and writable, so a caller could set `params.period` to 0 or above the length of `seasonal_components`, and `forecast` then panicked.
- frame: `Value` compares `Int` and `Float` by exact value in `Eq`, `Hash` and `Ord` (#1335). Before, the `Int` was cast to `f64`. Code that joins, groups or deduplicates `Int` and `Float` keys above 2^53 can now see keys that differ, where before they matched.
- kit-http: `url_for_log` shows no text of a URL that does not parse (#1408). It returns `<scheme>://[REDACTED]` for a valid scheme, else `[REDACTED]`. A relative URL such as `/v1/items?token=s` does not parse, so it now logs `[REDACTED]`. Before, the function guessed where the user info ended and kept the rest, and that guess leaked credentials three times. Log code that needs the path of a relative URL must join it to a base URL first.
- kit-http: the fields `task_count` and `tasks` of `BackgroundTasks` are private (#1513). Read them with `task_count()` and `tasks()`. Deserialization refuses a task with an empty name and ignores a `task_count` key. The JSON text of a list has the key `tasks` only. Before, a caller could set `task_count` to a value that differed from the length of `tasks`.
- agent: `SecurityPolicy::check_command` refuses more commands when the policy does not allow all commands (#1445). It refuses every `$` expansion except a plain `$NAME` or `${NAME}`, for example `${x:=...}`, `$'...'`, `$"..."`, `$[...]` and `$((...))`, and it refuses `[` in a word that has a `$`. Before, an allowed command such as `echo` could run any other command through these expansions. A command that used them now returns `CommandNotAllowed`.
- agent: `SecurityPolicy::check_command` refuses more commands when the policy does not allow all commands (#1557). It refuses a backslash followed by `x`, `u`, `U` or a digit, and the builtins `let`, `read`, `mapfile`, `readarray`, `unset`, the `declare` family with `-i`, `-a`, `-A` or `-n`, `printf -v` and `test` with `-v` or a numeric operator. Before, an allowed `printf` and `declare` could build a `$(` at run time and run any command. A command that uses them now returns `CommandNotAllowed`.
- frame: `SeriesRolling::min_periods` panics when `min_periods` is above the window (#1442), as pandas raises `ValueError`. Before, the rolling result was `Null` everywhere, with no error.
- frame: `read_csv_with_options` returns `FrameError::ShapeMismatch` for a file with no header, `skip_blank_lines` off, a blank first line and a first data row with more than one field (#1451). Before, it returned `Ok` with only the first column.
- frame: the column `Series` of a `DataFrame` carry the row index of the frame (#1486). A `Series` that you insert takes the index of the frame, and its own index is dropped. `df.get(name)` after `set_index` returns a `Series` with the frame index, so `loc` on it uses the frame labels. Before, a column kept the range index `0..n`.
- frame: `DataFrame::select` and `DataFrame::get_columns` keep the row index of the source frame (#1503). Before, the new frame had a new range index.
- frame: `Series::cumsum` and `Series::cumprod` skip a Float NaN as pandas does (#1520). The output is NaN at the NaN position, and later values continue from the running value. Before, every value after one NaN was NaN. For example, `cumsum([1, NaN, 2])` is now `[1, NaN, 3]`.
- frame: `read_csv` returns an error for a quoted field that is not closed at the end of the file. Before, it put the rest of the file into one cell (#1525).
- kit-http: `is_blocked_address` and `block_private_addresses` also block `192.0.0.0/24`, `198.18.0.0/15`, `240.0.0.0/4` and `fec0::/10` (#1550). A request to these addresses now fails.
- agent: `list_folder_summary` refuses a path that is not a regular file or a directory, such as a FIFO (#1548).
- kit-http: `is_blocked_address` and `block_private_addresses` also block a Teredo address (`2001::/32`) whose client IPv4 address is not public, the IETF protocol assignments `2001::/23` and the documentation prefix `2001:db8::/32` (#1568). A request to these addresses now fails.

## Breaking changes in 1.0.0-rc.4

These changes are in the tag `v1.0.0-rc.4`. [CHANGELOG.md](../CHANGELOG.md) lists them under `1.0.0-rc.4`.

- plotkit: `SvgRenderer::render` and `SvgRenderer::render_full` return `Result<String, VizError>` (#1276). Before, they returned `String`. They return `VizError::InvalidParameter` for a canvas size that is not finite and positive, and for a histogram with more than 10 000 bins. Add `?` or `.unwrap()` to each call.
- scikit: `CubicSpline::new` returns `Result<CubicSpline, CubicSplineError>` (#1257). It returns `CubicSplineError::NotStrictlyIncreasing` when `x` is not finite and strictly increasing, as SciPy raises `ValueError`. It also returns `InsufficientData` for fewer than 2 points and `LengthMismatch` when `x` and `y` differ in length. Before, it returned `Self`, panicked on the last two, and gave NaN or a wrong spline for a duplicate or unsorted `x`. Add `?` or `.unwrap()` at each call. `interp1d` with `InterpKind::CubicSpline` panics for such an `x`.
- frame: `Column` is a struct with private fields. Before, it was an enum with the variants `Bool`, `Int`, `Float` and `Str`, each with public data and mask vectors, so a caller could build a column whose mask had another length than its data (#1120). Build a column with `Column::from_values`, or with `Column::from_bools`, `from_ints`, `from_floats` or `from_strings`. These return `FrameError::ShapeMismatch` when the mask and the data differ in length. Read a column with `Column::nulls` and with `Column::as_bools`, `as_ints`, `as_floats` or `as_strings`. A `match` on the variants must use the `as_*` methods.
- agent: the variant `AgentError::StreamError` is removed (#1215). No code made it. Use `AgentError::StreamingError`, which providers return for a failed stream. `AgentError::is_retriable` now returns `true` for `StreamingError`. Before, it returned `false`, so a caller that retried only a retriable error did not retry an idle timeout or a network drop in a stream.
- agent: the field `ContextManager::model` is private (#1233). Read the model name with the new method `ContextManager::model()`. Before, the field was public and writable, and a write did not change the tokenizer, so the manager counted tokens for another model than the field named.
- arraykit: `Rolling::min_periods` returns `Result<Rolling<T>>` (#1152). It returns `ArrayError::InvalidOperation` when `min_periods` is above the window, as pandas does. Before, it returned `Rolling<T>`, and a value above the window gave sums of windows that held fewer values than `min_periods`. A call must handle the `Result`, for example with `?`.
- arraykit: `NdArray::expand_dims` returns `Result<NdArray<T>>` (#1148). It returns `ArrayError::InvalidAxis` when `axis` is above the number of dimensions. Before, it returned `NdArray<T>` and put the new axis last for such an `axis`. A call must handle the `Result`, for example with `?`.
- arraykit: `NdArray::where_select` and `NdArray::where_cond` return `ArrayError::ShapeMismatch` unless all arrays have the same shape (#1142). Before, they checked only the number of elements, and arrays of another shape with the same size were paired in row-major order.
- scikit: the fields of `CsrMatrix` and `CscMatrix` are private. Read them with `nrows`, `ncols`, `shape`, `indptr`, `indices`, `data` and `into_parts`. Build a matrix with `new`, `from_dense` or `from_coo`. Before, a caller could write a field and break the checks of `new` (#1216).

## Breaking changes in 1.0.0-rc.3

These changes are in the tag `v1.0.0-rc.3`. [CHANGELOG.md](../CHANGELOG.md) lists them under `1.0.0-rc.3`.

- frame: the variant `FrameError::ArrayError` is removed, and frame no longer depends on arraykit (#1030). Frame never built this variant. A `match` on `FrameError` that names it must drop that arm.
- scikit: `ArimaModel::forecast` returns `Result<Vec<f64>>` (#1001). It returns `TsError::InsufficientData` when the data hold fewer than `d + max(p, q)` values. Before, it returned a `Vec` and panicked for such data. `ArimaModel::aic` gives infinity for such data. Before, a debug build panicked and a release build gave `-inf`.
- agent-derive: `#[derive(AgentSchema)]` gives a compile error for `min_length` or `max_length` on a field that is not a `String` (or `Option<String>`), and for `ge`, `le`, `minimum` or `maximum` on a field that is not a number (#984). Before, such a field compiled and the schema did not check the constraint.
- agent-derive: `#[derive(AgentSchema)]` gives a compile error for a `#[schema(...)]` attribute on the struct (#1097). The attribute applies only to fields. Before, it compiled and had no effect. Remove it from the struct.
- frame: `Series::where_cond` and `Series::mask` return `Result<Series>` (#976). They return `FrameError::ShapeMismatch` when `cond` has another length than the series. Before, they returned a `Series`. A `cond` of the wrong length gave a series with fewer values than index labels, and `loc` panicked on it.
- arraykit: the trait `NumericOps` has four new required methods, `elem_add`, `elem_sub`, `elem_mul` and `elem_div`. A type outside arraykit that implements `NumericOps` must add them. Integer `add`, `sub`, `mul`, `div`, `add_scalar` and `mul_scalar` now wrap on overflow in every build, and an integer division by zero gives 0 (#983).
- arraykit: the traits `StatOps` and `LinalgOps` now require `NumericOps`. A type outside arraykit that implements one of them must also implement `NumericOps`. Integer `sum`, `sum_axis`, `mean`, `cumsum`, `cumprod`, `matmul`, `dot`, `outer`, `trace` and the rolling `sum` and `mean` wrap on overflow in every build (#1037).
- arraykit: `NdArray::bool_index_array` returns `ArrayError::ShapeMismatch` unless the mask has the same shape as the array, as NumPy does (#1039). Before, a mask of another shape with the same number of elements was accepted and applied in row-major order.
- agent: `GitHubSyncAdapter::with_api_base` returns `AgentResult<Self>` (#1063). It returns `AgentError::ConfigError` when the base URL is not `https` and its host is not `localhost`, `127.0.0.1` or `::1`. Before, it returned `Self` and accepted any string, so the bearer token could travel over plain http to a remote host. A call must handle the `Result`, for example with `?`.
- arraykit: `Rolling::new` and `NdArray::rolling` return `ArrayError::InvalidOperation` for an array that is not 1-dimensional (#1069). Before, a 2-D array was rolled over the flattened data, and the window crossed the row boundary.

## Breaking changes in 1.0.0-rc.2

- frame: `read_csv` reads the text `NaN` as `Null` (#897; #1688 for the case). Before, it gave `Value::Float(NaN)`, which `isna` and `dropna` did not see.
- frame: `Series::ewm_span`, `ewm_alpha`, `ewm_halflife` and `Ewm::with_span`, `with_alpha`, `with_halflife` panic for a value pandas refuses: span below 1, alpha outside (0, 1], halflife not above 0, or a non-finite span or halflife (#890). Before, they gave inf or NaN, or clamped alpha to 1.
- frame: `Series::rolling(0)` panics with the message `rolling window must be at least 1` (#874). Before, it panicked with a subtract overflow in a debug build and gave an expanding window in a release build.
- frame: `SeriesRolling::min_periods` panics with the message `min_periods N must be <= window M` when `min_periods` is above the window (#1442). Before, every rolling result was `Null`, because a window never holds more values than its size.
- frame: `read_csv_with_options` returns `FrameError::ShapeMismatch` for a file with no header, `skip_blank_lines` off, a blank first line and a first data row of more than one field (#1451). Before, the blank line set the column count to 1, and the reader dropped every other column without an error.
- plotkit: `SubplotGrid::to_svg` returns `Result<String>` (#886). It gives `VizError::InvalidParameter` for a grid without rows or columns, for a width or height that is not finite or not positive, and for a cell with a chart whose size is not positive after the padding. Before, it returned a `String` with `width="NaN"` or a negative cell size.
- agent-tools: `McpServer` answers a message without a string `method` with `-32600` (new constant `ERR_INVALID_REQUEST`) and no longer with `-32602`. It answers the MCP `ping` request with an empty result and no longer with `-32601` (#840).
- plotkit: `viz::axis::Axis` is removed (#725). No chart or renderer read its fields `label`, `min`, `max` and `tick_count`, so it had no effect on the output. Set an axis label with `Chart::x_label` and `Chart::y_label`. `TickInfo`, `nice_ticks` and `format_tick` stay.
- plotkit: the fields `rows`, `cols` and `charts` of `SubplotGrid` are private (#829). A changed field made `set` or `to_svg` panic with an index out of bounds. Read the grid with `SubplotGrid::rows`, `SubplotGrid::cols` and `SubplotGrid::chart`. `SubplotGrid::set` is the only writer. The panic message of `set` for an out-of-bounds position now says `row 2 out of bounds (2 rows)`. Before, it said `(max 1)` and panicked with an overflow on a grid without rows.
- plotkit: `Chart::to_svg` and `Chart::save_svg` return `VizError::InvalidParameter` when the width or height is not finite or not positive (#855). Before, they wrote `width="NaN"` or a negative size. A chart smaller than twice the default margins gets smaller margins.
- frame, plotkit: the Cargo features `serde` and `parallel` of `frame` and the Cargo feature `serde` of `plotkit` are removed (#759). No code used them, so they added no `Serialize`, `Deserialize` or parallel code. Remove the feature name from a manifest that names it.
- scikit: `mannwhitneyu` returns `U1` of the first sample as `statistic`, as SciPy does (#899). Before, it returned `min(U1, U2)`, so a call with the samples swapped gave the same value. The p-value is the same.
- scikit: `CsrMatrix::new`, `CsrMatrix::from_coo` and `CscMatrix::new` return `Result<_, SparseError>`. They refuse a row or column index out of range, an `indptr` that does not start at 0, decreases or does not end at the entry count, and input arrays of different lengths. Before, an out-of-range index put a value into the wrong cell or panicked, and a length mismatch panicked (#654).

- frame: `DataFrame::rename` returns `Result<()>`. It returns `FrameError::InvalidOperation` and changes nothing when two columns get the same name. It also sets the series names. Before, it returned `()`, it allowed duplicate names (so `join` panicked and `write_csv` wrote one column twice), and the series kept the old name (#777).

- frame: `GroupBy::agg` takes `&[(&str, &str)]`, a slice of (column name, aggregation name) pairs. Before, it took a `HashMap<&str, &str>`. The output columns follow the order of the slice. Before, their order was random.

- frame: `GroupBy::sum`, `mean`, `var`, `std`, `median` and `agg` with these names return `FrameError::TypeMismatch` when a non-null cell is not numeric (#770). Before, they skipped a String cell, so `sum` gave `0.0` and the others gave `Null`.

- frame: `Workbook::to_string` and `Workbook::save` return `FrameError::InvalidOperation` for a sheet name with a comma, `\n` or `\r` (#768). Before, the file did not read back. They write a null cell as `null`. Before, they wrote an empty cell, and a null row of a one-column sheet was lost on load.

- frame: `DataFrame::from_columns` returns `FrameError::InvalidOperation` when two columns have the same name (#740). Before, it kept both columns, and `join` panicked on them. `read_csv` and the other readers refuse a duplicate header in the same way.

- all crates: the public config structs, the public error enums, most other public enums and the result structs that the library builds are `#[non_exhaustive]` (#667). A later minor version can add a field or a variant without a break. Code outside the crate can no longer build such a struct with a literal, not even with `..Default::default()`, and a `match` on such an enum needs a `_` arm. Each config struct has `new()` (and `Default` where a default makes sense) and a setter for each public field. `Display` and `source()` of the error enums do not change.

  Before:

  ```rust
  let retry = RetryConfig { max_retries: 2, ..RetryConfig::default() };
  let options = CsvOptions { has_header: false, ..CsvOptions::default() };

  let label = match error {
      KitError::Timeout(_) => "timeout",
      KitError::Validation(_) => "validation",
      // ... one arm for each other variant
  };
  ```

  After:

  ```rust
  let retry = RetryConfig::new().with_max_retries(2);
  let options = CsvOptions::new().with_has_header(false);

  let label = match error {
      KitError::Timeout(_) => "timeout",
      KitError::Validation(_) => "validation",
      _ => "other",
  };
  ```

  The changed types:

  - Config structs (with `new()` and setters): kit-http `HttpClientConfig`, `client::config::RetryConfig`, `client::RetryConfig`, `host::KeepAliveConfig`, `host::HostConfig`, `protocol::ProtocolLimits`; agent `SecurityPolicy` (setters on `SecurityPolicyBuilder`), `ToolSpec`, `IssueFilter`; frame `CsvOptions`, `JsonOptions`; scikit `PeakOptions`, `StftOptions`, `FiltfiltOptions`, `HoltWintersParams`; plotkit `LineStyle`, `BarStyle`, `PointStyle`, `ChartStyle`, `Theme`. `ToolSpec` and `HoltWintersParams` have no `Default`: a tool needs a handler, and the seasonal period depends on the data. `ToolSpec::new` and `HoltWintersParams::new` take the required values.
  - Error enums: kit-core `KitError`, `ErrorCategory`; kit-http `HttpError`, `HttpErrorCategory`; agent `AgentError`; agent-graph `GraphError`; arraykit `ArrayError`; frame `FrameError`; plotkit `VizError`; scikit `LinearModelError`, `OptimizeError`, `Interp2dError`, `CubicSplineError`, `SparseError`, `TsError`.
  - Other enums: kit-core `HttpMethod`; kit-http `HttpProtocolPolicy`, `BackoffStrategy`, `HealthStatus`, `HttpProtocol`, `BodyMode`, `Auth`, `ParameterKind`, `ExtractedBody`, `ExtractedAuth`, `RequestBody`; agent `Role`, `AgentRole`, `AgentEvent`, `StreamEvent`, `TraceRecordKind`, `ApprovalResponse`, `Schema`, `IssueState`, `SyncAction`, `SessionStatus`, `FindingSeverity`, `SpecFormat`, `ChangeStatus`, `Platform`, `IssueStatus`, `IssuePriority`; agent-graph `GraphEvent`; arraykit `DType`, `AxisSlice`, `IndexMode`, `AxisIndex`; frame `Value`, `Index`, `JoinType`, `AggFunc`, `JsonOrient`; plotkit `ThemeName`, `DataSeries`, `Annotation`, `ExportFormat`, `ColumnValues`; scikit `OdeSolver`, `InterpKind`, `AggMethod`, `InterpMethod`, `FiltfiltPad`, `StftWindow`, `FilterType`.
  - Result structs that the library builds: arraykit `QrResult`, `EigResult`, `SvdResult`, `LstsqResult`, `UniqueResult`, `NormalizedSlice`; scikit `OdeResult`, `QuadResult`, `CurveFitResult`, `LinprogResult`, `MinimizeResult`, `Peak`, `StftResult`, `DescribeResult`, `TestResult`, `LjungBoxResult` (new `LjungBoxResult::new`), `DecomposeResult`, `SesResult`, `HoltResult`, `HoltWintersResult`.

- all crates: the public data records that can grow are `#[non_exhaustive]` (#669). Code outside the crate can no longer build them with a literal. Each record has a constructor with the required fields (or `Default`) and a setter for each other public field. A public field can still be read and assigned.

  Before:

  ```rust
  let call = ToolCall {
      id: "call_1".into(),
      name: "add".into(),
      arguments: json!({"a": 1}),
  };
  let response = CompletionResponse {
      content: String::new(),
      tool_calls: Some(vec![call]),
      finish_reason: "tool_calls".into(),
      usage: TokenUsage::default(),
      model: "m".into(),
      metadata: Default::default(),
  };
  ```

  After:

  ```rust
  let call = ToolCall::new("call_1", "add", json!({"a": 1}));
  let response = CompletionResponse::new("", "m")
      .with_tool_calls(vec![call])
      .with_finish_reason("tool_calls");
  ```

  The changed types:

  - agent: `ToolCall`, `ToolResult`, `Message`, `TokenUsage`, `types::AgentTeam`, `types::ReviewTicket`, `CompletionRequest`, `llm::ToolDefinition`, `CompletionResponse`, `StreamChunk`, `TraceContext`, `TraceRecord`, `ApprovalRequest`, `Issue`, `IssueComment`, `IssueSummary`, `integrations::PostedComment`, `CommitFile`, `CreatedBranch`, `CreatedCommit`, `PullRequestParams`, `CreatedPullRequest`, `integrations::ParsedClarificationResponse`, `integrations::ClarificationQuestionOption`, `SessionState`, `storage::PendingClarification`, `storage::ClarificationOption`, `Note`, `Finding`, `SessionInfo`, `SchemaMetadata`, `ValidationError`, `EvalCase`, `Dataset`, `Score`, `EvalCaseResult`, `EvalReport`, `SyncResult`, `ContextStats`, `SpecGroup`, `GroupingState`, `ToolParameter`, `tools::ToolDefinition`, `SpecProtocol`, `CodeIndexProtocol`, `ChangeProtocol`, `ProjectProtocol`, `IssueProtocol`.
  - agent-tools: `McpTool`, `McpToolCallResult`.
  - kit-http: `http::Request`, `http::Response`, `http::Cookie`, `http::MultipartField`, `request_response::Request`, `request_response::Response`, `request_response::Cookie`, `client::request::ExtractedRequest`, `host::HostCapabilities`, `protocol::NativeRequestHead`, `protocol::NativeResponseHead`, `health::HealthCheck`, `health::HealthManager`, `http_exception::HTTPException`, and the `app` types `Route`, `Endpoint`, `RouteParameter`, `Router`, `App`, `Middleware`, `CORSMiddleware`, `StaticFiles`, `Parameter`, `BackgroundTask`, `BackgroundTasks`, `StreamingResponse`.
  - plotkit: `Chart`, `SubplotGrid`, `Palette`, `axis::TickInfo`, `TextAnnotation`, `ArrowAnnotation`, `ReferenceLineAnnotation`, `RectAnnotation`, `CircleAnnotation`.

- arraykit: `Shape::with_strides` is no longer public (#677). `NdArray` stores its data in row-major order, but `NdArray::new`, `reshape`, `zeros`, `ones`, `full` and the `RandomExt` constructors kept the strides of the `Shape` as given. With other strides, `get` and `set` read the wrong cell or panicked, and `data()` and `flatten` disagreed with `get`. Build a shape with `Shape::new(dims)` or from a `Vec<usize>` or `&[usize]`. A view still has its own strides: use `ArrayView::strides`.

- plotkit: the `color` field of `LineStyle`, `BarStyle` and `PointStyle` is `Option<Color>` (#687). The default is `None`: the series takes the color of its position in the chart from `ChartStyle::palette`, so a `Theme` recolors line, bar, scatter, area, histogram and box plot series, and two series in one chart get different colors. `with_color(c)` sets `Some(c)`, and an explicit color does not change under a theme. A single series with the default style still draws in `BLUE`, the first default palette color. Before, the field was `Color` with the default `BLUE`, and every series drew in `BLUE` under every theme.

  Before:

  ```rust
  let mut style = LineStyle::new();
  style.color = RED;
  assert_eq!(style.color, RED);
  ```

  After:

  ```rust
  let style = LineStyle::new().with_color(RED);
  assert_eq!(style.color, Some(RED));
  ```

- kit-http: reqwest types are not part of the public API (#693). A later reqwest major version is then not a breaking change of kit-http. `HttpError::Reqwest(reqwest::Error)` becomes `HttpError::Transport { message, category, source }`: `message` is the text of the underlying error, `category` is its `HttpErrorCategory`, and `source` is a `Box<dyn Error + Send + Sync>` that `source()` also gives. The `Display` text stays `HTTP error: <message>`, and the error keeps no URL (#603). `HttpError` no longer implements `From<reqwest::Error>`. `ExtractedRequest::build_reqwest` and `client::response::from_reqwest_limited` are no longer public, and `client::response::from_reqwest` is removed: send a request with `HttpClient::send` or `HttpClient::execute`. The new methods `HttpError::is_timeout`, `is_connect` and `status` give the kind of an error without reqwest.

  Before:

  ```rust
  match error {
      HttpError::Reqwest(e) if e.is_timeout() => retry_later(),
      HttpError::Reqwest(e) if e.is_connect() => switch_host(),
      HttpError::Status { code: 404, .. } => not_found(),
      _ => fail(),
  }
  ```

  After:

  ```rust
  if error.is_timeout() {
      retry_later()
  } else if error.is_connect() {
      switch_host()
  } else if error.status() == Some(404) {
      not_found()
  } else {
      fail()
  }
  ```

- kit-http: `HttpError::UrlParse` holds a `String` and no longer a `url::ParseError`, so the `url` crate is not part of the public API (#723). `HttpError` no longer implements `From<url::ParseError>`. The `Display` text stays `URL parse error: <message>`.

## Breaking changes in 1.0.0-rc.1

- agent: `RunContext` is removed. Nothing in the crate made or read one (#581).
- agent: `SecurityPolicy` has a new public field, `allow_private_addresses`. With the default `false`, `WebFetchTool` no longer reaches loopback, private or link-local addresses, also when the host is in `allowed_hosts` or `allow_all_hosts` is set. Set it with `SecurityPolicyBuilder::allow_private_addresses(true)` to fetch from a local server (#607).
- kit-http: `HttpClientConfig` has a new public field, `block_private_addresses`. Code that builds the struct with a literal must add it, or use `..Default::default()` (#607).
- agent-tools: `McpBridgeTool::new` and `McpBridgeTool::from_client` take a server name and return a `Result`. A bridged tool is named `mcp__<server>__<tool>`; a tool name or a server name outside `[A-Za-z0-9_-]`, a full name longer than 64 characters, or a name listed twice is refused (#596).
- agent: `AgentBuilder::build` fails with `ConfigError` when two tools have the same name. Before, the last tool replaced the first (#596).
- agent-tools: `spawn_stdio_client` no longer gives the child the host environment and stderr. The child gets only `DEFAULT_CHILD_ENV`, and stderr goes to the null device. Use `spawn_stdio_command` to set them (#597).
- kit-http: with `follow_redirects` on, `HttpClient` no longer follows a redirect to another origin (scheme, host or port). It returns the 3xx response. Read the `Location` header and send a new request to follow it (#600).
- agent: `ReadManifestTool`, `ListFolderSummaryTool` and `EstimateTokensTool` are no longer unit structs; build them with `new()`. With the default `SecurityPolicy` they refuse every path; set a policy with `with_policy` (#592).
- agent: with the default `SecurityPolicy`, `bash`, `write_file` and `edit_file` do not run in `Agent` or `ToolExecutor` without an `Approver`. Set one with `AgentBuilder::approver` or `ToolExecutor::with_approver`, or use a policy whose `approval_required` list is empty (#590).
- agent: `ToolSpec` has a new public field, `requires_approval`. Code that builds a `ToolSpec` with a struct literal must set it; `ToolSpec::new` sets it to false.
- agent: the bash tools no longer pass the whole host environment to the shell. A command that reads another variable must name it with `BashTool::with_inherited_env` (#591).

## Types without #[non_exhaustive]

These public types stay exhaustive, because they never get a new variant or field:

- plotkit `Color` (`r`, `g`, `b`) and scikit `fft::Complex` (`re`, `im`): the fields are the value.
- scikit `SosSection` (`b`, `a`): the coefficients of one second-order section, fixed by the definition.
- scikit `Normal`, `Uniform`, `Exponential`, `Gamma`, `Beta`, `StudentT`, `ChiSquared`, `FDistribution`, `Binomial`, `Poisson`, `Geometric`: the fields are the parameters that define the distribution.
- scikit `ArimaOrder` (`p`, `d`, `q`): the order of an ARIMA model, fixed by the definition.
- scikit `Neighbor` (`index`, `distance`) and agent-graph `Edge` (`from`, `to`): a pair whose two parts are its meaning.
- agent `StreamOutput` (`Stdout`, `Stderr`): a process has these two output streams.
- plotkit `TextAnchor` (`Start`, `Middle`, `End`): the values of the SVG `text-anchor` attribute.
- plotkit `RefLineDirection` (`Horizontal`, `Vertical`): a reference line on a 2D chart has these two directions.
- scikit `DecomposeModel` and `HwSeasonal` (`Additive`, `Multiplicative`): the two seasonal models of classical decomposition and Holt-Winters.
- scikit `ConvolveMode` (`Full`, `Same`, `Valid`): the three output sizes of a convolution, as in NumPy and SciPy.
- scikit `StftScaling` (`Spectrum`, `Density`): the two scalings of `scipy.signal.stft`.
- agent `CancellationSnapshot` (`cancelled`): the snapshot carries only the cancel flag of a token, by design.
- agent `types::AgentId(String)`, kit-core `HttpStatus(u16)` and agent-tools `FnHandler(F)`: a newtype around one value.
- kit-http `RequestContext`: a unit struct with no data.
- kit-http `LoggingMiddleware`: a unit struct with no data. Callers write the bare value `LoggingMiddleware` (for example `.with(LoggingMiddleware)`), so it never gets a field.
- agent `stream::NoOpHandler` and agent `tools::AskUserTool`: unit structs with no data. Callers write the bare values (for example `registry.register(Arc::new(AskUserTool))`), so they never get a field.

## Breaking changes in 0.5.0

- agent: each timestamp field is a `time::OffsetDateTime` in UTC. Before, it was a `chrono::DateTime<Utc>`. The serialized RFC 3339 text does not change. [CHANGELOG.md](../CHANGELOG.md) names the fields.
