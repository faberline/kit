# Limits

These limits hold for 1.x. Each limit names the code that sets it.

The list of missing features is in the [Not there yet](../README.md#not-there-yet) section of the README.

## arraykit

- `eig` can give `Ok` with real values for a complex pair, not an error, when the entries of the matrix differ by a factor of about 1e16 or more. The small eigenvalues can then be wrong. An example is `[[1e16,1e8,0],[1e8,0,-1],[0,1,0]]`: the eigenvalues are 1e16 and about -0.5±0.866i, as NumPy gives, and the result is -0.5, -0.5 and 1e16. Change the units of the matrix first, so that its entries have a similar size (`crates/arraykit/src/array/linalg_decomp.rs`).
- `pad`, `diff` and `gradient` accept only 1-D arrays. `rot90` accepts only 2-D arrays. Other input returns `ArrayError::InvalidOperation` (`crates/arraykit/src/array/window.rs`).
- The rolling sum adds the values of each window again, so its time grows with the length times the window. The rolling mean does not (`crates/arraykit/src/array/window.rs`).
- `pad` pads with zeros only. `diff` needs `n` smaller than the array size. `gradient` needs two or more elements.
- `KitRng::binomial` takes constant time for any `n`. For `n` above 2^53 the draw is approximate, because an `f64` cannot hold `n` (`crates/arraykit/src/array/random.rs`).
- `qr`, `inv`, `solve` and `det` do not check for NaN: they can return `Ok` with NaN in the result. `svd` and `eigh` return an error for a NaN (`crates/arraykit/src/array/linalg.rs`, `crates/arraykit/src/array/linalg_decomp.rs`).
- [reference-coverage.md](reference-coverage.md) lists where a result differs from NumPy, for example `norm` of a 2-D array and an index on every axis.

## frame

- The result of `pivot`, `pivot_table`, `cross_tab` and `unstack` is a full table. Its memory grows with the number of row keys times the number of column keys. For 3000 by 3000 keys from 3000 input rows, the peak memory of a release build on macOS is about 340 MB for `pivot`, `unstack` and `pivot_table`, and 170 MB for `cross_tab`. With 9 million input rows, one for each cell, the peak is about 1.8 GB for `pivot` and 2.9 GB for `pivot_table`. Each peak includes the input (`crates/frame/src/frame/dataframe.rs`, `crates/frame/src/frame/ops/reshape.rs`).
- A column holds one of four types: bool, i64, f64 or string (`crates/frame/src/frame/column.rs`).
- The binary table format is for kit only. It is not Parquet.
- JSON I/O needs the feature `io-extra`.
- A JSON integer outside the `i64` range reads as `f64`, so digits after about the 16th can change. Write such a number as a JSON string to keep it (`crates/frame/src/frame/io/json.rs`; test `an_integer_outside_i64_reads_as_a_float`).
- The JSON reader uses the last value when one object has the same name twice, as pandas does (`crates/frame/src/frame/io/json.rs`; test `the_last_of_two_values_with_one_name_counts`).
- JSON text in the form `Records` or `Values` has no column names when the table has no rows, so they are lost. The form `Columns` keeps them (`crates/frame/src/frame/io/json.rs`; test `a_table_without_rows_keeps_its_names_only_as_columns`).
- `Series::corr` of a series with itself can give 0.9999999999999999 (`crates/frame/src/frame/series.rs`).
- The workbook reader drops each blank line, also in a sheet with one column, where `read_csv` gives a null row. The workbook writer writes a Null as `null`, so a file that it makes loses no row (`crates/frame/src/frame/io/workbook.rs`; test `crlf_input_and_blank_lines_read_back`).
- `write_csv_with_options` quotes a number or a boolean that holds the delimiter, such as a float with the delimiter `.`. `read_csv` reads a quoted field as text, so such a column comes back as text (`crates/frame/src/frame/io/csv.rs`; test `a_number_that_holds_the_delimiter_is_quoted`).

## scikit

- Some functions panic on input that SciPy rejects with an exception, for example `interp1d` with fewer than two points, `pdist` and `cdist` with an unknown metric, and `filtfilt` with a short signal. The `# Panics` section of each function says when. Run `grep -rn "# Panics" crates/scikit/src` for the list.
- `median`, `percentile`, `mode` and `describe` return NaN when the data holds a NaN. `trim_mean` and the arraykit `median`, `percentile`, `quantile` and `iqr` do the same.
- The mean of floats in scikit, frame and arraykit has an error of at most about `eps * |mean| + eps^2 * sum(|x|)`, with `eps` about 2.2e-16. So values of about 1e35 that cancel can hide a mean near 1 (`crates/scikit/src/stats/descriptive.rs`; test `the_mean_is_not_exact_when_values_of_1e35_cancel`).
- `Beta::pdf` and `FDistribution::pdf` can give 0, NaN or a wrong value for an `x` above 0 and below 2.2e-308 (`crates/scikit/src/stats/distributions.rs`; test `a_density_below_the_smallest_normal_number_can_be_wrong`).
- `interp1d` with `CubicSpline` is a natural spline. The `cubic` of SciPy is a not-a-knot spline, and its values differ (`crates/scikit/src/interpolate/interp.rs`).
- `curve_fit` with `xdata` far from 0 for their spread, such as Unix times, can end with `success = false`, or with `success = true` and wrong parameters. An example is the line `a * t + b` with ten values of `t` from 1.7e9 and `p0 = [0, 0]`. A start near the result can fail too. SciPy has the same limit. Subtract a centre from `xdata` first. `ydata` far from 0 can also give `success = true` with wrong parameters. An example is the same line through `y = 1.7e12 + 1000 * t` for `t` from 0 to 10, with `p0 = [0, 0]`: the slope is about 940, not 1000. Subtract a centre from `ydata` too, and add it to `b` (`crates/scikit/src/optimize/curve_fit.rs`).
- `expanding_sum` adds the values one after the other, as `numpy.cumsum` does, so its rounding error grows with the length. One million values of 0.1 give a relative error of about 1.3e-11 (`crates/scikit/src/ts/ops.rs`).
- `expanding_std` rounds the running mean at each step, so its relative error is about `eps * |mean| / std`. Values near 1.7e9 (Unix times) with a standard deviation of 1 give about 4e-7, and values that differ only in their last digits give 100 % or more. `describe` computes the standard deviation in two passes, without this error (`crates/scikit/src/ts/ops.rs`).
- Machine learning has only `LinearRegression` and `Ridge` (feature `linear_model`).

## plotkit

- `DataSeries::surface_3d` draws the columns and rows at equal distances. The values of `x` and `y` do not change the picture. A cell with a `z` corner that is NaN, infinite or missing is not drawn, so a surface with no complete cell is empty, without an error.
- `export_chart_as` writes SVG and HTML only. PNG and PDF return `VizError::InvalidParameter` (`crates/plotkit/src/viz/export.rs`).

## agent

- A provider base URL must use https. Plain http is allowed only for `localhost`, `127.0.0.1` and `::1` (`crates/agent/src/llm/base_url.rs`).
- The stream parsers read `\n` and `\r\n` as a line break, as the providers send them. A stream with `\r` alone ends with the error that the reply is not complete (`crates/agent/src/llm/sse.rs`).
- One server-sent event may hold at most 16 MiB. A longer event ends the stream with an error (`crates/agent/src/llm/sse.rs`).
- `ClaudeProvider` does not keep the thinking blocks of a reply, so a model does not see its earlier reasoning in the next turn of a tool loop. The API accepts such a history (`crates/agent/src/llm/claude.rs`).
- The current Claude models refuse `temperature` and `top_p`. `ClaudeProvider` sends them when the request sets them, and returns the error of the API (`crates/agent/src/llm/claude.rs`).
- `OpenAIProvider` uses the chat completions endpoint. With tools it turns the reasoning of gpt-6 models off, because that endpoint needs it. A model that has tools only on the responses endpoint does not work with tools (`crates/agent/src/llm/openai.rs`).
- `list_issues` of the GitHub, GitLab and Jira integrations returns at most 100 issues, also when the limit of the filter is higher. GitHub gives pull requests in the same list: when they take the place of issues, `list_issues` reads up to 10 000 items, and then returns an error. Without a limit it returns at most 30 issues of GitHub, 20 of GitLab and 50 of Jira. Neither the list nor the result of a tool says that there are more, and the web search tool does not either. `get_comments` returns an error for an issue with more than 10 000 comments (`crates/agent/src/integrations.rs`).
- The Jira integration sends markdown as plain text: a list, a heading or a code block keeps its marks and gets no format. Each line becomes a paragraph, so a blank line is lost when the text comes back (`crates/agent/src/integrations/jira.rs`). `ConfluenceSyncAdapter` does the same, and Confluence does not show the spaces at the start of a line.
- The token count for an OpenAI model splits a run of more than 1000 characters without a space, or of spaces, so the count of such a text can differ by a few tokens (`crates/agent/src/tokenizer.rs`).
- `Agent::run` returns a text reply that the token limit cut as it is. `LLMProvider::complete` gives the reason in `finish_reason` (`crates/agent/src/agent.rs`).
- `WriteFileTool` and `EditFileTool` write the file in place, so its mode and its links stay. When the write fails in the middle, for example on a full disk or at the file timeout, the tool returns an error and the file can hold only a part of the new text (`crates/agent/src/tools/file.rs`; test `write_and_edit_keep_the_mode_and_the_hard_links`).
- The web fetch tool follows at most 3 redirects, and checks each one against the policy (`crates/agent/src/tools/analysis.rs`).
- The web fetch tool reads tags and comments as a browser does, but keeps a tag with no `>` as text. A comment or a quoted attribute value with no end hides the rest of the page, as in a browser (`crates/agent/src/tools/analysis.rs`; test `visible_text_with_angle_brackets_stays`).
- `StreamingBashTool` gives `on_output` all output that the pipes held when the shell exited, also after the time limit. A background process that writes without a pause, such as `yes &`, fills the pipes, so the call then gives about the size of the pipe and read buffers (64 KiB or more for each stream) to `on_output`. With 1 ms in `on_output` for each line, `yes y & seq 1 3000` gives about 41 000 lines and takes about 70 s (`crates/agent/src/tools/bash.rs`).
- A stream gives no token usage: `StreamChunk` has no field for it, and `OpenAIProvider` does not ask for it. `LLMProvider::complete` gives the usage (`crates/agent/src/llm/provider.rs`).
- `GeminiProvider` puts a field of `CompletionRequest::extras` at the top level of the body, except `response_mime_type` and `response_schema`. It sends no extra `model`, `messages` or `stream`. Gemini refuses a name that it does not know there, such as `max_tokens` or `temperature`. Use the fields of the request, or an extra `generationConfig` object (`crates/agent/src/llm/gemini.rs`).
- `estimate_tokens` counts 3 tokens for each line. It does not read the text, so it does not see long lines or Chinese, Japanese and Korean text. In a directory it counts each file that the policy allows, also the files in `node_modules` and `target` (`crates/agent/src/tools/estimate_tokens.rs`).
- In a pattern of `glob`, `{` and `}` are always braces. To match a name that has them, use `?` in their place (`crates/agent/src/tools/file.rs`).
- `GDocsSyncAdapter` does not use its `folder_id` argument: it is not used yet. A created doc is made in the Drive root (`crates/agent/src/sync_adapter/gdocs.rs`).
- `SyncAdapter::push_issue` and `SyncAdapter::push_spec` always create a new resource. They do not use `IssueProtocol::id` or `SpecProtocol::id` to find an existing one, and they return only `SyncAction::Created`. A second push of the same issue makes a duplicate (`crates/agent/src/sync_adapter/`).
- Some sync adapter calls are not supported. They return `AgentError::NotSupported` (`crates/agent/src/sync_adapter/`).
- The token counter uses the OpenAI BPE vocabularies (tiktoken). Counts for other providers are estimates: 4 bytes are one token, and a character of 3 or 4 bytes, such as a Chinese one, is 1.5 tokens.
- `#[derive(AgentSchema)]` accepts only structs with named fields. A field can be a string, an integer, `f32`, `f64`, `bool`, `Vec<T>`, `Option<T>` or a type that also derives `AgentSchema`. A struct cannot hold a field of its own type (also inside `Vec` or `Option`), because the schema has no `$ref`; this gives a compile error when the field type is `Name`, `self::Name` or `Self`. A path with `crate::` or `super::` to the same struct, and indirect recursion (A holds B, B holds A), are not detected and are not supported: `schema()` overflows the stack. Maps, tuples, references and other generic types give a compile error (`crates/agent-derive/src/lib.rs`).
- `#[derive(AgentSchema)]` uses `#[serde(rename = "...")]` on a field and `#[serde(rename_all = "...")]` on the struct for the property names. These serde attributes give a compile error, because the schema cannot show the JSON shape they give: `flatten`, `skip`, `skip_deserializing`, `with` and `deserialize_with` on a field; `tag`, `content`, `untagged`, `transparent`, `from` and `try_from` on the struct; and the form `rename(serialize = "...", deserialize = "...")` (`crates/agent-derive/src/lib.rs`).

## agent-tools and kit-http

- `McpServer` handles one request at a time (`crates/agent-tools/src/mcp_server.rs`).
- An `Approver` has no time limit, and the timeout of a tool does not include it. A caller that needs one puts it in the `Approver` (`crates/agent/src/security.rs`).
- `glob` compares the bytes of a name, so a name in NFC form does not match the same name in NFD form (`crates/agent/src/tools/file.rs`).
- A dropped `Graph::run` sends no event for its end (`crates/agent-graph/src/graph.rs`).
- `Score::value` can be set to a number outside 0 to 1 or to NaN. `Score::new` sets the range (`crates/agent/src/eval.rs`).
- The schema of `#[derive(AgentSchema)]` gives no range for `u8` or `u128` (`crates/agent-derive/src/lib.rs`).
- `McpBridgeTool` cuts an error text of an MCP server at 256 KiB (`MAX_BRIDGE_OUTPUT_BYTES`), without a mark (`crates/agent-tools/src/bridge.rs`).
- The MCP client and server have a stdio transport only.
- One MCP message may hold at most 4 MiB (`MAX_MCP_MESSAGE_BYTES`, `crates/agent-tools/src/mcp_client.rs`).
- `HttpClient` reads at most `max_body_bytes` of a response body. The default is 16 MiB (`crates/kit-http/src/client/config.rs`).
- The `App` preflight finds an endpoint only by its exact path. A path with parameters, such as `/items/{id}`, does not match `/items/7` (`crates/kit-http/src/app`).
- The `App` preflight checks a body against a subset of JSON Schema (`crates/kit-http/src/app/validation.rs`). It reads `anyOf`, a `type` that is one string, `properties`, `required`, `items`, `minItems`, `maxItems`, `uniqueItems`, `minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` and `multipleOf`. It ignores `enum`, `const`, `allOf`, `oneOf`, `not`, `$ref`, `additionalProperties`, a `type` that is an array, and `properties` in a schema with no `type`. A body that breaks an ignored keyword passes. A size such as `minLength` that is not an integer of 0 or more gives an error for each body; `minimum`, `maximum` and `multipleOf` with a value that is not a number have no effect. Preflight does not check a parameter value against its `schema_json`.

## agent-graph

- On a file system that does not see case, two processes that save two new keys that differ only in case, at the same moment, can replace the state of each other. In one process, the second save gives an error. `FileStorage` of agent has the same limit for session ids (`crates/agent-graph/src/checkpoint.rs`, `crates/agent/src/storage/file.rs`).
- `FileCheckpoint::save` refuses a state that does not load back from its JSON, for example a plain `f64` that is `NaN` or infinite. It returns `AgentError::InvalidArguments` and writes no file. A non-finite `f64` inside an `Option<f64>` is stored as `null` and loads as `None` (`crates/agent-graph/src/checkpoint.rs`).

## Accepted edge limits

Each section names the item, the input range, the behaviour today and the reason.
The `Test:` line names the test that pins the behaviour. A test in `kit-core` checks that each named test exists.

### KitRng poisson above 2^53

- Item: `KitRng::poisson` (`crates/arraykit/src/array/random.rs`).
- Input: `lambda` above 2^53. A `lambda` above `u64::MAX` saturates to `u64::MAX`.
- Behaviour: the draw is approximate and stays near `lambda`.
- Reason: an `f64` cannot hold every integer above 2^53.

Test: `crates/arraykit/tests/poisson_exact.rs::poisson_above_2_pow_53_stays_near_lambda`

### KitRng binomial above 2^53

- Item: `KitRng::binomial` (`crates/arraykit/src/array/random.rs`).
- Input: `n` above 2^53.
- Behaviour: the draw takes constant time and is approximate, near `n * p`.
- Reason: an `f64` cannot hold every `n` above 2^53.

Test: `crates/arraykit/tests/binomial_large_n.rs::binomial_above_2_pow_53_is_approximate_but_near_the_mean`

### scikit Binomial and Poisson cdf above 2^53

- Item: `Binomial::cdf` and `Poisson::cdf` (`crates/scikit/src/stats/distributions.rs`).
- Input: `n` or the count `k` above 2^53.
- Behaviour: the cdf takes constant time and is approximate. The error is below 1e-6 for `u64` counts.
- Reason: an `f64` cannot hold every integer above 2^53.

Test: `crates/scikit/src/stats/distributions.rs::a_cdf_of_a_count_above_2_pow_53_is_approximate`

### frame pairs the rows of two series by position

- Item: `+`, `-`, `*` and `/` of two `Series`, `Series::corr`, `DataFrame::from_columns`, `DataFrame::insert` and `DataFrame::assign` (`crates/frame/src/frame/series.rs`).
- Input: two series with different row labels, for example after a sort or a filter.
- Behaviour: the first row goes with the first row. The result has the labels of the left series or of the frame.
- Reason: a new `Series` has only the labels 0, 1, 2 and so on. With an alignment, a new column for a filtered frame would lose values.

Test: `crates/frame/src/frame/series/tests.rs::two_series_pair_their_rows_by_position`

### frame functions with a Float result above 2^53

- Item: `Series::sum`, `cumsum`, `cummax`, `cummin`, `clip`, `round` and the group `sum` (`crates/frame/src/frame/series.rs`).
- Input: an `Int` above 2^53.
- Behaviour: the result is the nearest `Float`. `min`, `max`, `sort`, `join`, `groupby` keys, `diff`, `+`, `-` and `between` use the exact integer.
- Reason: the result of these functions is `Float`, and an `f64` cannot hold every integer above 2^53.

Test: `crates/frame/tests/it/value_int_float_exact.rs::a_float_result_rounds_an_int_above_2_pow_53`

### scikit kstest_normal p-value

- Item: `kstest_normal` (`crates/scikit/src/stats/hypothesis.rs`).
- Input: 2 to 4 values, some thousand values or more, or values near 1e300 or 1e-300.
- Behaviour: with 2 to 4 values the p-value is rough (statsmodels refuses fewer than 4). For a large sample a p-value below 0.1 is too large: a true 0.05 gives 0.07 for 10,000 values and 0.10 for 1,000,000. Where the formula changes, at 0.1, the p-value can go up by 0.01 to 0.05 when the statistic gets larger. The result is NaN when the squares of the values are outside the range of `f64`.
- Reason: the formula of Dallal and Wilkinson is an approximation, and statsmodels uses the same one up to 0.1.

Test: `crates/scikit/src/stats/hypothesis.rs::the_limits_of_the_lilliefors_pvalue`

### scikit ArimaModel near the limit of a stationary model

- Item: `ArimaModel::fit` with `q > 0` (`crates/scikit/src/ts/arima.rs`).
- Input: a series whose best model is not stationary or not invertible, for example a pure wave.
- Behaviour: no partial autocorrelation of the AR or the MA part is above 0.999 in absolute value. The fit stops there. The sum of squares can have more than one minimum; the search starts at many points, but the result can still be a local minimum, mostly for a model with more coefficients than the series needs.
- Reason: outside the limit the forecast can grow without end.
- A model of a high order can end with `TsError::ConvergenceFailed`: sometimes for (4, 4) with 300 values or fewer, and often when `p + q` is above 12.

Test: `crates/scikit/src/ts/arima.rs::the_fit_stops_at_the_limit_of_a_stationary_model`

### arraykit advanced_index with two or more Fancy or Bool axes

- Item: `NdArray::advanced_index` (#1040).
- Input: two or more `Fancy` or `Bool` axes.
- Behaviour: the result is the outer product, as `numpy.ix_`. NumPy zips the lists.
- Reason: the outer product is the documented design. `docs/parity/arraykit.md` names the difference.

Test: `crates/arraykit/tests/coverage_indexing.rs::advanced_index_takes_the_outer_product_and_the_parity_row_says_so`

### scikit solve_ivp integrates forward only

- Item: `solve_ivp` (`crates/scikit/src/integrate/ode.rs`).
- Input: a time span `(t0, t1)` with `t1` below `t0`.
- Behaviour: the result has `success` set to false and holds only `t0`.
- Reason: the solvers step forward only.

Test: `crates/scikit/src/integrate/ode.rs::a_backward_span_gives_failure`

### scikit solve_ivp with a large atol

- Item: `solve_ivp` with `OdeSolver::RK45` (`crates/scikit/src/integrate/ode.rs`).
- Input: an `atol` that is not far below the state, for example 1e-6 for a concentration of 1e-9.
- Behaviour: the solver accepts each step, so the result can be far from the solution, and `success` is true.
- Reason: `atol` has the unit of the state. SciPy has the same rule, and its default is 1e-6.

Test: `crates/scikit/src/integrate/ode.rs::atol_sets_the_error_of_a_small_state`

### scikit solve_ivp can step over a short event

- Item: `solve_ivp` with `OdeSolver::RK45` (`crates/scikit/src/integrate/ode.rs`).
- Input: a derivative that does not change for a long time and then has a short event, for example a pulse of 1 at 700 in a span of 1000.
- Behaviour: the steps grow in the quiet time, up to 1/10 of the span, and one step can go over an event shorter than about 1/20 of the span. The result does not have the event, and `success` is true.
- Reason: the solver knows the derivative only at its points. SciPy has the same limit. Give a `max_step` below the length of the event.

Test: `crates/scikit/src/integrate/ode.rs::rk45_can_step_over_a_short_event_after_a_quiet_time`

### frame windows skip a NaN

- Item: `rolling`, `expanding`, `ewm`, `cumsum`, `cumprod`, `cummax` and `cummin` of a `Series`.
- Input: a `Value::Float(NaN)` that code puts into the data.
- Behaviour: they skip it, as pandas does. `sum`, `mean`, `min`, `max`, `median` and `quantile` of the whole series give NaN.
- Reason: one NaN must not remove the results of all later rows. Use `Value::Null` for a missing value. `Min` and `Max` of `resample` in scikit skip a NaN too.

Test: `crates/frame/src/frame/series/tests.rs::windows_and_cumulative_functions_skip_a_nan`

### scikit quad misses a feature between its samples

- Item: `quad` (`crates/scikit/src/integrate/quad.rs`).
- Input: an integrand with a peak or a period that is narrower than about 1/50 of the interval.
- Behaviour: all samples can miss the feature. The value and the error are then both near 0.
- Reason: the integrand is known only at the samples. Split the interval at the feature.

Test: `crates/scikit/src/integrate/quad.rs::a_peak_between_the_samples_is_not_seen`

### scikit quad needs a finite integrand

- Item: `quad` (`crates/scikit/src/integrate/quad.rs`).
- Input: an integrand that is infinite at an end of the interval, such as `1 / sqrt(x)` or `ln(x)` from 0.
- Behaviour: the value and the error are NaN or infinity. SciPy gives the integral.
- Reason: Simpson's rule evaluates the ends. Change the variable, for example `x = t * t`.

Test: `crates/scikit/src/integrate/quad.rs::an_infinite_end_needs_another_variable`

### MCP client and many messages during one request

- Item: `McpClient` (`crates/agent-tools/src/mcp_client.rs`).
- Input: a server that sends 100,000 or more notifications, for example log messages, or 100 or more other messages that nobody asked for, before it sends the response. The response to a call that the caller dropped does not count.
- Behaviour: the request returns an error (`too many unrelated messages`).
- Reason: a server must not keep the client in a loop. The client does not ask for progress messages. Set the log level of the server higher.

Test: `crates/agent-tools/tests/mcp.rs::client_stops_after_100_unrelated_messages`

### MCP client and calls that the caller dropped

- Item: `McpClient` (`crates/agent-tools/src/mcp_client.rs`).
- Input: a caller drops many calls, and the server sends no reply to them.
- Behaviour: the client keeps the id of each such request until the client is dropped, about 30 bytes for each. The list has no limit.
- Reason: a late reply to a dropped call must not count as an unrelated message. Make a new client after very many dropped calls.

Test: `crates/agent-tools/src/stdio.rs::a_call_after_many_dropped_calls_gets_its_response`

### MCP client and a late error reply without an id

- Item: `McpClient` (`crates/agent-tools/src/mcp_client.rs`).
- Input: a server that cannot read the id of a request sends an error reply with a null id, after the caller dropped that call.
- Behaviour: the next call takes the reply as its own error.
- Reason: one request is open at a time, and a reply without an id does not name its request.

Test: `crates/agent-tools/tests/mcp.rs::a_late_error_reply_without_an_id_goes_to_the_next_call`

### AgentSchema self-reference through crate:: or super::

- Item: `#[derive(AgentSchema)]` (`crates/agent-derive/src/lib.rs`).
- Input: a field whose type is the same struct, written with `crate::` or `super::`.
- Behaviour: the derive does not detect it. `schema()` overflows the stack at run time.
- Reason: the derive compares paths only by the plain name and `self::`.

Test: `crates/agent-derive/src/lib.rs::schema_crate_and_super_paths_to_the_same_struct_are_not_detected`

### kit-http preflight checks a subset of JSON Schema

- Item: `App` request preflight (`crates/kit-http/src/app/validation.rs`).
- Input: a body that breaks `enum`, `const`, `allOf`, `oneOf`, `not`, `$ref`, `additionalProperties`, a `type` array, or `properties` in a schema with no `type` (#1077).
- Behaviour: the body passes.
- Reason: preflight reads only the keywords that the doc of `App::preflight_request_json_with_context` names.

Test: `crates/kit-http/tests/it/coverage_app_validation.rs::app_validation_ignores_keywords_that_it_does_not_check`

### plotkit histogram above 10 000 bins

- Item: histogram series (`crates/plotkit/src/viz/chart.rs`) (#1217).
- Input: `bins` above 10 000.
- Behaviour: rendering returns `VizError::InvalidParameter`.
- Reason: a larger count allocates and draws without bound.

Test: `crates/plotkit/src/viz/chart.rs::a_histogram_with_too_many_bins_is_refused`

### plotkit chart with a bar series and a line series

- Item: `Chart::add_series` (`crates/plotkit/src/viz/chart.rs`) (#1659).
- Input: one chart with series that do not share axes, such as a bar series and a line series, or two box plot series.
- Behaviour: they draw their own axes in the same place, so the scales differ. Bar series share one y axis. Line, scatter and area series share one pair of axes, and so do histograms. A series of each other kind has its own axes.
- Reason: a bar series has categories on the x axis, and a line series has numbers. Use `SubplotGrid`.

Test: `crates/plotkit/src/viz/chart.rs::a_bar_and_a_line_series_draw_two_sets_of_axes`

### plotkit nice_ticks tick count above 1000

- Item: `nice_ticks` (`crates/plotkit/src/viz/axis.rs`) (#1261).
- Input: `tick_count` above 1000.
- Behaviour: the count is lowered to 1000.
- Reason: a larger count makes an unbounded number of ticks.

Test: `crates/plotkit/src/viz/axis.rs::a_huge_tick_count_is_capped`

### NdArray::sum of integers wraps on overflow

- Item: `NdArray::sum` and the methods that use it, such as `mean` (#1270).
- Input: an integer array whose sum is outside the element type.
- Behaviour: the sum wraps in every build, as NumPy does. It does not panic.
- Reason: this matches NumPy.

Test: `crates/arraykit/tests/int_wrap.rs::sum_wraps`

### Subscriber::recv reports a lag as ConfigError

- Item: `Subscriber::recv` (`crates/agent/src/events.rs`) (#1171).
- Input: a subscriber that falls behind by more events than the bus capacity.
- Behaviour: `recv` returns `AgentError::ConfigError`. The text holds the number of skipped events.
- Reason: `AgentError` has no variant for a lag.

Test: `crates/agent/src/events.rs::subscriber_lag_surfaces_typed_error`

### Rolling windows cost the length times the window

- Item: `Series::rolling` (`crates/frame/src/frame/series/window_ops.rs`) and `NdArray::rolling` (`crates/arraykit/src/array/window.rs`).
- Input: a long series with a window of some thousand values.
- Behaviour: the time grows with the length times the window. A window of 5000 over 200 000 values takes about 2 seconds.
- Reason: each window is computed from its own values, so no rounding error stays after a large value leaves the window.

Test: `crates/frame/tests/it/coverage_window.rs::rolling_has_no_error_after_a_large_value`

### scikit convolve and correlate are direct

- Item: `convolve` and `correlate` (`crates/scikit/src/signal/convolve.rs`).
- Input: two long signals.
- Behaviour: the time grows with the product of the two lengths, as for `numpy.convolve`. `scipy.signal.convolve` changes to an FFT.
- Reason: the direct sum is exact for small integers. Use `fft` and `ifft` for two long signals.

Test: `crates/scikit/src/signal/convolve.rs::a_direct_convolution_of_integers_is_exact`

## Checks

- Tests reach each line with all features, except the lines in [coverage.md](coverage.md).
- Reference tests cover only `arraykit`, `frame` and `scikit`.
