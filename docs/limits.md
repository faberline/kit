# Limits

These limits hold for 1.x. Each limit names the code that sets it.

The list of missing features is in the [Not there yet](../README.md#not-there-yet) section of the README.

## arraykit

- `pad`, `diff` and `gradient` accept only 1-D arrays. `rot90` accepts only 2-D arrays. Other input returns `ArrayError::InvalidOperation` (`crates/arraykit/src/array/window.rs`).
- `pad` pads with zeros only. `diff` needs `n` smaller than the array size. `gradient` needs two or more elements.
- `KitRng::binomial` takes constant time for any `n`. For `n` above 2^53 the draw is approximate, because an `f64` cannot hold `n` (`crates/arraykit/src/array/random.rs`).
- [reference-coverage.md](reference-coverage.md) lists where a result differs from NumPy, for example `norm` of a 2-D array and an index on every axis.

## frame

- A column holds one of four types: bool, i64, f64 or string (`crates/frame/src/frame/column.rs`).
- The binary table format is for kit only. It is not Parquet.
- JSON I/O needs the feature `io-extra`.

## scikit

- Some functions panic on input that SciPy rejects with an exception, for example `interp1d` with fewer than two points, `pdist` and `cdist` with an unknown metric, and `filtfilt` with a short signal. The `# Panics` section of each function says when. Run `grep -rn "# Panics" crates/scikit/src` for the list.
- `median`, `percentile`, `mode` and `describe` return NaN when the data holds a NaN. The arraykit `median`, `percentile`, `quantile`, `iqr` and `trim_mean` do the same.
- Machine learning has only `LinearRegression` and `Ridge` (feature `linear_model`).

## plotkit

- `export_chart_as` writes SVG and HTML only. PNG and PDF return `VizError::InvalidParameter` (`crates/plotkit/src/viz/export.rs`).

## agent

- A provider base URL must use https. Plain http is allowed only for `localhost`, `127.0.0.1` and `::1` (`crates/agent/src/llm/base_url.rs`).
- One server-sent event may hold at most 16 MiB. A longer event ends the stream with an error (`crates/agent/src/llm/sse.rs`).
- The web fetch tool follows at most 3 redirects, and checks each one against the policy (`crates/agent/src/tools/analysis.rs`).
- `GDocsSyncAdapter` does not use its `folder_id` argument: it is not used yet. A created doc is made in the Drive root (`crates/agent/src/sync_adapter/gdocs.rs`).
- Some sync adapter calls are not supported. They return `AgentError::NotSupported` (`crates/agent/src/sync_adapter/`).
- The token counter uses the OpenAI BPE vocabularies (tiktoken). Counts for other providers are estimates.
- `#[derive(AgentSchema)]` accepts only structs with named fields. A field can be a string, an integer, `f32`, `f64`, `bool`, `Vec<T>`, `Option<T>` or a type that also derives `AgentSchema`. A struct cannot hold a field of its own type (also inside `Vec` or `Option`), because the schema has no `$ref`; this gives a compile error when the field type is `Name`, `self::Name` or `Self`. A path with `crate::` or `super::` to the same struct, and indirect recursion (A holds B, B holds A), are not detected and are not supported: `schema()` overflows the stack. Maps, tuples, references and other generic types give a compile error (`crates/agent-derive/src/lib.rs`).
- `#[derive(AgentSchema)]` uses `#[serde(rename = "...")]` on a field and `#[serde(rename_all = "...")]` on the struct for the property names. These serde attributes give a compile error, because the schema cannot show the JSON shape they give: `flatten`, `skip`, `skip_deserializing`, `with` and `deserialize_with` on a field; `tag`, `content`, `untagged`, `transparent`, `from` and `try_from` on the struct; and the form `rename(serialize = "...", deserialize = "...")` (`crates/agent-derive/src/lib.rs`).

## agent-tools and kit-http

- The MCP client and server have a stdio transport only.
- One MCP message may hold at most 4 MiB (`MAX_MCP_MESSAGE_BYTES`, `crates/agent-tools/src/mcp_client.rs`).
- `HttpClient` reads at most `max_body_bytes` of a response body. The default is 16 MiB (`crates/kit-http/src/client/config.rs`).
- The `App` preflight checks a body against a subset of JSON Schema (`crates/kit-http/src/app/validation.rs`). It reads `anyOf`, a `type` that is one string, `properties`, `required`, `items`, `minItems`, `maxItems`, `uniqueItems`, `minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` and `multipleOf`. It ignores `enum`, `const`, `allOf`, `oneOf`, `not`, `$ref`, `additionalProperties`, a `type` that is an array, and `properties` in a schema with no `type`. A body that breaks an ignored keyword passes. Preflight does not check a parameter value against its `schema_json`.

## agent-graph

- `FileCheckpoint::save` refuses a state that does not load back from its JSON, for example a plain `f64` that is `NaN` or infinite. It returns `AgentError::InvalidArguments` and writes no file. A non-finite `f64` inside an `Option<f64>` is stored as `null` and loads as `None` (`crates/agent-graph/src/checkpoint.rs`).

## Checks

- Tests reach each line with all features, except the lines in [coverage.md](coverage.md).
- Reference tests cover only `arraykit`, `frame` and `scikit`.
