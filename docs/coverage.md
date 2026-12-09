# Line coverage

The CI `coverage` job measures line coverage of all crates with all features:

```sh
cargo llvm-cov --workspace --all-features --locked --json --summary-only
```

The `line` value in `aw.toml` is a ratchet. It only goes up.
The target is 100%.

The shared check of `line` allows 0.1 points of tolerance, so it does not see a
loss of a few lines. Kit also checks the count with no tolerance (#636):
`tools/coverage/uncovered-lines` holds the uncovered line count, and
`tools/coverage/check_uncovered.py` fails the job when the count is not that value.
It reads the summary that the shared action writes after it merges the line
coverage of all test binaries (`coverage-summary.json`), so the count is the one
that the job report shows.

- More uncovered lines fail. Add tests.
- Fewer uncovered lines also fail. Write the new count to the file in the same change.
- The file value only goes down. A pull request that raises it fails.

## Rules

- No line is excluded from the measure. Kit uses no `#[coverage(off)]`,
  no `--ignore-filename-regex` and no filter on the report.
- When a test can reach a line, the line gets a test. It does not go in the list below.
- The list below names each line that no test reaches, with the reason.
  When a change adds an uncovered line, the change adds a test or adds the line here with its reason.

## Reasons

- **Unreachable guard**: an error path or fallback that the code before it makes impossible.
  The guard stays, because it keeps the function total (no panic, no wrong result) if the code before it changes.
- **Numeric guard**: a guard against a division by zero or a non-converging iteration.
  No known input reaches it. It stays, because a wrong result is not acceptable.
- **OS failure**: an error from the operating system that a test cannot cause.
- **Test helper**: a retry path in a test helper. The test passes on its first try.

## How llvm-cov counts

These rules explain why a line can count as missed although a test runs it.

- Each test binary has its own copy of a function: the unit tests of a crate,
  each integration test file and each crate that calls a generic function.
- For each function, the summary counts the lines of its best copy only.
  So one test binary must run all lines of a function.
  The unit tests in `src/` reach private items. Thus they cover each function completely when the integration tests cannot.
- A closure is a function of its own. A closure that never runs counts as missed lines.

## Uncovered lines

Measured as the CI job measures it (Linux). Sorted by file. A row names the
file below `crates/` and the text of the line without its indentation, so an
edit above the line does not make the row wrong. A row matches each uncovered
line of its file with that text.

| File | Code | Reason | Why |
|---|---|---|---|
| `agent-graph/src/graph.rs` | `.ok_or_else(\|\| GraphError::UnknownNode(current.clone()))?;` | Unreachable guard | `current` is the entry node or an edge target. The graph builder checks that each of them is a node. |
| `agent-tools/src/mcp_server.rs` | `.map_err(\|e\| AgentError::ConfigError(format!("failed to serialize tool result: {e}")))` | Unreachable guard | The tool result holds only strings and JSON values, so `serde_json::to_value` does not fail. |
| `agent/src/integrations/github.rs` | `.map_err(\|e\| AgentError::ConfigError(format!("Failed to create HTTP client: {}", e)))?;` | OS failure | The HTTP client with the default settings fails to build only when the TLS backend cannot start. |
| `agent/src/integrations/gitlab.rs` | `.map_err(\|e\| AgentError::ConfigError(format!("Failed to create HTTP client: {}", e)))?;` | OS failure | Same as `github.rs`. |
| `agent/src/integrations/jira.rs` | `.map_err(\|e\| AgentError::ConfigError(format!("Failed to create HTTP client: {}", e)))?;` | OS failure | Same as `github.rs`. |
| `agent/src/sync_adapter/confluence.rs` | `.map_err(\|e\| AgentError::ConfigError(format!("Failed to create HTTP client: {}", e)))?;` | OS failure | Same as `github.rs`. |
| `agent/src/sync_adapter/gdocs.rs` | `.map_err(\|e\| AgentError::ConfigError(format!("Failed to create HTTP client: {}", e)))?;` | OS failure | Same as `github.rs`. |
| `agent/src/tools/analysis.rs` | `.map_err(\|e\| AgentError::ConfigError(format!("Failed to create HTTP client: {}", e)))?;` | OS failure | Same as `github.rs`. |
| `agent/src/tools/analysis.rs` | `made.map_err(\|e\| AgentError::ConfigError(format!("Failed to create HTTP client: {e}")))` | OS failure | Same as `github.rs`, with redirects off. |
| `agent/src/tools/bash.rs` | `.map_err(\|e\| AgentError::CommandFailed(format!("Command execution failed: {}", e)))?;` | OS failure | `child.wait()` fails only on an OS error for a child that the process started. |
| `agent/src/tools/bash.rs` | `.map_err(\|e\| AgentError::CommandFailed(format!("Failed to wait for command: {}", e)))?;` | OS failure | Same as the row above, in `StreamingBashTool`. |
| `agent/src/tools/bash.rs` | `}` | Test helper | `pid_gone_within_2s` retries while the process is alive. The process is gone at the first check. |
| `agent/src/tools/bash.rs` | `tokio::time::sleep(Duration::from_millis(100)).await;` | Test helper | Same as the row above. |
| `agent/src/tools/bash.rs` | `false` | Test helper | Same as the row above. |
| `arraykit/src/array/linalg.rs` | `Err(e) => return Err(e),` | Unreachable guard | `lu_decompose` returns only `InvalidOperation`, which the arm above handles. |
| `arraykit/src/array/linalg_decomp.rs` | `continue;` | Unreachable guard | Two lines. In `qr`, after the `norm < 1e-14` check, `col[0] + sign * norm` has a size of at least `norm`. In `eig`, the Householder vector is not zero after the norm check above it. |
| `arraykit/src/array/linalg_decomp.rs` | `let off = off_sq(&a);` | Numeric guard | `eigh` (Jacobi) did not converge. Jacobi converges for each finite symmetric matrix. |
| `arraykit/src/array/linalg_decomp.rs` | `if !(off == 0.0 \|\| off < 1e-30 * total) {` | Numeric guard | Same as the row above. |
| `arraykit/src/array/linalg_decomp.rs` | `return Err(ArrayError::InvalidOperation("eigh did not converge".into()));` | Numeric guard | Same as the row above. |
| `arraykit/src/array/linalg_decomp.rs` | `}` | Numeric guard | Same as the row above. |
| `arraykit/src/array/linalg_decomp.rs` | `return Err(ArrayError::InvalidOperation("eig did not converge".into()));` | Numeric guard | `eig` (shifted QR) did not converge in the iteration limit. |
| `arraykit/src/array/linalg_decomp.rs` | `return Err(ArrayError::InvalidOperation("svd did not converge".into()));` | Numeric guard | `svd` did not converge in the iteration limit. |
| `arraykit/src/array/linalg_decomp.rs` | `return Err(ArrayError::InvalidOperation(` | Numeric guard | The SVD basis completion found fewer vectors than needed. The unit vectors always give enough. |
| `arraykit/src/array/linalg_decomp.rs` | `"svd basis is incomplete".into(),` | Numeric guard | Same as the row above. |
| `arraykit/src/array/linalg_decomp.rs` | `));` | Numeric guard | Same as the row above. |
| `frame/src/frame/dataframe.rs` | `DataFrame::from_columns(columns).unwrap_or_else(\|_\| self.clone())` | Unreachable guard | Two lines. `fillna` and `apply` keep each column length, so `from_columns` does not fail. |
| `frame/src/frame/io/json.rs` | `Value::Null` | Unreachable guard | Without the `arbitrary_precision` feature of `serde_json`, `as_f64` of a number is always `Some`. |
| `frame/src/frame/io/json.rs` | `out.map_err(\|e\| FrameError::IoError(e.to_string()))` | Unreachable guard | Serialization of a `serde_json::Value` to a string does not fail. |
| `frame/src/frame/series.rs` | `.unwrap_or_else(\|_\| self.clone())` | Unreachable guard | Two lines. The positions are below the length, so `iloc_many` does not fail. |
| `frame/src/frame/series.rs` | `self.filter(&mask).unwrap_or_else(\|_\| self.clone())` | Unreachable guard | The mask has the length of the series, so `filter` does not fail. |
| `frame/src/frame/series/null_ops.rs` | `self.filter(&mask).unwrap_or_else(\|_\| self.clone())` | Unreachable guard | Same as `series.rs`. |
| `kit-http/src/client/response.rs` | `_ => return format!("{version:?}"),` | Unreachable guard | The match lists each `http::Version` that the `http` crate defines. The `_` arm is for a future version. |
| `scikit/src/signal/filtfilt.rs` | `FiltfiltPad::None => unreachable!("edge is 0 for FiltfiltPad::None"),` | Unreachable guard | The pad length is 0 for `FiltfiltPad::None`, so this arm does not run. |
| `scikit/src/ts/acf.rs` | `d = 1e-30;` | Numeric guard | Lentz method: a denominator below `1e-30`. No known input makes it. |
| `scikit/src/ts/acf.rs` | `c = 1e-30;` | Numeric guard | Same as the row above, for the other denominator. |
| `scikit/src/ts/arima.rs` | `let mut coeffs = vec![0.0; p];` | Unreachable guard | The autocorrelation matrix of a series is positive definite, so the Levinson-Durbin denominator is not near 0. |
| `scikit/src/ts/arima.rs` | `coeffs[..k - 1].copy_from_slice(&phi[k - 1][1..k]);` | Unreachable guard | Same as the row above. |
| `scikit/src/ts/arima.rs` | `return Ok(coeffs);` | Unreachable guard | Same as the row above. |

Count: 41 lines. Unreachable guard 18, numeric guard 11, OS failure 9, test helper 3.

### Lines that only Linux covers

A local run on macOS also misses these lines. The tests that cover them need Linux:

- `agent/src/tools/file.rs`: the `}` after a file name that is not UTF-8. APFS refuses such a name.
- `frame/src/frame/io/csv.rs`: the three `map_err` closures of a write error. The tests write to `/dev/full`, which macOS does not have.

### Keep the list true

The `coverage` job runs `tools/coverage/uncovered_lines.py` after the shared
action (#560). It finds the uncovered lines with the rules above: for each
function, the lines of the test binary that covers most of them. The job fails
when an uncovered line has no row here, when a row matches no uncovered line,
or when the Count line is not the number of uncovered lines. The script also
fails when its count of a file is not the count of the summary, so the list
and the measure cannot drift apart.
