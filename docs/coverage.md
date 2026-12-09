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

Measured as the CI job measures it (Linux). Sorted by file.

| File | Line | Reason | Why |
|---|---|---|---|
| `agent-graph/src/graph.rs` | 260 | Unreachable guard | `current` is the entry node or an edge target. The graph builder checks that each of them is a node. |
| `agent-tools/src/mcp_server.rs` | 194 | Unreachable guard | The tool result holds only strings and JSON values, so `serde_json::to_value` does not fail. |
| `agent/src/integrations/github.rs` | 34 | OS failure | The HTTP client with the default settings fails to build only when the TLS backend cannot start. |
| `agent/src/integrations/gitlab.rs` | 36 | OS failure | Same as `github.rs:34`. |
| `agent/src/integrations/jira.rs` | 38 | OS failure | Same as `github.rs:34`. |
| `agent/src/sync_adapter/confluence.rs` | 42 | OS failure | Same as `github.rs:34`. |
| `agent/src/sync_adapter/gdocs.rs` | 36 | OS failure | Same as `github.rs:34`. |
| `agent/src/tools/analysis.rs` | 265 | OS failure | Same as `github.rs:34`. |
| `agent/src/tools/analysis.rs` | 409 | OS failure | Same as `github.rs:34`, with redirects off. |
| `agent/src/tools/bash.rs` | 110 | OS failure | `child.wait()` fails only on an OS error for a child that the process started. |
| `agent/src/tools/bash.rs` | 280 | OS failure | Same as `bash.rs:110`. |
| `agent/src/tools/bash.rs` | 378-379, 381 | Test helper | `pid_gone_within_2s` retries while the process is alive. The process is gone at the first check. |
| `arraykit/src/array/linalg.rs` | 206 | Unreachable guard | `lu_decompose` returns only `InvalidOperation`, which the arm above handles. |
| `arraykit/src/array/linalg_decomp.rs` | 84 | Unreachable guard | After the `norm < 1e-14` check, `col[0] + sign * norm` has a size of at least `norm`. |
| `arraykit/src/array/linalg_decomp.rs` | 373-376 | Numeric guard | `eigh` (Jacobi) did not converge. Jacobi converges for each finite symmetric matrix. |
| `arraykit/src/array/linalg_decomp.rs` | 574 | Unreachable guard | The Householder vector is not zero after the norm check above it. |
| `arraykit/src/array/linalg_decomp.rs` | 643 | Numeric guard | `eig` (shifted QR) did not converge in the iteration limit. |
| `arraykit/src/array/linalg_decomp.rs` | 908 | Numeric guard | `svd` did not converge in the iteration limit. |
| `arraykit/src/array/linalg_decomp.rs` | 978-980 | Numeric guard | The SVD basis completion found fewer vectors than needed. The unit vectors always give enough. |
| `frame/src/frame/dataframe.rs` | 416 | Unreachable guard | `fillna` keeps each column length, so `from_columns` does not fail. |
| `frame/src/frame/dataframe.rs` | 517 | Unreachable guard | `apply` keeps each column length, so `from_columns` does not fail. |
| `frame/src/frame/io/json.rs` | 56 | Unreachable guard | Without the `arbitrary_precision` feature of `serde_json`, `as_f64` of a number is always `Some`. |
| `frame/src/frame/io/json.rs` | 199 | Unreachable guard | Serialization of a `serde_json::Value` to a string does not fail. |
| `frame/src/frame/series.rs` | 266 | Unreachable guard | The positions are below the length, so `iloc_many` does not fail. |
| `frame/src/frame/series.rs` | 275 | Unreachable guard | Same as `series.rs:266`. |
| `frame/src/frame/series.rs` | 423 | Unreachable guard | The mask has the length of the series, so `filter` does not fail. |
| `frame/src/frame/series/null_ops.rs` | 100 | Unreachable guard | Same as `series.rs:423`. |
| `kit-http/src/client/response.rs` | 81 | Unreachable guard | The match lists each `http::Version` that the `http` crate defines. The `_` arm is for a future version. |
| `scikit/src/signal/filtfilt.rs` | 114 | Unreachable guard | `unreachable!`: the pad length is 0 for `FiltfiltPad::None`, so this arm does not run. |
| `scikit/src/ts/acf.rs` | 208 | Numeric guard | Lentz method: a denominator below `1e-30`. No known input makes it. |
| `scikit/src/ts/acf.rs` | 212 | Numeric guard | Same as `acf.rs:208`, for the other denominator. |
| `scikit/src/ts/arima.rs` | 282-284 | Unreachable guard | The autocorrelation matrix of a series is positive definite, so the Levinson-Durbin denominator is not near 0. |

Count: 41 lines. Unreachable guard 18, numeric guard 11, OS failure 9, test helper 3.

### Lines that only Linux covers

A local run on macOS also misses these lines. The tests that cover them need Linux:

- `agent/src/tools/file.rs:434`: a file name that is not UTF-8. APFS refuses such a name.
- `frame/src/frame/io/csv.rs:133` and `:151`: a write error. The tests write to `/dev/full`, which macOS does not have.

### Keep the list true

Issue #560 tracks a CI check that fails when an uncovered line is not in this list.
