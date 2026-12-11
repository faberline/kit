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
| `arraykit/src/array/linalg_decomp.rs` | `return Err(ArrayError::InvalidOperation("eigh did not converge".into()));` | Numeric guard | `eigh` (Jacobi) did not converge in 100 sweeps. Jacobi converges for each finite symmetric matrix. |
| `arraykit/src/array/linalg_decomp.rs` | `return Err(ArrayError::InvalidOperation("eig did not converge".into()));` | Numeric guard | `eig` (shifted QR) did not converge in the iteration limit. |
| `arraykit/src/array/linalg_decomp.rs` | `return Err(ArrayError::InvalidOperation("svd did not converge".into()));` | Numeric guard | `svd` did not converge in the iteration limit. |
| `arraykit/src/array/linalg_decomp.rs` | `return Err(svd_basis_incomplete());` | Numeric guard | The SVD basis completion found fewer vectors than needed. The unit vectors always give enough. |

Count: 5 lines. Unreachable guard 1, numeric guard 4, OS failure 0.

### Lines that only Linux covers

A local run on macOS also misses these lines. The tests that cover them need Linux:

- `agent/src/tools/file.rs`: the `}` after a file name that is not UTF-8. APFS refuses such a name.
- `frame/src/frame/io/csv.rs`: the three `map_err` closures of a write error. The tests write to `/dev/full`, which macOS does not have.

### OS-failure branches that no test reaches

Line coverage does not see an error branch that sits on a line that also runs
on success, such as `x.await.map_err(f)?;`. Kit checks these branches by hand
(#1295). A test reaches each branch below that is not in this list, by a closed
pipe, a failing reader or writer, a path that is a file, a name with a NUL byte,
or a file without permission.

The test for the error text of each branch is a function with a test (#1256).
No test reaches the branch itself, for this reason:

- **The OS or the TLS stack must fail, and no input makes it fail.**
  - `kit-http/src/client/client.rs`: `builder.build()` in `HttpClient::new`.
    `reqwest` fails here only when the TLS back end cannot start.
  - The same error passes through `HttpClient::new(config)?` in
    `agent/src/llm/{claude,gemini,openai,base_url}.rs`,
    `HttpClient::default_client()` in `agent/src/tools/analysis.rs`,
    and `token_client(None)?` in `agent/src/integrations/github.rs`,
    `agent/src/sync_adapter/{github,gdocs}.rs`.
  - `agent/src/tools/bash.rs`: `child.wait()` fails in `BashTool` and in
    `StreamingBashTool`. A child that this process started always has a status.
  - `agent/src/storage/file.rs`: `write_all` and `sync_all` of a new file fail
    only when the disk is full or the device fails. A test must not fill a disk.
  - `agent/src/tools/file.rs`: `read_to_end` of a regular file that opened
    fails only on a device error.
- **The task cannot fail.**
  - `agent/src/tools/file.rs`: the `.await?` of the blocking task in `GlobTool`
    and `GrepTool` fails only when the task panics.
  - `agent-tools/src/stdio.rs`: `child.stdin.take()` and `child.stdout.take()`
    give `None` only when `Stdio::piped()` was not set, and the code sets it.

### Keep the list true

The `coverage` job runs `tools/coverage/uncovered_lines.py` after the shared
action (#560). It finds the uncovered lines with the rules above: for each
function, the lines of the test binary that covers most of them. The job fails
when an uncovered line has no row here, when a row matches no uncovered line,
or when the Count line is not the number of uncovered lines. The script also
fails when its count of a file is not the count of the summary, so the list
and the measure cannot drift apart.
