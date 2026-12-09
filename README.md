# kit

Rust libraries for data analysis, machine learning and agents.

`kit` is a Cargo workspace of plain Rust crates. They have no Python binding, no
`pyo3` and no runtime dependency outside crates.io.

## Status

The crates are experimental.

Releases are annotated git tags only. Nothing is published to crates.io, and each manifest sets `publish = false`.

Reference tests compare the numeric functions of `arraykit`, `frame` and `scikit` with NumPy, pandas, SciPy and statsmodels. CI runs them in the job "test: reference fixtures". [docs/reference-coverage.md](docs/reference-coverage.md) lists each function. `plotkit`, `agent`, `kit-http` and `kit-core` have no reference test.

Tests reach each line of the crates with all features, except the lines that [docs/coverage.md](docs/coverage.md) lists with a reason.

See [docs/parity.md](docs/parity.md) for how each crate compares with its reference library.

See [docs/stability.md](docs/stability.md), [docs/limits.md](docs/limits.md), [docs/benchmarks.md](docs/benchmarks.md) and [CHANGELOG.md](CHANGELOG.md).

Report a vulnerability as described in [SECURITY.md](SECURITY.md).

The threat model is in [docs/threat-model.md](docs/threat-model.md).

## Crates

| Crate | What it is |
| --- | --- |
| `arraykit` | N-dimensional arrays (inspired by NumPy): shapes, broadcasting, linear algebra basics. |
| `frame` | DataFrame and Series (inspired by pandas): grouping, joins, CSV and JSON I/O. |
| `scikit` | Scientific computing (inspired by SciPy), by feature: `stats`, `fft`, `signal`, `interpolate`, `optimize`, `ts`, `spatial`, `sparse`, `integrate`, `linear_model`. |
| `plotkit` | Data visualization (inspired by Matplotlib) chart model and rendering. |
| `agent` (package `faberline-agent`) | LLM agent framework: agents, tools, LLM providers (Claude, OpenAI and Gemini, each with streaming), MCP, structured output, integrations. |
| `agent-derive` | `AgentSchema` derive macro for typed agent input and output. |
| `agent-graph` (package `agentkit-graph`) | Stateful agent graph runtime. |
| `agent-tools` (package `agentkit-tools`) | MCP client and server tools for agents, with a stdio transport. |
| `kit-http` | HTTP client and server-side route model. `agent` uses it. |
| `kit-core` | Small shared error, error-sanitizing and HTTP scalar types. |

## Install

The crates are not on crates.io yet. Use a git dependency in `Cargo.toml`:

```toml
[dependencies]
kit-core = { package = "faberline-kit-core", git = "https://github.com/faberline/kit" }
kit-http = { git = "https://github.com/faberline/kit" }
arraykit = { git = "https://github.com/faberline/kit" }
frame = { package = "faberline-frame", git = "https://github.com/faberline/kit" }
scikit = { git = "https://github.com/faberline/kit" }
plotkit = { package = "faberline-plotkit", git = "https://github.com/faberline/kit" }
agent = { package = "faberline-agent", git = "https://github.com/faberline/kit" }
agent-derive = { git = "https://github.com/faberline/kit" }
agent-graph = { package = "agentkit-graph", git = "https://github.com/faberline/kit" }
agent-tools = { package = "agentkit-tools", git = "https://github.com/faberline/kit" }
```

Pin a release with `tag = "v1.0.0-rc.1"`, or a commit with `rev = "<commit>"`, for a repeatable build. The crates are at the release candidate `1.0.0-rc.1`. From `1.0.0` no breaking change comes before `2.0.0` (see docs/stability.md). The repository pins its Rust toolchain in `rust-toolchain.toml`.

## Not there yet

- No autograd, neural network layers, optimizers, GPU support or model file formats.
- Machine learning has only `LinearRegression` and `Ridge` (`scikit`, feature `linear_model`). Trees, clustering, classifiers, pipelines and model selection are missing.
- No loss functions, no `DataLoader`, and no `StandardScaler`, `PCA` or `train_test_split`.
- No embeddings and no vector store.
- The MCP support has only a stdio transport. It has no SSE, HTTP or WebSocket transport. The `McpTransport` trait lets a user add one.
- `arraykit` `pad`, `diff` and `gradient` support only 1-D arrays, and `rot90` supports only 2-D arrays. Other input returns an error.
- `plotkit` exports SVG and HTML only. PNG and PDF export return an error.

[docs/limits.md](docs/limits.md) lists more limits, crate by crate.

## Origin and renames

These crates were copied from a private project. The history is not imported. `mambalibs-http` became `kit-http` and `mamba-core` became `kit-core`.

Six package names differ from their directory names. [docs/release.md](docs/release.md#package-names) lists them.

## CI checks

The `gate` job of the `ci` workflow passes only when each of these passes:

- `cargo fmt`, `cargo clippy -D warnings` (default and all features), `cargo deny check` and `cargo audit`.
- `cargo test` of the workspace (default and all features, on Linux), and of `agent`, `agent-tools` and `kit-http` on macOS.
- The five `examples/` programs (all-features job).
- Line coverage with all features, against the ratchet in `aw.toml`.
- The benchmark regression gate for `arraykit`, `frame` and `scikit`.
- `cargo package --list` of each crate. Each manifest sets `publish = false`, so nothing can be published.
- The reference fixtures.

## Develop

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
```

License: MIT, see `LICENSE`.
