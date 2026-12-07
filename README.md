# kit

Rust libraries for data analysis, machine learning and agents.

`kit` is a Cargo workspace of plain Rust crates. They have no Python binding, no
`pyo3` and no runtime dependency outside crates.io.

## Status

The crates are experimental.

Results are not yet checked against reference libraries (NumPy, pandas, SciPy).

A quality check found wrong results. Open issues track them: #3 (frame), #4 (arraykit and scikit), #5 (agent), and #1, #7 to #11 (CI and clippy).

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
| `agent` | LLM agent framework: agents, tools, LLM providers, MCP, structured output, integrations. |
| `agent-derive` | `AgentSchema` derive macro for typed agent input and output. |
| `agent-graph` (package `agentkit-graph`) | Stateful agent graph runtime. |
| `agent-tools` (package `agentkit-tools`) | MCP client and server tools for agents. |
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
```

Pin a commit with `rev = "<commit>"` for a repeatable build. All crates are `0.x` and may break between minor versions (see docs/stability.md). The repository pins its Rust toolchain in `rust-toolchain.toml`.

## Not there yet

- No autograd, neural network layers, optimizers, GPU support or model file formats.
- Machine learning has only `LinearRegression` and `Ridge` (`scikit`, feature `linear_model`). Trees, clustering, classifiers, pipelines and model selection are missing.
- No loss functions, no `DataLoader`, and no `StandardScaler`, `PCA` or `train_test_split`.
- `frame` is row-oriented, not columnar.
- In `agent`, the Claude, OpenAI and Gemini providers stream.
- No embeddings and no vector store.
- The MCP support has no stdio transport and no SSE transport.
- `arraykit` `pad`, `diff` and `gradient` support only 1-D arrays, and `rot90` supports only 2-D arrays. Other input returns an error.

## Origin and renames

These crates were copied from a private project. The history is not imported. `mambalibs-http` became `kit-http` and `mamba-core` became `kit-core`.

The package names `agentkit-graph` and `agentkit-tools` do not match their directories.

## Known gaps in checks

- CI runs `cargo clippy --workspace --all-targets -- -D warnings` (also with `--all-features`) and `cargo deny check`. Both must pass.

## Develop

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

License: MIT, see `LICENSE`.
