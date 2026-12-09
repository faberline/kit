# Stability promise

## Versioning

kit follows Semantic Versioning. The crates are at the release candidate `1.0.0-rc.1`. A breaking change before `1.0.0` is still possible; it is listed below. From `1.0.0` no breaking change comes before `2.0.0`.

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

Cargo feature names and package names are public API too. [release.md](release.md) lists the package names.

## Rust version

The minimum supported Rust version is `1.99.1`. It is the `rust-version` key of the workspace, and each crate inherits it. It is also the version in `rust-toolchain.toml`, so every CI job builds with it. CI tests no older compiler. A move to a newer version is a minor change.

## How a breaking change is made

Change the item, make the public API block again in the same pull request, and add a line under `Unreleased` in `CHANGELOG.md`.

## Breaking changes since 1.0.0-rc.1

- scikit: `CsrMatrix::new`, `CsrMatrix::from_coo` and `CscMatrix::new` return `Result<_, SparseError>`. They refuse a row or column index out of range, an `indptr` that does not start at 0, decreases or does not end at the entry count, and input arrays of different lengths. Before, an out-of-range index put a value into the wrong cell or panicked, and a length mismatch panicked (#654).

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

## Breaking changes in 0.5.0

- agent: each timestamp field is a `time::OffsetDateTime` in UTC. Before, it was a `chrono::DateTime<Utc>`. The serialized RFC 3339 text does not change. [CHANGELOG.md](../CHANGELOG.md) names the fields.
