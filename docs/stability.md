# Stability promise

## Versioning

kit follows Semantic Versioning. Crates are `0.x` now and may break between minor versions. From `1.0.0` no breaking change before `2.0.0`.

## What is public API

Every `pub` item reachable from a crate root is public API. Every crate has a public API test in its `tests/public_api.rs`:

- `kit-core`: `crates/kit-core/tests/public_api.rs`.
- `arraykit` and `frame`: covered only for their root re-exports (`DType`, `NdArray`, `Shape`; `DataFrame`, `Series`).
- `agent-graph` and `agent-tools`: covered by their `tests/public_api.rs`.
- `kit-http` and `agent-derive`: covered by their `tests/public_api.rs`.
- `plotkit`: covered by its `tests/public_api.rs` (the `plotkit::viz` surface).
- `scikit`: covered by its `tests/public_api.rs`, one test for each feature-gated module.
- `agent`: covered by its `tests/public_api.rs`.

## Minimum Rust version

`1.99.1`, the version in `rust-toolchain.toml`. Raising it is a minor change.

## How a breaking change is made

Change the item, update `crates/kit-core/tests/public_api.rs` in the same pull request, and add a line under `Unreleased` in `CHANGELOG.md`.
