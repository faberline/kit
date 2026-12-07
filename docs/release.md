# Release checklist

1. Bump `version` in `[workspace.package]` of `Cargo.toml`.
2. Move the `CHANGELOG.md` items from `Unreleased` to the new version heading.
3. Check that `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked` and `cargo deny check` are green on `main`.
4. Run `cargo publish --dry-run --locked -p faberline-kit-core`, then `cargo package --list --locked -p <crate>` for the other crates.
5. Read crates.io for each package name (open `https://crates.io/crates/<name>` for each of the eight packages, or run `cargo search <name> --limit 1`). Stop the release if a name belongs to another owner.
6. Create the annotated tag with `git tag -a vX.Y.Z -m "kit X.Y.Z"` and push it.
7. Publish with `cargo publish --locked -p <crate>` in this dependency order: `faberline-kit-core`, `kit-http`, `arraykit`, `faberline-frame`, `scikit`, `faberline-plotkit`, `agent-derive`, `faberline-agent`.

Four packages have a new name on crates.io. The library names did not change, so no `use` line changes.

| Old package name | New package name | Library name |
|---|---|---|
| `kit-core` | `faberline-kit-core` | `kit_core` |
| `frame` | `faberline-frame` | `frame` |
| `plotkit` | `faberline-plotkit` | `plotkit` |
| `agent` | `faberline-agent` | `agent` |

A dry-run publish of a crate that depends on an unpublished sibling cannot pass. So only `faberline-kit-core` has a dry-run publish. Each later crate gets its dry-run when its dependencies are on crates.io. Sibling `path` dependencies need a `version` key before the real publish.

This file does not publish anything.

## Upgrade

There is no upgrade test yet, because there is no earlier tag to upgrade from. The first tag adds one: build a consumer crate against the previous tag, then against the new one, and compare the public API test results.
