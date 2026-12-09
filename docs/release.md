# Release checklist

A kit release is an annotated git tag. Nothing is published to crates.io. Do not run `cargo publish`: the owner has not decided to publish.

1. Open a pull request named `release: kit X.Y.Z`.
   - Set `version` in `[workspace.package]` of `Cargo.toml`.
   - Set the `version` key of each sibling `path` dependency to the same value. Find them with `grep -n 'path = ' crates/*/Cargo.toml`.
   - Run `cargo update --workspace` so that `Cargo.lock` matches. CI builds with `--locked`.
   - Move the `CHANGELOG.md` items from `Unreleased` to a new heading `## X.Y.Z - YYYY-MM-DD`.
2. Merge the pull request when the `gate` job of the `ci` workflow is green.
3. Wait for the `ci` run on the merge commit on `main`. It must be green.
4. Create the tag on that merge commit and push only the tag:

   ```sh
   git tag -a vX.Y.Z -m "kit X.Y.Z" <merge commit>
   git push origin refs/tags/vX.Y.Z
   ```

Create no GitHub Release object unless the owner asks for one.

## Package names

Six package names differ from their directory name. The library names did not change, so no `use` line changes.

| Directory | Package name | Library name |
|---|---|---|
| `crates/kit-core` | `faberline-kit-core` | `kit_core` |
| `crates/kit-http` | `kit-http` | `kit_http` |
| `crates/arraykit` | `arraykit` | `arraykit` |
| `crates/frame` | `faberline-frame` | `frame` |
| `crates/scikit` | `scikit` | `scikit` |
| `crates/plotkit` | `faberline-plotkit` | `plotkit` |
| `crates/agent` | `faberline-agent` | `agent` |
| `crates/agent-derive` | `agent-derive` | `agent_derive` |
| `crates/agent-graph` | `agentkit-graph` | `agentkit_graph` |
| `crates/agent-tools` | `agentkit-tools` | `agentkit_tools` |

## If the owner decides to publish

The CI job "test: publish dry run" checks `cargo package` for eight packages and a dry-run publish of `faberline-kit-core`. A dry-run publish of a crate that depends on an unpublished sibling cannot pass. These steps are then needed first:

- Check on crates.io that each package name is free or belongs to the owner.
- Add a `version` key to the `agent` path dependency of `agentkit-graph` and `agentkit-tools`, and add them to the publish dry-run job.
- Publish in dependency order: `faberline-kit-core`, `kit-http`, `arraykit`, `faberline-frame`, `scikit`, `faberline-plotkit`, `agent-derive`, `faberline-agent`, `agentkit-graph`, `agentkit-tools`.

## Upgrade

Tags `v0.1.0`, `v0.2.0` and `v0.3.0` exist. No automatic upgrade test exists. To check an upgrade by hand, build a small consumer crate with a git dependency on the old tag, then change `tag` to the new tag and build again. `CHANGELOG.md` lists each breaking change. The `public_api.rs` test of each crate lists its public items.
