# Release checklist

A kit release is an annotated git tag only. Nothing is published to crates.io (owner decision). Each crate manifest sets `publish = false`, so `cargo publish` refuses to run. A test in `crates/kit-core/tests/crate_metadata.rs` keeps that line in each manifest.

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

Six package names differ from their directory name. The library names did not change, so no `use` line changes. Each dependency key in the README Install section gives the library name, so a `use` line matches the key.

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

The owner has decided not to publish. If that decision changes, these steps are needed first:

- Remove `publish = false` from each manifest, and change the test in `crate_metadata.rs`.
- Check on crates.io that each package name is free or belongs to the owner.
- Add a `version` key to the `agent` path dependency of `agentkit-graph` and `agentkit-tools`.
- Publish in dependency order: `faberline-kit-core`, `kit-http`, `arraykit`, `faberline-frame`, `scikit`, `faberline-plotkit`, `agent-derive`, `faberline-agent`, `agentkit-graph`, `agentkit-tools`.

The CI job "test: package list" runs `cargo package --list` for each crate. It checks the file list of each package. It does not publish.

## Upgrade

Tags `v0.1.0` to `v0.5.0`, `v1.0.0-rc.1`, `v1.0.0-rc.2`, `v1.0.0-rc.3`, `v1.0.0-rc.4` and `v1.0.0-rc.5` exist. Before a release tag, run the upgrade check:

```sh
python3 tools/upgrade/check.py v0.5.0 HEAD
```

The script makes a consumer crate from the five `examples/` programs as they are at the old tag. It builds and runs them with git dependencies on the old tag, then on the new commit. A failure shows a breaking change that a user meets.

The new build does not use the old sources exactly. The list `UPGRADE_EDITS` in the script has exact text replacements for them. Each entry names one breaking change and holds the edit that a user makes for it, for example `CompletionResponse { .. }` to `CompletionResponse::new(..)`. Add an entry only for a breaking change that `CHANGELOG.md` lists. The script skips an entry when its new text is already in the old source, because the break is older than the old tag. It stops when neither text is in the source. List it in `CHANGELOG.md` and `docs/stability.md`. `CHANGELOG.md` lists each breaking change. The `public_api.rs` test of each crate lists its public items.
