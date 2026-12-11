#!/usr/bin/env python3
"""Upgrade check: a consumer crate that builds against an old tag must also
build and run against a new commit.

The consumer is the five `examples/` programs as they are at the OLD tag. They
use the main types of arraykit, frame, scikit, plotkit and agent. The script
makes the consumer twice in a temporary directory, with git dependencies on
OLD and on NEW, then builds and runs each program.

Usage: python3 tools/upgrade/check.py OLD [NEW]

OLD is a tag, for example v0.5.0. NEW is a tag or a commit; the default is
HEAD. The script uses this repository as the git source. Cargo still reads
the crates.io index, and Cargo's offline mode refuses the git source, so do
not set it. Set CARGO_TARGET_DIR to keep the build output out of the
repository.

The new build uses the old sources with the exact text replacements in
UPGRADE_EDITS. Each entry is a breaking change that CHANGELOG.md and
docs/stability.md list, with the edit that a user makes for it. The old build
uses the old sources as they are. A replacement whose old text is not in the
source is skipped when its new text is already there (the break is older than
OLD), and is an error when neither text is there.
"""

import os
import subprocess
import sys
import tempfile

EXAMPLES = [
    ("arraykit", "linear_system"),
    ("frame", "sales_report"),
    ("plotkit", "charts"),
    ("scikit", "science_tour"),
    ("agent", "tool_agent"),
]

# (example, breaking change, old text, new text). The new build of the
# example gets new text in place of old text. Keep this list short: add an
# entry only for a breaking change that CHANGELOG.md lists.
UPGRADE_EDITS = [
    (
        "tool_agent",
        "agent: CompletionResponse is #[non_exhaustive]; build it with "
        "CompletionResponse::new (#669)",
        """    CompletionResponse {
        content: content.to_string(),
        tool_calls,
        finish_reason: "stop".into(),
        usage: Default::default(),
        model: "scripted-model".into(),
        metadata: Default::default(),
    }
""",
        """    let mut response = CompletionResponse::new(content, "scripted-model");
    response.tool_calls = tool_calls;
    response
""",
    ),
    (
        "tool_agent",
        "agent: ToolCall is #[non_exhaustive]; build it with ToolCall::new (#669)",
        """Some(vec![ToolCall {
                    id: "call_1".into(),
                    name: "add".into(),
                    arguments: serde_json::json!({"a": 19, "b": 23}),
                }]),
""",
        """Some(vec![ToolCall::new(
                    "call_1",
                    "add",
                    serde_json::json!({"a": 19, "b": 23}),
                )]),
""",
    ),
    (
        "charts",
        "plotkit: SubplotGrid::to_svg returns Result<String> (#886)",
        "let grid_svg = grid.to_svg();\n",
        'let grid_svg = grid.to_svg().expect("grid renders");\n',
    ),
]

SCIKIT_FEATURES = '["stats", "fft", "interpolate", "integrate", "optimize", "linear_model"]'


def git(*args):
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def manifest(url, rev):
    src = f'git = "{url}", rev = "{rev}"'
    bins = "".join(
        f'\n[[bin]]\nname = "{name}"\npath = "src/bin/{name}.rs"\n'
        for _, name in EXAMPLES
    )
    return f"""[package]
name = "kit-upgrade-consumer"
version = "0.0.0"
edition = "2021"
publish = false

# Not a member of the kit workspace.
[workspace]

[dependencies]
arraykit = {{ {src} }}
frame = {{ package = "faberline-frame", {src} }}
scikit = {{ {src}, features = {SCIKIT_FEATURES} }}
plotkit = {{ package = "faberline-plotkit", {src} }}
agent = {{ package = "faberline-agent", {src} }}
async-trait = "0.1"
serde = {{ version = "1.0", features = ["derive"] }}
serde_json = "1.0"
tokio = {{ version = "1.40", features = ["macros", "rt"] }}
{bins}"""


def upgraded(sources):
    """Return a copy of sources with each UPGRADE_EDITS replacement made."""
    sources = dict(sources)
    for name, change, old, new in UPGRADE_EDITS:
        if sources[name].count(old) == 0 and sources[name].count(new) == 1:
            print(f"   skip {name}: already in the old source: {change}", flush=True)
            continue
        if sources[name].count(old) != 1:
            sys.exit(f"upgrade edit not found once in {name}: {change}")
        print(f"   edit {name}: {change}", flush=True)
        sources[name] = sources[name].replace(old, new)
    return sources


def check(url, rev, sources, label):
    with tempfile.TemporaryDirectory(prefix="kit-upgrade-") as root:
        os.makedirs(os.path.join(root, "src", "bin"))
        with open(os.path.join(root, "Cargo.toml"), "w") as f:
            f.write(manifest(url, rev))
        for name, text in sources.items():
            with open(os.path.join(root, "src", "bin", f"{name}.rs"), "w") as f:
                f.write(text)
        print(f"== {label} ({rev[:12]}): build", flush=True)
        cargo = ["cargo", "build", "--quiet", "--bins", "--manifest-path",
                 os.path.join(root, "Cargo.toml")]
        if subprocess.run(cargo).returncode != 0:
            return False
        for _, name in EXAMPLES:
            run = ["cargo", "run", "--quiet", "--bin", name, "--manifest-path",
                   os.path.join(root, "Cargo.toml")]
            result = subprocess.run(run, capture_output=True, text=True)
            status = "ok" if result.returncode == 0 else "FAILED"
            print(f"   run {name}: {status}", flush=True)
            if result.returncode != 0:
                sys.stderr.write(result.stderr)
                return False
    return True


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    old = sys.argv[1]
    new = sys.argv[2] if len(sys.argv) == 3 else "HEAD"
    url = "file://" + os.path.abspath(git("rev-parse", "--git-common-dir"))
    old_rev = git("rev-parse", f"{old}^{{commit}}")
    new_rev = git("rev-parse", f"{new}^{{commit}}")
    sources = {
        name: git("show", f"{old_rev}:crates/{crate}/examples/{name}.rs") + "\n"
        for crate, name in EXAMPLES
    }
    ok = check(url, old_rev, sources, old) and check(url, new_rev, upgraded(sources), new)
    print("upgrade check: " + ("pass" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
