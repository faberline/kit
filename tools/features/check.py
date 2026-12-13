#!/usr/bin/env python3
"""Compile each crate alone: without features, with the default features, and with each feature.

`cargo check --workspace` joins the features of all crates, so it does not show a crate that needs
a feature which it does not name. It checks only the library of each crate, and only one feature
at a time. Run it from the root of the repo:

    python3 tools/features/check.py
"""

import json
import subprocess
import sys


def combinations(package):
    """The arguments of `cargo` for each build of one package."""
    yield ["--no-default-features"]
    features = package["features"]
    if features.get("default"):
        yield []
    for name in sorted(features):
        if name != "default":
            yield ["--no-default-features", "--features", name]


def main():
    text = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
    )
    failed = []
    count = 0
    for package in json.loads(text)["packages"]:
        for args in combinations(package):
            name = " ".join(["-p", package["name"], *args])
            print(name, flush=True)
            command = ["cargo", "clippy", "--quiet", "--locked", "--lib", *name.split()]
            count += 1
            if subprocess.run([*command, "--", "-D", "warnings"]).returncode:
                failed.append(name)
    for name in failed:
        print(f"::error::does not compile alone: {name}")
    print(f"{count} builds, {len(failed)} failed")
    return 1 if failed or not count else 0


if __name__ == "__main__":
    sys.exit(main())
