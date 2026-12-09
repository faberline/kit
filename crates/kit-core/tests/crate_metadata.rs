// Every library crate that can be published carries the crates.io metadata keys
// and a README next to its manifest. Only `std` is used.

use std::fs;
use std::path::PathBuf;

const CRATES: [&str; 8] = [
    "kit-core",
    "kit-http",
    "arraykit",
    "frame",
    "scikit",
    "plotkit",
    "agent",
    "agent-derive",
];

const REQUIRED: [&str; 4] = [
    "description",
    "license.workspace = true",
    "repository.workspace = true",
    "readme = \"README.md\"",
];

#[test]
fn all_library_crates_have_publish_metadata() {
    let crates_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut problems = Vec::new();

    for name in CRATES {
        let dir = crates_dir.join(name);
        let manifest = match fs::read_to_string(dir.join("Cargo.toml")) {
            Ok(text) => text,
            Err(err) => {
                problems.push(format!("{name}: cannot read Cargo.toml: {err}"));
                continue;
            }
        };
        for key in REQUIRED {
            if !manifest.contains(key) {
                problems.push(format!("{name}: Cargo.toml has no `{key}`"));
            }
        }
        if !dir.join("README.md").is_file() {
            problems.push(format!("{name}: no README.md next to Cargo.toml"));
        }
    }

    assert!(
        problems.is_empty(),
        "publish metadata missing:\n{}",
        problems.join("\n")
    );
}

// kit releases are git tags only (docs/release.md). Each crate manifest must refuse
// `cargo publish`, so that no crate is published by mistake.
#[test]
fn every_crate_manifest_refuses_publish() {
    let crates_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut checked = 0;
    let mut problems = Vec::new();
    for entry in fs::read_dir(&crates_dir).expect("read crates dir") {
        let manifest = entry.expect("dir entry").path().join("Cargo.toml");
        let Ok(text) = fs::read_to_string(&manifest) else {
            continue;
        };
        checked += 1;
        let package = text
            .split("\n[")
            .next()
            .expect("manifest has a first table");
        if !package.lines().any(|line| line.trim() == "publish = false") {
            problems.push(manifest.display().to_string());
        }
    }
    assert_eq!(checked, 10, "expected ten crate manifests");
    assert!(
        problems.is_empty(),
        "these manifests do not set `publish = false` in [package]:\n{}",
        problems.join("\n")
    );
}

// The minimum supported Rust version is one workspace key, equal to the pinned
// toolchain (docs/stability.md). Each crate must inherit it.
#[test]
fn every_crate_inherits_the_workspace_rust_version() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let workspace = fs::read_to_string(root.join("Cargo.toml")).expect("read root manifest");
    let toolchain = fs::read_to_string(root.join("rust-toolchain.toml")).expect("read toolchain");
    let channel = toolchain
        .lines()
        .find_map(|line| line.strip_prefix("channel = "))
        .expect("rust-toolchain.toml has a channel");
    assert!(
        workspace
            .lines()
            .any(|line| line == format!("rust-version = {channel}")),
        "the workspace rust-version must equal the toolchain channel {channel}"
    );

    let mut problems = Vec::new();
    for entry in fs::read_dir(root.join("crates")).expect("read crates dir") {
        let manifest = entry.expect("dir entry").path().join("Cargo.toml");
        let Ok(text) = fs::read_to_string(&manifest) else {
            continue;
        };
        let package = text
            .split("\n[")
            .next()
            .expect("manifest has a first table");
        if !package
            .lines()
            .any(|line| line.trim() == "rust-version.workspace = true")
        {
            problems.push(manifest.display().to_string());
        }
    }
    assert!(
        problems.is_empty(),
        "these manifests do not inherit the workspace rust-version:\n{}",
        problems.join("\n")
    );
}
