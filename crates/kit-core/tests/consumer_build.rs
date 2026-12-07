// A consumer crate that uses the documented install path must build offline.
// The README and the release notes must say what the Install and Upgrade sections promise.
// Only `std` and `tempfile` are used.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn readme_install_section_lists_every_crate() {
    let readme = fs::read_to_string(workspace_root().join("README.md")).expect("read README.md");
    assert!(
        readme.lines().any(|line| line == "## Install"),
        "README.md has no `## Install` section"
    );
    for name in CRATES {
        let line = format!(r#"{name} = {{ git = "https://github.com/faberline/kit" }}"#);
        assert!(
            readme.contains(&line),
            "README.md Install section lacks the line: {line}"
        );
    }
}

#[test]
fn release_doc_explains_missing_upgrade_test() {
    let doc =
        fs::read_to_string(workspace_root().join("docs/release.md")).expect("read docs/release.md");
    assert!(
        doc.lines().any(|line| line == "## Upgrade"),
        "docs/release.md has no `## Upgrade` section"
    );
    assert!(
        doc.contains("no earlier tag"),
        "docs/release.md Upgrade section does not say why there is no upgrade test"
    );
}

// Builds a consumer crate with `kit-core`, `frame` and `arraykit` as path dependencies.
// `kit_core_path` is the path of the `kit-core` dependency; the other two are the real crates.
// Returns whether `cargo build --offline` succeeded, and its stderr.
fn build_consumer(kit_core_path: &Path) -> (bool, String) {
    let root = workspace_root();
    let tmp = tempfile::tempdir().expect("create temp dir");
    let consumer = tmp.path().join("consumer");
    fs::create_dir_all(consumer.join("src")).expect("create consumer src dir");

    // TOML literal strings (single quotes) keep Windows-style backslashes as they are.
    let manifest = format!(
        r#"[package]
name = "consumer"
version = "0.0.0"
edition = "2021"

[dependencies]
kit-core = {{ package = "faberline-kit-core", path = '{}' }}
frame = {{ package = "faberline-frame", path = '{}' }}
arraykit = {{ path = '{}' }}

[workspace]
"#,
        kit_core_path.display(),
        root.join("crates/frame").display(),
        root.join("crates/arraykit").display(),
    );
    fs::write(consumer.join("Cargo.toml"), manifest).expect("write consumer Cargo.toml");
    fs::write(
        consumer.join("src/lib.rs"),
        "pub fn touch() {\n    let _ = std::any::type_name::<frame::DataFrame>();\n    let _ = std::any::type_name::<arraykit::NdArray<f64>>();\n}\n",
    )
    .expect("write consumer lib.rs");
    // Copy the workspace lock file, so the offline resolve uses the cached versions.
    fs::copy(root.join("Cargo.lock"), consumer.join("Cargo.lock")).expect("copy Cargo.lock");

    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let output = Command::new(cargo)
        .args(["build", "--offline"])
        .current_dir(&consumer)
        .env("CARGO_TARGET_DIR", tmp.path().join("target"))
        .output()
        .expect("run cargo build for the consumer crate");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn consumer_crate_builds() {
    let kit_core = workspace_root().join("crates/kit-core");
    let (ok, stderr) = build_consumer(&kit_core);
    assert!(ok, "consumer crate failed to build:\n{stderr}");
}

#[test]
fn consumer_crate_with_wrong_path_fails() {
    let tmp = tempfile::tempdir().expect("create temp dir");
    let missing = tmp.path().join("missing");
    let (ok, _stderr) = build_consumer(&missing);
    assert!(!ok, "consumer crate built with a missing kit-core path");
}
