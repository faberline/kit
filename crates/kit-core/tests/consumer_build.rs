// A consumer crate that uses the documented install path must build offline.
// The README and the release notes must say what the Install and Upgrade sections promise.
// Only `std` and `tempfile` are used.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// The Install lines of the README: (dependency key, package name when the key differs,
// directory below `crates/`). Cargo names the extern crate after the key, so the key must
// give the library name that the crate docs use.
const INSTALL_LINES: [(&str, Option<&str>, &str); 10] = [
    ("kit-core", Some("faberline-kit-core"), "kit-core"),
    ("kit-http", None, "kit-http"),
    ("arraykit", None, "arraykit"),
    ("frame", Some("faberline-frame"), "frame"),
    ("scikit", None, "scikit"),
    ("plotkit", Some("faberline-plotkit"), "plotkit"),
    ("agent", Some("faberline-agent"), "agent"),
    ("agent-derive", None, "agent-derive"),
    ("agentkit-graph", None, "agent-graph"),
    ("agentkit-tools", None, "agent-tools"),
];

const GIT_SOURCE: &str = r#"git = "https://github.com/faberline/kit""#;

fn install_line(key: &str, package: Option<&str>) -> String {
    match package {
        Some(pkg) => format!(r#"{key} = {{ package = "{pkg}", {GIT_SOURCE} }}"#),
        None => format!(r#"{key} = {{ {GIT_SOURCE} }}"#),
    }
}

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
    for (key, package, _dir) in INSTALL_LINES {
        let line = install_line(key, package);
        assert!(
            readme.lines().any(|l| l == line),
            "README.md Install section lacks the line: {line}"
        );
    }
}

// The library name of a crate is `[lib] name`, or the package name with `-` as `_`.
fn library_name(dir: &str) -> String {
    let manifest = fs::read_to_string(workspace_root().join("crates").join(dir).join("Cargo.toml"))
        .expect("read crate manifest");
    let value_of = |table: &str| -> Option<String> {
        let start = manifest.find(table)? + table.len();
        let body = manifest[start..].split("\n[").next()?;
        body.lines()
            .find_map(|line| line.strip_prefix("name = \""))
            .map(|rest| rest.trim_end_matches('"').to_string())
    };
    value_of("[lib]\n")
        .or_else(|| value_of("[package]\n").map(|name| name.replace('-', "_")))
        .expect("crate manifest has a name")
}

// `use <library name>::...` in a consumer needs the dependency key to give that name.
#[test]
fn readme_install_keys_give_the_library_names_of_the_crate_docs() {
    for (key, _package, dir) in INSTALL_LINES {
        assert_eq!(
            key.replace('-', "_"),
            library_name(dir),
            "the Install key `{key}` must give the library name of crates/{dir}"
        );
    }
}

// Takes the README Install lines as written, rewrites their git source to the local crate
// path, and checks that a consumer with these eight dependencies resolves with cargo.
#[test]
fn readme_install_lines_resolve() {
    let root = workspace_root();
    let readme = fs::read_to_string(root.join("README.md")).expect("read README.md");
    let tmp = tempfile::tempdir().expect("create temp dir");
    let consumer = tmp.path().join("consumer");
    fs::create_dir_all(consumer.join("src")).expect("create consumer src dir");

    let mut deps = String::new();
    for (key, _package, dir) in INSTALL_LINES {
        let prefix = format!("{key} = {{");
        let found: Vec<&str> = readme.lines().filter(|l| l.starts_with(&prefix)).collect();
        assert_eq!(
            found.len(),
            1,
            "README.md must have exactly one Install line for `{key}`"
        );
        let line = found[0];
        let start = line.find('{').expect("Install line has `{`") + 1;
        let end = line.rfind('}').expect("Install line has `}`");
        let inside = &line[start..end];
        assert!(
            inside.contains(GIT_SOURCE),
            "Install line for `{key}` lacks the git source: {line}"
        );
        // A TOML literal string (single quotes) keeps the path as it is.
        let local = format!("path = '{}'", root.join("crates").join(dir).display());
        deps.push_str(&format!(
            "{key} = {{{}}}\n",
            inside.replace(GIT_SOURCE, &local)
        ));
    }

    let manifest = format!(
        "[package]\nname = \"consumer\"\nversion = \"0.0.0\"\nedition = \"2021\"\n\n[dependencies]\n{deps}\n[workspace]\n"
    );
    fs::write(consumer.join("Cargo.toml"), manifest).expect("write consumer Cargo.toml");
    fs::write(consumer.join("src/lib.rs"), "").expect("write consumer lib.rs");
    // Copy the workspace lock file, so the offline resolve uses the cached versions.
    fs::copy(root.join("Cargo.lock"), consumer.join("Cargo.lock")).expect("copy Cargo.lock");

    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let output = Command::new(cargo)
        .args(["metadata", "--offline", "--format-version", "1"])
        .current_dir(&consumer)
        .env("CARGO_TARGET_DIR", tmp.path().join("target"))
        .output()
        .expect("run cargo metadata for the consumer crate");
    assert!(
        output.status.success(),
        "consumer crate with the README Install lines does not resolve:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn release_doc_says_how_to_check_an_upgrade() {
    let doc =
        fs::read_to_string(workspace_root().join("docs/release.md")).expect("read docs/release.md");
    assert!(
        doc.lines().any(|line| line == "## Upgrade"),
        "docs/release.md has no `## Upgrade` section"
    );
    let upgrade = &doc[doc.find("## Upgrade").expect("Upgrade section")..];
    assert!(
        upgrade.contains("python3 tools/upgrade/check.py v0.5.0 HEAD"),
        "docs/release.md Upgrade section does not give the upgrade check command"
    );
    assert!(
        workspace_root().join("tools/upgrade/check.py").is_file(),
        "the upgrade check script named in docs/release.md is missing"
    );
    assert!(
        upgrade.contains("CHANGELOG.md"),
        "docs/release.md Upgrade section does not point to CHANGELOG.md"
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
