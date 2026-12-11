//! Every public unit struct can be built as a bare value, so a new field would break callers.
//! docs/stability.md must list each one under "Types without #[non_exhaustive]".

use std::fs;
use std::path::{Path, PathBuf};

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("directory is readable") {
        let path = entry.expect("entry is readable").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn every_public_unit_struct_is_listed_as_exhaustive() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc =
        fs::read_to_string(root.join("docs/stability.md")).expect("stability doc is readable");
    let section = doc
        .split("## Types without #[non_exhaustive]")
        .nth(1)
        .expect("stability doc has the exhaustive-types section");
    let section = section.split("\n## ").next().unwrap_or(section);

    let mut files = Vec::new();
    for entry in fs::read_dir(root.join("crates")).expect("crates directory is readable") {
        let src = entry.expect("entry is readable").path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut files);
        }
    }

    let mut found = 0;
    let mut missing = Vec::new();
    for file in files {
        let text = fs::read_to_string(&file).expect("source is readable");
        for line in text.lines() {
            let Some(rest) = line.trim().strip_prefix("pub struct ") else {
                continue;
            };
            let Some(name) = rest.strip_suffix(';') else {
                continue;
            };
            if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                continue;
            }
            found += 1;
            if !section.contains(&format!("`{name}`")) && !section.contains(&format!("::{name}`")) {
                missing.push(format!("{} ({})", name, file.display()));
            }
        }
    }
    assert!(found >= 4, "the scan found only {found} unit structs");
    assert!(
        missing.is_empty(),
        "docs/stability.md does not list: {missing:?}"
    );
}
