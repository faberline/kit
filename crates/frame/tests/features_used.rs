//! Every Cargo feature that this crate declares must change some code.
//! A feature with no `cfg` in `src` is public API that does nothing.

use std::fs;
use std::path::Path;

fn read_sources(dir: &Path, out: &mut String) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            read_sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push_str(&fs::read_to_string(&path).unwrap());
        }
    }
}

#[test]
fn every_declared_feature_is_used_by_a_cfg() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let mut sources = String::new();
    read_sources(&root.join("src"), &mut sources);
    let features: Vec<&str> = manifest
        .split("[features]")
        .nth(1)
        .unwrap_or("")
        .lines()
        .skip(1)
        .take_while(|l| !l.starts_with('['))
        .filter_map(|l| l.split_once('='))
        .map(|(name, _)| name.trim())
        .filter(|name| *name != "default")
        .collect();
    for name in features {
        let needle = format!("feature = \"{name}\"");
        assert!(
            sources.contains(&needle),
            "feature `{name}` has no cfg in src"
        );
    }
}

#[test]
fn frame_does_not_depend_on_arraykit() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let dependencies = manifest
        .split("[dependencies]")
        .nth(1)
        .unwrap()
        .split("\n[")
        .next()
        .unwrap();
    assert!(!dependencies.contains("arraykit"));
    let mut sources = String::new();
    read_sources(&root.join("src"), &mut sources);
    assert!(!sources.contains("arraykit"));
}
