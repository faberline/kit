//! The docs of the crate must not name an agent that kit does not ship, and
//! must not link to the missing `agents` module.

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
fn docs_name_no_agent_that_kit_does_not_ship() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    assert!(!files.is_empty());
    for path in files {
        let text = fs::read_to_string(&path).expect("source file is readable");
        for name in [
            "RestructureCodebaseAgent",
            "AnalystAgent",
            "crate::agents::",
            "ReferenceCodebaseContextAgent",
            "ChangeSpecAgent",
            "CodebaseToSpecAgent",
            "RestructureIssueAgent",
            "CodeAgent",
            "Conductor",
            "agents/restructure.rs",
            "ReferenceCodebaseContextAgent",
            "ChangeSpecAgent",
            "CodebaseToSpecAgent",
            "RestructureIssueAgent",
            "CodeAgent",
            "Conductor",
            "agents/restructure.rs",
        ] {
            assert!(
                !text.contains(name),
                "{} names {name}",
                path.strip_prefix(&src).unwrap().display()
            );
        }
    }
}
