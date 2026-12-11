//! The docs of the crate must not cite the issue number of another project
//! (`#20NN`). The crate has no parallel branches, no visualizer, no resume and
//! no SQL store, so no doc may promise them.

use std::path::Path;

/// True when `line` holds `#20` and two decimal numerals.
fn has_foreign_issue(line: &str) -> bool {
    line.as_bytes().windows(5).any(|w| {
        w[0] == b'#'
            && w[1] == b'2'
            && w[2] == b'0'
            && w[3].is_ascii_digit()
            && w[4].is_ascii_digit()
    })
}

#[test]
fn the_detector_finds_a_foreign_issue_number() {
    assert!(has_foreign_issue("/// See (#2040)."));
    assert!(!has_foreign_issue("/// See #664 and #20."));
}

#[test]
fn source_docs_cite_no_issue_of_another_project() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut hits = Vec::new();
    for entry in std::fs::read_dir(&src).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        for (i, line) in text.lines().enumerate() {
            if has_foreign_issue(line) {
                hits.push(format!("{}:{}", path.display(), i + 1));
            }
        }
    }
    assert!(hits.is_empty(), "foreign issue numbers: {hits:?}");
}
