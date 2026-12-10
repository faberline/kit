//! The docs of the crate must not name things that do not exist.

use std::path::Path;

fn visit(dir: &Path, hits: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).expect("read dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            visit(&path, hits);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let text = std::fs::read_to_string(&path).expect("read file");
            for (n, line) in text.lines().enumerate() {
                let doc = line.trim_start().starts_with("//");
                if doc
                    && [
                        "kit-http-binding",
                        "BaseModel",
                        ".score/",
                        "kit.http",
                        "aggregate_status",
                        "x-constructor",
                        "Build it with [`Endpoint::route`]",
                    ]
                    .iter()
                    .any(|bad| line.contains(bad))
                {
                    hits.push(format!("{}:{}", path.display(), n + 1));
                }
            }
        }
    }
}

#[test]
fn comments_name_no_binding_crate_python_type_or_missing_spec_path() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut hits = Vec::new();
    visit(&src, &mut hits);
    assert!(hits.is_empty(), "false text in: {hits:?}");
}
