//! The README and the `error_utils` docs must not say that other kit crates
//! share `KitError` or the sanitizer. Only `kit-http` uses the HTTP types.

fn read(path: &str) -> String {
    let dir = env!("CARGO_MANIFEST_DIR");
    std::fs::read_to_string(format!("{dir}/{path}")).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
fn docs_do_not_claim_shared_use_of_the_error_items() {
    let readme = read("README.md");
    let module = read("src/error_utils.rs");
    for banned in [
        "shared error and result types",
        "shared across kit crates",
        "used by multiple crates",
        "remove connection strings",
    ] {
        assert!(!readme.contains(banned), "README says: {banned}");
        assert!(!module.contains(banned), "error_utils says: {banned}");
    }
}

#[test]
fn readme_names_the_connection_strings_that_the_sanitizer_removes() {
    assert!(read("README.md").contains("MongoDB connection strings"));
}

#[test]
fn duplicates_table_does_not_claim_shared_use_of_kit_core() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let table = std::fs::read_to_string(format!("{dir}/../../docs/duplicates.md"))
        .expect("docs/duplicates.md");
    for banned in ["used by all kit crates", "shared across kit crates"] {
        assert!(!table.contains(banned), "docs/duplicates.md says: {banned}");
    }
}

/// Every section of `docs/limits.md` under "Accepted edge limits" names the
/// test that pins its behaviour as `Test: path::function`. The named file
/// must exist and must hold that function.
#[test]
fn each_accepted_edge_limit_names_an_existing_test() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let limits = read("../../docs/limits.md");
    let (_, part) = limits
        .split_once("## Accepted edge limits")
        .expect("docs/limits.md has an Accepted edge limits section");
    let part = part.split("\n## ").next().unwrap();
    let sections: Vec<&str> = part.split("\n### ").skip(1).collect();
    assert!(sections.len() >= 10, "only {} sections", sections.len());
    for section in sections {
        let title = section.lines().next().unwrap();
        let tests: Vec<&str> = section
            .lines()
            .filter_map(|l| l.strip_prefix("Test: "))
            .collect();
        assert!(!tests.is_empty(), "{title}: no Test: line");
        for test in tests {
            let spec = test.trim().trim_matches('`');
            let (path, name) = spec
                .split_once("::")
                .unwrap_or_else(|| panic!("{title}: bad test spec {spec}"));
            let source = std::fs::read_to_string(format!("{dir}/../../{path}"))
                .unwrap_or_else(|e| panic!("{title}: {path}: {e}"));
            assert!(
                source.contains(&format!("fn {name}(")),
                "{title}: {path} has no fn {name}"
            );
        }
    }
}

/// Every local Markdown file that the workspace README links to under `docs/`
/// exists and has text. An edit once left `docs/threat-model.md` empty while
/// the README still named it as the threat model.
#[test]
fn docs_linked_from_the_readme_are_not_empty() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let root = format!("{dir}/../..");
    let readme = std::fs::read_to_string(format!("{root}/README.md")).expect("README.md");
    let mut checked = 0;
    for part in readme.split("](").skip(1) {
        let target = part.split(')').next().unwrap_or("");
        let path = target.split('#').next().unwrap_or("");
        if !path.starts_with("docs/") || !path.ends_with(".md") {
            continue;
        }
        let text = std::fs::read_to_string(format!("{root}/{path}"))
            .unwrap_or_else(|e| panic!("README links to {path}: {e}"));
        assert!(
            text.trim().len() > 200,
            "README links to {path}, but the file has almost no text"
        );
        checked += 1;
    }
    assert!(checked > 0, "README links to no docs/*.md file");
}
