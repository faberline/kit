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
