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
