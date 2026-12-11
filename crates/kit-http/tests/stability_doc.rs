//! `LoggingMiddleware` is a public unit struct without `#[non_exhaustive]`. Callers write the
//! bare value `LoggingMiddleware`, so a new field would break them. docs/stability.md must list
//! it as a type that stays exhaustive.

use std::fs;
use std::path::Path;

#[test]
fn stability_doc_lists_logging_middleware_as_exhaustive() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/stability.md");
    let text = fs::read_to_string(path).expect("stability doc is readable");
    let section = text
        .split("## Types without #[non_exhaustive]")
        .nth(1)
        .expect("stability doc has the exhaustive-types section");
    let section = section.split("\n## ").next().unwrap_or(section);
    assert!(
        section.contains("kit-http `LoggingMiddleware`"),
        "docs/stability.md does not list kit-http `LoggingMiddleware` as exhaustive"
    );
}
