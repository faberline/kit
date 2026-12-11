//! The module docs must not name issue numbers of another project, and must
//! not say that a shipped item is still to come.

use std::fs;
use std::path::Path;

fn source(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(name);
    fs::read_to_string(path).expect("source file is readable")
}

#[test]
fn docs_name_no_foreign_issue_numbers() {
    for name in [
        "lib.rs",
        "mcp_client.rs",
        "mcp_server.rs",
        "bridge.rs",
        "stdio.rs",
    ] {
        let text = source(name);
        for number in ["#2063", "#2064", "#150)", "#150 "] {
            assert!(!text.contains(number), "{name} names {number}");
        }
    }
}

#[test]
fn server_docs_do_not_call_serve_stdio_future_work() {
    let text = source("mcp_server.rs");
    assert!(!text.contains("serve_stdio_loop"));
    assert!(!text.contains("single entry point"));
}

#[test]
fn client_docs_do_not_promise_a_trait_that_grows_without_breaking() {
    let text = source("mcp_client.rs");
    assert!(!text.contains("grow without breaking"));
    assert!(text.contains("default body"));
}

#[test]
fn stability_doc_names_tokio_as_public_dependency() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/stability.md");
    let text = fs::read_to_string(path).expect("stability doc is readable");
    assert!(
        text.contains("`tokio` 1.x types are public dependencies of agent-tools"),
        "docs/stability.md does not name tokio as a public dependency of agent-tools"
    );
}
