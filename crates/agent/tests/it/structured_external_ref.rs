//! `validate_json` resolves a schema with no network and no file access.

use agent::structured::validate_json;
use agent::AgentError;
use serde_json::json;
use std::net::TcpListener;
use std::time::Duration;

/// A listener on a free local port, and its port. It never blocks on `accept`.
fn listener() -> (TcpListener, u16) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind a local port");
    listener.set_nonblocking(true).expect("set non-blocking");
    let port = listener.local_addr().expect("local address").port();
    (listener, port)
}

/// The number of connections that reached the listener.
fn connections(listener: &TcpListener) -> usize {
    // A connect that completed is in the accept queue already.
    std::thread::sleep(Duration::from_millis(50));
    let mut count = 0;
    while listener.accept().is_ok() {
        count += 1;
    }
    count
}

fn assert_refused(result: Result<(), AgentError>) {
    match result {
        Err(AgentError::SchemaValidationError(message)) => assert!(
            message.contains("external schema reference"),
            "the error must name the cause: {message}"
        ),
        other => panic!("expected SchemaValidationError, got {other:?}"),
    }
}

#[test]
fn http_ref_is_refused_with_no_connection() {
    let (listener, port) = listener();
    let schema = json!({"$ref": format!("http://127.0.0.1:{port}/s.json")});
    assert_refused(validate_json(&json!({}), &schema));
    assert_eq!(connections(&listener), 0);
}

#[test]
fn relative_ref_below_a_remote_id_is_refused_with_no_connection() {
    let (listener, port) = listener();
    let schema = json!({
        "$id": format!("http://127.0.0.1:{port}/root.json"),
        "$ref": "other.json"
    });
    assert_refused(validate_json(&json!({}), &schema));
    assert_eq!(connections(&listener), 0);
}

#[test]
fn remote_schema_keyword_makes_no_connection() {
    let (listener, port) = listener();
    let schema = json!({
        "$schema": format!("http://127.0.0.1:{port}/meta.json"),
        "type": "string"
    });
    let result = validate_json(&json!("a"), &schema);
    assert!(
        matches!(result, Err(AgentError::SchemaValidationError(_))),
        "an unknown meta-schema is an error: {result:?}"
    );
    assert_eq!(connections(&listener), 0);
}

#[test]
fn file_ref_is_refused_and_the_file_is_not_read() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("s.json");
    std::fs::write(&path, r#"{"type":"string"}"#).expect("write the schema file");
    let schema = json!({"$ref": format!("file://{}", path.display())});
    // If the file was read, the value 1 would fail `type: string` with another message,
    // and the value "a" would pass.
    assert_refused(validate_json(&json!("a"), &schema));
    assert_refused(validate_json(&json!(1), &schema));
}

#[test]
fn file_ref_to_a_file_that_is_not_json_does_not_leak_its_text() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("secret.txt");
    std::fs::write(&path, "marker-9f3a").expect("write the file");
    let schema = json!({"$ref": format!("file://{}", path.display())});
    let message = match validate_json(&json!({}), &schema) {
        Err(AgentError::SchemaValidationError(message)) => message,
        other => panic!("expected SchemaValidationError, got {other:?}"),
    };
    assert!(!message.contains("marker-9f3a"), "{message}");
    assert!(message.contains("external schema reference"), "{message}");
}

#[test]
fn local_refs_and_defs_still_resolve() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"$ref": "#/$defs/name"},
            "next": {"$ref": "#"}
        },
        "required": ["name"],
        "$defs": {"name": {"type": "string", "minLength": 1}}
    });
    assert!(validate_json(&json!({"name": "a", "next": {"name": "b"}}), &schema).is_ok());
    assert!(validate_json(&json!({"name": ""}), &schema).is_err());
    assert!(validate_json(&json!({"name": "a", "next": {"name": 1}}), &schema).is_err());
}

#[test]
fn local_ref_below_a_remote_id_still_resolves() {
    let schema = json!({
        "$id": "https://example.com/schemas/root.json",
        "properties": {"n": {"$ref": "#/$defs/n"}, "m": {"$ref": "item.json"}},
        "$defs": {
            "n": {"type": "integer"},
            "item": {"$id": "item.json", "type": "boolean"}
        }
    });
    assert!(validate_json(&json!({"n": 1, "m": true}), &schema).is_ok());
    assert!(validate_json(&json!({"n": "x"}), &schema).is_err());
    assert!(validate_json(&json!({"m": 1}), &schema).is_err());
}

#[test]
fn bundled_meta_schemas_still_work() {
    for uri in [
        "https://json-schema.org/draft/2020-12/schema",
        "https://json-schema.org/draft/2019-09/schema",
        "http://json-schema.org/draft-07/schema#",
        "http://json-schema.org/draft-06/schema#",
        "http://json-schema.org/draft-04/schema#",
    ] {
        let schema = json!({"$schema": uri, "type": "integer"});
        assert!(validate_json(&json!(1), &schema).is_ok(), "{uri}");
        assert!(validate_json(&json!("a"), &schema).is_err(), "{uri}");
    }
    // A reference to the meta-schema of the schema's own draft resolves with no fetch.
    // `jsonschema` 0.45 does not resolve a `$ref` to the meta-schema of another draft,
    // with or without a retriever.
    let meta = json!({"$ref": "https://json-schema.org/draft/2020-12/schema"});
    let result = validate_json(&json!({"type": "string"}), &meta);
    assert!(result.is_ok(), "{result:?}");
    assert!(validate_json(&json!({"type": 1}), &meta).is_err());
}
