//! Exact-output tests for `Schema`, `ValidationError` and `SecurityPolicy`.
//! Each test asserts an exact value or exact error text. No network call.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use agent::{
    AgentError, ApprovalRequest, ApprovalResponse, Schema, SecurityPolicy, ValidationError,
};
use serde_json::json;

fn violation(err: AgentError) -> String {
    match err {
        AgentError::SecurityViolation(m) => m,
        other => panic!("expected SecurityViolation, got {other:?}"),
    }
}

fn path_violation(err: AgentError) -> String {
    match err {
        AgentError::PathNotAllowed(m) => m,
        other => panic!("expected PathNotAllowed, got {other:?}"),
    }
}

fn command_violation(err: AgentError) -> String {
    match err {
        AgentError::CommandNotAllowed(m) => m,
        other => panic!("expected CommandNotAllowed, got {other:?}"),
    }
}

fn message_of(result: Result<(), ValidationError>) -> String {
    match result {
        Err(e) => e.message,
        Ok(()) => panic!("expected a validation error, got Ok"),
    }
}

// ---- Schema ----

#[test]
fn schema_empty_description_is_ignored() {
    assert_eq!(Schema::string().description(""), Schema::string());
}

#[test]
fn schema_metadata_calls_merge_into_one_annotation() {
    let schema = Schema::string()
        .description("d")
        .min_length(1)
        .max_length(3)
        .to_json_schema();
    assert_eq!(
        schema,
        json!({"type": "string", "description": "d", "minLength": 1, "maxLength": 3})
    );
}

#[test]
fn schema_ge_le_alias_minimum_maximum() {
    assert_eq!(
        Schema::number().ge(1.5).le(9.0).to_json_schema(),
        json!({"type": "number", "minimum": 1.5, "maximum": 9.0})
    );
}

#[test]
fn schema_non_finite_bound_is_not_emitted() {
    assert_eq!(
        Schema::number().minimum(f64::NAN).to_json_schema(),
        json!({"type": "number"})
    );
}

#[test]
fn schema_max_length_error_text() {
    let err = Schema::string()
        .max_length(2)
        .validate(&json!("abc"))
        .unwrap_err();
    assert_eq!(err.message, "expected at most 2 characters");
    assert!(err.path.is_empty());
}

#[test]
fn schema_min_length_error_text() {
    let schema = Schema::string().min_length(3);
    assert_eq!(
        message_of(schema.validate(&json!("ab"))),
        "expected at least 3 characters"
    );
    // Length counts scalar values, not bytes: "héé" has 3 scalars.
    assert_eq!(schema.validate(&json!("héé")), Ok(()));
}

#[test]
fn schema_minimum_error_text_integer_bound() {
    assert_eq!(
        message_of(Schema::integer().minimum(5.0).validate(&json!(4))),
        "expected >= 5"
    );
}

#[test]
fn schema_maximum_error_text_fraction_bound() {
    assert_eq!(
        message_of(Schema::number().maximum(2.5).validate(&json!(3.0))),
        "expected <= 2.5"
    );
    // A non-finite bound is formatted with to_string.
    assert_eq!(
        message_of(
            Schema::number()
                .minimum(f64::INFINITY)
                .validate(&json!(1.0))
        ),
        "expected >= inf"
    );
}

#[test]
fn schema_bounds_ignore_non_numbers_and_non_strings() {
    assert_eq!(Schema::string().minimum(5.0).validate(&json!("x")), Ok(()));
    assert_eq!(Schema::integer().min_length(5).validate(&json!(1)), Ok(()));
}

#[test]
fn schema_type_mismatch_messages() {
    assert_eq!(
        message_of(Schema::string().validate(&json!(1))),
        "expected string, got integer"
    );
    assert_eq!(
        message_of(Schema::integer().validate(&json!(1.5))),
        "expected integer, got number"
    );
    assert_eq!(
        message_of(Schema::number().validate(&json!("x"))),
        "expected number, got string"
    );
    assert_eq!(
        message_of(Schema::boolean().validate(&json!(null))),
        "expected boolean, got null"
    );
    assert_eq!(
        message_of(Schema::null().validate(&json!(true))),
        "expected null, got boolean"
    );
    assert_eq!(
        message_of(Schema::array(Schema::string()).validate(&json!({}))),
        "expected array, got object"
    );
    assert_eq!(
        message_of(Schema::object().build().validate(&json!([]))),
        "expected object, got array"
    );
}

#[test]
fn schema_primitives_accept_matching_values() {
    assert_eq!(Schema::string().validate(&json!("s")), Ok(()));
    assert_eq!(Schema::integer().validate(&json!(7)), Ok(()));
    assert_eq!(Schema::number().validate(&json!(7.5)), Ok(()));
    assert_eq!(Schema::boolean().validate(&json!(false)), Ok(()));
    assert_eq!(Schema::null().validate(&json!(null)), Ok(()));
    assert_eq!(Schema::integer().validate(&json!(u64::MAX)), Ok(()));
}

#[test]
fn schema_annotated_passing_values_and_inner_type_error() {
    // A value inside the length bound passes the metadata checks.
    assert_eq!(
        Schema::string().max_length(3).validate(&json!("abc")),
        Ok(())
    );
    // A wrong type fails in the inner schema before any metadata check.
    assert_eq!(
        message_of(Schema::string().max_length(3).validate(&json!(1))),
        "expected string, got integer"
    );
    // A number inside both numeric bounds passes.
    assert_eq!(
        Schema::integer()
            .minimum(1.0)
            .maximum(3.0)
            .validate(&json!(2)),
        Ok(())
    );
    assert_eq!(
        message_of(
            Schema::integer()
                .minimum(1.0)
                .maximum(3.0)
                .validate(&json!(4))
        ),
        "expected <= 3"
    );
}

#[test]
fn schema_array_all_items_valid() {
    assert_eq!(
        Schema::array(Schema::integer()).validate(&json!([1, 2])),
        Ok(())
    );
    assert_eq!(
        Schema::array(Schema::integer()).validate(&json!([])),
        Ok(())
    );
}

#[test]
fn schema_array_error_path_has_index() {
    let err = Schema::array(Schema::integer())
        .validate(&json!([1, "x"]))
        .unwrap_err();
    assert_eq!(err.path, vec!["1".to_string()]);
    assert_eq!(err.message, "expected integer, got string");
}

#[test]
fn schema_object_missing_required_path() {
    let schema = Schema::object()
        .field("a", Schema::string())
        .required(&["a"])
        .build();
    let err = schema.validate(&json!({})).unwrap_err();
    assert_eq!(err.path, vec!["a".to_string()]);
    assert_eq!(err.message, "missing required field 'a'");
}

#[test]
fn schema_object_property_error_path_and_optional_property_skipped() {
    let schema = Schema::object()
        .field("a", Schema::string())
        .field("b", Schema::integer())
        .build();
    let err = schema.validate(&json!({"b": "x"})).unwrap_err();
    assert_eq!(err.path, vec!["b".to_string()]);
    assert_eq!(schema.validate(&json!({})), Ok(()));
}

#[test]
fn schema_optional_cases() {
    let schema = Schema::optional(Schema::integer());
    assert_eq!(schema.validate(&json!(null)), Ok(()));
    assert_eq!(schema.validate(&json!(3)), Ok(()));
    assert_eq!(
        message_of(schema.validate(&json!("x"))),
        "expected integer, got string"
    );
    assert_eq!(
        schema.to_json_schema(),
        json!({"anyOf": [{"type": "null"}, {"type": "integer"}]})
    );
}

#[test]
fn schema_annotated_optional_emits_metadata_on_any_of() {
    assert_eq!(
        Schema::optional(Schema::string())
            .description("d")
            .to_json_schema(),
        json!({"anyOf": [{"type": "null"}, {"type": "string"}], "description": "d"})
    );
}

#[test]
fn schema_validation_error_display() {
    let plain = ValidationError {
        path: vec![],
        message: "m".into(),
    };
    assert_eq!(plain.to_string(), "m");
    let nested: &dyn std::error::Error = &ValidationError {
        path: vec!["a".into(), "0".into()],
        message: "m".into(),
    };
    assert_eq!(nested.to_string(), "m (at /a/0)");
}

#[test]
fn schema_required_key_emitted_in_order() {
    let schema = Schema::object()
        .field("a", Schema::string())
        .field("b", Schema::string())
        .required(&["b"])
        .required(&["a"])
        .build();
    let value = schema.to_json_schema();
    assert_eq!(
        value,
        json!({
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["b", "a"]
        })
    );
    assert_eq!(value["required"], json!(["b", "a"]));
}

// ---- SecurityPolicy ----

#[test]
fn security_check_url_cases() {
    let policy = SecurityPolicy::builder()
        .with_allowed_hosts(vec!["example.com".into()])
        .build();
    let invalid = violation(policy.check_url("not a url").unwrap_err());
    assert!(invalid.starts_with("invalid URL: "), "got {invalid}");
    assert_eq!(
        violation(policy.check_url("ftp://example.com/").unwrap_err()),
        "scheme not allowed: ftp"
    );
    assert_eq!(
        violation(policy.check_url("https://evil.test/").unwrap_err()),
        "host not allowed: evil.test"
    );
    let ok = policy.check_url("https://EXAMPLE.com/x").unwrap();
    assert_eq!(ok.host_str(), Some("example.com"));

    let permissive = SecurityPolicy::permissive();
    assert!(permissive.check_url("http://anything.test/").is_ok());
    assert_eq!(
        violation(permissive.check_url("file:///x").unwrap_err()),
        "scheme not allowed: file"
    );
}

#[test]
fn security_check_path_parent_dir_text() {
    let err = SecurityPolicy::permissive()
        .check_path(Path::new("a/../b"))
        .unwrap_err();
    assert_eq!(path_violation(err), "Path 'a/../b' contains '..'");
}

#[test]
fn security_check_path_blocked_directory() {
    let d = tempdir().unwrap();
    let secret = d.path().join("secret");
    std::fs::create_dir(&secret).unwrap();
    std::fs::write(secret.join("k.txt"), "k").unwrap();
    std::fs::write(d.path().join("ok.txt"), "o").unwrap();
    let policy = SecurityPolicy::builder()
        .with_allowed_paths(vec![d.path().to_path_buf()])
        .with_blocked_paths(vec![secret.clone()])
        .with_working_directory(d.path().to_path_buf())
        .build();
    let msg = path_violation(policy.check_path(&secret.join("k.txt")).unwrap_err());
    assert!(msg.contains("is in blocked directory"), "got {msg}");
    assert!(policy.check_path(&d.path().join("ok.txt")).is_ok());
}

#[test]
fn security_check_path_relative_joins_working_directory() {
    let d = tempdir().unwrap();
    std::fs::write(d.path().join("rel.txt"), "r").unwrap();
    let allowed = SecurityPolicy::builder()
        .with_allowed_paths(vec![d.path().to_path_buf()])
        .with_working_directory(d.path().to_path_buf())
        .build();
    assert!(allowed.check_path(Path::new("rel.txt")).is_ok());

    let none_allowed = SecurityPolicy::builder()
        .with_working_directory(d.path().to_path_buf())
        .build();
    let msg = path_violation(none_allowed.check_path(Path::new("rel.txt")).unwrap_err());
    assert!(
        msg.ends_with("is not in any allowed directory"),
        "got {msg}"
    );
}

#[test]
fn security_check_path_absolute_outside_working_directory() {
    let d1 = tempdir().unwrap();
    let d2 = tempdir().unwrap();
    std::fs::write(d2.path().join("a.txt"), "a").unwrap();
    let target = d2.path().join("a.txt");

    let outside = SecurityPolicy::builder()
        .with_working_directory(d1.path().to_path_buf())
        .allow_absolute_paths(false)
        .build();
    let msg = path_violation(outside.check_path(&target).unwrap_err());
    assert!(msg.starts_with("Absolute path '"), "got {msg}");
    assert!(
        msg.ends_with("outside working directory not allowed"),
        "got {msg}"
    );

    let under_allowed = SecurityPolicy::builder()
        .with_working_directory(d1.path().to_path_buf())
        .allow_absolute_paths(false)
        .with_allowed_paths(vec![d2.path().to_path_buf()])
        .build();
    assert!(under_allowed.check_path(&target).is_ok());

    let absolute_allowed = SecurityPolicy::builder()
        .with_working_directory(d1.path().to_path_buf())
        .allow_absolute_paths(true)
        .with_allowed_paths(vec![d2.path().to_path_buf()])
        .build();
    assert!(absolute_allowed.check_path(&target).is_ok());
}

#[test]
fn security_check_path_second_allowed_root_matches() {
    let d1 = tempdir().unwrap();
    let d2 = tempdir().unwrap();
    std::fs::write(d2.path().join("a.txt"), "a").unwrap();
    std::fs::write(d1.path().join("a.txt"), "a").unwrap();
    let policy = SecurityPolicy::builder()
        .with_allowed_paths(vec![d1.path().to_path_buf(), d2.path().to_path_buf()])
        .with_working_directory(d2.path().to_path_buf())
        .build();
    // The first root does not match, so the loop goes on to the second.
    assert!(policy.check_path(&d2.path().join("a.txt")).is_ok());
    assert!(policy.check_path(&d1.path().join("a.txt")).is_ok());
}

#[test]
fn security_check_path_allow_all_paths_returns_ok() {
    let d = tempdir().unwrap();
    std::fs::write(d.path().join("a.txt"), "x").unwrap();
    assert!(SecurityPolicy::permissive()
        .check_path(&d.path().join("a.txt"))
        .is_ok());
}

#[test]
fn security_check_path_allowed_root_that_does_not_exist() {
    let d = tempdir().unwrap();
    let policy = SecurityPolicy::builder()
        .with_allowed_paths(vec![d.path().join("missing")])
        .with_working_directory(d.path().to_path_buf())
        .build();
    assert!(policy
        .check_path(&d.path().join("missing").join("f.txt"))
        .is_ok());
}

#[test]
fn security_check_command_blocked_text_and_case() {
    let policy = SecurityPolicy::builder()
        .with_allowed_commands(vec!["rm".into()])
        .build();
    assert_eq!(
        command_violation(policy.check_command("RM -RF /").unwrap_err()),
        "Command contains blocked pattern: rm -rf /"
    );
    assert_eq!(
        command_violation(policy.check_command("echo hi").unwrap_err()),
        "Command 'echo' is not in the allowed list"
    );
    assert_eq!(
        command_violation(policy.check_command("").unwrap_err()),
        "Command '' is not in the allowed list"
    );
    // The permissive policy has no blocked list.
    assert!(SecurityPolicy::permissive()
        .check_command("rm -rf /")
        .is_ok());
}

#[test]
fn security_builder_setters() {
    let policy = SecurityPolicy::builder()
        .with_max_file_bytes(10)
        .with_max_fetch_bytes(20)
        .with_shell_timeout(Duration::from_secs(5))
        .with_approval_required(HashSet::from(["x".to_string()]))
        .with_blocked_commands(vec!["zap".into()])
        .with_blocked_paths(vec![PathBuf::from("/nope")])
        .with_working_directory(PathBuf::from("/w"))
        .allow_absolute_paths(true)
        .build();
    assert_eq!(policy.max_file_bytes, 10);
    assert_eq!(policy.max_fetch_bytes, 20);
    assert_eq!(policy.shell_timeout, Duration::from_secs(5));
    assert_eq!(policy.approval_required, HashSet::from(["x".to_string()]));
    assert_eq!(policy.blocked_commands, vec!["zap".to_string()]);
    assert_eq!(policy.blocked_paths, vec![PathBuf::from("/nope")]);
    assert_eq!(policy.working_directory, PathBuf::from("/w"));
    assert!(policy.allow_absolute_paths);
    assert!(policy.requires_approval("x"));
    assert!(!policy.requires_approval("bash"));
}

#[test]
fn security_default_policy_values() {
    let default = SecurityPolicy::default();
    assert_eq!(default.shell_timeout, Duration::from_secs(120));
    assert_eq!(default.file_timeout, Duration::from_secs(30));
    assert!(!default.allow_absolute_paths);
    assert_eq!(default.blocked_commands.len(), 6);
    assert_eq!(default.blocked_paths.len(), 7);

    let permissive = SecurityPolicy::permissive();
    assert_eq!(permissive.shell_timeout, Duration::from_secs(600));
    assert_eq!(permissive.file_timeout, Duration::from_secs(60));
    assert!(permissive.allow_absolute_paths);
    assert!(permissive.allow_all_hosts);
}

#[test]
fn security_approval_types_serde_round_trip() {
    assert_eq!(
        serde_json::to_value(ApprovalResponse::Denied {
            reason: Some("no".into())
        })
        .unwrap(),
        json!({"Denied": {"reason": "no"}})
    );
    assert_eq!(
        serde_json::to_value(ApprovalResponse::AlwaysApprove).unwrap(),
        json!("AlwaysApprove")
    );
    let request = ApprovalRequest {
        tool_name: "bash".into(),
        arguments: json!({"c": "ls"}),
        description: "d".into(),
        risks: vec!["r".into()],
    };
    assert_eq!(
        serde_json::to_value(&request).unwrap(),
        json!({"tool_name": "bash", "arguments": {"c": "ls"}, "description": "d", "risks": ["r"]})
    );
}

/// A temporary directory outside the default `blocked_paths`. On macOS the
/// system temp directory is under `/var` (real path `/private/var`), which the
/// default policy blocks. `/tmp` resolves to `/private/tmp`, which it does not.
fn tempdir() -> std::io::Result<tempfile::TempDir> {
    if cfg!(unix) {
        tempfile::tempdir_in("/tmp")
    } else {
        tempfile::tempdir()
    }
}
