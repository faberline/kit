//! Exact-output tests for `Schema` and `SecurityPolicy`.
//! Every test asserts an exact value or an exact error text.
//! No test makes a network call or needs a key.

use std::collections::HashSet;
use std::fmt::Debug;
use std::path::{Path, PathBuf};
use std::time::Duration;

use agent::{
    AgentError, AgentResult, ApprovalRequest, ApprovalResponse, Schema, SecurityPolicy,
    ValidationError,
};
use serde_json::json;

/// Return the text of a refusal, and fail the test for any other result.
fn refusal_text<T: Debug>(result: AgentResult<T>) -> String {
    match result {
        Err(AgentError::SecurityViolation(m))
        | Err(AgentError::PathNotAllowed(m))
        | Err(AgentError::CommandNotAllowed(m)) => m,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

// ---------------------------------------------------------------- Schema

#[test]
fn schema_empty_description_is_ignored() {
    assert_eq!(Schema::string().description(""), Schema::string());
}

#[test]
fn schema_metadata_calls_merge_into_one_annotation() {
    assert_eq!(
        Schema::string()
            .description("d")
            .min_length(1)
            .max_length(3)
            .to_json_schema(),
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
    assert_eq!(
        err,
        ValidationError {
            path: vec![],
            message: "expected at most 2 characters".to_string(),
        }
    );
}

#[test]
fn schema_min_length_error_text() {
    let err = Schema::string()
        .min_length(3)
        .validate(&json!("ab"))
        .unwrap_err();
    assert_eq!(err.message, "expected at least 3 characters");
    // Length counts Unicode scalar values, not bytes: "héé" has 3.
    assert!(Schema::string()
        .min_length(3)
        .validate(&json!("héé"))
        .is_ok());
}

#[test]
fn schema_minimum_error_text_integer_bound() {
    let err = Schema::integer()
        .minimum(5.0)
        .validate(&json!(4))
        .unwrap_err();
    assert_eq!(err.message, "expected >= 5");
}

#[test]
fn schema_maximum_error_text_fraction_bound() {
    let err = Schema::number()
        .maximum(2.5)
        .validate(&json!(3.0))
        .unwrap_err();
    assert_eq!(err.message, "expected <= 2.5");

    // A non-finite bound is formatted with `to_string`.
    let err = Schema::number()
        .minimum(f64::INFINITY)
        .validate(&json!(1.0))
        .unwrap_err();
    assert_eq!(err.message, "expected >= inf");
}

#[test]
fn schema_bounds_ignore_values_of_the_other_kind() {
    assert!(Schema::string().minimum(5.0).validate(&json!("x")).is_ok());
    assert!(Schema::integer().min_length(5).validate(&json!(1)).is_ok());
}

#[test]
fn schema_type_mismatch_messages() {
    let cases: Vec<(Schema, serde_json::Value, &str)> = vec![
        (Schema::string(), json!(1), "expected string, got integer"),
        (
            Schema::integer(),
            json!(1.5),
            "expected integer, got number",
        ),
        (Schema::number(), json!("x"), "expected number, got string"),
        (Schema::boolean(), json!(null), "expected boolean, got null"),
        (Schema::null(), json!(true), "expected null, got boolean"),
        (
            Schema::array(Schema::string()),
            json!({}),
            "expected array, got object",
        ),
        (
            Schema::object().build(),
            json!([]),
            "expected object, got array",
        ),
    ];
    for (schema, value, expected) in cases {
        let err = schema.validate(&value).unwrap_err();
        assert_eq!(err.message, expected, "value {value}");
        assert!(err.path.is_empty(), "value {value}");
    }
}

#[test]
fn schema_primitives_accept_matching_values() {
    assert!(Schema::string().validate(&json!("s")).is_ok());
    assert!(Schema::integer().validate(&json!(7)).is_ok());
    assert!(Schema::integer().validate(&json!(u64::MAX)).is_ok());
    assert!(Schema::number().validate(&json!(7)).is_ok());
    assert!(Schema::number().validate(&json!(7.5)).is_ok());
    assert!(Schema::boolean().validate(&json!(false)).is_ok());
    assert!(Schema::null().validate(&json!(null)).is_ok());
}

#[test]
fn schema_array_all_items_valid() {
    assert!(matches!(
        Schema::array(Schema::integer()).validate(&json!([1, 2])),
        Ok(())
    ));
    assert!(matches!(
        Schema::array(Schema::integer()).validate(&json!([])),
        Ok(())
    ));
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
    assert_eq!(err.message, "expected integer, got string");

    // Absent and not required: the property is skipped.
    assert!(schema.validate(&json!({})).is_ok());
}

#[test]
fn schema_optional_cases() {
    let schema = Schema::optional(Schema::integer());
    assert!(schema.validate(&json!(null)).is_ok());
    assert!(schema.validate(&json!(3)).is_ok());
    let err = schema.validate(&json!("x")).unwrap_err();
    assert_eq!(err.message, "expected integer, got string");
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
        message: "m".to_string(),
    };
    assert_eq!(plain.to_string(), "m");

    let nested = ValidationError {
        path: vec!["a".to_string(), "0".to_string()],
        message: "m".to_string(),
    };
    assert_eq!(nested.to_string(), "m (at /a/0)");

    let as_error: &dyn std::error::Error = &plain;
    assert_eq!(as_error.to_string(), "m");
}

#[test]
fn schema_required_key_emitted_in_order() {
    let schema = Schema::object()
        .field("a", Schema::string())
        .field("b", Schema::string())
        .required(&["b"])
        .required(&["a"])
        .build();
    let out = schema.to_json_schema();
    assert_eq!(
        out,
        json!({
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["b", "a"],
        })
    );
    assert_eq!(out["required"], json!(["b", "a"]));
}

// ------------------------------------------------------- SecurityPolicy

#[test]
fn security_check_url_cases() {
    let policy = SecurityPolicy::builder()
        .with_allowed_hosts(vec!["example.com".to_string()])
        .build();

    let invalid = refusal_text(policy.check_url("not a url"));
    assert!(invalid.starts_with("invalid URL: "), "got {invalid}");
    assert_eq!(
        refusal_text(policy.check_url("ftp://example.com/")),
        "scheme not allowed: ftp"
    );
    assert_eq!(
        refusal_text(policy.check_url("https://evil.test/")),
        "host not allowed: evil.test"
    );
    let ok = policy.check_url("https://EXAMPLE.com/x").unwrap();
    assert_eq!(ok.host_str(), Some("example.com"));

    let permissive = SecurityPolicy::permissive();
    assert!(permissive.check_url("http://anything.test/").is_ok());
    assert_eq!(
        refusal_text(permissive.check_url("file:///x")),
        "scheme not allowed: file"
    );
}

#[test]
fn security_check_path_parent_dir_text() {
    let err = refusal_text(SecurityPolicy::permissive().check_path(Path::new("a/../b")));
    assert_eq!(err, "Path 'a/../b' contains '..'");
}

#[test]
fn security_check_path_blocked_directory() {
    let d = tempfile::tempdir().unwrap();
    std::fs::create_dir(d.path().join("secret")).unwrap();
    let policy = SecurityPolicy::builder()
        .with_allowed_paths(vec![d.path().to_path_buf()])
        .with_blocked_paths(vec![d.path().join("secret")])
        .with_working_directory(d.path().to_path_buf())
        .build();

    let blocked = refusal_text(policy.check_path(&d.path().join("secret").join("k.txt")));
    assert!(blocked.contains("is in blocked directory"), "got {blocked}");
    assert!(policy.check_path(&d.path().join("ok.txt")).is_ok());
}

#[test]
fn security_check_path_relative_joins_working_directory() {
    let d = tempfile::tempdir().unwrap();
    let inside = SecurityPolicy::builder()
        .with_allowed_paths(vec![d.path().to_path_buf()])
        .with_working_directory(d.path().to_path_buf())
        .build();
    assert!(inside.check_path(Path::new("rel.txt")).is_ok());

    let outside = SecurityPolicy::builder()
        .with_working_directory(d.path().to_path_buf())
        .build();
    let err = refusal_text(outside.check_path(Path::new("rel.txt")));
    assert!(
        err.ends_with("is not in any allowed directory"),
        "got {err}"
    );
}

#[test]
fn security_check_path_absolute_outside_working_directory() {
    let d1 = tempfile::tempdir().unwrap();
    let d2 = tempfile::tempdir().unwrap();
    let target = d2.path().join("a.txt");

    let base = SecurityPolicy::builder()
        .with_working_directory(d1.path().to_path_buf())
        .allow_absolute_paths(false)
        .build();
    let err = refusal_text(base.check_path(&target));
    assert!(
        err.starts_with("Absolute path '")
            && err.ends_with("outside working directory not allowed"),
        "got {err}"
    );

    // The `under_allowed_root` branch: an allowed root lets the path through.
    let rooted = SecurityPolicy::builder()
        .with_working_directory(d1.path().to_path_buf())
        .with_allowed_paths(vec![d2.path().to_path_buf()])
        .allow_absolute_paths(false)
        .build();
    assert!(rooted.check_path(&target).is_ok());

    let absolute = SecurityPolicy::builder()
        .with_working_directory(d1.path().to_path_buf())
        .with_allowed_paths(vec![d2.path().to_path_buf()])
        .allow_absolute_paths(true)
        .build();
    assert!(absolute.check_path(&target).is_ok());
}

#[test]
fn security_check_path_second_allowed_root_matches() {
    let d1 = tempfile::tempdir().unwrap();
    let d2 = tempfile::tempdir().unwrap();
    let policy = SecurityPolicy::builder()
        .with_allowed_paths(vec![d1.path().to_path_buf(), d2.path().to_path_buf()])
        .with_working_directory(d2.path().to_path_buf())
        .build();
    // The first root does not contain the path, so the loop goes on to the second.
    assert!(matches!(
        policy.check_path(&d2.path().join("a.txt")),
        Ok(())
    ));
    assert!(matches!(
        policy.check_path(&d1.path().join("a.txt")),
        Ok(())
    ));
}

#[test]
fn security_check_path_allowed_root_that_does_not_exist() {
    let d = tempfile::tempdir().unwrap();
    let policy = SecurityPolicy::builder()
        .with_allowed_paths(vec![d.path().join("missing")])
        .with_working_directory(d.path().to_path_buf())
        .build();
    // The root cannot be canonicalized, so the raw path is the root.
    assert!(policy
        .check_path(&d.path().join("missing").join("f.txt"))
        .is_ok());
}

#[test]
fn security_check_command_blocked_text_and_case() {
    let policy = SecurityPolicy::builder()
        .with_allowed_commands(vec!["rm".to_string()])
        .build();

    assert_eq!(
        refusal_text(policy.check_command("RM -RF /")),
        "Command contains blocked pattern: rm -rf /"
    );
    assert_eq!(
        refusal_text(policy.check_command("echo hi")),
        "Command 'echo' is not in the allowed list"
    );
    assert_eq!(
        refusal_text(policy.check_command("")),
        "Command '' is not in the allowed list"
    );

    // The permissive policy has no blocked pattern, so `rm -rf /` passes.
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
        .with_blocked_commands(vec!["zap".to_string()])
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
            reason: Some("no".to_string()),
        })
        .unwrap(),
        json!({"Denied": {"reason": "no"}})
    );
    assert_eq!(
        serde_json::to_value(ApprovalResponse::AlwaysApprove).unwrap(),
        json!("AlwaysApprove")
    );

    let request = ApprovalRequest {
        tool_name: "bash".to_string(),
        arguments: json!({"c": "ls"}),
        description: "d".to_string(),
        risks: vec!["r".to_string()],
    };
    assert_eq!(
        serde_json::to_value(&request).unwrap(),
        json!({
            "tool_name": "bash",
            "arguments": {"c": "ls"},
            "description": "d",
            "risks": ["r"],
        })
    );
}
