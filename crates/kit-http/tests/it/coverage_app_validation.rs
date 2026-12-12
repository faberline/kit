use kit_http::app::{App, Endpoint};
use serde_json::{json, Value};
use std::collections::HashMap;

fn errors_for(schema: &str, body: Value) -> Vec<String> {
    let mut app = App::new(HashMap::new());
    app.add_endpoint(Endpoint::new("POST", "/x").with_request_schema_json(schema));
    let report: Value =
        serde_json::from_str(&app.preflight_request_json("POST", "/x", body, HashMap::new()))
            .expect("report should parse");
    report["errors"]
        .as_array()
        .expect("errors array")
        .iter()
        .map(|e| e.as_str().expect("error text").to_string())
        .collect()
}

fn ok(schema: &str, body: Value) {
    let errors = errors_for(schema, body);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
}

fn err1(schema: &str, body: Value, expected: &str) {
    let errors = errors_for(schema, body);
    assert_eq!(errors, [expected.to_string()]);
}

#[test]
fn app_validation_any_of_empty_reports_error() {
    err1(
        r#"{"anyOf":[]}"#,
        json!(1),
        "$: anyOf requires at least one schema",
    );
}

#[test]
fn app_validation_any_of_second_branch_matches() {
    ok(
        r#"{"anyOf":[{"type":"string"},{"type":"integer"}]}"#,
        json!(3),
    );
}

#[test]
fn app_validation_any_of_no_branch_matches() {
    err1(
        r#"{"anyOf":[{"type":"string"},{"type":"integer"}]}"#,
        json!(true),
        "$: did not match anyOf ($: expected string, got boolean; $: expected integer, got boolean)",
    );
}

#[test]
fn app_validation_object_wrong_type() {
    err1(
        r#"{"type":"object"}"#,
        json!("x"),
        "$: expected object, got string",
    );
}

#[test]
fn app_validation_object_missing_required_field() {
    err1(
        r#"{"type":"object","required":["a","b"]}"#,
        json!({"a": 1}),
        "$.b: missing required field",
    );
}

#[test]
fn app_validation_object_required_present() {
    ok(r#"{"type":"object","required":["a"]}"#, json!({"a": 1}));
}

#[test]
fn app_validation_object_without_properties_accepts_any_fields() {
    ok(r#"{"type":"object"}"#, json!({"a": 1}));
}

#[test]
fn app_validation_object_property_wrong_type() {
    err1(
        r#"{"type":"object","properties":{"a":{"type":"integer"}}}"#,
        json!({"a": "s"}),
        "$.a: expected integer, got string",
    );
}

#[test]
fn app_validation_object_absent_optional_property_is_skipped() {
    ok(
        r#"{"type":"object","properties":{"a":{"type":"integer"}}}"#,
        json!({}),
    );
}

#[test]
fn app_validation_object_nested_array_item_path() {
    err1(
        r#"{"type":"object","properties":{"a":{"type":"array","items":{"type":"object","required":["id"]}}}}"#,
        json!({"a": [{"id": 1}, {}]}),
        "$.a[1].id: missing required field",
    );
}

#[test]
fn app_validation_array_wrong_type() {
    err1(
        r#"{"type":"array"}"#,
        json!({}),
        "$: expected array, got object",
    );
}

#[test]
fn app_validation_array_min_items() {
    err1(
        r#"{"type":"array","minItems":2}"#,
        json!([1]),
        "$: expected at least 2 items",
    );
    ok(r#"{"type":"array","minItems":2}"#, json!([1, 2]));
}

#[test]
fn app_validation_array_max_items() {
    err1(
        r#"{"type":"array","maxItems":1}"#,
        json!([1, 2]),
        "$: expected at most 1 items",
    );
    ok(r#"{"type":"array","maxItems":1}"#, json!([1]));
}

#[test]
fn app_validation_array_unique_items_reports_once() {
    err1(
        r#"{"type":"array","uniqueItems":true}"#,
        json!([1, 1, 1]),
        "$: expected unique items",
    );
    ok(r#"{"type":"array","uniqueItems":true}"#, json!([1, 2]));
}

#[test]
fn app_validation_array_unique_items_false_allows_duplicates() {
    ok(r#"{"type":"array","uniqueItems":false}"#, json!([1, 1]));
}

#[test]
fn app_validation_array_item_wrong_type() {
    err1(
        r#"{"type":"array","items":{"type":"integer"}}"#,
        json!([1, "a"]),
        "$[1]: expected integer, got string",
    );
}

#[test]
fn app_validation_string_wrong_type() {
    err1(
        r#"{"type":"string"}"#,
        json!(5),
        "$: expected string, got integer",
    );
}

#[test]
fn app_validation_string_min_length_counts_chars() {
    err1(
        r#"{"type":"string","minLength":3}"#,
        json!("ab"),
        "$: expected at least 3 characters",
    );
    ok(r#"{"type":"string","minLength":3}"#, json!("abc"));
    // Two multi-byte characters are two characters, not six bytes.
    err1(
        r#"{"type":"string","minLength":3}"#,
        json!("日本"),
        "$: expected at least 3 characters",
    );
}

#[test]
fn app_validation_string_max_length() {
    err1(
        r#"{"type":"string","maxLength":2}"#,
        json!("abc"),
        "$: expected at most 2 characters",
    );
    ok(r#"{"type":"string","maxLength":2}"#, json!("ab"));
}

#[test]
fn app_validation_string_pattern_match_and_mismatch() {
    err1(
        r#"{"type":"string","pattern":"^[a-z]+$"}"#,
        json!("A1"),
        r#"$: expected to match pattern "^[a-z]+$""#,
    );
    ok(r#"{"type":"string","pattern":"^[a-z]+$"}"#, json!("abc"));
}

#[test]
fn app_validation_string_invalid_pattern_reports_error() {
    let errors = errors_for(r#"{"type":"string","pattern":"("}"#, json!("x"));
    assert_eq!(errors.len(), 1);
    assert!(
        errors[0].starts_with(r#"$: invalid pattern "(": "#),
        "got {errors:?}"
    );
}

#[test]
fn app_validation_integer_rejects_fraction_and_wrong_type() {
    err1(
        r#"{"type":"integer"}"#,
        json!(1.5),
        "$: expected integer, got number",
    );
    err1(
        r#"{"type":"integer"}"#,
        json!("x"),
        "$: expected integer, got string",
    );
    ok(r#"{"type":"integer"}"#, json!(3));
}

#[test]
fn app_validation_number_wrong_type() {
    err1(
        r#"{"type":"number"}"#,
        json!("x"),
        "$: expected number, got string",
    );
    ok(r#"{"type":"number"}"#, json!(3));
    ok(r#"{"type":"number"}"#, json!(1.5));
}

#[test]
fn app_validation_integer_minimum() {
    err1(
        r#"{"type":"integer","minimum":2}"#,
        json!(1),
        "$: expected >= 2",
    );
}

#[test]
fn app_validation_number_minimum_fraction() {
    err1(
        r#"{"type":"number","minimum":0.5}"#,
        json!(0.25),
        "$: expected >= 0.5",
    );
}

#[test]
fn app_validation_number_maximum() {
    err1(
        r#"{"type":"number","maximum":5}"#,
        json!(6),
        "$: expected <= 5",
    );
    ok(r#"{"type":"number","maximum":5}"#, json!(5));
}

#[test]
fn app_validation_number_exclusive_minimum_number() {
    err1(
        r#"{"type":"number","exclusiveMinimum":0}"#,
        json!(0),
        "$: expected > 0",
    );
    ok(r#"{"type":"number","exclusiveMinimum":0}"#, json!(1));
}

#[test]
fn app_validation_number_exclusive_minimum_flag() {
    err1(
        r#"{"type":"number","minimum":3,"exclusiveMinimum":true}"#,
        json!(3),
        "$: expected > 3",
    );
    ok(
        r#"{"type":"number","minimum":3,"exclusiveMinimum":true}"#,
        json!(4),
    );
    ok(
        r#"{"type":"number","minimum":3,"exclusiveMinimum":false}"#,
        json!(3),
    );
    // The flag without a minimum has nothing to compare with.
    ok(r#"{"type":"number","exclusiveMinimum":true}"#, json!(1));
}

#[test]
fn app_validation_number_exclusive_maximum_number() {
    err1(
        r#"{"type":"number","exclusiveMaximum":10}"#,
        json!(10),
        "$: expected < 10",
    );
    ok(r#"{"type":"number","exclusiveMaximum":10}"#, json!(9));
}

#[test]
fn app_validation_number_exclusive_maximum_flag() {
    err1(
        r#"{"type":"number","maximum":10,"exclusiveMaximum":true}"#,
        json!(10),
        "$: expected < 10",
    );
    ok(
        r#"{"type":"number","maximum":10,"exclusiveMaximum":true}"#,
        json!(9),
    );
    // The flag without a maximum has nothing to compare with.
    ok(r#"{"type":"number","exclusiveMaximum":true}"#, json!(1));
}

#[test]
fn app_validation_integer_multiple_of() {
    err1(
        r#"{"type":"integer","multipleOf":5}"#,
        json!(7),
        "$: expected multiple of 5",
    );
    ok(r#"{"type":"integer","multipleOf":5}"#, json!(10));
}

#[test]
fn app_validation_multiple_of_zero_is_error() {
    err1(
        r#"{"type":"number","multipleOf":0}"#,
        json!(5),
        "$: expected multiple of 0",
    );
}

#[test]
fn app_validation_multiple_of_negative_is_error() {
    err1(
        r#"{"type":"number","multipleOf":-1}"#,
        json!(5),
        "$: expected multiple of -1",
    );
}

#[test]
fn app_validation_multiple_of_fraction_within_tolerance() {
    ok(r#"{"type":"number","multipleOf":0.1}"#, json!(0.3));
}

#[test]
fn app_validation_multiple_of_overflow_is_error() {
    let errors = errors_for(r#"{"type":"number","multipleOf":1e-308}"#, json!(1e308));
    assert_eq!(errors.len(), 1, "got {errors:?}");
    assert!(
        errors[0].starts_with("$: expected multiple of "),
        "got {errors:?}"
    );
}

#[test]
fn app_validation_boolean_wrong_type() {
    err1(
        r#"{"type":"boolean"}"#,
        json!(1),
        "$: expected boolean, got integer",
    );
    ok(r#"{"type":"boolean"}"#, json!(true));
}

#[test]
fn app_validation_null_wrong_type() {
    err1(
        r#"{"type":"null"}"#,
        json!(1),
        "$: expected null, got integer",
    );
    ok(r#"{"type":"null"}"#, json!(null));
}

#[test]
fn app_validation_unknown_type_accepts_anything() {
    ok(r#"{"type":"unknown-kind"}"#, json!(1));
    ok(r#"{}"#, json!(1));
}

#[test]
fn app_validation_json_type_names_in_errors() {
    let schema = r#"{"type":"string"}"#;
    err1(schema, json!(null), "$: expected string, got null");
    err1(schema, json!(true), "$: expected string, got boolean");
    err1(schema, json!(1.5), "$: expected string, got number");
    err1(schema, json!([1]), "$: expected string, got array");
    err1(schema, json!({"a": 1}), "$: expected string, got object");
}

// #601: uniqueItems uses canonical text in a hash set, a pattern is compiled
// once for each call, and the error count is limited.

const TOO_MANY: &str = "$: stopped after 100 errors";

#[test]
fn app_validation_unique_items_equal_objects_in_another_key_order() {
    err1(
        r#"{"type":"array","uniqueItems":true}"#,
        json!([{"a": 1, "b": [true, null, "x\"y"]}, {"b": [true, null, "x\"y"], "a": 1}]),
        "$: expected unique items",
    );
}

#[test]
fn app_validation_unique_items_follows_json_value_equality() {
    // JSON Schema 2020-12 compares numbers by value: 1 and 1.0 are equal (#1285).
    ok(
        r#"{"type":"array","uniqueItems":true}"#,
        json!([1, 1.5, -1, "1"]),
    );
    for body in [
        json!([1, 1.0]),
        json!([0, -0.0]),
        json!([{"a": 1}, {"a": 1.0}]),
        json!([[1e19], [10000000000000000000_u64]]),
        json!([-3, -3.0]),
    ] {
        err1(
            r#"{"type":"array","uniqueItems":true}"#,
            body,
            "$: expected unique items",
        );
    }
    ok(
        r#"{"type":"array","uniqueItems":true}"#,
        json!([1e30, 1e31, 0.5]),
    );
    // It treats -0.0 and 0.0 as equal.
    err1(
        r#"{"type":"array","uniqueItems":true}"#,
        json!([0.0, -0.0]),
        "$: expected unique items",
    );
    ok(
        r#"{"type":"array","uniqueItems":true}"#,
        json!([[1, 2], [2, 1], {}, []]),
    );
}

#[test]
fn app_validation_unique_items_i64_min_equals_its_float() {
    // -2^63 is the lowest i64, and the float -2^63 has the same value.
    err1(
        r#"{"type":"array","uniqueItems":true}"#,
        json!([i64::MIN, -9223372036854775808.0_f64]),
        "$: expected unique items",
    );
    ok(
        r#"{"type":"array","uniqueItems":true}"#,
        json!([i64::MIN, -9223372036854777856.0_f64]),
    );
}

#[test]
fn app_validation_unique_items_many_distinct_items() {
    let items: Vec<Value> = (0..20_000).map(|i| json!({ "id": i })).collect();
    ok(
        r#"{"type":"array","uniqueItems":true}"#,
        Value::Array(items),
    );
}

#[test]
fn app_validation_pattern_is_checked_for_each_item() {
    ok(
        r#"{"type":"array","items":{"type":"string","pattern":"^[a-z]+$"}}"#,
        json!(["abc", "def"]),
    );
    let errors = errors_for(
        r#"{"type":"array","items":{"type":"string","pattern":"("}}"#,
        json!(["a", "b"]),
    );
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors[0].starts_with(r#"$[0]: invalid pattern "(""#),
        "{errors:?}"
    );
    assert!(
        errors[1].starts_with(r#"$[1]: invalid pattern "(""#),
        "{errors:?}"
    );
}

#[test]
fn app_validation_array_errors_are_limited() {
    let items: Vec<Value> = (0..500).map(|i| json!(i)).collect();
    let errors = errors_for(
        r#"{"type":"array","items":{"type":"string"}}"#,
        Value::Array(items),
    );
    assert_eq!(errors.len(), 101);
    assert_eq!(errors[0], "$[0]: expected string, got integer");
    assert_eq!(errors[99], "$[99]: expected string, got integer");
    assert_eq!(errors[100], TOO_MANY);
}

#[test]
fn app_validation_object_errors_are_limited() {
    let properties: serde_json::Map<String, Value> = (0..150)
        .map(|i| (format!("f{i:03}"), json!({"type": "string"})))
        .collect();
    let body: serde_json::Map<String, Value> =
        (0..150).map(|i| (format!("f{i:03}"), json!(i))).collect();
    let schema = json!({"type": "object", "properties": properties}).to_string();
    let errors = errors_for(&schema, Value::Object(body));
    assert_eq!(errors.len(), 101);
    assert_eq!(errors[100], TOO_MANY);
}

#[test]
fn app_validation_required_errors_are_limited() {
    let required: Vec<String> = (0..150).map(|i| format!("f{i}")).collect();
    let schema = json!({"type": "object", "required": required}).to_string();
    let errors = errors_for(&schema, json!({}));
    assert_eq!(errors.len(), 101);
    assert_eq!(errors[100], TOO_MANY);
}

#[test]
fn app_validation_any_of_branch_errors_are_limited() {
    let items: Vec<Value> = (0..150).map(|i| json!(i)).collect();
    let errors = errors_for(
        r#"{"anyOf":[{"type":"array","items":{"type":"string"}}]}"#,
        Value::Array(items),
    );
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].starts_with("$: did not match anyOf ($[0]: expected string"));
    assert!(
        errors[0].ends_with(&format!("; {TOO_MANY})")),
        "{}",
        errors[0]
    );
}

#[test]
fn app_validation_integer_above_i64_max_is_an_integer() {
    ok(r#"{"type":"integer"}"#, json!(u64::MAX));
    ok(
        r#"{"type":"integer","minimum":0}"#,
        json!(i64::MAX as u64 + 1),
    );
    err1(
        r#"{"type":"integer","maximum":10}"#,
        json!(u64::MAX),
        "$: expected <= 10",
    );
}

#[test]
fn app_validation_integer_accepts_a_float_with_zero_fraction() {
    ok(r#"{"type":"integer"}"#, json!(1.0));
    ok(r#"{"type":"integer"}"#, json!(1e300));
    ok(r#"{"type":"integer","minimum":1,"maximum":2}"#, json!(2.0));
    err1(
        r#"{"type":"integer","maximum":2}"#,
        json!(3.0),
        "$: expected <= 2",
    );
    err1(
        r#"{"type":"integer"}"#,
        json!(1.5),
        "$: expected integer, got number",
    );
}

#[test]
fn app_validation_integer_bounds_compare_exactly_above_2_pow_53() {
    let max = r#"{"type":"integer","maximum":9007199254740992}"#;
    ok(max, json!(9007199254740992_u64));
    err1(
        max,
        json!(9007199254740993_u64),
        "$: expected <= 9007199254740992",
    );
    err1(
        r#"{"type":"integer","minimum":9007199254740993}"#,
        json!(9007199254740992_u64),
        "$: expected >= 9007199254740993",
    );
    err1(
        r#"{"type":"integer","exclusiveMinimum":9007199254740993}"#,
        json!(9007199254740993_u64),
        "$: expected > 9007199254740993",
    );
    err1(
        r#"{"type":"integer","exclusiveMaximum":9007199254740993}"#,
        json!(9007199254740993_u64),
        "$: expected < 9007199254740993",
    );
    err1(
        r#"{"type":"integer","maximum":-9223372036854775808}"#,
        json!(-9223372036854775807_i64),
        "$: expected <= -9223372036854775808",
    );
    let multiple = r#"{"type":"integer","multipleOf":2}"#;
    ok(multiple, json!(9007199254740994_u64));
    err1(
        multiple,
        json!(9007199254740993_u64),
        "$: expected multiple of 2",
    );
    err1(
        r#"{"type":"integer","multipleOf":0}"#,
        json!(4),
        "$: expected multiple of 0",
    );
    err1(
        r#"{"type":"number","multipleOf":0}"#,
        json!(1.5),
        "$: expected multiple of 0",
    );
}

#[test]
fn app_validation_ignores_keywords_that_it_does_not_check() {
    // The check does not read these keywords. A body that breaks them passes.
    // The doc of `App::preflight_request_json_with_context` lists them.
    ok(
        r#"{"type":"object","properties":{"kind":{"enum":["a","b"]}},"additionalProperties":false}"#,
        json!({"kind": "c", "extra": 1}),
    );
    ok(r#"{"const":1}"#, json!(2));
    ok(r#"{"not":{}}"#, json!(2));
    ok(r#"{"allOf":[{"type":"string"}]}"#, json!(2));
    ok(r#"{"oneOf":[{"type":"string"}]}"#, json!(2));
    ok(r#"{"type":["string","null"]}"#, json!(2));
    ok(r#"{"properties":{"a":{"type":"string"}}}"#, json!({"a": 2}));
    ok(r##"{"$ref":"#/components/schemas/X"}"##, json!(2));
}

// #1284: the keywords next to anyOf are checked too.

#[test]
fn app_validation_any_of_siblings_are_checked() {
    let schema = r#"{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"anyOf":[{"type":"object","required":["a"]},{"type":"object","required":["b"]}]}"#;
    err1(schema, json!({"a": 1}), "$.x: missing required field");
    err1(
        schema,
        json!({"x": 1}),
        "$: did not match anyOf ($.a: missing required field; $.b: missing required field)",
    );
    ok(schema, json!({"x": 1, "a": 1}));
    err1(
        r#"{"type":"string","minLength":5,"anyOf":[{"type":"string"}]}"#,
        json!("a"),
        "$: expected at least 5 characters",
    );
    // An empty anyOf and a sibling error are both reported.
    let errors = errors_for(r#"{"type":"string","anyOf":[]}"#, json!(1));
    assert_eq!(
        errors,
        [
            "$: anyOf requires at least one schema".to_string(),
            "$: expected string, got integer".to_string()
        ]
    );
}

#[test]
fn app_validation_a_large_integer_written_as_a_float_is_exact() {
    // 1e20 mod 3 = 1 and 2^53 mod 3 = 2
    err1(
        r#"{"type":"number","multipleOf":3}"#,
        json!(1e20),
        "$: expected multiple of 3",
    );
    err1(
        r#"{"type":"integer","multipleOf":3}"#,
        json!(9007199254740992.0),
        "$: expected multiple of 3",
    );
    err1(
        r#"{"type":"integer","minimum":9007199254740993}"#,
        json!(9007199254740992.0),
        "$: expected >= 9007199254740993",
    );
    ok(r#"{"type":"number","multipleOf":2}"#, json!(1e20));
    ok(r#"{"type":"number","multipleOf":3.0}"#, json!(9.0));
    // Above 2^127 the numbers compare as f64.
    ok(r#"{"type":"number","minimum":1e40}"#, json!(1e41));
}

/// JSON Schema 2020-12: a size such as `2.0` is the integer 2 (#1684).
#[test]
fn app_validation_reads_a_size_with_a_zero_fraction() {
    for (schema, good, bad) in [
        (
            r#"{"type":"string","minLength":2.0}"#,
            json!("ab"),
            json!("a"),
        ),
        (
            r#"{"type":"string","maxLength":2.0}"#,
            json!("ab"),
            json!("abc"),
        ),
        (
            r#"{"type":"array","minItems":2.0}"#,
            json!([1, 2]),
            json!([1]),
        ),
        (
            r#"{"type":"array","maxItems":2.0}"#,
            json!([1, 2]),
            json!([1, 2, 3]),
        ),
    ] {
        ok(schema, good);
        assert_eq!(errors_for(schema, bad).len(), 1, "{schema}");
    }
}

/// A size that is not valid is an error for each body, not a limit that nothing checks (#1686).
#[test]
fn app_validation_a_size_that_is_not_valid_is_an_error() {
    for (key, body) in [
        ("minLength", json!("abc")),
        ("maxLength", json!("abc")),
        ("minItems", json!([1])),
        ("maxItems", json!([1])),
    ] {
        let kind = if body.is_array() { "array" } else { "string" };
        for size in ["2.5", "-1", "-1e40", "\"2\"", "null"] {
            let schema = format!(r#"{{"type":"{kind}","{key}":{size}}}"#);
            let errors = errors_for(&schema, body.clone());
            assert_eq!(errors.len(), 1, "{schema}: {errors:?}");
            let expected = format!("$: invalid {key} ");
            assert!(errors[0].starts_with(&expected), "{errors:?}");
        }
        // A size that is too large for an integer type is a valid limit.
        let schema = format!(r#"{{"type":"{kind}","{key}":1e40}}"#);
        let errors = errors_for(&schema, body);
        assert_eq!(errors.is_empty(), key.starts_with("max"), "{errors:?}");
    }
}
