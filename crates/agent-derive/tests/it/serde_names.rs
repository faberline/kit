//! `#[derive(AgentSchema)]` uses the serde names of the fields (#658).

use agent::AgentSchema;
use serde::{Deserialize, Serialize};

/// The property names of a derived schema, in order.
fn schema_keys(schema: &agent::Schema) -> Vec<String> {
    let js = schema.to_json_schema();
    js["properties"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect()
}

/// The keys of the JSON that serde writes for `value`, sorted.
fn serde_keys<T: Serialize>(value: &T) -> Vec<String> {
    let mut keys: Vec<String> = serde_json::to_value(value)
        .unwrap()
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    keys.sort();
    keys
}

fn sorted(mut keys: Vec<String>) -> Vec<String> {
    keys.sort();
    keys
}

#[derive(AgentSchema, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct Profile {
    user_name: String,
    #[serde(rename = "id")]
    user_id: i64,
    last_seen_at: Option<String>,
}

#[test]
fn rename_and_rename_all_match_serde() {
    let profile = Profile {
        last_seen_at: Some("now".to_owned()),
        ..Profile::default()
    };
    assert_eq!(
        schema_keys(&Profile::schema()),
        ["userName", "id", "lastSeenAt"]
    );
    assert_eq!(
        sorted(schema_keys(&Profile::schema())),
        serde_keys(&profile)
    );
    let required = Profile::schema().to_json_schema()["required"].clone();
    assert_eq!(required, serde_json::json!(["userName", "id"]));
}

#[test]
fn json_that_follows_the_schema_deserializes() {
    let schema = Profile::schema();
    let reply = serde_json::json!({ "userName": "ada", "id": 7, "lastSeenAt": null });
    schema.validate(&reply).unwrap();
    let parsed: Profile = serde_json::from_value(reply).unwrap();
    assert_eq!(parsed.user_name, "ada");
    assert_eq!(parsed.user_id, 7);
}

macro_rules! rule_case {
    ($name:ident, $rule:literal) => {
        #[derive(AgentSchema, Serialize, Default)]
        #[serde(rename_all = $rule)]
        struct $name {
            user_name: String,
            id: i64,
            last_seen_at_2: bool,
            r#type: String,
        }
    };
}

rule_case!(Lower, "lowercase");
rule_case!(Upper, "UPPERCASE");
rule_case!(Pascal, "PascalCase");
rule_case!(Camel, "camelCase");
rule_case!(Snake, "snake_case");
rule_case!(ScreamingSnake, "SCREAMING_SNAKE_CASE");
rule_case!(Kebab, "kebab-case");
rule_case!(ScreamingKebab, "SCREAMING-KEBAB-CASE");

#[test]
fn every_rename_all_rule_matches_serde() {
    let cases: [(Vec<String>, Vec<String>); 8] = [
        (schema_keys(&Lower::schema()), serde_keys(&Lower::default())),
        (schema_keys(&Upper::schema()), serde_keys(&Upper::default())),
        (
            schema_keys(&Pascal::schema()),
            serde_keys(&Pascal::default()),
        ),
        (schema_keys(&Camel::schema()), serde_keys(&Camel::default())),
        (schema_keys(&Snake::schema()), serde_keys(&Snake::default())),
        (
            schema_keys(&ScreamingSnake::schema()),
            serde_keys(&ScreamingSnake::default()),
        ),
        (schema_keys(&Kebab::schema()), serde_keys(&Kebab::default())),
        (
            schema_keys(&ScreamingKebab::schema()),
            serde_keys(&ScreamingKebab::default()),
        ),
    ];
    for (schema, serde) in cases {
        assert_eq!(sorted(schema), serde);
    }
}

#[derive(AgentSchema, Serialize, Deserialize, Default)]
struct FieldDefaults {
    name: String,
    #[serde(default)]
    retries: i64,
    #[serde(default = "default_label")]
    label: String,
    #[serde(alias = "nick")]
    nickname: String,
}

fn default_label() -> String {
    "x".to_owned()
}

#[derive(AgentSchema, Serialize, Deserialize, Default)]
#[serde(default)]
struct ContainerDefault {
    name: String,
    retries: i64,
}

fn required_of(schema: &agent::Schema) -> serde_json::Value {
    schema.to_json_schema()["required"].clone()
}

#[test]
fn a_field_with_serde_default_is_not_required() {
    assert_eq!(
        required_of(&FieldDefaults::schema()),
        serde_json::json!(["name", "nickname"])
    );
    let reply = serde_json::json!({ "name": "a", "nickname": "b" });
    FieldDefaults::schema().validate(&reply).unwrap();
    let parsed: FieldDefaults = serde_json::from_value(reply).unwrap();
    assert_eq!(parsed.retries, 0);
    assert_eq!(parsed.label, "x");
}

#[test]
fn a_struct_with_serde_default_has_no_required_field() {
    assert!(required_of(&ContainerDefault::schema()).is_null());
    ContainerDefault::schema()
        .validate(&serde_json::json!({}))
        .unwrap();
    let parsed: ContainerDefault = serde_json::from_value(serde_json::json!({})).unwrap();
    assert_eq!(parsed.retries, 0);
}

#[test]
fn serde_alias_keeps_the_primary_name_in_the_schema() {
    assert!(schema_keys(&FieldDefaults::schema()).contains(&"nickname".to_owned()));
    let primary: FieldDefaults =
        serde_json::from_value(serde_json::json!({ "name": "a", "nickname": "b" })).unwrap();
    assert_eq!(primary.nickname, "b");
    let alias: FieldDefaults =
        serde_json::from_value(serde_json::json!({ "name": "a", "nick": "b" })).unwrap();
    assert_eq!(alias.nickname, "b");
}
