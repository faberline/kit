//! kit-core `sanitize_error` and kit-http `sanitize_error_message` share one
//! set of redaction rules (#1586). Each secret-bearing input goes through both
//! functions, and neither output may hold the secret.

use kit_core::sanitize_error;
use kit_http::client::error::sanitize_error_message;

/// `(input, secret)`: the output must not contain `secret`.
const CASES: &[(&str, &str)] = &[
    // Plain key forms.
    ("connect failed: password=hunter2", "hunter2"),
    ("secret: \"two words\"", "two words"),
    ("request failed: token=tok-123", "tok-123"),
    ("request failed: api_key: key-456", "key-456"),
    ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
    ("Bearer abc123xyz", "abc123xyz"),
    (
        "fetch https://ghp_abc123@host.example/x failed",
        "ghp_abc123",
    ),
    ("x https://u:hunter2@prod-key-9@host/p", "hunter2"),
    ("x https://u:pa?ss@host/p", "pa?ss"),
    ("aws_secret_access_key=wJalrXUtn", "wJalrXUtn"),
    ("token_id=s3cr3tAAA", "s3cr3tAAA"),
    ("x-api-key-value: s3cr3tAAA", "s3cr3tAAA"),
    // A quoted value without a closing quote goes to the end.
    (r#"password: "correct horse battery"#, "horse"),
    (r#"Authorization: Bearer ab"cd"#, "cd"),
    (r#"Authorization: Digest a="b", c="d"#, "c=\"d"),
    // JSON forms (#1028, #1174).
    (r#"{"token": "abc123"}"#, "abc123"),
    (r#"invalid token {"token": "x y"}"#, "x y"),
    (r#"invalid token {"value":"s3cr3tAAA"}"#, "s3cr3tAAA"),
    (
        r#"invalid token {\"value\":\"a]\", \"k\":\"s3cr3tAAA\"}"#,
        "s3cr3tAAA",
    ),
    (r#"bearer: {"v": "x yQ"}"#, "yQ"),
    (r#"token: Password { value: "hunter2" }"#, "hunter2"),
    (r#"{"token": ["a]", "s3cr3t"]}"#, "s3cr3t"),
    (
        r#"{"authorization": ["Basic", "dXNlcjpwYXNz"]}"#,
        "dXNlcjpwYXNz",
    ),
    // Escaped JSON with an escaped quote in the value (#1543).
    (r#"x {\"password\":\"ab\\\"cd ef\"} y"#, "cd ef"),
    (r#"x {\"authorization\":\"ab\\\"cd ef\"} y"#, "cd ef"),
    (r#"{\"token\": [\"a\\\"]\", \"s3cr3t\"]}"#, "s3cr3t"),
    // A Debug struct value after a secret key (#1564).
    (
        r#"config: Credentials { password: Password { value: "hunter2" } } keep"#,
        "hunter2",
    ),
    (
        r#"x { api_key: ApiKey { raw: "hunter2" } } keep"#,
        "hunter2",
    ),
    // Wrapper forms (#1517).
    (r#"password=Some("hun ter2") tail"#, "ter2"),
    (r#"token=Box::new("hun ter2") tail"#, "ter2"),
    (r#"secret=("a", "hun ter2") tail"#, "ter2"),
    (r#"authorization=Some(Some("hun ter2")) tail"#, "ter2"),
    // A key word next to the real secret (#1586).
    ("invalid Bearer token: s3cr3tAAA", "s3cr3tAAA"),
    ("invalid bearer token s3cr3tAAA", "s3cr3tAAA"),
    ("bad token: Bearer s3cr3tAAA", "s3cr3tAAA"),
    ("token=Bearer s3cr3tAAA", "s3cr3tAAA"),
    ("X-Auth-Token: Bearer s3cr3tAAA", "s3cr3tAAA"),
    ("Authorization: Bearer token: s3cr3tAAA", "s3cr3tAAA"),
    // A pretty-printed Debug value (#1586).
    (
        "Config {\n    password: Some(\n        \"hunter2\",\n    ),\n}",
        "hunter2",
    ),
    ("token: Some(\n    \"hunter2\",\n)", "hunter2"),
    ("password: Some(\"a b\",)", " b\""),
    // A key word with a plural `s` or a camelCase, snake or kebab prefix or suffix.
    ("api_keys=s3cr3tAAA", "s3cr3tAAA"),
    ("access_tokens=s3cr3tAAA", "s3cr3tAAA"),
    ("tokenValue=s3cr3tAAA", "s3cr3tAAA"),
    ("apiKeyValue: s3cr3tAAA", "s3cr3tAAA"),
    ("clientSecret=s3cr3tAAA", "s3cr3tAAA"),
    ("refreshTokens: s3cr3tAAA", "s3cr3tAAA"),
    ("x-api-keys : s3cr3tAAA", "s3cr3tAAA"),
    ("tokens = s3cr3tAAA", "s3cr3tAAA"),
    ("tokensUsed=s3cr3tAAA", "s3cr3tAAA"),
    ("API_KEYS=s3cr3tAAA", "s3cr3tAAA"),
    ("apikeys=s3cr3tAAA", "s3cr3tAAA"),
    ("authorizationHeader: Basic s3cr3tAAA", "s3cr3tAAA"),
    (r#"{"accessTokens": "s3cr3tAAA"}"#, "s3cr3tAAA"),
    (r#"{"apiKeyValue":"two words"}"#, "two words"),
    (r#"{\"refreshTokens\": \"s3cr3tAAA\"}"#, "s3cr3tAAA"),
    (r#"api_keys: ["k1", "s3cr3tAAA"]"#, "s3cr3tAAA"),
    ("tokenValue=Bearer s3cr3tAAA", "s3cr3tAAA"),
    (r#"apiKeys=Some("hun ter2") tail"#, "ter2"),
];

#[test]
fn both_sanitizers_remove_every_secret_in_the_table() {
    for (input, secret) in CASES {
        let core = sanitize_error(input, false);
        assert!(!core.contains(secret), "kit-core: {input:?} -> {core:?}");
        let http = sanitize_error_message(input);
        assert!(!http.contains(secret), "kit-http: {input:?} -> {http:?}");
    }
}

/// A count after a plural token key and a word that only starts with a key word stay in both
/// outputs (#1620).
#[test]
fn both_sanitizers_keep_counts_and_words_that_only_start_with_a_key_word() {
    for text in [
        "max_tokens: 4096",
        "total_tokens=12",
        r#"usage {"prompt_tokens": 12, "completion_tokens": 3}"#,
        "tokenizer=bpe",
    ] {
        assert_eq!(sanitize_error(text, false), text);
        assert_eq!(sanitize_error_message(text), text);
    }
}

#[test]
fn both_sanitizers_take_linear_time_on_repeated_open_wrappers() {
    for unit in ["password:( ", "token:( ", "authorization:( ", "apiKeys:( "] {
        let input = unit.repeat(200_000 / unit.len());
        for (name, run) in [
            (
                "kit-core",
                (|t: &str| sanitize_error(t, false)) as fn(&str) -> String,
            ),
            ("kit-http", sanitize_error_message),
        ] {
            let start = std::time::Instant::now();
            let out = run(&input);
            let took = start.elapsed();
            assert!(out.contains("[REDACTED]"), "{name}: {unit}");
            assert!(
                took < std::time::Duration::from_secs(2),
                "{name}: {unit}: {took:?}"
            );
        }
    }
}
