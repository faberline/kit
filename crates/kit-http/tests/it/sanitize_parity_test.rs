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
    // The closed list of other secret keys.
    ("private_key=s3cr3tAAA", "s3cr3tAAA"),
    ("privateKey: s3cr3tAAA", "s3cr3tAAA"),
    ("private-keys: s3cr3tAAA", "s3cr3tAAA"),
    ("access_key=s3cr3tAAA", "s3cr3tAAA"),
    ("awsAccessKeyValue=s3cr3tAAA", "s3cr3tAAA"),
    ("credential=s3cr3tAAA", "s3cr3tAAA"),
    ("credentials: Basic s3cr3tAAA", "s3cr3tAAA"),
    (r#"{"dbCredentials": "two s3cr3tAAA"}"#, "s3cr3tAAA"),
    (r#"{\"credentials\": \"two s3cr3tAAA\"}"#, "s3cr3tAAA"),
    (
        r#"credentials: Creds { user: "a", v: "s3cr3tAAA" }"#,
        "s3cr3tAAA",
    ),
    (r#"access_keys: ["k1", "s3cr3tAAA"]"#, "s3cr3tAAA"),
    (r#"private_key: Some("two s3cr3tAAA")"#, "s3cr3tAAA"),
    ("session_id=90210443", "90210443"),
    ("sessionId: 90210443", "90210443"),
    ("X-Session-ID: s3cr3tAAA", "s3cr3tAAA"),
    ("passphrase: correct horse s3cr3tAAA", "s3cr3tAAA"),
    (r#"{"keyPassphrase": "two s3cr3tAAA"}"#, "s3cr3tAAA"),
    // A cookie value has spaces and semicolons.
    ("Cookie: a=1; b=s3cr3tAAA", "s3cr3tAAA"),
    (
        "Set-Cookie: a=1; Path=/; b=s3cr3tAAA\r\nHost: h",
        "s3cr3tAAA",
    ),
    ("cookies=a=1; b=s3cr3tAAA", "s3cr3tAAA"),
    (r#"Cookie: a="x y"; b=s3cr3tAAA"#, "s3cr3tAAA"),
    (r#"Cookie: "x"; b=s3cr3tAAA"#, "s3cr3tAAA"),
    (r#"Cookie: {"a": 1}; b=s3cr3tAAA"#, "s3cr3tAAA"),
    (r#"Cookie: {"a": 1}c; b=s3cr3tAAA"#, "s3cr3tAAA"),
    (r#"{"cookie": "a=1; b=s3cr3tAAA"}"#, "s3cr3tAAA"),
    (r#"{"set-cookie": ["a=1; x", "b=s3cr3tAAA"]}"#, "s3cr3tAAA"),
    (r#"cookie: Some("a=1; b=s3cr3tAAA")"#, "s3cr3tAAA"),
    ("cookie: 'a=1; b=s3cr3tAAA", "s3cr3tAAA"),
    ("cookie:\n  a=1; b=s3cr3tAAA", "s3cr3tAAA"),
    // A PEM private key, with and without a key name.
    (
        "private_key: -----BEGIN PRIVATE KEY-----\nMIIs3cr3t\nAAAs3cr3t\n-----END PRIVATE KEY-----",
        "s3cr3t",
    ),
    (
        "bad key -----BEGIN RSA PRIVATE KEY-----\nMIIs3cr3t\n-----END RSA PRIVATE KEY----- in file",
        "s3cr3t",
    ),
    (
        r#"{"private_key": "-----BEGIN EC PRIVATE KEY-----\nMIIs3cr3t\n-----END EC PRIVATE KEY-----\n"}"#,
        "s3cr3t",
    ),
    (
        "-----BEGIN PGP PRIVATE KEY BLOCK-----\n\ns3cr3t\n-----END PGP PRIVATE KEY BLOCK-----",
        "s3cr3t",
    ),
    (
        "-----BEGIN OPENSSH PRIVATE KEY-----\nb3Blbn\ns3cr3t",
        "s3cr3t",
    ),
    (
        "-----BEGIN PRIVATE KEY-----\nAAA\n-----END CERTIFICATE-----\ns3cr3t",
        "s3cr3t",
    ),
    // The value of one key is the next key.
    ("credentials:\n  password: s3cr3tAAA", "s3cr3tAAA"),
    ("secret:\npassword: s3cr3tAAA", "s3cr3tAAA"),
    (r#"token=x&token="two s3cr3tAAA""#, "s3cr3tAAA"),
    ("pwd=x&pwd='two s3cr3tAAA'", "s3cr3tAAA"),
    ("pwd = Bearer x&token: s3cr3tAAA", "s3cr3tAAA"),
    (
        r#"pwd = Bearer x&token: Some("two s3cr3tAAA")"#,
        "s3cr3tAAA",
    ),
    (
        r#"Authorization=x&token: ["a"]", Authorization: Some("two s3cr3tAAA")"#,
        "s3cr3tAAA",
    ),
    (r#"api_key=x&\"api_key\":\"two s3cr3tAAA\""#, "s3cr3tAAA"),
];

/// Two secrets in one text: neither key hides the other.
#[test]
fn both_sanitizers_remove_each_of_two_secrets() {
    let keys = [
        "Authorization: Bearer ",
        "Authorization: ",
        "password: ",
        "secret=",
        "token: ",
        "X-Api-Key: ",
        "apiKeys: ",
        "bearer ",
        "private_key=",
        "accessKey: ",
        "credentials: ",
        "Cookie: ",
        "Set-Cookie: a=1; b=",
        "X-Session-Id: ",
        "passphrase: ",
    ];
    for first in keys {
        for second in keys {
            for between in ["\n", "\r\n  ", ", ", " ", "; ", ",\n  "] {
                let input = format!("{first}S1aaa{between}{second}S2bbb tail");
                for out in [
                    sanitize_error(&input, false),
                    sanitize_error_message(&input),
                ] {
                    assert!(
                        !out.contains("S1aaa") && !out.contains("S2bbb"),
                        "{input:?} -> {out:?}"
                    );
                }
            }
        }
    }
}

/// The text around a secret stays, so the message is still useful.
#[test]
fn both_sanitizers_keep_the_text_around_a_listed_secret() {
    for (input, expected) in [
        ("access_key=x failed", "access_key=[REDACTED] failed"),
        ("credentials: x failed", "credentials=[REDACTED] failed"),
        (
            "Cookie: a=1; b=2\r\nHost: h.example",
            "Cookie: [REDACTED]\r\nHost: h.example",
        ),
        (
            r#"{"cookies": ["a=1"], "name": "bob"}"#,
            r#"{cookies: [REDACTED], "name": "bob"}"#,
        ),
        (
            "read -----BEGIN PRIVATE KEY-----\nAAA\n-----END PRIVATE KEY----- from disk",
            "read [REDACTED] from disk",
        ),
        (
            "Authorization: x\nX-Session-Id: y\nHost: h.example",
            "Authorization: [REDACTED]\nHost: h.example",
        ),
    ] {
        assert_eq!(sanitize_error(input, false), expected, "{input}");
        assert_eq!(sanitize_error_message(input), expected, "{input}");
    }
}

/// Key names that are not secret, and prose without `:` or `=`.
#[test]
fn both_sanitizers_keep_names_outside_the_list() {
    for text in [
        "key: abc",
        "session: abc",
        "access: denied",
        "public_key: abc",
        "publicKey=abc",
        "primary_key=id",
        "foreign_key: users.id",
        "key_id=42",
        "cookieless=1",
        "invalid credentials",
        "credentials were refused by the host",
        "cookie expired",
        "wrong passphrase, try again",
        "no private_key in the file",
        "the session_id is missing",
        "-----BEGIN PUBLIC KEY-----\nAAA\n-----END PUBLIC KEY-----",
        "-----BEGIN CERTIFICATE-----\nAAA\n-----END CERTIFICATE-----",
    ] {
        assert_eq!(sanitize_error(text, false), text);
        assert_eq!(sanitize_error_message(text), text);
    }
}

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
    for unit in [
        "password:( ",
        "token:( ",
        "authorization:( ",
        "apiKeys:( ",
        "credentials:( ",
        "cookie:( ",
        "cookie:\n",
        "cookie: \"",
        "passphrase: '",
        "session_id=",
        "secret:\n",
        "token=x&token=\"a b",
        "token='",
        "token: Some(\"a ",
        "Bearer x&token: ",
        "authorization: a, ",
        "-----BEGIN PRIVATE KEY-----",
        "private_key -----BEGIN PRIVATE token=",
    ] {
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
