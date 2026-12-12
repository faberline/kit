//! Tests that cover the default trait methods and the uncovered branches of kit-core.

use kit_core::{
    categorize_error, sanitize_error, sanitize_error_message, ErrorCategory, HttpMethod,
    HttpRequestLike, HttpResponseLike,
};
use std::collections::HashMap;

struct FakeResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl HttpResponseLike for FakeResponse {
    fn status_code(&self) -> u16 {
        self.status
    }

    fn headers(&self) -> &HashMap<String, String> {
        &self.headers
    }

    fn body_bytes(&self) -> &[u8] {
        &self.body
    }
}

fn fake(status: u16) -> FakeResponse {
    FakeResponse {
        status,
        headers: HashMap::new(),
        body: Vec::new(),
    }
}

struct FakeRequest {
    headers: HashMap<String, String>,
}

impl HttpRequestLike for FakeRequest {
    fn method(&self) -> HttpMethod {
        HttpMethod::Get
    }

    fn url(&self) -> &str {
        "/"
    }

    fn headers(&self) -> &HashMap<String, String> {
        &self.headers
    }

    fn body_bytes(&self) -> Option<&[u8]> {
        None
    }
}

fn mixed_case_headers() -> HashMap<String, String> {
    HashMap::from([
        ("Content-Type".to_string(), "application/json".to_string()),
        ("Content-Length".to_string(), "42".to_string()),
    ])
}

#[test]
fn response_header_default_method_ignores_key_case() {
    let mut resp = fake(200);
    resp.headers = mixed_case_headers();
    assert_eq!(resp.header("content-type"), Some("application/json"));
    assert_eq!(resp.header("CONTENT-TYPE"), Some("application/json"));
    assert_eq!(resp.content_type(), Some("application/json"));
    assert_eq!(resp.content_length(), Some(42));
    assert_eq!(resp.header("x-missing"), None);
}

#[test]
fn request_header_default_method_ignores_key_case() {
    let req = FakeRequest {
        headers: mixed_case_headers(),
    };
    assert_eq!(req.header("content-type"), Some("application/json"));
    assert_eq!(req.content_type(), Some("application/json"));
    assert_eq!(req.header("x-missing"), None);
}

#[test]
fn is_client_error_default_method() {
    assert!(fake(404).is_client_error());
    assert!(!fake(503).is_client_error());
    assert!(!fake(200).is_client_error());
}

#[test]
fn is_server_error_default_method() {
    assert!(fake(503).is_server_error());
    assert!(!fake(404).is_server_error());
    assert!(!fake(200).is_server_error());
}

#[test]
fn sanitize_error_message_redacts_like_production_mode() {
    let input = "login failed: bad password";
    assert_eq!(
        sanitize_error_message(input),
        "login failed: bad [PASSWORD_REDACTED]"
    );
    assert_eq!(sanitize_error_message(input), sanitize_error(input, false));
}

#[test]
fn sanitize_error_message_keeps_plain_text() {
    assert_eq!(sanitize_error_message("plain failure"), "plain failure");
}

#[test]
fn categorize_error_query_is_operation() {
    assert_eq!(categorize_error("query failed"), ErrorCategory::Operation);
    assert_eq!(
        categorize_error("operation failed"),
        ErrorCategory::Operation
    );
}

#[test]
fn sanitize_error_debug_mode_keeps_message() {
    assert_eq!(
        sanitize_error("password=abc at 10.0.0.1", true),
        "password=abc at 10.0.0.1"
    );
}

#[test]
fn categorize_error_all_categories() {
    assert_eq!(categorize_error("network down"), ErrorCategory::Connection);
    assert_eq!(
        categorize_error("unauthorized"),
        ErrorCategory::Authentication
    );
    assert_eq!(
        categorize_error("request timed out"),
        ErrorCategory::Timeout
    );
    assert_eq!(categorize_error("invalid input"), ErrorCategory::Validation);
    assert_eq!(categorize_error("something else"), ErrorCategory::Unknown);
}

#[test]
fn sanitize_error_redacts_whole_quoted_secret_inside_a_wrapper() {
    for key in ["password", "secret", "pwd", "token", "api_key"] {
        let input = format!(r#"load failed: Config {{ {key}: Some("correct horse battery") }}"#);
        let out = sanitize_error(&input, false);
        for word in ["correct", "horse", "battery"] {
            assert!(!out.contains(word), "{key}: {out}");
        }
        let one = sanitize_error(&format!(r#"{key}: Some("x")"#), false);
        assert!(one.contains("[REDACTED]") && !one.contains('x'), "{one}");
    }
    let out = sanitize_error(r#"authorization: Some("Basic aaa bbb")"#, false);
    assert!(!out.contains("bbb"), "{out}");
}

#[test]
fn sanitize_error_redacts_every_wrapper_form() {
    let cases: &[(&str, bool)] = &[
        (r#"Some("hunter2")"#, true),
        (r#"Some("hun ter2")"#, true),
        (r#"Some( "hunter2" )"#, false),
        (r#"Ok("hun ter2")"#, true),
        (r#"("a", "hunter2")"#, false),
        (r#"("hunter2", "b")"#, true),
        (r#"Box::new("hun ter2")"#, true),
        (r#"Some(Some("hun ter2"))"#, true),
        (r#"f("a","hunter2")"#, false),
        (r#"f("a", "hunter2")"#, false),
        (r#"Key("id","hunter2")"#, false),
        (r#"hash("salt")hunter2"#, false),
        (r#"f("hunter2")"#, true),
    ];
    for key in ["password", "secret", "token", "api_key", "authorization"] {
        for (wrapped, keeps_tail) in cases {
            let input = format!("{key}={wrapped} tail");
            let out = sanitize_error(&input, false);
            assert!(
                !out.contains("hunter2") && !out.contains("hun") && !out.contains("ter2"),
                "{input} -> {out}"
            );
            if *keeps_tail {
                assert!(out.ends_with(" tail"), "{input} -> {out}");
            }
        }
    }
}

#[test]
fn sanitize_error_redacts_a_debug_struct_value_after_a_secret_key() {
    let inputs = [
        r#"config: Credentials { password: Password { value: "hunter2" } } keep"#,
        r#"x { secret: Secret { inner: "hunter2" } } keep"#,
        r#"x { token: Token { raw: "hunter2" } } keep"#,
        r#"x { api_key: ApiKey { raw: "hunter2" } } keep"#,
        r#"x { password: Some(Secret { value: "hunter2" }) } keep"#,
    ];
    for input in inputs {
        let out = sanitize_error(input, false);
        assert!(!out.contains("hunter2"), "{input} -> {out}");
        assert!(out.ends_with(" keep"), "{input} -> {out}");
    }
}
