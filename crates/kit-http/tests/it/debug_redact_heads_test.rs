//! `Debug` of the native heads, `HTTPException` and `HttpResponseBuilder` hides secret headers.

use std::collections::HashMap;

use kit_http::client::response::HttpResponseBuilder;
use kit_http::http_exception::HTTPException;
use kit_http::protocol::{BodyMode, HttpProtocol, NativeRequestHead, NativeResponseHead};

const SECRET: &str = "s3cr3t-value";

fn assert_hidden(text: &str) {
    assert!(!text.contains(SECRET), "secret in Debug output: {text}");
    assert!(text.contains("[REDACTED]"), "no [REDACTED] in: {text}");
}

#[test]
fn native_request_head_hides_secret_headers() {
    let headers = HashMap::from([
        ("authorization".to_string(), format!("Bearer {SECRET}")),
        ("x-trace".to_string(), "visible".to_string()),
    ]);
    let request = NativeRequestHead::new(HttpProtocol::Http1, "GET", "/").with_headers(headers);
    let text = format!("{request:?}");
    assert_hidden(&text);
    assert!(text.contains(r#""x-trace": "visible""#), "{text}");
}

#[test]
fn native_response_head_hides_secret_headers() {
    let response = NativeResponseHead::new(200)
        .with_headers(HashMap::from([(
            "set-cookie".to_string(),
            SECRET.to_string(),
        )]))
        .with_body_mode(BodyMode::Buffered);
    let text = format!("{response:?}");
    assert_hidden(&text);
    assert!(text.contains("body_mode: Buffered"), "{text}");
}

#[test]
fn http_exception_hides_secret_headers() {
    let headers = HashMap::from([("www-authenticate".to_string(), "Basic".to_string())]);
    let mut exception = HTTPException::new(401, None, headers).expect("valid exception");
    exception
        .headers
        .as_mut()
        .expect("headers")
        .insert("Authorization".to_string(), SECRET.to_string());
    assert_hidden(&format!("{exception:?}"));
    exception.headers = None;
    assert!(format!("{exception:?}").contains("headers: None"));
}

#[test]
fn http_response_builder_hides_secret_headers() {
    let builder = HttpResponseBuilder::new().header("Set-Cookie", SECRET);
    assert_hidden(&format!("{builder:?}"));
}
