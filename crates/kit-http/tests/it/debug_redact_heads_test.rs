//! `Debug` of the native heads, `HTTPException` and `HttpResponseBuilder` hides secret headers, and
//! `Debug` of the app types hides the values that a caller puts in.

use std::collections::HashMap;

use kit_http::app::{App, BackgroundTask, Middleware, RouteParameter};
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
        ("accept".to_string(), "visible".to_string()),
    ]);
    let request = NativeRequestHead::new(HttpProtocol::Http1, "GET", "/").with_headers(headers);
    let text = format!("{request:?}");
    assert_hidden(&text);
    assert!(text.contains(r#""accept": "visible""#), "{text}");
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

#[test]
fn app_types_hide_option_metadata_and_json_values() {
    let pairs = HashMap::from([("key".to_string(), SECRET.to_string())]);
    let mut app = App::new(pairs.clone());
    app.middleware
        .push(Middleware::new("session").with_options(pairs));
    let text = format!("{app:?}");
    assert_hidden(&text);
    assert!(
        text.contains(r#"Middleware { name: "session", options: {"key": "[REDACTED]"} }"#),
        "{text}"
    );

    let task = BackgroundTask::new("mail").queue("slow");
    assert_eq!(
        format!("{:?}", task.clone().payload_json("{}").payload_json("")),
        r#"BackgroundTask { name: "mail", payload_json: None, queue: Some("slow") }"#
    );
    let text = format!("{:?}", task.payload_json(format!("\"{SECRET}\"")));
    assert!(text.contains("payload_json: Some(14 bytes)"), "{text}");

    let parameter = RouteParameter::query("page").default_json(format!("\"{SECRET}\""));
    let text = format!("{parameter:?}");
    assert!(text.contains("default_json: Some(14 bytes)"), "{text}");

    // A schema can quote a default value or an example (#1684).
    let schema = format!("{{\"example\":\"{SECRET}\"}}");
    let endpoint = kit_http::app::Endpoint::new("POST", "/a")
        .with_request_schema_json(schema.clone())
        .with_response_schema_json(schema.clone())
        .with_parameter(RouteParameter::query("page").schema_json(schema));
    let text = format!("{endpoint:?}");
    assert!(!text.contains(SECRET), "{text}");
    for name in ["request_schema", "response_schema", "schema_json"] {
        assert!(text.contains(&format!("{name}: Some(26 bytes)")), "{text}");
    }
    assert!(!text.contains(SECRET), "{text}");
}
