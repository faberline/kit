//! `Debug` output hides tokens, passwords, cookie values and secret headers (#602).

use std::collections::HashMap;

use kit_http::client::request::{ExtractedAuth, ExtractedBody, ExtractedRequest};
use kit_http::client::AuthMiddleware;
use kit_http::http::{Auth, Cookie, HttpMethod, Request, Response};
use kit_http::request_response;

const SECRET: &str = "s3cr3t-value";

fn assert_hidden(text: &str) {
    assert!(!text.contains(SECRET), "secret in Debug output: {text}");
    assert!(text.contains("[REDACTED]"), "no [REDACTED] in: {text}");
}

#[test]
fn auth_hides_the_password_and_the_token() {
    let basic = format!(
        "{:?}",
        Auth::Basic {
            username: "ann".into(),
            password: SECRET.into()
        }
    );
    assert_eq!(
        basic,
        r#"Basic { username: "ann", password: "[REDACTED]" }"#
    );
    assert_eq!(
        format!("{:?}", Auth::Bearer(SECRET.into())),
        r#"Bearer("[REDACTED]")"#
    );
    assert_eq!(format!("{:?}", Auth::None), "None");
}

#[test]
fn extracted_auth_hides_the_password_and_the_token() {
    let basic = format!(
        "{:?}",
        ExtractedAuth::Basic {
            username: "ann".into(),
            password: SECRET.into()
        }
    );
    assert_eq!(
        basic,
        r#"Basic { username: "ann", password: "[REDACTED]" }"#
    );
    assert_eq!(
        format!("{:?}", ExtractedAuth::Bearer(SECRET.into())),
        r#"Bearer("[REDACTED]")"#
    );
    assert_eq!(format!("{:?}", ExtractedAuth::None), "None");
}

#[test]
fn auth_middleware_hides_the_header_value() {
    for mw in [
        AuthMiddleware::bearer(SECRET),
        AuthMiddleware::basic("ann", SECRET),
        AuthMiddleware::custom(SECRET),
    ] {
        assert_eq!(
            format!("{mw:?}"),
            r#"AuthMiddleware { header_value: "[REDACTED]" }"#
        );
    }
}

#[test]
fn cookies_hide_the_value_and_keep_the_name() {
    let text = format!("{:?}", Cookie::new("session", SECRET));
    assert_hidden(&text);
    assert!(text.contains(r#"name: "session""#), "{text}");

    let text = format!(
        "{:?}",
        request_response::Cookie::new(
            "session".into(),
            SECRET.into(),
            Some("/".into()),
            None,
            true,
            true,
            Some(60),
        )
        .expect("valid cookie")
    );
    assert_hidden(&text);
    assert!(text.contains(r#"name: "session""#), "{text}");
    assert!(text.contains("max_age: Some(60)"), "{text}");
}

#[test]
fn request_hides_auth_cookies_and_secret_headers() {
    let req = Request::new(HttpMethod::Get, "https://example.test/x")
        .header("X-Api-Key", SECRET)
        .header("Accept", "text/plain")
        .cookie(Cookie::new("session", SECRET))
        .bearer_auth(SECRET);
    let text = format!("{req:?}");
    assert_hidden(&text);
    assert!(text.contains(r#""Accept": "text/plain""#), "{text}");
    assert!(text.contains(r#"url: "https://example.test/x""#), "{text}");
}

#[test]
fn response_hides_set_cookie_and_cookie_values() {
    let mut res = Response::new(200);
    res.headers
        .insert("Set-Cookie".into(), format!("session={SECRET}"));
    res.headers
        .insert("Content-Type".into(), "text/plain".into());
    res.cookies.push(Cookie::new("session", SECRET));
    let text = format!("{res:?}");
    assert_hidden(&text);
    assert!(text.contains(r#""Content-Type": "text/plain""#), "{text}");
    assert!(text.contains("status_code: 200"), "{text}");
}

#[test]
fn extracted_request_hides_auth_and_secret_headers() {
    let req = ExtractedRequest::new(HttpMethod::Post, "/x")
        .with_headers(vec![
            ("Authorization".into(), format!("Bearer {SECRET}")),
            ("accept".into(), "*/*".into()),
        ])
        .with_query_params(vec![("page".into(), "2".into())])
        .with_body(ExtractedBody::None)
        .with_auth(ExtractedAuth::Bearer(SECRET.into()))
        .with_timeout_ms(5);
    let text = format!("{req:?}");
    assert_hidden(&text);
    assert!(text.contains(r#""accept": "*/*""#), "{text}");
    assert!(text.contains("timeout_ms: Some(5)"), "{text}");
}

#[test]
fn schema_request_and_response_hide_secrets() {
    let headers = HashMap::from([
        ("cookie".to_string(), format!("session={SECRET}")),
        ("x-trace".to_string(), "abc".to_string()),
    ]);
    let cookie = request_response::Cookie::new(
        "session".into(),
        SECRET.into(),
        None,
        None,
        false,
        false,
        None,
    )
    .expect("valid cookie");
    let mut req = request_response::Request::new(
        "GET".into(),
        "/x".into(),
        HashMap::new(),
        headers.clone(),
        vec![cookie.clone()],
        Vec::new(),
        HashMap::new(),
    )
    .expect("valid request");
    req.query_params = None;
    req.body = None;
    req.path_params = None;
    let text = format!("{req:?}");
    assert_hidden(&text);
    assert!(text.contains(r#""x-trace": "abc""#), "{text}");

    let mut res = request_response::Response::new(
        200,
        Vec::new(),
        headers,
        vec![cookie],
        "text/plain".into(),
    )
    .expect("valid response");
    res.body = None;
    let text = format!("{res:?}");
    assert_hidden(&text);
    assert!(text.contains(r#"media_type: "text/plain""#), "{text}");

    let mut empty =
        request_response::Response::new(204, Vec::new(), HashMap::new(), Vec::new(), String::new())
            .expect("valid response");
    empty.body = None;
    empty.headers = None;
    empty.cookies = None;
    assert!(format!("{empty:?}").contains("headers: None"));
}
