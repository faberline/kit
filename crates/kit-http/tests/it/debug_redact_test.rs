//! `Debug` output hides tokens, passwords, cookie values and secret headers (#602).

use std::collections::HashMap;

use kit_http::client::request::{ExtractedAuth, ExtractedBody, ExtractedRequest};
use kit_http::client::response::HttpResponseBuilder;
use kit_http::client::{AuthMiddleware, HttpClient, HttpClientConfig};
use kit_http::http::{Auth, Cookie, HttpMethod, Request, Response};
use kit_http::protocol::{HttpProtocol, NativeRequestHead};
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

#[test]
fn urls_and_query_values_are_hidden() {
    let url = format!("https://ann:{SECRET}@example.test/x?key={SECRET}#{SECRET}");
    let shown = "https://[REDACTED]@example.test/x?key=[REDACTED]#[REDACTED]";
    let check = |text: String, part: String| {
        assert_hidden(&text);
        assert!(text.contains(&part), "no {part} in: {text}");
    };
    let pairs = r#"query_params: {"sig": "[REDACTED]"}"#;

    let req = Request::new(HttpMethod::Get, url.as_str()).query("sig", SECRET);
    check(format!("{req:?}"), format!("url: {shown:?}"));
    check(format!("{req:?}"), pairs.to_string());

    let req = ExtractedRequest::new(HttpMethod::Get, url.as_str())
        .with_query_params(vec![("sig".into(), SECRET.into())]);
    check(format!("{req:?}"), format!("url: {shown:?}"));
    check(format!("{req:?}"), pairs.to_string());

    let res = Response::new(200).with_final_url(url.as_str());
    check(format!("{res:?}"), format!("final_url: {shown:?}"));
    let builder = HttpResponseBuilder::new().url(url.as_str());
    check(format!("{builder:?}"), format!("final_url: {shown:?}"));

    let config = HttpClientConfig::new().base_url(url.as_str());
    check(format!("{config:?}"), format!("base_url: Some({shown:?})"));
    check(
        format!("{config:?}"),
        "block_private_addresses: false".to_string(),
    );
    let client = HttpClient::new(config).expect("a client");
    check(format!("{client:?}"), format!("base_url: Some({shown:?})"));

    let head = NativeRequestHead::new(HttpProtocol::Http1, "GET", "/x")
        .with_query_string(format!("key={SECRET}"));
    check(
        format!("{head:?}"),
        r#"query_string: Some("key=[REDACTED]")"#.to_string(),
    );

    let req = request_response::Request::new(
        "GET".into(),
        "/x".into(),
        HashMap::from([("sig".to_string(), SECRET.to_string())]),
        HashMap::new(),
        Vec::new(),
        Vec::new(),
        HashMap::new(),
    )
    .expect("valid request");
    check(
        format!("{req:?}"),
        r#"query_params: Some({"sig": "[REDACTED]"})"#.to_string(),
    );
}

#[test]
fn streaming_response_hides_secret_headers() {
    let res = kit_http::app::StreamingResponse::new(200).with_headers(HashMap::from([
        ("set-cookie".to_string(), format!("session={SECRET}")),
        ("x-trace".to_string(), "abc".to_string()),
    ]));
    let text = format!("{res:?}");
    assert_hidden(&text);
    assert!(text.contains(r#""x-trace": "abc""#), "{text}");
    assert!(text.contains("status_code: 200"), "{text}");
}
