//! `Debug` output hides tokens, passwords, cookie values and secret headers (#602).

use std::collections::HashMap;

use kit_http::client::request::{ExtractedAuth, ExtractedBody, ExtractedRequest};
use kit_http::client::response::HttpResponseBuilder;
use kit_http::client::{AuthMiddleware, HttpClient, HttpClientConfig};
use kit_http::http::{Auth, Cookie, HttpMethod, MultipartField, Request, RequestBody, Response};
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
        ("accept".to_string(), "abc".to_string()),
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
    assert!(text.contains(r#""accept": "abc""#), "{text}");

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
        ("accept".to_string(), "abc".to_string()),
    ]));
    let text = format!("{res:?}");
    assert_hidden(&text);
    assert!(text.contains(r#""accept": "abc""#), "{text}");
    assert!(text.contains("status_code: 200"), "{text}");
}

#[test]
fn bodies_show_the_kind_and_the_size_only() {
    let field = || {
        MultipartField::new("file", SECRET.into())
            .with_filename(SECRET)
            .with_mime_type("text/plain")
    };
    let pair = || (SECRET.to_string(), SECRET.to_string());
    let json = || serde_json::json!({ "password": SECRET });
    for (body, extracted, shown) in [
        (RequestBody::None, ExtractedBody::None, "None"),
        (
            RequestBody::Json(json()),
            ExtractedBody::Json(json()),
            "Json(27 bytes)",
        ),
        (
            RequestBody::Form(HashMap::from([pair()])),
            ExtractedBody::Form(vec![pair()]),
            "Form(1 fields)",
        ),
        (
            RequestBody::Multipart(vec![field()]),
            ExtractedBody::Multipart(vec![field()]),
            "Multipart(1 fields)",
        ),
        (
            RequestBody::Bytes(SECRET.into()),
            ExtractedBody::Bytes(SECRET.into()),
            "Bytes(12 bytes)",
        ),
        (
            RequestBody::Text(SECRET.into()),
            ExtractedBody::Text(SECRET.into()),
            "Text(12 bytes)",
        ),
    ] {
        assert_eq!(format!("{body:?}"), shown);
        assert_eq!(format!("{extracted:?}"), shown);
    }
    assert_eq!(
        format!("{:?}", field()),
        r#"MultipartField { name: "file", filename: Some("[REDACTED]"), mime_type: Some("text/plain"), data: 12 bytes }"#
    );
}

#[test]
fn requests_and_responses_hide_the_body_and_the_path_parameters() {
    let params = HashMap::from([("id".to_string(), SECRET.to_string())]);
    let shown = r#"{"id": "[REDACTED]"}"#;

    let mut req = Request::new(HttpMethod::Post, "/x").text(SECRET);
    req.path_params = params.clone();
    let text = format!("{req:?}");
    assert_hidden(&text);
    assert!(text.contains("body: Text(12 bytes)"), "{text}");
    assert!(text.contains(&format!("path_params: {shown}")), "{text}");

    let res = Response::new(200).with_body(SECRET.into());
    let builder = HttpResponseBuilder::new().body(SECRET.into());
    for text in [format!("{res:?}"), format!("{builder:?}")] {
        assert!(!text.contains(SECRET), "{text}");
        assert!(text.contains("body: 12 bytes"), "{text}");
    }

    let req = request_response::Request::new(
        "POST".into(),
        format!("/x?key={SECRET}"),
        HashMap::new(),
        HashMap::new(),
        Vec::new(),
        SECRET.into(),
        params,
    )
    .expect("valid request");
    let text = format!("{req:?}");
    assert_hidden(&text);
    assert!(text.contains(r#"path: "/x?key=[REDACTED]""#), "{text}");
    assert!(text.contains("body: Some(12 bytes)"), "{text}");
    assert!(
        text.contains(&format!("path_params: Some({shown})")),
        "{text}"
    );

    let res = request_response::Response::new(
        200,
        SECRET.into(),
        HashMap::new(),
        Vec::new(),
        "text/plain".into(),
    )
    .expect("valid response");
    let text = format!("{res:?}");
    assert!(!text.contains(SECRET), "{text}");
    assert!(text.contains("body: Some(12 bytes)"), "{text}");
}

#[test]
fn a_header_that_is_not_plain_is_hidden() {
    for name in [
        "Location",
        "X-Amz-Security-Token",
        "X-CSRF-Token",
        "X-Hub-Signature-256",
        "X-Unknown",
    ] {
        assert_hidden(&format!(
            "{:?}",
            Response::new(200).with_header(name, SECRET)
        ));
    }
}

/// The path of a server request has the values of the path parameters.
#[test]
fn the_path_of_a_request_with_path_parameters_is_hidden() {
    let request = |params: HashMap<String, String>| {
        let path = format!("/bot/{SECRET}");
        let (query, headers) = (HashMap::new(), HashMap::new());
        let (cookies, body) = (Vec::new(), Vec::new());
        request_response::Request::new("GET".into(), path, query, headers, cookies, body, params)
            .expect("valid request")
    };
    let text = format!(
        "{:?}",
        request(HashMap::from([("t".into(), SECRET.into())]))
    );
    assert_hidden(&text);
    assert!(text.contains("path: \"/bot/[REDACTED]\""), "{text}");
    let text = format!("{:?}", request(HashMap::new()));
    assert!(text.contains("path: \"/bot/"), "{text}");
}
