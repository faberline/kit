//! Tests of `ExtractedRequest`, with the crate-private `build_reqwest`.

use std::collections::HashMap;
use std::time::Duration;

use crate::client::request::{ExtractedAuth, ExtractedBody, ExtractedRequest, MultipartField};
use crate::client::HttpError;
use crate::http::{Cookie, Request};
use serde_json::json;

fn build(extracted: &ExtractedRequest, base: Option<&str>) -> reqwest::Request {
    extracted
        .build_reqwest(&reqwest::Client::new(), base)
        .unwrap()
        .build()
        .unwrap()
}

fn one_field() -> MultipartField {
    MultipartField::new("f".to_string(), b"hi".to_vec())
        .with_filename("a.txt".to_string())
        .with_mime_type("text/plain".to_string())
}

#[test]
fn from_request_joins_cookies_into_one_cookie_header() {
    let req = Request::get("/x")
        .cookie(Cookie::new("a", "1"))
        .cookie(Cookie::new("b", "2"));
    let extracted = ExtractedRequest::from(req);
    assert!(extracted
        .headers
        .contains(&("cookie".to_string(), "a=1; b=2".to_string())));
}

#[test]
fn from_request_body_none() {
    let extracted = ExtractedRequest::from(Request::get("/x"));
    assert!(matches!(extracted.body, ExtractedBody::None));
}

#[test]
fn from_request_body_json() {
    let extracted = ExtractedRequest::from(Request::post("/x").json_value(json!({"a": 1})));
    assert!(matches!(extracted.body, ExtractedBody::Json(ref v) if v["a"] == 1));
}

#[test]
fn from_request_body_form() {
    let mut data = HashMap::new();
    data.insert("k".to_string(), "v".to_string());
    let extracted = ExtractedRequest::from(Request::post("/x").form(data));
    assert!(
        matches!(extracted.body, ExtractedBody::Form(ref d) if d == &vec![("k".to_string(), "v".to_string())])
    );
}

#[test]
fn from_request_body_multipart() {
    let extracted = ExtractedRequest::from(Request::post("/x").multipart(vec![one_field()]));
    assert!(matches!(extracted.body, ExtractedBody::Multipart(ref f) if f.len() == 1));
}

#[test]
fn from_request_body_bytes() {
    let extracted = ExtractedRequest::from(Request::post("/x").bytes(vec![1, 2]));
    assert!(matches!(extracted.body, ExtractedBody::Bytes(ref b) if b == &vec![1u8, 2]));
}

#[test]
fn from_request_body_text() {
    let extracted = ExtractedRequest::from(Request::post("/x").text("hi"));
    assert!(matches!(extracted.body, ExtractedBody::Text(ref t) if t == "hi"));
}

#[test]
fn from_request_auth_none() {
    let extracted = ExtractedRequest::from(Request::get("/x"));
    assert!(matches!(extracted.auth, ExtractedAuth::None));
}

#[test]
fn from_request_auth_basic() {
    let extracted = ExtractedRequest::from(Request::get("/x").basic_auth("u", "p"));
    assert!(matches!(
        extracted.auth,
        ExtractedAuth::Basic { ref username, ref password } if username == "u" && password == "p"
    ));
}

#[test]
fn from_request_auth_bearer() {
    let extracted = ExtractedRequest::from(Request::get("/x").bearer_auth("t"));
    assert!(matches!(extracted.auth, ExtractedAuth::Bearer(ref t) if t == "t"));
}

#[test]
fn from_request_timeout_becomes_millis() {
    let extracted = ExtractedRequest::from(Request::get("/x").timeout(Duration::from_millis(1500)));
    assert_eq!(extracted.timeout_ms, Some(1500));
    assert_eq!(ExtractedRequest::from(Request::get("/x")).timeout_ms, None);
}

#[test]
fn build_reqwest_checks_each_request_cookie() {
    let good = ExtractedRequest::from(Request::get("/p").cookie(Cookie::new("sid", "abc")));
    let req = build(&good, Some("http://127.0.0.1:1"));
    assert_eq!(req.headers()["cookie"], "sid=abc");

    let bad = ExtractedRequest::from(
        Request::get("/p")
            .cookie(Cookie::new("sid", "abc"))
            .cookie(Cookie::new("sid", "x; admin=1")),
    );
    let error = bad
        .build_reqwest(&reqwest::Client::new(), Some("http://127.0.0.1:1"))
        .unwrap_err();
    assert!(matches!(error, HttpError::InvalidRequest(_)));
}

#[test]
fn build_reqwest_joins_base_and_path() {
    let extracted = ExtractedRequest::from(Request::get("/p"));
    let req = build(&extracted, Some("http://127.0.0.1:1"));
    assert_eq!(req.url().as_str(), "http://127.0.0.1:1/p");
}

#[test]
fn build_reqwest_adds_slash_to_relative_path() {
    let extracted = ExtractedRequest::from(Request::get("p"));
    let req = build(&extracted, Some("http://127.0.0.1:1"));
    assert_eq!(req.url().as_str(), "http://127.0.0.1:1/p");
}

#[test]
fn build_reqwest_trims_trailing_slash_of_base() {
    let extracted = ExtractedRequest::from(Request::get("p"));
    let req = build(&extracted, Some("http://127.0.0.1:1/"));
    assert_eq!(req.url().as_str(), "http://127.0.0.1:1/p");
}

#[test]
fn build_reqwest_absolute_http_url_ignores_base() {
    let extracted = ExtractedRequest::from(Request::get("http://127.0.0.1:2/abs"));
    let req = build(&extracted, Some("http://127.0.0.1:1"));
    assert_eq!(req.url().as_str(), "http://127.0.0.1:2/abs");
}

#[test]
fn build_reqwest_absolute_https_url_ignores_base() {
    let extracted = ExtractedRequest::from(Request::get("https://127.0.0.1:2/abs"));
    let req = build(&extracted, Some("http://127.0.0.1:1"));
    assert_eq!(req.url().as_str(), "https://127.0.0.1:2/abs");
}

#[test]
fn build_reqwest_without_base_uses_url_as_is() {
    let extracted = ExtractedRequest::from(Request::get("http://127.0.0.1:3/none"));
    let req = build(&extracted, None);
    assert_eq!(req.url().as_str(), "http://127.0.0.1:3/none");
}

#[test]
fn build_reqwest_method_get() {
    let extracted = ExtractedRequest::from(Request::get("http://127.0.0.1:1/m"));
    assert_eq!(build(&extracted, None).method(), reqwest::Method::GET);
}

#[test]
fn build_reqwest_method_post() {
    let extracted = ExtractedRequest::from(Request::post("http://127.0.0.1:1/m"));
    assert_eq!(build(&extracted, None).method(), reqwest::Method::POST);
}

#[test]
fn build_reqwest_method_put() {
    let extracted = ExtractedRequest::from(Request::put("http://127.0.0.1:1/m"));
    assert_eq!(build(&extracted, None).method(), reqwest::Method::PUT);
}

#[test]
fn build_reqwest_method_patch() {
    let extracted = ExtractedRequest::from(Request::patch("http://127.0.0.1:1/m"));
    assert_eq!(build(&extracted, None).method(), reqwest::Method::PATCH);
}

#[test]
fn build_reqwest_method_delete() {
    let extracted = ExtractedRequest::from(Request::delete("http://127.0.0.1:1/m"));
    assert_eq!(build(&extracted, None).method(), reqwest::Method::DELETE);
}

#[test]
fn build_reqwest_method_head() {
    let extracted = ExtractedRequest::from(Request::head("http://127.0.0.1:1/m"));
    assert_eq!(build(&extracted, None).method(), reqwest::Method::HEAD);
}

#[test]
fn build_reqwest_method_options() {
    let extracted = ExtractedRequest::from(Request::options("http://127.0.0.1:1/m"));
    assert_eq!(build(&extracted, None).method(), reqwest::Method::OPTIONS);
}

#[test]
fn build_reqwest_json_body_sets_content_type() {
    let extracted =
        ExtractedRequest::from(Request::post("http://127.0.0.1:1/j").json_value(json!({"a": 1})));
    let req = build(&extracted, None);
    assert_eq!(
        req.headers()["content-type"].to_str().unwrap(),
        "application/json"
    );
}

#[test]
fn build_reqwest_form_body_sets_content_type() {
    let mut data = HashMap::new();
    data.insert("k".to_string(), "v".to_string());
    let extracted = ExtractedRequest::from(Request::post("http://127.0.0.1:1/f").form(data));
    let req = build(&extracted, None);
    assert_eq!(
        req.headers()["content-type"].to_str().unwrap(),
        "application/x-www-form-urlencoded"
    );
}

#[test]
fn build_reqwest_multipart_body_sets_content_type() {
    let extracted =
        ExtractedRequest::from(Request::post("http://127.0.0.1:1/m").multipart(vec![one_field()]));
    let req = build(&extracted, None);
    assert!(req.headers()["content-type"]
        .to_str()
        .unwrap()
        .starts_with("multipart/form-data"));
}

#[test]
fn build_reqwest_bytes_body_is_present() {
    let extracted = ExtractedRequest::from(Request::post("http://127.0.0.1:1/b").bytes(vec![1, 2]));
    let req = build(&extracted, None);
    assert_eq!(req.body().unwrap().as_bytes(), Some(&[1u8, 2][..]));
}

#[test]
fn build_reqwest_text_body_is_present() {
    let extracted = ExtractedRequest::from(Request::post("http://127.0.0.1:1/t").text("hi"));
    let req = build(&extracted, None);
    assert_eq!(req.body().unwrap().as_bytes(), Some(&b"hi"[..]));
}

#[test]
fn build_reqwest_no_body_has_no_body() {
    let extracted = ExtractedRequest::from(Request::get("http://127.0.0.1:1/n"));
    assert!(build(&extracted, None).body().is_none());
}

#[test]
fn build_reqwest_basic_auth_sets_authorization() {
    let extracted =
        ExtractedRequest::from(Request::get("http://127.0.0.1:1/a").basic_auth("u", "p"));
    let req = build(&extracted, None);
    assert_eq!(
        req.headers()["authorization"].to_str().unwrap(),
        "Basic dTpw"
    );
}

#[test]
fn build_reqwest_bearer_auth_sets_authorization() {
    let extracted = ExtractedRequest::from(Request::get("http://127.0.0.1:1/a").bearer_auth("t"));
    let req = build(&extracted, None);
    assert_eq!(req.headers()["authorization"].to_str().unwrap(), "Bearer t");
}

#[test]
fn build_reqwest_timeout_is_applied() {
    let mut extracted = ExtractedRequest::from(Request::get("http://127.0.0.1:1/t"));
    extracted.timeout_ms = Some(250);
    let req = build(&extracted, None);
    assert_eq!(req.timeout(), Some(&Duration::from_millis(250)));
}

#[test]
fn build_reqwest_query_params_appear_in_url() {
    let extracted = ExtractedRequest::from(Request::get("http://127.0.0.1:1/q").query("page", "2"));
    let req = build(&extracted, None);
    assert_eq!(req.url().query(), Some("page=2"));
}

#[test]
fn build_reqwest_invalid_multipart_mime_is_error() {
    let field =
        MultipartField::new("f".to_string(), Vec::new()).with_mime_type("not a mime".to_string());
    let extracted =
        ExtractedRequest::from(Request::post("http://127.0.0.1:1/bad").multipart(vec![field]));
    let error = extracted
        .build_reqwest(&reqwest::Client::new(), None)
        .unwrap_err();
    assert!(
        matches!(&error, HttpError::InvalidRequest(m) if m.starts_with("invalid MIME type")),
        "{error}"
    );
}

#[test]
fn build_reqwest_multipart_field_without_mime_is_accepted() {
    let field = MultipartField::new("f".to_string(), b"x".to_vec());
    let extracted =
        ExtractedRequest::from(Request::post("http://127.0.0.1:1/m").multipart(vec![field]));
    assert!(extracted
        .build_reqwest(&reqwest::Client::new(), None)
        .is_ok());
}

#[test]
fn build_reqwest_joins_base_path_and_query() {
    let extracted: ExtractedRequest = Request::get("/items").query("page", "2").into();
    let built = build(&extracted, Some("https://api.example.test/"));
    assert_eq!(
        built.url().as_str(),
        "https://api.example.test/items?page=2"
    );
}

#[test]
fn from_request_huge_timeout_saturates() {
    let extracted = ExtractedRequest::from(Request::get("/x").timeout(Duration::MAX));
    assert_eq!(extracted.timeout_ms, Some(u64::MAX));
    let wrapped = ExtractedRequest::from(
        Request::get("/x").timeout(Duration::from_secs(18_446_744_073_709_552)),
    );
    assert_eq!(wrapped.timeout_ms, Some(u64::MAX));
}

#[test]
fn build_reqwest_puts_each_path_parameter_in_the_url() {
    let request = Request::get("/p/{id}/{name}?of={id}")
        .path_param("id", "a/b c?{name}")
        .path_param("name", "é..-_~");
    let req = build(&ExtractedRequest::from(request), Some("http://127.0.0.1:1"));
    assert_eq!(
        req.url().as_str(),
        "http://127.0.0.1:1/p/a%2Fb%20c%3F%7Bname%7D/%C3%A9..-_~?of=a%2Fb%20c%3F%7Bname%7D"
    );
}

#[test]
fn build_reqwest_refuses_a_path_parameter_without_a_valid_place() {
    for (url, value, text) in [
        ("/p/7", "7", "the URL has no {id}"),
        ("/p/{ids}", "7", "the URL has no {id}"),
        ("/p/{id}", "", "is empty"),
        ("/p/{id}", ".", "is empty"),
        ("/p/{id}/x", "..", "is empty"),
    ] {
        let extracted = ExtractedRequest::from(Request::get(url).path_param("id", value));
        let error = extracted
            .build_reqwest(&reqwest::Client::new(), Some("http://127.0.0.1:1"))
            .unwrap_err();
        assert!(
            matches!(&error, HttpError::InvalidRequest(m) if m.contains(text)),
            "{url} {value}: {error}"
        );
    }
}

/// A router fills `path_params` and leaves the path as it came (#1695).
#[test]
fn the_debug_output_hides_the_path_parameters_of_a_server_request() {
    for (url, shown) in [
        ("/v7/bot/s1?k=v", "/v7/bot/[REDACTED]?k=[REDACTED]"),
        ("/v7/bot/{id}", "/v7/bot/{id}"),
        ("/v7/bot/x-s1", "[REDACTED]"),
    ] {
        let text = format!("{:?}", Request::get(url).path_param("id", "s1"));
        assert!(text.contains(&format!("url: {shown:?}")), "{text}");
    }
}

#[test]
fn the_debug_output_hides_each_path_parameter() {
    let shown = |url: &str, change: fn(&mut String)| {
        let request = Request::get(url)
            .path_param("id", "canary 9f3c")
            .path_param("n", "7");
        let mut extracted = ExtractedRequest::from(request);
        assert!(extracted.url.contains("canary%209f3c"));
        change(&mut extracted.url);
        let text = format!("{extracted:?}");
        assert!(!text.contains("canary"), "{text}");
        extracted.url_without_path_values()
    };
    let path = "/bot/[REDACTED]/x[REDACTED]";
    assert_eq!(shown("/bot/{id}/x{n}", |_| {}), path);
    // A middleware puts the base in front of the URL.
    let base = |url: &mut String| url.insert_str(0, "https://h.test");
    assert_eq!(
        shown("/bot/{id}/x{n}", base),
        format!("https://h.test{path}")
    );
    // After another change nothing is shown.
    let lower = |url: &mut String| *url = url.replace("/bot", "/BOT");
    assert_eq!(shown("/bot/{id}/x{n}", lower), "[REDACTED]");
    // A value in another part of the URL.
    for url in [
        "https://{id}:{n}@h.test/",
        "https://{id}.test/{n}",
        "/a?k={id}#{n}",
    ] {
        shown(url, |_| {});
    }
    // The other parts of the URL are visible, as without a path parameter.
    let plain = ExtractedRequest::from(Request::get("/bot/7"));
    assert!(format!("{plain:?}").contains("url: \"/bot/7\""));
}
