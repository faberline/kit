//! Findings of audit round 64 (#1711): schema components, base URL join, retry of a body read,
//! scheme case and router prefix.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kit_http::app::{App, Endpoint, Router};
use kit_http::client::config::{BackoffStrategy, RetryConfig};
use kit_http::client::middleware::{MiddlewareChain, Next, RetryMiddleware};
use kit_http::client::request::ExtractedRequest;
use kit_http::client::response::HttpResponseBuilder;
use kit_http::client::{HttpClient, HttpClientConfig, HttpError};
use kit_http::http::Request;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::closed_port::closed_port;

// ---------------------------------------------------------------------------
// Schema components
// ---------------------------------------------------------------------------

const REAL: &str = r#"{"type":"object","required":["id"]}"#;
const OTHER: &str = r#"{"type":"object","required":["name"]}"#;

fn component(endpoints: Vec<Endpoint>) -> Value {
    let mut app = App::new(HashMap::new());
    for endpoint in endpoints {
        app.add_endpoint(endpoint);
    }
    let doc: Value = serde_json::from_str(&app.openapi_json()).unwrap();
    doc["components"]["schemas"]["User"].clone()
}

fn stub() -> Value {
    json!({"title": "User", "type": "object"})
}

fn bare(path: &str) -> Endpoint {
    Endpoint::new("POST", path).with_request_model("User")
}

fn with_schema(path: &str, schema: &str) -> Endpoint {
    Endpoint::new("GET", path)
        .with_response_model("User")
        .with_response_schema_json(schema)
}

#[test]
fn a_real_schema_replaces_a_stub_in_any_order() {
    let real: Value = serde_json::from_str(REAL).unwrap();
    assert_eq!(
        component(vec![bare("/a"), with_schema("/b", REAL)]),
        real,
        "stub first"
    );
    assert_eq!(
        component(vec![with_schema("/b", REAL), bare("/a")]),
        real,
        "schema first"
    );
    assert_eq!(
        component(vec![with_schema("/a", "not json"), with_schema("/b", REAL)]),
        real,
        "a schema that is not JSON is a stub"
    );
}

#[test]
fn the_first_real_schema_stays() {
    let first = vec![
        bare("/a"),
        with_schema("/b", REAL),
        with_schema("/c", OTHER),
    ];
    assert_eq!(
        component(first),
        serde_json::from_str::<Value>(REAL).unwrap()
    );
    // A real schema with the text of a stub is real.
    let same_as_stub = r#"{"title":"User","type":"object"}"#;
    let endpoints = vec![with_schema("/a", same_as_stub), with_schema("/b", REAL)];
    assert_eq!(component(endpoints), stub());
    assert_eq!(component(vec![bare("/a"), bare("/b")]), stub());
}

// ---------------------------------------------------------------------------
// Raw server
// ---------------------------------------------------------------------------

/// Answers each connection with an empty 200 and keeps the request head.
async fn recording_server() -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let heads = Arc::new(Mutex::new(Vec::new()));
    let seen = heads.clone();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut data = Vec::new();
            let mut buffer = [0u8; 4096];
            while !data.windows(4).any(|w| w == b"\r\n\r\n") {
                let read = stream.read(&mut buffer).await.unwrap_or(0);
                if read == 0 {
                    break;
                }
                data.extend_from_slice(&buffer[..read]);
            }
            seen.lock()
                .unwrap()
                .push(String::from_utf8_lossy(&data).into_owned());
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await;
        }
    });
    (addr.to_string(), heads)
}

fn client_with_base(base: &str) -> HttpClient {
    HttpClient::new(HttpClientConfig::new().base_url(base)).unwrap()
}

/// The request target that the server gets for `request` through `base`, where `{addr}` in
/// `base` is the address of the server.
async fn target(base: &str, request: Request) -> String {
    let (addr, heads) = recording_server().await;
    let client = client_with_base(&base.replace("{addr}", &addr));
    client.send(request).await.unwrap();
    let head = heads.lock().unwrap()[0].clone();
    head.split_whitespace().nth(1).unwrap().to_string()
}

// ---------------------------------------------------------------------------
// Base URL with a query or a fragment
// ---------------------------------------------------------------------------

#[tokio::test]
async fn the_path_goes_before_the_query_of_the_base_url() {
    for (base, url, sent) in [
        ("http://{addr}/v1?key=s", "/users", "/v1/users?key=s"),
        ("http://{addr}/v1/?key=s", "users", "/v1/users?key=s"),
        ("http://{addr}?key=s", "/users", "/users?key=s"),
        ("http://{addr}/v1?a=/x/", "/users", "/v1/users?a=/x/"),
        (
            "http://{addr}/v1?key=s",
            "/users?page=1",
            "/v1/users?key=s&page=1",
        ),
        ("http://{addr}/v1?key=s", "/users?", "/v1/users?key=s"),
        ("http://{addr}/v1?key=s", "/users#part", "/v1/users?key=s"),
        ("http://{addr}/v1?", "/users?page=1", "/v1/users?page=1"),
        ("http://{addr}/v1?key=s#top", "/users", "/v1/users?key=s"),
        ("http://{addr}/v1#top", "/users", "/v1/users"),
        ("http://{addr}/v1#top?no", "/users", "/v1/users"),
        ("http://{addr}/v1", "/users?page=1", "/v1/users?page=1"),
    ] {
        assert_eq!(
            target(base, Request::get(url)).await,
            sent,
            "{base} + {url}"
        );
    }
}

#[tokio::test]
async fn request_query_parameters_follow_the_query_of_the_base_url() {
    let request = Request::get("/users").query("page", "2");
    let sent = target("http://{addr}/v1?key=s", request).await;
    assert_eq!(sent, "/v1/users?key=s&page=2");
}

#[tokio::test]
async fn the_query_of_the_base_url_is_not_in_an_error_or_debug_text() {
    let closed = closed_port();
    let base = format!("{}?key=sekret-value", closed.url("/v1"));
    let client = client_with_base(&base);
    let error = client.get("/users").await.unwrap_err();
    let mut texts = vec![
        error.to_string(),
        format!("{error:?}"),
        format!("{client:?}"),
        format!("{:?}", HttpClientConfig::new().base_url(&base)),
    ];
    let mut source = std::error::Error::source(&error);
    while let Some(inner) = source {
        texts.push(format!("{inner} {inner:?}"));
        source = inner.source();
    }
    for text in texts {
        assert!(!text.contains("sekret-value"), "{text}");
    }

    let (addr, _) = recording_server().await;
    let client = client_with_base(&format!("http://{addr}/v1?key=sekret-value"));
    let response = client.get("/users").await.unwrap();
    let text = format!("{response:?}");
    assert!(!text.contains("sekret-value"), "{text}");
}

// ---------------------------------------------------------------------------
// Scheme case
// ---------------------------------------------------------------------------

#[tokio::test]
async fn an_absolute_url_with_any_scheme_case_does_not_join_the_base_url() {
    for scheme in ["http", "HTTP", "HtTp"] {
        let (base, base_heads) = recording_server().await;
        let (other, other_heads) = recording_server().await;
        let client = client_with_base(&format!("http://{base}/v1?key=s"));
        client.get(&format!("{scheme}://{other}/x")).await.unwrap();
        assert!(base_heads.lock().unwrap().is_empty(), "{scheme}");
        let head = other_heads.lock().unwrap()[0].clone();
        assert!(head.starts_with("GET /x HTTP/1.1\r\n"), "{scheme}: {head}");
    }
}

#[tokio::test]
async fn scheme_case_does_not_change_the_headers_or_the_authentication() {
    let (base, _) = recording_server().await;
    let (other, heads) = recording_server().await;
    let client = client_with_base(&format!("http://{base}/v1?key=s"));
    for scheme in ["http", "HTTP"] {
        let request = Request::get(format!("{scheme}://{other}/x"))
            .header("x-api-key", "k")
            .bearer_auth("t");
        client.send(request).await.unwrap();
    }
    let heads = heads.lock().unwrap();
    assert_eq!(heads[0], heads[1]);
    assert!(heads[0].contains("authorization: Bearer t"), "{}", heads[0]);
}

#[tokio::test]
async fn the_address_filter_reads_an_upper_case_absolute_url() {
    let config = HttpClientConfig::new()
        .base_url("http://public.invalid/v1")
        .block_private_addresses(true);
    let client = HttpClient::new(config).unwrap();
    for url in ["HTTP://127.0.0.1:1/x", "HTTPS://127.0.0.1:1/x"] {
        let error = client.get(url).await.unwrap_err();
        assert!(
            matches!(&error, HttpError::InvalidRequest(m) if m.contains("address not allowed")),
            "{url}: {error:?}"
        );
    }
}

#[tokio::test]
async fn a_relative_url_that_looks_like_a_scheme_joins_the_base_url() {
    for url in ["ht", "httpx:/a", "/é"] {
        let sent = target("http://{addr}/v1", Request::get(url)).await;
        assert!(sent.starts_with("/v1/"), "{url}: {sent}");
    }
}

// ---------------------------------------------------------------------------
// Retry of a body read
// ---------------------------------------------------------------------------

/// The first `stalls` connections send a part of the body and then nothing. The later ones send
/// the whole body.
async fn stalling_server(stalls: usize) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let n = seen.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let _ = stream.read(&mut [0u8; 4096]).await;
                let body = if n < stalls { "abc" } else { "abcdefghij" };
                let text = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\n{body}"
                );
                let _ = stream.write_all(text.as_bytes()).await;
                tokio::time::sleep(Duration::from_secs(30)).await;
            });
        }
    });
    (format!("http://{addr}/x"), count)
}

fn retry() -> RetryConfig {
    RetryConfig::new()
        .with_max_retries(2)
        .with_initial_delay(Duration::from_millis(10))
        .with_backoff(BackoffStrategy::Constant)
}

fn body_client(retry: Option<RetryConfig>) -> HttpClient {
    let mut config = HttpClientConfig::new().read_timeout(Duration::from_millis(200));
    if let Some(retry) = retry {
        config = config.retry(retry);
    }
    HttpClient::new(config).unwrap()
}

#[tokio::test]
async fn a_timeout_in_the_body_is_retried() {
    let _events = crate::coverage_client_client::enable_events();
    let (url, count) = stalling_server(1).await;
    let response = body_client(Some(retry())).get(&url).await.unwrap();
    assert_eq!(response.body, b"abcdefghij");
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_timeout_in_the_body_stops_at_max_retries() {
    let (url, count) = stalling_server(usize::MAX).await;
    let error = body_client(Some(retry())).get(&url).await.unwrap_err();
    assert!(error.is_timeout(), "{error:?}");
    assert_eq!(count.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn a_timeout_in_the_body_follows_the_retry_rules() {
    for (request, config) in [
        (Request::post("/"), Some(retry())),
        (Request::patch("/"), Some(retry())),
        (
            Request::get("/"),
            Some(retry().with_retry_on_timeout(false)),
        ),
        (Request::get("/"), None),
    ] {
        let (url, count) = stalling_server(usize::MAX).await;
        let mut request = request;
        request.url = url;
        let error = body_client(config).send(request).await.unwrap_err();
        assert!(error.is_timeout(), "{error:?}");
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }
}

/// A chain over a client with no retry sends a request `1 + max_retries` times of the chain.
#[tokio::test]
async fn retry_middleware_does_not_multiply_the_attempts_of_a_client_with_no_retry() {
    let (url, count) = stalling_server(usize::MAX).await;
    let client = body_client(None);
    let terminal: Next = Arc::new(move |request: ExtractedRequest| {
        let client = client.clone();
        Box::pin(async move {
            client.execute(request).await?;
            Ok(HttpResponseBuilder::new().build())
        })
    });
    let config = kit_http::client::RetryConfig::new().with_max_retries(1);
    let chain = MiddlewareChain::new().with(RetryMiddleware::new(config));
    let request = ExtractedRequest::from(Request::get(url));
    let error = chain.execute(request, terminal).await.unwrap_err();
    assert!(error.is_timeout(), "{error:?}");
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

// ---------------------------------------------------------------------------
// Router prefix
// ---------------------------------------------------------------------------

fn prefixed_app() -> App {
    let mut app = App::new(HashMap::new());
    app.router = Router::new("/api", Vec::new());
    app.add_endpoint(Endpoint::new("GET", "/items/{id}"));
    app.add_endpoint(Endpoint::new("GET", "/"));
    let mut bare = Endpoint::new("POST", "/");
    bare.path = "submit".to_string();
    app.add_endpoint(bare);
    let mut empty = Endpoint::new("PUT", "/");
    empty.path = String::new();
    app.add_endpoint(empty);
    app
}

#[test]
fn the_openapi_document_has_the_router_prefix() {
    let app = prefixed_app();
    let doc: Value = serde_json::from_str(&app.openapi_json()).unwrap();
    let paths = doc["paths"].as_object().unwrap();
    let mut names: Vec<&str> = paths.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(names, ["/api", "/api/items/{id}", "/api/submit"]);
    assert!(paths["/api"]["get"].is_object() && paths["/api"]["put"].is_object());
    assert_eq!(
        paths["/api/items/{id}"]["get"]["parameters"][0]["name"],
        "id"
    );
    // The same text as `full_path`, so the prefix is there one time.
    assert_eq!(
        app.router.full_path(&app.router.routes[0]),
        "/api/items/{id}"
    );
}

#[test]
fn the_preflight_check_matches_the_router_prefix() {
    let app = prefixed_app();
    let matched = |method: &str, path: &str| -> Value {
        let out = app.preflight_request_json(method, path, Value::Null, HashMap::new());
        serde_json::from_str::<Value>(&out).unwrap()["matched"].clone()
    };
    for (method, path) in [
        ("GET", "/api/items/{id}"),
        ("GET", "/api"),
        ("POST", "api/submit"),
        ("PUT", "/api"),
    ] {
        assert_eq!(matched(method, path), true, "{method} {path}");
    }
    for (method, path) in [("GET", "/items/{id}"), ("GET", "/"), ("GET", "/api/api")] {
        assert_eq!(matched(method, path), false, "{method} {path}");
    }
}
