use std::pin::Pin;
use std::time::Duration;

use bytes::Bytes;
use futures::{Stream, StreamExt};
use kit_http::client::config::{BackoffStrategy, RetryConfig};
use kit_http::client::request::ExtractedRequest;
use kit_http::client::{HttpClient, HttpClientConfig, HttpError, HttpMethod};
use kit_http::http::Request;
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Subscriber that enables every event, so the field expressions of the
/// tracing macros run.
struct EventSubscriber;

impl tracing::Subscriber for EventSubscriber {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

pub(crate) fn enable_events() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(EventSubscriber)
}

fn retry(max_retries: u32, backoff: BackoffStrategy) -> RetryConfig {
    RetryConfig::new()
        .with_max_retries(max_retries)
        .with_initial_delay(Duration::from_millis(10))
        .with_max_delay(Duration::from_secs(1))
        .with_backoff(backoff)
}

fn client_for(server: &MockServer, retry: Option<RetryConfig>) -> HttpClient {
    let mut config = HttpClientConfig::new().base_url(server.uri());
    if let Some(retry) = retry {
        config = config.retry(retry);
    }
    HttpClient::new(config).unwrap()
}

async fn read_stream(
    stream: Pin<Box<dyn Stream<Item = Result<Bytes, HttpError>> + Send>>,
) -> Vec<u8> {
    let mut stream = stream;
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        out.extend_from_slice(&chunk.unwrap());
    }
    out
}

async fn hits(server: &MockServer) -> usize {
    server.received_requests().await.unwrap().len()
}

#[tokio::test]
async fn get_helper_sends_get() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/x"))
        .respond_with(ResponseTemplate::new(200).set_body_string("ok"))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    let response = client.get("/x").await.unwrap();
    assert_eq!(response.status_code, 200);
    assert_eq!(response.text().unwrap(), "ok");
}

#[tokio::test]
async fn post_helper_sends_post_with_json() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/x"))
        .respond_with(ResponseTemplate::new(201))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    let response = client.post("/x", json!({"a": 1})).await.unwrap();
    assert_eq!(response.status_code, 201);
}

#[tokio::test]
async fn put_helper_sends_put() {
    let server = MockServer::start().await;
    Mock::given(method("PUT"))
        .and(path("/x"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    assert_eq!(client.put("/x", json!({})).await.unwrap().status_code, 200);
}

#[tokio::test]
async fn patch_helper_sends_patch() {
    let server = MockServer::start().await;
    Mock::given(method("PATCH"))
        .and(path("/x"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    assert_eq!(
        client.patch("/x", json!({})).await.unwrap().status_code,
        200
    );
}

#[tokio::test]
async fn delete_helper_sends_delete() {
    let server = MockServer::start().await;
    Mock::given(method("DELETE"))
        .and(path("/x"))
        .respond_with(ResponseTemplate::new(204))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    assert_eq!(client.delete("/x").await.unwrap().status_code, 204);
}

#[tokio::test]
async fn head_helper_sends_head() {
    let server = MockServer::start().await;
    Mock::given(method("HEAD"))
        .and(path("/x"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    assert_eq!(client.head("/x").await.unwrap().status_code, 200);
}

#[tokio::test]
async fn options_helper_sends_options() {
    let server = MockServer::start().await;
    Mock::given(method("OPTIONS"))
        .and(path("/x"))
        .respond_with(ResponseTemplate::new(204))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    assert_eq!(client.options("/x").await.unwrap().status_code, 204);
}

#[tokio::test]
async fn execute_and_execute_builder_send_the_request() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/e"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    let via_execute = client
        .execute(ExtractedRequest::from(Request::get("/e")))
        .await
        .unwrap();
    let via_builder = client.execute_builder(Request::get("/e")).await.unwrap();
    assert_eq!(via_execute.status_code, 200);
    assert_eq!(via_builder.status_code, 200);
}

#[test]
fn default_client_builds_without_base_url() {
    let client = HttpClient::default_client().unwrap();
    assert!(client.base_url().is_none());
}

#[test]
fn base_url_returns_configured_value() {
    let client = HttpClient::new(HttpClientConfig::new().base_url("http://127.0.0.1:9")).unwrap();
    assert_eq!(client.base_url(), Some("http://127.0.0.1:9"));
}

#[test]
fn debug_format_shows_type_and_base_url() {
    let client = HttpClient::new(HttpClientConfig::new().base_url("http://127.0.0.1:9")).unwrap();
    let text = format!("{client:?}");
    assert!(text.contains("HttpClient"));
    assert!(text.contains("http://127.0.0.1:9"));
}

#[test]
fn request_builder_helper_sets_method() {
    let client = HttpClient::default_client().unwrap();
    let req = client.request(HttpMethod::Put, "/x");
    assert_eq!(req.method, HttpMethod::Put);
    assert_eq!(req.url, "/x");
}

#[tokio::test]
async fn follow_redirects_disabled_returns_302() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(302).insert_header("location", "/other"))
        .mount(&server)
        .await;
    let client = HttpClient::new(
        HttpClientConfig::new()
            .base_url(server.uri())
            .follow_redirects(false),
    )
    .unwrap();
    let response = client.get("/r").await.unwrap();
    assert_eq!(response.status_code, 302);
}

#[test]
fn new_with_invalid_certs_flags_builds() {
    let mut config = HttpClientConfig::new().danger_accept_invalid_certs(true);
    config.danger_accept_invalid_hostnames = true;
    assert!(HttpClient::new(config).is_ok());
}

#[tokio::test]
async fn execute_stream_returns_chunks() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/s"))
        .respond_with(ResponseTemplate::new(200).set_body_string("chunked body"))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    let stream = client
        .execute_stream(ExtractedRequest::from(Request::get("/s")))
        .await
        .unwrap();
    assert_eq!(read_stream(stream).await, b"chunked body");
}

#[tokio::test]
async fn send_stream_and_execute_builder_stream_return_chunks() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/s"))
        .respond_with(ResponseTemplate::new(200).set_body_string("abc"))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    let stream = client.send_stream(Request::get("/s")).await.unwrap();
    assert_eq!(read_stream(stream).await, b"abc");
    let stream = client
        .execute_builder_stream(Request::get("/s"))
        .await
        .unwrap();
    assert_eq!(read_stream(stream).await, b"abc");
}

#[tokio::test]
async fn execute_stream_error_status_is_status_error() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/s"))
        .respond_with(ResponseTemplate::new(500).set_body_string("bad"))
        .mount(&server)
        .await;
    let client = client_for(&server, None);
    let result = client
        .execute_stream(ExtractedRequest::from(Request::get("/s")))
        .await;
    match result {
        Err(HttpError::Status { code, message }) => {
            assert_eq!(code, 500);
            assert_eq!(message, "bad");
        }
        Err(other) => panic!("expected Status error, got {other}"),
        Ok(_) => panic!("expected an error for status 500"),
    }
}

#[tokio::test]
async fn retry_after_seconds_zero_on_429_is_used_and_retried() {
    let _events = enable_events();
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "0"))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = client_for(&server, Some(retry(2, BackoffStrategy::Constant)));
    let response = client.get("/r").await.unwrap();
    assert_eq!(response.status_code, 200);
    assert_eq!(hits(&server).await, 2);
}

#[tokio::test]
async fn retry_after_is_ignored_on_success_status() {
    let _events = enable_events();
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/ok"))
        .respond_with(ResponseTemplate::new(200).insert_header("retry-after", "0"))
        .mount(&server)
        .await;
    let client = client_for(&server, Some(retry(2, BackoffStrategy::Constant)));
    assert_eq!(client.get("/ok").await.unwrap().status_code, 200);
    assert_eq!(hits(&server).await, 1);
}

#[tokio::test]
async fn retry_after_invalid_value_falls_back_to_config_delay() {
    let _events = enable_events();
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(503).insert_header("retry-after", "abc"))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = client_for(&server, Some(retry(2, BackoffStrategy::Constant)));
    assert_eq!(client.get("/r").await.unwrap().status_code, 200);
    assert_eq!(hits(&server).await, 2);
}

#[tokio::test]
async fn retry_503_without_retry_after_uses_config_delay() {
    let _events = enable_events();
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(503))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = client_for(&server, Some(retry(2, BackoffStrategy::Constant)));
    assert_eq!(client.get("/r").await.unwrap().status_code, 200);
    assert_eq!(hits(&server).await, 2);
}

#[tokio::test]
async fn retry_500_ignores_retry_after_and_uses_config_delay() {
    let _events = enable_events();
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(500).insert_header("retry-after", "1"))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    let client = client_for(&server, Some(retry(2, BackoffStrategy::Constant)));
    assert_eq!(client.get("/r").await.unwrap().status_code, 200);
    assert_eq!(hits(&server).await, 2);
}

#[tokio::test]
async fn retry_gives_up_after_max_retries() {
    let _events = enable_events();
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&server)
        .await;
    let client = client_for(&server, Some(retry(2, BackoffStrategy::Constant)));
    assert_eq!(client.get("/r").await.unwrap().status_code, 503);
    assert_eq!(hits(&server).await, 3);
}

/// Serves every connection with the same raw bytes, then closes it.
async fn raw_server(reply: &'static [u8]) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).await;
            let _ = stream.write_all(reply).await;
            let _ = stream.shutdown().await;
        }
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn require_http2_error_is_connection_error() {
    // A plain HTTP/1.1 server: it cannot answer the HTTP/2 prior-knowledge preface.
    let base =
        raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
    let client = HttpClient::new(HttpClientConfig::new().base_url(base).require_http2()).unwrap();
    match client.get("/h").await {
        Err(HttpError::Connection(msg)) => assert!(msg.contains("HTTP/2 required")),
        other => panic!("expected Connection error, got {:?}", other.map(|_| ())),
    }
}

#[tokio::test]
async fn execute_stream_error_status_with_broken_body_says_unknown_error() {
    // Content-Length says 100 bytes, only 5 arrive: reading the error body fails.
    let base =
        raw_server(b"HTTP/1.1 500 X\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort")
            .await;
    let client = HttpClient::new(HttpClientConfig::new().base_url(base)).unwrap();
    match client
        .execute_stream(ExtractedRequest::from(Request::get("/s")))
        .await
    {
        Err(HttpError::Status { code, message }) => {
            assert_eq!(code, 500);
            assert_eq!(message, "Unknown error");
        }
        Err(other) => panic!("expected Status error, got {other}"),
        Ok(_) => panic!("expected an error for status 500"),
    }
}

#[tokio::test]
async fn execute_stream_error_body_above_the_limit_is_not_read() {
    // Content-Length says 1 MB, only 5 bytes arrive. The size check runs
    // before any byte is read, so the short body does not matter.
    let base =
        raw_server(b"HTTP/1.1 500 X\r\nContent-Length: 1000000\r\nConnection: close\r\n\r\nshort")
            .await;
    let client = HttpClient::new(HttpClientConfig::new().base_url(base).max_body_bytes(8)).unwrap();
    match client
        .execute_stream(ExtractedRequest::from(Request::get("/s")))
        .await
    {
        Err(HttpError::Status { code, message }) => {
            assert_eq!(code, 500);
            assert_eq!(message, "response body exceeds limit of 8 bytes");
        }
        Err(other) => panic!("expected Status error, got {other}"),
        Ok(_) => panic!("expected an error for status 500"),
    }
}

#[tokio::test]
async fn execute_stream_chunked_error_body_above_the_limit_is_refused() {
    // No Content-Length: the read stops at the chunk that passes the limit.
    let base = raw_server(
        b"HTTP/1.1 502 X\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n\
          6\r\nabcdef\r\n6\r\nghijkl\r\n0\r\n\r\n",
    )
    .await;
    let client = HttpClient::new(HttpClientConfig::new().base_url(base).max_body_bytes(8)).unwrap();
    match client
        .execute_stream(ExtractedRequest::from(Request::get("/s")))
        .await
    {
        Err(HttpError::Status { code, message }) => {
            assert_eq!(code, 502);
            assert_eq!(message, "response body exceeds limit of 8 bytes");
        }
        Err(other) => panic!("expected Status error, got {other}"),
        Ok(_) => panic!("expected an error for status 502"),
    }
}

#[tokio::test]
async fn execute_stream_error_body_of_exactly_the_limit_is_kept() {
    let base =
        raw_server(b"HTTP/1.1 500 X\r\nContent-Length: 8\r\nConnection: close\r\n\r\n12345678")
            .await;
    let client = HttpClient::new(HttpClientConfig::new().base_url(base).max_body_bytes(8)).unwrap();
    match client
        .execute_stream(ExtractedRequest::from(Request::get("/s")))
        .await
    {
        Err(HttpError::Status { code, message }) => {
            assert_eq!(code, 500);
            assert_eq!(message, "12345678");
        }
        Err(other) => panic!("expected Status error, got {other}"),
        Ok(_) => panic!("expected an error for status 500"),
    }
}

#[tokio::test]
async fn execute_stream_broken_body_yields_network_error() {
    // Content-Length says 100 bytes, only 5 arrive: the stream fails after the first chunk.
    let base =
        raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort")
            .await;
    let client = HttpClient::new(HttpClientConfig::new().base_url(base)).unwrap();
    let mut stream = client
        .execute_stream(ExtractedRequest::from(Request::get("/s")))
        .await
        .unwrap();
    let mut saw_network_error = false;
    while let Some(item) = stream.next().await {
        if let Err(HttpError::Network(_)) = item {
            saw_network_error = true;
        }
    }
    assert!(saw_network_error);
}

#[tokio::test]
async fn client_response_media_type_mirrors_the_content_type_header() {
    let base = raw_server(
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    )
    .await;
    let client = HttpClient::new(HttpClientConfig::new().base_url(base)).unwrap();
    let response = client.get("/j").await.unwrap();
    assert_eq!(response.media_type, "application/json");
    assert_eq!(response.headers["content-type"], "application/json");
}

#[tokio::test]
async fn client_response_media_type_is_empty_without_a_content_type_header() {
    let base =
        raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
    let client = HttpClient::new(HttpClientConfig::new().base_url(base)).unwrap();
    let response = client.get("/j").await.unwrap();
    assert_eq!(response.media_type, "");
}

#[tokio::test]
async fn send_to_closed_port_is_error() {
    let closed = crate::closed_port::closed_port();
    let client = HttpClient::new(HttpClientConfig::new()).unwrap();
    let result = client.get(&closed.url("/x")).await;
    assert!(result.is_err());
}
