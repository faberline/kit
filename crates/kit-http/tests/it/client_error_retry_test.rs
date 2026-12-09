//! `HttpClient` retries a timeout or a connection error when the
//! `RetryConfig` flag is set, only for a retry-safe method.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use kit_http::client::config::{BackoffStrategy, RetryConfig};
use kit_http::client::error::HttpErrorCategory;
use kit_http::client::{HttpClient, HttpClientConfig, HttpError};
use kit_http::http::Request;
use tokio::io::AsyncReadExt;
use tokio::net::TcpListener;

/// The constant delay before each retry.
const DELAY: Duration = Duration::from_millis(300);

/// Returns a URL on a closed local port. A connect to it fails at once.
fn closed_port_url() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    format!("http://127.0.0.1:{port}/x")
}

/// Starts a server that counts the connections, reads the request and never
/// answers.
async fn silent_server() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            seen.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let _ = stream.read(&mut [0u8; 4096]).await;
                tokio::time::sleep(Duration::from_secs(30)).await;
            });
        }
    });
    (format!("http://{addr}/x"), count)
}

fn retry(delay: Duration) -> RetryConfig {
    RetryConfig::new()
        .with_max_retries(2)
        .with_initial_delay(delay)
        .with_backoff(BackoffStrategy::Constant)
}

fn client(retry: RetryConfig) -> HttpClient {
    HttpClient::new(
        HttpClientConfig::new()
            .timeout(Duration::from_millis(200))
            .retry(retry),
    )
    .unwrap()
}

/// A connection error on a `GET` is retried `max_retries` times. Two retries
/// with a constant delay take at least two delays.
#[tokio::test]
async fn connection_error_is_retried_when_the_flag_is_set() {
    let _events = crate::coverage_client_client::enable_events();
    let client = client(retry(DELAY));

    let start = Instant::now();
    let error = client.get(&closed_port_url()).await.unwrap_err();

    assert_eq!(error.category(), HttpErrorCategory::Connection);
    assert!(start.elapsed() >= DELAY * 2, "{:?}", start.elapsed());
}

/// With `retry_on_connection_error` off, the client returns the error at once.
#[tokio::test]
async fn connection_error_is_not_retried_when_the_flag_is_off() {
    let client = client(retry(DELAY).with_retry_on_connection_error(false));

    let start = Instant::now();
    let error = client.get(&closed_port_url()).await.unwrap_err();

    assert_eq!(error.category(), HttpErrorCategory::Connection);
    assert!(start.elapsed() < DELAY, "{:?}", start.elapsed());
}

/// A `POST` is sent only once, also after a connection error.
#[tokio::test]
async fn connection_error_on_post_is_not_retried() {
    let client = client(retry(DELAY));

    let start = Instant::now();
    let error = client
        .send(Request::post(closed_port_url()))
        .await
        .unwrap_err();

    assert_eq!(error.category(), HttpErrorCategory::Connection);
    assert!(start.elapsed() < DELAY, "{:?}", start.elapsed());
}

/// A timeout on a `GET` is retried: the server sees `1 + max_retries`
/// connections.
#[tokio::test]
async fn timeout_is_retried_when_the_flag_is_set() {
    let (url, count) = silent_server().await;
    let client = client(retry(Duration::from_millis(1)));

    let error = client.get(&url).await.unwrap_err();

    assert_eq!(error.category(), HttpErrorCategory::Timeout);
    assert_eq!(count.load(Ordering::SeqCst), 3);
}

/// With `retry_on_timeout` off, the server sees one connection.
#[tokio::test]
async fn timeout_is_not_retried_when_the_flag_is_off() {
    let (url, count) = silent_server().await;
    let client = client(retry(Duration::from_millis(1)).with_retry_on_timeout(false));

    let error = client.get(&url).await.unwrap_err();

    assert_eq!(error.category(), HttpErrorCategory::Timeout);
    assert_eq!(count.load(Ordering::SeqCst), 1);
}

/// A refused address is not a transport error, so the client does not retry
/// it.
#[tokio::test]
async fn blocked_address_is_not_retried() {
    let client = HttpClient::new(
        HttpClientConfig::new()
            .block_private_addresses(true)
            .retry(retry(DELAY)),
    )
    .unwrap();

    let start = Instant::now();
    let error = client.get("http://127.0.0.1:9/x").await.unwrap_err();

    assert!(matches!(error, HttpError::InvalidRequest(_)), "{error}");
    assert!(start.elapsed() < DELAY, "{:?}", start.elapsed());
}
