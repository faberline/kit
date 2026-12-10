//! Tests for the low findings of the security review in #603.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use kit_http::client::config::RetryConfig;
use kit_http::client::request::check_cookie;
use kit_http::client::{HttpClient, HttpClientConfig, HttpError};
use kit_http::http::{Cookie, Request};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Starts a server that counts the connections. With `status`, it answers
/// each request with that status. Without, it reads the request and never
/// answers.
async fn server(status: Option<u16>) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            seen.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let _ = stream.read(&mut [0u8; 4096]).await;
                match status {
                    Some(code) => {
                        let head = format!(
                            "HTTP/1.1 {code} X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = stream.write_all(head.as_bytes()).await;
                    }
                    None => tokio::time::sleep(Duration::from_secs(30)).await,
                }
            });
        }
    });
    (format!("http://{addr}"), count)
}

fn retry_client() -> HttpClient {
    let retry = RetryConfig::new()
        .with_max_retries(2)
        .with_initial_delay(Duration::from_millis(1));
    HttpClient::new(HttpClientConfig::new().retry(retry)).unwrap()
}

/// A transport error does not show the URL, so a token in the query does not
/// reach a log line or an error text.
#[tokio::test]
async fn a_transport_error_does_not_show_the_url() {
    let closed = crate::closed_port::closed_port();
    let client = HttpClient::new(HttpClientConfig::new()).unwrap();

    let error = client
        .send(Request::get(closed.url("/p?token=s3cret")))
        .await
        .unwrap_err();

    assert!(matches!(error, HttpError::Transport { .. }));
    let text = format!("{error} {error:?}");
    assert!(!text.contains("s3cret"), "{text}");
    assert!(!text.contains("/p"), "{text}");
}

/// `POST` and `PATCH` are sent once. A retry could change the server state
/// twice.
#[tokio::test]
async fn a_post_or_patch_is_not_retried() {
    for request in [Request::post, Request::patch] {
        let (base, count) = server(Some(503)).await;
        let response = retry_client()
            .send(request(format!("{base}/x")))
            .await
            .unwrap();
        assert_eq!(response.status_code, 503);
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }
}

/// `PUT` is idempotent, so the client retries it.
#[tokio::test]
async fn a_put_is_retried() {
    let (base, count) = server(Some(503)).await;
    let response = retry_client()
        .send(Request::put(format!("{base}/x")))
        .await
        .unwrap();
    assert_eq!(response.status_code, 503);
    assert_eq!(count.load(Ordering::SeqCst), 3);
}

/// `read_timeout` ends a request whose server does not answer, before the
/// total timeout.
#[tokio::test]
async fn read_timeout_ends_a_silent_response() {
    let (base, _count) = server(None).await;
    let config = HttpClientConfig::new()
        .timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_millis(200));
    let client = HttpClient::new(config).unwrap();

    let started = Instant::now();
    let error = client
        .send(Request::get(format!("{base}/x")))
        .await
        .unwrap_err();

    assert!(started.elapsed() < Duration::from_secs(5), "{error}");
}

/// A cookie value with `;` would add a second cookie. The client refuses it
/// before it connects.
#[tokio::test]
async fn a_cookie_that_adds_a_cookie_is_refused_before_the_request() {
    let (base, count) = server(Some(200)).await;
    let client = HttpClient::new(HttpClientConfig::new()).unwrap();
    let bad = || Request::get(format!("{base}/x")).cookie(Cookie::new("sid", "x; admin=1"));

    let error = client.send(bad()).await.unwrap_err();
    assert!(matches!(&error, HttpError::InvalidRequest(m) if m.contains("\"sid\"")));
    let error = client.send_stream(bad()).await.err().unwrap();
    assert!(matches!(error, HttpError::InvalidRequest(_)));
    assert_eq!(count.load(Ordering::SeqCst), 0);

    let good = Request::get(format!("{base}/x")).cookie(Cookie::new("sid", "abc"));
    assert_eq!(client.send(good).await.unwrap().status_code, 200);
}

/// `execute`, `execute_stream` and a middleware chain that ends in `execute`
/// take the same cookie check as `send`.
#[tokio::test]
async fn a_bad_cookie_is_refused_on_the_execute_paths() {
    use kit_http::client::middleware::{MiddlewareChain, Next};
    use kit_http::client::request::ExtractedRequest;

    let (base, count) = server(Some(200)).await;
    let client = HttpClient::new(HttpClientConfig::new()).unwrap();
    let bad = || -> ExtractedRequest {
        Request::get(format!("{base}/x"))
            .cookie(Cookie::new("sid", "x; admin=1"))
            .into()
    };

    let error = client.execute(bad()).await.unwrap_err();
    assert!(matches!(&error, HttpError::InvalidRequest(m) if m.contains("\"sid\"")));
    let error = client.execute_stream(bad()).await.err().unwrap();
    assert!(matches!(error, HttpError::InvalidRequest(_)));

    let terminal: Next = {
        let client = client.clone();
        Arc::new(move |request| {
            let client = client.clone();
            Box::pin(async move { client.execute(request).await })
        })
    };
    let error = MiddlewareChain::new()
        .execute(bad(), terminal)
        .await
        .unwrap_err();
    assert!(matches!(error, HttpError::InvalidRequest(_)));
    assert_eq!(count.load(Ordering::SeqCst), 0);
}

#[test]
fn check_cookie_follows_rfc_6265() {
    let ok = |name: &str, value: &str| check_cookie(&Cookie::new(name, value)).is_ok();
    assert!(ok("sid", "abc"));
    assert!(ok("sid", ""));
    assert!(ok("sid", "\"quoted\""));
    assert!(ok("a-b_c.1", "x=y/z"));
    assert!(!ok("", "abc"));
    assert!(!ok("s id", "abc"));
    assert!(!ok("s=id", "abc"));
    assert!(!ok("sid", "a b"));
    assert!(!ok("sid", "a,b"));
    assert!(!ok("sid", "a\\b"));
    assert!(!ok("sid", "a\r\nb"));
    assert!(!ok("sid", "\"open"));
}
