//! `block_private_addresses` refuses non-public addresses (#607).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use kit_http::client::{HttpClient, HttpClientConfig, HttpError};
use kit_http::http::HttpMethod;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// A server on 127.0.0.1 that answers `200 ok` and counts the requests.
async fn serve() -> (u16, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let count = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&count);
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).await;
            seen.fetch_add(1, Ordering::SeqCst);
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .await;
            let _ = stream.shutdown().await;
        }
    });
    (port, count)
}

fn client(block: bool) -> HttpClient {
    HttpClient::new(HttpClientConfig::new().block_private_addresses(block)).unwrap()
}

#[tokio::test]
async fn the_default_config_reaches_a_loopback_server() {
    assert!(!HttpClientConfig::default().block_private_addresses);
    let (port, count) = serve().await;
    let res = client(false)
        .get(&format!("http://127.0.0.1:{port}/"))
        .await
        .unwrap();
    assert_eq!(res.status_code, 200);
    assert_eq!(count.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn an_ip_literal_loopback_host_is_refused_before_sending() {
    let (port, count) = serve().await;
    let err = client(true)
        .get(&format!("http://127.0.0.1:{port}/"))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, HttpError::InvalidRequest(m) if m == "address not allowed: 127.0.0.1"),
        "{err:?}"
    );
    assert_eq!(count.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn an_ipv6_literal_host_is_refused() {
    let err = client(true).get("http://[::1]:9/").await.unwrap_err();
    assert!(
        matches!(&err, HttpError::InvalidRequest(m) if m == "address not allowed: ::1"),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_name_that_resolves_to_loopback_is_refused() {
    let (port, count) = serve().await;
    let err = client(true)
        .get(&format!("http://localhost:{port}/"))
        .await
        .unwrap_err();
    assert!(
        format!("{err:?}").contains("has no public address"),
        "{err:?}"
    );
    assert_eq!(count.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn the_stream_path_is_checked_too() {
    let (port, count) = serve().await;
    let client = client(true);
    let request = client.request(HttpMethod::Get, &format!("http://127.0.0.1:{port}/"));
    let err = match client.send_stream(request).await {
        Ok(_) => panic!("the stream request must fail"),
        Err(err) => err,
    };
    assert!(matches!(err, HttpError::InvalidRequest(_)), "{err:?}");
    assert_eq!(count.load(Ordering::SeqCst), 0);
}
