//! Response body size limit of `HttpClient`.
//!
//! Each test starts a raw HTTP/1.1 server on 127.0.0.1 (loopback only).

use kit_http::client::{HttpClient, HttpClientConfig, HttpError};
use kit_http::http::Request;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Starts a server that answers the first request with `head` followed by `body`.
/// Returns the base URL.
async fn serve(head: String, body: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        let Ok((mut stream, _)) = listener.accept().await else {
            return;
        };
        let mut buf = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            let n = match stream.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            buf.extend_from_slice(&chunk[..n]);
            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        let _ = stream.write_all(head.as_bytes()).await;
        let _ = stream.write_all(&body).await;
        let _ = stream.shutdown().await;
    });

    format!("http://{addr}")
}

/// Starts a server that sends a body of `body_len` bytes with `Content-Length`.
async fn serve_fixed(body_len: usize) -> String {
    let head =
        format!("HTTP/1.1 200 OK\r\nContent-Length: {body_len}\r\nConnection: close\r\n\r\n");
    serve(head, vec![b'a'; body_len]).await
}

fn limited_client(max_body_bytes: usize) -> HttpClient {
    HttpClient::new(HttpClientConfig::new().max_body_bytes(max_body_bytes)).unwrap()
}

#[tokio::test]
async fn body_at_the_limit_passes() {
    let base = serve_fixed(1024).await;

    let response = limited_client(1024)
        .send(Request::get(format!("{base}/x")))
        .await
        .expect("a body at the limit must pass");

    assert_eq!(response.body.len(), 1024);
}

#[tokio::test]
async fn body_above_the_limit_is_an_error() {
    let base = serve_fixed(1025).await;

    let err = limited_client(1024)
        .send(Request::get(format!("{base}/x")))
        .await
        .expect_err("a body above the limit must fail");

    assert!(
        matches!(err, HttpError::ResponseError(ref m) if m.contains("1024")),
        "got {err:?}"
    );
}

#[tokio::test]
async fn chunked_body_above_the_limit_is_an_error() {
    // Two chunks of 1024 bytes (hex 400) with no Content-Length: 2048 bytes in total.
    let mut body = Vec::new();
    for _ in 0..2 {
        body.extend_from_slice(b"400\r\n");
        body.extend_from_slice(&[b'a'; 1024]);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"0\r\n\r\n");
    let head = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    let base = serve(head.to_string(), body).await;

    let client = HttpClient::new(HttpClientConfig::new().max_body_bytes(1500)).unwrap();
    let err = client
        .send(Request::get(format!("{base}/x")))
        .await
        .expect_err("a chunked body above the limit must fail");

    assert!(matches!(err, HttpError::ResponseError(_)), "got {err:?}");
}
