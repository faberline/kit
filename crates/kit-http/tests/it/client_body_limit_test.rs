use kit_http::client::{HttpClient, HttpClientConfig, HttpError};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Starts a raw HTTP/1.1 server on 127.0.0.1 that answers every request with
/// `head` followed by `body`. Returns the base URL.
async fn serve_raw(head: String, body: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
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
        }
    });

    format!("http://{addr}")
}

/// A server that sends a body of `body_len` bytes with a Content-Length header.
async fn serve(body_len: usize) -> String {
    let head =
        format!("HTTP/1.1 200 OK\r\nContent-Length: {body_len}\r\nConnection: close\r\n\r\n");
    serve_raw(head, vec![b'a'; body_len]).await
}

fn client_with_limit(limit: usize) -> HttpClient {
    HttpClient::new(HttpClientConfig::new().max_body_bytes(limit)).unwrap()
}

#[tokio::test]
async fn body_at_the_limit_passes() {
    let base = serve(1024).await;
    let client = client_with_limit(1024);

    let response = client.get(&format!("{base}/")).await.unwrap();
    assert_eq!(response.body.len(), 1024);
}

#[tokio::test]
async fn body_above_the_limit_is_an_error() {
    let base = serve(1025).await;
    let client = client_with_limit(1024);

    let err = client.get(&format!("{base}/")).await.unwrap_err();
    match err {
        HttpError::ResponseError(message) => assert!(message.contains("1024"), "{message}"),
        other => panic!("expected ResponseError, got {other:?}"),
    }
}

#[tokio::test]
async fn chunked_body_above_the_limit_is_an_error() {
    // Two chunks of 1024 bytes (0x400) with no Content-Length header: the
    // total is 2048 bytes, above the limit of 1500.
    let chunk = vec![b'a'; 1024];
    let mut body = Vec::new();
    for _ in 0..2 {
        body.extend_from_slice(b"400\r\n");
        body.extend_from_slice(&chunk);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"0\r\n\r\n");
    let head = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    let base = serve_raw(head.to_string(), body).await;
    let client = client_with_limit(1500);

    let err = client.get(&format!("{base}/")).await.unwrap_err();
    assert!(matches!(err, HttpError::ResponseError(_)), "{err:?}");
}

fn truncating_client(limit: usize) -> HttpClient {
    HttpClient::new(
        HttpClientConfig::new()
            .max_body_bytes(limit)
            .truncate_body(true),
    )
    .unwrap()
}

#[tokio::test]
async fn truncate_body_cuts_a_body_longer_than_the_limit() {
    let base = serve(1024).await;
    let response = truncating_client(100).get(&base).await.unwrap();
    assert_eq!(response.status_code, 200);
    assert_eq!(response.body, vec![b'a'; 100]);
}

#[tokio::test]
async fn truncate_body_cuts_a_body_without_content_length() {
    let head = "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_string();
    let base = serve_raw(head, vec![b'a'; 1024]).await;
    let response = truncating_client(100).get(&base).await.unwrap();
    assert_eq!(response.body, vec![b'a'; 100]);
}

#[tokio::test]
async fn truncate_body_keeps_a_body_within_the_limit() {
    let base = serve(100).await;
    let response = truncating_client(100).get(&base).await.unwrap();
    assert_eq!(response.body, vec![b'a'; 100]);
}
