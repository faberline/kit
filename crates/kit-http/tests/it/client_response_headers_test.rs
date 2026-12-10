use kit_http::client::{HttpClient, HttpClientConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn serve_raw(reply: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 1024];
        let _ = stream.read(&mut buf).await;
        let _ = stream.write_all(&reply).await;
        let _ = stream.shutdown().await;
    });
    format!("http://{addr}/")
}

#[tokio::test]
async fn repeated_headers_non_utf8_values_and_cookies_reach_the_response() {
    let mut reply = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n".to_vec();
    reply.extend_from_slice(b"X-Multi: one\r\nX-Multi: two\r\n");
    reply.extend_from_slice(b"X-Bin: caf\xe9\r\n");
    reply.extend_from_slice(b"Set-Cookie: sid=abc; Path=/; Secure; HttpOnly\r\n");
    reply.extend_from_slice(b"Set-Cookie: theme=dark; Max-Age=60\r\n\r\n");
    let url = serve_raw(reply).await;
    let client = HttpClient::new(HttpClientConfig::new()).unwrap();

    let response = client.get(&url).await.unwrap();

    assert_eq!(response.header("x-multi"), Some("one, two"));
    assert_eq!(response.header("x-bin"), Some("caf\u{fffd}"));
    assert_eq!(response.cookies.len(), 2);
    assert_eq!(response.cookies[0].name, "sid");
    assert_eq!(response.cookies[0].path.as_deref(), Some("/"));
    assert!(response.cookies[0].secure && response.cookies[0].http_only);
    assert_eq!(response.cookies[1].max_age, Some(60));
}
