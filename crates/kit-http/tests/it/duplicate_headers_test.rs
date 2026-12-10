//! A request goes out with one `Authorization`, one `Cookie` and one `Content-Type` header.

use std::sync::Arc;

use kit_http::client::middleware::{AuthMiddleware, MiddlewareChain, Next};
use kit_http::client::request::ExtractedRequest;
use kit_http::client::{HttpClient, HttpClientConfig};
use kit_http::http::{Cookie, MultipartField, Request};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Sends `build(url)` through the client and returns the raw request head.
async fn raw_head(build: impl FnOnce(String) -> ExtractedRequest, through_auth: bool) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let n = stream.read(&mut buf).await.unwrap();
        let _ = stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await;
        String::from_utf8_lossy(&buf[..n]).to_string()
    });
    let client = HttpClient::new(HttpClientConfig::new()).unwrap();
    let request = build(url);
    if through_auth {
        let terminal: Next = {
            let client = client.clone();
            Arc::new(move |request| {
                let client = client.clone();
                Box::pin(async move { client.execute(request).await })
            })
        };
        MiddlewareChain::new()
            .with_boxed(Arc::new(AuthMiddleware::bearer("new")))
            .execute(request, terminal)
            .await
            .unwrap();
    } else {
        client.execute(request).await.unwrap();
    }
    server.await.unwrap()
}

fn lines(head: &str, name: &str) -> Vec<String> {
    let prefix = format!("{name}:");
    head.lines()
        .filter(|l| l.to_ascii_lowercase().starts_with(&prefix))
        .map(str::to_string)
        .collect()
}

#[tokio::test]
async fn a_header_and_bearer_auth_send_one_authorization() {
    let head = raw_head(
        |url| {
            Request::get(url)
                .header("Authorization", "Bearer old")
                .bearer_auth("new")
                .into()
        },
        false,
    )
    .await;
    let found = lines(&head, "authorization");
    assert_eq!(found.len(), 1, "{head}");
    assert!(found[0].ends_with("Bearer new"), "{head}");
}

#[tokio::test]
async fn auth_middleware_sends_one_authorization() {
    let head = raw_head(
        |url| {
            Request::get(url)
                .header("Authorization", "Bearer old")
                .bearer_auth("older")
                .into()
        },
        true,
    )
    .await;
    let found = lines(&head, "authorization");
    assert_eq!(found.len(), 1, "{head}");
    assert!(found[0].ends_with("Bearer new"), "{head}");
}

#[tokio::test]
async fn a_header_and_a_cookie_send_one_cookie_header() {
    let head = raw_head(
        |url| {
            Request::get(url)
                .header("Cookie", "a=1")
                .cookie(Cookie::new("b", "2"))
                .into()
        },
        false,
    )
    .await;
    let found = lines(&head, "cookie");
    assert_eq!(found.len(), 1, "{head}");
    assert!(
        found[0].contains("a=1") && found[0].contains("b=2"),
        "{head}"
    );
}

#[tokio::test]
async fn a_header_and_multipart_send_one_content_type() {
    let head = raw_head(
        |url| {
            Request::post(url)
                .header("Content-Type", "multipart/form-data")
                .multipart(vec![MultipartField::new("f", b"x".to_vec())])
                .into()
        },
        false,
    )
    .await;
    let found = lines(&head, "content-type");
    assert_eq!(found.len(), 1, "{head}");
    assert!(found[0].contains("boundary="), "{head}");
}

#[tokio::test]
async fn a_header_and_basic_auth_send_one_authorization() {
    let head = raw_head(
        |url| {
            Request::get(url)
                .header("authorization", "Bearer old")
                .basic_auth("user", "pass")
                .into()
        },
        false,
    )
    .await;
    let found = lines(&head, "authorization");
    assert_eq!(found.len(), 1, "{head}");
    assert!(found[0].contains("Basic"), "{head}");
}
