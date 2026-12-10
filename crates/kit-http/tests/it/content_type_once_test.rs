//! A request goes out with one `Content-Type` header, whatever the case of the caller's key.

use std::collections::HashMap;

use kit_http::client::{HttpClient, HttpClientConfig};
use kit_http::http::Request;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Sends `build(url)` to a local server and returns the raw request head.
async fn raw_head(build: impl FnOnce(String) -> Request) -> String {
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
    client.send(build(url)).await.unwrap();
    server.await.unwrap()
}

fn content_type_lines(head: &str) -> Vec<String> {
    head.lines()
        .filter(|l| l.to_ascii_lowercase().starts_with("content-type:"))
        .map(str::to_string)
        .collect()
}

#[tokio::test]
async fn a_lower_case_header_and_json_value_send_one_content_type() {
    let head = raw_head(|url| {
        Request::patch(url)
            .header("content-type", "application/merge-patch+json")
            .json_value(serde_json::json!({"a": 1}))
    })
    .await;
    let lines = content_type_lines(&head);
    assert_eq!(lines.len(), 1, "{head}");
    assert!(lines[0].ends_with("application/json"), "{head}");
}

#[tokio::test]
async fn a_header_set_after_the_body_wins_in_any_case() {
    let head = raw_head(|url| {
        Request::patch(url)
            .json_value(serde_json::json!({"a": 1}))
            .header("content-type", "application/merge-patch+json")
    })
    .await;
    let lines = content_type_lines(&head);
    assert_eq!(lines.len(), 1, "{head}");
    assert!(lines[0].ends_with("application/merge-patch+json"), "{head}");
}

#[tokio::test]
async fn form_text_and_headers_send_one_content_type() {
    let head = raw_head(|url| {
        Request::post(url)
            .header("CONTENT-TYPE", "text/xml")
            .form(HashMap::from([("k".to_string(), "v".to_string())]))
    })
    .await;
    assert_eq!(content_type_lines(&head).len(), 1, "{head}");

    let head = raw_head(|url| {
        Request::post(url)
            .header("content-type", "text/xml")
            .text("hello")
    })
    .await;
    assert_eq!(content_type_lines(&head).len(), 1, "{head}");

    let head = raw_head(|url| {
        Request::post(url)
            .json_value(serde_json::json!(1))
            .headers(HashMap::from([(
                "content-type".to_string(),
                "text/xml".to_string(),
            )]))
    })
    .await;
    let lines = content_type_lines(&head);
    assert_eq!(lines.len(), 1, "{head}");
    assert!(lines[0].ends_with("text/xml"), "{head}");

    let head = raw_head(|url| {
        Request::post(url)
            .header("content-type", "text/xml")
            .json(&vec![1])
            .unwrap()
    })
    .await;
    assert_eq!(content_type_lines(&head).len(), 1, "{head}");
}
