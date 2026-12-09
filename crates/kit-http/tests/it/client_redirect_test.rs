//! A redirect is followed only to the same origin (#600).

use std::sync::{Arc, Mutex};

use kit_http::client::error::HttpErrorCategory;
use kit_http::client::{HttpClient, HttpClientConfig, HttpResult};
use kit_http::http::HttpMethod;
use kit_http::http::Response;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// The request heads that a server got, in lowercase and in order.
type Seen = Arc<Mutex<Vec<String>>>;

/// A server on 127.0.0.1 that answers each request with `answer(path)` and
/// records each request head. Returns the port and the records.
async fn serve<F>(answer: F) -> (u16, Seen)
where
    F: Fn(&str) -> String + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen: Seen = Arc::default();
    let record = Arc::clone(&seen);
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 1024];
            while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                match stream.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            let head = String::from_utf8_lossy(&buf).to_lowercase();
            let path = head.split(' ').nth(1).unwrap_or("/").to_string();
            record.lock().unwrap().push(head);
            let _ = stream.write_all(answer(&path).as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    (port, seen)
}

fn redirect(location: &str) -> String {
    format!(
        "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )
}

fn ok() -> String {
    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".to_string()
}

async fn get_with_key(config: HttpClientConfig, url: &str) -> HttpResult<Response> {
    let client = HttpClient::new(config).unwrap();
    let request = client
        .request(HttpMethod::Get, url)
        .header("x-api-key", "secret-key");
    client.send(request).await
}

#[tokio::test]
async fn a_same_origin_redirect_is_followed() {
    let (port, seen) = serve(|path| {
        if path == "/done" {
            ok()
        } else {
            redirect("/done")
        }
    })
    .await;
    let response = get_with_key(
        HttpClientConfig::new(),
        &format!("http://127.0.0.1:{port}/start"),
    )
    .await
    .unwrap();
    assert_eq!(response.status_code, 200);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert!(seen[1].starts_with("get /done "), "{}", seen[1]);
    assert!(seen[1].contains("x-api-key: secret-key"), "{}", seen[1]);
}

#[tokio::test]
async fn a_redirect_to_another_port_is_not_followed() {
    let (target, target_seen) = serve(|_| ok()).await;
    let (origin, _) = serve(move |_| redirect(&format!("http://127.0.0.1:{target}/"))).await;
    let response = get_with_key(
        HttpClientConfig::new(),
        &format!("http://127.0.0.1:{origin}/"),
    )
    .await
    .unwrap();
    assert_eq!(response.status_code, 302);
    assert!(target_seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_redirect_to_another_host_name_is_not_followed() {
    // Same port, but `localhost` is another host than `127.0.0.1`.
    let (port, seen) = serve(|path| if path == "/done" { ok() } else { String::new() }).await;
    let (origin, _) = serve(move |_| redirect(&format!("http://localhost:{port}/done"))).await;
    let response = get_with_key(
        HttpClientConfig::new(),
        &format!("http://127.0.0.1:{origin}/"),
    )
    .await
    .unwrap();
    assert_eq!(response.status_code, 302);
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_redirect_to_another_scheme_is_not_followed() {
    let (origin, _) = serve(|_| redirect("https://127.0.0.1:1/")).await;
    let response = get_with_key(
        HttpClientConfig::new(),
        &format!("http://127.0.0.1:{origin}/"),
    )
    .await
    .unwrap();
    assert_eq!(response.status_code, 302);
}

#[tokio::test]
async fn the_redirect_limit_still_applies() {
    let (port, seen) = serve(|_| redirect("/again")).await;
    let error = get_with_key(
        HttpClientConfig::new().max_redirects(2),
        &format!("http://127.0.0.1:{port}/"),
    )
    .await
    .unwrap_err();
    assert_eq!(error.category(), HttpErrorCategory::Redirect);
    // The first request and two followed hops.
    assert_eq!(seen.lock().unwrap().len(), 3);
}
