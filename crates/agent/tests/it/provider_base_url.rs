//! LLM providers must refuse a non-https base URL (loopback http is allowed),
//! and must not follow a redirect, so the API key never reaches another host.
//! Uses loopback servers only; no network and no paid API.

use std::time::Duration;

use agent::llm::{ClaudeProvider, CompletionRequest, GeminiProvider, LLMProvider, OpenAIProvider};
use agent::Message;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const FAKE_KEY: &str = "sk-test-key-123";

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Accept one connection on a loopback listener that answers 302 to `target_port`.
/// Returns the bound port of this server.
async fn redirecting_server(target_port: u16) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();

    tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut raw: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            if find_subsequence(&raw, b"\r\n\r\n").is_some() {
                break;
            }
            let n = stream.read(&mut chunk).await.unwrap();
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&chunk[..n]);
        }

        let response = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{target_port}/redirected\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;
    });

    port
}

/// Bind a listener that stands for the redirect target. Returns the listener and its port.
async fn redirect_target() -> (TcpListener, u16) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    (listener, port)
}

#[test]
fn rejects_plain_http_remote_host() {
    let remote = ["http://example.com", "http://192.0.2.1:8080"];
    for url in remote {
        let err = ClaudeProvider::with_base_url(FAKE_KEY, url)
            .err()
            .expect("claude must refuse plain http to a remote host");
        assert!(!err.to_string().contains(FAKE_KEY), "error: {err}");

        let err = OpenAIProvider::with_base_url(FAKE_KEY, url)
            .err()
            .expect("openai must refuse plain http to a remote host");
        assert!(!err.to_string().contains(FAKE_KEY), "error: {err}");

        let err = GeminiProvider::with_base_url(FAKE_KEY, url)
            .err()
            .expect("gemini must refuse plain http to a remote host");
        assert!(!err.to_string().contains(FAKE_KEY), "error: {err}");
    }
}

#[test]
fn rejects_other_schemes_and_bad_urls() {
    let bad = ["ftp://example.com", "not a url"];
    for url in bad {
        assert!(
            ClaudeProvider::with_base_url(FAKE_KEY, url).is_err(),
            "claude: {url}"
        );
        assert!(
            OpenAIProvider::with_base_url(FAKE_KEY, url).is_err(),
            "openai: {url}"
        );
        assert!(
            GeminiProvider::with_base_url(FAKE_KEY, url).is_err(),
            "gemini: {url}"
        );
    }
}

#[test]
fn accepts_https_and_loopback_http() {
    let good = [
        "https://example.com",
        "http://127.0.0.1:1234",
        "http://localhost:1234",
        "http://[::1]:1234",
    ];
    for url in good {
        assert!(
            ClaudeProvider::with_base_url(FAKE_KEY, url).is_ok(),
            "claude: {url}"
        );
        assert!(
            OpenAIProvider::with_base_url(FAKE_KEY, url).is_ok(),
            "openai: {url}"
        );
        assert!(
            GeminiProvider::with_base_url(FAKE_KEY, url).is_ok(),
            "gemini: {url}"
        );
    }
}

#[tokio::test]
async fn claude_redirect_is_not_followed_and_key_is_not_sent() {
    let (target, target_port) = redirect_target().await;
    let port = redirecting_server(target_port).await;

    let provider =
        ClaudeProvider::with_base_url(FAKE_KEY, format!("http://127.0.0.1:{port}")).unwrap();
    let request = CompletionRequest::new(vec![Message::user("hi")], "claude-sonnet-4-20250514");
    assert!(provider.complete(request).await.is_err());

    let reached = tokio::time::timeout(Duration::from_millis(500), target.accept()).await;
    assert!(
        reached.is_err(),
        "the redirect target must not get a connection"
    );
}

#[tokio::test]
async fn openai_redirect_is_not_followed_and_key_is_not_sent() {
    let (target, target_port) = redirect_target().await;
    let port = redirecting_server(target_port).await;

    let provider =
        OpenAIProvider::with_base_url(FAKE_KEY, format!("http://127.0.0.1:{port}")).unwrap();
    let request = CompletionRequest::new(vec![Message::user("hi")], "gpt-4o");
    assert!(provider.complete(request).await.is_err());

    let reached = tokio::time::timeout(Duration::from_millis(500), target.accept()).await;
    assert!(
        reached.is_err(),
        "the redirect target must not get a connection"
    );
}

#[tokio::test]
async fn gemini_redirect_is_not_followed_and_key_is_not_sent() {
    let (target, target_port) = redirect_target().await;
    let port = redirecting_server(target_port).await;

    let provider =
        GeminiProvider::with_base_url(FAKE_KEY, format!("http://127.0.0.1:{port}")).unwrap();
    let request = CompletionRequest::new(vec![Message::user("hi")], "gemini-2.0-flash");
    assert!(provider.complete(request).await.is_err());

    let reached = tokio::time::timeout(Duration::from_millis(500), target.accept()).await;
    assert!(
        reached.is_err(),
        "the redirect target must not get a connection"
    );
}
