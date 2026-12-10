//! Client-side response adapter.
//!
//! The user-facing response type lives in `kit_http::http::Response`; this
//! module supplies the reqwest → `Response` conversion plus a small builder
//! used by tests.

pub use crate::http::Response;

use super::error::{transport_error, HttpError, HttpResult};
use std::collections::HashMap;

/// Back-compat alias. `kit_http::http::Response` is the canonical name; older
/// imports of `kit_http::client::HttpResponse` keep working.
pub type HttpResponse = Response;

/// Convert a reqwest `Response` and buffer its body up to `max_body_bytes`.
///
/// A `Content-Length` above the limit fails before any byte is read. Otherwise
/// the body is read chunk by chunk, and the read stops at the first chunk that
/// would pass the limit. A body of exactly `max_body_bytes` passes.
///
/// With `truncate` set, a longer body does not fail. The read stops at
/// `max_body_bytes` and the body keeps the first `max_body_bytes` bytes.
pub(crate) async fn from_reqwest_limited(
    mut response: reqwest::Response,
    latency_ms: u64,
    max_body_bytes: usize,
    truncate: bool,
) -> HttpResult<Response> {
    let status_code = response.status().as_u16();
    let final_url = response.url().to_string();
    let version = stable_http_version(response.version());

    let mut headers = HashMap::new();
    for (name, value) in response.headers().iter() {
        if let Ok(v) = value.to_str() {
            headers.insert(name.to_string(), v.to_string());
        }
    }

    let too_large = || {
        HttpError::ResponseError(format!(
            "response body exceeds limit of {max_body_bytes} bytes"
        ))
    };
    if !truncate
        && response
            .content_length()
            .is_some_and(|n| n > max_body_bytes as u64)
    {
        return Err(too_large());
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(transport_error)? {
        if body.len() + chunk.len() > max_body_bytes {
            if !truncate {
                return Err(too_large());
            }
            body.extend_from_slice(&chunk[..max_body_bytes - body.len()]);
            break;
        }
        body.extend_from_slice(&chunk);
    }

    Ok(Response {
        status_code,
        headers,
        body,
        cookies: Vec::new(),
        media_type: String::new(),
        latency_ms,
        final_url,
        version,
    })
}

fn stable_http_version(version: http::Version) -> String {
    match version {
        http::Version::HTTP_09 => "HTTP/0.9",
        http::Version::HTTP_10 => "HTTP/1.0",
        http::Version::HTTP_11 => "HTTP/1.1",
        http::Version::HTTP_2 => "HTTP/2",
        http::Version::HTTP_3 => "HTTP/3",
        _ => return format!("{version:?}"),
    }
    .to_string()
}

/// Builder for assembling a `Response` in tests. Production code constructs
/// responses via `HttpClient` (client) or server-side handlers.
#[derive(Debug, Default)]
pub struct HttpResponseBuilder {
    status_code: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
    latency_ms: u64,
    final_url: String,
    version: String,
}

impl HttpResponseBuilder {
    /// Creates a builder with status code 200, version `HTTP/1.1`, no headers, an empty body, zero latency and an empty final URL.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::client::response::HttpResponseBuilder;
    ///
    /// let response = HttpResponseBuilder::new()
    ///     .status_code(404)
    ///     .header("Content-Type", "application/json")
    ///     .body(br#"{"error":"missing"}"#.to_vec())
    ///     .url("https://example.test/x")
    ///     .build();
    /// assert!(response.is_client_error());
    /// assert!(response.is_json());
    /// assert_eq!(response.json().unwrap()["error"], "missing");
    /// assert_eq!(response.final_url, "https://example.test/x");
    /// ```
    pub fn new() -> Self {
        Self {
            status_code: 200,
            version: "HTTP/1.1".to_string(),
            ..Default::default()
        }
    }

    /// Sets the status code.
    pub fn status_code(mut self, code: u16) -> Self {
        self.status_code = code;
        self
    }

    /// Sets one header. An existing header with the same name (same case) is replaced.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Sets the body bytes.
    pub fn body(mut self, body: Vec<u8>) -> Self {
        self.body = body;
        self
    }

    /// Sets the latency in milliseconds.
    pub fn latency_ms(mut self, ms: u64) -> Self {
        self.latency_ms = ms;
        self
    }

    /// Sets the final URL.
    pub fn url(mut self, url: impl Into<String>) -> Self {
        self.final_url = url.into();
        self
    }

    /// Returns the [`Response`]. It has no cookies and an empty media type.
    pub fn build(self) -> Response {
        Response {
            status_code: self.status_code,
            headers: self.headers,
            body: self.body,
            cookies: Vec::new(),
            media_type: String::new(),
            latency_ms: self.latency_ms,
            final_url: self.final_url,
            version: self.version,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_response_status_checks() {
        let response = HttpResponseBuilder::new().status_code(200).build();
        assert!(response.is_success());
        assert!(!response.is_client_error());

        let response = HttpResponseBuilder::new().status_code(404).build();
        assert!(!response.is_success());
        assert!(response.is_client_error());

        let response = HttpResponseBuilder::new().status_code(500).build();
        assert!(response.is_server_error());
    }

    #[test]
    fn test_response_json() {
        let response = HttpResponseBuilder::new()
            .body(br#"{"name": "Alice", "age": 30}"#.to_vec())
            .build();

        let json = response.json().unwrap();
        assert_eq!(json["name"], "Alice");
        assert_eq!(json["age"], 30);
    }

    #[test]
    fn test_response_header_case_insensitive() {
        let response = HttpResponseBuilder::new()
            .header("Content-Type", "application/json")
            .build();

        assert_eq!(response.header("content-type"), Some("application/json"));
        assert_eq!(response.header("CONTENT-TYPE"), Some("application/json"));
    }

    #[test]
    fn test_response_is_json() {
        let response = HttpResponseBuilder::new()
            .header("Content-Type", "application/json; charset=utf-8")
            .build();
        assert!(response.is_json());
    }

    #[test]
    fn test_stable_http_version_names() {
        assert_eq!(stable_http_version(http::Version::HTTP_09), "HTTP/0.9");
        assert_eq!(stable_http_version(http::Version::HTTP_10), "HTTP/1.0");
        assert_eq!(stable_http_version(http::Version::HTTP_11), "HTTP/1.1");
        assert_eq!(stable_http_version(http::Version::HTTP_2), "HTTP/2");
        assert_eq!(stable_http_version(http::Version::HTTP_3), "HTTP/3");
    }

    #[test]
    fn test_builder_sets_latency_and_url() {
        let response = HttpResponseBuilder::new()
            .latency_ms(42)
            .url("http://example.test/path")
            .build();
        assert_eq!(response.latency_ms, 42);
        assert_eq!(response.final_url, "http://example.test/path");
        assert_eq!(response.status_code, 200);
        assert_eq!(response.version, "HTTP/1.1");
    }

    #[tokio::test]
    async fn test_from_reqwest_reads_status_headers_body_and_latency() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).await;
            let reply = "HTTP/1.1 201 Created\r\nContent-Length: 5\r\nX-Test: yes\r\nConnection: close\r\n\r\nhello";
            let _ = stream.write_all(reply.as_bytes()).await;
            let _ = stream.shutdown().await;
        });

        let url = format!("http://{addr}/thing");
        let raw = reqwest::get(&url).await.unwrap();
        let response = from_reqwest_limited(raw, 7, usize::MAX, false)
            .await
            .unwrap();
        assert_eq!(response.status_code, 201);
        assert_eq!(response.body, b"hello".to_vec());
        assert_eq!(response.latency_ms, 7);
        assert_eq!(response.final_url, url);
        assert_eq!(response.version, "HTTP/1.1");
        assert_eq!(response.header("x-test"), Some("yes"));
    }
}
