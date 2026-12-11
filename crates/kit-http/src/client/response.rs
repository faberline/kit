//! Client-side response adapter.
//!
//! The user-facing response type lives in `kit_http::http::Response`; this
//! module supplies the reqwest → `Response` conversion plus a small builder
//! used by tests.

pub use crate::http::Response;

use super::error::{transport_error, HttpError, HttpResult};
use crate::http::Cookie;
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

    let (headers, cookies) = collect_headers(response.headers());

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

    let media_type = headers.get("content-type").cloned().unwrap_or_default();
    Ok(Response {
        status_code,
        headers,
        body,
        cookies,
        media_type,
        latency_ms,
        final_url,
        version,
    })
}

/// Collects all header values and the `Set-Cookie` cookies.
///
/// Values of a repeated header join with `, `. Values of `set-cookie` join with
/// a line feed, because a cookie can hold a comma. A value that is not UTF-8
/// keeps its text, and each invalid byte becomes U+FFFD.
fn collect_headers(map: &http::HeaderMap) -> (HashMap<String, String>, Vec<Cookie>) {
    let mut headers: HashMap<String, String> = HashMap::new();
    let mut cookies = Vec::new();
    for (name, value) in map.iter() {
        let text = String::from_utf8_lossy(value.as_bytes()).into_owned();
        let separator = if name == http::header::SET_COOKIE {
            cookies.extend(parse_set_cookie(&text));
            "\n"
        } else {
            ", "
        };
        headers
            .entry(name.to_string())
            .and_modify(|joined| {
                joined.push_str(separator);
                joined.push_str(&text);
            })
            .or_insert(text);
    }
    (headers, cookies)
}

/// Parses one `Set-Cookie` value. It returns `None` when the name is empty.
fn parse_set_cookie(text: &str) -> Option<Cookie> {
    let mut parts = text.split(';');
    let (name, value) = parts.next()?.split_once('=')?;
    let name = name.trim();
    if name.is_empty() {
        return None;
    }
    let mut cookie = Cookie::new(name, value.trim());
    for attribute in parts {
        let (key, val) = match attribute.split_once('=') {
            Some((key, val)) => (key.trim(), val.trim()),
            None => (attribute.trim(), ""),
        };
        match key.to_ascii_lowercase().as_str() {
            "path" => cookie.path = Some(val.to_string()),
            "domain" => cookie.domain = Some(val.to_string()),
            "secure" => cookie.secure = true,
            "httponly" => cookie.http_only = true,
            "max-age" => cookie.max_age = val.parse().ok(),
            _ => {}
        }
    }
    Some(cookie)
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
pub struct HttpResponseBuilder {
    status_code: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
    latency_ms: u64,
    final_url: String,
    version: String,
}

impl std::fmt::Debug for HttpResponseBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpResponseBuilder")
            .field("status_code", &self.status_code)
            .field(
                "headers",
                &crate::redact::Headers::of(
                    self.headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
                ),
            )
            .field("body", &self.body)
            .field("latency_ms", &self.latency_ms)
            .field("final_url", &self.final_url)
            .field("version", &self.version)
            .finish()
    }
}

impl Default for HttpResponseBuilder {
    fn default() -> Self {
        Self::new()
    }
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
            headers: HashMap::new(),
            body: Vec::new(),
            latency_ms: 0,
            final_url: String::new(),
            version: "HTTP/1.1".to_string(),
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
    fn test_builder_default_equals_new() {
        let response = HttpResponseBuilder::default().build();
        assert_eq!(response.status_code, 200);
        assert!(response.is_success());
        assert_eq!(response.version, "HTTP/1.1");
    }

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
    fn repeated_headers_keep_every_value() {
        let mut map = http::HeaderMap::new();
        map.append("x-a", "one".parse().unwrap());
        map.append("x-a", "two".parse().unwrap());
        map.append("set-cookie", "a=1; Path=/; Secure".parse().unwrap());
        map.append(
            "set-cookie",
            "b=2; Domain=example.test; HttpOnly; Max-Age=60; Bogus"
                .parse()
                .unwrap(),
        );
        map.append("set-cookie", "=bad".parse().unwrap());
        map.append("set-cookie", "novalue".parse().unwrap());
        let (headers, cookies) = collect_headers(&map);
        assert_eq!(headers["x-a"], "one, two");
        assert!(headers["set-cookie"].starts_with("a=1; Path=/; Secure\nb=2;"));
        assert_eq!(cookies.len(), 2);
        assert_eq!(cookies[0].name, "a");
        assert_eq!(cookies[0].path.as_deref(), Some("/"));
        assert!(cookies[0].secure);
        assert_eq!(cookies[1].value, "2");
        assert_eq!(cookies[1].domain.as_deref(), Some("example.test"));
        assert!(cookies[1].http_only);
        assert_eq!(cookies[1].max_age, Some(60));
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
