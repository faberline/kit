//! Unified HTTP response type.
//!
//! Server handlers construct one; clients receive one. Client-side metadata
//! (`latency_ms`, `final_url`, `version`) defaults to zero/empty on
//! server-constructed responses.

use super::cookie::Cookie;
use kit_core::http::{HttpResponseLike, HttpStatus};
use std::collections::HashMap;
use std::time::Duration;

use crate::client::error::{HttpError, HttpResult};

/// An HTTP response, for the server side and for the client side.
///
/// Handlers build one with [`Response::new`]. A client returns one with the
/// metrics fields filled.
///
/// # Examples
///
/// ```
/// use kit_http::http::Response;
///
/// let mut response = Response::new(200);
/// response.body = br#"{"ok":true}"#.to_vec();
/// response.headers.insert("Content-Type".into(), "application/json".into());
/// assert!(response.is_success());
/// assert!(response.is_json());
/// assert_eq!(response.json().unwrap()["ok"], true);
/// ```
#[derive(Clone)]
#[non_exhaustive]
pub struct Response {
    /// HTTP status code.
    pub status_code: u16,
    /// Response headers.
    pub headers: HashMap<String, String>,
    /// Response body bytes.
    pub body: Vec<u8>,
    /// Cookies of the response.
    pub cookies: Vec<Cookie>,
    /// Content-Type of the response. `HttpClient` sets it to the value of the
    /// `content-type` header, or to an empty text when the header is absent.
    /// A server-side builder (HTMLResponse / JSONResponse / ...) sets it with
    /// `with_media_type`; the default is an empty text.
    pub media_type: String,

    // Client-side metrics (zero on server-constructed Response).
    /// Round-trip time in milliseconds. It is 0 for a response that a handler builds.
    pub latency_ms: u64,
    /// URL of the response after redirects. It is empty for a response that a handler builds.
    pub final_url: String,
    /// Protocol version text, for example `HTTP/2`. It is empty for a response that a handler builds.
    pub version: String,
    /// True when `final_url` can hold the value of a path parameter.
    pub(crate) hide_url: bool,
}

/// Prints all fields. The body prints as its size. Cookie values, the user info, query values
/// and fragment of the URL, and the value of each header that is not a plain one such as
/// `Content-Type` print as `[REDACTED]`. The whole URL does too when the request had a path
/// parameter, because the server can put its value in another place of a redirect.
impl std::fmt::Debug for Response {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let final_url = if self.hide_url {
            crate::redact::REDACTED.to_string()
        } else {
            crate::redact::url(&self.final_url)
        };
        f.debug_struct("Response")
            .field("status_code", &self.status_code)
            .field(
                "headers",
                &crate::redact::Headers::of(
                    self.headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
                ),
            )
            .field("body", &crate::redact::Size::bytes(&self.body))
            .field("cookies", &self.cookies)
            .field("media_type", &self.media_type)
            .field("latency_ms", &self.latency_ms)
            .field("final_url", &final_url)
            .field("version", &self.version)
            .finish()
    }
}

impl Response {
    /// Creates a response with the given status code, no headers, an empty body, no cookies, an empty media type and zero metrics.
    pub fn new(status_code: u16) -> Self {
        Self {
            status_code,
            headers: HashMap::new(),
            body: Vec::new(),
            cookies: Vec::new(),
            media_type: String::new(),
            latency_ms: 0,
            final_url: String::new(),
            version: String::new(),
            hide_url: false,
        }
    }

    /// Add one header. An existing header with the same name is replaced.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Set the body bytes.
    pub fn with_body(mut self, body: Vec<u8>) -> Self {
        self.body = body;
        self
    }

    /// Set the cookies.
    pub fn with_cookies(mut self, cookies: Vec<Cookie>) -> Self {
        self.cookies = cookies;
        self
    }

    /// Set the media type.
    pub fn with_media_type(mut self, media_type: impl Into<String>) -> Self {
        self.media_type = media_type.into();
        self
    }

    /// Set the latency in milliseconds.
    pub fn with_latency_ms(mut self, latency_ms: u64) -> Self {
        self.latency_ms = latency_ms;
        self
    }

    /// Set the final URL after redirects.
    pub fn with_final_url(mut self, final_url: impl Into<String>) -> Self {
        self.final_url = final_url.into();
        self
    }

    /// Set the HTTP version text, for example `HTTP/2.0`.
    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Returns the status code as an [`HttpStatus`].
    pub fn status(&self) -> HttpStatus {
        HttpStatus(self.status_code)
    }

    /// Returns `true` for a status code from 200 to 299.
    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status_code)
    }

    /// Returns `true` for a status code from 400 to 499.
    pub fn is_client_error(&self) -> bool {
        (400..500).contains(&self.status_code)
    }

    /// Returns `true` for a status code from 500 to 599.
    pub fn is_server_error(&self) -> bool {
        (500..600).contains(&self.status_code)
    }

    /// Returns `true` for a status code from 300 to 399.
    pub fn is_redirect(&self) -> bool {
        (300..400).contains(&self.status_code)
    }

    /// Returns the body as text.
    ///
    /// # Errors
    ///
    /// Returns [`HttpError::ResponseError`] when the body is not valid UTF-8.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::http::Response;
    ///
    /// let mut response = Response::new(200);
    /// response.body = b"hello".to_vec();
    /// assert_eq!(response.text().unwrap(), "hello");
    /// response.body = vec![0xff];
    /// assert!(response.text().is_err());
    /// ```
    pub fn text(&self) -> HttpResult<String> {
        String::from_utf8(self.body.clone())
            .map_err(|e| HttpError::ResponseError(format!("Invalid UTF-8 in response: {}", e)))
    }

    /// Parses the body as a JSON value.
    ///
    /// # Errors
    ///
    /// Returns [`HttpError::Json`] when the body is not valid JSON.
    pub fn json(&self) -> HttpResult<serde_json::Value> {
        serde_json::from_slice(&self.body)
            .map_err(|e| HttpError::Json(format!("Failed to parse JSON: {}", e)))
    }

    /// Parses the body as JSON into the type `T`.
    ///
    /// # Errors
    ///
    /// Returns [`HttpError::Json`] when the body is not valid JSON or does not match `T`.
    pub fn json_as<T: serde::de::DeserializeOwned>(&self) -> HttpResult<T> {
        serde_json::from_slice(&self.body)
            .map_err(|e| HttpError::Json(format!("Failed to deserialize JSON: {}", e)))
    }

    /// Returns the body bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.body
    }

    /// Returns the length of the body in bytes.
    pub fn content_length(&self) -> usize {
        self.body.len()
    }

    /// Returns `latency_ms` as a [`Duration`].
    pub fn latency(&self) -> Duration {
        Duration::from_millis(self.latency_ms)
    }

    /// Returns the protocol version text.
    pub fn protocol_version(&self) -> &str {
        &self.version
    }

    /// Returns `true` when the version text is exactly `HTTP/2`.
    pub fn is_http2(&self) -> bool {
        self.version == "HTTP/2"
    }

    /// Returns the value of the header `name`, or `None`.
    ///
    /// The name match ignores case. When two headers match, the result is
    /// either one of them.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::http::Response;
    ///
    /// let mut response = Response::new(200);
    /// response.headers.insert("Content-Type".into(), "text/plain".into());
    /// assert_eq!(response.header("content-type"), Some("text/plain"));
    /// assert_eq!(response.header("x-missing"), None);
    /// ```
    pub fn header(&self, name: &str) -> Option<&str> {
        let lower = name.to_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k.to_lowercase() == lower)
            .map(|(_, v)| v.as_str())
    }

    /// Returns the `content-type` header value, or `None`.
    pub fn content_type(&self) -> Option<&str> {
        self.header("content-type")
    }

    /// Returns `true` when the `content-type` header contains `application/json`.
    pub fn is_json(&self) -> bool {
        self.content_type()
            .map(|ct| ct.contains("application/json"))
            .unwrap_or(false)
    }
}

impl HttpResponseLike for Response {
    fn status_code(&self) -> u16 {
        self.status_code
    }

    fn headers(&self) -> &HashMap<String, String> {
        &self.headers
    }

    fn body_bytes(&self) -> &[u8] {
        &self.body
    }
}
