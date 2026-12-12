//! Native protocol model for host implementations.
//!
//! Wire protocols such as HTTP/1.1 and HTTP/2 are normalized into these
//! structures before dispatch reaches `App` routes.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Wire protocol of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum HttpProtocol {
    /// HTTP/1.1.
    Http1,
    /// HTTP/2.
    Http2,
}

/// How the body of a message arrives or leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BodyMode {
    /// The message has no body.
    Empty,
    /// The body is held in memory as a whole.
    Buffered,
    /// The body moves in chunks.
    Streaming,
}

/// The normalized head of a request: protocol, method, path, query and headers.
///
/// `Debug` prints each value of the query as `[REDACTED]`, and so the value of each header
/// that is not a plain one such as `Content-Type`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NativeRequestHead {
    /// Wire protocol of the request.
    pub protocol: HttpProtocol,
    /// HTTP method, as the caller gave it.
    pub method: String,
    /// Request path, without the query string.
    pub path: String,
    /// Raw query string without the leading `?`, if any.
    pub query_string: Option<String>,
    /// Request headers.
    pub headers: HashMap<String, String>,
}

impl std::fmt::Debug for NativeRequestHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeRequestHead")
            .field("protocol", &self.protocol)
            .field("method", &self.method)
            .field("path", &crate::redact::url(&self.path))
            .field(
                "query_string",
                &self
                    .query_string
                    .as_deref()
                    .map(crate::redact::query_string),
            )
            .field(
                "headers",
                &crate::redact::Headers::of(
                    self.headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
                ),
            )
            .finish()
    }
}

impl std::fmt::Debug for NativeResponseHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeResponseHead")
            .field("status_code", &self.status_code)
            .field(
                "headers",
                &crate::redact::Headers::of(
                    self.headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
                ),
            )
            .field("body_mode", &self.body_mode)
            .finish()
    }
}

impl NativeRequestHead {
    /// Creates a head with no query string and no headers.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::protocol::{HttpProtocol, NativeRequestHead};
    ///
    /// let head = NativeRequestHead::new(HttpProtocol::Http1, "GET", "/items");
    /// assert_eq!(head.method, "GET");
    /// assert_eq!(head.query_string, None);
    /// assert!(head.headers.is_empty());
    /// ```
    pub fn new(protocol: HttpProtocol, method: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            protocol,
            method: method.into(),
            path: path.into(),
            query_string: None,
            headers: HashMap::new(),
        }
    }

    /// Set the raw query string, without the leading `?`.
    pub fn with_query_string(mut self, query_string: impl Into<String>) -> Self {
        self.query_string = Some(query_string.into());
        self
    }

    /// Set the request headers.
    pub fn with_headers(mut self, headers: HashMap<String, String>) -> Self {
        self.headers = headers;
        self
    }
}

/// The normalized head of a response: status code, headers and body mode.
///
/// `Debug` prints the value of each header that is not a plain one such as `Content-Type` as
/// `[REDACTED]`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NativeResponseHead {
    /// HTTP status code.
    pub status_code: u16,
    /// Response headers.
    pub headers: HashMap<String, String>,
    /// How the body leaves the host.
    pub body_mode: BodyMode,
}

impl NativeResponseHead {
    /// Creates a head with no headers and an empty body.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::protocol::{BodyMode, NativeResponseHead};
    ///
    /// let head = NativeResponseHead::new(204);
    /// assert_eq!(head.status_code, 204);
    /// assert_eq!(head.body_mode, BodyMode::Empty);
    /// ```
    pub fn new(status_code: u16) -> Self {
        Self {
            status_code,
            headers: HashMap::new(),
            body_mode: BodyMode::Empty,
        }
    }

    /// Set the response headers.
    pub fn with_headers(mut self, headers: HashMap<String, String>) -> Self {
        self.headers = headers;
        self
    }

    /// Set how the body leaves the host.
    pub fn with_body_mode(mut self, body_mode: BodyMode) -> Self {
        self.body_mode = body_mode;
        self
    }
}

/// Size limits for requests.
///
/// The default is 64 KiB of headers, 16 MiB of body and a 1 MiB stream window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ProtocolLimits {
    /// Limit in bytes for the request head.
    pub max_header_bytes: usize,
    /// Limit in bytes for a request body.
    pub max_body_bytes: usize,
    /// Size in bytes of the window for a streaming body.
    pub stream_window_bytes: usize,
}

impl ProtocolLimits {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::max_header_bytes`].
    pub fn with_max_header_bytes(mut self, max_header_bytes: usize) -> Self {
        self.max_header_bytes = max_header_bytes;
        self
    }

    /// Set [`Self::max_body_bytes`].
    pub fn with_max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.max_body_bytes = max_body_bytes;
        self
    }

    /// Set [`Self::stream_window_bytes`].
    pub fn with_stream_window_bytes(mut self, stream_window_bytes: usize) -> Self {
        self.stream_window_bytes = stream_window_bytes;
        self
    }
}

impl Default for ProtocolLimits {
    fn default() -> Self {
        Self {
            max_header_bytes: 64 * 1024,
            max_body_bytes: 16 * 1024 * 1024,
            stream_window_bytes: 1024 * 1024,
        }
    }
}
