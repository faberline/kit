//! HTTP error types and handling

use thiserror::Error;

/// HTTP-specific errors
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum HttpError {
    /// Connection failed (DNS, TCP, TLS)
    #[error("Connection error: {0}")]
    Connection(String),

    /// Request timeout
    #[error("Request timeout: {0}")]
    Timeout(String),

    /// Invalid request configuration
    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    /// Response parsing error
    #[error("Response error: {0}")]
    ResponseError(String),

    /// Too many redirects
    #[error("Redirect error: {0}")]
    Redirect(String),

    /// URL parsing error
    #[error("Invalid URL: {0}")]
    InvalidUrl(String),

    /// JSON serialization/deserialization error
    #[error("JSON error: {0}")]
    Json(String),

    /// HTTP status error (non-2xx response)
    #[error("HTTP status {code}: {message}")]
    Status {
        /// HTTP status code of the response.
        code: u16,
        /// Error text, normally the response body.
        message: String,
    },

    /// Network/IO error during streaming
    #[error("Network error: {0}")]
    Network(String),

    /// Generic reqwest error. The URL is removed, so its query does not
    /// reach a log or an error text (#603).
    #[error("HTTP error: {0}")]
    Reqwest(reqwest::Error),

    /// URL parse error
    #[error("URL parse error: {0}")]
    UrlParse(#[from] url::ParseError),
}

/// Keeps the error without its URL (#603).
impl From<reqwest::Error> for HttpError {
    fn from(error: reqwest::Error) -> Self {
        HttpError::Reqwest(error.without_url())
    }
}

/// Result type for HTTP operations
pub type HttpResult<T> = Result<T, HttpError>;

/// Error category for classification
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HttpErrorCategory {
    /// Connection-related errors (DNS, TCP, TLS)
    Connection,
    /// Timeout errors
    Timeout,
    /// Invalid request construction
    Request,
    /// Response parsing or status errors
    Response,
    /// Redirect errors
    Redirect,
    /// Unknown/other errors
    Unknown,
}

impl HttpError {
    /// Categorize the error for reporting
    pub fn category(&self) -> HttpErrorCategory {
        match self {
            HttpError::Connection(_) | HttpError::Network(_) => HttpErrorCategory::Connection,
            HttpError::Timeout(_) => HttpErrorCategory::Timeout,
            HttpError::InvalidRequest(_) | HttpError::InvalidUrl(_) => HttpErrorCategory::Request,
            HttpError::ResponseError(_) | HttpError::Json(_) | HttpError::Status { .. } => {
                HttpErrorCategory::Response
            }
            HttpError::Redirect(_) => HttpErrorCategory::Redirect,
            HttpError::Reqwest(e) => {
                if e.is_connect() {
                    HttpErrorCategory::Connection
                } else if e.is_timeout() {
                    HttpErrorCategory::Timeout
                } else if e.is_redirect() {
                    HttpErrorCategory::Redirect
                } else if e.is_request() {
                    HttpErrorCategory::Request
                } else {
                    HttpErrorCategory::Unknown
                }
            }
            HttpError::UrlParse(_) => HttpErrorCategory::Request,
        }
    }

    /// Sanitize error message (remove sensitive info like credentials, internal IPs)
    pub fn sanitized_message(&self) -> String {
        let msg = self.to_string();
        sanitize_error_message(&msg)
    }
}

/// Sanitize error messages by removing sensitive information
pub fn sanitize_error_message(msg: &str) -> String {
    use regex::Regex;
    use std::sync::OnceLock;

    static URL_CREDS_RE: OnceLock<Regex> = OnceLock::new();
    static INTERNAL_IP_RE: OnceLock<Regex> = OnceLock::new();
    static AUTH_HEADER_RE: OnceLock<Regex> = OnceLock::new();

    let url_creds_re =
        URL_CREDS_RE.get_or_init(|| Regex::new(r"https?://[^@:]+:[^@]+@").expect("valid regex"));
    let internal_ip_re = INTERNAL_IP_RE.get_or_init(|| {
        Regex::new(r"\b(?:10\.\d+|172\.(?:1[6-9]|2[0-9]|3[01])|192\.168)\.\d+\.\d+\b")
            .expect("valid regex")
    });
    let auth_header_re = AUTH_HEADER_RE.get_or_init(|| {
        Regex::new(r"(?i)(authorization:\s*bearer|bearer|api[_-]?key|token)\s*[:=]?\s*\S+")
            .expect("valid regex")
    });

    let sanitized = url_creds_re.replace_all(msg, "https://[REDACTED]@");
    let sanitized = internal_ip_re.replace_all(&sanitized, "[INTERNAL_IP]");
    let sanitized = auth_header_re.replace_all(&sanitized, "$1: [REDACTED]");

    sanitized.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_variant_has_its_message_and_category() {
        use HttpErrorCategory as C;
        let cases = [
            (
                HttpError::Connection("a".into()),
                "Connection error: a",
                C::Connection,
            ),
            (
                HttpError::Network("b".into()),
                "Network error: b",
                C::Connection,
            ),
            (
                HttpError::Timeout("c".into()),
                "Request timeout: c",
                C::Timeout,
            ),
            (
                HttpError::InvalidRequest("d".into()),
                "Invalid request: d",
                C::Request,
            ),
            (
                HttpError::InvalidUrl("e".into()),
                "Invalid URL: e",
                C::Request,
            ),
            (
                HttpError::ResponseError("f".into()),
                "Response error: f",
                C::Response,
            ),
            (HttpError::Json("g".into()), "JSON error: g", C::Response),
            (
                HttpError::Status {
                    code: 503,
                    message: "busy".into(),
                },
                "HTTP status 503: busy",
                C::Response,
            ),
            (
                HttpError::Redirect("h".into()),
                "Redirect error: h",
                C::Redirect,
            ),
            (
                HttpError::from(url::Url::parse("no scheme").unwrap_err()),
                "URL parse error: relative URL without a base",
                C::Request,
            ),
        ];
        for (error, message, category) in cases {
            assert_eq!(error.to_string(), message);
            assert_eq!(error.category(), category, "{message}");
        }
    }

    #[test]
    fn sanitized_message_redacts_the_display_text() {
        let error = HttpError::Connection("https://u:p@h.example/ at 10.0.0.7".into());
        assert_eq!(
            error.sanitized_message(),
            "Connection error: https://[REDACTED]@h.example/ at [INTERNAL_IP]"
        );
    }

    #[tokio::test]
    async fn a_refused_connection_is_a_connection_error() {
        // Bind a port, then close it, so nothing listens there.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let error = reqwest::get(format!("http://127.0.0.1:{port}/"))
            .await
            .unwrap_err();
        let error = HttpError::from(error);
        assert!(error.to_string().starts_with("HTTP error: "));
        assert_eq!(error.category(), HttpErrorCategory::Connection);
    }

    #[tokio::test]
    async fn a_slow_server_is_a_timeout() {
        // The listener accepts the connection but never answers.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        // The server keeps the socket open until the test has its error.
        let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            let (_socket, _) = listener.accept().await.unwrap();
            let _ = done_rx.await;
        });
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_millis(100))
            .build()
            .unwrap();
        let error = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .unwrap_err();
        assert_eq!(
            HttpError::from(error).category(),
            HttpErrorCategory::Timeout
        );
        done_tx.send(()).unwrap();
        server.await.unwrap();
    }

    #[tokio::test]
    async fn a_connection_closed_without_a_reply_is_a_request_error() {
        // The listener accepts the connection and closes it at once.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            drop(socket);
        });
        let error = reqwest::get(format!("http://{addr}/")).await.unwrap_err();
        assert!(error.is_request(), "{error:?}");
        assert_eq!(
            HttpError::from(error).category(),
            HttpErrorCategory::Request
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn too_many_redirects_is_a_redirect_error() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 1024];
                let _ = socket.read(&mut buf).await;
                let _ = socket
                    .write_all(b"HTTP/1.1 302 Found\r\nLocation: /\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await;
            }
        });
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::limited(1))
            .build()
            .unwrap();
        let error = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .unwrap_err();
        assert_eq!(
            HttpError::from(error).category(),
            HttpErrorCategory::Redirect
        );
    }

    #[test]
    fn a_builder_error_is_unknown() {
        let error = reqwest::Client::new()
            .get("http://[::1")
            .build()
            .unwrap_err();
        assert_eq!(
            HttpError::from(error).category(),
            HttpErrorCategory::Unknown
        );
    }

    #[test]
    fn test_sanitize_credentials_in_url() {
        let msg = "Connection failed to https://user:password@api.example.com/path";
        let sanitized = sanitize_error_message(msg);
        assert!(!sanitized.contains("password"));
        assert!(sanitized.contains("[REDACTED]"));
    }

    #[test]
    fn test_sanitize_internal_ip() {
        let msg = "Cannot connect to 192.168.1.100:8080";
        let sanitized = sanitize_error_message(msg);
        assert!(sanitized.contains("[INTERNAL_IP]"));
        assert!(!sanitized.contains("192.168.1.100"));
    }

    #[test]
    fn each_private_range_is_redacted_whole() {
        for ip in [
            "10.0.0.7",
            "10.255.1.2",
            "172.16.0.1",
            "172.31.9.9",
            "192.168.1.100",
        ] {
            assert_eq!(
                sanitize_error_message(&format!("at {ip}:80")),
                "at [INTERNAL_IP]:80",
                "{ip}"
            );
        }
    }

    #[test]
    fn a_public_address_stays() {
        for ip in [
            "11.0.0.1",
            "172.15.0.1",
            "172.32.0.1",
            "192.169.0.1",
            "8.8.8.8",
        ] {
            let msg = format!("at {ip}:80");
            assert_eq!(sanitize_error_message(&msg), msg, "{ip}");
        }
    }

    #[test]
    fn test_sanitize_auth_header() {
        let msg = "Request failed with Authorization: Bearer secret-token-123";
        let sanitized = sanitize_error_message(msg);
        assert!(!sanitized.contains("secret-token-123"));
        assert!(sanitized.contains("[REDACTED]"));
    }

    #[test]
    fn test_sanitize_bearer_token() {
        let msg = "Bearer abc123xyz";
        let sanitized = sanitize_error_message(msg);
        assert!(!sanitized.contains("abc123xyz"));
        assert!(sanitized.contains("[REDACTED]"));
    }

    #[test]
    fn test_sanitize_token_param() {
        let msg = "Request with token=secret123";
        let sanitized = sanitize_error_message(msg);
        assert!(!sanitized.contains("secret123"));
        assert!(sanitized.contains("[REDACTED]"));
    }
}
