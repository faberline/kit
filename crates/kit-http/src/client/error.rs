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

    /// Transport error of the HTTP stack, for example a refused connection,
    /// a timeout or a broken body. `message` is the text of the underlying
    /// error, and `source()` gives that error. The URL is removed, so its
    /// query does not reach a log or an error text (#603).
    #[error("HTTP error: {message}")]
    Transport {
        /// Text of the underlying error, without the URL.
        message: String,
        /// Kind of the error: [`HttpErrorCategory::Connection`],
        /// [`HttpErrorCategory::Timeout`], [`HttpErrorCategory::Redirect`],
        /// [`HttpErrorCategory::Request`] or [`HttpErrorCategory::Unknown`].
        category: HttpErrorCategory,
        /// The underlying error.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// URL parse error. The text says why the URL is not valid.
    #[error("URL parse error: {0}")]
    UrlParse(String),
}

/// Converts a reqwest error into [`HttpError::Transport`]. The error keeps no
/// URL (#603). This stays inside the crate, so reqwest types are not public API.
pub(crate) fn transport_error(error: reqwest::Error) -> HttpError {
    let error = error.without_url();
    let category = if error.is_connect() {
        HttpErrorCategory::Connection
    } else if error.is_timeout() {
        HttpErrorCategory::Timeout
    } else if error.is_redirect() {
        HttpErrorCategory::Redirect
    } else if error.is_request() {
        HttpErrorCategory::Request
    } else {
        HttpErrorCategory::Unknown
    };
    HttpError::Transport {
        message: error.to_string(),
        category,
        source: Box::new(error),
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
            HttpError::Transport { category, .. } => *category,
            HttpError::UrlParse(_) => HttpErrorCategory::Request,
        }
    }

    /// Returns `true` when the request timed out.
    pub fn is_timeout(&self) -> bool {
        self.category() == HttpErrorCategory::Timeout
    }

    /// Returns `true` for a connection error (DNS, TCP, TLS or a broken
    /// network stream).
    pub fn is_connect(&self) -> bool {
        self.category() == HttpErrorCategory::Connection
    }

    /// Returns the HTTP status code of an [`HttpError::Status`] error, or
    /// `None` for every other error.
    pub fn status(&self) -> Option<u16> {
        match self {
            HttpError::Status { code, .. } => Some(*code),
            _ => None,
        }
    }

    /// Sanitize error message (remove sensitive info like credentials, internal IPs)
    pub fn sanitized_message(&self) -> String {
        let msg = self.to_string();
        sanitize_error_message(&msg)
    }
}

/// Regex for a secret key that is followed by `[` or `{` (a JSON array or object value).
fn bracket_value_regex() -> &'static regex::Regex {
    static REGEX: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    REGEX.get_or_init(|| {
        regex::Regex::new(
            r#"(?i)(?:\\?["'])?([a-z0-9_-]*(?:(?:password|passwd|pwd|secret)[a-z0-9_-]*|token|api[_-]?key))(?:\\?["'])?\s*[:=]\s*(?:[A-Za-z_][A-Za-z0-9_:]*\s*\(\s*)*(?:[A-Za-z_][A-Za-z0-9_:]*\s*)?[\[{]"#,
        )
        .expect("valid regex")
    })
}

/// Redact a JSON array or object that is the value of a secret key. The whole
/// balanced bracket group goes. An unbalanced group goes to the end of the text.
fn redact_bracket_values(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = 0;
    while let Some(caps) = bracket_value_regex().captures(&text[rest..]) {
        let whole = caps.get(0).expect("group 0");
        let open = rest + whole.end() - 1;
        let mut depth = 0usize;
        let mut end = text.len();
        let mut quote: Option<char> = None;
        let mut backslashes = 0usize;
        // In escaped JSON (`\"a]\"`) the quote is `\"`. Else a backslash escapes one character.
        let escaped_json = whole.as_str().contains("\\\"");
        for (i, c) in text[open..].char_indices() {
            if c == '\\' {
                backslashes += 1;
                continue;
            }
            // Backslashes pair up. In escaped JSON a quote delimits when 1 (mod 4) backslashes
            // come before it. Three are an escaped quote in the value.
            let n = std::mem::take(&mut backslashes);
            let is_quote = (c == '"' || c == '\'')
                && if escaped_json {
                    n % 4 == 1
                } else {
                    n.is_multiple_of(2)
                };
            match (quote, c) {
                (Some(q), _) if is_quote && c == q => quote = None,
                (Some(_), _) => {}
                (None, '"' | '\'') if is_quote => quote = Some(c),
                (None, '[' | '{') => depth += 1,
                (None, ']' | '}') => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        out.push_str(&text[rest..rest + whole.start()]);
        out.push_str(&caps[1]);
        out.push_str("=[REDACTED]");
        rest = end;
    }
    out.push_str(&text[rest..]);
    out
}

/// Replace each internal IPv4 match with `[INTERNAL_IP]`. An ASCII digit before or after a match
/// means it is part of a longer number, so it stays. A letter, `_` or a CJK character does not
/// block a match.
fn redact_internal_ipv4(text: &str, regex: &regex::Regex) -> String {
    regex
        .replace_all(text, |caps: &regex::Captures| {
            let m = caps.get(0).expect("group 0");
            let before = text[..m.start()].chars().next_back();
            let after = text[m.end()..].chars().next();
            if before.is_some_and(|c| c.is_ascii_digit())
                || after.is_some_and(|c| c.is_ascii_digit())
            {
                m.as_str().to_string()
            } else {
                "[INTERNAL_IP]".to_string()
            }
        })
        .to_string()
}

/// Sanitize error messages by removing sensitive information
pub fn sanitize_error_message(msg: &str) -> String {
    use regex::Regex;
    use std::sync::OnceLock;

    static URL_CREDS_RE: OnceLock<Regex> = OnceLock::new();
    static INTERNAL_IPV4_RE: OnceLock<Regex> = OnceLock::new();
    static INTERNAL_IPV6_RE: OnceLock<Regex> = OnceLock::new();
    static AUTHORIZATION_RE: OnceLock<Regex> = OnceLock::new();
    static SECRET_VALUE_RE: OnceLock<Regex> = OnceLock::new();
    static AUTH_HEADER_RE: OnceLock<Regex> = OnceLock::new();

    // User info of a URL with or without a colon (`user:pass@`, `token@`).
    let url_creds_re = URL_CREDS_RE
        .get_or_init(|| Regex::new(r"(?i)([a-z][a-z0-9+.-]*://)[^/\s]+@").expect("valid regex"));
    // IPv4: private, loopback and link-local ranges. There is no `\b`: a Unicode `\b`
    // fails next to a CJK character or `_`. An ASCII digit next to a match is checked in
    // `redact_internal_ipv4` (same as kit-core, #1410).
    let internal_ipv4_re = INTERNAL_IPV4_RE.get_or_init(|| {
        Regex::new(
            r"10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2[0-9]|3[01])\.\d+\.\d+|192\.168\.\d+\.\d+|127\.\d+\.\d+\.\d+|169\.254\.\d+\.\d+",
        )
        .expect("valid regex")
    });
    // IPv6: link-local (fe80::/10), unique local (fc00::/7) and loopback.
    let internal_ipv6_re = INTERNAL_IPV6_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:fe[89ab][0-9a-f]|f[cd][0-9a-f]{2})(?::[0-9a-f]{0,4}){2,7}\b|\B::1\b")
            .expect("valid regex")
    });
    // An `Authorization:` header with any scheme (`Basic`, `Bearer`, ...).
    let authorization_re = AUTHORIZATION_RE.get_or_init(|| {
        Regex::new(
            r#"(?i)(?:\\?["'])?(authorization)(?:\\?["'])?\s*[:=]\s*(?:(?:(?:[A-Za-z_][A-Za-z0-9_:]*)?\(\s*)+(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*')(?:\s*,\s*(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'))*\s*\)+\S*|"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'|"(?s:.)*|\\"(?s:.)*|'(?s:.)*|\S+(?:\s+(?:"[^"]*"|"(?s:.)*|[^\s,"])+(?:,\s*(?:"[^"]*"|"(?s:.)*|[^\s,"])+)*)?)"#,
        )
        .expect("valid regex")
    });
    // Values of keys that contain `password`, `passwd`, `pwd` or `secret`
    // (`secret_key`, `aws_secret_access_key`), also in JSON form, escaped JSON
    // form and with escaped quotes in the value. Same pattern as kit-core.
    let secret_value_re = SECRET_VALUE_RE.get_or_init(|| {
        Regex::new(
            r#"(?i)(?:\\?["'])?([a-z0-9_-]*(?:password|passwd|pwd|secret)[a-z0-9_-]*)(?:\\?["'])?\s*[:=]\s*(?:(?:(?:[A-Za-z_][A-Za-z0-9_:]*)?\(\s*)+(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*')(?:\s*,\s*(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'))*\s*\)+\S*|"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'|"(?s:.)*|\\"(?s:.)*|'(?s:.)*|\S+)"#,
        )
        .expect("valid regex")
    });
    // Bearer tokens, `api_key` and `token` values, also with a quoted value.
    let auth_header_re = AUTH_HEADER_RE.get_or_init(|| {
        Regex::new(
            r#"(?i)(?:\\?["'])?(authorization:\s*bearer|bearer|api[_-]?key|token)(?:\\?["'])?\s*[:=]?\s*(?:(?:(?:[A-Za-z_][A-Za-z0-9_:]*)?\(\s*)+(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*')(?:\s*,\s*(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'))*\s*\)+\S*|"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'|"(?s:.)*|\\"(?s:.)*|'(?s:.)*|\S+)"#,
        )
        .expect("valid regex")
    });

    let sanitized = url_creds_re.replace_all(msg, "$1[REDACTED]@");
    let sanitized = redact_bracket_values(&sanitized);
    let sanitized = redact_internal_ipv4(&sanitized, internal_ipv4_re);
    let sanitized = internal_ipv6_re.replace_all(&sanitized, "[INTERNAL_IP]");
    let sanitized = authorization_re.replace_all(&sanitized, "$1: [REDACTED]");
    let sanitized = secret_value_re.replace_all(&sanitized, "$1=[REDACTED]");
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
                HttpError::UrlParse("relative URL without a base".to_string()),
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
    fn status_gives_the_code_of_a_status_error_only() {
        let error = HttpError::Status {
            code: 404,
            message: "not found".into(),
        };
        assert_eq!(error.status(), Some(404));
        assert!(!error.is_timeout());
        assert!(!error.is_connect());
        assert_eq!(HttpError::Timeout("t".into()).status(), None);
        assert!(HttpError::Timeout("t".into()).is_timeout());
        assert!(HttpError::Network("n".into()).is_connect());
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
        // Keep the socket bound and not listening, so the kernel refuses each
        // connect and no other test can take the port. macOS drops a connect
        // to such a socket, so there the port is freed as before.
        let addr: std::net::SocketAddr = "127.0.0.1:0".parse().unwrap();
        let socket =
            socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None).unwrap();
        socket.bind(&addr.into()).unwrap();
        let port = socket.local_addr().unwrap().as_socket().unwrap().port();
        let _keep = cfg!(target_os = "linux").then_some(socket);
        let error = reqwest::get(format!("http://127.0.0.1:{port}/"))
            .await
            .unwrap_err();
        let error = transport_error(error);
        assert!(error.to_string().starts_with("HTTP error: "));
        assert_eq!(error.category(), HttpErrorCategory::Connection);
        assert!(error.is_connect());
        assert!(!error.is_timeout());
        assert_eq!(error.status(), None);
        // `source()` gives the underlying error as `dyn Error`.
        let source = std::error::Error::source(&error).expect("a transport error has a source");
        assert_eq!(format!("HTTP error: {source}"), error.to_string());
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
        let error = transport_error(error);
        assert_eq!(error.category(), HttpErrorCategory::Timeout);
        assert!(error.is_timeout());
        assert!(!error.is_connect());
        assert!(std::error::Error::source(&error).is_some());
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
            transport_error(error).category(),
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
            transport_error(error).category(),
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
            transport_error(error).category(),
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
    fn loopback_link_local_and_private_ipv6_addresses_are_redacted() {
        for ip in [
            "127.0.0.1",
            "127.1.2.3",
            "169.254.169.254",
            "::1",
            "fd00::1",
            "fe80::1",
            "FC00::1234:5",
        ] {
            assert_eq!(
                sanitize_error_message(&format!("connect to {ip} failed")),
                "connect to [INTERNAL_IP] failed",
                "{ip}"
            );
        }
        assert_eq!(
            sanitize_error_message("connect to 127.0.0.1:8080 failed"),
            "connect to [INTERNAL_IP]:8080 failed"
        );
    }

    #[test]
    fn sanitize_removes_escaped_json_value_with_escaped_quote() {
        for key in ["password", "secret", "token", "api_key", "authorization"] {
            let input = format!(r#"x {{\"{key}\":\"ab\\\"cd ef\"}} y"#);
            let out = sanitize_error_message(&input);
            assert!(!out.contains("cd ef"), "{key}: {out}");
            assert!(!out.contains("ab"), "{key}: {out}");
            // The value may end in an escaped backslash. Then `\"` closes it.
            let input = format!(r#"x {{\"{key}\":\"ab\\\\\"}} keep"#);
            let out = sanitize_error_message(&input);
            assert!(!out.contains("ab"), "{key}: {out}");
            assert!(out.contains("keep"), "{key}: {out}");
        }
    }

    #[test]
    fn sanitize_removes_escaped_json_bracket_value_with_escaped_quote() {
        for key in ["password", "secret", "token", "api_key", "authorization"] {
            let input = format!(r#"{{\"{key}\": [\"a\\\"]\", \"s3cr3t\"]}}"#);
            let out = sanitize_error_message(&input);
            assert!(!out.contains("s3cr3t"), "{key}: {out}");
        }
    }

    #[test]
    fn sanitize_removes_a_debug_struct_value_after_a_secret_key() {
        let inputs = [
            r#"config: Credentials { password: Password { value: "hunter2" } } keep"#,
            r#"x { secret: Secret { inner: "hunter2" } } keep"#,
            r#"x { token: Token { raw: "hunter2" } } keep"#,
            r#"x { api_key: ApiKey { raw: "hunter2" } } keep"#,
            r#"x { password: Some(Secret { value: "hunter2" }) } keep"#,
        ];
        for input in inputs {
            let out = sanitize_error_message(input);
            assert!(!out.contains("hunter2"), "{input} -> {out}");
            assert!(out.ends_with(" keep"), "{input} -> {out}");
        }
    }

    #[test]
    fn a_secret_value_that_is_a_json_object_or_array_is_redacted_whole() {
        for (input, secret) in [
            (r#"{"client_secret": {"value": "s3 cr3t"}}"#, "cr3t"),
            (r#"password=["a b"]"#, "b\"]"),
            (
                r#"token: {"a": ["x y", {"k": "z w"}], "q": 'p ]'} end"#,
                "z w",
            ),
            (r#"api_key = [ "one two" "#, "one two"),
            (r#"{\"secret\": [\"a b\"]}"#, "a b"),
        ] {
            let sanitized = sanitize_error_message(input);
            assert!(sanitized.contains("[REDACTED]"), "{input}: {sanitized}");
            assert!(!sanitized.contains(secret), "{input}: {sanitized}");
        }
        assert_eq!(
            sanitize_error_message(r#"x password=["a b"] and token={"k": "v"} y"#),
            "x password=[REDACTED] and token: [REDACTED] y"
        );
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

    #[test]
    fn basic_credentials_password_values_and_token_user_info_are_redacted() {
        for (input, secret) in [
            (
                "HTTP status 401: Authorization: Basic dXNlcjpwYXNz",
                "dXNlcjpwYXNz",
            ),
            ("password=hunter2", "hunter2"),
            ("secret: \"two words\"", "two words"),
            (
                "fetch https://ghp_abc123@host.example/x failed",
                "ghp_abc123",
            ),
        ] {
            let sanitized = sanitize_error_message(input);
            assert!(sanitized.contains("[REDACTED]"), "{input}: {sanitized}");
            assert!(!sanitized.contains(secret), "{input}: {sanitized}");
        }
    }

    #[test]
    fn json_and_key_suffixed_secret_values_are_redacted() {
        for (input, secret) in [
            ("HTTP status 401: {\"token\": \"abc123\"}", "abc123"),
            ("{\"api_key\": \"sk-live-1\"}", "sk-live-1"),
            ("{\"access_token\": \"at-77\"}", "at-77"),
            ("secret_key=xyz", "xyz"),
            ("aws_secret_access_key=wJalrXUtn", "wJalrXUtn"),
            (r#"{\"password\":\"hunter2\"}"#, "hunter2"),
            (r#"password="ab\"cd""#, "cd"),
        ] {
            let sanitized = sanitize_error_message(input);
            assert!(sanitized.contains("[REDACTED]"), "{input}: {sanitized}");
            assert!(!sanitized.contains(secret), "{input}: {sanitized}");
        }
    }

    #[test]
    fn credentials_and_private_addresses_next_to_cjk_text_or_a_word_character_are_redacted() {
        for (input, secret) in [
            ("连接失败https://user:hunter2@api.example.test/x", "hunter2"),
            ("host_https://u:hunter2@h.test/", "hunter2"),
            ("连接10.0.0.5失败", "10.0.0.5"),
            ("host_10.0.0.5", "10.0.0.5"),
            ("a10.0.0.5b", "10.0.0.5"),
        ] {
            let sanitized = sanitize_error_message(input);
            assert!(sanitized.contains("[REDACTED]") || sanitized.contains("[INTERNAL_IP]"));
            assert!(!sanitized.contains(secret), "{input}: {sanitized}");
        }
        assert_eq!(
            sanitize_error_message("连接失败https://u:p@api.example.test/x"),
            "连接失败https://[REDACTED]@api.example.test/x"
        );
        // An ASCII digit next to the address makes a longer number: it stays.
        assert_eq!(sanitize_error_message("110.0.0.55"), "110.0.0.55");
    }

    #[test]
    fn an_unclosed_quoted_secret_and_authorization_params_are_redacted_to_the_end() {
        for (input, secret) in [
            (r#"password: "correct horse battery"#, "horse"),
            (r#"token="a b c"#, "b c"),
            (r#"password='one two"#, "two"),
            (r#"Authorization: "Bearer abc def"#, "def"),
            (r#"api_key=\"k1 k2"#, "k2"),
            (
                r#"Authorization: Digest username="bob", realm="x", response="6629fae4""#,
                "6629fae4",
            ),
            (r#"Authorization: Bearer "sk-abc123"#, "sk-abc123"),
            (r#"Authorization: Bearer ab"cd"#, "cd"),
            (r#"Authorization: Digest a="b", c="d"#, "d"),
        ] {
            let sanitized = sanitize_error_message(input);
            assert!(sanitized.contains("[REDACTED]"), "{input}: {sanitized}");
            assert!(!sanitized.contains(secret), "{input}: {sanitized}");
        }
    }
}

#[cfg(test)]
mod wrapped_secret_tests {
    use super::sanitize_error_message;

    #[test]
    fn redacts_whole_quoted_secret_inside_a_wrapper() {
        for key in ["password", "secret", "pwd", "token", "api_key"] {
            let input =
                format!(r#"load failed: Config {{ {key}: Some("correct horse battery") }}"#);
            let out = sanitize_error_message(&input);
            for word in ["correct", "horse", "battery"] {
                assert!(!out.contains(word), "{key}: {out}");
            }
            let one = sanitize_error_message(&format!(r#"{key}: Some("x")"#));
            assert!(one.contains("[REDACTED]") && !one.contains('x'), "{one}");
        }
        let out = sanitize_error_message(r#"authorization: Some("Basic aaa bbb")"#);
        assert!(!out.contains("bbb"), "{out}");
    }

    #[test]
    fn redacts_every_wrapper_form() {
        let cases: &[(&str, bool)] = &[
            (r#"Some("hunter2")"#, true),
            (r#"Some("hun ter2")"#, true),
            (r#"Some( "hunter2" )"#, false),
            (r#"Ok("hun ter2")"#, true),
            (r#"("a", "hunter2")"#, false),
            (r#"("hunter2", "b")"#, true),
            (r#"Box::new("hun ter2")"#, true),
            (r#"Some(Some("hun ter2"))"#, true),
            (r#"f("a","hunter2")"#, false),
            (r#"f("a", "hunter2")"#, false),
            (r#"Key("id","hunter2")"#, false),
            (r#"hash("salt")hunter2"#, false),
            (r#"f("hunter2")"#, true),
        ];
        for key in ["password", "secret", "token", "api_key", "authorization"] {
            for (wrapped, keeps_tail) in cases {
                let input = format!("{key}={wrapped} tail");
                let out = sanitize_error_message(&input);
                assert!(
                    !out.contains("hunter2") && !out.contains("hun") && !out.contains("ter2"),
                    "{input} -> {out}"
                );
                if *keeps_tail {
                    assert!(out.ends_with(" tail"), "{input} -> {out}");
                }
            }
        }
    }
}
