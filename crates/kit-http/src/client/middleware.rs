//! Middleware system for request/response processing
//!
//! This module provides a middleware trait and chain for extensible
//! request processing, enabling features like retries, logging, and authentication.
//!
//! `MiddlewareChain::execute` runs a chain around a `terminal` function that
//! sends the request. `HttpClient` does not run a chain by itself: it has no
//! middleware setting.
//!
//! # Architecture
//!
//! Middlewares form a chain where each middleware can:
//! - Modify the request before passing it to the next middleware
//! - Modify the response after receiving it from the next middleware
//! - Short-circuit the chain (e.g., returning a cached response)
//!
//! # Example
//!
//! ```
//! use kit_http::client::middleware::{LoggingMiddleware, MiddlewareChain, RetryMiddleware};
//!
//! let chain = MiddlewareChain::new()
//!     .with(LoggingMiddleware)
//!     .with(RetryMiddleware::default());
//! assert_eq!(chain.len(), 2);
//! assert_eq!(chain.names(), vec!["LoggingMiddleware", "RetryMiddleware"]);
//! ```

use super::error::{HttpError, HttpErrorCategory};
use super::request::{is_retry_safe, ExtractedAuth, ExtractedRequest};
use super::response::HttpResponse;
use crate::redact;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

// ============================================================================
// Middleware Trait
// ============================================================================

/// Result type for middleware operations
pub type MiddlewareResult = Result<HttpResponse, HttpError>;

/// Future type for async middleware
pub type MiddlewareFuture = Pin<Box<dyn Future<Output = MiddlewareResult> + Send>>;

/// Trait for implementing HTTP middleware
///
/// Middlewares can intercept requests and responses to add cross-cutting
/// concerns like logging, retries, authentication, and caching.
pub trait Middleware: Send + Sync {
    /// Process a request and return a response
    ///
    /// # Arguments
    /// * `request` - The HTTP request to process
    /// * `next` - Function to call the next middleware in the chain
    ///
    /// # Returns
    /// The HTTP response (possibly modified)
    fn handle(&self, request: ExtractedRequest, next: Next) -> MiddlewareFuture;

    /// Get the middleware name for debugging
    fn name(&self) -> &'static str {
        "Middleware"
    }
}

/// Next function to call the remaining middleware chain
pub type Next = Arc<dyn Fn(ExtractedRequest) -> MiddlewareFuture + Send + Sync>;

// ============================================================================
// Middleware Chain
// ============================================================================

/// A chain of middlewares executed in order
#[derive(Clone, Default)]
pub struct MiddlewareChain {
    middlewares: Vec<Arc<dyn Middleware>>,
}

impl MiddlewareChain {
    /// Create a new empty middleware chain
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a middleware to the chain
    pub fn with<M: Middleware + 'static>(mut self, middleware: M) -> Self {
        self.middlewares.push(Arc::new(middleware));
        self
    }

    /// Add a boxed middleware to the chain
    pub fn with_boxed(mut self, middleware: Arc<dyn Middleware>) -> Self {
        self.middlewares.push(middleware);
        self
    }

    /// Check if the chain is empty
    pub fn is_empty(&self) -> bool {
        self.middlewares.is_empty()
    }

    /// Get the number of middlewares in the chain
    pub fn len(&self) -> usize {
        self.middlewares.len()
    }

    /// Runs the chain on `request`.
    ///
    /// The first middleware added is the outermost: it sees the request first
    /// and the response last. The last middleware calls `terminal`, which sends
    /// the request. With an empty chain, `terminal` runs at once.
    ///
    /// [`HttpClient`](super::HttpClient) does not run a chain by itself. Call
    /// this method with a `terminal` that sends the request.
    pub fn execute(&self, request: ExtractedRequest, terminal: Next) -> MiddlewareFuture {
        let mut next = terminal;
        for middleware in self.middlewares.iter().rev() {
            let middleware = Arc::clone(middleware);
            let inner = next;
            next = Arc::new(move |request| middleware.handle(request, Arc::clone(&inner)));
        }
        next(request)
    }

    /// Get middleware names for debugging
    pub fn names(&self) -> Vec<&'static str> {
        self.middlewares.iter().map(|m| m.name()).collect()
    }
}

// ============================================================================
// Built-in Middlewares
// ============================================================================

/// Middleware that logs requests and responses.
///
/// An event holds the method, the URL without its query, fragment, user and the values of the
/// path parameters, the status and the time. For an error it holds the [`HttpErrorCategory`],
/// not the text: the text of [`HttpError::Status`] is the reply of the server.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoggingMiddleware;

impl Middleware for LoggingMiddleware {
    fn handle(&self, request: ExtractedRequest, next: Next) -> MiddlewareFuture {
        Box::pin(async move {
            let method = request.method;
            let url = url_for_log(&request.url_without_path_values());

            // Log request
            tracing::info!(method = %method, url = %url, "HTTP Request");

            let start = std::time::Instant::now();
            let result = next(request).await;
            // An event reads its fields only when a subscriber listens. Compute them here, so
            // that the same code runs with and without one.
            let elapsed_ms = start.elapsed().as_millis();

            // Log response
            match &result {
                Ok(response) => {
                    tracing::info!(
                        method = %method,
                        url = %url,
                        status = response.status_code,
                        elapsed_ms,
                        "HTTP Response"
                    );
                }
                Err(e) => {
                    let category = e.category();
                    let status = e.status();
                    tracing::error!(
                        method = %method,
                        url = %url,
                        error = ?category,
                        status,
                        elapsed_ms,
                        "HTTP Error"
                    );
                }
            }

            result
        })
    }

    fn name(&self) -> &'static str {
        "LoggingMiddleware"
    }
}

/// Returns `url` without its query, fragment, user name and password, for a
/// log line. The query can hold a key or a token (#603).
///
/// When `url` is not an `http` or `https` URL, or when a part of a password
/// can look like the port, the function does not guess. It returns only
/// the scheme followed by `://[REDACTED]`, when the text starts with a valid
/// scheme and `://`. Otherwise it returns only `[REDACTED]`. No user name,
/// password, host, path, query or fragment text of the input is in the
/// output.
///
/// # Examples
///
/// ```
/// use kit_http::client::middleware::url_for_log;
///
/// assert_eq!(url_for_log("https://u:p@api.test/v1?key=s#f"), "https://api.test/v1");
/// assert_eq!(url_for_log("http://u:p/x@bad host/"), "http://[REDACTED]");
/// assert_eq!(url_for_log("/v1/items?token=s"), "[REDACTED]");
/// ```
pub fn url_for_log(url: &str) -> String {
    match url::Url::parse(url) {
        Ok(mut parsed) if redact::is_http(&parsed) && !redact::is_ambiguous(url, &parsed) => {
            parsed.set_query(None);
            parsed.set_fragment(None);
            let _ = parsed.set_password(None);
            let _ = parsed.set_username("");
            parsed.to_string()
        }
        _ => redacted(url),
    }
}

/// Return the scheme of `text` followed by `://[REDACTED]`, or `[REDACTED]`.
fn redacted(text: &str) -> String {
    match text.split_once("://") {
        Some((scheme, _))
            if scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) =>
        {
            format!("{scheme}://[REDACTED]")
        }
        _ => "[REDACTED]".to_string(),
    }
}

/// Configuration for retry middleware
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RetryConfig {
    /// Maximum number of retries (0 = no retries)
    pub max_retries: u32,
    /// Initial backoff duration in milliseconds
    pub initial_backoff_ms: u64,
    /// Backoff multiplier for exponential backoff
    pub backoff_multiplier: f64,
    /// Maximum backoff duration in milliseconds
    pub max_backoff_ms: u64,
    /// HTTP status codes that should trigger a retry
    pub retry_status_codes: Vec<u16>,
}

impl RetryConfig {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::max_retries`].
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Set [`Self::initial_backoff_ms`].
    pub fn with_initial_backoff_ms(mut self, initial_backoff_ms: u64) -> Self {
        self.initial_backoff_ms = initial_backoff_ms;
        self
    }

    /// Set [`Self::backoff_multiplier`].
    pub fn with_backoff_multiplier(mut self, backoff_multiplier: f64) -> Self {
        self.backoff_multiplier = backoff_multiplier;
        self
    }

    /// Set [`Self::max_backoff_ms`].
    pub fn with_max_backoff_ms(mut self, max_backoff_ms: u64) -> Self {
        self.max_backoff_ms = max_backoff_ms;
        self
    }

    /// Set [`Self::retry_status_codes`].
    pub fn with_retry_status_codes(mut self, retry_status_codes: Vec<u16>) -> Self {
        self.retry_status_codes = retry_status_codes;
        self
    }
}

impl RetryConfig {
    /// Wait in milliseconds before the retry with index `retry_index` (0 for
    /// the first retry): `initial_backoff_ms * backoff_multiplier ^ retry_index`,
    /// capped at `max_backoff_ms`. An overflow gives the cap.
    fn backoff_ms(&self, retry_index: u32) -> u64 {
        let backoff =
            self.initial_backoff_ms as f64 * self.backoff_multiplier.powf(retry_index as f64);
        // `as u64` saturates, and a NaN gives 0.
        (backoff as u64).min(self.max_backoff_ms)
    }
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            initial_backoff_ms: 100,
            backoff_multiplier: 2.0,
            max_backoff_ms: 10000,
            retry_status_codes: vec![429, 500, 502, 503, 504],
        }
    }
}

/// Middleware that automatically retries failed requests
#[derive(Debug, Clone)]
pub struct RetryMiddleware {
    config: RetryConfig,
}

impl RetryMiddleware {
    /// Creates a retry middleware with the given configuration.
    ///
    /// The middleware calls the next step again when the response status is in
    /// `retry_status_codes`, or after a connection or timeout error, up to
    /// `max_retries` times. It sends a `POST` or `PATCH` request only once,
    /// because a second one can change the server state again (#603). The wait grows by
    /// `backoff_multiplier` each time, capped at `max_backoff_ms`.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::client::{RetryConfig, RetryMiddleware};
    ///
    /// let config = RetryConfig::new().with_max_retries(1);
    /// let _middleware = RetryMiddleware::new(config);
    /// ```
    pub fn new(config: RetryConfig) -> Self {
        Self { config }
    }

    #[cfg(test)]
    fn should_retry(&self, status: u16) -> bool {
        self.config.retry_status_codes.contains(&status)
    }

    #[cfg(test)]
    fn calculate_backoff(&self, retry_index: u32) -> u64 {
        self.config.backoff_ms(retry_index)
    }
}

/// Returns `true` for an error that a second attempt can fix: a connection
/// or a timeout error. A bad request or a bad response stays bad (#603).
fn is_transient(error: &HttpError) -> bool {
    matches!(
        error.category(),
        HttpErrorCategory::Connection | HttpErrorCategory::Timeout
    )
}

impl Default for RetryMiddleware {
    fn default() -> Self {
        Self::new(RetryConfig::default())
    }
}

impl Middleware for RetryMiddleware {
    fn handle(&self, request: ExtractedRequest, next: Next) -> MiddlewareFuture {
        let config = self.config.clone();
        let next = next.clone();

        Box::pin(async move {
            let mut attempt = 0;
            let max_retries = if is_retry_safe(request.method) {
                config.max_retries
            } else {
                0
            };

            loop {
                // Clone request for retry
                let req = request.clone();
                let result = next(req).await;

                match &result {
                    Ok(response) => {
                        let should_retry =
                            config.retry_status_codes.contains(&response.status_code);

                        if should_retry && attempt < max_retries {
                            attempt += 1;
                            let backoff = config.backoff_ms(attempt - 1);

                            tracing::warn!(
                                status = response.status_code,
                                attempt = attempt,
                                backoff_ms = backoff,
                                "Retrying request"
                            );

                            tokio::time::sleep(std::time::Duration::from_millis(backoff)).await;
                            continue;
                        }
                        return result;
                    }
                    Err(e) if attempt < max_retries && is_transient(e) => {
                        attempt += 1;
                        let backoff = config.backoff_ms(attempt - 1);

                        tracing::warn!(
                            attempt = attempt,
                            backoff_ms = backoff,
                            "Retrying request after error"
                        );

                        tokio::time::sleep(std::time::Duration::from_millis(backoff)).await;
                        continue;
                    }
                    Err(_) => return result,
                }
            }
        })
    }

    fn name(&self) -> &'static str {
        "RetryMiddleware"
    }
}

/// Middleware that adds authentication headers
///
/// It adds its credential to each request that goes through its [`MiddlewareChain`]. It does
/// not check the scheme, the host or the port of the URL, and the `base_url` of the client does
/// not limit them.
///
/// Do not send an absolute URL that comes from an untrusted source, for example a next-page
/// link or a `Location` header from a server response. The credential goes to that host. Over
/// `http`, it goes without encryption. Compare the scheme, host and port with the expected ones
/// first, or use a chain without this middleware.
///
/// The same is true without this middleware: the auth and the headers of a request go to the
/// absolute URL that the caller gives.
#[derive(Clone)]
pub struct AuthMiddleware {
    /// Authorization header value
    header_value: String,
}

/// The header value prints as `[REDACTED]`.
impl std::fmt::Debug for AuthMiddleware {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthMiddleware")
            .field("header_value", &crate::redact::REDACTED)
            .finish()
    }
}

impl AuthMiddleware {
    /// Create a new bearer token auth middleware
    pub fn bearer(token: impl Into<String>) -> Self {
        Self {
            header_value: format!("Bearer {}", token.into()),
        }
    }

    /// Create a new basic auth middleware
    pub fn basic(username: impl AsRef<str>, password: impl AsRef<str>) -> Self {
        use base64::Engine;
        let credentials = format!("{}:{}", username.as_ref(), password.as_ref());
        let encoded = base64::engine::general_purpose::STANDARD.encode(credentials);
        Self {
            header_value: format!("Basic {}", encoded),
        }
    }

    /// Create a custom auth middleware
    pub fn custom(header_value: impl Into<String>) -> Self {
        Self {
            header_value: header_value.into(),
        }
    }
}

impl Middleware for AuthMiddleware {
    fn handle(&self, mut request: ExtractedRequest, next: Next) -> MiddlewareFuture {
        let header_value = self.header_value.clone();

        Box::pin(async move {
            // This header replaces any credential that the request already has.
            request
                .headers
                .retain(|(name, _)| !name.eq_ignore_ascii_case("authorization"));
            request.auth = ExtractedAuth::None;
            request
                .headers
                .push(("authorization".to_string(), header_value));
            next(request).await
        })
    }

    fn name(&self) -> &'static str {
        "AuthMiddleware"
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_middleware_chain() {
        let chain = MiddlewareChain::new()
            .with(LoggingMiddleware)
            .with(RetryMiddleware::default());

        assert_eq!(chain.len(), 2);
        assert!(!chain.is_empty());

        let names = chain.names();
        assert_eq!(names, vec!["LoggingMiddleware", "RetryMiddleware"]);
    }

    #[test]
    fn test_retry_config() {
        let config = RetryConfig::default();
        assert_eq!(config.max_retries, 3);
        assert_eq!(config.initial_backoff_ms, 100);

        let middleware = RetryMiddleware::new(config.clone());
        assert!(middleware.should_retry(429));
        assert!(middleware.should_retry(503));
        assert!(!middleware.should_retry(200));
        assert!(!middleware.should_retry(404));
    }

    #[test]
    fn test_retry_backoff() {
        let middleware = RetryMiddleware::default();

        assert_eq!(middleware.calculate_backoff(0), 100);
        assert_eq!(middleware.calculate_backoff(1), 200);
        assert_eq!(middleware.calculate_backoff(2), 400);
        assert_eq!(middleware.calculate_backoff(10), 10000); // Capped at max
    }

    #[test]
    fn test_auth_middleware_bearer() {
        let auth = AuthMiddleware::bearer("my-token");
        assert_eq!(auth.header_value, "Bearer my-token");
    }

    #[test]
    fn test_auth_middleware_basic() {
        let auth = AuthMiddleware::basic("user", "pass");
        assert!(auth.header_value.starts_with("Basic "));
    }
}
