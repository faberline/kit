//! HTTP client configuration

use std::time::Duration;

/// Configuration for HTTP client
#[derive(Clone)]
#[non_exhaustive]
pub struct HttpClientConfig {
    /// Base URL for all requests (for example `https://api.example.com`)
    pub base_url: Option<String>,

    /// Total request timeout
    pub timeout: Duration,

    /// Connection timeout
    pub connect_timeout: Duration,

    /// Idle time allowed between two reads of the response, headers or body.
    /// Each successful read restarts it. It does not limit the total time;
    /// use `timeout` for that.
    pub read_timeout: Option<Duration>,

    /// Maximum idle connections per host
    pub pool_max_idle_per_host: usize,

    /// Idle connection timeout
    pub pool_idle_timeout: Duration,

    /// Whether to follow redirects. Only a redirect to the same origin (scheme,
    /// host and port) is followed; for another origin the caller gets the 3xx
    /// response.
    pub follow_redirects: bool,

    /// Maximum number of redirects to follow
    pub max_redirects: usize,

    /// Largest response body (after decompression) that the client buffers. A larger body gives `HttpError::ResponseError`.
    pub max_body_bytes: usize,

    /// When true, a body longer than `max_body_bytes` is cut at that size and the
    /// response is returned. When false (the default), it gives `HttpError::ResponseError`.
    pub truncate_body: bool,

    /// User-Agent header value. `Debug` prints it, so do not put a secret or personal data
    /// in it.
    pub user_agent: String,

    /// Whether to accept invalid certificates (for testing only)
    pub danger_accept_invalid_certs: bool,

    /// Whether to accept invalid hostnames (for testing only)
    pub danger_accept_invalid_hostnames: bool,

    /// Enable gzip compression
    pub gzip: bool,

    /// Enable brotli compression
    pub brotli: bool,

    /// HTTP protocol policy for the client transport.
    pub protocol_policy: HttpProtocolPolicy,

    /// Retry policy for 429 and 5xx responses. `None` means no retry.
    pub retry: Option<RetryConfig>,

    /// Refuse a connection to an address that is not public: loopback,
    /// private, link-local, unspecified and the other ranges of
    /// [`is_blocked_address`](crate::client::is_blocked_address). Host names
    /// go through a resolver that drops these addresses, and an IP-literal
    /// host is refused before the request is sent. The system proxy is not
    /// used, so that the client itself connects to the checked address.
    /// Default `false` (#607).
    pub block_private_addresses: bool,
}

/// Prints all fields. The user info, query values and fragment of the base URL print as
/// `[REDACTED]`.
impl std::fmt::Debug for HttpClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpClientConfig")
            .field(
                "base_url",
                &self.base_url.as_deref().map(crate::redact::url),
            )
            .field("timeout", &self.timeout)
            .field("connect_timeout", &self.connect_timeout)
            .field("read_timeout", &self.read_timeout)
            .field("pool_max_idle_per_host", &self.pool_max_idle_per_host)
            .field("pool_idle_timeout", &self.pool_idle_timeout)
            .field("follow_redirects", &self.follow_redirects)
            .field("max_redirects", &self.max_redirects)
            .field("max_body_bytes", &self.max_body_bytes)
            .field("truncate_body", &self.truncate_body)
            .field("user_agent", &self.user_agent)
            .field(
                "danger_accept_invalid_certs",
                &self.danger_accept_invalid_certs,
            )
            .field(
                "danger_accept_invalid_hostnames",
                &self.danger_accept_invalid_hostnames,
            )
            .field("gzip", &self.gzip)
            .field("brotli", &self.brotli)
            .field("protocol_policy", &self.protocol_policy)
            .field("retry", &self.retry)
            .field("block_private_addresses", &self.block_private_addresses)
            .finish()
    }
}

impl Default for HttpClientConfig {
    fn default() -> Self {
        Self {
            base_url: None,
            timeout: Duration::from_secs(30),
            connect_timeout: Duration::from_secs(10),
            read_timeout: None,
            pool_max_idle_per_host: 10,
            pool_idle_timeout: Duration::from_secs(90),
            follow_redirects: true,
            max_redirects: 10,
            max_body_bytes: crate::protocol::ProtocolLimits::default().max_body_bytes,
            truncate_body: false,
            user_agent: format!("kit-http/{}", env!("CARGO_PKG_VERSION")),
            danger_accept_invalid_certs: false,
            danger_accept_invalid_hostnames: false,
            gzip: true,
            brotli: true,
            protocol_policy: HttpProtocolPolicy::Auto,
            retry: None,
            block_private_addresses: false,
        }
    }
}

impl HttpClientConfig {
    /// Create a new config with default values
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the base URL
    ///
    /// The path of a relative request URL goes after the path of the base. A query of the base,
    /// such as `?key=...`, goes to each relative request, before the query of the request. The
    /// fragment of the base is not used. An absolute request URL gets nothing from the base.
    /// `Debug` and the errors do not show the values of the query.
    ///
    /// The base does not limit the host of a request. An absolute request URL goes to its own
    /// host, with the auth and the headers of the request. Do not send an untrusted absolute URL
    /// with a credential.
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Set the total timeout
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set the total timeout in seconds.
    ///
    /// A negative value or NaN gives a zero timeout. A value that is too
    /// large for a [`Duration`] gives [`Duration::MAX`]. The method does not
    /// panic.
    pub fn timeout_secs(mut self, secs: f64) -> Self {
        self.timeout = crate::http::duration_from_secs(secs);
        self
    }

    /// Set the connection timeout
    pub fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Set the connection timeout in seconds.
    ///
    /// A negative value or NaN gives a zero timeout. A value that is too
    /// large for a [`Duration`] gives [`Duration::MAX`]. The method does not
    /// panic.
    pub fn connect_timeout_secs(mut self, secs: f64) -> Self {
        self.connect_timeout = crate::http::duration_from_secs(secs);
        self
    }

    /// Set the idle time allowed between two reads of the response.
    ///
    /// Each successful read restarts it. It does not limit the total time;
    /// use [`HttpClientConfig::timeout`] for that.
    pub fn read_timeout(mut self, timeout: Duration) -> Self {
        self.read_timeout = Some(timeout);
        self
    }

    /// Set max idle connections per host
    pub fn pool_max_idle_per_host(mut self, max: usize) -> Self {
        self.pool_max_idle_per_host = max;
        self
    }

    /// Set idle connection timeout. A value above one year counts as one year,
    /// so `Duration::MAX` keeps idle connections for as long as the pool allows.
    pub fn pool_idle_timeout(mut self, timeout: Duration) -> Self {
        self.pool_idle_timeout = timeout;
        self
    }

    /// Set whether to refuse non-public addresses. See
    /// [`block_private_addresses`](Self#structfield.block_private_addresses).
    pub fn block_private_addresses(mut self, block: bool) -> Self {
        self.block_private_addresses = block;
        self
    }

    /// Set whether to follow redirects
    pub fn follow_redirects(mut self, follow: bool) -> Self {
        self.follow_redirects = follow;
        self
    }

    /// Set maximum redirects
    pub fn max_redirects(mut self, max: usize) -> Self {
        self.max_redirects = max;
        self
    }

    /// Set the largest response body the client buffers
    pub fn max_body_bytes(mut self, max: usize) -> Self {
        self.max_body_bytes = max;
        self
    }

    /// Cut a body that is longer than `max_body_bytes` instead of failing
    pub fn truncate_body(mut self, truncate: bool) -> Self {
        self.truncate_body = truncate;
        self
    }

    /// Set the User-Agent header. `Debug` prints the value.
    pub fn user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = user_agent.into();
        self
    }

    /// Accept invalid certificates (DANGER - testing only)
    pub fn danger_accept_invalid_certs(mut self, accept: bool) -> Self {
        self.danger_accept_invalid_certs = accept;
        self
    }

    /// Accept TLS certificates whose host name does not match (dangerous).
    pub fn danger_accept_invalid_hostnames(mut self, accept: bool) -> Self {
        self.danger_accept_invalid_hostnames = accept;
        self
    }

    /// Enable/disable gzip compression
    pub fn gzip(mut self, enabled: bool) -> Self {
        self.gzip = enabled;
        self
    }

    /// Enable/disable brotli compression
    pub fn brotli(mut self, enabled: bool) -> Self {
        self.brotli = enabled;
        self
    }

    /// Set HTTP protocol policy.
    pub fn protocol_policy(mut self, policy: HttpProtocolPolicy) -> Self {
        self.protocol_policy = policy;
        self
    }

    /// Retry responses whose status is in `retry_on_status`, and timeout or
    /// connection errors as the flags of `retry` say, with backoff. Only a
    /// retry-safe method is retried.
    pub fn retry(mut self, retry: RetryConfig) -> Self {
        self.retry = Some(retry);
        self
    }

    /// Use normal protocol negotiation. HTTPS uses ALPN when available; HTTP
    /// preserves the existing HTTP/1.1 default behavior.
    pub fn auto_http_protocol(mut self) -> Self {
        self.protocol_policy = HttpProtocolPolicy::Auto;
        self
    }

    /// Require HTTP/2 for every request. For cleartext local fixtures this uses
    /// HTTP/2 prior knowledge (h2c); for TLS transports reqwest enforces an
    /// HTTP/2-only preference.
    pub fn require_http2(mut self) -> Self {
        self.protocol_policy = HttpProtocolPolicy::RequireHttp2;
        self
    }
}

/// HTTP protocol behavior for the underlying transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HttpProtocolPolicy {
    /// Preserve reqwest defaults: HTTP/1.1 for cleartext, ALPN negotiation for
    /// HTTPS when the server supports it.
    Auto,
    /// Require HTTP/2. Requests fail instead of silently falling back to
    /// HTTP/1.1.
    RequireHttp2,
}

/// Retry configuration
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RetryConfig {
    /// Maximum number of retries
    pub max_retries: u32,

    /// Initial delay between retries
    pub initial_delay: Duration,

    /// Maximum delay between retries
    pub max_delay: Duration,

    /// Backoff strategy
    pub backoff: BackoffStrategy,

    /// HTTP status codes to retry on
    pub retry_on_status: Vec<u16>,

    /// Whether to retry a retry-safe request after a timeout error
    pub retry_on_timeout: bool,

    /// Whether to retry a retry-safe request after a connection error
    pub retry_on_connection_error: bool,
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

    /// Set [`Self::initial_delay`].
    pub fn with_initial_delay(mut self, initial_delay: Duration) -> Self {
        self.initial_delay = initial_delay;
        self
    }

    /// Set [`Self::max_delay`].
    pub fn with_max_delay(mut self, max_delay: Duration) -> Self {
        self.max_delay = max_delay;
        self
    }

    /// Set [`Self::backoff`].
    pub fn with_backoff(mut self, backoff: BackoffStrategy) -> Self {
        self.backoff = backoff;
        self
    }

    /// Set [`Self::retry_on_status`].
    pub fn with_retry_on_status(mut self, retry_on_status: Vec<u16>) -> Self {
        self.retry_on_status = retry_on_status;
        self
    }

    /// Set [`Self::retry_on_timeout`].
    pub fn with_retry_on_timeout(mut self, retry_on_timeout: bool) -> Self {
        self.retry_on_timeout = retry_on_timeout;
        self
    }

    /// Set [`Self::retry_on_connection_error`].
    pub fn with_retry_on_connection_error(mut self, retry_on_connection_error: bool) -> Self {
        self.retry_on_connection_error = retry_on_connection_error;
        self
    }
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            initial_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(5),
            backoff: BackoffStrategy::Exponential,
            retry_on_status: vec![500, 502, 503, 504, 429],
            retry_on_timeout: true,
            retry_on_connection_error: true,
        }
    }
}

impl RetryConfig {
    /// Delay before the retry with index `retry_index` (0 for the first retry).
    /// A `Retry-After` value wins over the backoff, capped at `max_delay`.
    pub fn delay_for(&self, retry_index: u32, retry_after: Option<Duration>) -> Duration {
        match retry_after {
            Some(d) => std::cmp::min(d, self.max_delay),
            None => self
                .backoff
                .delay(self.initial_delay, retry_index, self.max_delay),
        }
    }
}

/// Backoff strategy for retries
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackoffStrategy {
    /// Constant delay between retries
    Constant,
    /// Linear increase (delay * (attempt + 1))
    Linear,
    /// Exponential increase (delay * 2^attempt)
    Exponential,
}

impl BackoffStrategy {
    /// Calculate delay for given attempt number
    pub fn delay(&self, base: Duration, attempt: u32, max: Duration) -> Duration {
        let delay = match self {
            BackoffStrategy::Constant => base,
            BackoffStrategy::Linear => base.saturating_mul(attempt.saturating_add(1)),
            BackoffStrategy::Exponential => base.saturating_mul(2u32.saturating_pow(attempt)),
        };
        std::cmp::min(delay, max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = HttpClientConfig::default();
        assert_eq!(config.timeout, Duration::from_secs(30));
        assert!(config.follow_redirects);
        assert_eq!(config.max_redirects, 10);
        assert_eq!(config.max_body_bytes, 16 * 1024 * 1024);
        assert_eq!(config.protocol_policy, HttpProtocolPolicy::Auto);
    }

    #[test]
    fn test_builder_pattern() {
        let config = HttpClientConfig::new()
            .base_url("https://api.example.com")
            .timeout_secs(60.0)
            .pool_max_idle_per_host(20)
            .require_http2();

        assert_eq!(config.base_url, Some("https://api.example.com".to_string()));
        assert_eq!(config.timeout, Duration::from_secs(60));
        assert_eq!(config.pool_max_idle_per_host, 20);
        assert_eq!(config.protocol_policy, HttpProtocolPolicy::RequireHttp2);
    }

    #[test]
    fn retry_is_off_by_default() {
        assert!(HttpClientConfig::default().retry.is_none());
        assert!(HttpClientConfig::new()
            .retry(RetryConfig::default())
            .retry
            .is_some());
    }

    #[test]
    fn delay_for_uses_backoff_and_retry_after() {
        let cfg = RetryConfig {
            initial_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(5),
            backoff: BackoffStrategy::Exponential,
            ..RetryConfig::default()
        };

        assert_eq!(cfg.delay_for(0, None), Duration::from_millis(100));
        assert_eq!(cfg.delay_for(2, None), Duration::from_millis(400));
        assert_eq!(
            cfg.delay_for(0, Some(Duration::from_secs(2))),
            Duration::from_secs(2)
        );
        assert_eq!(
            cfg.delay_for(0, Some(Duration::from_secs(60))),
            Duration::from_secs(5)
        );
    }

    #[test]
    fn test_exponential_backoff() {
        let base = Duration::from_millis(100);
        let max = Duration::from_secs(10);

        assert_eq!(
            BackoffStrategy::Exponential.delay(base, 0, max),
            Duration::from_millis(100)
        );
        assert_eq!(
            BackoffStrategy::Exponential.delay(base, 1, max),
            Duration::from_millis(200)
        );
        assert_eq!(
            BackoffStrategy::Exponential.delay(base, 2, max),
            Duration::from_millis(400)
        );
        assert_eq!(BackoffStrategy::Exponential.delay(base, 10, max), max); // Capped at max
    }
}
