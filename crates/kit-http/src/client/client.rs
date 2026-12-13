//! HTTP client with connection pooling and async operations.
//!
//! Accepts the unified `kit_http::http::Request` and returns
//! `kit_http::http::Response`. Internally, requests are converted to
//! `ExtractedRequest` for the middleware/reqwest path.

use super::address::{is_blocked_address, literal_address, PublicOnlyResolver};
use super::config::{HttpClientConfig, HttpProtocolPolicy};
use super::error::{transport_error, HttpError, HttpErrorCategory, HttpResult};
use super::request::{check_cookie, is_retry_safe, ExtractedRequest};
use super::response::from_reqwest_limited;
use crate::http::{HttpMethod, Request, Response};
use bytes::Bytes;
use futures::Stream;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// High-performance async HTTP client with connection pooling.
#[derive(Clone)]
pub struct HttpClient {
    inner: Arc<HttpClientInner>,
}

struct HttpClientInner {
    client: reqwest::Client,
    config: HttpClientConfig,
}

/// A redirect policy that follows at most `max` hops and only to the same
/// origin (scheme, host and port). reqwest removes only `Authorization`,
/// `Cookie` and the proxy headers on a cross-host hop; a custom secret header
/// such as `x-api-key` would go to the new host. A hop to another origin, or
/// from `https` to `http`, is not followed: the caller gets the 3xx response
/// (#600).
fn same_origin_redirects(max: usize) -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() > max {
            return attempt.error("too many redirects");
        }
        let same_origin = attempt
            .previous()
            .last()
            .is_some_and(|prev| prev.origin() == attempt.url().origin());
        if same_origin {
            attempt.follow()
        } else {
            attempt.stop()
        }
    })
}

/// The longest idle time the pool uses. A longer value would overflow an
/// `Instant` inside the pool and panic a runtime task.
const MAX_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(60 * 60 * 24 * 365);

impl HttpClient {
    /// Creates a client from `config`.
    ///
    /// The client is cheap to clone. Clones share one connection pool.
    ///
    /// # Errors
    ///
    /// Returns an [`HttpError`] when the underlying transport cannot be built, for
    /// example with an invalid TLS setup.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::client::{HttpClient, HttpClientConfig};
    ///
    /// let config = HttpClientConfig::new().base_url("https://api.example.test");
    /// let client = HttpClient::new(config).unwrap();
    /// assert_eq!(client.base_url(), Some("https://api.example.test"));
    /// ```
    pub fn new(config: HttpClientConfig) -> HttpResult<Self> {
        let mut builder = reqwest::Client::builder()
            .timeout(config.timeout)
            .connect_timeout(config.connect_timeout)
            .pool_max_idle_per_host(config.pool_max_idle_per_host)
            .pool_idle_timeout(config.pool_idle_timeout.min(MAX_POOL_IDLE_TIMEOUT))
            .user_agent(&config.user_agent);

        if config.follow_redirects {
            builder = builder.redirect(same_origin_redirects(config.max_redirects));
        } else {
            builder = builder.redirect(reqwest::redirect::Policy::none());
        }

        builder = builder.gzip(config.gzip).brotli(config.brotli);

        if let Some(read_timeout) = config.read_timeout {
            builder = builder.read_timeout(read_timeout);
        }

        if config.danger_accept_invalid_certs {
            builder = builder.danger_accept_invalid_certs(true);
        }
        if config.danger_accept_invalid_hostnames {
            builder = builder.danger_accept_invalid_hostnames(true);
        }

        if config.protocol_policy == HttpProtocolPolicy::RequireHttp2 {
            builder = builder.http2_prior_knowledge();
        }

        if config.block_private_addresses {
            builder = builder
                .dns_resolver(Arc::new(PublicOnlyResolver))
                .no_proxy();
        }

        let client = builder.build().map_err(transport_error)?;

        Ok(Self {
            inner: Arc::new(HttpClientInner { client, config }),
        })
    }

    /// Creates a client with the default [`HttpClientConfig`].
    ///
    /// # Errors
    ///
    /// Returns an [`HttpError`] when the underlying transport cannot be built.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::client::HttpClient;
    ///
    /// let client = HttpClient::default_client().unwrap();
    /// assert_eq!(client.base_url(), None);
    /// ```
    pub fn default_client() -> HttpResult<Self> {
        Self::new(HttpClientConfig::default())
    }

    /// Returns the base URL of the client, or `None` when none is set.
    pub fn base_url(&self) -> Option<&str> {
        self.inner.config.base_url.as_deref()
    }

    /// Execute a pre-extracted request. Internal entry point used by
    /// middleware-aware paths.
    pub async fn execute(&self, request: ExtractedRequest) -> HttpResult<Response> {
        let start = Instant::now();
        let mut retries_done: u32 = 0;

        loop {
            let reqwest_builder =
                request.build_reqwest(&self.inner.client, self.inner.config.base_url.as_deref())?;

            // An error while the body arrives is retried as an error of the send is.
            let received = match self.send_reqwest(reqwest_builder).await {
                Ok(response) => {
                    let latency_ms = start.elapsed().as_millis() as u64;
                    from_reqwest_limited(
                        response,
                        latency_ms,
                        self.inner.config.max_body_bytes,
                        self.inner.config.truncate_body,
                    )
                    .await
                }
                Err(err) => Err(err),
            };
            let mut response = match received {
                Ok(response) => response,
                Err(err) => match self.error_retry_delay(&err, &request, retries_done) {
                    Some(delay) => {
                        // Computed outside of the event, so that the same code runs with and
                        // without a subscriber.
                        let (category, retry) = (err.category(), retries_done + 1);
                        let delay_ms = delay.as_millis() as u64;
                        tracing::warn!(
                            category = ?category,
                            retry,
                            delay_ms,
                            "retrying request after error"
                        );
                        tokio::time::sleep(delay).await;
                        retries_done += 1;
                        continue;
                    }
                    None => return Err(err),
                },
            };
            response.hide_url = request.has_path_values();

            if let Some(cfg) = &self.inner.config.retry {
                if cfg.retry_on_status.contains(&response.status_code)
                    && retries_done < cfg.max_retries
                    && is_retry_safe(request.method)
                {
                    let delay = cfg.delay_for(retries_done, retry_after(&response));
                    let (retry, delay_ms) = (retries_done + 1, delay.as_millis() as u64);
                    tracing::warn!(
                        status = response.status_code,
                        retry,
                        delay_ms,
                        "retrying request"
                    );
                    tokio::time::sleep(delay).await;
                    retries_done += 1;
                    continue;
                }
            }

            return Ok(response);
        }
    }

    /// Returns the delay before a retry of `request` after the transport
    /// error `err`, or `None` when the client must not retry. The client
    /// retries a timeout when `retry_on_timeout` is set and a connection error
    /// when `retry_on_connection_error` is set, only for a retry-safe method
    /// and only `max_retries` times.
    fn error_retry_delay(
        &self,
        err: &HttpError,
        request: &ExtractedRequest,
        retries_done: u32,
    ) -> Option<Duration> {
        let cfg = self.inner.config.retry.as_ref()?;
        let enabled = match err.category() {
            HttpErrorCategory::Timeout => cfg.retry_on_timeout,
            HttpErrorCategory::Connection => cfg.retry_on_connection_error,
            _ => false,
        };
        (enabled && retries_done < cfg.max_retries && is_retry_safe(request.method))
            .then(|| cfg.delay_for(retries_done, None))
    }

    /// Execute the unified request shape. Preferred entry point.
    ///
    /// # Errors
    ///
    /// Returns [`HttpError::InvalidRequest`] for a cookie with a bad name or
    /// value (see [`check_cookie`]), before the request is sent.
    pub async fn send(&self, request: Request) -> HttpResult<Response> {
        request.cookies.iter().try_for_each(check_cookie)?;
        self.execute(request.into()).await
    }

    /// Back-compat alias for `send` — older callers used this name when the
    /// builder was a separate type.
    pub async fn execute_builder(&self, request: Request) -> HttpResult<Response> {
        self.send(request).await
    }

    /// Execute a streaming request and return a stream of bytes (SSE,
    /// chunked transfer, etc.).
    ///
    /// The stream itself has no size limit: the caller bounds what it keeps.
    /// For a non-2xx status, the error body is read up to
    /// `HttpClientConfig::max_body_bytes`. A longer body gives the message
    /// `response body exceeds limit of N bytes` in `HttpError::Status`.
    ///
    /// A read timeout during the body gives `HttpError::Timeout` as an item of
    /// the stream, so `is_timeout()` is true. Another error during the body
    /// gives `HttpError::Network`.
    pub async fn execute_stream(
        &self,
        request: ExtractedRequest,
    ) -> HttpResult<Pin<Box<dyn Stream<Item = Result<Bytes, HttpError>> + Send>>> {
        let reqwest_builder =
            request.build_reqwest(&self.inner.client, self.inner.config.base_url.as_deref())?;

        let response = self.send_reqwest(reqwest_builder).await?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let error_text =
                match from_reqwest_limited(response, 0, self.inner.config.max_body_bytes, false)
                    .await
                {
                    Ok(body) => String::from_utf8_lossy(&body.body).into_owned(),
                    Err(HttpError::ResponseError(limit)) => limit,
                    Err(_) => "Unknown error".to_string(),
                };
            return Err(HttpError::Status {
                code: status,
                message: error_text,
            });
        }

        let stream = response.bytes_stream();
        Ok(Box::pin(futures::StreamExt::map(
            stream,
            |result: Result<Bytes, reqwest::Error>| {
                result.map_err(|e: reqwest::Error| {
                    let e = e.without_url();
                    if e.is_timeout() {
                        HttpError::Timeout(e.to_string())
                    } else {
                        HttpError::Network(e.to_string())
                    }
                })
            },
        )))
    }

    /// Streaming variant taking the unified request shape.
    pub async fn send_stream(
        &self,
        request: Request,
    ) -> HttpResult<Pin<Box<dyn Stream<Item = Result<Bytes, HttpError>> + Send>>> {
        request.cookies.iter().try_for_each(check_cookie)?;
        self.execute_stream(request.into()).await
    }

    /// Back-compat alias for `send_stream`.
    pub async fn execute_builder_stream(
        &self,
        request: Request,
    ) -> HttpResult<Pin<Box<dyn Stream<Item = Result<Bytes, HttpError>> + Send>>> {
        self.send_stream(request).await
    }

    // --- Convenience helpers ------------------------------------------------

    /// Sends a `GET` request to `url` and returns the response.
    ///
    /// # Errors
    ///
    /// Returns an [`HttpError`] as [`HttpClient::send`] does.
    pub async fn get(&self, url: &str) -> HttpResult<Response> {
        self.send(Request::get(url)).await
    }

    /// Sends a `POST` request to `url` with `body` as JSON.
    ///
    /// # Errors
    ///
    /// Returns an [`HttpError`] as [`HttpClient::send`] does.
    pub async fn post(&self, url: &str, body: serde_json::Value) -> HttpResult<Response> {
        self.send(Request::post(url).json_value(body)).await
    }

    /// Sends a `PUT` request to `url` with `body` as JSON.
    ///
    /// # Errors
    ///
    /// Returns an [`HttpError`] as [`HttpClient::send`] does.
    pub async fn put(&self, url: &str, body: serde_json::Value) -> HttpResult<Response> {
        self.send(Request::put(url).json_value(body)).await
    }

    /// Sends a `PATCH` request to `url` with `body` as JSON.
    ///
    /// # Errors
    ///
    /// Returns an [`HttpError`] as [`HttpClient::send`] does.
    pub async fn patch(&self, url: &str, body: serde_json::Value) -> HttpResult<Response> {
        self.send(Request::patch(url).json_value(body)).await
    }

    /// Sends a `DELETE` request to `url` and returns the response.
    ///
    /// # Errors
    ///
    /// Returns an [`HttpError`] as [`HttpClient::send`] does.
    pub async fn delete(&self, url: &str) -> HttpResult<Response> {
        self.send(Request::delete(url)).await
    }

    /// Sends a `HEAD` request to `url` and returns the response.
    ///
    /// # Errors
    ///
    /// Returns an [`HttpError`] as [`HttpClient::send`] does.
    pub async fn head(&self, url: &str) -> HttpResult<Response> {
        self.send(Request::head(url)).await
    }

    /// Sends an `OPTIONS` request to `url` and returns the response.
    ///
    /// # Errors
    ///
    /// Returns an [`HttpError`] as [`HttpClient::send`] does.
    pub async fn options(&self, url: &str) -> HttpResult<Response> {
        self.send(Request::options(url)).await
    }

    /// Creates a [`Request`] for `method` and `url`. The client does not send it.
    ///
    /// Pass the request to [`HttpClient::send`] to send it.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::client::HttpClient;
    /// use kit_http::http::HttpMethod;
    ///
    /// let client = HttpClient::default_client().unwrap();
    /// let request = client.request(HttpMethod::Get, "/items").header("Accept", "text/plain");
    /// assert_eq!(request.method, HttpMethod::Get);
    /// assert_eq!(request.url, "/items");
    /// ```
    pub fn request(&self, method: HttpMethod, url: &str) -> Request {
        Request::new(method, url)
    }

    async fn send_reqwest(
        &self,
        request: reqwest::RequestBuilder,
    ) -> HttpResult<reqwest::Response> {
        let request = request.build().map_err(transport_error)?;
        if self.inner.config.block_private_addresses {
            if let Some(ip) = literal_address(request.url()).filter(|ip| is_blocked_address(*ip)) {
                return Err(HttpError::InvalidRequest(format!(
                    "address not allowed: {ip}"
                )));
            }
        }
        self.inner.client.execute(request).await.map_err(|err| {
            if self.inner.config.protocol_policy == HttpProtocolPolicy::RequireHttp2 {
                HttpError::Connection(format!(
                    "HTTP/2 required by HttpProtocolPolicy::RequireHttp2; request could not negotiate or complete HTTP/2: {}",
                    err.without_url()
                ))
            } else {
                transport_error(err)
            }
        })
    }
}

impl std::fmt::Debug for HttpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpClient")
            .field(
                "base_url",
                &self
                    .inner
                    .config
                    .base_url
                    .as_deref()
                    .map(crate::redact::url),
            )
            .field("timeout", &self.inner.config.timeout)
            .finish()
    }
}

/// Parse a `Retry-After` header given as whole seconds. Only 429 and 503
/// responses are read; HTTP dates and invalid values give `None`.
fn retry_after(response: &Response) -> Option<Duration> {
    if response.status_code != 429 && response.status_code != 503 {
        return None;
    }
    let value = response
        .headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("retry-after"))
        .map(|(_, value)| value)?;
    let secs: u64 = value.trim().parse().ok()?;
    Some(Duration::from_secs(secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_client_creation() {
        let config = HttpClientConfig::new()
            .base_url("https://api.example.com")
            .timeout_secs(30.0);

        let client = HttpClient::new(config).unwrap();
        assert_eq!(client.base_url(), Some("https://api.example.com"));
    }

    #[test]
    fn test_default_client() {
        let client = HttpClient::default_client().unwrap();
        assert!(client.base_url().is_none());
    }

    #[tokio::test]
    async fn test_request_builder() {
        let config = HttpClientConfig::new().base_url("https://httpbin.org");
        let client = HttpClient::new(config).unwrap();

        let builder = client
            .request(HttpMethod::Post, "/post")
            .header("X-Custom", "value")
            .query("foo", "bar")
            .json_value(serde_json::json!({"key": "value"}));

        assert_eq!(builder.method, HttpMethod::Post);
        assert_eq!(builder.url, "/post");
        assert!(builder.headers.contains_key("X-Custom"));
    }

    #[tokio::test]
    async fn a_request_that_cannot_be_built_is_an_error() {
        let client = HttpClient::default_client().unwrap();
        // The URL has no scheme, so reqwest cannot build the request.
        let request = client.inner.client.get("no scheme");
        let err = client.send_reqwest(request).await.unwrap_err();
        assert!(matches!(err, HttpError::Transport { .. }), "got {err:?}");
    }
}
