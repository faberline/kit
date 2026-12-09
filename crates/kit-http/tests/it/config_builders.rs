//! The config structs are `#[non_exhaustive]`. Code outside the crate builds
//! them with `new()` or `default()` and sets each public field with a setter.

use std::time::Duration;

use kit_http::client::config::{BackoffStrategy, HttpProtocolPolicy, RetryConfig};
use kit_http::client::{HttpClientConfig, RetryConfig as MiddlewareRetryConfig};
use kit_http::host::{HostConfig, KeepAliveConfig};
use kit_http::protocol::{HttpProtocol, ProtocolLimits};

#[test]
fn http_client_config_sets_every_field() {
    let retry = RetryConfig::new().with_max_retries(4);
    let config = HttpClientConfig::new()
        .base_url("https://api.test")
        .timeout(Duration::from_secs(9))
        .connect_timeout(Duration::from_secs(3))
        .read_timeout(Duration::from_secs(5))
        .pool_max_idle_per_host(7)
        .pool_idle_timeout(Duration::from_secs(11))
        .follow_redirects(false)
        .max_redirects(2)
        .max_body_bytes(1024)
        .user_agent("kit-test")
        .danger_accept_invalid_certs(true)
        .danger_accept_invalid_hostnames(true)
        .gzip(false)
        .brotli(false)
        .protocol_policy(HttpProtocolPolicy::RequireHttp2)
        .retry(retry)
        .block_private_addresses(false);

    assert_eq!(config.base_url.as_deref(), Some("https://api.test"));
    assert_eq!(config.timeout, Duration::from_secs(9));
    assert_eq!(config.connect_timeout, Duration::from_secs(3));
    assert_eq!(config.read_timeout, Some(Duration::from_secs(5)));
    assert_eq!(config.pool_max_idle_per_host, 7);
    assert_eq!(config.pool_idle_timeout, Duration::from_secs(11));
    assert!(!config.follow_redirects);
    assert_eq!(config.max_redirects, 2);
    assert_eq!(config.max_body_bytes, 1024);
    assert_eq!(config.user_agent, "kit-test");
    assert!(config.danger_accept_invalid_certs);
    assert!(config.danger_accept_invalid_hostnames);
    assert!(!config.gzip);
    assert!(!config.brotli);
    assert_eq!(config.protocol_policy, HttpProtocolPolicy::RequireHttp2);
    assert_eq!(config.retry.map(|r| r.max_retries), Some(4));
    assert!(!config.block_private_addresses);
}

#[test]
fn http_client_config_new_equals_default() {
    let a = HttpClientConfig::new();
    let b = HttpClientConfig::default();
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
}

#[test]
fn retry_config_sets_every_field() {
    let config = RetryConfig::new()
        .with_max_retries(5)
        .with_initial_delay(Duration::from_millis(20))
        .with_max_delay(Duration::from_secs(2))
        .with_backoff(BackoffStrategy::Linear)
        .with_retry_on_status(vec![503])
        .with_retry_on_timeout(false)
        .with_retry_on_connection_error(false);

    assert_eq!(config.max_retries, 5);
    assert_eq!(config.initial_delay, Duration::from_millis(20));
    assert_eq!(config.max_delay, Duration::from_secs(2));
    assert_eq!(config.backoff, BackoffStrategy::Linear);
    assert_eq!(config.retry_on_status, vec![503]);
    assert!(!config.retry_on_timeout);
    assert!(!config.retry_on_connection_error);
    assert_eq!(
        format!("{:?}", RetryConfig::new()),
        format!("{:?}", RetryConfig::default())
    );
}

#[test]
fn middleware_retry_config_sets_every_field() {
    let config = MiddlewareRetryConfig::new()
        .with_max_retries(6)
        .with_initial_backoff_ms(15)
        .with_backoff_multiplier(1.5)
        .with_max_backoff_ms(900)
        .with_retry_status_codes(vec![429, 502]);

    assert_eq!(config.max_retries, 6);
    assert_eq!(config.initial_backoff_ms, 15);
    assert_eq!(config.backoff_multiplier, 1.5);
    assert_eq!(config.max_backoff_ms, 900);
    assert_eq!(config.retry_status_codes, vec![429, 502]);
    assert_eq!(
        format!("{:?}", MiddlewareRetryConfig::new()),
        format!("{:?}", MiddlewareRetryConfig::default())
    );
}

#[test]
fn keep_alive_config_sets_every_field() {
    let config = KeepAliveConfig::new()
        .with_enabled(false)
        .with_idle_timeout_ms(1_500)
        .with_max_requests_per_connection(10);

    assert!(!config.enabled);
    assert_eq!(config.idle_timeout_ms, 1_500);
    assert_eq!(config.max_requests_per_connection, Some(10));
    assert_eq!(KeepAliveConfig::new(), KeepAliveConfig::default());
}

#[test]
fn protocol_limits_sets_every_field() {
    let limits = ProtocolLimits::new()
        .with_max_header_bytes(100)
        .with_max_body_bytes(200)
        .with_stream_window_bytes(300);

    assert_eq!(limits.max_header_bytes, 100);
    assert_eq!(limits.max_body_bytes, 200);
    assert_eq!(limits.stream_window_bytes, 300);
    assert_eq!(ProtocolLimits::new(), ProtocolLimits::default());
}

#[test]
fn host_config_sets_every_field() {
    let keep_alive = KeepAliveConfig::new().with_enabled(false);
    let limits = ProtocolLimits::new().with_max_body_bytes(64);
    let config = HostConfig::new()
        .with_bind_host("127.0.0.1")
        .with_bind_port(9000)
        .with_protocols(vec![HttpProtocol::Http1])
        .with_keep_alive(keep_alive.clone())
        .with_limits(limits.clone());

    assert_eq!(config.bind_host, "127.0.0.1");
    assert_eq!(config.bind_port, 9000);
    assert_eq!(config.protocols, vec![HttpProtocol::Http1]);
    assert_eq!(config.keep_alive, keep_alive);
    assert_eq!(config.limits, limits);
    assert_eq!(HostConfig::new(), HostConfig::default());
}
