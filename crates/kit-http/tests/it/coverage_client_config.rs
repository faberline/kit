use std::time::Duration;

use kit_http::client::config::{
    BackoffStrategy, HttpClientConfig, HttpProtocolPolicy, RetryConfig,
};

fn ms(v: u64) -> Duration {
    Duration::from_millis(v)
}

fn secs(v: u64) -> Duration {
    Duration::from_secs(v)
}

fn retry_with(backoff: BackoffStrategy) -> RetryConfig {
    RetryConfig::new()
        .with_initial_delay(ms(100))
        .with_max_delay(secs(5))
        .with_backoff(backoff)
}

#[test]
fn config_builder_base_url_sets_field() {
    let cfg = HttpClientConfig::new().base_url("https://api.test");
    assert_eq!(cfg.base_url.as_deref(), Some("https://api.test"));
}

#[test]
fn config_builder_timeout_sets_field() {
    let cfg = HttpClientConfig::new().timeout(secs(7));
    assert_eq!(cfg.timeout, secs(7));
}

#[test]
fn config_builder_timeout_secs_sets_field() {
    let cfg = HttpClientConfig::new().timeout_secs(1.5);
    assert_eq!(cfg.timeout, ms(1500));
}

#[test]
fn config_builder_connect_timeout_sets_field() {
    let cfg = HttpClientConfig::new().connect_timeout(secs(3));
    assert_eq!(cfg.connect_timeout, secs(3));
}

#[test]
fn config_builder_connect_timeout_secs_sets_field() {
    let cfg = HttpClientConfig::new().connect_timeout_secs(0.25);
    assert_eq!(cfg.connect_timeout, ms(250));
}

#[test]
fn config_builder_read_timeout_sets_field() {
    let cfg = HttpClientConfig::new().read_timeout(secs(2));
    assert_eq!(cfg.read_timeout, Some(secs(2)));
}

#[test]
fn config_builder_pool_max_idle_per_host_sets_field() {
    let cfg = HttpClientConfig::new().pool_max_idle_per_host(4);
    assert_eq!(cfg.pool_max_idle_per_host, 4);
}

#[test]
fn config_builder_pool_idle_timeout_sets_field() {
    let cfg = HttpClientConfig::new().pool_idle_timeout(secs(5));
    assert_eq!(cfg.pool_idle_timeout, secs(5));
}

#[test]
fn config_builder_follow_redirects_sets_field() {
    let cfg = HttpClientConfig::new().follow_redirects(false);
    assert!(!cfg.follow_redirects);
}

#[test]
fn config_builder_max_redirects_sets_field() {
    let cfg = HttpClientConfig::new().max_redirects(3);
    assert_eq!(cfg.max_redirects, 3);
}

#[test]
fn config_builder_user_agent_sets_field() {
    let cfg = HttpClientConfig::new().user_agent("ua/1");
    assert_eq!(cfg.user_agent, "ua/1");
}

#[test]
fn config_builder_danger_accept_invalid_certs_sets_field() {
    let cfg = HttpClientConfig::new().danger_accept_invalid_certs(true);
    assert!(cfg.danger_accept_invalid_certs);
}

#[test]
fn config_builder_gzip_sets_field() {
    let cfg = HttpClientConfig::new().gzip(false);
    assert!(!cfg.gzip);
}

#[test]
fn config_builder_brotli_sets_field() {
    let cfg = HttpClientConfig::new().brotli(false);
    assert!(!cfg.brotli);
}

#[test]
fn config_builder_protocol_policy_sets_field() {
    let cfg = HttpClientConfig::new().protocol_policy(HttpProtocolPolicy::RequireHttp2);
    assert_eq!(cfg.protocol_policy, HttpProtocolPolicy::RequireHttp2);
}

#[test]
fn config_builder_retry_sets_field() {
    let cfg = HttpClientConfig::new().retry(RetryConfig::default());
    assert_eq!(cfg.retry.map(|r| r.max_retries), Some(3));
}

#[test]
fn config_builder_require_http2_then_auto_http_protocol_sets_field() {
    let cfg = HttpClientConfig::new().require_http2();
    assert_eq!(cfg.protocol_policy, HttpProtocolPolicy::RequireHttp2);
    let cfg = cfg.auto_http_protocol();
    assert_eq!(cfg.protocol_policy, HttpProtocolPolicy::Auto);
}

#[test]
fn config_default_values_are_documented() {
    let cfg = HttpClientConfig::default();
    assert_eq!(cfg.timeout, secs(30));
    assert_eq!(cfg.connect_timeout, secs(10));
    assert!(cfg.read_timeout.is_none());
    assert!(cfg.follow_redirects);
    assert!(cfg.user_agent.starts_with("kit-http/"));
    assert!(cfg.retry.is_none());
}

#[test]
fn retry_config_default_values() {
    let cfg = RetryConfig::default();
    assert_eq!(cfg.max_retries, 3);
    assert_eq!(cfg.initial_delay, ms(100));
    assert_eq!(cfg.max_delay, secs(5));
    assert_eq!(cfg.backoff, BackoffStrategy::Exponential);
    assert_eq!(cfg.retry_on_status, vec![500, 502, 503, 504, 429]);
    assert!(cfg.retry_on_timeout);
    assert!(cfg.retry_on_connection_error);
}

#[test]
fn retry_delay_for_retry_after_wins_over_backoff() {
    let cfg = retry_with(BackoffStrategy::Exponential);
    assert_eq!(cfg.delay_for(0, Some(secs(2))), secs(2));
}

#[test]
fn retry_delay_for_retry_after_is_capped_at_max_delay() {
    let cfg = retry_with(BackoffStrategy::Exponential);
    assert_eq!(cfg.delay_for(0, Some(secs(60))), secs(5));
}

#[test]
fn retry_delay_for_without_retry_after_uses_exponential_backoff() {
    let cfg = retry_with(BackoffStrategy::Exponential);
    assert_eq!(cfg.delay_for(0, None), ms(100));
    assert_eq!(cfg.delay_for(2, None), ms(400));
}

#[test]
fn retry_delay_for_constant_backoff_is_flat() {
    let cfg = retry_with(BackoffStrategy::Constant);
    assert_eq!(cfg.delay_for(0, None), ms(100));
    assert_eq!(cfg.delay_for(4, None), ms(100));
}

#[test]
fn retry_delay_for_linear_grows_by_attempt() {
    let cfg = retry_with(BackoffStrategy::Linear);
    assert_eq!(cfg.delay_for(0, None), ms(100));
    assert_eq!(cfg.delay_for(3, None), ms(400));
}

#[test]
fn backoff_constant_is_base_and_capped_by_max() {
    let base = ms(100);
    assert_eq!(BackoffStrategy::Constant.delay(base, 5, secs(10)), ms(100));
    assert_eq!(BackoffStrategy::Constant.delay(base, 5, ms(50)), ms(50));
}

#[test]
fn backoff_linear_is_base_times_attempt_plus_one() {
    let base = ms(100);
    let max = secs(10);
    assert_eq!(BackoffStrategy::Linear.delay(base, 0, max), ms(100));
    assert_eq!(BackoffStrategy::Linear.delay(base, 3, max), ms(400));
}

#[test]
fn backoff_linear_is_capped_by_max() {
    assert_eq!(BackoffStrategy::Linear.delay(ms(100), 3, ms(200)), ms(200));
}

#[test]
fn backoff_exponential_is_base_times_two_pow_attempt() {
    let base = ms(100);
    let max = secs(10);
    assert_eq!(BackoffStrategy::Exponential.delay(base, 0, max), ms(100));
    assert_eq!(BackoffStrategy::Exponential.delay(base, 1, max), ms(200));
    assert_eq!(BackoffStrategy::Exponential.delay(base, 2, max), ms(400));
    assert_eq!(BackoffStrategy::Exponential.delay(base, 10, max), max);
}

#[test]
fn backoff_exponential_saturates_for_huge_attempt() {
    let base = ms(100);
    let max = secs(10);
    assert_eq!(BackoffStrategy::Exponential.delay(base, 40, max), max);
}

// #580: `timeout_secs` and `connect_timeout_secs` must not panic on a bad value.
#[test]
fn config_timeout_secs_clamp_bad_values() {
    for (secs, expected) in [
        (-1.0, Duration::ZERO),
        (f64::NAN, Duration::ZERO),
        (f64::INFINITY, Duration::MAX),
        (1e300, Duration::MAX),
    ] {
        let cfg = HttpClientConfig::new()
            .timeout_secs(secs)
            .connect_timeout_secs(secs);
        assert_eq!(cfg.timeout, expected, "timeout_secs({secs})");
        assert_eq!(
            cfg.connect_timeout, expected,
            "connect_timeout_secs({secs})"
        );
    }
}

#[test]
fn backoff_delay_saturates_on_duration_overflow() {
    let max = Duration::MAX;
    assert_eq!(BackoffStrategy::Linear.delay(max, 1, max), max);
    assert_eq!(BackoffStrategy::Exponential.delay(max, 3, max), max);
    assert_eq!(
        BackoffStrategy::Exponential.delay(max, 40, secs(5)),
        secs(5)
    );
}
