use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use kit_http::client::middleware::{
    AuthMiddleware, LoggingMiddleware, Middleware, MiddlewareChain, MiddlewareFuture,
    MiddlewareResult, Next, RetryConfig, RetryMiddleware,
};
use kit_http::client::request::ExtractedRequest;
use kit_http::client::HttpError;
use kit_http::http::{Request, Response};

type Headers = Arc<Mutex<Vec<(String, String)>>>;

/// Subscriber that enables every event, so the field expressions of the
/// tracing macros run.
struct EventSubscriber;

impl tracing::Subscriber for EventSubscriber {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

fn enable_events() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(EventSubscriber)
}

fn boxed<F>(future: F) -> MiddlewareFuture
where
    F: Future<Output = MiddlewareResult> + Send + 'static,
{
    Box::pin(future)
}

fn next_with<F>(f: F) -> Next
where
    F: Fn(ExtractedRequest) -> MiddlewareFuture + Send + Sync + 'static,
{
    Arc::new(f)
}

fn req() -> ExtractedRequest {
    ExtractedRequest::from(Request::get("http://127.0.0.1/x"))
}

/// Next that records the headers it receives and then fails with "stop".
fn capturing_next(seen: Headers) -> Next {
    next_with(move |r: ExtractedRequest| {
        let seen = seen.clone();
        boxed(async move {
            *seen.lock().unwrap() = r.headers;
            Err(HttpError::Network("stop".into()))
        })
    })
}

/// Next that answers call `i` with `script(i)` and counts the calls.
fn scripted_next<S>(calls: Arc<AtomicUsize>, script: S) -> Next
where
    S: Fn(usize) -> MiddlewareResult + Send + Sync + 'static,
{
    next_with(move |_r: ExtractedRequest| {
        let i = calls.fetch_add(1, Ordering::SeqCst);
        let result = script(i);
        boxed(async move { result })
    })
}

async fn headers_after(auth: AuthMiddleware) -> Vec<(String, String)> {
    let seen: Headers = Arc::new(Mutex::new(Vec::new()));
    let result = auth.handle(req(), capturing_next(seen.clone())).await;
    assert!(matches!(result, Err(HttpError::Network(ref m)) if m == "stop"));
    let headers = seen.lock().unwrap().clone();
    headers
}

fn retry_config(max_retries: u32, codes: Vec<u16>) -> RetryConfig {
    RetryConfig::new()
        .with_max_retries(max_retries)
        .with_initial_backoff_ms(1)
        .with_backoff_multiplier(1.0)
        .with_max_backoff_ms(5)
        .with_retry_status_codes(codes)
}

/// A middleware that does not override `name`.
struct Plain;

impl Middleware for Plain {
    fn handle(&self, request: ExtractedRequest, next: Next) -> MiddlewareFuture {
        next(request)
    }
}

#[test]
fn middleware_default_name_is_middleware() {
    assert_eq!(Plain.name(), "Middleware");
}

#[test]
fn chain_with_boxed_adds_middleware() {
    let chain = MiddlewareChain::new().with_boxed(Arc::new(AuthMiddleware::bearer("t")));
    assert_eq!(chain.len(), 1);
    assert!(!chain.is_empty());
    assert_eq!(chain.names(), vec!["AuthMiddleware"]);
    assert!(MiddlewareChain::new().is_empty());
}

#[tokio::test]
async fn auth_middleware_bearer_adds_authorization_header() {
    let headers = headers_after(AuthMiddleware::bearer("tok")).await;
    assert_eq!(
        headers,
        vec![("authorization".to_string(), "Bearer tok".to_string())]
    );
}

#[tokio::test]
async fn auth_middleware_basic_encodes_credentials() {
    let headers = headers_after(AuthMiddleware::basic("user", "pass")).await;
    assert_eq!(
        headers,
        vec![(
            "authorization".to_string(),
            "Basic dXNlcjpwYXNz".to_string()
        )]
    );
}

#[tokio::test]
async fn auth_middleware_custom_uses_value_as_is() {
    let headers = headers_after(AuthMiddleware::custom("Token abc")).await;
    assert_eq!(
        headers,
        vec![("authorization".to_string(), "Token abc".to_string())]
    );
}

#[test]
fn auth_middleware_name() {
    assert_eq!(AuthMiddleware::bearer("x").name(), "AuthMiddleware");
}

#[tokio::test]
async fn logging_middleware_passes_through_error() {
    let _events = enable_events();
    let next = next_with(|_r| boxed(async { Err(HttpError::Network("boom".into())) }));
    let result = LoggingMiddleware.handle(req(), next).await;
    assert!(matches!(result, Err(HttpError::Network(ref m)) if m == "boom"));
}

#[tokio::test]
async fn logging_middleware_passes_through_ok() {
    let _events = enable_events();
    let next = next_with(|_r| boxed(async { Ok(Response::new(200)) }));
    let response = LoggingMiddleware.handle(req(), next).await.unwrap();
    assert_eq!(response.status_code, 200);
}

#[test]
fn logging_middleware_name() {
    assert_eq!(LoggingMiddleware.name(), "LoggingMiddleware");
}

#[tokio::test]
async fn retry_middleware_retries_status_then_returns_response() {
    let _events = enable_events();
    let calls = Arc::new(AtomicUsize::new(0));
    let statuses = [503u16, 503, 200];
    let next = scripted_next(calls.clone(), move |i| Ok(Response::new(statuses[i])));
    let response = RetryMiddleware::new(retry_config(3, vec![503]))
        .handle(req(), next)
        .await
        .unwrap();
    assert_eq!(response.status_code, 200);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn retry_middleware_gives_up_after_max_retries() {
    let _events = enable_events();
    let calls = Arc::new(AtomicUsize::new(0));
    let next = scripted_next(calls.clone(), |_| Ok(Response::new(503)));
    let response = RetryMiddleware::new(retry_config(2, vec![503]))
        .handle(req(), next)
        .await
        .unwrap();
    assert_eq!(response.status_code, 503);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn retry_middleware_retries_errors() {
    let _events = enable_events();
    let calls = Arc::new(AtomicUsize::new(0));
    let next = scripted_next(calls.clone(), |_| Err(HttpError::Network("down".into())));
    let result = RetryMiddleware::new(retry_config(2, vec![503]))
        .handle(req(), next)
        .await;
    assert!(matches!(result, Err(HttpError::Network(ref m)) if m == "down"));
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn retry_middleware_does_not_retry_other_status() {
    let _events = enable_events();
    let calls = Arc::new(AtomicUsize::new(0));
    let next = scripted_next(calls.clone(), |_| Ok(Response::new(404)));
    let response = RetryMiddleware::new(retry_config(3, vec![503]))
        .handle(req(), next)
        .await
        .unwrap();
    assert_eq!(response.status_code, 404);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn retry_middleware_name_and_default() {
    assert_eq!(RetryMiddleware::default().name(), "RetryMiddleware");
    let config = RetryConfig::default();
    assert_eq!(config.max_retries, 3);
    assert_eq!(config.initial_backoff_ms, 100);
    assert_eq!(config.retry_status_codes, vec![429, 500, 502, 503, 504]);
}

#[tokio::test]
async fn retry_middleware_sends_a_post_once() {
    let _events = enable_events();
    let calls = Arc::new(AtomicUsize::new(0));
    let next = scripted_next(calls.clone(), |_| Ok(Response::new(503)));
    let post = ExtractedRequest::from(Request::post("http://127.0.0.1/x"));
    let response = RetryMiddleware::new(retry_config(3, vec![503]))
        .handle(post, next)
        .await
        .unwrap();
    assert_eq!(response.status_code, 503);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn retry_middleware_does_not_retry_a_bad_request() {
    let _events = enable_events();
    let calls = Arc::new(AtomicUsize::new(0));
    let next = scripted_next(calls.clone(), |_| {
        Err(HttpError::InvalidRequest("bad".into()))
    });
    let result = RetryMiddleware::new(retry_config(3, vec![503]))
        .handle(req(), next)
        .await;
    assert!(matches!(result, Err(HttpError::InvalidRequest(_))));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn url_for_log_drops_the_query_and_the_user() {
    use kit_http::client::middleware::url_for_log;
    assert_eq!(
        url_for_log("https://u:p@api.test/v1?key=s#f"),
        "https://api.test/v1"
    );
    assert_eq!(
        url_for_log("http://host/@user/repo?a=b@c#f@g"),
        "http://host/@user/repo"
    );
}

#[test]
fn url_for_log_shows_no_text_of_a_url_that_does_not_parse() {
    use kit_http::client::middleware::url_for_log;
    // Each input does not parse. Each secret must stay out of the output.
    for (input, shown, secrets) in [
        (
            "http://u:pa/ss?w@bad host/x",
            "http://[REDACTED]",
            &["u:", "pa/ss", "bad", "host", "w@"][..],
        ),
        (
            "http://u:p?a=b@bad host/x",
            "http://[REDACTED]",
            &["u:", ":p", "a=b", "bad"],
        ),
        (
            "http://u:abc/@bad host/x",
            "http://[REDACTED]",
            &["u:", "abc", "bad"],
        ),
        (
            "http://user:secret@host:99999/x?k=v",
            "http://[REDACTED]",
            &["user", "secret", "host", "99999", "k=v"],
        ),
        (
            "http://a@b@bad host/x",
            "http://[REDACTED]",
            &["a@", "bad", "/x"],
        ),
        (
            "http://bad host/cb?password=hunter@2xSECRET",
            "http://[REDACTED]",
            &["hunter", "2xSECRET", "bad", "cb"],
        ),
        (
            "http://bad host/@user/repo",
            "http://[REDACTED]",
            &["user", "repo"],
        ),
        (
            "http://bad host#frag@2xSECRET",
            "http://[REDACTED]",
            &["frag", "2xSECRET"],
        ),
        ("not a url?k=v", "[REDACTED]", &["not", "k=v"]),
        ("/v1/items?token=s#f", "[REDACTED]", &["items", "token"]),
        (
            "1http://u:p@bad host/",
            "[REDACTED]",
            &["u:p", "bad", "1http"],
        ),
        ("ht tp://u:p@bad host/", "[REDACTED]", &["u:p", "bad", "ht"]),
        ("", "[REDACTED]", &[]),
    ] {
        let out = url_for_log(input);
        assert_eq!(out, shown, "{input}");
        for secret in secrets {
            assert!(!out.contains(secret), "{input} -> {out}");
        }
    }
}

/// A middleware that adds one header, then calls the next one.
struct Tag(&'static str);

impl Middleware for Tag {
    fn handle(&self, mut request: ExtractedRequest, next: Next) -> MiddlewareFuture {
        request
            .headers
            .push(("x-tag".to_string(), self.0.to_string()));
        next(request)
    }
}

#[tokio::test]
async fn chain_execute_runs_the_first_middleware_outermost() {
    let seen: Headers = Arc::new(Mutex::new(Vec::new()));
    let chain = MiddlewareChain::new().with(Tag("a")).with(Tag("b"));
    let result = chain.execute(req(), capturing_next(seen.clone())).await;
    assert!(matches!(result, Err(HttpError::Network(ref m)) if m == "stop"));
    let tags: Vec<String> = seen
        .lock()
        .unwrap()
        .iter()
        .map(|(_, v)| v.clone())
        .collect();
    assert_eq!(tags, vec!["a", "b"]);
}

#[tokio::test]
async fn chain_execute_without_middleware_calls_the_terminal() {
    let calls = Arc::new(AtomicUsize::new(0));
    let next = scripted_next(calls.clone(), |_| Ok(Response::new(204)));
    let response = MiddlewareChain::new().execute(req(), next).await.unwrap();
    assert_eq!(response.status_code, 204);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn retry_first_wait_is_the_initial_backoff() {
    // The first wait is 20 ms. Before, it was 20 ms * 100 = 2 s.
    let config = RetryConfig::new()
        .with_max_retries(1)
        .with_initial_backoff_ms(20)
        .with_backoff_multiplier(100.0)
        .with_max_backoff_ms(10_000)
        .with_retry_status_codes(vec![503]);
    let calls = Arc::new(AtomicUsize::new(0));
    let next = scripted_next(calls.clone(), |i| {
        Ok(Response::new(if i == 0 { 503 } else { 200 }))
    });
    let start = std::time::Instant::now();
    let response = RetryMiddleware::new(config)
        .handle(req(), next)
        .await
        .unwrap();
    assert_eq!(response.status_code, 200);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(
        start.elapsed() < std::time::Duration::from_millis(1000),
        "{:?}",
        start.elapsed()
    );
}
