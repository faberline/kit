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
    assert_eq!(url_for_log("/v1/items?token=s#f"), "/v1/items");
    assert_eq!(url_for_log("/v1/items"), "/v1/items");
}

#[test]
fn url_for_log_drops_user_info_when_the_url_does_not_parse() {
    use kit_http::client::middleware::url_for_log;
    assert_eq!(
        url_for_log("http://user:secret@host:99999/x?k=v"),
        "http://host:99999/x"
    );
    assert_eq!(
        url_for_log("http://user:secret@host:99999"),
        "http://host:99999"
    );
    assert_eq!(url_for_log("http://a@b@bad host/x"), "http://bad host/x");
    assert_eq!(url_for_log("not a url?k=v"), "not a url");
    for (secret_url, shown) in [
        ("https://user:abc/def@api.test/v1", "https://api.test/v1"),
        ("https://user:p#ss@api.test/v1", "https://api.test/v1"),
        ("https://user:p?ss@api.test/v1", "https://api.test/v1"),
    ] {
        let out = url_for_log(secret_url);
        assert_eq!(out, shown);
        assert!(!out.contains("user"));
    }
}

#[test]
fn url_for_log_never_takes_the_host_from_the_path_query_or_fragment() {
    use kit_http::client::middleware::url_for_log;
    // The URL does not parse (space in the host).
    for (input, shown) in [
        (
            "http://bad host/cb?password=hunter@2xSECRET",
            "http://bad host/cb",
        ),
        (
            "http://bad host/x?email=alice@corp.example/p",
            "http://bad host/x",
        ),
        ("http://bad host/cb#frag@2xSECRET", "http://bad host/cb"),
        ("http://bad host?token=a@b", "http://bad host"),
        ("http://bad host", "http://bad host"),
        ("http://bad host/@user/repo", "http://bad host/@user/repo"),
        ("http://bad host/a/@user?k=v@w", "http://bad host/a/@user"),
        ("http://u:p@bad host/cb?x=y@z", "http://bad host/cb"),
    ] {
        assert_eq!(url_for_log(input), shown, "{input}");
    }
    // The URL parses.
    for (input, shown) in [
        ("http://host/cb?password=hunter@2xSECRET", "http://host/cb"),
        ("http://host/cb#frag@2xSECRET", "http://host/cb"),
        ("http://host/@user/repo", "http://host/@user/repo"),
        ("http://u:p@host/@user/repo?a=b@c", "http://host/@user/repo"),
    ] {
        assert_eq!(url_for_log(input), shown, "{input}");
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
