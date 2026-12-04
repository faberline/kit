//! Root public surface check for kit-http. Fails to compile if a public item is removed or renamed.

use kit_http::client::{
    AuthMiddleware, HttpClient, HttpClientConfig, HttpError, HttpMethod, HttpProtocolPolicy,
    HttpResponse, HttpStatus, LoggingMiddleware, MiddlewareChain, Next, RequestBuilder,
    RetryConfig, RetryMiddleware,
};
#[allow(unused_imports)]
use kit_http::client::{
    HttpRequestLike, HttpResponseLike, HttpResult, Middleware, MiddlewareFuture, MiddlewareResult,
};
use kit_http::protocol::ProtocolLimits;

fn takes<T>() {}

#[test]
fn kit_http_root_modules_exist() {
    #[allow(unused_imports)]
    use kit_http::{
        app as _, client as _, health as _, host as _, http as _, http_exception as _,
        protocol as _, request_response as _,
    };
}

#[test]
fn kit_http_client_reexports_exist() {
    takes::<HttpClient>();
    takes::<HttpClientConfig>();
    takes::<HttpProtocolPolicy>();
    takes::<HttpError>();
    takes::<HttpMethod>();
    takes::<RequestBuilder>();
    takes::<HttpResponse>();
    takes::<HttpStatus>();
    takes::<AuthMiddleware>();
    takes::<LoggingMiddleware>();
    takes::<MiddlewareChain>();
    takes::<Next>();
    takes::<RetryConfig>();
    takes::<RetryMiddleware>();
    takes::<HttpResult<()>>();
}

#[test]
fn kit_http_client_config_defaults() {
    let c = HttpClientConfig::new();
    assert_eq!(c.max_redirects, 10);
    assert!(c.follow_redirects);
}

#[test]
fn kit_http_protocol_limits_defaults() {
    let l = ProtocolLimits::default();
    assert_eq!(l.max_body_bytes, 16 * 1024 * 1024);
    assert_eq!(l.max_header_bytes, 64 * 1024);
}
