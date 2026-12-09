//! The data records are `#[non_exhaustive]`. Code outside the crate builds
//! them with a constructor and sets each other public field with a setter.

use std::collections::HashMap;

use kit_http::app::{
    App, CORSMiddleware, Middleware, Parameter, ParameterKind, StaticFiles, StreamingResponse,
};
use kit_http::client::request::{ExtractedAuth, ExtractedBody, ExtractedRequest};
use kit_http::host::HostCapabilities;
use kit_http::http::{Cookie, HttpMethod, MultipartField, Request, Response};

use kit_http::protocol::{BodyMode, HttpProtocol, NativeRequestHead, NativeResponseHead};

fn map(key: &str, value: &str) -> HashMap<String, String> {
    HashMap::from([(key.to_string(), value.to_string())])
}

#[test]
fn host_capabilities_set_every_field() {
    assert_eq!(HostCapabilities::new(), HostCapabilities::default());
    let caps = HostCapabilities::new()
        .with_native_dispatch(false)
        .with_asgi_compatibility(true)
        .with_http1(false)
        .with_http2(false)
        .with_long_lived_connections(false);
    assert!(!caps.native_dispatch);
    assert!(caps.asgi_compatibility);
    assert!(!caps.http1);
    assert!(!caps.http2);
    assert!(!caps.long_lived_connections);
}

#[test]
fn native_heads_set_every_field() {
    let request = NativeRequestHead::new(HttpProtocol::Http2, "GET", "/a")
        .with_query_string("q=1")
        .with_headers(map("x", "1"));
    assert_eq!(request.protocol, HttpProtocol::Http2);
    assert_eq!(request.query_string.as_deref(), Some("q=1"));
    assert_eq!(request.headers, map("x", "1"));

    let response = NativeResponseHead::new(200)
        .with_headers(map("y", "2"))
        .with_body_mode(BodyMode::Streaming);
    assert_eq!(response.status_code, 200);
    assert_eq!(response.headers, map("y", "2"));
    assert_eq!(response.body_mode, BodyMode::Streaming);
}

#[test]
fn app_records_set_every_field() {
    let middleware = Middleware::new("gzip").with_options(map("level", "6"));
    assert_eq!(middleware.name, "gzip");
    assert_eq!(middleware.options, map("level", "6"));
    assert!(Middleware::new("m").options.is_empty());

    assert_eq!(CORSMiddleware::new(), CORSMiddleware::default());
    let cors = CORSMiddleware::new()
        .with_allow_origins(vec!["*".into()])
        .with_allow_methods(vec!["GET".into()])
        .with_allow_headers(vec!["x-a".into()])
        .with_allow_credentials(true);
    assert_eq!(cors.allow_origins, vec!["*".to_string()]);
    assert_eq!(cors.allow_methods, vec!["GET".to_string()]);
    assert_eq!(cors.allow_headers, vec!["x-a".to_string()]);
    assert!(cors.allow_credentials);

    assert_eq!(StaticFiles::new(), StaticFiles::default());
    let mount = StaticFiles::new().with_directory("public").with_html(true);
    assert_eq!(mount.directory.as_deref(), Some("public"));
    assert!(mount.html);

    let parameter = Parameter::new(ParameterKind::Header);
    assert_eq!(parameter.kind, ParameterKind::Header);
    assert!(parameter.alias.is_none() && !parameter.required);
    let parameter = parameter.with_alias("x-token").with_required(true);
    assert_eq!(parameter.alias.as_deref(), Some("x-token"));
    assert!(parameter.required);

    let stream = StreamingResponse::new(206);
    assert_eq!(stream.status_code, 206);
    assert!(stream.media_type.is_none() && stream.headers.is_empty());
    let stream = stream
        .with_media_type("text/event-stream")
        .with_headers(map("cache-control", "no-cache"));
    assert_eq!(stream.media_type.as_deref(), Some("text/event-stream"));
    assert_eq!(stream.headers, map("cache-control", "no-cache"));

    let app = App::new(HashMap::new())
        .with_middleware(vec![middleware.clone()])
        .with_mounts(vec![mount.clone()]);
    assert_eq!(app.middleware, vec![middleware]);
    assert_eq!(app.mounts, vec![mount]);
}

#[test]
fn http_records_set_every_field() {
    let field = MultipartField::new("file", b"data".to_vec());
    assert_eq!(field.name, "file");
    assert_eq!(field.data, b"data".to_vec());
    assert!(field.filename.is_none() && field.mime_type.is_none());
    let field = field.with_filename("a.txt").with_mime_type("text/plain");
    assert_eq!(field.filename.as_deref(), Some("a.txt"));
    assert_eq!(field.mime_type.as_deref(), Some("text/plain"));

    let request = Request::get("/users/7").path_param("id", "7");
    assert_eq!(request.path_params, map("id", "7"));

    let response = Response::new(201)
        .with_header("Content-Type", "application/json")
        .with_body(b"{}".to_vec())
        .with_cookies(vec![Cookie::new("s", "v")])
        .with_media_type("application/json")
        .with_latency_ms(12)
        .with_final_url("https://api.test/x")
        .with_version("HTTP/2.0");
    assert_eq!(response.content_type(), Some("application/json"));
    assert_eq!(response.body, b"{}".to_vec());
    assert_eq!(response.cookies.len(), 1);
    assert_eq!(response.media_type, "application/json");
    assert_eq!(response.latency_ms, 12);
    assert_eq!(response.final_url, "https://api.test/x");
    assert_eq!(response.version, "HTTP/2.0");
}

#[test]
fn extracted_request_sets_every_field() {
    let fresh = ExtractedRequest::new(HttpMethod::Get, "/a");
    assert_eq!(fresh.method, HttpMethod::Get);
    assert_eq!(fresh.url, "/a");
    assert!(fresh.headers.is_empty() && fresh.query_params.is_empty());
    assert!(matches!(fresh.body, ExtractedBody::None));
    assert!(matches!(fresh.auth, ExtractedAuth::None));
    assert!(fresh.timeout_ms.is_none());

    let request = fresh
        .with_headers(vec![("x".into(), "1".into())])
        .with_query_params(vec![("q".into(), "2".into())])
        .with_body(ExtractedBody::Json(serde_json::json!({"a": 1})))
        .with_auth(ExtractedAuth::Bearer("t".into()))
        .with_timeout_ms(9);
    assert_eq!(request.headers, vec![("x".to_string(), "1".to_string())]);
    assert_eq!(
        request.query_params,
        vec![("q".to_string(), "2".to_string())]
    );
    assert!(matches!(request.body, ExtractedBody::Json(_)));
    assert!(matches!(request.auth, ExtractedAuth::Bearer(ref t) if t == "t"));
    assert_eq!(request.timeout_ms, Some(9));
}
