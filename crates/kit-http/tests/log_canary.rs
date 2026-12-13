//! `LoggingMiddleware`, `RetryMiddleware` and the retries of `HttpClient` do not log the text of an error, which can
//! hold the reply of the server or the URL.
//!
//! This is a standalone test binary with one test, so that no other test of the process can
//! turn a callsite off before the subscriber is there.

use std::fmt::Debug;
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kit_http::client::config::RetryConfig;
use kit_http::client::error::HttpErrorCategory;
use kit_http::client::middleware::{LoggingMiddleware, Middleware, Next};
use kit_http::client::request::ExtractedRequest;
use kit_http::client::{HttpClient, HttpClientConfig, HttpError};
use kit_http::client::{RetryConfig as MiddlewareRetryConfig, RetryMiddleware};
use kit_http::http::Request;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

const CANARY: &str = "canary-9f3c";

/// Keeps each field of each event as text.
#[derive(Default, Clone)]
struct Capture(Arc<Mutex<Vec<String>>>);

impl Visit for Capture {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        let line = format!("{}={value:?}", field.name());
        self.0.lock().unwrap().push(line);
    }
}

impl Subscriber for Capture {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        // The crates below kit-http have their own events.
        metadata.target().starts_with("kit_http")
    }
    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
        attrs.record(&mut self.clone());
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, values: &Record<'_>) {
        values.record(&mut self.clone());
    }
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        event.record(&mut self.clone());
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

#[tokio::test(flavor = "current_thread")]
async fn the_events_hold_the_category_and_the_status_of_an_error() {
    let capture = Capture::default();
    let _default = tracing::subscriber::set_default(capture.clone());

    let request = || {
        let url = format!("https://user:{CANARY}@h.example/a/{{token}}?key={CANARY}#{CANARY}");
        ExtractedRequest::from(Request::get(url).path_param("token", CANARY))
    };
    let errors: [fn() -> HttpError; 2] = [
        || HttpError::Status {
            code: 503,
            message: CANARY.into(),
        },
        || HttpError::Timeout(CANARY.into()),
    ];
    for error in errors {
        let next: Next = Arc::new(move |_| Box::pin(async move { Err(error()) }));
        let result = LoggingMiddleware.handle(request(), next).await;
        assert!(result.unwrap_err().to_string().contains(CANARY));
    }

    // The system accepts the connection, and no one answers, so the client tries two times.
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!(
        "http://{}/a/{{token}}?key={CANARY}",
        silent.local_addr().unwrap()
    );
    let retry = RetryConfig::new()
        .with_max_retries(1)
        .with_initial_delay(Duration::from_millis(1));
    let config = HttpClientConfig::new()
        .timeout(Duration::from_millis(100))
        .retry(retry);
    let client = HttpClient::new(config).unwrap();
    let result = client
        .send(Request::get(url).path_param("token", CANARY))
        .await;
    let error = result.unwrap_err();
    assert_eq!(error.category(), HttpErrorCategory::Timeout, "{error:?}");
    assert!(!format!("{error:?} {error}").contains(CANARY), "{error:?}");

    // The server says two times that it is not ready, and quotes the request.
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", server.local_addr().unwrap());
    let url = format!("{origin}/a/{{token}}?key={CANARY}");
    let replies = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = server.accept().unwrap();
            let _ = stream.read(&mut [0; 4096]).unwrap();
            let length = CANARY.len();
            let head = format!("HTTP/1.1 502 {CANARY}\r\nx-note: {CANARY}");
            let reply =
                format!("{head}\r\ncontent-length: {length}\r\nconnection: close\r\n\r\n{CANARY}");
            stream.write_all(reply.as_bytes()).unwrap();
        }
    });
    let retry = RetryConfig::new()
        .with_max_retries(1)
        .with_initial_delay(Duration::from_millis(1));
    let client = HttpClient::new(HttpClientConfig::new().retry(retry)).unwrap();
    let response = client
        .send(Request::get(url).path_param("token", CANARY))
        .await
        .unwrap();
    assert_eq!(response.status_code, 502);
    // The response knows the real URL, but its `Debug` output does not show it.
    assert!(response.final_url.contains(&format!("/a/{CANARY}")));
    let text = format!("{response:?}");
    assert!(text.contains("final_url: \"[REDACTED]\""), "{text}");
    assert!(!text.contains(CANARY), "{text}");
    replies.join().unwrap();

    // The middleware tries again after a status and after an error.
    let config = MiddlewareRetryConfig::new()
        .with_max_retries(1)
        .with_initial_backoff_ms(1);
    let retry = RetryMiddleware::new(config);
    let next: Next = Arc::new(move |_| {
        let response = response.clone();
        Box::pin(async move { Ok(response) })
    });
    assert_eq!(
        retry.handle(request(), next).await.unwrap().status_code,
        502
    );
    let next: Next = Arc::new(|_| Box::pin(async { Err(HttpError::Timeout(CANARY.into())) }));
    assert!(retry.handle(request(), next).await.is_err());

    let lines = capture.0.lock().unwrap().clone();
    for expected in [
        "url=https://h.example/a/[REDACTED]",
        "error=Response",
        "status=503",
        "error=Timeout",
        "message=retrying request after error",
        "category=Timeout",
        "retry=1",
        "message=retrying request",
        "status=502",
        "message=Retrying request",
        "message=Retrying request after error",
    ] {
        assert!(lines.iter().any(|line| line == expected), "{lines:#?}");
    }
    assert!(
        !lines.iter().any(|line| line.contains(CANARY)),
        "{lines:#?}"
    );
}
