//! `LoggingMiddleware` and the retries of `HttpClient` do not log the text of an error, which can
//! hold the reply of the server or the URL.
//!
//! This is a standalone test binary with one test, so that no other test of the process can
//! turn a callsite off before the subscriber is there.

use std::fmt::Debug;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kit_http::client::config::RetryConfig;
use kit_http::client::error::HttpErrorCategory;
use kit_http::client::middleware::{LoggingMiddleware, Middleware, Next};
use kit_http::client::request::ExtractedRequest;
use kit_http::client::{HttpClient, HttpClientConfig, HttpError};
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
        let url = format!("https://user:{CANARY}@h.example/a?key={CANARY}#{CANARY}");
        ExtractedRequest::from(Request::get(url))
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
    let url = format!("http://{}/a?key={CANARY}", silent.local_addr().unwrap());
    let retry = RetryConfig::new()
        .with_max_retries(1)
        .with_initial_delay(Duration::from_millis(1));
    let config = HttpClientConfig::new()
        .timeout(Duration::from_millis(100))
        .retry(retry);
    let client = HttpClient::new(config).unwrap();
    let result = client
        .execute(ExtractedRequest::from(Request::get(url)))
        .await;
    let error = result.unwrap_err();
    assert_eq!(error.category(), HttpErrorCategory::Timeout, "{error:?}");

    let lines = capture.0.lock().unwrap().clone();
    for expected in [
        "error=Response",
        "status=503",
        "error=Timeout",
        "message=retrying request after error",
        "category=Timeout",
        "retry=1",
    ] {
        assert!(lines.iter().any(|line| line == expected), "{lines:#?}");
    }
    assert!(
        !lines.iter().any(|line| line.contains(CANARY)),
        "{lines:#?}"
    );
}
