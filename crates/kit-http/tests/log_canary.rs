//! `LoggingMiddleware` does not log the text of an error, which can hold the reply of the server.
//!
//! This is a standalone test binary with one test, so that no other test of the process can
//! turn a callsite off before the subscriber is there.

use std::fmt::Debug;
use std::sync::{Arc, Mutex};

use kit_http::client::middleware::{LoggingMiddleware, Middleware, Next};
use kit_http::client::request::ExtractedRequest;
use kit_http::client::HttpError;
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
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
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
async fn the_logging_middleware_logs_the_category_and_the_status_of_an_error() {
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

    let lines = capture.0.lock().unwrap().clone();
    for expected in ["error=Response", "status=503", "error=Timeout"] {
        assert!(lines.iter().any(|line| line == expected), "{lines:#?}");
    }
    assert!(
        !lines.iter().any(|line| line.contains(CANARY)),
        "{lines:#?}"
    );
}
