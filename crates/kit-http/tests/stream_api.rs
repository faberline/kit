//! The stability promise in docs/stability.md names these streaming methods and the
//! `futures` 0.3 and `bytes` 1.x types in their return type. This file fails to compile
//! when a signature changes.

use bytes::Bytes;
use futures::Stream;
use kit_http::client::{HttpClient, HttpClientConfig, HttpError, HttpResult};
use kit_http::http::Request;
use std::future::Future;
use std::pin::Pin;

type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, HttpError>> + Send>>;

fn takes_stream_future<F: Future<Output = HttpResult<ByteStream>>>(future: F) {
    drop(future);
}

#[test]
fn streaming_methods_return_a_boxed_futures_stream_of_bytes() {
    let client = HttpClient::new(HttpClientConfig::default()).unwrap();
    takes_stream_future(client.send_stream(Request::get("http://example.invalid/")));
    takes_stream_future(client.execute_builder_stream(Request::get("http://example.invalid/")));
}
