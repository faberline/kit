//! A Rust HTTP client and a route and OpenAPI model.
//!
//! This crate holds the app and route metadata, the request and response
//! types, the protocol model, the host configuration and the async HTTP
//! client (`client`).

#![deny(missing_docs)]

pub mod app;
pub mod health;
pub mod host;
pub mod http_exception;
pub mod protocol;
pub mod request_response;

// Hand-written: unified HTTP wire-level types (Request/Response/Cookie/...)
// shared by the server and client sides. See `http/mod.rs` for the rationale.
pub mod http;

// Hand-written: client-side HTTP toolkit.
pub mod client;

mod redact;
