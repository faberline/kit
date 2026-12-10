//! Unified HTTP wire-level types shared by the server and client sides.
//!
//! # Why this module exists
//!
//! The crate has three HTTP shapes:
//!
//! - `kit_http::request_response::{Request, Response, Cookie}`: simple
//!   records with a validating constructor. They are supported public API
//!   under the 1.0 stability promise.
//! - `kit_http::client::{RequestBuilder, HttpResponse}`: a rich client-side
//!   builder with an enum body and auth.
//! - `kit_http::protocol::Native*Head`: streaming-server primitives.
//!
//! This module holds the richer request and response pair. Use it when you
//! need headers, cookies, a typed body and auth in one type.

pub mod auth;
pub mod body;
pub mod cookie;
pub mod request;
pub mod response;

pub use auth::Auth;
pub use body::{MultipartField, RequestBody};
pub use cookie::Cookie;
pub use request::Request;
pub use response::Response;

/// Converts a timeout in seconds to a [`std::time::Duration`] without a panic.
///
/// A negative value or NaN gives [`std::time::Duration::ZERO`]. A value that is
/// too large for a `Duration` (including positive infinity) gives
/// [`std::time::Duration::MAX`].
pub(crate) fn duration_from_secs(secs: f64) -> std::time::Duration {
    std::time::Duration::try_from_secs_f64(secs).unwrap_or(if secs > 0.0 {
        std::time::Duration::MAX
    } else {
        std::time::Duration::ZERO
    })
}

// Re-export shared HTTP scalars hosted in kit-core.
pub use kit_core::http::{HttpMethod, HttpRequestLike, HttpResponseLike, HttpStatus};
