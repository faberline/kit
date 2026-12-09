//! Unified HTTP wire-level types shared by `httpkit`'s server and client sides.
//!
//! # Why this module exists
//!
//! Historically httpkit had three parallel HTTP shapes:
//!
//! - `kit_http::request_response::{Request, Response, Cookie}` — Python-facing,
//!   schema-driven codegen, simple primitives. Designed before kit was
//!   strong-typed; it lifted pydantic-style validators into Rust.
//! - `kit_http::client::{RequestBuilder, HttpResponse}` — rich client-side
//!   builder with enum body / auth.
//! - `kit_http::protocol::Native*Head` — internal streaming-server primitives.
//!
//! With kit being strongly-typed and capable of running Python validators
//! at native speed, the schema-driven Rust layer no longer has a job to do —
//! payload validation lives in user-written Python compiled by kit
//! (forthcoming `httpkit.BaseModel` + `Field`), so httpkit's Rust side only
//! needs one expressive wire type pair.
//!
//! This module is that pair. `request_response::*` is kept as a back-compat
//! shim for older generated request/response bindings and will be retired once
//! the kit-native dataclass/schema layer ships.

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
