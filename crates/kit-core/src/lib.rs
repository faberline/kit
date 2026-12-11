//! Small shared error, error-sanitizing and HTTP scalar types.
//!
//! `kit-http` uses the HTTP types. The other kit crates have their own error types and do not
//! use [`KitError`].

#![deny(missing_docs)]

pub mod error;
pub mod error_utils;
pub mod http;
pub mod utils;

pub use error::{KitError, Result};
pub use error_utils::{categorize_error, sanitize_error, sanitize_error_message, ErrorCategory};
pub use http::{HttpMethod, HttpRequestLike, HttpResponseLike, HttpStatus};
