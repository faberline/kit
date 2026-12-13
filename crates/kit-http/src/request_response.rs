//! Schema-driven request, response and cookie records.
//!
//! These types are plain data. `Cookie` and `Response` have a validating
//! constructor. The
//! [`crate::http`] module holds the richer wire types.

use serde::{Deserialize, Serialize};

/// A cookie record with a validating constructor.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Cookie {
    /// Cookie name. Validated non-empty at construction.
    pub name: String,
    /// Cookie value. Opaque to the framework.
    pub value: String,
    /// URL path prefix the cookie applies to (`Set-Cookie; Path=...`).
    #[serde(default)]
    pub path: Option<String>,
    /// Domain scope (`Set-Cookie; Domain=...`).
    #[serde(default)]
    pub domain: Option<String>,
    /// True -> `Set-Cookie; Secure`. Transmission only over HTTPS.
    pub secure: bool,
    /// True -> `Set-Cookie; HttpOnly`. Inaccessible to JavaScript.
    pub http_only: bool,
    /// Lifetime in seconds. None -> session cookie.
    #[serde(default)]
    pub max_age: Option<i64>,
}

/// Prints all fields. The value prints as `[REDACTED]`.
impl std::fmt::Debug for Cookie {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cookie")
            .field("name", &self.name)
            .field("value", &crate::redact::REDACTED)
            .field("path", &self.path)
            .field("domain", &self.domain)
            .field("secure", &self.secure)
            .field("http_only", &self.http_only)
            .field("max_age", &self.max_age)
            .finish()
    }
}

impl Cookie {
    /// Creates the value from its fields. Returns `Err(String)` when
    /// a validation rule fails.
    pub fn new(
        name: String,
        value: String,
        path: Option<String>,
        domain: Option<String>,
        secure: bool,
        http_only: bool,
        max_age: Option<i64>,
    ) -> Result<Self, String> {
        if name.is_empty() {
            return Err("cookie name must not be empty".to_string());
        }
        Ok(Self {
            name,
            value,
            path,
            domain,
            secure,
            http_only,
            max_age,
        })
    }
}

/// A request record. Its constructor checks nothing and always returns `Ok`.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Request {
    /// HTTP method (GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS).
    pub method: String,
    /// URL path of the request (no query string).
    pub path: String,
    /// Parsed query string. Multi-value params join by comma.
    #[serde(default)]
    pub query_params: Option<std::collections::HashMap<String, String>>,
    /// Request headers, lowercase-keyed by convention.
    #[serde(default)]
    pub headers: Option<std::collections::HashMap<String, String>>,
    /// Parsed from the `Cookie` header.
    #[serde(default)]
    pub cookies: Option<Vec<Cookie>>,
    /// Raw body bytes. Handler deserializes into a payload model.
    #[serde(default)]
    pub body: Option<Vec<u8>>,
    /// URL path captures populated by the router (e.g. `/users/{id}`).
    #[serde(default)]
    pub path_params: Option<std::collections::HashMap<String, String>>,
}

/// Prints all fields. The body prints as its size. Cookie values, the values of the query and
/// of the path parameters, and the value of each header that is not a plain one such as
/// `Content-Type` print as `[REDACTED]`. A segment of the path that is the value of a path
/// parameter does too, and the whole path when a value is in another place of it.
impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let path = match &self.path_params {
            Some(params) => crate::redact::path_without(&self.path, params.values()),
            None => crate::redact::url(&self.path),
        };
        f.debug_struct("Request")
            .field("method", &self.method)
            .field("path", &path)
            .field(
                "query_params",
                &self.query_params.as_ref().map(crate::redact::Params::of),
            )
            .field(
                "headers",
                &self.headers.as_ref().map(|h| {
                    crate::redact::Headers::of(h.iter().map(|(k, v)| (k.as_str(), v.as_str())))
                }),
            )
            .field("cookies", &self.cookies)
            .field(
                "body",
                &self.body.as_deref().map(crate::redact::Size::bytes),
            )
            .field(
                "path_params",
                &self.path_params.as_ref().map(crate::redact::Params::of),
            )
            .finish()
    }
}

impl Request {
    /// Creates the value from its fields. It checks nothing and always
    /// returns `Ok`.
    pub fn new(
        method: String,
        path: String,
        query_params: std::collections::HashMap<String, String>,
        headers: std::collections::HashMap<String, String>,
        cookies: Vec<crate::request_response::Cookie>,
        body: Vec<u8>,
        path_params: std::collections::HashMap<String, String>,
    ) -> Result<Self, String> {
        Ok(Self {
            method,
            path,
            query_params: Some(query_params),
            headers: Some(headers),
            cookies: Some(cookies),
            body: Some(body),
            path_params: Some(path_params),
        })
    }
}

/// A response record with a validating constructor.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Response {
    /// HTTP status code. Validated at construction.
    pub status_code: u16,
    /// Response body bytes. Handlers set this via JSONResponse / HTMLResponse / PlainTextResponse wrappers (future slice).
    #[serde(default)]
    pub body: Option<Vec<u8>>,
    /// Response headers, lowercase-keyed by convention.
    #[serde(default)]
    pub headers: Option<std::collections::HashMap<String, String>>,
    /// Emitted as multiple `Set-Cookie` headers.
    #[serde(default)]
    pub cookies: Option<Vec<Cookie>>,
    /// Content-Type header value (e.g. `application/json`, `text/html`).
    pub media_type: String,
}

/// Prints all fields. The body prints as its size. Cookie values and the value of each header
/// that is not a plain one such as `Content-Type` print as `[REDACTED]`.
impl std::fmt::Debug for Response {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Response")
            .field("status_code", &self.status_code)
            .field(
                "body",
                &self.body.as_deref().map(crate::redact::Size::bytes),
            )
            .field(
                "headers",
                &self.headers.as_ref().map(|h| {
                    crate::redact::Headers::of(h.iter().map(|(k, v)| (k.as_str(), v.as_str())))
                }),
            )
            .field("cookies", &self.cookies)
            .field("media_type", &self.media_type)
            .finish()
    }
}

impl Response {
    /// Creates the value from its fields. Returns `Err(String)` when
    /// a validation rule fails.
    pub fn new(
        status_code: u16,
        body: Vec<u8>,
        headers: std::collections::HashMap<String, String>,
        cookies: Vec<crate::request_response::Cookie>,
        media_type: String,
    ) -> Result<Self, String> {
        if !((100..=599).contains(&(status_code as i64))) {
            return Err("status_code must be in [100, 599]".to_string());
        }
        Ok(Self {
            status_code,
            body: Some(body),
            headers: Some(headers),
            cookies: Some(cookies),
            media_type,
        })
    }
}
