//! Unified HTTP request type.
//!
//! Used on both the server side (router fills `path_params`, handler reads
//! `headers`/`body`/`cookies`) and the client side (builder methods produce a
//! `Request` that the client transport serializes onto the wire).
//!
//! On the server side `auth` / `timeout` carry the default `Auth::None` and
//! `None`; on the client side `path_params` is the empty map. Sharing one
//! struct keeps the FastAPI-like "Request 兩向使用" surface and lets
//! middleware operate on the same shape regardless of direction.

use super::auth::Auth;
use super::body::{MultipartField, RequestBody};
use super::cookie::Cookie;
use kit_core::http::HttpMethod;
use serde::Serialize;
use std::collections::HashMap;
use std::time::Duration;

use crate::client::error::{HttpError, HttpResult};

/// An HTTP request, for the server side and for the client side.
///
/// Build one with a constructor such as [`Request::get`] and the chained
/// methods. The methods only fill the fields. They do not send anything.
///
/// # Examples
///
/// ```
/// use kit_http::http::{Request, RequestBody};
/// use kit_http::http::HttpMethod;
///
/// let request = Request::post("https://example.test/items")
///     .query("page", "2")
///     .bearer_auth("token")
///     .json_value(serde_json::json!({"name": "pen"}));
/// assert_eq!(request.method, HttpMethod::Post);
/// assert_eq!(request.query_params["page"], "2");
/// assert_eq!(request.headers["Content-Type"], "application/json");
/// assert!(matches!(request.body, RequestBody::Json(_)));
/// ```
#[derive(Clone)]
#[non_exhaustive]
pub struct Request {
    /// HTTP method.
    pub method: HttpMethod,
    /// Absolute URL on the client side, path-only on the server side.
    pub url: String,
    /// Request headers. Names keep the case the caller gave.
    pub headers: HashMap<String, String>,
    /// Query parameters, one value for each name.
    pub query_params: HashMap<String, String>,
    /// Cookies of the request.
    pub cookies: Vec<Cookie>,
    /// Request body.
    pub body: RequestBody,
    /// Populated by the router on the server side. On the client side each value goes into the
    /// URL, see [`Request::path_param`].
    pub path_params: HashMap<String, String>,
    /// Client-side only; ignored on the server side.
    pub auth: Auth,
    /// Per-request timeout override (client-side).
    pub timeout: Option<Duration>,
}

/// Prints all fields. The body prints as its kind and its size. Cookie values, the
/// authentication secret, the values of the query and of the path parameters, the user info and
/// fragment of the URL, and the value of each header that is not a plain one such as
/// `Content-Type` print as `[REDACTED]`. A path that a router matched prints without the values of
/// its parameters.
impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // On the client side the URL has `{name}`, not the value.
        let is_filled = |name: &str| !self.url.contains(&format!("{{{name}}}"));
        let values = self.path_params.iter().filter(|(name, _)| is_filled(name));
        let url = crate::redact::path_without(&self.url, values.map(|(_, value)| value));
        f.debug_struct("Request")
            .field("method", &self.method)
            .field("url", &url)
            .field(
                "headers",
                &crate::redact::Headers::of(
                    self.headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
                ),
            )
            .field(
                "query_params",
                &crate::redact::Params::of(&self.query_params),
            )
            .field("cookies", &self.cookies)
            .field("body", &self.body)
            .field("path_params", &crate::redact::Params::of(&self.path_params))
            .field("auth", &self.auth)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl Request {
    /// Creates a request with no headers, no query parameters, no cookies, no body, no authentication and no timeout.
    pub fn new(method: HttpMethod, url: impl Into<String>) -> Self {
        Self {
            method,
            url: url.into(),
            headers: HashMap::new(),
            query_params: HashMap::new(),
            cookies: Vec::new(),
            body: RequestBody::None,
            path_params: HashMap::new(),
            auth: Auth::None,
            timeout: None,
        }
    }

    /// Creates a `GET` request for `url`.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::http::Request;
    /// use kit_http::http::HttpMethod;
    ///
    /// let request = Request::get("https://example.test/").header("Accept", "text/html");
    /// assert_eq!(request.method, HttpMethod::Get);
    /// assert_eq!(request.url, "https://example.test/");
    /// assert_eq!(request.headers["Accept"], "text/html");
    /// ```
    pub fn get(url: impl Into<String>) -> Self {
        Self::new(HttpMethod::Get, url)
    }

    /// Creates a `POST` request for `url`.
    pub fn post(url: impl Into<String>) -> Self {
        Self::new(HttpMethod::Post, url)
    }

    /// Creates a `PUT` request for `url`.
    pub fn put(url: impl Into<String>) -> Self {
        Self::new(HttpMethod::Put, url)
    }

    /// Creates a `PATCH` request for `url`.
    pub fn patch(url: impl Into<String>) -> Self {
        Self::new(HttpMethod::Patch, url)
    }

    /// Creates a `DELETE` request for `url`.
    pub fn delete(url: impl Into<String>) -> Self {
        Self::new(HttpMethod::Delete, url)
    }

    /// Creates a `HEAD` request for `url`.
    pub fn head(url: impl Into<String>) -> Self {
        Self::new(HttpMethod::Head, url)
    }

    /// Creates an `OPTIONS` request for `url`.
    pub fn options(url: impl Into<String>) -> Self {
        Self::new(HttpMethod::Options, url)
    }

    /// Sets one header. An existing header with the same name is replaced. The
    /// name check ignores case, so the request never holds two headers that
    /// differ only in case.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.set_header(name.into(), value.into());
        self
    }

    /// Removes each header whose name matches `name` in any case, then adds the pair.
    fn set_header(&mut self, name: String, value: String) {
        self.headers
            .retain(|key, _| !key.eq_ignore_ascii_case(&name));
        self.headers.insert(name, value);
    }

    /// Adds one path parameter. An existing parameter with the same name is replaced.
    ///
    /// The client puts the value in the place of `{name}` in the URL. It percent-encodes the
    /// value, so a `/` or a `?` in it does not change the path. The client returns
    /// [`HttpError::InvalidRequest`] when the URL has no `{name}`, or when the value is empty,
    /// `.` or `..`, because such a value gives another path.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::client::request::ExtractedRequest;
    /// use kit_http::http::Request;
    ///
    /// let request = Request::get("/users/{id}/posts").path_param("id", "a/b c");
    /// assert_eq!(ExtractedRequest::from(request).url, "/users/a%2Fb%20c/posts");
    /// ```
    pub fn path_param(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.path_params.insert(name.into(), value.into());
        self
    }

    /// Adds all of `headers`. Existing headers with the same name, in any case, are replaced.
    pub fn headers(mut self, headers: HashMap<String, String>) -> Self {
        for (name, value) in headers {
            self.set_header(name, value);
        }
        self
    }

    /// Sets one query parameter. An existing value for the same name is replaced.
    pub fn query(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.query_params.insert(name.into(), value.into());
        self
    }

    /// Adds all of `params` as query parameters. Existing values for the same names are replaced.
    pub fn query_params(mut self, params: HashMap<String, String>) -> Self {
        self.query_params.extend(params);
        self
    }

    /// Adds a cookie.
    pub fn cookie(mut self, cookie: Cookie) -> Self {
        self.cookies.push(cookie);
        self
    }

    /// Sets the body to the JSON form of `body` and sets `Content-Type` to `application/json`. It replaces a `Content-Type` header of any case.
    ///
    /// # Errors
    ///
    /// Returns [`HttpError::Json`] when `body` cannot be serialized.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::http::{Request, RequestBody};
    ///
    /// let request = Request::post("/items").json(&vec![1, 2]).unwrap();
    /// match request.body {
    ///     RequestBody::Json(value) => assert_eq!(value, serde_json::json!([1, 2])),
    ///     _ => panic!("expected a JSON body"),
    /// }
    /// ```
    pub fn json<T: Serialize>(mut self, body: &T) -> HttpResult<Self> {
        let value = serde_json::to_value(body)
            .map_err(|e| HttpError::Json(format!("Failed to serialize JSON: {}", e)))?;
        self.body = RequestBody::Json(value);
        self.set_header("Content-Type".to_string(), "application/json".to_string());
        Ok(self)
    }

    /// Sets the body to a JSON value and sets `Content-Type` to `application/json`. It replaces a `Content-Type` header of any case.
    pub fn json_value(mut self, body: serde_json::Value) -> Self {
        self.body = RequestBody::Json(body);
        self.set_header("Content-Type".to_string(), "application/json".to_string());
        self
    }

    /// Sets the body to URL-encoded form pairs and sets `Content-Type` to `application/x-www-form-urlencoded`.
    pub fn form(mut self, data: HashMap<String, String>) -> Self {
        self.body = RequestBody::Form(data);
        self.set_header(
            "Content-Type".to_string(),
            "application/x-www-form-urlencoded".to_string(),
        );
        self
    }

    /// Sets the body to multipart fields. This method does not set `Content-Type`.
    pub fn multipart(mut self, fields: Vec<MultipartField>) -> Self {
        self.body = RequestBody::Multipart(fields);
        self
    }

    /// Sets the body to raw bytes. This method does not set `Content-Type`.
    pub fn bytes(mut self, data: Vec<u8>) -> Self {
        self.body = RequestBody::Bytes(data);
        self
    }

    /// Sets the body to plain text and sets `Content-Type` to `text/plain`.
    pub fn text(mut self, data: impl Into<String>) -> Self {
        self.body = RequestBody::Text(data.into());
        self.set_header("Content-Type".to_string(), "text/plain".to_string());
        self
    }

    /// Sets HTTP Basic authentication. The client side uses it.
    pub fn basic_auth(mut self, username: impl Into<String>, password: impl Into<String>) -> Self {
        self.auth = Auth::Basic {
            username: username.into(),
            password: password.into(),
        };
        self
    }

    /// Sets Bearer authentication with `token`. The client side uses it.
    pub fn bearer_auth(mut self, token: impl Into<String>) -> Self {
        self.auth = Auth::Bearer(token.into());
        self
    }

    /// Sets the timeout for this request.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Sets the timeout for this request, in seconds.
    ///
    /// A negative value or NaN gives a zero timeout. A value that is too
    /// large for a [`Duration`] gives [`Duration::MAX`]. The method does not
    /// panic.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use kit_http::http::Request;
    ///
    /// let request = Request::get("/").timeout_secs(1.5);
    /// assert_eq!(request.timeout, Some(Duration::from_millis(1500)));
    /// ```
    pub fn timeout_secs(mut self, secs: f64) -> Self {
        self.timeout = Some(super::duration_from_secs(secs));
        self
    }
}
