//! Client-side request adapter.
//!
//! The user-facing builder type lives in `kit_http::http` (see `Request`); this
//! module converts that shape into the middleware/reqwest-facing form
//! (`ExtractedRequest`) where header order is preserved and the body is in a
//! flat representation reqwest can consume directly.

pub use crate::http::{Auth, MultipartField, Request, RequestBody};
use crate::redact::Size;
pub use kit_core::http::HttpMethod;

use super::error::{HttpError, HttpResult};
use crate::http::Cookie;
use std::collections::HashMap;
use std::time::Duration;

/// Back-compat alias for the user-facing builder. New code should prefer
/// `kit_http::http::Request`, which IS the builder — chainable `.header`,
/// `.json`, `.bearer_auth`, ... methods live directly on it. The alias keeps
/// existing `kit_http::client::RequestBuilder` imports compiling without
/// touching agentkit / kit-qc.
pub type RequestBuilder = Request;

/// Convert the typed `HttpMethod` into reqwest's stringly method type.
fn to_reqwest_method(method: HttpMethod) -> reqwest::Method {
    // `HttpMethod` is non-exhaustive, so the name is converted, not matched.
    reqwest::Method::from_bytes(method.as_str().as_bytes())
        .expect("an HttpMethod name is a valid HTTP token")
}

/// Internal, flat request shape used between middleware and the reqwest
/// transport. Header order is preserved (Vec instead of HashMap) so
/// middlewares appending auth/tracing headers behave predictably.
#[derive(Clone)]
#[non_exhaustive]
pub struct ExtractedRequest {
    /// HTTP method.
    pub method: HttpMethod,
    /// Absolute URL, or a path that the client joins to its base URL.
    pub url: String,
    /// Headers in order. Names can repeat.
    pub headers: Vec<(String, String)>,
    /// Query parameters in order.
    pub query_params: Vec<(String, String)>,
    /// Request body.
    pub body: ExtractedBody,
    /// Authentication.
    pub auth: ExtractedAuth,
    /// Timeout in milliseconds for this request, if one is set.
    pub timeout_ms: Option<u64>,
    /// The cookies of the `Request`. The conversion joins them into the `cookie` header, so
    /// `build_reqwest` keeps them to check each one with `check_cookie`.
    cookies: Vec<Cookie>,
    /// Why a path parameter of the `Request` cannot go into the URL. `build_reqwest` returns it.
    path_error: Option<String>,
    /// The URL with the path parameters, and the same URL with `[REDACTED]` in the place of each
    /// value. It is `None` when the `Request` has no path parameter.
    path_shown: Option<(String, String)>,
}

/// Prints all fields. The body prints as its kind and its size. The authentication secret, the
/// values of the query and of the path parameters, the user info and fragment of the URL, and the
/// value of each header that is not a plain one such as `Content-Type` print as `[REDACTED]`.
impl std::fmt::Debug for ExtractedRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtractedRequest")
            .field("method", &self.method)
            .field("url", &crate::redact::url(&self.url_without_path_values()))
            .field(
                "headers",
                &crate::redact::Headers::of(
                    self.headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
                ),
            )
            .field(
                "query_params",
                &crate::redact::Params::of(self.query_params.iter().map(|(k, v)| (k, v))),
            )
            .field("body", &self.body)
            .field("auth", &self.auth)
            .field("timeout_ms", &self.timeout_ms)
            .finish()
    }
}

/// Body of an [`ExtractedRequest`]. It mirrors [`RequestBody`], with form pairs in a `Vec`.
///
/// `Debug` prints the kind and the size of the body, not its content.
#[derive(Clone)]
#[non_exhaustive]
pub enum ExtractedBody {
    /// No body.
    None,
    /// A JSON value.
    Json(serde_json::Value),
    /// URL-encoded form pairs.
    Form(Vec<(String, String)>),
    /// Multipart form fields.
    Multipart(Vec<MultipartField>),
    /// Raw bytes.
    Bytes(Vec<u8>),
    /// Plain text.
    Text(String),
}

impl std::fmt::Debug for ExtractedBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, size) = match self {
            Self::None => return f.write_str("None"),
            Self::Json(value) => ("Json", Size(value.to_string().len(), "bytes")),
            Self::Form(pairs) => ("Form", Size(pairs.len(), "fields")),
            Self::Multipart(fields) => ("Multipart", Size(fields.len(), "fields")),
            Self::Bytes(data) => ("Bytes", Size::bytes(data)),
            Self::Text(text) => ("Text", Size::bytes(text.as_bytes())),
        };
        f.debug_tuple(kind).field(&size).finish()
    }
}

/// Authentication of an [`ExtractedRequest`]. It mirrors [`Auth`].
#[derive(Clone)]
#[non_exhaustive]
pub enum ExtractedAuth {
    /// No authentication.
    None,
    /// HTTP Basic authentication.
    Basic {
        /// User name.
        username: String,
        /// Password.
        password: String,
    },
    /// Bearer token authentication. The value is the token.
    Bearer(String),
}

/// Prints the variant. The password and the token print as `[REDACTED]`.
impl std::fmt::Debug for ExtractedAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use crate::redact::REDACTED;
        match self {
            ExtractedAuth::None => f.write_str("None"),
            ExtractedAuth::Basic { username, .. } => f
                .debug_struct("Basic")
                .field("username", username)
                .field("password", &REDACTED)
                .finish(),
            ExtractedAuth::Bearer(_) => f.debug_tuple("Bearer").field(&REDACTED).finish(),
        }
    }
}

/// Returns `true` for a method that a client can send again after a failed
/// attempt: `GET`, `HEAD`, `OPTIONS`, `PUT` and `DELETE`. `POST` and `PATCH`
/// can change the server state twice, so a retry skips them (#603).
pub(crate) fn is_retry_safe(method: HttpMethod) -> bool {
    !matches!(method, HttpMethod::Post | HttpMethod::Patch)
}

/// Returns `true` for a user header that the auth or the body sets again.
/// reqwest appends headers, so the request would send the name twice.
fn is_set_again(name: &str, auth: &ExtractedAuth, body: &ExtractedBody) -> bool {
    let is_auth = name.eq_ignore_ascii_case("authorization");
    let is_type = name.eq_ignore_ascii_case("content-type");
    let has_auth = !matches!(auth, ExtractedAuth::None);
    let is_multipart = matches!(body, ExtractedBody::Multipart(_));
    (is_auth && has_auth) || (is_type && is_multipart)
}

/// Checks that a request cookie has a valid name and value (RFC 6265).
///
/// The name must be a non-empty token. The value must not hold a space, `"`,
/// `,`, `;`, `\` or a control character. A value such as `x; admin=1` would
/// otherwise add a second cookie to the `Cookie` header (#603).
///
/// # Errors
///
/// Returns [`HttpError::InvalidRequest`] that names the cookie.
///
/// # Examples
///
/// ```
/// use kit_http::client::request::check_cookie;
/// use kit_http::http::Cookie;
///
/// assert!(check_cookie(&Cookie::new("sid", "abc")).is_ok());
/// assert!(check_cookie(&Cookie::new("sid", "x; admin=1")).is_err());
/// ```
pub fn check_cookie(cookie: &Cookie) -> Result<(), HttpError> {
    let token = |b: u8| b.is_ascii_graphic() && !b"()<>@,;:\\\"/[]?={}".contains(&b);
    let octet = |b: u8| b.is_ascii_graphic() && !b"\",;\\".contains(&b);
    let value = cookie.value.as_bytes();
    let value = match value {
        [b'"', inner @ .., b'"'] => inner,
        _ => value,
    };
    if !cookie.name.is_empty() && cookie.name.bytes().all(token) && value.iter().all(|&b| octet(b))
    {
        Ok(())
    } else {
        Err(HttpError::InvalidRequest(format!(
            "cookie {:?} has a bad name or value",
            cookie.name
        )))
    }
}

/// True for a URL with the scheme `http` or `https`. The case of a scheme has no meaning.
fn is_absolute(url: &str) -> bool {
    ["http://", "https://"].iter().any(|scheme| {
        url.get(..scheme.len())
            .is_some_and(|start| start.eq_ignore_ascii_case(scheme))
    })
}

/// Splits a URL into the text before the query, the query and the fragment with its `#`.
fn split_url(url: &str) -> (&str, &str, &str) {
    let (rest, fragment) = url.split_at(url.find('#').unwrap_or(url.len()));
    let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
    (path, query, fragment)
}

/// Puts the path of `url` after the path of `base`, which loses its trailing `/`. The query of
/// `base` comes before the query of `url`. The fragment of `base` goes.
fn join_base(base: &str, url: &str) -> String {
    let (base_path, base_query, _) = split_url(base);
    let (path, query, fragment) = split_url(url);
    let mut joined = base_path.trim_end_matches('/').to_string();
    if !path.starts_with('/') {
        joined.push('/');
    }
    joined.push_str(path);
    let mut separator = '?';
    for part in [base_query, query] {
        if !part.is_empty() {
            joined.push(separator);
            joined.push_str(part);
            separator = '&';
        }
    }
    joined.push_str(fragment);
    joined
}

/// Puts each path parameter in the place of its `{name}` in `url`. The value is percent-encoded, so
/// it stays in its segment. The second value says which parameter has no valid place.
///
/// The third value is for [`ExtractedRequest::url_without_path_values`].
fn fill_path(
    mut url: String,
    params: &HashMap<String, String>,
) -> (String, Option<String>, Option<(String, String)>) {
    let mut error = None;
    let mut shown = url.clone();
    for (name, value) in params {
        let place = format!("{{{name}}}");
        if matches!(value.as_str(), "" | "." | "..") {
            error = Some(format!("path parameter {name:?} is empty, '.' or '..'"));
        } else if !url.contains(&place) {
            error = Some(format!("the URL has no {place} for the path parameter"));
        } else {
            url = url.replace(&place, &encode_segment(value));
            shown = shown.replace(&place, crate::redact::REDACTED);
        }
    }
    let shown = (url != shown).then(|| (url.clone(), shown));
    (url, error, shown)
}

/// Percent-encodes each byte that is not a letter, a digit, `-`, `.`, `_` or `~`.
fn encode_segment(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

impl From<Request> for ExtractedRequest {
    fn from(req: Request) -> Self {
        let (url, path_error, path_shown) = fill_path(req.url, &req.path_params);
        let mut headers: Vec<(String, String)> = req.headers.into_iter().collect();

        // Serialize cookies into a single Cookie header on the client side
        // (server-side handlers fill `cookies` for the dispatcher; here we
        // only emit them when the caller built them via Request::cookie).
        if !req.cookies.is_empty() {
            let joined = req
                .cookies
                .iter()
                .map(|c| format!("{}={}", c.name, c.value))
                .collect::<Vec<_>>()
                .join("; ");
            // A request has one Cookie header: join into the one the caller set.
            let is_cookie = |h: &&mut (String, String)| h.0.eq_ignore_ascii_case("cookie");
            match headers.iter_mut().find(is_cookie) {
                Some((_, value)) => *value = format!("{value}; {joined}"),
                None => headers.push(("cookie".to_string(), joined)),
            }
        }

        Self {
            method: req.method,
            url,
            headers,
            query_params: req.query_params.into_iter().collect(),
            body: match req.body {
                RequestBody::None => ExtractedBody::None,
                RequestBody::Json(v) => ExtractedBody::Json(v),
                RequestBody::Form(m) => ExtractedBody::Form(m.into_iter().collect()),
                RequestBody::Multipart(m) => ExtractedBody::Multipart(m),
                RequestBody::Bytes(b) => ExtractedBody::Bytes(b),
                RequestBody::Text(t) => ExtractedBody::Text(t),
            },
            auth: match req.auth {
                Auth::None => ExtractedAuth::None,
                Auth::Basic { username, password } => ExtractedAuth::Basic { username, password },
                Auth::Bearer(t) => ExtractedAuth::Bearer(t),
            },
            timeout_ms: req
                .timeout
                .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
            cookies: req.cookies,
            path_error,
            path_shown,
        }
    }
}

impl ExtractedRequest {
    /// Create a request with a method and a URL. It has no headers, no query
    /// parameters, no body, no authentication and no timeout.
    pub fn new(method: HttpMethod, url: impl Into<String>) -> Self {
        Self {
            method,
            url: url.into(),
            headers: Vec::new(),
            query_params: Vec::new(),
            body: ExtractedBody::None,
            auth: ExtractedAuth::None,
            timeout_ms: None,
            cookies: Vec::new(),
            path_error: None,
            path_shown: None,
        }
    }

    /// True when the URL has the value of a path parameter.
    pub(crate) fn has_path_values(&self) -> bool {
        self.path_shown.is_some()
    }

    /// The URL with `[REDACTED]` in the place of each path parameter, for a log or a `Debug`
    /// output. A path parameter can be a token. A middleware can put a text before or after the
    /// URL. After another change the place of a value is not known, so no part of the URL is shown.
    pub(crate) fn url_without_path_values(&self) -> String {
        match &self.path_shown {
            None => self.url.clone(),
            Some((filled, shown)) if self.url.contains(filled) => self.url.replace(filled, shown),
            Some(_) => crate::redact::REDACTED.to_string(),
        }
    }

    /// Set the headers, in order.
    pub fn with_headers(mut self, headers: Vec<(String, String)>) -> Self {
        self.headers = headers;
        self
    }

    /// Set the query parameters, in order.
    pub fn with_query_params(mut self, query_params: Vec<(String, String)>) -> Self {
        self.query_params = query_params;
        self
    }

    /// Set the body.
    pub fn with_body(mut self, body: ExtractedBody) -> Self {
        self.body = body;
        self
    }

    /// Set the authentication.
    pub fn with_auth(mut self, auth: ExtractedAuth) -> Self {
        self.auth = auth;
        self
    }

    /// Set the timeout of this request in milliseconds.
    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Build a reqwest `RequestBuilder` from the extracted shape.
    ///
    /// The path of a relative `url` goes after the path of the base URL, and the
    /// query of the base comes before the query of `url`. A `url` that starts
    /// with `http://` or `https://`, in any case, stays as it is.
    /// This function does not send the request.
    ///
    /// # Errors
    ///
    /// Returns [`HttpError::InvalidRequest`] when a multipart field has an
    /// invalid MIME type, or when the [`Request`] that this value comes from
    /// has a cookie that [`check_cookie`] refuses or a path parameter without a valid place.
    pub(crate) fn build_reqwest(
        &self,
        client: &reqwest::Client,
        base_url: Option<&str>,
    ) -> HttpResult<reqwest::RequestBuilder> {
        for cookie in &self.cookies {
            check_cookie(cookie)?;
        }
        if let Some(error) = &self.path_error {
            return Err(HttpError::InvalidRequest(error.clone()));
        }
        let full_url = if let Some(base) = base_url {
            if is_absolute(&self.url) {
                self.url.clone()
            } else {
                join_base(base, &self.url)
            }
        } else {
            self.url.clone()
        };

        let mut builder = client.request(to_reqwest_method(self.method), &full_url);

        let headers = self.headers.iter();
        let kept = headers.filter(|h| !is_set_again(&h.0, &self.auth, &self.body));
        for (name, value) in kept {
            builder = builder.header(name, value);
        }

        if !self.query_params.is_empty() {
            builder = builder.query(&self.query_params);
        }

        builder = match &self.body {
            ExtractedBody::None => builder,
            ExtractedBody::Json(value) => builder.json(value),
            ExtractedBody::Form(data) => {
                let form_data: Vec<(&str, &str)> =
                    data.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                builder.form(&form_data)
            }
            ExtractedBody::Multipart(fields) => {
                let mut form = reqwest::multipart::Form::new();
                for field in fields {
                    let mut part = reqwest::multipart::Part::bytes(field.data.clone());
                    if let Some(filename) = &field.filename {
                        part = part.file_name(filename.clone());
                    }
                    if let Some(mime) = &field.mime_type {
                        part = part.mime_str(mime).map_err(|e| {
                            HttpError::InvalidRequest(format!("invalid MIME type: {e}"))
                        })?;
                    }
                    form = form.part(field.name.clone(), part);
                }
                builder.multipart(form)
            }
            ExtractedBody::Bytes(data) => builder.body(data.clone()),
            ExtractedBody::Text(data) => builder.body(data.clone()),
        };

        builder = match &self.auth {
            ExtractedAuth::None => builder,
            ExtractedAuth::Basic { username, password } => {
                builder.basic_auth(username, Some(password))
            }
            ExtractedAuth::Bearer(token) => builder.bearer_auth(token),
        };

        if let Some(timeout_ms) = self.timeout_ms {
            builder = builder.timeout(Duration::from_millis(timeout_ms));
        }

        Ok(builder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn test_http_method_from_str() {
        assert_eq!(HttpMethod::from_str("GET").unwrap(), HttpMethod::Get);
        assert_eq!(HttpMethod::from_str("post").unwrap(), HttpMethod::Post);
        assert!(HttpMethod::from_str("INVALID").is_err());
    }

    #[test]
    fn test_request_builder_via_alias() {
        let request = RequestBuilder::new(HttpMethod::Post, "/api/users")
            .header("X-Custom", "value")
            .query("page", "1")
            .json(&serde_json::json!({"name": "Alice"}))
            .unwrap()
            .bearer_auth("token123");

        assert_eq!(request.method, HttpMethod::Post);
        assert_eq!(request.url, "/api/users");
        assert!(request.headers.contains_key("X-Custom"));
        assert!(request.headers.contains_key("Content-Type"));
        assert!(matches!(request.auth, Auth::Bearer(_)));
    }

    #[test]
    fn cookies_join_into_one_cookie_header() {
        let request = RequestBuilder::new(HttpMethod::Get, "/")
            .header("Cookie", "a=1")
            .cookie(Cookie::new("b", "2"));
        let extracted = ExtractedRequest::from(request);
        assert_eq!(
            extracted.headers,
            vec![("Cookie".to_string(), "a=1; b=2".to_string())]
        );

        let request = RequestBuilder::new(HttpMethod::Get, "/").cookie(Cookie::new("b", "2"));
        let extracted = ExtractedRequest::from(request);
        assert_eq!(
            extracted.headers,
            vec![("cookie".to_string(), "b=2".to_string())]
        );
    }
}
