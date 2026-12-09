//! HTTP cookie type, shared by server and client.

use serde::{Deserialize, Serialize};

/// A single HTTP cookie with `Set-Cookie` attributes.
///
/// Used on both the request side (parsed from `Cookie:` header) and the
/// response side (emitted as `Set-Cookie:`).
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Cookie {
    /// Cookie name.
    pub name: String,
    /// Cookie value.
    pub value: String,
    #[serde(default)]
    /// Path scope (`Path=`), if any.
    pub path: Option<String>,
    #[serde(default)]
    /// Domain scope (`Domain=`), if any.
    pub domain: Option<String>,
    #[serde(default)]
    /// True when the cookie is sent only over HTTPS (`Secure`).
    pub secure: bool,
    #[serde(default)]
    /// True when scripts cannot read the cookie (`HttpOnly`).
    pub http_only: bool,
    #[serde(default)]
    /// Lifetime in seconds (`Max-Age`). `None` means a session cookie.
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
    /// Creates a cookie with no attributes: not secure, not HTTP-only, no path, no domain and no lifetime.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::http::Cookie;
    ///
    /// let cookie = Cookie::new("sid", "abc").path("/").secure(true).max_age(60);
    /// assert_eq!(cookie.name, "sid");
    /// assert_eq!(cookie.path.as_deref(), Some("/"));
    /// assert!(cookie.secure);
    /// assert!(!cookie.http_only);
    /// assert_eq!(cookie.max_age, Some(60));
    /// ```
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value: value.into(),
            path: None,
            domain: None,
            secure: false,
            http_only: false,
            max_age: None,
        }
    }

    /// Returns the cookie with its path set.
    pub fn path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// Returns the cookie with its domain set.
    pub fn domain(mut self, domain: impl Into<String>) -> Self {
        self.domain = Some(domain.into());
        self
    }

    /// Returns the cookie with the `Secure` flag set to `secure`.
    pub fn secure(mut self, secure: bool) -> Self {
        self.secure = secure;
        self
    }

    /// Returns the cookie with the `HttpOnly` flag set to `http_only`.
    pub fn http_only(mut self, http_only: bool) -> Self {
        self.http_only = http_only;
        self
    }

    /// Returns the cookie with its lifetime set to `seconds`.
    pub fn max_age(mut self, seconds: i64) -> Self {
        self.max_age = Some(seconds);
        self
    }
}
