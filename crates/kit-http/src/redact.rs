//! `Debug` helpers that hide secret values (#602).
//!
//! A token, a password, a cookie value or a secret header value prints as
//! [`REDACTED`]. Names and other fields print as they are.

use std::fmt;

/// The text that replaces a secret value in `Debug` output.
pub(crate) const REDACTED: &str = "[REDACTED]";

/// Header names whose values are secret, in lowercase.
const SECRET_HEADERS: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "x-auth-token",
    "x-goog-api-key",
    "private-token",
];

/// True when the value of the header `name` is secret. The check ignores case.
pub(crate) fn is_secret_header(name: &str) -> bool {
    SECRET_HEADERS
        .iter()
        .any(|secret| name.eq_ignore_ascii_case(secret))
}

/// Prints header pairs as a map and hides the value of each secret header.
pub(crate) struct Headers<'a>(pub(crate) Vec<(&'a str, &'a str)>);

impl<'a> Headers<'a> {
    pub(crate) fn of<I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let mut pairs: Vec<(&str, &str)> = pairs.into_iter().collect();
        // A HashMap has no order; sort so that the output is stable.
        pairs.sort_unstable();
        Self(pairs)
    }
}

impl fmt::Debug for Headers<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.0.iter().map(|(name, value)| {
                let shown = if is_secret_header(name) {
                    REDACTED
                } else {
                    value
                };
                (name, shown)
            }))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn secret_headers_ignore_case() {
        assert!(is_secret_header("Authorization"));
        assert!(is_secret_header("X-API-KEY"));
        assert!(is_secret_header("private-token"));
        assert!(!is_secret_header("content-type"));
    }

    #[test]
    fn headers_hide_secret_values_and_are_sorted() {
        let map = HashMap::from([
            ("x-api-key".to_string(), "k-123".to_string()),
            ("Accept".to_string(), "text/plain".to_string()),
        ]);
        assert_eq!(
            format!(
                "{:?}",
                Headers::of(map.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            ),
            r#"{"Accept": "text/plain", "x-api-key": "[REDACTED]"}"#
        );
    }
}
