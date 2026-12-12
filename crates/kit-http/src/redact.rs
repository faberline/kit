//! `Debug` helpers that hide secret values (#602).
//!
//! A token, a password, a cookie value or a secret header value prints as
//! [`REDACTED`], and so do the values of a query and the user info and the fragment of a URL.
//! Names and other fields print as they are.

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

/// Prints query parameters as a map and hides each value. Any value can be a key or a token,
/// and the name does not always say so.
pub(crate) struct Query<'a>(Vec<&'a str>);

impl<'a> Query<'a> {
    pub(crate) fn of<I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a String, &'a String)>,
    {
        Self(pairs.into_iter().map(|(name, _)| name.as_str()).collect())
    }
}

impl fmt::Debug for Query<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.0.iter().map(|name| (name, REDACTED)))
            .finish()
    }
}

/// Returns a raw query string with each value replaced. A part without `=` goes as a whole.
pub(crate) fn query_string(query: &str) -> String {
    let parts = query.split('&').map(|part| match part.split_once('=') {
        Some((name, _)) => format!("{name}={REDACTED}"),
        None if part.is_empty() => String::new(),
        None => REDACTED.to_string(),
    });
    parts.collect::<Vec<_>>().join("&")
}

/// Returns a URL, or a path with a query, without its user info, query values and fragment.
/// The text does not have to be a valid URL.
pub(crate) fn url(text: &str) -> String {
    let is_slash = |c: char| c == '/' || c == '\\';
    let scheme_end = text.find(':').filter(|&end| {
        text[..end]
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    });
    let start = scheme_end.map_or(0, |end| end + 1);
    let authority = text[start..].trim_start_matches(is_slash);
    let slashes = text.len() - start - authority.len();
    // A path that starts with one `/` has no user info.
    let has_authority = scheme_end.is_some() || slashes != 1;
    let mut head = text[..start + slashes].to_string();
    let mut rest = authority;
    // A password can hold a bare `?` or `#`, so the user info goes to the last `@` before a `/`.
    let end = authority.find(is_slash).unwrap_or(authority.len());
    if let Some(at) = authority[..end].rfind('@').filter(|_| has_authority) {
        head.push_str(REDACTED);
        rest = &authority[at..];
    }
    let (rest, fragment) = match rest.split_once('#') {
        Some((rest, _)) => (rest, format!("#{REDACTED}")),
        None => (rest, String::new()),
    };
    match rest.split_once('?') {
        Some((path, query)) => format!("{head}{path}?{}{fragment}", query_string(query)),
        None => format!("{head}{rest}{fragment}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn url_hides_user_info_query_values_and_fragment() {
        for (text, shown) in [
            ("https://h.test/a/b", "https://h.test/a/b"),
            ("https://h.test:8443", "https://h.test:8443"),
            ("localhost:8080/a", "localhost:8080/a"),
            ("/users/a@b.test", "/users/a@b.test"),
            ("items", "items"),
            ("", ""),
            ("https://u:p@h.test/a", "https://[REDACTED]@h.test/a"),
            ("https://u:p?q#r@h.test/a", "https://[REDACTED]@h.test/a"),
            ("https:u:p@h.test/a", "https:[REDACTED]@h.test/a"),
            (r"https:\\u:p@h.test\a", r"https:\\[REDACTED]@h.test\a"),
            ("//u:p@h.test/a", "//[REDACTED]@h.test/a"),
            ("u:p@h.test/a", "u:[REDACTED]@h.test/a"),
            (
                "https://h.test/a?key=s&page=2#t=s",
                "https://h.test/a?key=[REDACTED]&page=[REDACTED]#[REDACTED]",
            ),
            ("/a?s", "/a?[REDACTED]"),
            ("/a?&k=a=b", "/a?&k=[REDACTED]"),
            ("/a#s?k=v", "/a#[REDACTED]"),
        ] {
            assert_eq!(url(text), shown, "{text}");
        }
    }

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
