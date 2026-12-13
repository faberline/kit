//! `Debug` helpers that hide secret values (#602).
//!
//! A token, a password or a cookie value prints as [`REDACTED`], and so do the values of a
//! query, the user info and the fragment of a URL. A header value prints only when the
//! header is in [`PLAIN_HEADERS`]. A body prints as its kind and its size. Names and other
//! fields print as they are.

use std::fmt;
use url::{ParseError, Url};

/// The text that replaces a secret value in `Debug` output.
pub(crate) const REDACTED: &str = "[REDACTED]";

/// The headers whose values print, in lowercase. They hold no secret. Any other header can
/// hold one, and its name does not always say so.
const PLAIN_HEADERS: &[&str] = &[
    "accept",
    "accept-encoding",
    "accept-language",
    "age",
    "allow",
    "cache-control",
    "connection",
    "content-encoding",
    "content-length",
    "content-type",
    "date",
    "etag",
    "expires",
    "last-modified",
    "retry-after",
    "server",
    "transfer-encoding",
    "user-agent",
    "vary",
];

/// True when the value of the header `name` can print. The check ignores case.
fn is_plain_header(name: &str) -> bool {
    PLAIN_HEADERS
        .iter()
        .any(|plain| name.eq_ignore_ascii_case(plain))
}

/// Prints header pairs as a map and hides each value that is not plain.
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
                let shown = if is_plain_header(name) {
                    value
                } else {
                    REDACTED
                };
                (name, shown)
            }))
            .finish()
    }
}

/// Prints parameters of a query or a path as a map and hides each value. Any value can be a
/// key or a token, and the name does not always say so.
pub(crate) struct Params<'a>(Vec<&'a str>);

impl<'a> Params<'a> {
    pub(crate) fn of<I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a String, &'a String)>,
    {
        let mut names: Vec<&str> = pairs.into_iter().map(|(name, _)| name.as_str()).collect();
        names.sort_unstable();
        Self(names)
    }
}

impl fmt::Debug for Params<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.0.iter().map(|name| (name, REDACTED)))
            .finish()
    }
}

/// Prints a body, or a part of one, as a count, for example `12 bytes`.
pub(crate) struct Size(pub(crate) usize, pub(crate) &'static str);

impl Size {
    pub(crate) fn bytes(data: &[u8]) -> Self {
        Self(data.len(), "bytes")
    }
}

impl fmt::Debug for Size {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.0, self.1)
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

fn is_slash(c: char) -> bool {
    c == '/' || c == '\\'
}

/// Returns an `http` or `https` URL, or a path with a query, without its user info, query
/// values and fragment. The `url` crate reads the text first, so the output has the parts
/// that a client uses. Any other text gives only [`REDACTED`].
pub(crate) fn url(text: &str) -> String {
    let clean = clean(text);
    match Url::parse(&clean) {
        Ok(parsed) if is_http(&parsed) => absolute(&clean, &parsed),
        Err(ParseError::RelativeUrlWithoutBase) => relative(&clean),
        _ => REDACTED.to_string(),
    }
}

/// Returns [`url`] of `path` with [`REDACTED`] in the place of each segment that is one of
/// `values`, the captures of a router. A value in another place hides the whole text.
pub(crate) fn path_without<'a>(
    path: &str,
    values: impl Iterator<Item = &'a String> + Clone,
) -> String {
    let end = path.find(['?', '#']).unwrap_or(path.len());
    let (head, tail) = path.split_at(end);
    let mut found: Vec<String> = Vec::new();
    let mut shown: Vec<&str> = Vec::new();
    for segment in head.split('/') {
        let texts = [segment.to_string(), decoded(segment)];
        if !segment.is_empty() && values.clone().any(|value| texts.contains(value)) {
            found.extend(texts);
            shown.push(REDACTED);
        } else {
            shown.push(segment);
        }
    }
    let is_elsewhere = |value: &&String| {
        // In a decoded path, a value with a `?` or a `#` goes past the end of `head`.
        let all = if value.contains(['?', '#']) {
            path
        } else {
            head
        };
        !value.is_empty()
            && !found.contains(value)
            && (all.contains(value.as_str()) || decoded(all).contains(value.as_str()))
    };
    match values.clone().find(is_elsewhere) {
        Some(_) => REDACTED.to_string(),
        None => url(&format!("{}{tail}", shown.join("/"))),
    }
}

/// `text` with the byte for each `%` and two hexadecimal digits.
fn decoded(text: &str) -> String {
    // `+` is a space for `form_urlencoded`, but not in a path.
    let pair = format!("k={}", text.replace('+', "%2B").replace('&', "%26"));
    let mut pairs = url::form_urlencoded::parse(pair.as_bytes());
    pairs
        .next()
        .map(|(_, v)| v.into_owned())
        .unwrap_or_default()
}

/// The text that the `url` crate reads: without the spaces and the control characters at
/// the two ends, and without each tab and line break.
fn clean(text: &str) -> String {
    text.trim_matches(|c| c <= ' ')
        .replace(['\t', '\n', '\r'], "")
}

/// True for a URL that this crate can send a request to.
pub(crate) fn is_http(url: &Url) -> bool {
    matches!(url.scheme(), "http" | "https")
}

/// True when a part of a password can look like the port. In `http://u:1?x@h`, the `url`
/// crate reads the host `u` and the port 1, but the writer can mean the password `1?x`.
pub(crate) fn is_ambiguous(text: &str, parsed: &Url) -> bool {
    let head = text.split(['?', '#']).next().unwrap_or_default();
    let tail = &text[head.len()..];
    // The first `:` is the one after the scheme.
    tail.contains('@')
        && parsed.path() == "/"
        && !head.ends_with(is_slash)
        && head.matches(':').count() > 1
}

fn absolute(text: &str, parsed: &Url) -> String {
    let scheme = parsed.scheme();
    if is_ambiguous(text, parsed) {
        return format!("{scheme}://{REDACTED}");
    }
    let has_user = !parsed.username().is_empty() || parsed.password().is_some();
    let user = if has_user { "[REDACTED]@" } else { "" };
    let host = parsed.host_str().unwrap_or_default();
    let port = parsed.port().map(|p| format!(":{p}")).unwrap_or_default();
    let tail = hide_tail(parsed.path(), parsed.query(), parsed.fragment().is_some());
    format!("{scheme}://{user}{host}{port}{tail}")
}

/// A text without a scheme: a path, or `//` and an authority.
fn relative(text: &str) -> String {
    if text.starts_with(is_slash) && text[1..].starts_with(is_slash) {
        let full = format!("http:{text}");
        return match Url::parse(&full) {
            Ok(parsed) => absolute(&full, &parsed)["http:".len()..].to_string(),
            Err(_) => REDACTED.to_string(),
        };
    }
    // Without a `/` at the start, the text before an `@` can be user info.
    if !text.starts_with(is_slash) && text.contains('@') {
        return REDACTED.to_string();
    }
    let (rest, fragment) = match text.split_once('#') {
        Some((rest, _)) => (rest, true),
        None => (text, false),
    };
    let (path, query) = match rest.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (rest, None),
    };
    hide_tail(path, query, fragment)
}

fn hide_tail(path: &str, query: Option<&str>, fragment: bool) -> String {
    let query = query
        .map(|query| format!("?{}", query_string(query)))
        .unwrap_or_default();
    let fragment = if fragment { "#[REDACTED]" } else { "" };
    format!("{path}{query}{fragment}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn url_hides_user_info_query_values_and_fragment() {
        for (text, shown) in [
            ("https://h.test/a/b", "https://h.test/a/b"),
            ("https://h.test:8443", "https://h.test:8443/"),
            ("http://localhost:8080/a", "http://localhost:8080/a"),
            ("http://[::1]:80/a", "http://[::1]/a"),
            ("/users/a@b.test", "/users/a@b.test"),
            ("items", "items"),
            ("", ""),
            ("https://u:p@h.test/a", "https://[REDACTED]@h.test/a"),
            ("https://u@h.test/a", "https://[REDACTED]@h.test/a"),
            ("https://:p@h.test/a", "https://[REDACTED]@h.test/a"),
            ("https:u:p@h.test/a", "https://[REDACTED]@h.test/a"),
            (r"https:\\u:p@h.test\a", "https://[REDACTED]@h.test/a"),
            ("//u:p@h.test/a", "//[REDACTED]@h.test/a"),
            (r"/\u:p@h.test/a", "//[REDACTED]@h.test/a"),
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
    fn a_path_hides_the_values_of_its_parameters() {
        for (path, values, shown) in [
            ("/v1/items/1", vec!["1"], "/v1/items/[REDACTED]"),
            (
                "/a%20b/c?k=s#f",
                vec!["a b"],
                "/[REDACTED]/c?k=[REDACTED]#[REDACTED]",
            ),
            ("/a%20b/c", vec!["a%20b"], "/[REDACTED]/c"),
            ("/a+b&c=d/e", vec!["a+b&c=d"], "/[REDACTED]/e"),
            ("/f/a/b", vec!["a/b"], REDACTED),
            ("/f/x-s1", vec!["s1"], REDACTED),
            ("/f/b", vec!["", "z"], "/f/b"),
            ("/f/s1?s2", vec!["s1?s2"], REDACTED),
            ("/f/s1#s2/b", vec!["s1#s2"], REDACTED),
            ("/f/s1%3Fs2", vec!["s1?s2"], "/f/[REDACTED]"),
            (
                "/f/b?page=1",
                vec!["1", "b"],
                "/f/[REDACTED]?page=[REDACTED]",
            ),
            (
                "https://u:p@h.test/s1",
                vec!["s1"],
                "https://[REDACTED]@h.test/[REDACTED]",
            ),
        ] {
            let values: Vec<String> = values.into_iter().map(String::from).collect();
            assert_eq!(path_without(path, values.iter()), shown, "{path}");
        }
    }

    #[test]
    fn an_at_sign_after_the_host_is_not_user_info() {
        for (text, shown) in [
            ("https://h.test?mail=a@b", "https://h.test/?mail=[REDACTED]"),
            ("https://h.test#a@b", "https://h.test/#[REDACTED]"),
            ("https://h.test:1/?m=a@b", "https://h.test:1/?m=[REDACTED]"),
            ("//h.test?m=a@b", "//h.test/?m=[REDACTED]"),
            ("/a?m=a@b", "/a?m=[REDACTED]"),
        ] {
            assert_eq!(url(text), shown, "{text}");
        }
    }

    #[test]
    fn url_reads_spaces_tabs_and_line_breaks_as_the_client_does() {
        for text in [
            " https://u:p@h.test/a",
            "\n\u{1}https://u:p@h.test/a ",
            "ht\ttps:/\n/u:p\r@h.test/a",
        ] {
            assert_eq!(url(text), "https://[REDACTED]@h.test/a", "{text:?}");
        }
        assert_eq!(url("/\t/u:p@h.test/a"), "//[REDACTED]@h.test/a");
    }

    #[test]
    fn a_text_that_is_not_an_http_url_is_hidden() {
        for text in [
            "https://u:p?q#r@h.test/a",
            "//u:p?q@h.test/a",
            "https://",
            "u:p@h.test/a",
            "localhost:8080/a",
            "ftp://u:p@h.test/a",
            "data:text/plain,s",
            "u_1:p@h.test/a",
            "u_1:p?q@h.test/a",
        ] {
            assert_eq!(url(text), REDACTED, "{text}");
        }
        // `12` can be the port or the start of a password.
        assert_eq!(url("https://u:12?q@h.test/a"), "https://[REDACTED]");
        assert_eq!(url("https://u:443#q@h.test"), "https://[REDACTED]");
        assert_eq!(url("//u:12?q@h.test/a"), "//[REDACTED]");
    }

    /// Random texts from the characters that matter for a URL. The `url` crate gives the
    /// parts, and no secret part is in the output.
    #[test]
    fn no_secret_part_of_a_random_url_is_shown() {
        let mut state = 52_u64;
        let mut next = |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as usize % n
        };
        let pieces = [
            "http:", "https:", "ftp:", "//", "/", "\\", ":", "@", "?", "#", "&", "=", "%40", "[",
            "]", ".", " ", "\t", "\n", "8",
        ];
        let mut checked = 0;
        for _ in 0..60_000 {
            let mut text = ["", "http://", "https://", " http:/\t/"][next(4)].to_string();
            for word in 0..2 + next(9) {
                // Each word is in the text only once, so it has one place in the URL.
                text.push_str(&format!("w{word}z"));
                text.push_str(pieces[next(pieces.len())]);
            }
            let shown = url(&text);
            let Ok(parsed) = Url::parse(&text) else {
                continue;
            };
            let values = parsed
                .query()
                .unwrap_or_default()
                .split('&')
                .map(|part| part.split_once('=').map_or(part, |(_, value)| value));
            let secrets = [
                parsed.username(),
                parsed.password().unwrap_or_default(),
                parsed.fragment().unwrap_or_default(),
            ];
            for secret in secrets.into_iter().chain(values) {
                for word in (0..11).map(|word| format!("w{word}z")) {
                    if secret.contains(&word) {
                        checked += 1;
                        assert!(!shown.contains(&word), "{text:?} -> {shown}");
                    }
                }
            }
        }
        assert!(checked > 20_000, "{checked}");
    }

    #[test]
    fn only_a_plain_header_shows_its_value() {
        for name in ["content-type", "Content-Length", "ETag", "USER-AGENT"] {
            assert!(is_plain_header(name), "{name}");
        }
        for name in ["authorization", "x-api-key", "location", "x-trace", ""] {
            assert!(!is_plain_header(name), "{name}");
        }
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

    #[test]
    fn params_show_the_names_in_order() {
        let map = HashMap::from([
            ("b".to_string(), "s".to_string()),
            ("a".to_string(), "s".to_string()),
        ]);
        assert_eq!(
            format!("{:?}", Params::of(&map)),
            r#"{"a": "[REDACTED]", "b": "[REDACTED]"}"#
        );
    }
}
