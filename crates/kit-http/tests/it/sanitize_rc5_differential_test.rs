//! Differential check against the kit-http `sanitize_error_message` of `v1.0.0-rc.5` (#1620).
//!
//! The generator makes `key=value` inputs from key words, prefixes, suffixes and separators.
//! When the rc.5 function removed the secret, both current functions must remove it too.
//! Each generated key is a key word, bare or in a plural, camelCase, snake or kebab form, so
//! both current functions must remove each secret.

use kit_core::sanitize_error;
use kit_http::client::error::sanitize_error_message;

/// The kit-http rules of `v1.0.0-rc.5`, without changes. Only the reference for this test.
mod rc5 {
    /// Regex for a secret key that is followed by `[` or `{` (a JSON array or object value).
    fn bracket_value_regex() -> &'static regex::Regex {
        static REGEX: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        REGEX.get_or_init(|| {
            regex::Regex::new(
                r#"(?i)(?:\\?["'])?([a-z0-9_-]*(?:(?:password|passwd|pwd|secret)[a-z0-9_-]*|token|api[_-]?key))(?:\\?["'])?\s*[:=]\s*(?:[A-Za-z_][A-Za-z0-9_:]*\s*\(\s*)*(?:[A-Za-z_][A-Za-z0-9_:]*\s*)?[\[{]"#,
            )
            .expect("valid regex")
        })
    }

    /// Redact a JSON array or object that is the value of a secret key. The whole
    /// balanced bracket group goes. An unbalanced group goes to the end of the text.
    fn redact_bracket_values(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = 0;
        while let Some(caps) = bracket_value_regex().captures(&text[rest..]) {
            let whole = caps.get(0).expect("group 0");
            let open = rest + whole.end() - 1;
            let mut depth = 0usize;
            let mut end = text.len();
            let mut quote: Option<char> = None;
            let mut backslashes = 0usize;
            // In escaped JSON (`\"a]\"`) the quote is `\"`. Else a backslash escapes one character.
            let escaped_json = whole.as_str().contains("\\\"");
            for (i, c) in text[open..].char_indices() {
                if c == '\\' {
                    backslashes += 1;
                    continue;
                }
                // Backslashes pair up. In escaped JSON a quote delimits when 1 (mod 4) backslashes
                // come before it. Three are an escaped quote in the value.
                let n = std::mem::take(&mut backslashes);
                let is_quote = (c == '"' || c == '\'')
                    && if escaped_json {
                        n % 4 == 1
                    } else {
                        n.is_multiple_of(2)
                    };
                match (quote, c) {
                    (Some(q), _) if is_quote && c == q => quote = None,
                    (Some(_), _) => {}
                    (None, '"' | '\'') if is_quote => quote = Some(c),
                    (None, '[' | '{') => depth += 1,
                    (None, ']' | '}') => {
                        depth -= 1;
                        if depth == 0 {
                            end = open + i + 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            out.push_str(&text[rest..rest + whole.start()]);
            out.push_str(&caps[1]);
            out.push_str("=[REDACTED]");
            rest = end;
        }
        out.push_str(&text[rest..]);
        out
    }

    /// Replace each internal IPv4 match with `[INTERNAL_IP]`. An ASCII digit before or after a match
    /// means it is part of a longer number, so it stays. A letter, `_` or a CJK character does not
    /// block a match.
    fn redact_internal_ipv4(text: &str, regex: &regex::Regex) -> String {
        regex
            .replace_all(text, |caps: &regex::Captures| {
                let m = caps.get(0).expect("group 0");
                let before = text[..m.start()].chars().next_back();
                let after = text[m.end()..].chars().next();
                if before.is_some_and(|c| c.is_ascii_digit())
                    || after.is_some_and(|c| c.is_ascii_digit())
                {
                    m.as_str().to_string()
                } else {
                    "[INTERNAL_IP]".to_string()
                }
            })
            .to_string()
    }

    /// Sanitize error messages by removing sensitive information
    pub(super) fn sanitize_error_message(msg: &str) -> String {
        use regex::Regex;
        use std::sync::OnceLock;

        static URL_CREDS_RE: OnceLock<Regex> = OnceLock::new();
        static INTERNAL_IPV4_RE: OnceLock<Regex> = OnceLock::new();
        static INTERNAL_IPV6_RE: OnceLock<Regex> = OnceLock::new();
        static AUTHORIZATION_RE: OnceLock<Regex> = OnceLock::new();
        static SECRET_VALUE_RE: OnceLock<Regex> = OnceLock::new();
        static AUTH_HEADER_RE: OnceLock<Regex> = OnceLock::new();

        // User info of a URL with or without a colon (`user:pass@`, `token@`).
        let url_creds_re = URL_CREDS_RE.get_or_init(|| {
            Regex::new(r"(?i)([a-z][a-z0-9+.-]*://)[^/\s]+@").expect("valid regex")
        });
        // IPv4: private, loopback and link-local ranges. There is no `\b`: a Unicode `\b`
        // fails next to a CJK character or `_`. An ASCII digit next to a match is checked in
        // `redact_internal_ipv4` (same as kit-core, #1410).
        let internal_ipv4_re = INTERNAL_IPV4_RE.get_or_init(|| {
            Regex::new(
                r"10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2[0-9]|3[01])\.\d+\.\d+|192\.168\.\d+\.\d+|127\.\d+\.\d+\.\d+|169\.254\.\d+\.\d+",
            )
            .expect("valid regex")
        });
        // IPv6: link-local (fe80::/10), unique local (fc00::/7) and loopback.
        let internal_ipv6_re = INTERNAL_IPV6_RE.get_or_init(|| {
            Regex::new(
                r"(?i)\b(?:fe[89ab][0-9a-f]|f[cd][0-9a-f]{2})(?::[0-9a-f]{0,4}){2,7}\b|\B::1\b",
            )
            .expect("valid regex")
        });
        // An `Authorization:` header with any scheme (`Basic`, `Bearer`, ...).
        let authorization_re = AUTHORIZATION_RE.get_or_init(|| {
            Regex::new(
                r#"(?i)(?:\\?["'])?(authorization)(?:\\?["'])?\s*[:=]\s*(?:(?:(?:[A-Za-z_][A-Za-z0-9_:]*)?\(\s*)+(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*')(?:\s*,\s*(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'))*\s*\)+\S*|"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'|"(?s:.)*|\\"(?s:.)*|'(?s:.)*|\S+(?:\s+(?:"[^"]*"|"(?s:.)*|[^\s,"])+(?:,\s*(?:"[^"]*"|"(?s:.)*|[^\s,"])+)*)?)"#,
            )
            .expect("valid regex")
        });
        // Values of keys that contain `password`, `passwd`, `pwd` or `secret`
        // (`secret_key`, `aws_secret_access_key`), also in JSON form, escaped JSON
        // form and with escaped quotes in the value. Same pattern as kit-core.
        let secret_value_re = SECRET_VALUE_RE.get_or_init(|| {
            Regex::new(
                r#"(?i)(?:\\?["'])?([a-z0-9_-]*(?:password|passwd|pwd|secret)[a-z0-9_-]*)(?:\\?["'])?\s*[:=]\s*(?:(?:(?:[A-Za-z_][A-Za-z0-9_:]*)?\(\s*)+(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*')(?:\s*,\s*(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'))*\s*\)+\S*|"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'|"(?s:.)*|\\"(?s:.)*|'(?s:.)*|\S+)"#,
            )
            .expect("valid regex")
        });
        // Bearer tokens, `api_key` and `token` values, also with a quoted value.
        let auth_header_re = AUTH_HEADER_RE.get_or_init(|| {
            Regex::new(
                r#"(?i)(?:\\?["'])?(authorization:\s*bearer|bearer|api[_-]?key|token)(?:\\?["'])?\s*[:=]?\s*(?:(?:(?:[A-Za-z_][A-Za-z0-9_:]*)?\(\s*)+(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*')(?:\s*,\s*(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'))*\s*\)+\S*|"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*'|"(?s:.)*|\\"(?s:.)*|'(?s:.)*|\S+)"#,
            )
            .expect("valid regex")
        });

        let sanitized = url_creds_re.replace_all(msg, "$1[REDACTED]@");
        let sanitized = redact_bracket_values(&sanitized);
        let sanitized = redact_internal_ipv4(&sanitized, internal_ipv4_re);
        let sanitized = internal_ipv6_re.replace_all(&sanitized, "[INTERNAL_IP]");
        let sanitized = authorization_re.replace_all(&sanitized, "$1: [REDACTED]");
        let sanitized = secret_value_re.replace_all(&sanitized, "$1=[REDACTED]");
        let sanitized = auth_header_re.replace_all(&sanitized, "$1: [REDACTED]");

        sanitized.to_string()
    }
}

const PREFIXES: &[&str] = &[
    "", "access_", "x-", "my-", "refresh", "Refresh", "client", "max_", "X-Auth-",
];
const KEY_WORDS: &[&str] = &[
    "token",
    "Token",
    "TOKEN",
    "api_key",
    "apiKey",
    "ApiKey",
    "API_KEY",
    "api-key",
    "apikey",
    "secret",
    "Secret",
    "password",
    "Password",
    "passwd",
    "pwd",
    "authorization",
    "bearer",
    "private_key",
    "privateKey",
    "PRIVATE-KEY",
    "access_key",
    "accessKey",
    "credential",
    "Credential",
    "cookie",
    "Set-Cookie",
    "session_id",
    "sessionId",
    "SESSION_ID",
    "passphrase",
];
const SUFFIXES: &[&str] = &[
    "", "s", "_id", "-value", "Value", "Id", "ID", "s_used", "sUsed", "s-list", "_value_2",
];
const SEPARATORS: &[&str] = &["=", ":", ": ", " = ", " : ", "\t=", "=\t"];
const VALUES: &[&str] = &["s3cr3tAAA", "ab-12_cd", "123abc"];

/// Formats of one pair: plain, plain in a sentence, JSON and escaped JSON.
fn inputs(key: &str, sep: &str, value: &str) -> [String; 4] {
    [
        format!("{key}{sep}{value}"),
        format!("request failed: {key}{sep}{value} tail"),
        format!(r#"{{"{key}"{sep}"{value}"}}"#),
        format!(r#"x {{\"{key}\"{sep}\"{value}\"}} y"#),
    ]
}

#[test]
fn no_secret_that_rc5_removed_stays_and_every_generated_secret_goes() {
    let mut compared = 0usize;
    let mut rc5_removed = 0usize;
    for prefix in PREFIXES {
        for word in KEY_WORDS {
            for suffix in SUFFIXES {
                let key = format!("{prefix}{word}{suffix}");
                for sep in SEPARATORS {
                    for value in VALUES {
                        for input in inputs(&key, sep, value) {
                            compared += 1;
                            if !rc5::sanitize_error_message(&input).contains(value) {
                                rc5_removed += 1;
                            }
                            let core = sanitize_error(&input, false);
                            assert!(!core.contains(value), "kit-core: {input:?} -> {core:?}");
                            let http = sanitize_error_message(&input);
                            assert!(!http.contains(value), "kit-http: {input:?} -> {http:?}");
                        }
                    }
                }
            }
        }
    }
    assert_eq!(compared, 9 * 30 * 11 * 7 * 3 * 4);
    assert!(
        rc5_removed > 0 && rc5_removed < compared,
        "{rc5_removed} of {compared}"
    );
}
