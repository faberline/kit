//! Error sanitization utilities for applications
//!
//! kit-http `sanitize_error_message` calls the same redaction rules. There is one
//! implementation of the rules, in this module (#1586).
//!
//! # Security Features
//! - Removes connection strings from error messages
//! - Redacts credentials and authentication details
//! - Categorizes errors for better handling

use regex::Regex;
use std::sync::OnceLock;

/// Error categories for better error handling
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorCategory {
    /// Connection-related errors (network, DNS, etc.)
    Connection,
    /// Authentication/authorization errors
    Authentication,
    /// Timeout errors
    Timeout,
    /// Validation errors (invalid input)
    Validation,
    /// Query/operation errors
    Operation,
    /// Unknown/uncategorized errors
    Unknown,
}

// ============================================================================
// Regex patterns (compiled once)
// ============================================================================

/// Regex for matching MongoDB connection strings
fn connection_string_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"mongodb(\+srv)?://[^\s]+").expect("valid regex"))
}

/// Regex for matching the user info of a URL (`user:password@`, `token@`). The user info runs to
/// the last '@' before '/' or white space. A password can hold an unencoded '?' or '#', so these
/// do not end the user info (#1586). It can hold an unencoded '/' too, so after `name:` the user
/// info runs to the last '@' before white space or '"' (#1688).
/// There is no `\b` before the scheme. A Unicode `\b` is false between a CJK character or `_`
/// and a letter (#1428).
fn url_user_info_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        // `name:password@`, where the password can hold a '/'.
        let named = r#"[^/\s:\["']*:[^\s"]*@"#;
        let pattern = format!(r"(?i)([a-z][a-z0-9+.-]*://)(?:{named}[^/\s]*@|{named}|[^/\s]*@)");
        Regex::new(&pattern).expect("valid regex")
    })
}

/// Regex for matching IP addresses
fn ip_address_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?::\d+)?").expect("valid regex")
    })
}

/// Regex for an IPv6 address in brackets, with an optional port (`[fd00::1]:5432`)
fn bracketed_ipv6_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"\[([0-9A-Fa-f:.]+)\](?::\d+)?").expect("valid regex"))
}

/// Regex for a run of characters that can make an IPv6 address without brackets
fn bare_ipv6_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"[0-9A-Fa-f:.]*:[0-9A-Fa-f:.]*").expect("valid regex"))
}

/// Replaces IPv6 addresses with `[IP_REDACTED]`. An address in brackets goes with its port.
/// A bare address must parse as IPv6 and must not touch a word, so `std::io::Error` stays.
fn redact_ipv6(text: &str) -> String {
    let bracketed = bracketed_ipv6_regex().replace_all(text, |caps: &regex::Captures| {
        if caps[1].parse::<std::net::Ipv6Addr>().is_ok() {
            "[IP_REDACTED]".to_string()
        } else {
            caps[0].to_string()
        }
    });
    // Only ASCII letters, digits and '_' touch an address. A CJK character does not (#1410).
    let is_word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
    bare_ipv6_regex()
        .replace_all(&bracketed, |caps: &regex::Captures| {
            let m = caps.get(0).expect("group 0");
            let text = m.as_str();
            let before = bracketed[..m.start()].chars().next_back();
            let after = bracketed[m.end()..].chars().next();
            let parses = |t: &str| t.parse::<std::net::Ipv6Addr>().is_ok();
            // The whole run is the address.
            if !is_word(before) && !is_word(after) && parses(text) {
                return "[IP_REDACTED]".to_string();
            }
            // A trailing '.' or ':' can be punctuation of the sentence. An address can end in
            // "::" too, so try the longest core first and cut one character at a time.
            let max_cut = text.len() - text.trim_end_matches(['.', ':']).len();
            // Find the first ':' and test its word once. A cut moves only the end of the core.
            let colon = text.find(':');
            let word_is_hex =
                colon.is_some_and(|i| text[..i].chars().all(|c| c.is_ascii_hexdigit()));
            for cut in 0..=max_cut {
                let core = &text[..text.len() - cut];
                let trail = &text[core.len()..];
                // A ':' that follows a word (`addr:fe80::1`) is a separator. The word can end in
                // hex letters (`remote:fe80::1`), and the run takes them in.
                let (lead, core) = match colon {
                    Some(i)
                        if i < core.len()
                            && is_word(before)
                            && word_is_hex
                            && !core[i + 1..].starts_with(':') =>
                    {
                        (&core[..=i], &core[i + 1..])
                    }
                    _ => ("", core),
                };
                let before_ok = !lead.is_empty() || !is_word(before);
                let after_ok = !trail.is_empty() || !is_word(after);
                if before_ok && after_ok && parses(core) {
                    return format!("{lead}[IP_REDACTED]{trail}");
                }
            }
            text.to_string()
        })
        .to_string()
}

/// Replaces each match of an IPv4 regex with `replacement`. An ASCII digit before or after a
/// match means it is part of a longer number, so it stays. A letter, `_` or a CJK character does
/// not block a match, unlike a Unicode `\b` (#1410).
fn redact_ipv4(text: &str, regex: &Regex, replacement: &str) -> String {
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
                replacement.to_string()
            }
        })
        .to_string()
}

/// Regex for matching internal IP addresses
fn internal_ip_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(
            r"(?:10\.\d{1,3}|172\.(?:1[6-9]|2[0-9]|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?::\d+)?",
        )
        .expect("valid regex")
    })
}

/// Regex for an internal IPv4 address in the kit-http profile: private, loopback and link-local
/// ranges, without the port. An ASCII digit next to a match is checked in `redact_ipv4`.
fn http_internal_ipv4_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(
            r"10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2[0-9]|3[01])\.\d+\.\d+|192\.168\.\d+\.\d+|127\.\d+\.\d+\.\d+|169\.254\.\d+\.\d+",
        )
        .expect("valid regex")
    })
}

/// Regex for an internal IPv6 address in the kit-http profile: link-local (fe80::/10), unique
/// local (fc00::/7) and loopback.
fn http_internal_ipv6_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(r"(?i)\b(?:fe[89ab][0-9a-f]|f[cd][0-9a-f]{2})(?::[0-9a-f]{0,4}){2,7}\b|\B::1\b")
            .expect("valid regex")
    })
}

// ============================================================================
// Shared parts of the key and value regexes
// ============================================================================

/// A quoted value: `"..."`, `\"...\"` (escaped JSON) or `'...'`, with escaped quotes inside.
const QUOTED: &str =
    r#"(?:"(?:[^"\\]|\\.)*"|\\"(?:[^"\\]|\\\\\\\\|\\\\\\"|\\[^"])*\\"|'(?:[^'\\]|\\.)*')"#;

/// Text that touches the closing quote of a value, up to white space or a JSON delimiter. A value
/// with a bare quote inside (`"ab"cd`) loses its end too (#1586).
const QUOTED_TAIL: &str = r#"[^\s"',;)}\]]*"#;

/// A quoted value without a closing quote. It goes to the end of the text.
const UNCLOSED: &str = r#"(?:"(?s:.)*|\\"(?s:.)*|'(?s:.)*)"#;

/// Quoted values inside wrappers: `Some("x")`, `Box::new("x")`, `("a", "x")`, and the
/// pretty-printed `Some(\n    "x",\n)` with a comma before the closing parenthesis (#1517, #1586).
/// The wrapper depth and the argument count have a limit, so a match attempt looks at a bounded
/// number of wrappers past its start. Without the limit, repeated `password:( ` made the scan
/// quadratic (#1586).
fn wrapped_value() -> String {
    format!(
        r"(?:(?:[A-Za-z_][A-Za-z0-9_:]*)?\(\s*){{1,8}}{QUOTED}(?:\s*,\s*{QUOTED}){{0,16}}\s*,?\s*\)(?:\s*,?\s*\)){{0,8}}\S*"
    )
}

/// Words that can come between a key and its value: an auth scheme or another token key
/// (`Bearer token: X`, `token: Bearer X`, `token_id=Bearer X`). The value is the word after
/// them (#1586).
const AUTH_WORDS: &str = r#"(?:(?:bearer|basic|token)\b(?:\\?["'])?\s*[:=]?\s*){0,4}"#;

/// A key that holds a secret and needs `:` or `=` before its value: a key that contains
/// `password`, `passwd`, `pwd` or `secret`, or a `token` or `api_key` key with a suffix
/// (`token_id`, `x-api-key-value`). `NAMED_KEY` finds the plural and camelCase forms.
const SECRET_KEY: &str = r"[a-z0-9_-]*(?:(?:password|passwd|pwd|secret)[a-z0-9_-]*|(?:token|api[_-]?key)[_-][a-z0-9_-]*)";

/// A `token`, `api_key`, `apikey`, `authorization` or `bearer` key with a plural `s`, a camelCase
/// suffix or a snake or kebab suffix, and any prefix (`api_keys`, `refreshTokens`, `tokenValue`,
/// `apiKeyValue`, `tokens_used`, `authorization_header`) (#1620). A camelCase suffix starts with
/// an upper-case letter. A word that only starts with a key word (`tokenizer`, `tokensummary`) is
/// not a key.
const NAMED_KEY: &str =
    r"[a-z0-9_-]*(?:token|api[_-]?key|authorization|bearer)(?:s?(?:[_-]|(?-i:[A-Z]))[a-z0-9_-]*|s)";

/// The closed list of other secret keys, with the affixes of `NAMED_KEY` (`aws_access_key`,
/// `sessionId`, `credentials`, `privateKeyPem`). A digit value goes too. `docs/threat-model.md`
/// has the list. A key name that is not in it is a known limit.
const LISTED_KEY: &str = r"[a-z0-9_-]*(?:private[_-]?key|access[_-]?key|credential|session[_-]?id)(?:s?(?:[_-]|(?-i:[A-Z]))[a-z0-9_-]*|s)?";

/// The listed keys whose value can hold spaces (`Cookie: a=1; b=2`, `passphrase: two words`).
const LINE_KEY: &str = r"[a-z0-9_-]*(?:cookie|passphrase)(?:s?(?:[_-]|(?-i:[A-Z]))[a-z0-9_-]*|s)?";

/// Key names of two words, as an error text writes them (`API key: X`) (#1702).
const SPACED_KEY: &str = r"(?:(?:api|access|private|secret)[ \t]key|session[ \t]id)s?";

/// Regex for a PEM private key block. A block without its END line goes to the end of the text.
fn pem_private_key_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(
            r"(?is)-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|\z)",
        )
        .expect("valid regex")
    })
}

/// A rule with the `SPACED_KEY` alternative is slower on text that is not ASCII. So a rule has
/// it only for a text that has such a key, and the result is the same.
fn spaced_key_alternative(text: &str) -> (usize, String) {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    let regex =
        REGEX.get_or_init(|| Regex::new(&format!("(?i){SPACED_KEY}")).expect("valid regex"));
    match regex.is_match(text) {
        true => (1, format!("|{SPACED_KEY}")),
        false => (0, String::new()),
    }
}

/// Regex for matching the value of a `LISTED_KEY` or `SPACED_KEY` key
fn listed_value_regex(text: &str) -> &'static Regex {
    static REGEXES: [OnceLock<Regex>; 2] = [const { OnceLock::new() }; 2];
    let (index, spaced) = spaced_key_alternative(text);
    REGEXES[index].get_or_init(|| {
        let wrapped = wrapped_value();
        Regex::new(&format!(
            r#"(?i)(?:\\?["'])?({LISTED_KEY}{spaced})(?:\\?["'])?\s*[:=]\s*{AUTH_WORDS}(?:{wrapped}|{QUOTED}{QUOTED_TAIL}|{UNCLOSED}|(?:[^\s{{\[]|[{{\[][^\s\"'{{\[\]}}])\S*)"#
        ))
        .expect("valid regex")
    })
}

/// Regex for matching the value of a `LINE_KEY` key. A quoted value ends at its quote, and an
/// unquoted value goes to the end of the line. A value that `redact_bracket_values` replaced
/// ends there, but more cookies after it go too (`cookie: {"a":1}; b=2`).
fn line_value_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        let wrapped = wrapped_value();
        Regex::new(&format!(
            r#"(?i)(?:\\?["'])?({LINE_KEY})(?:\\?["'])?\s*[:=]\s*(?:\[REDACTED\](?:[ \t]*;[^\r\n]*|[^\s,)}}\]][^\r\n]*)?|{wrapped}|{QUOTED}(?:[ \t]*[;=][^\r\n]*|{QUOTED_TAIL})|{UNCLOSED}|[^\s{{\[][^\r\n]*|[{{\[][^\s\"'{{\[\]}}][^\r\n]*)"#
        ))
        .expect("valid regex")
    })
}

/// Regex for matching an `Authorization:` header with any scheme
///
/// An unquoted value is the scheme word and the comma-separated auth-params after it
/// (`Digest username="bob", nonce="n", response="h"`) (#1175). A param with an unclosed quote
/// goes to the end of the text.
fn authorization_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        let wrapped = wrapped_value();
        Regex::new(&format!(
            r#"(?i)(?:\\?["'])?(authorization)(?:\\?["'])?\s*[:=]\s*{AUTH_WORDS}(?:{wrapped}|{QUOTED}{QUOTED_TAIL}|{UNCLOSED}|\S+(?:\s+(?:"[^"]*"|"(?s:.)*|[^\s,"])+(?:,\s*(?:"[^"]*"|"(?s:.)*|[^\s,"])+)*)?)"#
        ))
        .expect("valid regex")
    })
}

/// Regex for matching password and secret values (`password=...`, `secret: ...`, `secret_key=...`,
/// `"password":"..."`, `password="two words"`, `token_id=...`)
fn secret_value_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        let wrapped = wrapped_value();
        Regex::new(&format!(
            r#"(?i)(?:\\?["'])?({SECRET_KEY})(?:\\?["'])?\s*[:=]\s*{AUTH_WORDS}(?:{wrapped}|{QUOTED}{QUOTED_TAIL}|{UNCLOSED}|(?:[^\s{{\[]|[{{\[][^\s\"'{{\[\]}}])\S*)"#
        ))
        .expect("valid regex")
    })
}

/// Regex for matching the value of a `NAMED_KEY` key (`api_keys=...`, `"tokenValue": "..."`).
/// Group 2 is the value.
fn named_value_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        let wrapped = wrapped_value();
        Regex::new(&format!(
            r#"(?i)(?:\\?["'])?({NAMED_KEY})(?:\\?["'])?\s*[:=]\s*{AUTH_WORDS}({wrapped}|{QUOTED}{QUOTED_TAIL}|{UNCLOSED}|(?:[^\s{{\[]|[{{\[][^\s\"'{{\[\]}}])\S*)"#
        ))
        .expect("valid regex")
    })
}

/// True for a match of `named_value_regex` whose value is a count: only ASCII digits, with JSON
/// delimiters after it (`max_tokens: 4096`, `"total_tokens": 12}`). A digit value after an auth
/// word (`tokens: Bearer 123`) is not a count, and neither is one after a command line option that
/// does not tell a number (`--apikeys=123`).
fn is_count(text: &str, caps: &regex::Captures) -> bool {
    let key = caps.get(1).expect("key group");
    if key.as_str().starts_with("--") && !is_count_option(key.as_str()) {
        return false;
    }
    let key_end = key.end();
    let value = caps.get(2).expect("value group");
    let between = &text[key_end..value.start()];
    let digits = value.as_str().trim_end_matches([',', ';', ')', '}', ']']);
    !between.bytes().any(|b| b.is_ascii_alphabetic())
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Regex for matching auth headers and tokens
///
/// An unquoted value does not start with a bracket that opens JSON (`{` or `[` followed by a quote,
/// a bracket or white space). A JSON object or array after a key word with `:` or `=` is redacted
/// whole by `redact_bracket_values` (#1028). A value like `[Xk9q2` or `{s3cr3t}` is a value.
fn auth_header_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        let wrapped = wrapped_value();
        Regex::new(&format!(
            r#"(?i)(?:\\?["'])?(authorization:\s*bearer|bearer|api[_-]?key|token)\b(?:\\?["'])?(?:\s*[:=]\s*|\s+){AUTH_WORDS}(?:{wrapped}|{QUOTED}{QUOTED_TAIL}|{UNCLOSED}|(?:[^\s{{\[]|[{{\[][^\s\"'{{\[\]}}])\S*)"#
        ))
        .expect("valid regex")
    })
}

/// The plain `token`, `api_key` and `bearer` keys, with any prefix (`--access-token`).
const TOKEN_KEY: &str = r"[a-z0-9_-]*(?:token|api[_-]?key|bearer)";

/// The `authorization` key, with any prefix (`--proxy-authorization`).
const AUTHORIZATION_KEY: &str = r"[a-z0-9_-]*authorization";

/// Regex for a command line option and its value (`--password X`, `"--client-secret", "X"`), for
/// the secret keys that `key` matches (#1697). Group 1 is the option, and group 2, 3 or 4 is the
/// value. `more` is what an unquoted value has after its first word.
///
/// When the option has a closing quote, its value must have quotes too, so the text
/// `unexpected '--password' found` stays. Group 4 is a quoted value that touches the option
/// (`--password'X'`, #1702). Without a value group, the next word is an option.
fn option_value_regex(key: &str, more: &str) -> Regex {
    let quoted = format!("{QUOTED}{QUOTED_TAIL}|{UNCLOSED}");
    Regex::new(&format!(
        r#"(?i)(--(?:{key}))(?:\\?["']\s*,?\s*(?:\\?["']--|({quoted}))|\s+{AUTH_WORDS}(?:\\?["']--|({quoted}|(?:-[^\s\-]|[^\s\-])\S*{more}))|({quoted}))"#
    ))
    .expect("valid regex")
}

/// The options whose value is one word.
fn word_option_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| option_value_regex(&format!("{SECRET_KEY}|{LISTED_KEY}|{TOKEN_KEY}"), ""))
}

/// The options whose value goes to the next option or to the end of the line.
fn line_option_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        let key = format!("{LINE_KEY}|{AUTHORIZATION_KEY}");
        option_value_regex(&key, r"(?:[ \t]+[^\s\-]\S*)*")
    })
}

/// The options with a `NAMED_KEY` name. See `is_count_option`.
fn named_option_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| option_value_regex(NAMED_KEY, ""))
}

/// True when the value of an option is not a secret: the option names a file or the standard
/// input (`--password-file /run/p`), or the value is a placeholder of a help text (`<PASSWORD>`).
fn is_plain_option(option: &str, value: &str) -> bool {
    let option = option.to_ascii_lowercase();
    let names_a_place = ["file", "path", "stdin"].iter().any(|end| {
        let before = option.strip_suffix(end);
        before.is_some_and(|before| before.ends_with(['-', '_']))
    });
    let first = value.split_whitespace().next().unwrap_or_default();
    let first = first.trim_matches(['"', '\'', '\\', ',', ';', '.', ':', ')', ']', '}']);
    let name = first.strip_prefix('<').and_then(|v| v.strip_suffix('>'));
    let is_name = |c: char| c.is_ascii_alphabetic() || c == '_' || c == '-';
    names_a_place || name.is_some_and(|name| name.chars().all(is_name))
}

/// The part of an option value that goes. The quotes around it stay, and so does the quote of the
/// text that the command line is in (`{"cmd": "x --password X"}`).
fn option_secret(value: &str) -> std::ops::Range<usize> {
    let quote = ["\\\"", "\"", "'"]
        .into_iter()
        .find(|q| value.starts_with(q));
    if let Some(quote) = quote {
        let is_closed = value.len() >= 2 * quote.len() && value.ends_with(quote);
        let cut = if is_closed { quote.len() } else { 0 };
        return cut..value.len() - cut;
    }
    let rest = value
        .trim_end_matches(['"', '\'', '\\', ',', ';', ')', ']', '}'])
        .len();
    let outer = value[rest..].find(['"', '\'', '\\']).map(|i| rest + i);
    // An even number of quotes: they are all in the value (`Digest a="b"`).
    let outer = outer.filter(|_| value.matches(['"', '\'']).count() % 2 == 1);
    0..outer.unwrap_or(value.len())
}

/// True when the key is a command line option without `:` or `=`. The option rules decide about its
/// value, so `'--token' cannot be used` stays (#1699).
fn is_option(text: &str, caps: &regex::Captures) -> bool {
    let key = caps.get(1).expect("key group").range();
    let is_name = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    let before = text[..key.end].trim_end_matches(is_name).len();
    let after = text[key.end..].trim_start_matches([' ', '\t', '\r', '\n', '"', '\'', '\\']);
    text[before..key.end].starts_with("--") && !after.starts_with([':', '='])
}

/// True for an option whose name tells a number of tokens (`--max-tokens`, `--prompt_tokens`,
/// `--tokensUsed`). The digits after another option can be a secret (`--tokens 12345678`), so
/// each word of the name must be a known one (#1702).
fn is_count_option(option: &str) -> bool {
    // One of these words is necessary.
    const COUNTS: [&str; 14] = [
        "max",
        "min",
        "num",
        "n",
        "total",
        "count",
        "limit",
        "budget",
        "used",
        "per",
        "input",
        "output",
        "prompt",
        "completion",
    ];
    // These words can be in the name too.
    const OTHERS: [&str; 8] = [
        "new",
        "context",
        "thinking",
        "reasoning",
        "cached",
        "minute",
        "second",
        "request",
    ];
    let mut words = String::new();
    let mut after_lower = false;
    for c in option.chars() {
        if after_lower && c.is_ascii_uppercase() {
            words.push('-');
        }
        after_lower = c.is_ascii_lowercase();
        words.push(c.to_ascii_lowercase());
    }
    let (mut has_token, mut has_count) = (false, false);
    for word in words.split(['-', '_']) {
        let rest = word
            .strip_suffix("tokens")
            .or_else(|| word.strip_suffix("token"));
        has_token |= rest.is_some();
        let rest = rest.unwrap_or(word);
        has_count |= COUNTS.contains(&rest);
        if !rest.is_empty() && !COUNTS.contains(&rest) && !OTHERS.contains(&rest) {
            return false;
        }
    }
    has_token && has_count
}

/// Adds the option values of one rule to `spans`.
fn find_option_spans(text: &str, regex: &Regex, keeps_count: bool, spans: &mut Vec<Span>) {
    let mut at = 0;
    while let Some(caps) = regex.captures_at(text, at) {
        let whole = caps.get(0).expect("group 0");
        let option = caps.get(1).expect("option group");
        // A quote that touches the option starts a value only when no quote is in front of the
        // option: else it closes the option (`'--password' found`).
        let starts_value = |quoted: &regex::Match| {
            let inside = quoted.as_str().trim_start_matches(['\\', '"', '\'']);
            let empty = |c: char| c.is_whitespace() || ",)]}".contains(c);
            !text[..option.start()].ends_with(['"', '\''])
                && !inside.starts_with(empty)
                && !inside.starts_with("--")
        };
        let value = caps.get(2).or_else(|| caps.get(3));
        let value = value.or_else(|| caps.get(4).filter(starts_value));
        let is_secret = |value: &regex::Match| {
            let bare = value
                .as_str()
                .trim_matches(['"', '\'', '\\', ',', ';', ')', ']', '}']);
            let is_count = !bare.is_empty() && bare.bytes().all(|b| b.is_ascii_digit());
            !(keeps_count && is_count && is_count_option(option.as_str()))
                && !is_plain_option(option.as_str(), value.as_str())
        };
        let Some(value) = value.filter(is_secret) else {
            at = option.end();
            continue;
        };
        // A value can touch or hold the next option (`x--password Y`). The search goes on at the
        // last `--` of the value, so the value of that option goes too (#1702).
        let next = value.as_str().rfind("--");
        at = next.map_or(whole.end(), |i| value.start() + i);
        let secret = option_secret(value.as_str());
        let start = value.start() + secret.start;
        spans.push(Span {
            start: option.start(),
            end: value.start() + secret.end,
            key: option.start()..start,
            separator: "",
            covers: whole.end(),
        });
    }
}

/// Regex for a key that is followed by `[` or `{` (a JSON array or object value). The key is a
/// secret key, a `NAMED_KEY`, `LISTED_KEY` or `LINE_KEY` key, or `token`, `api_key`, `authorization` or `bearer` with `:` or
/// `=`, or the word `bearer`, `token` or `api_key` with only white space before the bracket
/// (`invalid token {"v": "x"}`).
fn bracket_value_regex(text: &str) -> &'static Regex {
    static REGEXES: [OnceLock<Regex>; 2] = [const { OnceLock::new() }; 2];
    let (index, spaced) = spaced_key_alternative(text);
    REGEXES[index].get_or_init(|| {
        Regex::new(&format!(
            r#"(?i)(?:\\?["'])?({SECRET_KEY}|{NAMED_KEY}|{LISTED_KEY}{spaced}|{LINE_KEY}|[a-z0-9_-]*(?:token|api[_-]?key|authorization|bearer))(?:\\?["'])?\s*[:=]\s*(?:[A-Za-z_][A-Za-z0-9_:]*\s*\(\s*)*(?:[A-Za-z_][A-Za-z0-9_:]*\s*)?[\[{{]|(bearer|token|api[_-]?key)\b\s+[\[{{]|(--(?:{SECRET_KEY}|{LISTED_KEY}|{LINE_KEY}|{TOKEN_KEY}|{AUTHORIZATION_KEY}|{NAMED_KEY}))\s+[\[{{]"#
        ))
        .expect("valid regex")
    })
}

/// Redacts a JSON array or object that is the value of a secret or token key (#1174).
/// The whole balanced bracket group goes. An unbalanced group goes to the end of the text.
fn redact_bracket_values(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = 0;
    let regex = bracket_value_regex(text);
    while let Some(caps) = regex.captures(&text[rest..]) {
        let whole = caps.get(0).expect("group 0");
        let key = caps.get(1).or_else(|| caps.get(2)).or_else(|| caps.get(3));
        let key = key.expect("a key group");
        let open = rest + whole.end() - 1;
        // In escaped JSON (`\"a]\"`) the quote is `\"`. Else a backslash escapes one character.
        let escaped_json = whole.as_str().contains("\\\"") || text[open + 1..].starts_with("\\\"");
        let mut depth = 0usize;
        let mut end = text.len();
        let mut quote: Option<char> = None;
        let mut backslashes = 0usize;
        for (i, c) in text[open..].char_indices() {
            if c == '\\' {
                backslashes += 1;
                continue;
            }
            // Backslashes pair up. In escaped JSON a quote delimits when 1 (mod 4) backslashes
            // come before it (`\"`). Three (`\\\"`) are an escaped quote in the value.
            let n = std::mem::take(&mut backslashes);
            let is_quote = (c == '"' || c == '\'')
                && if escaped_json {
                    n % 4 == 1
                } else {
                    n.is_multiple_of(2)
                };
            match quote {
                Some(q) => {
                    if is_quote && c == q {
                        quote = None;
                    }
                }
                None => match c {
                    _ if is_quote => quote = Some(c),
                    '[' | '{' => depth += 1,
                    ']' | '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = open + i + 1;
                            break;
                        }
                    }
                    _ => {}
                },
            }
        }
        out.push_str(&text[rest..rest + whole.start()]);
        out.push_str(key.as_str());
        out.push_str(": [REDACTED]");
        rest = end;
    }
    out.push_str(&text[rest..]);
    out
}

/// A part of the text to redact: the key stays, and `[REDACTED]` takes the place of the rest.
struct Span {
    start: usize,
    end: usize,
    key: std::ops::Range<usize>,
    separator: &'static str,
    /// A later match that ends up to here finds the same value again. It is not used.
    covers: usize,
}

/// Regex for the text after the last `:` or `=` of a match, when the value there can go on after
/// the match: nothing, or the start of a quoted value, also in wrappers (`Some("a`).
fn open_value_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(r#"^\s*(?:(?:[A-Za-z_][A-Za-z0-9_:]*)?\(\s*)*\\*(?:["']|$)"#)
            .expect("valid regex")
    })
}

/// Adds the matches of one rule to `spans`. Group 1 of `regex` is the key.
///
/// The value of a match can end in the next key (`secret:\npassword: x`, `token=x;secret = y`), or
/// in the next key and the start of its quoted value (`token=x&token="a b"`). Then the search goes
/// on at that key, so its value is found too.
fn find_spans(
    text: &str,
    regex: &Regex,
    separator: &'static str,
    keep: fn(&str, &regex::Captures) -> bool,
    spans: &mut Vec<Span>,
) {
    let is_key = |c: char| c.is_ascii_alphanumeric() || "_-\"'\\".contains(c);
    let mut at = 0;
    while let Some(caps) = regex.captures_at(text, at) {
        let whole = caps.get(0).expect("group 0");
        let key = caps.get(1).expect("key group").range();
        at = whole.end();
        let value = &text[key.end..at];
        // The separator of this key. A `Bearer x` match has none.
        let own = value.len()
            - value
                .trim_start_matches([' ', '\t', '\r', '\n', '"', '\'', '\\'])
                .len();
        let own = own + usize::from(value[own..].starts_with([':', '=']));
        if let Some(last) = value[own..].rfind([':', '=']).map(|i| own + i) {
            if open_value_regex().is_match(&value[last + 1..]) {
                let before = text[..key.end + last].trim_end();
                let next_key = before.trim_end_matches(is_key).len();
                at = next_key.max(key.end + own);
            }
        }
        // The value can also take in the name of the next key only (`token=x;secret = y`).
        if text[whole.end()..].trim_start().starts_with([':', '=']) {
            let next_key = text[..whole.end()].trim_end_matches(is_key).len();
            at = at.min(next_key.max(key.end + own));
        }
        if keep(text, &caps) {
            // The text after the key can have the next key.
            at = key.end;
        } else {
            spans.push(Span {
                start: whole.start(),
                end: whole.end(),
                key,
                separator,
                covers: 0,
            });
        }
    }
}

/// Redacts the values of all secret keys. Each rule reads the same text, and the matches that
/// overlap become one. So the value of one key cannot hide the next key from its rule
/// (`Authorization: x\nX-Api-Key: y`).
fn redact_key_values(text: &str) -> String {
    let all = |_: &str, _: &regex::Captures| false;
    let mut spans = Vec::new();
    // For matches with the same start, the first rule gives the key and the separator.
    find_option_spans(text, word_option_regex(), false, &mut spans);
    find_option_spans(text, line_option_regex(), false, &mut spans);
    find_option_spans(text, named_option_regex(), true, &mut spans);
    find_spans(text, authorization_regex(), ": ", all, &mut spans);
    find_spans(text, secret_value_regex(), "=", all, &mut spans);
    find_spans(text, named_value_regex(), "=", is_count, &mut spans);
    find_spans(text, listed_value_regex(text), "=", all, &mut spans);
    find_spans(text, line_value_regex(), ": ", all, &mut spans);
    find_spans(text, auth_header_regex(), ": ", is_option, &mut spans);
    spans.sort_by_key(|s| s.start);

    let mut out = String::with_capacity(text.len());
    let (mut done, mut covered) = (0, 0);
    for span in &spans {
        if span.end <= covered {
            continue;
        }
        if span.start >= done {
            covered = span.covers;
            out.push_str(&text[done..span.start]);
            out.push_str(&text[span.key.clone()]);
            out.push_str(span.separator);
            out.push_str("[REDACTED]");
        }
        done = done.max(span.end);
    }
    out.push_str(&text[done..]);
    out
}

// ============================================================================
// Error Sanitization
// ============================================================================

/// The caller of the shared rules. The rules for credentials and secrets are the same for both.
/// Only the rules for addresses and plain words are different.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Profile {
    /// `sanitize_error`: all IP addresses with their ports, MongoDB connection strings and the
    /// words `username` and `password` go too.
    Core,
    /// kit-http `sanitize_error_message`: only internal addresses go, and the port stays.
    Http,
}

/// The one implementation of the redaction rules (#1586).
fn redact(error_msg: &str, profile: Profile) -> String {
    // Remove PEM private keys first: a block has many lines, and it needs no key name
    let mut sanitized = pem_private_key_regex()
        .replace_all(error_msg, "[REDACTED]")
        .to_string();

    if profile == Profile::Core {
        // Remove MongoDB connection strings
        sanitized = connection_string_regex()
            .replace_all(&sanitized, "[CONNECTION_STRING_REDACTED]")
            .to_string();
    }

    // Remove URL user info (`user:password@` and `token@`), keep the scheme
    sanitized = url_user_info_regex()
        .replace_all(&sanitized, "$1[REDACTED]@")
        .to_string();

    match profile {
        Profile::Core => {
            sanitized = redact_ipv6(&sanitized);
            sanitized = redact_ipv4(&sanitized, internal_ip_regex(), "[INTERNAL_IP]");
            sanitized = redact_ipv4(&sanitized, ip_address_regex(), "[IP_REDACTED]");
        }
        Profile::Http => {
            sanitized = redact_ipv4(&sanitized, http_internal_ipv4_regex(), "[INTERNAL_IP]");
            sanitized = http_internal_ipv6_regex()
                .replace_all(&sanitized, "[INTERNAL_IP]")
                .to_string();
        }
    }

    // Remove JSON arrays and objects that are the value of a secret key
    sanitized = redact_bracket_values(&sanitized);

    // Remove the values of secret keys, and auth headers and tokens
    sanitized = redact_key_values(&sanitized);

    if profile == Profile::Core {
        // Replace the words `username` and `password` (#1095). Other words that contain
        // `auth` stay.
        sanitized = sanitized
            .replace("username", "[USERNAME_REDACTED]")
            .replace("password", "[PASSWORD_REDACTED]");
    }

    sanitized
}

/// Sanitizes an error message by removing sensitive information.
///
/// # Arguments
/// * `error_msg` - The original error message
/// * `debug_mode` - If true, returns the original message (for development)
///
/// # Returns
/// Sanitized error message safe for production logging
///
/// # Security
/// kit-http `sanitize_error_message` uses the same rules for credentials and secrets.
/// Removes:
/// - MongoDB connection strings (`mongodb://...`, `mongodb+srv://...`)
/// - The user info of a URL with any scheme (`user:password@host`, `token@host`). The user info
///   runs to the last '@' before '/' or white space. After `name:` a '/' does not end it, because
///   a password can hold one, so a URL with a port and an '@' in its path loses its host. The
///   scheme stays. The rest of a URL without user info stays.
/// - IPv4 and IPv6 addresses, and their ports (`10.0.0.1:80`, `[fd00::1]:5432`). An IPv4 address
///   is found next to a letter, `_` or CJK text too. A bare IPv6 address is found after
///   `word:` and next to CJK text. It has no port, as `fe80::1:80` is one address.
/// - Values of `password`, `passwd`, `pwd` and `secret` keys (`password=...`, `secret: ...`),
///   also in JSON form (`"password":"..."`) and when the value is quoted and has spaces.
///   A quoted value without a closing quote goes to the end of the text.
/// - Values of `token` and `api_key` keys (also `token_id=...`), bearer tokens and
///   `Authorization:` headers, in the same forms. An auth scheme or another token key between
///   the key and the value does not hide the value (`token: Bearer X`, `Bearer token: X`).
/// - Values of keys that contain `token`, `api_key`, `apikey`, `authorization` or `bearer` with
///   a plural `s` or a camelCase, snake or kebab suffix, and any prefix (`api_keys=X`,
///   `access_tokens=X`, `tokenValue=X`, `apiKeyValue: X`, `refreshTokens: X`). A value of such a
///   key that is only digits stays (`max_tokens: 4096`, `total_tokens=12`, also
///   `tokens=123`). After a command line option, digits stay only when the name tells a number
///   of tokens (`--max-tokens 4096`).
///   A word that only starts with a key word (`tokenizer=bpe`) stays.
/// - Values of keys that contain `private_key`, `access_key`, `credential`, `session_id`,
///   `cookie` (also `Set-Cookie`) or `passphrase`, with `:` or `=` after the key, and the same
///   suffixes and prefixes (`sessionId=X`, `aws-access-key: X`). An unquoted `cookie` or
///   `passphrase` value goes to the end of the line. This list is closed: the value of another
///   key name stays. The keys `key`, `session`, `access`, `public_key`, `primary_key`,
///   `foreign_key` and `key_id` are not secret keys.
/// - The value after `API key:`, `access key:`, `private key:`, `secret key:` and `session id:`,
///   with a space in the name.
/// - The value of each of these keys in a command line option (`--password X`,
///   `"--client-secret", "X"`). Between other keys and their values a space is not enough. The
///   value of `cookie`, `passphrase` and `authorization` goes to the next option or to the end of
///   the line. An option that ends in `-file`, `-path` or `-stdin` and a placeholder such as
///   `<PASSWORD>` stay. A word of a sentence looks like a value, so it goes
///   (`--password requires a value`).
/// - A PEM private key block, also without a key name. A block without its END line goes to the
///   end of the text.
/// - A quoted value inside wrappers (`Some("x")`, `Box::new("x")`), also in the pretty
///   `{:#?}` form, and a JSON array or object or a Debug struct after a secret key.
/// - The lower-case words `username` and `password`, anywhere in the text. They become
///   `[USERNAME_REDACTED]` and `[PASSWORD_REDACTED]`.
///
/// This is a best-effort last line of defence: do not put a secret in an error text.
/// `docs/threat-model.md` in the repository lists the forms that it covers and those that it does
/// not cover, for example a percent-encoded value or a bare key without a name.
///
/// Use it one time for each text. A second pass reads `[REDACTED]` as a value and can remove
/// characters next to it.
///
/// The time is linear in the length of the text. A text that is not ASCII takes longer.
///
/// # Example
/// ```
/// use kit_core::error_utils::sanitize_error;
///
/// let error = "Failed to connect to mongodb://user:pass@localhost:27017/mydb";
/// let sanitized = sanitize_error(error, false);
/// assert!(!sanitized.contains("user:pass"));
/// assert!(!sanitized.contains("localhost"));
/// ```
pub fn sanitize_error(error_msg: &str, debug_mode: bool) -> String {
    if debug_mode {
        return error_msg.to_string();
    }
    redact(error_msg, Profile::Core)
}

/// Convenience wrapper that always sanitizes (production mode).
///
/// Use this when you don't have access to a config or always want sanitization.
pub fn sanitize_error_message(error_msg: &str) -> String {
    sanitize_error(error_msg, false)
}

/// Not public API. kit-http `sanitize_error_message` calls it. It applies the shared rules with
/// the kit-http address rules: only internal addresses go, their port stays, and the words
/// `username` and `password` stay.
#[doc(hidden)]
pub fn sanitize_error_for_kit_http(error_msg: &str) -> String {
    redact(error_msg, Profile::Http)
}

// ============================================================================
// Error Categorization
// ============================================================================

/// Categorizes an error based on its message.
///
/// # Arguments
/// * `error_msg` - The error message to categorize
///
/// # Returns
/// ErrorCategory indicating the type of error
///
/// # Examples
///
/// ```
/// use kit_core::{categorize_error, ErrorCategory};
///
/// assert_eq!(categorize_error("request timed out"), ErrorCategory::Timeout);
/// assert_eq!(categorize_error("something else"), ErrorCategory::Unknown);
/// ```
pub fn categorize_error(error_msg: &str) -> ErrorCategory {
    let lowercase = error_msg.to_lowercase();

    if lowercase.contains("connection")
        || lowercase.contains("network")
        || lowercase.contains("dns")
    {
        ErrorCategory::Connection
    } else if lowercase.contains("auth")
        || lowercase.contains("unauthorized")
        || lowercase.contains("permission")
    {
        ErrorCategory::Authentication
    } else if lowercase.contains("timeout") || lowercase.contains("timed out") {
        ErrorCategory::Timeout
    } else if lowercase.contains("invalid") || lowercase.contains("validation") {
        ErrorCategory::Validation
    } else if lowercase.contains("query") || lowercase.contains("operation") {
        ErrorCategory::Operation
    } else {
        ErrorCategory::Unknown
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_takes_linear_time_on_a_long_run_next_to_a_colon() {
        let n = 1usize << 19;
        for input in [
            ".".repeat(2 * n) + ":",
            "0".repeat(n) + ":" + &".".repeat(n),
        ] {
            let start = std::time::Instant::now();
            assert_eq!(sanitize_error(&input, false), input);
            assert!(start.elapsed() < std::time::Duration::from_secs(2));
        }
    }

    #[test]
    fn sanitize_redacts_ipv6_after_a_word_that_ends_in_a_hex_letter() {
        for (input, want) in [
            (
                "connect to remote:fe80::1",
                "connect to remote:[IP_REDACTED]",
            ),
            ("node:2001:db8::5", "node:[IP_REDACTED]"),
            ("source:fe80::1", "source:[IP_REDACTED]"),
            ("device:fe80::1.", "device:[IP_REDACTED]."),
            ("std::io::Error", "std::io::Error"),
            ("de::Error", "de::Error"),
        ] {
            assert_eq!(sanitize_error(input, false), want, "{input}");
        }
    }

    #[test]
    fn sanitize_redacts_ipv6_next_to_cjk_text() {
        for (input, want) in [
            ("连接2001:db8::1失败", "连接[IP_REDACTED]失败"),
            ("连接fe80::1失败", "连接[IP_REDACTED]失败"),
            ("地址::1失败", "地址[IP_REDACTED]失败"),
            ("连接[fd00::1]:5432失败", "连接[IP_REDACTED]失败"),
            ("std::io::Error", "std::io::Error"),
        ] {
            assert_eq!(sanitize_error(input, false), want, "{input}");
        }
    }

    /// A value can touch the name of the next key, with white space only before the `=`.
    #[test]
    fn sanitize_finds_a_key_that_touches_the_value_before_it() {
        let keys = ["password", "api_key", "refreshToken", "Authorization"];
        let keys = keys
            .iter()
            .chain(&["session_id", "Cookie", "client_secret"]);
        for first in keys.clone() {
            for second in keys.clone() {
                for value in ["x1", "\"x1\"", "Bearer x1", "{\"a\":\"x1\"}"] {
                    for join in [";", "&", ")", "}"] {
                        for equals in ["=", " = ", " : ", "\n="] {
                            let text = format!("{first}={value}{join}{second}{equals}Zq9 end");
                            for out in [
                                sanitize_error_message(&text),
                                sanitize_error_for_kit_http(&text),
                            ] {
                                assert!(!out.contains("Zq9"), "{text:?} -> {out:?}");
                            }
                        }
                    }
                }
            }
        }
        // A key that is not secret keeps its value.
        assert_eq!(
            sanitize_error_message("token=x1;port = 80"),
            "token: [REDACTED] = 80"
        );
    }

    #[test]
    fn sanitize_redacts_to_the_end_when_a_quoted_value_has_no_closing_quote() {
        for input in [
            r#"bad body {"password":"correct horse battery"#,
            r#"token="correct horse battery"#,
            r#"secret: 'correct horse battery"#,
            r#"Authorization: "Bearer abc def"#,
            r#"{\"password\":\"correct horse battery"#,
            r#"api_key: "correct horse battery"#,
        ] {
            let out = sanitize_error(input, false);
            for word in ["correct", "horse", "battery", "def"] {
                assert!(!out.contains(word), "{input}: {out}");
            }
        }
    }

    #[test]
    fn sanitize_removes_value_in_escaped_json() {
        for key in [
            "password",
            "secret",
            "pwd",
            "token",
            "api_key",
            "authorization",
        ] {
            let input = format!(r#"x {{\"{key}\":\"v4lue w0rd\"}}"#);
            let out = sanitize_error(&input, false);
            assert!(!out.contains("v4lue"), "{key}: {out}");
            assert!(!out.contains("w0rd"), "{key}: {out}");
        }
    }

    #[test]
    fn sanitize_removes_quoted_value_with_escaped_quote() {
        for key in ["password", "secret", "token", "api_key", "authorization"] {
            let input = format!(r#"bad body {{"{key}":"ab\"cd ef"}}"#);
            let out = sanitize_error(&input, false);
            assert!(!out.contains("cd ef"), "{key}: {out}");
            assert!(!out.contains("ab"), "{key}: {out}");
        }
        let out = sanitize_error(r#"{"authorization":"Bearer a\"bc"}"#, false);
        assert!(!out.contains("bc"), "{out}");
    }

    #[test]
    fn sanitize_removes_escaped_json_value_with_escaped_quote() {
        for key in ["password", "secret", "token", "api_key", "authorization"] {
            let input = format!(r#"x {{\"{key}\":\"ab\\\"cd ef\"}} y"#);
            let out = sanitize_error(&input, false);
            assert!(!out.contains("cd ef"), "{key}: {out}");
            assert!(!out.contains("ab"), "{key}: {out}");
            // The value may end in an escaped backslash. Then `\"` closes it.
            let input = format!(r#"x {{\"{key}\":\"ab\\\\\"}} keep"#);
            let out = sanitize_error(&input, false);
            assert!(!out.contains("ab"), "{key}: {out}");
            assert!(out.contains("keep"), "{key}: {out}");
        }
    }

    #[test]
    fn sanitize_removes_escaped_json_bracket_value_with_escaped_quote() {
        for key in ["password", "secret", "token", "api_key", "authorization"] {
            let input = format!(r#"{{\"{key}\": [\"a\\\"]\", \"s3cr3t\"]}}"#);
            let out = sanitize_error(&input, false);
            assert!(!out.contains("s3cr3t"), "{key}: {out}");
        }
    }

    #[test]
    fn sanitize_removes_ipv4_that_touches_a_letter_or_cjk_text() {
        for (input, expected) in [
            ("连接10.0.0.5:5432失败", "连接[INTERNAL_IP]失败"),
            ("db_10.0.0.5 down", "db_[INTERNAL_IP] down"),
            ("地址 10.0.0.5:5432失败", "地址 [INTERNAL_IP]失败"),
            ("连接8.8.8.8失败", "连接[IP_REDACTED]失败"),
            ("at 12:34:56", "at 12:34:56"),
            ("v1.2.3.4567", "v1.2.3.4567"),
            ("n 1110.0.0.5", "n 1110.0.0.5"),
        ] {
            assert_eq!(sanitize_error(input, false), expected, "input: {input}");
        }
    }

    #[test]
    fn sanitize_removes_whole_private_ipv4_address_and_port() {
        for (input, expected) in [
            ("at 10.0.0.7:80", "at [INTERNAL_IP]"),
            ("at 172.16.0.1:80", "at [INTERNAL_IP]"),
            ("at 192.168.1.1:80", "at [INTERNAL_IP]"),
            (
                "connect to 10.1.2.3:5432 failed",
                "connect to [INTERNAL_IP] failed",
            ),
            ("at 10.1.2.3", "at [INTERNAL_IP]"),
            ("at 11.0.0.1", "at [IP_REDACTED]"),
        ] {
            assert_eq!(sanitize_error(input, false), expected, "input: {input}");
        }
    }

    #[test]
    fn sanitize_removes_url_user_info_without_a_colon() {
        let sanitized = sanitize_error(
            "clone failed: https://ghp_abcdef123456@host.example/org/repo",
            false,
        );
        assert!(!sanitized.contains("ghp_abcdef123456"), "{sanitized}");
        assert_eq!(
            sanitized,
            "clone failed: https://[REDACTED]@host.example/org/repo"
        );
    }

    #[test]
    fn sanitize_removes_url_user_info_when_the_scheme_touches_text() {
        for (input, want) in [
            (
                "连接postgres://admin:s3cr3t@db.example/app失败",
                "连接postgres://[REDACTED]@db.example/app失败",
            ),
            ("db_https://u:p@h/x", "db_https://[REDACTED]@h/x"),
            ("x1https://u:p@h/x", "x1https://[REDACTED]@h/x"),
            ("连接https://tok@h/x", "连接https://[REDACTED]@h/x"),
        ] {
            assert_eq!(sanitize_error(input, false), want, "{input}");
        }
    }

    #[test]
    fn sanitize_redacts_every_kind_next_to_cjk_text() {
        for (input, secret) in [
            ("连接mongodb://u:pw9x@h:27017/db失败", "pw9x"),
            ("连接mongodb+srv://u:pw9x@h/db失败", "pw9x"),
            ("连接ftp://u:pw9x@h/x失败", "pw9x"),
            ("失败password=pw9x", "pw9x"),
            ("失败 secret: pw9x 结束", "pw9x"),
            ("失败pwd=pw9x", "pw9x"),
            ("失败passwd=pw9x", "pw9x"),
            ("失败token=pw9x", "pw9x"),
            ("失败api_key=pw9x", "pw9x"),
            ("失败bearer pw9x", "pw9x"),
            ("失败Authorization: Bearer pw9x", "pw9x"),
            ("失败authorization=pw9x", "pw9x"),
            ("失败{\"password\":\"pw9x\"}结束", "pw9x"),
            ("失败password=[\"pw9x\"]", "pw9x"),
            ("失败_token=pw9x", "pw9x"),
            ("失败10.1.2.3结束", "10.1.2.3"),
            ("失败8.8.4.4结束", "8.8.4.4"),
            ("失败[fd00::7]:5432结束", "fd00::7"),
            ("失败fd00::7结束", "fd00::7"),
        ] {
            let out = sanitize_error(input, false);
            assert!(!out.contains(secret), "{input}: {out}");
        }
        assert_eq!(
            sanitize_error("失败username和password结束", false),
            "失败[USERNAME_REDACTED]和[PASSWORD_REDACTED]结束"
        );
    }

    #[test]
    fn sanitize_keeps_the_scheme_of_a_url_with_credentials() {
        assert_eq!(
            sanitize_error("http://u:p@h/x", false),
            "http://[REDACTED]@h/x"
        );
        assert_eq!(
            sanitize_error("ssh://u:p@h/x", false),
            "ssh://[REDACTED]@h/x"
        );
    }

    #[test]
    fn test_sanitize_mongodb_connection_string() {
        let error = "Failed to connect to mongodb://user:pass@localhost:27017/mydb";
        let sanitized = sanitize_error(error, false);
        assert!(!sanitized.contains("mongodb://"));
        assert!(!sanitized.contains("user:pass"));
        assert!(sanitized.contains("[CONNECTION_STRING_REDACTED]"));
    }

    #[test]
    fn test_sanitize_https_credentials() {
        let error = "Connection failed to https://user:password@api.example.com/path";
        let sanitized = sanitize_error(error, false);
        assert!(!sanitized.contains("password"));
        assert!(sanitized.contains("[REDACTED]"));
    }

    #[test]
    fn test_sanitize_url_password_with_at_sign() {
        let sanitized = sanitize_error("x postgres://admin:p@ss@db.example/app", false);
        assert_eq!(sanitized, "x postgres://[REDACTED]@db.example/app");
        let sanitized = sanitize_error("x https://u:hunter2@prod-key-9@host/p", false);
        assert_eq!(sanitized, "x https://[REDACTED]@host/p");
        // A password can hold a '/' that is not encoded (#1688).
        for (input, expected) in [
            (
                "x postgres://admin:p/ss@db/app",
                "x postgres://[REDACTED]@db/app",
            ),
            ("x redis://:a/b@h:6379/0", "x redis://[REDACTED]@h:6379/0"),
            ("x https://u:p@a/b@h/x", "x https://[REDACTED]@h/x"),
            ("x https://u:p@a\"b@h/x", "x https://[REDACTED]@h/x"),
            ("x https://u:p/a@b\"c@h/x", "x https://[REDACTED]@h/x"),
            (
                r#"{"url":"https://h:1/x","to":"a@b"}"#,
                r#"{"url":"https://h:1/x","to":"a@b"}"#,
            ),
            ("get https://h/@scope/pkg", "get https://h/@scope/pkg"),
        ] {
            assert_eq!(sanitize_error(input, false), expected);
            assert_eq!(sanitize_error_for_kit_http(input), expected);
        }
        // An '@' after the host part is not user info.
        let sanitized = sanitize_error("x https://[::1]:80/p@q", false);
        assert_eq!(sanitized, "x https://[IP_REDACTED]/p@q");
        let sanitized = sanitize_error("see https://host/p?mail=a@b.c", false);
        assert_eq!(sanitized, "see https://host/p?mail=a@b.c");
    }

    #[test]
    fn test_sanitize_internal_ip() {
        let error = "Cannot connect to 192.168.1.100:8080";
        let sanitized = sanitize_error(error, false);
        assert!(sanitized.contains("[INTERNAL_IP]"));
        assert!(!sanitized.contains("192.168.1.100"));
    }

    #[test]
    fn test_sanitize_error_message_matches_production_mode() {
        let error = "login failed: bad password";
        assert_eq!(sanitize_error_message(error), sanitize_error(error, false));
        assert_eq!(
            sanitize_error_message(error),
            "login failed: bad [PASSWORD_REDACTED]"
        );
    }

    #[test]
    fn test_sanitize_auth_header() {
        let error = "Request failed with Authorization: Bearer secret-token-123";
        let sanitized = sanitize_error(error, false);
        assert!(!sanitized.contains("secret-token-123"));
        assert!(sanitized.contains("[REDACTED]"));
    }

    #[test]
    fn test_sanitize_readme_example_removes_password_value() {
        let sanitized = sanitize_error("connect failed: password=hunter2", false);
        assert!(!sanitized.contains("hunter2"));
        assert_eq!(sanitized, "connect failed: [PASSWORD_REDACTED]=[REDACTED]");
    }

    #[test]
    fn test_sanitize_secret_key_values() {
        for (error, value) in [
            ("login failed: Password: hunter2", "hunter2"),
            ("db error passwd=s3cr3t", "s3cr3t"),
            ("db error PWD = abc123", "abc123"),
            ("oauth failed: client_secret=xyz789", "xyz789"),
            ("config secret: topsecret", "topsecret"),
            ("config error: secret_key=abc123", "abc123"),
            ("aws_secret_access_key = wJalrXUtnFEMI", "wJalrXUtnFEMI"),
            (r#"{"secret_key":"abc123"}"#, "abc123"),
        ] {
            let sanitized = sanitize_error(error, false);
            assert!(!sanitized.contains(value), "{error} -> {sanitized}");
            assert!(sanitized.contains("[REDACTED]"), "{error} -> {sanitized}");
        }
    }

    #[test]
    fn test_sanitize_token_and_api_key_values() {
        for (error, value) in [
            ("request failed: token=tok-123", "tok-123"),
            ("request failed: api_key: key-456", "key-456"),
            ("request failed: API-KEY=key-789", "key-789"),
        ] {
            let sanitized = sanitize_error(error, false);
            assert!(!sanitized.contains(value), "{error} -> {sanitized}");
            assert!(sanitized.contains("[REDACTED]"), "{error} -> {sanitized}");
        }
    }

    #[test]
    fn test_sanitize_authorization_header_with_any_scheme() {
        for (error, value) in [
            ("401 with Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
            ("401 with authorization: Digest abc", "abc"),
            ("401 with Authorization: rawtoken42", "rawtoken42"),
            (
                "401 Authorization: AWS4-HMAC-SHA256 Credential=AKIAEXAMPLE/20250101/us-east-1/s3/aws4_request, SignedHeaders=host, Signature=fe5f80f77d5fa3beca038a248ff027",
                "fe5f80f77d5fa3beca038a248ff027",
            ),
            (
                r#"Authorization: Digest username="bob", realm="x", nonce="n", response="6629fae49393a05397450978507c4ef1""#,
                "6629fae49393a05397450978507c4ef1",
            ),
        ] {
            let sanitized = sanitize_error(error, false);
            assert!(!sanitized.contains(value), "{error} -> {sanitized}");
            assert!(sanitized.contains("[REDACTED]"), "{error} -> {sanitized}");
        }
    }

    /// The value of a secret key is redacted when it is a JSON array or object (#1174).
    #[test]
    fn sanitize_secret_with_json_array_or_object_value() {
        for (input, secret) in [
            (r#"{"password":["hunter2"]}"#, "hunter2"),
            (r#"{"token": ["abc123"]}"#, "abc123"),
            (r#"api_key: ["k-999"]"#, "k-999"),
            (r#"{"client_secret": {"value": "s3cr3t"}}"#, "s3cr3t"),
            ("{'password': ['hunter2']}", "hunter2"),
            ("password=[ hunter2 ]", "hunter2"),
            ("password=[a, [b], c] tail", "c]"),
            (r#"x token: ["unclosed", "tail9""#, "tail9"),
            (r#"{"token": ["a]", "s3cr3t"]}"#, "s3cr3t"),
            (
                r#"{"secret": {"note": "x}", "key": "s3cr3t value"}}"#,
                "s3cr3t",
            ),
            (r#"{"password": ["p]q", "rest9"]}"#, "rest9"),
            (r#"{"token": ["a\"]", "s3cr3t"]}"#, "s3cr3t"),
            (r#"{\"token\": [\"a]\", \"s3cr3t\"]}"#, "s3cr3t"),
            ("{'token': ['a]', 's3cr3t']}", "s3cr3t"),
        ] {
            let out = sanitize_error(input, false);
            assert!(!out.contains(secret), "{input} -> {out}");
        }
        let out = sanitize_error(r#"secret: ["a"] ok"#, false);
        assert!(out.ends_with("ok"), "{out}");
        let out = sanitize_error(r#"token: ["a]", "b"] ok"#, false);
        assert!(out.ends_with(" ok"), "{out}");
    }

    #[test]
    fn sanitize_removes_ipv6_addresses() {
        for (input, expected) in [
            (
                "connect to [fd00::1]:5432 failed",
                "connect to [IP_REDACTED] failed",
            ),
            ("at [2001:db8::1]", "at [IP_REDACTED]"),
            ("at 2001:db8:0:0:0:0:0:1 now", "at [IP_REDACTED] now"),
            ("peer fe80::1 gone", "peer [IP_REDACTED] gone"),
            ("peer ::1", "peer [IP_REDACTED]"),
            ("peer ::ffff:10.0.0.1", "peer [IP_REDACTED]"),
            ("connected to 2001:db8::1.", "connected to [IP_REDACTED]."),
            (
                "connect fe80::1: connection refused",
                "connect [IP_REDACTED]: connection refused",
            ),
            ("peer addr:fe80::1", "peer addr:[IP_REDACTED]"),
            ("connected to 2001:db8::.", "connected to [IP_REDACTED]."),
            (
                "connect fe80::: connection refused",
                "connect [IP_REDACTED]: connection refused",
            ),
            ("peer addr:2001:db8::.", "peer addr:[IP_REDACTED]."),
        ] {
            assert_eq!(sanitize_error(input, false), expected, "{input}");
        }
        // Text that is not an IPv6 address stays.
        for input in [
            "at 12:34:56 on [list]",
            "std::io::Error",
            "de::Error",
            "see [a:b:c]",
            "a:b",
        ] {
            assert_eq!(sanitize_error(input, false), input, "{input}");
        }
    }

    #[test]
    fn test_debug_mode_preserves_details() {
        let error = "Failed to connect to mongodb://user:pass@localhost:27017/mydb";
        let sanitized = sanitize_error(error, true);
        assert_eq!(sanitized, error);
    }

    #[test]
    fn test_categorize_connection_error() {
        assert_eq!(
            categorize_error("Connection refused"),
            ErrorCategory::Connection
        );
        assert_eq!(
            categorize_error("Network timeout"),
            ErrorCategory::Connection
        );
        assert_eq!(
            categorize_error("DNS resolution failed"),
            ErrorCategory::Connection
        );
    }

    #[test]
    fn test_categorize_auth_error() {
        assert_eq!(
            categorize_error("Authentication failed"),
            ErrorCategory::Authentication
        );
        assert_eq!(
            categorize_error("Unauthorized access"),
            ErrorCategory::Authentication
        );
    }

    #[test]
    fn test_categorize_timeout_error() {
        assert_eq!(
            categorize_error("Operation timed out"),
            ErrorCategory::Timeout
        );
    }

    #[test]
    fn test_categorize_validation_error() {
        assert_eq!(
            categorize_error("Invalid field name"),
            ErrorCategory::Validation
        );
    }

    #[test]
    fn test_categorize_unknown_error() {
        assert_eq!(
            categorize_error("Something went wrong"),
            ErrorCategory::Unknown
        );
    }

    /// A key word in prose before a JSON object must not hide the JSON key (#1028).
    #[test]
    fn sanitize_json_secret_after_a_prose_key_word() {
        for (input, secret) in [
            (r#"invalid token {"token": "x y"}"#, "x y"),
            (r#"invalid token {"token":"ab cd"}"#, "cd"),
            (r#"invalid bearer {"token": "s3cr3t"}"#, "s3cr3t"),
            (r#"bad api_key {"api_key": "k 1 2"}"#, "k 1"),
            (r#"bad password: {"password": "a b"}"#, "a b"),
            (r#"bad token: ["x", {"token": "p q"}]"#, "p q"),
        ] {
            let out = sanitize_error(input, false);
            assert!(!out.contains(secret), "{input} -> {out}");
        }
    }

    /// A secret value may start with `{` or `[`. It is not JSON, and it must not stay.
    #[test]
    fn sanitize_secret_value_that_starts_with_a_bracket() {
        for (input, secret) in [
            ("login failed: password=[Xk9q2", "Xk9q2"),
            ("oauth: client_secret={s3cr3t}", "s3cr3t"),
            ("api_key: {k3y-123}", "k3y-123"),
            ("token: [abc]", "abc"),
            ("bearer [abc]", "abc"),
        ] {
            let out = sanitize_error(input, false);
            assert!(!out.contains(secret), "{input} -> {out}");
        }
    }

    #[test]
    fn test_sanitize_authorization_json_object_or_array() {
        for error in [
            r#"bad body {"authorization": {"scheme": "Basic", "credentials": "dXNlcjpwYXNz"}}"#,
            r#"bad body {"authorization": ["Basic", "x", "dXNlcjpwYXNz"]}"#,
            r#"bad body {\"authorization\": {\"scheme\": \"Basic\", \"credentials\": \"dXNlcjpwYXNz\"}}"#,
        ] {
            let sanitized = sanitize_error(error, false);
            assert!(
                !sanitized.contains("dXNlcjpwYXNz"),
                "{error} -> {sanitized}"
            );
        }
    }

    #[test]
    fn test_sanitize_json_form_secrets() {
        for error in [
            r#"bad body {"password":"hunter2"}"#,
            r#"bad body {"token": "abc123"}"#,
            r#"bad body {"secret" : "s3cr3t"}"#,
            r#"bad body {"api_key":"k-999"}"#,
            r#"request failed: {"authorization": "Basic dXNlcjpwYXNz"}"#,
            r#"request failed: {"Authorization":"Digest abc def"}"#,
        ] {
            let sanitized = sanitize_error(error, false);
            for leak in [
                "hunter2",
                "abc123",
                "s3cr3t",
                "k-999",
                "dXNlcjpwYXNz",
                "abc def",
            ] {
                assert!(!sanitized.contains(leak), "{error} -> {sanitized}");
            }
        }
    }

    #[test]
    fn test_sanitize_suffixed_secret_key_with_bracket_value() {
        for error in [
            r#"{"secret_key": ["hunter2"]}"#,
            r#"aws_secret_access_key: {"v": "hunter2"}"#,
            r#"{"password_hash": ["hunter2"]}"#,
        ] {
            let sanitized = sanitize_error(error, false);
            assert!(!sanitized.contains("hunter2"), "{error} -> {sanitized}");
            assert!(sanitized.contains("[REDACTED]"), "{error} -> {sanitized}");
        }
    }

    #[test]
    fn test_sanitize_quoted_values_with_spaces() {
        for error in [
            r#"password="correct horse battery""#,
            "secret: 'correct horse battery'",
            r#"token="correct horse battery""#,
        ] {
            let sanitized = sanitize_error(error, false);
            assert!(!sanitized.contains("horse"), "{error} -> {sanitized}");
            assert!(!sanitized.contains("battery"), "{error} -> {sanitized}");
        }
    }

    #[test]
    fn test_sanitize_keeps_words_that_only_start_with_a_key_word() {
        for text in [
            "tokenizer failed: unexpected EOF",
            "GET https://h.example/v1/token/refresh failed",
            "bearers are listed in the table",
            "api_keyring is empty",
            "author not found",
            "oauth callback failed",
        ] {
            assert_eq!(sanitize_error(text, false), text);
        }
    }

    #[test]
    fn test_sanitize_still_removes_values_after_a_key_word() {
        assert_eq!(sanitize_error("token=abc123", false), "token: [REDACTED]");
        assert_eq!(
            sanitize_error(r#"{"token":"abc123"}"#, false),
            r#"{token: [REDACTED]}"#
        );
        assert_eq!(sanitize_error("bearer abc123", false), "bearer: [REDACTED]");
        assert_eq!(
            sanitize_error("api_key=abc123 failed", false),
            "api_key: [REDACTED] failed"
        );
        let sanitized = sanitize_error("authorization=abc123", false);
        assert!(!sanitized.contains("abc123"), "{sanitized}");
    }

    /// A key word next to the real secret must not take the place of the value (#1586).
    #[test]
    fn sanitize_redacts_a_bearer_token_after_another_key_word() {
        for input in [
            "invalid Bearer token: s3cr3tAAA",
            "invalid bearer token s3cr3tAAA",
            "bad token: Bearer s3cr3tAAA",
            "token=Bearer s3cr3tAAA",
            "X-Auth-Token: Bearer s3cr3tAAA",
            "api_key: Bearer s3cr3tAAA",
            "Authorization: Bearer token: s3cr3tAAA",
        ] {
            let out = sanitize_error(input, false);
            assert!(!out.contains("s3cr3tAAA"), "{input} -> {out}");
        }
        for text in [
            "bearers are listed in the table",
            "tokenizer failed: unexpected EOF",
        ] {
            assert_eq!(sanitize_error(text, false), text);
        }
    }

    /// The `{:#?}` form puts a comma before the closing parenthesis (#1586).
    #[test]
    fn sanitize_redacts_a_pretty_debug_wrapper_value() {
        #[derive(Debug)]
        #[allow(dead_code)]
        struct Config {
            password: Option<String>,
        }
        let pretty = format!(
            "{:#?}",
            Config {
                password: Some("hunter2".into())
            }
        );
        assert!(pretty.contains("Some(\n"), "{pretty}");
        for key in [
            "password",
            "secret",
            "pwd",
            "token",
            "api_key",
            "authorization",
        ] {
            let input = pretty.replace("password", key);
            let out = sanitize_error(&input, false);
            assert!(!out.contains("hunter2"), "{input} -> {out}");
            let input = format!("{key}: Some(\"a b\",) tail");
            let out = sanitize_error(&input, false);
            assert!(
                !out.contains("a b") && !out.contains(" b\""),
                "{input} -> {out}"
            );
            assert!(out.ends_with(" tail"), "{input} -> {out}");
            let input = format!("{key}: Some(\n    Some(\n        \"a b\",\n    ),\n) tail");
            let out = sanitize_error(&input, false);
            assert!(
                !out.contains("a b") && !out.contains(" b\""),
                "{input} -> {out}"
            );
            assert!(out.ends_with(" tail"), "{input} -> {out}");
        }
    }

    /// An open wrapper after each key must not make the scan quadratic (#1586).
    #[test]
    fn sanitize_takes_linear_time_on_repeated_open_wrappers() {
        for unit in [
            "password:( ",
            "token:( ",
            "authorization:( ",
            "secret=Some( ",
            "apiKeys:( ",
            "tokensValue=",
        ] {
            let input = unit.repeat(200_000 / unit.len());
            let start = std::time::Instant::now();
            let out = sanitize_error(&input, false);
            let took = start.elapsed();
            assert!(out.contains("[REDACTED]"), "{unit}");
            assert!(took < std::time::Duration::from_secs(2), "{unit}: {took:?}");
        }
    }

    /// A key word with a plural `s` or a camelCase, snake or kebab prefix or suffix is a key
    /// (#1620).
    #[test]
    fn sanitize_redacts_plural_and_camel_case_token_keys() {
        for (input, expected) in [
            ("api_keys=s3cr3tAAA", "api_keys=[REDACTED]"),
            ("access_tokens=s3cr3tAAA", "access_tokens=[REDACTED]"),
            ("tokenValue=s3cr3tAAA", "tokenValue=[REDACTED]"),
            ("apiKeyValue: s3cr3tAAA", "apiKeyValue=[REDACTED]"),
            (
                "refreshTokens : s3cr3tAAA tail",
                "refreshTokens=[REDACTED] tail",
            ),
            ("tokens = s3cr3tAAA", "tokens=[REDACTED]"),
            ("tokensUsed=s3cr3tAAA", "tokensUsed=[REDACTED]"),
            ("API_KEYS=s3cr3tAAA", "API_KEYS=[REDACTED]"),
            ("apikeys=s3cr3tAAA", "apikeys=[REDACTED]"),
            ("bearer_value=s3cr3tAAA", "bearer_value=[REDACTED]"),
            (
                "authorizationHeader: Basic s3cr3tAAA",
                "authorizationHeader=[REDACTED]",
            ),
            (
                r#"{"accessTokens": "s3cr3tAAA"}"#,
                r#"{accessTokens=[REDACTED]}"#,
            ),
            ("tokens: Bearer 12345", "tokens=[REDACTED]"),
            ("api_keys=123abc", "api_keys=[REDACTED]"),
            ("apiKeys=\"two words\" tail", "apiKeys=[REDACTED] tail"),
            (
                r#"api_keys: ["k1", "s3cr3tAAA"] tail"#,
                "api_keys=[REDACTED] tail",
            ),
        ] {
            assert_eq!(sanitize_error(input, false), expected, "{input}");
            assert_eq!(sanitize_error_for_kit_http(input), expected, "{input}");
        }
        let out = sanitize_error("clientSecret=s3cr3tAAA", false);
        assert!(!out.contains("s3cr3tAAA"), "{out}");
    }

    /// An error text can hold the command line that failed (#1697).
    #[test]
    fn sanitize_redacts_the_value_of_a_command_line_option() {
        for (text, want) in [
            (
                "run --password Xk9 --host h",
                "run --password [REDACTED] --host h",
            ),
            ("--db-password 'a b' x", "--db-password '[REDACTED]' x"),
            ("--password -Xk9", "--password [REDACTED]"),
            (r"--password \Xk9", "--password [REDACTED]"),
            (r#"--password "Xk9"a b"#, "--password [REDACTED] b"),
            (r#"--password "Xk9 b"#, "--password [REDACTED]"),
            (
                r#"["--client-secret", "Xk9"]"#,
                r#"["--client-secret", "[REDACTED]"]"#,
            ),
            (
                r#"["--token","Xk9","-v"]"#,
                r#"["--token","[REDACTED]","-v"]"#,
            ),
            (
                r#""--api-key" "Xk9" "-v""#,
                r#""--api-key" "[REDACTED]" "-v""#,
            ),
            (
                r#"{"cmd": "x --password Xk9"}"#,
                r#"{"cmd": "x --password [REDACTED]"}"#,
            ),
            (
                r#"{"cmd": "x --password 9"}"#,
                r#"{"cmd": "x --password [REDACTED]"}"#,
            ),
            ("run (--password Xk9)", "run (--password [REDACTED]"),
            ("--access-key Xk9\n", "--access-key [REDACTED]\n"),
            (
                "--passphrase Xk9 two --host h",
                "--passphrase [REDACTED] --host h",
            ),
            (
                "--authorization Digest a=\"b\", c=\"Xk9\"\nx",
                "--authorization [REDACTED]\nx",
            ),
            ("--auth-token-value Xk9", "--auth-token-value [REDACTED]"),
            ("--password=Xk9 a", "--password=[REDACTED] a"),
            ("--password {\"a\": \"b Xk9\"} c", "--password=[REDACTED] c"),
        ] {
            assert_eq!(sanitize_error_for_kit_http(text), want);
            let twice = sanitize_error_for_kit_http(want);
            assert!(!twice.contains("Xk9"), "{twice}");
        }
    }

    /// A text about an option is not a command line (#1699).
    #[test]
    fn sanitize_keeps_a_text_about_an_option() {
        for text in [
            "unexpected argument '--password' found",
            "unexpected argument '--token' found",
            "the argument '--api-key' cannot be used with '--bearer'",
            "--token <TOKEN> --access-token --host h",
            "the argument '--password' cannot be used with '--client-secret'",
            r#"["--password", "--token", "--host"]"#,
            "--password --host h",
            "--password '--host' h",
            "usage: --password <PASSWORD> --cookie <COOKIE>",
            "usage: '--password <PASS-WORD>'.",
            "--password-file /run/p --secret_path p --password-stdin x",
            "--max-tokens 4096 x",
            "--max-tokens=4096 --max_new_tokens=5 --max-output-tokens 5",
            "--n_tokens 5 --maxTokens 5 --tokens-used 5 --total-tokens 5",
            "--prompt-tokens 5 --completion-tokens 5 --tokens-per-minute 5",
            "the API key is not valid",
            r#""--max-tokens", "4096""#,
            "no password given",
        ] {
            assert_eq!(sanitize_error_for_kit_http(text), text);
        }
        // The next key has its value.
        let clean = sanitize_error_for_kit_http("'--token' token Xk9");
        assert_eq!(clean, "'--token' token: [REDACTED]");
        let text = r#"["--password", "--token", "Xk9"]"#;
        let want = r#"["--password", "--token", "[REDACTED]"]"#;
        assert_eq!(sanitize_error_for_kit_http(text), want);
    }

    /// The forms that `docs/threat-model.md` promises: each key in each form, with letters and
    /// with digits only (#1699, #1702). A form does not leave this table.
    #[test]
    fn sanitize_knows_each_key_in_each_form() {
        let keys = [
            "password",
            "passwd",
            "pwd",
            "secret",
            "token",
            "api_key",
            "api-key",
            "apikey",
            "authorization",
            "bearer",
            "private_key",
            "access-key",
            "credential",
            "cookie",
            "set-cookie",
            "session_id",
            "passphrase",
        ];
        let affixes = [
            ("", ""),
            ("db-", ""),
            ("x_", ""),
            ("", "s"),
            ("proxy-", "_value"),
            ("my", "Value"),
        ];
        let forms = [
            "K=V",
            "K: V",
            r#""K":"V""#,
            r#"{\"K\": \"V\"}"#,
            "K = 'a V'",
            r#"K: Some("V")"#,
            r#"K: ["a", "V"]"#,
            r#""K": {"a": "V"}"#,
            "K: Bearer V",
        ];
        let options = [
            "--K V",
            "--K=V",
            "--K 'a V'",
            r#"--K "Basic V""#,
            "--K Bearer V",
            "--K Basic V",
            r#"["--K", "V"]"#,
            r#"["--K","V"]"#,
            r#"[\"--K\", \"V\"]"#,
            "'--K' 'V'",
            "[\n  \"--K\",\n  \"V\",\n]",
            r#"{"cmd": "x --K V"}"#,
            "--K -V",
            r#"--K ["a", "V"]"#,
        ];
        let mut names = Vec::new();
        for key in keys {
            names.extend(affixes.map(|(before, after)| format!("{before}{key}{after}")));
            let title = key[..1].to_uppercase() + &key[1..];
            names.extend([key.to_uppercase(), format!("{}s", key.to_uppercase())]);
            names.extend([format!("{title}s"), title]);
        }
        let spaced = [
            "API key",
            "api keys",
            "Access key",
            "private key",
            "secret key",
            "session ID",
        ];
        let check = |form: &str, name: &str, value: &str| {
            let text = form.replace('V', "\u{1}").replace('K', name);
            let text = format!("a {} z", text.replace('\u{1}', value));
            for clean in [
                sanitize_error(&text, false),
                sanitize_error_for_kit_http(&text),
            ] {
                assert!(!clean.contains(value), "{text} -> {clean}");
            }
        };
        for form in forms {
            for name in names.iter().map(String::as_str).chain(spaced) {
                check(form, name, "Zq7w");
            }
            // Without an option, digits after a plural key or a key with a suffix are a count.
            for name in keys.into_iter().chain(spaced) {
                check(form, name, "98712345678");
            }
        }
        for form in options {
            for name in &names {
                check(form, name, "Zq7w");
                check(form, name, "98712345678");
            }
        }
    }

    /// The digits after an option can be a secret. Only an option whose name tells a number of
    /// tokens keeps them (#1702). A part of a word, such as `count` in `account`, does not count.
    #[test]
    fn sanitize_removes_digits_after_an_option_that_is_not_a_count() {
        for name in [
            "Bearers",
            "apikeys",
            "TOKENs",
            "account-tokens",
            "admin-tokens",
            "enum-tokens",
            "superTokens",
            "max-api-keys",
        ] {
            for separator in [" ", "="] {
                let text = format!("a --{name}{separator}98712345678 z");
                let want = format!("a --{name}{separator}[REDACTED] z");
                assert_eq!(sanitize_error_for_kit_http(&text), want);
            }
        }
        // A key that is not a `token` key with a plural or a suffix has no count.
        for name in ["max-token", "max-password", "max-passphrases"] {
            for separator in [" ", "="] {
                let text = format!("a --{name}{separator}98712345678 z");
                let clean = sanitize_error_for_kit_http(&text);
                assert!(!clean.contains("98712345678"), "{text} -> {clean}");
            }
        }
    }

    /// A shell joins a quoted value to the option in front of it (#1702). A quote around the
    /// option itself closes there, so a text about the option stays.
    #[test]
    fn sanitize_redacts_a_quoted_value_that_touches_its_option() {
        for name in [
            "password",
            "pwd",
            "apikey",
            "cookie",
            "session_id",
            "Bearers",
        ] {
            for value in ["'Zq7w'", "\"Zq7w\"", "'Zq7w", "\"Zq7w 2\""] {
                let text = format!("a --{name}{value}");
                let clean = sanitize_error_for_kit_http(&text);
                assert!(!clean.contains("Zq7w"), "{text} -> {clean}");
            }
        }
        for text in [
            "unexpected '--password' found",
            "run x --x_pwd'--verbose'",
            r#"{"cmd": "x --password"}"#,
            "run x --password' (no value)",
        ] {
            assert_eq!(sanitize_error_for_kit_http(text), text);
        }
    }

    /// An unquoted value can touch the next option. The value of that option goes too (#1702).
    #[test]
    fn sanitize_finds_an_option_that_touches_the_value_before_it() {
        for text in [
            "--token w--pwd Zq7w",
            "--apikey 4--password Zq7w",
            "--bearer s--db-password 'Zq7w'",
            "--max-session_ids Basic x'--mypasswordValue' 'Zq7w'",
        ] {
            let clean = sanitize_error_for_kit_http(text);
            assert!(!clean.contains("Zq7w"), "{text} -> {clean}");
        }
    }

    /// A count after a plural or camelCase token key stays, and so does a word that only starts
    /// with a key word (#1620).
    #[test]
    fn sanitize_keeps_a_count_after_a_plural_token_key() {
        for text in [
            "max_tokens: 4096",
            "total_tokens=12",
            r#"usage {"prompt_tokens": 12, "completion_tokens": 3}"#,
            "maxTokens=4096;",
            "tokenizer=bpe",
            "tokensummary=short",
        ] {
            assert_eq!(sanitize_error(text, false), text);
            assert_eq!(sanitize_error_for_kit_http(text), text);
        }
    }

    /// kit-http uses the same rules for secrets. Its address and word rules differ by design.
    #[test]
    fn the_kit_http_profile_keeps_public_addresses_ports_and_plain_words() {
        let input = "password at 8.8.8.8:80 via 10.0.0.7:80, fe80::1 and mongodb://u:p@h/db";
        assert_eq!(
            sanitize_error_for_kit_http(input),
            "password at 8.8.8.8:80 via [INTERNAL_IP]:80, [INTERNAL_IP] and mongodb://[REDACTED]@h/db"
        );
        assert_eq!(
            sanitize_error(input, false),
            "[PASSWORD_REDACTED] at [IP_REDACTED] via [INTERNAL_IP], [IP_REDACTED] and [CONNECTION_STRING_REDACTED]"
        );
        for input in ["token: Bearer s3cr3tAAA", "password: Some(\"a b\",)"] {
            assert_eq!(
                sanitize_error_for_kit_http(input).replace("password", "[PASSWORD_REDACTED]"),
                sanitize_error(input, false),
                "{input}"
            );
        }
    }
}
