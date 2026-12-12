//! The text of a web page in the character encoding that the page says.

use encoding_rs::{Encoding, UTF_16BE, UTF_16LE, UTF_8};

/// The number of bytes at the start of a page that can name its encoding, as in the HTML standard.
const HEAD: usize = 1024;

/// A decoded body.
pub(super) struct Decoded {
    pub text: String,
    /// The name of the encoding, for example `Big5`.
    pub charset: &'static str,
    /// True when a part of the body is not text in this encoding. U+FFFD is in its place.
    pub has_replacements: bool,
}

/// Decodes `body`. The first of these that names a known encoding counts: the byte order mark,
/// the `charset` of `content_type`, and for HTML or XML the start of the body. Without one, the
/// encoding is UTF-8. With `is_cut`, the last character can be incomplete, and is left out.
///
/// Returns `None` for a body that is not text, for example an image.
pub(super) fn decode(content_type: &str, body: &[u8], is_cut: bool) -> Option<Decoded> {
    let mut parts = content_type.split(';').map(str::trim);
    let media_type = parts.next().unwrap_or_default().to_ascii_lowercase();
    let in_header = parts.find_map(|part| {
        let (name, value) = part.split_once('=')?;
        let is_charset = name.trim().eq_ignore_ascii_case("charset");
        is_charset.then(|| value.trim().trim_matches(['"', '\'']))
    });

    let bom = Encoding::for_bom(body).map(|(encoding, _)| encoding);
    let named = bom
        .or_else(|| Encoding::for_label(in_header?.as_bytes()))
        .or_else(|| in_page(&media_type, body));
    if !body.is_empty() && (is_binary(&media_type) || (named.is_none() && body.contains(&0))) {
        return None;
    }

    let encoding = named.unwrap_or(UTF_8);
    let mut decoder = encoding.new_decoder_with_bom_removal();
    let size = decoder.max_utf8_buffer_length(body.len());
    // The length is at most 3 times the one of the body, which is in memory.
    let mut text = String::with_capacity(size.unwrap_or_default());
    let (_, _, has_replacements) = decoder.decode_to_string(body, &mut text, !is_cut);
    Some(Decoded {
        text,
        charset: encoding.name(),
        has_replacements,
    })
}

/// True for a type that is never text.
fn is_binary(media_type: &str) -> bool {
    let (kind, name) = media_type.split_once('/').unwrap_or_default();
    match kind {
        "image" => !name.ends_with("+xml"),
        "audio" | "video" | "font" => true,
        _ => [
            "application/pdf",
            "application/zip",
            "application/gzip",
            "application/x-gzip",
            "application/wasm",
        ]
        .contains(&media_type),
    }
}

/// The encoding that the start of an HTML or XML page names.
fn in_page(media_type: &str, body: &[u8]) -> Option<&'static Encoding> {
    let is_page =
        media_type.is_empty() || media_type.contains("html") || media_type.contains("xml");
    if !is_page {
        return None;
    }
    let head = &body[..body.len().min(HEAD)];
    let label = regex::bytes::Regex::new(
        r#"(?i-u)<(?:meta\s[^>]*?charset|\?xml\s[^>]*?encoding)\s*=\s*["']?\s*([a-z0-9_:.+-]+)"#,
    )
    .expect("the pattern is valid");
    let label = label.captures(head)?.get(1)?;
    let encoding = Encoding::for_label(label.as_bytes())?;
    // These bytes are ASCII, so the page is not UTF-16. The HTML standard takes UTF-8 then.
    let is_wide = encoding == UTF_16LE || encoding == UTF_16BE;
    Some(if is_wide { UTF_8 } else { encoding })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(content_type: &str, body: &[u8]) -> (String, &'static str, bool) {
        let decoded = decode(content_type, body, false).expect("the body is text");
        (decoded.text, decoded.charset, decoded.has_replacements)
    }

    /// The header, the page and the byte order mark name the encoding (#1688).
    #[test]
    fn the_encoding_that_the_page_names_is_used() {
        let big5: &[u8] = b"\xa4\xa4\xa4\xe5";
        for header in [
            "text/plain; charset=big5",
            "TEXT/PLAIN;x=1; Charset = \"Big5\"",
        ] {
            assert_eq!(text(header, big5), ("中文".into(), "Big5", false));
        }
        let sjis = b"\x93\xfa\x96{";
        assert_eq!(text("text/plain;charset=Shift_JIS", sjis).0, "日本");
        assert_eq!(text("text/plain; charset=latin1", b"caf\xe9").0, "café");

        for head in [
            "<meta charset=big5>",
            "<html><META http-equiv='Content-Type' content='text/html; charset=Big5'>",
            "<?xml version=\"1.0\" encoding=\"big5\"?>",
        ] {
            let page = [head.as_bytes(), big5].concat();
            for header in ["text/html", "application/xhtml+xml; charset=unknown", ""] {
                assert_eq!(text(header, &page).0, format!("{head}中文"));
            }
            // The header is before the page, and a plain text has no such name.
            assert!(text("text/html; charset=utf-8", &page).2);
            assert!(text("text/plain", &page).2);
        }
        let wide = text("text/html", b"<meta charset=utf-16>\xc3\xa9");
        assert_eq!(wide, ("<meta charset=utf-16>é".into(), "UTF-8", false));
        let wide = text("text/plain; charset=big5", b"\xff\xfea\0b\0");
        assert_eq!(wide, ("ab".into(), "UTF-16LE", false));
        assert_eq!(text("text/plain", b"\xef\xbb\xbfa").0, "a");
        assert_eq!(text("text/html", b"<meta charset=none>a").1, "UTF-8");
    }

    /// Without a known encoding, the bad parts are replaced and the result says so.
    #[test]
    fn bytes_that_are_not_text_are_marked() {
        let decoded = text("text/plain", b"caf\xe9 x");
        assert_eq!(decoded, ("caf\u{fffd} x".into(), "UTF-8", true));
        let cut = |body: &[u8]| {
            let decoded = decode("text/plain", body, true).unwrap();
            (decoded.text, decoded.has_replacements)
        };
        assert_eq!(cut("éé".as_bytes()), ("éé".into(), false));
        assert_eq!(cut(&"éé".as_bytes()[..3]), ("é".into(), false));
    }

    #[test]
    fn a_body_that_is_not_text_is_refused() {
        for media_type in [
            "image/png",
            "audio/mpeg",
            "video/mp4",
            "font/woff",
            "application/pdf",
        ] {
            assert!(decode(media_type, b"\x89PNG", false).is_none());
            assert!(decode(media_type, b"", false).is_some());
        }
        assert!(decode("application/octet-stream", b"a\0b", false).is_none());
        assert!(decode("", b"a\0b", true).is_none());
        assert_eq!(text("image/svg+xml", b"<svg/>").0, "<svg/>");
        assert_eq!(text("application/octet-stream", b"a b").0, "a b");
    }
}
