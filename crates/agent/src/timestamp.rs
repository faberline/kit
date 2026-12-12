//! Serde support for UTC timestamps.
//!
//! The functions write the same RFC 3339 text that kit 0.4 wrote for a
//! timestamp: a `Z` suffix and 0, 3, 6 or 9 fraction digits. Use them
//! with `#[serde(with = "crate::timestamp")]`.

use serde::{Deserialize, Deserializer, Serializer};
use time::format_description::well_known::Rfc3339;
use time::{OffsetDateTime, UtcOffset};

/// Formats `value` in UTC as RFC 3339 text.
///
/// The fraction has no digits when the nanoseconds are zero, 3 digits for
/// whole milliseconds, 6 digits for whole microseconds and 9 digits
/// otherwise.
pub(crate) fn format(value: OffsetDateTime) -> String {
    let utc = value.to_offset(UtcOffset::UTC);
    let nanos = utc.nanosecond();
    let fraction = if nanos == 0 {
        String::new()
    } else if nanos.is_multiple_of(1_000_000) {
        format!(".{:03}", nanos / 1_000_000)
    } else if nanos.is_multiple_of(1_000) {
        format!(".{:06}", nanos / 1_000)
    } else {
        format!(".{nanos:09}")
    };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{fraction}Z",
        utc.year(),
        u8::from(utc.month()),
        utc.day(),
        utc.hour(),
        utc.minute(),
        utc.second(),
    )
}

/// Parses RFC 3339 text with any offset and converts it to UTC.
///
/// The offset can also have no colon (`+0000`), as in the Jira API.
pub(crate) fn parse(text: &str) -> Result<OffsetDateTime, time::error::Parse> {
    let no_colon = text.len().checked_sub(5).is_some_and(|at| {
        let tail = &text.as_bytes()[at..];
        matches!(tail[0], b'+' | b'-') && tail[1..].iter().all(u8::is_ascii_digit)
    });
    let value = if no_colon {
        let (head, minutes) = text.split_at(text.len() - 2);
        OffsetDateTime::parse(&format!("{head}:{minutes}"), &Rfc3339)
    } else {
        OffsetDateTime::parse(text, &Rfc3339)
    };
    value.map(|value| value.to_offset(UtcOffset::UTC))
}

/// Serializes `value` as RFC 3339 text in UTC.
pub(crate) fn serialize<S: Serializer>(
    value: &OffsetDateTime,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&format(*value))
}

/// Deserializes RFC 3339 text and converts it to UTC.
pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<OffsetDateTime, D::Error> {
    let text = String::deserialize(deserializer)?;
    parse(&text).map_err(serde::de::Error::custom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Serialize;

    #[derive(Debug, Serialize, Deserialize)]
    struct Wrapper(#[serde(with = "super")] OffsetDateTime);

    fn round_trip(text: &str) -> String {
        let json = format!("\"{text}\"");
        let value: Wrapper = serde_json::from_str(&json).unwrap();
        serde_json::to_string(&value).unwrap()
    }

    #[test]
    fn timestamp_without_fraction_has_no_digits() {
        assert_eq!(
            round_trip("2026-01-02T03:04:05Z"),
            "\"2026-01-02T03:04:05Z\""
        );
    }

    #[test]
    fn timestamp_with_millis_has_three_digits() {
        assert_eq!(
            round_trip("2026-01-02T03:04:05.120Z"),
            "\"2026-01-02T03:04:05.120Z\""
        );
        assert_eq!(
            round_trip("2026-01-02T03:04:05.1Z"),
            "\"2026-01-02T03:04:05.100Z\""
        );
    }

    #[test]
    fn timestamp_with_micros_has_six_digits() {
        assert_eq!(
            round_trip("2026-01-02T03:04:05.123456Z"),
            "\"2026-01-02T03:04:05.123456Z\""
        );
    }

    #[test]
    fn timestamp_with_nanos_has_nine_digits() {
        assert_eq!(
            round_trip("2026-01-02T03:04:05.123456789Z"),
            "\"2026-01-02T03:04:05.123456789Z\""
        );
        assert_eq!(
            round_trip("2026-01-02T03:04:05.000000001Z"),
            "\"2026-01-02T03:04:05.000000001Z\""
        );
    }

    #[test]
    fn timestamp_with_offset_converts_to_utc() {
        assert_eq!(
            round_trip("2026-01-02T11:04:05+08:00"),
            "\"2026-01-02T03:04:05Z\""
        );
        let value = parse("2026-01-02T11:04:05.5+08:00").unwrap();
        assert_eq!(value.offset(), UtcOffset::UTC);
    }

    #[test]
    fn timestamp_with_an_offset_without_a_colon_converts_to_utc() {
        assert_eq!(
            round_trip("2026-01-02T03:04:05.000+0000"),
            "\"2026-01-02T03:04:05Z\""
        );
        assert_eq!(
            round_trip("2026-01-01T21:34:05.120-0530"),
            "\"2026-01-02T03:04:05.120Z\""
        );
        for bad in ["+0000", "2026-0102", "2026-01-02T03:04:05+00", "é0000"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn format_converts_offset_value_to_utc() {
        let value = parse("2026-01-02T03:04:05Z")
            .unwrap()
            .to_offset(UtcOffset::from_hms(-5, 0, 0).unwrap());
        assert_eq!(format(value), "2026-01-02T03:04:05Z");
    }

    #[test]
    fn bad_timestamp_is_an_error() {
        assert!(serde_json::from_str::<Wrapper>("\"not a time\"").is_err());
        assert!(serde_json::from_str::<Wrapper>("\"2026-01-02 03:04:05\"").is_err());
        assert!(serde_json::from_str::<Wrapper>("42").is_err());
    }
}
