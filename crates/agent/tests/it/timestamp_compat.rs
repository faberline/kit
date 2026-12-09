//! Round-trip tests for timestamps that kit 0.4 wrote.
//!
//! Each JSON string is the exact text that kit 0.4 wrote. The new code
//! must read it and write the same bytes again.

use agent::{Issue, IssueSummary, Message, Note, SessionInfo, SessionState};
use serde::de::DeserializeOwned;
use serde::Serialize;

fn assert_round_trip<T: Serialize + DeserializeOwned>(json: &str) {
    let value: T = serde_json::from_str(json).unwrap();
    assert_eq!(serde_json::to_string(&value).unwrap(), json);
}

#[test]
fn kit_0_4_message_round_trips_byte_for_byte() {
    for stamp in [
        "2026-01-02T03:04:05Z",
        "2026-01-02T03:04:05.120Z",
        "2026-01-02T03:04:05.123456Z",
        "2026-01-02T03:04:05.123456789Z",
    ] {
        let json =
            format!(r#"{{"role":"user","content":"hi","metadata":{{}},"timestamp":"{stamp}"}}"#);
        assert_round_trip::<Message>(&json);
    }
}

#[test]
fn kit_0_4_session_state_round_trips_byte_for_byte() {
    let json = concat!(
        r#"{"id":"s1","title":"T","created_at":"2026-01-02T03:04:05Z","#,
        r#""updated_at":"2026-01-02T03:04:05.120Z","status":"paused","#,
        r#""messages":[{"role":"assistant","content":"a","metadata":{},"#,
        r#""timestamp":"2026-01-02T03:04:05.123456Z"}],"#,
        r#""pending_clarification":{"platform":"github","issue_id":"1","#,
        r#""comment_id":"2","question":"Q?","options":[],"multi_select":false,"#,
        r#""requested_at":"2026-01-02T03:04:05.123456789Z"},"#,
        r#""notes":[{"content":"n","category":null,"created_at":"2026-01-02T03:04:06Z"}],"#,
        r#""findings":[{"title":"f","description":"d","severity":"high","sources":[],"#,
        r#""created_at":"2026-01-02T03:04:07.500Z"}],"metadata":{}}"#,
    );
    assert_round_trip::<SessionState>(json);
}

#[test]
fn kit_0_4_records_round_trip_byte_for_byte() {
    assert_round_trip::<Note>(
        r#"{"content":"n","category":"c","created_at":"2026-01-02T03:04:05.120Z"}"#,
    );
    assert_round_trip::<SessionInfo>(concat!(
        r#"{"id":"s","title":"t","status":"active","created_at":"2026-01-02T03:04:05Z","#,
        r#""updated_at":"2026-01-02T03:04:05.123456789Z","note_count":1,"finding_count":0}"#,
    ));
    assert_round_trip::<IssueSummary>(concat!(
        r#"{"id":"7","title":"T","state":"open","labels":[],"#,
        r#""created_at":"2026-01-02T03:04:05.123456Z","url":"u"}"#,
    ));
    assert_round_trip::<Issue>(concat!(
        r#"{"id":"7","title":"T","body":"b","state":"closed","author":"a","labels":[],"#,
        r#""assignees":[],"created_at":"2026-01-02T03:04:05Z","#,
        r#""updated_at":"2026-01-02T03:04:05.120Z","url":"u","#,
        r#""comments":[{"id":"1","author":"c","body":"x","#,
        r#""created_at":"2026-01-02T03:04:05.123456789Z"}],"metadata":null}"#,
    ));
}

#[test]
fn offset_timestamp_is_read_as_utc() {
    let json = r#"{"content":"n","category":null,"created_at":"2026-01-02T11:04:05.120+08:00"}"#;
    let note: Note = serde_json::from_str(json).unwrap();
    assert_eq!(note.created_at.offset(), time::UtcOffset::UTC);
    assert_eq!(note.created_at.hour(), 3);
    assert_eq!(
        serde_json::to_string(&note).unwrap(),
        r#"{"content":"n","category":null,"created_at":"2026-01-02T03:04:05.120Z"}"#
    );
}

#[test]
fn bad_timestamp_is_rejected() {
    let json = r#"{"content":"n","category":null,"created_at":"yesterday"}"#;
    assert!(serde_json::from_str::<Note>(json).is_err());
}

#[test]
fn missing_message_timestamp_uses_now() {
    let before = time::OffsetDateTime::now_utc();
    let message: Message = serde_json::from_str(r#"{"role":"user","content":"hi"}"#).unwrap();
    assert!(message.timestamp >= before);
}
