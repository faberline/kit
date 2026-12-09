//! Coverage tests for the storage backends and the domain protocols.
//!
//! Every test asserts an exact value or an exact error variant.

use agent::{
    AgentError, FileStorage, Finding, FindingSeverity, IssuePriority, IssueProtocol, IssueState,
    IssueStatus, IssueSummary, MemoryStorage, Message, Platform, ProjectProtocol, SessionInfo,
    SessionState, SessionStatus, SpecFormat, SpecProtocol, Storage,
};
use serde_json::json;
use time::OffsetDateTime;

// ---- Protocols -----------------------------------------------------------

#[test]
fn protocols_issue_from_summary() {
    let summary = IssueSummary {
        id: "7".into(),
        title: "T".into(),
        state: IssueState::Wontfix,
        labels: vec!["a".to_string()],
        created_at: OffsetDateTime::now_utc(),
        url: "https://example.test/7".into(),
    };
    let proto = IssueProtocol::from(&summary);
    assert_eq!(proto.id, "7");
    assert_eq!(proto.title, "T");
    assert_eq!(proto.description, "");
    assert_eq!(proto.status, IssueStatus::Wontfix);
    assert_eq!(proto.priority, IssuePriority::Medium);
    assert_eq!(proto.labels, vec!["a".to_string()]);
    assert!(proto.acceptance_criteria.is_empty());
}

#[test]
fn protocols_issue_new_defaults() {
    let proto = IssueProtocol::new("1", "t");
    assert_eq!(proto.id, "1");
    assert_eq!(proto.title, "t");
    assert_eq!(proto.description, "");
    assert_eq!(proto.status, IssueStatus::Open);
    assert_eq!(proto.priority, IssuePriority::Medium);
    assert!(proto.labels.is_empty());
    assert!(proto.acceptance_criteria.is_empty());
}

#[test]
fn protocols_issue_enum_serde_names() {
    assert_eq!(
        serde_json::to_value(IssuePriority::Critical).unwrap(),
        json!("critical")
    );
    assert_eq!(
        serde_json::to_value(IssueStatus::InProgress).unwrap(),
        json!("in_progress")
    );
}

#[test]
fn protocols_platform_display_and_serde() {
    assert_eq!(Platform::Jira.to_string(), "jira");
    assert_eq!(Platform::GitHub.to_string(), "github");
    assert_eq!(Platform::GitLab.to_string(), "gitlab");
    assert_eq!(
        serde_json::to_value(Platform::GitLab).unwrap(),
        json!("gitlab")
    );
    assert_eq!(
        serde_json::from_value::<Platform>(json!("bitbucket")).unwrap(),
        Platform::Other("bitbucket".to_string())
    );
    assert_eq!(Platform::Other("x".into()).to_string(), "x");
}

#[test]
fn protocols_platform_other_serializes_as_its_string() {
    assert_eq!(
        serde_json::to_value(Platform::Other("bitbucket".to_string())).unwrap(),
        json!("bitbucket")
    );
    assert_eq!(
        serde_json::from_value::<Platform>(json!("jira")).unwrap(),
        Platform::Jira
    );
    assert!(serde_json::from_value::<Platform>(json!(1)).is_err());
}

#[test]
fn protocols_project_serde() {
    let project = ProjectProtocol {
        id: "p".to_string(),
        name: "n".to_string(),
        repo_url: "u".to_string(),
        platform: Platform::Jira,
    };
    assert_eq!(
        serde_json::to_value(&project).unwrap(),
        json!({"id": "p", "name": "n", "repo_url": "u", "platform": "jira"})
    );
}

#[test]
fn protocols_spec_format_display_all() {
    assert_eq!(SpecFormat::Yaml.to_string(), "yaml");
    assert_eq!(SpecFormat::Prose.to_string(), "prose");
    assert_eq!(SpecFormat::OpenRpc.to_string(), "open_rpc");
    assert_eq!(SpecFormat::JsonSchema.to_string(), "json_schema");
    assert_eq!(SpecFormat::Mermaid.to_string(), "mermaid");
    assert_eq!(SpecFormat::Markdown.to_string(), "markdown");
    assert_eq!(SpecFormat::default(), SpecFormat::Markdown);
}

#[test]
fn protocols_spec_new_fields() {
    let spec = SpecProtocol::new("i", "p.md", "c");
    assert_eq!(spec.id, "i");
    assert_eq!(spec.path, "p.md");
    assert_eq!(spec.content, "c");
    assert_eq!(spec.version, "");
    assert_eq!(spec.sync_target, None);
}

// ---- Session state -------------------------------------------------------

#[test]
fn storage_session_state_lifecycle() {
    let mut s = SessionState::with_title("s1", "T");
    assert_eq!(s.title, "T");
    assert_eq!(s.status, SessionStatus::Active);

    s.pause();
    assert_eq!(s.status, SessionStatus::Paused);

    s.resume();
    assert_eq!(s.status, SessionStatus::Active);
    assert!(s.pending_clarification.is_none());

    s.complete();
    assert_eq!(s.status, SessionStatus::Completed);

    s.set_metadata("k", json!(1));
    assert_eq!(s.metadata["k"], json!(1));

    s.add_message(Message::user("hi"));
    assert_eq!(s.messages.len(), 1);
    assert_eq!(s.messages[0].content, "hi");

    s.set_messages(vec![Message::assistant("a"), Message::system("b")]);
    assert_eq!(s.messages.len(), 2);

    s.add_note("n", Some("c".to_string()));
    assert_eq!(s.notes[0].content, "n");
    assert_eq!(s.notes[0].category, Some("c".to_string()));

    s.add_finding(Finding::new("f", "d", FindingSeverity::Low).with_source("src"));
    assert_eq!(s.findings[0].sources, vec!["src".to_string()]);

    assert!(s.updated_at >= s.created_at);
}

#[test]
fn storage_session_info_counts() {
    let mut s = SessionState::with_title("s2", "Two");
    s.add_note("note", None);
    s.add_finding(Finding::new("a", "b", FindingSeverity::Info));
    s.add_finding(Finding::new("c", "d", FindingSeverity::High));

    let info = SessionInfo::from(&s);
    assert_eq!(info.id, "s2");
    assert_eq!(info.title, "Two");
    assert_eq!(info.status, s.status);
    assert_eq!(info.note_count, 1);
    assert_eq!(info.finding_count, 2);
}

#[test]
fn storage_status_and_severity_serde() {
    assert_eq!(
        serde_json::to_value(SessionStatus::Cancelled).unwrap(),
        json!("cancelled")
    );
    assert_eq!(
        serde_json::to_value(FindingSeverity::Critical).unwrap(),
        json!("critical")
    );
}

#[tokio::test]
async fn storage_default_session_exists() {
    let storage = MemoryStorage::new();
    assert!(!storage.session_exists("x").await.unwrap());

    storage.save_session(&SessionState::new("x")).await.unwrap();
    assert!(storage.session_exists("x").await.unwrap());
}

/// A storage that does not override `session_exists`, so the trait default runs.
struct ProbeStorage {
    fail: bool,
}

#[async_trait::async_trait]
impl Storage for ProbeStorage {
    async fn save_session(&self, _state: &SessionState) -> Result<(), AgentError> {
        Ok(())
    }

    async fn load_session(&self, id: &str) -> Result<Option<SessionState>, AgentError> {
        if self.fail {
            return Err(AgentError::ConfigError("x".into()));
        }
        if id == "yes" {
            Ok(Some(SessionState::new(id)))
        } else {
            Ok(None)
        }
    }

    async fn list_sessions(&self) -> Result<Vec<SessionInfo>, AgentError> {
        Ok(Vec::new())
    }

    async fn delete_session(&self, _id: &str) -> Result<(), AgentError> {
        Ok(())
    }
}

#[tokio::test]
async fn storage_trait_default_session_exists_maps_load_result() {
    let storage = ProbeStorage { fail: false };
    assert!(storage.session_exists("yes").await.unwrap());
    assert!(!storage.session_exists("no").await.unwrap());
}

#[tokio::test]
async fn storage_trait_default_session_exists_propagates_error() {
    let storage = ProbeStorage { fail: true };
    let err = storage.session_exists("yes").await.unwrap_err();
    assert!(matches!(err, AgentError::ConfigError(m) if m == "x"));
}

// ---- File storage --------------------------------------------------------

#[test]
fn file_storage_directory_accessor() {
    let dir = tempfile::tempdir().unwrap();
    let storage = FileStorage::new(dir.path());
    assert_eq!(storage.directory(), dir.path());
}

#[tokio::test]
async fn file_storage_load_invalid_json_is_config_error() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("bad.json"), "not json").unwrap();

    let storage = FileStorage::new(dir.path());
    let err = storage.load_session("bad").await.unwrap_err();
    match err {
        AgentError::ConfigError(m) => {
            assert!(
                m.starts_with("Failed to parse session file bad: "),
                "unexpected message: {m}"
            );
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[tokio::test]
async fn file_storage_list_skips_bad_and_non_json_files() {
    let dir = tempfile::tempdir().unwrap();
    let storage = FileStorage::new(dir.path());
    storage
        .save_session(&SessionState::new("ok"))
        .await
        .unwrap();
    std::fs::write(dir.path().join("bad.json"), "not json").unwrap();
    std::fs::write(dir.path().join("note.txt"), "x").unwrap();

    let sessions = storage.list_sessions().await.unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].id, "ok");
}

#[tokio::test]
async fn file_storage_list_skips_unreadable_json_entry() {
    let dir = tempfile::tempdir().unwrap();
    let storage = FileStorage::new(dir.path());
    storage
        .save_session(&SessionState::new("ok"))
        .await
        .unwrap();
    // A directory named like a session file cannot be read as text.
    std::fs::create_dir(dir.path().join("sub.json")).unwrap();

    let sessions = storage.list_sessions().await.unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].id, "ok");
}

#[tokio::test]
async fn file_storage_list_missing_directory_is_empty() {
    let dir = tempfile::tempdir().unwrap();
    let storage = FileStorage::new(dir.path().join("nope"));
    assert!(storage.list_sessions().await.unwrap().is_empty());
}

#[tokio::test]
async fn file_storage_list_sorted_newest_first() {
    let dir = tempfile::tempdir().unwrap();
    let storage = FileStorage::new(dir.path());

    let mut old = SessionState::new("old");
    old.updated_at = OffsetDateTime::now_utc() - time::Duration::hours(1);
    storage.save_session(&old).await.unwrap();

    let mut new = SessionState::new("new");
    new.updated_at = OffsetDateTime::now_utc();
    storage.save_session(&new).await.unwrap();

    let ids: Vec<String> = storage
        .list_sessions()
        .await
        .unwrap()
        .into_iter()
        .map(|s| s.id)
        .collect();
    assert_eq!(ids, vec!["new".to_string(), "old".to_string()]);
}

#[tokio::test]
async fn file_storage_delete_missing_is_ok() {
    let dir = tempfile::tempdir().unwrap();
    let storage = FileStorage::new(dir.path());

    storage.delete_session("none").await.unwrap();
    assert!(!storage.session_exists("none").await.unwrap());
}

#[tokio::test]
async fn file_storage_save_fails_when_directory_is_a_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("blocker"), "x").unwrap();

    let storage = FileStorage::new(dir.path().join("blocker"));
    let err = storage
        .save_session(&SessionState::new("a"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, AgentError::IoError(_)),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn file_storage_save_fails_when_parent_is_a_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("blocker"), "x").unwrap();

    let storage = FileStorage::new(dir.path().join("blocker").join("sub"));
    let err = storage
        .save_session(&SessionState::new("a"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, AgentError::IoError(_)),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn file_storage_round_trip_keeps_messages() {
    let dir = tempfile::tempdir().unwrap();
    let storage = FileStorage::new(dir.path());

    let mut state = SessionState::new("rt");
    state.add_message(Message::user("hi"));
    storage.save_session(&state).await.unwrap();

    let loaded = storage.load_session("rt").await.unwrap().unwrap();
    assert_eq!(loaded.messages[0].content, "hi");
    assert_eq!(loaded.status, SessionStatus::Active);
}
