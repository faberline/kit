//! File-based storage backend using JSON files.

use super::{SessionInfo, SessionState, Storage};
use crate::error::{AgentError, AgentResult};
use async_trait::async_trait;
use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use tracing::{debug, warn};

/// The longest session id that `FileStorage` takes.
pub const MAX_SESSION_ID_LEN: usize = 128;

/// Counter that makes the temporary file name of each save unique in this
/// process.
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Most names that `create_tmp` tries before it gives up.
const TMP_ATTEMPTS: u32 = 1000;

/// Create a new, empty temporary file next to `path`. A name that exists
/// already (a leftover, or a file of another process) is skipped, never
/// removed (#1659).
fn create_tmp(path: &Path) -> std::io::Result<(PathBuf, fs::File)> {
    let mut attempt = 0;
    loop {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".{}.{n}.tmp", std::process::id()));
        let tmp = PathBuf::from(name);
        attempt += 1;
        match fs::File::create_new(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < TMP_ATTEMPTS => {}
            Err(e) => return Err(e),
        }
    }
}

/// Held by a save or a delete from the check of the stored id to the change of the file. All
/// storages of the process use it, because two of them can have the same directory.
static CHANGE_LOCK: Mutex<()> = Mutex::new(());

/// Says to the blocking work that its caller stopped to wait. Then the work changes no file that
/// a load can see: a later save or delete of the caller can be done already (#1688).
#[derive(Default)]
struct CallerGone(Arc<AtomicBool>);

impl Drop for CallerGone {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Runs `work` on a thread for blocking work. When the caller stops to wait, the argument of
/// `work` becomes true, and `work` still runs to its end, so it can remove its temporary file. Its
/// log events go where those of the caller go.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce(&AtomicBool) -> AgentResult<T> + Send + 'static,
) -> AgentResult<T> {
    let caller = CallerGone::default();
    let is_gone = Arc::clone(&caller.0);
    let span = tracing::Span::current();
    let dispatch = tracing::dispatcher::get_default(Clone::clone);
    let run =
        move || tracing::dispatcher::with_default(&dispatch, || span.in_scope(|| work(&is_gone)));
    let done = tokio::task::spawn_blocking(run).await;
    done.map_err(std::io::Error::from)?
}

/// Writes `bytes` to a new file, then gives it the name `path` when no other session is there.
fn write_session(path: &Path, id: &str, bytes: &[u8], is_gone: &AtomicBool) -> AgentResult<()> {
    // Each save has its own temporary file, so two saves of one session
    // at the same time do not write into the same file (#695).
    let (tmp, mut file) = create_tmp(path)?;
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = written.map_err(AgentError::from).and_then(|()| {
        let _guard = CHANGE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        if is_gone.load(Ordering::SeqCst) {
            return Err(AgentError::Cancelled);
        }
        if path.exists() && !is_stored(path, id) {
            return Err(AgentError::InvalidArguments(format!(
                "session id {id:?} differs only in case from the id of a stored session"
            )));
        }
        Ok(fs::rename(&tmp, path)?)
    });
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Removes a file. Another process can remove it first, which is the same result.
fn remove_if_there(path: &Path) -> std::io::Result<()> {
    let is_gone = |e: &std::io::Error| e.kind() == std::io::ErrorKind::NotFound;
    fs::remove_file(path).or_else(|e| if is_gone(&e) { Ok(()) } else { Err(e) })
}

/// True when the name of the file at `path` differs from `path`, but only in case.
fn is_other_case(path: &Path) -> bool {
    let lower = |p: &Path| p.file_name().map(|name| name.to_ascii_lowercase());
    fs::canonicalize(path)
        .is_ok_and(|real| real.file_name() != path.file_name() && lower(&real) == lower(path))
}

/// True when the file at `path` is the session `id`. `stored` is the id in the file. It decides
/// when the two differ at most in case: an older version could write the session `ab` into the
/// file `Ab.json`.
fn is_session(path: &Path, id: &str, stored: Option<&str>) -> bool {
    match stored {
        Some(stored) if stored.eq_ignore_ascii_case(id) => stored == id,
        _ => !is_other_case(path),
    }
}

/// True when the session `id` is stored at `path`.
fn is_stored(path: &Path, id: &str) -> bool {
    #[derive(serde::Deserialize)]
    struct Stored {
        id: String,
    }
    match fs::read(path) {
        Ok(content) => {
            let stored = serde_json::from_slice::<Stored>(&content).ok();
            is_session(path, id, stored.as_ref().map(|stored| stored.id.as_str()))
        }
        Err(e) => e.kind() != std::io::ErrorKind::NotFound && !is_other_case(path),
    }
}

/// File-based storage backend storing sessions as JSON files.
///
/// Each session is stored as a separate JSON file in the specified directory.
/// The file name is `{session_id}.json`.
///
/// Some file systems, such as those of macOS and Windows, do not see the case of a file name. There,
/// a save gives `InvalidArguments` when the id of a stored session differs only in case. This
/// holds for all storages of one process. Two processes that save such ids for the first time, at
/// the same moment, can still replace the session of each other.
///
/// `list_sessions` leaves out a file that it cannot read or that holds no session, and logs its name
/// as a warning. `load_session` gives an error for it.
///
/// A save or a delete that the caller cancels is done fully or not at all. It never changes what a
/// later call did, and it leaves no temporary file.
#[derive(Debug, Clone)]
pub struct FileStorage {
    directory: PathBuf,
}

impl FileStorage {
    /// Create a new file storage at the specified directory.
    ///
    /// The directory will be created if it doesn't exist when saving.
    pub fn new(directory: impl AsRef<Path>) -> Self {
        Self {
            directory: directory.as_ref().to_path_buf(),
        }
    }

    /// Get the storage directory path.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Get the file path for a session ID.
    ///
    /// The id becomes a file name, so it must not name another place (#595):
    /// 1 to 128 ASCII letters, digits, `-`, `_` or `.`, and not first a `.`.
    /// Other ids give `InvalidArguments`.
    fn session_path(&self, id: &str) -> AgentResult<PathBuf> {
        let valid = (1..=MAX_SESSION_ID_LEN).contains(&id.len())
            && !id.starts_with('.')
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
        if !valid {
            return Err(AgentError::InvalidArguments(format!(
                "invalid session id {id:?}: use 1 to {MAX_SESSION_ID_LEN} ASCII letters, digits, '-', '_' or '.', not first a '.'"
            )));
        }
        Ok(self.directory.join(format!("{}.json", id)))
    }

    /// True when the file at `path` is the one that `load_session` reads for `id`.
    fn is_file_of(&self, path: &Path, id: &str) -> bool {
        let Ok(own) = self.session_path(id) else {
            return false;
        };
        let real = |path: &Path| std::fs::canonicalize(path).ok();
        own == path || real(&own).is_some_and(|own| Some(own) == real(path))
    }

    /// The stored sessions, without an order.
    fn read_all(&self) -> AgentResult<Vec<SessionInfo>> {
        if !self.directory.exists() {
            return Ok(Vec::new());
        }

        let mut sessions = Vec::new();
        // A link can give one file two names.
        let mut ids = HashSet::new();
        for entry in fs::read_dir(&self.directory)? {
            let path = entry?.path();

            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }

            match fs::read_to_string(&path) {
                Ok(content) => {
                    match serde_json::from_str::<SessionState>(&content) {
                        Ok(state) if self.is_file_of(&path, &state.id) => {
                            if ids.insert(state.id.clone()) {
                                sessions.push(SessionInfo::from(&state));
                            }
                        }
                        Ok(_) => {
                            debug!("Skipping session file {path:?}: its name is not its id");
                        }
                        Err(e) => {
                            // The text of the error can quote the file, so only the place goes
                            // into the log.
                            let (line, column) = (e.line(), e.column());
                            let name = path.file_name();
                            warn!("Skipping invalid session file {name:?}: line {line} column {column}");
                        }
                    }
                }
                Err(e) => {
                    let kind = e.kind();
                    let name = path.file_name();
                    warn!("Failed to read session file {name:?}: {kind}");
                }
            }
        }
        Ok(sessions)
    }
}

#[async_trait]
impl Storage for FileStorage {
    async fn save_session(&self, state: &SessionState) -> AgentResult<()> {
        let path = self.session_path(&state.id)?;
        let json = serde_json::to_string_pretty(state)?;
        // Refuse a session that does not load back, for example tool arguments that are
        // nested too deep. Only the place goes into the error: the text can quote the data.
        serde_json::from_str::<SessionState>(&json).map_err(|e| {
            let (id, line, column) = (&state.id, e.line(), e.column());
            AgentError::InvalidArguments(format!(
                "session {id} does not load back from its JSON: line {line} column {column}"
            ))
        })?;
        let (directory, id) = (self.directory.clone(), state.id.clone());
        blocking(move |is_gone| {
            fs::create_dir_all(directory)?;
            write_session(&path, &id, json.as_bytes(), is_gone)?;
            debug!("Saved session {id} to {path:?}");
            Ok(())
        })
        .await
    }

    async fn load_session(&self, id: &str) -> AgentResult<Option<SessionState>> {
        let (path, id) = (self.session_path(id)?, id.to_string());
        blocking(move |_| {
            let content = match fs::read_to_string(&path) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                content => content?,
            };
            let state = serde_json::from_str::<SessionState>(&content);
            let stored = state.as_ref().ok().map(|state| state.id.as_str());
            if !is_session(&path, &id, stored) {
                return Ok(None);
            }
            let state = state.map_err(|e| {
                AgentError::ConfigError(format!("Failed to parse session file {id}: {e}"))
            })?;

            debug!("Loaded session {id} from {path:?}");
            Ok(Some(state))
        })
        .await
    }

    async fn list_sessions(&self) -> AgentResult<Vec<SessionInfo>> {
        let storage = self.clone();
        let mut sessions = blocking(move |_| storage.read_all()).await?;

        // Sort by updated_at descending (most recent first)
        sessions.sort_by_key(|s| std::cmp::Reverse(s.updated_at));

        Ok(sessions)
    }

    async fn delete_session(&self, id: &str) -> AgentResult<()> {
        let (path, id) = (self.session_path(id)?, id.to_string());
        blocking(move |is_gone| {
            let _guard = CHANGE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
            if !is_gone.load(Ordering::SeqCst) && is_stored(&path, &id) {
                remove_if_there(&path)?;
                debug!("Deleted session {id} from {path:?}");
            }
            Ok(())
        })
        .await
    }

    async fn session_exists(&self, id: &str) -> AgentResult<bool> {
        let (path, id) = (self.session_path(id)?, id.to_string());
        blocking(move |_| Ok(is_stored(&path, &id))).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{Finding, FindingSeverity, SessionStatus};
    use tempfile::TempDir;

    async fn create_temp_storage() -> (FileStorage, TempDir) {
        let temp_dir = TempDir::new().unwrap();
        let storage = FileStorage::new(temp_dir.path());
        (storage, temp_dir)
    }

    #[tokio::test]
    async fn test_file_storage_save_load() {
        let (storage, _temp) = create_temp_storage().await;
        let session = SessionState::with_title("test-1", "Test Session");

        storage.save_session(&session).await.unwrap();

        let loaded = storage.load_session("test-1").await.unwrap();
        assert!(loaded.is_some());
        let loaded = loaded.unwrap();
        assert_eq!(loaded.id, "test-1");
        assert_eq!(loaded.title, "Test Session");
    }

    /// An id that names another place gives an error in each method, and
    /// no file is written outside the directory (#595).
    #[tokio::test]
    async fn an_id_that_leaves_the_directory_is_refused() {
        let (storage, temp) = create_temp_storage().await;
        let long = "a".repeat(MAX_SESSION_ID_LEN + 1);
        for id in [
            "../../x",
            "a/b",
            "..",
            ".hidden",
            "",
            "a\\b",
            "é",
            long.as_str(),
        ] {
            let refused = |r: AgentResult<()>| matches!(r, Err(AgentError::InvalidArguments(_)));
            assert!(
                refused(storage.save_session(&SessionState::new(id)).await),
                "{id:?}"
            );
            assert!(
                refused(storage.load_session(id).await.map(|_| ())),
                "{id:?}"
            );
            assert!(refused(storage.delete_session(id).await), "{id:?}");
            assert!(
                refused(storage.session_exists(id).await.map(|_| ())),
                "{id:?}"
            );
        }
        assert!(!temp.path().parent().unwrap().join("x.json").exists());

        let ok = "a".repeat(MAX_SESSION_ID_LEN);
        for id in ["s-1_v2.0", ok.as_str()] {
            storage.save_session(&SessionState::new(id)).await.unwrap();
            assert!(storage.session_exists(id).await.unwrap(), "{id:?}");
        }
    }

    #[tokio::test]
    async fn test_file_storage_load_nonexistent() {
        let (storage, _temp) = create_temp_storage().await;
        let loaded = storage.load_session("nonexistent").await.unwrap();
        assert!(loaded.is_none());
    }

    #[tokio::test]
    async fn test_file_storage_list() {
        let (storage, _temp) = create_temp_storage().await;

        let session1 = SessionState::with_title("session-1", "First");
        let session2 = SessionState::with_title("session-2", "Second");

        storage.save_session(&session1).await.unwrap();
        storage.save_session(&session2).await.unwrap();

        let sessions = storage.list_sessions().await.unwrap();
        assert_eq!(sessions.len(), 2);
    }

    #[tokio::test]
    async fn test_file_storage_delete() {
        // Another process can delete the file first (#1699).
        let dir = tempfile::tempdir().unwrap();
        assert!(remove_if_there(&dir.path().join("gone.json")).is_ok());
        assert!(remove_if_there(dir.path()).is_err());

        let (storage, _temp) = create_temp_storage().await;
        let session = SessionState::new("to-delete");

        storage.save_session(&session).await.unwrap();
        assert!(storage.session_exists("to-delete").await.unwrap());

        storage.delete_session("to-delete").await.unwrap();
        assert!(!storage.session_exists("to-delete").await.unwrap());
    }

    #[tokio::test]
    async fn test_file_storage_update() {
        let (storage, _temp) = create_temp_storage().await;
        let mut session = SessionState::with_title("test", "Original");

        storage.save_session(&session).await.unwrap();

        // Modify and save again
        session.title = "Updated".to_string();
        session.add_note("A note", None);
        session.add_finding(Finding::new("Finding", "Desc", FindingSeverity::High));

        storage.save_session(&session).await.unwrap();

        let loaded = storage.load_session("test").await.unwrap().unwrap();
        assert_eq!(loaded.title, "Updated");
        assert_eq!(loaded.notes.len(), 1);
        assert_eq!(loaded.findings.len(), 1);
    }

    #[tokio::test]
    async fn test_file_storage_persists_status() {
        let (storage, _temp) = create_temp_storage().await;
        let mut session = SessionState::new("status-test");
        session.complete();

        storage.save_session(&session).await.unwrap();

        let loaded = storage.load_session("status-test").await.unwrap().unwrap();
        assert_eq!(loaded.status, SessionStatus::Completed);
    }

    #[tokio::test]
    async fn test_file_storage_creates_directory() {
        let temp_dir = TempDir::new().unwrap();
        let nested_path = temp_dir.path().join("nested").join("storage");
        let storage = FileStorage::new(&nested_path);

        let session = SessionState::new("test");
        storage.save_session(&session).await.unwrap();

        assert!(nested_path.exists());
        assert!(storage.session_exists("test").await.unwrap());
    }

    #[tokio::test]
    async fn test_file_storage_list_empty_directory() {
        let (storage, _temp) = create_temp_storage().await;
        let sessions = storage.list_sessions().await.unwrap();
        assert!(sessions.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_file_storage_failed_save_keeps_old_file() {
        let (storage, temp) = create_temp_storage().await;
        storage
            .save_session(&SessionState::with_title("s1", "Old"))
            .await
            .unwrap();
        let before = std::fs::read_to_string(temp.path().join("s1.json")).unwrap();

        // A root without write permission makes the save fail.
        use std::os::unix::fs::PermissionsExt;
        let mode = |m| std::fs::Permissions::from_mode(m);
        std::fs::set_permissions(temp.path(), mode(0o500)).unwrap();
        let result = storage
            .save_session(&SessionState::with_title("s1", "New"))
            .await;
        std::fs::set_permissions(temp.path(), mode(0o700)).unwrap();

        assert!(result.is_err());
        let after = std::fs::read_to_string(temp.path().join("s1.json")).unwrap();
        assert_eq!(after, before);
    }

    /// Concurrent saves of one session leave one whole state and no
    /// temporary file (#695).
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn test_file_storage_concurrent_saves_keep_one_whole_state() {
        let (storage, temp) = create_temp_storage().await;
        let storage = std::sync::Arc::new(storage);
        // Titles of different lengths, so mixed bytes do not parse as one.
        let titles: Vec<String> = (0..64usize)
            .map(|n| "x".repeat(n * 97 % 1000 + 1))
            .collect();
        for _round in 0..8 {
            let tasks: Vec<_> = titles
                .iter()
                .cloned()
                .map(|t| {
                    let storage = storage.clone();
                    tokio::spawn(async move {
                        storage
                            .save_session(&SessionState::with_title("s1", t))
                            .await
                    })
                })
                .collect();
            for task in tasks {
                task.await.unwrap().unwrap();
            }
            let loaded = storage.load_session("s1").await.unwrap().unwrap();
            assert!(titles.contains(&loaded.title));
            let names: Vec<_> = std::fs::read_dir(temp.path())
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .collect();
            assert_eq!(names, vec![std::ffi::OsString::from("s1.json")]);
        }
    }

    /// A temporary file of a process that stopped does not make a save fail,
    /// and it stays: it can belong to a different process (#1659).
    #[tokio::test]
    async fn test_file_storage_save_skips_a_leftover_temp_file() {
        let (storage, temp) = create_temp_storage().await;
        let start = TMP_COUNTER.load(Ordering::Relaxed);
        let leftovers: Vec<_> = (start..start + 200)
            .map(|n| {
                let name = format!("s1.json.{}.{n}.tmp", std::process::id());
                temp.path().join(name)
            })
            .collect();
        for path in &leftovers {
            std::fs::write(path, b"other").unwrap();
        }
        storage
            .save_session(&SessionState::with_title("s1", "New"))
            .await
            .unwrap();
        let loaded = storage.load_session("s1").await.unwrap().unwrap();
        assert_eq!(loaded.title, "New");
        for path in &leftovers {
            assert_eq!(std::fs::read(path).unwrap(), b"other");
        }
    }

    /// A save that fails after it made its temporary file removes it (#695).
    #[tokio::test]
    async fn test_file_storage_failed_rename_removes_temp_file() {
        let (storage, temp) = create_temp_storage().await;
        // A non-empty directory at the target path makes the rename fail.
        std::fs::create_dir(temp.path().join("s1.json")).unwrap();
        std::fs::write(temp.path().join("s1.json").join("inner"), b"x").unwrap();

        let result = storage
            .save_session(&SessionState::with_title("s1", "New"))
            .await;

        assert!(result.is_err());
        let names: Vec<_> = std::fs::read_dir(temp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("s1.json")]);
    }

    #[tokio::test]
    async fn test_file_storage_save_leaves_no_temp_file() {
        let (storage, temp) = create_temp_storage().await;
        storage
            .save_session(&SessionState::with_title("s1", "Title"))
            .await
            .unwrap();

        for entry in std::fs::read_dir(temp.path()).unwrap() {
            let name = entry.unwrap().file_name();
            assert!(
                name.to_string_lossy().ends_with(".json"),
                "unexpected file {name:?}"
            );
        }
    }

    /// Two ids that differ only in case never share a file (#1684).
    #[tokio::test]
    async fn an_id_that_differs_only_in_case_does_not_replace_a_session() {
        let (storage, temp) = create_temp_storage().await;
        let first = SessionState::with_title("Ab", "first");
        storage.save_session(&first).await.unwrap();
        // On a file system that sees the case, a link makes the same state.
        #[cfg(unix)]
        let _ =
            std::os::unix::fs::symlink(temp.path().join("Ab.json"), temp.path().join("aB.json"));

        let second = storage.save_session(&SessionState::new("aB")).await;
        assert!(matches!(second, Err(AgentError::InvalidArguments(_))));
        assert!(storage.load_session("aB").await.unwrap().is_none());
        assert!(!storage.session_exists("aB").await.unwrap());
        storage.delete_session("aB").await.unwrap();
        assert_eq!(
            storage.load_session("Ab").await.unwrap().unwrap().title,
            "first"
        );
        storage.save_session(&first).await.unwrap();
    }

    /// A save or a delete that the caller cancels does not change what a later save did, and leaves
    /// no temporary file (#1688).
    #[tokio::test]
    async fn a_cancelled_call_does_not_undo_a_later_save() {
        let (storage, temp) = create_temp_storage().await;
        for n in 0..50 {
            let id = format!("s{n}");
            let old = SessionState::with_title(&id, "old ".repeat(10_000));
            // One poll starts the work. A fast disk can end it before the poll returns.
            let _ = futures::poll!(storage.save_session(&old));
            let _ = futures::poll!(storage.delete_session(&id));
            let new = SessionState::with_title(&id, "new");
            storage.save_session(&new).await.unwrap();
        }
        // The cancelled calls end on the other threads.
        let count = || fs::read_dir(temp.path()).unwrap().count();
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let listed = storage.list_sessions().await.unwrap();
        assert_eq!(listed.len(), 50);
        assert!(listed.iter().all(|info| info.title == "new"));
        assert_eq!(count(), 50);

        // The caller stops to wait while the file is written.
        let path = temp.path().join("s0.json");
        let result = write_session(&path, "s0", b"{}", &AtomicBool::new(true));
        assert!(matches!(result, Err(AgentError::Cancelled)));
        assert_eq!(count(), 50);
    }

    /// Two saves at the same time do not replace the session of each other (#1686).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn saves_at_the_same_time_keep_ids_that_differ_only_in_case() {
        let (_, temp) = create_temp_storage().await;
        for n in 0..50 {
            let save = |id: String| {
                let storage = FileStorage::new(temp.path());
                tokio::spawn(async move {
                    let state = SessionState::with_title(&id, &id);
                    (storage.save_session(&state).await.is_ok(), storage, id)
                })
            };
            let saves = [save(format!("Cc{n}")), save(format!("cC{n}"))];
            let mut stored = 0;
            for task in saves {
                let (ok, storage, id) = task.await.unwrap();
                let loaded = storage.load_session(&id).await.unwrap();
                assert_eq!(loaded.map(|state| state.title), ok.then(|| id.clone()));
                stored += usize::from(ok);
            }
            assert!(stored >= 1);
        }
    }

    /// An older version could write one session into the file of another id. Each id in the list
    /// can be loaded and deleted (#1686).
    #[tokio::test]
    async fn each_id_in_the_list_can_be_loaded_and_deleted() {
        let (storage, temp) = create_temp_storage().await;
        let file = |name: &str| temp.path().join(name);
        let old = SessionState::with_title("ab", "old");
        std::fs::write(file("Ab.json"), serde_json::to_vec(&old).unwrap()).unwrap();
        // On a file system that sees the case, a link makes the same state.
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(file("Ab.json"), file("ab.json"));
        // These have the id of another file, and an id that is not valid.
        for (name, id) in [("copy.json", "ab"), ("bad.json", "../x"), ("c.json", "d")] {
            let state = serde_json::to_vec(&SessionState::new(id)).unwrap();
            std::fs::write(file(name), state).unwrap();
        }

        let listed = storage.list_sessions().await.unwrap();
        assert_eq!(listed.len(), 1, "{listed:?}");
        assert_eq!(listed[0].id, "ab");
        assert!(storage.session_exists("ab").await.unwrap());
        assert!(!storage.session_exists("Ab").await.unwrap());
        assert!(storage.load_session("Ab").await.unwrap().is_none());
        let refused = storage.save_session(&SessionState::new("Ab")).await;
        assert!(matches!(refused, Err(AgentError::InvalidArguments(_))));
        let loaded = storage.load_session("ab").await.unwrap().unwrap();
        assert_eq!(loaded.title, "old");
        storage.save_session(&loaded).await.unwrap();
        storage.delete_session("ab").await.unwrap();
        assert!(!storage.session_exists("ab").await.unwrap());

        // A file without an id belongs to the id of its name.
        std::fs::write(file("Xy.json"), "{").unwrap();
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(file("Xy.json"), file("xY.json"));
        assert!(storage.session_exists("Xy").await.unwrap());
        assert!(!storage.session_exists("xY").await.unwrap());
        assert!(storage.load_session("xY").await.unwrap().is_none());
        assert!(storage.load_session("Xy").await.is_err());
    }
}
