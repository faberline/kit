//! Checkpoint trait with a memory impl and a file impl.
//!
//! A `Checkpoint<State>` is a key/value store of graph states. Callers
//! save under a stable key (e.g. `"thread-42:after-tool-call"`), then
//! `load` it later. `Graph::run` does not use a checkpoint: the caller
//! saves and loads the states.
//!
//! The crate has two impls: `MemoryCheckpoint` and `FileCheckpoint`.

// HANDWRITE-BEGIN reason: no generator for a typed key/value persistence
// trait that lifts `State: Serialize + DeserializeOwned` through async
// methods. Tracked under the same Epic-3 gap as the rest of the graph
// engine.

use std::collections::HashMap;
use std::io::Write;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use agent::{AgentError, AgentResult};
use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde::Serialize;

use tokio::sync::RwLock;

/// Persistence surface for graph states. Implementations are typed to a
/// single `State` shape so the trait can be used as a trait object without
/// runtime cast gymnastics.
#[async_trait]
pub trait Checkpoint<State>: Send + Sync
where
    State: Send + Sync + 'static,
{
    /// Store `state` under `key`. Overwrites silently.
    async fn save(&self, key: &str, state: &State) -> AgentResult<()>;

    /// Read back the state saved at `key`, or `None` if no such key.
    async fn load(&self, key: &str) -> AgentResult<Option<State>>;

    /// All keys currently present, in unspecified order.
    async fn list(&self) -> AgentResult<Vec<String>>;

    /// Remove `key`. Idempotent — returns Ok if `key` was not present.
    async fn delete(&self, key: &str) -> AgentResult<()>;
}

// ── MemoryCheckpoint ──────────────────────────────────────────────────────

/// In-process checkpoint backed by an `RwLock<HashMap>`. Useful for tests
/// and short-lived sessions where durability is not required. `State` is
/// stored by `Clone` so callers can keep reading without holding the lock.
///
/// # Examples
///
/// ```
/// use agentkit_graph::{Checkpoint, MemoryCheckpoint};
///
/// let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
/// rt.block_on(async {
///     let cp: MemoryCheckpoint<String> = MemoryCheckpoint::new();
///     cp.save("thread-1", &"draft".to_string()).await.unwrap();
///     assert_eq!(cp.load("thread-1").await.unwrap(), Some("draft".to_string()));
///     assert_eq!(cp.load("missing").await.unwrap(), None);
///     cp.delete("thread-1").await.unwrap();
///     assert!(cp.list().await.unwrap().is_empty());
/// });
/// ```
pub struct MemoryCheckpoint<State> {
    inner: Arc<RwLock<HashMap<String, State>>>,
}

impl<State> Default for MemoryCheckpoint<State> {
    fn default() -> Self {
        Self::new()
    }
}

impl<State> MemoryCheckpoint<State> {
    /// Create an empty in-memory checkpoint store.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

impl<State> Clone for MemoryCheckpoint<State> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

#[async_trait]
impl<State> Checkpoint<State> for MemoryCheckpoint<State>
where
    State: Clone + Send + Sync + 'static,
{
    async fn save(&self, key: &str, state: &State) -> AgentResult<()> {
        self.inner
            .write()
            .await
            .insert(key.to_string(), state.clone());
        Ok(())
    }

    async fn load(&self, key: &str) -> AgentResult<Option<State>> {
        Ok(self.inner.read().await.get(key).cloned())
    }

    async fn list(&self) -> AgentResult<Vec<String>> {
        Ok(self.inner.read().await.keys().cloned().collect())
    }

    async fn delete(&self, key: &str) -> AgentResult<()> {
        self.inner.write().await.remove(key);
        Ok(())
    }
}

// ── FileCheckpoint ────────────────────────────────────────────────────────

/// Disk-backed checkpoint. Each key maps to one JSON file at
/// `<root>/<encoded-key>.json`. `State` must round-trip through
/// `serde_json`. The root directory is created on first use.
///
/// `save` reads the JSON back before it writes the file. It returns
/// `AgentError::InvalidArguments` and writes no file when the state does not
/// load back, for example a non-finite `f64` (`NaN` or infinity), which JSON
/// stores as `null`. A non-finite `f64` inside an `Option<f64>` is stored as
/// `null` and loads as `None`. `MemoryCheckpoint` keeps the value.
///
/// The encoding keeps each byte of the key in `[A-Za-z0-9_-]` and writes
/// every other byte, `%` too, as `%XX` (two upper-case hex digits). So
/// different keys use different files, and a key cannot leave the root: the
/// encoded key has no `/`, `\` or `.`. [`list`](Checkpoint::list) decodes the
/// file names and returns the saved keys (#664). The empty key
/// uses the file `.json`.
///
/// `list` skips a `.json` file whose name is not the encoding of a key. A
/// file of the old scheme, which replaced `/`, `\` and `:` with `_`, is
/// listed only when its name has no other byte outside `[A-Za-z0-9_-]`.
/// A key whose encoding has more than 200 bytes (a key of 201 or more ASCII
/// letters, or 67 or more bytes outside `[A-Za-z0-9_-]`) is too long for a
/// file name:
/// `save`, `load` and `delete` return `AgentError::InvalidArguments`.
/// On a file system that ignores case, such as those of macOS and Windows,
/// `save` returns `AgentError::InvalidArguments` when a stored key differs
/// only in case. `load` gives `None` for such a key and `delete` does nothing.
/// Two processes that save such keys for the first time, at the same moment,
/// can still replace the state of each other.
///
/// A save or a delete that the caller cancels is done fully or not at all. It
/// never changes what a later call did, and it leaves no temporary file.
pub struct FileCheckpoint<State> {
    root: PathBuf,
    _state: PhantomData<fn() -> State>,
}

impl<State> FileCheckpoint<State> {
    /// Create a new file-backed checkpoint rooted at `root`. The directory
    /// is created if it does not yet exist.
    pub async fn new(root: impl AsRef<Path>) -> AgentResult<Self> {
        let root = root.as_ref().to_path_buf();
        tokio::fs::create_dir_all(&root)
            .await
            .map_err(AgentError::IoError)?;
        Ok(Self {
            root,
            _state: PhantomData,
        })
    }

    /// The file of `key`, or an error when the encoded key is longer than
    /// [`MAX_ENCODED_KEY_LEN`].
    fn path_for(&self, key: &str) -> AgentResult<PathBuf> {
        let encoded = encode_key(key);
        if encoded.len() > MAX_ENCODED_KEY_LEN {
            return Err(AgentError::InvalidArguments(format!(
                "checkpoint key is too long: its encoded name has {} bytes, the limit is {MAX_ENCODED_KEY_LEN}",
                encoded.len()
            )));
        }
        Ok(self.root.join(format!("{encoded}.json")))
    }
}

/// The most bytes that an encoded key may have. A file name is at most 255
/// bytes on common file systems; this leaves room for `.json` and for the
/// suffix of a temporary file.
const MAX_ENCODED_KEY_LEN: usize = 200;

/// `key` with each byte outside `[A-Za-z0-9_-]` written as `%XX`.
fn encode_key(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    for b in key.bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The key that [`encode_key`] maps to `name`, or `None` when `name` is not
/// the encoding of a key.
fn decode_key(name: &str) -> Option<String> {
    let bytes = name.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = name.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    let key = String::from_utf8(out).ok()?;
    (encode_key(&key) == name).then_some(key)
}

/// Counter that makes the temporary file name of each save unique in this
/// process.
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Most names that [`create_tmp`] tries before it gives up.
const TMP_ATTEMPTS: u32 = 1000;

/// Create a new, empty temporary file next to `path`. A name that exists
/// already (a leftover, or a file of another process) is skipped, never
/// removed.
fn create_tmp(path: &Path) -> std::io::Result<(PathBuf, std::fs::File)> {
    let mut attempt = 0;
    loop {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut name = path.to_path_buf().into_os_string();
        name.push(format!(".{}.{n}.tmp", std::process::id()));
        let tmp = PathBuf::from(name);
        attempt += 1;
        match std::fs::File::create_new(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < TMP_ATTEMPTS => {}
            Err(e) => return Err(e),
        }
    }
}

/// Held by a save or a delete from the check of the stored key to the change
/// of the file, for all checkpoints of the process.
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
/// `work` becomes true, and `work` still runs to its end, so it can remove its temporary file.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce(&AtomicBool) -> std::io::Result<T> + Send + 'static,
) -> std::io::Result<T> {
    let caller = CallerGone::default();
    let is_gone = Arc::clone(&caller.0);
    tokio::task::spawn_blocking(move || work(&is_gone)).await?
}

/// True when the file at `path` belongs to a key that differs only in case.
fn is_other_case(path: &Path) -> bool {
    let Ok(real) = std::fs::canonicalize(path) else {
        return false;
    };
    let lower = |p: &Path| p.file_name().map(|name| name.to_ascii_lowercase());
    real.file_name() != path.file_name() && lower(&real) == lower(path)
}

/// Write `bytes` to a new file, then give it the name `path`. The error kind
/// is `AlreadyExists` when the file of another key is there.
fn write_checkpoint(path: &Path, bytes: &[u8], is_gone: &AtomicBool) -> std::io::Result<()> {
    // Each save has its own temporary file, so two saves of one key at
    // the same time do not write into the same file (#689).
    let (tmp, mut file) = create_tmp(path)?;
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = written.and_then(|()| {
        let _guard = CHANGE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        if is_gone.load(Ordering::SeqCst) {
            return Err(std::io::ErrorKind::Interrupted.into());
        }
        if is_other_case(path) {
            return Err(std::io::ErrorKind::AlreadyExists.into());
        }
        std::fs::rename(&tmp, path)
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[async_trait]
impl<State> Checkpoint<State> for FileCheckpoint<State>
where
    State: Serialize + DeserializeOwned + Send + Sync + 'static,
{
    async fn save(&self, key: &str, state: &State) -> AgentResult<()> {
        let bytes = serde_json::to_vec_pretty(state).map_err(AgentError::SerializationError)?;
        // JSON has no NaN or infinity: `serde_json` writes `null`. Refuse a
        // state that does not load back, so a saved file is never unreadable.
        serde_json::from_slice::<State>(&bytes).map_err(|e| {
            AgentError::InvalidArguments(format!(
                "state does not round-trip through JSON (a non-finite float?): {e}"
            ))
        })?;
        let path = self.path_for(key)?;
        let saved = blocking(move |is_gone| write_checkpoint(&path, &bytes, is_gone)).await;
        saved.map_err(|e| match e.kind() {
            std::io::ErrorKind::AlreadyExists => AgentError::InvalidArguments(format!(
                "checkpoint key {key:?} differs only in case from a stored key"
            )),
            _ => AgentError::IoError(e),
        })
    }

    async fn load(&self, key: &str) -> AgentResult<Option<State>> {
        let path = self.path_for(key)?;
        let read = blocking(move |_| {
            if is_other_case(&path) {
                return Err(std::io::ErrorKind::NotFound.into());
            }
            std::fs::read(&path)
        });
        match read.await {
            Ok(bytes) => {
                let v: State =
                    serde_json::from_slice(&bytes).map_err(AgentError::SerializationError)?;
                Ok(Some(v))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(AgentError::IoError(e)),
        }
    }

    async fn list(&self) -> AgentResult<Vec<String>> {
        let mut out = Vec::new();
        let mut entries = tokio::fs::read_dir(&self.root)
            .await
            .map_err(AgentError::IoError)?;
        while let Some(entry) = entries.next_entry().await.map_err(AgentError::IoError)? {
            let name = entry.file_name();
            let key = name
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .and_then(decode_key);
            out.extend(key);
        }
        Ok(out)
    }

    async fn delete(&self, key: &str) -> AgentResult<()> {
        let path = self.path_for(key)?;
        let deleted = blocking(move |is_gone| {
            let _guard = CHANGE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
            if is_gone.load(Ordering::SeqCst) || is_other_case(&path) {
                return Ok(());
            }
            std::fs::remove_file(&path)
        })
        .await;
        match deleted {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(AgentError::IoError(e)),
            _ => Ok(()),
        }
    }
}

// HANDWRITE-END

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    struct DemoState {
        n: i32,
        label: String,
    }

    #[tokio::test]
    async fn memory_save_load_roundtrip() {
        let cp: MemoryCheckpoint<DemoState> = MemoryCheckpoint::new();
        let s = DemoState {
            n: 7,
            label: "x".into(),
        };
        cp.save("k1", &s).await.unwrap();
        assert_eq!(cp.load("k1").await.unwrap(), Some(s));
    }

    /// A float of the state loads with the same bits (#1655).
    #[tokio::test]
    async fn file_checkpoint_keeps_each_bit_of_a_float() {
        let dir = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<Vec<f64>> = FileCheckpoint::new(dir.path()).await.unwrap();
        let state = vec![4.285016202876846e91, 1.1427691972357605e204, 0.1 + 0.2];
        cp.save("k", &state).await.unwrap();
        assert_eq!(cp.load("k").await.unwrap(), Some(state));
    }

    #[tokio::test]
    async fn memory_load_missing_returns_none() {
        let cp: MemoryCheckpoint<DemoState> = MemoryCheckpoint::new();
        assert_eq!(cp.load("missing").await.unwrap(), None);
    }

    #[tokio::test]
    async fn memory_list_and_delete() {
        let cp: MemoryCheckpoint<DemoState> = MemoryCheckpoint::new();
        for n in 0..3 {
            cp.save(
                &format!("k{n}"),
                &DemoState {
                    n,
                    label: "".into(),
                },
            )
            .await
            .unwrap();
        }
        let mut keys = cp.list().await.unwrap();
        keys.sort();
        assert_eq!(keys, vec!["k0", "k1", "k2"]);

        cp.delete("k1").await.unwrap();
        cp.delete("k1").await.unwrap(); // idempotent
        let mut keys = cp.list().await.unwrap();
        keys.sort();
        assert_eq!(keys, vec!["k0", "k2"]);
    }

    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    struct Score {
        score: f64,
    }

    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    struct MaybeScore {
        score: Option<f64>,
    }

    #[tokio::test]
    async fn file_save_refuses_a_state_that_does_not_load_back() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<Score> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let err = cp.save("k", &Score { score: f64::NAN }).await.unwrap_err();
        assert!(
            matches!(err, AgentError::InvalidArguments(_)),
            "got {err:?}"
        );
        assert!(cp.list().await.unwrap().is_empty());
        assert_eq!(cp.load("k").await.unwrap(), None);
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn file_non_finite_float_in_option_loads_as_none() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<MaybeScore> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let s = MaybeScore {
            score: Some(f64::INFINITY),
        };
        cp.save("k", &s).await.unwrap();
        assert_eq!(
            cp.load("k").await.unwrap(),
            Some(MaybeScore { score: None })
        );
    }

    #[tokio::test]
    async fn file_save_skips_a_temp_name_that_exists_and_keeps_that_file() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let start = TMP_COUNTER.load(Ordering::Relaxed);
        let leftovers: Vec<_> = (start..start + 200)
            .map(|n| {
                let name = format!("k.json.{}.{n}.tmp", std::process::id());
                let p = tmp.path().join(name);
                std::fs::write(&p, b"other").unwrap();
                p
            })
            .collect();
        cp.save("k", &state(7)).await.unwrap();
        assert_eq!(cp.load("k").await.unwrap(), Some(state(7)));
        for p in leftovers {
            assert_eq!(std::fs::read(p).unwrap(), b"other");
        }
    }

    #[tokio::test]
    async fn file_save_fails_when_the_root_is_gone() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("gone");
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(&root).await.unwrap();
        std::fs::remove_dir(&root).unwrap();
        assert!(matches!(
            cp.save("k", &state(1)).await,
            Err(AgentError::IoError(_))
        ));
    }

    #[tokio::test]
    async fn file_save_load_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let s = DemoState {
            n: 99,
            label: "saved".into(),
        };
        cp.save("session-1", &s).await.unwrap();

        // Round-trip through a fresh handle pointed at the same dir.
        let cp2: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        assert_eq!(cp2.load("session-1").await.unwrap(), Some(s));
    }

    #[tokio::test]
    async fn file_list_and_delete() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        for n in 0..3 {
            cp.save(
                &format!("k{n}"),
                &DemoState {
                    n,
                    label: "".into(),
                },
            )
            .await
            .unwrap();
        }
        let mut keys = cp.list().await.unwrap();
        keys.sort();
        assert_eq!(keys, vec!["k0", "k1", "k2"]);

        cp.delete("k1").await.unwrap();
        cp.delete("k1").await.unwrap(); // idempotent
        let mut keys = cp.list().await.unwrap();
        keys.sort();
        assert_eq!(keys, vec!["k0", "k2"]);
    }

    #[tokio::test]
    async fn file_sanitizes_dangerous_keys() {
        // A key containing `/` must not escape the root.
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let s = DemoState {
            n: 1,
            label: "".into(),
        };
        cp.save("../escape", &s).await.unwrap();

        // Everything stays inside the root.
        let entries: Vec<_> = std::fs::read_dir(tmp.path()).unwrap().collect();
        assert_eq!(entries.len(), 1);
        assert!(cp.load("../escape").await.unwrap().is_some());
    }

    fn state(n: i32) -> DemoState {
        DemoState {
            n,
            label: String::new(),
        }
    }

    /// Keys that the old scheme mapped to one file stay apart (#664).
    #[tokio::test]
    async fn file_keys_do_not_collide() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let keys = ["a/b", "a_b", "a\\b", "a:b", "a%2Fb"];
        for (n, key) in (0..).zip(keys) {
            cp.save(key, &state(n)).await.unwrap();
        }
        for (n, key) in (0..).zip(keys) {
            assert_eq!(cp.load(key).await.unwrap(), Some(state(n)), "{key:?}");
        }
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), keys.len());
    }

    /// `list` returns the saved keys, not the file names (#664).
    #[tokio::test]
    async fn file_list_returns_the_saved_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let mut keys = vec![
            "thread/42",
            "v1.2",
            "a b",
            "zürich-東京",
            "100%",
            "../x",
            ".",
            "",
            "plain_key-1",
        ];
        for key in &keys {
            cp.save(key, &state(1)).await.unwrap();
        }
        let mut listed = cp.list().await.unwrap();
        listed.sort();
        keys.sort();
        assert_eq!(listed, keys);
        for key in &keys {
            assert_eq!(cp.load(key).await.unwrap(), Some(state(1)), "{key:?}");
        }
    }

    /// A key such as `../x` stays in the root directory (#664).
    #[tokio::test]
    async fn file_key_cannot_leave_the_root() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("root");
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(&root).await.unwrap();
        for key in ["../x", "..", "/abs", "a/../../x", "..\\x"] {
            cp.save(key, &state(1)).await.unwrap();
        }
        let outside: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(outside, vec![std::ffi::OsString::from("root")]);
        for entry in std::fs::read_dir(&root).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            let stem = name.strip_suffix(".json").unwrap();
            assert!(!stem.contains(['.', '/', '\\']), "{name:?}");
        }
    }

    /// `list` skips a file name that is not the encoding of a key (#664).
    #[tokio::test]
    async fn file_list_skips_names_that_do_not_decode() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        cp.save("k", &state(1)).await.unwrap();
        for name in [
            "v1.2.json",   // old scheme: `.` is not encoded
            "%4.json",     // `%` without two hex digits
            "%zz.json",    // not hex
            "%41.json",    // `A` must not be encoded
            "%FF.json",    // not UTF-8
            "%c3%a9.json", // lower-case hex is not the encoding
            "k.json.tmp",
            "k.json.123.4.tmp", // temporary file of a save
            "notes.txt",
        ] {
            std::fs::write(tmp.path().join(name), b"{}").unwrap();
        }
        assert_eq!(cp.list().await.unwrap(), vec!["k".to_string()]);
    }

    #[test]
    fn key_encoding_round_trips() {
        assert_eq!(encode_key("a/b"), "a%2Fb");
        assert_eq!(encode_key("100%"), "100%25");
        assert_eq!(encode_key("é"), "%C3%A9");
        assert_eq!(decode_key("a%2Fb").as_deref(), Some("a/b"));
        assert_eq!(decode_key("%C3%A9").as_deref(), Some("é"));
        assert_eq!(decode_key("%2"), None);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn file_failed_save_keeps_old_file() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let old = DemoState {
            n: 1,
            label: "old".into(),
        };
        cp.save("k", &old).await.unwrap();

        // A root without write permission makes the save fail.
        use std::os::unix::fs::PermissionsExt;
        let mode = |m| std::fs::Permissions::from_mode(m);
        std::fs::set_permissions(tmp.path(), mode(0o500)).unwrap();
        let result = cp
            .save(
                "k",
                &DemoState {
                    n: 2,
                    label: "new".into(),
                },
            )
            .await;

        std::fs::set_permissions(tmp.path(), mode(0o700)).unwrap();
        assert!(result.is_err());
        assert_eq!(cp.load("k").await.unwrap(), Some(old));
    }

    /// A save that fails after it made its temporary file removes it (#689).
    #[tokio::test]
    async fn file_failed_rename_removes_temp_file() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        // A non-empty directory at the target path makes the rename fail.
        std::fs::create_dir(tmp.path().join("k.json")).unwrap();
        std::fs::write(tmp.path().join("k.json").join("inner"), b"x").unwrap();

        assert!(cp.save("k", &state(1)).await.is_err());

        let names: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("k.json")]);
    }

    /// Concurrent saves of one key leave one whole state and no temporary
    /// file (#689).
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn file_concurrent_saves_of_one_key_keep_one_whole_state() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: Arc<FileCheckpoint<DemoState>> =
            Arc::new(FileCheckpoint::new(tmp.path()).await.unwrap());
        // States of different lengths, so mixed bytes do not parse as one.
        let states: Vec<DemoState> = (0..64)
            .map(|n| DemoState {
                n,
                label: "x".repeat(usize::try_from(n).unwrap() * 97 % 1000),
            })
            .collect();
        for _round in 0..8 {
            let tasks: Vec<_> = states
                .iter()
                .cloned()
                .map(|s| {
                    let cp = Arc::clone(&cp);
                    tokio::spawn(async move { cp.save("k", &s).await })
                })
                .collect();
            for task in tasks {
                task.await.unwrap().unwrap();
            }
            let loaded = cp.load("k").await.unwrap().unwrap();
            assert!(states.contains(&loaded), "mixed state {loaded:?}");
        }
        assert_eq!(cp.list().await.unwrap(), vec!["k".to_string()]);
        let names: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("k.json")]);
    }

    /// A save or a delete that the caller cancels does not change what a later save did, and leaves
    /// no temporary file (#1688).
    #[tokio::test]
    async fn file_cancelled_call_does_not_undo_a_later_save() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<String> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let (old, new) = ("old ".repeat(10_000), "new".to_string());
        for n in 0..50 {
            let key = format!("k{n}");
            // One poll starts the work. A fast disk can end it before the poll returns.
            let _ = futures::poll!(cp.save(&key, &old));
            let _ = futures::poll!(cp.delete(&key));
            cp.save(&key, &new).await.unwrap();
        }
        // The cancelled calls end on the other threads.
        let count = || std::fs::read_dir(tmp.path()).unwrap().count();
        for _ in 0..100 {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            if count() == 50 {
                break;
            }
        }
        for n in 0..50 {
            let stored = cp.load(&format!("k{n}")).await.unwrap();
            assert_eq!(stored.as_ref(), Some(&new));
        }
        assert_eq!(count(), 50);

        // The caller stops to wait while the file is written.
        let path = tmp.path().join("k0.json");
        let result = write_checkpoint(&path, b"{}", &AtomicBool::new(true));
        assert_eq!(result.unwrap_err().kind(), std::io::ErrorKind::Interrupted);
        assert_eq!(count(), 50);
    }

    #[tokio::test]
    async fn file_save_leaves_no_temp_file() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        cp.save(
            "k",
            &DemoState {
                n: 1,
                label: "".into(),
            },
        )
        .await
        .unwrap();

        for entry in std::fs::read_dir(tmp.path()).unwrap() {
            let name = entry.unwrap().file_name();
            assert!(
                name.to_string_lossy().ends_with(".json"),
                "unexpected file {name:?}"
            );
        }
    }

    /// A key whose encoded name is too long for a file name is an error, not
    /// an `ENAMETOOLONG` from the file system. A key at the limit works.
    #[tokio::test]
    async fn file_key_with_a_too_long_encoded_name_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<DemoState> = FileCheckpoint::new(tmp.path()).await.unwrap();
        let at_limit = "a".repeat(200);
        cp.save(&at_limit, &state(1)).await.unwrap();
        assert_eq!(cp.load(&at_limit).await.unwrap(), Some(state(1)));
        assert_eq!(cp.list().await.unwrap(), vec![at_limit.clone()]);

        // 66 bytes outside the safe set encode to 198 bytes: still accepted.
        let wide = "\u{e9}".repeat(33);
        cp.save(&wide, &state(3)).await.unwrap();
        assert_eq!(cp.load(&wide).await.unwrap(), Some(state(3)));

        for key in ["a".repeat(201), "\u{e9}".repeat(100)] {
            let err = cp.save(&key, &state(2)).await.unwrap_err();
            assert!(matches!(err, AgentError::InvalidArguments(_)), "{err:?}");
            assert!(cp.load(&key).await.is_err());
            assert!(cp.delete(&key).await.is_err());
        }
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 2);
    }

    /// Two keys that differ only in case never share a file, also in two saves at the same time
    /// (#1686).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn file_keys_that_differ_only_in_case_do_not_share_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let cp: FileCheckpoint<String> = FileCheckpoint::new(dir.path()).await.unwrap();
        let first = "first".to_string();
        cp.save("Ab", &first).await.unwrap();
        // On a file system that sees the case, a link makes the same state.
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(dir.path().join("Ab.json"), dir.path().join("aB.json"));
        let refused = cp.save("aB", &"second".to_string()).await;
        assert!(matches!(refused, Err(AgentError::InvalidArguments(_))));
        assert_eq!(cp.load("aB").await.unwrap(), None);
        cp.delete("aB").await.unwrap();
        assert_eq!(cp.load("Ab").await.unwrap().as_ref(), Some(&first));
        cp.save("Ab", &first).await.unwrap();
        cp.delete("Ab").await.unwrap();
        cp.delete("Ab").await.unwrap();
        assert_eq!(cp.load("Ab").await.unwrap(), None);
        // Another error of the system keeps its kind.
        std::fs::create_dir_all(dir.path().join("d.json").join("inner")).unwrap();
        let failed = cp.save("d", &first).await;
        assert!(matches!(failed, Err(AgentError::IoError(_))));
        assert!(matches!(cp.delete("d").await, Err(AgentError::IoError(_))));

        for n in 0..50 {
            let save = |key: String| {
                let root = dir.path().to_path_buf();
                tokio::spawn(async move {
                    let cp: FileCheckpoint<String> = FileCheckpoint::new(root).await.unwrap();
                    (cp.save(&key, &key).await.is_ok(), cp, key)
                })
            };
            let saves = [save(format!("Cc{n}")), save(format!("cC{n}"))];
            let mut stored = 0;
            for task in saves {
                let (ok, cp, key) = task.await.unwrap();
                assert_eq!(cp.load(&key).await.unwrap(), ok.then(|| key.clone()));
                stored += usize::from(ok);
            }
            assert!(stored >= 1);
        }
    }
}
