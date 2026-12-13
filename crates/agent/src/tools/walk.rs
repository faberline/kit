//! A bounded directory walk for the summary tools (#592).
//!
//! The walk does not follow a symbolic link, does not go deeper than
//! [`MAX_DEPTH`] levels and does not visit more than [`MAX_ENTRIES`] entries.
//! A walk that stops at a limit, or that cannot read a directory or a file,
//! sets [`Budget::truncated`].

use std::io::Read;
use std::path::{Path, PathBuf};

use crate::error::{AgentError, AgentResult};
use crate::security::SecurityPolicy;

/// Deepest directory level that a walk enters below its root.
pub(crate) const MAX_DEPTH: u32 = 32;

/// Most directory entries that one walk visits.
pub(crate) const MAX_ENTRIES: u64 = 50_000;

/// The entries that a walk can still visit.
pub(crate) struct Budget {
    left: u64,
    /// True when the walk stopped at a limit, so the counts are too low.
    pub(crate) truncated: bool,
}

impl Budget {
    pub(crate) fn new(limit: u64) -> Self {
        Self {
            left: limit,
            truncated: false,
        }
    }

    /// Take one entry. Returns false, and sets `truncated`, when none is left.
    fn take(&mut self) -> bool {
        if self.left == 0 {
            self.truncated = true;
            return false;
        }
        self.left -= 1;
        true
    }
}

/// The path to walk for `checked`, a root that `SecurityPolicy::checked_path`
/// gave. When the root itself is a symbolic link, the walk starts at its
/// target, and the target must pass `policy.check_path` too (#1712). A link met
/// during the walk is not followed. A dangling link stays as it is, so the
/// caller finds that it does not exist.
pub(crate) fn root(policy: &SecurityPolicy, checked: PathBuf) -> AgentResult<PathBuf> {
    let is_link = std::fs::symlink_metadata(&checked).is_ok_and(|m| m.file_type().is_symlink());
    match checked.canonicalize() {
        Ok(target) if is_link => {
            policy.check_path(&target)?;
            Ok(target)
        }
        _ => Ok(checked),
    }
}

/// What a path is, read without following a symbolic link.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    File,
    Dir,
    /// A symbolic link, another special file, or a path that cannot be read.
    Other,
}

/// The kind of `path`. A symbolic link is [`Kind::Other`]: the walk does not follow it.
pub(crate) fn kind(path: &Path) -> Kind {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Kind::File,
        Ok(meta) if meta.is_dir() => Kind::Dir,
        _ => Kind::Other,
    }
}

/// The entries of `dir` whose names do not start with `.`, sorted by path.
/// An entry that `policy.check_path` refuses (for example in `blocked_paths`)
/// is left out. Each other entry takes one unit of `budget`. A directory that
/// cannot be read has no entries and sets `budget.truncated`.
pub(crate) fn entries(dir: &Path, policy: &SecurityPolicy, budget: &mut Budget) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(read) = std::fs::read_dir(dir) else {
        budget.truncated = true;
        return out;
    };
    for entry in read.flatten() {
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        if policy.check_path(&entry.path()).is_err() {
            continue;
        }
        if !budget.take() {
            break;
        }
        out.push(entry.path());
    }
    out.sort();
    out
}

/// Count the files and their lines under `path`, at most `depth_left` levels down.
/// A file above `policy.max_file_bytes` counts as a file with no lines and sets
/// `budget.truncated`.
pub(crate) fn count(
    path: &Path,
    policy: &SecurityPolicy,
    depth_left: u32,
    budget: &mut Budget,
) -> (u64, u64) {
    match kind(path) {
        Kind::File => (1, count_lines(path, policy.max_file_bytes, budget)),
        Kind::Dir if depth_left == 0 => {
            budget.truncated = true;
            (0, 0)
        }
        Kind::Dir => {
            let mut files = 0;
            let mut lines = 0;
            for child in entries(path, policy, budget) {
                let (f, l) = count(&child, policy, depth_left - 1, budget);
                files += f;
                lines += l;
            }
            (files, lines)
        }
        Kind::Other => (0, 0),
    }
}

/// Count the lines of a file. Returns 0 and sets `budget.truncated` for a file
/// that cannot be opened or that is larger than `max_bytes`.
/// The read never goes past `max_bytes`, also when the file grows.
pub(crate) fn count_lines(path: &Path, max_bytes: usize, budget: &mut Budget) -> u64 {
    let Ok(file) = std::fs::File::open(path) else {
        budget.truncated = true;
        return 0;
    };
    let too_large = file
        .metadata()
        .map(|meta| meta.len() > max_bytes as u64)
        .unwrap_or(false);
    if too_large {
        budget.truncated = true;
        return 0;
    }
    newlines(&mut file.take(max_bytes as u64))
}

/// Count the lines of `reader`. A last line without a newline counts too. A
/// read error ends the count, so a file that always fails cannot hold the walk.
fn newlines(reader: &mut dyn Read) -> u64 {
    let mut buffer = [0u8; 16 * 1024];
    let mut lines = 0;
    let mut open_line = false;
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => {
                let part = &buffer[..n];
                lines += part.iter().filter(|b| **b == b'\n').count() as u64;
                open_line = part[n - 1] != b'\n';
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    lines + u64::from(open_line)
}

/// The entries below `root`, in walk order, that `policy.check_path` accepts.
/// The walk does not follow a symbolic link and does not go deeper than
/// [`MAX_DEPTH`] levels. It does not visit more entries than `budget` allows.
/// A refused entry, and the directory below it, are left out. When a limit
/// stops the walk, or when a directory cannot be read, `budget.truncated` is set.
pub(crate) fn bounded<'a>(
    root: &Path,
    policy: &'a SecurityPolicy,
    budget: &'a mut Budget,
) -> impl Iterator<Item = walkdir::DirEntry> + 'a {
    walkdir::WalkDir::new(root)
        .follow_links(false)
        .max_depth(MAX_DEPTH as usize)
        .into_iter()
        .filter_entry(|e| policy.check_path(e.path()).is_ok())
        .map_while(|e| {
            let Ok(e) = e else {
                budget.truncated = true;
                return Some(None);
            };
            if e.depth() >= MAX_DEPTH as usize && e.file_type().is_dir() {
                budget.truncated = true;
            }
            budget.take().then_some(Some(e))
        })
        .flatten()
}

/// Run a blocking walk off the async worker threads.
pub(crate) async fn blocking<T, F>(walk: F) -> AgentResult<T>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(walk)
        .await
        .map_err(|e| AgentError::ToolError(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn permissive() -> SecurityPolicy {
        SecurityPolicy::permissive()
    }

    #[test]
    fn entries_skip_a_blocked_directory() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("secrets")).unwrap();
        std::fs::write(dir.path().join("secrets/key.txt"), "k\n").unwrap();
        std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
        let policy = SecurityPolicy::builder()
            .with_allowed_paths(vec![dir.path().to_path_buf()])
            .with_blocked_paths(vec![dir.path().join("secrets")])
            .build();

        let mut budget = Budget::new(10);
        assert_eq!(
            entries(dir.path(), &policy, &mut budget),
            vec![dir.path().join("a.txt")]
        );
        let mut budget = Budget::new(10);
        assert_eq!(count(dir.path(), &policy, MAX_DEPTH, &mut budget), (1, 1));
    }

    #[test]
    fn count_skips_a_file_above_the_size_limit() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("big.txt"), "1\n2\n3\n4\n").unwrap();
        std::fs::write(dir.path().join("small.txt"), "1\n").unwrap();
        let policy = SecurityPolicy::builder()
            .with_allowed_paths(vec![dir.path().to_path_buf()])
            .with_blocked_paths(vec![])
            .with_max_file_bytes(4)
            .build();

        let mut budget = Budget::new(10);
        assert_eq!(count(dir.path(), &policy, MAX_DEPTH, &mut budget), (2, 1));
        assert!(budget.truncated);
    }

    /// Gives each result in turn, then the last kind of error without end.
    struct Script(Vec<std::io::Result<&'static [u8]>>);

    impl Read for Script {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            match self.0.pop() {
                Some(part) => part?.read(out),
                None => Err(std::io::Error::other("the disk is gone")),
            }
        }
    }

    /// A read error ends the count (#1661).
    #[test]
    fn newlines_end_at_a_read_error() {
        let interrupted = Err(std::io::ErrorKind::Interrupted.into());
        let script = vec![Ok(&b"b\nc"[..]), interrupted, Ok(&b"a\n"[..])];
        assert_eq!(newlines(&mut Script(script)), 3);
        for (text, count) in [("", 0), ("a", 1), ("a\n", 1), ("a\n\n", 2), ("\na", 2)] {
            assert_eq!(newlines(&mut text.as_bytes()), count, "{text:?}");
        }
    }

    #[test]
    fn budget_stops_and_marks_truncated() {
        let mut budget = Budget::new(1);
        assert!(budget.take());
        assert!(!budget.truncated);
        assert!(!budget.take());
        assert!(budget.truncated);
    }

    #[test]
    fn entries_stop_at_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a", "b", "c", ".hidden"] {
            std::fs::write(dir.path().join(name), "x\n").unwrap();
        }
        let mut budget = Budget::new(2);
        assert_eq!(entries(dir.path(), &permissive(), &mut budget).len(), 2);
        assert!(budget.truncated);

        let mut budget = Budget::new(10);
        let all = entries(dir.path(), &permissive(), &mut budget);
        assert_eq!(
            all,
            vec![
                dir.path().join("a"),
                dir.path().join("b"),
                dir.path().join("c")
            ]
        );
        assert!(!budget.truncated);
    }

    #[test]
    fn count_lines_of_a_missing_file_is_zero() {
        let mut budget = Budget::new(10);
        assert_eq!(
            count_lines(Path::new("/nonexistent-kit-walk/f.txt"), 100, &mut budget),
            0
        );
        assert!(budget.truncated);
    }

    #[test]
    fn entries_of_a_missing_dir_are_empty() {
        let mut budget = Budget::new(10);
        assert!(entries(
            Path::new("/nonexistent-kit-walk"),
            &permissive(),
            &mut budget
        )
        .is_empty());
        assert!(budget.truncated);
    }

    #[test]
    fn count_stops_at_the_depth_limit() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("a/b")).unwrap();
        std::fs::write(dir.path().join("a/one.txt"), "1\n").unwrap();
        std::fs::write(dir.path().join("a/b/two.txt"), "1\n2\n").unwrap();

        let mut budget = Budget::new(100);
        assert_eq!(count(dir.path(), &permissive(), 3, &mut budget), (2, 3));
        assert!(!budget.truncated);

        let mut budget = Budget::new(100);
        assert_eq!(count(dir.path(), &permissive(), 2, &mut budget), (1, 1));
        assert!(budget.truncated);
    }

    #[cfg(unix)]
    #[test]
    fn count_does_not_follow_a_link_loop() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("f.txt"), "1\n").unwrap();
        std::os::unix::fs::symlink(".", dir.path().join("loop")).unwrap();

        let mut budget = Budget::new(100);
        assert_eq!(
            count(dir.path(), &permissive(), MAX_DEPTH, &mut budget),
            (1, 1)
        );
        assert!(!budget.truncated);
        assert_eq!(kind(&dir.path().join("loop")), Kind::Other);
    }

    #[tokio::test]
    async fn blocking_returns_the_value_and_maps_a_panic() {
        assert_eq!(blocking(|| 7).await.unwrap(), 7);
        let err = blocking(|| -> u8 { panic!("walk failed") })
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::ToolError(_)), "{err:?}");
    }
}
