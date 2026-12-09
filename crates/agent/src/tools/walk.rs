//! A bounded directory walk for the summary tools (#592).
//!
//! The walk does not follow a symbolic link, does not go deeper than
//! [`MAX_DEPTH`] levels and does not visit more than [`MAX_ENTRIES`] entries.
//! A walk that stops at a limit sets [`Budget::truncated`].

use std::io::BufRead as _;
use std::path::{Path, PathBuf};

use crate::error::{AgentError, AgentResult};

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
/// Each entry takes one unit of `budget`.
pub(crate) fn entries(dir: &Path, budget: &mut Budget) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(read) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in read.flatten() {
        if entry.file_name().to_string_lossy().starts_with('.') {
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
pub(crate) fn count(path: &Path, depth_left: u32, budget: &mut Budget) -> (u64, u64) {
    match kind(path) {
        Kind::File => (1, count_lines(path)),
        Kind::Dir if depth_left == 0 => {
            budget.truncated = true;
            (0, 0)
        }
        Kind::Dir => {
            let mut files = 0;
            let mut lines = 0;
            for child in entries(path, budget) {
                let (f, l) = count(&child, depth_left - 1, budget);
                files += f;
                lines += l;
            }
            (files, lines)
        }
        Kind::Other => (0, 0),
    }
}

/// Count the lines of a file. Returns 0 for a file that cannot be opened.
pub(crate) fn count_lines(path: &Path) -> u64 {
    let Ok(file) = std::fs::File::open(path) else {
        return 0;
    };
    std::io::BufReader::new(file).lines().count() as u64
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
        assert_eq!(entries(dir.path(), &mut budget).len(), 2);
        assert!(budget.truncated);

        let mut budget = Budget::new(10);
        let all = entries(dir.path(), &mut budget);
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
        assert_eq!(count_lines(Path::new("/nonexistent-kit-walk/f.txt")), 0);
    }

    #[test]
    fn entries_of_a_missing_dir_are_empty() {
        let mut budget = Budget::new(10);
        assert!(entries(Path::new("/nonexistent-kit-walk"), &mut budget).is_empty());
    }

    #[test]
    fn count_stops_at_the_depth_limit() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("a/b")).unwrap();
        std::fs::write(dir.path().join("a/one.txt"), "1\n").unwrap();
        std::fs::write(dir.path().join("a/b/two.txt"), "1\n2\n").unwrap();

        let mut budget = Budget::new(100);
        assert_eq!(count(dir.path(), 3, &mut budget), (2, 3));
        assert!(!budget.truncated);

        let mut budget = Budget::new(100);
        assert_eq!(count(dir.path(), 2, &mut budget), (1, 1));
        assert!(budget.truncated);
    }

    #[cfg(unix)]
    #[test]
    fn count_does_not_follow_a_link_loop() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("f.txt"), "1\n").unwrap();
        std::os::unix::fs::symlink(".", dir.path().join("loop")).unwrap();

        let mut budget = Budget::new(100);
        assert_eq!(count(dir.path(), MAX_DEPTH, &mut budget), (1, 1));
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
