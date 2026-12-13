use crate::error::{AgentError, AgentResult};
use crate::security::SecurityPolicy;
use crate::tools::tool::{Tool, ToolParameter};
use crate::tools::walk::{self, Budget, MAX_ENTRIES};
use async_trait::async_trait;
use regex::Regex;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncReadExt;

/// Read a regular file as text. Refuse a FIFO, a device or a directory. Read at
/// most `limit` bytes. End the whole operation after `timeout`.
pub(crate) async fn read_regular_file(
    path: &Path,
    limit: usize,
    timeout: Duration,
    too_large: &str,
) -> AgentResult<String> {
    let read = async {
        let metadata = tokio::fs::metadata(path).await?;
        if !metadata.is_file() {
            return Err(AgentError::InvalidArguments(
                "Path is not a regular file".to_string(),
            ));
        }
        let file = tokio::fs::File::open(path).await?;
        let mut bytes = Vec::new();
        file.take((limit as u64).saturating_add(1))
            .read_to_end(&mut bytes)
            .await?;
        let size = metadata.len().max(bytes.len() as u64);
        if size > limit as u64 {
            return Err(AgentError::InvalidArguments(format!(
                "{too_large}: {size} bytes (max: {limit} bytes)"
            )));
        }
        String::from_utf8(bytes).map_err(|_| {
            AgentError::from(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "stream did not contain valid UTF-8",
            ))
        })
    };
    within(timeout, read).await
}

/// End `operation` with [`AgentError::Timeout`] when it runs longer than `timeout`.
pub(crate) async fn within<T>(
    timeout: Duration,
    operation: impl std::future::Future<Output = AgentResult<T>>,
) -> AgentResult<T> {
    tokio::time::timeout(timeout, operation)
        .await
        .map_err(|_| AgentError::Timeout(crate::cancellation_timeout::timeout_secs(timeout)))?
}

/// The text without a byte order mark, which editors on Windows write at the start of a file.
pub(crate) fn without_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

/// `text` with the line break `\r\n` in place of each `\n`.
fn with_crlf(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\n', "\r\n")
}

/// The places of a text in a file that has both line breaks, `\n` and `\r\n`.
struct MixedBreaks {
    /// The content with only `\n`.
    text: String,
    /// The position in `text` of each line break, and true when it is `\r\n` in the file.
    breaks: Vec<(usize, bool)>,
    /// The position in `text` of each line break that is `\r\n` in the file.
    crlf: Vec<usize>,
}

impl MixedBreaks {
    fn new(content: &str) -> Self {
        let text = content.replace("\r\n", "\n");
        let is_crlf = |(at, _): (usize, &str)| content[..at].ends_with('\r');
        let kinds = content.match_indices('\n').map(is_crlf);
        let places = text.match_indices('\n').map(|(at, _)| at);
        let breaks: Vec<(usize, bool)> = places.zip(kinds).collect();
        let crlf = breaks.iter().filter(|b| b.1).map(|b| b.0).collect();
        Self { text, breaks, crlf }
    }

    /// The position in the file of the position `at` in `text`.
    fn in_file(&self, at: usize) -> usize {
        at + self.crlf.partition_point(|&b| b < at)
    }

    /// Each place of `old` in the file, and true when the new text there needs `\r\n`. A place
    /// takes the kind of its own first line break, or of the next one, or of the last one.
    fn places<'a>(&'a self, old: &'a str) -> impl Iterator<Item = (usize, usize, bool)> + 'a {
        self.text.match_indices(old).map(|(at, _)| {
            let next = self.breaks.partition_point(|b| b.0 < at);
            let kind = self.breaks.get(next).or(self.breaks.last());
            let crlf = kind.is_some_and(|b| b.1);
            (self.in_file(at), self.in_file(at + old.len()), crlf)
        })
    }
}

/// Tool for reading file contents
///
/// The result has no byte order mark and no `\r` at the end of a line. The file must be UTF-8. The
/// tool gives an error for another encoding, because an edit of text with replacement characters
/// would destroy the file.
pub struct ReadFileTool {
    max_file_size: usize,
    default_line_limit: usize,
    policy: Arc<SecurityPolicy>,
}

impl ReadFileTool {
    /// Create the tool with a 10 MiB file size limit and the default [`SecurityPolicy`].
    pub fn new() -> Self {
        Self {
            max_file_size: 10 * 1024 * 1024,
            default_line_limit: 2000,
            policy: Arc::new(SecurityPolicy::default()),
        }
    }

    /// Set the largest file that the tool reads, in bytes. The security policy limit also applies, and the smaller limit wins.
    pub fn with_max_file_size(mut self, size: usize) -> Self {
        self.max_file_size = size;
        self
    }

    /// Set the security policy that checks each path.
    pub fn with_policy(mut self, policy: Arc<SecurityPolicy>) -> Self {
        self.policy = policy;
        self
    }

    async fn read_file_impl(&self, args: ReadFileArgs) -> AgentResult<serde_json::Value> {
        let path = self.policy.checked_path(Path::new(&args.file_path))?;

        if !path.exists() {
            return Err(AgentError::FileNotFound(args.file_path));
        }

        let limit = self.max_file_size.min(self.policy.max_file_bytes);
        let content =
            read_regular_file(&path, limit, self.policy.file_timeout, "File too large").await?;
        let lines: Vec<&str> = without_bom(&content).lines().collect();

        let offset = args.offset.unwrap_or(0);
        let limit = args.limit.unwrap_or(self.default_line_limit);

        let start = offset.min(lines.len());
        let end = start.saturating_add(limit).min(lines.len());
        let selected_lines = &lines[start..end];

        let formatted: String = selected_lines
            .iter()
            .enumerate()
            .map(|(i, line)| {
                let line_num = start + i + 1;
                format!("{:>6}\t{}", line_num, line)
            })
            .collect::<Vec<_>>()
            .join("\n");

        Ok(serde_json::json!({
            "content": formatted,
            "total_lines": lines.len(),
            "offset": start,
            "limit": end - start,
            "truncated": end < lines.len()
        }))
    }
}

impl Default for ReadFileTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct ReadFileArgs {
    file_path: String,
    offset: Option<usize>,
    limit: Option<usize>,
}

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        "read_file"
    }

    fn requires_approval(&self) -> bool {
        self.policy.requires_approval(self.name())
    }

    fn description(&self) -> &str {
        "Read the contents of a file. Returns content with line numbers."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "file_path".to_string(),
                description: "The absolute path to the file to read".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "offset".to_string(),
                description: "Line number to start reading from (0-indexed)".to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
            ToolParameter {
                name: "limit".to_string(),
                description: "Maximum number of lines to read".to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: ReadFileArgs = serde_json::from_value(arguments)?;
        self.read_file_impl(args).await
    }
}

/// Tool for writing file contents
pub struct WriteFileTool {
    policy: Arc<SecurityPolicy>,
}

impl WriteFileTool {
    /// Create the tool with the default [`SecurityPolicy`].
    pub fn new() -> Self {
        Self {
            policy: Arc::new(SecurityPolicy::default()),
        }
    }

    /// Set the security policy that checks each path.
    pub fn with_policy(mut self, policy: Arc<SecurityPolicy>) -> Self {
        self.policy = policy;
        self
    }

    async fn write_file_impl(&self, args: WriteFileArgs) -> AgentResult<serde_json::Value> {
        let path = self.policy.checked_path(Path::new(&args.file_path))?;

        if args.content.len() > self.policy.max_file_bytes {
            return Err(AgentError::InvalidArguments(format!(
                "Content too large: {} bytes (max: {} bytes)",
                args.content.len(),
                self.policy.max_file_bytes
            )));
        }

        let write = async {
            if let Some(parent) = path.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            let existing = tokio::fs::metadata(&path).await;
            if existing.is_ok_and(|metadata| !metadata.is_file()) {
                return Err(AgentError::InvalidArguments(
                    "Path is not a regular file".to_string(),
                ));
            }
            tokio::fs::write(&path, &args.content).await?;
            Ok(())
        };
        within(self.policy.file_timeout, write).await?;

        let lines = args.content.lines().count();
        let bytes = args.content.len();

        Ok(serde_json::json!({
            "success": true,
            "file_path": args.file_path,
            "lines_written": lines,
            "bytes_written": bytes
        }))
    }
}

impl Default for WriteFileTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct WriteFileArgs {
    file_path: String,
    content: String,
}

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &str {
        "write_file"
    }

    fn requires_approval(&self) -> bool {
        self.policy.requires_approval(self.name())
    }

    fn description(&self) -> &str {
        "Write content to a file. Creates the file if it doesn't exist."
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "file_path".to_string(),
                description: "The absolute path to the file to write".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "content".to_string(),
                description: "The content to write to the file".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: WriteFileArgs = serde_json::from_value(arguments)?;
        self.write_file_impl(args).await
    }
}

/// Tool for editing files with precise text replacement
///
/// The line breaks of the file stay. `read_file` does not show the `\r` of the line break `\r\n`,
/// so a `\n` in `old_string` and in `new_string` means `\r\n` when the file has only this line
/// break. In a file with both line breaks, a `\n` in `old_string` is each of the two, and the new
/// text gets the line break of its place. An `old_string` with a `\r` is the text as it is, or, when
/// the file does not have it, the text with only `\r\n`.
pub struct EditFileTool {
    policy: Arc<SecurityPolicy>,
}

impl EditFileTool {
    /// Create the tool with the default [`SecurityPolicy`].
    pub fn new() -> Self {
        Self {
            policy: Arc::new(SecurityPolicy::default()),
        }
    }

    /// Set the security policy that checks each path.
    pub fn with_policy(mut self, policy: Arc<SecurityPolicy>) -> Self {
        self.policy = policy;
        self
    }

    async fn edit_file_impl(&self, args: EditFileArgs) -> AgentResult<serde_json::Value> {
        let path = self.policy.checked_path(Path::new(&args.file_path))?;

        if args.old_string.is_empty() {
            return Err(AgentError::InvalidArguments(
                "old_string must not be empty".to_string(),
            ));
        }

        if !path.exists() {
            return Err(AgentError::FileNotFound(args.file_path));
        }

        let content = read_regular_file(
            &path,
            self.policy.max_file_bytes,
            self.policy.file_timeout,
            "Content too large",
        )
        .await?;
        let breaks = content.matches('\n').count();
        let crlf_breaks = content.matches("\r\n").count();
        let mut args = args;
        // A `\r` in `old_string` names one kind of line break.
        let is_mixed = crlf_breaks > 0 && crlf_breaks < breaks;
        let mixed = (is_mixed && !args.old_string.contains('\r'))
            .then(|| (MixedBreaks::new(&content), with_crlf(&args.new_string)));
        let is_there = mixed.is_some() || content.contains(&args.old_string);
        if crlf_breaks > 0 && (crlf_breaks == breaks || !is_there) {
            args.old_string = with_crlf(&args.old_string);
            args.new_string = with_crlf(&args.new_string);
        }
        let occurrences = match &mixed {
            Some((mixed, _)) => mixed.places(&args.old_string).count(),
            None => content.matches(&args.old_string).count(),
        };

        if occurrences == 0 {
            return Err(AgentError::EditFailed(format!(
                "old_string not found in file: '{}'",
                if args.old_string.len() > 50 {
                    let cut = crate::tools::text::floor_char_boundary(&args.old_string, 50);
                    format!("{}...", &args.old_string[..cut])
                } else {
                    args.old_string.clone()
                }
            )));
        }

        if !args.replace_all.unwrap_or(false) && occurrences > 1 {
            return Err(AgentError::EditFailed(format!(
                "old_string found {} times. Use replace_all=true or provide more context.",
                occurrences
            )));
        }

        // Compute the result size before the replace. The matches do not
        // overlap, so `replaced * old_string.len()` is at most `content.len()`.
        let replaced = if args.replace_all.unwrap_or(false) {
            occurrences
        } else {
            1
        };
        let new_len = match &mixed {
            Some((mixed, new_crlf)) => {
                let places = mixed.places(&args.old_string).take(replaced);
                places.fold(content.len(), |len, (start, end, crlf)| {
                    let new = if crlf { new_crlf } else { &args.new_string };
                    (len - (end - start)).saturating_add(new.len())
                })
            }
            None => (content.len() - replaced * args.old_string.len())
                .saturating_add(replaced.saturating_mul(args.new_string.len())),
        };
        if new_len > self.policy.max_file_bytes {
            return Err(AgentError::InvalidArguments(format!(
                "Content too large: {} bytes (max: {} bytes)",
                new_len, self.policy.max_file_bytes
            )));
        }

        let new_content = match &mixed {
            Some((mixed, new_crlf)) => {
                let mut text = String::with_capacity(new_len);
                let mut done = 0;
                for (start, end, crlf) in mixed.places(&args.old_string).take(replaced) {
                    text.push_str(&content[done..start]);
                    text.push_str(if crlf { new_crlf } else { &args.new_string });
                    done = end;
                }
                text.push_str(&content[done..]);
                text
            }
            None => content.replacen(&args.old_string, &args.new_string, replaced),
        };

        tokio::fs::write(&path, &new_content).await?;

        Ok(serde_json::json!({
            "success": true,
            "file_path": args.file_path,
            "replacements": if args.replace_all.unwrap_or(false) { occurrences } else { 1 }
        }))
    }
}

impl Default for EditFileTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct EditFileArgs {
    file_path: String,
    old_string: String,
    new_string: String,
    replace_all: Option<bool>,
}

#[async_trait]
impl Tool for EditFileTool {
    fn name(&self) -> &str {
        "edit_file"
    }

    fn requires_approval(&self) -> bool {
        self.policy.requires_approval(self.name())
    }

    fn description(&self) -> &str {
        "Edit a file by replacing old_string with new_string."
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "file_path".to_string(),
                description: "The absolute path to the file to edit".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "old_string".to_string(),
                description: "The exact text to replace".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "new_string".to_string(),
                description: "The text to replace old_string with".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "replace_all".to_string(),
                description: "If true, replace all occurrences".to_string(),
                required: false,
                parameter_type: "boolean".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: EditFileArgs = serde_json::from_value(arguments)?;
        self.edit_file_impl(args).await
    }
}

/// The path of a walked `entry` in the form the caller gave: `base` joined
/// with the part of `entry` below `root`, the checked form of `base`.
fn shown_path(base: &str, root: &Path, entry: &Path) -> PathBuf {
    // `join` with an absolute path gives that path, so an entry outside
    // `root` is shown as it is.
    let rest = entry.strip_prefix(root).unwrap_or(entry);
    if rest.as_os_str().is_empty() {
        PathBuf::from(base)
    } else {
        Path::new(base).join(rest)
    }
}

/// Most patterns that the braces of one glob pattern can give.
const MAX_GLOB_PATTERNS: usize = 100;

/// The patterns that `pattern` means: one for each choice in braces, such as `*.{ts,tsx}`. A brace
/// without a comma or without its other half is a normal character, as in a shell. So is each
/// character in `[...]`.
fn expand_braces(pattern: &str) -> AgentResult<Vec<String>> {
    let mut done = Vec::new();
    let mut open = vec![pattern.to_string()];
    while let Some(text) = open.pop() {
        match first_choice(&text) {
            None => done.push(text),
            Some((braces, commas)) => {
                // Before the loop: each choice makes a copy of the whole text.
                if done.len() + open.len() + commas.len() >= MAX_GLOB_PATTERNS {
                    return Err(AgentError::PatternError(format!(
                        "the braces give more than {MAX_GLOB_PATTERNS} patterns"
                    )));
                }
                let ends = commas.iter().copied().chain([braces.end]);
                let mut start = braces.start + 1;
                for end in ends {
                    let (before, after) = (&text[..braces.start], &text[braces.end + 1..]);
                    open.push(format!("{before}{}{after}", &text[start..end]));
                    start = end + 1;
                }
            }
        }
    }
    Ok(done)
}

/// The place of the first braces with a choice (the `{` and the `}`), and of their commas.
fn first_choice(text: &str) -> Option<(std::ops::Range<usize>, Vec<usize>)> {
    // For each open brace: its place and its commas.
    let mut open: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut found: Option<(std::ops::Range<usize>, Vec<usize>)> = None;
    let mut class_end = 0;
    for (i, c) in text.char_indices() {
        if i < class_end {
            continue;
        }
        match c {
            '[' => {
                // `]` as the first character, also behind `!`, is a normal character.
                let first = i + 1 + usize::from(text[i + 1..].starts_with('!'));
                let skip = first + usize::from(text[first..].starts_with(']'));
                class_end = text[skip..].find(']').map_or(0, |n| skip + n + 1);
            }
            '{' => open.push((i, Vec::new())),
            ',' => {
                if let Some((_, commas)) = open.last_mut() {
                    commas.push(i);
                }
            }
            '}' => {
                let choice = open.pop().filter(|(_, commas)| !commas.is_empty());
                let choice = choice.map(|(start, commas)| (start..i, commas));
                // An outer brace closes after the braces in it, and replaces them.
                let is_first = |new: &(std::ops::Range<usize>, Vec<usize>)| {
                    found.as_ref().is_none_or(|old| new.0.start < old.0.start)
                };
                found = choice.filter(is_first).or(found);
            }
            _ => {}
        }
    }
    found
}

/// Tool for finding files matching a glob pattern.
///
/// `*` and `?` do not match a `/`, `**` matches directories of any depth, and `{a,b}` matches `a`
/// or `b`. The case of a letter counts. A pattern without a `/` matches the name of a file at any
/// depth. Another pattern matches the path below the search root, or the path with the root in
/// front when the first name of the pattern has no wildcard, or is `**`. A pattern with a wildcard
/// never matches the root directory itself.
///
/// The search root must pass `SecurityPolicy::check_path`. When the root is a
/// symlink, the walk starts at its target, which must pass the check too; the
/// result keeps the given name. The walk skips
/// each entry that the policy refuses, for example a symlink whose target is
/// outside the allowed roots, and does not descend into a refused directory.
/// It does not follow a symlink below the root.
/// The walk goes at most 32 levels down, visits at most 50000 entries and runs
/// on a blocking thread. When a limit stops the walk, or when a directory cannot
/// be read, the result has `truncated: true`.
pub struct GlobTool {
    max_results: usize,
    max_entries: u64,
    policy: Arc<SecurityPolicy>,
}

impl GlobTool {
    /// Create the tool with a limit of 1000 results and the default [`SecurityPolicy`].
    pub fn new() -> Self {
        Self {
            max_results: 1000,
            max_entries: MAX_ENTRIES,
            policy: Arc::new(SecurityPolicy::default()),
        }
    }

    /// Set the security policy that checks each path.
    pub fn with_policy(mut self, policy: Arc<SecurityPolicy>) -> Self {
        self.policy = policy;
        self
    }

    /// Set the largest number of paths that the tool returns.
    pub fn with_max_results(mut self, max: usize) -> Self {
        self.max_results = max;
        self
    }

    async fn glob_impl(&self, args: GlobArgs) -> AgentResult<serde_json::Value> {
        let base_path = args.path.as_deref().unwrap_or(".");
        let pattern = &args.pattern;

        // The root has the same meaning as `./` at the start.
        let pattern = pattern.strip_prefix("./").unwrap_or(pattern);
        if Path::new(pattern).is_absolute() && !Path::new(base_path).is_absolute() {
            return Err(AgentError::InvalidArguments(
                "an absolute pattern needs an absolute path argument".to_string(),
            ));
        }
        let patterns = expand_braces(pattern)?
            .iter()
            .map(|p| glob::Pattern::new(p).map_err(|e| AgentError::PatternError(e.to_string())))
            .collect::<AgentResult<Vec<_>>>()?;
        // All fields: the `Default` of this type ignores the case, and its `new` does not.
        let options = glob::MatchOptions {
            case_sensitive: true,
            require_literal_separator: true,
            require_literal_leading_dot: false,
        };

        let root = walk::root(
            &self.policy,
            self.policy.checked_path(Path::new(base_path))?,
        )?;
        if !root.exists() {
            return Err(AgentError::FileNotFound(base_path.to_string()));
        }

        // The `*` of `*/a` would match the root itself, or the empty text in front of a first `/`.
        let can_have_root = |pattern: &glob::Pattern| {
            let first = pattern.as_str().split('/').next().unwrap_or_default();
            first == "**" || !first.contains(['*', '?', '['])
        };

        let policy = Arc::clone(&self.policy);
        let max_results = self.max_results;
        let max_entries = self.max_entries;
        let base_path = base_path.to_string();
        let (mut matches, truncated) = walk::blocking(move || {
            let mut matches = Vec::new();
            let mut truncated = false;
            let mut budget = Budget::new(max_entries);
            for entry in walk::bounded(&root, &policy, &mut budget) {
                let path = shown_path(&base_path, &root, entry.path());
                if let Some(path_str) = path.to_str() {
                    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    let relative = entry.path().strip_prefix(&root).unwrap_or(entry.path());
                    let with_root = path.strip_prefix(".").unwrap_or(&path);
                    // Only its name finds the root directory: no wildcard, and no empty pattern.
                    let is_root = entry.depth() == 0 && entry.file_type().is_dir();
                    let is_name = |p: &str| !p.is_empty() && !p.contains(['*', '?', '[']);
                    if patterns.iter().any(|pattern| {
                        (!is_root || is_name(pattern.as_str()))
                            && (pattern.matches_with(file_name, options)
                                || (can_have_root(pattern)
                                    && pattern.matches_path_with(with_root, options))
                                || pattern.matches_path_with(relative, options))
                    }) {
                        // One more match than the limit: the result is cut.
                        if matches.len() >= max_results {
                            truncated = true;
                            break;
                        }
                        matches.push(path_str.to_string());
                    }
                }
            }
            (matches, truncated || budget.truncated)
        })
        .await?;

        matches.sort();

        Ok(serde_json::json!({
            "matches": matches,
            "count": matches.len(),
            "truncated": truncated
        }))
    }
}

impl Default for GlobTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct GlobArgs {
    pattern: String,
    path: Option<String>,
}

#[async_trait]
impl Tool for GlobTool {
    fn name(&self) -> &str {
        "glob"
    }

    fn requires_approval(&self) -> bool {
        self.policy.requires_approval(self.name())
    }

    fn description(&self) -> &str {
        "Find files matching a glob pattern."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "pattern".to_string(),
                description:
                    "The glob pattern to match files against, e.g. '*.rs', 'src/**/*.{ts,tsx}'"
                        .to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "path".to_string(),
                description: "The directory to search in".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: GlobArgs = serde_json::from_value(arguments)?;
        self.glob_impl(args).await
    }
}

/// The largest number of context lines that [`GrepTool`] gives before and
/// after each match. A larger `context` argument is clamped to this value.
const MAX_GREP_CONTEXT: usize = 20;

/// Tool for searching file contents with regex.
///
/// The search root must pass `SecurityPolicy::check_path`. When the root is a
/// symlink, the walk starts at its target, which must pass the check too; the
/// result keeps the given name. The walk skips
/// each entry that the policy refuses, for example a symlink whose target is
/// outside the allowed roots, and does not descend into a refused directory.
/// It does not follow a symlink below the root.
/// The walk goes at most 32 levels down, visits at most 50000 entries and runs
/// on a blocking thread. When a limit stops the walk, or when a directory cannot
/// be read, the result has `truncated: true`.
///
/// The tool skips each file larger than `SecurityPolicy::max_file_bytes`, and each file that is
/// not UTF-8 text or that cannot be read. `skipped_files` of the result is the number of them.
/// The `context` argument is clamped to 20 lines. The text of the matches and
/// their context lines is limited to `max_file_bytes` in total; when the tool
/// stops at this limit, the result has `truncated: true`.
pub struct GrepTool {
    max_matches: usize,
    max_entries: u64,
    default_context: usize,
    policy: Arc<SecurityPolicy>,
}

impl GrepTool {
    /// Create the tool with a limit of 500 matches and the default [`SecurityPolicy`].
    pub fn new() -> Self {
        Self {
            max_matches: 500,
            max_entries: MAX_ENTRIES,
            default_context: 2,
            policy: Arc::new(SecurityPolicy::default()),
        }
    }

    /// Set the security policy that checks each path.
    pub fn with_policy(mut self, policy: Arc<SecurityPolicy>) -> Self {
        self.policy = policy;
        self
    }

    /// Set the largest number of matches that the tool returns.
    pub fn with_max_matches(mut self, max: usize) -> Self {
        self.max_matches = max;
        self
    }

    async fn grep_impl(&self, args: GrepArgs) -> AgentResult<serde_json::Value> {
        let base_path = args.path.as_deref().unwrap_or(".");
        let regex =
            Regex::new(&args.pattern).map_err(|e| AgentError::PatternError(e.to_string()))?;

        let root = walk::root(
            &self.policy,
            self.policy.checked_path(Path::new(base_path))?,
        )?;
        if !root.exists() {
            return Err(AgentError::FileNotFound(base_path.to_string()));
        }

        let context = args
            .context
            .unwrap_or(self.default_context)
            .min(MAX_GREP_CONTEXT);
        let max_bytes = self.policy.max_file_bytes;
        let policy = Arc::clone(&self.policy);
        let max_matches = self.max_matches;
        let max_entries = self.max_entries;
        let base_path = base_path.to_string();
        let type_filter = args.file_type;
        let (matches, skipped, truncated) = walk::blocking(move || {
            let mut matches = Vec::new();
            let mut output_bytes = 0usize;
            let mut skipped = 0usize;
            let mut truncated = false;
            let mut budget = Budget::new(max_entries);
            let walker =
                walk::bounded(&root, &policy, &mut budget).filter(|e| e.file_type().is_file());

            'files: for entry in walker {
                let path = entry.path();

                if let Some(filter) = &type_filter {
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    if !matches_file_type(ext, filter) {
                        continue;
                    }
                }

                if !entry.metadata().is_ok_and(|m| m.len() <= max_bytes as u64) {
                    skipped += 1;
                    continue;
                }

                let content = std::fs::read_to_string(path);
                skipped += usize::from(content.is_err());
                if let Ok(content) = content {
                    let lines: Vec<&str> = without_bom(&content).lines().collect();

                    for (i, line) in lines.iter().enumerate() {
                        if regex.is_match(line) {
                            // One more match than the limit: the result is cut.
                            if matches.len() >= max_matches {
                                truncated = true;
                                break 'files;
                            }
                            let start = i.saturating_sub(context);
                            let end = i.saturating_add(context).saturating_add(1).min(lines.len());
                            let bytes = lines[start..end].iter().map(|l| l.len()).sum::<usize>()
                                + line.len();
                            if output_bytes.saturating_add(bytes) > max_bytes {
                                truncated = true;
                                break 'files;
                            }
                            output_bytes += bytes;

                            let context_lines: Vec<_> = lines[start..end]
                                .iter()
                                .enumerate()
                                .map(|(j, l)| {
                                    let line_num = start + j + 1;
                                    let is_match = start + j == i;
                                    serde_json::json!({
                                        "line_number": line_num,
                                        "content": l,
                                        "is_match": is_match
                                    })
                                })
                                .collect();

                            matches.push(serde_json::json!({
                                "file": shown_path(&base_path, &root, path).to_string_lossy(),
                                "line_number": i + 1,
                                "content": line,
                                "context": context_lines
                            }));
                        }
                    }
                }
            }
            (matches, skipped, truncated || budget.truncated)
        })
        .await?;

        Ok(serde_json::json!({
            "matches": matches,
            "count": matches.len(),
            "skipped_files": skipped,
            "truncated": truncated
        }))
    }
}

/// The names of file types and their extensions. Another name is an extension.
const FILE_TYPES: [(&[&str], &[&str]); 14] = [
    (&["rust"], &["rs"]),
    (&["ts", "typescript"], &["ts", "tsx", "mts", "cts"]),
    (&["js", "javascript"], &["js", "jsx", "mjs", "cjs"]),
    (&["py", "python"], &["py", "pyi"]),
    (
        &["c", "cpp", "c++"],
        &["c", "h", "cpp", "hpp", "cc", "hh", "cxx", "hxx"],
    ),
    (&["cs", "csharp", "c#"], &["cs"]),
    (&["golang"], &["go"]),
    (&["rb", "ruby"], &["rb"]),
    (&["kt", "kotlin"], &["kt", "kts"]),
    (&["sh", "shell", "bash"], &["sh", "bash", "zsh"]),
    (&["md", "markdown"], &["md", "markdown", "mdx"]),
    (&["yaml", "yml"], &["yaml", "yml"]),
    (&["html", "htm"], &["html", "htm"]),
    (&["text"], &["txt"]),
];

/// Whether the extension `ext` belongs to the file type `filter`, such as `rs`, `.rs` or `rust`.
fn matches_file_type(ext: &str, filter: &str) -> bool {
    let (ext, filter) = (ext.to_lowercase(), filter.to_lowercase());
    let filter = filter.trim_start_matches(['*', '.']);
    let known = FILE_TYPES
        .iter()
        .find(|(names, _)| names.contains(&filter))
        .map(|(_, extensions)| extensions.contains(&ext.as_str()));
    known.unwrap_or(ext == filter)
}

impl Default for GrepTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct GrepArgs {
    pattern: String,
    path: Option<String>,
    file_type: Option<String>,
    context: Option<usize>,
}

#[async_trait]
impl Tool for GrepTool {
    fn name(&self) -> &str {
        "grep"
    }

    fn requires_approval(&self) -> bool {
        self.policy.requires_approval(self.name())
    }

    fn description(&self) -> &str {
        "Search file contents using a regex pattern."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "pattern".to_string(),
                description: "The regex pattern to search for".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "path".to_string(),
                description: "The directory to search in".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "file_type".to_string(),
                description: "Filter by file type (e.g., 'rs', 'py', 'ts')".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "context".to_string(),
                description: "Number of context lines".to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: GrepArgs = serde_json::from_value(arguments)?;
        self.grep_impl(args).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A temporary directory outside the default `blocked_paths`. On macOS the
    /// system temp directory is under `/var` (real path `/private/var`), which the
    /// default policy blocks. `/tmp` resolves to `/private/tmp`, which it does not.
    #[cfg(unix)]
    fn tempdir() -> std::io::Result<tempfile::TempDir> {
        tempfile::tempdir_in("/tmp")
    }

    /// On other systems the system temp directory is not blocked.
    #[cfg(not(unix))]
    fn tempdir() -> std::io::Result<tempfile::TempDir> {
        tempfile::tempdir()
    }

    fn allow_dir(dir: &std::path::Path) -> Arc<SecurityPolicy> {
        Arc::new(
            SecurityPolicy::builder()
                .with_allowed_paths(vec![dir.to_path_buf()])
                .build(),
        )
    }

    /// The tools write in place. `docs/limits.md` states what that means for a failed write.
    #[cfg(unix)]
    #[tokio::test]
    async fn write_and_edit_keep_the_mode_and_the_hard_links() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let dir = tempdir().unwrap();
        let file = dir.path().join("run.sh");
        let link = dir.path().join("link.sh");
        std::fs::write(&file, "one\n").unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o750)).unwrap();
        std::fs::hard_link(&file, &link).unwrap();
        let policy = allow_dir(dir.path());

        WriteFileTool::new()
            .with_policy(policy.clone())
            .execute(serde_json::json!({"file_path": file, "content": "two\n"}))
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(&link).unwrap(), "two\n");

        EditFileTool::new()
            .with_policy(policy)
            .execute(serde_json::json!({
                "file_path": file, "old_string": "two", "new_string": "three"
            }))
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(&link).unwrap(), "three\n");
        let metadata = std::fs::metadata(&file).unwrap();
        assert_eq!(metadata.mode() & 0o777, 0o750);
        assert_eq!(metadata.nlink(), 2);
    }

    /// A pattern with a directory part is matched against the path below the root.
    /// A wrong path is not a search without a match (#1680).
    #[tokio::test]
    async fn glob_and_grep_refuse_a_path_that_does_not_exist() {
        let policy = Arc::new(SecurityPolicy::permissive());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("none").to_string_lossy().into_owned();
        let args = serde_json::json!({"pattern": "a", "path": path});
        let glob = GlobTool::new().with_policy(Arc::clone(&policy));
        let grep = GrepTool::new().with_policy(policy);
        for result in [glob.execute(args.clone()).await, grep.execute(args).await] {
            assert!(matches!(result, Err(AgentError::FileNotFound(p)) if p == path));
        }
    }

    #[tokio::test]
    async fn glob_matches_a_pattern_with_a_directory_part() {
        let dir = tempdir().unwrap();
        std::fs::create_dir(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/a.rs"), "").unwrap();
        std::fs::write(dir.path().join("b.rs"), "").unwrap();
        let path = dir.path().to_string_lossy().to_string();

        let glob = GlobTool::new().with_policy(allow_dir(dir.path()));
        for pattern in ["src/*.rs", "src/**/*.rs"] {
            let out = glob
                .execute(serde_json::json!({"pattern": pattern, "path": path}))
                .await
                .unwrap();
            assert_eq!(
                out["matches"],
                serde_json::json!([format!("{path}/src/a.rs")]),
                "pattern {pattern}"
            );
        }
    }

    // The integration tests in `tests/it` also use these limits. Linux
    // coverage does not count those calls for this module, so the unit tests
    // use them too.
    #[tokio::test]
    async fn glob_and_grep_stop_at_their_result_limits() {
        let dir = tempdir().unwrap();
        for name in ["1.rs", "2.rs", "3.rs"] {
            std::fs::write(dir.path().join(name), "m\nm").unwrap();
        }
        let path = dir.path().to_string_lossy().to_string();

        let glob = GlobTool::new()
            .with_max_results(2)
            .with_policy(allow_dir(dir.path()));
        let out = glob
            .execute(serde_json::json!({"pattern": "*.rs", "path": path}))
            .await
            .unwrap();
        assert_eq!(out["count"], 2);
        assert_eq!(out["truncated"], true);

        let grep = GrepTool::new()
            .with_max_matches(3)
            .with_policy(allow_dir(dir.path()));
        let out = grep
            .execute(serde_json::json!({"pattern": "m", "path": path}))
            .await
            .unwrap();
        assert_eq!(out["count"], 3);
        assert_eq!(out["truncated"], true);
    }

    /// `truncated` is true only when more results exist than the limit: a
    /// result set that has exactly the limit is complete.
    #[tokio::test]
    async fn glob_and_grep_are_not_truncated_at_the_exact_limit() {
        let dir = tempdir().unwrap();
        for name in ["1.rs", "2.rs"] {
            std::fs::write(dir.path().join(name), "m\nm").unwrap();
        }
        let path = dir.path().to_string_lossy().to_string();

        let glob = GlobTool::new()
            .with_max_results(2)
            .with_policy(allow_dir(dir.path()));
        let out = glob
            .execute(serde_json::json!({"pattern": "*.rs", "path": path}))
            .await
            .unwrap();
        assert_eq!(out["count"], 2);
        assert_eq!(out["truncated"], false);

        let grep = GrepTool::new()
            .with_max_matches(4)
            .with_policy(allow_dir(dir.path()));
        let out = grep
            .execute(serde_json::json!({"pattern": "m", "path": path}))
            .await
            .unwrap();
        assert_eq!(out["count"], 4);
        assert_eq!(out["truncated"], false);

        // One more match than the limit: the result is cut and says so.
        let grep = GrepTool::new()
            .with_max_matches(3)
            .with_policy(allow_dir(dir.path()));
        let out = grep
            .execute(serde_json::json!({"pattern": "m", "path": path}))
            .await
            .unwrap();
        assert_eq!(out["count"], 3);
        assert_eq!(out["truncated"], true);
    }

    /// A directory tree deeper than the walk limit: the walk stops at the
    /// limit and says so, as the other walking tools do.
    #[tokio::test]
    async fn glob_and_grep_stop_at_the_depth_limit() {
        let dir = tempdir().unwrap();
        let mut deep = dir.path().to_path_buf();
        for _ in 0..(crate::tools::walk::MAX_DEPTH + 2) {
            deep.push("d");
        }
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::write(deep.join("hit.deep"), "needle\n").unwrap();
        std::fs::write(dir.path().join("top.deep"), "needle\n").unwrap();
        let path = dir.path().to_string_lossy().to_string();

        let out = GlobTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({"pattern": "*.deep", "path": path}))
            .await
            .unwrap();
        assert_eq!(out["count"], 1);
        assert_eq!(out["truncated"], true);

        let out = GrepTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({"pattern": "needle", "path": path}))
            .await
            .unwrap();
        assert_eq!(out["count"], 1);
        assert_eq!(out["truncated"], true);
    }

    /// A tree above the entry limit: the walk ends and the result is truncated.
    #[tokio::test]
    async fn glob_and_grep_stop_at_the_entry_limit() {
        let dir = tempdir().unwrap();
        for i in 0..10 {
            std::fs::write(dir.path().join(format!("{i}.txt")), "needle\n").unwrap();
        }
        let path = dir.path().to_string_lossy().to_string();

        let mut glob = GlobTool::new().with_policy(allow_dir(dir.path()));
        glob.max_entries = 4;
        let out = glob
            .execute(serde_json::json!({"pattern": "*.nomatch", "path": path}))
            .await
            .unwrap();
        assert_eq!(out["count"], 0);
        assert_eq!(out["truncated"], true);

        let mut grep = GrepTool::new().with_policy(allow_dir(dir.path()));
        grep.max_entries = 4;
        let out = grep
            .execute(serde_json::json!({"pattern": "needle", "path": path}))
            .await
            .unwrap();
        assert!(out["count"].as_u64().unwrap() < 4);
        assert_eq!(out["truncated"], true);

        // A limit that covers the tree does not truncate.
        let mut glob = GlobTool::new().with_policy(allow_dir(dir.path()));
        glob.max_entries = 11;
        let out = glob
            .execute(serde_json::json!({"pattern": "*.txt", "path": path}))
            .await
            .unwrap();
        assert_eq!(out["count"], 10);
        assert_eq!(out["truncated"], false);
    }

    #[tokio::test]
    async fn test_read_file() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "line 1\nline 2\nline 3").unwrap();

        let tool = ReadFileTool::new().with_policy(allow_dir(dir.path()));
        let result = tool
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy()
            }))
            .await
            .unwrap();

        assert_eq!(result["total_lines"], 3);
    }

    #[tokio::test]
    async fn test_write_file() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("new_file.txt");

        let tool = WriteFileTool::new().with_policy(allow_dir(dir.path()));
        let result = tool
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "content": "Hello, world!"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert!(file_path.exists());
    }

    #[tokio::test]
    async fn test_edit_file() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("edit.txt");
        std::fs::write(&file_path, "Hello, world!").unwrap();

        let tool = EditFileTool::new().with_policy(allow_dir(dir.path()));
        let result = tool
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "old_string": "world",
                "new_string": "Rust"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        let content = std::fs::read_to_string(&file_path).unwrap();
        assert_eq!(content, "Hello, Rust!");
    }

    /// Braces, `./` and `*` mean the same as in a shell.
    #[tokio::test]
    async fn glob_reads_braces_and_keeps_a_star_in_one_directory() {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src/deep")).unwrap();
        for name in [
            "a.ts",
            "src/b.tsx",
            "src/c.rs",
            "src/deep/d.ts",
            "src/{id}.rs",
        ] {
            std::fs::write(dir.path().join(name), "x").unwrap();
        }
        let tool = GlobTool::new().with_policy(Arc::new(SecurityPolicy::permissive()));
        let root = dir.path().to_str().unwrap();
        for (pattern, want) in [
            ("*.{ts,tsx}", &["a.ts", "src/b.tsx", "src/deep/d.ts"][..]),
            (
                "**/*.{t{s,sx},rs}",
                &[
                    "a.ts",
                    "src/b.tsx",
                    "src/c.rs",
                    "src/deep/d.ts",
                    "src/{id}.rs",
                ],
            ),
            ("src/*.{ts,tsx}", &["src/b.tsx"]),
            ("./src/*.rs", &["src/c.rs", "src/{id}.rs"]),
            ("src/**/*.ts", &["src/deep/d.ts"]),
            ("{id}.rs", &["src/{id}.rs"]),
            ("[{,]id}.rs", &["src/{id}.rs"]),
            ("[!],{a]id}.{rs,ts}", &[]),
            ("{a,c.rs", &[]),
            // The case counts, and a `*` is never an empty directory name.
            ("*.TS", &[]),
            ("SRC/*.rs", &[]),
            ("*/**/*.ts", &["src/deep/d.ts"]),
        ] {
            let args = serde_json::json!({"pattern": pattern, "path": root});
            let found = tool.execute(args).await.unwrap();
            let want: Vec<String> = want.iter().map(|name| format!("{root}/{name}")).collect();
            assert_eq!(found["matches"], serde_json::json!(want), "{pattern}");
        }
        // The pattern with the root in front works too.
        let args = serde_json::json!({"pattern": format!("{root}/src/*.tsx"), "path": root});
        assert_eq!(tool.execute(args).await.unwrap()["count"], 1);

        // Also for a relative root, where a `*` is never the root.
        let policy = SecurityPolicy::builder().with_allowed_paths(vec![".".into()]);
        let policy = policy.with_working_directory(dir.path().to_path_buf());
        let tool = GlobTool::new().with_policy(Arc::new(policy.build()));
        for (path, pattern, want) in [
            (".", "*/*.ts", &[][..]),
            (".", "*/*.tsx", &["./src/b.tsx"]),
            (".", "./a.ts", &["./a.ts"]),
            ("src", "*/*.ts", &["src/deep/d.ts"]),
            ("src", "src/*.tsx", &["src/b.tsx"]),
            ("./src", "./src/*.tsx", &["./src/b.tsx"]),
            ("src", "**/src/*.tsx", &["src/b.tsx"]),
            // Only its name finds the root directory (#1699).
            ("src", "src", &["src"]),
            ("src", "s*", &[]),
            ("src", "**/src", &[]),
            ("src", "", &[]),
            (
                "src",
                "*",
                &[
                    "src/b.tsx",
                    "src/c.rs",
                    "src/deep",
                    "src/deep/d.ts",
                    "src/{id}.rs",
                ],
            ),
            ("src/deep", "**", &["src/deep/d.ts"]),
            ("a.ts", "*", &["a.ts"]),
        ] {
            let args = serde_json::json!({"pattern": pattern, "path": path});
            let found = tool.execute(args).await.unwrap();
            assert_eq!(
                found["matches"],
                serde_json::json!(want),
                "{path} {pattern}"
            );
        }

        let args = serde_json::json!({"pattern": "/tmp/*.rs"});
        let error = tool.execute(args).await.unwrap_err().to_string();
        assert!(error.contains("absolute"), "{error}");
        // One hundred choices are fine. The limit counts before the copies, so many commas in a
        // long pattern take no memory.
        let args =
            serde_json::json!({"pattern": format!("{{{}}}zz", ",".repeat(99)), "path": root});
        assert_eq!(tool.execute(args).await.unwrap()["count"], 0);
        for pattern in ["{a,b}".repeat(20), format!("{{{}}}", ",".repeat(1_000_000))] {
            let args = serde_json::json!({"pattern": pattern, "path": root});
            let error = tool.execute(args).await.unwrap_err().to_string();
            assert!(error.contains("more than 100 patterns"), "{error}");
        }
    }

    #[test]
    fn a_file_type_is_a_name_or_an_extension() {
        for (ext, filter) in [
            ("rs", "rust"),
            ("rs", ".rs"),
            ("RS", "*.rs"),
            ("md", "Markdown"),
            ("yml", "yaml"),
            ("cc", "cpp"),
            ("toml", "toml"),
        ] {
            assert!(matches_file_type(ext, filter), "{ext} {filter}");
        }
        assert!(!matches_file_type("rs", "ts"));
        assert!(!matches_file_type("", "rs"));
    }

    /// `read_file` shows no `\r`, so an edit must find the lines that it shows.
    #[tokio::test]
    async fn an_edit_keeps_the_line_breaks_of_windows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.txt");
        let policy = Arc::new(SecurityPolicy::permissive());
        let tool = EditFileTool::new().with_policy(policy);
        for (before, old, new, after) in [
            ("a\r\nb\r\nc", "a\nb", "x\ny\nz", "x\r\ny\r\nz\r\nc"),
            ("a\r\nb\r\nc", "a\r\nb", "x\r\ny", "x\r\ny\r\nc"),
            ("a\r\nb\r\n", "b", "x\ny", "a\r\nx\r\ny\r\n"),
            // Both line breaks: the new text gets the one of its place.
            ("a\nb\r\nc\r\n", "a\nb", "x\ny", "x\ny\r\nc\r\n"),
            ("a\nb\r\nc\r\n", "b\nc", "x\ny", "a\nx\r\ny\r\n"),
            ("a\nb\n", "a\nb", "x\ny", "x\ny\n"),
            ("a\nb\r\nc", "b", "x\ny", "a\nx\r\ny\r\nc"),
            ("a\r\nb\nc", "b", "x\ny", "a\r\nx\ny\nc"),
            ("a\nb\r\nc", "c", "x\ny", "a\nb\r\nx\r\ny"),
            ("a\nb\r\n\r\r\n", "b\n", "x", "a\nx\r\r\n"),
            ("a\nb\r\nc", "b\r\n", "x\n", "a\nx\nc"),
            // The file has the old text only with `\r\n`.
            ("a\nb\r\nc\r\n", "b\r\nc\n", "x\n", "a\nx\r\n"),
        ] {
            std::fs::write(&path, before).unwrap();
            let args = serde_json::json!({
                "file_path": path, "old_string": old, "new_string": new
            });
            tool.execute(args).await.unwrap();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), after, "{before:?}");
        }
    }

    /// In a file with both line breaks, a text is found with each of them.
    #[tokio::test]
    async fn an_edit_counts_each_kind_of_line_break() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.txt");
        std::fs::write(&path, "a\nb\na\r\nb\r\n").unwrap();
        let mut policy = SecurityPolicy::permissive();
        policy.max_file_bytes = 23;
        let tool = EditFileTool::new().with_policy(Arc::new(policy));
        let edit = |new: &str, all: bool| {
            tool.execute(serde_json::json!({
                "file_path": path, "old_string": "a\nb", "new_string": new, "replace_all": all
            }))
        };
        let error = edit("x", false).await.unwrap_err().to_string();
        assert!(error.contains("found 2 times"), "{error}");
        let error = edit("12345678\n9", true).await.unwrap_err().to_string();
        assert!(error.contains("Content too large: 24 bytes"), "{error}");
        edit("x\ny\nz", true).await.unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text, "x\ny\nz\nx\r\ny\r\nz\r\n");
    }

    /// A byte order mark is not a part of the first line.
    #[tokio::test]
    async fn read_and_grep_skip_the_byte_order_mark() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.cs");
        std::fs::write(&path, "\u{feff}using System;\r\nclass A {}\r\n").unwrap();
        let policy = Arc::new(SecurityPolicy::permissive());
        let read = ReadFileTool::new().with_policy(policy.clone());
        let read = read.execute(serde_json::json!({"file_path": path})).await;
        assert_eq!(
            read.unwrap()["content"],
            "     1\tusing System;\n     2\tclass A {}"
        );
        let grep = GrepTool::new().with_policy(policy);
        let args = serde_json::json!({"pattern": "^using", "path": dir.path()});
        let found = grep.execute(args).await.unwrap();
        assert_eq!(found["matches"][0]["content"], "using System;");
    }

    // The integration tests in `tests/it` also reach these errors. The
    // coverage job takes each function from one test binary, so the unit
    // tests reach every branch of `edit_file_impl` too.
    #[tokio::test]
    async fn edit_errors_for_a_missing_file_a_missing_text_and_a_repeated_text() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("edit.txt");
        std::fs::write(&file_path, "a b a").unwrap();
        let tool = EditFileTool::new().with_policy(allow_dir(dir.path()));

        let missing = dir.path().join("missing.txt");
        let result = tool
            .execute(serde_json::json!({
                "file_path": missing.to_string_lossy(),
                "old_string": "a",
                "new_string": "x"
            }))
            .await;
        assert!(
            matches!(result, Err(AgentError::FileNotFound(_))),
            "{result:?}"
        );

        let result = tool
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "old_string": "zzz",
                "new_string": "x"
            }))
            .await;
        assert!(
            matches!(&result, Err(AgentError::EditFailed(m)) if m.contains("'zzz'")),
            "{result:?}"
        );

        let result = tool
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "old_string": "a",
                "new_string": "x"
            }))
            .await;
        assert!(
            matches!(&result, Err(AgentError::EditFailed(m)) if m.contains("2 times")),
            "{result:?}"
        );
        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "a b a");
    }

    #[tokio::test]
    async fn grep_skips_the_files_of_another_type_and_files_that_are_not_text() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), "m").unwrap();
        std::fs::write(dir.path().join("b.txt"), "m").unwrap();
        // A file that is not UTF-8 cannot be read as text; grep skips it.
        std::fs::write(dir.path().join("c.rs"), [b'm', 0xff, 0xfe]).unwrap();

        let out = GrepTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({
                "pattern": "m",
                "path": dir.path().to_string_lossy(),
                "file_type": "rust"
            }))
            .await
            .unwrap();
        assert_eq!(out["count"], 1);
    }

    #[tokio::test]
    async fn edit_with_long_multibyte_old_string_does_not_panic() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("edit.txt");
        std::fs::write(&file_path, "hello").unwrap();

        // 60 two-byte characters: byte 50, used by the "..." preview, is inside one.
        let result = EditFileTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "old_string": "é".repeat(60),
                "new_string": "x"
            }))
            .await;

        assert!(
            matches!(result, Err(AgentError::EditFailed(_))),
            "expected EditFailed, got {result:?}"
        );
    }

    /// The root has no parent, so the tool makes no directory. The
    /// tool refuses the root because it is not a regular file.
    #[cfg(unix)]
    #[tokio::test]
    async fn write_file_to_the_root_is_refused() {
        let result = WriteFileTool::new()
            .with_policy(Arc::new(SecurityPolicy::permissive()))
            .execute(serde_json::json!({ "file_path": "/", "content": "x" }))
            .await;

        assert!(
            matches!(result, Err(AgentError::InvalidArguments(_))),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn write_file_default_policy_refuses() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("a.txt");

        let result = WriteFileTool::new()
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "content": "x"
            }))
            .await;

        assert!(result.is_err());
        assert!(!file_path.exists());
    }

    #[tokio::test]
    async fn write_file_outside_allowed_root() {
        let a = tempdir().unwrap();
        let b = tempdir().unwrap();
        let target = b.path().join("x.txt");

        let result = WriteFileTool::new()
            .with_policy(allow_dir(a.path()))
            .execute(serde_json::json!({
                "file_path": target.to_string_lossy(),
                "content": "x"
            }))
            .await;

        assert!(matches!(result, Err(AgentError::PathNotAllowed(_))));
        assert!(!target.exists());
    }

    /// A dangling symlink in the root must not let a write reach outside (#991).
    #[cfg(unix)]
    #[tokio::test]
    async fn write_file_through_dangling_symlink_is_refused() {
        let root = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let target = outside.path().join("new_file");
        let link = root.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let result = WriteFileTool::new()
            .with_policy(allow_dir(root.path()))
            .execute(serde_json::json!({
                "file_path": link.to_string_lossy(),
                "content": "x"
            }))
            .await;

        assert!(matches!(result, Err(AgentError::PathNotAllowed(_))));
        assert!(!target.exists());
    }

    #[tokio::test]
    async fn write_file_inside_allowed_root_writes() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("ok.txt");

        WriteFileTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "content": "hello"
            }))
            .await
            .unwrap();

        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "hello");
    }

    #[tokio::test]
    async fn write_file_over_limit_refused() {
        let dir = tempdir().unwrap();
        let policy = Arc::new(
            SecurityPolicy::builder()
                .with_allowed_paths(vec![dir.path().to_path_buf()])
                .with_max_file_bytes(10)
                .build(),
        );
        let tool = WriteFileTool::new().with_policy(policy);

        let too_big = dir.path().join("big.txt");
        let result = tool
            .execute(serde_json::json!({
                "file_path": too_big.to_string_lossy(),
                "content": "x".repeat(11)
            }))
            .await;
        assert!(result.is_err());
        assert!(!too_big.exists());

        let fits = dir.path().join("fits.txt");
        tool.execute(serde_json::json!({
            "file_path": fits.to_string_lossy(),
            "content": "x".repeat(10)
        }))
        .await
        .unwrap();
        assert!(fits.exists());
    }

    #[tokio::test]
    async fn read_file_over_limit_refused() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("twenty.txt");
        std::fs::write(&file_path, "y".repeat(20)).unwrap();
        let policy = Arc::new(
            SecurityPolicy::builder()
                .with_allowed_paths(vec![dir.path().to_path_buf()])
                .with_max_file_bytes(10)
                .build(),
        );

        let result = ReadFileTool::new()
            .with_policy(policy)
            .execute(serde_json::json!({ "file_path": file_path.to_string_lossy() }))
            .await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn read_file_default_policy_refuses() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "data").unwrap();

        let result = ReadFileTool::new()
            .execute(serde_json::json!({ "file_path": file_path.to_string_lossy() }))
            .await;

        assert!(matches!(result, Err(AgentError::PathNotAllowed(_))));
    }

    #[tokio::test]
    async fn edit_file_outside_allowed_root_refused() {
        let a = tempdir().unwrap();
        let b = tempdir().unwrap();
        let file_path = b.path().join("edit.txt");
        std::fs::write(&file_path, "Hello, world!").unwrap();

        let result = EditFileTool::new()
            .with_policy(allow_dir(a.path()))
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "old_string": "world",
                "new_string": "Rust"
            }))
            .await;

        assert!(matches!(result, Err(AgentError::PathNotAllowed(_))));
        assert_eq!(
            std::fs::read_to_string(&file_path).unwrap(),
            "Hello, world!"
        );
    }

    fn limited(dir: &std::path::Path, max_file_bytes: usize) -> Arc<SecurityPolicy> {
        Arc::new(
            SecurityPolicy::builder()
                .with_allowed_paths(vec![dir.to_path_buf()])
                .with_max_file_bytes(max_file_bytes)
                .build(),
        )
    }

    #[tokio::test]
    async fn edit_file_empty_old_string_refused() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("edit.txt");
        std::fs::write(&file_path, "abc").unwrap();

        let result = EditFileTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "old_string": "",
                "new_string": "x".repeat(1000),
                "replace_all": true
            }))
            .await;

        assert!(
            matches!(&result, Err(AgentError::InvalidArguments(m)) if m.contains("empty")),
            "{result:?}"
        );
        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "abc");
    }

    #[tokio::test]
    async fn read_and_edit_file_accept_the_largest_limit() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("a.txt");
        std::fs::write(&file_path, "hello").unwrap();
        let policy = limited(dir.path(), usize::MAX);

        let read = ReadFileTool::new()
            .with_max_file_size(usize::MAX)
            .with_policy(policy.clone())
            .execute(serde_json::json!({ "file_path": file_path.to_string_lossy() }))
            .await
            .unwrap();
        assert!(read.to_string().contains("hello"), "{read:?}");

        EditFileTool::new()
            .with_policy(policy)
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "old_string": "hello",
                "new_string": "bye"
            }))
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "bye");
    }

    #[tokio::test]
    async fn edit_file_result_over_limit_refused_and_file_unchanged() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("edit.txt");
        std::fs::write(&file_path, "aaaa").unwrap();
        let tool = EditFileTool::new().with_policy(limited(dir.path(), 20));

        // 4 matches of 1 byte become 4 * 6 = 24 bytes, over the 20-byte limit.
        let result = tool
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "old_string": "a",
                "new_string": "xxxxxx",
                "replace_all": true
            }))
            .await;
        assert!(
            matches!(&result, Err(AgentError::InvalidArguments(m)) if m.contains("24 bytes")),
            "{result:?}"
        );
        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "aaaa");

        // A result of exactly 20 bytes is allowed.
        tool.execute(serde_json::json!({
            "file_path": file_path.to_string_lossy(),
            "old_string": "a",
            "new_string": "xxxxx",
            "replace_all": true
        }))
        .await
        .unwrap();
        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "x".repeat(20));
    }

    #[tokio::test]
    async fn edit_file_over_limit_refused_before_read() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("big.txt");
        // Bytes that are not UTF-8: a read would give an IoError, not this error.
        std::fs::write(&file_path, [0xffu8; 20]).unwrap();

        let result = EditFileTool::new()
            .with_policy(limited(dir.path(), 10))
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "old_string": "a",
                "new_string": "b"
            }))
            .await;

        assert!(
            matches!(&result, Err(AgentError::InvalidArguments(m)) if m == "Content too large: 20 bytes (max: 10 bytes)"),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn grep_huge_context_is_clamped() {
        let dir = tempdir().unwrap();
        let text: Vec<String> = (0..50)
            .map(|n| {
                if n == 25 {
                    "needle".to_string()
                } else {
                    format!("line {n}")
                }
            })
            .collect();
        std::fs::write(dir.path().join("a.txt"), text.join("\n")).unwrap();

        let result = GrepTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({
                "pattern": "needle",
                "path": dir.path().to_string_lossy(),
                "context": u64::MAX
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 1);
        let context = result["matches"][0]["context"].as_array().unwrap();
        assert_eq!(context.len(), 2 * MAX_GREP_CONTEXT + 1);
        assert_eq!(context[0]["line_number"], 26 - MAX_GREP_CONTEXT);
        assert_eq!(result["truncated"], false);
    }

    #[tokio::test]
    async fn grep_skips_over_size_file() {
        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join("big.txt"),
            format!("needle{}", "x".repeat(20)),
        )
        .unwrap();
        std::fs::write(dir.path().join("small.txt"), "needle").unwrap();

        let result = GrepTool::new()
            .with_policy(limited(dir.path(), 20))
            .execute(serde_json::json!({
                "pattern": "needle",
                "path": dir.path().to_string_lossy()
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 1);
        assert!(result["matches"][0]["file"]
            .as_str()
            .unwrap()
            .ends_with("small.txt"));
    }

    #[tokio::test]
    async fn grep_output_limit_marks_truncated() {
        let dir = tempdir().unwrap();
        // 10 lines of 1 byte: 19 bytes on disk, under the 30-byte limit.
        std::fs::write(dir.path().join("a.txt"), ["a"; 10].join("\n")).unwrap();

        // Each match gives 10 context bytes and 1 match byte. Two matches use
        // 22 bytes; a third would use 33, over the limit.
        let result = GrepTool::new()
            .with_policy(limited(dir.path(), 30))
            .execute(serde_json::json!({
                "pattern": "a",
                "path": dir.path().to_string_lossy(),
                "context": 20
            }))
            .await
            .unwrap();

        assert_eq!(result["count"], 2);
        assert_eq!(result["truncated"], true);
    }

    #[tokio::test]
    async fn read_file_huge_limit_with_offset() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "line 1\nline 2\nline 3").unwrap();

        let result = ReadFileTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({
                "file_path": file_path.to_string_lossy(),
                "offset": 1,
                "limit": u64::MAX
            }))
            .await
            .unwrap();

        assert_eq!(result["offset"], 1);
        assert_eq!(result["limit"], 2);
        assert_eq!(result["truncated"], false);
        assert!(result["content"]
            .as_str()
            .unwrap()
            .starts_with("     2\tline 2"));
    }

    /// Set the mode of `path`.
    #[cfg(unix)]
    fn chmod(path: &std::path::Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    #[tokio::test]
    async fn read_regular_file_returns_the_error_of_a_missing_file() {
        let dir = tempdir().unwrap();
        let err = read_regular_file(
            &dir.path().join("none.txt"),
            10,
            Duration::from_secs(5),
            "too large",
        )
        .await
        .unwrap_err();
        assert!(matches!(err, AgentError::IoError(_)), "{err:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_regular_file_returns_the_error_of_a_file_that_cannot_open() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("locked.txt");
        std::fs::write(&path, "x").unwrap();
        chmod(&path, 0o000);
        // A root user opens the file anyway, so the check is for other users.
        let locked = std::fs::File::open(&path).is_err();
        let result = read_regular_file(&path, 10, Duration::from_secs(5), "too large").await;
        chmod(&path, 0o600);
        assert_eq!(matches!(result, Err(AgentError::IoError(_))), locked);
    }

    /// A directory or a file that cannot be read must not look like an empty one.
    #[cfg(unix)]
    #[tokio::test]
    async fn glob_and_grep_tell_about_what_they_cannot_read() {
        let dir = tempdir().unwrap();
        let locked = dir.path().join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::write(locked.join("in.txt"), "word").unwrap();
        std::fs::write(dir.path().join("binary.txt"), [0xff, 0xfe]).unwrap();
        std::fs::write(dir.path().join("ok.txt"), "word").unwrap();
        let glob = GlobTool::new().with_policy(allow_dir(dir.path()));
        let grep = GrepTool::new().with_policy(allow_dir(dir.path()));
        let args = serde_json::json!({"pattern": "word", "path": dir.path()});
        let names = serde_json::json!({"pattern": "*.txt", "path": dir.path()});

        let found = grep.execute(args.clone()).await.unwrap();
        assert_eq!(
            (&found["count"], &found["skipped_files"]),
            (&2.into(), &1.into())
        );
        assert_eq!(found["truncated"], false);

        chmod(&locked, 0o000);
        // A root user reads the directory anyway, so the check is for other users.
        let refused = std::fs::read_dir(&locked).is_err();
        let found = grep.execute(args).await.unwrap();
        let listed = glob.execute(names).await.unwrap();
        chmod(&locked, 0o700);
        assert_eq!(found["truncated"], refused);
        assert_eq!(listed["truncated"], refused);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_file_returns_the_error_of_a_parent_that_is_a_file() {
        let dir = tempdir().unwrap();
        let parent = dir.path().join("plain");
        std::fs::write(&parent, "x").unwrap();
        let result = WriteFileTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({
                "file_path": parent.join("sub").join("a.txt").to_string_lossy(),
                "content": "x"
            }))
            .await;
        assert!(matches!(result, Err(AgentError::IoError(_))), "{result:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_and_edit_return_the_error_of_a_read_only_file() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("fixed.txt");
        std::fs::write(&path, "old").unwrap();
        chmod(&path, 0o400);
        // A root user writes the file anyway, so the check is for other users.
        let locked = std::fs::OpenOptions::new().write(true).open(&path).is_err();
        let write = WriteFileTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({
                "file_path": path.to_string_lossy(),
                "content": "new"
            }))
            .await;
        let edit = EditFileTool::new()
            .with_policy(allow_dir(dir.path()))
            .execute(serde_json::json!({
                "file_path": path.to_string_lossy(),
                "old_string": "old",
                "new_string": "new"
            }))
            .await;
        chmod(&path, 0o600);
        assert_eq!(matches!(write, Err(AgentError::IoError(_))), locked);
        assert_eq!(matches!(edit, Err(AgentError::IoError(_))), locked);
    }
}

#[cfg(test)]
mod within_tests {
    use super::*;

    #[tokio::test]
    async fn within_ends_a_slow_operation_with_timeout() {
        let err = within(
            Duration::from_millis(50),
            std::future::pending::<AgentResult<()>>(),
        )
        .await
        .unwrap_err();
        // A limit under one second is rounded up, not shown as 0 (#1072).
        assert_eq!(err.to_string(), "Timeout after 1s");
    }

    #[tokio::test]
    async fn within_returns_the_result_of_a_fast_operation() {
        let value = within(Duration::from_secs(5), async { Ok(7) })
            .await
            .unwrap();
        assert_eq!(value, 7);
    }
}
