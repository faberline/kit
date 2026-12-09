//! Checks for values from the model that go into a URL path (#593).
//!
//! An issue ID or a branch name from the model must not change the path of an
//! API request. `1/../../victim/private/issues/1` would otherwise reach another
//! repository with the configured token.

use crate::error::{AgentError, AgentResult};

/// A GitHub or GitLab issue number: 1 to 20 ASCII digits.
pub(crate) fn issue_number(id: &str) -> AgentResult<&str> {
    if !id.is_empty() && id.len() <= 20 && id.bytes().all(|b| b.is_ascii_digit()) {
        Ok(id)
    } else {
        Err(AgentError::InvalidArguments(format!(
            "issue id must be a number: {id:?}"
        )))
    }
}

/// A Jira issue key such as `PROJ-12` (`^[A-Z][A-Z0-9_]*-[0-9]+$`), or a
/// numeric Jira issue id.
pub(crate) fn jira_issue(id: &str) -> AgentResult<&str> {
    if issue_number(id).is_ok() || is_jira_key(id) {
        Ok(id)
    } else {
        Err(AgentError::InvalidArguments(format!(
            "Jira issue must be a key like PROJ-12 or a number: {id:?}"
        )))
    }
}

fn is_jira_key(id: &str) -> bool {
    let Some((project, number)) = id.split_once('-') else {
        return false;
    };
    let mut chars = project.bytes();
    chars.next().is_some_and(|b| b.is_ascii_uppercase())
        && chars.all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        && !number.is_empty()
        && number.bytes().all(|b| b.is_ascii_digit())
}

/// A relative path such as a branch name or a file path. Each `/`-separated
/// segment is percent-encoded. An empty segment, `.` and `..` are refused.
pub(crate) fn segments(path: &str) -> AgentResult<String> {
    let mut out = Vec::new();
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(AgentError::InvalidArguments(format!(
                "path must not have an empty, '.' or '..' segment: {path:?}"
            )));
        }
        out.push(urlencoding::encode(segment).into_owned());
    }
    Ok(out.join("/"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue_numbers() {
        assert_eq!(issue_number("42").unwrap(), "42");
        for bad in ["", "1/../../x", "4 2", "-1", "x", "123456789012345678901"] {
            assert!(
                matches!(issue_number(bad), Err(AgentError::InvalidArguments(_))),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn jira_issues() {
        for good in ["PROJ-12", "A-1", "AB_9-100", "10042"] {
            assert_eq!(jira_issue(good).unwrap(), good);
        }
        for bad in [
            "",
            "proj-1",
            "PROJ",
            "PROJ-",
            "-1",
            "1A-2",
            "PROJ-1/../../x",
            "PR-OJ-1",
            "PROJ-1a",
            "PRÖJ-1",
        ] {
            assert!(
                matches!(jira_issue(bad), Err(AgentError::InvalidArguments(_))),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn segments_are_encoded() {
        assert_eq!(segments("main").unwrap(), "main");
        assert_eq!(segments("feature/x y").unwrap(), "feature/x%20y");
        assert_eq!(segments("a?b#c").unwrap(), "a%3Fb%23c");
        assert_eq!(segments("docs/%2e%2e").unwrap(), "docs/%252e%252e");
    }

    #[test]
    fn dot_and_empty_segments_are_refused() {
        for bad in ["", "..", ".", "a/../b", "a//b", "/a", "a/", "a/./b"] {
            assert!(
                matches!(segments(bad), Err(AgentError::InvalidArguments(_))),
                "{bad:?}"
            );
        }
    }
}
