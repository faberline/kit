//! IssueProtocol — domain contract for an issue/ticket.
//!
//! Consolidates `Issue`, `IssueState`, and `IssueSummary` from
//! `integrations/mod.rs` into a single, agent-facing type.

use crate::integrations::one_line;
use crate::integrations::{Issue, IssueState, IssueSummary};
use serde::{Deserialize, Serialize};

/// Lifecycle status of an issue.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum IssueStatus {
    /// The issue is open.
    #[default]
    Open,
    /// The issue is closed.
    Closed,
    /// Work on the issue is in progress.
    InProgress,
    /// The issue is resolved.
    Resolved,
    /// The issue is closed and will not be fixed.
    Wontfix,
}

impl From<IssueState> for IssueStatus {
    fn from(state: IssueState) -> Self {
        match state {
            IssueState::Open => IssueStatus::Open,
            IssueState::Closed => IssueStatus::Closed,
            IssueState::InProgress => IssueStatus::InProgress,
            IssueState::Resolved => IssueStatus::Resolved,
            IssueState::Wontfix => IssueStatus::Wontfix,
        }
    }
}

/// Priority level of an issue.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum IssuePriority {
    /// Low priority.
    Low,
    /// Medium priority. This is the default.
    #[default]
    Medium,
    /// High priority.
    High,
    /// Critical priority.
    Critical,
}

/// Domain contract for an issue/ticket.
///
/// Consumers map their ORM issue models to/from this type.
///
/// Consolidates: `Issue` + `IssueState` + `IssueSummary` from
/// `integrations/mod.rs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IssueProtocol {
    /// Unique issue identifier (platform-assigned number or string).
    pub id: String,
    /// Issue title / one-line summary.
    pub title: String,
    /// Full issue description/body.
    pub description: String,
    /// Current lifecycle status.
    pub status: IssueStatus,
    /// Priority level.
    pub priority: IssuePriority,
    /// Labels/tags attached to the issue.
    pub labels: Vec<String>,
    /// Acceptance criteria (done-when conditions).
    pub acceptance_criteria: Vec<String>,
}

impl IssueProtocol {
    /// The description, and the acceptance criteria as a list of checkboxes after it. The
    /// platforms have no field for the criteria. Each one has one line: a line break in it becomes
    /// a space. One that is a checkbox already keeps its state, and a blank one is left out. A
    /// criterion with a line that is a checkbox gives a new item for it.
    pub(crate) fn body_text(&self) -> String {
        let mut body = self.description.clone();
        let is_checkbox = |line: &str| {
            let marks = ["- [ ] ", "- [x] ", "- [X] "];
            marks.iter().any(|mark| line.starts_with(mark))
        };
        let mut items: Vec<String> = Vec::new();
        for criterion in &self.acceptance_criteria {
            let mut item = String::new();
            for line in criterion.lines() {
                if is_checkbox(line.trim_start()) {
                    items.push(one_line(&std::mem::take(&mut item)));
                }
                item.push_str(line);
                item.push('\n');
            }
            items.push(one_line(&item));
        }
        items.retain(|item| !item.is_empty());
        if !items.is_empty() {
            if !body.is_empty() {
                body.push_str("\n\n");
            }
            body.push_str("## Acceptance criteria\n");
            for item in items {
                let mark = if is_checkbox(&item) { "\n" } else { "\n- [ ] " };
                body.push_str(mark);
                body.push_str(&item);
            }
        }
        body
    }

    /// Create a minimal protocol from an id and title.
    pub fn new(id: impl Into<String>, title: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            description: String::new(),
            status: IssueStatus::default(),
            priority: IssuePriority::default(),
            labels: Vec::new(),
            acceptance_criteria: Vec::new(),
        }
    }

    /// Set the description.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Set the lifecycle status.
    pub fn with_status(mut self, status: IssueStatus) -> Self {
        self.status = status;
        self
    }

    /// Set the priority.
    pub fn with_priority(mut self, priority: IssuePriority) -> Self {
        self.priority = priority;
        self
    }

    /// Set the labels.
    pub fn with_labels(mut self, labels: Vec<String>) -> Self {
        self.labels = labels;
        self
    }

    /// Set the acceptance criteria.
    pub fn with_acceptance_criteria(mut self, acceptance_criteria: Vec<String>) -> Self {
        self.acceptance_criteria = acceptance_criteria;
        self
    }
}

impl From<&Issue> for IssueProtocol {
    fn from(issue: &Issue) -> Self {
        Self {
            id: issue.id.clone(),
            title: issue.title.clone(),
            description: issue.body.clone(),
            status: IssueStatus::from(issue.state),
            priority: IssuePriority::default(),
            labels: issue.labels.clone(),
            acceptance_criteria: Vec::new(),
        }
    }
}

impl From<&IssueSummary> for IssueProtocol {
    fn from(summary: &IssueSummary) -> Self {
        Self {
            id: summary.id.clone(),
            title: summary.title.clone(),
            description: String::new(),
            status: IssueStatus::from(summary.state),
            priority: IssuePriority::default(),
            labels: summary.labels.clone(),
            acceptance_criteria: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrations::{Issue, IssueState};

    fn make_issue() -> Issue {
        Issue {
            id: "42".to_string(),
            title: "Fix login bug".to_string(),
            body: "Users cannot log in with SSO.".to_string(),
            state: IssueState::Open,
            author: "alice".to_string(),
            labels: vec!["bug".to_string(), "P0".to_string()],
            assignees: vec![],
            created_at: time::OffsetDateTime::now_utc(),
            updated_at: time::OffsetDateTime::now_utc(),
            url: "https://github.com/org/repo/issues/42".to_string(),
            comments: vec![],
            metadata: serde_json::json!({}),
        }
    }

    #[test]
    fn test_from_issue() {
        let issue = make_issue();
        let proto = IssueProtocol::from(&issue);

        assert_eq!(proto.id, "42");
        assert_eq!(proto.title, "Fix login bug");
        assert_eq!(proto.description, "Users cannot log in with SSO.");
        assert_eq!(proto.status, IssueStatus::Open);
        assert_eq!(proto.labels, vec!["bug", "P0"]);
        assert!(proto.acceptance_criteria.is_empty());
    }

    #[test]
    fn test_issue_protocol_roundtrip() {
        let proto = IssueProtocol {
            id: "123".to_string(),
            title: "Add dark mode".to_string(),
            description: "Support dark mode across the UI.".to_string(),
            status: IssueStatus::InProgress,
            priority: IssuePriority::High,
            labels: vec!["enhancement".to_string()],
            acceptance_criteria: vec!["Toggle in settings works".to_string()],
        };

        let json = serde_json::to_string(&proto).unwrap();
        let decoded: IssueProtocol = serde_json::from_str(&json).unwrap();

        assert_eq!(decoded.id, "123");
        assert_eq!(decoded.status, IssueStatus::InProgress);
        assert_eq!(decoded.priority, IssuePriority::High);
        assert_eq!(decoded.acceptance_criteria.len(), 1);
    }

    /// A platform has no field for the criteria, so they go into the description (#1680).
    #[test]
    fn body_text_holds_the_acceptance_criteria() {
        let mut issue = IssueProtocol::new("1", "T");
        assert_eq!(issue.body_text(), "");
        issue.acceptance_criteria = vec!["a".to_string(), "b".to_string()];
        let list = "## Acceptance criteria\n\n- [ ] a\n- [ ] b";
        assert_eq!(issue.body_text(), list);
        issue.description = "D".to_string();
        assert_eq!(issue.body_text(), format!("D\n\n{list}"));
        // One line for each criterion (#1684) and for each checkbox in it (#1686).
        issue.acceptance_criteria = [
            "a\nb\n- [ ] more",
            " ",
            "- [x] done\n  with a test\n  - [ ] open",
        ]
        .map(String::from)
        .to_vec();
        let list =
            "## Acceptance criteria\n\n- [ ] a b\n- [ ] more\n- [x] done with a test\n- [ ] open";
        assert_eq!(issue.body_text(), format!("D\n\n{list}"));
        issue.acceptance_criteria = vec![" \n".to_string()];
        assert_eq!(issue.body_text(), "D");
    }

    #[test]
    fn test_issue_status_from_issue_state() {
        assert_eq!(IssueStatus::from(IssueState::Open), IssueStatus::Open);
        assert_eq!(IssueStatus::from(IssueState::Closed), IssueStatus::Closed);
        assert_eq!(
            IssueStatus::from(IssueState::InProgress),
            IssueStatus::InProgress
        );
        assert_eq!(
            IssueStatus::from(IssueState::Resolved),
            IssueStatus::Resolved
        );
        assert_eq!(IssueStatus::from(IssueState::Wontfix), IssueStatus::Wontfix);
    }
}
