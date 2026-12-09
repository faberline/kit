//! The config structs are `#[non_exhaustive]`. Code outside the crate builds
//! them with `new()`, `default()` or a builder, and sets each public field
//! through the public API.

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Duration;

use agent::{IssueFilter, IssueState, SecurityPolicy, ToolSpec};
use serde_json::json;

#[test]
fn security_policy_builder_sets_every_field() {
    let approval: HashSet<String> = HashSet::from_iter(["bash".to_string()]);
    let policy = SecurityPolicy::builder()
        .with_allowed_paths(vec![PathBuf::from("/work")])
        .with_blocked_paths(vec![PathBuf::from("/work/secret")])
        .with_approval_required(approval.clone())
        .with_blocked_commands(vec!["shutdown".to_string()])
        .with_shell_timeout(Duration::from_secs(5))
        .with_file_timeout(Duration::from_secs(6))
        .allow_absolute_paths(true)
        .with_working_directory(PathBuf::from("/work"))
        .allow_all_paths(true)
        .with_allowed_commands(vec!["ls".to_string()])
        .allow_all_commands(true)
        .with_max_file_bytes(10)
        .with_max_fetch_bytes(20)
        .with_allowed_hosts(vec!["example.com".to_string()])
        .allow_all_hosts(true)
        .allow_private_addresses(true)
        .build();

    assert_eq!(policy.allowed_paths, vec![PathBuf::from("/work")]);
    assert_eq!(policy.blocked_paths, vec![PathBuf::from("/work/secret")]);
    assert_eq!(policy.approval_required, approval);
    assert_eq!(policy.blocked_commands, vec!["shutdown".to_string()]);
    assert_eq!(policy.shell_timeout, Duration::from_secs(5));
    assert_eq!(policy.file_timeout, Duration::from_secs(6));
    assert!(policy.allow_absolute_paths);
    assert_eq!(policy.working_directory, PathBuf::from("/work"));
    assert!(policy.allow_all_paths);
    assert_eq!(policy.allowed_commands, vec!["ls".to_string()]);
    assert!(policy.allow_all_commands);
    assert_eq!(policy.max_file_bytes, 10);
    assert_eq!(policy.max_fetch_bytes, 20);
    assert_eq!(policy.allowed_hosts, vec!["example.com".to_string()]);
    assert!(policy.allow_all_hosts);
    assert!(policy.allow_private_addresses);
}

#[test]
fn security_policy_new_equals_default() {
    let mut a = SecurityPolicy::new();
    let mut b = SecurityPolicy::default();
    // A `HashSet` prints in a random order, so compare it alone.
    assert_eq!(a.approval_required, b.approval_required);
    a.approval_required.clear();
    b.approval_required.clear();
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
}

#[tokio::test]
async fn tool_spec_setters_set_every_field() {
    let spec: ToolSpec<u32> = ToolSpec::new("a", "first", json!({}), |_d: u32, _args| async {
        Ok(json!("old"))
    })
    .with_name("b")
    .with_description("second")
    .with_parameters(json!({"type": "object"}))
    .with_handler(|deps: u32, args| async move { Ok(json!({"deps": deps, "args": args})) })
    .with_requires_approval(true);

    assert_eq!(spec.name, "b");
    assert_eq!(spec.description, "second");
    assert_eq!(spec.parameters, json!({"type": "object"}));
    assert!(spec.requires_approval);
    let out = (spec.handler)(7, json!(1)).await.unwrap();
    assert_eq!(out, json!({"deps": 7, "args": 1}));
}

#[test]
fn issue_filter_sets_every_field() {
    let filter = IssueFilter::new()
        .with_state(IssueState::Open)
        .with_labels(vec!["bug".to_string()])
        .with_assignee("kit")
        .with_query("crash")
        .with_limit(5);

    assert!(matches!(filter.state, Some(IssueState::Open)));
    assert_eq!(filter.labels, Some(vec!["bug".to_string()]));
    assert_eq!(filter.assignee.as_deref(), Some("kit"));
    assert_eq!(filter.query.as_deref(), Some("crash"));
    assert_eq!(filter.limit, Some(5));
}
