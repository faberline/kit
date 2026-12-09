//! An issue ID or a path from the model cannot change the API path (#593).
//! Each call fails with `InvalidArguments` before it sends a request; the
//! base URLs point at a closed port, so a request would give another error.

use agent::integrations::{
    GitHubIntegration, GitLabIntegration, JiraIntegration, PlatformIntegration,
};
use agent::sync_adapter::{GitHubSyncAdapter, GitLabSyncAdapter, JiraSyncAdapter, SyncAdapter};
use agent::{AgentError, AgentResult};

const CLOSED: &str = "http://127.0.0.1:9";
const ESCAPE: &str = "1/../../../../victim/private/issues/1";

fn refused<T: std::fmt::Debug>(result: AgentResult<T>) {
    assert!(
        matches!(result, Err(AgentError::InvalidArguments(_))),
        "{result:?}"
    );
}

#[tokio::test]
async fn github_integration_refuses_a_path_in_an_id() {
    let gh = GitHubIntegration::new("t", "o", "r").unwrap();
    refused(gh.get_issue(ESCAPE).await);
    refused(gh.get_issue("").await);
    refused(gh.get_comments(ESCAPE).await);
    refused(gh.create_branch("new", "main/../../x").await);
    refused(gh.create_commit("../main", "m", &[]).await);
}

#[tokio::test]
async fn gitlab_integration_refuses_a_path_in_an_id() {
    let gl = GitLabIntegration::new("t", CLOSED, "1").unwrap();
    refused(gl.get_issue(ESCAPE).await);
    refused(gl.get_comments("12a").await);
}

#[tokio::test]
async fn jira_integration_refuses_a_path_in_an_id() {
    let jira = JiraIntegration::new(CLOSED, "e", "t", None).unwrap();
    refused(jira.get_issue("PROJ-1/../../x").await);
    refused(jira.get_comments("proj-1").await);
}

#[tokio::test]
async fn sync_adapters_refuse_a_path_in_an_id() {
    let gh = GitHubSyncAdapter::new("t", "o", "r").unwrap();
    refused(gh.pull_issue(ESCAPE).await);
    refused(gh.pull_code_index("../../secrets").await);
    refused(gh.pull_code_index("").await);

    let gl = GitLabSyncAdapter::new("t", CLOSED, "1").unwrap();
    refused(gl.pull_issue(ESCAPE).await);

    let jira = JiraSyncAdapter::new(CLOSED, "e", "t", "PROJ", "Task").unwrap();
    refused(jira.pull_issue("PROJ-1?x=1").await);
}

#[tokio::test]
async fn a_valid_id_reaches_the_network() {
    // A valid id passes the check, so the closed port gives another error.
    let gl = GitLabIntegration::new("t", CLOSED, "1").unwrap();
    let err = gl.get_issue("42").await.unwrap_err();
    assert!(!matches!(err, AgentError::InvalidArguments(_)), "{err:?}");
    let jira = JiraIntegration::new(CLOSED, "e", "t", None).unwrap();
    let err = jira.get_issue("PROJ-42").await.unwrap_err();
    assert!(!matches!(err, AgentError::InvalidArguments(_)), "{err:?}");
}
