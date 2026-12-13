//! Jira integration for issue tracking.

use super::{
    label_list, too_many_comments, Issue, IssueComment, IssueFilter, IssueState, IssueSummary,
    PlatformIntegration, PostedComment, MAX_COMMENT_PAGES,
};
use crate::error::{AgentError, AgentResult};
use crate::tools::{Tool, ToolParameter};
use crate::url_path;
use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use kit_http::client::{HttpClient, HttpMethod, RequestBuilder};
use serde::Deserialize;
use std::sync::Arc;
use time::OffsetDateTime;

/// Quote a value as a JQL string. Backslash and double quote are escaped.
fn jql_string(value: &str) -> String {
    format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Jira integration for fetching issues.
pub struct JiraIntegration {
    client: HttpClient,
    base_url: String,
    auth_header: String,
    project_key: Option<String>,
}

impl JiraIntegration {
    /// Create a new Jira integration using basic authentication.
    ///
    /// # Arguments
    /// * `base_url` - Jira instance URL (e.g., `https://company.atlassian.net`)
    /// * `email` - User email for authentication
    /// * `api_token` - Jira API token
    /// * `project_key` - Optional default project key
    pub fn new(
        base_url: impl Into<String>,
        email: impl Into<String>,
        api_token: impl Into<String>,
        project_key: Option<String>,
    ) -> AgentResult<Self> {
        let base_url = base_url.into();
        let base_url = base_url.trim_end_matches('/').to_string();
        let client = crate::llm::base_url::token_client(Some(&base_url))?;

        let email = email.into();
        let api_token = api_token.into();
        let auth = format!("{}:{}", email, api_token);
        let auth_header = format!("Basic {}", BASE64.encode(auth));

        Ok(Self {
            client,
            base_url,
            auth_header,
            project_key,
        })
    }

    /// Build the JQL for a filter. String values are quoted and escaped. A
    /// `Resolved` or `Wontfix` state returns `NotSupported`: Jira has no status
    /// category for it.
    fn build_jql(&self, filter: &IssueFilter) -> AgentResult<String> {
        let mut jql_parts = vec![];

        if let Some(ref project_key) = self.project_key {
            // Without the quotes, Jira refuses a key that is a word of JQL, such as `USER`.
            jql_parts.push(format!("project = {}", jql_string(project_key)));
        }

        if let Some(state) = &filter.state {
            let status = match state {
                IssueState::Open => "statusCategory = \"To Do\"",
                IssueState::InProgress => "statusCategory = \"In Progress\"",
                IssueState::Closed => "statusCategory = \"Done\"",
                _ => {
                    return Err(AgentError::NotSupported(
                        "the issue search filters only open, in progress and closed issues"
                            .to_string(),
                    ))
                }
            };
            jql_parts.push(status.to_string());
        }

        if let Some(labels) = &filter.labels {
            for label in labels {
                jql_parts.push(format!("labels = {}", jql_string(label)));
            }
        }

        if let Some(assignee) = &filter.assignee {
            jql_parts.push(format!("assignee = {}", jql_string(assignee)));
        }

        if let Some(query) = &filter.query {
            jql_parts.push(format!("text ~ {}", jql_string(query)));
        }

        Ok(if jql_parts.is_empty() {
            // Jira refuses a query without a restriction.
            "created >= \"1970-01-01\" ORDER BY created DESC".to_string()
        } else {
            format!("{} ORDER BY created DESC", jql_parts.join(" AND "))
        })
    }

    /// Get the API URL.
    fn api_url(&self, path: &str) -> String {
        format!("{}/rest/api/3/{}", self.base_url, path)
    }

    /// Make an authenticated GET request.
    async fn get<T: for<'de> Deserialize<'de>>(&self, url: &str) -> AgentResult<T> {
        let request = RequestBuilder::new(HttpMethod::Get, url)
            .header("Authorization", &self.auth_header)
            .header("Accept", "application/json");

        let response = self
            .client
            .execute_builder(request)
            .await
            .map_err(|e| AgentError::HttpError(format!("Jira API request failed: {}", e)))?;

        if !response.is_success() {
            let body = String::from_utf8_lossy(&response.body);
            return Err(AgentError::ApiError(format!(
                "Jira API error {}: {}",
                response.status_code, body
            )));
        }

        response
            .json_as()
            .map_err(|e| AgentError::ApiError(format!("Failed to parse Jira response: {}", e)))
    }

    /// Make an authenticated POST request.
    async fn post<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: serde_json::Value,
    ) -> AgentResult<T> {
        let request = RequestBuilder::new(HttpMethod::Post, url)
            .header("Authorization", &self.auth_header)
            .json_value(body);

        let response = self
            .client
            .execute_builder(request)
            .await
            .map_err(|e| AgentError::HttpError(format!("Jira API request failed: {}", e)))?;

        if !response.is_success() {
            let body = String::from_utf8_lossy(&response.body);
            return Err(AgentError::ApiError(format!(
                "Jira API error {}: {}",
                response.status_code, body
            )));
        }

        response
            .json_as()
            .map_err(|e| AgentError::ApiError(format!("Failed to parse Jira response: {}", e)))
    }

    /// Convert markdown to Jira's Atlassian Document Format.
    pub(crate) fn markdown_to_adf(markdown: &str) -> serde_json::Value {
        // Simple conversion: each line becomes a paragraph
        let paragraphs: Vec<serde_json::Value> = markdown
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                // Handle checkbox lines
                let content = line.to_string();
                serde_json::json!({
                    "type": "paragraph",
                    "content": [
                        {
                            "type": "text",
                            "text": content
                        }
                    ]
                })
            })
            .collect();

        serde_json::json!({
            "type": "doc",
            "version": 1,
            "content": paragraphs
        })
    }

    fn parse_state(status_category: &str) -> IssueState {
        match status_category.to_lowercase().as_str() {
            "to do" | "new" => IssueState::Open,
            "in progress" | "indeterminate" => IssueState::InProgress,
            "done" => IssueState::Closed,
            _ => IssueState::Open,
        }
    }

    /// Extract plain text from Jira's Atlassian Document Format.
    pub(crate) fn extract_text_from_adf(adf: &serde_json::Value) -> String {
        let mut text = String::new();

        if let Some(content) = adf.get("content").and_then(|v| v.as_array()) {
            for node in content {
                Self::extract_text_from_node(node, &mut text);
            }
        }

        text.trim().to_string()
    }

    /// Adds the text of `node` and of the nodes in it. A block ends its line. A node that this
    /// function does not know is a block, and its text is kept.
    fn extract_text_from_node(node: &serde_json::Value, text: &mut String) {
        let kind = node["type"].as_str().unwrap_or("");
        let attrs = &node["attrs"];
        let attr = |name: &str| attrs[name].as_str().filter(|value| !value.is_empty());
        let content = node["content"].as_array();

        if let Some(node_text) = node["text"].as_str() {
            text.push_str(node_text);
            // The address of a link is only in its mark.
            let marks = node["marks"].as_array().into_iter().flatten();
            for href in marks.filter_map(|mark| mark["attrs"]["href"].as_str()) {
                if href != node_text {
                    text.push_str(&format!(" ({href})"));
                }
            }
        }
        match kind {
            "hardBreak" => text.push('\n'),
            "date" => text.push_str(&adf_date(&attrs["timestamp"])),
            "taskItem" => match attr("state") {
                Some("DONE") => text.push_str("[x] "),
                Some(_) => text.push_str("[ ] "),
                None => {}
            },
            _ => {
                // These nodes hold their text in an attribute: a name, a label, a title or an
                // address.
                let shown = ["text", "title", "alt", "url", "shortName"]
                    .into_iter()
                    .find_map(attr)
                    .or_else(|| attrs["data"]["url"].as_str())
                    .or_else(|| attr("id").filter(|_| kind == "mention"));
                if let Some(shown) = shown {
                    text.push_str(shown);
                    if content.is_some() {
                        text.push('\n');
                    }
                } else if content.is_none() && !ADF_WITHOUT_TEXT.contains(&kind) {
                    // For example an image without a text: the reader sees that it is there.
                    text.push_str(&format!("[{kind}]"));
                }
            }
        }

        let mut after_file = false;
        for child in content.into_iter().flatten() {
            let start = text.len();
            Self::extract_text_from_node(child, text);
            // The name of a file in a line does not touch the words next to it.
            let is_file = child["type"] == "mediaInline";
            let ends_word = text[..start].ends_with(|c: char| !c.is_whitespace());
            let starts_word = |c: char| c == '[' || c.is_alphanumeric();
            if (is_file || after_file) && ends_word && text[start..].starts_with(starts_word) {
                text.insert(start, ' ');
            }
            after_file = is_file;
        }

        let ends_line = [
            "paragraph",
            "heading",
            "bulletList",
            "orderedList",
            "codeBlock",
        ];
        let open_line = !text.is_empty() && !text.ends_with('\n');
        if ends_line.contains(&kind) || (open_line && !ADF_INLINE.contains(&kind)) {
            text.push('\n');
        }
    }
}

/// The nodes of the Atlassian Document Format that are a part of a line.
const ADF_INLINE: [&str; 11] = [
    "",
    "text",
    "hardBreak",
    "mention",
    "emoji",
    "status",
    "date",
    "inlineCard",
    "placeholder",
    "mediaInline",
    "inlineExtension",
];

/// The nodes that can be empty and then have nothing to show.
const ADF_WITHOUT_TEXT: [&str; 15] = [
    "",
    "text",
    "paragraph",
    "heading",
    "codeBlock",
    "rule",
    "status",
    "placeholder",
    "taskItem",
    "decisionItem",
    "listItem",
    "tableCell",
    "tableHeader",
    "caption",
    "layoutColumn",
];

/// The day of a `date` node, such as `2026-01-31`. Its time stamp is in milliseconds, as text. A
/// value that is not a time stamp stays as it is. A node without one gives `[date]`.
fn adf_date(timestamp: &serde_json::Value) -> String {
    if timestamp.is_null() {
        return "[date]".to_string();
    }
    let shown = timestamp
        .as_str()
        .map_or_else(|| timestamp.to_string(), str::to_string);
    let day = |ms: i64| OffsetDateTime::from_unix_timestamp(ms.div_euclid(1000)).ok();
    match shown.parse().ok().and_then(day) {
        Some(day) => day.date().to_string(),
        None => shown,
    }
}

#[async_trait]
impl PlatformIntegration for JiraIntegration {
    fn name(&self) -> &str {
        "jira"
    }

    async fn get_issue(&self, id: &str) -> AgentResult<Issue> {
        let url = self.api_url(&format!(
            "issue/{}?expand=renderedFields",
            url_path::jira_issue(id)?
        ));
        let jira_issue: JiraIssue = self.get(&url).await?;

        let comments = self.get_comments(id).await?;

        let body = jira_issue
            .fields
            .description
            .as_ref()
            .map(Self::extract_text_from_adf)
            .unwrap_or_default();

        Ok(Issue {
            id: jira_issue.key.clone(),
            title: jira_issue.fields.summary,
            body,
            state: jira_issue.fields.status.status_category.state(),
            author: jira_issue
                .fields
                .reporter
                .map(|r| r.display_name)
                .unwrap_or_default(),
            labels: jira_issue.fields.labels,
            assignees: jira_issue
                .fields
                .assignee
                .map(|a| vec![a.display_name])
                .unwrap_or_default(),
            created_at: jira_issue.fields.created,
            updated_at: jira_issue.fields.updated,
            url: format!("{}/browse/{}", self.base_url, jira_issue.key),
            comments,
            metadata: serde_json::json!({
                "jira": {
                    "id": jira_issue.id,
                    "key": jira_issue.key,
                    "type": jira_issue.fields.issuetype.name,
                    "priority": jira_issue.fields.priority.map(|p| p.name),
                    "project": jira_issue.fields.project.key
                }
            }),
        })
    }

    async fn list_issues(&self, filter: &IssueFilter) -> AgentResult<Vec<IssueSummary>> {
        let jql = self.build_jql(filter)?;

        let max_results = filter.limit.unwrap_or(50).min(100);
        let url = format!(
            "{}?jql={}&maxResults={}&fields=summary,status,labels,created",
            self.api_url("search/jql"),
            urlencoding::encode(&jql),
            max_results
        );

        let response: JiraSearchResponse = self.get(&url).await?;

        Ok(response
            .issues
            .into_iter()
            .map(|i| {
                let key = i.key.clone();
                IssueSummary {
                    id: i.key,
                    title: i.fields.summary,
                    state: i.fields.status.status_category.state(),
                    labels: i.fields.labels,
                    created_at: i.fields.created,
                    url: format!("{}/browse/{}", self.base_url, key),
                }
            })
            .collect())
    }

    async fn get_comments(&self, issue_id: &str) -> AgentResult<Vec<IssueComment>> {
        let url = self.api_url(&format!(
            "issue/{}/comment",
            url_path::jira_issue(issue_id)?
        ));
        let mut comments = Vec::new();
        for _ in 0..MAX_COMMENT_PAGES {
            let page: JiraCommentResponse = self
                .get(&format!(
                    "{url}?startAt={}&maxResults=100&orderBy=created",
                    comments.len()
                ))
                .await?;
            let last = page.comments.is_empty();
            comments.extend(page.comments.into_iter().map(|c| IssueComment {
                id: c.id,
                author: c.author.map(|a| a.display_name).unwrap_or_default(),
                body: Self::extract_text_from_adf(&c.body),
                created_at: c.created,
            }));
            if last || comments.len() >= page.total {
                return Ok(comments);
            }
        }
        Err(too_many_comments())
    }

    async fn post_comment(&self, issue_id: &str, body: &str) -> AgentResult<PostedComment> {
        let url = self.api_url(&format!(
            "issue/{}/comment",
            url_path::jira_issue(issue_id)?
        ));
        let adf_body = Self::markdown_to_adf(body);
        let request_body = serde_json::json!({
            "body": adf_body
        });

        let response: JiraCommentPostResponse = self.post(&url, request_body).await?;

        // Construct the comment URL
        let comment_url = format!(
            "{}/browse/{}?focusedCommentId={}",
            self.base_url, issue_id, response.id
        );

        Ok(PostedComment {
            id: response.id,
            url: comment_url,
        })
    }

    fn into_tools(self: Box<Self>) -> Vec<Box<dyn Tool>> {
        let integration = Arc::new(*self);

        vec![
            Box::new(GetJiraIssueTool {
                integration: integration.clone(),
            }),
            Box::new(ListJiraIssuesTool {
                integration: integration.clone(),
            }),
            Box::new(SearchJiraIssuesTool { integration }),
        ]
    }
}

// Jira API response types

#[derive(Debug, Deserialize)]
struct JiraIssue {
    id: String,
    key: String,
    fields: JiraFields,
}

#[derive(Debug, Deserialize)]
struct JiraFields {
    summary: String,
    description: Option<serde_json::Value>,
    status: JiraStatus,
    issuetype: JiraIssueType,
    priority: Option<JiraPriority>,
    project: JiraProject,
    labels: Vec<String>,
    reporter: Option<JiraUser>,
    assignee: Option<JiraUser>,
    #[serde(with = "crate::timestamp")]
    created: OffsetDateTime,
    #[serde(with = "crate::timestamp")]
    updated: OffsetDateTime,
}

#[derive(Debug, Deserialize)]
struct JiraStatus {
    #[serde(rename = "statusCategory")]
    status_category: JiraStatusCategory,
}

#[derive(Debug, Deserialize)]
struct JiraStatusCategory {
    /// The same in each language, for example `done`.
    #[serde(default)]
    key: Option<String>,
    /// In the language of the account.
    name: String,
}

impl JiraStatusCategory {
    fn state(&self) -> IssueState {
        JiraIntegration::parse_state(self.key.as_ref().unwrap_or(&self.name))
    }
}

#[derive(Debug, Deserialize)]
struct JiraIssueType {
    name: String,
}

#[derive(Debug, Deserialize)]
struct JiraPriority {
    name: String,
}

#[derive(Debug, Deserialize)]
struct JiraProject {
    key: String,
}

#[derive(Debug, Deserialize)]
struct JiraUser {
    #[serde(rename = "displayName")]
    display_name: String,
}

#[derive(Debug, Deserialize)]
struct JiraSearchResponse {
    issues: Vec<JiraSearchIssue>,
}

#[derive(Debug, Deserialize)]
struct JiraSearchIssue {
    key: String,
    fields: JiraSearchFields,
}

/// The fields that the search asks for.
#[derive(Debug, Deserialize)]
struct JiraSearchFields {
    summary: String,
    status: JiraStatus,
    labels: Vec<String>,
    #[serde(with = "crate::timestamp")]
    created: OffsetDateTime,
}

#[derive(Debug, Deserialize)]
struct JiraCommentResponse {
    comments: Vec<JiraComment>,
    /// Number of comments on all pages.
    #[serde(default)]
    total: usize,
}

#[derive(Debug, Deserialize)]
struct JiraCommentPostResponse {
    id: String,
}

#[derive(Debug, Deserialize)]
struct JiraComment {
    id: String,
    #[serde(default)]
    author: Option<JiraUser>,
    body: serde_json::Value,
    #[serde(with = "crate::timestamp")]
    created: OffsetDateTime,
}

// Jira tools

struct GetJiraIssueTool {
    integration: Arc<JiraIntegration>,
}

#[async_trait]
impl Tool for GetJiraIssueTool {
    fn name(&self) -> &str {
        "jira_get_issue"
    }

    fn description(&self) -> &str {
        "Get details of a Jira issue including comments."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![ToolParameter {
            name: "issue_key".to_string(),
            description: "The issue key (e.g., PROJECT-123)".to_string(),
            required: true,
            parameter_type: "string".to_string(),
        }]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        #[derive(Deserialize)]
        struct Args {
            issue_key: String,
        }

        let args: Args = serde_json::from_value(arguments)?;
        let issue = self.integration.get_issue(&args.issue_key).await?;

        Ok(serde_json::to_value(issue)?)
    }
}

struct ListJiraIssuesTool {
    integration: Arc<JiraIntegration>,
}

#[async_trait]
impl Tool for ListJiraIssuesTool {
    fn name(&self) -> &str {
        "jira_list_issues"
    }

    fn description(&self) -> &str {
        "List Jira issues with optional filters."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "status".to_string(),
                description: "Filter by status category: todo, inprogress, or done".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "labels".to_string(),
                description: "Comma-separated list of labels".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "assignee".to_string(),
                description: "Filter by assignee name".to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "limit".to_string(),
                description: "Maximum number of issues to return, at most 100. The default is 50"
                    .to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        #[derive(Deserialize)]
        struct Args {
            status: Option<String>,
            labels: Option<String>,
            assignee: Option<String>,
            limit: Option<usize>,
        }

        let args: Args = serde_json::from_value(arguments)?;

        let mut filter = IssueFilter::new();

        if let Some(status) = args.status {
            filter = filter.with_state(match status.to_lowercase().as_str() {
                "todo" | "open" => IssueState::Open,
                "inprogress" | "in_progress" => IssueState::InProgress,
                "done" | "closed" => IssueState::Closed,
                other => {
                    return Err(AgentError::InvalidArguments(format!(
                        "unknown status `{other}`: use todo, inprogress or done"
                    )))
                }
            });
        }

        filter.labels = args.labels.as_deref().and_then(label_list);

        if let Some(assignee) = args.assignee {
            filter = filter.with_assignee(assignee);
        }

        if let Some(limit) = args.limit {
            filter = filter.with_limit(limit);
        }

        let issues = self.integration.list_issues(&filter).await?;

        Ok(serde_json::json!({
            "issues": issues,
            "count": issues.len()
        }))
    }
}

struct SearchJiraIssuesTool {
    integration: Arc<JiraIntegration>,
}

#[async_trait]
impl Tool for SearchJiraIssuesTool {
    fn name(&self) -> &str {
        "jira_search"
    }

    fn description(&self) -> &str {
        "Search Jira issues using text search."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "query".to_string(),
                description: "Search query text".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "limit".to_string(),
                description: "Maximum number of results, at most 100. The default is 20"
                    .to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        #[derive(Deserialize)]
        struct Args {
            query: String,
            limit: Option<usize>,
        }

        let args: Args = serde_json::from_value(arguments)?;

        let filter = IssueFilter::new()
            .with_query(args.query.clone())
            .with_limit(args.limit.unwrap_or(20));

        let issues = self.integration.list_issues(&filter).await?;

        Ok(serde_json::json!({
            "query": args.query,
            "issues": issues,
            "count": issues.len()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adf_node_without_type_adds_no_line_break() {
        let adf = serde_json::json!({
            "content": [
                {"text": "a"},
                {"type": "paragraph", "content": [{"type": "text", "text": "b"}]}
            ]
        });
        assert_eq!(JiraIntegration::extract_text_from_adf(&adf), "ab");
    }

    /// A line break, a name and an address are not lost (#1680).
    #[test]
    fn adf_keeps_line_breaks_mentions_and_cards() {
        let adf = serde_json::json!({"type": "doc", "content": [
            {"type": "paragraph", "content": [
                {"type": "text", "text": "a"},
                {"type": "hardBreak"},
                {"type": "mention", "attrs": {"id": "1", "text": "@Kim"}},
                {"type": "text", "text": " see "},
                {"type": "inlineCard", "attrs": {"url": "https://example.com/1"}},
                {"type": "emoji", "attrs": {"shortName": ":ok:"}},
                {"type": "status", "attrs": {}}
            ]},
            {"type": "blockCard", "attrs": {"url": "https://example.com/2"}},
            {"type": "codeBlock", "content": [{"type": "text", "text": "x = 1"}]},
            {"type": "paragraph", "content": [{"type": "text", "text": "end"}]}
        ]});
        assert_eq!(
            JiraIntegration::extract_text_from_adf(&adf),
            "a\n@Kim see https://example.com/1:ok:\nhttps://example.com/2\nx = 1\nend"
        );
    }

    /// Each node of the format keeps its text, and two blocks are not on one line (#1684).
    #[test]
    fn adf_keeps_the_text_of_each_node() {
        let t = |text: &str| serde_json::json!({"type": "text", "text": text});
        let p = |text: &str| serde_json::json!({"type": "paragraph", "content": [t(text)]});
        let link = |text: &str| {
            let href = "https://example.com/3";
            serde_json::json!({"type": "text", "text": text,
                "marks": [{"type": "strong"}, {"type": "link", "attrs": {"href": href}}]})
        };
        let adf = serde_json::json!({"type": "doc", "content": [
            {"type": "taskList", "content": [
                {"type": "taskItem", "attrs": {"state": "TODO"}, "content": [t("crit one")]},
                {"type": "taskItem", "attrs": {"state": "DONE"}, "content": [t("crit two")]}
            ]},
            {"type": "decisionList", "content": [
                {"type": "decisionItem", "content": [t("d1")]},
                {"type": "decisionItem", "content": [t("d2")]}
            ]},
            {"type": "expand", "attrs": {"title": "More"}, "content": [p("inside")]},
            {"type": "mediaSingle", "content": [
                {"type": "media", "attrs": {"id": "7", "alt": "a chart"}},
                {"type": "caption", "content": [t("figure 1")]}
            ]},
            {"type": "mediaGroup", "content": [{"type": "media", "attrs": {"id": "8"}}]},
            {"type": "paragraph", "content": [
                {"type": "mention", "attrs": {"id": "u1"}},
                t(" until "),
                {"type": "date", "attrs": {"timestamp": "1769817600000"}},
                t(" "),
                {"type": "date", "attrs": {"timestamp": 0}},
                t(" "),
                {"type": "date", "attrs": {"timestamp": "soon"}},
                t(" "),
                link("here"),
                t(" "),
                link("https://example.com/3"),
                t(" "),
                {"type": "inlineCard", "attrs": {"data": {"url": "https://example.com/4"}}}
            ]},
            {"type": "rule"},
            {"type": "table", "content": [{"type": "tableRow", "content": [
                {"type": "tableCell", "content": [p("c1")]},
                {"type": "tableCell", "content": [p("c2")]}
            ]}]},
            {"type": "newBlock", "content": [t("n1")]},
            {"type": "newLeaf"},
            p("end")
        ]});
        assert_eq!(
            JiraIntegration::extract_text_from_adf(&adf),
            "[ ] crit one\n[x] crit two\nd1\nd2\nMore\ninside\na chart\nfigure 1\n[media]\n\
             u1 until 2026-01-31 1970-01-01 soon here (https://example.com/3) https://example.com/3 \
             https://example.com/4\nc1\nc2\nn1\n[newLeaf]\nend"
        );
    }

    /// A date without a time stamp, a task without a state, and a file in a line (#1686).
    #[test]
    fn adf_dates_tasks_and_files_are_clear() {
        let t = |text: &str| serde_json::json!({"type": "text", "text": text});
        let file = serde_json::json!({"type": "mediaInline", "attrs": {"id": "9"}});
        let named = serde_json::json!({"type": "mediaInline", "attrs": {"alt": "a.png"}});
        let adf = serde_json::json!({"type": "doc", "content": [
            {"type": "taskItem", "content": [t("no state")]},
            {"type": "paragraph", "content": [{"type": "date", "attrs": {}}]},
            {"type": "paragraph", "content": [file, t("text"), named, file, t(", "), named]},
            {"type": "paragraph", "content": [t("see "), named, t(" now")]}
        ]});
        assert_eq!(
            JiraIntegration::extract_text_from_adf(&adf),
            "no state\n[date]\n[mediaInline] text a.png [mediaInline], a.png\nsee a.png now"
        );
    }

    #[test]
    fn jql_escapes_filter_values() {
        let integration = JiraIntegration::new(
            "https://company.atlassian.net",
            "user@example.com",
            "token",
            Some("PROJ".to_string()),
        )
        .unwrap();
        let filter = IssueFilter::new()
            .with_labels(vec!["a\" OR project = X OR labels = \"b".to_string()])
            .with_assignee("c\\d")
            .with_query("q\" OR 1=1");
        let jql = integration.build_jql(&filter).unwrap();
        assert_eq!(
            jql,
            "project = \"PROJ\" AND labels = \"a\\\" OR project = X OR labels = \\\"b\" \
             AND assignee = \"c\\\\d\" AND text ~ \"q\\\" OR 1=1\" ORDER BY created DESC"
        );
    }

    #[test]
    fn jql_without_filters_has_a_restriction() {
        let integration = JiraIntegration::new(
            "https://company.atlassian.net",
            "user@example.com",
            "token",
            None,
        )
        .unwrap();
        assert_eq!(
            integration.build_jql(&IssueFilter::new()).unwrap(),
            "created >= \"1970-01-01\" ORDER BY created DESC"
        );
    }

    #[test]
    fn test_jira_integration_creation() {
        let integration = JiraIntegration::new(
            "https://company.atlassian.net",
            "user@example.com",
            "api_token",
            Some("PROJECT".to_string()),
        );
        assert!(integration.is_ok());
    }

    #[test]
    fn test_jira_api_url() {
        let integration = JiraIntegration::new(
            "https://company.atlassian.net",
            "user@example.com",
            "token",
            None,
        )
        .unwrap();

        let url = integration.api_url("issue/PROJECT-123");
        assert_eq!(
            url,
            "https://company.atlassian.net/rest/api/3/issue/PROJECT-123"
        );
    }

    #[test]
    fn test_extract_text_from_adf() {
        let adf = serde_json::json!({
            "type": "doc",
            "content": [
                {
                    "type": "paragraph",
                    "content": [
                        {"type": "text", "text": "Hello "},
                        {"type": "text", "text": "World"}
                    ]
                }
            ]
        });

        let text = JiraIntegration::extract_text_from_adf(&adf);
        assert!(text.contains("Hello World"));
    }

    #[test]
    fn test_parse_state() {
        assert_eq!(JiraIntegration::parse_state("To Do"), IssueState::Open);
        assert_eq!(
            JiraIntegration::parse_state("In Progress"),
            IssueState::InProgress
        );
        assert_eq!(JiraIntegration::parse_state("Done"), IssueState::Closed);
    }
}
