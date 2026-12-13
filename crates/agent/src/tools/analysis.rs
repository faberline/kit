//! Analysis tools that an agent can call to gather input and findings.
//!
//! These tools support requirements analysis workflows:
//! - AskUserTool: Pause execution to gather user input
//! - TakeNoteTool: Store findings in session state
//! - WebSearchTool: Search the web for information
//! - WebFetchTool: Fetch and parse web content

use crate::error::{AgentError, AgentResult};
use crate::security::SecurityPolicy;
use crate::storage::{Finding, FindingSeverity, SessionState};
use crate::tools::charset::decode;
use crate::tools::tool::{Tool, ToolParameter};
use async_trait::async_trait;
use serde::Deserialize;
use std::sync::Arc;
use tokio::sync::RwLock;

/// Tool for asking questions to the user.
///
/// When this tool is called, it signals that the agent needs user input
/// before continuing. The agent loop should pause and wait for a response.
pub struct AskUserTool;

impl AskUserTool {
    /// Create the tool.
    pub fn new() -> Self {
        Self
    }
}

impl Default for AskUserTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct AskUserArgs {
    question: String,
    context: Option<String>,
    options: Option<Vec<String>>,
}

#[async_trait]
impl Tool for AskUserTool {
    fn name(&self) -> &str {
        "ask_user"
    }

    fn description(&self) -> &str {
        "Ask the user a question. Use this when you need clarification or additional information."
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "question".to_string(),
                description: "The question to ask the user".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "context".to_string(),
                description: "Optional context to help the user understand the question"
                    .to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "options".to_string(),
                description: "Optional list of suggested answers".to_string(),
                required: false,
                parameter_type: "array".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: AskUserArgs = serde_json::from_value(arguments)?;

        // Return a structured response that the agent loop can interpret
        Ok(serde_json::json!({
            "status": "pending",
            "type": "user_input_required",
            "question": args.question,
            "context": args.context,
            "options": args.options
        }))
    }
}

/// Tool for taking notes during analysis.
///
/// Notes are stored in the session state and can be used to build
/// the final analysis report.
pub struct TakeNoteTool {
    session: Arc<RwLock<SessionState>>,
}

impl TakeNoteTool {
    /// Create a new TakeNoteTool with a shared session state.
    pub fn new(session: Arc<RwLock<SessionState>>) -> Self {
        Self { session }
    }
}

#[derive(Debug, Deserialize)]
struct TakeNoteArgs {
    content: String,
    category: Option<String>,
}

#[async_trait]
impl Tool for TakeNoteTool {
    fn name(&self) -> &str {
        "take_note"
    }

    fn description(&self) -> &str {
        "Record a note or observation during analysis. Notes are saved to the session."
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "content".to_string(),
                description: "The note content to record".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "category".to_string(),
                description: "Optional category (e.g., 'requirement', 'risk', 'question')"
                    .to_string(),
                required: false,
                parameter_type: "string".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: TakeNoteArgs = serde_json::from_value(arguments)?;

        let mut session = self.session.write().await;
        session.add_note(&args.content, args.category.clone());
        let note_count = session.notes.len();

        Ok(serde_json::json!({
            "success": true,
            "content": args.content,
            "category": args.category,
            "total_notes": note_count
        }))
    }
}

/// Tool for recording findings during analysis.
pub struct RecordFindingTool {
    session: Arc<RwLock<SessionState>>,
}

impl RecordFindingTool {
    /// Create a new RecordFindingTool with a shared session state.
    pub fn new(session: Arc<RwLock<SessionState>>) -> Self {
        Self { session }
    }
}

#[derive(Debug, Deserialize)]
struct RecordFindingArgs {
    title: String,
    description: String,
    severity: String,
    sources: Option<Vec<String>>,
}

#[async_trait]
impl Tool for RecordFindingTool {
    fn name(&self) -> &str {
        "record_finding"
    }

    fn description(&self) -> &str {
        "Record a finding or conclusion from the analysis."
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "title".to_string(),
                description: "Short title for the finding".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "description".to_string(),
                description: "Detailed description of the finding".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "severity".to_string(),
                description: "Severity level: info, low, medium, high, critical".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "sources".to_string(),
                description: "Optional list of source references".to_string(),
                required: false,
                parameter_type: "array".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: RecordFindingArgs = serde_json::from_value(arguments)?;

        let severity = match args.severity.to_lowercase().as_str() {
            "info" => FindingSeverity::Info,
            "low" => FindingSeverity::Low,
            "medium" => FindingSeverity::Medium,
            "high" => FindingSeverity::High,
            "critical" => FindingSeverity::Critical,
            _ => {
                return Err(AgentError::InvalidArguments(format!(
                    "Invalid severity: {}. Must be one of: info, low, medium, high, critical",
                    args.severity
                )));
            }
        };

        let mut finding = Finding::new(&args.title, &args.description, severity);
        if let Some(sources) = args.sources {
            for source in sources {
                finding = finding.with_source(source);
            }
        }

        let mut session = self.session.write().await;
        session.add_finding(finding);
        let finding_count = session.findings.len();

        Ok(serde_json::json!({
            "success": true,
            "title": args.title,
            "severity": args.severity,
            "total_findings": finding_count
        }))
    }
}

const DEFAULT_SEARCH_URL: &str = "https://html.duckduckgo.com/html/";

/// Tool for searching the web.
pub struct WebSearchTool {
    http_client: kit_http::client::HttpClient,
    max_results: usize,
    search_url: String,
}

impl WebSearchTool {
    /// Create a new WebSearchTool.
    pub fn new() -> AgentResult<Self> {
        let http_client =
            kit_http::client::HttpClient::default_client().map_err(http_client_error)?;

        Ok(Self {
            http_client,
            max_results: 10,
            search_url: DEFAULT_SEARCH_URL.to_string(),
        })
    }

    /// Set the maximum number of results to return. The `max_results` argument of a call can lower the number, and it cannot raise it.
    pub fn with_max_results(mut self, max: usize) -> Self {
        self.max_results = max;
        self
    }
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::new().expect("Failed to create WebSearchTool")
    }
}

#[derive(Debug, Deserialize)]
struct WebSearchArgs {
    query: String,
    max_results: Option<usize>,
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn description(&self) -> &str {
        "Search the web for information. Returns a list of relevant results."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "query".to_string(),
                description: "The search query".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "max_results".to_string(),
                description:
                    "Maximum number of results to return. The tool limit is an upper bound"
                        .to_string(),
                required: false,
                parameter_type: "integer".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: WebSearchArgs = serde_json::from_value(arguments)?;
        let max_results = args
            .max_results
            .map_or(self.max_results, |n| n.min(self.max_results));

        // Use DuckDuckGo HTML search (no API key required)
        let url = format!("{}?q={}", self.search_url, urlencoding::encode(&args.query));

        let response = self
            .http_client
            .get(&url)
            .await
            .map_err(|e| AgentError::HttpError(format!("Search request failed: {}", e)))?;

        // The site answers a refused search with another status, for example
        // 202. That page has no results, but it does not mean "nothing found".
        if response.status_code != 200 {
            return Err(AgentError::HttpError(format!(
                "Search request failed: the search site answered with status {} and no results",
                response.status_code
            )));
        }

        // Parse search results from HTML. The site sends UTF-8.
        let body = String::from_utf8_lossy(&response.body);
        let results = parse_duckduckgo_results(&body, max_results);

        Ok(serde_json::json!({
            "query": args.query,
            "results": results,
            "count": results.len()
        }))
    }
}

/// Parse DuckDuckGo HTML search results.
fn parse_duckduckgo_results(html: &str, max_results: usize) -> Vec<serde_json::Value> {
    let mut results = Vec::new();

    // Simple regex-based parsing for result links and snippets
    // DuckDuckGo HTML uses class="result__a" for links and "result__snippet" for descriptions
    let link_re = regex::Regex::new(r#"(?s)class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#)
        .expect("Invalid regex");
    let snippet_re =
        regex::Regex::new(r#"(?s)class="result__snippet"[^>]*>(.*?)</a>"#).expect("Invalid regex");

    let links: Vec<_> = link_re.captures_iter(html).collect();
    let tag_re = regex::Regex::new(r"<[^>]*>").expect("Invalid regex");

    for (i, link_cap) in links.iter().take(max_results).enumerate() {
        let url = link_cap
            .get(1)
            .map(|m| result_target(&html_escape::decode_html_entities(m.as_str())))
            .unwrap_or_default();
        let title = link_cap
            .get(2)
            .map(|m| {
                let text = tag_re.replace_all(m.as_str(), "");
                html_escape::decode_html_entities(&text).to_string()
            })
            .unwrap_or_default();

        // The snippet belongs to this result only when it lies between this
        // link and the next one.
        let block_start = link_cap.get(0).map_or(0, |m| m.end());
        let block_end = links
            .get(i + 1)
            .and_then(|cap| cap.get(0))
            .map_or(html.len(), |m| m.start());
        let snippet = snippet_re
            .captures(&html[block_start..block_end])
            .and_then(|cap| cap.get(1))
            .map(|m| {
                let text = tag_re.replace_all(m.as_str(), "");
                html_escape::decode_html_entities(&text).to_string()
            })
            .unwrap_or_default();

        if !url.is_empty() {
            results.push(serde_json::json!({
                "title": title,
                "url": url,
                "snippet": snippet
            }));
        }
    }

    results
}

/// The page that a result link leads to. The search site can link to its own
/// redirect page, `//duckduckgo.com/l/?uddg=<target>`; any other link stays as
/// it is.
fn result_target(link: &str) -> String {
    let absolute = if link.starts_with("//") {
        format!("https:{link}")
    } else {
        link.to_string()
    };
    let Ok(url) = url::Url::parse(&absolute) else {
        return absolute;
    };
    let is_redirect = url.path() == "/l/"
        && url
            .host_str()
            .is_some_and(|h| h == "duckduckgo.com" || h.ends_with(".duckduckgo.com"));
    let target = url.query_pairs().find(|(k, _)| k == "uddg");
    match target {
        Some((_, target)) if is_redirect => target.into_owned(),
        _ => absolute,
    }
}

/// Most redirects that one fetch follows, each checked against the policy.
const MAX_REDIRECTS: usize = 3;

/// Tool for fetching and parsing web content.
///
/// Deny by default: only the hosts that the policy allows are fetched, and
/// redirects are not followed by the HTTP client.
///
/// The text is decoded with the encoding that the page names: the byte order mark, then the
/// `charset` of the `Content-Type` header, then the `<meta>` tag or the XML declaration. Without
/// a known name it is UTF-8. `charset` in the result is the encoding. When
/// `has_replacement_characters` is true, some bytes are not text in that encoding, and U+FFFD is in
/// their place. An image, a PDF file or another body that is not text gives an error.
pub struct WebFetchTool {
    max_content_length: usize,
    policy: Arc<SecurityPolicy>,
}

impl WebFetchTool {
    /// Create a new WebFetchTool with the default policy (no host allowed).
    pub fn new() -> AgentResult<Self> {
        Ok(Self {
            max_content_length: 100_000, // 100KB default
            policy: Arc::new(SecurityPolicy::default()),
        })
    }

    /// Set the maximum content length to fetch.
    pub fn with_max_content_length(mut self, max: usize) -> Self {
        self.max_content_length = max;
        self
    }

    /// Set the security policy that decides which hosts may be fetched.
    pub fn with_policy(mut self, policy: Arc<SecurityPolicy>) -> Self {
        self.policy = policy;
        self
    }
}

/// An HTTP client for `WebFetchTool`. It does not follow redirects, and with
/// `block` it refuses non-public addresses (#607). It reads at most `limit`
/// bytes of a body and cuts a longer body (#716).
fn fetch_client(block: bool, limit: usize) -> AgentResult<kit_http::client::HttpClient> {
    use kit_http::client::{HttpClient, HttpClientConfig};
    let config = HttpClientConfig::default()
        .follow_redirects(false)
        .block_private_addresses(block)
        .max_body_bytes(limit.saturating_add(1))
        .truncate_body(true);
    let made = HttpClient::new(config);
    made.map_err(http_client_error)
}

/// The error for an HTTP client that cannot start.
fn http_client_error(e: impl std::fmt::Display) -> AgentError {
    AgentError::ConfigError(format!("Failed to create HTTP client: {e}"))
}

impl Default for WebFetchTool {
    fn default() -> Self {
        Self::new().expect("Failed to create WebFetchTool")
    }
}

#[derive(Debug, Deserialize)]
struct WebFetchArgs {
    url: String,
    extract_text: Option<bool>,
}

#[async_trait]
impl Tool for WebFetchTool {
    fn name(&self) -> &str {
        "web_fetch"
    }

    fn requires_approval(&self) -> bool {
        self.policy.requires_approval(self.name())
    }

    fn description(&self) -> &str {
        "Fetch content from a URL. Can extract text from HTML pages."
    }

    fn is_idempotent(&self) -> bool {
        true
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "url".to_string(),
                description: "The URL to fetch".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "extract_text".to_string(),
                description: "If true, extract plain text from HTML (default: true)".to_string(),
                required: false,
                parameter_type: "boolean".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        let args: WebFetchArgs = serde_json::from_value(arguments)?;
        let extract_text = args.extract_text.unwrap_or(true);

        // Cap the body at the smaller of the policy limit and the content limit.
        let limit = self.policy.max_fetch_bytes.min(self.max_content_length);
        let client = fetch_client(!self.policy.allow_private_addresses, limit)?;

        let mut current = self.policy.check_url(&args.url)?;
        let mut redirects = 0;
        let response = loop {
            let response = client
                .get(current.as_str())
                .await
                .map_err(|e| AgentError::HttpError(format!("Fetch request failed: {}", e)))?;

            let location = if response.is_redirect() {
                response.header("location").map(|s| s.to_string())
            } else {
                None
            };
            let Some(location) = location else {
                break response;
            };

            let next = current
                .join(&location)
                .map_err(|e| AgentError::HttpError(format!("Invalid redirect target: {}", e)))?;
            if redirects >= MAX_REDIRECTS || self.policy.check_url(next.as_str()).is_err() {
                // Return the target as data; do not request it.
                return Ok(serde_json::json!({
                    "url": args.url,
                    "status": response.status_code,
                    "content_type": null,
                    "content": "",
                    "length": 0,
                    "truncated": false,
                    "redirect_to": next.as_str()
                }));
            }
            redirects += 1;
            current = next;
        };

        let status = response.status_code;
        let content_type = response.header("content-type").map(|s| s.to_string());

        // The client reads one byte more than `limit`, so a longer body shows.
        let truncated = response.body.len() > limit;
        let kept = &response.body[..limit.min(response.body.len())];
        let media_type = content_type.as_deref().unwrap_or_default();
        let Some(decoded) = decode(media_type, kept, truncated) else {
            return Err(AgentError::HttpError(format!(
                "The response is not text (content type {media_type:?}, status {status})"
            )));
        };
        let mut body = decoded.text;
        if truncated {
            body.push_str("... [truncated]");
        }

        // Extract text from HTML if requested
        let is_html = media_type.to_ascii_lowercase().contains("text/html");
        let content = if extract_text && is_html {
            extract_text_from_html(&body)
        } else {
            body
        };

        Ok(serde_json::json!({
            "url": args.url,
            "status": status,
            "content_type": content_type,
            "charset": decoded.charset,
            "has_replacement_characters": decoded.has_replacements,
            "content": content,
            "length": content.len(),
            "truncated": truncated
        }))
    }
}

/// Tool for posting clarification questions to an external platform.
///
/// This tool posts a formatted comment with checkbox options to the issue
/// and returns a status indicating the agent should pause for user input.
#[allow(dead_code)]
pub struct PostCommentTool<I: crate::integrations::PlatformIntegration + 'static> {
    integration: Arc<I>,
    session: Arc<RwLock<SessionState>>,
}

impl<I: crate::integrations::PlatformIntegration + 'static> PostCommentTool<I> {
    /// Create a new PostCommentTool.
    #[allow(dead_code)]
    pub fn new(integration: Arc<I>, session: Arc<RwLock<SessionState>>) -> Self {
        Self {
            integration,
            session,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct PostCommentArgs {
    issue_id: String,
    question: String,
    options: Option<Vec<PostCommentOption>>,
    multi_select: Option<bool>,
}

#[allow(dead_code)]
#[derive(Debug, Deserialize, serde::Serialize)]
struct PostCommentOption {
    label: String,
    recommended: Option<bool>,
}

#[async_trait]
impl<I: crate::integrations::PlatformIntegration + 'static> Tool for PostCommentTool<I> {
    fn name(&self) -> &str {
        "post_comment"
    }

    fn description(&self) -> &str {
        "Post a clarification question to an issue with checkbox options. The agent will pause until the user responds."
    }

    fn parameters(&self) -> Vec<ToolParameter> {
        vec![
            ToolParameter {
                name: "issue_id".to_string(),
                description: "The issue ID to post the comment to".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "question".to_string(),
                description: "The question to ask".to_string(),
                required: true,
                parameter_type: "string".to_string(),
            },
            ToolParameter {
                name: "options".to_string(),
                description: "List of options with label and optional recommended flag".to_string(),
                required: false,
                parameter_type: "array".to_string(),
            },
            ToolParameter {
                name: "multi_select".to_string(),
                description: "Whether multiple options can be selected (default: false)"
                    .to_string(),
                required: false,
                parameter_type: "boolean".to_string(),
            },
        ]
    }

    async fn execute(&self, arguments: serde_json::Value) -> AgentResult<serde_json::Value> {
        use crate::integrations::{format_clarification_comment, ClarificationQuestionOption};
        use crate::storage::{ClarificationOption, PendingClarification};

        let args: PostCommentArgs = serde_json::from_value(arguments)?;
        let multi_select = args.multi_select.unwrap_or(false);

        // Convert options
        let options: Vec<ClarificationQuestionOption> = args
            .options
            .as_ref()
            .map(|opts| {
                opts.iter()
                    .map(|o| ClarificationQuestionOption {
                        label: o.label.clone(),
                        recommended: o.recommended.unwrap_or(false),
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Format the comment
        let comment_body = format_clarification_comment(&args.question, &options, multi_select);

        // Post the comment
        let posted = self
            .integration
            .post_comment(&args.issue_id, &comment_body)
            .await?;

        // Create pending clarification
        let pending = PendingClarification {
            platform: self.integration.name().to_string(),
            issue_id: args.issue_id.clone(),
            comment_id: posted.id.clone(),
            question: args.question.clone(),
            options: options
                .iter()
                .map(|o| ClarificationOption {
                    label: o.label.clone(),
                    recommended: o.recommended,
                })
                .collect(),
            multi_select,
            requested_at: time::OffsetDateTime::now_utc(),
        };

        // Update session state
        {
            let mut session = self.session.write().await;
            session.pause_for_clarification(pending);
        }

        Ok(serde_json::json!({
            "status": "user_input_required",
            "type": "clarification_posted",
            "platform": self.integration.name(),
            "issue_id": args.issue_id,
            "comment_id": posted.id,
            "comment_url": posted.url,
            "question": args.question,
            "options": args.options,
            "multi_select": multi_select
        }))
    }
}

/// Extract plain text from HTML content.
///
/// The page is not trusted, so each step takes linear time, also for a page
/// with many tags that have no end (#1657).
fn extract_text_from_html(html: &str) -> String {
    let text = remove_elements(html, "script");
    let text = remove_elements(&text, "style");
    let text = replace_tags(&text);
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    html_escape::decode_html_entities(&text).trim().to_string()
}

/// Remove each `<name ...>...</name>` element. An element with no end stays.
fn remove_elements(html: &str, name: &str) -> String {
    // The change of case keeps the length, so a position is valid in both texts.
    let lower = html.to_ascii_lowercase();
    let (open, close) = (format!("<{name}"), format!("</{name}>"));
    let find = |from: usize, what: &str| lower[from..].find(what).map(|at| from + at);
    let next = |from: usize| {
        let start = find(from, &open)?;
        let body = find(start, ">")?;
        Some((start, find(body, &close)? + close.len()))
    };
    let mut out = String::with_capacity(html.len());
    let mut kept = 0;
    // When one search finds nothing, a later one finds nothing either.
    while let Some((start, end)) = next(kept) {
        out.push_str(&html[kept..start]);
        kept = end;
    }
    out.push_str(&html[kept..]);
    out
}

/// Put a space in place of each tag and each comment, as a browser reads them
/// (#1712).
///
/// - A tag starts only at `<` and an ASCII letter, `/`, `!` or `?`. Another `<`
///   is text, as in `x < 10`.
/// - A start or end tag ends at the first `>` outside a quoted attribute
///   value. A quote starts a value only after `=`.
/// - `<!--` starts a comment. It ends at `-->` or `--!>`; `<!-->` and `<!--->`
///   are empty comments. Another `<!`, a `<?`, and a `</` without a letter end
///   at the first `>`.
/// - A comment or a quoted value with no end hides the rest of the page, as in
///   a browser. A tag with no `>` stays as text, with the rest of the page.
///
/// Each character is read once or twice, so the time is linear.
fn replace_tags(html: &str) -> String {
    let bytes = html.as_bytes();
    let mut out = String::with_capacity(html.len());
    let mut kept = 0;
    let mut at = 0;
    while let Some(found) = html[at..].find('<') {
        let start = at + found;
        let next = bytes.get(start + 1).copied().unwrap_or(b' ');
        let end = if next.is_ascii_alphabetic()
            || (next == b'/' && bytes.get(start + 2).is_some_and(u8::is_ascii_alphabetic))
        {
            tag_end(bytes, start + 1)
        } else if html[start..].starts_with("<!--") {
            Markup::Hidden(comment_end(html, start + 4))
        } else if matches!(next, b'/' | b'!' | b'?') {
            match html[start..].find('>') {
                Some(close) => Markup::Ends(start + close + 1),
                None => Markup::Open,
            }
        } else {
            at = start + 1;
            continue;
        };
        match end {
            Markup::Hidden(None) => {
                out.push_str(&html[kept..start]);
                return out;
            }
            Markup::Ends(end) | Markup::Hidden(Some(end)) => {
                out.push_str(&html[kept..start]);
                out.push(' ');
                kept = end;
                at = end;
            }
            Markup::Open => break,
        }
    }
    out.push_str(&html[kept..]);
    out
}

/// Where a tag or a comment ends.
enum Markup {
    /// After the byte before this position.
    Ends(usize),
    /// A comment ends after the byte before this position, or it has no end
    /// (`None`) and hides the rest of the page.
    Hidden(Option<usize>),
    /// The page ends before the `>`: the tag stays as text, with the rest.
    Open,
}

/// The end of a comment whose text starts at `from`.
fn comment_end(html: &str, from: usize) -> Option<usize> {
    for empty in [">", "->"] {
        if html[from..].starts_with(empty) {
            return Some(from + empty.len());
        }
    }
    let mut at = from;
    loop {
        let dashes = at + html[at..].find("--")?;
        let after = &html[dashes + 2..];
        for close in [">", "!>"] {
            if after.starts_with(close) {
                return Some(dashes + 2 + close.len());
            }
        }
        at = dashes + 1;
    }
}

/// The end of a start or end tag whose name starts at `from`. It follows the
/// states of the HTML tokenizer for the attributes.
fn tag_end(bytes: &[u8], from: usize) -> Markup {
    #[derive(Clone, Copy)]
    enum State {
        Name,
        BeforeName,
        AttributeName,
        AfterName,
        BeforeValue,
        Quoted(u8),
        Unquoted,
    }
    let mut state = State::Name;
    for (at, &byte) in bytes.iter().enumerate().skip(from) {
        let space = matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | b'\x0c');
        state = match (state, byte) {
            (State::Quoted(quote), _) if byte == quote => State::BeforeName,
            (State::Quoted(quote), _) => State::Quoted(quote),
            (_, b'>') => return Markup::Ends(at + 1),
            (State::BeforeValue, b'"' | b'\'') => State::Quoted(byte),
            (State::BeforeValue, _) if space => State::BeforeValue,
            (State::BeforeValue | State::Unquoted, _) if !space => State::Unquoted,
            (State::AttributeName | State::AfterName, b'=') => State::BeforeValue,
            (State::AttributeName, _) if space => State::AfterName,
            (State::AfterName, _) if space => State::AfterName,
            (_, b'/') => State::BeforeName,
            (State::Name | State::AttributeName, _) if !space => state,
            (_, _) if space => State::BeforeName,
            (_, _) => State::AttributeName,
        };
    }
    match state {
        State::Quoted(_) => Markup::Hidden(None),
        _ => Markup::Open,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn http_client_error_names_the_cause() {
        let err = super::http_client_error("no tls");
        assert_eq!(
            err.to_string(),
            super::AgentError::ConfigError("Failed to create HTTP client: no tls".into())
                .to_string()
        );
    }

    use super::*;

    #[test]
    fn test_array_parameters_send_items() {
        let tools: Vec<Arc<dyn Tool>> = vec![
            Arc::new(AskUserTool::new()),
            Arc::new(RecordFindingTool::new(Arc::new(RwLock::new(
                SessionState::new("test"),
            )))),
        ];
        for tool in tools {
            let schema = tool
                .input_schema()
                .unwrap_or_else(|| tool.definition().to_json_schema());
            for (name, property) in schema["properties"].as_object().unwrap() {
                if property["type"] == "array" {
                    assert!(property.get("items").is_some(), "{name} has no items");
                }
            }
        }
    }

    /// The scan gives the text that the regular expressions gave before (#1657).
    /// A tag starts only at `<` and a letter, `/`, `!` or `?` (#1712). The parts
    /// have no quote and no comment, so a tag ends at the first `>`.
    #[test]
    fn the_html_scan_agrees_with_regular_expressions() {
        let re = |p: &str| regex::Regex::new(p).unwrap();
        let script = re(r"(?is)<script[^>]*>.*?</script>");
        let style = re(r"(?is)<style[^>]*>.*?</style>");
        let (tag, space) = (re(r"<[A-Za-z/!?][^>]*>"), re(r"\s+"));
        let parts = [
            "<script>",
            "</script>",
            "<SCRIPT src=x>",
            "<style",
            "</Style>",
            "<style>",
            "<",
            ">",
            "<>",
            "<p>",
            "</p>",
            " ",
            "\n",
            "\u{a0}",
            "&lt;",
            "&nbsp;",
            "text",
            "\u{4e2d}",
        ];
        let mut seed = 7u64;
        for _ in 0..20_000 {
            let mut html = String::new();
            for _ in 0..12 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                html.push_str(parts[(seed >> 33) as usize % parts.len()]);
            }
            let text = script.replace_all(&html, "");
            let text = style.replace_all(&text, "");
            let text = tag.replace_all(&text, " ");
            let text = space.replace_all(&text, " ");
            let want = html_escape::decode_html_entities(&text).trim().to_string();
            assert_eq!(extract_text_from_html(&html), want, "{html:?}");
        }
    }

    /// Tags with no end take linear time. Before, the time grew with the square (#1657).
    #[test]
    fn tags_with_no_end_take_linear_time() {
        let start = std::time::Instant::now();
        for unit in ["<", "<script", "<script>", "<style>", "<>", "<p>"] {
            extract_text_from_html(&unit.repeat((1 << 20) / unit.len()));
        }
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
    }

    /// Visible text with `<` and `>` stays. A tag starts only at `<` and a
    /// letter, `/`, `!` or `?`; a quoted attribute value and a comment are one
    /// unit each, also with a `>` inside (#1712).
    #[test]
    fn visible_text_with_angle_brackets_stays() {
        for (html, want) in [
            (
                "<html><body><p>Use it if x < 10 and y > 3, then stop.</p><a title=\"a > b\">link</a><!-- old: <p> x --> end</body></html>",
                "Use it if x < 10 and y > 3, then stop. link end",
            ),
            ("a < b > c", "a < b > c"),
            ("1 <2> 3", "1 <2> 3"),
            ("a <= b >= c", "a <= b >= c"),
            ("a<-b->c", "a<-b->c"),
            ("<<p>x", "< x"),
            ("a <> b", "a <> b"),
            ("<a title='x > y'>t</a>", "t"),
            ("<a title = \"x > y\" b='>' c=d>t</a>", "t"),
            ("<a title=don't>t</a> and 'more'", "t and 'more'"),
            ("<a b\"c>t</a>", "t"),
            ("<a =\">\">t\"", "\">t\""),
            ("<a b=\"1\"c=\"2>\">t", "t"),
            ("<a b='1'/>t", "t"),
            ("<img src=x/>t", "t"),
            ("<a b=>t", "t"),
            ("x<!-- a > b -- c -->y", "x y"),
            ("x<!-- a --!>y", "x y"),
            ("x<!-->y", "x y"),
            ("x<!--->y", "x y"),
            ("x<!DOCTYPE html>y", "x y"),
            ("x<?xml version=\"1.0\"?>y", "x y"),
            ("x</ p>y", "x y"),
            ("x</>y", "x y"),
            ("x</3>y", "x y"),
            ("a &lt; b", "a < b"),
            // A comment or a quoted value with no end hides the rest, as in a browser.
            ("x<!-- y > z", "x"),
            ("x<a title=\"y > z", "x"),
            ("x<a title='y > z", "x"),
            // A tag with no `>` stays as text, with the rest.
            ("x<p y", "x<p y"),
            ("x<a b='1' c", "x<a b='1' c"),
            ("x<!y", "x<!y"),
            ("x</p", "x</p"),
            ("x<a b=1 <c>y", "x y"),
        ] {
            assert_eq!(extract_text_from_html(html), want, "{html:?}");
        }
    }

    /// Long runs of tags, quotes and comments with no end take linear time (#1712).
    #[test]
    fn quotes_and_comments_with_no_end_take_linear_time() {
        let start = std::time::Instant::now();
        for unit in [
            "<a b=\"",
            "<a b='",
            "<a b=\"x\" ",
            "<!--",
            "<!-- -- ",
            "<!",
            "<?",
            "</",
            "< ",
            "x < 1 ",
            "<a ",
            "<a b=",
            "<a b=\"x>",
        ] {
            let html = unit.repeat((1 << 20) / unit.len());
            extract_text_from_html(&html);
            extract_text_from_html(&format!("{html}>"));
            extract_text_from_html(&format!("<p>{html}\"'-->"));
        }
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
    }

    #[tokio::test]
    async fn test_ask_user_tool() {
        let tool = AskUserTool::new();
        let result = tool
            .execute(serde_json::json!({
                "question": "What is the project scope?",
                "context": "I need to understand the requirements"
            }))
            .await
            .unwrap();

        assert_eq!(result["status"], "pending");
        assert_eq!(result["type"], "user_input_required");
        assert_eq!(result["question"], "What is the project scope?");
    }

    #[tokio::test]
    async fn test_take_note_tool() {
        let session = Arc::new(RwLock::new(SessionState::new("test")));
        let tool = TakeNoteTool::new(session.clone());

        let result = tool
            .execute(serde_json::json!({
                "content": "Important requirement found",
                "category": "requirement"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert_eq!(result["total_notes"], 1);

        let session = session.read().await;
        assert_eq!(session.notes.len(), 1);
        assert_eq!(session.notes[0].content, "Important requirement found");
    }

    #[tokio::test]
    async fn test_record_finding_tool() {
        let session = Arc::new(RwLock::new(SessionState::new("test")));
        let tool = RecordFindingTool::new(session.clone());

        let result = tool
            .execute(serde_json::json!({
                "title": "Security Gap",
                "description": "Authentication is missing",
                "severity": "high",
                "sources": ["code review", "design doc"]
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert_eq!(result["total_findings"], 1);

        let session = session.read().await;
        assert_eq!(session.findings.len(), 1);
        assert_eq!(session.findings[0].title, "Security Gap");
        assert_eq!(session.findings[0].severity, FindingSeverity::High);
        assert_eq!(session.findings[0].sources.len(), 2);
    }

    #[tokio::test]
    async fn test_record_finding_invalid_severity() {
        let session = Arc::new(RwLock::new(SessionState::new("test")));
        let tool = RecordFindingTool::new(session);

        let result = tool
            .execute(serde_json::json!({
                "title": "Test",
                "description": "Test",
                "severity": "invalid"
            }))
            .await;

        assert!(result.is_err());
    }

    #[test]
    fn test_extract_text_from_html() {
        let html = r#"
            <html>
            <head>
                <script>var x = 1;</script>
                <style>body { color: red; }</style>
            </head>
            <body>
                <h1>Hello World</h1>
                <p>This is a &amp; test.</p>
            </body>
            </html>
        "#;

        let text = extract_text_from_html(html);
        assert!(text.contains("Hello World"));
        assert!(text.contains("This is a & test"));
        assert!(!text.contains("var x = 1"));
        assert!(!text.contains("color: red"));
    }

    #[test]
    fn test_parse_duckduckgo_results() {
        let html = r#"
            <a class="result__a" href="https://example.com">Example Title</a>
            <a class="result__snippet">This is the snippet text</a>
        "#;

        let results = parse_duckduckgo_results(html, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["url"], "https://example.com");
        assert_eq!(results[0]["title"], "Example Title");
    }
}

#[cfg(test)]
mod web_fetch_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Serve every connection with `response`; return the port and the count.
    fn serve(response: String) -> (u16, Arc<AtomicUsize>) {
        serve_bytes(response.into_bytes())
    }

    fn serve_bytes(response: Vec<u8>) -> (u16, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let count = Arc::new(AtomicUsize::new(0));
        let seen = count.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                seen.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(&response);
            }
        });
        (port, count)
    }

    fn allow_loopback() -> Arc<SecurityPolicy> {
        Arc::new(
            SecurityPolicy::builder()
                .with_allowed_hosts(vec!["127.0.0.1".into()])
                .allow_private_addresses(true)
                .build(),
        )
    }

    #[tokio::test]
    async fn web_fetch_refuses_loopback_unless_the_policy_allows_private_addresses() {
        let (port, count) =
            serve("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".into());
        let policy = Arc::new(
            SecurityPolicy::builder()
                .with_allowed_hosts(vec!["127.0.0.1".into(), "localhost".into()])
                .build(),
        );
        let tool = WebFetchTool::new().unwrap().with_policy(policy);

        // An IP literal is refused by `check_url`.
        let err = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await
            .unwrap_err();
        assert!(
            matches!(&err, AgentError::SecurityViolation(m) if m == "address not allowed: 127.0.0.1"),
            "{err:?}"
        );

        // A name that resolves to loopback is refused when the client connects.
        let err = tool
            .execute(serde_json::json!({ "url": format!("http://localhost:{port}/") }))
            .await
            .unwrap_err();
        assert!(
            matches!(&err, AgentError::HttpError(m) if m.starts_with("Fetch request failed")),
            "{err:?}"
        );
        assert_eq!(count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn web_fetch_default_policy_refuses_and_sends_no_request() {
        let (port, count) =
            serve("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".into());
        let tool = WebFetchTool::new().unwrap();
        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await;

        assert!(matches!(result, Err(AgentError::SecurityViolation(_))));
        assert_eq!(count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn web_fetch_allowed_host_returns_body() {
        let (port, _count) = serve(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello"
                .into(),
        );
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());
        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await
            .unwrap();

        assert_eq!(result["content"], "hello");
        assert_eq!(result["status"], 200);
        assert_eq!(result["truncated"], false);
    }

    #[tokio::test]
    async fn web_fetch_does_not_follow_redirect_to_disallowed_host() {
        let (port_b, count_b) = serve(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello"
                .into(),
        );
        let (port_a, count_a) = serve(format!(
            "HTTP/1.1 302 Found\r\nLocation: http://localhost:{port_b}/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        ));
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());
        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port_a}/") }))
            .await
            .unwrap();

        assert_eq!(result["status"], 302);
        assert!(result["redirect_to"]
            .as_str()
            .unwrap()
            .contains(&port_b.to_string()));
        assert_eq!(count_b.load(Ordering::SeqCst), 0);
        assert_eq!(count_a.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn web_fetch_follows_allowed_redirect() {
        let (port_b, count_b) = serve(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello"
                .into(),
        );
        let (port_a, _count_a) = serve(format!(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{port_b}/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        ));
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());
        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port_a}/") }))
            .await
            .unwrap();

        assert_eq!(result["content"], "hello");
        assert_eq!(count_b.load(Ordering::SeqCst), 1);
    }

    /// A page that is not UTF-8 gives its text, and an image gives an error (#1688).
    #[tokio::test]
    async fn web_fetch_decodes_the_page() {
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());
        let fetch = |media_type: &str, body: &[u8]| {
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {media_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let (port, _count) = serve_bytes([head.as_bytes(), body].concat());
            tool.execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
        };
        let page = b"<p>\xa4\xa4\xa4\xe5</p>";
        let result = fetch("Text/HTML; charset=big5", page).await.unwrap();
        assert_eq!(result["content"], "中文");
        assert_eq!(result["charset"], "Big5");
        assert_eq!(result["has_replacement_characters"], false);
        let result = fetch("text/plain", b"caf\xe9").await.unwrap();
        assert_eq!(result["content"], "caf\u{fffd}");
        assert_eq!(result["has_replacement_characters"], true);
        let error = fetch("image/png", b"\x89PNG").await.unwrap_err();
        let error = error.to_string();
        assert!(
            error.contains("not text") && error.contains("image/png"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn web_fetch_truncates_on_char_boundary() {
        let body = "é".repeat(10);
        let (port, _count) = serve(format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        ));
        let policy = Arc::new(
            SecurityPolicy::builder()
                .with_allowed_hosts(vec!["127.0.0.1".into()])
                .allow_private_addresses(true)
                .with_max_fetch_bytes(5)
                .build(),
        );
        let tool = WebFetchTool::new().unwrap().with_policy(policy);
        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await
            .unwrap();

        assert_eq!(result["truncated"], true);
        assert_eq!(result["content"], "éé... [truncated]");
        assert_eq!(result["length"], "éé... [truncated]".len());
    }
}

#[cfg(test)]
mod coverage_web_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const SEARCH_BODY: &str = r#"<a class="result__a" href="https://a.example/1">Alpha &amp; One</a><a class="result__snippet" href="x">Snip one</a><a class="result__a" href="https://b.example/2">Beta</a>"#;

    /// Serve every connection with `response`; return the port and the count.
    fn serve(response: String) -> (u16, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let count = Arc::new(AtomicUsize::new(0));
        let seen = count.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                seen.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        (port, count)
    }

    fn allow_loopback() -> Arc<SecurityPolicy> {
        Arc::new(
            SecurityPolicy::builder()
                .with_allowed_hosts(vec!["127.0.0.1".into()])
                .allow_private_addresses(true)
                .build(),
        )
    }

    fn http_ok(content_type: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    #[tokio::test]
    async fn web_search_metadata() {
        let tool = WebSearchTool::new().unwrap();
        assert_eq!(tool.name(), "web_search");
        assert_eq!(
            tool.description(),
            "Search the web for information. Returns a list of relevant results."
        );
        assert!(tool.is_idempotent());
        let params = tool.parameters();
        assert_eq!(
            params.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
            ["query", "max_results"]
        );
        assert_eq!(
            params.iter().map(|p| p.required).collect::<Vec<_>>(),
            [true, false]
        );
        assert_eq!(WebSearchTool::default().max_results, 10);
        assert_eq!(
            WebSearchTool::new()
                .unwrap()
                .with_max_results(1)
                .max_results,
            1
        );
        assert_eq!(
            WebSearchTool::new().unwrap().search_url,
            "https://html.duckduckgo.com/html/"
        );
    }

    #[tokio::test]
    async fn web_search_returns_parsed_results() {
        let (port, count) = serve(http_ok("text/html", SEARCH_BODY));
        let mut tool = WebSearchTool::new().unwrap();
        tool.search_url = format!("http://127.0.0.1:{port}/");

        let result = tool
            .execute(serde_json::json!({ "query": "rust lang" }))
            .await
            .unwrap();

        assert_eq!(result["query"], "rust lang");
        assert_eq!(result["count"], 2);
        assert_eq!(
            result["results"][0],
            serde_json::json!({
                "title": "Alpha & One",
                "url": "https://a.example/1",
                "snippet": "Snip one"
            })
        );
        assert_eq!(result["results"][1]["snippet"], "");
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn web_search_max_results_argument_wins() {
        let (port, _count) = serve(http_ok("text/html", SEARCH_BODY));
        let mut tool = WebSearchTool::new().unwrap();
        tool.search_url = format!("http://127.0.0.1:{port}/");

        let result = tool
            .execute(serde_json::json!({ "query": "q", "max_results": 1 }))
            .await
            .unwrap();

        assert_eq!(result["count"], 1);
    }

    #[tokio::test]
    async fn web_search_builder_maximum_caps_the_argument() {
        let (port, _count) = serve(http_ok("text/html", SEARCH_BODY));
        let mut tool = WebSearchTool::new().unwrap().with_max_results(1);
        tool.search_url = format!("http://127.0.0.1:{port}/");

        let result = tool
            .execute(serde_json::json!({ "query": "q", "max_results": 2 }))
            .await
            .unwrap();

        assert_eq!(result["count"], 1);
    }

    /// A page that is not a result page is an error, not zero results (#1637).
    #[tokio::test]
    async fn web_search_other_status_is_an_error() {
        for status in ["202 Accepted", "403 Forbidden", "500 Internal Server Error"] {
            let (port, _count) = serve(format!(
                "HTTP/1.1 {status}\r\nContent-Type: text/html\r\nContent-Length: 2\r\nConnection: close\r\n\r\nno"
            ));
            let mut tool = WebSearchTool::new().unwrap();
            tool.search_url = format!("http://127.0.0.1:{port}/");

            let result = tool.execute(serde_json::json!({ "query": "q" })).await;

            let code = &status[..3];
            assert!(
                matches!(&result, Err(AgentError::HttpError(m)) if m.contains(code)),
                "{status}: {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn web_search_result_page_without_results_gives_zero() {
        let (port, _count) = serve(http_ok("text/html", "<p>No results.</p>"));
        let mut tool = WebSearchTool::new().unwrap();
        tool.search_url = format!("http://127.0.0.1:{port}/");

        let result = tool
            .execute(serde_json::json!({ "query": "q" }))
            .await
            .unwrap();
        assert_eq!(result["count"], 0);
    }

    #[test]
    fn parse_title_with_inline_tags_is_kept() {
        let html = r#"<a class="result__a" href="https://a/1">The <b>Rust</b> &amp; C</a>"#;
        let results = parse_duckduckgo_results(html, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["title"], "The Rust & C");
    }

    #[test]
    fn parse_redirect_link_gives_the_target() {
        for (link, want) in [
            (
                "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fx%3Fb%3D1&amp;rut=ab",
                "https://a.example/x?b=1",
            ),
            (
                "https://html.duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2F",
                "https://a.example/",
            ),
            ("//duckduckgo.com/l/?q=1", "https://duckduckgo.com/l/?q=1"),
            (
                "https://b.example/l/?uddg=https%3A%2F%2Fa.example%2F",
                "https://b.example/l/?uddg=https%3A%2F%2Fa.example%2F",
            ),
            ("/local", "/local"),
        ] {
            let html = format!(r#"<a class="result__a" href="{link}">T</a>"#);
            let results = parse_duckduckgo_results(&html, 10);
            assert_eq!(results[0]["url"], want);
        }
    }

    #[tokio::test]
    async fn web_search_bad_arguments() {
        let tool = WebSearchTool::new().unwrap();
        assert!(tool.execute(serde_json::json!({})).await.is_err());
    }

    #[tokio::test]
    async fn web_search_http_error() {
        let mut tool = WebSearchTool::new().unwrap();
        tool.search_url = "http://127.0.0.1:1/".into();

        let result = tool.execute(serde_json::json!({ "query": "q" })).await;

        assert!(
            matches!(&result, Err(AgentError::HttpError(m)) if m.starts_with("Search request failed:")),
            "expected HttpError, got {result:?}"
        );
    }

    #[test]
    fn parse_empty_html_gives_no_results() {
        assert!(parse_duckduckgo_results("<p>nothing</p>", 10).is_empty());
    }

    #[test]
    fn parse_respects_max_results_zero() {
        assert!(parse_duckduckgo_results(SEARCH_BODY, 0).is_empty());
    }

    #[test]
    fn parse_missing_snippet_gives_empty_snippet() {
        let html = r#"<a class="result__a" href="https://c.example/3">Gamma</a>"#;
        let results = parse_duckduckgo_results(html, 10);
        assert_eq!(
            results,
            vec![serde_json::json!({
                "title": "Gamma",
                "url": "https://c.example/3",
                "snippet": ""
            })]
        );
    }

    #[test]
    fn parse_snippet_goes_to_its_own_result() {
        let html = r#"<a class="result__a" href="https://a/1">A</a><a class="result__a" href="https://b/2">B</a><a class="result__snippet" href="x">Snip B</a>"#;
        let results = parse_duckduckgo_results(html, 10);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["snippet"], "");
        assert_eq!(results[1]["snippet"], "Snip B");
    }

    #[test]
    fn parse_snippet_with_inline_tags_is_stripped() {
        let html = r#"<a class="result__a" href="https://a/1">A</a><a class="result__snippet" href="x">one <b>bold</b> &amp; two</a>"#;
        let results = parse_duckduckgo_results(html, 10);
        assert_eq!(results[0]["snippet"], "one bold & two");
    }

    #[test]
    fn parse_url_is_entity_decoded() {
        let html = r#"<a class="result__a" href="https://x/?a=1&amp;b=2">X</a>"#;
        let results = parse_duckduckgo_results(html, 10);
        assert_eq!(results[0]["url"], "https://x/?a=1&b=2");
    }

    #[tokio::test]
    async fn web_fetch_metadata() {
        let tool = WebFetchTool::default();
        assert_eq!(tool.name(), "web_fetch");
        assert_eq!(
            tool.description(),
            "Fetch content from a URL. Can extract text from HTML pages."
        );
        assert!(tool.is_idempotent());
        let params = tool.parameters();
        assert_eq!(
            params.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
            ["url", "extract_text"]
        );
        assert_eq!(
            params.iter().map(|p| p.required).collect::<Vec<_>>(),
            [true, false]
        );
    }

    #[tokio::test]
    async fn web_fetch_truncates_with_content_limit() {
        let (port, _count) = serve(http_ok("text/plain", "abcdef"));
        let tool = WebFetchTool::new()
            .unwrap()
            .with_policy(allow_loopback())
            .with_max_content_length(3);

        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await
            .unwrap();

        assert_eq!(result["truncated"], true);
        assert_eq!(result["content"], "abc... [truncated]");
    }

    #[tokio::test]
    async fn web_fetch_html_extracts_text() {
        let html = "<html><script>x</script><p>Hi &amp; bye</p></html>";
        let (port, _count) = serve(http_ok("text/html", html));
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());
        let url = format!("http://127.0.0.1:{port}/");

        let result = tool
            .execute(serde_json::json!({ "url": url.clone() }))
            .await
            .unwrap();
        assert_eq!(result["content"], "Hi & bye");
        assert_eq!(result["content_type"], "text/html");
        assert_eq!(result["status"], 200);

        let raw = tool
            .execute(serde_json::json!({ "url": url, "extract_text": false }))
            .await
            .unwrap();
        assert_eq!(raw["content"], html);
    }

    #[tokio::test]
    async fn web_fetch_redirect_without_location_returns_response() {
        let (port, _count) =
            serve("HTTP/1.1 302 Found\r\nContent-Length: 2\r\nConnection: close\r\n\r\nno".into());
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());

        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await
            .unwrap();

        assert_eq!(result["status"], 302);
        assert_eq!(result["content"], "no");
        assert!(result.get("redirect_to").is_none());
    }

    #[tokio::test]
    async fn web_fetch_too_many_redirects() {
        let (port, count) =
            serve("HTTP/1.1 302 Found\r\nLocation: /next\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".into());
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());

        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await
            .unwrap();

        assert_eq!(result["status"], 302);
        assert_eq!(result["content"], "");
        assert_eq!(result["length"], 0);
        assert_eq!(
            result["redirect_to"],
            format!("http://127.0.0.1:{port}/next")
        );
        assert_eq!(count.load(Ordering::SeqCst), MAX_REDIRECTS + 1);
    }

    #[tokio::test]
    async fn web_fetch_invalid_redirect_target() {
        let (port, _count) = serve(
            "HTTP/1.1 302 Found\r\nLocation: http://[::bad\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .into(),
        );
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());

        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await;

        assert!(
            matches!(&result, Err(AgentError::HttpError(m)) if m.starts_with("Invalid redirect target:")),
            "expected HttpError, got {result:?}"
        );
    }

    #[tokio::test]
    async fn web_fetch_connection_error() {
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());

        let result = tool
            .execute(serde_json::json!({ "url": "http://127.0.0.1:1/" }))
            .await;

        assert!(
            matches!(&result, Err(AgentError::HttpError(m)) if m.starts_with("Fetch request failed:")),
            "expected HttpError, got {result:?}"
        );
    }

    #[tokio::test]
    async fn web_fetch_bad_arguments() {
        let tool = WebFetchTool::new().unwrap();
        assert!(tool.execute(serde_json::json!({})).await.is_err());
    }

    /// Serve one fixed byte reply on every connection; return the port.
    fn serve_bytes(response: Vec<u8>) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(&response);
            }
        });
        port
    }

    fn latin1_reply(body: &[u8]) -> Vec<u8> {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        [head.as_bytes(), body].concat()
    }

    /// One bad byte does not lose the results of a search (#1688).
    #[tokio::test]
    async fn web_search_body_with_invalid_utf8_gives_the_results() {
        let body = b"<a class=\"result__a\" href=\"https://a.example/\">caf\xe9</a>";
        let port = serve_bytes(latin1_reply(body));
        let mut tool = WebSearchTool::new().unwrap();
        tool.search_url = format!("http://127.0.0.1:{port}/");

        let result = tool.execute(serde_json::json!({ "query": "q" })).await;

        let result = result.unwrap();
        assert_eq!(result["count"], 1);
        assert_eq!(result["results"][0]["title"], "caf\u{fffd}");
    }

    /// A page larger than the client buffer limit gives a cut body, not an
    /// error (#716).
    #[tokio::test]
    async fn web_fetch_page_larger_than_the_buffer_limit_is_truncated() {
        let len = 17 * 1024 * 1024;
        let mut reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
        )
        .into_bytes();
        reply.extend(std::iter::repeat_n(b'a', len));
        let port = serve_bytes(reply);
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());

        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await
            .unwrap();

        assert_eq!(result["truncated"], true);
        let content = result["content"].as_str().unwrap();
        assert!(content.starts_with(&"a".repeat(100_000)));
        assert!(content.ends_with("... [truncated]"));
    }

    /// A body with exactly the limit is not marked as cut (#716).
    #[tokio::test]
    async fn web_fetch_body_of_exactly_the_limit_is_not_truncated() {
        let (port, _count) = serve(http_ok("text/plain", "abc"));
        let tool = WebFetchTool::new()
            .unwrap()
            .with_policy(allow_loopback())
            .with_max_content_length(3);

        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await
            .unwrap();

        assert_eq!(result["truncated"], false);
        assert_eq!(result["content"], "abc");
    }

    /// Bytes that are not UTF-8 are marked in the result (#1688).
    #[tokio::test]
    async fn web_fetch_body_with_invalid_utf8_is_marked() {
        let port = serve_bytes(latin1_reply(b"<p>caf\xe9</p>"));
        let tool = WebFetchTool::new().unwrap().with_policy(allow_loopback());

        let result = tool
            .execute(serde_json::json!({ "url": format!("http://127.0.0.1:{port}/") }))
            .await
            .unwrap();

        assert_eq!(result["content"], "caf\u{fffd}");
        assert_eq!(result["charset"], "UTF-8");
        assert_eq!(result["has_replacement_characters"], true);
    }

    #[test]
    fn extract_text_strips_script_style_and_tags() {
        let html = "<style>p{}</style><div>a</div>\n\n<span>  b </span><script>y</script>";
        assert_eq!(extract_text_from_html(html), "a b");
    }
}

#[cfg(test)]
mod coverage_assistant_tests {
    use super::*;
    use crate::integrations::{PlatformIntegration, PostedComment};
    use crate::storage::SessionStatus;

    struct MockIntegration {
        fail: bool,
    }

    #[async_trait]
    impl PlatformIntegration for MockIntegration {
        fn name(&self) -> &str {
            "mock"
        }

        async fn get_issue(&self, _id: &str) -> AgentResult<crate::integrations::Issue> {
            Err(AgentError::NotSupported("unused".into()))
        }

        async fn list_issues(
            &self,
            _filter: &crate::integrations::IssueFilter,
        ) -> AgentResult<Vec<crate::integrations::IssueSummary>> {
            Err(AgentError::NotSupported("unused".into()))
        }

        async fn get_comments(
            &self,
            _issue_id: &str,
        ) -> AgentResult<Vec<crate::integrations::IssueComment>> {
            Err(AgentError::NotSupported("unused".into()))
        }

        async fn post_comment(&self, _issue_id: &str, _body: &str) -> AgentResult<PostedComment> {
            if self.fail {
                Err(AgentError::PlatformError("post failed".into()))
            } else {
                Ok(PostedComment {
                    id: "c1".into(),
                    url: "http://127.0.0.1/c1".into(),
                })
            }
        }

        fn into_tools(self: Box<Self>) -> Vec<Box<dyn Tool>> {
            Vec::new()
        }
    }

    #[tokio::test]
    async fn mock_read_methods_are_not_supported() {
        let mock = MockIntegration { fail: false };
        let r = mock.get_issue("1").await;
        assert!(matches!(r, Err(AgentError::NotSupported(_))), "{r:?}");
        let r = mock
            .list_issues(&crate::integrations::IssueFilter::new())
            .await;
        assert!(matches!(r, Err(AgentError::NotSupported(_))), "{r:?}");
        let r = mock.get_comments("1").await;
        assert!(matches!(r, Err(AgentError::NotSupported(_))), "{r:?}");
        assert!(Box::new(mock).into_tools().is_empty());
    }

    fn names(tool: &dyn Tool) -> Vec<String> {
        tool.parameters().iter().map(|p| p.name.clone()).collect()
    }

    fn required(tool: &dyn Tool) -> Vec<String> {
        tool.parameters()
            .iter()
            .filter(|p| p.required)
            .map(|p| p.name.clone())
            .collect()
    }

    fn s(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    fn new_session() -> Arc<RwLock<SessionState>> {
        Arc::new(RwLock::new(SessionState::new("test")))
    }

    #[tokio::test]
    #[allow(clippy::default_constructed_unit_structs)] // Calls Default on purpose: the impl must run for coverage
    async fn ask_user_metadata_and_optional_fields() {
        let tool = AskUserTool::default();
        assert_eq!(tool.name(), "ask_user");
        assert_eq!(
            tool.description(),
            "Ask the user a question. Use this when you need clarification or additional information."
        );
        assert_eq!(names(&tool), s(&["question", "context", "options"]));
        assert_eq!(required(&tool), s(&["question"]));

        let result = tool
            .execute(serde_json::json!({"question": "Q", "options": ["a", "b"]}))
            .await
            .unwrap();
        assert_eq!(result["status"], "pending");
        assert_eq!(result["type"], "user_input_required");
        assert_eq!(result["question"], "Q");
        assert!(result["context"].is_null());
        assert_eq!(result["options"], serde_json::json!(["a", "b"]));

        let err = tool.execute(serde_json::json!({})).await.unwrap_err();
        assert!(matches!(err, AgentError::SerializationError(_)));
    }

    #[tokio::test]
    async fn take_note_metadata_and_no_category() {
        let session = new_session();
        let tool = TakeNoteTool::new(session.clone());
        assert_eq!(tool.name(), "take_note");
        assert_eq!(
            tool.description(),
            "Record a note or observation during analysis. Notes are saved to the session."
        );
        assert_eq!(names(&tool), s(&["content", "category"]));
        assert_eq!(required(&tool), s(&["content"]));

        let first = tool
            .execute(serde_json::json!({"content": "one", "category": "risk"}))
            .await
            .unwrap();
        assert_eq!(first["total_notes"], 1);

        let second = tool
            .execute(serde_json::json!({"content": "two"}))
            .await
            .unwrap();
        assert_eq!(second["success"], true);
        assert_eq!(second["content"], "two");
        assert!(second["category"].is_null());
        assert_eq!(second["total_notes"], 2);

        {
            let state = session.read().await;
            assert_eq!(state.notes.len(), 2);
            assert_eq!(state.notes[0].category, Some("risk".to_string()));
            assert_eq!(state.notes[1].category, None);
        }

        let err = tool
            .execute(serde_json::json!({"category": "x"}))
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::SerializationError(_)));
    }

    #[test]
    fn record_finding_metadata() {
        let tool = RecordFindingTool::new(new_session());
        assert_eq!(tool.name(), "record_finding");
        assert_eq!(
            tool.description(),
            "Record a finding or conclusion from the analysis."
        );
        assert_eq!(
            names(&tool),
            s(&["title", "description", "severity", "sources"])
        );
        assert_eq!(required(&tool), s(&["title", "description", "severity"]));
    }

    #[tokio::test]
    async fn record_finding_each_severity() {
        let cases = [
            ("info", FindingSeverity::Info),
            ("LOW", FindingSeverity::Low),
            ("Medium", FindingSeverity::Medium),
            ("high", FindingSeverity::High),
            ("critical", FindingSeverity::Critical),
        ];
        let session = new_session();
        let tool = RecordFindingTool::new(session.clone());
        for (i, (input, _)) in cases.iter().enumerate() {
            let result = tool
                .execute(serde_json::json!({"title": "T", "description": "D", "severity": input}))
                .await
                .unwrap();
            assert_eq!(result["success"], true);
            assert_eq!(result["severity"], *input);
            assert_eq!(result["title"], "T");
            assert_eq!(result["total_findings"], i + 1);
        }

        let state = session.read().await;
        for (i, (_, expected)) in cases.iter().enumerate() {
            assert_eq!(state.findings[i].severity, *expected);
        }
    }

    #[tokio::test]
    async fn record_finding_invalid_severity_exact_error() {
        let session = new_session();
        let tool = RecordFindingTool::new(session.clone());
        let err = tool
            .execute(serde_json::json!({"title": "T", "description": "D", "severity": "nope"}))
            .await
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "Invalid arguments: Invalid severity: nope. Must be one of: info, low, medium, high, critical"
        );
        assert!(session.read().await.findings.is_empty());
    }

    #[tokio::test]
    async fn record_finding_with_and_without_sources() {
        let session = new_session();
        let tool = RecordFindingTool::new(session.clone());
        tool.execute(serde_json::json!({
            "title": "A", "description": "D", "severity": "low", "sources": ["a", "b"]
        }))
        .await
        .unwrap();
        tool.execute(serde_json::json!({"title": "B", "description": "D", "severity": "low"}))
            .await
            .unwrap();
        let err = tool
            .execute(serde_json::json!({"title": "T"}))
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::SerializationError(_)));

        let state = session.read().await;
        assert_eq!(state.findings.len(), 2);
        assert_eq!(state.findings[0].sources, s(&["a", "b"]));
        assert_eq!(state.findings[1].sources.len(), 0);
    }

    #[test]
    fn post_comment_metadata() {
        let tool = PostCommentTool::new(Arc::new(MockIntegration { fail: false }), new_session());
        assert_eq!(tool.name(), "post_comment");
        assert_eq!(
            tool.description(),
            "Post a clarification question to an issue with checkbox options. The agent will pause until the user responds."
        );
        assert_eq!(
            names(&tool),
            s(&["issue_id", "question", "options", "multi_select"])
        );
        assert_eq!(required(&tool), s(&["issue_id", "question"]));
    }

    #[tokio::test]
    async fn post_comment_with_options_pauses_session() {
        let session = new_session();
        let tool = PostCommentTool::new(Arc::new(MockIntegration { fail: false }), session.clone());
        let result = tool
            .execute(serde_json::json!({
                "issue_id": "7",
                "question": "Which DB?",
                "options": [{"label": "Pg", "recommended": true}, {"label": "My"}],
                "multi_select": true
            }))
            .await
            .unwrap();
        assert_eq!(result["status"], "user_input_required");
        assert_eq!(result["type"], "clarification_posted");
        assert_eq!(result["platform"], "mock");
        assert_eq!(result["issue_id"], "7");
        assert_eq!(result["comment_id"], "c1");
        assert_eq!(result["comment_url"], "http://127.0.0.1/c1");
        assert_eq!(result["question"], "Which DB?");
        assert_eq!(result["multi_select"], true);
        assert_eq!(result["options"].as_array().unwrap().len(), 2);

        let state = session.read().await;
        assert_eq!(state.status, SessionStatus::Paused);
        let p = state.pending_clarification.as_ref().unwrap();
        assert_eq!(p.platform, "mock");
        assert_eq!(p.issue_id, "7");
        assert_eq!(p.comment_id, "c1");
        assert_eq!(p.question, "Which DB?");
        assert!(p.multi_select);
        assert_eq!(p.options.len(), 2);
        assert_eq!(p.options[0].label, "Pg");
        assert!(p.options[0].recommended);
        assert_eq!(p.options[1].label, "My");
        assert!(!p.options[1].recommended);
    }

    #[tokio::test]
    async fn post_comment_without_options_defaults() {
        let session = new_session();
        let tool = PostCommentTool::new(Arc::new(MockIntegration { fail: false }), session.clone());
        let result = tool
            .execute(serde_json::json!({"issue_id": "8", "question": "Q"}))
            .await
            .unwrap();
        assert_eq!(result["multi_select"], false);
        assert!(result["options"].is_null());

        let state = session.read().await;
        assert_eq!(state.status, SessionStatus::Paused);
        let p = state.pending_clarification.as_ref().unwrap();
        assert!(p.options.is_empty());
        assert!(!p.multi_select);
    }

    #[tokio::test]
    async fn post_comment_platform_error_leaves_session_active() {
        let session = new_session();
        let tool = PostCommentTool::new(Arc::new(MockIntegration { fail: true }), session.clone());
        let err = tool
            .execute(serde_json::json!({"issue_id": "9", "question": "Q"}))
            .await
            .unwrap_err();
        assert!(
            matches!(&err, AgentError::PlatformError(m) if m == "post failed"),
            "unexpected error: {err:?}"
        );

        let state = session.read().await;
        assert!(state.pending_clarification.is_none());
        assert_eq!(state.status, SessionStatus::Active);
    }

    #[tokio::test]
    async fn post_comment_bad_arguments() {
        let tool = PostCommentTool::new(Arc::new(MockIntegration { fail: false }), new_session());
        let err = tool
            .execute(serde_json::json!({"issue_id": "1"}))
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::SerializationError(_)));
    }

    #[test]
    fn extract_text_strips_tags_and_collapses_space() {
        assert_eq!(
            extract_text_from_html("<div>a</div>\n\n<span>  b </span>"),
            "a b"
        );
        assert_eq!(
            extract_text_from_html("<p>x &amp; y</p><script>z</script><style>w</style>"),
            "x & y"
        );
    }
}
