//! Base URL check for the LLM providers: the API key must not travel over plain http
//! to a remote host.

use crate::error::{AgentError, AgentResult};
use kit_http::client::{HttpClient, HttpClientConfig};

/// The HTTP client of an integration or a sync adapter that sends a token in
/// each request (#595). It checks `base_url` with [`check_base_url`] when one
/// is given, and it does not follow redirects, so a redirect to another host
/// does not get the token.
pub(crate) fn token_client(base_url: Option<&str>) -> AgentResult<HttpClient> {
    if let Some(base_url) = base_url {
        check_base_url(base_url)?;
    }
    let config = HttpClientConfig::new().follow_redirects(false);
    HttpClient::new(config).map_err(|e| AgentError::ConfigError(format!("HTTP client: {e}")))
}

/// Accept `https` for any host. Accept `http` only for a loopback host
/// (`localhost`, `127.0.0.1`, `::1`). Refuse every other scheme and every bad URL.
///
/// The error text holds only the scheme and the host. It never holds the whole URL
/// (it may carry credentials) and never the API key.
pub(crate) fn check_base_url(base_url: &str) -> AgentResult<()> {
    let url = url::Url::parse(base_url)
        .map_err(|e| AgentError::ConfigError(format!("invalid base URL: {e}")))?;

    let scheme = url.scheme();
    let host = url.host_str().unwrap_or("");

    match scheme {
        "https" => Ok(()),
        "http" if is_loopback(&url) => Ok(()),
        _ => Err(AgentError::ConfigError(format!(
            "base URL must use https (http is allowed only for localhost, 127.0.0.1 and ::1): scheme={scheme}, host={host}"
        ))),
    }
}

fn is_loopback(url: &url::Url) -> bool {
    match url.host() {
        Some(url::Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each client that sends a token refuses a plain `http` base URL to a
    /// remote host, and takes `https` (#595).
    #[test]
    fn each_token_client_refuses_plain_http_to_a_remote_host() {
        use crate::{
            ConfluenceSyncAdapter, GitLabIntegration, GitLabSyncAdapter, JiraIntegration,
            JiraSyncAdapter,
        };
        let refused = |r: AgentResult<()>| matches!(r, Err(AgentError::ConfigError(_)));
        for (base, want_refused) in [("http://example.com", true), ("https://example.com", false)] {
            let results = [
                GitLabIntegration::new("t", base, "p").map(|_| ()),
                JiraIntegration::new(base, "e", "t", None).map(|_| ()),
                GitLabSyncAdapter::new("t", base, "p").map(|_| ()),
                JiraSyncAdapter::new(base, "e", "t", "P", "Task").map(|_| ()),
                ConfluenceSyncAdapter::new(base, "e", "t", "S").map(|_| ()),
            ];
            for (i, result) in results.into_iter().enumerate() {
                assert_eq!(refused(result), want_refused, "client {i}, {base}");
            }
        }
        assert!(token_client(None).is_ok());
    }

    /// A redirect is not followed, so the token does not reach the host that
    /// the `Location` header names (#595).
    #[tokio::test]
    async fn token_client_does_not_follow_a_redirect() {
        use std::io::{Read, Write};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        fn serve(response: String) -> (u16, Arc<AtomicUsize>) {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let count = Arc::new(AtomicUsize::new(0));
            let seen = count.clone();
            std::thread::spawn(move || {
                for mut stream in listener.incoming().flatten() {
                    seen.fetch_add(1, Ordering::SeqCst);
                    let _ = stream.read(&mut [0u8; 4096]);
                    let _ = stream.write_all(response.as_bytes());
                }
            });
            (port, count)
        }

        let (other, other_count) =
            serve("HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".into());
        let (first, first_count) = serve(format!(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{other}/x\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        ));
        let base = format!("http://127.0.0.1:{first}");
        let client = token_client(Some(&base)).unwrap();
        let request = kit_http::client::RequestBuilder::new(
            kit_http::client::HttpMethod::Get,
            format!("{base}/api"),
        )
        .header("PRIVATE-TOKEN", "secret");
        let response = client.execute_builder(request).await.unwrap();

        assert_eq!(response.status_code, 302);
        assert_eq!(first_count.load(Ordering::SeqCst), 1);
        assert_eq!(other_count.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn is_loopback_checks_each_host_kind() {
        let loopback = |s: &str| is_loopback(&url::Url::parse(s).unwrap());
        assert!(loopback("http://LocalHost:1"));
        assert!(!loopback("http://example.com"));
        assert!(loopback("http://127.0.0.1"));
        assert!(!loopback("http://10.0.0.1"));
        assert!(loopback("http://[::1]"));
        assert!(!loopback("http://[2001:db8::1]"));
        // A URL without a host is not a loopback URL.
        assert!(!loopback("unix:/run/x.sock"));
    }
}
