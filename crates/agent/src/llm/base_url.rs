//! Base URL check for the LLM providers: the API key must not travel over plain http
//! to a remote host.

use crate::error::{AgentError, AgentResult};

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
