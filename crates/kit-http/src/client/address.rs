//! Refuse loopback, private, link-local and other non-public addresses (#607).
//!
//! [`HttpClientConfig::block_private_addresses`](crate::client::HttpClientConfig::block_private_addresses)
//! uses a resolver that drops these addresses for host names, and [`is_blocked_address`] for IP
//! literals, so the check runs on the address that the connection uses.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use reqwest::dns::{Addrs, Name, Resolve, Resolving};

/// True when `ip` is not a public unicast address: unspecified, loopback,
/// private (RFC 1918, IPv6 unique local), link-local, shared (RFC 6598),
/// broadcast or multicast. An IPv4-mapped or IPv4-compatible IPv6 address is
/// checked as its IPv4 address.
///
/// # Examples
///
/// ```
/// use kit_http::client::is_blocked_address;
///
/// assert!(is_blocked_address("127.0.0.1".parse().unwrap()));
/// assert!(is_blocked_address("::ffff:10.0.0.1".parse().unwrap()));
/// assert!(!is_blocked_address("93.184.216.34".parse().unwrap()));
/// ```
pub fn is_blocked_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_v4(v4),
        IpAddr::V6(v6) => is_blocked_v6(v6),
    }
}

fn is_blocked_v4(ip: Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_multicast()
        // 0.0.0.0/8: "this network".
        || a == 0
        // 100.64.0.0/10: shared address space (RFC 6598).
        || (a == 100 && (b & 0xc0) == 64)
}

fn is_blocked_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4() {
        // `to_ipv4` maps both `::ffff:a.b.c.d` and `::a.b.c.d`. It also maps
        // `::1` to 0.0.0.1, which is blocked as "this network".
        return is_blocked_v4(v4);
    }
    let first = ip.segments()[0];
    ip.is_multicast()
        // fc00::/7: unique local.
        || (first & 0xfe00) == 0xfc00
        // fe80::/10: link-local.
        || (first & 0xffc0) == 0xfe80
}

/// The host of `url` when it is an IP literal, with IPv6 brackets removed.
pub(crate) fn literal_address(url: &reqwest::Url) -> Option<IpAddr> {
    let host = url.host_str()?;
    let host = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    host.parse().ok()
}

/// A [`Resolve`] that uses the system resolver and keeps only the addresses
/// that [`is_blocked_address`] allows. A name with no allowed address fails.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PublicOnlyResolver;

impl Resolve for PublicOnlyResolver {
    fn resolve(&self, name: Name) -> Resolving {
        Box::pin(async move {
            let host = name.as_str().to_string();
            let found = tokio::net::lookup_host((host.as_str(), 0)).await?;
            let allowed = public_only(&host, found)?;
            Ok(Box::new(allowed.into_iter()) as Addrs)
        })
    }
}

/// Keep the public addresses. Fails when none is left.
fn public_only(
    host: &str,
    found: impl Iterator<Item = SocketAddr>,
) -> Result<Vec<SocketAddr>, Box<dyn std::error::Error + Send + Sync>> {
    let allowed: Vec<SocketAddr> = found.filter(|a| !is_blocked_address(a.ip())).collect();
    if allowed.is_empty() {
        return Err(format!("address not allowed: {host} has no public address").into());
    }
    Ok(allowed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocked(text: &str) -> bool {
        is_blocked_address(text.parse().unwrap())
    }

    #[test]
    fn non_public_ipv4_addresses_are_blocked() {
        for ip in [
            "0.0.0.0",
            "0.1.2.3",
            "127.0.0.1",
            "127.255.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "100.127.255.255",
            "255.255.255.255",
            "224.0.0.1",
        ] {
            assert!(blocked(ip), "{ip}");
        }
    }

    #[test]
    fn public_ipv4_addresses_are_allowed() {
        for ip in [
            "8.8.8.8",
            "93.184.216.34",
            "172.32.0.1",
            "100.128.0.1",
            "1.1.1.1",
        ] {
            assert!(!blocked(ip), "{ip}");
        }
    }

    #[test]
    fn non_public_ipv6_addresses_are_blocked() {
        for ip in [
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:192.168.0.1",
            "::10.0.0.1",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "febf::1",
            "ff02::1",
        ] {
            assert!(blocked(ip), "{ip}");
        }
    }

    #[test]
    fn public_ipv6_addresses_are_allowed() {
        for ip in ["2001:4860:4860::8888", "2606:4700::1111", "::ffff:8.8.8.8"] {
            assert!(!blocked(ip), "{ip}");
        }
    }

    #[test]
    fn literal_address_reads_ip_hosts_only() {
        let url = |s: &str| reqwest::Url::parse(s).unwrap();
        assert_eq!(
            literal_address(&url("http://127.0.0.1:8080/x")),
            Some("127.0.0.1".parse().unwrap())
        );
        assert_eq!(
            literal_address(&url("http://[::1]/x")),
            Some("::1".parse().unwrap())
        );
        assert_eq!(literal_address(&url("http://example.test/x")), None);
        assert_eq!(literal_address(&url("data:text/plain,x")), None);
    }

    #[test]
    fn public_only_filters_and_fails_when_nothing_is_left() {
        let addrs: Vec<SocketAddr> =
            vec!["127.0.0.1:0".parse().unwrap(), "8.8.8.8:0".parse().unwrap()];
        let kept = public_only("mixed.test", addrs.into_iter()).unwrap();
        assert_eq!(kept, vec!["8.8.8.8:0".parse::<SocketAddr>().unwrap()]);

        let err = public_only(
            "local.test",
            vec!["10.0.0.1:0".parse().unwrap()].into_iter(),
        )
        .unwrap_err();
        assert_eq!(
            err.to_string(),
            "address not allowed: local.test has no public address"
        );
    }

    #[tokio::test]
    async fn the_resolver_refuses_localhost_and_keeps_a_public_address() {
        let err = PublicOnlyResolver
            .resolve("localhost".parse().unwrap())
            .await
            .err()
            .map(|e| e.to_string());
        assert_eq!(
            err.as_deref(),
            Some("address not allowed: localhost has no public address")
        );

        // An IP literal name resolves without DNS.
        let addrs: Vec<SocketAddr> = PublicOnlyResolver
            .resolve("8.8.8.8".parse().unwrap())
            .await
            .map(|addrs| addrs.collect())
            .unwrap_or_default();
        assert_eq!(addrs, vec!["8.8.8.8:0".parse::<SocketAddr>().unwrap()]);
    }
}
