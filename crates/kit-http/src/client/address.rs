//! Refuse loopback, private, link-local and other non-public addresses (#607).
//!
//! [`HttpClientConfig::block_private_addresses`](crate::client::HttpClientConfig::block_private_addresses)
//! uses a resolver that drops these addresses for host names, and [`is_blocked_address`] for IP
//! literals, so the check runs on the address that the connection uses.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use reqwest::dns::{Addrs, Name, Resolve, Resolving};

/// True when `ip` is not a public unicast address: unspecified, loopback,
/// private (RFC 1918, IPv6 unique local), link-local, deprecated site-local
/// (`fec0::/10`), shared (RFC 6598), IETF protocol assignments
/// (`192.0.0.0/24`), benchmarking (`198.18.0.0/15`), reserved (`240.0.0.0/4`),
/// broadcast or multicast. An IPv4-mapped or IPv4-compatible IPv6 address, a
/// NAT64 address in `64:ff9b::/96`, a Teredo address in `2001::/32` and a 6to4
/// address in `2002::/16` are checked as the IPv4 address that they embed. Each
/// other IPv6 address outside the global unicast range `2000::/3`, the IETF
/// protocol assignments in `2001::/23` and the documentation prefixes
/// `2001:db8::/32` and `3fff::/20` are always blocked.
///
/// # Examples
///
/// ```
/// use kit_http::client::is_blocked_address;
///
/// assert!(is_blocked_address("127.0.0.1".parse().unwrap()));
/// assert!(is_blocked_address("::ffff:10.0.0.1".parse().unwrap()));
/// assert!(is_blocked_address("64:ff9b::a9fe:a9fe".parse().unwrap()));
/// assert!(!is_blocked_address("93.184.216.34".parse().unwrap()));
/// ```
pub fn is_blocked_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_v4(v4),
        IpAddr::V6(v6) => is_blocked_v6(v6),
    }
}

fn is_blocked_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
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
        // 192.0.0.0/24: IETF protocol assignments (RFC 6890). It holds 192.0.0.192, a
        // legacy cloud metadata address.
        || (a == 192 && b == 0 && c == 0)
        // 198.18.0.0/15: benchmarking (RFC 2544).
        || (a == 198 && (b & 0xfe) == 18)
        // 240.0.0.0/4: reserved (class E). It holds 255.255.255.255.
        || a >= 240
}

fn is_blocked_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4() {
        // `to_ipv4` maps both `::ffff:a.b.c.d` and `::a.b.c.d`. It also maps
        // `::1` to 0.0.0.1, which is blocked as "this network".
        return is_blocked_v4(v4);
    }
    if embedded_ipv4(ip).is_some_and(is_blocked_v4) {
        return true;
    }
    let [first, second, ..] = ip.segments();
    // 64:ff9b::/96 with a public IPv4 address. The local-use prefix
    // 64:ff9b:1::/48 is not in it, so it is blocked below.
    if ip.segments()[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        return false;
    }
    // Only 2000::/3 is global unicast (RFC 4291). The rest holds multicast, unique local,
    // link-local, site-local, discard-only and IPv4-translated (`::ffff:0:a.b.c.d`) addresses.
    (first & 0xe000) != 0x2000
        // 2001::/23: IETF protocol assignments (RFC 2928). It holds Teredo (2001::/32),
        // ORCHID and similar prefixes. It is the IPv6 analogue of 192.0.0.0/24.
        || (first == 0x2001 && second < 0x200)
        // 2001:db8::/32 (RFC 3849) and 3fff::/20 (RFC 9637): documentation.
        || (first == 0x2001 && second == 0xdb8)
        || (first == 0x3fff && second < 0x1000)
}

/// The IPv4 address in a NAT64 address of `64:ff9b::/96` (the last 32 bits,
/// RFC 6052), a Teredo address of `2001::/32` (the NOT of the last 32 bits) or a 6to4 address of `2002::/16` (bits 16 to 48, RFC 3056). A
/// translator or relay sends traffic for such an address to that IPv4 address.
fn embedded_ipv4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    let o = ip.octets();
    match ip.segments() {
        [0x64, 0xff9b, 0, 0, 0, 0, ..] => Some(Ipv4Addr::new(o[12], o[13], o[14], o[15])),
        [0x2002, ..] => Some(Ipv4Addr::new(o[2], o[3], o[4], o[5])),
        // Teredo (2001::/32, RFC 4380): the client IPv4 address is the NOT of the last 32 bits.
        [0x2001, 0, ..] => Some(Ipv4Addr::new(!o[12], !o[13], !o[14], !o[15])),
        _ => None,
    }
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
            // 192.0.0.0/24, 198.18.0.0/15 and 240.0.0.0/4, at each edge.
            "192.0.0.0",
            "192.0.0.1",
            "192.0.0.192",
            "192.0.0.255",
            "198.18.0.1",
            "198.19.255.255",
            "240.0.0.0",
            "240.0.0.1",
            "254.255.255.255",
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
            // Next to the blocked ranges.
            "192.0.1.1",
            "198.17.255.255",
            "198.20.0.0",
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
            // NAT64 (RFC 6052) of 127.0.0.1, 169.254.169.254 and 10.0.0.1.
            "64:ff9b::7f00:1",
            "64:ff9b::a9fe:a9fe",
            "64:ff9b::a00:1",
            // 6to4 (RFC 3056) of 127.0.0.1, 169.254.169.254 and 10.0.0.1.
            "2002:7f00:1::",
            "2002:a9fe:a9fe::1",
            "2002:a00:1:1::1",
            // Teredo (RFC 4380) of 127.0.0.1, 10.0.0.1 and 169.254.169.254.
            "2001:0:0:0:0:0:80ff:fffe",
            "2001:0:0:0:0:0:f5ff:fffe",
            "2001:0:0:0:0:0:5601:5601",
            // Teredo of a public IPv4 address, IETF protocol assignments (2001::/23)
            // and documentation (2001:db8::/32).
            "2001:0:4136:e378:8000:63bf:3fff:fdd2",
            "2001:1::1",
            "2001:1ff::1",
            "2001:db8::1",
            // Local-use NAT64 (RFC 8215).
            "64:ff9b:1::808:808",
            "64:ff9b:1:ffff::1",
            // fec0::/10 (deprecated site-local).
            "fec0::1",
            "feff::1",
            // Embedded IPv4 in 192.0.0.0/24 (mapped, 6to4 and NAT64).
            "::ffff:192.0.0.192",
            "2002:c000:00c0::",
            "64:ff9b::c000:c0",
            // Outside 2000::/3: next to the NAT64 prefixes, IPv4-translated (RFC 2765),
            // discard-only (RFC 6666) and segment routing (RFC 9602).
            "64:ff9b:2::1",
            "64:ff9b:0:1::808:808",
            "::ffff:0:7f00:1",
            "::ffff:0:a00:1",
            "100::1",
            "1fff:ffff::1",
            "4000::1",
            "5f00::1",
            // Documentation (RFC 9637).
            "3fff::1",
            "3fff:fff::1",
        ] {
            assert!(blocked(ip), "{ip}");
        }
    }

    #[test]
    fn public_ipv6_addresses_are_allowed() {
        for ip in [
            "2001:4860:4860::8888",
            "2001:200::1",
            "2001:db9::1",
            "2606:4700::1111",
            "::ffff:8.8.8.8",
            // NAT64 and 6to4 of the public 8.8.8.8.
            "64:ff9b::808:808",
            "2002:808:808::1",
            // The edges of 2000::/3, and next to 3fff::/20.
            "2000::1",
            "3fff:1000::1",
        ] {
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

    #[tokio::test]
    async fn the_resolver_returns_the_error_of_a_lookup_that_fails() {
        // A name with a NUL byte cannot go to the system resolver.
        let result = PublicOnlyResolver.resolve("a\0b".parse().unwrap()).await;
        assert!(result.is_err());
    }
}
