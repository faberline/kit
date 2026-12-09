//! Native host contract for httpkit.
//!
//! The host owns TCP, keepalive, HTTP/1.1, HTTP/2, shutdown, and backpressure.
//! It dispatches normalized protocol requests into `App`; it does not expose an
//! ASGI/WSGI server boundary.

use crate::protocol::{HttpProtocol, ProtocolLimits};
use serde::{Deserialize, Serialize};

/// Keep-alive settings for host connections.
///
/// The default enables keep-alive with an idle timeout of 75 000 ms and no
/// limit on requests for each connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeepAliveConfig {
    /// True when the host keeps connections open between requests.
    pub enabled: bool,
    /// Time in milliseconds that an idle connection stays open.
    pub idle_timeout_ms: u64,
    /// Most requests that one connection may serve. `None` means no limit.
    pub max_requests_per_connection: Option<usize>,
}

impl Default for KeepAliveConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            idle_timeout_ms: 75_000,
            max_requests_per_connection: None,
        }
    }
}

/// Listen address, protocols and limits of a native host.
///
/// The default binds `0.0.0.0` port 8000 with HTTP/1.1 and HTTP/2.
///
/// # Examples
///
/// ```
/// use kit_http::host::HostConfig;
/// use kit_http::protocol::HttpProtocol;
///
/// let config = HostConfig::default();
/// assert_eq!(config.bind_port, 8000);
/// assert!(config.supports(HttpProtocol::Http2));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostConfig {
    /// Address the host listens on.
    pub bind_host: String,
    /// TCP port the host listens on.
    pub bind_port: u16,
    /// Wire protocols the host accepts.
    pub protocols: Vec<HttpProtocol>,
    /// Keep-alive settings.
    pub keep_alive: KeepAliveConfig,
    /// Size limits for requests.
    pub limits: ProtocolLimits,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            bind_host: "0.0.0.0".to_string(),
            bind_port: 8000,
            protocols: vec![HttpProtocol::Http1, HttpProtocol::Http2],
            keep_alive: KeepAliveConfig::default(),
            limits: ProtocolLimits::default(),
        }
    }
}

impl HostConfig {
    /// Returns `true` when `protocol` is in the protocol list.
    ///
    /// # Examples
    ///
    /// ```
    /// use kit_http::host::HostConfig;
    /// use kit_http::protocol::HttpProtocol;
    ///
    /// let mut config = HostConfig::default();
    /// config.protocols = vec![HttpProtocol::Http1];
    /// assert!(config.supports(HttpProtocol::Http1));
    /// assert!(!config.supports(HttpProtocol::Http2));
    /// ```
    pub fn supports(&self, protocol: HttpProtocol) -> bool {
        self.protocols.contains(&protocol)
    }
}

/// Features that a native host reports.
///
/// The default reports native dispatch, HTTP/1.1, HTTP/2 and long-lived
/// connections as on, and ASGI compatibility as off.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostCapabilities {
    /// True when the host dispatches requests straight into the app.
    pub native_dispatch: bool,
    /// True when the host offers an ASGI boundary.
    pub asgi_compatibility: bool,
    /// True when the host serves HTTP/1.1.
    pub http1: bool,
    /// True when the host serves HTTP/2.
    pub http2: bool,
    /// True when the host supports long-lived connections.
    pub long_lived_connections: bool,
}

impl Default for HostCapabilities {
    fn default() -> Self {
        Self {
            native_dispatch: true,
            asgi_compatibility: false,
            http1: true,
            http2: true,
            long_lived_connections: true,
        }
    }
}
