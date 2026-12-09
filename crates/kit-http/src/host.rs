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
#[non_exhaustive]
pub struct KeepAliveConfig {
    /// True when the host keeps connections open between requests.
    pub enabled: bool,
    /// Time in milliseconds that an idle connection stays open.
    pub idle_timeout_ms: u64,
    /// Most requests that one connection may serve. `None` means no limit.
    pub max_requests_per_connection: Option<usize>,
}

impl KeepAliveConfig {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::enabled`].
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Set [`Self::idle_timeout_ms`].
    pub fn with_idle_timeout_ms(mut self, idle_timeout_ms: u64) -> Self {
        self.idle_timeout_ms = idle_timeout_ms;
        self
    }

    /// Set [`Self::max_requests_per_connection`] to `Some(max_requests_per_connection)`.
    pub fn with_max_requests_per_connection(mut self, max_requests_per_connection: usize) -> Self {
        self.max_requests_per_connection = Some(max_requests_per_connection);
        self
    }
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
#[non_exhaustive]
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

impl HostConfig {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::bind_host`].
    pub fn with_bind_host(mut self, bind_host: impl Into<String>) -> Self {
        self.bind_host = bind_host.into();
        self
    }

    /// Set [`Self::bind_port`].
    pub fn with_bind_port(mut self, bind_port: u16) -> Self {
        self.bind_port = bind_port;
        self
    }

    /// Set [`Self::protocols`].
    pub fn with_protocols(mut self, protocols: Vec<HttpProtocol>) -> Self {
        self.protocols = protocols;
        self
    }

    /// Set [`Self::keep_alive`].
    pub fn with_keep_alive(mut self, keep_alive: KeepAliveConfig) -> Self {
        self.keep_alive = keep_alive;
        self
    }

    /// Set [`Self::limits`].
    pub fn with_limits(mut self, limits: ProtocolLimits) -> Self {
        self.limits = limits;
        self
    }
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
#[non_exhaustive]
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

impl HostCapabilities {
    /// Create the default capabilities. See [`HostCapabilities::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set whether the host dispatches requests straight into the app.
    pub fn with_native_dispatch(mut self, native_dispatch: bool) -> Self {
        self.native_dispatch = native_dispatch;
        self
    }

    /// Set whether the host offers an ASGI boundary.
    pub fn with_asgi_compatibility(mut self, asgi_compatibility: bool) -> Self {
        self.asgi_compatibility = asgi_compatibility;
        self
    }

    /// Set whether the host serves HTTP/1.1.
    pub fn with_http1(mut self, http1: bool) -> Self {
        self.http1 = http1;
        self
    }

    /// Set whether the host serves HTTP/2.
    pub fn with_http2(mut self, http2: bool) -> Self {
        self.http2 = http2;
        self
    }

    /// Set whether the host supports long-lived connections.
    pub fn with_long_lived_connections(mut self, long_lived_connections: bool) -> Self {
        self.long_lived_connections = long_lived_connections;
        self
    }
}
