//! A local port that refuses each connection.
//!
//! A port that a test binds and then drops is free again: a server of another
//! test in the same binary can take it before the connect. Then the connect
//! gets an answer, not a refusal. Linux gives a just-freed port to the next
//! `bind` to port 0 often, so this race made CI fail.
//!
//! On Linux the port stays bound and does not listen while the value lives:
//! the kernel refuses each connection and no other socket can take the port.
//! macOS drops a connection to such a socket instead of refusing it, so on
//! other systems the port is freed as before.

use std::net::SocketAddr;

use socket2::{Domain, Socket, Type};

/// A refused local port. Keep it alive while the test connects.
pub struct ClosedPort {
    _socket: Option<Socket>,
    port: u16,
}

impl ClosedPort {
    /// `http://127.0.0.1:<port><path>`.
    pub fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }
}

/// Binds `127.0.0.1:0` without `listen`. Outside Linux the socket is closed.
pub fn closed_port() -> ClosedPort {
    let socket = Socket::new(Domain::IPV4, Type::STREAM, None).unwrap();
    let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    socket.bind(&addr.into()).unwrap();
    let port = socket.local_addr().unwrap().as_socket().unwrap().port();
    let keep = cfg!(target_os = "linux");
    ClosedPort {
        _socket: keep.then_some(socket),
        port,
    }
}
