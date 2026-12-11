//! A local HTTP server for provider error-path tests.

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Serve one canned reply on 127.0.0.1 for every connection.
///
/// With `reply` set to `None` the server closes the connection at once.
/// Returns the base URL.
pub(super) async fn serve(status: u16, content_type: &str, reply: Option<String>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let content_type = content_type.to_string();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                continue;
            };
            let reply = reply.clone();
            let content_type = content_type.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 16384];
                let _ = socket.read(&mut buf).await;
                if let Some(body) = reply {
                    let head = format!(
                        "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = socket.write_all(head.as_bytes()).await;
                    let _ = socket.write_all(body.as_bytes()).await;
                }
                let _ = socket.shutdown().await;
            });
        }
    });
    format!("http://127.0.0.1:{port}")
}
