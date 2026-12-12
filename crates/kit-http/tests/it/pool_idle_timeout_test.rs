//! A very large `pool_idle_timeout` must not panic a runtime task (#1578).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use kit_http::client::{HttpClient, HttpClientConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn keep_alive_server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = stream.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let reply = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
                    if stream.write_all(reply.as_bytes()).await.is_err() {
                        break;
                    }
                }
            });
        }
    });
    format!("http://{addr}/")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn huge_pool_idle_timeout_does_not_panic() {
    let panicked = Arc::new(AtomicBool::new(false));
    let flag = panicked.clone();
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |_| flag.store(true, Ordering::SeqCst)));

    let url = keep_alive_server().await;
    let client = HttpClient::new(HttpClientConfig::new().pool_idle_timeout(Duration::MAX)).unwrap();
    let first = client.get(&url).await.unwrap();
    assert_eq!(first.status().0, 200);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let second = client.get(&url).await.unwrap();
    assert_eq!(second.status().0, 200);

    std::panic::set_hook(previous);
    assert!(!panicked.load(Ordering::SeqCst), "a task panicked");
}
