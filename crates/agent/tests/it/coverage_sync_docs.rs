//! Confluence sync adapter, `push_spec`: every path checked against a local
//! HTTP server on 127.0.0.1 with exact values.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use agent::{AgentError, ConfluenceSyncAdapter, SpecProtocol, SyncAction, SyncAdapter};

/// Serve every connection with `status` and `body`; return the port and a
/// log of the raw requests received.
fn serve(status: u16, body: &str) -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let log_thread = Arc::clone(&log);
    let body = body.to_string();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let request = read_request(&mut stream);
            log_thread.lock().unwrap().push(request);
            let response = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, log)
}

/// Read one HTTP request: the headers, then `Content-Length` body bytes.
fn read_request(stream: &mut std::net::TcpStream) -> String {
    let mut data: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => data.extend_from_slice(&chunk[..n]),
        }
        if let Some(head_end) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&data[..head_end]).to_lowercase();
            let len = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if data.len() >= head_end + 4 + len {
                break;
            }
        }
    }
    String::from_utf8_lossy(&data).into_owned()
}

fn lc(log: &Arc<Mutex<Vec<String>>>) -> String {
    log.lock().unwrap().join("\n").to_lowercase()
}

fn raw(log: &Arc<Mutex<Vec<String>>>) -> String {
    log.lock().unwrap().join("\n")
}

fn confluence(port: u16) -> ConfluenceSyncAdapter {
    ConfluenceSyncAdapter::new(
        format!("http://127.0.0.1:{port}/"),
        "conf-user",
        "tok",
        "ENG",
    )
    .unwrap()
}

fn spec(content: &str) -> SpecProtocol {
    SpecProtocol::new("docs/my-spec_name", "p.md", content)
}

/// The page goes to REST API v2. Version 1 has no endpoint for it now (#1663).
#[tokio::test]
async fn confluence_push_spec_posts_page_and_returns_page_url() {
    let reply = r#"{"id":"555","results":[{"id":"77"}],"_links":{"base":"https://o.example/wiki","webui":"/spaces/ENG/pages/555/x"}}"#;
    let (port, log) = serve(200, reply);

    let content = "a<b & c\n\ntwo";
    let result = confluence(port).push_spec(&spec(content)).await.unwrap();

    assert_eq!(result.external_id, "555");
    let page = "https://o.example/wiki/spaces/ENG/pages/555/x";
    assert_eq!(result.url.as_deref(), Some(page));
    assert_eq!(result.action, SyncAction::Created);
    let sent = lc(&log);
    assert!(sent.contains("get /api/v2/spaces?keys=eng http/1.1"));
    assert!(sent.contains("post /api/v2/pages http/1.1"));
    let auth = "authorization: basic y29uzi11c2vyonrvaw==";
    assert_eq!(sent.matches(auth).count(), 2);
    let body = raw(&log);
    assert!(body.contains(r#""title":"my spec name""#));
    assert!(body.contains(r#""spaceId":"77""#));
    assert!(body.contains(r#""representation":"storage""#));
    assert!(body.contains("<p>a&lt;b &amp; c</p><p>two</p>"));
}

/// A control character is not XML, so Confluence refuses the page (#1697).
#[tokio::test]
async fn confluence_push_spec_sends_no_control_character_and_no_empty_title() {
    let (port, log) = serve(200, r#"{"id":"555","results":[{"id":"77"}]}"#);
    let adapter = confluence(port);

    for id in ["", "docs/", "docs/-_"] {
        let result = adapter.push_spec(&SpecProtocol::new(id, "p.md", "x")).await;
        assert!(
            matches!(&result, Err(AgentError::InvalidArguments(m)) if m.contains("page title")),
            "{id:?}"
        );
    }
    assert!(log.lock().unwrap().is_empty());

    let text = "a\0b\u{b}c\td\u{7f}é";
    adapter.push_spec(&spec(text)).await.unwrap();
    assert!(raw(&log).contains(r"<p>abc\tdé</p>"), "{}", raw(&log));
}

#[tokio::test]
async fn confluence_push_spec_without_links_has_a_page_url() {
    let (port, _log) = serve(200, r#"{"id":"555","results":[{"id":"77"}]}"#);

    let result = confluence(port).push_spec(&spec("x")).await.unwrap();

    let page = format!("http://127.0.0.1:{port}/pages/viewpage.action?pageId=555");
    assert_eq!(result.url, Some(page));
}

#[tokio::test]
async fn confluence_push_spec_http_error_exact() {
    let (port, _log) = serve(403, "denied");

    match confluence(port).push_spec(&spec("x")).await.err().unwrap() {
        AgentError::ApiError(m) => assert_eq!(
            m,
            format!("Confluence 403 http://127.0.0.1:{port}/api/v2/spaces?keys=ENG: denied")
        ),
        other => panic!("expected ApiError, got {other:?}"),
    }
}

/// An unknown space, and a reply without the ID of the page.
#[tokio::test]
async fn confluence_push_spec_bad_replies() {
    let cases = [
        (r#"{"results":[]}"#, "Confluence has no space \"ENG\""),
        (r#"{"results":[{"id":"7"}]}"#, "missing field `id`"),
        (r#"{"nope":1}"#, "missing field `results`"),
    ];
    for (reply, want) in cases {
        let (port, _log) = serve(200, reply);
        let err = confluence(port).push_spec(&spec("x")).await.unwrap_err();
        assert!(matches!(err, AgentError::ApiError(_)), "{err:?}");
        assert!(err.to_string().contains(want), "{err}");
    }
}

#[tokio::test]
async fn confluence_push_spec_connection_refused() {
    // Nothing listens on port 1: the connection is refused.
    match confluence(1).push_spec(&spec("x")).await.err().unwrap() {
        AgentError::HttpError(_) => {}
        other => panic!("expected HttpError, got {other:?}"),
    }
}
