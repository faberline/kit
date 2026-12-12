//! The spans of a graph do not hold the text of the error of a node.
//!
//! This is a standalone test binary with one test, so that no other test of the process can
//! turn a callsite off before the subscriber is there.

use std::sync::{Arc, Mutex};

use agent::AgentError;
use agentkit_graph::Graph;

const CANARY: &str = "canary-9f3c";

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn no_span_holds_the_error_of_a_node() {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing_subscriber::filter::LevelFilter::TRACE)
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _default = tracing::subscriber::set_default(subscriber);

    let mut graph: Graph<String> = Graph::new();
    let fail = |state: String| async move { Err(AgentError::ToolError(state)) };
    graph.add_fn("deploy", fail).unwrap();
    graph.set_entry("deploy").unwrap();
    let error = graph.run(CANARY.to_string()).await.unwrap_err();
    assert!(error.to_string().contains(CANARY));

    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(
        text.contains("graph.run") && text.contains("node.name=deploy"),
        "{text}"
    );
    assert!(!text.contains(CANARY), "{text}");
}
