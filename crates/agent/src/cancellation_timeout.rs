//! Cooperative cancellation + timeout for agentkit.
//!
//! `Agent::run` accepts a [`CancellationToken`]. Other long-running
//! calls can be wrapped with [`run_until_cancelled`] or [`with_timeout`].
//! The token is cheap to clone (one `Arc`), composable (child tokens fire
//! when the parent does), and observable from both polling
//! (`is_cancelled`) and async (`cancelled().await`) code paths.
//!
//! Two helpers wrap the token for the two most common patterns:
//!
//! * [`run_until_cancelled`] races an arbitrary future against the
//!   token and maps cancellation to [`AgentError::Cancelled`].
//! * [`with_timeout`] does the same against a deadline, mapping
//!   expiry to [`AgentError::Timeout`].
//!
//! No threads, no global state, no spawned tasks — backed by
//! [`tokio::sync::watch`]. A child token holds a link to its parent, so
//! `child()` works outside a Tokio runtime and a dropped child frees
//! everything it owns.
//
// HANDWRITE-BEGIN reason: no rust-runtime generator emits cooperative
// cancellation primitives + future combinators yet. Once a
// `async-utilities` section type lands (planned alongside the
// agentkit observability sweep), this will move into CODEGEN markers.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::error::{AgentError, AgentResult};

#[derive(Debug)]
struct Inner {
    /// `true` once cancelled. A watch channel keeps the flag and the wakeup
    /// together, so `cancelled()` cannot miss a cancel that races with it.
    cancelled: watch::Sender<bool>,
    /// The parent token. A child is cancelled when it or any ancestor is.
    parent: Option<CancellationToken>,
}

impl Drop for Inner {
    /// Drop a long chain of parents in a loop. A recursive drop overflows
    /// the stack for a deep chain.
    fn drop(&mut self) {
        let mut next = self.parent.take();
        while let Some(token) = next {
            next = match Arc::try_unwrap(token.inner) {
                Ok(mut inner) => inner.parent.take(),
                Err(_) => None,
            };
        }
    }
}

/// Cooperative cancellation handle.
///
/// Cloning a token is `O(1)` and produces another handle to the same
/// underlying signal. Calling [`CancellationToken::cancel`] on any
/// clone fires every other clone (and every child) exactly once;
/// subsequent calls are no-ops.
///
/// `Serialize`/`Deserialize` are intentionally surface-only — a token
/// serialises to its current state (`is_cancelled`) so it can travel
/// across an RPC boundary as a snapshot. Deserialising builds a fresh
/// token; remote cancellation propagation is the RPC carrier's job.
#[derive(Debug, Clone)]
pub struct CancellationToken {
    inner: Arc<Inner>,
}

impl CancellationToken {
    /// Build a fresh, uncancelled root token.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Inner {
                cancelled: watch::channel(false).0,
                parent: None,
            }),
        }
    }

    /// Build a token that starts already cancelled — useful in tests
    /// or when surfacing a synchronously-known cancellation.
    pub fn cancelled_now() -> Self {
        let t = Self::new();
        t.cancel();
        t
    }

    /// Signal cancellation. Idempotent; later callers see no effect.
    pub fn cancel(&self) {
        self.inner.cancelled.send_replace(true);
    }

    /// Snapshot the current state without awaiting.
    pub fn is_cancelled(&self) -> bool {
        let mut inner = &*self.inner;
        loop {
            if *inner.cancelled.borrow() {
                return true;
            }
            match &inner.parent {
                Some(parent) => inner = &*parent.inner,
                None => return false,
            }
        }
    }

    /// Future that resolves the next time the token is cancelled. If
    /// the token is already cancelled when awaited, resolves
    /// immediately on the next poll.
    pub async fn cancelled(&self) {
        let mut waits = Vec::new();
        let mut inner = Some(&*self.inner);
        while let Some(link) = inner {
            let mut receiver = link.cancelled.subscribe();
            waits.push(Box::pin(async move {
                let _ = receiver.wait_for(|is_cancelled| *is_cancelled).await;
            }));
            inner = link.parent.as_ref().map(|parent| &*parent.inner);
        }
        futures::future::select_all(waits).await;
    }

    /// Build a child token. Child tokens cancel themselves when the
    /// parent cancels but cancelling a child never affects the parent.
    ///
    /// This method needs no Tokio runtime and spawns no task. The child
    /// holds a link to the parent, so dropping the child frees it.
    pub fn child(&self) -> CancellationToken {
        CancellationToken {
            inner: Arc::new(Inner {
                cancelled: watch::channel(false).0,
                parent: Some(self.clone()),
            }),
        }
    }
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

/// Serialised snapshot of a token. `cancelled` is the state at
/// serialisation time; nothing more travels over the wire.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CancellationSnapshot {
    /// `true` when the token was cancelled at the time of the snapshot.
    pub cancelled: bool,
}

impl Serialize for CancellationToken {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        CancellationSnapshot {
            cancelled: self.is_cancelled(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CancellationToken {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let snap = CancellationSnapshot::deserialize(deserializer)?;
        Ok(if snap.cancelled {
            Self::cancelled_now()
        } else {
            Self::new()
        })
    }
}

/// Race `future` against `token`. If the token fires first, returns
/// [`AgentError::Cancelled`]; otherwise returns the future's output.
pub async fn run_until_cancelled<F, T>(future: F, token: &CancellationToken) -> AgentResult<T>
where
    F: std::future::Future<Output = T>,
{
    if token.is_cancelled() {
        return Err(AgentError::Cancelled);
    }
    tokio::select! {
        biased;
        _ = token.cancelled() => Err(AgentError::Cancelled),
        out = future => Ok(out),
    }
}

/// The seconds in [`AgentError::Timeout`]: the duration rounded up, at least 1.
pub(crate) fn timeout_secs(duration: Duration) -> u64 {
    (duration.as_secs() + u64::from(duration.subsec_nanos() > 0)).max(1)
}

/// Race `future` against `duration`. On expiry returns
/// [`AgentError::Timeout`] carrying the requested duration (seconds,
/// rounded up); otherwise returns the future's output.
pub async fn with_timeout<F, T>(future: F, duration: Duration) -> AgentResult<T>
where
    F: std::future::Future<Output = T>,
{
    match tokio::time::timeout(duration, future).await {
        Ok(v) => Ok(v),
        Err(_) => Err(AgentError::Timeout(timeout_secs(duration))),
    }
}

/// Combined helper: cancel-or-timeout, whichever fires first.
pub async fn run_with_deadline<F, T>(
    future: F,
    token: &CancellationToken,
    duration: Duration,
) -> AgentResult<T>
where
    F: std::future::Future<Output = T>,
{
    if token.is_cancelled() {
        return Err(AgentError::Cancelled);
    }
    tokio::select! {
        biased;
        _ = token.cancelled() => Err(AgentError::Cancelled),
        out = tokio::time::timeout(duration, future) => match out {
            Ok(v) => Ok(v),
            Err(_) => Err(AgentError::Timeout(timeout_secs(duration))),
        }
    }
}

// HANDWRITE-END

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_deep_child_chain_does_not_overflow_the_stack() {
        let root = CancellationToken::new();
        let mut t = root.clone();
        for _ in 0..1_000_000 {
            t = t.child();
        }
        assert!(!t.is_cancelled());
        let shared = t.child();
        drop(t);
        assert!(!shared.is_cancelled());
        root.cancel();
        assert!(shared.is_cancelled());
        drop(shared);
        drop(root);
    }

    #[tokio::test]
    async fn a_deep_child_chain_wakes_on_root_cancel() {
        let root = CancellationToken::new();
        let mut t = root.clone();
        for _ in 0..2_000 {
            t = t.child();
        }
        root.cancel();
        t.cancelled().await;
        assert!(t.is_cancelled());
    }

    /// One future type for every check in the test below, so one
    /// instance of each helper runs each branch.
    async fn after(delay: Duration, value: i32) -> i32 {
        tokio::time::sleep(delay).await;
        value
    }

    /// Cancel `token` after one second.
    fn cancel_later(token: &CancellationToken) {
        let token = token.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            token.cancel();
        });
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn each_helper_runs_each_branch_for_one_future_type() {
        let long = Duration::from_secs(3600);
        let limit = Duration::from_secs(5);

        let pre = CancellationToken::cancelled_now();
        let r = run_until_cancelled(after(Duration::ZERO, 1), &pre).await;
        assert!(matches!(r, Err(AgentError::Cancelled)), "{r:?}");
        let token = CancellationToken::new();
        let r = run_until_cancelled(after(Duration::ZERO, 2), &token).await;
        assert!(matches!(r, Ok(2)), "{r:?}");
        cancel_later(&token);
        let r = run_until_cancelled(after(long, 3), &token).await;
        assert!(matches!(r, Err(AgentError::Cancelled)), "{r:?}");

        let r = with_timeout(after(Duration::ZERO, 4), limit).await;
        assert!(matches!(r, Ok(4)), "{r:?}");
        let r = with_timeout(after(long, 5), limit).await;
        assert!(matches!(r, Err(AgentError::Timeout(5))), "{r:?}");

        let r = run_with_deadline(after(Duration::ZERO, 6), &pre, limit).await;
        assert!(matches!(r, Err(AgentError::Cancelled)), "{r:?}");
        let token = CancellationToken::new();
        let r = run_with_deadline(after(Duration::ZERO, 7), &token, limit).await;
        assert!(matches!(r, Ok(7)), "{r:?}");
        let r = run_with_deadline(after(long, 8), &token, limit).await;
        assert!(matches!(r, Err(AgentError::Timeout(5))), "{r:?}");
        cancel_later(&token);
        let r = run_with_deadline(after(long, 9), &token, limit).await;
        assert!(matches!(r, Err(AgentError::Cancelled)), "{r:?}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn token_starts_uncancelled() {
        let token = CancellationToken::new();
        assert!(!token.is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancel_is_observed_by_clones() {
        let a = CancellationToken::new();
        let b = a.clone();
        a.cancel();
        assert!(b.is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_future_resolves_after_signal() {
        let token = CancellationToken::new();
        let watcher = token.clone();
        let handle = tokio::spawn(async move {
            watcher.cancelled().await;
            "done"
        });
        // Yield once so the spawned task registers on `notify`.
        tokio::task::yield_now().await;
        token.cancel();
        let v = handle.await.unwrap();
        assert_eq!(v, "done");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_future_returns_immediately_if_already_cancelled() {
        let token = CancellationToken::cancelled_now();
        // No timeout wrapper needed — this must complete synchronously
        // on the first poll.
        token.cancelled().await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn run_until_cancelled_happy_path_returns_value() {
        let token = CancellationToken::new();
        let v = run_until_cancelled(async { 42 }, &token).await.unwrap();
        assert_eq!(v, 42);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn run_until_cancelled_returns_cancelled_when_pre_cancelled() {
        let token = CancellationToken::cancelled_now();
        let err = run_until_cancelled(std::future::ready(1), &token)
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::Cancelled));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn run_until_cancelled_fires_mid_flight() {
        let token = CancellationToken::new();
        let cancel_handle = token.clone();
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            cancel_handle.cancel();
        });
        let err = run_until_cancelled(std::future::pending::<&str>(), &token)
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::Cancelled));
    }

    /// The seconds in `Timeout` are rounded up, and at least 1 (#1018).
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn timeout_seconds_are_rounded_up() {
        let token = CancellationToken::new();
        for (ms, secs) in [(1500, 2), (1000, 1), (1, 1), (0, 1), (2001, 3)] {
            let d = Duration::from_millis(ms);
            let err = with_timeout(std::future::pending::<()>(), d)
                .await
                .unwrap_err();
            assert!(
                matches!(err, AgentError::Timeout(s) if s == secs),
                "{ms} {err:?}"
            );
            let err = run_with_deadline(std::future::pending::<()>(), &token, d)
                .await
                .unwrap_err();
            assert!(
                matches!(err, AgentError::Timeout(s) if s == secs),
                "{ms} {err:?}"
            );
        }
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn with_timeout_returns_typed_timeout_error() {
        let err = with_timeout(std::future::pending::<&str>(), Duration::from_secs(2))
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::Timeout(s) if s == 2));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn with_timeout_passes_value_through_when_future_wins() {
        let v = with_timeout(async { "fast" }, Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(v, "fast");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn run_with_deadline_prefers_cancellation_over_timeout() {
        let token = CancellationToken::new();
        let cancel_handle = token.clone();
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            cancel_handle.cancel();
        });
        let err = run_with_deadline(
            std::future::pending::<&str>(),
            &token,
            Duration::from_secs(10),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, AgentError::Cancelled));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn child_token_cancels_when_parent_cancels() {
        let parent = CancellationToken::new();
        let child = parent.child();
        parent.cancel();
        // Race-free wait via the child's own future.
        child.cancelled().await;
        assert!(child.is_cancelled());
    }

    #[test]
    fn child_works_without_a_runtime() {
        let parent = CancellationToken::new();
        let child = parent.child();
        let grandchild = child.child();
        assert!(!grandchild.is_cancelled());
        parent.cancel();
        assert!(child.is_cancelled());
        assert!(grandchild.is_cancelled());
    }

    #[test]
    fn dropped_children_free_the_parent() {
        let parent = CancellationToken::new();
        let children: Vec<_> = (0..10_000).map(|_| parent.child()).collect();
        drop(children);
        assert_eq!(Arc::strong_count(&parent.inner), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn grandchild_wakes_when_the_root_cancels() {
        let root = CancellationToken::new();
        let grandchild = root.child().child();
        let waiter = tokio::spawn({
            let g = grandchild.clone();
            async move { g.cancelled().await }
        });
        tokio::task::yield_now().await;
        root.cancel();
        waiter.await.unwrap();
        assert!(grandchild.is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn child_wakes_when_cancelled_itself() {
        let parent = CancellationToken::new();
        let child = parent.child();
        let waiter = tokio::spawn({
            let c = child.clone();
            async move { c.cancelled().await }
        });
        tokio::task::yield_now().await;
        child.cancel();
        waiter.await.unwrap();
        assert!(!parent.is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn child_cancellation_does_not_propagate_upward() {
        let parent = CancellationToken::new();
        let child = parent.child();
        child.cancel();
        assert!(!parent.is_cancelled());
    }

    #[test]
    fn snapshot_round_trips_through_serde() {
        let token = CancellationToken::cancelled_now();
        let json = serde_json::to_string(&token).unwrap();
        assert!(json.contains("\"cancelled\":true"));
        let revived: CancellationToken = serde_json::from_str(&json).unwrap();
        assert!(revived.is_cancelled());

        let fresh = CancellationToken::new();
        let json = serde_json::to_string(&fresh).unwrap();
        assert!(json.contains("\"cancelled\":false"));
        let revived: CancellationToken = serde_json::from_str(&json).unwrap();
        assert!(!revived.is_cancelled());
    }
}
