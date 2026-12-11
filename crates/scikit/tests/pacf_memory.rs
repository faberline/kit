//! `pacf` must use O(max_lag) memory. This binary holds one test, so the
//! counting allocator sees no other thread.

#![cfg(feature = "ts")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call forwards to the system allocator with the same layout.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = CURRENT.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
        PEAK.fetch_max(now, Ordering::SeqCst);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CURRENT.fetch_sub(layout.size(), Ordering::SeqCst);
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

#[test]
fn pacf_peak_memory_is_linear_in_max_lag() {
    let n = 3_000;
    let data: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let base = CURRENT.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let out = scikit::ts::pacf(&data, n - 1).unwrap();
    let extra = PEAK.load(Ordering::SeqCst) - base;
    assert_eq!(out.len(), n - 1);
    // A full matrix would need n * n * 8 = 72 MB. Linear memory needs a few 10 KB.
    assert!(extra < 1 << 20, "peak extra memory was {extra} bytes");
}
