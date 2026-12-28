//! Opt-in (feature "heap") count of live heap bytes for the benchmark
//! drivers: requested bytes of every allocation, excluding allocator
//! overhead and freed memory the allocator or kernel still charges to the
//! process. A diagnostic only; proofs do not depend on it.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub struct Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static WINDOW: AtomicUsize = AtomicUsize::new(0);
fn add(n: usize) {
    let bytes = LIVE.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(bytes, Relaxed);
    WINDOW.fetch_max(bytes, Relaxed);
}
/// Live bytes now.
pub fn live() -> usize {
    LIVE.load(Relaxed)
}
/// Peak live bytes since the process started.
pub fn peak() -> usize {
    PEAK.load(Relaxed)
}
/// Peak live bytes since the last call (the window restarts at the
/// current live bytes).
pub fn window() -> usize {
    WINDOW.swap(LIVE.load(Relaxed), Relaxed)
}

// SAFETY: Every allocation operation and its exact original arguments are
// forwarded to System. The counters use no allocations and never touch
// the allocations themselves.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            add(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) };
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, n) };
        if !q.is_null() {
            LIVE.fetch_sub(l.size(), Relaxed);
            add(n);
        }
        q
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            add(l.size());
        }
        p
    }
}
