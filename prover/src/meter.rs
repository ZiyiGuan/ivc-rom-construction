//! Isolated instrumentation build, kept out of timing measurements.
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
pub(crate) static HASH: AtomicUsize = AtomicUsize::new(0);
pub(crate) static RUN: AtomicUsize = AtomicUsize::new(0);
pub(crate) static SCATTER: AtomicUsize = AtomicUsize::new(0);
pub(crate) fn count(c: &AtomicUsize) {
    c.fetch_add(1, Relaxed);
}
pub(crate) fn add(c: &AtomicUsize, k: usize) {
    c.fetch_add(k, Relaxed);
}
pub fn reset() -> [usize; 3] {
    [
        HASH.swap(0, Relaxed),
        RUN.swap(0, Relaxed),
        SCATTER.swap(0, Relaxed),
    ]
}
