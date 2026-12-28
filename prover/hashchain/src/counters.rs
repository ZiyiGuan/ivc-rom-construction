//! Process-wide instructions retired, for measuring the work of each
//! update independently of machine load (all threads of the process). On
//! macOS from proc_pid_rusage (RUSAGE_INFO_V4: ri_instructions); None
//! elsewhere (on Linux a perf stat wrapper counts whole runs). Also the
//! process's peak resident set size, for the drivers' new modes. A
//! diagnostic only; proofs do not depend on it.

/// Instructions retired by this process so far, if the platform reports it.
pub fn instructions() -> Option<u64> {
    imp::instructions()
}

/// Peak resident set size of this process so far, in bytes, if the
/// platform reports it: VmHWM of /proc/self/status on Linux, ru_maxrss of
/// getrusage (in bytes there) on macOS; None elsewhere. A diagnostic only.
pub fn peak_rss_bytes() -> Option<u64> {
    rss::peak()
}

// The VmHWM line of a /proc/PID/status text, in bytes.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn vmhwm_bytes(status: &str) -> Option<u64> {
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kib: u64 = line["VmHWM:".len()..].trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kib * 1024)
}

#[cfg(target_os = "linux")]
mod rss {
    pub(super) fn peak() -> Option<u64> {
        super::vmhwm_bytes(&std::fs::read_to_string("/proc/self/status").ok()?)
    }
}

#[cfg(target_os = "macos")]
mod rss {
    // struct rusage of <sys/resource.h>: two struct timeval (16 bytes each
    // on 64-bit macOS), then 14 longs, the first of which is ru_maxrss.
    #[repr(C)]
    struct Rusage {
        times: [i64; 4],
        maxrss: i64,
        rest: [i64; 13],
    }
    const RUSAGE_SELF: i32 = 0;
    extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    pub(super) fn peak() -> Option<u64> {
        let mut usage = Rusage {
            times: [0; 4],
            maxrss: 0,
            rest: [0; 13],
        };
        // SAFETY: getrusage writes one struct rusage into a buffer of that
        // layout and size (144 bytes).
        let ok = unsafe { getrusage(RUSAGE_SELF, &mut usage) };
        (ok == 0 && usage.maxrss > 0).then_some(usage.maxrss as u64)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod rss {
    pub(super) fn peak() -> Option<u64> {
        None
    }
}

#[cfg(target_os = "macos")]
mod imp {
    // struct rusage_info_v4 of <sys/resource.h>: a 16-byte UUID, then 36
    // 64-bit counters (35 in v4); ri_instructions and ri_cycles are at
    // indices 29 and 30. The buffer may be longer than the kernel's struct.
    #[repr(C)]
    struct RusageInfoV4 {
        uuid: [u8; 16],
        counters: [u64; 36],
    }
    const RUSAGE_INFO_V4: i32 = 4;
    const INSTRUCTIONS: usize = 29;
    #[link(name = "proc")]
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV4) -> i32;
    }
    pub(super) fn instructions() -> Option<u64> {
        let mut info = RusageInfoV4 {
            uuid: [0; 16],
            counters: [0; 36],
        };
        // SAFETY: proc_pid_rusage writes one rusage_info_v4 into a buffer of
        // that layout; the pid is this process's own.
        let ok = unsafe { proc_pid_rusage(std::process::id() as i32, RUSAGE_INFO_V4, &mut info) };
        (ok == 0).then_some(info.counters[INSTRUCTIONS])
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    pub(super) fn instructions() -> Option<u64> {
        None
    }
}

#[test]
fn reads_vmhwm() {
    let status = "Name:\tbackground_sha256\nVmPeak:\t 9000 kB\nVmHWM:\t    2048 kB\nVmRSS:\t 1024 kB\n";
    assert_eq!(vmhwm_bytes(status), Some(2048 * 1024));
    assert_eq!(vmhwm_bytes("VmRSS:\t 1024 kB\n"), None);
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[test]
fn reports_peak_rss() {
    let before = peak_rss_bytes().unwrap();
    // Touch 64 MiB; the high-water mark cannot fall and must cover it,
    // up to the lag of Linux's per-CPU RSS counters (well under 16 MiB).
    let block = std::hint::black_box(vec![1u8; 64 << 20]);
    let after = peak_rss_bytes().unwrap();
    assert!(after >= before && after >= 48 << 20, "{before} {after}");
    drop(block);
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn counts_work() {
    let a = instructions().unwrap();
    let mut x = 0u64;
    for i in 0..10_000_000u64 {
        x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(i));
    }
    let b = instructions().unwrap();
    assert!(b > a + 10_000_000, "{a} {b}");
}
