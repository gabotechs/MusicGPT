//! Cross-platform live and peak RAM measurement for the daemon process.

/// Snapshot of the current process's physical memory footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ProcessMemory {
    /// Current resident physical memory in bytes (includes unified GPU buffers on macOS).
    pub(super) resident_bytes: u64,
    /// Peak physical memory observed over the process's lifetime in bytes.
    pub(super) peak_bytes: u64,
}

/// Returns the current and peak physical memory usage of this process, if supported by the OS.
pub(super) fn current_process_memory() -> Option<ProcessMemory> {
    platform_process_memory()
}

/// Applies an observed process memory delta (`after - before`) to a tracked per-model estimate,
/// saturating at `0` when memory shrinks.
pub(super) fn apply_memory_delta(
    tracked: Option<u64>,
    before: Option<u64>,
    after: Option<u64>,
) -> Option<u64> {
    let (before, after) = (before?, after?);
    let base = tracked.unwrap_or(0);
    Some(if after >= before {
        base.saturating_add(after - before)
    } else {
        base.saturating_sub(before - after)
    })
}

#[cfg(target_os = "macos")]
fn platform_process_memory() -> Option<ProcessMemory> {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(
            std::process::id() as libc::c_int,
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4).cast::<libc::rusage_info_t>(),
        )
    };
    if rc != 0 {
        return None;
    }
    let resident_bytes = info.ri_phys_footprint;
    let peak_bytes = info.ri_lifetime_max_phys_footprint.max(resident_bytes);
    Some(ProcessMemory {
        resident_bytes,
        peak_bytes,
    })
}

#[cfg(target_os = "linux")]
fn platform_process_memory() -> Option<ProcessMemory> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_proc_status(&status)
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_status(contents: &str) -> Option<ProcessMemory> {
    let mut rss_kib = None;
    let mut hwm_kib = None;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss_kib = parse_kib_field(rest);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm_kib = parse_kib_field(rest);
        }
    }
    let resident_bytes = rss_kib?.saturating_mul(1024);
    let peak_bytes = hwm_kib
        .unwrap_or(0)
        .saturating_mul(1024)
        .max(resident_bytes);
    Some(ProcessMemory {
        resident_bytes,
        peak_bytes,
    })
}

#[cfg(any(target_os = "linux", test))]
fn parse_kib_field(value: &str) -> Option<u64> {
    value.split_whitespace().next()?.parse().ok()
}

#[cfg(target_os = "windows")]
fn platform_process_memory() -> Option<ProcessMemory> {
    use std::ffi::c_void;
    use std::mem::size_of;

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut counters = ProcessMemoryCounters {
        cb: size_of::<ProcessMemoryCounters>() as u32,
        ..ProcessMemoryCounters::default()
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    if ok == 0 {
        return None;
    }
    let resident_bytes = counters.working_set_size as u64;
    let peak_bytes = (counters.peak_working_set_size as u64).max(resident_bytes);
    Some(ProcessMemory {
        resident_bytes,
        peak_bytes,
    })
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn platform_process_memory() -> Option<ProcessMemory> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_process_memory_reports_positive_footprint_and_tracks_allocations() {
        let before = current_process_memory().expect("supported platform should report memory");
        assert!(before.resident_bytes > 0);
        assert!(before.peak_bytes >= before.resident_bytes);

        // Touch 32 MiB of unique pages so the OS faults them into resident memory.
        let mut buf = vec![0u8; 32 * 1024 * 1024];
        for (i, chunk) in buf.chunks_mut(4096).enumerate() {
            chunk[0] = (i & 0xff) as u8;
        }
        std::hint::black_box(&buf);

        let after = current_process_memory().unwrap();
        assert!(
            after.resident_bytes > before.resident_bytes,
            "expected resident memory to grow after touching 32 MiB (before={}, after={})",
            before.resident_bytes,
            after.resident_bytes
        );
        assert!(after.peak_bytes >= after.resident_bytes);
        drop(buf);
    }

    #[test]
    fn parses_linux_proc_self_status_rss_and_hwm() {
        let sample = "\
Name:\tmusicgpt
VmPeak:\t 4123456 kB
VmHWM:\t 2621440 kB
VmRSS:\t 2097152 kB
RssAnon:\t 1800000 kB
";
        let mem = parse_proc_status(sample).unwrap();
        assert_eq!(mem.resident_bytes, 2_097_152 * 1024);
        assert_eq!(mem.peak_bytes, 2_621_440 * 1024);
        assert_eq!(parse_proc_status("Name:\tmusicgpt\n"), None);
    }

    #[test]
    fn apply_memory_delta_handles_growth_shrink_saturation_and_none() {
        assert_eq!(apply_memory_delta(None, Some(100), Some(350)), Some(250));
        assert_eq!(
            apply_memory_delta(Some(250), Some(350), Some(300)),
            Some(200)
        );
        assert_eq!(apply_memory_delta(Some(50), Some(300), Some(100)), Some(0));
        assert_eq!(apply_memory_delta(Some(50), None, Some(100)), None);
        assert_eq!(apply_memory_delta(Some(50), Some(100), None), None);
    }
}
