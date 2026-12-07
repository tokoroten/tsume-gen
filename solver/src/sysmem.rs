//! The machine's available physical memory, for the default of
//! `--rule-b-unbounded-memory-gb` (owner 2026-11-29): what the OS reports
//! available now, less a reserve:
//!
//! * Windows: `GlobalMemoryStatusEx`'s `ullAvailPhys`.
//! * Linux: `/proc/meminfo`'s `MemAvailable`, and in a container (vast runs
//!   in Docker, where `/proc/meminfo` shows the host's memory) at most the
//!   cgroup's room: v2 `memory.max` less `memory.current`, v1
//!   `memory.limit_in_bytes` less `memory.usage_in_bytes` (`max` or a huge
//!   value: no limit).
//! * macOS: the free, speculative and purgeable pages.  The inactive pages
//!   (reclaimable file cache, often several GB) are left out, so the bound
//!   comes out low (conservative): a page the kernel can take back is not
//!   counted as room.
//!
//! The bound counts the unbounded provers only, so the default also leaves
//! each worker thread's other tables out of it ([`PER_THREAD_MB`]), and it
//! is never more than the provers the threads can hold at once
//! ([`PROVER_MAX_GB`] a thread: a thread holds at most one prover's permit).
//!
//! The bound only schedules the unbounded provers (no answer depends on
//! it), so a value that differs between machines or runs changes timing,
//! never a verdict.

/// The memory kept free for the rest of the machine (owner: the PC keeps
/// 5 GB free).
pub const RESERVE_GB: u64 = 5;

/// The least default bound: one 20M-node prover (3.5 GB) and a combined
/// prover's share round up to this.
pub const MIN_GB: u64 = 4;

/// The default when the OS does not say (the bound before 2026-11-29).
pub const FALLBACK_GB: u64 = 16;

/// What one worker thread holds outside the bound, in MB (an estimate, not
/// measured above 16 threads): a split job's table
/// ([`crate::cdfpn::unbounded::split::JOB_TABLE_CAP`] entries, about
/// 0.3 GB), the classical prober's and the solver's tables (bench200 on 16
/// threads peaked 1.7 GB over a full 16 GB bound).  On 128 threads that is
/// 64 GB the bound must leave free, or the machine runs out before the
/// bound is reached.
pub const PER_THREAD_MB: u64 = 512;

/// The most one unbounded prover is counted at, in GB (rounded up):
/// [`crate::cdfpn::unbounded::TABLE_CAP`] entries of
/// [`crate::rule_b_deep::PROVER_BYTES_PER_ENTRY`] bytes, 4.9 GB.
pub const PROVER_MAX_GB: u64 = (crate::cdfpn::unbounded::TABLE_CAP as u64
    * crate::rule_b_deep::PROVER_BYTES_PER_ENTRY)
    .div_ceil(1 << 30);

/// `--rule-b-unbounded-memory-gb`'s default from `available` bytes (`None`:
/// unknown, [`FALLBACK_GB`]) on `threads` worker threads: the whole GB
/// available less [`RESERVE_GB`] and [`PER_THREAD_MB`] a thread, at most
/// [`PROVER_MAX_GB`] a thread (more admits nothing: a thread holds one
/// prover at a time), at least [`MIN_GB`].
pub fn default_memory_gb(available: Option<u64>, threads: usize) -> u64 {
    let threads = threads.max(1) as u64;
    let room = match available {
        None => FALLBACK_GB,
        Some(bytes) => (bytes >> 30)
            .saturating_sub(RESERVE_GB)
            .saturating_sub(threads.saturating_mul(PER_THREAD_MB).div_ceil(1024)),
    };
    room.min(threads.saturating_mul(PROVER_MAX_GB)).max(MIN_GB)
}

/// The physical memory available now, in bytes (`None`: the OS did not say).
pub fn available_bytes() -> Option<u64> {
    platform::available_bytes()
}

#[cfg(windows)]
mod platform {
    /// `MEMORYSTATUSEX`.
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }

    pub fn available_bytes() -> Option<u64> {
        let mut status = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `status` is a live `MEMORYSTATUSEX` with `dwLength` set, as
        // the call requires; it only writes into it.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        (ok != 0).then_some(status.avail_phys)
    }
}

#[cfg(target_os = "linux")]
mod platform {
    fn read(path: &str) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }

    pub fn available_bytes() -> Option<u64> {
        let host = super::mem_available(&read("/proc/meminfo")?);
        // cgroup v2, else v1 (the process's own group is mounted at the root
        // in a container).
        let v2 = super::cgroup_room(
            read("/sys/fs/cgroup/memory.max").as_deref(),
            read("/sys/fs/cgroup/memory.current").as_deref(),
        );
        let v1 = super::cgroup_room(
            read("/sys/fs/cgroup/memory/memory.limit_in_bytes").as_deref(),
            read("/sys/fs/cgroup/memory/memory.usage_in_bytes").as_deref(),
        );
        [host, v2.or(v1)].into_iter().flatten().min()
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::os::raw::{c_char, c_int, c_void};

    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }

    /// An integer sysctl of 4 or 8 bytes.
    fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
        let mut value = 0u64;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `name` is NUL-terminated, `value` is a live 8-byte buffer
        // whose size is in `len`; the call writes at most `len` bytes.
        let ok = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&mut value as *mut u64).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        match (ok, len) {
            (0, 8) => Some(value),
            (0, 4) => Some(value & 0xffff_ffff),
            _ => None,
        }
    }

    pub fn available_bytes() -> Option<u64> {
        let page = sysctl_u64(c"hw.pagesize")?;
        let free = sysctl_u64(c"vm.page_free_count")?;
        let speculative = sysctl_u64(c"vm.page_speculative_count").unwrap_or(0);
        let purgeable = sysctl_u64(c"vm.page_purgeable_count").unwrap_or(0);
        Some((free + speculative + purgeable) * page)
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
mod platform {
    pub fn available_bytes() -> Option<u64> {
        None
    }
}

/// A cgroup's room in bytes from its limit and usage texts (v2 `memory.max`
/// and `memory.current`, or v1 `memory.limit_in_bytes` and
/// `memory.usage_in_bytes`): `None` without a limit (`max`, a value of 2^60
/// or more: v1 writes about 2^63 for none) or when either is missing.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn cgroup_room(limit: Option<&str>, usage: Option<&str>) -> Option<u64> {
    let limit = limit?.trim();
    if limit == "max" {
        return None;
    }
    let limit: u64 = limit.parse().ok()?;
    if limit >= 1 << 60 {
        return None;
    }
    let usage: u64 = usage?.trim().parse().ok()?;
    Some(limit.saturating_sub(usage))
}

/// `MemAvailable` of a `/proc/meminfo` text, in bytes.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn mem_available(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_available_gb_less_the_reserve_at_least_the_minimum() {
        let gb = 1u64 << 30;
        assert_eq!(PROVER_MAX_GB, 5);
        // One thread: at most one prover (5 GB), known or not.
        assert_eq!(default_memory_gb(None, 1), 5);
        assert_eq!(default_memory_gb(Some(35 * gb), 1), 5);
        // 16 threads (this PC): less 8 GB for the threads, at most 80.
        assert_eq!(default_memory_gb(None, 16), FALLBACK_GB);
        assert_eq!(default_memory_gb(Some(35 * gb), 16), 22);
        assert_eq!(default_memory_gb(Some(35 * gb + gb / 2), 16), 22);
        assert_eq!(default_memory_gb(Some(200 * gb), 16), 80);
        assert_eq!(default_memory_gb(Some(9 * gb), 16), MIN_GB);
        assert_eq!(default_memory_gb(Some(2 * gb), 16), MIN_GB);
        assert_eq!(default_memory_gb(Some(0), 16), MIN_GB);
        // 0 threads reads as 1.
        assert_eq!(default_memory_gb(Some(35 * gb), 0), 5);
    }

    /// A 256 GB, 128-thread machine (vast, 2026-11-29): 250 GB available
    /// leaves 5 GB and 64 GB for the threads, 181 GB for the provers (37 of
    /// the largest); the same box on 16 threads admits what 16 threads hold.
    /// No sum overflows, whatever the inputs.
    #[test]
    fn a_256_gb_128_thread_machine_bounds_by_memory_and_by_threads() {
        let gb = 1u64 << 30;
        assert_eq!(default_memory_gb(Some(250 * gb), 128), 181);
        assert_eq!(default_memory_gb(Some(250 * gb), 16), 80);
        assert_eq!(default_memory_gb(Some(250 * gb), 32), 160);
        assert_eq!(default_memory_gb(Some(250 * gb), 64), 213);
        // Oversubscribed: more threads than the memory holds.
        assert_eq!(default_memory_gb(Some(250 * gb), 512), MIN_GB);
        assert_eq!(default_memory_gb(Some(u64::MAX), usize::MAX), MIN_GB);
        assert_eq!(default_memory_gb(Some(u64::MAX), 1), PROVER_MAX_GB);
    }

    #[test]
    fn meminfo_is_read_in_bytes() {
        let text = "MemTotal:       65536000 kB\nMemFree:  1000 kB\nMemAvailable:   36700160 kB\n";
        assert_eq!(mem_available(text), Some(36_700_160 * 1024));
        assert_eq!(mem_available("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn a_cgroup_limit_is_its_room_and_max_is_none() {
        let gb = 1u64 << 30;
        // v2
        assert_eq!(cgroup_room(Some("max\n"), Some("123\n")), None);
        let limit = format!("{}\n", 32 * gb);
        let usage = format!("{}\n", 2 * gb);
        assert_eq!(cgroup_room(Some(&limit), Some(&usage)), Some(30 * gb));
        // v1: no limit is about 2^63 (page-aligned)
        assert_eq!(
            cgroup_room(Some("9223372036854771712\n"), Some("1000\n")),
            None
        );
        // usage over the limit: no room, not an underflow
        assert_eq!(cgroup_room(Some("100"), Some("200")), Some(0));
        // missing or unreadable files
        assert_eq!(cgroup_room(None, Some("1")), None);
        assert_eq!(cgroup_room(Some("100"), None), None);
        assert_eq!(cgroup_room(Some("garbage"), Some("1")), None);
        // a 256 GB container with 6 GB used: 250 GB of room
        let room = cgroup_room(Some(&format!("{}", 256 * gb)), Some(&format!("{}", 6 * gb)));
        assert_eq!(room, Some(250 * gb));
        assert_eq!(default_memory_gb(room, 1), PROVER_MAX_GB);
        assert_eq!(default_memory_gb(room, 128), 181);
    }

    #[test]
    fn this_machine_reports_some_memory() {
        // Every target built here says (Windows, Linux, macOS).
        let bytes = available_bytes().expect("the OS reports available memory");
        assert!(bytes > 0);
    }
}
