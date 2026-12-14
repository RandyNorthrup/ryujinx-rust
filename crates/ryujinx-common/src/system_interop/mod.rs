//! Platform-specific system interop helpers.
//!
//! Corresponds to C# `Ryujinx.Common.SystemInterop`.

/// Prevent the display from sleeping or dimming.
///
/// On Linux, this is a no-op. macOS/Windows implementations can be added later.
pub const fn prevent_display_sleep(_prevent: bool) {
    // TODO: platform-specific implementation
    // Linux: inhibit via D-Bus (org.freedesktop.ScreenSaver)
    // macOS: IOPMAssertionCreateWithName
    // Windows: SetThreadExecutionState
}

/// Try to set DPI awareness on the current process.
///
/// Currently a no-op. Windows implementation can use `SetProcessDpiAwareness`.
pub const fn force_dpi_aware() {
    // No-op on platforms that handle DPI natively.
}

/// The host volume's available (`free = true`) or total bytes at `path`.
///
/// The analogue of C# `DriveInfo.AvailableFreeSpace` / `TotalSize` (used by
/// the fs services' `GetFreeSpaceSize` / `GetTotalSpaceSize`). `None` when the
/// path cannot be queried.
#[must_use]
#[cfg(unix)]
pub fn host_volume_space(path: &std::path::Path, free: bool) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt as _;
    let cpath = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: `statvfs` fills the zeroed out-param on success; the path pointer
    // is a valid NUL-terminated C string for the duration of the call.
    #[allow(unsafe_code)]
    let stat = unsafe {
        let mut stat: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(cpath.as_ptr(), std::ptr::from_mut(&mut stat)) != 0 {
            return None;
        }
        stat
    };
    // `f_frsize`/`f_bavail`/`f_blocks` are already u64 on LP64 Linux; keep the
    // lossless widening explicit for 32-bit hosts where they are narrower.
    #[allow(clippy::useless_conversion)]
    let (block, blocks) = (
        u64::from(stat.f_frsize),
        if free {
            u64::from(stat.f_bavail)
        } else {
            u64::from(stat.f_blocks)
        },
    );
    Some(block.saturating_mul(blocks))
}

/// The host volume's available (`free = true`) or total bytes at `path`.
///
/// The analogue of C# `DriveInfo.AvailableFreeSpace` / `TotalSize` (used by
/// the fs services' `GetFreeSpaceSize` / `GetTotalSpaceSize`). `None` when the
/// path cannot be queried.
#[must_use]
#[cfg(windows)]
pub fn host_volume_space(path: &std::path::Path, free: bool) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt as _;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut free_bytes_available: u64 = 0;
    let mut total_number_of_bytes: u64 = 0;
    let mut total_number_of_free_bytes: u64 = 0;

    // SAFETY: `wide` is a valid NUL-terminated UTF-16 path string and the three
    // output pointers reference initialized stack variables for the call.
    #[allow(unsafe_code)]
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &raw mut free_bytes_available,
            &raw mut total_number_of_bytes,
            &raw mut total_number_of_free_bytes,
        )
    };
    if ok == 0 {
        return None;
    }
    Some(if free {
        free_bytes_available
    } else {
        total_number_of_bytes
    })
}

/// The host volume's available (`free = true`) or total bytes at `path`.
///
/// Fallback for non-Unix/non-Windows targets.
#[must_use]
#[cfg(not(any(unix, windows)))]
pub fn host_volume_space(_path: &std::path::Path, _free: bool) -> Option<u64> {
    None
}
