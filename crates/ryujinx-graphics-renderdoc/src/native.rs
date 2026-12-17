// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Native FFI bindings to the `RenderDoc` In-Application API (`renderdoc_app.h`).
//!
//! Corresponds to C# `Ryujinx.Graphics.RenderDocApi.RenderDoc` / `RenderDocApi`.
//!
//! Uses non-loading module discovery (`dlopen(..., RTLD_NOW | RTLD_NOLOAD)` on
//! Unix, `GetModuleHandleA("renderdoc.dll")` on Windows) so attaching is safe
//! and zero-cost when `RenderDoc` has not injected into the current process.

#![allow(unsafe_code)]

use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::ptr::NonNull;

use crate::CaptureApi;

/// `RenderDoc` In-Application API version constants (`RENDERDOC_Version`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum RenderDocVersion {
    /// API version 1.0.0.
    V1_0_0 = 10000,
    /// API version 1.1.2.
    V1_1_2 = 10102,
    /// API version 1.2.0.
    V1_2_0 = 10200,
    /// API version 1.4.0.
    V1_4_0 = 10400,
    /// API version 1.5.0.
    V1_5_0 = 10500,
    /// API version 1.6.0.
    V1_6_0 = 10600,
}

type GetApiFn = unsafe extern "C" fn(version: c_int, out_api: *mut *mut c_void) -> c_int;

/// Raw `RENDERDOC_API_1_6_0` C function-pointer table (prefix-compatible with
/// all `RenderDoc` 1.x versions; callers check the queried `(major, minor, patch)`
/// before invoking post-1.0 slots).
#[repr(C)]
pub(crate) struct RenderDocApiRaw {
    pub get_api_version: Option<unsafe extern "C" fn(*mut c_int, *mut c_int, *mut c_int)>,

    pub set_capture_option_u32: Option<unsafe extern "C" fn(c_int, c_uint) -> c_int>,
    pub set_capture_option_f32: Option<unsafe extern "C" fn(c_int, f32) -> c_int>,
    pub get_capture_option_u32: Option<unsafe extern "C" fn(c_int) -> c_uint>,
    pub get_capture_option_f32: Option<unsafe extern "C" fn(c_int) -> f32>,

    pub set_focus_toggle_keys: Option<unsafe extern "C" fn(*const c_int, c_int)>,
    pub set_capture_keys: Option<unsafe extern "C" fn(*const c_int, c_int)>,

    pub get_overlay_bits: Option<unsafe extern "C" fn() -> c_uint>,
    pub mask_overlay_bits: Option<unsafe extern "C" fn(c_uint, c_uint)>,

    pub remove_hooks: Option<unsafe extern "C" fn()>,
    pub unload_crash_handler: Option<unsafe extern "C" fn()>,
    pub set_capture_file_path_template: Option<unsafe extern "C" fn(*const c_char)>,
    pub get_capture_file_path_template: Option<unsafe extern "C" fn() -> *const c_char>,

    pub get_num_captures: Option<unsafe extern "C" fn() -> c_uint>,
    pub get_capture:
        Option<unsafe extern "C" fn(c_uint, *mut c_char, *mut c_uint, *mut u64) -> c_uint>,
    pub trigger_capture: Option<unsafe extern "C" fn()>,
    pub is_target_control_connected: Option<unsafe extern "C" fn() -> c_uint>,
    pub launch_replay_ui: Option<unsafe extern "C" fn(c_uint, *const c_char) -> c_uint>,

    pub set_active_window: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub start_frame_capture: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub is_frame_capturing: Option<unsafe extern "C" fn() -> c_uint>,
    pub end_frame_capture: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_uint>,

    // 1.1+
    pub trigger_multi_frame_capture: Option<unsafe extern "C" fn(c_uint)>,
    // 1.2+
    pub set_capture_file_comments: Option<unsafe extern "C" fn(*const c_char, *const c_char)>,
    // 1.4+
    pub discard_frame_capture: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_uint>,
    // 1.5+
    pub show_replay_ui: Option<unsafe extern "C" fn() -> c_uint>,
    // 1.6+
    pub set_capture_title: Option<unsafe extern "C" fn(*const c_char)>,
}

/// Live `RenderDoc` in-application API handle loaded from an already-injected
/// `librenderdoc.so` / `librenderdoc.dylib` / `renderdoc.dll`.
pub struct NativeCapture {
    /// Non-null pointer to `RenderDoc`'s static process-lifetime API table.
    api: NonNull<RenderDocApiRaw>,
    version: (i32, i32, i32),
}

// SAFETY: `RenderDoc`'s in-app API table has process-static lifetime and its
// capture control entry points are documented thread-safe by `RenderDoc`.
unsafe impl Send for NativeCapture {}
// SAFETY: Same as `Send` -- `RenderDoc` synchronizes its global capture state
// internally across threads.
unsafe impl Sync for NativeCapture {}

impl NativeCapture {
    /// Probes the current process for an already-loaded `RenderDoc` capture
    /// library and binds its In-Application API (`RENDERDOC_GetAPI`).
    ///
    /// Returns `None` if the process is not running under `RenderDoc`.
    #[must_use]
    pub fn try_load() -> Option<Self> {
        let get_api = resolve_get_api_fn()?;
        let mut api_ptr: *mut c_void = std::ptr::null_mut();
        // Request API 1.0.0 as the baseline so any RenderDoc 1.x version succeeds;
        // post-1.0 methods check `self.version` before calling extended slots.
        // SAFETY: `get_api` was resolved from `RENDERDOC_GetAPI` in the loaded
        // RenderDoc shared library with the standard C ABI signature.
        let ok = unsafe { get_api(RenderDocVersion::V1_0_0 as c_int, &raw mut api_ptr) };
        if ok == 0 {
            return None;
        }
        let api = NonNull::new(api_ptr.cast::<RenderDocApiRaw>())?;
        // SAFETY: `RENDERDOC_GetAPI` returned non-zero and wrote a valid static
        // pointer to the `RENDERDOC_API` struct.
        Some(unsafe { Self::from_raw(api) })
    }

    /// Wraps a raw `RenderDocApiRaw` pointer (also used by unit tests).
    ///
    /// # Safety
    ///
    /// `api` must point to a valid, process-lifetime `RenderDocApiRaw` table
    /// (at least through the 1.0.0 fields, and through the fields covered by
    /// the version reported by `get_api_version`).
    pub(crate) unsafe fn from_raw(api: NonNull<RenderDocApiRaw>) -> Self {
        let mut major: c_int = 1;
        let mut minor: c_int = 0;
        let mut patch: c_int = 0;
        // SAFETY: Caller guarantees `api` points to a valid `RenderDocApiRaw`.
        let raw = unsafe { api.as_ref() };
        if let Some(get_ver) = raw.get_api_version {
            // SAFETY: Valid output pointers on the stack.
            unsafe { get_ver(&raw mut major, &raw mut minor, &raw mut patch) };
        }
        Self {
            api,
            version: (major, minor, patch),
        }
    }

    /// Reported `(major, minor, patch)` version of the attached `RenderDoc` API.
    #[must_use]
    pub const fn api_version(&self) -> (i32, i32, i32) {
        self.version
    }

    /// Returns whether `RenderDoc` is currently capturing a frame.
    #[must_use]
    pub fn is_frame_capturing(&self) -> bool {
        // SAFETY: `self.api` points to a valid process-lifetime table.
        let raw = unsafe { self.api.as_ref() };
        raw.is_frame_capturing
            // SAFETY: Function pointer comes from RenderDoc's 1.0.0 ABI.
            .is_some_and(|f| unsafe { f() } != 0)
    }

    /// Total number of captures recorded by `RenderDoc` in this session.
    #[must_use]
    pub fn num_captures(&self) -> u32 {
        // SAFETY: `self.api` points to a valid process-lifetime table.
        let raw = unsafe { self.api.as_ref() };
        // SAFETY: Function pointer comes from RenderDoc's 1.0.0 ABI.
        raw.get_num_captures.map_or(0, |f| unsafe { f() })
    }

    /// Sets the capture file path template (`RenderDoc` 1.0+).
    pub fn set_capture_file_path_template(&self, template: &str) {
        let Ok(cstr) = CString::new(template) else {
            return;
        };
        // SAFETY: `self.api` points to a valid process-lifetime table.
        let raw = unsafe { self.api.as_ref() };
        if let Some(f) = raw.set_capture_file_path_template {
            // SAFETY: `cstr` is a valid NUL-terminated UTF-8 string.
            unsafe { f(cstr.as_ptr()) };
        }
    }

    /// Sets the title for the currently active capture (`RenderDoc` 1.6+).
    pub fn set_capture_title(&self, title: &str) {
        if self.version < (1, 6, 0) {
            return;
        }
        let Ok(cstr) = CString::new(title) else {
            return;
        };
        // SAFETY: `self.api` is valid through 1.6.0 per `self.version >= (1, 6, 0)`.
        let raw = unsafe { self.api.as_ref() };
        if let Some(f) = raw.set_capture_title {
            // SAFETY: `cstr` is a valid NUL-terminated UTF-8 string.
            unsafe { f(cstr.as_ptr()) };
        }
    }
}

impl CaptureApi for NativeCapture {
    fn is_available(&self) -> bool {
        true
    }

    fn start_frame_capture(&self) {
        // SAFETY: `self.api` points to a valid process-lifetime table.
        let raw = unsafe { self.api.as_ref() };
        if let Some(f) = raw.start_frame_capture {
            // SAFETY: Null device/window wildcards match the active window per RenderDoc spec.
            unsafe { f(std::ptr::null_mut(), std::ptr::null_mut()) };
        }
    }

    fn end_frame_capture(&self) {
        // SAFETY: `self.api` points to a valid process-lifetime table.
        let raw = unsafe { self.api.as_ref() };
        if let Some(f) = raw.end_frame_capture {
            // SAFETY: Null device/window wildcards match the active window per RenderDoc spec.
            let _ = unsafe { f(std::ptr::null_mut(), std::ptr::null_mut()) };
        }
    }
}

#[cfg(unix)]
fn resolve_get_api_fn() -> Option<GetApiFn> {
    #[cfg(target_os = "macos")]
    const CANDIDATES: &[&std::ffi::CStr] = &[c"librenderdoc.dylib"];
    #[cfg(not(target_os = "macos"))]
    const CANDIDATES: &[&std::ffi::CStr] = &[c"librenderdoc.so"];

    for &lib_name in CANDIDATES {
        // SAFETY: `RTLD_NOW | RTLD_NOLOAD` queries whether `lib_name` is already
        // mapped into this process without loading anything new.
        let handle = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
        if handle.is_null() {
            continue;
        }
        // SAFETY: `handle` is a valid non-null handle returned by `dlopen`.
        let sym = unsafe { libc::dlsym(handle, c"RENDERDOC_GetAPI".as_ptr()) };
        if !sym.is_null() {
            // SAFETY: `RENDERDOC_GetAPI` has the exact C ABI of `GetApiFn`.
            let func: GetApiFn = unsafe { std::mem::transmute(sym) };
            return Some(func);
        }
    }
    None
}

#[cfg(windows)]
fn resolve_get_api_fn() -> Option<GetApiFn> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleA(lp_module_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
    }

    // SAFETY: `GetModuleHandleA` queries an already-loaded DLL without loading.
    let module = unsafe { GetModuleHandleA(c"renderdoc.dll".as_ptr()) };
    if module.is_null() {
        return None;
    }
    // SAFETY: `module` is a valid non-null HMODULE from `GetModuleHandleA`.
    let sym = unsafe { GetProcAddress(module, c"RENDERDOC_GetAPI".as_ptr()) };
    if sym.is_null() {
        return None;
    }
    // SAFETY: `RENDERDOC_GetAPI` has the exact C ABI of `GetApiFn`.
    let func: GetApiFn = unsafe { std::mem::transmute(sym) };
    Some(func)
}

#[cfg(not(any(unix, windows)))]
const fn resolve_get_api_fn() -> Option<GetApiFn> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static STARTS: AtomicU32 = AtomicU32::new(0);
    static ENDS: AtomicU32 = AtomicU32::new(0);

    unsafe extern "C" fn mock_get_api_version(
        major: *mut c_int,
        minor: *mut c_int,
        patch: *mut c_int,
    ) {
        // SAFETY: Test passes valid stack pointers.
        unsafe {
            *major = 1;
            *minor = 6;
            *patch = 0;
        }
    }

    unsafe extern "C" fn mock_start_capture(_dev: *mut c_void, _wnd: *mut c_void) {
        STARTS.fetch_add(1, Ordering::AcqRel);
    }

    unsafe extern "C" fn mock_end_capture(_dev: *mut c_void, _wnd: *mut c_void) -> c_uint {
        ENDS.fetch_add(1, Ordering::AcqRel);
        1
    }

    unsafe extern "C" fn mock_num_captures() -> c_uint {
        ENDS.load(Ordering::Acquire)
    }

    static MOCK_TABLE: RenderDocApiRaw = RenderDocApiRaw {
        get_api_version: Some(mock_get_api_version),
        set_capture_option_u32: None,
        set_capture_option_f32: None,
        get_capture_option_u32: None,
        get_capture_option_f32: None,
        set_focus_toggle_keys: None,
        set_capture_keys: None,
        get_overlay_bits: None,
        mask_overlay_bits: None,
        remove_hooks: None,
        unload_crash_handler: None,
        set_capture_file_path_template: None,
        get_capture_file_path_template: None,
        get_num_captures: Some(mock_num_captures),
        get_capture: None,
        trigger_capture: None,
        is_target_control_connected: None,
        launch_replay_ui: None,
        set_active_window: None,
        start_frame_capture: Some(mock_start_capture),
        is_frame_capturing: None,
        end_frame_capture: Some(mock_end_capture),
        trigger_multi_frame_capture: None,
        set_capture_file_comments: None,
        discard_frame_capture: None,
        show_replay_ui: None,
        set_capture_title: None,
    };

    #[test]
    fn native_capture_invokes_raw_vtable_and_reports_version() {
        STARTS.store(0, Ordering::Release);
        ENDS.store(0, Ordering::Release);
        let ptr = NonNull::from(&MOCK_TABLE);
        // SAFETY: `MOCK_TABLE` is a valid `'static` `RenderDocApiRaw`.
        let native = unsafe { NativeCapture::from_raw(ptr) };
        assert!(native.is_available());
        assert_eq!(native.api_version(), (1, 6, 0));

        let rd = crate::RenderDoc::with_api(Box::new(native));
        rd.trigger_capture();
        rd.begin_frame();
        rd.end_frame();
        assert_eq!(STARTS.load(Ordering::Acquire), 1);
        assert_eq!(ENDS.load(Ordering::Acquire), 1);
        assert_eq!(rd.frames_captured(), 1);
    }

    #[test]
    fn try_attach_falls_back_cleanly_without_renderdoc() {
        let rd = crate::RenderDoc::try_attach();
        assert!(!rd.is_available());
    }
}
