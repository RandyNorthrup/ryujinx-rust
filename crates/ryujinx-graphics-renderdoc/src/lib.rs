// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `RenderDoc` frame-capture integration for the graphics backends.
//!
//! When the emulator runs under [`RenderDoc`](https://renderdoc.org/), this crate
//! drives frame captures: the renderer brackets each presented frame with
//! [`RenderDoc::begin_frame`]/[`RenderDoc::end_frame`], and a capture is taken
//! for any frame the user requested via [`RenderDoc::trigger_capture`].
//!
//! Call [`RenderDoc::try_attach`] to probe the running process for an injected
//! `librenderdoc.so` / `librenderdoc.dylib` / `renderdoc.dll` and bind its
//! In-Application API (`RENDERDOC_GetAPI`), falling back cleanly to
//! [`NoopCapture`] when `RenderDoc` is not attached.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

pub mod native;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub use native::{NativeCapture, RenderDocVersion};

/// The native frame-capture API (the part backed by `librenderdoc`'s in-app
/// API). Implementations are responsible only for the start/end-capture calls;
/// all scheduling lives in [`RenderDoc`].
pub trait CaptureApi: Send + Sync {
    /// Whether a real capture backend is attached (`RenderDoc` is present).
    fn is_available(&self) -> bool;
    /// Begin capturing the current frame.
    fn start_frame_capture(&self);
    /// End capturing the current frame (writes the capture file).
    fn end_frame_capture(&self);
}

/// The default no-op backend used when `RenderDoc` is not attached.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopCapture;

impl CaptureApi for NoopCapture {
    fn is_available(&self) -> bool {
        false
    }
    fn start_frame_capture(&self) {}
    fn end_frame_capture(&self) {}
}

/// Frame-capture controller. Tracks which frame to capture and brackets frames.
pub struct RenderDoc {
    api: Box<dyn CaptureApi>,
    /// A capture has been requested for the next bracketed frame.
    capture_requested: AtomicBool,
    /// A capture is currently in progress (between begin/end).
    capturing: AtomicBool,
    /// Total frames captured.
    frames_captured: AtomicU64,
}

impl Default for RenderDoc {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderDoc {
    /// Create a controller with no native backend attached (captures are no-ops
    /// until a real [`CaptureApi`] is provided via [`with_api`](Self::with_api)).
    #[must_use]
    pub fn new() -> Self {
        Self::with_api(Box::new(NoopCapture))
    }

    /// Probes the current process for an injected `RenderDoc` library via
    /// [`NativeCapture::try_load`] and attaches to it if present, falling back
    /// to [`NoopCapture`] otherwise.
    #[must_use]
    pub fn try_attach() -> Self {
        NativeCapture::try_load().map_or_else(Self::new, |native| Self::with_api(Box::new(native)))
    }

    /// Create a controller over a specific capture backend.
    #[must_use]
    pub fn with_api(api: Box<dyn CaptureApi>) -> Self {
        Self {
            api,
            capture_requested: AtomicBool::new(false),
            capturing: AtomicBool::new(false),
            frames_captured: AtomicU64::new(0),
        }
    }

    /// Whether a real `RenderDoc` backend is attached.
    #[must_use]
    pub fn is_available(&self) -> bool {
        self.api.is_available()
    }

    /// Request that the next bracketed frame be captured.
    pub fn trigger_capture(&self) {
        self.capture_requested.store(true, Ordering::Release);
    }

    /// Begin a frame. If a capture was requested, start capturing now.
    pub fn begin_frame(&self) {
        if self.capture_requested.swap(false, Ordering::AcqRel) {
            self.api.start_frame_capture();
            self.capturing.store(true, Ordering::Release);
        }
    }

    /// End a frame. If a capture was in progress, finish it (and count it).
    pub fn end_frame(&self) {
        if self.capturing.swap(false, Ordering::AcqRel) {
            self.api.end_frame_capture();
            self.frames_captured.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Whether a capture is currently in progress.
    #[must_use]
    pub fn is_capturing(&self) -> bool {
        self.capturing.load(Ordering::Acquire)
    }

    /// Total number of frames captured so far.
    #[must_use]
    pub fn frames_captured(&self) -> u64 {
        self.frames_captured.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::{CaptureApi, NoopCapture, RenderDoc};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[derive(Default)]
    struct RecordingApi {
        starts: AtomicU32,
        ends: AtomicU32,
    }
    impl CaptureApi for Arc<RecordingApi> {
        fn is_available(&self) -> bool {
            true
        }
        fn start_frame_capture(&self) {
            self.starts.fetch_add(1, Ordering::AcqRel);
        }
        fn end_frame_capture(&self) {
            self.ends.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[test]
    fn noop_backend_is_not_available() {
        let rd = RenderDoc::new();
        assert!(!rd.is_available());
        // Bracketing still works (no-op), and nothing is ever "captured".
        rd.trigger_capture();
        rd.begin_frame();
        rd.end_frame();
        assert_eq!(
            rd.frames_captured(),
            1,
            "controller brackets even the no-op backend"
        );
        assert!(!NoopCapture.is_available());
    }

    #[test]
    fn captures_only_the_requested_frame() {
        let api = Arc::new(RecordingApi::default());
        let rd = RenderDoc::with_api(Box::new(Arc::clone(&api)));
        assert!(rd.is_available());

        // Frame 1: no capture requested -> nothing happens.
        rd.begin_frame();
        assert!(!rd.is_capturing());
        rd.end_frame();
        assert_eq!(rd.frames_captured(), 0);

        // Frame 2: request a capture -> it brackets exactly this frame.
        rd.trigger_capture();
        rd.begin_frame();
        assert!(rd.is_capturing());
        rd.end_frame();
        assert!(!rd.is_capturing());
        assert_eq!(rd.frames_captured(), 1);

        // Frame 3: no request again -> nothing.
        rd.begin_frame();
        rd.end_frame();
        assert_eq!(rd.frames_captured(), 1);

        assert_eq!(api.starts.load(Ordering::Acquire), 1);
        assert_eq!(api.ends.load(Ordering::Acquire), 1);
    }
}
