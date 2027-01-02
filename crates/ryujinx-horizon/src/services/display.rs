// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The display manager -- the core of `vi` (`IApplicationDisplayService`).
//!
//! The guest opens a *display* by name, creates *layers* on it (each layer owns
//! a `SurfaceFlinger` [`BufferQueue`] that frames are pushed through), and the
//! compositor scans the layers out. This is the display/layer registry; the
//! `vi` IPC surface and the binder transact path are wrappers over it.
//!
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Vi` + `SurfaceFlinger`.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use parking_lot::Mutex;
use ryujinx_common::configuration::VSyncMode;

use super::binder::HosBinderDriver;
use super::buffer_queue::BufferQueue;
use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// A [`DisplayManager`] shared between the `vi` service and `am`'s managed
/// display layers (both composite onto the same display registry, as `vi` and
/// `am` share one `SurfaceFlinger` on hardware).
pub type SharedDisplay = Arc<Mutex<DisplayManager>>;

/// Live atomic control block shared between the frontend hotkeys and the
/// running [`VsyncCompositor`] thread for mid-game `VSync` switching (`F1`),
/// Turbo Mode (`F4`), and Pause/Resume (`F5`).
#[derive(Debug)]
pub struct CompositorControl {
    /// Encoded [`VSyncMode`]: `0 = Switch`, `1 = Unbounded`, `2 = Custom`.
    vsync_mode: AtomicU8,
    /// Native console refresh rate in Hz used when `vsync_mode == VSyncMode::Switch`
    /// (`60` by default, up to `120` for Switch 2 `Ounce`).
    native_refresh_hz: AtomicU32,
    /// Custom target refresh rate in Hz (`1..=1000`).
    custom_vsync_hz: AtomicU32,
    /// Whether Turbo Mode is currently active (`F4`).
    turbo_enabled: AtomicBool,
    /// Turbo speed multiplier encoded as hundredths (`200` = `2.00x`).
    turbo_multiplier_x100: AtomicU32,
    /// Whether emulation presentation/VSync is currently paused (`F5`).
    paused: AtomicBool,
}

impl CompositorControl {
    const VSYNC_SWITCH: u8 = 0;
    const VSYNC_UNBOUNDED: u8 = 1;
    const VSYNC_CUSTOM: u8 = 2;

    /// Creates a new control block initialized to `(vsync_mode, custom_vsync_hz, turbo_multiplier)`
    /// with a 60 Hz native Switch refresh cadence.
    #[must_use]
    pub fn new(vsync_mode: VSyncMode, custom_vsync_hz: u32, turbo_multiplier: f32) -> Self {
        Self::with_native_refresh_hz(
            vsync_mode,
            VsyncCompositor::SWITCH1_REFRESH_HZ,
            custom_vsync_hz,
            turbo_multiplier,
        )
    }

    /// Creates a new control block with an explicit native console refresh rate
    /// (`60` Hz by default, up to `120` Hz for Switch 2 max refresh).
    #[must_use]
    pub fn with_native_refresh_hz(
        vsync_mode: VSyncMode,
        native_refresh_hz: u32,
        custom_vsync_hz: u32,
        turbo_multiplier: f32,
    ) -> Self {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let mult_x100 = (turbo_multiplier.clamp(1.25, 4.0) * 100.0).round() as u32;
        Self {
            vsync_mode: AtomicU8::new(Self::encode_mode(vsync_mode)),
            native_refresh_hz: AtomicU32::new(native_refresh_hz.clamp(1, 1000)),
            custom_vsync_hz: AtomicU32::new(custom_vsync_hz.clamp(1, 1000)),
            turbo_enabled: AtomicBool::new(false),
            turbo_multiplier_x100: AtomicU32::new(mult_x100.clamp(125, 400)),
            paused: AtomicBool::new(false),
        }
    }

    /// Returns the native console refresh rate in Hz (`60` by default, up to `120` for Switch 2).
    #[must_use]
    pub fn native_refresh_hz(&self) -> u32 {
        self.native_refresh_hz
            .load(Ordering::Acquire)
            .clamp(1, 1000)
    }

    /// Updates the native console refresh rate in Hz live.
    pub fn set_native_refresh_hz(&self, hz: u32) {
        self.native_refresh_hz
            .store(hz.clamp(1, 1000), Ordering::Release);
    }

    const fn encode_mode(mode: VSyncMode) -> u8 {
        match mode {
            VSyncMode::Switch => Self::VSYNC_SWITCH,
            VSyncMode::Unbounded => Self::VSYNC_UNBOUNDED,
            VSyncMode::Custom => Self::VSYNC_CUSTOM,
        }
    }

    /// Returns the active [`VSyncMode`].
    #[must_use]
    pub fn vsync_mode(&self) -> VSyncMode {
        match self.vsync_mode.load(Ordering::Acquire) {
            Self::VSYNC_UNBOUNDED => VSyncMode::Unbounded,
            Self::VSYNC_CUSTOM => VSyncMode::Custom,
            _ => VSyncMode::Switch,
        }
    }

    /// Updates the active [`VSyncMode`] live.
    pub fn set_vsync_mode(&self, mode: VSyncMode) {
        self.vsync_mode
            .store(Self::encode_mode(mode), Ordering::Release);
    }

    /// Cycles `VSync` mode `Switch -> Unbounded -> Custom -> Switch` and returns
    /// the newly active mode.
    pub fn cycle_vsync_mode(&self) -> VSyncMode {
        let next = match self.vsync_mode() {
            VSyncMode::Switch => VSyncMode::Unbounded,
            VSyncMode::Unbounded => VSyncMode::Custom,
            VSyncMode::Custom => VSyncMode::Switch,
        };
        self.set_vsync_mode(next);
        next
    }

    /// Returns the configured custom refresh rate in Hz.
    #[must_use]
    pub fn custom_vsync_hz(&self) -> u32 {
        self.custom_vsync_hz.load(Ordering::Acquire).clamp(1, 1000)
    }

    /// Returns whether Turbo Mode (`F4`) is active.
    #[must_use]
    pub fn turbo_enabled(&self) -> bool {
        self.turbo_enabled.load(Ordering::Acquire)
    }

    /// Toggles Turbo Mode and returns the new active state.
    pub fn toggle_turbo(&self) -> bool {
        !self.turbo_enabled.fetch_xor(true, Ordering::AcqRel)
    }

    /// Returns the configured Turbo Mode speed multiplier (`1.25..=4.0`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn turbo_multiplier(&self) -> f32 {
        self.turbo_multiplier_x100.load(Ordering::Acquire) as f32 / 100.0
    }

    /// Returns whether VSync/presentation is currently paused (`F5`).
    #[must_use]
    pub fn paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// Sets the paused state live.
    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
    }

    /// Returns the base unscaled guest-time frame interval in nanoseconds
    /// (`16.666 ms` at the default 60 Hz, `8.333 ms` at 120 Hz Switch 2, or
    /// `1e9 / custom_hz` for Custom).
    #[must_use]
    pub fn base_guest_interval_ns(&self) -> u64 {
        match self.vsync_mode() {
            VSyncMode::Custom => 1_000_000_000 / u64::from(self.custom_vsync_hz()),
            VSyncMode::Switch | VSyncMode::Unbounded => {
                let hz = self.native_refresh_hz();
                if hz == VsyncCompositor::SWITCH1_REFRESH_HZ {
                    VsyncCompositor::FRAME_INTERVAL_NS
                } else {
                    1_000_000_000 / u64::from(hz)
                }
            }
        }
    }

    /// Returns the active CPU tick-rate speed multiplier (`1.0` normally,
    /// `turbo_multiplier()` when Turbo Mode is active).
    #[must_use]
    pub fn active_speed_multiplier(&self) -> f32 {
        if self.turbo_enabled() {
            self.turbo_multiplier()
        } else {
            1.0
        }
    }

    /// Computes the effective `(force_unbounded, wall_frame_interval_ns)` for the
    /// compositor's next refresh tick, factoring in `VSync` mode and Turbo Mode.
    #[must_use]
    pub fn effective_pacing(&self) -> (bool, u64) {
        let mode = self.vsync_mode();
        let turbo = self.turbo_enabled();
        let base_ns = self.base_guest_interval_ns();
        if mode == VSyncMode::Unbounded {
            return (true, base_ns);
        }
        if turbo {
            let mult = u64::from(self.turbo_multiplier_x100.load(Ordering::Acquire).max(100));
            let scaled = base_ns.saturating_mul(100) / mult;
            return (false, scaled.max(1_000_000));
        }
        (false, base_ns)
    }
}

/// How the compositor treats the `swap_interval` of each layer's buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SwapPacing {
    /// Compose a layer once per `swap_interval` refresh ticks.
    Interval,
    /// Compose a layer once per refresh tick (Turbo Mode).
    EveryTick,
    /// Compose a layer whenever it has a buffer (`VSync` unbounded).
    Immediate,
}

impl SwapPacing {
    /// The pacing of a refresh tick with or without Turbo Mode.
    const fn per_tick(turbo: bool) -> Self {
        if turbo {
            Self::EveryTick
        } else {
            Self::Interval
        }
    }
}

/// Decides which refresh ticks owe the guest a frame and which pulse `VSync`.
///
/// Refresh ticks stay on a fixed grid. A frame that misses its due tick is
/// composed as soon as it arrives and still counts for that tick, so the next
/// one is due `swap_interval` ticks after it: slow titles never wait for a tick
/// they have already missed, while fast ones cannot exceed
/// `refresh / swap_interval`.
#[derive(Debug, Clone, Copy)]
struct SwapCadence {
    /// The most recent frame's `swap_interval` (`0` = unbounded); with several
    /// active layers, the ticks until the first of them is due.
    swap_interval: i32,
    /// Refresh ticks to skip before the next frame is due.
    delay: i32,
    /// Whether a late frame already delivered the next tick's `VSync` pulse.
    pulsed_early: bool,
}

impl SwapCadence {
    const fn new(swap_interval: i32) -> Self {
        Self {
            swap_interval,
            delay: 0,
            pulsed_early: false,
        }
    }

    /// Advance one refresh tick, returning whether a frame is due on it.
    const fn tick(&mut self) -> bool {
        if self.delay <= 0 {
            return true;
        }
        self.delay -= 1;
        false
    }

    /// Record a frame composed for the current tick. Turbo Mode ignores the
    /// skipped ticks.
    fn on_composed(&mut self, swap_interval: i32, turbo: bool) {
        self.swap_interval = swap_interval.max(0);
        self.delay = if turbo {
            0
        } else {
            (self.swap_interval - 1).max(0)
        };
    }

    /// Record a frame composed after its tick, whose `VSync` pulse stands in for
    /// the next tick's.
    fn on_late_composed(&mut self, swap_interval: i32, turbo: bool) {
        self.on_composed(swap_interval, turbo);
        self.pulsed_early = true;
    }

    /// Whether the current tick pulses `VSync`. A tick whose pulse already went
    /// out with a late frame stays silent unless it composes a frame itself, so
    /// titles that count `VSync` pulses do not run fast.
    const fn take_pulse(&mut self, composed: bool) -> bool {
        let pulsed_early = self.pulsed_early;
        self.pulsed_early = false;
        composed || !pulsed_early
    }
}

/// Politely defers early-boot `VSync` pulses while a cold-JIT compile burst is
/// active so sibling asset-loader threads stay ahead of frame-counted boot state
/// machines.
///
/// A boot ends after its first [`Self::MAX_FRAMES`] frames (composed or direct) or
/// [`Self::MAX_TICKS`] pulses, whichever comes first, and all of its deferrals
/// together take no longer than [`Self::BUDGET`]: a loading screen that presents
/// nothing while it compiles must not be slowed down for as long as it runs.
struct BootJitDeferral {
    /// Frames presented outside the binder.
    direct_frames: Arc<AtomicU64>,
    /// `VSync` pulses so far, with or without a frame.
    ticks: u64,
    /// How much longer this boot may be deferred.
    remaining: Duration,
}

impl BootJitDeferral {
    /// Quiesce window (10 ms) after the most recent cold-JIT compile during early
    /// boot so consecutive compiles do not leak premature `VSync` ticks.
    const QUIESCE_NS: u64 = 10_000_000;
    /// Maximum per-tick deferral while waiting for an early-boot cold-JIT burst.
    const MAX_DEFER: Duration = Duration::from_millis(400);
    /// Maximum deferral of one boot in total.
    const BUDGET: Duration = Duration::from_millis(1500);
    /// Number of frames after which a title is past its boot.
    const MAX_FRAMES: u64 = 40;
    /// Number of pulses after which a title is past its boot even if it has not
    /// presented [`Self::MAX_FRAMES`] frames (10 s at 60 Hz).
    const MAX_TICKS: u64 = 600;

    const fn new(direct_frames: Arc<AtomicU64>) -> Self {
        Self {
            direct_frames,
            ticks: 0,
            remaining: Self::BUDGET,
        }
    }

    /// Wait for an active cold-JIT burst to end if the title, which has presented
    /// `boot_frames` frames through the binder, is still booting. Returns `true` if
    /// deferred.
    fn defer(
        &mut self,
        boot_frames: u64,
        stop_thread: &AtomicBool,
        sleep_timer: &ryujinx_common::system_interop::HighResSleepTimer,
    ) -> bool {
        use ryujinx_common::performance_counter::PerformanceCounter;
        let direct_frames = self.direct_frames.load(Ordering::Acquire);
        if boot_frames.saturating_add(direct_frames) >= Self::MAX_FRAMES
            || self.ticks >= Self::MAX_TICKS
            || self.remaining.is_zero()
            || !PerformanceCounter::is_jit_compile_burst_active(Self::QUIESCE_NS)
        {
            return false;
        }
        let started = std::time::Instant::now();
        let limit = Self::MAX_DEFER.min(self.remaining);
        while PerformanceCounter::is_jit_compile_burst_active(Self::QUIESCE_NS)
            && !stop_thread.load(Ordering::Acquire)
            && started.elapsed() < limit
        {
            sleep_timer.sleep(Duration::from_millis(2));
        }
        self.remaining = self.remaining.saturating_sub(started.elapsed());
        true
    }

    /// Pulse `VSync` on `displays`, counting the tick.
    fn pulse(&mut self, displays: &SharedDisplay) {
        self.ticks = self.ticks.saturating_add(1);
        displays.lock().signal_all_vsync();
    }
}

/// Drives `SurfaceFlinger` display composition and vsync at the console's
/// native refresh rate (60 Hz by default, up to 120 Hz on Switch 2) on a
/// dedicated thread.
///
/// The analogue of C# `SurfaceFlinger.HandleComposition`, which composes at
/// most one queued buffer per `swap_interval` `VSyncs` and pulses the one
/// `Horizon.VsyncEvent` once per refresh. A guest blocked on
/// `GetDisplayVsyncEvent` or `IHOSBinderDriver`'s buffer-free event paces at
/// the console's native refresh cadence (`refresh / swap_interval`) instead of
/// spinning unboundedly. Dropping the compositor stops and joins the thread, so
/// it lives exactly as long as the guest run it backs.
pub struct VsyncCompositor {
    stop: Arc<AtomicBool>,
    control: Arc<CompositorControl>,
    displays: Option<SharedDisplay>,
    handle: Option<JoinHandle<()>>,
}

impl VsyncCompositor {
    /// Original Switch (`NX`) display refresh rate (60 Hz).
    pub const SWITCH1_REFRESH_HZ: u32 = 60;
    /// Refresh rate (60 Hz) a Nintendo Switch 2 (`Ounce`) title starts at.
    pub const SWITCH2_DEFAULT_REFRESH_HZ: u32 = 60;
    /// Nintendo Switch 2 (`Ounce`) maximum display refresh rate (120 Hz).
    pub const SWITCH2_MAX_REFRESH_HZ: u32 = 120;
    /// The default display refresh cadence at 60 Hz (16.666 ms per frame).
    const FRAME_INTERVAL_NS: u64 = 16_666_667;
    /// The Switch 2 display maximum refresh cadence at 120 Hz (8.333 ms per frame).
    pub const SWITCH2_FRAME_INTERVAL_NS: u64 = 8_333_333;
    /// How long before a refresh tick to stop waiting for a late frame, so the
    /// coarse `park_timeout` never overshoots the tick itself. A frame queued
    /// after that is composed on the tick.
    const LATE_FRAME_GUARD: Duration = Duration::from_millis(2);

    /// The display refresh rate in Hz a Switch 2 or Switch 1 title starts at.
    ///
    /// Both are 60 Hz. `GSV` does not negotiate a display mode or present interval
    /// yet, and a Switch 2 title locked to 60 FPS by counting `VSync` pulses would
    /// run at twice its speed at [`Self::SWITCH2_MAX_REFRESH_HZ`]. Use
    /// [`CompositorControl::set_native_refresh_hz`] to raise the rate live.
    #[must_use]
    pub const fn native_refresh_hz(switch2: bool) -> u32 {
        if switch2 {
            Self::SWITCH2_DEFAULT_REFRESH_HZ
        } else {
            Self::SWITCH1_REFRESH_HZ
        }
    }

    /// Wait until `next_vsync_wall` (one `wall_interval_ns` real-time display
    /// refresh tick, never stalled by background or sibling-thread JIT
    /// compilation) or until `stop` is raised, advancing `next_vsync_wall` in
    /// lockstep.
    fn wait_next_vsync(
        stop: &AtomicBool,
        next_vsync_wall: &mut std::time::Instant,
        wall_interval_ns: u64,
        timer: &ryujinx_common::system_interop::HighResSleepTimer,
    ) {
        static SPIN_MARGIN_US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let interval = Duration::from_nanos(wall_interval_ns.max(1_000_000));
        // Sleep via a high-resolution waitable timer for the bulk of the
        // interval and briefly spin only for the final margin (50 us on <=6
        // thread hosts, 250 us on larger hosts; capped to 1/8 of the frame
        // interval) so host wake jitter never overshoots display deadlines AND
        // 120/144 Hz pacing never burns a full CPU core spinning on 4-6 core
        // hosts.
        let max_spin_us = *SPIN_MARGIN_US.get_or_init(|| {
            let host_threads =
                std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
            if host_threads <= 6 { 50 } else { 250 }
        });
        let spin_margin = Duration::from_micros(max_spin_us).min(interval / 8);
        while !stop.load(Ordering::Acquire) {
            let now = std::time::Instant::now();
            let Some(remaining) = next_vsync_wall.checked_duration_since(now) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            if let Some(sleep_dur) = remaining.checked_sub(spin_margin) {
                if !sleep_dur.is_zero() {
                    timer.sleep(sleep_dur);
                    continue;
                }
            }
            std::hint::spin_loop();
        }
        let now = std::time::Instant::now();
        *next_vsync_wall += interval;
        // After a long stall/pause, snap forward so we don't burst back-to-back
        // VSync pulses trying to catch up.
        if now.saturating_duration_since(*next_vsync_wall) > interval.saturating_mul(3)
            || *next_vsync_wall <= now
        {
            *next_vsync_wall = now + interval;
        }
    }

    /// Wait for a frame that missed its refresh tick and compose it as soon as
    /// it is queued, returning its `swap_interval`. Gives up shortly before
    /// `next_vsync_wall`, or right away if there is no layer to queue it on.
    fn compose_late_frame(
        stop: &AtomicBool,
        displays: &SharedDisplay,
        pacing: SwapPacing,
        next_vsync_wall: std::time::Instant,
        wall_interval_ns: u64,
    ) -> Option<i32> {
        let guard = Self::LATE_FRAME_GUARD.min(Duration::from_nanos(wall_interval_ns) / 4);
        {
            let mut d = displays.lock();
            if d.layer_count() == 0 {
                return None;
            }
            d.set_unpark_on_queue(true);
        }
        let composed = loop {
            if stop.load(Ordering::Acquire) {
                break None;
            }
            // Also covers a frame queued before `unpark_on_queue` was armed.
            let composed = super::binder::compose_due_layers(displays, pacing);
            if composed.is_some() {
                break composed;
            }
            let park = next_vsync_wall
                .saturating_duration_since(std::time::Instant::now())
                .saturating_sub(guard);
            if park.is_zero() {
                break None;
            }
            thread::park_timeout(park);
        };
        displays.lock().set_unpark_on_queue(false);
        composed
    }

    /// Start a thread that pulses `vsync` once per frame until the returned
    /// guard is dropped.
    ///
    /// # Panics
    ///
    /// Panics if the host cannot spawn the compositor thread.
    #[must_use]
    pub fn start(vsync: ServiceEvent) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("vsync-compositor".to_owned())
            .spawn(move || {
                ryujinx_common::system_interop::boost_current_thread_priority();
                let _timer_guard = ryujinx_common::system_interop::TimerResolutionGuard::new(1);
                let sleep_timer = ryujinx_common::system_interop::HighResSleepTimer::new();
                let mut next_vsync_wall =
                    std::time::Instant::now() + Duration::from_nanos(Self::FRAME_INTERVAL_NS);
                while !stop_thread.load(Ordering::Acquire) {
                    vsync.signal();
                    Self::wait_next_vsync(
                        &stop_thread,
                        &mut next_vsync_wall,
                        Self::FRAME_INTERVAL_NS,
                        &sleep_timer,
                    );
                }
            })
            .expect("spawn vsync compositor thread");
        let control = Arc::new(CompositorControl::new(VSyncMode::Switch, 60, 2.0));
        Self {
            stop,
            control,
            displays: None,
            handle: Some(handle),
        }
    }

    /// Returns the shared live [`CompositorControl`] handle for mid-game `VSync`,
    /// Turbo, and Pause toggling.
    #[must_use]
    pub fn control(&self) -> Arc<CompositorControl> {
        Arc::clone(&self.control)
    }

    /// Start the `SurfaceFlinger` compositor thread bound to `displays`,
    /// composing queued layer buffers in lockstep with the console's native
    /// `VSync` and each buffer's `swap_interval` (on Switch 1: `1` = 60 FPS,
    /// `2` = 30 FPS, `0` = unbounded) while pulsing `displays`'s `VSync` event
    /// every refresh.
    ///
    /// Mirrors C# `SurfaceFlinger.HandleComposition` (`SurfaceFlinger.cs:342`).
    ///
    /// # Panics
    ///
    /// Panics if the host cannot spawn the compositor thread.
    #[must_use]
    pub fn start_for_displays(displays: SharedDisplay) -> Self {
        Self::start_for_displays_with_mode(
            displays,
            ryujinx_common::configuration::VSyncMode::Switch,
            60,
        )
    }

    /// Start the `SurfaceFlinger` compositor thread with an explicit host
    /// [`VSyncMode`] (`Switch`,
    /// `Unbounded`, or `Custom` at `custom_vsync_hz` Hz).
    ///
    /// Mirrors C# `SurfaceFlinger.HandleComposition` + `UpdateVSyncInterval`.
    ///
    /// # Panics
    ///
    /// Panics if the host cannot spawn the compositor thread.
    #[must_use]
    pub fn start_for_displays_with_mode(
        displays: SharedDisplay,
        vsync_mode: VSyncMode,
        custom_vsync_hz: u32,
    ) -> Self {
        let native_refresh_hz = Self::native_refresh_hz(displays.lock().switch2);
        Self::start_for_displays_with_control(
            displays,
            Arc::new(CompositorControl::with_native_refresh_hz(
                vsync_mode,
                native_refresh_hz,
                custom_vsync_hz,
                2.0,
            )),
        )
    }

    /// Start the `SurfaceFlinger` compositor thread driven by a live shared
    /// [`CompositorControl`] block (supporting runtime `VSync` cycling, Turbo
    /// Mode, and Pause/Resume).
    ///
    /// # Panics
    ///
    /// Panics if the host cannot spawn the compositor thread.
    #[must_use]
    pub fn start_for_displays_with_control(
        displays: SharedDisplay,
        control: Arc<CompositorControl>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let control_thread = Arc::clone(&control);
        let displays_thread = Arc::clone(&displays);
        let direct_frames = {
            let mut d = displays.lock();
            d.set_compositor_active(true);
            d.set_compositor_control(Some(Arc::clone(&control)));
            d.direct_frames_counter()
        };

        let handle = thread::Builder::new()
            .name("vsync-compositor".to_owned())
            .spawn(move || {
                use ryujinx_common::performance_counter::PerformanceCounter;
                ryujinx_common::system_interop::boost_current_thread_priority();
                let _timer_guard = ryujinx_common::system_interop::TimerResolutionGuard::new(1);
                let sleep_timer = ryujinx_common::system_interop::HighResSleepTimer::new();
                displays_thread
                    .lock()
                    .set_compositor_thread(Some(thread::current()));
                let (init_unbounded, init_wall_interval_ns) = control_thread.effective_pacing();
                let mut cadence = SwapCadence::new(i32::from(!init_unbounded));
                // Counts frames composed from the binder only: a Switch 2 frame
                // presented outside it must not start `in_boot_pacing` below.
                let mut boot_frames: u64 = 0;
                let mut boot_jit = BootJitDeferral::new(Arc::clone(&direct_frames));
                let mut last_direct_frames = direct_frames.load(Ordering::Acquire);
                let mut next_vsync_wall =
                    std::time::Instant::now() + Duration::from_nanos(init_wall_interval_ns);

                while !stop_thread.load(Ordering::Acquire) {
                    if control_thread.paused() {
                        PerformanceCounter::set_speed_multiplier(1.0);
                        thread::sleep(Duration::from_millis(10));
                        let (_, wall_interval_ns) = control_thread.effective_pacing();
                        next_vsync_wall =
                            std::time::Instant::now() + Duration::from_nanos(wall_interval_ns);
                        continue;
                    }

                    // Keep the global guest CPU tick-rate (`CNTPCT_EL0`,
                    // `svcGetSystemTick`, `KTimeManager`) in lockstep with
                    // Turbo Mode so game logic, timers, and VSync accelerate
                    // coherently without double-scaling.
                    PerformanceCounter::set_speed_multiplier(
                        control_thread.active_speed_multiplier(),
                    );
                    let (force_unbounded, wall_interval_ns) = control_thread.effective_pacing();
                    let turbo_active = control_thread.turbo_enabled();

                    // During initial boot (frames 1..20), even in Unbounded mode,
                    // pace via the native `swap_interval` Switch loop so 30 Hz
                    // (`swap_interval = 2`) frame-counted boot loaders (e.g.
                    // Pokémon Legends: Z-A) finish async RomFS/JIT initialization
                    // before advancing past early title screens. Frame 0 stays on
                    // the immediate-wakeup path so TTFF has zero added latency,
                    // and frames `>= 20` run at full Unbounded speed.
                    let in_boot_pacing = force_unbounded && boot_frames > 0 && boot_frames < 20;
                    if (force_unbounded && !in_boot_pacing)
                        || (!force_unbounded && cadence.swap_interval == 0)
                    {
                        // Host VSync Unbounded (frame 0 or steady state >= 20) or
                        // guest `swap_interval == 0`: keep `unpark_on_queue` armed
                        // for the whole unbounded phase so a `QueueBuffer` arriving
                        // between `compose_due_layers` and `park_timeout` never loses
                        // a wakeup token.
                        displays_thread.lock().set_unpark_on_queue(true);
                        let composed = super::binder::compose_due_layers(
                            &displays_thread,
                            SwapPacing::Immediate,
                        );
                        if let Some(next_si) = composed {
                            boot_frames = boot_frames.saturating_add(1);
                            if !force_unbounded {
                                cadence.on_composed(next_si, false);
                            } else if boot_frames < 20 {
                                cadence.on_composed(next_si.max(1), false);
                            }
                            let _ = boot_jit.defer(boot_frames, &stop_thread, &sleep_timer);
                            boot_jit.pulse(&displays_thread);
                            if (!force_unbounded && cadence.swap_interval > 0)
                                || (force_unbounded && boot_frames < 20)
                            {
                                displays_thread.lock().set_unpark_on_queue(false);
                            }
                            next_vsync_wall =
                                std::time::Instant::now() + Duration::from_nanos(wall_interval_ns);
                            if force_unbounded && boot_frames < 20 {
                                Self::wait_next_vsync(
                                    &stop_thread,
                                    &mut next_vsync_wall,
                                    wall_interval_ns,
                                    &sleep_timer,
                                );
                            }
                            continue;
                        }
                        // A Switch 2 frame presented outside the binder has just
                        // pulsed VSync itself; the fallback below is only due
                        // once a whole interval passes without another.
                        let cur_direct = direct_frames.load(Ordering::Acquire);
                        if cur_direct != last_direct_frames {
                            last_direct_frames = cur_direct;
                            next_vsync_wall =
                                std::time::Instant::now() + Duration::from_nanos(wall_interval_ns);
                        }
                        // No frame was queued yet (e.g. boot, loading screen, or
                        // mid-frame CPU/GPU work): pace fallback VSync signals at the
                        // real-time native cadence so games waiting on VSync never stall,
                        // while politely yielding during early-boot cold-JIT bursts.
                        if boot_jit.defer(boot_frames, &stop_thread, &sleep_timer) {
                            next_vsync_wall =
                                std::time::Instant::now() + Duration::from_nanos(wall_interval_ns);
                        }
                        let now = std::time::Instant::now();
                        if now >= next_vsync_wall {
                            boot_jit.pulse(&displays_thread);
                            next_vsync_wall = now + Duration::from_nanos(wall_interval_ns);
                        }
                        let wait = next_vsync_wall
                            .saturating_duration_since(now)
                            .min(Duration::from_nanos(Self::FRAME_INTERVAL_NS));
                        thread::park_timeout(wait.max(Duration::from_micros(250)));
                        continue;
                    }
                    last_direct_frames = direct_frames.load(Ordering::Acquire);
                    let mut d = displays_thread.lock();
                    d.set_unpark_on_queue(false);
                    d.begin_refresh();
                    let has_layers = d.layer_count() > 0;
                    drop(d);

                    let pacing = SwapPacing::per_tick(turbo_active);
                    let frame_due = cadence.tick();
                    let mut composed_this_tick = false;
                    if frame_due {
                        if let Some(next_si) =
                            super::binder::compose_due_layers(&displays_thread, pacing)
                        {
                            composed_this_tick = true;
                            boot_frames = boot_frames.saturating_add(1);
                            cadence.on_composed(next_si, turbo_active);
                        }
                    }

                    // Boot-only cold-JIT yield (first 40 frames) so sibling asset-loader
                    // threads compiling cold code stay ahead of frame-counted boot state
                    // machines (e.g. Pokémon Legends: Z-A `LanguageSelectText`); uses a
                    // 10 ms quiesce window so brief gaps between consecutive cold-JIT
                    // compiles do not leak premature VSync ticks. Zero cost on warm PPTC
                    // or once past initial boot (see `BootJitDeferral`).
                    if boot_jit.defer(boot_frames, &stop_thread, &sleep_timer) {
                        next_vsync_wall =
                            std::time::Instant::now() + Duration::from_nanos(wall_interval_ns);
                    }

                    if cadence.take_pulse(composed_this_tick) {
                        boot_jit.pulse(&displays_thread);
                    }

                    // Adaptive VSync (`Switch` and `Custom`): the frame due on
                    // this tick is late, so compose it the moment it is queued
                    // instead of on the next tick. Otherwise a title just below
                    // its target drops to the next divisor (55 -> 30 FPS,
                    // 28.5 -> 20 FPS). Ticks skipped by `swap_interval` do not
                    // count as late, which keeps fast titles at exactly 60/30 Hz.
                    // Without a layer (Switch 2 direct frames) none can be late.
                    if has_layers && frame_due && !composed_this_tick && !force_unbounded {
                        if let Some(next_si) = Self::compose_late_frame(
                            &stop_thread,
                            &displays_thread,
                            pacing,
                            next_vsync_wall,
                            wall_interval_ns,
                        ) {
                            boot_frames = boot_frames.saturating_add(1);
                            cadence.on_late_composed(next_si, turbo_active);
                            let _ = boot_jit.defer(boot_frames, &stop_thread, &sleep_timer);
                            boot_jit.pulse(&displays_thread);
                        }
                    }
                    Self::wait_next_vsync(
                        &stop_thread,
                        &mut next_vsync_wall,
                        wall_interval_ns,
                        &sleep_timer,
                    );
                }

                PerformanceCounter::set_speed_multiplier(1.0);
                displays_thread.lock().set_compositor_thread(None);
            })
            .expect("spawn vsync compositor thread");
        Self {
            stop,
            control,
            displays: Some(displays),
            handle: Some(handle),
        }
    }
}

impl Drop for VsyncCompositor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            // Wake the thread immediately if it is mid-`park_timeout`.
            handle.thread().unpark();
            let _ = handle.join();
        }
        ryujinx_common::performance_counter::PerformanceCounter::set_speed_multiplier(1.0);
        if let Some(displays) = self.displays.take() {
            let mut d = displays.lock();
            d.set_compositor_active(false);
            d.set_compositor_control(None);
            d.set_compositor_thread(None);
            // No tick follows to wake the guest threads still paced on one.
            for ev in d.direct_pace_waiters.drain(..) {
                ev.signal();
            }
        }
    }
}

/// Default number of buffer slots per layer.
pub const DEFAULT_LAYER_SLOTS: usize = 8;

/// The names of the displays the console exposes.
pub const DISPLAY_NAMES: [&str; 5] = ["Default", "External", "Edid", "Internal", "Null"];

/// Lifecycle state of a compositor layer (mirrors C# `SurfaceFlinger.LayerState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerState {
    /// Managed layer created via `am`/`IManagerDisplayService`, currently closed.
    ManagedClosed,
    /// Managed layer currently opened via `IApplicationDisplayService::OpenLayer`.
    ManagedOpened,
    /// Unmanaged stray layer created via `IApplicationDisplayService::CreateStrayLayer`.
    Stray,
}

/// A layer: a composited surface backed by a buffer queue.
#[derive(Debug)]
pub struct Layer {
    /// The display this layer belongs to.
    pub display_id: u64,
    /// Current managed/stray lifecycle state.
    pub state: LayerState,
    /// The layer's frame buffer queue (producer = guest, consumer = compositor).
    pub queue: BufferQueue,
    /// The refresh tick its next frame is due on, `None` before its first.
    due_tick: Option<u64>,
}

/// One open display and its layers.
#[derive(Debug)]
struct Display {
    name: String,
    layers: Vec<u64>,
}

/// Errors from display/layer operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DisplayError {
    /// The requested display name is not one the console exposes.
    #[error("unknown display name")]
    UnknownDisplay,
    /// The display/layer id does not refer to an open object.
    #[error("invalid display or layer id")]
    InvalidId,
    /// The display is already open (C# `ResultCode.AlreadyOpened`).
    #[error("display already opened")]
    AlreadyOpened,
}

/// The display manager: opens displays and their layers.
#[derive(Debug, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct DisplayManager {
    /// Compositor-side displays (where layers live) -- C# `SurfaceFlinger`.
    displays: HashMap<u64, Display>,
    /// Displays the guest holds open -- C# `IApplicationDisplayService`'s
    /// `_openDisplays`, tracked apart from the compositor: `am` managed layers
    /// use the compositor without marking any display guest-open.
    open: std::collections::HashSet<u64>,
    layers: HashMap<u64, Layer>,
    next_layer_id: u64,
    /// The internal display managed layers are created on (opened on first use).
    internal_display: Option<u64>,
    /// The single display vsync event, shared by every `GetDisplayVsyncEvent`
    /// handle and pulsed once per frame by the compositor (mirrors the one
    /// `Horizon.VsyncEvent` that `SurfaceFlinger` signals). The guest clears it
    /// after each wait, so a periodic signal paces its frame loop at ~60 Hz.
    vsync_event: ServiceEvent,
    /// Live control block of the active [`VsyncCompositor`], if any.
    compositor_control: Option<Arc<CompositorControl>>,
    /// Number of frames presented outside the binder (Switch 2 `Display::228` /
    /// `229`) that have finished, in any `VSync` mode. Shared with the compositor
    /// thread, which reads it without locking the display manager.
    direct_frames_completed: Arc<AtomicU64>,
    /// Additional vsync listeners registered by Switch 2 `GsvDisplaySession`
    /// (`Display::261`), pulsed in lockstep with `vsync_event`.
    vsync_listeners: Vec<ServiceEvent>,
    /// Number of `VSync` pulses so far: the refresh grid that frames presented
    /// outside the binder are paced on.
    vsync_tick: u64,
    /// One-shot events of the guest threads that wait for the next `VSync` pulse
    /// after presenting a frame outside the binder.
    direct_pace_waiters: Vec<ServiceEvent>,
    /// Number of refresh ticks the compositor has started, which the layers'
    /// `swap_interval`s are counted in.
    refresh_tick: u64,
    /// Whether a [`VsyncCompositor`] bound to this display manager is actively
    /// driving `SurfaceFlinger` composition at 60 Hz / `swap_interval`.
    compositor_active: bool,
    /// Thread handle of the active [`VsyncCompositor`] so `QueueBuffer` can
    /// wake it promptly when `swap_interval == 0`.
    compositor_thread: Option<thread::Thread>,
    /// Whether `QueueBuffer` should immediately unpark `compositor_thread`
    /// (`true` only while the compositor is waiting for a frame rather than for
    /// the next refresh tick).
    unpark_on_queue: bool,
    /// The GPU syncpoint surface the consumer's fence gating reads (C#
    /// `SurfaceFlinger` reaching `_device.Gpu.Synchronization` through the
    /// device it was built with). `None` on the headless/no-GPU boot, where
    /// queued buffers recycle immediately.
    gpu_syncpoints: Option<Arc<dyn crate::services::syncpoints::GpuSyncpoints>>,
    /// The GPU command backend the consumer interrupts after scan-out (C#
    /// `_device.Gpu.GPFifo.Interrupt()`).
    gpu_backend: Option<Arc<dyn crate::services::gpu_backend::GpuChannelBackend>>,
    /// Shared `nvmap` table (shared with `nvdrv` sessions) used to resolve
    /// queued `NvGraphicBuffer` handles to guest CPU addresses for presentation.
    nvmap: Option<Arc<Mutex<super::nvmap::NvMap>>>,
    /// Whether the console is currently docked (`1920x1080` on Switch 1,
    /// `3840x2160` on Switch 2) vs handheld (`1280x720` / `1920x1080`).
    docked: bool,
    /// Whether the booted application is a Switch 2 (`Ounce`) title, enabling
    /// native 4K (`3840x2160`) docked / 1080p (`1920x1080`) handheld modes.
    switch2: bool,
}

impl DisplayManager {
    /// Create an empty display manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets whether the console is currently docked or handheld.
    pub const fn set_docked(&mut self, docked: bool) {
        self.docked = docked;
    }

    /// Enables or disables Switch 2 (`Ounce`) native 4K docked (`3840x2160`)
    /// and 1080p handheld (`1920x1080`) display modes.
    pub const fn set_switch2(&mut self, switch2: bool) {
        self.switch2 = switch2;
    }

    /// Returns whether the console is currently docked.
    #[must_use]
    pub const fn is_docked(&self) -> bool {
        self.docked
    }

    /// Returns the docked resolution (`3840x2160` on Switch 2, `1920x1080` on Switch 1).
    #[must_use]
    pub const fn docked_resolution(&self) -> (u64, u64) {
        if self.switch2 {
            DOCKED_RESOLUTION_S2
        } else {
            DOCKED_RESOLUTION
        }
    }

    /// Returns the active display resolution (`3840x2160` docked / `1920x1080`
    /// handheld on Switch 2; `1920x1080` docked / `1280x720` handheld on Switch 1).
    #[must_use]
    pub const fn resolution(&self) -> (u64, u64) {
        match (self.switch2, self.docked) {
            (true, true) => DOCKED_RESOLUTION_S2,
            (true, false) | (false, true) => DOCKED_RESOLUTION,
            (false, false) => HANDHELD_RESOLUTION,
        }
    }

    /// Returns the display refresh rate reported to the guest in Hz: the active
    /// compositor's native rate, or else the default one of the console generation
    /// (see [`VsyncCompositor::native_refresh_hz`]).
    #[must_use]
    pub fn refresh_rate_hz(&self) -> u32 {
        self.compositor_control.as_ref().map_or_else(
            || VsyncCompositor::native_refresh_hz(self.switch2),
            |control| control.native_refresh_hz(),
        )
    }

    /// Attach the live GPU to the compositor: the syncpoint surface fence
    /// gating waits on and the command backend it interrupts after scan-out.
    /// The C# analogue is `SurfaceFlinger` being constructed over the `Switch`
    /// device whose `Gpu` it presents through.
    pub fn set_gpu(
        &mut self,
        syncpoints: Arc<dyn crate::services::syncpoints::GpuSyncpoints>,
        backend: Arc<dyn crate::services::gpu_backend::GpuChannelBackend>,
    ) {
        self.gpu_syncpoints = Some(syncpoints);
        self.gpu_backend = Some(backend);
    }

    /// Attach the process's shared `nvmap` table so `SurfaceFlinger` can resolve
    /// `NvGraphicBuffer` handles to guest CPU addresses when presenting frames.
    pub fn set_nvmap(&mut self, nvmap: Arc<Mutex<super::nvmap::NvMap>>) {
        self.nvmap = Some(nvmap);
    }

    /// The shared `nvmap` table, if attached.
    #[must_use]
    pub fn nvmap(&self) -> Option<Arc<Mutex<super::nvmap::NvMap>>> {
        self.nvmap.clone()
    }

    /// The attached GPU's syncpoint surface (`None` on the headless boot).
    #[must_use]
    pub fn gpu_syncpoints(&self) -> Option<Arc<dyn crate::services::syncpoints::GpuSyncpoints>> {
        self.gpu_syncpoints.clone()
    }

    /// The attached GPU's command backend (`None` on the headless boot).
    #[must_use]
    pub fn gpu_backend(&self) -> Option<Arc<dyn crate::services::gpu_backend::GpuChannelBackend>> {
        self.gpu_backend.clone()
    }

    /// A clone of the shared vsync event, for handing to a guest (the
    /// `GetDisplayVsyncEvent` handle) or to the compositor driver thread.
    #[must_use]
    pub fn vsync_event(&self) -> ServiceEvent {
        self.vsync_event.clone()
    }

    /// Register an auxiliary vsync event listener pulsed on every compositor `VSync` tick.
    pub fn register_vsync_listener(&mut self, event: ServiceEvent) {
        self.vsync_listeners.push(event);
    }

    /// Advance the refresh tick, then signal the primary vsync event, all registered
    /// auxiliary vsync listeners and the guest threads paced on this tick.
    pub fn signal_all_vsync(&mut self) {
        self.vsync_tick = self.vsync_tick.saturating_add(1);
        self.vsync_event.signal();
        for ev in &self.vsync_listeners {
            ev.signal();
        }
        for ev in self.direct_pace_waiters.drain(..) {
            ev.signal();
        }
    }

    /// Whether a [`VsyncCompositor`] is currently driving `SurfaceFlinger`
    /// composition for this display manager.
    #[must_use]
    pub const fn is_compositor_active(&self) -> bool {
        self.compositor_active
    }

    /// Record whether a [`VsyncCompositor`] is actively composing layers.
    pub(crate) const fn set_compositor_active(&mut self, active: bool) {
        self.compositor_active = active;
    }

    /// Store or clear the active [`VsyncCompositor`]'s live control block.
    pub(crate) fn set_compositor_control(&mut self, control: Option<Arc<CompositorControl>>) {
        self.compositor_control = control;
    }

    /// Report that a frame presented outside the binder (Switch 2 `Display::228`
    /// / `229`) finished. The compositor never sees such a frame, so with `VSync`
    /// unbounded its completion has to pulse `VSync` here: the compositor's own
    /// fallback pulses would cap the guest at the native refresh rate. Frames count
    /// towards the end of the boot-time JIT deferral in every `VSync` mode.
    pub(crate) fn notify_direct_frame_complete(&mut self) {
        self.direct_frames_completed.fetch_add(1, Ordering::AcqRel);
        let unbounded = self
            .compositor_control
            .as_ref()
            .is_some_and(|c| c.vsync_mode() == VSyncMode::Unbounded && !c.paused());
        if !unbounded {
            return;
        }
        self.signal_all_vsync();
        if let Some(thread) = &self.compositor_thread {
            thread.unpark();
        }
    }

    /// Pace a frame presented outside the binder (Switch 2 `Display::228` / `229`)
    /// to one per refresh tick. `last_tick` is the tick that the layer's previous
    /// frame counted for, `None` before its first.
    ///
    /// Returns the event to park the presenting guest thread on and a timeout in
    /// nanoseconds, in case the compositor stalls or is paused meanwhile. Returns
    /// `None` if the thread may go on right away: nothing paces it (no compositor,
    /// paused, or `VSync` unbounded), or a tick has passed since the previous frame.
    /// The latter keeps a title just below the refresh rate from dropping to the
    /// next divisor (55 -> 30 FPS).
    pub(crate) fn pace_direct_frame(
        &mut self,
        last_tick: &mut Option<u64>,
    ) -> Option<(ServiceEvent, u64)> {
        if !self.compositor_active {
            return None;
        }
        let control = self.compositor_control.as_ref()?;
        if control.paused() {
            return None;
        }
        let (unbounded, interval_ns) = control.effective_pacing();
        if unbounded {
            *last_tick = None;
            return None;
        }
        let cur = self.vsync_tick;
        if let Some(prev) = *last_tick {
            if cur <= prev {
                // The frame counts for the tick that ends the wait.
                *last_tick = Some(cur.saturating_add(1));
                let ev = ServiceEvent::new();
                self.direct_pace_waiters.push(ev.clone());
                return Some((ev, interval_ns.saturating_mul(4).max(100_000_000)));
            }
        }
        *last_tick = Some(cur);
        None
    }

    /// The live count of frames reported by [`Self::notify_direct_frame_complete`].
    pub(crate) fn direct_frames_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.direct_frames_completed)
    }

    /// Number of frames reported by [`Self::notify_direct_frame_complete`].
    #[cfg(test)]
    pub(crate) fn direct_frames_completed(&self) -> u64 {
        self.direct_frames_completed.load(Ordering::Acquire)
    }

    /// Number of listeners added by [`Self::register_vsync_listener`].
    #[cfg(test)]
    pub(crate) const fn vsync_listener_count(&self) -> usize {
        self.vsync_listeners.len()
    }

    /// Store or clear the active [`VsyncCompositor`] thread handle.
    pub(crate) fn set_compositor_thread(&mut self, thread: Option<thread::Thread>) {
        self.compositor_thread = thread;
    }

    /// Enable or disable immediate unpark on `QueueBuffer` (only enabled while
    /// the compositor waits for a frame in unbounded mode or for a late one).
    pub(crate) const fn set_unpark_on_queue(&mut self, enable: bool) {
        self.unpark_on_queue = enable;
    }

    /// Wake the active [`VsyncCompositor`] thread if it is waiting for a frame.
    pub(crate) fn notify_buffer_queued(&self) {
        if self.unpark_on_queue {
            if let Some(thread) = &self.compositor_thread {
                thread.unpark();
            }
        }
    }

    /// Start the next refresh tick.
    const fn begin_refresh(&mut self) {
        self.refresh_tick = self.refresh_tick.saturating_add(1);
    }

    /// The layers whose next frame is due by now, sorted newest-first so the
    /// compositor prioritizes the active render layer (matching C#
    /// `SurfaceFlinger.RenderLayerId`).
    pub(crate) fn due_layers(&self, pacing: SwapPacing) -> Vec<u64> {
        let mut ids: Vec<u64> = self
            .layers
            .iter()
            .filter(|(_, layer)| {
                pacing == SwapPacing::Immediate
                    || layer.due_tick.is_none_or(|due| due <= self.refresh_tick)
            })
            .map(|(&id, _)| id)
            .collect();
        ids.sort_unstable_by(|a, b| b.cmp(a));
        ids
    }

    /// Schedule the next frame of each layer that was just composed (its id and
    /// its buffer's `swap_interval`). Returns the number of ticks until the first
    /// layer is due, or `0` if none of the composed ones is bounded.
    pub(crate) fn record_composed(&mut self, composed: &[(u64, i32)], pacing: SwapPacing) -> i32 {
        for &(layer_id, swap_interval) in composed {
            let ticks = if pacing == SwapPacing::EveryTick {
                1
            } else {
                swap_interval.max(1).unsigned_abs()
            };
            if let Some(layer) = self.layers.get_mut(&layer_id) {
                layer.due_tick = Some(self.refresh_tick.saturating_add(ticks.into()));
            }
        }
        if composed
            .iter()
            .all(|&(_, swap_interval)| swap_interval <= 0)
        {
            return 0;
        }
        let next = self
            .layers
            .values()
            .filter_map(|layer| layer.due_tick)
            .min();
        let ticks = next.map_or(1, |due| due.saturating_sub(self.refresh_tick));
        i32::try_from(ticks).unwrap_or(i32::MAX).max(1)
    }

    /// Pulse the vsync event -- the compositor's once-per-frame
    /// `Horizon.SignalVsync`. A guest waiting on the event proceeds; it clears
    /// the event before waiting again, so the next pulse paces the next frame.
    pub fn signal_vsync(&self) {
        self.vsync_event.signal();
    }

    /// Open the named display, returning its id. Mirrors `OpenDisplayImpl`: the
    /// id is the display's index in the fixed display table (`"Default"` is 0),
    /// and reopening an open display fails.
    ///
    /// # Errors
    ///
    /// [`DisplayError::UnknownDisplay`] if `name` is empty or not a known
    /// display; [`DisplayError::AlreadyOpened`] if it is already open.
    pub fn open_display(&mut self, name: &str) -> Result<u64, DisplayError> {
        let index = DISPLAY_NAMES
            .iter()
            .position(|&n| n == name)
            .ok_or(DisplayError::UnknownDisplay)?;
        // The display table has 5 entries, so the index always fits.
        let id = index as u64;
        if !self.open.insert(id) {
            return Err(DisplayError::AlreadyOpened);
        }
        self.ensure_display(id, name);
        Ok(id)
    }

    /// Make sure the compositor-side display `id` exists (layers can land on a
    /// display the guest has not opened -- `am` managed layers do).
    fn ensure_display(&mut self, id: u64, name: &str) {
        self.displays.entry(id).or_insert_with(|| Display {
            name: name.to_owned(),
            layers: Vec::new(),
        });
    }

    /// Release the guest's open mark on a display. Mirrors `CloseDisplay` (C#
    /// removes from `_openDisplays` only -- compositor layers are closed by
    /// their own commands).
    ///
    /// # Errors
    ///
    /// [`DisplayError::InvalidId`] if `display_id` is not open.
    pub fn close_display(&mut self, display_id: u64) -> Result<(), DisplayError> {
        if self.open.remove(&display_id) {
            Ok(())
        } else {
            Err(DisplayError::InvalidId)
        }
    }

    /// Create a layer on `display_id`, returning its id. The layer gets a fresh
    /// buffer queue with [`DEFAULT_LAYER_SLOTS`] slots. Mirrors `OpenLayer` /
    /// `CreateStrayLayer`.
    ///
    /// # Errors
    ///
    /// [`DisplayError::InvalidId`] if `display_id` is not open.
    pub fn open_layer(&mut self, display_id: u64) -> Result<u64, DisplayError> {
        self.create_layer_with_state(display_id, LayerState::Stray)
    }

    fn create_layer_with_state(
        &mut self,
        display_id: u64,
        state: LayerState,
    ) -> Result<u64, DisplayError> {
        let display = self
            .displays
            .get_mut(&display_id)
            .ok_or(DisplayError::InvalidId)?;
        self.next_layer_id += 1;
        let layer_id = self.next_layer_id;
        display.layers.push(layer_id);
        self.layers.insert(
            layer_id,
            Layer {
                display_id,
                state,
                queue: BufferQueue::new(DEFAULT_LAYER_SLOTS),
                due_tick: None,
            },
        );
        Ok(layer_id)
    }

    /// Open a previously created managed layer (`ManagedClosed -> ManagedOpened`).
    /// Mirrors C# `SurfaceFlinger.OpenLayer`.
    ///
    /// # Errors
    ///
    /// [`DisplayError::InvalidId`] if `layer_id` does not exist or is not in
    /// [`LayerState::ManagedClosed`].
    pub fn open_managed_layer(&mut self, layer_id: u64) -> Result<(), DisplayError> {
        let layer = self
            .layers
            .get_mut(&layer_id)
            .ok_or(DisplayError::InvalidId)?;
        if layer.state != LayerState::ManagedClosed {
            return Err(DisplayError::InvalidId);
        }
        layer.state = LayerState::ManagedOpened;
        Ok(())
    }

    /// Close an open layer without destroying a managed layer (`ManagedOpened -> ManagedClosed`).
    /// Mirrors C# `SurfaceFlinger.CloseLayer` so a guest can close and later re-open
    /// its managed layer (as Source Engine / Portal does during display setup).
    ///
    /// # Errors
    ///
    /// [`DisplayError::InvalidId`] if `layer_id` does not exist.
    pub fn close_managed_layer(&mut self, layer_id: u64) -> Result<(), DisplayError> {
        let layer = self
            .layers
            .get_mut(&layer_id)
            .ok_or(DisplayError::InvalidId)?;
        if layer.state == LayerState::ManagedOpened {
            layer.state = LayerState::ManagedClosed;
        }
        Ok(())
    }

    /// Destroy and remove a layer. Mirrors `DestroyManagedLayer` / `DestroyStrayLayer`.
    ///
    /// # Errors
    ///
    /// [`DisplayError::InvalidId`] if `layer_id` is not open.
    pub fn close_layer(&mut self, layer_id: u64) -> Result<(), DisplayError> {
        let layer = self
            .layers
            .remove(&layer_id)
            .ok_or(DisplayError::InvalidId)?;
        if let Some(display) = self.displays.get_mut(&layer.display_id) {
            display.layers.retain(|&l| l != layer_id);
        }
        // Nothing releases the layer's buffers any more.
        layer.queue.free_event().signal();
        Ok(())
    }

    /// The buffer queue of `layer_id`, for the binder transact path.
    #[must_use]
    pub fn layer_queue_mut(&mut self, layer_id: u64) -> Option<&mut BufferQueue> {
        self.layers.get_mut(&layer_id).map(|l| &mut l.queue)
    }

    /// Number of open layers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// The name of an open display.
    #[must_use]
    pub fn display_name(&self, display_id: u64) -> Option<&str> {
        self.displays.get(&display_id).map(|d| d.name.as_str())
    }

    /// The id of the internal display managed layers live on, opening the
    /// `"Default"` display on first use.
    fn internal_display(&mut self) -> u64 {
        if let Some(id) = self.internal_display {
            return id;
        }
        // Managed layers live on the compositor's "Default" display (index 0)
        // without marking it guest-open (C# `SurfaceFlinger.CreateLayer` never
        // touches `_openDisplays`).
        self.ensure_display(0, "Default");
        self.internal_display = Some(0);
        0
    }

    /// Create an `am` managed display layer on the internal display, returning its
    /// id. Mirrors `SurfaceFlinger.CreateLayer` for `am`'s managed layers, which
    /// share the same compositor as `vi`'s layers.
    pub fn create_managed_layer(&mut self) -> u64 {
        let display_id = self.internal_display();
        // The internal display is guaranteed open, so this cannot fail.
        self.create_layer_with_state(display_id, LayerState::ManagedClosed)
            .unwrap_or_default()
    }

    /// Create a stray display layer on the internal display, returning its id.
    /// Mirrors `SurfaceFlinger.CreateLayer(LayerState.Stray)`.
    pub fn create_stray_layer(&mut self) -> u64 {
        let display_id = self.internal_display();
        self.create_layer_with_state(display_id, LayerState::Stray)
            .unwrap_or_default()
    }
}

/// `vi`/`IApplicationDisplayService` command ids (this HLE subset).
mod vi_command {
    /// `GetRelayService() -> object<IHOSBinderDriver>`.
    pub const GET_RELAY_SERVICE: u32 = 100;
    /// `GetSystemDisplayService() -> object<ISystemDisplayService>`.
    pub const GET_SYSTEM_DISPLAY_SERVICE: u32 = 101;
    /// `GetManagerDisplayService() -> object<IManagerDisplayService>`.
    pub const GET_MANAGER_DISPLAY_SERVICE: u32 = 102;
    /// `GetIndirectDisplayTransactionService() -> object<IHOSBinderDriver>`.
    pub const GET_INDIRECT_DISPLAY_TRANSACTION_SERVICE: u32 = 103;
    /// `ListDisplays() -> (u64 count, buffer<nn::vi::DisplayInfo, 6>)`.
    pub const LIST_DISPLAYS: u32 = 1000;
    /// `OpenDisplay(name) -> display_id`.
    pub const OPEN_DISPLAY: u32 = 1010;
    /// `OpenDefaultDisplay() -> display_id` (== `OpenDisplay("Default")`).
    pub const OPEN_DEFAULT_DISPLAY: u32 = 1011;
    /// `CloseDisplay(display_id)`.
    pub const CLOSE_DISPLAY: u32 = 1020;
    /// `GetDisplayResolution(display_id) -> (u64 width, u64 height)`.
    pub const GET_DISPLAY_RESOLUTION: u32 = 1102;
    /// `OpenLayer(display_id) -> layer_id`.
    pub const OPEN_LAYER: u32 = 2020;
    /// `CloseLayer(layer_id)`.
    pub const CLOSE_LAYER: u32 = 2021;
    /// `CreateStrayLayer(u32 flags, u64 display_id) -> (u64 layer_id, u64 parcel_len, parcel)`.
    pub const CREATE_STRAY_LAYER: u32 = 2030;
    /// `DestroyStrayLayer(u64 layer_id)`.
    pub const DESTROY_STRAY_LAYER: u32 = 2031;
    /// `SetLayerScalingMode(u32 scaling_mode, u64 layer_id)`.
    pub const SET_LAYER_SCALING_MODE: u32 = 2101;
    /// `ConvertScalingMode(u32 source) -> u64 destination` (5.0.0+).
    pub const CONVERT_SCALING_MODE: u32 = 2102;
    /// `GetIndirectLayerImageMap(s64 w, s64 h, s64 handle, u64 aruid, pid) -> (s64 w, s64 h, buf)`.
    pub const GET_INDIRECT_LAYER_IMAGE_MAP: u32 = 2450;
    /// `GetIndirectLayerImageCropMap(...) -> (s64 w, s64 h, buf)`.
    pub const GET_INDIRECT_LAYER_IMAGE_CROP_MAP: u32 = 2451;
    /// `GetIndirectLayerImageRequiredMemoryInfo(u64 width, u64 height) -> (u64 size, u64 align)`.
    pub const GET_INDIRECT_LAYER_IMAGE_REQUIRED_MEMORY_INFO: u32 = 2460;
    /// `GetDisplayVsyncEvent(u64 display_id) -> handle<copy, event>`.
    pub const GET_DISPLAY_VSYNC_EVENT: u32 = 5202;
}

/// `IManagerDisplayService` command ids (this HLE subset).
mod manager_command {
    /// `GetDisplayResolution(u64 display_id) -> (u64 width, u64 height)`.
    pub const GET_DISPLAY_RESOLUTION: u32 = 1102;
    /// `CreateManagedLayer(u32, u64 display_id, u64 aruid) -> u64 layer_id`.
    pub const CREATE_MANAGED_LAYER: u32 = 2010;
    /// `DestroyManagedLayer(u64 layer_id)`.
    pub const DESTROY_MANAGED_LAYER: u32 = 2011;
    /// `AddToLayerStack(u32, u64)`.
    pub const ADD_TO_LAYER_STACK: u32 = 6000;
    /// `SetLayerVisibility(b8, u64)`.
    pub const SET_LAYER_VISIBILITY: u32 = 6002;
}

/// `ISystemDisplayService` command ids (this HLE subset).
mod system_command {
    /// `SetLayerZ(u64, u64)`.
    pub const SET_LAYER_Z: u32 = 2205;
    /// `SetLayerVisibility(b8, u64)`.
    pub const SET_LAYER_VISIBILITY: u32 = 2207;
    /// `GetDisplayMode(u64 display_id) -> nn::vi::DisplayModeInfo`.
    pub const GET_DISPLAY_MODE: u32 = 3200;
}

/// The resolution `vi` reports for a display in handheld (undocked) mode on Switch 1.
const HANDHELD_RESOLUTION: (u64, u64) = (1280, 720);

/// The resolution `vi` reports for a display in docked Switch 1 / handheld Switch 2 mode.
const DOCKED_RESOLUTION: (u64, u64) = (1920, 1080);

/// The resolution `vi` reports for a display in docked Switch 2 (`Ounce`) 4K TV mode.
const DOCKED_RESOLUTION_S2: (u64, u64) = (3840, 2160);

mod rc {
    use crate::services::result;
    /// An operation referenced an object that does not exist (`vi` module 114);
    /// also `vi` `InvalidArguments`.
    pub const ILLEGAL_OPERATION: u32 = result(114, 1);
    /// `vi` `InvalidLayerSize`: negative layer width or height.
    pub const INVALID_LAYER_SIZE: u32 = result(114, 4);
    /// `vi` `InvalidScalingMode`: a valid-but-unconvertible source scaling mode.
    pub const INVALID_SCALING_MODE: u32 = result(114, 6);
    /// `vi` `InvalidValue`: an unknown display name or id.
    pub const INVALID_VALUE: u32 = result(114, 7);
    /// `vi` `AlreadyOpened`: the display is already open.
    pub const ALREADY_OPENED: u32 = result(114, 9);
}

/// Reply for `OpenDisplay`/`OpenDefaultDisplay`, mirroring C# `OpenDisplayImpl`:
/// success writes the display id, an unknown/empty name is `InvalidValue`, and
/// reopening an open display is `AlreadyOpened`.
fn open_display_reply(result: Result<u64, DisplayError>) -> ServiceReply {
    match result {
        Ok(id) => ServiceReply::ok(id.to_le_bytes().to_vec()),
        Err(DisplayError::AlreadyOpened) => ServiceReply::err(rc::ALREADY_OPENED),
        Err(DisplayError::UnknownDisplay | DisplayError::InvalidId) => {
            ServiceReply::err(rc::INVALID_VALUE)
        }
    }
}

/// Which `vi` root port a [`ViService`] fronts.
///
/// Each root vends an `IApplicationDisplayService` through `GetDisplayService`,
/// but at a different command id: `vi:u` ([`Application`](Self::Application)) at
/// 0, `vi:s` ([`System`](Self::System)) at 1, `vi:m` ([`Manager`](Self::Manager))
/// at 2. Mirrors C# `IApplicationRootService` / `ISystemRootService` /
/// `IManagerRootService`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViPort {
    /// `vi:u` -- `IApplicationRootService`.
    Application,
    /// `vi:s` -- `ISystemRootService`.
    System,
    /// `vi:m` -- `IManagerRootService`.
    Manager,
}

impl ViPort {
    /// The `GetDisplayService` command id for this root port.
    #[must_use]
    const fn get_display_service_command(self) -> u32 {
        match self {
            Self::Application => 0,
            Self::System => 1,
            Self::Manager => 2,
        }
    }
}

/// A `vi` root service (`IApplicationRootService` / `ISystemRootService` /
/// `IManagerRootService`).
///
/// Its sole modelled command, `GetDisplayService`, vends an
/// [`ApplicationDisplayService`] sub-object over the shared display manager.
///
/// The command id depends on the port ([`ViPort`]); the `u32` argument (the
/// display-service "policy", e.g. privileged vs. not) is not modelled. Mirrors
/// C# `Ryujinx.HLE.HOS.Services.Vi` root services.
pub struct ViService {
    displays: SharedDisplay,
    port: ViPort,
    pending: Vec<Box<dyn IpcService>>,
}

impl ViService {
    /// Create a `vi` root service for `port` over a `displays` manager shared
    /// with `am`.
    #[must_use]
    pub fn with_manager(displays: SharedDisplay, port: ViPort) -> Self {
        Self {
            displays,
            port,
            pending: Vec::new(),
        }
    }

    /// The shared display manager backing this service.
    #[must_use]
    pub fn manager(&self) -> SharedDisplay {
        Arc::clone(&self.displays)
    }
}

impl IpcService for ViService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        if ctx.command_id == self.port.get_display_service_command() {
            self.pending
                .push(Box::new(ApplicationDisplayService::with_manager(
                    self.manager(),
                )));
            return ServiceReply::ok(vec![]);
        }
        ServiceReply::err(UNKNOWN_COMMAND)
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// The `vi` display service (`IApplicationDisplayService`): wraps the tested
/// [`DisplayManager`] as an [`IpcService`]. Vended by a [`ViService`] root
/// through `GetDisplayService`.
///
/// The live service passes the display name + parcels by guest-memory
/// descriptor and hands out sub-interfaces; here the name is carried inline and
/// display/layer ids are returned in the CMIF payload. The display/layer
/// lifecycle is the tested [`DisplayManager`] core. Mirrors C#
/// `Ryujinx.HLE.HOS.Services.Vi.RootService.IApplicationDisplayService`.
#[derive(Default)]
pub struct ApplicationDisplayService {
    displays: SharedDisplay,
    pending: Vec<Box<dyn IpcService>>,
    pending_events: Vec<ServiceEvent>,
}

impl ApplicationDisplayService {
    /// Create a display service over its own fresh display manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a display service over a `displays` manager shared with `am`.
    #[must_use]
    pub fn with_manager(displays: SharedDisplay) -> Self {
        Self {
            displays,
            ..Self::default()
        }
    }

    /// The shared display manager backing this service.
    #[must_use]
    pub fn manager(&self) -> SharedDisplay {
        Arc::clone(&self.displays)
    }
}

/// Build the reply for `ApplicationDisplayService::ListDisplays` (cmd `1000`).
///
/// Reports the primary `"Default"` display as a 0x60-byte `nn::vi::DisplayInfo`
/// struct, matching C# `ApplicationDisplayService.ListDisplays`.
fn list_displays_reply(ctx: &ServiceContext, docked_res: (u64, u64)) -> ServiceReply {
    const DISPLAY_INFO_SIZE: usize = 0x60;
    let max_entries = ctx
        .request
        .out_buffer(0)
        .filter(|&(_, sz)| sz > 0)
        .map_or(1, |(_, sz)| {
            usize::try_from(sz / DISPLAY_INFO_SIZE as u64).unwrap_or(1)
        });
    if max_entries == 0 {
        return ServiceReply::ok(0u64.to_le_bytes().to_vec());
    }
    let mut info = vec![0u8; DISPLAY_INFO_SIZE];
    info[..7].copy_from_slice(b"Default");
    info[0x40] = 1; // LayerLimitEnabled = true
    info[0x48..0x50].copy_from_slice(&1u64.to_le_bytes()); // LayerLimitMax = 1
    info[0x50..0x58].copy_from_slice(&docked_res.0.to_le_bytes()); // Width (1920 S1 / 3840 S2)
    info[0x58..0x60].copy_from_slice(&docked_res.1.to_le_bytes()); // Height (1080 S1 / 2160 S2)
    ServiceReply {
        output: 1u64.to_le_bytes().to_vec(),
        recv_data: info,
        ..ServiceReply::ok(vec![])
    }
}

impl IpcService for ApplicationDisplayService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        // GetSystemDisplayService (101) / GetManagerDisplayService (102) vend a
        // display sub-interface; GetRelayService (100) / GetIndirectDisplay-
        // TransactionService (103) vend the binder relay -- all over the same
        // shared compositor.
        match ctx.command_id {
            vi_command::GET_SYSTEM_DISPLAY_SERVICE => {
                self.pending
                    .push(Box::new(SystemDisplayService::new(self.manager())));
                return ServiceReply::ok(vec![]);
            }
            vi_command::GET_MANAGER_DISPLAY_SERVICE => {
                self.pending
                    .push(Box::new(ManagerDisplayService::new(self.manager())));
                return ServiceReply::ok(vec![]);
            }
            vi_command::GET_RELAY_SERVICE
            | vi_command::GET_INDIRECT_DISPLAY_TRANSACTION_SERVICE => {
                self.pending
                    .push(Box::new(HosBinderDriver::new(self.manager())));
                return ServiceReply::ok(vec![]);
            }
            // GetDisplayResolution(display_id) -> (u64 width, u64 height).
            vi_command::GET_DISPLAY_RESOLUTION => {
                let (width, height) = self.displays.lock().resolution();
                let mut out = width.to_le_bytes().to_vec();
                out.extend_from_slice(&height.to_le_bytes());
                return ServiceReply::ok(out);
            }
            // SetLayerScalingMode(scaling_mode, layer_id): C# converts the mode but
            // does nothing with it, so this is a Success no-op.
            vi_command::SET_LAYER_SCALING_MODE => return ServiceReply::ok(vec![]),
            // ConvertScalingMode(source) -> u64 destination. C# maps the source enum
            // to the destination enum, then only ScaleToWindow / PreserveAspectRatio
            // are accepted (others valid-but-rejected -> InvalidScalingMode; out of
            // range -> InvalidArguments).
            vi_command::CONVERT_SCALING_MODE => {
                let source = ctx.input.get(0..4).map_or(u32::MAX, |b| {
                    u32::from_le_bytes(b.try_into().expect("4 bytes"))
                });
                return match source {
                    2 => ServiceReply::ok(1u64.to_le_bytes().to_vec()), // ScaleToWindow -> ScaleToWindow
                    4 => ServiceReply::ok(4u64.to_le_bytes().to_vec()), // PreserveAspectRatio -> PreserveAspectRatio
                    0 | 1 | 3 => ServiceReply::err(rc::INVALID_SCALING_MODE), // None/Freeze/ScaleAndCrop
                    _ => ServiceReply::err(rc::ILLEGAL_OPERATION),            // InvalidArguments
                };
            }
            // GetIndirectLayerImageRequiredMemoryInfo(u64 width, u64 height) -> (u64 size, u64 alignment).
            // Matches C# `ApplicationDisplayService.GetIndirectLayerImageRequiredMemoryInfo`:
            // linear A8B8G8R8 surface with 64-byte pitch alignment, 64-row height alignment,
            // 0x1000 alignment, rounded up to a 0x20000-byte granularity.
            vi_command::GET_INDIRECT_LAYER_IMAGE_REQUIRED_MEMORY_INFO => {
                let Some(width) = ctx
                    .input
                    .get(0..8)
                    .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
                else {
                    return ServiceReply::err(rc::ILLEGAL_OPERATION);
                };
                let Some(height) = ctx
                    .input
                    .get(8..16)
                    .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
                else {
                    return ServiceReply::err(rc::ILLEGAL_OPERATION);
                };
                #[allow(clippy::cast_possible_truncation)]
                let (w, h) = (width as i32, height as i32);
                if w < 0 || h < 0 {
                    return ServiceReply::err(rc::INVALID_LAYER_SIZE);
                }
                let (size, alignment) = indirect_layer_a8b8g8r8_memory_info(w, h);
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&size.to_le_bytes());
                out.extend_from_slice(&alignment.to_le_bytes());
                return ServiceReply::ok(out);
            }
            // GetIndirectLayerImageMap(s64 w, s64 h, s64 handle, u64 aruid, pid) -> (s64 w, s64 h, buf)
            // GetIndirectLayerImageCropMap(f32 x, f32 y, f32 cw, f32 ch, s64 w, s64 h, s64 handle, u64 aruid) -> (s64 w, s64 h, buf)
            // When no library applet has drawn into the indirect layer, C# returns
            // `ViResult.Success` with `(0, 0)` (or zeroed output buffer).
            vi_command::GET_INDIRECT_LAYER_IMAGE_MAP
            | vi_command::GET_INDIRECT_LAYER_IMAGE_CROP_MAP => {
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&0i64.to_le_bytes());
                out.extend_from_slice(&0i64.to_le_bytes());
                return ServiceReply::ok(out);
            }
            _ => {}
        }
        let read_u64 = |offset: usize| {
            ctx.input
                .get(offset..offset + 8)
                .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        };
        let mut displays = self.displays.lock();
        match ctx.command_id {
            // ListDisplays() -> (u64 count, buffer<nn::vi::DisplayInfo, 6>).
            vi_command::LIST_DISPLAYS => list_displays_reply(ctx, displays.docked_resolution()),
            vi_command::OPEN_DISPLAY => {
                // C# `OpenDisplay` reads at most the first 8 bytes of the
                // `nn::vi::DisplayName` block, keeping only printable ASCII --
                // the rest of the 0x40-byte name buffer may be uninitialised.
                let name: String = ctx
                    .input
                    .iter()
                    .take(8)
                    .filter(|&&b| (0x20..0x7f).contains(&b))
                    .map(|&b| char::from(b))
                    .collect();
                open_display_reply(displays.open_display(&name))
            }
            // OpenDefaultDisplay() == OpenDisplayImpl("Default").
            vi_command::OPEN_DEFAULT_DISPLAY => {
                open_display_reply(displays.open_display("Default"))
            }
            vi_command::CLOSE_DISPLAY => {
                let Some(id) = read_u64(0) else {
                    return ServiceReply::err(rc::ILLEGAL_OPERATION);
                };
                // C# `CloseDisplay` reports `InvalidValue` for an unopened id.
                displays.close_display(id).map_or_else(
                    |_| ServiceReply::err(rc::INVALID_VALUE),
                    |()| ServiceReply::ok(vec![]),
                )
            }
            // OpenLayer(displayName[0x40], layerId u64, userId u64) ->
            // (u64 parcel_len, recv buffer = IGraphicBufferProducer parcel).
            // The caller passes the layer id it received from am
            // `CreateManagedDisplayLayer`; the parcel's binder id must be THAT
            // layer's producer (C# `SurfaceFlinger.OpenLayer(pid, layerId)`),
            // so the guest's binder transactions drive the same queue am
            // created. An unknown id is InvalidValue.
            vi_command::OPEN_LAYER => match read_u64(0x40) {
                Some(id) if displays.open_managed_layer(id).is_ok() => producer_reply(id),
                _ => ServiceReply::err(rc::INVALID_VALUE),
            },
            // CloseLayer(layer_id): closes a managed layer without destroying it
            // (`ManagedOpened -> ManagedClosed`) so the guest can re-open it later
            // (mirrors C# `SurfaceFlinger.CloseLayer`).
            vi_command::CLOSE_LAYER => {
                let Some(layer_id) = read_u64(0) else {
                    return ServiceReply::err(rc::ILLEGAL_OPERATION);
                };
                displays.close_managed_layer(layer_id).map_or_else(
                    |_| ServiceReply::err(rc::INVALID_VALUE),
                    |()| ServiceReply::ok(vec![]),
                )
            }
            // DestroyStrayLayer(layer_id): permanently removes a stray layer.
            vi_command::DESTROY_STRAY_LAYER => {
                let Some(layer_id) = read_u64(0) else {
                    return ServiceReply::err(rc::ILLEGAL_OPERATION);
                };
                displays.close_layer(layer_id).map_or_else(
                    |_| ServiceReply::err(rc::ILLEGAL_OPERATION),
                    |()| ServiceReply::ok(vec![]),
                )
            }
            // CreateStrayLayer(u32 flags, u64 display_id) -> (u64 layer_id, u64
            // parcel_len, parcel). Like OpenLayer but with no caller-supplied layer
            // id: mint a stray layer and return its id plus the producer parcel
            // (C# `SurfaceFlinger.CreateLayer(LayerState.Stray)`). Games create their
            // main framebuffer layer this way.
            vi_command::CREATE_STRAY_LAYER => {
                let layer_id = displays.create_stray_layer();
                let parcel = producer_parcel(layer_id);
                let len = u64::try_from(parcel.len()).unwrap_or(0);
                let mut out = layer_id.to_le_bytes().to_vec();
                out.extend_from_slice(&len.to_le_bytes());
                ServiceReply {
                    output: out,
                    recv_data: parcel,
                    ..ServiceReply::ok(vec![])
                }
            }
            // GetDisplayVsyncEvent(display_id) -> the shared display vsync event
            // as a copy handle; the guest waits on it once per frame and the
            // compositor pulses it (`Horizon.SignalVsync`). Mirrors C# returning
            // the one `Horizon.VsyncEvent` -- not signalled here.
            vi_command::GET_DISPLAY_VSYNC_EVENT => {
                let vsync = displays.vsync_event();
                drop(displays);
                self.pending_events.push(vsync);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Computes the `(size, alignment)` required for a linear `A8B8G8R8` indirect
/// layer of dimensions `width x height`, mirroring C#
/// `ApplicationDisplayService.GetA8B8G8R8LayerSize`.
#[allow(clippy::cast_sign_loss)]
const fn indirect_layer_a8b8g8r8_memory_info(width: i32, height: i32) -> (u64, u64) {
    const DEFAULT_ALIGNMENT: u64 = 0x1000;
    const DEFAULT_SIZE: u64 = 0x20000;

    let row_bytes = (width as u64).saturating_mul(4);
    let pitch = (row_bytes.saturating_add(63)) & !63;
    let aligned_height = ((height as u64).saturating_add(63)) & !63;
    let memory_size = pitch.saturating_mul(aligned_height);
    let required = (memory_size.saturating_add(DEFAULT_ALIGNMENT - 1)) & !(DEFAULT_ALIGNMENT - 1);
    let size = required.div_ceil(DEFAULT_SIZE).saturating_mul(DEFAULT_SIZE);
    (size, DEFAULT_ALIGNMENT)
}

/// The `vi` manager display service (`IManagerDisplayService`).
///
/// The privileged layer-management interface (`am`/the home menu create and
/// stack managed layers through it), over the same shared [`DisplayManager`]
/// compositor. Mirrors C#
/// `Ryujinx.HLE.HOS.Services.Vi.RootService.ApplicationDisplayService.IManagerDisplayService`.
#[derive(Debug)]
pub struct ManagerDisplayService {
    displays: SharedDisplay,
}

impl ManagerDisplayService {
    /// Create a manager display service over a shared display manager.
    #[must_use]
    pub const fn new(displays: SharedDisplay) -> Self {
        Self { displays }
    }
}

impl IpcService for ManagerDisplayService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetDisplayResolution(display_id) -> (width u64, height u64).
            manager_command::GET_DISPLAY_RESOLUTION => {
                let (width, height) = self.displays.lock().resolution();
                let mut out = width.to_le_bytes().to_vec();
                out.extend_from_slice(&height.to_le_bytes());
                ServiceReply::ok(out)
            }
            // CreateManagedLayer(flags u32 +pad, display_id u64, aruid u64) -> layer_id.
            // The layer is created on the shared compositor (the internal display),
            // mirroring `SurfaceFlinger.CreateLayer`; the aruid/display args bind the
            // owner on hardware but route to the same registry here.
            manager_command::CREATE_MANAGED_LAYER => {
                let layer_id = self.displays.lock().create_managed_layer();
                ServiceReply::ok(layer_id.to_le_bytes().to_vec())
            }
            // DestroyManagedLayer(layer_id u64).
            manager_command::DESTROY_MANAGED_LAYER => {
                let Some(layer_id) = read_le_u64(ctx.input, 0) else {
                    return ServiceReply::err(rc::ILLEGAL_OPERATION);
                };
                // A destroy of an already-gone layer is not an error upstream.
                let _ = self.displays.lock().close_layer(layer_id);
                ServiceReply::ok(vec![])
            }
            // AddToLayerStack / SetLayerVisibility: stubbed in the original service.
            manager_command::ADD_TO_LAYER_STACK | manager_command::SET_LAYER_VISIBILITY => {
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// The `vi` system display service (`ISystemDisplayService`).
///
/// Layer Z-order / visibility / display-mode queries, over the same shared
/// [`DisplayManager`]. Mirrors C#
/// `Ryujinx.HLE.HOS.Services.Vi.RootService.ApplicationDisplayService.ISystemDisplayService`.
#[derive(Debug)]
pub struct SystemDisplayService {
    displays: SharedDisplay,
}

impl SystemDisplayService {
    /// Create a system display service over a shared display manager.
    #[must_use]
    pub const fn new(displays: SharedDisplay) -> Self {
        Self { displays }
    }
}

impl IpcService for SystemDisplayService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let _ = &self.displays;
        match ctx.command_id {
            // SetLayerZ / SetLayerVisibility: stubbed in the original service.
            system_command::SET_LAYER_Z | system_command::SET_LAYER_VISIBILITY => {
                ServiceReply::ok(vec![])
            }
            // GetDisplayMode(display_id) -> (width u32, height u32, f32 refresh, u32 0).
            system_command::GET_DISPLAY_MODE => {
                let ((width, height), refresh_hz) = {
                    let displays = self.displays.lock();
                    (displays.resolution(), displays.refresh_rate_hz())
                };
                let refresh_rate = f32::from(u16::try_from(refresh_hz).unwrap_or(u16::MAX));
                let mut out = u32::try_from(width).unwrap_or(0).to_le_bytes().to_vec();
                out.extend_from_slice(&u32::try_from(height).unwrap_or(0).to_le_bytes());
                out.extend_from_slice(&refresh_rate.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                ServiceReply::ok(out)
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// Read a little-endian `u64` at `offset` (`None` if out of range).
fn read_le_u64(input: &[u8], offset: usize) -> Option<u64> {
    input
        .get(offset..offset + 8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
}

/// Build the `IGraphicBufferProducer` parcel `OpenLayer` hands back for
/// `binder_id` -- the producer the guest then drives through the binder relay.
///
/// This is the `SurfaceFlinger` Parcel: a 16-byte `ParcelHeader`
/// (`PayloadSize`, `PayloadOffset`, `ObjectsSize`, `ObjectOffset`) + a `0x28`-byte
/// The `OpenLayer`/`CreateStrayLayer` reply body for a layer's producer: the
/// parcel in the receive buffer, its length as the u64 output.
fn producer_reply(layer_id: u64) -> ServiceReply {
    let parcel = producer_parcel(layer_id);
    let len = u64::try_from(parcel.len()).unwrap_or(0);
    ServiceReply {
        output: len.to_le_bytes().to_vec(),
        recv_data: parcel,
        ..ServiceReply::ok(vec![])
    }
}

/// `FlatBinderObject` payload (`Type=2`, `Flags=0`, `BinderId`, `Cookie=0`, an
/// 8-byte `"dispdrv\0"` service name, padding) + a 4-byte object-offset table
/// (the binder object sits at payload offset 0). Mirrors C#
/// `Parcel(0x28, 0x4).WriteObject(producer, "dispdrv\0")`.
fn producer_parcel(binder_id: u64) -> Vec<u8> {
    const HEADER_SIZE: u32 = 0x10;
    const PAYLOAD_SIZE: u32 = 0x28;
    const OBJECTS_SIZE: u32 = 0x04;
    let mut p = Vec::with_capacity(0x3C);
    // ParcelHeader.
    p.extend_from_slice(&PAYLOAD_SIZE.to_le_bytes());
    p.extend_from_slice(&HEADER_SIZE.to_le_bytes());
    p.extend_from_slice(&OBJECTS_SIZE.to_le_bytes());
    p.extend_from_slice(&(HEADER_SIZE + PAYLOAD_SIZE).to_le_bytes()); // ObjectOffset
    // FlatBinderObject (0x28 bytes).
    p.extend_from_slice(&2u32.to_le_bytes()); // Type
    p.extend_from_slice(&0u32.to_le_bytes()); // Flags
    p.extend_from_slice(&binder_id.to_le_bytes()); // BinderId
    p.extend_from_slice(&0u64.to_le_bytes()); // Cookie
    p.extend_from_slice(b"dispdrv\0"); // ServiceName[8]
    p.extend_from_slice(&[0u8; 8]); // padding to 0x28
    // Object-offset table: the flat binder object is at payload offset 0.
    p.extend_from_slice(&0u32.to_le_bytes());
    p
}

#[cfg(test)]
mod tests {
    use super::{
        ApplicationDisplayService, DEFAULT_LAYER_SLOTS, DisplayError, DisplayManager,
        HANDHELD_RESOLUTION, ManagerDisplayService, SharedDisplay, SystemDisplayService, ViPort,
        ViService, VsyncCompositor,
    };
    use crate::sf::event::ServiceEvent;
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};
    use parking_lot::{Mutex, RwLock};
    use std::sync::Arc;

    /// Held exclusively while a test fakes a cold-JIT burst. Bursts are process-wide
    /// and defer the pulses that tests of a running compositor wait for, so those
    /// share the lock.
    static JIT_BURST_LOCK: RwLock<()> = RwLock::new(());

    /// Poll `event` for up to ~250 ms, returning whether it became signalled.
    fn waits_until_signalled(event: &ServiceEvent) -> bool {
        for _ in 0..50 {
            if event.is_signaled() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        false
    }

    #[test]
    fn vsync_compositor_pulses_each_frame_then_stops_on_drop() {
        let event = ServiceEvent::new();
        assert!(!event.is_signaled(), "starts un-signalled");

        let compositor = VsyncCompositor::start(event.clone());
        assert!(
            waits_until_signalled(&event),
            "compositor pulses the vsync event"
        );

        // It keeps pulsing every frame: clear it, and the next frame re-signals.
        event.clear();
        assert!(
            waits_until_signalled(&event),
            "compositor re-pulses each frame"
        );

        // Dropping stops and joins the thread (a hang here would fail the test).
        drop(compositor);

        // With the thread stopped, a cleared event stays cleared -- no more pulses.
        event.clear();
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(
            !event.is_signaled(),
            "no pulses after the compositor is dropped"
        );
    }

    #[test]
    fn get_display_vsync_event_returns_the_shared_compositor_driven_event() {
        // The event a guest receives from `GetDisplayVsyncEvent` is the same one
        // the compositor drives -- a pulse on the manager reaches the handle.
        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let mut svc = ApplicationDisplayService::with_manager(Arc::clone(&displays));
        let request = HipcMessage::default();
        let display_id = 1u64;
        let reply = svc.dispatch(&ServiceContext {
            command_id: 5202,
            input: &display_id.to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, 0);
        let events = svc.take_pending_events();
        assert_eq!(events.len(), 1);
        assert!(!events[0].is_signaled());
        displays.lock().signal_vsync();
        assert!(
            events[0].is_signaled(),
            "the vended handle observes the shared pulse"
        );
    }

    #[test]
    fn application_display_service_vends_manager_and_system_sub_interfaces() {
        let request = HipcMessage::default();
        let mut svc = ApplicationDisplayService::new();
        // GetManagerDisplayService (102) then GetSystemDisplayService (101) each
        // stage one sub-object.
        for cmd in [102u32, 101] {
            let reply = svc.dispatch(&ServiceContext {
                command_id: cmd,
                input: &[],
                request: &request,
            });
            assert_eq!(reply.result, 0);
        }
        assert_eq!(
            svc.take_pending_objects().len(),
            2,
            "both sub-interfaces vended"
        );
    }

    #[test]
    fn application_display_service_default_display_stray_layer_and_scaling() {
        let request = HipcMessage::default();
        let mut svc = ApplicationDisplayService::new();
        let call =
            |svc: &mut ApplicationDisplayService, id: u32, input: &[u8]| -> super::ServiceReply {
                svc.dispatch(&ServiceContext {
                    command_id: id,
                    input,
                    request: &request,
                })
            };

        // OpenDefaultDisplay (1011) opens "Default", whose id is its index in
        // the fixed display table: 0 (C# `_displayInfo.FindIndex`).
        let open = call(&mut svc, super::vi_command::OPEN_DEFAULT_DISPLAY, &[]);
        assert_eq!(open.result, 0);
        assert_eq!(u64::from_le_bytes(open.output[0..8].try_into().unwrap()), 0);

        // GetDisplayResolution (1102) -> the handheld pair.
        let res = call(
            &mut svc,
            super::vi_command::GET_DISPLAY_RESOLUTION,
            &0u64.to_le_bytes(),
        );
        assert_eq!(
            u64::from_le_bytes(res.output[0..8].try_into().unwrap()),
            HANDHELD_RESOLUTION.0
        );
        assert_eq!(
            u64::from_le_bytes(res.output[8..16].try_into().unwrap()),
            HANDHELD_RESOLUTION.1
        );

        // CreateStrayLayer (2030) -> (layer_id, parcel_len, parcel).
        let stray = call(&mut svc, super::vi_command::CREATE_STRAY_LAYER, &[0u8; 16]);
        assert_eq!(stray.result, 0);
        let layer_id = u64::from_le_bytes(stray.output[0..8].try_into().unwrap());
        assert_ne!(layer_id, 0);
        assert_eq!(
            u64::from_le_bytes(stray.output[8..16].try_into().unwrap()),
            stray.recv_data.len() as u64
        );
        // DestroyStrayLayer (2031) closes it.
        assert_eq!(
            call(
                &mut svc,
                super::vi_command::DESTROY_STRAY_LAYER,
                &layer_id.to_le_bytes()
            )
            .result,
            0
        );

        // SetLayerScalingMode (2101) acks.
        assert_eq!(
            call(
                &mut svc,
                super::vi_command::SET_LAYER_SCALING_MODE,
                &[0u8; 12]
            )
            .result,
            0
        );

        // ConvertScalingMode (2102): ScaleToWindow(2)->1, PreserveAspectRatio(4)->4;
        // None(0) is valid-but-rejected; an out-of-range value is InvalidArguments.
        assert_eq!(
            u64::from_le_bytes(
                call(
                    &mut svc,
                    super::vi_command::CONVERT_SCALING_MODE,
                    &2u32.to_le_bytes()
                )
                .output[0..8]
                    .try_into()
                    .unwrap()
            ),
            1
        );
        assert_eq!(
            u64::from_le_bytes(
                call(
                    &mut svc,
                    super::vi_command::CONVERT_SCALING_MODE,
                    &4u32.to_le_bytes()
                )
                .output[0..8]
                    .try_into()
                    .unwrap()
            ),
            4
        );
        assert_eq!(
            call(
                &mut svc,
                super::vi_command::CONVERT_SCALING_MODE,
                &0u32.to_le_bytes()
            )
            .result,
            super::rc::INVALID_SCALING_MODE
        );
        assert_eq!(
            call(
                &mut svc,
                super::vi_command::CONVERT_SCALING_MODE,
                &99u32.to_le_bytes()
            )
            .result,
            super::rc::ILLEGAL_OPERATION
        );
    }

    #[test]
    fn manager_display_service_creates_a_real_layer_and_reports_resolution() {
        let request = HipcMessage::default();
        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let mut mgr = ManagerDisplayService::new(Arc::clone(&displays));

        // GetDisplayResolution(display_id) -> (width, height) = the handheld pair.
        let reply = mgr.dispatch(&ServiceContext {
            command_id: 1102,
            input: &0u64.to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(
            u64::from_le_bytes(reply.output[0..8].try_into().unwrap()),
            HANDHELD_RESOLUTION.0
        );
        assert_eq!(
            u64::from_le_bytes(reply.output[8..16].try_into().unwrap()),
            HANDHELD_RESOLUTION.1
        );

        // CreateManagedLayer(flags, display_id, aruid) -> a real layer on the
        // shared compositor.
        let args = [0u8; 24];
        let reply = mgr.dispatch(&ServiceContext {
            command_id: 2010,
            input: &args,
            request: &request,
        });
        assert_eq!(reply.result, 0);
        let layer_id = u64::from_le_bytes(reply.output[0..8].try_into().unwrap());
        assert_ne!(layer_id, 0);
        assert_eq!(
            displays.lock().layer_count(),
            1,
            "layer landed in the shared registry"
        );

        // DestroyManagedLayer(layer_id) removes it; AddToLayerStack/visibility ack.
        let reply = mgr.dispatch(&ServiceContext {
            command_id: 2011,
            input: &layer_id.to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(displays.lock().layer_count(), 0);
        for cmd in [6000u32, 6002] {
            assert_eq!(
                mgr.dispatch(&ServiceContext {
                    command_id: cmd,
                    input: &[],
                    request: &request
                })
                .result,
                0
            );
        }
    }

    #[test]
    fn system_display_service_reports_display_mode() {
        let request = HipcMessage::default();
        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let mut sys = SystemDisplayService::new(displays);

        // GetDisplayMode(display_id) -> (w u32, h u32, f32 refresh, u32 0).
        let reply = sys.dispatch(&ServiceContext {
            command_id: 3200,
            input: &0u64.to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, 0);
        let (w, h) = (
            u32::try_from(HANDHELD_RESOLUTION.0).unwrap(),
            u32::try_from(HANDHELD_RESOLUTION.1).unwrap(),
        );
        assert_eq!(
            u32::from_le_bytes(reply.output[0..4].try_into().unwrap()),
            w
        );
        assert_eq!(
            u32::from_le_bytes(reply.output[4..8].try_into().unwrap()),
            h
        );
        assert_eq!(
            &reply.output[8..12],
            &60.0f32.to_le_bytes(),
            "60 Hz refresh"
        );

        // SetLayerZ / SetLayerVisibility ack.
        for cmd in [2205u32, 2207] {
            assert_eq!(
                sys.dispatch(&ServiceContext {
                    command_id: cmd,
                    input: &[],
                    request: &request
                })
                .result,
                0
            );
        }
    }

    #[test]
    fn open_display_validates_the_name() {
        let mut dm = DisplayManager::new();
        let id = dm.open_display("Default").expect("open");
        assert_eq!(id, 0, "display ids are fixed display-table indices");
        assert_eq!(dm.display_name(id), Some("Default"));
        assert_eq!(dm.open_display("Nope"), Err(DisplayError::UnknownDisplay));
        assert_eq!(dm.open_display(""), Err(DisplayError::UnknownDisplay));
        assert_eq!(dm.open_display("Default"), Err(DisplayError::AlreadyOpened));
        assert_eq!(dm.open_display("External"), Ok(1), "External is index 1");
        // Closing frees the slot for reopening (C# `_openDisplays.Remove`).
        dm.close_display(0).expect("close");
        assert_eq!(dm.open_display("Default"), Ok(0));
    }

    #[test]
    fn vi_root_vends_the_display_service() {
        // Each root port vends the IApplicationDisplayService at its own command
        // id (vi:u -> 0, vi:s -> 1, vi:m -> 2) and nowhere else.
        let request = HipcMessage::default();
        for (port, cmd) in [
            (ViPort::Application, 0u32),
            (ViPort::System, 1),
            (ViPort::Manager, 2),
        ] {
            let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
            let mut root = ViService::with_manager(displays, port);
            // The wrong command id is rejected; the right one stages a sub-object.
            assert_ne!(
                root.dispatch(&ServiceContext {
                    command_id: cmd + 7,
                    input: &[],
                    request: &request
                })
                .result,
                0,
            );
            let reply = root.dispatch(&ServiceContext {
                command_id: cmd,
                input: &[],
                request: &request,
            });
            assert_eq!(reply.result, 0);
            assert_eq!(
                root.take_pending_objects().len(),
                1,
                "GetDisplayService vends one object"
            );
        }
    }

    #[test]
    fn vi_ipc_service_opens_a_display_and_layer() {
        let request = HipcMessage::default();
        let mut svc = ApplicationDisplayService::new();

        // OpenDisplay("Default") -> display_id (u64). The game sends a 0x40-byte
        // `nn::vi::DisplayName` whose tail may be uninitialised garbage; C# only
        // reads the first 8 bytes, keeping printable ASCII. "Default" is display
        // table index 0.
        let mut name_block = [0xCCu8; 0x40];
        name_block[..7].copy_from_slice(b"Default");
        name_block[7] = 0;
        let reply = svc.dispatch(&ServiceContext {
            command_id: 1010,
            input: &name_block,
            request: &request,
        });
        assert_eq!(reply.result, 0, "trailing garbage after the NUL is ignored");
        let display_id = u64::from_le_bytes(reply.output[0..8].try_into().unwrap());
        assert_eq!(display_id, 0, "Default is display-table index 0");

        // Reopening an open display is AlreadyOpened (C# `TryAdd` fails).
        let reply = svc.dispatch(&ServiceContext {
            command_id: 1010,
            input: &name_block,
            request: &request,
        });
        assert_eq!(reply.result, super::rc::ALREADY_OPENED);

        // An unknown display name is InvalidValue.
        let reply = svc.dispatch(&ServiceContext {
            command_id: 1010,
            input: b"Nope",
            request: &request,
        });
        assert_eq!(reply.result, super::rc::INVALID_VALUE);

        // OpenLayer(displayName, layerId, userId) -> (u64 parcel_len, recv buffer
        // = IGraphicBufferProducer parcel). The layer id at input+0x40 names an
        // EXISTING layer (the one am `CreateManagedDisplayLayer` made); an
        // unknown id is InvalidValue.
        let mut open_input = vec![0u8; 0x50];
        open_input[..7].copy_from_slice(b"Default");
        open_input[0x40..0x48].copy_from_slice(&99u64.to_le_bytes());
        let reply = svc.dispatch(&ServiceContext {
            command_id: 2020,
            input: &open_input,
            request: &request,
        });
        assert_eq!(reply.result, super::rc::INVALID_VALUE, "unknown layer id");

        let layer_id = svc.manager().lock().create_managed_layer();
        open_input[0x40..0x48].copy_from_slice(&layer_id.to_le_bytes());
        let reply = svc.dispatch(&ServiceContext {
            command_id: 2020,
            input: &open_input,
            request: &request,
        });
        assert_eq!(reply.result, 0);
        // The producer parcel is the receive-buffer data; its length is the output.
        assert_eq!(
            u64::from_le_bytes(reply.output[0..8].try_into().unwrap()),
            0x3C
        );
        assert_eq!(reply.recv_data.len(), 0x3C);
        assert_eq!(
            svc.manager().lock().layer_count(),
            1,
            "OpenLayer reuses the existing layer"
        );
        // The binder id sits in the flat binder object: header(0x10) + Type(4) +
        // Flags(4) -> offset 0x18; it is the am-created layer's id, so binder
        // transactions drive the queue am registered.
        let binder_id = u64::from_le_bytes(reply.recv_data[0x18..0x20].try_into().unwrap());
        assert_eq!(
            binder_id, layer_id,
            "the parcel names the requested layer's producer"
        );
        // FlatBinderObject: Type(4) Flags(4) BinderId(8) Cookie(8) ServiceName@0x28.
        assert_eq!(
            &reply.recv_data[0x28..0x30],
            b"dispdrv\0",
            "service-name tag"
        );

        // GetDisplayVsyncEvent (5202) hands back the shared vsync event the
        // compositor drives (not signalled at vend, matching C#).
        let reply = svc.dispatch(&ServiceContext {
            command_id: 5202,
            input: &display_id.to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, 0);
        let events = svc.take_pending_events();
        assert_eq!(events.len(), 1, "vsync event vended");
        assert!(
            !events[0].is_signaled(),
            "vsync starts un-signalled; the compositor pulses it"
        );
        // A compositor frame pulse is observed on the vended handle (it is the
        // shared event), then the guest clears it before waiting again.
        svc.manager().lock().signal_vsync();
        assert!(
            events[0].is_signaled(),
            "compositor pulse reaches the vended vsync handle"
        );
        events[0].clear();
        assert!(
            !events[0].is_signaled(),
            "guest clears vsync between frames"
        );

        // CloseLayer(binder_id) transitions ManagedOpened -> ManagedClosed
        // without destroying the managed layer, then DestroyManagedLayer / close_layer
        // removes it before CloseDisplay(display_id).
        assert_eq!(
            svc.dispatch(&ServiceContext {
                command_id: 2021,
                input: &binder_id.to_le_bytes(),
                request: &request
            })
            .result,
            0,
        );
        assert_eq!(svc.manager().lock().layer_count(), 1);
        svc.manager().lock().close_layer(binder_id).unwrap();
        assert_eq!(svc.manager().lock().layer_count(), 0);
        assert_eq!(
            svc.dispatch(&ServiceContext {
                command_id: 1020,
                input: &display_id.to_le_bytes(),
                request: &request
            })
            .result,
            0,
        );
    }

    #[test]
    fn layers_carry_independent_buffer_queues() {
        let mut dm = DisplayManager::new();
        let display = dm.open_display("Default").unwrap();
        let a = dm.open_layer(display).unwrap();
        let b = dm.open_layer(display).unwrap();
        assert_ne!(a, b);
        assert_eq!(dm.layer_count(), 2);

        // Push a frame through layer `a`'s queue.
        let queue = dm.layer_queue_mut(a).expect("queue");
        assert_eq!(queue.slot_count(), DEFAULT_LAYER_SLOTS);
        let slot = queue.dequeue().unwrap();
        queue.queue(slot).unwrap();
        assert_eq!(queue.queued_count(), 1);

        // Layer `b`'s queue is independent.
        assert_eq!(dm.layer_queue_mut(b).unwrap().queued_count(), 0);
    }

    #[test]
    fn closing_a_display_releases_the_open_mark_but_not_its_layers() {
        // C# `CloseDisplay` removes the display from `_openDisplays` only;
        // compositor layers are closed by their own commands (`CloseLayer` /
        // `DestroyStrayLayer`), and a closed display can be reopened.
        let mut dm = DisplayManager::new();
        let display = dm.open_display("Internal").unwrap();
        let a = dm.open_layer(display).unwrap();
        let b = dm.open_layer(display).unwrap();
        assert_eq!(dm.layer_count(), 2);

        dm.close_display(display).unwrap();
        assert_eq!(dm.layer_count(), 2, "layers outlive the guest's open mark");
        assert_eq!(dm.close_display(display), Err(DisplayError::InvalidId));
        assert_eq!(dm.open_display("Internal"), Ok(display), "reopen allowed");

        dm.close_layer(a).unwrap();
        dm.close_layer(b).unwrap();
        assert_eq!(dm.layer_count(), 0);
    }

    #[test]
    fn indirect_layer_required_memory_info_matches_a8b8g8r8_layout() {
        let mut svc = ApplicationDisplayService::new();
        let req = crate::sf::hipc::HipcMessage::default();
        let mut input = Vec::new();
        input.extend_from_slice(&1280u64.to_le_bytes());
        input.extend_from_slice(&720u64.to_le_bytes());
        let ctx = crate::sf::service::ServiceContext {
            command_id: super::vi_command::GET_INDIRECT_LAYER_IMAGE_REQUIRED_MEMORY_INFO,
            input: &input,
            request: &req,
        };
        let reply = svc.dispatch(&ctx);
        assert_eq!(reply.result, 0);
        assert_eq!(reply.output.len(), 16);
        let size = u64::from_le_bytes(reply.output[0..8].try_into().unwrap());
        let alignment = u64::from_le_bytes(reply.output[8..16].try_into().unwrap());
        // 1280 * 4 = 5120 (64B aligned); 720 aligned up to 64 = 768; 5120 * 768 = 0x3C0000.
        assert_eq!(size, 0x003C_0000);
        assert_eq!(alignment, 0x1000);

        let map_ctx = crate::sf::service::ServiceContext {
            command_id: super::vi_command::GET_INDIRECT_LAYER_IMAGE_MAP,
            input: &[],
            request: &req,
        };
        let map_reply = svc.dispatch(&map_ctx);
        assert_eq!(map_reply.result, 0);
        assert_eq!(map_reply.output, [0u8; 16]);
    }

    #[test]
    fn vsync_compositor_supports_unbounded_and_custom_modes() {
        use ryujinx_common::configuration::VSyncMode;
        use std::time::{Duration, Instant};

        let _no_burst = JIT_BURST_LOCK.read();
        for (mode, hz) in [(VSyncMode::Unbounded, 60), (VSyncMode::Custom, 120)] {
            let displays = Arc::new(Mutex::new(DisplayManager::new()));
            let ev = displays.lock().vsync_event();
            let comp =
                VsyncCompositor::start_for_displays_with_mode(Arc::clone(&displays), mode, hz);
            // Compositor should pulse VSync promptly under both Unbounded and Custom 120 Hz.
            let deadline = Instant::now() + Duration::from_millis(500);
            while !ev.is_signaled() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(ev.is_signaled(), "expected vsync signal for {mode:?}");
            drop(comp);
            assert!(
                !displays.lock().compositor_active,
                "dropping compositor must deactivate cleanly"
            );
        }
    }

    #[test]
    fn compositor_control_cycles_vsync_turbo_and_pause() {
        use ryujinx_common::configuration::VSyncMode;

        let ctrl = super::CompositorControl::new(VSyncMode::Switch, 120, 2.0);
        assert_eq!(ctrl.vsync_mode(), VSyncMode::Switch);
        assert_eq!(ctrl.effective_pacing(), (false, 16_666_667));

        assert!(ctrl.toggle_turbo());
        assert_eq!(ctrl.effective_pacing(), (false, 8_333_333));
        assert!(!ctrl.toggle_turbo());

        assert_eq!(ctrl.cycle_vsync_mode(), VSyncMode::Unbounded);
        assert!(ctrl.effective_pacing().0);
        assert_eq!(ctrl.cycle_vsync_mode(), VSyncMode::Custom);
        assert_eq!(ctrl.effective_pacing(), (false, 1_000_000_000 / 120));
        assert_eq!(ctrl.cycle_vsync_mode(), VSyncMode::Switch);

        ctrl.set_paused(true);
        assert!(ctrl.paused());
        ctrl.set_paused(false);
        assert!(!ctrl.paused());

        // Switch 2 native 120 Hz display cadence (8.333 ms per refresh).
        let s2_ctrl = super::CompositorControl::with_native_refresh_hz(
            VSyncMode::Switch,
            super::VsyncCompositor::SWITCH2_MAX_REFRESH_HZ,
            120,
            2.0,
        );
        assert_eq!(s2_ctrl.native_refresh_hz(), 120);
        assert_eq!(
            s2_ctrl.effective_pacing(),
            (false, super::VsyncCompositor::SWITCH2_FRAME_INTERVAL_NS)
        );
    }

    #[test]
    fn display_refresh_rate_defaults_to_60_hz_and_switches_live_to_120_hz() {
        use ryujinx_common::configuration::VSyncMode;

        let request = HipcMessage::default();
        for switch2 in [false, true] {
            assert_eq!(VsyncCompositor::native_refresh_hz(switch2), 60);
            let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
            displays.lock().set_switch2(switch2);
            // vi GetDisplayMode reports the same rate to the guest.
            let assert_reported = |hz: u32, rate: f32| {
                assert_eq!(displays.lock().refresh_rate_hz(), hz);
                let reply =
                    SystemDisplayService::new(Arc::clone(&displays)).dispatch(&ServiceContext {
                        command_id: 3200,
                        input: &0u64.to_le_bytes(),
                        request: &request,
                    });
                let reported = f32::from_le_bytes(reply.output[8..12].try_into().unwrap());
                assert!((reported - rate).abs() < f32::EPSILON, "{reported} Hz");
            };
            assert_reported(60, 60.0);

            // A compositor started without an explicit rate paces at it too.
            let compositor = VsyncCompositor::start_for_displays_with_mode(
                Arc::clone(&displays),
                VSyncMode::Switch,
                90,
            );
            let control = compositor.control();
            assert_eq!(control.native_refresh_hz(), 60);
            assert_eq!(control.effective_pacing(), (false, 16_666_667));
            assert_reported(60, 60.0);

            control.set_native_refresh_hz(VsyncCompositor::SWITCH2_MAX_REFRESH_HZ);
            assert_eq!(control.native_refresh_hz(), 120);
            assert_eq!(control.effective_pacing(), (false, 8_333_333));
            assert_reported(120, 120.0);
            drop(compositor);
            assert_reported(60, 60.0);
        }
    }

    #[test]
    fn direct_frames_cut_off_boot_jit_deferral_without_tripping_boot_pacing() {
        use ryujinx_common::configuration::VSyncMode;
        use ryujinx_common::performance_counter::PerformanceCounter;
        use std::time::{Duration, Instant};

        let _exclusive = JIT_BURST_LOCK.write();
        let start = |mode, direct_frames: u64| {
            let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
            displays.lock().set_switch2(true);
            for _ in 0..direct_frames {
                displays.lock().notify_direct_frame_complete();
            }
            assert_eq!(displays.lock().direct_frames_completed(), direct_frames);
            displays.lock().vsync_event().clear();
            let compositor =
                VsyncCompositor::start_for_displays_with_mode(Arc::clone(&displays), mode, 60);
            (displays, compositor)
        };

        // Whether `VSync` pulses three times within 300 ms of an endless cold-JIT
        // burst, which defers each pulse by 400 ms during boot. `binder_frames` are
        // queued first.
        let keeps_pulsing = |mode, direct_frames, binder_frames: u32| {
            let _burst = PerformanceCounter::enter_jit_compile();
            let (displays, _compositor) = start(mode, direct_frames);
            if binder_frames > 0 {
                let layer = displays.lock().create_managed_layer();
                std::thread::sleep(Duration::from_millis(25));
                for _ in 0..binder_frames {
                    // Out of step with the refresh ticks, so that some are late.
                    std::thread::sleep(Duration::from_millis(7));
                    queue_frame(&displays, layer, 1);
                }
            }
            let vsync = displays.lock().vsync_event();
            vsync.clear();
            let mut pulses = 0;
            let window = Instant::now();
            while pulses < 3 && window.elapsed() < Duration::from_millis(300) {
                std::thread::sleep(Duration::from_millis(1));
                if vsync.is_signaled() {
                    vsync.clear();
                    pulses += 1;
                }
            }
            pulses == 3
        };
        for mode in [VSyncMode::Switch, VSyncMode::Custom, VSyncMode::Unbounded] {
            for direct_frames in [0, 39] {
                assert!(
                    !keeps_pulsing(mode, direct_frames, 0),
                    "{mode:?} is not deferred after {direct_frames} direct frames"
                );
            }
            for binder_frames in [0, 5] {
                // A busy host may stall the compositor for a while too.
                assert!(
                    (0..4).any(|_| keeps_pulsing(mode, 40, binder_frames)),
                    "{mode:?} is deferred with {binder_frames} binder frames"
                );
            }
        }

        // Boot pacing would disarm `unpark_on_queue` on every refresh tick.
        for direct_frames in [1, 19] {
            let (displays, _compositor) = start(VSyncMode::Unbounded, direct_frames);
            let started = Instant::now();
            while !displays.lock().unpark_on_queue {
                assert!(started.elapsed() < Duration::from_secs(5), "never armed");
                std::thread::sleep(Duration::from_millis(1));
            }
            for _ in 0..50 {
                std::thread::sleep(Duration::from_millis(1));
                assert!(displays.lock().unpark_on_queue, "{direct_frames} frames");
            }
        }
    }

    #[test]
    fn boot_jit_deferral_is_capped_per_tick_and_per_boot() {
        use super::BootJitDeferral;
        use ryujinx_common::performance_counter::PerformanceCounter;
        use std::sync::atomic::{AtomicBool, AtomicU64};
        use std::time::{Duration, Instant};

        let _exclusive = JIT_BURST_LOCK.write();
        let stop = AtomicBool::new(false);
        let timer = ryujinx_common::system_interop::HighResSleepTimer::new();
        let _burst = PerformanceCounter::enter_jit_compile();

        let direct = Arc::new(AtomicU64::new(BootJitDeferral::MAX_FRAMES - 1));
        assert!(!BootJitDeferral::new(direct).defer(1, &stop, &timer));
        let mut boot = BootJitDeferral::new(Arc::default());
        assert!(!boot.defer(BootJitDeferral::MAX_FRAMES, &stop, &timer));
        let started = Instant::now();
        assert!(boot.defer(0, &stop, &timer));
        let first = started.elapsed();
        assert!(first >= BootJitDeferral::MAX_DEFER, "{first:?}");
        let mut deferrals = 1;
        while boot.defer(0, &stop, &timer) {
            deferrals += 1;
            assert!(deferrals <= 4, "1500 ms last for four ticks of 400 ms");
        }
        assert!(started.elapsed() >= BootJitDeferral::BUDGET);
        assert!(boot.remaining.is_zero());

        // A title that presents nothing leaves its boot after enough pulses too.
        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let mut boot = BootJitDeferral::new(Arc::default());
        for _ in 0..BootJitDeferral::MAX_TICKS {
            boot.pulse(&displays);
        }
        assert!(displays.lock().vsync_event().is_signaled());
        let started = Instant::now();
        assert!(!boot.defer(0, &stop, &timer));
        assert!(started.elapsed() < Duration::from_millis(100));
        assert_eq!(boot.remaining, BootJitDeferral::BUDGET);
    }

    #[test]
    fn loading_screens_without_frames_regain_full_vsync_rate() {
        use ryujinx_common::configuration::VSyncMode;
        use ryujinx_common::performance_counter::PerformanceCounter;
        use std::time::{Duration, Instant};

        let _exclusive = JIT_BURST_LOCK.write();
        let _burst = PerformanceCounter::enter_jit_compile();
        for mode in [VSyncMode::Switch, VSyncMode::Unbounded] {
            let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
            let _compositor =
                VsyncCompositor::start_for_displays_with_mode(Arc::clone(&displays), mode, 60);
            let vsync = displays.lock().vsync_event();
            // Deferred pulses come 400 ms apart, so 20 of them would take 8 s.
            let started = Instant::now();
            let mut pulses = 0;
            while pulses < 20 {
                assert!(
                    started.elapsed() < Duration::from_secs(5),
                    "{mode:?} is still deferred after {pulses} pulses"
                );
                if vsync.is_signaled() {
                    vsync.clear();
                    pulses += 1;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    #[test]
    fn direct_frames_postpone_the_unbounded_fallback_pulse() {
        use ryujinx_common::configuration::VSyncMode;
        use std::time::{Duration, Instant};

        let _no_burst = JIT_BURST_LOCK.read();
        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let vsync = displays.lock().vsync_event();
        // The fallback pulses 500 ms after the last frame.
        let control =
            super::CompositorControl::with_native_refresh_hz(VSyncMode::Unbounded, 2, 60, 2.0);
        let _compositor = VsyncCompositor::start_for_displays_with_control(
            Arc::clone(&displays),
            Arc::new(control),
        );
        let started = Instant::now();
        while started.elapsed() < Duration::from_millis(700) {
            displays.lock().notify_direct_frame_complete();
            assert!(vsync.is_signaled(), "each frame pulses VSync");
            vsync.clear();
            std::thread::sleep(Duration::from_millis(10));
            assert!(!vsync.is_signaled(), "fallback pulse between two frames");
        }
        let last_frame = Instant::now();
        while !vsync.is_signaled() {
            assert!(last_frame.elapsed() < Duration::from_secs(5), "no fallback");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A display manager that believes a compositor is driving it, so that only the
    /// test itself pulses `VSync`.
    fn hand_driven_display(
        mode: ryujinx_common::configuration::VSyncMode,
        custom_vsync_hz: u32,
    ) -> (DisplayManager, Arc<super::CompositorControl>) {
        let control = Arc::new(super::CompositorControl::new(mode, custom_vsync_hz, 2.0));
        let mut dm = DisplayManager::new();
        dm.set_compositor_active(true);
        dm.set_compositor_control(Some(Arc::clone(&control)));
        (dm, control)
    }

    #[test]
    fn direct_frames_are_paced_to_one_per_refresh_tick() {
        use ryujinx_common::configuration::VSyncMode;

        let (mut dm, _) = hand_driven_display(VSyncMode::Switch, 60);
        let mut last_tick = None;
        assert_eq!(dm.pace_direct_frame(&mut last_tick), None, "first frame");

        // Every further frame of a fast title waits for the next tick.
        for _ in 0..3 {
            let (ev, timeout_ns) = dm
                .pace_direct_frame(&mut last_tick)
                .expect("second frame within a tick");
            assert_eq!(timeout_ns, 100_000_000);
            assert!(!ev.is_signaled());
            dm.signal_all_vsync();
            assert!(ev.is_signaled(), "the tick wakes the guest thread");
            assert!(dm.direct_pace_waiters.is_empty(), "events are one-shot");
        }

        // A frame that took longer than a tick does not wait for another one.
        for _ in 0..3 {
            dm.signal_all_vsync();
            assert_eq!(dm.pace_direct_frame(&mut last_tick), None, "late frame");
        }
        assert!(dm.pace_direct_frame(&mut last_tick).is_some());

        // Waits that time out owe no more than the next tick either.
        for _ in 0..3 {
            assert!(dm.pace_direct_frame(&mut last_tick).is_some());
        }
        dm.signal_all_vsync();
        dm.signal_all_vsync();
        assert_eq!(dm.pace_direct_frame(&mut last_tick), None);

        // The timeout outlasts slow refresh rates.
        let (mut dm, _) = hand_driven_display(VSyncMode::Custom, 10);
        let mut last_tick = None;
        assert_eq!(dm.pace_direct_frame(&mut last_tick), None);
        let (_, timeout_ns) = dm.pace_direct_frame(&mut last_tick).expect("paced");
        assert_eq!(timeout_ns, 400_000_000);
    }

    #[test]
    fn direct_frames_are_only_paced_by_a_running_bounded_compositor() {
        use ryujinx_common::configuration::VSyncMode;

        let assert_never_paced = |dm: &mut DisplayManager, why: &str| {
            let mut last_tick = None;
            for _ in 0..3 {
                assert_eq!(dm.pace_direct_frame(&mut last_tick), None, "{why}");
            }
            assert!(dm.direct_pace_waiters.is_empty(), "{why}");
        };
        let (mut dm, control) = hand_driven_display(VSyncMode::Unbounded, 60);
        assert_never_paced(&mut dm, "unbounded");
        control.set_vsync_mode(VSyncMode::Switch);
        control.set_paused(true);
        assert_never_paced(&mut dm, "paused");
        control.set_paused(false);
        dm.set_compositor_active(false);
        assert_never_paced(&mut dm, "no compositor");
        dm.set_compositor_active(true);
        dm.set_compositor_control(None);
        assert_never_paced(&mut dm, "no control block");

        // Leaving unbounded mode starts over instead of owing a tick.
        dm.set_compositor_control(Some(Arc::clone(&control)));
        let mut last_tick = None;
        assert_eq!(dm.pace_direct_frame(&mut last_tick), None);
        control.set_vsync_mode(VSyncMode::Unbounded);
        assert_eq!(dm.pace_direct_frame(&mut last_tick), None);
        control.set_vsync_mode(VSyncMode::Switch);
        assert_eq!(dm.pace_direct_frame(&mut last_tick), None);
        assert!(dm.pace_direct_frame(&mut last_tick).is_some());
    }

    #[test]
    fn direct_frames_of_separate_layers_are_paced_independently() {
        use ryujinx_common::configuration::VSyncMode;

        let (mut dm, _) = hand_driven_display(VSyncMode::Switch, 60);
        let (mut a, mut b) = (None, None);
        assert_eq!(dm.pace_direct_frame(&mut a), None);
        assert_eq!(dm.pace_direct_frame(&mut b), None, "same tick, other layer");
        for _ in 0..3 {
            // Both layers present once per tick, which wakes both.
            let (ev_a, _) = dm.pace_direct_frame(&mut a).expect("a is ahead");
            let (ev_b, _) = dm.pace_direct_frame(&mut b).expect("b is ahead");
            assert_ne!(ev_a, ev_b);
            dm.signal_all_vsync();
            assert!(ev_a.is_signaled() && ev_b.is_signaled());
        }
    }

    #[test]
    fn dropping_the_compositor_wakes_paced_guest_threads() {
        use ryujinx_common::configuration::VSyncMode;
        use std::sync::atomic::AtomicBool;

        let (dm, control) = hand_driven_display(VSyncMode::Switch, 60);
        let displays: SharedDisplay = Arc::new(Mutex::new(dm));
        // No thread, whose own pulses would wake them as well.
        let compositor = VsyncCompositor {
            stop: Arc::new(AtomicBool::new(false)),
            control,
            displays: Some(Arc::clone(&displays)),
            handle: None,
        };
        let (mut a, mut b) = (None, None);
        let parked = [&mut a, &mut b].map(|last_tick| {
            let mut d = displays.lock();
            assert_eq!(d.pace_direct_frame(last_tick), None);
            d.pace_direct_frame(last_tick).expect("paced").0
        });
        assert!(parked.iter().all(|ev| !ev.is_signaled()));

        drop(compositor);
        assert!(parked.iter().all(ServiceEvent::is_signaled));
        let mut d = displays.lock();
        assert!(d.direct_pace_waiters.is_empty(), "events are one-shot");
        assert_eq!(
            d.pace_direct_frame(&mut a),
            None,
            "nobody is left to wake it"
        );
    }

    #[test]
    fn late_frames_are_only_awaited_when_there_is_a_layer() {
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let wait_for_late_frame = |interval_ns| {
            let start = Instant::now();
            let composed = VsyncCompositor::compose_late_frame(
                &AtomicBool::new(false),
                &displays,
                super::SwapPacing::Interval,
                start + Duration::from_nanos(interval_ns),
                interval_ns,
            );
            assert_eq!(composed, None);
            assert!(!displays.lock().unpark_on_queue);
            start.elapsed()
        };
        let elapsed = wait_for_late_frame(5_000_000_000);
        assert!(elapsed < Duration::from_secs(2), "no layer to wait for");

        displays.lock().create_managed_layer();
        let elapsed = wait_for_late_frame(50_000_000);
        assert!(elapsed >= Duration::from_millis(45), "{elapsed:?}");
    }

    /// What makes a simulated title start its next frame.
    #[derive(Clone, Copy)]
    enum Pacing {
        /// As soon as its previous frame is composed (blocked on a free buffer).
        Buffer,
        /// After this many `VSync` pulses since it queued its previous frame.
        Vsync(u32),
    }

    /// Drives [`SwapCadence`] like the compositor thread does for `ticks` 60 Hz
    /// refresh ticks, against a title that takes `work_us` per frame. Returns the
    /// times at which frames were composed and the number of `VSync` pulses.
    fn simulate_cadence(
        swap_interval: i32,
        work_us: u64,
        pacing: Pacing,
        ticks: u64,
    ) -> (Vec<u64>, u64) {
        struct Title {
            pacing: Pacing,
            work_us: u64,
            ready_at: Option<u64>,
            pulses_left: u32,
        }
        impl Title {
            fn composed(&mut self, now: u64) {
                self.ready_at = matches!(self.pacing, Pacing::Buffer).then(|| now + self.work_us);
            }
            fn pulsed(&mut self, now: u64) {
                let Pacing::Vsync(pulses) = self.pacing else {
                    return;
                };
                // Counts only the pulses that follow its queued frame.
                if self.ready_at.is_some_and(|t| t > now) || self.pulses_left == 0 {
                    return;
                }
                self.pulses_left -= 1;
                if self.pulses_left == 0 {
                    self.ready_at = Some(now + self.work_us);
                    self.pulses_left = pulses;
                }
            }
        }

        let mut title = Title {
            pacing,
            work_us,
            ready_at: Some(work_us),
            pulses_left: match pacing {
                Pacing::Buffer => 0,
                Pacing::Vsync(n) => n,
            },
        };
        let mut cadence = super::SwapCadence::new(1);
        let mut composed_at = Vec::new();
        let mut pulses = 0;
        for tick in 1..=ticks {
            let now = tick * TICK_US;
            let due = cadence.tick();
            let on_time = due && title.ready_at.is_some_and(|t| t <= now);
            if on_time {
                cadence.on_composed(swap_interval, false);
                composed_at.push(now);
                title.composed(now);
            }
            if cadence.take_pulse(on_time) {
                pulses += 1;
                title.pulsed(now);
            }
            if due && !on_time {
                if let Some(late) = title.ready_at.filter(|&t| t < now + TICK_US) {
                    cadence.on_late_composed(swap_interval, false);
                    composed_at.push(late);
                    title.composed(late);
                    pulses += 1;
                    title.pulsed(late);
                }
            }
        }
        (composed_at, pulses)
    }

    /// One 60 Hz refresh in the simulation's microsecond clock.
    const TICK_US: u64 = 16_667;

    /// Average frame rate over `composed_at`, in tenths of FPS.
    fn fps_x10(composed_at: &[u64]) -> u64 {
        let span = composed_at.last().unwrap() - composed_at[0];
        (composed_at.len() as u64 - 1) * 10_000_000 / span
    }

    #[test]
    fn titles_below_their_target_keep_their_own_frame_rate() {
        // (swap_interval, frame time, expected FPS x10). Waiting for the next tick
        // would give 30, 30, 20 and 15 FPS.
        for (swap_interval, work_us, expected) in [
            (1, 18_182, 550),
            (1, 22_222, 450),
            (2, 35_088, 285),
            (2, 52_632, 190),
        ] {
            let (composed, _) = simulate_cadence(swap_interval, work_us, Pacing::Buffer, 600);
            let fps = fps_x10(&composed);
            assert!(
                fps.abs_diff(expected) <= 2,
                "swap_interval {swap_interval}, {work_us} us: {fps} vs {expected}"
            );
        }
        // The same goes for a title that waits for VSync after queueing a frame.
        let (composed, _) = simulate_cadence(1, 18_182, Pacing::Vsync(1), 600);
        assert!(fps_x10(&composed).abs_diff(550) <= 2);
    }

    #[test]
    fn titles_at_or_above_their_target_keep_exact_cadence() {
        for work_us in [500, 4_000, 10_000, 16_000] {
            for swap_interval in [1i32, 2, 3] {
                let period = TICK_US * u64::from(swap_interval.unsigned_abs());
                let (composed, pulses) =
                    simulate_cadence(swap_interval, work_us, Pacing::Buffer, 600);
                assert!(composed.len() > 100);
                for pair in composed.windows(2) {
                    assert_eq!(pair[1] - pair[0], period, "{work_us} us, {swap_interval}");
                }
                assert_eq!(pulses, 600, "one pulse per refresh");
            }
        }
        // 25 ms frames are on time for a 30 FPS title, although a tick passes
        // while it renders. Only its very first frame is late.
        let (composed, _) = simulate_cadence(2, 25_000, Pacing::Buffer, 600);
        assert!(composed[1..].windows(2).all(|p| p[1] - p[0] == 2 * TICK_US));
    }

    #[test]
    fn late_frames_do_not_add_vsync_pulses() {
        // A title that locks itself to 30 FPS by waiting for two pulses queues
        // every other frame late. It must not run faster for that.
        let (composed, pulses) = simulate_cadence(1, 10_000, Pacing::Vsync(2), 600);
        assert!(fps_x10(&composed).abs_diff(300) <= 2);
        assert!(pulses <= 601);

        let (_, pulses) = simulate_cadence(1, 18_182, Pacing::Buffer, 600);
        assert!(pulses <= 601, "{pulses} pulses in 600 refreshes");
    }

    /// Queues a frame on `layer` and tells the compositor, as `QueueBuffer` does.
    fn queue_frame(displays: &SharedDisplay, layer: u64, swap_interval: i32) {
        use crate::services::buffer_queue::QueueBufferMetadata;

        let mut d = displays.lock();
        let queue = d.layer_queue_mut(layer).expect("layer");
        let slot = queue.dequeue().expect("free slot");
        let meta = QueueBufferMetadata {
            swap_interval,
            ..QueueBufferMetadata::default()
        };
        queue.queue_with_metadata(slot, meta).expect("queue");
        d.notify_buffer_queued();
    }

    /// The refresh ticks (of `ticks`) on which each of two layers that always have
    /// a frame ready is composed, given their `swap_interval`s.
    fn composed_ticks(intervals: [i32; 2], pacing: super::SwapPacing, ticks: u64) -> [Vec<u64>; 2] {
        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let layers = intervals.map(|_| displays.lock().create_managed_layer());
        let mut cadence = super::SwapCadence::new(1);
        let mut composed_at = [Vec::new(), Vec::new()];
        for tick in 1..=ticks {
            for (layer, interval) in layers.into_iter().zip(intervals) {
                let pending = {
                    let mut d = displays.lock();
                    d.layer_queue_mut(layer).unwrap().queued_count()
                };
                if pending == 0 {
                    queue_frame(&displays, layer, interval);
                }
            }
            displays.lock().begin_refresh();
            if cadence.tick() {
                // Only the first attempt on a tick may find a frame.
                let next = crate::services::binder::compose_due_layers(&displays, pacing)
                    .expect("a layer is due");
                cadence.on_composed(next, pacing == super::SwapPacing::EveryTick);
                let again = crate::services::binder::compose_due_layers(&displays, pacing);
                assert_eq!(again, None);
            }
            for (layer, composed_at) in layers.into_iter().zip(&mut composed_at) {
                let mut d = displays.lock();
                if d.layer_queue_mut(layer).unwrap().queued_count() == 0 {
                    composed_at.push(tick);
                }
            }
        }
        composed_at
    }

    #[test]
    fn layers_keep_their_own_swap_interval() {
        use super::SwapPacing;

        let every = |n: usize| (1..=12).step_by(n).collect::<Vec<u64>>();
        for (intervals, [first, second]) in [
            ([1, 1], [1, 1]),
            ([1, 2], [1, 2]),
            ([2, 1], [2, 1]),
            ([2, 3], [2, 3]),
            // Unbounded, but the other layer is not.
            ([0, 2], [1, 2]),
        ] {
            let composed = composed_ticks(intervals, SwapPacing::Interval, 12);
            assert_eq!(composed, [every(first), every(second)], "{intervals:?}");
        }
        let turbo = composed_ticks([2, 3], SwapPacing::EveryTick, 12);
        assert_eq!(turbo, [every(1), every(1)]);
    }

    #[test]
    fn compositor_thread_drains_every_layer() {
        use ryujinx_common::configuration::VSyncMode;
        use std::time::{Duration, Instant};

        let _no_burst = JIT_BURST_LOCK.read();
        for mode in [VSyncMode::Switch, VSyncMode::Unbounded] {
            let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
            let layers = [(); 2].map(|()| displays.lock().create_managed_layer());
            for _ in 0..4 {
                for layer in layers {
                    queue_frame(&displays, layer, 1);
                }
            }
            let compositor =
                VsyncCompositor::start_for_displays_with_mode(Arc::clone(&displays), mode, 60);
            let start = Instant::now();
            loop {
                let pending = layers.map(|layer| {
                    let mut d = displays.lock();
                    d.layer_queue_mut(layer).unwrap().queued_count()
                });
                // The layers advance together instead of one after the other.
                assert!(
                    pending[0].abs_diff(pending[1]) <= 1,
                    "{mode:?}: {pending:?}"
                );
                if pending == [0, 0] {
                    break;
                }
                assert!(
                    start.elapsed() < Duration::from_secs(5),
                    "{mode:?}: {pending:?}"
                );
                std::thread::sleep(Duration::from_micros(200));
            }
            drop(compositor);
        }
    }

    /// Queues `frames` frames on a fresh layer composed by a running compositor,
    /// `work` after the previous one was composed. Returns how long each waited in
    /// the queue and the total time.
    fn run_live_title(
        mode: ryujinx_common::configuration::VSyncMode,
        swap_interval: i32,
        work: std::time::Duration,
        frames: usize,
    ) -> (Vec<std::time::Duration>, std::time::Duration) {
        use std::time::{Duration, Instant};

        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let layer = displays.lock().create_managed_layer();
        let compositor =
            VsyncCompositor::start_for_displays_with_mode(Arc::clone(&displays), mode, 60);
        let mut waits = Vec::with_capacity(frames);
        let mut first_composed = None;
        for _ in 0..=frames {
            std::thread::sleep(work);
            let queued_at = Instant::now();
            queue_frame(&displays, layer, swap_interval);
            while displays
                .lock()
                .layer_queue_mut(layer)
                .is_some_and(|q| q.queued_count() > 0)
            {
                assert!(queued_at.elapsed() < Duration::from_secs(5), "frame stuck");
                std::thread::sleep(Duration::from_micros(200));
            }
            // The first frame only aligns the title with the refresh ticks.
            if first_composed.is_some() {
                waits.push(queued_at.elapsed());
            } else {
                first_composed = Some(Instant::now());
            }
        }
        drop(compositor);
        (waits, first_composed.expect("composed").elapsed())
    }

    #[test]
    fn compositor_thread_wakes_for_late_frames_only() {
        use ryujinx_common::configuration::VSyncMode;
        use std::time::Duration;

        let _no_burst = JIT_BURST_LOCK.read();
        let (late, late_custom, fast_60, fast_30) = std::thread::scope(|s| {
            let late =
                s.spawn(|| run_live_title(VSyncMode::Switch, 1, Duration::from_millis(22), 15));
            let late_custom =
                s.spawn(|| run_live_title(VSyncMode::Custom, 1, Duration::from_millis(22), 15));
            let fast_60 = s.spawn(|| run_live_title(VSyncMode::Switch, 1, Duration::ZERO, 20));
            let fast_30 =
                s.spawn(|| run_live_title(VSyncMode::Switch, 2, Duration::from_millis(20), 10));
            (
                late.join().unwrap(),
                late_custom.join().unwrap(),
                fast_60.join().unwrap(),
                fast_30.join().unwrap(),
            )
        });

        // A 22 ms frame misses its 16.7 ms tick; the next is another 11 ms away.
        for (mut waits, _) in [late, late_custom] {
            waits.sort_unstable();
            let median = waits[waits.len() / 2];
            assert!(
                median < Duration::from_millis(6),
                "late frame waited {median:?}"
            );
        }
        // Fast titles cannot beat 60 / 30 Hz. The first interval may be short, if
        // the frame before it was late.
        let tick = Duration::from_nanos(VsyncCompositor::FRAME_INTERVAL_NS);
        assert!(fast_60.1 >= tick * 18, "20 frames in {:?}", fast_60.1);
        assert!(fast_30.1 >= tick * 17, "10 frames in {:?}", fast_30.1);
    }

    #[test]
    fn list_displays_returns_default_display_info_struct() {
        let mut svc = ApplicationDisplayService::new();
        let req = HipcMessage::default();
        let reply = svc.dispatch(&ServiceContext {
            command_id: super::vi_command::LIST_DISPLAYS,
            input: &[],
            request: &req,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(
            u64::from_le_bytes(reply.output[0..8].try_into().unwrap()),
            1
        );
        assert_eq!(reply.recv_data.len(), 0x60);
        assert_eq!(&reply.recv_data[0..8], b"Default\0");
        assert_eq!(reply.recv_data[0x40], 1);
        assert_eq!(
            u64::from_le_bytes(reply.recv_data[0x48..0x50].try_into().unwrap()),
            1
        );
        assert_eq!(
            u64::from_le_bytes(reply.recv_data[0x50..0x58].try_into().unwrap()),
            1920
        );
        assert_eq!(
            u64::from_le_bytes(reply.recv_data[0x58..0x60].try_into().unwrap()),
            1080
        );
    }

    #[test]
    fn managed_layer_can_be_closed_and_reopened_until_destroyed() {
        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let layer_id = displays.lock().create_managed_layer();
        let mut svc = ApplicationDisplayService::with_manager(Arc::clone(&displays));
        let mut mgr = ManagerDisplayService::new(Arc::clone(&displays));
        let req = HipcMessage::default();

        let mut open_in = vec![0u8; 0x50];
        open_in[..7].copy_from_slice(b"Default");
        open_in[0x40..0x48].copy_from_slice(&layer_id.to_le_bytes());

        // First OpenLayer succeeds.
        let r1 = svc.dispatch(&ServiceContext {
            command_id: super::vi_command::OPEN_LAYER,
            input: &open_in,
            request: &req,
        });
        assert_eq!(r1.result, 0);

        // CloseLayer transitions ManagedOpened -> ManagedClosed without destroying the layer.
        let r_close = svc.dispatch(&ServiceContext {
            command_id: super::vi_command::CLOSE_LAYER,
            input: &layer_id.to_le_bytes(),
            request: &req,
        });
        assert_eq!(r_close.result, 0);

        // Re-opening the same managed layer (e.g. Source Engine / Portal) succeeds.
        let r2 = svc.dispatch(&ServiceContext {
            command_id: super::vi_command::OPEN_LAYER,
            input: &open_in,
            request: &req,
        });
        assert_eq!(r2.result, 0);

        // DestroyManagedLayer permanently removes it so a later OpenLayer fails.
        let r_destroy = mgr.dispatch(&ServiceContext {
            command_id: super::manager_command::DESTROY_MANAGED_LAYER,
            input: &layer_id.to_le_bytes(),
            request: &req,
        });
        assert_eq!(r_destroy.result, 0);
        let r3 = svc.dispatch(&ServiceContext {
            command_id: super::vi_command::OPEN_LAYER,
            input: &open_in,
            request: &req,
        });
        assert_ne!(r3.result, 0);
    }
}
