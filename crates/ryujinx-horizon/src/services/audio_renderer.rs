// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `audren:u` audio-renderer service: `IAudioRendererManager` and its
//! `IAudioRenderer`/`IAudioDevice` sub-objects.
//!
//! A guest queries the work-buffer size, opens an `IAudioRenderer` for a
//! configuration, then drives it with `RequestUpdate` each audio frame (the DSP
//! graph parsed + folded by [`AudioRenderSystem`]). The actual mixing/decoding
//! lives in `ryujinx-audio`; this is the IPC surface over it.
//!
//! Rendered frames are routed to a hardware device session: on `Start` the
//! renderer opens an output session on the host driver, and each render tick
//! interleaves the final mix to PCM16 and queues it for playback. The per-frame
//! `QuerySystemEvent` hands the guest a real waitable event that is signalled on
//! `Start` and on every 5 ms host renderer tick while started (matching C#
//! `AudioRendererManager.Worker`), so guest audio threads waiting on the event
//! before issuing `RequestUpdate` wake cleanly and pace at 200 Hz.
//!
//! In [`ExecutionMode::Auto`] the DSP work runs on a per-renderer `ryujinx-adsp`
//! worker thread, one frame behind the guest, as the console's audio coprocessor
//! does: `RequestUpdate` folds the blob, hands the frame to the worker, and
//! replies without waiting for the mix. Every command that touches the render
//! state waits for the frames already handed over first, so the worker and the
//! IPC side never interleave and the output matches rendering inline.
//!
//! Each host tick is worth one frame in that mode ([`FramePacing`]). A tick the
//! guest answers with `RequestUpdate` renders right then; one it misses renders
//! from the last committed state when the next tick arrives, so a guest that
//! stalls does not leave a hole in the audio.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::thread::JoinHandle;

use parking_lot::{Condvar, Mutex, MutexGuard};
use ryujinx_audio::backends::DummyHardwareDeviceDriver;
use ryujinx_audio::common::{AudioBuffer, SampleFormat};
use ryujinx_audio::integration::{
    AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession,
};
use ryujinx_audio::renderer::dsp::saturate_to_i16;
use ryujinx_audio::renderer::parameter::{AudioRendererConfiguration, ExecutionMode};
use ryujinx_audio::renderer::server::AudioRenderSystem;
use ryujinx_audio::renderer::server::behaviour::BehaviourInfo;

/// The output device channel count (the stereo jack the HLE renderer exposes).
const OUTPUT_CHANNEL_COUNT: usize = 2;

/// The most frames that may wait for the `ryujinx-adsp` worker. If it falls
/// further behind, frames are dropped instead of playing in a burst later.
const MAX_FRAMES_DUE: u64 = 3;

use crate::services::{INVALID_REQUEST, UNKNOWN_COMMAND};
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

mod rc {
    use crate::services::result;
    const MODULE: u32 = 153; // Audio.
    pub const OPERATION_FAILED: u32 = result(MODULE, 2);
    pub const INVALID_UPDATE_INFO: u32 = result(MODULE, 41);
}

/// Size in bytes of a `DeviceName` entry.
const DEVICE_NAME_SIZE: usize = 0x100;

/// Encodes a single `DeviceName` (up to `len` bytes, NUL-padded).
fn encode_device_name(name: &str, len: usize) -> Vec<u8> {
    let mut buffer = vec![0u8; len];
    if len == 0 {
        return buffer;
    }
    let bytes = name.as_bytes();
    let n = bytes.len().min(len.saturating_sub(1));
    buffer[..n].copy_from_slice(&bytes[..n]);
    buffer
}

/// Decodes a NUL-terminated `DeviceName` from an IPC send buffer.
fn decode_device_name(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

/// How the guest responded to the latest host tick.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum TickState {
    /// The host has not ticked since `Start`, so nothing paces the guest and
    /// every `RequestUpdate` renders a frame.
    #[default]
    None,
    /// The tick has no frame yet.
    Unanswered,
    /// `RequestUpdate` rendered the tick's frame.
    Answered,
}

/// The state behind a [`FramePacing`].
#[derive(Default)]
struct PacingState {
    /// Whether the renderer is between `Start` and `Stop`.
    started: bool,
    /// Whether a `ryujinx-adsp` worker renders the frames. Without one, ticks
    /// only signal the guest.
    has_worker: bool,
    tick: TickState,
    /// Frames handed to the worker so far.
    queued: u64,
    /// Frames of `queued` the worker is done with.
    finished: u64,
    /// Whether the renderer is closing: the worker exits once nothing is due.
    shutdown: bool,
}

impl PacingState {
    /// Hands the worker a frame, unless [`MAX_FRAMES_DUE`] are waiting already.
    const fn queue_frame(&mut self) {
        if self.queued - self.finished < MAX_FRAMES_DUE {
            self.queued += 1;
        }
    }
}

/// Decides when an [`AudioRenderer`]'s worker renders. The renderer, the worker,
/// and the manager's tick hook share it. It has its own lock, so a tick never
/// waits for a frame that is rendering.
#[derive(Default)]
pub struct FramePacing {
    state: Mutex<PacingState>,
    /// Signaled whenever `queued`, `finished` or `shutdown` changes.
    changed: Condvar,
}

impl FramePacing {
    /// Lets ticks signal the guest and, with a worker, render the frames it misses.
    fn start(&self, has_worker: bool) {
        let mut state = self.state.lock();
        state.started = true;
        state.has_worker = has_worker;
    }

    /// Ends what [`start`](Self::start) began. Frames already handed over still
    /// render.
    fn stop(&self) {
        let mut state = self.state.lock();
        state.started = false;
        state.tick = TickState::None;
    }

    /// Stops and makes the worker exit once it finished the frames it has.
    fn shut_down(&self) {
        self.stop();
        self.state.lock().shutdown = true;
        self.changed.notify_all();
    }

    /// Counts a host tick, rendering the previous one's frame if the guest never
    /// answered it. Returns whether the renderer is started, in which case the
    /// guest must be signaled.
    fn tick(&self) -> bool {
        let mut state = self.state.lock();
        if !state.started {
            return false;
        }
        if state.has_worker {
            let missed = state.tick == TickState::Unanswered;
            state.tick = TickState::Unanswered;
            if missed {
                state.queue_frame();
                drop(state);
                self.changed.notify_all();
            }
        }
        true
    }

    /// Hands over the frame of a `RequestUpdate`. If the current tick already has
    /// its frame, the new state waits for the next tick's.
    fn answer_tick(&self) {
        let mut state = self.state.lock();
        match state.tick {
            TickState::None => {}
            TickState::Unanswered => state.tick = TickState::Answered,
            TickState::Answered => return,
        }
        state.queue_frame();
        drop(state);
        self.changed.notify_all();
    }

    /// Waits until the worker finished every frame handed over before the call.
    /// Ticks that arrive meanwhile do not prolong the wait.
    fn wait_for_frames(&self) {
        let mut state = self.state.lock();
        let target = state.queued;
        while state.finished < target {
            self.changed.wait(&mut state);
        }
    }

    /// Blocks the worker until a frame is due. Returns `false` once it must exit.
    fn next_frame(&self) -> bool {
        let mut state = self.state.lock();
        while state.finished == state.queued && !state.shutdown {
            self.changed.wait(&mut state);
        }
        state.finished < state.queued
    }

    /// Marks the frame [`next_frame`](Self::next_frame) announced as done.
    fn finish_frame(&self) {
        self.state.lock().finished += 1;
        self.changed.notify_all();
    }
}

/// The render state an [`AudioRenderer`] shares with its `ryujinx-adsp` worker.
struct AdspState {
    system: AudioRenderSystem,
    memory: Arc<dyn AudioMemoryManager>,
    /// The output session, opened lazily on the first `Start`.
    session: Option<Arc<dyn HardwareDeviceSession>>,
    next_buffer_tag: u64,
    rendering_time_limit: u32,
    voice_drop_parameter: f32,
    /// The interleaved PCM16 bytes of one output frame. The device session hands
    /// the storage back after each push, so steady-state playback reuses it.
    pcm_scratch: Vec<u8>,
}

/// An `IAudioRenderer` instance: wraps an [`AudioRenderSystem`] and drives it
/// from guest `RequestUpdate` blobs. Mirrors C# `IAudioRenderer`.
pub struct AudioRenderer {
    /// The render state. Lock it through [`idle`](Self::idle).
    adsp: Arc<Mutex<AdspState>>,
    /// The `ryujinx-adsp` thread, spawned by the first `Start` in `Auto` mode and
    /// joined on drop.
    worker: Option<JoinHandle<()>>,
    driver: Arc<dyn HardwareDeviceDriver>,
    /// The per-frame event signalled on `Start` and every audio-renderer tick
    /// while active (matching C# `AudioRendererManager.SendCommands`); handed
    /// to the guest (as a real handle) by `QuerySystemEvent`.
    system_event: ServiceEvent,
    /// Shared with [`AudioRendererManager`]'s tick hook so the coordinator can
    /// drive `system_event` and the worker at the 5 ms audio-frame cadence
    /// whenever the renderer is started, even if the guest audio thread waits on
    /// `QuerySystemEvent` before issuing its first `RequestUpdate`.
    pacing: Arc<FramePacing>,
    pending_events: Vec<ServiceEvent>,
    execution_mode: ExecutionMode,
    /// Reusable receive-buffer scratch for `RequestUpdate` (avoids per-call
    /// heap allocation + zero-fill across 70K+ updates).
    output_scratch: Vec<u8>,
    /// High-water mark of bytes in `output_scratch` that may be non-zero from
    /// a previous call (every byte at `output_scratch_dirty..` is guaranteed 0).
    output_scratch_dirty: usize,
    /// Guest address of the most recent direct `RequestUpdate` output write
    /// (`0` if none yet).
    last_guest_out_va: u64,
    /// Byte length of the guest output buffer at `last_guest_out_va` whose
    /// trailing padding past `last_guest_out_written` is already zeroed.
    last_guest_out_len: usize,
    /// Number of leading bytes written to `last_guest_out_va` on the previous
    /// `RequestUpdate` (used to skip re-copying unchanged trailing zeros).
    last_guest_out_written: usize,
}

impl AdspState {
    /// The state of a stopped renderer for `config`, with no session yet.
    fn new(config: &AudioRendererConfiguration, memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            system: AudioRenderSystem::new(config),
            memory,
            session: None,
            next_buffer_tag: 0,
            rendering_time_limit: 100,
            voice_drop_parameter: 1.0,
            pcm_scratch: Vec::new(),
        }
    }

    /// Renders one frame (executing sinks, 5.1->stereo downmix, and upsampling)
    /// and, if playback is active, encodes its interleaved PCM16 output into an
    /// [`AudioBuffer`] paired with a cloned session handle so the caller can
    /// push to the host audio driver outside the render mutex.
    fn render_and_prepare_output(
        &mut self,
    ) -> Option<(Arc<dyn HardwareDeviceSession>, AudioBuffer)> {
        self.system.render_device_output(self.memory.as_ref());
        if tracing::enabled!(tracing::Level::DEBUG) && self.next_buffer_tag % 500 == 0 {
            let active_voices: Vec<_> = self
                .system
                .voices()
                .iter()
                .enumerate()
                .filter(|(_, v)| v.in_use)
                .take(8)
                .map(|(i, v)| {
                    let mut sample_head = [0u8; 8];
                    if let Some(wb) = v.wave_buffers.iter().find(|w| w.address != 0) {
                        self.memory.read(wb.address, &mut sample_head);
                    }
                    format!(
                        "v{i}(st={:?},fmt={:?},sr={},ch={},p={:.2},vol={:.2},mix={},spl={},valid={:?},wbc={},played={},head={:02x?})",
                        v.play_state,
                        v.sample_format,
                        v.sample_rate,
                        v.channel_count,
                        v.pitch,
                        v.volume,
                        v.mix_id,
                        v.splitter_id,
                        v.wave_buffer_valid,
                        v.wave_buffers_count,
                        v.played_sample_count,
                        sample_head,
                    )
                })
                .collect();
            let active_effects: Vec<_> = self
                .system
                .effects()
                .iter()
                .enumerate()
                .filter(|(_, e)| e.is_active())
                .map(|(i, e)| format!("e{i}({:?},mix={})", e.effect_type, e.mix_id))
                .collect();
            let active_mixes: Vec<_> = self
                .system
                .mixes()
                .iter()
                .enumerate()
                .filter(|(_, m)| m.is_used)
                .map(|(i, m)| {
                    format!(
                        "m{i}(vol={:.2},bufs={},dst={},spl={})",
                        m.volume, m.buffer_count, m.destination_mix_id, m.destination_splitter_id
                    )
                })
                .collect();
            let peak = self
                .system
                .device_output()
                .iter()
                .flat_map(|ch| ch.iter())
                .fold(0.0f32, |acc, &s| acc.max(s.abs()));
            tracing::debug!(
                tag = self.next_buffer_tag,
                peak,
                ?active_voices,
                ?active_effects,
                ?active_mixes,
                "AudioRenderer frame snapshot"
            );
        }
        let session = Arc::clone(self.session.as_ref()?);
        let mix = self.system.device_output();
        if mix.is_empty() {
            return None;
        }
        let mut data = std::mem::take(&mut self.pcm_scratch);
        write_stereo_pcm16(mix, &mut data);
        self.next_buffer_tag += 1;
        // `data_pointer` is a non-zero sentinel so the session uses the host-side
        // `data` directly instead of reading guest memory.
        let buffer = AudioBuffer {
            buffer_tag: self.next_buffer_tag,
            data_pointer: 1,
            data_size: u64::try_from(data.len()).unwrap_or(0),
            played_timestamp: 0,
            data,
        };
        Some((session, buffer))
    }

    /// Renders one frame and, if playback is active, queues its interleaved
    /// PCM16 output to the device session inline.
    fn render_frame(&mut self) {
        if let Some((session, mut buffer)) = self.render_and_prepare_output() {
            session.register_buffer(&mut buffer);
            self.pcm_scratch = session.queue_buffer_reclaim(buffer);
        }
    }
}

/// The body of the `ryujinx-adsp` thread: renders each frame that is due until
/// the renderer closes. The state mutex is released while queuing the rendered
/// buffer to the host audio driver; the frame counts as finished only after the
/// push, so strict frame ordering and `pcm_scratch` reuse are preserved.
fn run_adsp(adsp: &Mutex<AdspState>, pacing: &FramePacing) {
    while pacing.next_frame() {
        // Finish the frame even if it panics; otherwise the next command and the
        // join on drop would wait forever.
        let mut state = adsp.lock();
        let pending_push = catch_unwind(AssertUnwindSafe(|| state.render_and_prepare_output()))
            .unwrap_or_else(|_| {
                tracing::error!("AudioRenderer frame panicked and was dropped");
                None
            });
        drop(state);
        if let Some((session, mut buffer)) = pending_push {
            let reclaimed = catch_unwind(AssertUnwindSafe(|| {
                session.register_buffer(&mut buffer);
                session.queue_buffer_reclaim(buffer)
            }));
            drop(session);
            match reclaimed {
                Ok(buf) => adsp.lock().pcm_scratch = buf,
                Err(_) => {
                    tracing::error!("AudioRenderer output push panicked and was dropped");
                }
            }
        }
        pacing.finish_frame();
    }
}

impl Drop for AudioRenderer {
    fn drop(&mut self) {
        self.pacing.shut_down();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl AudioRenderer {
    /// Creates a stopped renderer for `config`. `system_event` and `pacing` are
    /// shared with the manager's tick hook.
    fn new(
        config: &AudioRendererConfiguration,
        driver: Arc<dyn HardwareDeviceDriver>,
        memory: Arc<dyn AudioMemoryManager>,
        system_event: ServiceEvent,
        pacing: Arc<FramePacing>,
    ) -> Self {
        Self {
            adsp: Arc::new(Mutex::new(AdspState::new(config, memory))),
            worker: None,
            driver,
            system_event,
            pacing,
            pending_events: Vec::new(),
            execution_mode: config.execution_mode,
            output_scratch: Vec::new(),
            output_scratch_dirty: 0,
            last_guest_out_va: 0,
            last_guest_out_len: 0,
            last_guest_out_written: 0,
        }
    }

    /// Locks the render state once the frames already handed over are finished.
    fn idle(&self) -> MutexGuard<'_, AdspState> {
        self.pacing.wait_for_frames();
        self.adsp.lock()
    }

    /// Spawns the `ryujinx-adsp` thread unless it already runs. If the host
    /// refuses, `RequestUpdate` renders inline and the next `Start` retries.
    fn start_worker(&mut self) {
        if self.worker.is_some() {
            return;
        }
        let adsp = Arc::clone(&self.adsp);
        let pacing = Arc::clone(&self.pacing);
        self.worker = std::thread::Builder::new()
            .name("ryujinx-adsp".into())
            .spawn(move || run_adsp(&adsp, &pacing))
            .inspect_err(|err| tracing::warn!("failed to spawn ryujinx-adsp: {err}"))
            .ok();
    }

    /// Command 4/10: `RequestUpdate` -- parse the input blob (a send buffer),
    /// fold it into the renderer state, write the reply blob (a receive buffer),
    /// and advance one render frame (routing its output to the device session)
    /// unless the current host tick already has its frame.
    ///
    /// The frame itself renders on the worker after this returns; only the
    /// previous ones, if still running, are waited for.
    fn request_update(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        // The input blob is the first send buffer, resolved from real guest memory
        // by the CPU<->service bridge (`send_data`) -- like every other buffer-taking
        // service. `AdspState::memory` is the audio-output backing (the unbound
        // `NullAudioMemory` placeholder host-side), NOT the IPC buffers, so reading
        // the blob from it yielded zeros and rejected every update (`InvalidUpdateInfo`).
        let input = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
        let out_buf = ctx.request.out_buffer(0);
        let output_len = out_buf.map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
        let mut output_scratch = std::mem::take(&mut self.output_scratch);
        if output_scratch.len() < output_len {
            output_scratch.resize(output_len, 0);
        }

        let mut state = self.idle();
        let update_res = state
            .system
            .update(input, &mut output_scratch[..output_len]);
        if update_res.is_ok() {
            // Only render automatically when started AND in Auto execution mode
            // (Manual mode renders explicitly via cmd 11 `ExecuteAudioRenderer`;
            // rendering unconditionally caused double-speed audio in Manual mode
            // and stray renders while Stopped).
            if state.system.is_active() && self.execution_mode == ExecutionMode::Auto {
                if self.worker.is_some() {
                    drop(state);
                    self.pacing.answer_tick();
                } else {
                    state.render_frame();
                    drop(state);
                }
            } else {
                drop(state);
            }
            self.output_scratch = output_scratch;
            // `system.update` overwrites every byte in `0..written`; clear any
            // stale tail only if a previous call dirtied past `written`.
            let written = if output_len >= 64 {
                usize::try_from(u32::from_le_bytes([
                    self.output_scratch[60],
                    self.output_scratch[61],
                    self.output_scratch[62],
                    self.output_scratch[63],
                ]))
                .unwrap_or(output_len)
                .min(output_len)
            } else {
                output_len
            };
            if self.output_scratch_dirty > written {
                self.output_scratch[written..self.output_scratch_dirty].fill(0);
            }
            self.output_scratch_dirty = written;

            // Write straight into guest memory when a direct receive buffer is
            // available (zero per-update `Vec` allocation). On the first write
            // to a guest output buffer (or if its address/length grows), copy
            // all `output_len` bytes to guarantee a zeroed tail; on repeated
            // steady-state updates to the same `(out_va, output_len)`, skip
            // re-copying unchanged zero padding past `max(written, prev_written)`.
            let wrote_direct = match (memory, out_buf) {
                (Some(mem), Some((out_va, _))) if out_va != 0 && output_len > 0 => {
                    let same_clean_buf =
                        out_va == self.last_guest_out_va && output_len <= self.last_guest_out_len;
                    let write_len = if same_clean_buf {
                        written.max(self.last_guest_out_written).min(output_len)
                    } else {
                        output_len
                    };
                    let ok = mem.write(out_va, &self.output_scratch[..write_len]);
                    if ok {
                        self.last_guest_out_va = out_va;
                        if !same_clean_buf {
                            self.last_guest_out_len = output_len;
                        }
                        self.last_guest_out_written = written;
                    } else {
                        self.last_guest_out_va = 0;
                        self.last_guest_out_len = 0;
                        self.last_guest_out_written = 0;
                    }
                    ok
                }
                _ => output_len == 0,
            };
            if wrote_direct {
                ServiceReply::ok_empty()
            } else {
                ServiceReply {
                    recv_data: self.output_scratch[..output_len].to_vec(),
                    ..ServiceReply::ok_empty()
                }
            }
        } else {
            drop(state);
            self.output_scratch = output_scratch;
            self.output_scratch_dirty = self.output_scratch_dirty.max(output_len);
            ServiceReply::err(rc::INVALID_UPDATE_INFO)
        }
    }

    /// Command 5: `Start` -- mark the renderer active, open the output session
    /// (and spawn the `Auto`-mode worker) on the first start, and signal the system event immediately so any
    /// audio worker thread waiting on `QuerySystemEvent` before its first
    /// `RequestUpdate` wakes up (matching C# `AudioRenderSystem.SendCommands`).
    fn start(&mut self) {
        if self.execution_mode == ExecutionMode::Auto {
            self.start_worker();
        }
        let mut state = self.idle();
        state.system.set_active(true);
        if let Some(session) = &state.session {
            // Restarting after a prior `Stop` must call `session.start()` again;
            // skipping this branch permanently silenced audio after any Stop->Start.
            session.start();
        } else {
            let channels = u32::try_from(OUTPUT_CHANNEL_COUNT).unwrap_or(2);
            let output_rate = if matches!(state.system.sample_count(), 40 | 80 | 160) {
                ryujinx_audio::constants::TARGET_SAMPLE_RATE
            } else {
                state.system.sample_rate()
            };
            if let Ok(session) = self.driver.open_device_session(
                Direction::Output,
                Arc::clone(&state.memory),
                SampleFormat::PcmInt16,
                output_rate,
                channels,
            ) {
                session.start();
                state.session = Some(session);
            }
        }
        drop(state);
        self.pacing.start(self.worker.is_some());
        self.system_event.signal();
    }

    /// Command 6: `Stop` -- mark the renderer inactive and stop the session.
    fn stop(&self) {
        // First, so no tick adds a frame once `idle` returns.
        self.pacing.stop();
        let mut state = self.idle();
        state.system.set_active(false);
        if let Some(session) = &state.session {
            session.stop();
        }
    }
    fn dispatch_inner(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            // GetSampleRate.
            0 => ServiceReply::ok(self.idle().system.sample_rate().to_le_bytes().to_vec()),
            // GetSampleCount.
            1 => {
                let count = u32::try_from(self.idle().system.sample_count()).unwrap_or(0);
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            // GetMixBufferCount.
            2 => {
                let count = u32::try_from(self.idle().system.mix_buffer_count()).unwrap_or(0);
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            // GetState: 0 = Started, 1 = Stopped.
            3 => {
                let state = u32::from(!self.idle().system.is_active());
                ServiceReply::ok(state.to_le_bytes().to_vec())
            }
            // RequestUpdate / RequestUpdateAuto.
            4 | 10 => self.request_update(ctx, memory),
            // Start.
            5 => {
                self.start();
                ServiceReply::ok(vec![])
            }
            // Stop.
            6 => {
                self.stop();
                ServiceReply::ok(vec![])
            }
            // QuerySystemEvent -> a copy handle to the per-frame event.
            7 => {
                self.pending_events.push(self.system_event.clone());
                ServiceReply::ok(vec![])
            }
            // SetRenderingTimeLimit.
            8 => {
                if ctx.input.len() >= 4 {
                    self.idle().rendering_time_limit =
                        u32::from_le_bytes(ctx.input[0..4].try_into().unwrap_or([0; 4]));
                }
                ServiceReply::ok(vec![])
            }
            // GetRenderingTimeLimit.
            9 => ServiceReply::ok(self.idle().rendering_time_limit.to_le_bytes().to_vec()),
            // ExecuteAudioRenderer (manual-execution render tick).
            11 => {
                self.idle().render_frame();
                ServiceReply::ok(vec![])
            }
            // SetVoiceDropParameter (15.0.0+).
            12 => {
                if ctx.input.len() >= 4 {
                    self.idle().voice_drop_parameter =
                        f32::from_le_bytes(ctx.input[0..4].try_into().unwrap_or([0; 4]));
                }
                ServiceReply::ok(vec![])
            }
            // GetVoiceDropParameter (15.0.0+).
            13 => ServiceReply::ok(self.idle().voice_drop_parameter.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl IpcService for AudioRenderer {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_inner(ctx, None)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        self.dispatch_inner(ctx, memory)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// A virtual output device entry exposed by [`AudioDevice`], mirroring C#
/// `VirtualDevice` + per-session volume state.
struct VirtualDeviceEntry {
    name: &'static str,
    is_external_output: bool,
    is_usb: bool,
    volume: f32,
}

impl VirtualDeviceEntry {
    const fn output_device_name(&self) -> &'static str {
        if self.is_external_output {
            "AudioExternalOutput"
        } else {
            self.name
        }
    }
}

/// An `IAudioDevice` instance: device enumeration, volume tracking, and
/// notification event queries. Mirrors C# `AudioDevice`.
pub struct AudioDevice {
    devices: [VirtualDeviceEntry; 5],
    driver: Option<Arc<dyn HardwareDeviceDriver>>,
    is_usb_device_supported: bool,
    auto_tune_enabled: bool,
    /// System / input / output device-change events handed to the guest.
    audio_event: ServiceEvent,
    audio_input_event: ServiceEvent,
    audio_output_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl AudioDevice {
    /// The active output device this HLE renderer exposes (mirrors C#
    /// `VirtualDeviceSessionRegistry.ActiveDevice`).
    const ACTIVE_DEVICE_NAME: &'static str = "AudioTvOutput";

    fn new(revision: i32, driver: Option<Arc<dyn HardwareDeviceDriver>>) -> Self {
        let mut info = BehaviourInfo::new();
        info.set_user_revision(revision);
        Self {
            devices: [
                VirtualDeviceEntry {
                    name: "AudioStereoJackOutput",
                    is_external_output: true,
                    is_usb: false,
                    volume: 1.0,
                },
                VirtualDeviceEntry {
                    name: "AudioBuiltInSpeakerOutput",
                    is_external_output: false,
                    is_usb: false,
                    volume: 1.0,
                },
                VirtualDeviceEntry {
                    name: "AudioTvOutput",
                    is_external_output: false,
                    is_usb: false,
                    volume: 1.0,
                },
                VirtualDeviceEntry {
                    name: "AudioUsbDeviceOutput",
                    is_external_output: true,
                    is_usb: true,
                    volume: 1.0,
                },
                VirtualDeviceEntry {
                    name: "AudioExternalOutput",
                    is_external_output: true,
                    is_usb: false,
                    volume: 1.0,
                },
            ],
            driver,
            is_usb_device_supported: info.is_audio_usb_device_output_supported(),
            auto_tune_enabled: false,
            audio_event: ServiceEvent::new(),
            audio_input_event: ServiceEvent::new(),
            audio_output_event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }

    fn list_devices(&self, ctx: &ServiceContext, output_names: bool) -> ServiceReply {
        let out_len = ctx
            .request
            .out_buffer(0)
            .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
        let max_count = out_len / DEVICE_NAME_SIZE;
        let mut count = 0u32;
        let mut recv_data = Vec::new();

        for device in &self.devices {
            if !self.is_usb_device_supported && device.is_usb {
                continue;
            }
            if usize::try_from(count).unwrap_or(usize::MAX) >= max_count {
                break;
            }
            let name = if output_names {
                device.output_device_name()
            } else {
                device.name
            };
            recv_data.extend_from_slice(&encode_device_name(name, DEVICE_NAME_SIZE));
            count += 1;
        }

        ServiceReply {
            recv_data,
            ..ServiceReply::ok(count.to_le_bytes().to_vec())
        }
    }

    fn active_device_name(ctx: &ServiceContext) -> ServiceReply {
        let out_len = ctx
            .request
            .out_buffer(0)
            .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
        let recv_data = encode_device_name(Self::ACTIVE_DEVICE_NAME, out_len.min(DEVICE_NAME_SIZE));
        ServiceReply {
            recv_data,
            ..ServiceReply::ok(vec![])
        }
    }

    fn find_device_index(&self, name: &str, ignore_rev_limitation: bool) -> Option<usize> {
        self.devices.iter().position(|d| {
            d.name == name && (ignore_rev_limitation || self.is_usb_device_supported || !d.is_usb)
        })
    }

    fn set_volume(&mut self, ctx: &ServiceContext) -> ServiceReply {
        if ctx.input.len() >= 4 {
            let volume = f32::from_le_bytes(ctx.input[0..4].try_into().unwrap_or([0; 4]));
            if let Some(raw_name) = ctx.request.send_data.first() {
                let name = decode_device_name(raw_name);
                if let Some(mut idx) = self.find_device_index(name, true) {
                    if !self.is_usb_device_supported && self.devices[idx].is_usb {
                        idx = 0;
                    }
                    self.devices[idx].volume = volume;
                    if self.devices[idx].name == Self::ACTIVE_DEVICE_NAME {
                        if let Some(ref drv) = self.driver {
                            drv.set_volume(volume);
                        }
                    }
                }
            }
        }
        ServiceReply::ok(vec![])
    }

    fn get_volume(&self, ctx: &ServiceContext) -> ServiceReply {
        let volume = ctx.request.send_data.first().map_or(1.0f32, |raw_name| {
            let name = decode_device_name(raw_name);
            self.find_device_index(name, false)
                .map_or(0.0f32, |idx| self.devices[idx].volume)
        });
        ServiceReply::ok(volume.to_le_bytes().to_vec())
    }
}

impl IpcService for AudioDevice {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ListAudioDeviceName / ListAudioDeviceNameAuto.
            0 | 6 => self.list_devices(ctx, false),
            // SetAudioDeviceOutputVolume / SetAudioDeviceOutputVolumeAuto.
            1 | 7 => self.set_volume(ctx),
            // GetAudioDeviceOutputVolume / GetAudioDeviceOutputVolumeAuto.
            2 | 8 => self.get_volume(ctx),
            // GetActiveAudioDeviceName / *Auto / GetActiveAudioOutputDeviceName (13.0.0+).
            3 | 10 | 13 => Self::active_device_name(ctx),
            // QueryAudioDeviceSystemEvent.
            4 => {
                self.pending_events.push(self.audio_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetActiveChannelCount -> stereo.
            5 => {
                let channels = u32::try_from(OUTPUT_CHANNEL_COUNT).unwrap_or(2);
                ServiceReply::ok(channels.to_le_bytes().to_vec())
            }
            // QueryAudioDeviceInputEvent (3.0.0+) / AcquireAudioInputDeviceNotification (17.0.0+).
            11 | 15 => {
                self.pending_events.push(self.audio_input_event.clone());
                ServiceReply::ok(vec![])
            }
            // QueryAudioDeviceOutputEvent (3.0.0+) / AcquireAudioOutputDeviceNotification (17.0.0+).
            12 | 17 => {
                self.pending_events.push(self.audio_output_event.clone());
                ServiceReply::ok(vec![])
            }
            // ListAudioOutputDeviceName (13.0.0+).
            14 => self.list_devices(ctx, true),
            // ReleaseAudioInputDeviceNotification / ReleaseAudioOutputDeviceNotification (17.0.0+).
            16 | 18 => ServiceReply::ok(vec![]),
            // SetAudioDeviceOutputVolumeAutoTuneEnabled (18.0.0+).
            19 => {
                if let Some(&b) = ctx.input.first() {
                    self.auto_tune_enabled = b != 0;
                }
                ServiceReply::ok(vec![])
            }
            // IsAudioDeviceOutputVolumeAutoTuneEnabled (18.0.0+).
            20 => ServiceReply::ok(vec![u8::from(self.auto_tune_enabled)]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Shared table of live `AudioRenderer` sessions for the host tick hook to pace
/// and signal their `QuerySystemEvent` handles every audio frame (~5 ms).
pub type RendererEventTable = Arc<Mutex<Vec<(Arc<FramePacing>, ServiceEvent)>>>;

/// The `audren:u` service: `IAudioRendererManager`. Mirrors C#
/// `IAudioRendererManager`.
pub struct AudioRendererManager {
    driver: Arc<dyn HardwareDeviceDriver>,
    memory: Arc<dyn AudioMemoryManager>,
    active_renderers: RendererEventTable,
    pending: Vec<Box<dyn IpcService>>,
}

impl AudioRendererManager {
    /// Creates the manager over the host audio `driver` (used to open each
    /// renderer's output session) and the guest-memory accessor the renderers use
    /// to read voice data and the update blobs.
    #[must_use]
    pub fn new(driver: Arc<dyn HardwareDeviceDriver>, memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            driver,
            memory,
            active_renderers: Arc::new(Mutex::new(Vec::new())),
            pending: Vec::new(),
        }
    }

    /// Creates a manager sharing an existing [`RendererEventTable`] so sessions
    /// opened via Switch 2 `aud:u` share the exact same host 5 ms pacing hook.
    #[must_use]
    pub fn with_shared_renderers(
        driver: Arc<dyn HardwareDeviceDriver>,
        memory: Arc<dyn AudioMemoryManager>,
        active_renderers: RendererEventTable,
    ) -> Self {
        Self {
            driver,
            memory,
            active_renderers,
            pending: Vec::new(),
        }
    }

    /// Clones the shared live-renderer table for [`AudioUserService`] (`aud:u`).
    #[must_use]
    pub fn shared_renderers(&self) -> RendererEventTable {
        Arc::clone(&self.active_renderers)
    }

    /// Returns a host-side per-tick callback (for [`crate::sf::server::ServerManager::register_tick_hook`])
    /// that signals `QuerySystemEvent` for every started [`AudioRenderer`], has
    /// `Auto`-mode ones render the frames their guest missed, and prunes closed
    /// sessions (mirrors C# `AudioRendererManager.Worker`).
    pub fn tick_hook(&self) -> Box<dyn FnMut() + Send> {
        let renderers = Arc::clone(&self.active_renderers);
        Box::new(move || {
            let mut list = renderers.lock();
            list.retain(|(pacing, _)| Arc::strong_count(pacing) > 1);
            for (pacing, event) in list.iter() {
                // Count the tick first, so the update it wakes the guest for
                // answers this tick.
                if pacing.tick() {
                    event.signal();
                }
            }
        })
    }

    /// Command 0: `OpenAudioRenderer` -- create an `IAudioRenderer` for the
    /// configuration in the request (the work-buffer handle and process handle
    /// are accepted but unused, as the HLE renderer keeps its state host-side).
    fn open_audio_renderer(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let Some(config) = AudioRendererConfiguration::from_bytes(ctx.input) else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        if !config.is_sample_rate_valid() {
            return ServiceReply::err(rc::OPERATION_FAILED);
        }
        let system_event = ServiceEvent::new();
        let pacing = Arc::<FramePacing>::default();
        self.active_renderers
            .lock()
            .push((Arc::clone(&pacing), system_event.clone()));
        self.pending.push(Box::new(AudioRenderer::new(
            &config,
            Arc::clone(&self.driver),
            Arc::clone(&self.memory),
            system_event,
            pacing,
        )));
        ServiceReply::ok(vec![])
    }

    /// Command 1: `GetWorkBufferSize` -- the buffer size the guest must allocate
    /// for the configuration.
    fn get_work_buffer_size(ctx: &ServiceContext) -> ServiceReply {
        let Some(config) = AudioRendererConfiguration::from_bytes(ctx.input) else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        let size = AudioRenderSystem::work_buffer_size(&config);
        ServiceReply::ok(size.to_le_bytes().to_vec())
    }

    /// Command 2/4: `GetAudioDeviceService` / `GetAudioDeviceServiceWithRevisionInfo`
    /// -- create an `IAudioDevice`.
    fn get_audio_device_service(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let revision = if ctx.command_id == 4 && ctx.input.len() >= 12 {
            i32::from_le_bytes(ctx.input[8..12].try_into().unwrap_or([0; 4]))
        } else {
            BehaviourInfo::revision_magic(1)
        };
        self.pending.push(Box::new(AudioDevice::new(
            revision,
            Some(Arc::clone(&self.driver)),
        )));
        ServiceReply::ok(vec![])
    }
}

impl IpcService for AudioRendererManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        tracing::debug!(
            cmd = ctx.command_id,
            in_len = ctx.input.len(),
            in_hex = format_args!("{:02x?}", &ctx.input[..ctx.input.len().min(32)]),
            "AudioRendererManager dispatch"
        );
        match ctx.command_id {
            0 | 3 => self.open_audio_renderer(ctx),
            1 => Self::get_work_buffer_size(ctx),
            2 | 4 => self.get_audio_device_service(ctx),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// Switch 2 (`Ounce`) unified user audio entrypoint (`aud:u`).
///
/// Vends the per-subsystem audio managers on plain CMIF commands:
/// - `0`: `IAudioInManager` (`audin:u`)
/// - `1`: `IAudioOutManager` (`audout:u`)
/// - `2`: `IAudioRendererManager` (`audren:u`)
pub struct AudioUserService {
    driver: Arc<dyn HardwareDeviceDriver>,
    memory: Arc<dyn AudioMemoryManager>,
    active_renderers: RendererEventTable,
    pending: Vec<Box<dyn IpcService>>,
}

impl AudioUserService {
    /// Creates `aud:u` sharing the host audio driver, guest memory accessor,
    /// and live audio-renderer event table with `audren:u`.
    #[must_use]
    pub fn new(
        driver: Arc<dyn HardwareDeviceDriver>,
        memory: Arc<dyn AudioMemoryManager>,
        active_renderers: RendererEventTable,
    ) -> Self {
        Self {
            driver,
            memory,
            active_renderers,
            pending: Vec::new(),
        }
    }
}

impl IpcService for AudioUserService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        tracing::debug!(
            cmd = ctx.command_id,
            in_len = ctx.input.len(),
            in_hex = format_args!("{:02x?}", &ctx.input[..ctx.input.len().min(32)]),
            "aud:u dispatch"
        );
        match ctx.command_id {
            0 => {
                let in_driver: Arc<dyn HardwareDeviceDriver> =
                    if self.driver.supports_direction(Direction::Input) {
                        Arc::clone(&self.driver)
                    } else {
                        Arc::new(DummyHardwareDeviceDriver::new_paced())
                    };
                self.pending
                    .push(Box::new(crate::services::audio_in::AudioInManager::new(
                        in_driver,
                        Arc::clone(&self.memory),
                    )));
                ServiceReply::ok(vec![])
            }
            1 => {
                self.pending
                    .push(Box::new(crate::services::audio_out::AudioOutManager::new(
                        Arc::clone(&self.driver),
                        Arc::clone(&self.memory),
                    )));
                ServiceReply::ok(vec![])
            }
            2 => {
                self.pending
                    .push(Box::new(AudioRendererManager::with_shared_renderers(
                        Arc::clone(&self.driver),
                        Arc::clone(&self.memory),
                        Arc::clone(&self.active_renderers),
                    )));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// Encodes one frame of `mix` channels as interleaved little-endian stereo
/// PCM16, replacing the contents of `out`.
///
/// Mono is duplicated to both channels and quad/5.1 are downmixed so
/// center/surround channels are never dropped; every sample then passes the
/// transparent [`soft_limit_mix_sample`] so loud multi-channel transients never
/// hard-clip.
fn write_stereo_pcm16(mix: &[Vec<f32>], out: &mut Vec<u8>) {
    const SURROUND: f32 = core::f32::consts::FRAC_1_SQRT_2;
    let shortest = mix.iter().take(6).map(Vec::len).min().unwrap_or(0);
    match mix {
        [] => out.clear(),
        [mono] => write_stereo_frames(out, mono.len(), |i| [mono[i]; 2]),
        // Quad (FL, FR, RL, RR) -> stereo with -3 dB surround fold.
        [fl, fr, rl, rr] => write_stereo_frames(out, shortest, |i| {
            [
                rl[i].mul_add(SURROUND, fl[i]),
                rr[i].mul_add(SURROUND, fr[i]),
            ]
        }),
        // 5.1 (FL, FR, FC, LFE, RL, RR) -> ITU-R BS.775 stereo downmix.
        [fl, fr, fc, _, rl, rr, ..] => write_stereo_frames(out, shortest, |i| {
            let center = fc[i] * SURROUND;
            [
                rl[i].mul_add(SURROUND, fl[i] + center),
                rr[i].mul_add(SURROUND, fr[i] + center),
            ]
        }),
        [left, right, ..] => write_stereo_frames(out, left.len(), |i| {
            [left[i], right.get(i).copied().unwrap_or(0.0)]
        }),
    }
}

/// Limits and encodes `frames` stereo sample pairs produced by `frame` into
/// `out`, reusing its storage.
#[inline]
fn write_stereo_frames(out: &mut Vec<u8>, frames: usize, frame: impl Fn(usize) -> [f32; 2]) {
    out.resize(frames * OUTPUT_CHANNEL_COUNT * size_of::<i16>(), 0);
    for (i, bytes) in out.chunks_exact_mut(4).enumerate() {
        let [left, right] =
            frame(i).map(|sample| saturate_to_i16(soft_limit_mix_sample(sample)).to_le_bytes());
        bytes.copy_from_slice(&[left[0], left[1], right[0], right[1]]);
    }
}

/// Transparent `-0.5 dBFS` `C^1`-continuous soft-knee safety limiter for
/// `i16`-scaled `AudioRenderer` mix-buffer samples.
///
/// Leaves all normal audio within `[-30900, 30900]` (`94.3%` full scale)
/// bit-exact untouched while smoothly curving louder transients and 5.1-to-stereo
/// downmix peaks asymptotically into `[-32700, 32700]` so digital hard-clipping
/// never occurs at the PCM16 output rail.
#[inline]
fn soft_limit_mix_sample(sample: f32) -> f32 {
    const KNEE: f32 = 30_900.0;
    const HEADROOM: f32 = 1_800.0;
    if !sample.is_finite() {
        return 0.0;
    }
    let abs = sample.abs();
    if abs <= KNEE {
        return sample;
    }
    let limited = HEADROOM.mul_add(((abs - KNEE) / HEADROOM).tanh(), KNEE);
    limited.min(KNEE + HEADROOM).copysign(sample)
}

#[cfg(test)]
mod tests {
    use super::{AdspState, AudioRenderSystem, AudioRenderer, AudioRendererManager, ServiceEvent};
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage};
    use crate::sf::server::{SM_HANDLE, ServerManager, service_name};
    use crate::sf::service::{IpcService, ServiceContext, ServiceReply};
    use parking_lot::{Condvar, Mutex};
    use ryujinx_audio::backends::DummyHardwareDeviceDriver;
    use ryujinx_audio::common::{AudioBuffer, SampleFormat};
    use ryujinx_audio::integration::{
        AudioError, AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession,
        ResetEvent,
    };
    use ryujinx_audio::renderer::parameter::{
        AudioRendererConfiguration, ExecutionMode, MemoryPoolInParameter, MixParameter, PlayState,
        RenderingDevice, SampleFormat as VoiceFormat, UpdateDataHeader,
        VoiceChannelResourceInParameter, VoiceInParameter, WaveBufferInternal,
    };
    use ryujinx_audio::renderer::server::behaviour::BehaviourInfo;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, mpsc};
    use std::thread::{self, Thread};
    use std::time::Duration;

    /// How long a test waits for another thread before it counts as stuck.
    const STUCK: Duration = Duration::from_secs(10);

    fn dummy_driver() -> Arc<dyn HardwareDeviceDriver> {
        Arc::new(DummyHardwareDeviceDriver::new())
    }

    /// A test driver whose sessions accumulate the byte size of every queued
    /// buffer, so a test can assert that rendered frames reached the device.
    struct CountingDriver {
        queued_bytes: Arc<AtomicU64>,
        event: Arc<ResetEvent>,
    }

    struct CountingSession {
        queued_bytes: Arc<AtomicU64>,
    }

    impl HardwareDeviceDriver for CountingDriver {
        fn open_device_session(
            &self,
            _direction: Direction,
            _memory_manager: Arc<dyn AudioMemoryManager>,
            _sample_format: SampleFormat,
            _sample_rate: u32,
            _channel_count: u32,
        ) -> Result<Arc<dyn HardwareDeviceSession>, AudioError> {
            Ok(Arc::new(CountingSession {
                queued_bytes: Arc::clone(&self.queued_bytes),
            }))
        }
        fn update_required_event(&self) -> Arc<ResetEvent> {
            Arc::clone(&self.event)
        }
        fn pause_event(&self) -> Arc<ResetEvent> {
            Arc::clone(&self.event)
        }
        fn supports_direction(&self, _direction: Direction) -> bool {
            true
        }
        fn supports_sample_rate(&self, _sample_rate: u32) -> bool {
            true
        }
        fn supports_sample_format(&self, _sample_format: SampleFormat) -> bool {
            true
        }
        fn supports_channel_count(&self, _channel_count: u32) -> bool {
            true
        }
        fn volume(&self) -> f32 {
            1.0
        }
        fn set_volume(&self, _volume: f32) {}
    }

    impl HardwareDeviceSession for CountingSession {
        fn register_buffer(&self, _buffer: &mut AudioBuffer) -> bool {
            true
        }
        fn unregister_buffer(&self, _buffer: &AudioBuffer) {}
        fn queue_buffer(&self, buffer: AudioBuffer) {
            self.queued_bytes
                .fetch_add(buffer.data_size, Ordering::AcqRel);
        }
        fn was_buffer_fully_consumed(&self, _buffer: &AudioBuffer) -> bool {
            true
        }
        fn set_volume(&self, _volume: f32) {}
        fn get_volume(&self) -> f32 {
            1.0
        }
        fn get_played_sample_count(&self) -> u64 {
            0
        }
        fn start(&self) {}
        fn stop(&self) {}
        fn prepare_to_close(&self) {}
    }

    /// One frame a [`RecordingSession`] received.
    struct QueuedFrame {
        tag: u64,
        /// The address of the storage the frame was encoded into.
        storage: usize,
        pcm: Vec<u8>,
        thread: Thread,
    }

    #[derive(Default)]
    struct Gate {
        closed: bool,
        /// Whether a rendering thread is waiting for the gate to open.
        held: bool,
    }

    /// A session that records each frame and hands its storage back. Closing the
    /// gate holds the rendering thread inside the queue call.
    #[derive(Default)]
    struct RecordingSession {
        frames: Mutex<Vec<QueuedFrame>>,
        gate: Mutex<Gate>,
        gate_changed: Condvar,
    }

    impl RecordingSession {
        fn close_gate(&self) {
            self.gate.lock().closed = true;
        }
        fn open_gate(&self) {
            self.gate.lock().closed = false;
            self.gate_changed.notify_all();
        }
        fn wait_until_held(&self) {
            let mut gate = self.gate.lock();
            let wait = self
                .gate_changed
                .wait_while_for(&mut gate, |gate| !gate.held, STUCK);
            drop(gate);
            assert!(!wait.timed_out(), "no frame reached the device session");
        }
        fn frame_count(&self) -> usize {
            self.frames.lock().len()
        }
    }

    impl HardwareDeviceSession for RecordingSession {
        fn register_buffer(&self, _buffer: &mut AudioBuffer) -> bool {
            true
        }
        fn unregister_buffer(&self, _buffer: &AudioBuffer) {}
        fn queue_buffer(&self, buffer: AudioBuffer) {
            self.queue_buffer_reclaim(buffer);
        }
        fn queue_buffer_reclaim(&self, buffer: AudioBuffer) -> Vec<u8> {
            let mut gate = self.gate.lock();
            if gate.closed {
                gate.held = true;
                self.gate_changed.notify_all();
                self.gate_changed
                    .wait_while_for(&mut gate, |gate| gate.closed, STUCK);
                gate.held = false;
            }
            drop(gate);
            self.frames.lock().push(QueuedFrame {
                tag: buffer.buffer_tag,
                storage: buffer.data.as_ptr().addr(),
                pcm: buffer.data.clone(),
                thread: thread::current(),
            });
            buffer.data
        }
        fn was_buffer_fully_consumed(&self, _buffer: &AudioBuffer) -> bool {
            true
        }
        fn set_volume(&self, _volume: f32) {}
        fn get_volume(&self) -> f32 {
            1.0
        }
        fn get_played_sample_count(&self) -> u64 {
            0
        }
        fn start(&self) {}
        fn stop(&self) {}
        fn prepare_to_close(&self) {}
    }

    struct FlatMemory(Mutex<Vec<u8>>);
    impl AudioMemoryManager for FlatMemory {
        fn read(&self, address: u64, data: &mut [u8]) {
            let start = usize::try_from(address).unwrap();
            data.copy_from_slice(&self.0.lock()[start..start + data.len()]);
        }
        fn write(&self, address: u64, data: &[u8]) {
            let start = usize::try_from(address).unwrap();
            self.0.lock()[start..start + data.len()].copy_from_slice(data);
        }
    }

    fn config() -> AudioRendererConfiguration {
        AudioRendererConfiguration {
            sample_rate: 48000,
            sample_count: 240,
            mix_buffer_count: 2,
            sub_mix_buffer_count: 0,
            voice_count: 0,
            sink_count: 0,
            effect_count: 0,
            performance_metric_frames_count: 0,
            voice_drop_enabled: false,
            rendering_device: RenderingDevice::Dsp,
            execution_mode: ExecutionMode::Auto,
            splitter_count: 0,
            splitter_destination_count: 0,
            external_context_size: 0,
            revision: BehaviourInfo::revision_magic(15),
        }
    }

    /// A minimal `RequestUpdate` input blob for the empty (0-voice/effect/sink,
    /// 1-mix) config: header + behaviour + one mix (with REV7+ dirty header) + performance.
    fn update_blob(revision: i32) -> Vec<u8> {
        let mut info = BehaviourInfo::new();
        info.set_user_revision(revision);
        let dirty_mix = info.is_mix_in_parameter_dirty_only_update_supported();

        let mut header = UpdateDataHeader::new(revision);
        header.behaviour_size = 16;
        header.mixes_size = u32::try_from(if dirty_mix {
            32 + MixParameter::SIZE
        } else {
            MixParameter::SIZE
        })
        .unwrap();
        header.performance_buffer_size = 16;

        let mut blob = Vec::new();
        blob.extend_from_slice(&header.to_bytes());
        let mut behaviour = [0u8; 16];
        behaviour[0..4].copy_from_slice(&revision.to_le_bytes());
        blob.extend_from_slice(&behaviour);
        if dirty_mix {
            let mut dirty_hdr = [0u8; 32];
            dirty_hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
            blob.extend_from_slice(&dirty_hdr);
        }
        blob.extend_from_slice(&MixParameter::default().to_bytes());
        blob.extend_from_slice(&[0u8; 16]);
        let total = u32::try_from(blob.len()).unwrap();
        blob[60..64].copy_from_slice(&total.to_le_bytes());
        blob
    }

    /// The guest address and sample count of the waveform [`voice_blob`] plays.
    const WAVE_ADDRESS: u16 = 0x1000;
    const WAVE_SAMPLES: u16 = 997;

    fn wave_memory() -> Arc<dyn AudioMemoryManager> {
        let mut bytes = vec![0u8; usize::from(WAVE_ADDRESS)];
        for i in 0..i32::from(WAVE_SAMPLES) {
            let sample = i16::try_from(i * 7919 % 40_001 - 20_000).unwrap();
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        Arc::new(FlatMemory(Mutex::new(bytes)))
    }

    /// [`config`] with one voice.
    fn voice_config(execution_mode: ExecutionMode) -> AudioRendererConfiguration {
        AudioRendererConfiguration {
            voice_count: 1,
            execution_mode,
            ..config()
        }
    }

    /// The `RequestUpdate` input blob of frame `frame` for [`voice_config`]: a
    /// looping PCM16 voice whose volume changes every frame, so a frame rendered
    /// before or after its own update sounds different.
    fn voice_blob(frame: u16) -> Vec<u8> {
        let u = |v: usize| u32::try_from(v).unwrap();
        let revision = config().revision;
        let mut header = UpdateDataHeader::new(revision);
        header.behaviour_size = 16;
        header.memory_pools_size = u(4 * MemoryPoolInParameter::SIZE);
        header.voice_resources_size = u(VoiceChannelResourceInParameter::SIZE);
        header.voices_size = u(VoiceInParameter::SIZE_V2);
        header.mixes_size = u(32 + MixParameter::SIZE);
        header.performance_buffer_size = 16;

        let mut resource = VoiceChannelResourceInParameter {
            is_used: true,
            ..Default::default()
        };
        resource.mix[..2].copy_from_slice(&[1.0, 0.5]);
        let mut voice = VoiceInParameter {
            in_use: true,
            is_new: frame == 0,
            play_state: PlayState::Start,
            sample_format: VoiceFormat::PcmInt16,
            sample_rate: 48_000,
            channel_count: 1,
            pitch: 1.0,
            volume: f32::from(frame % 7 + 1) / 8.0,
            wave_buffers_count: 1,
            ..VoiceInParameter::default()
        };
        voice.wave_buffers[0] = WaveBufferInternal {
            address: u64::from(WAVE_ADDRESS),
            size: u64::from(WAVE_SAMPLES) * 2,
            end_sample_offset: u32::from(WAVE_SAMPLES),
            should_loop: true,
            loop_count: -1,
            sent_to_server: frame != 0,
            ..WaveBufferInternal::default()
        };
        let mix = MixParameter {
            is_used: true,
            volume: 1.0,
            sample_rate: 48_000,
            buffer_count: 2,
            destination_mix_id: -1,
            ..MixParameter::default()
        };

        let mut blob = Vec::new();
        blob.extend_from_slice(&header.to_bytes());
        let mut behaviour = [0u8; 16];
        behaviour[0..4].copy_from_slice(&revision.to_le_bytes());
        blob.extend_from_slice(&behaviour);
        for _ in 0..4 {
            blob.extend_from_slice(&MemoryPoolInParameter::default().to_bytes());
        }
        blob.extend_from_slice(&resource.to_bytes());
        blob.extend_from_slice(&voice.to_bytes_v2());
        let mut dirty_hdr = [0u8; 32];
        dirty_hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&dirty_hdr);
        blob.extend_from_slice(&mix.to_bytes());
        blob.extend_from_slice(&[0u8; 16]);
        let total = u(blob.len());
        blob[60..64].copy_from_slice(&total.to_le_bytes());
        blob
    }

    /// A renderer for [`voice_config`] whose output goes to `session`.
    fn voice_renderer(
        execution_mode: ExecutionMode,
        memory: Arc<dyn AudioMemoryManager>,
        session: &Arc<RecordingSession>,
    ) -> AudioRenderer {
        let renderer = AudioRenderer::new(
            &voice_config(execution_mode),
            dummy_driver(),
            memory,
            ServiceEvent::new(),
            Arc::default(),
        );
        renderer.idle().session = Some(Arc::clone(session) as Arc<dyn HardwareDeviceSession>);
        renderer
    }

    /// Sends a command with one `u32` argument, which only the setters read.
    fn call(renderer: &mut AudioRenderer, command_id: u32) -> ServiceReply {
        let reply = renderer.dispatch(&ServiceContext {
            command_id,
            input: &1u32.to_le_bytes(),
            request: &HipcMessage::default(),
        });
        assert_eq!(reply.result, 0, "command {command_id}");
        reply
    }

    /// Sends `RequestUpdate` with [`voice_blob`] and returns the reply blob.
    fn request_update(renderer: &mut AudioRenderer, frame: u16) -> Vec<u8> {
        let reply = renderer.dispatch(&ServiceContext {
            command_id: 4,
            input: &[],
            request: &HipcMessage {
                send_data: vec![voice_blob(frame)],
                recv_buffers: vec![buf(0x4000, 0x400)],
                ..HipcMessage::default()
            },
        });
        assert_eq!(reply.result, 0, "update {frame}");
        reply.recv_data
    }

    fn req(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    fn buf(address: u64, size: u64) -> HipcBufferDescriptor {
        HipcBufferDescriptor {
            address,
            size,
            mode: 0,
        }
    }

    fn out_result(reply: &[u8]) -> u32 {
        CmifOutHeader::parse(&HipcMessage::parse(reply).unwrap().raw_data)
            .unwrap()
            .result
    }

    fn out_u32(reply: &[u8]) -> u32 {
        u32::from_le_bytes(
            HipcMessage::parse(reply).unwrap().raw_data[16..20]
                .try_into()
                .unwrap(),
        )
    }

    /// E2E: a guest opens `audren:u`, sizes the work buffer, opens a renderer,
    /// queries it, runs a `RequestUpdate`, and starts/stops -- all over the full
    /// sm -> service -> sub-object IPC path.
    #[test]
    fn guest_drives_audio_renderer_over_ipc() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x10_000])));
        let mut server = ServerManager::new();
        server.register_service(
            "audren:u",
            Box::new(AudioRendererManager::new(
                dummy_driver(),
                Arc::clone(&memory),
            )),
        );

        // 1) Obtain audren:u.
        let get = req(1, &service_name("audren:u").to_le_bytes());
        let audren = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // 2) GetWorkBufferSize(config) -> non-zero, page-aligned.
        let reply = server
            .process(audren, &req(1, &config().to_bytes()))
            .unwrap();
        assert_eq!(out_result(&reply), 0);
        let size = u64::from_le_bytes(
            HipcMessage::parse(&reply).unwrap().raw_data[16..24]
                .try_into()
                .unwrap(),
        );
        assert!(size > 0 && size % 0x1000 == 0);

        // 3) OpenAudioRenderer(config) -> IAudioRenderer handle.
        let reply = server
            .process(audren, &req(0, &config().to_bytes()))
            .unwrap();
        assert_eq!(out_result(&reply), 0);
        let renderer = HipcMessage::parse(&reply).unwrap().move_handles[0];
        assert_ne!(renderer, audren);

        // 4) Getters.
        assert_eq!(
            out_u32(&server.process(renderer, &req(0, &[])).unwrap()),
            48_000
        );
        assert_eq!(
            out_u32(&server.process(renderer, &req(1, &[])).unwrap()),
            240
        );
        assert_eq!(out_u32(&server.process(renderer, &req(2, &[])).unwrap()), 2);

        // 5) Start -> State == 0 (Started).
        assert_eq!(
            out_result(&server.process(renderer, &req(5, &[])).unwrap()),
            0
        );
        assert_eq!(out_u32(&server.process(renderer, &req(3, &[])).unwrap()), 0);

        // 6) RequestUpdate: the input blob arrives as a send buffer (the bridge
        //    resolves it into `send_data`); the reply blob comes back in recv_data.
        let blob = update_blob(BehaviourInfo::revision_magic(15));
        let update = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(4, &[]),
            recv_buffers: vec![buf(0x4000, 0x2000)],
            ..HipcMessage::default()
        }
        .encode();
        let reply = server
            .process_with_send_buffers(renderer, &update, vec![blob], None)
            .unwrap();
        assert_eq!(out_result(&reply.reply), 0);
        // The reply blob's header was written (revision echoed at offset 0).
        assert_eq!(
            i32::from_le_bytes(reply.recv_data[0..4].try_into().unwrap()),
            BehaviourInfo::revision_magic(15)
        );

        // 7) QuerySystemEvent -> a copy handle.
        let reply = server.process(renderer, &req(7, &[])).unwrap();
        assert_eq!(HipcMessage::parse(&reply).unwrap().copy_handles.len(), 1);

        // 8) Stop -> State == 1 (Stopped).
        assert_eq!(
            out_result(&server.process(renderer, &req(6, &[])).unwrap()),
            0
        );
        assert_eq!(out_u32(&server.process(renderer, &req(3, &[])).unwrap()), 1);
    }

    /// After `Start`, a `RequestUpdate` routes its rendered frame to the device
    /// session; before `Start` (no session) nothing is queued.
    #[test]
    fn started_renderer_routes_frames_to_the_device_session() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x10_000])));
        let queued = Arc::new(AtomicU64::new(0));
        let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(CountingDriver {
            queued_bytes: Arc::clone(&queued),
            event: Arc::new(ResetEvent::new(false)),
        });
        let mut server = ServerManager::new();
        server.register_service(
            "audren:u",
            Box::new(AudioRendererManager::new(driver, Arc::clone(&memory))),
        );

        let get = req(1, &service_name("audren:u").to_le_bytes());
        let audren = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        let reply = server
            .process(audren, &req(0, &config().to_bytes()))
            .unwrap();
        let renderer = HipcMessage::parse(&reply).unwrap().move_handles[0];

        let blob = update_blob(BehaviourInfo::revision_magic(15));
        let update = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(4, &[]),
            recv_buffers: vec![buf(0x4000, 0x2000)],
            ..HipcMessage::default()
        }
        .encode();
        let run_update = |server: &mut ServerManager, blob: Vec<u8>| {
            out_result(
                &server
                    .process_with_send_buffers(renderer, &update, vec![blob], None)
                    .unwrap()
                    .reply,
            )
        };

        // Before Start there is no session, so nothing is routed.
        assert_eq!(run_update(&mut server, blob.clone()), 0);
        assert_eq!(queued.load(Ordering::Acquire), 0);

        // Start opens the session; the next RequestUpdate routes one stereo frame
        // of sample_count(240) * 2 channels * 2 bytes = 960 bytes.
        assert_eq!(
            out_result(&server.process(renderer, &req(5, &[])).unwrap()),
            0
        );
        assert_eq!(run_update(&mut server, blob), 0);
        // The frame renders on the worker; any state query waits for it.
        assert_eq!(
            out_u32(&server.process(renderer, &req(1, &[])).unwrap()),
            240
        );
        assert_eq!(queued.load(Ordering::Acquire), 960);
    }

    #[test]
    fn open_renderer_rejects_bad_sample_rate() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x100])));
        let mut server = ServerManager::new();
        server.register_service(
            "audren:u",
            Box::new(AudioRendererManager::new(dummy_driver(), memory)),
        );
        let get = req(1, &service_name("audren:u").to_le_bytes());
        let audren = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        let mut bad = config();
        bad.sample_rate = 44_100;
        let reply = server.process(audren, &req(0, &bad.to_bytes())).unwrap();
        assert_ne!(out_result(&reply), 0);
        assert_eq!(
            HipcMessage::parse(&reply).unwrap().move_handles,
            [] as [u32; 0]
        );
    }

    /// `GetAudioDeviceService` and `GetAudioDeviceServiceWithRevisionInfo`
    /// return an `IAudioDevice` supporting FW 13.0.0+ output device listing,
    /// active device queries, volume persistence, and voice-drop parameters.
    #[test]
    fn audio_device_service_answers_queries() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x1000])));
        let mut server = ServerManager::new();
        server.register_service(
            "audren:u",
            Box::new(AudioRendererManager::new(dummy_driver(), memory)),
        );
        let get = req(1, &service_name("audren:u").to_le_bytes());
        let audren = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // Open with REV10 (13.0.0+, USB supported).
        let mut args = Vec::new();
        args.extend_from_slice(&1u64.to_le_bytes());
        args.extend_from_slice(&BehaviourInfo::revision_magic(10).to_le_bytes());
        let reply = server.process(audren, &req(4, &args)).unwrap();
        let device = HipcMessage::parse(&reply).unwrap().move_handles[0];
        // GetActiveChannelCount -> 2.
        assert_eq!(out_u32(&server.process(device, &req(5, &[])).unwrap()), 2);

        // cmd 14: ListAudioOutputDeviceName -> 5 entries written to recv_data.
        let list_req = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(14, &[]),
            recv_buffers: vec![buf(0x4000, 0x800)],
            ..HipcMessage::default()
        }
        .encode();
        let list_reply = server
            .process_with_send_buffers(device, &list_req, vec![], None)
            .unwrap();
        assert_eq!(out_result(&list_reply.reply), 0);
        assert_eq!(out_u32(&list_reply.reply), 5);
        assert_eq!(list_reply.recv_data.len(), 5 * 0x100);
        assert!(list_reply.recv_data[..0x100].starts_with(b"AudioExternalOutput\0"));
        assert!(list_reply.recv_data[0x200..0x300].starts_with(b"AudioTvOutput\0"));

        // cmd 13: GetActiveAudioOutputDeviceName -> "AudioTvOutput".
        let active_req = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(13, &[]),
            recv_buffers: vec![buf(0x4000, 0x100)],
            ..HipcMessage::default()
        }
        .encode();
        let active_reply = server
            .process_with_send_buffers(device, &active_req, vec![], None)
            .unwrap();
        assert_eq!(out_result(&active_reply.reply), 0);
        assert!(active_reply.recv_data.starts_with(b"AudioTvOutput\0"));

        // Set / Get volume round-trip.
        let mut dev_name = vec![0u8; 0x100];
        dev_name[..13].copy_from_slice(b"AudioTvOutput");
        let set_vol = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(7, &0.5f32.to_le_bytes()),
            send_buffers: vec![buf(0x2000, 0x100)],
            ..HipcMessage::default()
        }
        .encode();
        assert_eq!(
            out_result(
                &server
                    .process_with_send_buffers(device, &set_vol, vec![dev_name.clone()], None)
                    .unwrap()
                    .reply
            ),
            0
        );
        let get_vol = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(8, &[]),
            send_buffers: vec![buf(0x2000, 0x100)],
            ..HipcMessage::default()
        }
        .encode();
        let vol_reply = server
            .process_with_send_buffers(device, &get_vol, vec![dev_name], None)
            .unwrap();
        assert_eq!(out_result(&vol_reply.reply), 0);
        assert_eq!(
            f32::from_bits(out_u32(&vol_reply.reply)).to_bits(),
            0.5f32.to_bits()
        );

        // Renderer cmd 12/13 (Set/GetVoiceDropParameter) + Manager cmd 3.
        let manual = server
            .process(audren, &req(3, &config().to_bytes()))
            .unwrap();
        assert_eq!(out_result(&manual), 0);
        let renderer = HipcMessage::parse(&manual).unwrap().move_handles[0];
        assert_eq!(
            out_result(
                &server
                    .process(renderer, &req(12, &0.75f32.to_le_bytes()))
                    .unwrap()
            ),
            0
        );
        assert_eq!(
            f32::from_bits(out_u32(&server.process(renderer, &req(13, &[])).unwrap())).to_bits(),
            0.75f32.to_bits()
        );
    }

    /// `Start` immediately signals the `QuerySystemEvent` handle, and the
    /// manager's tick hook keeps signaling it while started (stopping once
    /// `Stop` is called) so guest audio threads waiting on the event before
    /// issuing their first `RequestUpdate` never deadlock.
    #[test]
    fn start_and_tick_hook_signal_system_event_until_stopped() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x1000])));
        let audren = AudioRendererManager::new(dummy_driver(), memory);
        let tick = audren.tick_hook();
        let mut server = ServerManager::new();
        server.register_service("audren:u", Box::new(audren));
        server.register_tick_hook(tick);

        let get = req(1, &service_name("audren:u").to_le_bytes());
        let mgr = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];
        let renderer =
            HipcMessage::parse(&server.process(mgr, &req(0, &config().to_bytes())).unwrap())
                .unwrap()
                .move_handles[0];
        let ev = HipcMessage::parse(&server.process(renderer, &req(7, &[])).unwrap())
            .unwrap()
            .copy_handles[0];

        // Before Start: not signaled, even after ticks.
        server.tick();
        assert_eq!(server.event_is_signaled(ev), Some(false));

        // Start signals immediately so a parked audio thread wakes right away.
        assert_eq!(
            out_result(&server.process(renderer, &req(5, &[])).unwrap()),
            0
        );
        assert_eq!(server.event_is_signaled(ev), Some(true));

        // After guest clears the event, the next host tick signals it again.
        assert!(server.clear_event(ev));
        assert_eq!(server.event_is_signaled(ev), Some(false));
        server.tick();
        assert_eq!(server.event_is_signaled(ev), Some(true));

        // After Stop, ticks no longer signal the event.
        assert_eq!(
            out_result(&server.process(renderer, &req(6, &[])).unwrap()),
            0
        );
        assert!(server.clear_event(ev));
        server.tick();
        assert_eq!(server.event_is_signaled(ev), Some(false));
    }

    /// The staged pipeline `write_stereo_pcm16` fuses into one pass: downmix,
    /// limit, interleave, then serialize, each into its own buffer.
    fn staged_stereo_pcm16(mix: &[Vec<f32>]) -> Vec<u8> {
        let s = core::f32::consts::FRAC_1_SQRT_2;
        let n = mix.iter().take(6).map(Vec::len).min().unwrap();
        let stereo: Vec<Vec<f32>> = match mix.len() {
            1 => vec![mix[0].clone(), mix[0].clone()],
            4 => (0..2)
                .map(|c| {
                    (0..n)
                        .map(|i| mix[2 + c][i].mul_add(s, mix[c][i]))
                        .collect()
                })
                .collect(),
            6.. => (0..2)
                .map(|c| {
                    (0..n)
                        .map(|i| {
                            let center = mix[2][i] * s;
                            mix[4 + c][i].mul_add(s, mix[c][i] + center)
                        })
                        .collect()
                })
                .collect(),
            _ => mix[..2].to_vec(),
        };
        let limited: Vec<Vec<f32>> = stereo
            .iter()
            .map(|c| {
                c.iter()
                    .copied()
                    .map(super::soft_limit_mix_sample)
                    .collect()
            })
            .collect();
        ryujinx_audio::renderer::interleave_pcm16(&[&limited[0], &limited[1]], 2)
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect()
    }

    #[test]
    fn single_pass_output_matches_the_staged_pipeline() {
        // Ordinary levels, knee crossings, overload, fractions, and non-finite
        // samples, offset per channel.
        let special = [
            0.0f32,
            -0.0,
            0.6,
            -1.5,
            30_900.0,
            -30_901.0,
            32_768.0,
            -90_000.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            12_345.67,
        ];
        let channel = |c: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let base = special[(i * 5 + c * 7) % special.len()];
                    let swing = f32::from(i16::try_from(i * 97 % 20_000).unwrap());
                    if i % 3 == 0 { base } else { swing - 10_000.0 }
                })
                .collect()
        };
        // One buffer throughout, shrinking and growing, as the renderer uses it.
        let mut out = vec![0xAAu8; 4096];
        for len in [240usize, 160, 240, 1, 0] {
            for channels in 1..=8 {
                let mix: Vec<Vec<f32>> = (0..channels).map(|c| channel(c, len)).collect();
                super::write_stereo_pcm16(&mix, &mut out);
                assert_eq!(out.len(), len * 4);
                assert_eq!(
                    out,
                    staged_stereo_pcm16(&mix),
                    "{channels} channels x {len}"
                );
                assert!(
                    out.chunks_exact(2)
                        .all(|b| i16::from_le_bytes([b[0], b[1]]).unsigned_abs() <= 32_700),
                    "no sample reaches the PCM16 rail"
                );
            }
        }
        super::write_stereo_pcm16(&[], &mut out);
        assert_eq!(out, [] as [u8; 0]);
    }

    #[test]
    fn output_storage_is_reused_between_frames() {
        let session = Arc::new(RecordingSession::default());
        let mut state = AdspState::new(
            &config(),
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x100]))),
        );
        state.session = Some(Arc::clone(&session) as Arc<dyn HardwareDeviceSession>);
        for _ in 0..4 {
            state.render_frame();
        }
        let frames = std::mem::take(&mut *session.frames.lock());
        assert_eq!(
            frames.iter().map(|f| f.tag).collect::<Vec<_>>(),
            [1, 2, 3, 4]
        );
        assert!(frames.iter().all(|f| f.pcm == vec![0u8; 960]));
        assert!(
            frames.iter().all(|f| f.storage == frames[0].storage),
            "every frame was encoded into the same allocation"
        );
    }

    /// `RequestUpdate` replies while its frame is still rendering on the worker.
    /// Every later command that touches the render state, and closing the
    /// renderer, waits for that frame.
    #[test]
    fn auto_update_replies_at_once_and_later_commands_wait_for_its_frame() {
        let commands = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13].map(Some);
        for command in commands.into_iter().chain([None]) {
            let session = Arc::new(RecordingSession::default());
            let mut renderer = voice_renderer(ExecutionMode::Auto, wave_memory(), &session);
            call(&mut renderer, 5);

            session.close_gate();
            request_update(&mut renderer, 0);
            session.wait_until_held();
            // QuerySystemEvent does not touch the render state, so it never waits.
            call(&mut renderer, 7);
            assert_eq!(session.frame_count(), 0, "the reply waited for the frame");

            let recorder = &session;
            thread::scope(|scope| {
                let (done, finished) = mpsc::channel();
                let (ready, running) = mpsc::channel();
                scope.spawn(move || {
                    ready.send(()).unwrap();
                    match command {
                        Some(4 | 10) => {
                            request_update(&mut renderer, 1);
                        }
                        Some(id) => {
                            call(&mut renderer, id);
                        }
                        None => drop(renderer),
                    }
                    done.send(recorder.frame_count()).unwrap();
                });
                running.recv_timeout(STUCK).unwrap();
                assert!(
                    finished.recv_timeout(Duration::from_millis(50)).is_err(),
                    "{command:?} overtook the frame in flight"
                );
                session.open_gate();
                assert!(
                    finished.recv_timeout(STUCK).unwrap() >= 1,
                    "{command:?} finished before the frame"
                );
            });
            assert_eq!(
                session.frames.lock()[0].thread.name(),
                Some("ryujinx-adsp"),
                "{command:?}"
            );
        }
    }

    /// Replies, renderer state, and PCM from the worker are bit-identical to
    /// updating and rendering inline.
    #[test]
    fn async_frames_match_inline_rendering_bit_for_bit() {
        const FRAMES: u16 = 96;
        let memory = wave_memory();
        let session = Arc::new(RecordingSession::default());
        let mut renderer = voice_renderer(ExecutionMode::Auto, Arc::clone(&memory), &session);
        let mut inline = AudioRenderSystem::new(&voice_config(ExecutionMode::Auto));
        inline.set_active(true);
        call(&mut renderer, 5);

        let mut expected = Vec::new();
        for frame in 0..FRAMES {
            let reply = request_update(&mut renderer, frame);
            let mut inline_reply = vec![0u8; reply.len()];
            inline
                .update(&voice_blob(frame), &mut inline_reply)
                .unwrap();
            assert_eq!(reply, inline_reply, "reply {frame}");

            inline.render_device_output(memory.as_ref());
            let mut pcm = Vec::new();
            super::write_stereo_pcm16(inline.device_output(), &mut pcm);
            expected.push(pcm);

            // Comparing the state drains the pipeline, so let most frames overlap.
            if frame % 16 == 15 {
                let system = format!("{:?}", renderer.idle().system);
                assert_eq!(system, format!("{inline:?}"), "state after {frame}");
            }
        }
        drop(renderer);

        let frames = std::mem::take(&mut *session.frames.lock());
        assert!(frames.iter().map(|f| f.tag).eq(1..=u64::from(FRAMES)));
        for (frame, pcm) in frames.iter().zip(&expected) {
            assert!(frame.pcm == *pcm, "PCM of frame {}", frame.tag);
            assert!(pcm.iter().any(|&b| b != 0), "frame {} is silent", frame.tag);
            assert_eq!(frame.thread.name(), Some("ryujinx-adsp"));
            assert_eq!(frame.thread.id(), frames[0].thread.id(), "one worker");
            assert_eq!(frame.storage, frames[0].storage, "one PCM allocation");
        }
    }

    /// `Manual` mode never spawns the worker: only `ExecuteAudioRenderer`
    /// renders, on the calling thread.
    #[test]
    fn manual_mode_renders_only_on_request_and_without_a_worker() {
        let session = Arc::new(RecordingSession::default());
        let mut renderer = voice_renderer(ExecutionMode::Manual, wave_memory(), &session);
        call(&mut renderer, 5);
        for frame in 0..4u16 {
            request_update(&mut renderer, frame);
            assert_eq!(session.frame_count(), usize::from(frame));
            call(&mut renderer, 11);
            assert_eq!(session.frame_count(), usize::from(frame) + 1);
        }
        assert!(renderer.worker.is_none());
        let caller = thread::current().id();
        assert!(
            session
                .frames
                .lock()
                .iter()
                .all(|f| f.thread.id() == caller)
        );
    }

    /// Dropping a renderer joins its worker and frees the shared state, whether
    /// it never started, sits idle, or still has a frame in flight, and a frame
    /// accepted before the drop still plays.
    #[test]
    fn repeated_renderer_lifecycles_leak_neither_threads_nor_state() {
        for mode in [ExecutionMode::Auto, ExecutionMode::Manual] {
            let never_started = Arc::new(RecordingSession::default());
            let mut renderer = voice_renderer(mode, wave_memory(), &never_started);
            request_update(&mut renderer, 0);
            assert!(renderer.worker.is_none(), "only Start spawns the worker");
            drop(renderer);
            assert_eq!(never_started.frame_count(), 0);

            for cycle in 0..48u16 {
                let session = Arc::new(RecordingSession::default());
                let mut renderer = voice_renderer(mode, wave_memory(), &session);
                let state = Arc::downgrade(&renderer.adsp);
                let updates = cycle % 4;
                call(&mut renderer, 5);
                if cycle % 3 == 0 {
                    // A restart keeps the worker it already has.
                    call(&mut renderer, 6);
                    call(&mut renderer, 5);
                }
                for frame in 0..updates {
                    request_update(&mut renderer, frame);
                }
                let auto = mode == ExecutionMode::Auto;
                assert_eq!(renderer.worker.is_some(), auto);
                assert_eq!(Arc::strong_count(&renderer.adsp), 1 + usize::from(auto));
                drop(renderer);

                assert!(state.upgrade().is_none(), "cycle {cycle} leaked its state");
                assert_eq!(Arc::strong_count(&session), 1);
                let queued = if auto { usize::from(updates) } else { 0 };
                assert_eq!(session.frame_count(), queued, "cycle {cycle}");
            }
        }
    }

    /// A [`voice_renderer`] and the host tick hook that paces it.
    fn ticked_renderer(
        mode: ExecutionMode,
        session: &Arc<RecordingSession>,
    ) -> (AudioRenderer, Box<dyn FnMut() + Send>) {
        let renderer = voice_renderer(mode, wave_memory(), session);
        let audren = AudioRendererManager::new(dummy_driver(), wave_memory());
        audren
            .shared_renderers()
            .lock()
            .push((Arc::clone(&renderer.pacing), renderer.system_event.clone()));
        (renderer, audren.tick_hook())
    }

    /// The PCM of every frame `session` received.
    fn pcm(session: &RecordingSession) -> Vec<Vec<u8>> {
        session
            .frames
            .lock()
            .iter()
            .map(|f| f.pcm.clone())
            .collect()
    }

    /// A guest that stalls for ten ticks misses none of their frames: each tick
    /// it leaves unanswered renders from the state it committed last, exactly as
    /// if the audio had gone on without it.
    #[test]
    fn ticks_render_the_frames_a_blocked_guest_misses() {
        let session = Arc::new(RecordingSession::default());
        let (mut renderer, mut tick) = ticked_renderer(ExecutionMode::Auto, &session);
        call(&mut renderer, 5);
        request_update(&mut renderer, 0);
        for ticks in 1..=10 {
            tick();
            drop(renderer.idle());
            // The first frame is the update's own. The latest tick is still open.
            assert_eq!(session.frame_count(), ticks, "after tick {ticks}");
        }
        request_update(&mut renderer, 1);
        drop(renderer.idle());

        let memory = wave_memory();
        let mut inline = AudioRenderSystem::new(&voice_config(ExecutionMode::Auto));
        inline.set_active(true);
        let mut expected = Vec::new();
        for (update, frames) in [(0, 10), (1, 1)] {
            inline
                .update(&voice_blob(update), &mut [0u8; 0x400])
                .unwrap();
            for _ in 0..frames {
                inline.render_device_output(memory.as_ref());
                let mut bytes = Vec::new();
                super::write_stereo_pcm16(inline.device_output(), &mut bytes);
                expected.push(bytes);
            }
        }
        assert!(pcm(&session) == expected, "the audio did not go on");
        assert!(expected.iter().all(|f| f.iter().any(|&b| b != 0)));
    }

    /// Ticks render before the first `RequestUpdate` too, and a worker that falls
    /// behind catches up by a few frames at most.
    #[test]
    fn a_stalled_worker_catches_up_by_a_bounded_number_of_frames() {
        let cap = usize::try_from(super::MAX_FRAMES_DUE).unwrap();
        let session = Arc::new(RecordingSession::default());
        let (mut renderer, mut tick) = ticked_renderer(ExecutionMode::Auto, &session);
        call(&mut renderer, 5);

        session.close_gate();
        for _ in 0..10 {
            tick();
        }
        session.wait_until_held();
        assert_eq!(session.frame_count(), 0);
        session.open_gate();
        drop(renderer.idle());
        assert_eq!(session.frame_count(), cap);
        assert!(cap > 1);

        // The frames that were dropped stay dropped, and pacing goes on.
        tick();
        drop(renderer.idle());
        assert_eq!(session.frame_count(), cap + 1);
    }

    /// Updates and ticks never render the same tick twice, whether the guest is
    /// on time, late, or sends more than one update for a tick.
    #[test]
    fn updates_and_ticks_render_one_frame_per_tick() {
        let session = Arc::new(RecordingSession::default());
        let (mut renderer, mut tick) = ticked_renderer(ExecutionMode::Auto, &session);
        call(&mut renderer, 5);
        let mut frames = 0;
        let mut expect = |renderer: &AudioRenderer, new: usize, when: &str| {
            drop(renderer.idle());
            frames += new;
            assert_eq!(session.frame_count(), frames, "{when}");
        };

        for frame in 0..8 {
            tick();
            expect(&renderer, 0, "a tick leaves the guest time to answer");
            request_update(&mut renderer, frame);
            expect(&renderer, 1, "an update in time");
        }
        // The tick's event is still latched when a late guest comes back, so it
        // updates twice in a row.
        tick();
        tick();
        expect(&renderer, 1, "a missed tick");
        request_update(&mut renderer, 8);
        expect(&renderer, 1, "a late update");
        request_update(&mut renderer, 9);
        expect(&renderer, 0, "a second update for the same tick");
        // Its state is not lost: the next frame has the new volume.
        assert_eq!(renderer.idle().system.voices()[0].volume, 3.0 / 8.0);
        tick();
        expect(&renderer, 0, "the next tick");
        tick();
        expect(&renderer, 1, "the next missed tick");
    }

    /// A tick neither waits for a frame that is rendering nor for a command.
    #[test]
    fn ticks_do_not_wait_for_the_render_state() {
        let session = Arc::new(RecordingSession::default());
        let (mut renderer, mut tick) = ticked_renderer(ExecutionMode::Auto, &session);
        call(&mut renderer, 5);
        let state = renderer.adsp.lock();
        let (done, finished) = mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(move || {
                for _ in 0..3 {
                    tick();
                }
                done.send(()).unwrap();
            });
            let ticked = finished.recv_timeout(STUCK);
            drop(state);
            ticked.expect("a tick waited for the render state");
        });
        drop(renderer.idle());
        assert_eq!(session.frame_count(), 2);
    }

    /// In `Manual` mode ticks signal the guest but never render.
    #[test]
    fn ticks_never_render_in_manual_mode() {
        let session = Arc::new(RecordingSession::default());
        let (mut renderer, mut tick) = ticked_renderer(ExecutionMode::Manual, &session);
        call(&mut renderer, 5);
        request_update(&mut renderer, 0);
        renderer.system_event.clear();
        for _ in 0..10 {
            tick();
        }
        assert!(renderer.system_event.is_signaled());
        assert_eq!(session.frame_count(), 0);
        for frames in 1..=3 {
            call(&mut renderer, 11);
            tick();
            tick();
            assert_eq!(session.frame_count(), frames);
        }
    }

    /// Ticks render nothing before `Start` or after `Stop`, and a restart does not
    /// make up for the ticks in between.
    #[test]
    fn ticks_render_only_while_started() {
        let session = Arc::new(RecordingSession::default());
        let (mut renderer, mut tick) = ticked_renderer(ExecutionMode::Auto, &session);
        let mut run = |renderer: &AudioRenderer| {
            for _ in 0..3 {
                tick();
                drop(renderer.idle());
            }
            session.frame_count()
        };
        assert_eq!(run(&renderer), 0);
        call(&mut renderer, 5);
        assert_eq!(run(&renderer), 2);
        call(&mut renderer, 6);
        assert_eq!(run(&renderer), 2);
        call(&mut renderer, 5);
        assert_eq!(run(&renderer), 4);
    }

    /// A frame that panics is dropped without stranding the commands, or the
    /// close, that wait for it.
    #[test]
    fn a_panicking_frame_does_not_strand_later_commands() {
        let session = Arc::new(RecordingSession::default());
        // Too small to hold the waveform, so reading the voice's samples panics.
        let memory = Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x10])));
        let mut renderer = voice_renderer(ExecutionMode::Auto, memory, &session);
        call(&mut renderer, 5);
        for frame in 0..2 {
            request_update(&mut renderer, frame);
            assert_eq!(call(&mut renderer, 1).output, 240u32.to_le_bytes());
        }
        drop(renderer);
        assert_eq!(session.frame_count(), 0);
    }

    #[test]
    fn soft_limiter_preserves_normal_audio_and_prevents_hard_clipping() {
        // Below the -0.5 dBFS knee (30900), audio is bit-exact untouched.
        for s in [-30_900.0f32, -16_384.0, -1.0, 0.0, 1.0, 16_384.0, 30_900.0] {
            assert_eq!(super::soft_limit_mix_sample(s), s);
        }
        // Non-finite samples sanitize cleanly to 0.
        assert_eq!(super::soft_limit_mix_sample(f32::NAN), 0.0);
        assert_eq!(super::soft_limit_mix_sample(f32::INFINITY), 0.0);
        assert_eq!(super::soft_limit_mix_sample(f32::NEG_INFINITY), 0.0);
        // Loud transients / 5.1 downmix peaks compress smoothly without hitting i16 rails.
        let mut prev = 30_900.0f32;
        for peak in [31_500.0f32, 32_768.0, 48_000.0, 100_000.0, 1_000_000.0] {
            let out = super::soft_limit_mix_sample(peak);
            assert!(out >= prev && out <= 32_700.0, "peak={peak} -> out={out}");
            let neg = super::soft_limit_mix_sample(-peak);
            assert_eq!(neg, -out);
            prev = out;
        }
    }

    #[test]
    fn request_update_with_memory_reuses_scratch_and_writes_guest_directly() {
        use crate::sf::service::RequestMemory;

        struct RecordingRequestMem {
            writes: Mutex<Vec<(u64, Vec<u8>)>>,
        }
        impl RequestMemory for RecordingRequestMem {
            fn read(&self, _address: u64, size: usize) -> Vec<u8> {
                vec![0u8; size]
            }
            fn write(&self, address: u64, data: &[u8]) -> bool {
                self.writes.lock().push((address, data.to_vec()));
                true
            }
        }

        let session = Arc::new(RecordingSession::default());
        let mut renderer = voice_renderer(ExecutionMode::Manual, wave_memory(), &session);
        let mem = RecordingRequestMem {
            writes: Mutex::new(Vec::new()),
        };

        let mut expected_ptr = 0usize;
        let mut expected_cap = 0usize;
        for frame in 0..4u16 {
            let req = HipcMessage {
                send_data: vec![voice_blob(frame)],
                recv_buffers: vec![buf(0x4000, 0x400)],
                ..HipcMessage::default()
            };
            let reply = renderer.dispatch_with_memory(
                &ServiceContext {
                    command_id: 4,
                    input: &[],
                    request: &req,
                },
                &[],
                Some(&mem),
            );
            assert_eq!(reply.result, 0);
            assert!(
                reply.recv_data.is_empty(),
                "direct memory write must leave recv_data empty"
            );
            if frame == 0 {
                expected_ptr = renderer.output_scratch.as_ptr().addr();
                expected_cap = renderer.output_scratch.capacity();
            } else {
                assert_eq!(renderer.output_scratch.as_ptr().addr(), expected_ptr);
                assert_eq!(renderer.output_scratch.capacity(), expected_cap);
            }
        }

        let mut guest_buf = vec![0xCCu8; 0x400];
        let written_header_len = {
            let writes = mem.writes.lock();
            assert_eq!(writes.len(), 4);
            // Frame 0 zeroes the full output buffer (`0x400`), clearing dirty guest tail.
            assert_eq!(writes[0].0, 0x4000);
            assert_eq!(writes[0].1.len(), 0x400);
            let hdr_written =
                usize::try_from(u32::from_le_bytes(writes[0].1[60..64].try_into().unwrap()))
                    .unwrap();
            assert!(hdr_written < 0x400, "test expects trailing zero padding");
            // Subsequent frames to the same `(0x4000, 0x400)` buffer only write
            // `0..written`, skipping the unchanged zero tail.
            for (addr, data) in &writes[1..] {
                assert_eq!(*addr, 0x4000);
                assert_eq!(data.len(), hdr_written);
            }
            for (_, data) in &*writes {
                guest_buf[..data.len()].copy_from_slice(data);
            }
            drop(writes);
            hdr_written
        };
        // Direct-memory write must be bit-identical to fallback `dispatch` output.
        let mut fallback_renderer = voice_renderer(ExecutionMode::Manual, wave_memory(), &session);
        for frame in 0..3u16 {
            let _ = request_update(&mut fallback_renderer, frame);
        }
        let fallback = request_update(&mut fallback_renderer, 3);
        assert_eq!(guest_buf, fallback);

        // Switching to a fresh guest buffer VA resets tail tracking and zeroes
        // the full `0x400`-byte buffer once before resuming partial writes.
        let req_new = HipcMessage {
            send_data: vec![voice_blob(4)],
            recv_buffers: vec![buf(0x8000, 0x400)],
            ..HipcMessage::default()
        };
        let reply_new = renderer.dispatch_with_memory(
            &ServiceContext {
                command_id: 4,
                input: &[],
                request: &req_new,
            },
            &[],
            Some(&mem),
        );
        assert_eq!(reply_new.result, 0);
        let req_new2 = HipcMessage {
            send_data: vec![voice_blob(5)],
            recv_buffers: vec![buf(0x8000, 0x400)],
            ..HipcMessage::default()
        };
        let reply_new2 = renderer.dispatch_with_memory(
            &ServiceContext {
                command_id: 4,
                input: &[],
                request: &req_new2,
            },
            &[],
            Some(&mem),
        );
        assert_eq!(reply_new2.result, 0);
        let writes = mem.writes.lock();
        assert_eq!(writes[4].0, 0x8000);
        assert_eq!(writes[4].1.len(), 0x400);
        assert_eq!(writes[5].0, 0x8000);
        assert_eq!(writes[5].1.len(), written_header_len);
    }
}
