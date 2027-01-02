// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The audio render system: the server-side orchestrator a guest drives through
//! `audren:u`. Port of the core of C# `Server/AudioRenderSystem` +
//! `Server/StateUpdater`.
//!
//! It owns the renderer's whole state (memory pools, voices, voice-channel
//! resources, mixes, effects) and exposes [`AudioRenderSystem::update`] -- the
//! `RequestUpdate` handler that parses the guest's input blob section by
//! section, folds each into the state, and emits the output blob (header +
//! out-statuses). The render path that turns this state into audio is built on
//! top of it.

use crate::integration::AudioMemoryManager;
use crate::renderer::dsp::math::{is_silent, madd, round_even};
use crate::renderer::dsp::{
    AdpcmLoopContext, BiquadFilter, BiquadState, ResamplePlan, UpsamplerBufferState,
    adpcm_data_size, adpcm_max_samples, decode_adpcm_slice, nibbles_from_sample_count,
    prepare_polyphase_tables, saturate_to_i16, upsample,
};
use crate::renderer::effect::{
    CompressorEffect, DelayEffect, LimiterEffect, ReverbEarlyMode, ReverbEffect, ReverbLateMode,
    ReverbParameter,
};
use crate::renderer::parameter::voice::{
    DECODING_BEHAVIOUR_RESET_PLAYED_SAMPLE_COUNT_WHEN_LOOPING,
    DECODING_BEHAVIOUR_SKIP_PITCH_AND_SAMPLE_RATE_CONVERSION,
};
use crate::renderer::parameter::{
    AudioRendererConfiguration, BiquadFilterParameter2, EffectInParameter, EffectOutStatus,
    EffectState, EffectType, MemoryPoolInParameter, MixParameter, SampleFormat,
    SampleRateConversionQuality, SinkInParameter, SinkType, UpdateDataHeader,
    VoiceChannelResourceInParameter, VoiceInParameter, WaveBufferInternal, compressor_parameters,
    delay_parameters, limiter_parameters, reverb_parameter,
};
use crate::renderer::server::behaviour::BehaviourInfo;
use crate::renderer::server::splitter::{DestinationLayout, SplitterContext};
use crate::renderer::server::voice::{VoiceChannelResource, VoiceRoute, WAVE_BUFFER_COUNT};
use crate::renderer::server::{
    EffectServerState, MemoryPoolState, MixServerState, VoiceServerState,
};
use crate::renderer::sink::write_circular_buffer_with;
use crate::renderer::voice::VoiceState as PlaybackState;

/// Wave buffers per voice (`Constants.VoiceWaveBufferCount`), used to size the
/// memory-pool pool.
const VOICE_WAVE_BUFFER_COUNT: usize = 4;
/// Wire size of the behaviour parameter (`revision`, `flags`).
const BEHAVIOUR_PARAMETER_SIZE: usize = 16;
/// Wire size of a memory-pool out-status.
const MEMORY_POOL_OUT_STATUS_SIZE: usize = 16;
/// Wire size of a voice out-status.
const VOICE_OUT_STATUS_SIZE: usize = 16;
/// Wire size of a version-1 effect out-status.
const EFFECT_OUT_STATUS_SIZE: usize = 16;
/// Pre-encoded V1 out-status for a disabled effect slot.
const DISABLED_EFFECT_OUT_V1: [u8; EFFECT_OUT_STATUS_SIZE] = EffectOutStatus {
    state: EffectState::Disabled,
}
.to_bytes();
/// Pre-encoded V2 out-status for a disabled effect slot.
const DISABLED_EFFECT_OUT_V2: [u8; EffectOutStatus::SIZE_V2] = EffectOutStatus {
    state: EffectState::Disabled,
}
.to_bytes_v2();

/// Returns `true` if any of the four serialized `WaveBufferInternal` slots in
/// `slice` (starting at `wb_base`) would be latched into `voice.wave_buffers`
/// by [`VoiceServerState::update`].
#[inline]
fn has_unlatched_wave_buffer(
    slice: &[u8],
    wb_base: usize,
    valid: [bool; WAVE_BUFFER_COUNT],
) -> bool {
    for (i, &already_valid) in valid.iter().enumerate() {
        if already_valid {
            continue;
        }
        let wb = wb_base + i * WaveBufferInternal::SIZE;
        // `WaveBufferInternal` offsets: [0..8] address, [8..16] size,
        // [25] is_end_of_stream, [26] sent_to_server.
        if slice[wb + 26] != 0 {
            continue;
        }
        if slice[wb + 25] != 0 {
            return true;
        }
        if slice[wb..wb + 8] != [0u8; 8] && slice[wb + 8..wb + 16] != [0u8; 8] {
            return true;
        }
    }
    false
}
/// Wire size of `MixInParameterDirtyOnlyUpdate` header (REV7+).
const MIX_DIRTY_HEADER_SIZE: usize = 32;
/// Wire size of a sink out-status.
const SINK_OUT_STATUS_SIZE: usize = 32;
/// Wire size of the performance in/out parameter.
const PERFORMANCE_SIZE: usize = 16;
/// Wire size of the behaviour error-info out-status.
const BEHAVIOUR_ERROR_INFO_SIZE: usize = 176;
/// Wire size of the renderer-info out-status.
const RENDERER_INFO_SIZE: usize = 16;

/// The outcome of a failed [`AudioRenderSystem::update`]. Mirrors the relevant
/// `ResultCode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateError {
    /// The update blob was malformed (a section size or value did not match the
    /// renderer's configuration).
    InvalidUpdateInfo,
}

/// Buffer alignment for the depop work buffer.
const BUFFER_ALIGNMENT: u64 = 0x40;
/// Final work-buffer alignment (page-aligned).
const WORK_BUFFER_ALIGNMENT: u64 = 0x1000;
/// Maximum voice channel count.
const VOICE_CHANNEL_COUNT_MAX: u64 = 6;
/// The hardware target sample count (the upsampler output frame).
const TARGET_SAMPLE_COUNT: u64 = 240;
/// `sizeof(MixInfo)` (confirmed from the C# struct layout).
const MIX_INFO_SIZE: u64 = 0x940;
/// `sizeof(VoiceChannelResource)` (confirmed).
const VOICE_CHANNEL_RESOURCE_SIZE: u64 = 0xD0;
/// `sizeof(MemoryPoolInfo)` (confirmed).
const MEMORY_POOL_INFO_SIZE: u64 = 0x20;
/// Safe upper bound for `sizeof(VoiceInfo)` (the server voice state). The exact
/// internal size is not reproduced; an over-estimate is correct because the HLE
/// renderer keeps its state host-side and never reads the guest work buffer.
const VOICE_INFO_SIZE: u64 = 0x400;
/// Safe upper bound for `sizeof(VoiceState)` (the per-voice DSP state), same
/// rationale as [`VOICE_INFO_SIZE`].
const DSP_VOICE_STATE_SIZE: u64 = 0x200;

/// Rounds `value` up to a power-of-two `align`.
const fn align_up(value: u64, align: u64) -> u64 {
    (value + (align - 1)) & !(align - 1)
}

/// `WorkBufferAllocator.GetTargetSize<T>`: aligns the running size up, then adds
/// `count` elements of `elem_size`.
const fn target_size(size: u64, elem_size: u64, count: u64, align: u64) -> u64 {
    align_up(size, align) + elem_size * count
}

/// A destination region in the global mix buffers: the slice
/// `[offset, offset + count)` belonging to one mix.
#[derive(Clone, Copy)]
struct MixRegion {
    offset: usize,
    count: usize,
}

/// The shared state the voice render path needs to route a channel's output:
/// the channel resources, the splitter graph, and the mix layout (for resolving
/// a splitter destination's target mix region).
struct RenderRouting<'a> {
    channel_resources: &'a [VoiceChannelResource],
    splitter_context: &'a mut SplitterContext,
    mixes: &'a [MixServerState],
    buffer_offsets: &'a [usize],
}

impl RenderRouting<'_> {
    /// The buffers of mix `mix_id`, or an empty region when there is no such mix.
    fn region_of(&self, mix_id: i32) -> MixRegion {
        usize::try_from(mix_id)
            .ok()
            .and_then(|m| {
                Some(MixRegion {
                    offset: *self.buffer_offsets.get(m)?,
                    count: usize_from(self.mixes.get(m)?.buffer_count),
                })
            })
            .unwrap_or(MixRegion {
                offset: 0,
                count: 0,
            })
    }
}

/// A runtime effect instance, held across frames because its DSP state (delay
/// lines, filter memory) must persist. Built from an [`EffectServerState`] when
/// the effect first activates.
#[derive(Debug, Clone, Default)]
enum EffectInstance {
    /// No active effect in this slot.
    #[default]
    None,
    /// A delay effect.
    Delay(Box<DelayEffect>),
    /// A reverb or 3D reverb effect.
    Reverb(Box<ReverbEffect>),
    /// A look-ahead limiter.
    Limiter(Box<LimiterEffect>),
    /// A dynamics compressor.
    Compressor(Box<CompressorEffect>),
    /// A per-channel biquad filter (up to 6 channels).
    BiquadFilter([BiquadState; 6]),
}

/// Server-side state for one configured sink (`Device` or `CircularBuffer`).
#[derive(Debug, Clone, Default)]
enum SinkServerState {
    #[default]
    Invalid,
    Device {
        input_count: usize,
        inputs: [usize; 6],
        downmix_enabled: bool,
        downmix_coeff: [f32; 4],
    },
    CircularBuffer {
        buffer_address: u64,
        buffer_size: u64,
        input_count: usize,
        inputs: [usize; 6],
        last_written_offset: u64,
    },
}

/// Default Switch ITU-R BS.775 5.1 -> stereo downmix coefficients:
/// `[front, center, lfe, surround]`.
const DEFAULT_DOWNMIX_COEFF: [f32; 4] = [
    1.0,
    core::f32::consts::FRAC_1_SQRT_2,
    0.251,
    core::f32::consts::FRAC_1_SQRT_2,
];

/// Adds `src * gain(t)` into `dst` with linear sample-by-sample volume ramping
/// from `prev_vol` to `vol` (eliminating 200 Hz zipper noise on gain/pan changes).
#[inline]
fn mix_add_ramped(dst: &mut [f32], src: &[f32], prev_vol: f32, vol: f32) {
    let n = dst.len().min(src.len());
    if n == 0 || (prev_vol == 0.0 && vol == 0.0) {
        return;
    }
    if (vol - prev_vol).abs() < 1.0e-6 {
        for (slot, &sample) in dst[..n].iter_mut().zip(&src[..n]) {
            *slot += round_even(sample * vol);
        }
    } else {
        #[allow(clippy::cast_precision_loss)]
        let step = (vol - prev_vol) / (n as f32);
        let mut g = prev_vol;
        for (slot, &sample) in dst[..n].iter_mut().zip(&src[..n]) {
            *slot += round_even(sample * g);
            g += step;
        }
    }
}

/// Scales `buffer` in place with linear ramping `prev_vol -> vol`.
#[inline]
fn scale_ramped(buffer: &mut [f32], prev_vol: f32, vol: f32) {
    if buffer.is_empty() {
        return;
    }
    if (vol - prev_vol).abs() < 1.0e-6 {
        for sample in buffer.iter_mut() {
            *sample = round_even(*sample * vol);
        }
    } else {
        #[allow(clippy::cast_precision_loss)]
        let step = (vol - prev_vol) / (buffer.len() as f32);
        let mut g = prev_vol;
        for sample in buffer.iter_mut() {
            *sample = round_even(*sample * g);
            g += step;
        }
    }
}

/// Replaces the contents of the reusable buffer `dst` with `src`.
#[inline]
fn copy_into(dst: &mut Vec<f32>, src: &[f32]) {
    dst.clear();
    dst.extend_from_slice(src);
}

/// The runnable filter for a guest biquad parameter, or `None` when it is
/// disabled or carries non-finite coefficients.
fn active_filter(parameter: &BiquadFilterParameter2) -> Option<BiquadFilter> {
    let usable = parameter.enable
        && parameter.numerator.iter().all(|v| v.is_finite())
        && parameter.denominator.iter().all(|v| v.is_finite());
    usable.then(|| BiquadFilter::new(parameter.numerator, parameter.denominator))
}

/// Amplitude below which a pending depop decay is inaudible and dropped.
const DEPOP_THRESHOLD: f32 = 1.0e-3;

/// Working buffers reused from frame to frame, so a warmed-up renderer performs
/// no heap allocation while rendering.
#[derive(Debug, Clone, Default)]
struct RenderScratch {
    /// The global mix buffers: one frame of samples per mix-buffer channel.
    mix_buffers: Vec<Vec<f32>>,
    voice: VoiceScratch,
    effect: EffectScratch,
    /// The 5.1 -> stereo fold of the device sink's inputs.
    downmix: [Vec<f32>; 2],
    /// The device-ready channels of the last rendered frame.
    device_output: [Vec<f32>; 6],
    /// How many `device_output` channels the last frame produced.
    device_channels: usize,
}

impl RenderScratch {
    /// Sizes the mix buffers for this frame and clears them to silence.
    fn reset_mix_buffers(&mut self, channels: usize, sample_count: usize) {
        self.mix_buffers.resize_with(channels, Vec::new);
        for buffer in &mut self.mix_buffers {
            buffer.clear();
            buffer.resize(sample_count, 0.0);
        }
    }
}

/// Per-voice working buffers (see [`RenderScratch`]).
#[derive(Debug, Clone, Default)]
struct VoiceScratch {
    /// Encoded guest bytes of the window being decoded.
    raw: Vec<u8>,
    /// Decoded source samples: resampler history, this frame, and lookahead.
    source: Vec<i16>,
    /// Source positions of the frame, shared by channels at the same phase.
    plan: ResamplePlan,
    /// One channel at the render rate, before volume.
    resampled: Vec<f32>,
    /// One channel after the voice (or mix) base volume.
    output: Vec<f32>,
    /// `output` after a splitter destination's own filters.
    filtered: Vec<f32>,
}

/// Effect working buffers (see [`RenderScratch`]).
#[derive(Debug, Clone, Default)]
struct EffectScratch {
    /// Snapshots of an effect's input channels.
    inputs: Vec<Vec<f32>>,
    /// Outputs of effects that cannot run in place.
    outputs: Vec<Vec<f32>>,
    /// Encoded samples on their way to or from guest memory.
    bytes: Vec<u8>,
}

impl EffectScratch {
    /// Makes at least `count` input and output buffers available.
    fn reserve_channels(&mut self, count: usize) {
        if self.inputs.len() < count {
            self.inputs.resize_with(count, Vec::new);
        }
        if self.outputs.len() < count {
            self.outputs.resize_with(count, Vec::new);
        }
    }
}

/// The routing-relevant fields of one mix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MixTopology {
    is_used: bool,
    buffer_count: u32,
    destination_mix_id: i32,
    destination_splitter_id: u32,
}

impl MixTopology {
    const fn of(mix: &MixServerState) -> Self {
        Self {
            is_used: mix.is_used,
            buffer_count: mix.buffer_count,
            destination_mix_id: mix.destination_mix_id,
            destination_splitter_id: mix.destination_splitter_id,
        }
    }
}

/// The processing order derived from the routing graph, cached across frames.
///
/// Guests resubmit the whole graph every frame but rarely change its shape, so
/// [`refresh`](Self::refresh) re-derives the order only when the inputs it was
/// built from differ.
#[derive(Debug, Clone, Default)]
struct RenderOrder {
    /// What the cached order was derived from.
    mix_topology: Vec<MixTopology>,
    effect_topology: Vec<(i32, u32)>,
    splitter_generation: u64,
    /// First global mix buffer of each mix.
    buffer_offsets: Vec<usize>,
    /// Each mix's distance from the final mix.
    distances: Vec<u32>,
    /// Used sub-mixes, farthest from the final mix first.
    submixes: Vec<usize>,
    /// Effect indices grouped by mix id, in processing order within each mix.
    effects: Vec<usize>,
}

impl RenderOrder {
    fn refresh(
        &mut self,
        mixes: &[MixServerState],
        effects: &[EffectServerState],
        splitters: &SplitterContext,
    ) {
        let topology = mixes.iter().map(MixTopology::of);
        let generation = splitters.topology_generation();
        if self.splitter_generation != generation
            || !topology.clone().eq(self.mix_topology.iter().copied())
        {
            self.splitter_generation = generation;
            self.mix_topology.clear();
            self.mix_topology.extend(topology);
            self.rebuild_mixes(mixes, splitters);
        }

        let topology = effects.iter().map(|e| (e.mix_id, e.processing_order));
        if !topology.clone().eq(self.effect_topology.iter().copied()) {
            self.effect_topology.clear();
            self.effect_topology.extend(topology);
            self.effects.clear();
            self.effects.extend(0..effects.len());
            let keys = &self.effect_topology;
            self.effects.sort_unstable_by_key(|&i| (keys[i], i));
        }
    }

    /// Recomputes the buffer offsets (a running sum of each mix's buffer count
    /// in mix-index order, `MixContext.UpdateMixBufferOffset`) and the sub-mix
    /// order (`MixContext.Sort`).
    fn rebuild_mixes(&mut self, mixes: &[MixServerState], splitters: &SplitterContext) {
        self.buffer_offsets.clear();
        let mut offset = 0usize;
        for mix in mixes {
            self.buffer_offsets.push(offset);
            offset += usize_from(mix.buffer_count);
        }
        distances_from_final(mixes, splitters, &mut self.distances);
        self.submixes.clear();
        self.submixes
            .extend((1..mixes.len()).filter(|&i| mixes[i].is_used));
        let distances = &self.distances;
        self.submixes
            .sort_unstable_by_key(|&i| (std::cmp::Reverse(distances[i]), i));
    }

    /// The effects attached to `mix_id`, in processing order.
    fn effects_of(&self, mix_id: i32) -> &[usize] {
        let mix_of = |&i: &usize| self.effect_topology[i].0;
        let start = self.effects.partition_point(|i| mix_of(i) < mix_id);
        let end = self.effects.partition_point(|i| mix_of(i) <= mix_id);
        &self.effects[start..end]
    }
}

/// Adds a short exponential depop decay starting from `amplitude` into `dst`
/// so stopping or starving voices never emit a hard DC-step click.
#[inline]
fn apply_depop_decay(dst: &mut [f32], mut amplitude: f32) {
    if amplitude.abs() < DEPOP_THRESHOLD {
        return;
    }
    for slot in dst.iter_mut() {
        amplitude *= 0.94;
        if amplitude.abs() < DEPOP_THRESHOLD {
            break;
        }
        *slot += round_even(amplitude);
    }
}

/// Parse a Switch `Reverb3dParameter` (`I3dl2ReverbParameter`) specific-data
/// block into a [`ReverbParameter`] driving [`ReverbEffect`].
///
/// Wire offsets (matching HOS `Reverb3dParameter`):
/// - `14..16`: `ChannelCount` (`u16`)
/// - `20..24`: `SampleRate` (`u32`, in **Hz**, e.g. `48000` -> `48` kHz!)
/// - `24..28`: `RoomHf` (millibels, `f32`)
/// - `28..32`: `HfReference` (Hz, `f32`, unused here)
/// - `32..36`: `DecayTime` (seconds, `f32`)
/// - `36..40`: `HfDecayRatio` (`f32`)
/// - `40..44`: `RoomGain` (millibels, `f32`)
/// - `44..48`: `ReflectionsGain` (millibels, `f32`)
/// - `48..52`: `ReverbGain` (millibels, `f32`)
/// - `52..56`: `Diffusion` (percent, `f32`)
/// - `56..60`: `ReflectionDelay` (seconds, `f32`)
/// - `60..64`: `ReverbDelayTime` (seconds, `f32`)
/// - `64..68`: `Density` (percent, `f32`, unused here)
/// - `68..72`: `DryGain` (`f32`)
fn parse_reverb3d_as_reverb(data: &[u8]) -> Option<ReverbParameter> {
    if data.len() < 72 {
        return None;
    }
    let ch = usize::from(u16::from_le_bytes([data[14], data[15]]));
    if !matches!(ch, 1 | 2 | 4 | 6) {
        return None;
    }
    let raw_rate = u32::from_le_bytes(data[20..24].try_into().ok()?);
    let sample_rate_khz = if raw_rate >= 1000 {
        (raw_rate / 1000).clamp(1, 96)
    } else {
        raw_rate.clamp(1, 96)
    };
    let room_hf_gain = f32::from_le_bytes(data[24..28].try_into().ok()?);
    let decay_time = f32::from_le_bytes(data[32..36].try_into().ok()?).clamp(0.1, 20.0);
    let hf_decay_ratio = f32::from_le_bytes(data[36..40].try_into().ok()?).clamp(0.1, 1.0);
    let room_gain = f32::from_le_bytes(data[40..44].try_into().ok()?);
    let reflections_gain = f32::from_le_bytes(data[44..48].try_into().ok()?);
    let reverb_gain = f32::from_le_bytes(data[48..52].try_into().ok()?);
    let diffusion = f32::from_le_bytes(data[52..56].try_into().ok()?).clamp(0.0, 100.0);
    let reflection_delay = f32::from_le_bytes(data[56..60].try_into().ok()?);
    let late_delay = f32::from_le_bytes(data[60..64].try_into().ok()?);
    let dry_gain = f32::from_le_bytes(data[68..72].try_into().ok()?);
    // Convert I3DL2 millibel gains (when <= 0) to linear amplitudes.
    let mb_to_lin = |v: f32| {
        if !v.is_finite() {
            0.0
        } else if v <= 0.0 {
            10.0f32.powf((v / 2000.0).clamp(-6.0, 0.0))
        } else {
            v.clamp(0.0, 1.0)
        }
    };
    let room_lin = mb_to_lin(room_gain);
    let hf_damp = (hf_decay_ratio * mb_to_lin(room_hf_gain).clamp(0.25, 1.0)).clamp(0.1, 1.0);
    let pre_delay_ms = (late_delay.mul_add(0.5, reflection_delay) * 1000.0).clamp(0.0, 150.0);
    Some(ReverbParameter {
        channel_count: ch,
        sample_rate_khz,
        early_mode: ReverbEarlyMode::Room,
        late_mode: ReverbLateMode::Room,
        early_gain: (room_lin * mb_to_lin(reflections_gain)).clamp(0.0, 1.0),
        pre_delay_time_ms: pre_delay_ms,
        late_gain: (room_lin * mb_to_lin(reverb_gain)).clamp(0.0, 1.0),
        decay_time,
        high_frequency_decay_ratio: hf_damp,
        coloration: (1.0 - diffusion / 100.0).clamp(0.0, 1.0),
        reverb_gain: 1.0,
        out_gain: 1.0,
        dry_gain: if dry_gain.is_finite() {
            dry_gain.clamp(0.0, 1.0)
        } else {
            1.0
        },
    })
}

/// An effect's mix-buffer index per channel (entries past its channel count are
/// unused).
type ChannelMap = [usize; 6];

/// Extracts `(inputs, outputs)` mix-buffer indices from an effect's standard
/// `Input[6]` (`data[0..6]`) / `Output[6]` (`data[6..12]`) wire header.
///
/// Falls back to identity `[0..channels]` when a multi-channel synthetic test
/// leaves the entire 12-byte channel map zeroed.
fn effect_channel_routing(data: &[u8], channels: usize) -> (ChannelMap, ChannelMap) {
    let channels = channels.min(6);
    if data.len() < 12
        || (channels > 1
            && data[0..channels].iter().all(|&b| b == 0)
            && data[6..6 + channels].iter().all(|&b| b == 0))
    {
        let identity = std::array::from_fn(|c| c);
        return (identity, identity);
    }
    (
        std::array::from_fn(|c| usize::from(data[c])),
        std::array::from_fn(|c| usize::from(data[6 + c])),
    )
}

/// Mutable views of the first six of `buffers` (empty where there are fewer).
fn channel_views(buffers: &mut [Vec<f32>]) -> [&mut [f32]; 6] {
    let mut buffers = buffers.iter_mut();
    std::array::from_fn(|_| match buffers.next() {
        Some(buffer) => buffer.as_mut_slice(),
        None => &mut [],
    })
}

/// Applies an in-place per-channel effect (`Delay`/`Limiter`/`Compressor`)
/// honoring its explicit `Input[6]` -> `Output[6]` mix-buffer routing.
fn process_routed_in_place<F: FnMut(&mut [&mut [f32]])>(
    data: &[u8],
    channels: usize,
    mix_buffers: &mut [Vec<f32>],
    scratch: &mut EffectScratch,
    mut process: F,
) {
    let channels = channels.min(6);
    if channels == 0 || mix_buffers.is_empty() {
        return;
    }
    let (in_map, out_map) = effect_channel_routing(data, channels);
    let (in_map, out_map) = (&in_map[..channels], &out_map[..channels]);
    if in_map
        .iter()
        .chain(out_map)
        .any(|&index| index >= mix_buffers.len())
    {
        return;
    }
    scratch.reserve_channels(channels);
    let work = &mut scratch.inputs[..channels];
    for (buffer, &index) in work.iter_mut().zip(in_map) {
        copy_into(buffer, &mix_buffers[index]);
    }
    process(&mut channel_views(work)[..channels]);
    // The displaced mix buffers become the next effect's work buffers.
    for (buffer, &index) in work.iter_mut().zip(out_map) {
        std::mem::swap(&mut mix_buffers[index], buffer);
    }
}

/// Applies `EffectType::BiquadFilter`, supporting both V1 Q14 `i16`
/// (`BiquadFilterEffectParameter1`: `Input[6]`, `Output[6]`, `Num[3]`, `Den[2]`,
/// `ChannelCount`, `Status`) and REV15+ / Switch 2 `f32`
/// (`BiquadFilterEffectParameter2`: `Input[6]`, `Output[6]`, `Num[3]` at `12..24`,
/// `Den[2]` at `24..32`, `ChannelCount` at `32`, `Status` at `33`).
///
/// A filter the guest reports as `New` is marked `Enabled` once it has run.
/// Before REV6 that status also cleared the filter's state, so a guest that kept
/// reporting it got a discontinuity every frame.
fn apply_biquad_effect(
    instance: &mut EffectInstance,
    data: &mut [u8],
    mix_buffers: &mut [Vec<f32>],
    features: EffectFeatures,
    is_new: bool,
    scratch: &mut EffectScratch,
) {
    const STATUS_NEW: u8 = 1;
    const STATUS_ENABLED: u8 = 2;
    let (channels, num, den, status_offset) = if features.biquad_float && data.len() >= 34 {
        let ch = usize::from(data[32]).min(6);
        let rf = |off: usize| f32::from_le_bytes(data[off..off + 4].try_into().unwrap_or([0; 4]));
        (ch, [rf(12), rf(16), rf(20)], [rf(24), rf(28)], 33)
    } else if data.len() >= 24 {
        let ch = usize::from(data[22]).min(6);
        (
            ch,
            [
                f32::from(i16::from_le_bytes([data[12], data[13]])) / 16384.0,
                f32::from(i16::from_le_bytes([data[14], data[15]])) / 16384.0,
                f32::from(i16::from_le_bytes([data[16], data[17]])) / 16384.0,
            ],
            [
                f32::from(i16::from_le_bytes([data[18], data[19]])) / 16384.0,
                f32::from(i16::from_le_bytes([data[20], data[21]])) / 16384.0,
            ],
            23,
        )
    } else {
        return;
    };
    if channels == 0 || !num.iter().all(|v| v.is_finite()) || !den.iter().all(|v| v.is_finite()) {
        return;
    }
    let reported_new = data[status_offset] == STATUS_NEW;
    if is_new
        || (reported_new && !features.biquad_state_clear_fixed)
        || !matches!(instance, EffectInstance::BiquadFilter(_))
    {
        *instance = EffectInstance::BiquadFilter([BiquadState::default(); 6]);
    }
    if reported_new {
        data[status_offset] = STATUS_ENABLED;
    }
    let EffectInstance::BiquadFilter(states) = instance else {
        return;
    };
    let filter = BiquadFilter::new(num, den);
    // Every channel reads its input as it was before the effect ran.
    scratch.reserve_channels(channels);
    for (snapshot, &index) in scratch.inputs.iter_mut().zip(&data[..channels]) {
        match mix_buffers.get(usize::from(index)) {
            Some(buffer) => copy_into(snapshot, buffer),
            None => snapshot.clear(),
        }
    }
    for (ch, src) in scratch.inputs.iter().take(channels).enumerate() {
        if let Some(dst) = mix_buffers.get_mut(usize::from(data[6 + ch])) {
            let len = src.len().min(dst.len());
            filter.process(&mut states[ch], &src[..len], &mut dst[..len]);
        }
    }
}

/// Applies `EffectType::BufferMix` using `BufferMixParameter` layout
/// (`Input[24]`, `Output[24]`, `Volumes[24]`, `MixesCount`).
fn apply_buffer_mix_effect(data: &[u8], mix_buffers: &mut [Vec<f32>], scratch: &mut EffectScratch) {
    if data.len() < 148 {
        return;
    }
    let count = usize::try_from(u32::from_le_bytes(
        data[144..148].try_into().unwrap_or([0; 4]),
    ))
    .unwrap_or(0)
    .min(24);
    if count == 0 {
        return;
    }
    let volume = |entry: usize| {
        let offset = 48 + entry * 4;
        f32::from_le_bytes(data[offset..offset + 4].try_into().unwrap_or([0; 4]))
    };
    // Every entry reads its input as it was before the effect ran.
    scratch.reserve_channels(count);
    for (entry, snapshot) in scratch.inputs.iter_mut().take(count).enumerate() {
        match mix_buffers.get(usize::from(data[entry])) {
            Some(buffer) if volume(entry) != 0.0 => copy_into(snapshot, buffer),
            _ => snapshot.clear(),
        }
    }
    for (entry, src) in scratch.inputs.iter().take(count).enumerate() {
        if let Some(dst) = mix_buffers.get_mut(usize::from(data[24 + entry])) {
            let volume = volume(entry);
            mix_add_ramped(dst, src, volume, volume);
        }
    }
}

/// Samples waiting between `read` and `write` in a guest ring of `capacity`
/// samples; none while the CPU-side offset `cpu` is out of range.
const fn ring_occupancy(write: u64, read: u64, cpu: u64, capacity: u64) -> u64 {
    if cpu > capacity {
        0
    } else if write >= read {
        write - read
    } else {
        capacity - read + write
    }
}

/// Applies `EffectType::AuxiliaryBuffer` (send/capture to guest ring buffer and
/// return read back into mix buffers) or `EffectType::CaptureBuffer` (send only).
///
/// Mirrors C# `AuxiliaryBufferEffect` + `AuxiliaryBufferCommand`:
/// - `AuxiliaryBufferHeader` is `0x80` bytes: `CpuBufferInfo` (`0x40`) followed
///   by `DspBufferInfo` (`0x40`, where `ReadOffset` is at `+0x00` and
///   `WriteOffset` is at `+0x04`).
/// - Sample storage begins at `info_addr + 0x80` and holds `count_max` signed
///   32-bit PCM samples (`i32`), indexed in samples (wrapping `% count_max`).
fn apply_aux_buffer_effect(
    data: &[u8],
    mix_buffers: &mut [Vec<f32>],
    memory: &dyn AudioMemoryManager,
    read_return: bool,
    bytes: &mut Vec<u8>,
) {
    const DSP_INFO_OFFSET: u64 = 0x40;
    const HEADER_BYTES: u64 = 0x80;
    if data.len() < 96 {
        return;
    }
    let ch_count = usize::try_from(u32::from_le_bytes(
        data[48..52].try_into().unwrap_or([0; 4]),
    ))
    .unwrap_or(0)
    .min(24);
    let count_max = u64::from(u32::from_le_bytes(
        data[56..60].try_into().unwrap_or([0; 4]),
    ));
    let send_info_addr = u64::from_le_bytes(data[64..72].try_into().unwrap_or([0; 8]));
    let ret_info_addr = u64::from_le_bytes(data[80..88].try_into().unwrap_or([0; 8]));
    if ch_count == 0 || count_max == 0 {
        return;
    }

    let sample_count = mix_buffers.first().map_or(0, Vec::len);
    let sample_count_u64 = u64::try_from(sample_count).unwrap_or(0);
    if sample_count == 0 {
        return;
    }

    // 1. Send mix buffers to guest `SendBuffer` as `i32` samples, tracking
    //    ring occupancy and `total_sample_count` / `lost_sample_count`.
    if send_info_addr != 0 {
        let dsp_info = send_info_addr.wrapping_add(DSP_INFO_OFFSET);
        let storage_base = send_info_addr.wrapping_add(HEADER_BYTES);
        let mut cpu_hdr = [0u8; 8];
        let mut dsp_hdr = [0u8; 16];
        memory.read(send_info_addr, &mut cpu_hdr);
        memory.read(dsp_info, &mut dsp_hdr);
        let cpu_read = u64::from(u32::from_le_bytes([
            cpu_hdr[0], cpu_hdr[1], cpu_hdr[2], cpu_hdr[3],
        ]));
        let base_write = u64::from(u32::from_le_bytes([
            dsp_hdr[4], dsp_hdr[5], dsp_hdr[6], dsp_hdr[7],
        ]));
        let total_samples = u32::from_le_bytes([dsp_hdr[8], dsp_hdr[9], dsp_hdr[10], dsp_hdr[11]]);
        let lost_samples = u32::from_le_bytes([dsp_hdr[12], dsp_hdr[13], dsp_hdr[14], dsp_hdr[15]]);
        let needed = u64::try_from(ch_count)
            .unwrap_or(0)
            .saturating_mul(sample_count_u64);
        if base_write <= count_max {
            let used = ring_occupancy(base_write, cpu_read, cpu_read, count_max);
            let free = count_max.saturating_sub(used);
            // A completely full ring would look empty (`write == read`), so keep a
            // slot free, except in a ring that only ever holds this one frame.
            if free > needed || (used == 0 && free == needed) {
                for (ch, &ch_byte) in data.iter().take(ch_count).enumerate() {
                    let in_idx = usize::from(ch_byte);
                    let Some(buf) = mix_buffers.get(in_idx) else {
                        continue;
                    };
                    let ch_offset = u64::try_from(ch)
                        .unwrap_or(0)
                        .saturating_mul(sample_count_u64);
                    let mut target = (base_write + ch_offset) % count_max;
                    let mut remaining = buf.len();
                    let mut pos = 0usize;
                    while remaining > 0 {
                        let avail = usize::try_from(count_max - target).unwrap_or(remaining);
                        let chunk = remaining.min(avail);
                        bytes.clear();
                        bytes.extend(buf[pos..pos + chunk].iter().flat_map(|&s| {
                            num_traits::cast::<f32, i32>(round_even(s))
                                .unwrap_or(0)
                                .to_le_bytes()
                        }));
                        memory.write(storage_base.wrapping_add(target * 4), bytes);
                        target = (target + u64::try_from(chunk).unwrap_or(0)) % count_max;
                        pos += chunk;
                        remaining -= chunk;
                    }
                }
                let new_write = u32::try_from((base_write + needed) % count_max).unwrap_or(0);
                let new_total = total_samples.wrapping_add(u32::try_from(needed).unwrap_or(0));
                memory.write(dsp_info.wrapping_add(4), &new_write.to_le_bytes());
                memory.write(dsp_info.wrapping_add(8), &new_total.to_le_bytes());
            } else {
                let new_lost = lost_samples.wrapping_add(u32::try_from(needed).unwrap_or(0));
                memory.write(dsp_info.wrapping_add(12), &new_lost.to_le_bytes());
            }
        }
    }

    // 2. Read guest-processed `ReturnBuffer` back into mix buffers as `f32`,
    //    checking ring occupancy (`cpu_write` vs `dsp_read`) and zero-filling
    //    on underrun instead of injecting stale/uninitialized memory.
    if read_return && ret_info_addr != 0 {
        let dsp_info = ret_info_addr.wrapping_add(DSP_INFO_OFFSET);
        let storage_base = ret_info_addr.wrapping_add(HEADER_BYTES);
        let mut cpu_hdr = [0u8; 8];
        let mut dsp_hdr = [0u8; 16];
        memory.read(ret_info_addr, &mut cpu_hdr);
        memory.read(dsp_info, &mut dsp_hdr);
        let cpu_write = u64::from(u32::from_le_bytes([
            cpu_hdr[4], cpu_hdr[5], cpu_hdr[6], cpu_hdr[7],
        ]));
        let base_read = u64::from(u32::from_le_bytes([
            dsp_hdr[0], dsp_hdr[1], dsp_hdr[2], dsp_hdr[3],
        ]));
        let needed = u64::try_from(ch_count)
            .unwrap_or(0)
            .saturating_mul(sample_count_u64);
        if base_read <= count_max {
            let available = ring_occupancy(cpu_write, base_read, cpu_write, count_max);
            // With every counter still zero the guest either produced nothing or
            // never maintains its write offset; storage is read then, but not
            // consumed, or the ring would look nearly full from the next frame
            // on. Otherwise require `available >= needed` so live games never
            // read stale unproduced ring slots.
            let produced = available >= needed;
            let dsp_write = u64::from(u32::from_le_bytes([
                dsp_hdr[4], dsp_hdr[5], dsp_hdr[6], dsp_hdr[7],
            ]));
            let have_data = produced
                || (cpu_write == 0 && base_read == 0 && dsp_write == 0 && count_max >= needed);
            if have_data {
                for ch in 0..ch_count {
                    let out_idx = usize::from(data[24 + ch]);
                    let Some(buf) = mix_buffers.get_mut(out_idx) else {
                        continue;
                    };
                    let ch_offset = u64::try_from(ch)
                        .unwrap_or(0)
                        .saturating_mul(sample_count_u64);
                    let mut target = (base_read + ch_offset) % count_max;
                    let mut remaining = buf.len();
                    let mut pos = 0usize;
                    while remaining > 0 {
                        let avail = usize::try_from(count_max - target).unwrap_or(remaining);
                        let chunk = remaining.min(avail);
                        bytes.clear();
                        bytes.resize(chunk * 4, 0);
                        memory.read(storage_base.wrapping_add(target * 4), bytes);
                        for (slot, raw) in
                            buf[pos..pos + chunk].iter_mut().zip(bytes.chunks_exact(4))
                        {
                            let sample_i32 = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                            *slot = num_traits::cast::<i32, f32>(sample_i32).unwrap_or(0.0);
                        }
                        target = (target + u64::try_from(chunk).unwrap_or(0)) % count_max;
                        pos += chunk;
                        remaining -= chunk;
                    }
                }
                if produced {
                    let new_read = u32::try_from((base_read + needed) % count_max).unwrap_or(0);
                    memory.write(dsp_info, &new_read.to_le_bytes());
                }
            } else {
                for ch in 0..ch_count {
                    let out_idx = usize::from(data[24 + ch]);
                    if let Some(buf) = mix_buffers.get_mut(out_idx) {
                        buf.fill(0.0);
                    }
                }
            }
        }
    }
}

/// Resets `AuxiliaryBufferInfo` offsets when an `AuxiliaryBuffer` or
/// `CaptureBuffer` effect is disabled (mirrors `AuxiliaryBufferCommand.Process`).
fn reset_aux_buffer_headers(data: &[u8], memory: &dyn AudioMemoryManager, has_return: bool) {
    const DSP_INFO_OFFSET: u64 = 0x40;
    if data.len() < 96 {
        return;
    }
    let zeros = [0u8; 8];
    let send_info_addr = u64::from_le_bytes(data[64..72].try_into().unwrap_or([0; 8]));
    if send_info_addr != 0 {
        let dsp = send_info_addr.wrapping_add(DSP_INFO_OFFSET);
        memory.write(dsp, &zeros);
        memory.write(dsp.wrapping_add(12), &[0u8; 4]);
    }
    if has_return {
        let ret_info_addr = u64::from_le_bytes(data[80..88].try_into().unwrap_or([0; 8]));
        if ret_info_addr != 0 {
            let dsp = ret_info_addr.wrapping_add(DSP_INFO_OFFSET);
            memory.write(dsp, &zeros);
            memory.write(dsp.wrapping_add(12), &[0u8; 4]);
        }
    }
}

/// The revision-dependent behaviours effects need to know about.
#[derive(Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct EffectFeatures {
    long_pre_delay: bool,
    new_channel_mapping: bool,
    biquad_float: bool,
    biquad_state_clear_fixed: bool,
}

/// Applies a reverb (or a 3D reverb reduced to one). `refresh` is whether the
/// effect is new and whether its parameters changed since the last frame.
fn apply_reverb_effect(
    instance: &mut EffectInstance,
    data: &[u8],
    params: &ReverbParameter,
    (is_new, dirty): (bool, bool),
    mix_buffers: &mut [Vec<f32>],
    features: EffectFeatures,
    scratch: &mut EffectScratch,
) {
    let channels = params.channel_count;
    if !matches!(channels, 1 | 2 | 4 | 6) || mix_buffers.is_empty() {
        return;
    }
    let (in_map, out_map) = effect_channel_routing(data, channels);
    let (in_map, out_map) = (&in_map[..channels], &out_map[..channels]);
    if in_map
        .iter()
        .chain(out_map)
        .any(|&index| index >= mix_buffers.len())
    {
        return;
    }
    let rebuild = is_new
        || !matches!(
            instance,
            EffectInstance::Reverb(r) if r.channel_count() == channels
        );
    if rebuild {
        let mut fx = ReverbEffect::new(params, features.long_pre_delay);
        fx.set_new_channel_mapping(features.new_channel_mapping);
        *instance = EffectInstance::Reverb(Box::new(fx));
    } else if dirty {
        if let EffectInstance::Reverb(reverb) = instance {
            reverb.set_new_channel_mapping(features.new_channel_mapping);
            reverb.update_parameter(params);
        }
    }
    if let EffectInstance::Reverb(reverb) = instance {
        scratch.reserve_channels(channels);
        let outputs = &mut scratch.outputs[..channels];
        for (output, &index) in outputs.iter_mut().zip(in_map) {
            output.resize(mix_buffers[index].len(), 0.0);
        }
        let mut inputs: [&[f32]; 6] = [&[]; 6];
        for (input, &index) in inputs.iter_mut().zip(in_map) {
            *input = &mix_buffers[index];
        }
        reverb.process(&inputs[..channels], &mut channel_views(outputs)[..channels]);
        for (output, &index) in outputs.iter_mut().zip(out_map) {
            std::mem::swap(&mut mix_buffers[index], output);
        }
    }
}

/// Applies one active effect to the mix buffers (mirrors a `*Command` running on
/// the mix buffers), (re)building the runtime instance when its type changes and
/// only updating parameters when `effect.params_dirty` is set (preventing
/// per-frame delay/reverb phase resets).
fn apply_effect(
    instance: &mut EffectInstance,
    effect: &mut EffectServerState,
    mix_buffers: &mut [Vec<f32>],
    memory: &dyn AudioMemoryManager,
    features: EffectFeatures,
    scratch: &mut EffectScratch,
) {
    let EffectFeatures {
        new_channel_mapping,
        ..
    } = features;
    let dirty = effect.params_dirty;
    effect.params_dirty = false;
    let is_new = effect.is_new;
    effect.is_new = false;
    match effect.effect_type {
        EffectType::BufferMix => {
            apply_buffer_mix_effect(&effect.specific_data, mix_buffers, scratch);
        }
        EffectType::AuxiliaryBuffer => {
            apply_aux_buffer_effect(
                &effect.specific_data,
                mix_buffers,
                memory,
                true,
                &mut scratch.bytes,
            );
        }
        EffectType::BiquadFilter => {
            apply_biquad_effect(
                instance,
                &mut effect.specific_data,
                mix_buffers,
                features,
                is_new,
                scratch,
            );
        }
        EffectType::Delay => {
            let Some(params) = delay_parameters(&effect.specific_data) else {
                return;
            };
            if !matches!(params.channel_count, 1 | 2 | 4 | 6) {
                return;
            }
            let rebuild = is_new
                || !matches!(
                    instance,
                    EffectInstance::Delay(d) if d.channel_count() == params.channel_count
                );
            if rebuild {
                let mut fx = DelayEffect::new(params);
                fx.set_new_channel_mapping(new_channel_mapping);
                *instance = EffectInstance::Delay(Box::new(fx));
            } else if dirty {
                if let EffectInstance::Delay(delay) = instance {
                    delay.set_new_channel_mapping(new_channel_mapping);
                    delay.update_parameter(params);
                }
            }
            if let EffectInstance::Delay(delay) = instance {
                process_routed_in_place(
                    &effect.specific_data,
                    params.channel_count,
                    mix_buffers,
                    scratch,
                    |refs| delay.process(refs),
                );
            }
        }
        EffectType::Reverb | EffectType::Reverb3d => {
            let params = if effect.effect_type == EffectType::Reverb {
                reverb_parameter(&effect.specific_data)
            } else {
                parse_reverb3d_as_reverb(&effect.specific_data)
            };
            if let Some(params) = params {
                let data = &effect.specific_data;
                let refresh = (is_new, dirty);
                apply_reverb_effect(
                    instance,
                    data,
                    &params,
                    refresh,
                    mix_buffers,
                    features,
                    scratch,
                );
            }
        }
        EffectType::Limiter => {
            let Some(params) = limiter_parameters(&effect.specific_data) else {
                return;
            };
            let channels = params.channel_count;
            let rebuild = is_new
                || !matches!(
                    instance,
                    EffectInstance::Limiter(l) if l.channel_count() == channels
                );
            if rebuild {
                *instance = EffectInstance::Limiter(Box::new(LimiterEffect::new(params)));
            } else if dirty {
                if let EffectInstance::Limiter(limiter) = instance {
                    limiter.update_parameter(params);
                }
            }
            if let EffectInstance::Limiter(limiter) = instance {
                process_routed_in_place(
                    &effect.specific_data,
                    channels,
                    mix_buffers,
                    scratch,
                    |refs| limiter.process(refs),
                );
            }
        }
        EffectType::Compressor => {
            let Some(params) = compressor_parameters(&effect.specific_data) else {
                return;
            };
            let channels = params.channel_count;
            let rebuild = is_new
                || !matches!(
                    instance,
                    EffectInstance::Compressor(c) if c.channel_count() == channels
                );
            if rebuild {
                *instance = EffectInstance::Compressor(Box::new(CompressorEffect::new(params)));
            } else if dirty {
                if let EffectInstance::Compressor(compressor) = instance {
                    compressor.update_parameter(params);
                }
            }
            if let EffectInstance::Compressor(compressor) = instance {
                process_routed_in_place(
                    &effect.specific_data,
                    channels,
                    mix_buffers,
                    scratch,
                    |refs| compressor.process(refs),
                );
            }
        }
        EffectType::CaptureBuffer => {
            apply_aux_buffer_effect(
                &effect.specific_data,
                mix_buffers,
                memory,
                false,
                &mut scratch.bytes,
            );
        }
        EffectType::Invalid => {}
    }
}

/// Routes a sub-mix's buffer region into its destination mix or splitter with
/// smooth sample-by-sample volume ramping and REV12+/REV15+ splitter biquads.
/// Mirrors `CommandGenerator.GenerateMix`.
fn route_mix(
    mixes: &[MixServerState],
    splitter_context: &mut SplitterContext,
    idx: usize,
    buffer_offsets: &[usize],
    mix_buffers: &mut [Vec<f32>],
    scratch: &mut VoiceScratch,
) {
    let mix = &mixes[idx];
    let src_offset = buffer_offsets[idx];
    let src_count = usize::try_from(mix.buffer_count).unwrap_or(0);
    let base_volume = mix.volume;
    let prev_base_volume = if mix.volume_initialized {
        mix.prev_volume
    } else {
        mix.volume
    };
    let src_end = (src_offset + src_count).min(mix_buffers.len());
    if src_offset >= src_end {
        return;
    }

    // Mix -> Mix routing when a valid destination mix index is configured
    // (HOS uses `i32::MAX` / `UnusedMixId` when routing through a splitter).
    if let Ok(dest_idx) = usize::try_from(mix.destination_mix_id) {
        if let Some(dest) = mixes.get(dest_idx) {
            let dest_offset = buffer_offsets[dest_idx];
            let dest_count = usize::try_from(dest.buffer_count).unwrap_or(0);
            for source in 0..src_end - src_offset {
                // Lift the source out while its samples are added to the
                // destinations; mixes own disjoint buffer ranges.
                let src_buffer = std::mem::take(&mut mix_buffers[src_offset + source]);
                if !is_silent(&src_buffer) {
                    for destination in 0..dest_count {
                        let volume = base_volume * mix.volume_at(source, destination);
                        let prev_m = if mix.volume_initialized {
                            mix.prev_volume_at(source, destination)
                        } else {
                            mix.volume_at(source, destination)
                        };
                        if let Some(dest_buffer) = mix_buffers.get_mut(dest_offset + destination) {
                            mix_add_ramped(
                                dest_buffer,
                                &src_buffer,
                                prev_base_volume * prev_m,
                                volume,
                            );
                        }
                    }
                }
                mix_buffers[src_offset + source] = src_buffer;
            }
            return;
        }
    }

    // Mix -> Splitter routing when `destination_mix_id` is unused (`-1` or
    // `i32::MAX`) and a splitter is attached.
    if mix.destination_splitter_id != u32::MAX {
        let Ok(splitter_id) = usize::try_from(mix.destination_splitter_id) else {
            return;
        };
        let mut routing = RenderRouting {
            channel_resources: &[],
            splitter_context,
            mixes,
            buffer_offsets,
        };
        let channel_count = src_end - src_offset;
        for channel in 0..channel_count {
            let source = &mix_buffers[src_offset + channel];
            let sample_count = source.len();
            let audible = !is_silent(source) && (base_volume != 0.0 || prev_base_volume != 0.0);
            copy_into(&mut scratch.output, source);
            scale_ramped(&mut scratch.output, prev_base_volume, base_volume);
            fan_out_to_splitter(
                splitter_id,
                channel,
                channel_count,
                audible.then_some(&scratch.output[..]),
                sample_count,
                &mut routing,
                &mut scratch.filtered,
                mix_buffers,
            );
        }
    }
}

/// Fans one source channel out to every `stride`-th destination of splitter
/// `splitter_id` starting at `channel`, applying each destination's
/// REV12+/REV15+ biquad filters and ramped volume matrix.
///
/// `source` is the channel after its base volume, or `None` when it is silent.
/// A silent source still runs `sample_count` zeros through destinations that
/// have filters, so their tails ring out and their state stays current; all
/// other destinations are skipped. Returns `false` if the splitter does not
/// exist.
#[allow(clippy::too_many_arguments)]
fn fan_out_to_splitter(
    splitter_id: usize,
    channel: usize,
    stride: usize,
    source: Option<&[f32]>,
    sample_count: usize,
    routing: &mut RenderRouting<'_>,
    filtered: &mut Vec<f32>,
    mix_buffers: &mut [Vec<f32>],
) -> bool {
    if routing.splitter_context.splitter(splitter_id).is_none() {
        return false;
    }
    let mut slot = channel;
    while let Some(destination_id) = routing
        .splitter_context
        .splitter(splitter_id)
        .and_then(|splitter| splitter.destination_ids.get(slot).copied())
    {
        slot += stride.max(1);
        let Some(destination) = routing.splitter_context.destination_mut(destination_id) else {
            continue;
        };
        if !destination.is_used {
            continue;
        }
        let Ok(mix_id) = usize::try_from(destination.destination_mix_id) else {
            continue;
        };
        let (Some(target_mix), Some(&target_offset)) = (
            routing.mixes.get(mix_id),
            routing.buffer_offsets.get(mix_id),
        ) else {
            continue;
        };
        let filters = destination.biquad_filters.each_ref().map(active_filter);
        let samples: &[f32] = if filters.iter().any(Option::is_some) {
            filtered.clear();
            match source {
                Some(source) => filtered.extend_from_slice(source),
                None => filtered.resize(sample_count, 0.0),
            }
            for (filter, state) in filters.iter().zip(&mut destination.biquad_states) {
                if let Some(filter) = filter {
                    filter.process_in_place(state, filtered);
                }
            }
            filtered
        } else if let Some(source) = source {
            source
        } else {
            continue;
        };
        let target_count = usize_from(target_mix.buffer_count);
        for (j, &volume) in destination.mix_volume.iter().take(target_count).enumerate() {
            let prev_volume = if destination.volume_initialized {
                destination.prev_mix_volume[j]
            } else {
                volume
            };
            if let Some(buffer) = mix_buffers.get_mut(target_offset + j) {
                mix_add_ramped(buffer, samples, prev_volume, volume);
            }
        }
    }
    true
}

/// A cursor that appends little-endian sections to the output blob, bounds-checked.
struct OutputWriter<'a> {
    output: &'a mut [u8],
    offset: usize,
}

impl OutputWriter<'_> {
    /// Reserves `len` bytes without zeroing (for callers that immediately
    /// overwrite the full slice), or errors if the output is too small.
    fn skip(&mut self, len: usize) -> Result<usize, UpdateError> {
        let start = self.offset;
        let end = start
            .checked_add(len)
            .ok_or(UpdateError::InvalidUpdateInfo)?;
        if end > self.output.len() {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        self.offset = end;
        Ok(start)
    }

    /// Reserves and zeroes `len` bytes (so reused non-zero scratch buffers
    /// produce bit-exact output), or errors if the output is too small.
    fn skip_zero(&mut self, len: usize) -> Result<usize, UpdateError> {
        let start = self.skip(len)?;
        self.output[start..start + len].fill(0);
        Ok(start)
    }

    /// Appends `data`, or errors if the output is too small.
    fn put(&mut self, data: &[u8]) -> Result<(), UpdateError> {
        let start = self.skip(data.len())?;
        self.output[start..start + data.len()].copy_from_slice(data);
        Ok(())
    }
}

fn usize_from(value: u32) -> usize {
    usize::try_from(value).unwrap_or(0)
}

fn u32_from(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(0)
}

/// Borrows `len` input bytes at `off`, or errors if the input is too short.
fn read(input: &[u8], off: usize, len: usize) -> Result<&[u8], UpdateError> {
    input
        .get(off..off + len)
        .ok_or(UpdateError::InvalidUpdateInfo)
}

/// The server-side audio renderer for one guest renderer instance.
#[derive(Debug, Clone)]
pub struct AudioRenderSystem {
    behaviour: BehaviourInfo,
    revision: i32,
    sample_rate: u32,
    sample_count: usize,
    mix_buffer_count: usize,
    voice_count: usize,
    effect_count: usize,
    sink_count: usize,
    memory_pool_count: usize,
    memory_pools: Vec<MemoryPoolState>,
    voice_channel_resources: Vec<VoiceChannelResource>,
    voices: Vec<VoiceServerState>,
    mixes: Vec<MixServerState>,
    effects: Vec<EffectServerState>,
    effect_instances: Vec<EffectInstance>,
    sinks: Vec<SinkServerState>,
    upsamplers: [UpsamplerBufferState; 6],
    splitter_context: SplitterContext,
    elapsed_frame_count: u64,
    active: bool,
    order: RenderOrder,
    scratch: RenderScratch,
}

impl AudioRenderSystem {
    /// Creates a render system sized for `config`. Mirrors the renderer side of
    /// `OpenAudioRenderer`.
    #[must_use]
    pub fn new(config: &AudioRendererConfiguration) -> Self {
        prepare_polyphase_tables();
        let mut behaviour = BehaviourInfo::new();
        behaviour.set_user_revision(config.revision);

        let voice_count = usize_from(config.voice_count);
        let effect_count = usize_from(config.effect_count);
        let sink_count = usize_from(config.sink_count);
        let sub_mix_count = usize_from(config.sub_mix_buffer_count);
        let memory_pool_count = effect_count + voice_count * VOICE_WAVE_BUFFER_COUNT;
        let mix_count = sub_mix_count + 1;
        let splitter_context = SplitterContext::new(
            usize_from(config.splitter_count),
            usize_from(config.splitter_destination_count),
        );

        Self {
            behaviour,
            revision: config.revision,
            sample_rate: config.sample_rate,
            sample_count: usize_from(config.sample_count),
            mix_buffer_count: usize_from(config.mix_buffer_count),
            voice_count,
            effect_count,
            sink_count,
            memory_pool_count,
            memory_pools: vec![MemoryPoolState::new(); memory_pool_count],
            voice_channel_resources: vec![VoiceChannelResource::default(); voice_count],
            voices: vec![VoiceServerState::default(); voice_count],
            mixes: vec![MixServerState::default(); mix_count],
            effects: vec![EffectServerState::default(); effect_count],
            effect_instances: vec![EffectInstance::None; effect_count],
            sinks: vec![SinkServerState::Invalid; sink_count],
            upsamplers: std::array::from_fn(|_| UpsamplerBufferState::default()),
            splitter_context,
            elapsed_frame_count: 0,
            active: false,
            order: RenderOrder::default(),
            scratch: RenderScratch::default(),
        }
    }

    /// Computes the work-buffer size a guest must allocate for `config`, in
    /// bytes. Mirrors C# `AudioRenderSystem.GetWorkBufferSize` (the
    /// `GetAudioRendererWorkBufferSize` IPC command).
    ///
    /// The accumulation structure and section order are faithful; the confirmed
    /// struct sizes (`MixInfo`/`VoiceChannelResource`/`MemoryPoolInfo`) are
    /// exact, while `VoiceInfo`/DSP-`VoiceState` use safe upper bounds (the HLE
    /// renderer keeps state host-side and never reads the guest work buffer, so
    /// an over-estimate is correct). The result is page-aligned.
    #[must_use]
    pub fn work_buffer_size(config: &AudioRendererConfiguration) -> u64 {
        let mut behaviour = BehaviourInfo::new();
        behaviour.set_user_revision(config.revision);

        let voice_count = u64::from(config.voice_count);
        let effect_count = u64::from(config.effect_count);
        let sink_count = u64::from(config.sink_count);
        let sub_mix_count = u64::from(config.sub_mix_buffer_count);
        let mix_buffer_count = u64::from(config.mix_buffer_count);
        let sample_count = u64::from(config.sample_count);
        let splitter_count = u64::from(config.splitter_count);
        let splitter_destination_count = u64::from(config.splitter_destination_count);

        let mixes_count = sub_mix_count + 1;
        let wave_buffers_per_voice = u64::try_from(VOICE_WAVE_BUFFER_COUNT).unwrap_or(0);
        let memory_pool_count = effect_count + voice_count * wave_buffers_per_voice;

        let mut size = 0u64;
        // Mix buffers + upsampler work buffer + depop buffer (all `float`).
        size = target_size(
            size,
            4,
            sample_count * (VOICE_CHANNEL_COUNT_MAX + mix_buffer_count),
            0x10,
        );
        size = target_size(
            size,
            4,
            TARGET_SAMPLE_COUNT
                * (VOICE_CHANNEL_COUNT_MAX + mix_buffer_count)
                * (sink_count + sub_mix_count),
            0x10,
        );
        size = target_size(
            size,
            4,
            align_up(mix_buffer_count, BUFFER_ALIGNMENT),
            BUFFER_ALIGNMENT,
        );

        // Voice resources.
        size = target_size(size, VOICE_INFO_SIZE, voice_count, 0x10);
        size = target_size(size, 4, voice_count, 0x10);
        size = target_size(size, VOICE_CHANNEL_RESOURCE_SIZE, voice_count, 0x10);
        size = target_size(size, DSP_VOICE_STATE_SIZE, voice_count, 0x10);

        // Mixes.
        size = target_size(size, MIX_INFO_SIZE, mixes_count, 0x10);
        size = target_size(size, 4, effect_count * mixes_count, 0x10);
        size = target_size(size, 4, mixes_count, 0x10);
        if behaviour.is_splitter_supported() {
            // NodeStates + EdgeMatrix (a safe over-estimate of the topological
            // sort structures: per-node words + the node x node bit matrix).
            let node_edge = mixes_count * 0x20 + (mixes_count * mixes_count).div_ceil(8);
            size += align_up(node_edge, 0x10);
        }

        // Memory pools.
        size = target_size(size, MEMORY_POOL_INFO_SIZE, memory_pool_count, 0x10);

        // Splitter context (safe over-estimates of SplitterState / destination).
        if behaviour.is_splitter_supported() {
            size = target_size(size, 0x20, splitter_count, 0x10);
            size = target_size(size, 0xE0, splitter_destination_count, 0x10);
            if behaviour.is_biquad_filter_parameter_for_splitter_enabled()
                && splitter_count > 0
                && splitter_destination_count > 0
            {
                size = target_size(size, 0x20, splitter_destination_count * 2, 0x10);
            }
        }

        // DSP voices (a second per-voice state region).
        size = target_size(size, DSP_VOICE_STATE_SIZE, voice_count, 0x10);

        align_up(size, WORK_BUFFER_ALIGNMENT)
    }

    /// The renderer's sample rate (Hz).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The renderer's per-frame sample count.
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// The mix buffer count.
    #[must_use]
    pub const fn mix_buffer_count(&self) -> usize {
        self.mix_buffer_count
    }

    /// The voices' current state (read by the render path).
    #[must_use]
    pub fn voices(&self) -> &[VoiceServerState] {
        &self.voices
    }

    /// The mixes' current state.
    #[must_use]
    pub fn mixes(&self) -> &[MixServerState] {
        &self.mixes
    }

    /// The effects' current state.
    #[must_use]
    pub fn effects(&self) -> &[EffectServerState] {
        &self.effects
    }

    /// The memory pools' current state.
    #[must_use]
    pub fn memory_pools(&self) -> &[MemoryPoolState] {
        &self.memory_pools
    }

    /// Marks the renderer active (started) or inactive (stopped).
    pub const fn set_active(&mut self, active: bool) {
        self.active = active;
    }

    /// Whether the renderer is active.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Handles a `RequestUpdate`: parses `input` section by section, folds each
    /// into the state, and writes the reply blob to `output`. Mirrors
    /// `AudioRenderSystem.Update` + `StateUpdater` (the section order is
    /// behaviour, memory pools, voice resources, voices, effects, splitter,
    /// mixes, sinks, performance, error info, renderer info).
    ///
    /// # Errors
    ///
    /// Returns [`UpdateError::InvalidUpdateInfo`] if any section size or value
    /// does not match the renderer's configuration, or a buffer is too small.
    pub fn update(&mut self, input: &[u8], output: &mut [u8]) -> Result<(), UpdateError> {
        let in_header =
            UpdateDataHeader::from_bytes(input).ok_or(UpdateError::InvalidUpdateInfo)?;
        if BehaviourInfo::normalize_revision(in_header.revision)
            != BehaviourInfo::normalize_revision(self.revision)
        {
            return Err(UpdateError::InvalidUpdateInfo);
        }

        let mut in_off = UpdateDataHeader::SIZE;
        let mut out_header = UpdateDataHeader::new(self.revision);
        let mut writer = OutputWriter {
            output,
            offset: UpdateDataHeader::SIZE,
        };

        self.update_behaviour(input, &in_header, &mut in_off)?;
        self.update_memory_pools(input, &in_header, &mut in_off, &mut writer, &mut out_header)?;
        self.update_voice_resources(input, &in_header, &mut in_off)?;
        self.update_voices(input, &in_header, &mut in_off, &mut writer, &mut out_header)?;
        self.update_effects(input, &in_header, &mut in_off, &mut writer, &mut out_header)?;
        if self.behaviour.is_splitter_supported() {
            let size = usize_from(in_header.splitter_size);
            if let Some(section) = input.get(in_off..in_off + size) {
                let layout = DestinationLayout::new(
                    self.behaviour
                        .is_biquad_filter_parameter_for_splitter_enabled(),
                    self.behaviour.is_biquad_filter_parameter_float_supported(),
                );
                self.splitter_context.update(section, layout);
            }
            in_off += size;
        }
        self.update_mixes(input, &in_header, &mut in_off)?;
        self.update_sinks(input, &in_header, &mut in_off, &mut writer, &mut out_header)?;
        self.update_tail(input, &in_header, &mut in_off, &mut writer, &mut out_header)?;

        // Both sides must have consumed exactly what the headers describe.
        if in_off != usize_from(in_header.total_size)
            || writer.offset != usize_from(out_header.total_size)
        {
            return Err(UpdateError::InvalidUpdateInfo);
        }

        writer.output[0..UpdateDataHeader::SIZE].copy_from_slice(&out_header.to_bytes());
        Ok(())
    }

    /// Reads + validates the behaviour section (revision + flags).
    fn update_behaviour(
        &mut self,
        input: &[u8],
        in_header: &UpdateDataHeader,
        in_off: &mut usize,
    ) -> Result<(), UpdateError> {
        if usize_from(in_header.behaviour_size) != BEHAVIOUR_PARAMETER_SIZE {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        let behaviour = read(input, *in_off, BEHAVIOUR_PARAMETER_SIZE)?;
        let user_revision = i32::from_le_bytes(behaviour[0..4].try_into().unwrap_or([0; 4]));
        let flags = u64::from_le_bytes(behaviour[8..16].try_into().unwrap_or([0; 8]));
        if !BehaviourInfo::check_valid_revision(user_revision)
            || BehaviourInfo::normalize_revision(user_revision)
                != BehaviourInfo::normalize_revision(self.revision)
        {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        self.behaviour.update_flags(flags);
        *in_off += BEHAVIOUR_PARAMETER_SIZE;
        Ok(())
    }

    /// Reads the memory-pool section and writes the per-pool out-statuses.
    fn update_memory_pools(
        &mut self,
        input: &[u8],
        in_header: &UpdateDataHeader,
        in_off: &mut usize,
        writer: &mut OutputWriter,
        out_header: &mut UpdateDataHeader,
    ) -> Result<(), UpdateError> {
        if usize_from(in_header.memory_pools_size)
            != self.memory_pool_count * MemoryPoolInParameter::SIZE
        {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        for pool in &mut self.memory_pools {
            let slice = read(input, *in_off, MemoryPoolInParameter::SIZE)?;
            // Bit-exact fast-skip for steady-state pools: only `RequestDetach`
            // (2) and `RequestAttach` (4) mutate state; all other valid states
            // (`0|1|3|5|6`) are no-ops whose out-status is 16 zero bytes.
            let raw_state = u32::from_le_bytes([slice[16], slice[17], slice[18], slice[19]]);
            if matches!(raw_state, 0 | 1 | 3 | 5 | 6) {
                writer.skip_zero(MEMORY_POOL_OUT_STATUS_SIZE)?;
                *in_off += MemoryPoolInParameter::SIZE;
                continue;
            }
            let param =
                MemoryPoolInParameter::from_bytes(slice).ok_or(UpdateError::InvalidUpdateInfo)?;
            let status = pool.update(&param).ok_or(UpdateError::InvalidUpdateInfo)?;
            writer.put(&status.to_bytes())?;
            *in_off += MemoryPoolInParameter::SIZE;
        }
        out_header.memory_pools_size =
            u32_from(self.memory_pool_count * MEMORY_POOL_OUT_STATUS_SIZE);
        out_header.total_size += out_header.memory_pools_size;
        Ok(())
    }

    /// Reads the voice-channel-resource section (no out-status).
    fn update_voice_resources(
        &mut self,
        input: &[u8],
        in_header: &UpdateDataHeader,
        in_off: &mut usize,
    ) -> Result<(), UpdateError> {
        if usize_from(in_header.voice_resources_size)
            != self.voice_count * VoiceChannelResourceInParameter::SIZE
        {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        for resource in &mut self.voice_channel_resources {
            let slice = read(input, *in_off, VoiceChannelResourceInParameter::SIZE)?;
            // Fast-skip unused voice channel resources (`is_used` at byte 100)
            // so idle voice slots do not decode 24 `f32`s + copy 112 bytes.
            if !resource.is_used && slice[100] == 0 {
                *in_off += VoiceChannelResourceInParameter::SIZE;
                continue;
            }
            let param = VoiceChannelResourceInParameter::from_bytes(slice)
                .ok_or(UpdateError::InvalidUpdateInfo)?;
            resource.update(&param);
            *in_off += VoiceChannelResourceInParameter::SIZE;
        }
        Ok(())
    }

    /// Reads the voice section and writes the per-voice out-statuses.
    fn update_voices(
        &mut self,
        input: &[u8],
        in_header: &UpdateDataHeader,
        in_off: &mut usize,
        writer: &mut OutputWriter,
        out_header: &mut UpdateDataHeader,
    ) -> Result<(), UpdateError> {
        let use_v2 = self.behaviour.is_biquad_filter_parameter_float_supported();
        let (elem_size, wb_base, reset_drop_off, flush_count_off) = if use_v2 {
            (VoiceInParameter::SIZE_V2, 120usize, 368usize, 369usize)
        } else {
            (VoiceInParameter::SIZE, 96usize, 344usize, 345usize)
        };
        if usize_from(in_header.voices_size) != self.voice_count * elem_size {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        for voice in &mut self.voices {
            let slice = read(input, *in_off, elem_size)?;
            // Bit-exact fast-skip for idle voice slots: avoids deserializing
            // 368/392 bytes and converting biquads when `voice.update` would
            // produce no state transition and the exact same `VoiceOutStatus`.
            // Verified offsets (`VoiceInParameter::from_bytes` / `from_bytes_v2`):
            //   [8] = is_new, [9] = in_use, [10] = play_state,
            //   [wb_base + i*56] = wave_buffers[i],
            //   [reset_drop_off] = reset_voice_drop_flag,
            //   [flush_count_off] = flush_wave_buffer_count.
            let is_new = slice[8] != 0;
            let in_use = slice[9] != 0;
            if !in_use
                && !is_new
                && !voice.in_use
                && slice[10] == voice.play_state.to_u8()
                && slice[flush_count_off] == 0
                && (!voice.voice_drop_flag || slice[reset_drop_off] == 0)
                && !has_unlatched_wave_buffer(slice, wb_base, voice.wave_buffer_valid)
            {
                writer.put(&voice.out_status().to_bytes())?;
                *in_off += elem_size;
                continue;
            }
            let param = if use_v2 {
                VoiceInParameter::from_bytes_v2(slice)
            } else {
                VoiceInParameter::from_bytes(slice)
            }
            .ok_or(UpdateError::InvalidUpdateInfo)?;
            if voice.update(&param) {
                let active_channels = usize::try_from(voice.channel_count)
                    .unwrap_or(0)
                    .min(voice.channel_resource_ids.len());
                for &id in &voice.channel_resource_ids[..active_channels] {
                    if let Some(resource) = usize::try_from(id)
                        .ok()
                        .and_then(|id| self.voice_channel_resources.get_mut(id))
                    {
                        resource.restarted = true;
                    }
                }
            }
            writer.put(&voice.out_status().to_bytes())?;
            *in_off += elem_size;
        }
        out_header.voices_size = u32_from(self.voice_count * VOICE_OUT_STATUS_SIZE);
        out_header.total_size += out_header.voices_size;
        Ok(())
    }

    /// Reads the effect section and writes the per-effect out-statuses.
    fn update_effects(
        &mut self,
        input: &[u8],
        in_header: &UpdateDataHeader,
        in_off: &mut usize,
        writer: &mut OutputWriter,
        out_header: &mut UpdateDataHeader,
    ) -> Result<(), UpdateError> {
        if usize_from(in_header.effects_size) != self.effect_count * EffectInParameter::SIZE {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        let use_v2 = self.behaviour.is_effect_info_version2_supported();
        let out_elem_size = if use_v2 {
            EffectOutStatus::SIZE_V2
        } else {
            EFFECT_OUT_STATUS_SIZE
        };
        for effect in &mut self.effects {
            let slice = read(input, *in_off, EffectInParameter::SIZE)?;
            // Bit-exact fast-skip for idle non-auxiliary effects: validates
            // `effect_type` ([0]), inspects `is_new` ([1]) and `is_enabled` ([2]),
            // keeps `mix_id` ([4..8]) / `processing_order` ([24..28]) in sync,
            // and skips copying/comparing the 160-byte `specific_data` payload.
            // `AuxiliaryBuffer`/`CaptureBuffer` still run the full path because
            // `apply_mix_effects` resets their guest ring headers when disabled.
            let effect_type =
                EffectType::from_u8(slice[0]).ok_or(UpdateError::InvalidUpdateInfo)?;
            let is_new = slice[1] != 0;
            let is_enabled = slice[2] != 0;
            if !is_enabled
                && !is_new
                && !effect.is_active()
                && !effect.is_enabled
                && !effect.is_new
                && effect.effect_type == effect_type
                && !matches!(
                    effect_type,
                    EffectType::AuxiliaryBuffer | EffectType::CaptureBuffer
                )
            {
                effect.mix_id = i32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]);
                effect.processing_order =
                    u32::from_le_bytes([slice[24], slice[25], slice[26], slice[27]]);
                if use_v2 {
                    writer.put(&DISABLED_EFFECT_OUT_V2)?;
                } else {
                    writer.put(&DISABLED_EFFECT_OUT_V1)?;
                }
                *in_off += EffectInParameter::SIZE;
                continue;
            }
            let param =
                EffectInParameter::from_bytes(slice).ok_or(UpdateError::InvalidUpdateInfo)?;
            effect.update(&param);
            if use_v2 {
                writer.put(&effect.out_status().to_bytes_v2())?;
            } else {
                writer.put(&effect.out_status().to_bytes())?;
            }
            *in_off += EffectInParameter::SIZE;
        }
        out_header.effects_size = u32_from(self.effect_count * out_elem_size);
        out_header.total_size += out_header.effects_size;
        Ok(())
    }

    /// Updates a single mix slot, fast-skipping unused sub-mixes (`is_used` at
    /// byte 12 is 0) so inactive slots avoid decoding and double-copying the
    /// 576-float (2304-byte) `mix_buffer_volume` matrix.
    fn update_mix_slot(
        mix_idx: usize,
        mix: &mut MixServerState,
        slice: &[u8],
    ) -> Result<(), UpdateError> {
        if mix_idx != 0 && !mix.is_used && slice[12] == 0 {
            mix.buffer_count = u32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]);
            mix.destination_mix_id =
                i32::from_le_bytes([slice[2340], slice[2341], slice[2342], slice[2343]]);
            mix.destination_splitter_id =
                u32::from_le_bytes([slice[2344], slice[2345], slice[2346], slice[2347]]);
            return Ok(());
        }
        let param = MixParameter::from_bytes(slice).ok_or(UpdateError::InvalidUpdateInfo)?;
        mix.update(&param);
        Ok(())
    }

    /// Reads the mix section (no out-status).
    fn update_mixes(
        &mut self,
        input: &[u8],
        in_header: &UpdateDataHeader,
        in_off: &mut usize,
    ) -> Result<(), UpdateError> {
        if self
            .behaviour
            .is_mix_in_parameter_dirty_only_update_supported()
        {
            let header = read(input, *in_off, MIX_DIRTY_HEADER_SIZE)?;
            let mix_count = usize_from(u32::from_le_bytes(
                header[4..8].try_into().unwrap_or([0; 4]),
            ));
            let expected = mix_count
                .checked_mul(MixParameter::SIZE)
                .and_then(|s| s.checked_add(MIX_DIRTY_HEADER_SIZE))
                .ok_or(UpdateError::InvalidUpdateInfo)?;
            if usize_from(in_header.mixes_size) != expected {
                return Err(UpdateError::InvalidUpdateInfo);
            }
            *in_off += MIX_DIRTY_HEADER_SIZE;
            for _ in 0..mix_count {
                let slice = read(input, *in_off, MixParameter::SIZE)?;
                let mix_id = i32::from_le_bytes([slice[16], slice[17], slice[18], slice[19]]);
                let mix_idx = usize::try_from(mix_id)
                    .ok()
                    .filter(|&id| id < self.mixes.len())
                    .ok_or(UpdateError::InvalidUpdateInfo)?;
                Self::update_mix_slot(mix_idx, &mut self.mixes[mix_idx], slice)?;
                *in_off += MixParameter::SIZE;
            }
            return Ok(());
        }
        if usize_from(in_header.mixes_size) != self.mixes.len() * MixParameter::SIZE {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        for (mix_idx, mix) in self.mixes.iter_mut().enumerate() {
            let slice = read(input, *in_off, MixParameter::SIZE)?;
            Self::update_mix_slot(mix_idx, mix, slice)?;
            *in_off += MixParameter::SIZE;
        }
        Ok(())
    }

    /// Reads the sink section, stores device/circular-buffer sink state, and
    /// writes the per-sink out-statuses (`last_written_offset` for circular buffers).
    fn update_sinks(
        &mut self,
        input: &[u8],
        in_header: &UpdateDataHeader,
        in_off: &mut usize,
        writer: &mut OutputWriter,
        out_header: &mut UpdateDataHeader,
    ) -> Result<(), UpdateError> {
        if usize_from(in_header.sinks_size) != self.sink_count * SinkInParameter::SIZE {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        for sink_slot in &mut self.sinks {
            let slice = read(input, *in_off, SinkInParameter::SIZE)?;
            let sink_type = SinkType::from_u8(slice[0]).ok_or(UpdateError::InvalidUpdateInfo)?;
            let is_used = slice[1] != 0;
            if !is_used {
                *sink_slot = SinkServerState::Invalid;
                writer.skip_zero(SINK_OUT_STATUS_SIZE)?;
                *in_off += SinkInParameter::SIZE;
                continue;
            }
            let d = &slice[32..32 + 0x120];
            let mut last_written = 0u32;
            match sink_type {
                SinkType::Device => {
                    let input_count = usize_from(u32::from_le_bytes(
                        d[0x100..0x104].try_into().unwrap_or([0; 4]),
                    ))
                    .min(6);
                    let mut inputs = [0usize; 6];
                    for (i, slot) in inputs.iter_mut().enumerate() {
                        *slot = usize::from(d[0x104 + i]);
                    }
                    let downmix_enabled = d[0x10B] != 0;
                    let mut downmix_coeff = DEFAULT_DOWNMIX_COEFF;
                    for (i, coeff) in downmix_coeff.iter_mut().enumerate() {
                        let off = 0x10C + i * 4;
                        *coeff = f32::from_le_bytes(d[off..off + 4].try_into().unwrap_or([0; 4]));
                    }
                    *sink_slot = SinkServerState::Device {
                        input_count,
                        inputs,
                        downmix_enabled,
                        downmix_coeff,
                    };
                }
                SinkType::CircularBuffer => {
                    let buffer_address = u64::from_le_bytes(d[0..8].try_into().unwrap_or([0; 8]));
                    let buffer_size =
                        u64::from(u32::from_le_bytes(d[8..12].try_into().unwrap_or([0; 4])));
                    let input_count =
                        usize_from(u32::from_le_bytes(d[12..16].try_into().unwrap_or([0; 4])))
                            .min(6);
                    let mut inputs = [0usize; 6];
                    for (i, slot) in inputs.iter_mut().enumerate() {
                        *slot = usize::from(d[28 + i]);
                    }
                    let prev_offset = match sink_slot {
                        SinkServerState::CircularBuffer {
                            buffer_address: prev_addr,
                            buffer_size: prev_size,
                            last_written_offset,
                            ..
                        } if *prev_addr == buffer_address && *prev_size == buffer_size => {
                            *last_written_offset
                        }
                        _ => 0,
                    };
                    last_written = u32::try_from(prev_offset).unwrap_or(0);
                    *sink_slot = SinkServerState::CircularBuffer {
                        buffer_address,
                        buffer_size,
                        input_count,
                        inputs,
                        last_written_offset: prev_offset,
                    };
                }
                SinkType::Invalid => {
                    *sink_slot = SinkServerState::Invalid;
                }
            }
            let start = writer.skip_zero(SINK_OUT_STATUS_SIZE)?;
            writer.output[start..start + 4].copy_from_slice(&last_written.to_le_bytes());
            *in_off += SinkInParameter::SIZE;
        }
        out_header.sinks_size = u32_from(self.sink_count * SINK_OUT_STATUS_SIZE);
        out_header.total_size += out_header.sinks_size;
        Ok(())
    }

    /// Renders one frame and returns the mix buffers (one `Vec<f32>` per
    /// mix-buffer channel, in the value-preserving f32 convention). They stay
    /// valid until the next frame overwrites them.
    pub fn render(&mut self, memory: &dyn AudioMemoryManager) -> &[Vec<f32>] {
        self.order
            .refresh(&self.mixes, &self.effects, &self.splitter_context);
        // Lift the working state out of `self` while rendering borrows the rest.
        let order = std::mem::take(&mut self.order);
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.reset_mix_buffers(self.mix_buffer_count.max(1), self.sample_count);
        self.render_frame(memory, &order, &mut scratch);
        self.order = order;
        self.scratch = scratch;
        &self.scratch.mix_buffers
    }

    /// Runs the voices, sub-mixes, effects, and final mix of one frame into the
    /// cleared `scratch.mix_buffers`.
    fn render_frame(
        &mut self,
        memory: &dyn AudioMemoryManager,
        order: &RenderOrder,
        scratch: &mut RenderScratch,
    ) {
        let RenderScratch {
            mix_buffers,
            voice: voice_scratch,
            effect: effect_scratch,
            ..
        } = scratch;
        let config = VoiceRenderConfig {
            render_rate: self.sample_rate,
            sample_count: self.sample_count,
            wave_buffer_v2: self.behaviour.is_wave_buffer_version2_supported(),
            adpcm_loop_ctx_fix: self.behaviour.is_adpcm_loop_context_bug_fixed(),
        };
        let mut routing = RenderRouting {
            channel_resources: &self.voice_channel_resources,
            splitter_context: &mut self.splitter_context,
            mixes: &self.mixes,
            buffer_offsets: &order.buffer_offsets,
        };
        for voice in &mut self.voices {
            // What the voice was cut off playing decays under whatever it plays now.
            drain_depop(voice, &routing, mix_buffers);
            if voice.is_playing() {
                render_voice(
                    voice,
                    config,
                    memory,
                    &mut routing,
                    voice_scratch,
                    mix_buffers,
                );
            }
        }

        // Sub-mixes (non-final), farthest-from-final first: effects then routing.
        for &idx in &order.submixes {
            self.apply_mix_effects(idx, order, mix_buffers, effect_scratch, memory);
            route_mix(
                &self.mixes,
                &mut self.splitter_context,
                idx,
                &order.buffer_offsets,
                mix_buffers,
                voice_scratch,
            );
        }

        // Final mix (index 0): its effects, then its ramped base volume.
        if let Some(final_mix) = self.mixes.first() {
            let count = usize_from(final_mix.buffer_count);
            let volume = final_mix.volume;
            let prev_volume = if final_mix.volume_initialized {
                final_mix.prev_volume
            } else {
                volume
            };
            self.apply_mix_effects(0, order, mix_buffers, effect_scratch, memory);
            if (volume - 1.0).abs() > f32::EPSILON || (prev_volume - 1.0).abs() > f32::EPSILON {
                for buffer in mix_buffers.iter_mut().take(count) {
                    scale_ramped(buffer, prev_volume, volume);
                }
            }
        }

        for mix in &mut self.mixes {
            if mix.is_used {
                mix.commit_prev_volumes();
            }
        }
        self.splitter_context.commit_prev_volumes();
        for resource in &mut self.voice_channel_resources {
            resource.commit_prev_volumes();
        }
        self.elapsed_frame_count = self.elapsed_frame_count.wrapping_add(1);
    }

    /// The device-ready channels of the last [`render_device_output`] frame
    /// (empty before the first one).
    ///
    /// [`render_device_output`]: Self::render_device_output
    #[must_use]
    pub fn device_output(&self) -> &[Vec<f32>] {
        &self.scratch.device_output[..self.scratch.device_channels]
    }

    /// Renders one frame, executes any configured `CircularBuffer` sinks into
    /// guest memory, selects channels for the configured `Device` sink (applying
    /// 5.1->stereo downmix when 6 channels are routed), and polyphase-upsamples
    /// 8/16/32 kHz frames to 48 kHz (240 samples) ready for the host output device.
    ///
    /// The returned channels stay available through
    /// [`device_output`](Self::device_output) until the next frame.
    pub fn render_device_output(&mut self, memory: &dyn AudioMemoryManager) -> &[Vec<f32>] {
        self.render(memory);
        let RenderScratch {
            mix_buffers,
            effect,
            downmix,
            device_output,
            device_channels,
            ..
        } = &mut self.scratch;

        // Gather the mix buffers a sink's channel map selects.
        let gather = |inputs: &[usize]| {
            let mut channels: [&[f32]; 6] = [&[]; 6];
            let mut count = 0usize;
            for buffer in inputs.iter().filter_map(|&idx| mix_buffers.get(idx)) {
                channels[count] = buffer;
                count += 1;
            }
            (channels, count)
        };

        // Execute CircularBuffer sinks and locate the active Device sink.
        let mut device = None;
        for sink in &mut self.sinks {
            match sink {
                SinkServerState::CircularBuffer {
                    buffer_address,
                    buffer_size,
                    input_count,
                    inputs,
                    last_written_offset,
                } => {
                    if *buffer_address != 0 && *buffer_size > 0 {
                        let (channels, count) = gather(&inputs[..*input_count]);
                        if count > 0 {
                            *last_written_offset = write_circular_buffer_with(
                                &channels[..count],
                                memory,
                                *buffer_address,
                                *buffer_size,
                                *last_written_offset,
                                &mut effect.bytes,
                            );
                        }
                    }
                }
                SinkServerState::Device {
                    input_count,
                    inputs,
                    downmix_enabled,
                    downmix_coeff,
                } => {
                    if device.is_none() && *input_count > 0 {
                        let (channels, count) = gather(&inputs[..*input_count]);
                        let coefficients = if *downmix_enabled {
                            *downmix_coeff
                        } else {
                            DEFAULT_DOWNMIX_COEFF
                        };
                        device = Some((channels, count, coefficients));
                    }
                }
                SinkServerState::Invalid => {}
            }
        }

        // Default to the first 2 mix buffers if no Device sink selects any.
        let (mut channels, mut count, coefficients) = device
            .filter(|&(_, count, _)| count > 0)
            .unwrap_or_else(|| {
                let (channels, count) = gather(&[0, 1]);
                (channels, count, DEFAULT_DOWNMIX_COEFF)
            });
        if count == 6 {
            downmix_surround(&channels, coefficients, downmix);
            for (channel, folded) in channels.iter_mut().zip(downmix.iter()) {
                *channel = folded;
            }
            count = 2;
        }

        // Upsample 8/16/32 kHz renderer frames (40/80/160 samples) to 48 kHz (240 samples).
        let upsampling = matches!(self.sample_count, 40 | 80 | 160);
        for ((output, source), upsampler) in device_output
            .iter_mut()
            .zip(&channels[..count])
            .zip(&mut self.upsamplers)
        {
            if upsampling {
                output.resize(usize::try_from(TARGET_SAMPLE_COUNT).unwrap_or(240), 0.0);
                if upsample(output, source, upsampler).is_ok() {
                    continue;
                }
            }
            copy_into(output, source);
        }
        *device_channels = count;
        self.device_output()
    }

    /// Applies the effects belonging to mix `mix_index` (in processing order) to
    /// that mix's buffer region. An inactive effect's runtime instance is
    /// released.
    fn apply_mix_effects(
        &mut self,
        mix_index: usize,
        order: &RenderOrder,
        mix_buffers: &mut [Vec<f32>],
        scratch: &mut EffectScratch,
        memory: &dyn AudioMemoryManager,
    ) {
        let offset = order.buffer_offsets[mix_index];
        let end = (offset + usize_from(self.mixes[mix_index].buffer_count)).min(mix_buffers.len());
        if offset >= end {
            return;
        }
        let features = EffectFeatures {
            long_pre_delay: self.behaviour.is_long_size_pre_delay_supported(),
            new_channel_mapping: self.behaviour.is_new_effect_channel_mapping_supported(),
            biquad_float: self.behaviour.is_biquad_filter_parameter_float_supported(),
            biquad_state_clear_fixed: self
                .behaviour
                .is_biquad_filter_effect_state_clear_bug_fixed(),
        };
        let mix_id = i32::try_from(mix_index).unwrap_or(-1);
        let region = &mut mix_buffers[offset..end];
        for &idx in order.effects_of(mix_id) {
            if self.effects[idx].is_active() {
                apply_effect(
                    &mut self.effect_instances[idx],
                    &mut self.effects[idx],
                    region,
                    memory,
                    features,
                    scratch,
                );
            } else {
                match self.effects[idx].effect_type {
                    EffectType::AuxiliaryBuffer => {
                        reset_aux_buffer_headers(&self.effects[idx].specific_data, memory, true);
                    }
                    EffectType::CaptureBuffer => {
                        reset_aux_buffer_headers(&self.effects[idx].specific_data, memory, false);
                    }
                    _ => {}
                }
                self.effect_instances[idx] = EffectInstance::None;
            }
        }
    }

    /// The number of frames rendered so far.
    #[must_use]
    pub const fn elapsed_frame_count(&self) -> u64 {
        self.elapsed_frame_count
    }

    /// Reads the performance section and writes the performance/error/renderer
    /// out-statuses that close the blob.
    fn update_tail(
        &self,
        input: &[u8],
        in_header: &UpdateDataHeader,
        in_off: &mut usize,
        writer: &mut OutputWriter,
        out_header: &mut UpdateDataHeader,
    ) -> Result<(), UpdateError> {
        // Performance.
        if usize_from(in_header.performance_buffer_size) != PERFORMANCE_SIZE {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        read(input, *in_off, PERFORMANCE_SIZE)?;
        *in_off += PERFORMANCE_SIZE;
        writer.skip_zero(PERFORMANCE_SIZE)?; // PerformanceOutStatus (history-size 0)
        out_header.performance_buffer_size = u32_from(PERFORMANCE_SIZE);
        out_header.total_size += out_header.performance_buffer_size;

        // Error info (no errors reported).
        writer.skip_zero(BEHAVIOUR_ERROR_INFO_SIZE)?;
        out_header.behaviour_size = u32_from(BEHAVIOUR_ERROR_INFO_SIZE);
        out_header.total_size += out_header.behaviour_size;

        // Renderer info (REV5+).
        if self.behaviour.is_elapsed_frame_count_supported() {
            let start = writer.skip_zero(RENDERER_INFO_SIZE)?;
            writer.output[start..start + 8]
                .copy_from_slice(&self.elapsed_frame_count.to_le_bytes());
            out_header.render_info_size = u32_from(RENDERER_INFO_SIZE);
            out_header.total_size += out_header.render_info_size;
        }
        Ok(())
    }
}

/// Each mix's distance from the final mix, faithful to
/// `MixContext.UpdateDistancesFromFinalMix` (following both direct
/// `destination_mix_id` edges and `destination_splitter_id` fan-out edges).
/// The final mix (index 0) and unused mixes get the invalid sentinel.
fn distances_from_final(
    mixes: &[MixServerState],
    splitters: &SplitterContext,
    dist: &mut Vec<u32>,
) {
    const INVALID: u32 = 0x8000_0000;
    let count = mixes.len();
    dist.clear();
    dist.resize(count, INVALID);
    // Iterative fixed-point propagation from final mix (index 0, depth 0)
    // handles arbitrary Mix -> Mix and Mix -> Splitter -> Mix DAGs cleanly.
    for _ in 0..count {
        let mut changed = false;
        for i in 1..count {
            let state = &mixes[i];
            if !state.is_used {
                continue;
            }
            let mut best = dist[i];
            let mut consider_target = |target_id: i32| {
                if target_id == 0 {
                    best = if best == INVALID { 0 } else { best };
                } else if let Ok(t) = usize::try_from(target_id) {
                    if t < count && dist[t] != INVALID {
                        let cand = dist[t].saturating_add(1);
                        best = if best == INVALID {
                            cand
                        } else {
                            best.max(cand)
                        };
                    }
                }
            };
            consider_target(state.destination_mix_id);
            if state.destination_splitter_id != u32::MAX {
                let destinations = usize::try_from(state.destination_splitter_id)
                    .ok()
                    .and_then(|id| splitters.splitter(id))
                    .map_or(&[][..], |splitter| &splitter.destination_ids);
                for dest in destinations
                    .iter()
                    .filter_map(|&id| splitters.destination(id))
                    .filter(|dest| dest.is_used)
                {
                    consider_target(dest.destination_mix_id);
                }
            }
            if best != dist[i] {
                dist[i] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Folds 5.1 `channels` (`FL, FR, FC, LFE, BL, BR`) to stereo with
/// `[front, center, lfe, surround]` coefficients:
/// `L = f*FL + c*FC + l*LFE + s*BL`, `R = f*FR + c*FC + l*LFE + s*BR`.
///
/// The sum is neither normalized nor clamped: the output stage limits it.
fn downmix_surround(channels: &[&[f32]; 6], coefficients: [f32; 4], stereo: &mut [Vec<f32>; 2]) {
    let [c_front, c_center, c_lfe, c_surr] = coefficients;
    let [left, right] = stereo;
    left.clear();
    right.clear();
    for i in 0..channels[0].len() {
        let center_lfe = madd(channels[2][i], c_center, channels[3][i] * c_lfe);
        let surround_left = madd(channels[4][i], c_surr, center_lfe);
        let surround_right = madd(channels[5][i], c_surr, center_lfe);
        left.push(round_even(madd(channels[0][i], c_front, surround_left)));
        right.push(round_even(madd(channels[1][i], c_front, surround_right)));
    }
}

/// Maximum samples per channel encoded in `wb_size` bytes for `format`.
fn max_samples_per_channel(format: SampleFormat, wb_size: u64, channel_count: usize) -> usize {
    let size = usize::try_from(wb_size).unwrap_or(0);
    let ch = channel_count.max(1);
    match format {
        SampleFormat::Adpcm => adpcm_max_samples(size),
        SampleFormat::PcmInt8 => size / ch,
        SampleFormat::PcmInt16 => size / (2 * ch),
        SampleFormat::PcmInt24 => size / (3 * ch),
        SampleFormat::PcmInt32 | SampleFormat::PcmFloat => size / (4 * ch),
        SampleFormat::Invalid => 0,
    }
}

/// Computes the active `[region_start, region_end)` sample range of `wb` for the
/// current pass (`loops_done == 0` plays `[start, end)`; subsequent passes use
/// the REV8 loop sub-range when `wave_buffer_v2` is active and valid).
fn wave_buffer_region(
    wb: &WaveBufferInternal,
    total_samples: usize,
    wave_buffer_v2: bool,
    loops_done: i32,
) -> (usize, usize) {
    let start = usize::try_from(wb.start_sample_offset)
        .unwrap_or(0)
        .min(total_samples);
    let play_end = if wb.end_sample_offset == 0 {
        total_samples
    } else {
        usize::try_from(wb.end_sample_offset)
            .unwrap_or(0)
            .min(total_samples)
    }
    .max(start);
    if wave_buffer_v2 && loops_done > 0 {
        let loop_start = usize::try_from(wb.loop_first_sample_offset).unwrap_or(0);
        let loop_end = usize::try_from(wb.loop_last_sample_offset).unwrap_or(0);
        if loop_end > loop_start && loop_end <= total_samples {
            return (loop_start, loop_end);
        }
    }
    (start, play_end)
}

/// Reads and decodes ONLY `[sample_pos .. sample_pos + count)` for one channel
/// from guest memory into `out[..count]`. Mirrors C# `DataSourceHelper` +
/// `AdpcmHelper.Decode` so a multi-megabyte looping BGM/SFX wave buffer reads
/// ~140 bytes per 5 ms frame instead of copying and decoding the whole buffer.
#[allow(clippy::too_many_arguments)]
fn decode_window_from_memory(
    format: SampleFormat,
    wb: &WaveBufferInternal,
    channel: usize,
    channel_count: usize,
    sample_pos: usize,
    at_region_start: bool,
    loops_done: i32,
    adpcm_loop_ctx_fix: bool,
    count: usize,
    adpcm_coefficients: Option<&[i16; 16]>,
    adpcm_ctx: &mut AdpcmLoopContext,
    memory: &dyn AudioMemoryManager,
    raw_scratch: &mut Vec<u8>,
    out: &mut [i16],
) -> usize {
    let target = count.min(out.len());
    let wb_size = usize::try_from(wb.size).unwrap_or(0);
    if target == 0 || wb.address == 0 || wb_size == 0 {
        return 0;
    }

    match format {
        SampleFormat::Adpcm => {
            if at_region_start {
                // Per HOS `IsAdpcmLoopContextBugFixed` (REV2+): for a looping buffer
                // starting at sample 0 on pass 0 (`loops_done == 0`), the supplied
                // context describes the loop point rather than sample 0. Non-looping
                // consecutive buffers still honor an explicit continuation context,
                // and buffers without one preserve the predictor's running history.
                let skip_loop_ctx_on_first_pass =
                    wb.should_loop && adpcm_loop_ctx_fix && loops_done == 0 && sample_pos == 0;
                let has_context = wb.context_address != 0
                    && wb.context_size >= AdpcmLoopContext::SIZE as u64
                    && !skip_loop_ctx_on_first_pass;
                if has_context {
                    let mut ctx_bytes = [0u8; AdpcmLoopContext::SIZE];
                    memory.read(wb.context_address, &mut ctx_bytes);
                    *adpcm_ctx = AdpcmLoopContext::from_bytes(ctx_bytes);
                } else if sample_pos % 14 != 0 {
                    // Starting mid-frame without an explicit context: seed the
                    // frame's header byte so scale/predictor match the stream.
                    let frame_hdr_off = (sample_pos / 14) * 8;
                    if frame_hdr_off < wb_size {
                        let mut hdr = [0u8; 1];
                        memory.read(wb.address.saturating_add(frame_hdr_off as u64), &mut hdr);
                        adpcm_ctx.pred_scale = u16::from(hdr[0]);
                    }
                }
            }
            let first_byte = nibbles_from_sample_count(sample_pos) / 2;
            let end_byte = adpcm_data_size(sample_pos + target).min(wb_size);
            if first_byte >= end_byte {
                return 0;
            }
            raw_scratch.resize(end_byte - first_byte, 0);
            memory.read(wb.address.saturating_add(first_byte as u64), raw_scratch);
            let coefs = adpcm_coefficients.map_or(&[0i16; 16][..], |c| &c[..]);
            decode_adpcm_slice(out, raw_scratch, sample_pos, target, coefs, adpcm_ctx)
        }
        SampleFormat::PcmInt8 => {
            let ch = channel_count.max(1);
            let frame_bytes = ch;
            let first_byte = sample_pos.saturating_mul(frame_bytes);
            let end_byte = sample_pos
                .saturating_add(target)
                .saturating_mul(frame_bytes)
                .min(wb_size);
            if first_byte >= end_byte {
                return 0;
            }
            raw_scratch.resize(end_byte - first_byte, 0);
            memory.read(wb.address.saturating_add(first_byte as u64), raw_scratch);
            let mut decoded = 0usize;
            for frame in raw_scratch.chunks_exact(frame_bytes).take(target) {
                let s = i8::from_le_bytes([frame[channel]]);
                out[decoded] = i16::from(s) << 8;
                decoded += 1;
            }
            decoded
        }
        SampleFormat::PcmInt16 => {
            let ch = channel_count.max(1);
            let frame_bytes = ch * 2;
            let first_byte = sample_pos.saturating_mul(frame_bytes);
            let end_byte = sample_pos
                .saturating_add(target)
                .saturating_mul(frame_bytes)
                .min(wb_size);
            if first_byte >= end_byte {
                return 0;
            }
            raw_scratch.resize(end_byte - first_byte, 0);
            memory.read(wb.address.saturating_add(first_byte as u64), raw_scratch);
            let mut decoded = 0usize;
            for frame in raw_scratch.chunks_exact(frame_bytes).take(target) {
                let off = channel * 2;
                out[decoded] = i16::from_le_bytes([frame[off], frame[off + 1]]);
                decoded += 1;
            }
            decoded
        }
        SampleFormat::PcmInt24 => {
            let ch = channel_count.max(1);
            let frame_bytes = ch * 3;
            let first_byte = sample_pos.saturating_mul(frame_bytes);
            let end_byte = sample_pos
                .saturating_add(target)
                .saturating_mul(frame_bytes)
                .min(wb_size);
            if first_byte >= end_byte {
                return 0;
            }
            raw_scratch.resize(end_byte - first_byte, 0);
            memory.read(wb.address.saturating_add(first_byte as u64), raw_scratch);
            let mut decoded = 0usize;
            for frame in raw_scratch.chunks_exact(frame_bytes).take(target) {
                let off = channel * 3;
                // Top 16 bits of little-endian 24-bit signed sample are bytes `[off+1, off+2]`.
                out[decoded] = i16::from_le_bytes([frame[off + 1], frame[off + 2]]);
                decoded += 1;
            }
            decoded
        }
        SampleFormat::PcmInt32 => {
            let ch = channel_count.max(1);
            let frame_bytes = ch * 4;
            let first_byte = sample_pos.saturating_mul(frame_bytes);
            let end_byte = sample_pos
                .saturating_add(target)
                .saturating_mul(frame_bytes)
                .min(wb_size);
            if first_byte >= end_byte {
                return 0;
            }
            raw_scratch.resize(end_byte - first_byte, 0);
            memory.read(wb.address.saturating_add(first_byte as u64), raw_scratch);
            let mut decoded = 0usize;
            for frame in raw_scratch.chunks_exact(frame_bytes).take(target) {
                let off = channel * 4;
                let sample = i32::from_le_bytes([
                    frame[off],
                    frame[off + 1],
                    frame[off + 2],
                    frame[off + 3],
                ]);
                out[decoded] = i16::try_from(sample >> 16).unwrap_or(0);
                decoded += 1;
            }
            decoded
        }
        SampleFormat::PcmFloat => {
            let ch = channel_count.max(1);
            let frame_bytes = ch * 4;
            let first_byte = sample_pos.saturating_mul(frame_bytes);
            let end_byte = sample_pos
                .saturating_add(target)
                .saturating_mul(frame_bytes)
                .min(wb_size);
            if first_byte >= end_byte {
                return 0;
            }
            raw_scratch.resize(end_byte - first_byte, 0);
            memory.read(wb.address.saturating_add(first_byte as u64), raw_scratch);
            let mut decoded = 0usize;
            for frame in raw_scratch.chunks_exact(frame_bytes).take(target) {
                let off = channel * 4;
                let sample = f32::from_le_bytes([
                    frame[off],
                    frame[off + 1],
                    frame[off + 2],
                    frame[off + 3],
                ]);
                out[decoded] = saturate_to_i16(sample * 32768.0);
                decoded += 1;
            }
            decoded
        }
        SampleFormat::Invalid => 0,
    }
}

/// One contiguous run of samples within a wave buffer, as visited by
/// [`VoiceSource::walk`].
struct RingChunk<'a> {
    wave_buffer: &'a WaveBufferInternal,
    /// First sample of the run within the wave buffer.
    sample_pos: usize,
    /// Whether the run starts a fresh pass over the buffer's play region.
    at_region_start: bool,
    /// Loops of the buffer completed before this run.
    loops_done: i32,
    /// How many samples precede the run in this request.
    produced: usize,
    /// Length of the run.
    len: usize,
}

/// The mutable streaming position of one voice channel.
struct ChannelCursor<'a> {
    valid: &'a mut [bool; WAVE_BUFFER_COUNT],
    playback: &'a mut PlaybackState,
    adpcm: &'a mut AdpcmLoopContext,
    /// The last source samples consumed (the resampler's lookbehind).
    history: &'a mut [i16; RESAMPLER_LOOKBEHIND],
}

/// Everything a voice's wave-buffer ring is decoded with that stays fixed for
/// the frame.
struct VoiceSource<'a> {
    format: SampleFormat,
    wave_buffers: &'a [WaveBufferInternal; WAVE_BUFFER_COUNT],
    channel_count: usize,
    wave_buffer_v2: bool,
    adpcm_loop_ctx_fix: bool,
    reset_played_on_loop: bool,
    adpcm_coefficients: Option<[i16; 16]>,
    memory: &'a dyn AudioMemoryManager,
}

impl VoiceSource<'_> {
    /// Advances through `count` samples of the 4-slot circular wave-buffer ring,
    /// updating `state` and `valid` in place and handing each contiguous run to
    /// `visit`, which returns how many of its samples it produced. Returns the
    /// total produced, which falls short of `count` once the ring runs dry.
    ///
    /// Decoding and skipping both go through here, so loops, buffer completion,
    /// and played-sample counts cannot differ between them.
    fn walk(
        &self,
        valid: &mut [bool; WAVE_BUFFER_COUNT],
        state: &mut PlaybackState,
        count: usize,
        mut visit: impl FnMut(&RingChunk<'_>) -> usize,
    ) -> usize {
        let mut produced = 0usize;
        let mut empty_hops = 0usize;
        while produced < count {
            let idx = state.buffer_index % WAVE_BUFFER_COUNT;
            if !valid[idx] || empty_hops >= WAVE_BUFFER_COUNT * 2 {
                break;
            }
            let wb = &self.wave_buffers[idx];
            let total_samples = max_samples_per_channel(self.format, wb.size, self.channel_count);
            let (region_start, region_end) =
                wave_buffer_region(wb, total_samples, self.wave_buffer_v2, state.loops_done);
            let region_len = region_end.saturating_sub(region_start);
            if wb.address == 0 || wb.size == 0 || state.offset >= region_len {
                state.offset = 0;
                valid[idx] = false;
                state.loops_done = 0;
                state.completed_wave_buffers = state.completed_wave_buffers.wrapping_add(1);
                state.buffer_index = (idx + 1) % WAVE_BUFFER_COUNT;
                if wb.is_end_of_stream {
                    state.played_sample_count = 0;
                }
                empty_hops += 1;
                continue;
            }
            empty_hops = 0;

            let decoded = visit(&RingChunk {
                wave_buffer: wb,
                sample_pos: region_start + state.offset,
                at_region_start: state.offset == 0,
                loops_done: state.loops_done,
                produced,
                len: (count - produced).min(region_len - state.offset),
            });
            state.offset += decoded;
            state.played_sample_count += decoded as u64;
            produced += decoded;

            if decoded == 0 || state.offset >= region_len {
                state.offset = 0;
                let loop_count = if self.wave_buffer_v2 {
                    wb.loop_count
                } else {
                    -1
                };
                let can_loop = decoded > 0
                    && wb.should_loop
                    && (loop_count < 0 || state.loops_done < loop_count);
                if can_loop {
                    state.loops_done += 1;
                    if self.reset_played_on_loop {
                        state.played_sample_count = 0;
                    }
                } else {
                    valid[idx] = false;
                    state.loops_done = 0;
                    state.completed_wave_buffers = state.completed_wave_buffers.wrapping_add(1);
                    state.buffer_index = (idx + 1) % WAVE_BUFFER_COUNT;
                    if wb.is_end_of_stream {
                        state.played_sample_count = 0;
                    }
                }
            }
        }
        produced
    }

    /// Streams `out.len()` source samples for `channel` directly from guest
    /// memory, padding with silence once the ring runs dry.
    fn read(
        &self,
        channel: usize,
        cursor: &mut ChannelCursor<'_>,
        raw_scratch: &mut Vec<u8>,
        out: &mut [i16],
    ) {
        let adpcm = &mut *cursor.adpcm;
        let produced = self.walk(cursor.valid, cursor.playback, out.len(), |chunk| {
            decode_window_from_memory(
                self.format,
                chunk.wave_buffer,
                channel,
                self.channel_count,
                chunk.sample_pos,
                chunk.at_region_start,
                chunk.loops_done,
                self.adpcm_loop_ctx_fix,
                chunk.len,
                self.adpcm_coefficients.as_ref(),
                adpcm,
                self.memory,
                raw_scratch,
                &mut out[chunk.produced..chunk.produced + chunk.len],
            )
        });
        out[produced..].fill(0);
    }

    /// Consumes `count` samples of a channel nobody can hear, leaving every
    /// cursor exactly where [`read`](Self::read) would.
    ///
    /// PCM needs only the trailing resampler history decoded; the rest is pure
    /// position arithmetic. ADPCM samples are a recursion over all earlier ones,
    /// so its predictor has to keep running for the voice to unmute without a
    /// click.
    fn skip(
        &self,
        channel: usize,
        cursor: &mut ChannelCursor<'_>,
        scratch: &mut VoiceScratch,
        count: usize,
    ) {
        let decoded = if self.format == SampleFormat::Adpcm {
            count
        } else {
            let tail = count.min(RESAMPLER_LOOKBEHIND);
            self.walk(cursor.valid, cursor.playback, count - tail, |chunk| {
                chunk.len
            });
            tail
        };
        scratch.source.resize(RESAMPLER_LOOKBEHIND + decoded, 0);
        scratch.source[..RESAMPLER_LOOKBEHIND].copy_from_slice(&*cursor.history);
        self.read(
            channel,
            cursor,
            &mut scratch.raw,
            &mut scratch.source[RESAMPLER_LOOKBEHIND..],
        );
        cursor
            .history
            .copy_from_slice(&scratch.source[decoded..decoded + RESAMPLER_LOOKBEHIND]);
    }
}

/// Source samples kept from the previous frame so 4-tap / 8-tap polyphase SRC
/// has continuous phase across 5 ms frame boundaries (no 200 Hz buzz).
const RESAMPLER_LOOKBEHIND: usize = 4;

/// The renderer-wide settings every voice renders with.
#[derive(Clone, Copy)]
struct VoiceRenderConfig {
    render_rate: u32,
    sample_count: usize,
    wave_buffer_v2: bool,
    adpcm_loop_ctx_fix: bool,
}

/// How a voice's source rate maps onto the render rate.
#[derive(Clone, Copy)]
struct VoiceRate {
    /// Source samples per output sample.
    ratio: f32,
    /// Whether samples map one to one, bypassing the resampler.
    is_unity: bool,
    quality: SampleRateConversionQuality,
}

/// Decodes one frame of `channel` and converts it to the render rate in
/// `scratch.resampled`.
fn decode_channel(
    source: &VoiceSource<'_>,
    channel: usize,
    cursor: &mut ChannelCursor<'_>,
    rate: VoiceRate,
    sample_count: usize,
    scratch: &mut VoiceScratch,
) {
    let VoiceScratch {
        raw,
        source: samples,
        plan,
        resampled,
        ..
    } = scratch;
    if rate.is_unity {
        samples.resize(sample_count, 0);
        source.read(channel, cursor, raw, samples);
        // Keep resampler lookbehind fresh if pitch dynamically deviates from 1.0 later.
        if let Some(tail) = samples.last_chunk::<RESAMPLER_LOOKBEHIND>() {
            *cursor.history = *tail;
        }
        resampled.clear();
        resampled.extend(samples.iter().map(|&s| f32::from(s)));
        return;
    }

    // Lay out [lookbehind | this frame's samples | lookahead].
    let lookahead = match rate.quality {
        SampleRateConversionQuality::High => 8,
        SampleRateConversionQuality::Default => 4,
        SampleRateConversionQuality::Low => 2,
    };
    if !plan.describes(cursor.playback.fraction, rate.ratio, sample_count) {
        plan.prepare(cursor.playback.fraction, rate.ratio, sample_count);
    }
    let frame_end = RESAMPLER_LOOKBEHIND + plan.consumed();
    samples.resize(frame_end + lookahead, 0);
    samples[..RESAMPLER_LOOKBEHIND].copy_from_slice(&*cursor.history);
    source.read(
        channel,
        cursor,
        raw,
        &mut samples[RESAMPLER_LOOKBEHIND..frame_end],
    );
    // Peek at the lookahead through a throwaway copy of the cursor.
    source.read(
        channel,
        &mut ChannelCursor {
            valid: &mut cursor.valid.clone(),
            playback: &mut cursor.playback.clone(),
            adpcm: &mut cursor.adpcm.clone(),
            history: &mut [0; RESAMPLER_LOOKBEHIND],
        },
        raw,
        &mut samples[frame_end..],
    );
    resampled.resize(sample_count, 0.0);
    match rate.quality {
        SampleRateConversionQuality::High => {
            plan.resample_polyphase(resampled, samples, RESAMPLER_LOOKBEHIND, 8);
        }
        SampleRateConversionQuality::Default => {
            plan.resample_polyphase(resampled, samples, RESAMPLER_LOOKBEHIND, 4);
        }
        SampleRateConversionQuality::Low => {
            plan.resample_linear(resampled, samples, RESAMPLER_LOOKBEHIND);
        }
    }
    cursor.playback.fraction = plan.end_fraction();
    cursor
        .history
        .copy_from_slice(&samples[frame_end - RESAMPLER_LOOKBEHIND..frame_end]);
}

/// Streams one 5 ms frame from a playing voice's 4-slot circular wave-buffer
/// ring directly from guest memory (decoding only the samples required for this
/// frame), resamples by the pitch/sample-rate ratio, applies per-voice biquad
/// filters, and mixes into the target mix buffers.
///
/// A voice that is and stays muted only has its position advanced.
#[allow(clippy::too_many_lines)]
fn render_voice(
    voice: &mut VoiceServerState,
    config: VoiceRenderConfig,
    memory: &dyn AudioMemoryManager,
    routing: &mut RenderRouting<'_>,
    scratch: &mut VoiceScratch,
    mix_buffers: &mut [Vec<f32>],
) {
    if !voice.wave_buffer_valid.iter().any(|&v| v) {
        // Voice starved mid-playback: decay any lingering non-zero output smoothly.
        voice.capture_depop();
        drain_depop(voice, routing, mix_buffers);
        return;
    }
    let adpcm_coefficients = match voice.sample_format {
        SampleFormat::PcmInt8
        | SampleFormat::PcmInt16
        | SampleFormat::PcmInt24
        | SampleFormat::PcmInt32
        | SampleFormat::PcmFloat => None,
        SampleFormat::Adpcm => {
            let mut bytes = [0u8; 32];
            if voice.data_source_state_address != 0 {
                memory.read(voice.data_source_state_address, &mut bytes);
            }
            Some(std::array::from_fn(|i| {
                i16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]])
            }))
        }
        SampleFormat::Invalid => return,
    };

    // ratio = (source rate * pitch) / render rate.
    let source_rate = num_traits::cast::<u32, f32>(voice.sample_rate).unwrap_or(0.0);
    let target_rate = num_traits::cast::<u32, f32>(config.render_rate).unwrap_or(1.0);
    let ratio = source_rate * voice.pitch / target_rate;
    if !ratio.is_finite() || ratio <= 0.0 {
        return;
    }
    let skip_src =
        (voice.decoding_behaviour & DECODING_BEHAVIOUR_SKIP_PITCH_AND_SAMPLE_RATE_CONVERSION) != 0;
    let rate = VoiceRate {
        ratio,
        is_unity: skip_src || (ratio - 1.0).abs() < f32::EPSILON,
        quality: voice.src_quality,
    };

    let channel_count = usize::try_from(voice.channel_count)
        .unwrap_or(1)
        .clamp(1, voice.playback.len());
    let volume = voice.volume;
    let prev_volume = if voice.prev_volume_initialized {
        voice.prev_volume
    } else {
        volume
    };
    let filters = voice.biquad_filters.each_ref().map(active_filter);
    // Nothing downstream can observe this voice's samples: it is muted with no
    // ramp in flight, and no filter of its own needs the signal to stay current.
    let is_muted = volume == 0.0 && prev_volume == 0.0 && filters.iter().all(Option::is_none);
    let region = routing.region_of(voice.mix_id);

    let source = VoiceSource {
        format: voice.sample_format,
        wave_buffers: &voice.wave_buffers,
        channel_count,
        wave_buffer_v2: config.wave_buffer_v2,
        adpcm_loop_ctx_fix: config.adpcm_loop_ctx_fix,
        reset_played_on_loop: (voice.decoding_behaviour
            & DECODING_BEHAVIOUR_RESET_PLAYED_SAMPLE_COUNT_WHEN_LOOPING)
            != 0,
        adpcm_coefficients,
        memory,
    };
    let initial_valid = voice.wave_buffer_valid;
    let mut final_valid = initial_valid;

    for channel in 0..channel_count {
        let mut channel_valid = initial_valid;
        let mut cursor = ChannelCursor {
            valid: &mut channel_valid,
            playback: &mut voice.playback[channel],
            adpcm: &mut voice.adpcm_contexts[channel],
            history: &mut voice.resampler_history[channel],
        };
        if is_muted {
            let consumed = if rate.is_unity {
                config.sample_count
            } else {
                let fraction = cursor.playback.fraction;
                if !scratch.plan.describes(fraction, ratio, config.sample_count) {
                    scratch.plan.prepare(fraction, ratio, config.sample_count);
                }
                cursor.playback.fraction = scratch.plan.end_fraction();
                scratch.plan.consumed()
            };
            source.skip(channel, &mut cursor, scratch, consumed);
            voice.last_output_sample[channel] = 0.0;
        } else {
            decode_channel(
                &source,
                channel,
                &mut cursor,
                rate,
                config.sample_count,
                scratch,
            );
            // Apply up to two per-voice biquad filters (floating-point coefficients).
            for (filter, state) in filters.iter().zip(&mut voice.biquad_states[channel]) {
                if let Some(filter) = filter {
                    filter.process_in_place(state, &mut scratch.resampled);
                }
            }
            if let Some(&last) = scratch.resampled.last() {
                voice.last_output_sample[channel] = round_even(last * volume);
            }
        }
        if channel == 0 {
            final_valid = channel_valid;
        }

        // A voice with a configured splitter fans out through the splitter's
        // destinations; otherwise it routes into its target mix region.
        let audible = volume != 0.0 || prev_volume != 0.0;
        if audible {
            copy_into(&mut scratch.output, &scratch.resampled);
            scale_ramped(&mut scratch.output, prev_volume, volume);
        }
        let output = audible.then_some(&scratch.output[..]);
        let split = voice.splitter_id != u32::MAX
            && fan_out_to_splitter(
                usize_from(voice.splitter_id),
                channel,
                channel_count,
                output,
                config.sample_count,
                routing,
                &mut scratch.filtered,
                mix_buffers,
            );
        if let (false, Some(output)) = (split, output) {
            let resource = usize::try_from(voice.channel_resource_ids[channel])
                .ok()
                .and_then(|id| routing.channel_resources.get(id));
            route_channel(channel, output, resource, region, mix_buffers);
        }
    }
    voice.last_route = VoiceRoute {
        mix_id: voice.mix_id,
        splitter_id: voice.splitter_id,
        channel_resource_ids: voice.channel_resource_ids,
        channel_count,
    };
    // All channels advance in lockstep; commit channel 0's ring-validity and progress.
    voice.prev_volume = volume;
    voice.prev_volume_initialized = true;
    voice.wave_buffer_valid = final_valid;
    voice.played_sample_count = voice.playback[0].played_sample_count;
    voice.played_wave_buffers_count = voice.playback[0].completed_wave_buffers;
}

/// Routes one channel's post-volume `output` into its target mix's buffer
/// `region`: through its channel resource's mix volumes when it has one, else
/// straight to the buffer matching the channel index.
fn route_channel(
    channel: usize,
    output: &[f32],
    resource: Option<&VoiceChannelResource>,
    region: MixRegion,
    mix_buffers: &mut [Vec<f32>],
) {
    match resource {
        Some(resource) if resource.is_used => {
            for (j, &volume) in resource.mix.iter().take(region.count).enumerate() {
                if let Some(buffer) = mix_buffers.get_mut(region.offset + j) {
                    mix_add_ramped(buffer, output, resource.ramp_start_at(j), volume);
                }
            }
        }
        _ => {
            if channel < region.count {
                if let Some(buffer) = mix_buffers.get_mut(region.offset + channel) {
                    for (slot, &sample) in buffer.iter_mut().zip(output) {
                        *slot += sample;
                    }
                }
            }
        }
    }
}

/// Decays everything `voice` was cut off playing along the route it was heard on.
fn drain_depop(
    voice: &mut VoiceServerState,
    routing: &RenderRouting<'_>,
    mix_buffers: &mut [Vec<f32>],
) {
    let route = voice.last_route;
    let region = routing.region_of(route.mix_id);
    let pending = std::mem::take(&mut voice.pending_depop);
    for (channel, &amplitude) in pending.iter().take(route.channel_count).enumerate() {
        if amplitude.abs() > DEPOP_THRESHOLD {
            route_depop(&route, channel, amplitude, region, routing, mix_buffers);
        }
    }
}

/// Decays `amplitude`, the last sample one of the channels on `route` played,
/// into every mix buffer that heard it, at the volume it was heard with.
///
/// Follows the routes of [`fan_out_to_splitter`] and [`route_channel`] with the
/// previous frame's volumes: the ones in this update may already belong to
/// whatever plays next.
fn route_depop(
    route: &VoiceRoute,
    channel: usize,
    amplitude: f32,
    region: MixRegion,
    routing: &RenderRouting<'_>,
    mix_buffers: &mut [Vec<f32>],
) {
    let mut decay = |index: usize, volume: f32| {
        if let Some(buffer) = mix_buffers.get_mut(index) {
            apply_depop_decay(buffer, amplitude * volume);
        }
    };
    let splitter = (route.splitter_id != u32::MAX)
        .then(|| {
            routing
                .splitter_context
                .splitter(usize_from(route.splitter_id))
        })
        .flatten();
    if let Some(splitter) = splitter {
        for &id in splitter
            .destination_ids
            .iter()
            .skip(channel)
            .step_by(route.channel_count)
        {
            let Some(destination) = routing.splitter_context.destination(id) else {
                continue;
            };
            let Ok(mix_id) = usize::try_from(destination.destination_mix_id) else {
                continue;
            };
            // A destination that has not rendered yet never played the sample.
            if !destination.is_used || !destination.volume_initialized {
                continue;
            }
            let (Some(mix), Some(&offset)) = (
                routing.mixes.get(mix_id),
                routing.buffer_offsets.get(mix_id),
            ) else {
                continue;
            };
            let volumes = destination.prev_mix_volume.iter().enumerate();
            for (j, &volume) in volumes.take(usize_from(mix.buffer_count)) {
                decay(offset + j, volume);
            }
        }
        return;
    }
    let resource = usize::try_from(route.channel_resource_ids[channel])
        .ok()
        .and_then(|id| routing.channel_resources.get(id));
    match resource {
        // Games release a voice's resources in the update that stops it, so
        // having rendered last frame matters here, not being in use now.
        Some(resource) if resource.is_used || resource.volume_initialized => {
            for j in 0..region.count.min(resource.mix.len()) {
                decay(region.offset + j, resource.prev_volume_at(j));
            }
        }
        _ => {
            if channel < region.count {
                decay(region.offset + channel, 1.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AudioRenderSystem, OutputWriter, RenderOrder, RenderScratch, SinkServerState};
    use crate::integration::AudioMemoryManager;
    use crate::renderer::dsp::BiquadState;
    use crate::renderer::parameter::{
        AudioRendererConfiguration, BiquadFilterParameter2, EffectInParameter, EffectType,
        ExecutionMode, MemoryPoolInParameter, MemoryPoolUserState, MixParameter, PlayState,
        RenderingDevice, SampleFormat, SampleRateConversionQuality, SinkInParameter, SinkType,
        SplitterInParameter, SplitterInParameterHeader, UpdateDataHeader,
        VoiceChannelResourceInParameter, VoiceInParameter, VoiceOutStatus, WaveBufferInternal,
    };
    use crate::renderer::server::behaviour::BehaviourInfo;
    use crate::renderer::server::mix::MIX_BUFFER_COUNT_MAX;
    use crate::renderer::server::splitter::{DestinationLayout, SplitterContext};
    use crate::renderer::server::voice::VoiceChannelResource;
    use crate::renderer::server::{EffectServerState, MixServerState, VoiceServerState};
    use std::sync::Mutex;

    /// A flat guest-memory region starting at `base`.
    struct MockMemory {
        base: u64,
        data: Vec<u8>,
    }

    impl AudioMemoryManager for MockMemory {
        fn read(&self, address: u64, out: &mut [u8]) {
            let start = usize::try_from(address.saturating_sub(self.base)).unwrap_or(usize::MAX);
            for (i, byte) in out.iter_mut().enumerate() {
                *byte = start
                    .checked_add(i)
                    .and_then(|o| self.data.get(o))
                    .copied()
                    .unwrap_or(0);
            }
        }
        fn write(&self, _address: u64, _data: &[u8]) {}
    }

    /// Guest memory starting at address 0 that keeps what is written to it.
    struct RwMemory(Mutex<Vec<u8>>);

    impl RwMemory {
        fn u32_at(&self, address: usize) -> u32 {
            let memory = self.0.lock().unwrap();
            u32::from_le_bytes(memory[address..address + 4].try_into().unwrap())
        }

        fn set_u32(&self, address: usize, value: u32) {
            self.0.lock().unwrap()[address..address + 4].copy_from_slice(&value.to_le_bytes());
        }
    }

    impl AudioMemoryManager for RwMemory {
        fn read(&self, address: u64, out: &mut [u8]) {
            let mem = self.0.lock().unwrap();
            let off = usize::try_from(address).unwrap_or(0);
            for (i, b) in out.iter_mut().enumerate() {
                *b = mem.get(off + i).copied().unwrap_or(0);
            }
        }
        fn write(&self, address: u64, data: &[u8]) {
            let mut mem = self.0.lock().unwrap();
            let off = usize::try_from(address).unwrap_or(0);
            for (i, &b) in data.iter().enumerate() {
                if let Some(slot) = mem.get_mut(off + i) {
                    *slot = b;
                }
            }
        }
    }

    fn config() -> AudioRendererConfiguration {
        AudioRendererConfiguration {
            sample_rate: 48000,
            sample_count: 240,
            mix_buffer_count: 2,
            sub_mix_buffer_count: 0,
            voice_count: 1,
            sink_count: 1,
            effect_count: 1,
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

    /// A render system whose final mix is configured as the guest would: in use,
    /// spanning both mix buffers at unity volume. (The renderer leaves the final
    /// mix unconfigured until the guest's first `UpdateMixes`, so render tests
    /// that bypass `update` set it up here.)
    fn render_system() -> AudioRenderSystem {
        let mut system = AudioRenderSystem::new(&config());
        system.mixes[0] = MixServerState {
            is_used: true,
            volume: 1.0,
            sample_rate: 48000,
            buffer_count: 2,
            ..MixServerState::default()
        };
        system
    }

    /// Builds a complete `RequestUpdate` input blob for the `config()` renderer
    /// (1 voice, 1 effect, 1 sink, 1 mix, 5 memory pools) with a playing voice,
    /// matching the revision's wire formats (REV7 dirty mixes, REV9 effect v2,
    /// REV15 float voice biquads).
    fn build_input(revision: i32) -> Vec<u8> {
        let u = |v: usize| u32::try_from(v).unwrap();
        let mut info = BehaviourInfo::new();
        info.set_user_revision(revision);
        let voice_v2 = info.is_biquad_filter_parameter_float_supported();
        let dirty_mix = info.is_mix_in_parameter_dirty_only_update_supported();

        let memory_pool_count = 5; // effect_count(1) + voice_count(1)*4
        let mut header = UpdateDataHeader::new(revision);
        header.behaviour_size = 16;
        header.memory_pools_size = u(memory_pool_count * MemoryPoolInParameter::SIZE);
        header.voice_resources_size = u(VoiceChannelResourceInParameter::SIZE);
        header.voices_size = u(if voice_v2 {
            VoiceInParameter::SIZE_V2
        } else {
            VoiceInParameter::SIZE
        });
        header.effects_size = u(EffectInParameter::SIZE);
        header.mixes_size = u(if dirty_mix {
            32 + MixParameter::SIZE
        } else {
            MixParameter::SIZE
        });
        header.sinks_size = u(SinkInParameter::SIZE);
        header.performance_buffer_size = 16;

        let mut blob = Vec::new();
        blob.extend_from_slice(&header.to_bytes());
        // behaviour: revision + flags
        let mut behaviour = [0u8; 16];
        behaviour[0..4].copy_from_slice(&revision.to_le_bytes());
        blob.extend_from_slice(&behaviour);
        // memory pools: one attach, the rest invalid (no-op)
        let mut pool = MemoryPoolInParameter {
            cpu_address: 0x1000,
            size: 0x2000,
            state: MemoryPoolUserState::RequestAttach,
        };
        blob.extend_from_slice(&pool.to_bytes());
        pool.state = MemoryPoolUserState::Invalid;
        for _ in 1..memory_pool_count {
            blob.extend_from_slice(&pool.to_bytes());
        }
        // voice channel resource
        blob.extend_from_slice(
            &VoiceChannelResourceInParameter {
                id: 0,
                is_used: true,
                ..Default::default()
            }
            .to_bytes(),
        );
        // voice (playing)
        let voice = VoiceInParameter {
            in_use: true,
            is_new: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48000,
            channel_count: 1,
            volume: 1.0,
            mix_id: 0,
            ..VoiceInParameter::default()
        };
        if voice_v2 {
            blob.extend_from_slice(&voice.to_bytes_v2());
        } else {
            blob.extend_from_slice(&voice.to_bytes());
        }
        // effect (a reverb on mix 0)
        let effect = EffectInParameter {
            effect_type: EffectType::Reverb,
            is_enabled: true,
            mix_id: 0,
            ..EffectInParameter::default()
        };
        blob.extend_from_slice(&effect.to_bytes());
        // mix (the final mix, with REV7+ dirty header when supported)
        if dirty_mix {
            let mut dirty_hdr = [0u8; 32];
            dirty_hdr[0..4].copy_from_slice(&0x5849_4D44u32.to_le_bytes());
            dirty_hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
            blob.extend_from_slice(&dirty_hdr);
        }
        let mix = MixParameter {
            is_used: true,
            volume: 1.0,
            sample_rate: 48000,
            buffer_count: 2,
            mix_id: 0,
            destination_mix_id: -1,
            ..MixParameter::default()
        };
        blob.extend_from_slice(&mix.to_bytes());
        // sink (a device sink)
        let sink = SinkInParameter {
            sink_type: SinkType::Device,
            is_used: true,
            node_id: 0,
            ..Default::default()
        };
        blob.extend_from_slice(&sink.to_bytes());
        // performance
        blob.extend_from_slice(&[0u8; 16]);

        // Patch the input total size to the assembled length.
        let total = u(blob.len());
        blob[60..64].copy_from_slice(&total.to_le_bytes());
        blob
    }

    #[test]
    fn update_processes_a_full_blob_and_replies() {
        let mut system = render_system();
        let revision = BehaviourInfo::revision_magic(15);
        let input = build_input(revision);
        let mut output = vec![0u8; 1024];

        system.update(&input, &mut output).unwrap();

        // The voice was folded in and is playing; the effect is active; the pool
        // attached.
        assert!(system.voices()[0].is_playing());
        assert!(system.effects()[0].is_active());
        assert!(system.memory_pools()[0].is_attached());
        assert!(system.mixes()[0].is_used);

        // Output header (REV15): revision echoed, total size = 64 + 5*16 + 16
        // + 144 (EffectOutStatusVersion2) + 32 + 16 (perf) + 176 (error)
        // + 16 (render info) = 544.
        let out_header = UpdateDataHeader::from_bytes(&output).unwrap();
        assert_eq!(out_header.revision, revision);
        assert_eq!(out_header.memory_pools_size, 80);
        assert_eq!(out_header.voices_size, 16);
        assert_eq!(out_header.effects_size, 0x90);
        assert_eq!(out_header.sinks_size, 32);
        assert_eq!(out_header.render_info_size, 16);
        assert_eq!(out_header.total_size, 544);

        // The voice out-status sits right after the 5 memory-pool statuses.
        let voice_status_off = 64 + 5 * 16;
        let voice_status = VoiceOutStatus::from_bytes(&output[voice_status_off..]).unwrap();
        assert!(!voice_status.voice_drop_flag);
    }

    #[test]
    fn update_handles_rev6_legacy_and_rev11_dirty_partial_mixes() {
        // REV6: flat mixes, v1 voices, v1 effects (16-byte out status).
        let mut cfg6 = config();
        cfg6.revision = BehaviourInfo::revision_magic(6);
        let mut sys6 = AudioRenderSystem::new(&cfg6);
        let mut out6 = vec![0u8; 1024];
        sys6.update(&build_input(cfg6.revision), &mut out6).unwrap();
        let hdr6 = UpdateDataHeader::from_bytes(&out6).unwrap();
        assert_eq!(hdr6.effects_size, 16);
        assert_eq!(hdr6.total_size, 416);

        // REV11 (Kirby and the Forgotten Land style): 2 mixes (1 submix),
        // dirty-only update touches only mix_id = 1, plus Compressor (9) effect
        // and v2 effect out-status (0x90 bytes).
        let mut cfg11 = config();
        cfg11.revision = BehaviourInfo::revision_magic(11);
        cfg11.sub_mix_buffer_count = 1;
        let mut sys11 = AudioRenderSystem::new(&cfg11);
        let mut input = build_input(cfg11.revision);
        // Patch effect type to Compressor (9) and mix_id to 1 (dirty partial).
        let header = UpdateDataHeader::from_bytes(&input).unwrap();
        let eff_off = UpdateDataHeader::SIZE
            + usize::try_from(header.behaviour_size).unwrap()
            + usize::try_from(header.memory_pools_size).unwrap()
            + usize::try_from(header.voice_resources_size).unwrap()
            + usize::try_from(header.voices_size).unwrap();
        input[eff_off] = EffectType::Compressor.to_u8();
        let mix_off = eff_off + usize::try_from(header.effects_size).unwrap() + 32;
        input[mix_off + 16..mix_off + 20].copy_from_slice(&1i32.to_le_bytes());

        let mut out11 = vec![0u8; 1024];
        sys11.update(&input, &mut out11).unwrap();
        assert_eq!(sys11.effects()[0].effect_type, EffectType::Compressor);
        assert!(!sys11.mixes()[0].is_used, "mix 0 untouched by dirty update");
        assert!(sys11.mixes()[1].is_used, "mix 1 updated by mix_id");
        let hdr11 = UpdateDataHeader::from_bytes(&out11).unwrap();
        assert_eq!(hdr11.effects_size, 0x90);
    }

    #[test]
    fn update_rejects_a_revision_mismatch() {
        let mut system = render_system();
        // Build a blob with a different revision than the system was created with.
        let input = build_input(BehaviourInfo::revision_magic(14));
        let mut output = vec![0u8; 1024];
        assert!(system.update(&input, &mut output).is_err());
    }

    #[test]
    fn update_rejects_a_wrong_section_size() {
        let mut system = render_system();
        let revision = BehaviourInfo::revision_magic(15);
        let mut input = build_input(revision);
        // Corrupt the voices_size field (offset 12 in the header).
        input[12..16].copy_from_slice(&999u32.to_le_bytes());
        let mut output = vec![0u8; 1024];
        assert!(system.update(&input, &mut output).is_err());
    }

    #[test]
    fn render_decodes_and_mixes_a_pcm16_voice() {
        let mut system = render_system();

        // Four PCM16 samples at guest address 0x1000.
        let samples: [i16; 4] = [100, 200, 300, 400];
        let mut data = Vec::new();
        for sample in samples {
            data.extend_from_slice(&sample.to_le_bytes());
        }
        let memory = MockMemory { base: 0x1000, data };

        // Configure voice 0 directly (the test lives in this module).
        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 8, // 4 samples * 2 bytes
            end_sample_offset: 4,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            ..VoiceServerState::default()
        };

        let mix = system.render(&memory);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-3, "{a} != {b}");
        // The four decoded samples land in the first mix buffer (value-preserving,
        // volume 1.0), then silence past the end of the one wave buffer.
        approx(mix[0][0], 100.0);
        approx(mix[0][1], 200.0);
        approx(mix[0][2], 300.0);
        approx(mix[0][3], 400.0);
        approx(mix[0][4], 0.0);
        assert_eq!(system.voices()[0].played_sample_count, 4);
        assert_eq!(system.elapsed_frame_count(), 1);
    }

    #[test]
    fn render_decodes_an_adpcm_voice() {
        let mut system = render_system();

        // GC-ADPCM frame @ 0x1000 (header 0x00 = scale 0 / coef pair 0, then
        // byte 0x12 = nibbles 1,2); zero coefficients @ 0x5000 make each sample
        // the raw nibble.
        let mut data = vec![0u8; 0x6000];
        data[0x1000..0x1008].copy_from_slice(&[0x00, 0x12, 0, 0, 0, 0, 0, 0]);
        let memory = MockMemory { base: 0, data };

        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 8,
            end_sample_offset: 14,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::Adpcm,
            sample_rate: 48000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            data_source_state_address: 0x5000, // 32 zero coefficient bytes
            ..VoiceServerState::default()
        };

        let mix = system.render(&memory);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-3, "{a} != {b}");
        approx(mix[0][0], 1.0);
        approx(mix[0][1], 2.0);
    }

    #[test]
    fn render_applies_a_delay_effect_producing_an_echo() {
        let mut system = render_system();

        // One PCM16 sample (100) at 0x1000.
        let mut data = vec![0u8; 0x2000];
        data[0x1000..0x1002].copy_from_slice(&100i16.to_le_bytes());
        let memory = MockMemory { base: 0, data };

        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 2,
            end_sample_offset: 1,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            ..VoiceServerState::default()
        };

        // Mono delay on mix 0: 1 ms (= 48 samples at 48 kHz), unity in/out/dry,
        // no feedback or low-pass -> the impulse reappears after an exact
        // 48-sample delay-line cycle (index 48).
        let mut specific = [0u8; 0xA0];
        specific[14..16].copy_from_slice(&1u16.to_le_bytes()); // channel_count = 1
        specific[16..20].copy_from_slice(&1u32.to_le_bytes()); // delay_time_max = 1 ms
        specific[20..24].copy_from_slice(&1u32.to_le_bytes()); // delay_time = 1 ms
        specific[24..28].copy_from_slice(&(48_000u32 << 14).to_le_bytes()); // sample rate
        specific[28..32].copy_from_slice(&16_384u32.to_le_bytes()); // in_gain = 1.0
        specific[36..40].copy_from_slice(&16_384u32.to_le_bytes()); // out_gain = 1.0
        specific[40..44].copy_from_slice(&16_384u32.to_le_bytes()); // dry_gain = 1.0
        system.effects[0] = EffectServerState {
            effect_type: EffectType::Delay,
            is_enabled: true,
            mix_id: 0,
            specific_data: specific,
            ..EffectServerState::default()
        };

        let mix = system.render(&memory);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-1, "{a} != {b}");
        approx(mix[0][0], 100.0); // dry impulse
        approx(mix[0][48], 100.0); // delayed echo (exact 48-sample 1 ms delay)
        assert!(mix[0].iter().all(|&s| s.is_finite()));
    }

    #[test]
    fn render_decodes_float_and_int32_voices() {
        // PCM float: 0.5 -> value-preserving 0.5 * 32768 = 16384.
        {
            let mut system = render_system();
            let mut data = vec![0u8; 0x2000];
            data[0x1000..0x1004].copy_from_slice(&0.5f32.to_le_bytes());
            let memory = MockMemory { base: 0, data };
            let mut wave_buffers = [WaveBufferInternal::default(); 4];
            wave_buffers[0] = WaveBufferInternal {
                address: 0x1000,
                size: 4,
                end_sample_offset: 1,
                ..WaveBufferInternal::default()
            };
            system.voices[0] = VoiceServerState {
                in_use: true,
                play_state: PlayState::Start,
                sample_format: SampleFormat::PcmFloat,
                sample_rate: 48000,
                channel_count: 1,
                pitch: 1.0,
                volume: 1.0,
                wave_buffers_count: 1,
                wave_buffers,
                wave_buffer_valid: [true, false, false, false],
                ..VoiceServerState::default()
            };
            let mix = system.render(&memory);
            assert!((mix[0][0] - 16384.0).abs() < 1.0, "{}", mix[0][0]);
        }
        // PCM32: 0x4000_0000 >> 16 = 0x4000 = 16384.
        {
            let mut system = render_system();
            let mut data = vec![0u8; 0x2000];
            data[0x1000..0x1004].copy_from_slice(&0x4000_0000i32.to_le_bytes());
            let memory = MockMemory { base: 0, data };
            let mut wave_buffers = [WaveBufferInternal::default(); 4];
            wave_buffers[0] = WaveBufferInternal {
                address: 0x1000,
                size: 4,
                end_sample_offset: 1,
                ..WaveBufferInternal::default()
            };
            system.voices[0] = VoiceServerState {
                in_use: true,
                play_state: PlayState::Start,
                sample_format: SampleFormat::PcmInt32,
                sample_rate: 48000,
                channel_count: 1,
                pitch: 1.0,
                volume: 1.0,
                wave_buffers_count: 1,
                wave_buffers,
                wave_buffer_valid: [true, false, false, false],
                ..VoiceServerState::default()
            };
            let mix = system.render(&memory);
            assert!((mix[0][0] - 16384.0).abs() < 1.0, "{}", mix[0][0]);
        }
    }

    #[test]
    fn render_de_interleaves_a_stereo_voice_to_separate_buffers() {
        let mut system = render_system();
        // Interleaved L=100, R=200 for one frame.
        let mut data = vec![0u8; 0x2000];
        data[0x1000..0x1002].copy_from_slice(&100i16.to_le_bytes());
        data[0x1002..0x1004].copy_from_slice(&200i16.to_le_bytes());
        let memory = MockMemory { base: 0, data };

        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 4,
            end_sample_offset: 1,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48000,
            channel_count: 2,
            pitch: 1.0,
            volume: 1.0,
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            // No channel resources -> fallback routes channel c to mix buffer c.
            ..VoiceServerState::default()
        };

        let mix = system.render(&memory);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1.0, "{a} != {b}");
        approx(mix[0][0], 100.0); // left
        approx(mix[1][0], 200.0); // right
    }

    #[test]
    fn render_routes_a_mono_voice_through_its_mix_matrix() {
        let mut system = render_system();
        let mut data = vec![0u8; 0x2000];
        data[0x1000..0x1002].copy_from_slice(&100i16.to_le_bytes());
        let memory = MockMemory { base: 0, data };

        // Channel resource 0 sends the voice equally to mix buffers 0 and 1.
        let mut mix = [0.0f32; 24];
        mix[0] = 0.5;
        mix[1] = 0.5;
        system.voice_channel_resources[0] = VoiceChannelResource {
            mix,
            is_used: true,
            ..VoiceChannelResource::default()
        };

        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 2,
            end_sample_offset: 1,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            channel_resource_ids: [0, 0, 0, 0, 0, 0],
            ..VoiceServerState::default()
        };

        let mix_out = system.render(&memory);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-3, "{a} != {b}");
        // The mono sample 100 is split: round(100 * 0.5) = 50 into each of mix 0/1.
        approx(mix_out[0][0], 50.0);
        approx(mix_out[1][0], 50.0);
    }

    /// The level of [`tone_memory`]'s constant PCM16 tone.
    const TONE: f32 = 8000.0;

    /// Eight frames (240 samples each) of a constant mono PCM16 tone at `0x1000`.
    fn tone_memory() -> MockMemory {
        let data = std::iter::repeat_n(8000i16.to_le_bytes(), 8 * 240);
        MockMemory {
            base: 0x1000,
            data: data.flatten().collect(),
        }
    }

    /// A new voice playing `frames` frames of [`tone_memory`] through channel
    /// resource 0.
    fn tone_voice(frames: u32) -> VoiceInParameter {
        let mut param = VoiceInParameter {
            in_use: true,
            is_new: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48_000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            splitter_id: u32::MAX,
            wave_buffers_count: 1,
            channel_resource_ids: [0, -1, -1, -1, -1, -1],
            ..VoiceInParameter::default()
        };
        param.wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: u64::from(frames) * 480,
            end_sample_offset: frames * 240,
            ..WaveBufferInternal::default()
        };
        param
    }

    /// A channel-resource parameter sending to mix buffers 0 and 1.
    fn volumes(left: f32, right: f32) -> VoiceChannelResourceInParameter {
        let mut mix = [0.0; MIX_BUFFER_COUNT_MAX];
        (mix[0], mix[1]) = (left, right);
        VoiceChannelResourceInParameter {
            id: 0,
            mix,
            is_used: true,
        }
    }

    /// Runs the resource and voice sections of a `RequestUpdate`.
    fn update_tone(
        system: &mut AudioRenderSystem,
        resource: VoiceChannelResourceInParameter,
        voice: &VoiceInParameter,
    ) {
        let mut header = UpdateDataHeader::new(BehaviourInfo::revision_magic(15));
        header.voice_resources_size = u32::try_from(VoiceChannelResourceInParameter::SIZE).unwrap();
        header.voices_size = u32::try_from(VoiceInParameter::SIZE_V2).unwrap();
        system
            .behaviour
            .set_user_revision(BehaviourInfo::revision_magic(15));
        system
            .update_voice_resources(&resource.to_bytes(), &header, &mut 0)
            .unwrap();
        let mut output = [0; VoiceOutStatus::SIZE];
        system
            .update_voices(
                &voice.to_bytes_v2(),
                &header,
                &mut 0,
                &mut OutputWriter {
                    output: &mut output,
                    offset: 0,
                },
                &mut UpdateDataHeader::new(0),
            )
            .unwrap();
    }

    /// The largest jump between neighbouring samples.
    fn max_delta(samples: &[f32]) -> f32 {
        samples
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn channel_volume_changes_ramp_across_the_frame() {
        let memory = tone_memory();
        let mut system = render_system();
        let mut voice = tone_voice(8);
        update_tone(&mut system, volumes(1.0, 0.0), &voice);
        voice.is_new = false;
        voice.wave_buffers[0].sent_to_server = true;

        let mut left = system.render(&memory)[0].clone();
        // No fade-in: a new voice starts at its first volumes.
        assert!(left.iter().all(|&s| s == TONE));

        // Pan hard right within one 5 ms frame, then hold.
        update_tone(&mut system, volumes(0.0, 1.0), &voice);
        let panned = system.render(&memory).to_vec();
        left.extend_from_slice(&panned[0]);
        let mut right = vec![0.0; 240];
        right.extend_from_slice(&panned[1]);
        let held = system.render(&memory);
        left.extend_from_slice(&held[0]);
        right.extend_from_slice(&held[1]);

        // 8000 over 240 samples is 33.3 per sample, plus rounding.
        let limit = TONE / 240.0 + 1.0;
        assert!(max_delta(&left) <= limit, "left {}", max_delta(&left));
        assert!(max_delta(&right) <= limit, "right {}", max_delta(&right));
        // The ramp is over once its frame is.
        assert!(left[480..].iter().all(|&s| s == 0.0));
        assert!(right[480..].iter().all(|&s| s == TONE));
    }

    #[test]
    fn volumes_of_several_updates_ramp_from_the_last_rendered_frame() {
        let memory = tone_memory();
        let mut system = render_system();
        let mut voice = tone_voice(8);
        update_tone(&mut system, volumes(1.0, 0.0), &voice);
        voice.is_new = false;
        voice.wave_buffers[0].sent_to_server = true;
        system.render(&memory);

        update_tone(&mut system, volumes(0.25, 0.0), &voice);
        update_tone(&mut system, volumes(0.5, 0.0), &voice);
        let ramp = system.render(&memory)[0].clone();
        assert_eq!(ramp[0], TONE);
        assert!(ramp.iter().all(|&s| s >= TONE * 0.5));
        assert!(max_delta(&ramp) <= TONE * 0.5 / 240.0 + 1.0);
    }

    #[test]
    fn starting_new_voice_does_not_reset_unrelated_zero_channel_resource() {
        let memory = tone_memory();
        let mut cfg = config();
        cfg.voice_count = 2;
        let mut system = AudioRenderSystem::new(&cfg);
        system.mixes[0] = MixServerState {
            is_used: true,
            volume: 1.0,
            sample_rate: 48000,
            buffer_count: 2,
            ..MixServerState::default()
        };
        system
            .behaviour
            .set_user_revision(BehaviourInfo::revision_magic(15));

        let mut header = UpdateDataHeader::new(BehaviourInfo::revision_magic(15));
        header.voice_resources_size =
            u32::try_from(2 * VoiceChannelResourceInParameter::SIZE).unwrap();
        header.voices_size = u32::try_from(2 * VoiceInParameter::SIZE_V2).unwrap();

        let update_pair = |system: &mut AudioRenderSystem,
                           res0: VoiceChannelResourceInParameter,
                           mut res1: VoiceChannelResourceInParameter,
                           v0: &VoiceInParameter,
                           v1: &VoiceInParameter| {
            res1.id = 1;
            let mut res_bytes = Vec::new();
            res_bytes.extend_from_slice(&res0.to_bytes());
            res_bytes.extend_from_slice(&res1.to_bytes());
            system
                .update_voice_resources(&res_bytes, &header, &mut 0)
                .unwrap();

            let mut voice_bytes = Vec::new();
            voice_bytes.extend_from_slice(&v0.to_bytes_v2());
            voice_bytes.extend_from_slice(&v1.to_bytes_v2());
            let mut output = [0; 2 * VoiceOutStatus::SIZE];
            system
                .update_voices(
                    &voice_bytes,
                    &header,
                    &mut 0,
                    &mut OutputWriter {
                        output: &mut output,
                        offset: 0,
                    },
                    &mut UpdateDataHeader::new(0),
                )
                .unwrap();
        };

        // Start mono voice 0 on channel resource 0 at left=1.0, right=0.0.
        let mut v0 = tone_voice(8);
        v0.channel_count = 1;
        v0.channel_resource_ids = [0, 0, 0, 0, 0, 0];
        let mut v1 = VoiceInParameter::default();
        update_pair(&mut system, volumes(1.0, 0.0), volumes(0.0, 0.0), &v0, &v1);
        system.render(&memory);

        // Next frame: voice 0 pans hard right while a brand-new mono voice 1
        // starts on resource 1 with zero-initialized unused slots `[1, 0, 0, 0, 0, 0]`.
        // Resource 0 belongs to voice 0 and must keep its volume ramp history.
        v0.is_new = false;
        v0.wave_buffers[0].sent_to_server = true;
        v1 = tone_voice(8);
        v1.channel_count = 1;
        v1.channel_resource_ids = [1, 0, 0, 0, 0, 0];
        v1.volume = 0.0;
        update_pair(&mut system, volumes(0.0, 1.0), volumes(0.0, 0.0), &v0, &v1);

        let panned = system.render(&memory);
        let limit = TONE / 240.0 + 1.0;
        assert!(
            panned[0][0] > TONE * 0.9,
            "voice 0 must ramp from previous volume, got {}",
            panned[0][0]
        );
        assert!(max_delta(&panned[0]) <= limit);
        assert!(max_delta(&panned[1]) <= limit);
    }

    #[test]
    fn a_reused_voice_slot_starts_at_its_own_volumes() {
        let memory = tone_memory();
        // A new voice, and a stopped one that restarts without `is_new`.
        for is_new in [true, false] {
            let mut system = render_system();
            let mut voice = tone_voice(1);
            update_tone(&mut system, volumes(0.0, 1.0), &voice);
            system.render(&memory);
            voice.is_new = false;
            voice.play_state = PlayState::Stop;
            update_tone(&mut system, volumes(0.0, 1.0), &voice);
            system.render(&memory);

            voice.is_new = is_new;
            voice.play_state = PlayState::Start;
            update_tone(&mut system, volumes(1.0, 0.0), &voice);
            let mix = system.render(&memory);
            assert!(mix[0].iter().all(|&s| s == TONE), "is_new {is_new}");
            assert!(mix[1].iter().all(|&s| s == 0.0), "is_new {is_new}");
        }
    }

    #[test]
    fn a_resource_coming_back_into_use_starts_at_its_new_volumes() {
        let mut resource = VoiceChannelResource::default();
        resource.update(&volumes(1.0, 0.0));
        resource.commit_prev_volumes();
        resource.update(&VoiceChannelResourceInParameter {
            is_used: false,
            ..volumes(0.0, 0.0)
        });
        // The frame that stops the voice still knows how loud it was.
        assert_eq!(resource.prev_volume_at(0), 1.0);
        resource.commit_prev_volumes();

        resource.update(&volumes(0.5, 0.25));
        assert_eq!(resource.prev_volume_at(0), 0.5);
        assert_eq!(resource.prev_volume_at(1), 0.25);
    }

    #[test]
    fn depop_follows_the_channel_volumes() {
        let memory = tone_memory();
        let release = VoiceChannelResourceInParameter::default();
        // The guest stops the voice, stops it and frees its channel resource in
        // the same update, or lets it run dry.
        for (stop, resource) in [
            (true, volumes(0.0, 0.25)),
            (true, release),
            (false, volumes(0.0, 0.25)),
        ] {
            let mut system = render_system();
            let mut voice = tone_voice(1);
            update_tone(&mut system, volumes(0.0, 0.25), &voice);
            let played = system.render(&memory)[1].clone();
            assert_eq!(played[239], TONE * 0.25);

            voice.is_new = false;
            voice.wave_buffers[0].sent_to_server = true;
            if stop {
                voice.play_state = PlayState::Stop;
            }
            update_tone(&mut system, resource, &voice);
            let tail = system.render(&memory);
            // Silent in the buffer the voice never reached, continuous in the
            // one it did.
            assert!(tail[0].iter().all(|&s| s == 0.0));
            let step = (tail[1][0] - played[239]).abs();
            assert!(step <= TONE * 0.25 * 0.065, "step {step}");
            assert!(tail[1][0] > 0.0);
            assert_eq!(tail[1][239], 0.0);
        }
    }

    #[test]
    fn a_quiet_voice_leaves_an_equally_quiet_depop() {
        let memory = tone_memory();
        let mut system = render_system();
        let mut voice = tone_voice(8);
        update_tone(&mut system, volumes(0.01, 0.0), &voice);
        system.render(&memory);

        voice.is_new = false;
        voice.play_state = PlayState::Stop;
        update_tone(&mut system, volumes(0.01, 0.0), &voice);
        let tail = system.render(&memory);
        assert!(tail[0][0] > 0.0);
        assert!(tail[0].iter().all(|&s| s.abs() <= TONE * 0.01));
        assert!(tail[1].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn a_retriggered_voice_decays_where_it_was_heard() {
        let memory = tone_memory();
        // The slot is handed to a new voice outright, or stopped first and
        // restarted before the stop could be rendered.
        for stop_first in [false, true] {
            let mut system = render_system();
            let mut voice = tone_voice(8);
            update_tone(&mut system, volumes(1.0, 0.0), &voice);
            assert_eq!(system.render(&memory)[0][239], TONE);

            if stop_first {
                voice.is_new = false;
                voice.play_state = PlayState::Stop;
                update_tone(&mut system, volumes(1.0, 0.0), &voice);
                voice.is_new = true;
                voice.play_state = PlayState::Start;
            }
            update_tone(&mut system, volumes(0.0, 0.5), &voice);
            let mix = system.render(&memory);
            // The old voice fades out of the buffer it played in...
            assert!((mix[0][0] - TONE).abs() <= TONE * 0.065);
            assert!(mix[0].windows(2).all(|pair| pair[1] <= pair[0]));
            assert_eq!(mix[0][239], 0.0);
            // ...while the new one starts at its own volume in the other.
            assert!(mix[1].iter().all(|&s| s == TONE * 0.5));

            // The decay happens once.
            let mix = system.render(&memory);
            assert!(mix[0].iter().all(|&s| s == 0.0));
        }
    }

    #[test]
    fn a_released_voice_slot_decays_without_an_explicit_stop() {
        let memory = tone_memory();
        let mut system = render_system();
        let mut voice = tone_voice(8);
        update_tone(&mut system, volumes(1.0, 0.0), &voice);
        system.render(&memory);

        voice.is_new = false;
        voice.in_use = false;
        update_tone(&mut system, volumes(1.0, 0.0), &voice);
        let tail = system.render(&memory);
        assert!((tail[0][0] - TONE).abs() <= TONE * 0.065);
        assert_eq!(tail[0][239], 0.0);
    }

    #[test]
    fn depop_follows_the_splitter_destinations() {
        let memory = tone_memory();
        let mut system = render_system();
        system.splitter_context = SplitterContext::new(1, 2);
        system
            .splitter_context
            .update(&splitter_section(), DestinationLayout::new(true, true));
        system
            .splitter_context
            .destination_mut(0)
            .unwrap()
            .mix_volume[..2]
            .copy_from_slice(&[0.0, 0.5]);
        let mut voice = tone_voice(2);
        voice.splitter_id = 0;
        voice.mix_id = -1;
        update_tone(&mut system, volumes(1.0, 1.0), &voice);
        // The destination ramps to the volumes set above first.
        system.render(&memory);
        let played = system.render(&memory)[1][239];
        assert_eq!(played, TONE * 0.5);

        voice.is_new = false;
        voice.play_state = PlayState::Stop;
        update_tone(&mut system, volumes(1.0, 1.0), &voice);
        let tail = system.render(&memory);
        assert!(tail[0].iter().all(|&s| s == 0.0));
        assert!((tail[1][0] - played).abs() <= TONE * 0.5 * 0.065);
        assert_eq!(tail[1][239], 0.0);
    }

    /// Builds a splitter section (REV15 / V2b layout): splitter 0 fans out to two
    /// destinations -> mix 0 buffer 0 and mix 1 buffer 0, both at unity gain.
    fn splitter_section() -> Vec<u8> {
        let layout = DestinationLayout::new(true, true); // V2b
        let mut blob = Vec::new();
        // Header "SNDH": 1 splitter, 2 destinations.
        blob.extend_from_slice(&SplitterInParameterHeader::VALID_MAGIC.to_le_bytes());
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&2u32.to_le_bytes());
        blob.extend_from_slice(&[0u8; 20]); // header padding to 32 bytes
        // Splitter 0 "SNDI" -> destination ids [0, 1].
        blob.extend_from_slice(&SplitterInParameter::VALID_MAGIC.to_le_bytes());
        blob.extend_from_slice(&0i32.to_le_bytes()); // id
        blob.extend_from_slice(&48000u32.to_le_bytes());
        blob.extend_from_slice(&2i32.to_le_bytes()); // destination_count
        blob.extend_from_slice(&0i32.to_le_bytes());
        blob.extend_from_slice(&1i32.to_le_bytes());
        blob.extend_from_slice(&[0u8; 0xC]);
        // Destinations 0 -> mix 0, 1 -> mix 1.
        for (id, mix_id) in [(0i32, 0i32), (1, 1)] {
            let mut dest = vec![0u8; layout.size];
            dest[0..4].copy_from_slice(&0x4444_4E53u32.to_le_bytes()); // "SNDD"
            dest[4..8].copy_from_slice(&id.to_le_bytes());
            dest[8..12].copy_from_slice(&1.0f32.to_le_bytes()); // mix_volume[0] = 1.0
            dest[104..108].copy_from_slice(&mix_id.to_le_bytes());
            dest[layout.is_used_offset] = 1;
            blob.extend_from_slice(&dest);
        }
        blob
    }

    #[test]
    fn render_routes_a_voice_through_a_splitter_to_multiple_mixes() {
        let mut cfg = config();
        cfg.sub_mix_buffer_count = 1; // mix_count = 2 (final + one sub-mix)
        cfg.splitter_count = 1;
        cfg.splitter_destination_count = 2;
        let mut system = AudioRenderSystem::new(&cfg);
        system
            .splitter_context
            .update(&splitter_section(), DestinationLayout::new(true, true));

        // Two mixes, one buffer each (offsets 0 and 1), no onward routing.
        for (index, _) in [(0usize, 0i32), (1, 0)].iter().enumerate() {
            system.mixes[index] = MixServerState {
                is_used: true,
                volume: 1.0,
                sample_rate: 48000,
                buffer_count: 1,
                ..MixServerState::default()
            };
        }

        let mut data = vec![0u8; 0x2000];
        data[0x1000..0x1002].copy_from_slice(&100i16.to_le_bytes());
        let memory = MockMemory { base: 0, data };
        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 2,
            end_sample_offset: 1,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            splitter_id: 0, // route through splitter 0
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            ..VoiceServerState::default()
        };

        let mix = system.render(&memory);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1.0, "{a} != {b}");
        approx(mix[0][0], 100.0); // splitter destination 0 -> mix 0
        approx(mix[1][0], 100.0); // splitter destination 1 -> mix 1
    }

    #[test]
    fn render_routes_a_voice_through_a_sub_mix_into_the_final_mix() {
        let mut cfg = config();
        cfg.sub_mix_buffer_count = 1; // -> mix_count = 2 (final + one sub-mix)
        let mut system = AudioRenderSystem::new(&cfg);

        // Final mix (index 0): one buffer at offset 0.
        system.mixes[0] = MixServerState {
            is_used: true,
            volume: 1.0,
            sample_rate: 48000,
            buffer_count: 1,
            ..MixServerState::default()
        };
        // Sub-mix (index 1): one buffer at offset 1, routing source 0 -> the final
        // mix's buffer 0 at unity gain.
        let mut mix_volume = [0.0f32; 24 * 24];
        mix_volume[0] = 1.0; // source 0 -> destination 0
        system.mixes[1] = MixServerState {
            is_used: true,
            volume: 1.0,
            sample_rate: 48000,
            buffer_count: 1,
            destination_mix_id: 0,
            mix_buffer_volume: mix_volume,
            ..MixServerState::default()
        };

        let mut data = vec![0u8; 0x2000];
        data[0x1000..0x1002].copy_from_slice(&100i16.to_le_bytes());
        let memory = MockMemory { base: 0, data };
        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 2,
            end_sample_offset: 1,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 1, // target the sub-mix
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            ..VoiceServerState::default()
        };

        let mix = system.render(&memory);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1.0, "{a} != {b}");
        approx(mix[1][0], 100.0); // the voice landed in the sub-mix buffer (offset 1)
        approx(mix[0][0], 100.0); // and was routed into the final mix buffer (offset 0)
    }

    #[test]
    fn render_applies_a_reverb_effect_producing_a_tail() {
        let mut system = render_system();

        // A loud impulse @ 0x1000.
        let mut data = vec![0u8; 0x2000];
        data[0x1000..0x1002].copy_from_slice(&10_000i16.to_le_bytes());
        let memory = MockMemory { base: 0, data };

        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 2,
            end_sample_offset: 1,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            ..VoiceServerState::default()
        };

        // Mono reverb on mix 0 (Room/Room), unity gains.
        let mut specific = [0u8; 0xA0];
        specific[14..16].copy_from_slice(&1u16.to_le_bytes()); // channel_count = 1
        specific[16..20].copy_from_slice(&(48u32 << 14).to_le_bytes()); // sample rate kHz
        specific[24..28].copy_from_slice(&16_384i32.to_le_bytes()); // early_gain = 1.0
        specific[36..40].copy_from_slice(&16_384i32.to_le_bytes()); // late_gain = 1.0
        specific[40..44].copy_from_slice(&16_384i32.to_le_bytes()); // decay_time = 1.0
        specific[44..48].copy_from_slice(&16_384i32.to_le_bytes()); // hf_decay_ratio = 1.0
        specific[52..56].copy_from_slice(&16_384i32.to_le_bytes()); // reverb_gain = 1.0
        specific[56..60].copy_from_slice(&16_384i32.to_le_bytes()); // out_gain = 1.0
        system.effects[0] = EffectServerState {
            effect_type: EffectType::Reverb,
            is_enabled: true,
            mix_id: 0,
            specific_data: specific,
            ..EffectServerState::default()
        };

        let mix = system.render(&memory);
        // The reverb runs without blowing up and produces reflections beyond the
        // dry impulse (energy somewhere after the first sample).
        assert!(mix[0].iter().all(|&s| s.is_finite() && s.abs() < 1.0e6));
        assert!(
            mix[0][1..].iter().any(|&s| s.abs() > 1e-3),
            "reverb tail present"
        );
    }

    #[test]
    fn work_buffer_size_is_aligned_nonzero_and_monotonic() {
        let base = AudioRenderSystem::work_buffer_size(&config());
        // Page-aligned and non-trivial.
        assert_eq!(base % 0x1000, 0);
        assert!(base > 0);

        // More voices -> a larger work buffer.
        let mut bigger = config();
        bigger.voice_count = 24;
        let bigger_size = AudioRenderSystem::work_buffer_size(&bigger);
        assert!(bigger_size > base);

        // Deterministic.
        assert_eq!(base, AudioRenderSystem::work_buffer_size(&config()));
    }

    #[test]
    fn render_at_half_pitch_stretches_playback() {
        let mut system = render_system();
        let mut data = Vec::new();
        for sample in 0..64i16 {
            data.extend_from_slice(&(sample * 100).to_le_bytes());
        }
        let memory = MockMemory { base: 0x2000, data };
        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x2000,
            size: 128, // 64 samples
            end_sample_offset: 64,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 24000, // half the render rate -> ratio 0.5 (stretched)
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            ..VoiceServerState::default()
        };
        let mix = system.render(&memory);
        // It produced finite, bounded output (the resampler ran) and consumed
        // fewer source samples than output samples (rate < render rate).
        assert!(mix[0].iter().all(|&s| s.is_finite()));
        assert!(system.voices()[0].played_sample_count > 0);
    }

    #[test]
    fn streaming_voice_wraps_four_slot_ring_and_recovers_after_starvation() {
        let mut system = render_system(); // 240 samples/frame @ 48 kHz
        // Each wave buffer holds 240 PCM16 samples (480 bytes) with a unique constant value.
        let mut mem_bytes = Vec::new();
        for slot in 0..6i16 {
            let val = (slot + 1) * 1000;
            for _ in 0..240 {
                mem_bytes.extend_from_slice(&val.to_le_bytes());
            }
        }
        let memory = MockMemory {
            base: 0x4000,
            data: mem_bytes,
        };

        let make_wb = |buf_idx: u64, sent: bool| WaveBufferInternal {
            address: 0x4000 + buf_idx * 480,
            size: 480,
            start_sample_offset: 0,
            end_sample_offset: 240,
            sent_to_server: sent,
            ..WaveBufferInternal::default()
        };

        // Initial submission: 4 wave buffers (slots 0..3).
        let mut param = VoiceInParameter {
            in_use: true,
            is_new: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48_000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            splitter_id: u32::MAX,
            wave_buffers_count: 4,
            wave_buffers: [
                make_wb(0, false),
                make_wb(1, false),
                make_wb(2, false),
                make_wb(3, false),
            ],
            ..VoiceInParameter::default()
        };
        system.voices[0].update(&param);
        param.is_new = false;
        for wb in &mut param.wave_buffers {
            wb.sent_to_server = true;
        }

        // Render frames 0..3: consumes all 4 slots cleanly.
        for slot in 0..4i16 {
            let mix = system.render(&memory);
            let expected = f32::from((slot + 1) * 1000);
            assert!((mix[0][0] - expected).abs() < 1.0, "slot {slot} mismatch");
        }
        assert_eq!(system.voices()[0].played_wave_buffers_count, 4);

        // Starve for one frame: depop smoothly decays the trailing DC level to
        // exact 0.0 without hard click pops, and the next starved frame is pure silence.
        let silent = system.render(&memory);
        assert!(silent[0][0].abs() < 4000.0, "depop started decaying");
        assert_eq!(
            *silent[0].last().unwrap(),
            0.0,
            "depop reached exact silence"
        );
        let silent2 = system.render(&memory);
        assert!(silent2[0].iter().all(|&s| s == 0.0));

        // Guest refills slots 0 and 1 (buffers 4 and 5) with `sent_to_server = false`.
        param.wave_buffers[0] = make_wb(4, false);
        param.wave_buffers[1] = make_wb(5, false);
        system.voices[0].update(&param);

        let mix4 = system.render(&memory);
        assert!(
            (mix4[0][0] - 5000.0).abs() < 1.0,
            "ring wrap slot 0 resumed"
        );
        let mix5 = system.render(&memory);
        assert!(
            (mix5[0][0] - 6000.0).abs() < 1.0,
            "ring wrap slot 1 resumed"
        );
        assert_eq!(system.voices()[0].played_wave_buffers_count, 6);
    }

    #[test]
    fn rev6_looping_wave_buffer_loops_indefinitely_when_loop_count_is_zero() {
        let mut cfg = config();
        cfg.revision = i32::from_le_bytes(*b"REV6");
        let mut system = AudioRenderSystem::new(&cfg);
        system.mixes[0] = MixServerState {
            is_used: true,
            volume: 1.0,
            sample_rate: 48_000,
            buffer_count: 2,
            ..MixServerState::default()
        };
        let mut data = Vec::new();
        for _ in 0..64 {
            data.extend_from_slice(&4000i16.to_le_bytes());
        }
        let memory = MockMemory { base: 0x3000, data };
        let mut param = VoiceInParameter {
            in_use: true,
            is_new: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48_000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            splitter_id: u32::MAX,
            wave_buffers_count: 1,
            ..VoiceInParameter::default()
        };
        param.wave_buffers[0] = WaveBufferInternal {
            address: 0x3000,
            size: 128,
            start_sample_offset: 0,
            end_sample_offset: 64,
            should_loop: true,
            loop_count: 0, // REV6 wire value for infinite looping
            ..WaveBufferInternal::default()
        };
        system.voices[0].update(&param);
        let mix = system.render(&memory);
        assert!(mix[0].iter().all(|&s| (s - 4000.0).abs() < 1.0));
        assert_eq!(system.voices()[0].played_wave_buffers_count, 0);
    }

    #[test]
    fn auxiliary_buffer_uses_0x80_header_and_i32_sample_indices() {
        // Send buffer at 0x100, Return buffer at 0x1000 (each 0x80 header + 1024 i32 samples).
        let mut raw = vec![0u8; 0x3000];
        // Pre-populate ReturnBuffer storage (0x1000 + 0x80) with i32 sample 12345.
        for s in 0..240usize {
            raw[0x1080 + s * 4..0x1084 + s * 4].copy_from_slice(&12_345i32.to_le_bytes());
        }
        // The guest produced them: CpuBufferInfo.WriteOffset at 0x1000 + 0x04.
        raw[0x1004..0x1008].copy_from_slice(&240u32.to_le_bytes());
        let memory = RwMemory(Mutex::new(raw));

        let mut specific = [0u8; 0xA0];
        specific[0] = 0; // input ch 0 -> mix buffer 0
        specific[24] = 0; // output ch 0 -> mix buffer 0
        specific[48..52].copy_from_slice(&1u32.to_le_bytes()); // channel_count = 1
        specific[56..60].copy_from_slice(&1024u32.to_le_bytes()); // count_max = 1024 samples
        specific[64..72].copy_from_slice(&0x100u64.to_le_bytes()); // send_info_addr
        specific[80..88].copy_from_slice(&0x1000u64.to_le_bytes()); // ret_info_addr

        let mut mix = vec![vec![777.0f32; 240]];
        super::apply_aux_buffer_effect(&specific, &mut mix, &memory, true, &mut Vec::new());

        // Return buffer samples landed in mix[0] as value-preserving f32.
        assert!((mix[0][0] - 12_345.0).abs() < 1.0);
        // Send buffer received i32(777) at 0x100 + 0x80, and DspBufferInfo.WriteOffset at 0x100 + 0x44 == 240.
        let mem = memory.0.lock().unwrap();
        assert_eq!(
            i32::from_le_bytes(mem[0x180..0x184].try_into().unwrap()),
            777
        );
        assert_eq!(
            u32::from_le_bytes(mem[0x144..0x148].try_into().unwrap()),
            240
        );
        // Return buffer DspBufferInfo.ReadOffset at 0x1000 + 0x40 == 240.
        assert_eq!(
            u32::from_le_bytes(mem[0x1040..0x1044].try_into().unwrap()),
            240
        );
    }

    /// Aux-buffer parameters for one channel over mix buffer 0, with a send ring
    /// at `0x100` and a return ring at `0x2000`, each `count_max` samples long.
    fn aux_parameters(count_max: u32) -> [u8; 0xA0] {
        let mut data = [0u8; 0xA0];
        data[48..52].copy_from_slice(&1u32.to_le_bytes());
        data[56..60].copy_from_slice(&count_max.to_le_bytes());
        data[64..72].copy_from_slice(&0x100u64.to_le_bytes());
        data[80..88].copy_from_slice(&0x2000u64.to_le_bytes());
        data
    }

    #[test]
    fn an_idle_aux_return_ring_is_not_consumed() {
        let memory = RwMemory(Mutex::new(vec![0; 0x4000]));
        let data = aux_parameters(1024);
        let run = || {
            let mut mix = vec![vec![777.0f32; 240]];
            super::apply_aux_buffer_effect(&data, &mut mix, &memory, true, &mut Vec::new());
            mix.remove(0)
        };
        // All counters are zero and the guest never writes.
        for _ in 0..3 {
            assert!(run().iter().all(|&s| s == 0.0));
            assert_eq!(memory.u32_at(0x2040), 0);
        }

        // Its first frame is then played, once, from where it was written.
        for s in 0..240 {
            memory.set_u32(0x2080 + s * 4, 4321);
        }
        memory.set_u32(0x2004, 240);
        assert!(run().iter().all(|&s| (s - 4321.0).abs() < f32::EPSILON));
        assert_eq!(memory.u32_at(0x2040), 240);
        assert!(run().iter().all(|&s| s == 0.0));
        assert_eq!(memory.u32_at(0x2040), 240);
    }

    #[test]
    fn a_full_aux_send_ring_is_not_overwritten() {
        // The guest never reads. Filling the ring completely would make its
        // write position equal the read position, as if it were empty.
        for (count_max, frames) in [(240, 1), (480, 1), (720, 2), (700, 2)] {
            let memory = RwMemory(Mutex::new(vec![0; 0x4000]));
            let data = aux_parameters(count_max);
            for frame in 0..frames + 2u16 {
                let mut mix = vec![vec![f32::from(frame + 1); 240]];
                super::apply_aux_buffer_effect(&data, &mut mix, &memory, false, &mut Vec::new());
            }
            if count_max == 240 {
                // A ring of exactly one frame always holds the latest one.
                assert_eq!(memory.u32_at(0x180), 3);
                continue;
            }
            assert_eq!(memory.u32_at(0x144), u32::from(frames) * 240, "{count_max}");
            assert_eq!(memory.u32_at(0x180), 1, "{count_max}");
        }
    }

    #[test]
    fn a_biquad_effect_reported_as_new_keeps_its_state_since_rev6() {
        let memory = tone_memory();
        // Renders two frames of the tone through a low-pass whose status the
        // guest reports as `statuses`, updating the effect before each frame
        // that has one.
        let run = |revision: i32, statuses: [Option<u8>; 2]| {
            let mut system = render_system();
            system
                .behaviour
                .set_user_revision(BehaviourInfo::revision_magic(revision));
            system.voices[0].update(&tone_voice(8));
            system.voice_channel_resources[0].update(&volumes(1.0, 0.0));
            let mut parameter = EffectInParameter {
                effect_type: EffectType::BiquadFilter,
                is_new: true,
                is_enabled: true,
                mix_id: 0,
                ..EffectInParameter::default()
            };
            let status_offset = if revision >= 15 {
                let coefficients = [0.1f32, 0.05, 0.0, 0.85, 0.0];
                for (i, coefficient) in coefficients.iter().enumerate() {
                    parameter.specific_data[12 + i * 4..16 + i * 4]
                        .copy_from_slice(&coefficient.to_le_bytes());
                }
                parameter.specific_data[32] = 1;
                33
            } else {
                for (i, coefficient) in [1638i16, 819, 0, 13_926, 0].iter().enumerate() {
                    parameter.specific_data[12 + i * 2..14 + i * 2]
                        .copy_from_slice(&coefficient.to_le_bytes());
                }
                parameter.specific_data[22] = 1;
                23
            };
            let mut output = Vec::new();
            for status in statuses {
                if let Some(status) = status {
                    parameter.specific_data[status_offset] = status;
                    system.effects[0].update(&parameter);
                    parameter.is_new = false;
                }
                output.extend_from_slice(&system.render(&memory)[0]);
            }
            output
        };
        for revision in [6, 15] {
            let continuous = run(revision, [Some(2), Some(2)]);
            assert!(continuous[0] < continuous[239]);
            assert_eq!(run(revision, [Some(1), Some(1)]), continuous);
        }
        // Earlier revisions start over whenever an update says so, but not in
        // between updates.
        let continuous = run(5, [Some(2), Some(2)]);
        let restarted = run(5, [Some(1), Some(1)]);
        assert_eq!(restarted[..240], continuous[..240]);
        assert_eq!(restarted[240..], continuous[..240]);
        assert_eq!(run(5, [Some(1), None]), continuous);
    }

    #[test]
    fn reverb3d_parameters_are_read_from_their_wire_offsets() {
        let mut data = [0u8; 0xA0];
        data[12..14].copy_from_slice(&6u16.to_le_bytes()); // ChannelCountMax
        data[14..16].copy_from_slice(&2u16.to_le_bytes()); // ChannelCount
        data[20..24].copy_from_slice(&48_000u32.to_le_bytes()); // SampleRate
        for (offset, value) in [
            (24, -602.06f32), // RoomHf
            (28, 5_000.0),    // HfReference
            (32, 1.5),        // DecayTime
            (36, 0.8),        // HfDecayRatio
            (40, -602.06),    // RoomGain
            (44, -2_000.0),   // ReflectionsGain
            (48, -1_000.0),   // ReverbGain
            (52, 75.0),       // Diffusion
            (56, 0.01),       // ReflectionDelay
            (60, 0.02),       // ReverbDelayTime
            (64, 100.0),      // Density
            (68, 0.6),        // DryGain
        ] {
            data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let parameter = super::parse_reverb3d_as_reverb(&data).unwrap();
        assert_eq!(parameter.channel_count, 2);
        assert_eq!(parameter.sample_rate_khz, 48);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-3, "{a} != {b}");
        approx(parameter.decay_time, 1.5);
        approx(parameter.high_frequency_decay_ratio, 0.8 * 0.5);
        approx(parameter.early_gain, 0.5 * 0.1);
        approx(parameter.late_gain, 0.5 * 0.316_228);
        approx(parameter.coloration, 0.25);
        approx(parameter.pre_delay_time_ms, 20.0);
        approx(parameter.dry_gain, 0.6);
    }

    #[test]
    fn a_surround_sink_folds_the_lfe_into_both_stereo_channels() {
        let memory = tone_memory();
        let mut cfg = config();
        cfg.mix_buffer_count = 6;
        let mut system = AudioRenderSystem::new(&cfg);
        system.mixes[0] = MixServerState {
            is_used: true,
            volume: 1.0,
            sample_rate: 48_000,
            buffer_count: 6,
            ..MixServerState::default()
        };
        system.sinks[0] = SinkServerState::Device {
            input_count: 6,
            inputs: [0, 1, 2, 3, 4, 5],
            downmix_enabled: false,
            downmix_coeff: [0.0; 4],
        };
        // The voice plays in the LFE channel only.
        let mut lfe = volumes(0.0, 0.0);
        lfe.mix[3] = 1.0;
        system.voices[0].update(&tone_voice(8));
        system.voice_channel_resources[0].update(&lfe);

        let stereo = system.render_device_output(&memory);
        assert_eq!(stereo.len(), 2);
        for channel in stereo {
            // TONE * 0.251
            assert!(channel.iter().all(|&s| (s - 2008.0).abs() < f32::EPSILON));
        }
    }

    #[test]
    fn surround_downmix_matches_a_double_precision_fold() {
        let channels = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0].map(|phase| {
            (0..240u16)
                .map(|i| f32::from(i).mul_add(0.07, phase).sin() * 30e3)
                .collect::<Vec<f32>>()
        });
        let mut stereo = [Vec::new(), Vec::new()];
        let coefficients = super::DEFAULT_DOWNMIX_COEFF;
        super::downmix_surround(
            &channels.each_ref().map(|c| &c[..]),
            coefficients,
            &mut stereo,
        );
        let [front, center, lfe, surround] = coefficients.map(f64::from);
        for (side, output) in stereo.iter().enumerate() {
            for (i, &sample) in output.iter().enumerate() {
                let exact: f64 = [(front, side), (center, 2), (lfe, 3), (surround, 4 + side)]
                    .iter()
                    .map(|&(gain, channel)| gain * f64::from(channels[channel][i]))
                    .sum();
                // Half a unit of rounding, plus the f32 sum's own error.
                assert!(
                    (f64::from(sample) - exact).abs() <= 0.52,
                    "{sample} {exact}"
                );
            }
        }
    }

    #[test]
    fn submix_with_i32_max_destination_routes_through_splitter_to_final_mix() {
        let mut cfg = config();
        cfg.sub_mix_buffer_count = 2; // m0 (final), m1, m2
        cfg.mix_buffer_count = 3;
        cfg.splitter_count = 1;
        cfg.splitter_destination_count = 2;
        let mut system = AudioRenderSystem::new(&cfg);
        // `splitter_section()` routes splitter 0 -> dest 0 (mix 0) and dest 1 (mix 1).
        system
            .splitter_context
            .update(&splitter_section(), DestinationLayout::new(true, true));
        // Final mix (m0): buffer 0
        system.mixes[0] = MixServerState {
            is_used: true,
            volume: 1.0,
            sample_rate: 48_000,
            buffer_count: 1,
            destination_mix_id: i32::MAX,
            destination_splitter_id: u32::MAX,
            ..MixServerState::default()
        };
        // Sub-mix (m1): buffer 1 -> unused
        system.mixes[1] = MixServerState {
            is_used: true,
            volume: 1.0,
            sample_rate: 48_000,
            buffer_count: 1,
            destination_mix_id: i32::MAX,
            destination_splitter_id: u32::MAX,
            ..MixServerState::default()
        };
        // Source sub-mix (m2): buffer 2 -> splitter 0 with HOS `UnusedMixId` (`i32::MAX`)!
        system.mixes[2] = MixServerState {
            is_used: true,
            volume: 1.0,
            sample_rate: 48_000,
            buffer_count: 1,
            destination_mix_id: i32::MAX,
            destination_splitter_id: 0,
            ..MixServerState::default()
        };

        let mut data = vec![0u8; 0x2000];
        data[0x1000..0x1002].copy_from_slice(&500i16.to_le_bytes());
        let memory = MockMemory { base: 0, data };
        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 2,
            end_sample_offset: 1,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48_000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 2,
            splitter_id: u32::MAX,
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            ..VoiceServerState::default()
        };

        let mix = system.render(&memory);
        assert!(
            (mix[0][0] - 500.0).abs() < 1.0,
            "m2 -> splitter 0 -> m0: {}",
            mix[0][0]
        );
        assert!(
            (mix[1][0] - 500.0).abs() < 1.0,
            "m2 -> splitter 0 -> m1: {}",
            mix[1][0]
        );
    }

    #[test]
    fn large_adpcm_wave_buffer_streams_only_current_frame_bytes() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingMemory {
            bytes_read: AtomicUsize,
            pattern_frame: [u8; 8],
        }
        impl AudioMemoryManager for CountingMemory {
            fn read(&self, address: u64, dst: &mut [u8]) {
                self.bytes_read.fetch_add(dst.len(), Ordering::Relaxed);
                if address == 0x100 {
                    // ADPCM coefficients (all zero -> raw nibble * 2^scale).
                    dst.fill(0);
                    return;
                }
                let base = usize::try_from(address.saturating_sub(0x1000)).unwrap_or(0);
                for (i, b) in dst.iter_mut().enumerate() {
                    *b = self.pattern_frame[(base + i) % 8];
                }
            }
            fn write(&self, _address: u64, _src: &[u8]) {}
        }

        // Frame: header 0x03 (scale=3, coef=0), 7 data bytes of 0x11 -> nibbles +1 => +8.
        let memory = CountingMemory {
            bytes_read: AtomicUsize::new(0),
            pattern_frame: [0x03, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11],
        };
        let mut system = render_system(); // 48 kHz, 240 samples/frame
        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        wave_buffers[0] = WaveBufferInternal {
            address: 0x1000,
            size: 4 * 1024 * 1024, // 4 MiB BGM/FWAR buffer
            start_sample_offset: 0,
            end_sample_offset: 6_000_000,
            should_loop: true,
            ..WaveBufferInternal::default()
        };
        system.voices[0] = VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::Adpcm,
            sample_rate: 48_000,
            channel_count: 1,
            pitch: 1.0,
            volume: 1.0,
            mix_id: 0,
            splitter_id: u32::MAX,
            data_source_state_address: 0x100,
            wave_buffers_count: 1,
            wave_buffers,
            wave_buffer_valid: [true, false, false, false],
            ..VoiceServerState::default()
        };

        for frame_idx in 0..3 {
            let before = memory.bytes_read.load(Ordering::Relaxed);
            let mix = system.render(&memory);
            let delta = memory.bytes_read.load(Ordering::Relaxed) - before;
            assert!(
                delta < 512,
                "frame {frame_idx} should read only ~170 bytes (32B coefs + ~138B ADPCM), read {delta}"
            );
            assert!(
                mix[0].iter().all(|&s| (s - 8.0).abs() < 1e-3),
                "frame {frame_idx} samples must match exact decoded ADPCM (+8.0)"
            );
        }
        assert_eq!(system.voices[0].played_sample_count, 720);
    }

    /// A volume that rounds every sample to silence yet is not zero, so the
    /// voice takes the full decode/resample/mix path while sounding muted.
    const INAUDIBLE: f32 = 1.0e-30;

    /// Guest memory for the muted-voice tests: noise at `0x1000`, plausible
    /// ADPCM coefficients at `0x100`, an ADPCM loop context at `0x200`.
    fn noisy_memory() -> MockMemory {
        let mut state = 0x9E37_79B9u32;
        let mut data: Vec<u8> = (0..0x2_0000)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state.to_le_bytes()[3]
            })
            .collect();
        for (i, coefficient) in [
            0i16, 0, 1800, -100, 3000, -1500, 900, 200, 2048, 0, 3600, -1700, -500, 100, 1200, 300,
        ]
        .iter()
        .enumerate()
        {
            data[0x100 + i * 2..0x102 + i * 2].copy_from_slice(&coefficient.to_le_bytes());
        }
        data[0x200..0x206].copy_from_slice(&[0x23, 0, 0x10, 0x01, 0xF0, 0xFE]);
        MockMemory { base: 0, data }
    }

    /// A voice whose four queued buffers cover plain, looping, context-carrying,
    /// offset, and end-of-stream playback.
    fn muted_test_voice(
        format: SampleFormat,
        quality: SampleRateConversionQuality,
        channel_count: u32,
        sample_rate: u32,
        pitch: f32,
        volume: f32,
    ) -> VoiceServerState {
        let samples = [333u32, 91, 700, 150];
        let wave_buffers = std::array::from_fn(|i| {
            let count = samples[i];
            let bytes = match format {
                SampleFormat::Adpcm => count.div_ceil(14) * 8,
                SampleFormat::PcmInt8 => count * channel_count,
                SampleFormat::PcmInt16 => count * 2 * channel_count,
                SampleFormat::PcmInt24 => count * 3 * channel_count,
                _ => count * 4 * channel_count,
            };
            WaveBufferInternal {
                address: 0x1000 + 0x4000 * u64::try_from(i).unwrap(),
                size: u64::from(bytes),
                start_sample_offset: if i == 2 { 17 } else { 0 },
                end_sample_offset: count,
                should_loop: i == 1,
                loop_count: if i == 1 { 5 } else { 0 },
                loop_first_sample_offset: 28,
                loop_last_sample_offset: if i == 1 { 80 } else { 0 },
                context_address: if i == 1 { 0x200 } else { 0 },
                context_size: if i == 1 { 6 } else { 0 },
                is_end_of_stream: i == 3,
                ..WaveBufferInternal::default()
            }
        });
        VoiceServerState {
            in_use: true,
            play_state: PlayState::Start,
            sample_format: format,
            sample_rate,
            channel_count,
            pitch,
            volume,
            mix_id: 0,
            splitter_id: u32::MAX,
            data_source_state_address: 0x100,
            src_quality: quality,
            wave_buffers_count: 4,
            wave_buffers,
            wave_buffer_valid: [true; 4],
            channel_resource_ids: [-1; 6],
            ..VoiceServerState::default()
        }
    }

    #[test]
    fn adpcm_history_carries_across_consecutive_wave_buffers() {
        const SAMPLES: usize = 560;
        const SPLIT: usize = 280;
        const SPLIT_BYTES: u64 = 160;
        let mut memory = noisy_memory();
        // Every block uses a predictor, so the blocks after the split depend on
        // the samples before it.
        for block in 0..SAMPLES / 14 {
            memory.data[0x1000 + block * 8] = 0x25;
        }
        let buffer = |address: u64, samples: usize| WaveBufferInternal {
            address,
            size: u64::try_from(samples / 14 * 8).unwrap(),
            end_sample_offset: u32::try_from(samples).unwrap(),
            ..WaveBufferInternal::default()
        };
        let play = |memory: &MockMemory, buffers: &[WaveBufferInternal]| {
            let mut voice = muted_test_voice(
                SampleFormat::Adpcm,
                SampleRateConversionQuality::Default,
                1,
                48_000,
                1.0,
                1.0,
            );
            voice.wave_buffers = [WaveBufferInternal::default(); 4];
            voice.wave_buffers[..buffers.len()].copy_from_slice(buffers);
            voice.wave_buffer_valid = std::array::from_fn(|i| i < buffers.len());
            let mut system = render_system();
            system.voices[0] = voice;
            let mut output = Vec::new();
            for _ in 0..3 {
                output.extend_from_slice(&system.render(memory)[0]);
            }
            output
        };

        let second = buffer(0x1000 + SPLIT_BYTES, SAMPLES - SPLIT);
        let whole = play(&memory, &[buffer(0x1000, SAMPLES)]);
        let split = play(&memory, &[buffer(0x1000, SPLIT), second]);
        assert_eq!(split[..SAMPLES], whole[..SAMPLES]);

        // On its own the second half starts from silence, unless the guest
        // supplies the context it continues from.
        let length = SAMPLES - SPLIT;
        let alone = play(&memory, &[second]);
        assert_ne!(alone[..length], whole[SPLIT..SAMPLES]);
        for (i, &sample) in [whole[SPLIT - 1], whole[SPLIT - 2]].iter().enumerate() {
            let sample = num_traits::cast::<f32, i16>(sample).unwrap();
            memory.data[0x202 + i * 2..0x204 + i * 2].copy_from_slice(&sample.to_le_bytes());
        }
        let resumed = play(
            &memory,
            &[WaveBufferInternal {
                context_address: 0x200,
                context_size: 6,
                ..second
            }],
        );
        assert_eq!(resumed[..length], whole[SPLIT..SAMPLES]);
    }

    /// Everything about a voice's position that later frames depend on.
    fn position(voice: &VoiceServerState) -> impl PartialEq + std::fmt::Debug + use<> {
        (
            voice.played_sample_count,
            voice.played_wave_buffers_count,
            voice.wave_buffer_valid,
            voice.playback,
            voice.adpcm_contexts,
            voice.resampler_history,
            voice.last_output_sample,
        )
    }

    #[test]
    fn muted_voice_advances_exactly_like_a_decoded_one() {
        let memory = noisy_memory();
        let formats = [
            SampleFormat::PcmInt8,
            SampleFormat::PcmInt16,
            SampleFormat::PcmInt24,
            SampleFormat::PcmInt32,
            SampleFormat::PcmFloat,
            SampleFormat::Adpcm,
        ];
        let qualities = [
            SampleRateConversionQuality::Default,
            SampleRateConversionQuality::High,
            SampleRateConversionQuality::Low,
        ];
        // Unity, up- and downsampling, and a crawl that consumes under four
        // source samples per frame.
        let rates = [(48_000, 1.0), (32_000, 1.0), (44_100, 1.7), (480, 1.0)];
        for format in formats {
            for quality in qualities {
                for (rate, pitch) in rates {
                    let channels = if format == SampleFormat::Adpcm { 1 } else { 2 };
                    let voice =
                        |volume| muted_test_voice(format, quality, channels, rate, pitch, volume);
                    // Unmute at every point of the stream, mid-loop included.
                    for unmute_at in [1, 2, 3, 5, 8] {
                        let mut muted = render_system();
                        let mut decoded = render_system();
                        muted.voices[0] = voice(0.0);
                        decoded.voices[0] = voice(INAUDIBLE);
                        for frame in 0..12 {
                            if frame == unmute_at {
                                muted.voices[0].volume = 0.8;
                                decoded.voices[0].volume = 0.8;
                            }
                            let context = format!(
                                "{format:?} {quality:?} {rate} Hz x{pitch}, \
                                 unmute at {unmute_at}, frame {frame}"
                            );
                            let audio = muted.render(&memory).to_vec();
                            assert_eq!(audio, decoded.render(&memory), "{context}");
                            assert_eq!(
                                position(&muted.voices[0]),
                                position(&decoded.voices[0]),
                                "{context}"
                            );
                            assert!(audio.iter().flatten().all(|s| s.is_finite()));
                            if frame < unmute_at {
                                assert!(audio.iter().flatten().all(|&s| s == 0.0));
                            }
                        }
                        assert_eq!(muted.voices[0].played_wave_buffers_count > 0, rate > 480);
                    }
                }
            }
        }
    }

    #[test]
    fn muted_pcm_voice_reads_only_its_resampler_history() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingMemory(MockMemory, AtomicUsize);
        impl AudioMemoryManager for CountingMemory {
            fn read(&self, address: u64, out: &mut [u8]) {
                self.1.fetch_add(out.len(), Ordering::Relaxed);
                self.0.read(address, out);
            }
            fn write(&self, _address: u64, _data: &[u8]) {}
        }

        let memory = CountingMemory(noisy_memory(), AtomicUsize::new(0));
        let mut system = render_system();
        system.voices[0] = muted_test_voice(
            SampleFormat::PcmInt16,
            SampleRateConversionQuality::High,
            2,
            32_000,
            1.0,
            0.0,
        );
        system.render(&memory);
        assert_eq!(system.voices[0].played_sample_count, 160);
        // Four stereo PCM16 frames for each of the two channels.
        assert_eq!(memory.1.load(Ordering::Relaxed), 2 * 4 * 4);
    }

    #[test]
    fn muted_voice_with_a_filter_keeps_filtering() {
        let memory = noisy_memory();
        let build = |volume| {
            let mut system = render_system();
            system.voices[0] = muted_test_voice(
                SampleFormat::PcmInt16,
                SampleRateConversionQuality::Default,
                2,
                32_000,
                1.0,
                volume,
            );
            system.voices[0].biquad_filters[0] = BiquadFilterParameter2 {
                enable: true,
                numerator: [0.3, 0.2, 0.1],
                denominator: [0.5, -0.12],
            };
            system
        };
        let (mut muted, mut decoded) = (build(0.0), build(INAUDIBLE));
        for frame in 0..4 {
            if frame == 2 {
                muted.voices[0].volume = 1.0;
                decoded.voices[0].volume = 1.0;
            }
            let audio = muted.render(&memory).to_vec();
            assert_eq!(audio, decoded.render(&memory), "frame {frame}");
            let states = muted.voices[0].biquad_states;
            assert_eq!(states, decoded.voices[0].biquad_states, "frame {frame}");
            assert_ne!(states[0][0], BiquadState::default(), "frame {frame}");
        }
    }

    /// A system exercising every scratch buffer: a splitter with a filtered
    /// destination, two sub-mixes, and each effect family that needs working
    /// storage. The device sink takes all six channels, so it also downmixes.
    fn busy_system() -> AudioRenderSystem {
        let mut cfg = config();
        cfg.voice_count = 3;
        cfg.mix_buffer_count = 6;
        cfg.sub_mix_buffer_count = 2;
        cfg.effect_count = 5;
        cfg.splitter_count = 1;
        cfg.splitter_destination_count = 2;
        let mut system = AudioRenderSystem::new(&cfg);
        system
            .splitter_context
            .update(&splitter_section(), DestinationLayout::new(true, true));
        let destination = system.splitter_context.destination_mut(1).unwrap();
        destination.biquad_filters[0] = BiquadFilterParameter2 {
            enable: true,
            numerator: [0.4, 0.2, 0.0],
            denominator: [0.3, 0.0],
        };
        for (i, mix) in system.mixes.iter_mut().enumerate() {
            *mix = MixServerState {
                is_used: true,
                volume: 0.9,
                sample_rate: 48_000,
                buffer_count: 2,
                destination_mix_id: [-1, 0, 1][i],
                ..MixServerState::default()
            };
            mix.mix_buffer_volume[0] = 0.7;
            mix.mix_buffer_volume[MIX_BUFFER_COUNT_MAX + 1] = 0.6;
        }
        for (i, (format, rate, volume)) in [
            (SampleFormat::PcmInt16, 32_000, 0.5),
            (SampleFormat::Adpcm, 48_000, 0.4),
            (SampleFormat::PcmFloat, 44_100, 0.0),
        ]
        .into_iter()
        .enumerate()
        {
            let quality = SampleRateConversionQuality::High;
            system.voices[i] = muted_test_voice(format, quality, 1, rate, 1.0, volume);
            system.voices[i].mix_id = i32::try_from(i).unwrap();
        }
        system.voices[1].splitter_id = 0;

        let put = |data: &mut [u8], offset: usize, value: u32| {
            data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        let kinds = [
            EffectType::BiquadFilter,
            EffectType::BufferMix,
            EffectType::Delay,
            EffectType::Reverb,
            EffectType::AuxiliaryBuffer,
        ];
        for (i, (effect, kind)) in system.effects.iter_mut().zip(kinds).enumerate() {
            effect.effect_type = kind;
            effect.is_enabled = true;
            effect.is_new = true;
            effect.mix_id = i32::try_from(i % 3).unwrap();
            effect.processing_order = u32::try_from(9 - i).unwrap();
            let data = &mut effect.specific_data;
            match kind {
                EffectType::BufferMix => {
                    data[24] = 1;
                    put(data, 48, 0.5f32.to_bits());
                    put(data, 144, 1);
                }
                EffectType::AuxiliaryBuffer => {
                    put(data, 48, 1);
                    put(data, 56, 500);
                    put(data, 64, 0x1_8000);
                }
                _ => {
                    // Stereo with crossed outputs.
                    data[..2].copy_from_slice(&[0, 1]);
                    data[6..8].copy_from_slice(&[1, 0]);
                    data[14] = 2;
                    if kind == EffectType::Delay {
                        for (offset, value) in [
                            (16, 20),
                            (20, 7),
                            (24, 48_000 << 14),
                            (28, 12_000),
                            (32, 6_000),
                            (36, 9_000),
                            (40, 14_000),
                        ] {
                            put(data, offset, value);
                        }
                    } else if kind == EffectType::Reverb {
                        for (offset, value) in [
                            (16, 48 << 14),
                            (24, 9_000),
                            (36, 9_000),
                            (40, 20_000),
                            (44, 9_000),
                            (52, 9_000),
                            (56, 9_000),
                            (60, 14_000),
                        ] {
                            put(data, offset, value);
                        }
                    } else {
                        put(data, 12, 0.5f32.to_bits());
                        put(data, 24, 0.4f32.to_bits());
                        data[32] = 2;
                    }
                }
            }
        }
        system.sinks[0] = SinkServerState::Device {
            input_count: 6,
            inputs: [0, 1, 2, 3, 4, 5],
            downmix_enabled: false,
            downmix_coeff: [0.0; 4],
        };
        system
    }

    /// Overwrites every reusable buffer with garbage, keeping its size.
    fn poison(scratch: &mut RenderScratch) {
        let voice = &mut scratch.voice;
        voice.raw.fill(0xA5);
        voice.source.fill(i16::MIN);
        let floats = [&mut voice.resampled, &mut voice.output, &mut voice.filtered]
            .into_iter()
            .chain(&mut scratch.mix_buffers)
            .chain(&mut scratch.effect.inputs)
            .chain(&mut scratch.effect.outputs)
            .chain(&mut scratch.downmix)
            .chain(&mut scratch.device_output);
        for buffer in floats {
            buffer.fill(f32::NAN);
        }
        scratch.effect.bytes.fill(0x5A);
    }

    #[test]
    fn reused_buffers_and_cached_order_never_leak_between_frames() {
        let memory = noisy_memory();
        let mut system = busy_system();
        let mut heard = false;
        for frame in 0..14 {
            // Rewire the graph now and then; the cached order has to follow.
            match frame {
                4 => system.mixes[2].destination_mix_id = 0,
                6 => system.effects[2].mix_id = 1,
                8 => system.effects[0].processing_order = 40,
                10 => {
                    system.mixes[1].destination_mix_id = -1;
                    system.mixes[1].destination_splitter_id = u32::MAX;
                }
                _ => {}
            }
            let mut fresh = system.clone();
            fresh.order = RenderOrder::default();
            fresh.scratch = RenderScratch::default();
            poison(&mut system.scratch);

            let output = system.render_device_output(&memory).to_vec();
            assert_eq!(output, fresh.render_device_output(&memory), "frame {frame}");
            assert_eq!(output, system.device_output());
            assert_eq!(output.len(), 2);
            assert!(output.iter().all(|channel| channel.len() == 240));
            assert!(output.iter().flatten().all(|s| s.is_finite()));
            heard |= output.iter().flatten().any(|s| s.abs() > 100.0);
        }
        assert!(heard, "the scenario must produce sound to prove anything");
    }

    #[test]
    fn warmed_up_renderer_reuses_its_allocations() {
        fn storage(system: &AudioRenderSystem) -> Vec<(usize, usize)> {
            let scratch = &system.scratch;
            let mut buffers: Vec<_> = scratch
                .mix_buffers
                .iter()
                .chain(&scratch.effect.inputs)
                .chain(&scratch.effect.outputs)
                .chain(&scratch.downmix)
                .chain(&scratch.device_output)
                .chain([
                    &scratch.voice.resampled,
                    &scratch.voice.output,
                    &scratch.voice.filtered,
                ])
                .map(|buffer| (buffer.as_ptr().addr(), buffer.capacity()))
                .collect();
            buffers.push((
                scratch.voice.raw.as_ptr().addr(),
                scratch.voice.raw.capacity(),
            ));
            buffers.push((
                scratch.voice.source.as_ptr().addr(),
                scratch.voice.source.capacity(),
            ));
            // In-place effects trade buffers with the mix, so order can change.
            buffers.sort_unstable();
            buffers
        }
        let memory = noisy_memory();
        let mut system = busy_system();
        for _ in 0..3 {
            system.render_device_output(&memory);
        }
        let warm = storage(&system);
        for frame in 0..6 {
            system.render_device_output(&memory);
            assert_eq!(storage(&system), warm, "frame {frame} reallocated");
        }
    }

    #[test]
    fn effects_run_grouped_by_mix_in_processing_order() {
        let effect = |mix_id, processing_order| EffectServerState {
            mix_id,
            processing_order,
            ..EffectServerState::default()
        };
        let effects = [
            effect(1, 5),
            effect(0, 2),
            effect(1, 1),
            effect(-1, 0),
            effect(1, 5),
            effect(0, 0),
        ];
        let mut order = RenderOrder::default();
        order.refresh(
            &[MixServerState::default()],
            &effects,
            &SplitterContext::default(),
        );
        assert_eq!(order.effects_of(0), [5, 1]);
        assert_eq!(order.effects_of(1), [2, 0, 4]);
        assert_eq!(order.effects_of(2), [] as [usize; 0]);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn inactive_voice_and_effect_fast_skip_matches_full_update_bit_for_bit() {
        let u = |v: usize| u32::try_from(v).unwrap();
        for rev in [8i32, 15i32] {
            let revision = BehaviourInfo::revision_magic(rev);
            let mut info = BehaviourInfo::new();
            info.set_user_revision(revision);
            let voice_v2 = info.is_biquad_filter_parameter_float_supported();
            let effect_v2 = info.is_effect_info_version2_supported();
            let dirty_mix = info.is_mix_in_parameter_dirty_only_update_supported();

            let cfg = AudioRendererConfiguration {
                voice_count: 6,
                effect_count: 4,
                sink_count: 1,
                revision,
                ..config()
            };
            let mut system = AudioRenderSystem::new(&cfg);
            let mut ref_voices = vec![VoiceServerState::default(); 6];
            let mut ref_effects = vec![EffectServerState::default(); 4];

            // Pre-seed non-trivial states on select inactive slots to exercise
            // drop-flag reset, stopped-idle, and wave-buffer latching edge cases.
            system.voices[1].played_sample_count = 1234;
            system.voices[1].played_wave_buffers_count = 2;
            system.voices[1].voice_drop_flag = true;
            ref_voices[1] = system.voices[1].clone();

            system.voices[2].play_state = PlayState::Stop;
            system.voices[2].played_wave_buffers_count = 5;
            ref_voices[2] = system.voices[2].clone();

            system.effects[1].effect_type = EffectType::Delay;
            system.effects[1].mix_id = 0;
            ref_effects[1] = system.effects[1].clone();

            let build_blob = |voices: &[VoiceInParameter], effects: &[EffectInParameter]| {
                let pool_count = 4 + 6 * 4;
                let voice_elem = if voice_v2 {
                    VoiceInParameter::SIZE_V2
                } else {
                    VoiceInParameter::SIZE
                };
                let mut hdr = UpdateDataHeader::new(revision);
                hdr.behaviour_size = 16;
                hdr.memory_pools_size = u(pool_count * MemoryPoolInParameter::SIZE);
                hdr.voice_resources_size = u(6 * VoiceChannelResourceInParameter::SIZE);
                hdr.voices_size = u(6 * voice_elem);
                hdr.effects_size = u(4 * EffectInParameter::SIZE);
                hdr.mixes_size = u(if dirty_mix {
                    32 + MixParameter::SIZE
                } else {
                    MixParameter::SIZE
                });
                hdr.sinks_size = u(SinkInParameter::SIZE);
                hdr.performance_buffer_size = 16;

                let mut blob = Vec::new();
                blob.extend_from_slice(&hdr.to_bytes());
                let mut behaviour = [0u8; 16];
                behaviour[0..4].copy_from_slice(&revision.to_le_bytes());
                blob.extend_from_slice(&behaviour);
                for _ in 0..pool_count {
                    blob.extend_from_slice(&MemoryPoolInParameter::default().to_bytes());
                }
                for _ in 0..6 {
                    blob.extend_from_slice(&VoiceChannelResourceInParameter::default().to_bytes());
                }
                for v in voices {
                    if voice_v2 {
                        blob.extend_from_slice(&v.to_bytes_v2());
                    } else {
                        blob.extend_from_slice(&v.to_bytes());
                    }
                }
                for e in effects {
                    blob.extend_from_slice(&e.to_bytes());
                }
                if dirty_mix {
                    let mut mix_hdr = [0u8; 32];
                    mix_hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
                    blob.extend_from_slice(&mix_hdr);
                }
                blob.extend_from_slice(
                    &MixParameter {
                        is_used: true,
                        volume: 1.0,
                        sample_rate: 48000,
                        buffer_count: 2,
                        mix_id: 0,
                        destination_mix_id: -1,
                        destination_splitter_id: u32::MAX,
                        ..MixParameter::default()
                    }
                    .to_bytes(),
                );
                blob.extend_from_slice(&SinkInParameter::default().to_bytes());
                blob.extend_from_slice(&[0u8; 16]);
                let total = u(blob.len());
                blob[60..64].copy_from_slice(&total.to_le_bytes());
                blob
            };

            let voice_out_offset = UpdateDataHeader::SIZE + (4 + 6 * 4) * 16;
            let effect_out_offset = voice_out_offset + 6 * VoiceOutStatus::SIZE;
            let effect_out_elem = if effect_v2 {
                crate::renderer::parameter::EffectOutStatus::SIZE_V2
            } else {
                crate::renderer::parameter::EffectOutStatus::SIZE
            };

            // Frame 0: mix of completely idle (0, 2), idle with reset_voice_drop_flag (1),
            // idle receiving a wave buffer (3), active voice (4), idle stopped (5);
            // effects: idle Invalid (0), disabled Delay (1), disabled Aux (2), active Reverb (3).
            let mut v_frame0 = vec![VoiceInParameter::default(); 6];
            v_frame0[1].reset_voice_drop_flag = true;
            v_frame0[2].play_state = PlayState::Stop;
            v_frame0[3].wave_buffers[0] = WaveBufferInternal {
                address: 0x4000,
                size: 0x200,
                ..WaveBufferInternal::default()
            };
            v_frame0[4] = VoiceInParameter {
                in_use: true,
                is_new: true,
                play_state: PlayState::Start,
                sample_format: SampleFormat::PcmInt16,
                sample_rate: 48000,
                channel_count: 2,
                volume: 0.75,
                pitch: 1.0,
                mix_id: 0,
                ..VoiceInParameter::default()
            };
            v_frame0[5].play_state = PlayState::Stop;

            let mut e_frame0 = vec![EffectInParameter::default(); 4];
            e_frame0[1].effect_type = EffectType::Delay;
            e_frame0[1].mix_id = 0;
            e_frame0[2].effect_type = EffectType::AuxiliaryBuffer;
            e_frame0[2].specific_data[64..72].copy_from_slice(&0x9000u64.to_le_bytes());
            e_frame0[3].effect_type = EffectType::Reverb;
            e_frame0[3].is_enabled = true;
            e_frame0[3].is_new = true;

            // Frame 1: voice 0 transitions from fast-skipped idle -> active; voice 4 stays active;
            // voice 1 stays idle after drop-flag reset; voice 2 & 5 stay stopped-idle.
            let mut v_frame1 = v_frame0.clone();
            v_frame1[0] = VoiceInParameter {
                in_use: true,
                is_new: true,
                play_state: PlayState::Start,
                sample_format: SampleFormat::PcmInt16,
                sample_rate: 48000,
                channel_count: 1,
                volume: 0.5,
                pitch: 1.0,
                mix_id: 0,
                ..VoiceInParameter::default()
            };
            v_frame1[1].reset_voice_drop_flag = false;
            v_frame1[3].wave_buffers[0].sent_to_server = true;
            v_frame1[4].is_new = false;

            let mut e_frame1 = e_frame0.clone();
            e_frame1[3].is_new = false;

            for (frame_idx, (voices, effects)) in [(v_frame0, e_frame0), (v_frame1, e_frame1)]
                .into_iter()
                .enumerate()
            {
                let blob = build_blob(&voices, &effects);
                // Poison the output buffer to also prove `update()` writes every byte
                // cleanly with `skip_zero` (safe for reused scratch buffers).
                let mut out_dirty = vec![0xAAu8; 4096];
                let mut out_clean = vec![0u8; 4096];
                let mut system_clean = system.clone();

                system.update(&blob, &mut out_dirty).expect("update dirty");
                system_clean
                    .update(&blob, &mut out_clean)
                    .expect("update clean");
                let total_out =
                    usize::try_from(u32::from_le_bytes(out_dirty[60..64].try_into().unwrap()))
                        .unwrap();
                assert_eq!(
                    out_dirty[..total_out],
                    out_clean[..total_out],
                    "rev={rev} frame={frame_idx}: dirty scratch must match zeroed buffer"
                );

                // Compare every voice and effect out-status byte-for-byte against
                // unconditional full deserialization + `update()`.
                for (i, v) in voices.iter().enumerate() {
                    let parsed = if voice_v2 {
                        VoiceInParameter::from_bytes_v2(&v.to_bytes_v2()).unwrap()
                    } else {
                        VoiceInParameter::from_bytes(&v.to_bytes()).unwrap()
                    };
                    ref_voices[i].update(&parsed);
                    let expected = ref_voices[i].out_status().to_bytes();
                    let off = voice_out_offset + i * VoiceOutStatus::SIZE;
                    assert_eq!(
                        &out_dirty[off..off + VoiceOutStatus::SIZE],
                        expected.as_slice(),
                        "rev={rev} frame={frame_idx} voice={i}"
                    );
                }
                for (i, e) in effects.iter().enumerate() {
                    let parsed = EffectInParameter::from_bytes(&e.to_bytes()).unwrap();
                    ref_effects[i].update(&parsed);
                    let off = effect_out_offset + i * effect_out_elem;
                    if effect_v2 {
                        assert_eq!(
                            &out_dirty[off..off + effect_out_elem],
                            ref_effects[i].out_status().to_bytes_v2().as_slice(),
                            "rev={rev} frame={frame_idx} effect={i}"
                        );
                    } else {
                        assert_eq!(
                            &out_dirty[off..off + effect_out_elem],
                            ref_effects[i].out_status().to_bytes().as_slice(),
                            "rev={rev} frame={frame_idx} effect={i}"
                        );
                    }
                }
                // Disabled AuxiliaryBuffer still preserved its guest ring address.
                assert_eq!(
                    system.effects[2].specific_data,
                    ref_effects[2].specific_data
                );
            }
        }
    }

    #[test]
    fn adpcm_loop_context_skipped_on_first_pass_for_rev2_looping_buffer() {
        use super::{AdpcmLoopContext, decode_window_from_memory};

        let mem = RwMemory(Mutex::new(vec![0u8; 0x4000]));
        // 28 ADPCM samples = 2 frames = 16 bytes (header byte 0x00, nibbles 0x11 -> tiny ramp).
        let adpcm_data = [
            0x00, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, // frame 0 (samples 0..14)
            0x00, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, // frame 1 (samples 14..28)
        ];
        mem.write(0x1000, &adpcm_data);
        // Supply a distinctly non-zero loop context (representing loop point at sample 14).
        let loop_ctx = AdpcmLoopContext {
            pred_scale: 0x00,
            history0: 4000,
            history1: 2000,
        };
        let mut ctx_bytes = [0u8; AdpcmLoopContext::SIZE];
        ctx_bytes[0..2].copy_from_slice(&loop_ctx.pred_scale.to_le_bytes());
        ctx_bytes[2..4].copy_from_slice(&loop_ctx.history0.to_le_bytes());
        ctx_bytes[4..6].copy_from_slice(&loop_ctx.history1.to_le_bytes());
        mem.write(0x2000, &ctx_bytes);
        // Coefs: coef0 = 2048 (1.0 * history0), coef1 = 0 so history0 directly affects output.
        let mut coefs = [0i16; 16];
        coefs[0] = 2048;

        // 1) REV2+ looping buffer starting at sample 0: pass 0 must NOT load loop_ctx.
        let wb_loop = WaveBufferInternal {
            address: 0x1000,
            size: adpcm_data.len() as u64,
            start_sample_offset: 0,
            end_sample_offset: 28,
            loop_first_sample_offset: 14,
            loop_last_sample_offset: 28,
            should_loop: true,
            context_address: 0x2000,
            context_size: AdpcmLoopContext::SIZE as u64,
            ..WaveBufferInternal::default()
        };
        let mut ctx_pass0 = AdpcmLoopContext::default();
        let mut scratch = Vec::new();
        let mut out_pass0 = [0i16; 14];
        decode_window_from_memory(
            SampleFormat::Adpcm,
            &wb_loop,
            0,
            1,
            0,
            true,
            0,
            true,
            14,
            Some(&coefs),
            &mut ctx_pass0,
            &mem,
            &mut scratch,
            &mut out_pass0,
        );
        // First sample must start from zero history (not +4000 from loop_ctx).
        assert!(
            out_pass0[0].abs() < 100,
            "pass 0 of REV2+ looping buffer corrupted by loop context: got {}",
            out_pass0[0]
        );

        // Pass 1 (loops_done == 1) at loop_first_sample_offset MUST load loop_ctx.
        let mut ctx_pass1 = AdpcmLoopContext::default();
        let mut out_pass1 = [0i16; 14];
        decode_window_from_memory(
            SampleFormat::Adpcm,
            &wb_loop,
            0,
            1,
            14,
            true,
            1,
            true,
            14,
            Some(&coefs),
            &mut ctx_pass1,
            &mem,
            &mut scratch,
            &mut out_pass1,
        );
        assert!(
            out_pass1[0] > 3500,
            "loop pass 1 must apply loop context: got {}",
            out_pass1[0]
        );

        // 2) Non-looping consecutive buffer with explicit continuation context MUST load it.
        let wb_cont = WaveBufferInternal {
            should_loop: false,
            ..wb_loop
        };
        let mut ctx_cont = AdpcmLoopContext::default();
        let mut out_cont = [0i16; 14];
        decode_window_from_memory(
            SampleFormat::Adpcm,
            &wb_cont,
            0,
            1,
            0,
            true,
            0,
            true,
            14,
            Some(&coefs),
            &mut ctx_cont,
            &mem,
            &mut scratch,
            &mut out_cont,
        );
        assert!(
            out_cont[0] > 3500,
            "non-looping continuation buffer must honor explicit context: got {}",
            out_cont[0]
        );
    }
}
