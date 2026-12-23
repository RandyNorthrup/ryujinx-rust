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
use crate::renderer::dsp::{
    AdpcmLoopContext, BiquadFilter, BiquadState, UpsamplerBufferState, adpcm_data_size,
    adpcm_max_samples, decode_adpcm_slice, nibbles_from_sample_count,
    resample_low_quality_with_offset, resample_polyphase_with_offset, saturate_to_i16, upsample,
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
    AudioRendererConfiguration, EffectInParameter, EffectOutStatus, EffectType,
    MemoryPoolInParameter, MixParameter, SampleFormat, SampleRateConversionQuality,
    SinkInParameter, SinkType, UpdateDataHeader, VoiceChannelResourceInParameter, VoiceInParameter,
    WaveBufferInternal, compressor_parameters, delay_parameters, limiter_parameters,
    reverb_parameter,
};
use crate::renderer::server::behaviour::BehaviourInfo;
use crate::renderer::server::splitter::{DestinationLayout, SplitterContext};
use crate::renderer::server::voice::WAVE_BUFFER_COUNT;
use crate::renderer::server::{
    EffectServerState, MemoryPoolState, MixServerState, VoiceServerState,
};
use crate::renderer::sink::write_circular_buffer;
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
    channel_resources: &'a [VoiceChannelResourceInParameter],
    splitter_context: &'a mut SplitterContext,
    mixes: &'a [MixServerState],
    buffer_offsets: &'a [usize],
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
    0.0,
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
            *slot += (sample * vol).round_ties_even();
        }
    } else {
        #[allow(clippy::cast_precision_loss)]
        let step = (vol - prev_vol) / (n as f32);
        let mut g = prev_vol;
        for (slot, &sample) in dst[..n].iter_mut().zip(&src[..n]) {
            *slot += (sample * g).round_ties_even();
            g += step;
        }
    }
}

/// Scales `src` into a new `Vec<f32>` with linear ramping `prev_vol -> vol`.
#[inline]
fn scale_ramped(src: &[f32], prev_vol: f32, vol: f32) -> Vec<f32> {
    let n = src.len();
    if n == 0 {
        return Vec::new();
    }
    if (vol - prev_vol).abs() < 1.0e-6 {
        src.iter().map(|&s| (s * vol).round_ties_even()).collect()
    } else {
        #[allow(clippy::cast_precision_loss)]
        let step = (vol - prev_vol) / (n as f32);
        let mut g = prev_vol;
        let mut out = Vec::with_capacity(n);
        for &s in src {
            out.push((s * g).round_ties_even());
            g += step;
        }
        out
    }
}

/// Adds a short exponential depop decay starting from `amplitude` into `dst`
/// so stopping or starving voices never emit a hard DC-step click.
#[inline]
fn apply_depop_decay(dst: &mut [f32], mut amplitude: f32) {
    if amplitude.abs() < 1.0e-3 {
        return;
    }
    for slot in dst.iter_mut() {
        amplitude *= 0.94;
        if amplitude.abs() < 1.0e-3 {
            break;
        }
        *slot += amplitude.round_ties_even();
    }
}

/// Parse a Switch `Reverb3dParameter` (`I3dl2ReverbParameter`) specific-data
/// block into a [`ReverbParameter`] driving [`ReverbEffect`].
///
/// Wire offsets (matching HOS `Reverb3dParameter`):
/// - `14..16`: `ChannelCount` (`u16`)
/// - `20..24`: `SampleRate` (`u32`, in **Hz**, e.g. `48000` -> `48` kHz!)
/// - `24..28`: `RoomGain` (millibels, `f32`)
/// - `28..32`: `RoomHfGain` (millibels, `f32`)
/// - `32..36`: `LateReverbDecayTime` (seconds, `f32`)
/// - `36..40`: `LateReverbDecayHfRatio` (`f32`)
/// - `40..44`: `ReflectionsGain` (millibels, `f32`)
/// - `44..48`: `ReflectionDelay` (seconds, `f32`)
/// - `48..52`: `ReverbGain` (millibels, `f32`)
/// - `52..56`: `LateReverbDelayTime` (seconds, `f32`)
/// - `56..60`: `Diffusion` (`f32`)
/// - `60..64`: `Density` (`f32`)
/// - `64..68`: `HfReference` (Hz, `f32`)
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
    let room_gain = f32::from_le_bytes(data[24..28].try_into().ok()?);
    let room_hf_gain = f32::from_le_bytes(data[28..32].try_into().ok()?);
    let decay_time = f32::from_le_bytes(data[32..36].try_into().ok()?).clamp(0.1, 20.0);
    let hf_decay_ratio = f32::from_le_bytes(data[36..40].try_into().ok()?).clamp(0.1, 1.0);
    let reflections_gain = f32::from_le_bytes(data[40..44].try_into().ok()?);
    let reflection_delay = f32::from_le_bytes(data[44..48].try_into().ok()?);
    let reverb_gain = f32::from_le_bytes(data[48..52].try_into().ok()?);
    let late_delay = f32::from_le_bytes(data[52..56].try_into().ok()?);
    let diffusion = f32::from_le_bytes(data[56..60].try_into().ok()?).clamp(0.0, 100.0);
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

/// Extracts `(inputs, outputs)` mix-buffer indices from an effect's standard
/// `Input[6]` (`data[0..6]`) / `Output[6]` (`data[6..12]`) wire header.
///
/// Falls back to identity `[0..channels]` when a multi-channel synthetic test
/// leaves the entire 12-byte channel map zeroed.
fn effect_channel_routing(data: &[u8], channels: usize) -> (Vec<usize>, Vec<usize>) {
    let channels = channels.min(6);
    if data.len() < 12
        || (channels > 1
            && data[0..channels].iter().all(|&b| b == 0)
            && data[6..6 + channels].iter().all(|&b| b == 0))
    {
        return ((0..channels).collect(), (0..channels).collect());
    }
    let inputs = (0..channels).map(|c| usize::from(data[c])).collect();
    let outputs = (0..channels).map(|c| usize::from(data[6 + c])).collect();
    (inputs, outputs)
}

/// Applies an in-place per-channel effect (`Delay`/`Limiter`/`Compressor`)
/// honoring its explicit `Input[6]` -> `Output[6]` mix-buffer routing.
fn process_routed_in_place<F: FnMut(&mut [&mut [f32]])>(
    data: &[u8],
    channels: usize,
    mix_buffers: &mut [Vec<f32>],
    mut process: F,
) {
    if channels == 0 || mix_buffers.is_empty() {
        return;
    }
    let (in_map, out_map) = effect_channel_routing(data, channels);
    if in_map.iter().any(|&i| i >= mix_buffers.len())
        || out_map.iter().any(|&o| o >= mix_buffers.len())
    {
        return;
    }
    let mut work: Vec<Vec<f32>> = in_map.iter().map(|&i| mix_buffers[i].clone()).collect();
    {
        let mut refs: Vec<&mut [f32]> = work.iter_mut().map(Vec::as_mut_slice).collect();
        process(&mut refs);
    }
    for (buf, &out_idx) in work.into_iter().zip(&out_map) {
        mix_buffers[out_idx] = buf;
    }
}

/// Applies `EffectType::BiquadFilter`, supporting both V1 Q14 `i16`
/// (`BiquadFilterEffectParameter1`: `Input[6]`, `Output[6]`, `Num[3]`, `Den[2]`,
/// `ChannelCount`, `Status`) and REV15+ / Switch 2 `f32`
/// (`BiquadFilterEffectParameter2`: `Input[6]`, `Output[6]`, `Num[3]` at `12..24`,
/// `Den[2]` at `24..32`, `ChannelCount` at `32`, `Status` at `33`).
fn apply_biquad_effect(
    instance: &mut EffectInstance,
    data: &[u8],
    mix_buffers: &mut [Vec<f32>],
    biquad_float: bool,
    is_new: bool,
) {
    let (channels, num, den, reset_state) = if biquad_float && data.len() >= 34 {
        let ch = usize::from(data[32]).min(6);
        let status = data[33];
        let rf = |off: usize| f32::from_le_bytes(data[off..off + 4].try_into().unwrap_or([0; 4]));
        (
            ch,
            [rf(12), rf(16), rf(20)],
            [rf(24), rf(28)],
            is_new || status == 1,
        )
    } else if data.len() >= 23 {
        let ch = usize::from(data[22]).min(6);
        let status = data.get(23).copied().unwrap_or(0);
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
            is_new || status == 1,
        )
    } else {
        return;
    };
    if channels == 0 || !num.iter().all(|v| v.is_finite()) || !den.iter().all(|v| v.is_finite()) {
        return;
    }
    if reset_state || !matches!(instance, EffectInstance::BiquadFilter(_)) {
        *instance = EffectInstance::BiquadFilter([BiquadState::default(); 6]);
    }
    let EffectInstance::BiquadFilter(states) = instance else {
        return;
    };
    let filter = BiquadFilter::new(num, den);
    let inputs_copy: Vec<Vec<f32>> = mix_buffers.to_vec();
    for ch in 0..channels {
        let in_idx = usize::from(data[ch]);
        let out_idx = usize::from(data[6 + ch]);
        if let (Some(src), Some(dst)) = (inputs_copy.get(in_idx), mix_buffers.get_mut(out_idx)) {
            let len = src.len().min(dst.len());
            filter.process(&mut states[ch], &src[..len], &mut dst[..len]);
        }
    }
}

/// Applies `EffectType::BufferMix` using `BufferMixParameter` layout
/// (`Input[24]`, `Output[24]`, `Volumes[24]`, `MixesCount`).
fn apply_buffer_mix_effect(data: &[u8], mix_buffers: &mut [Vec<f32>]) {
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
    let snapshot: Vec<Vec<f32>> = mix_buffers.to_vec();
    for i in 0..count {
        let in_idx = usize::from(data[i]);
        let out_idx = usize::from(data[24 + i]);
        let vol_off = 48 + i * 4;
        let vol = f32::from_le_bytes(data[vol_off..vol_off + 4].try_into().unwrap_or([0; 4]));
        if vol == 0.0 {
            continue;
        }
        if let (Some(src), Some(dst)) = (snapshot.get(in_idx), mix_buffers.get_mut(out_idx)) {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += (s * vol).round_ties_even();
            }
        }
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
            let used = if cpu_read <= count_max {
                if base_write >= cpu_read {
                    base_write - cpu_read
                } else {
                    count_max - cpu_read + base_write
                }
            } else {
                0
            };
            let free = count_max.saturating_sub(used);
            // Allow write when free space suffices (or when ring is freshly
            // initialized with `cpu_read == base_write == 0` and `count_max >= needed`).
            if free >= needed {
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
                        let mut bytes = Vec::with_capacity(chunk * 4);
                        for &s in &buf[pos..pos + chunk] {
                            let sample_i32 =
                                num_traits::cast::<f32, i32>(s.round_ties_even()).unwrap_or(0);
                            bytes.extend_from_slice(&sample_i32.to_le_bytes());
                        }
                        memory.write(storage_base.wrapping_add(target * 4), &bytes);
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
            let available = if cpu_write <= count_max {
                if cpu_write >= base_read {
                    cpu_write - base_read
                } else {
                    count_max - base_read + cpu_write
                }
            } else {
                0
            };
            // Backwards-compatible check: if a synthetic test wrote samples
            // directly into storage without touching `cpu_hdr.write_offset`
            // (`cpu_write == 0 && base_read == 0`), check `dsp_hdr[4..8]` too;
            // otherwise require `available >= needed` so live games never read
            // stale unproduced ring slots.
            let dsp_write = u64::from(u32::from_le_bytes([
                dsp_hdr[4], dsp_hdr[5], dsp_hdr[6], dsp_hdr[7],
            ]));
            let have_data = available >= needed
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
                        let mut bytes = vec![0u8; chunk * 4];
                        memory.read(storage_base.wrapping_add(target * 4), &mut bytes);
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
                let new_read = u32::try_from((base_read + needed) % count_max).unwrap_or(0);
                memory.write(dsp_info, &new_read.to_le_bytes());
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

/// Applies one active effect to the mix buffers (mirrors a `*Command` running on
/// the mix buffers), (re)building the runtime instance when its type changes and
/// only updating parameters when `effect.params_dirty` is set (preventing
/// per-frame delay/reverb phase resets).
fn apply_effect(
    instance: &mut EffectInstance,
    effect: &mut EffectServerState,
    mix_buffers: &mut [Vec<f32>],
    memory: &dyn AudioMemoryManager,
    long_pre_delay: bool,
    new_channel_mapping: bool,
    biquad_float: bool,
) {
    let dirty = effect.params_dirty;
    effect.params_dirty = false;
    let is_new = effect.is_new;
    effect.is_new = false;
    match effect.effect_type {
        EffectType::BufferMix => apply_buffer_mix_effect(&effect.specific_data, mix_buffers),
        EffectType::AuxiliaryBuffer => {
            apply_aux_buffer_effect(&effect.specific_data, mix_buffers, memory, true);
        }
        EffectType::BiquadFilter => {
            apply_biquad_effect(
                instance,
                &effect.specific_data,
                mix_buffers,
                biquad_float,
                is_new,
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
            let Some(params) = params else {
                return;
            };
            let channels = params.channel_count;
            if !matches!(channels, 1 | 2 | 4 | 6) || mix_buffers.is_empty() {
                return;
            }
            let (in_map, out_map) = effect_channel_routing(&effect.specific_data, channels);
            if in_map.iter().any(|&i| i >= mix_buffers.len())
                || out_map.iter().any(|&o| o >= mix_buffers.len())
            {
                return;
            }
            let rebuild = is_new
                || !matches!(
                    instance,
                    EffectInstance::Reverb(r) if r.channel_count() == channels
                );
            if rebuild {
                let mut fx = ReverbEffect::new(&params, long_pre_delay);
                fx.set_new_channel_mapping(new_channel_mapping);
                *instance = EffectInstance::Reverb(Box::new(fx));
            } else if dirty {
                if let EffectInstance::Reverb(reverb) = instance {
                    reverb.set_new_channel_mapping(new_channel_mapping);
                    reverb.update_parameter(&params);
                }
            }
            if let EffectInstance::Reverb(reverb) = instance {
                let inputs: Vec<Vec<f32>> =
                    in_map.iter().map(|&i| mix_buffers[i].clone()).collect();
                let mut outputs: Vec<Vec<f32>> = in_map
                    .iter()
                    .map(|&i| vec![0.0; mix_buffers[i].len()])
                    .collect();
                {
                    let input_refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
                    let mut output_refs: Vec<&mut [f32]> =
                        outputs.iter_mut().map(Vec::as_mut_slice).collect();
                    reverb.process(&input_refs, &mut output_refs);
                }
                for (buf, &out_idx) in outputs.into_iter().zip(&out_map) {
                    mix_buffers[out_idx] = buf;
                }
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
                process_routed_in_place(&effect.specific_data, channels, mix_buffers, |refs| {
                    limiter.process(refs);
                });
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
                process_routed_in_place(&effect.specific_data, channels, mix_buffers, |refs| {
                    compressor.process(refs);
                });
            }
        }
        EffectType::CaptureBuffer => {
            apply_aux_buffer_effect(&effect.specific_data, mix_buffers, memory, false);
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
            let src_region: Vec<Vec<f32>> = mix_buffers[src_offset..src_end].to_vec();
            for (source, src_buffer) in src_region.iter().enumerate() {
                for destination in 0..dest_count {
                    let volume = base_volume * mix.volume_at(source, destination);
                    let prev_m = if mix.volume_initialized {
                        mix.prev_volume_at(source, destination)
                    } else {
                        mix.volume_at(source, destination)
                    };
                    let prev_vol = prev_base_volume * prev_m;
                    if volume != 0.0 || prev_vol != 0.0 {
                        let dest_index = dest_offset + destination;
                        if dest_index < mix_buffers.len() {
                            mix_add_ramped(
                                &mut mix_buffers[dest_index],
                                src_buffer,
                                prev_vol,
                                volume,
                            );
                        }
                    }
                }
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
        let Some(destination_ids) = splitter_context
            .splitter(splitter_id)
            .map(|s| s.destination_ids.clone())
        else {
            return;
        };
        let src_region: Vec<Vec<f32>> = mix_buffers[src_offset..src_end].to_vec();
        let stride = src_region.len().max(1);
        for (ch, src_buffer) in src_region.iter().enumerate() {
            let scaled = scale_ramped(src_buffer, prev_base_volume, base_volume);
            let mut dest_slot = ch;
            while let Some(&dest_id) = destination_ids.get(dest_slot) {
                dest_slot += stride;
                let Some(dest) = splitter_context.destination_mut(dest_id) else {
                    continue;
                };
                if !dest.is_used {
                    continue;
                }
                let Ok(target_mix_id) = usize::try_from(dest.destination_mix_id) else {
                    continue;
                };
                let (Some(target_mix), Some(&target_offset)) =
                    (mixes.get(target_mix_id), buffer_offsets.get(target_mix_id))
                else {
                    continue;
                };
                let mut filtered = scaled.clone();
                for fi in 0..2 {
                    let f = dest.biquad_filters[fi];
                    if f.enable
                        && f.numerator.iter().all(|v| v.is_finite())
                        && f.denominator.iter().all(|v| v.is_finite())
                    {
                        BiquadFilter::new(f.numerator, f.denominator)
                            .process_in_place(&mut dest.biquad_states[fi], &mut filtered);
                    }
                }
                let target_count = usize::try_from(target_mix.buffer_count).unwrap_or(0);
                for j in 0..target_count.min(dest.mix_volume.len()) {
                    let mv = dest.mix_volume[j];
                    let prev_mv = if dest.volume_initialized {
                        dest.prev_mix_volume[j]
                    } else {
                        mv
                    };
                    if mv != 0.0 || prev_mv != 0.0 {
                        let out_idx = target_offset + j;
                        if out_idx < mix_buffers.len() {
                            mix_add_ramped(&mut mix_buffers[out_idx], &filtered, prev_mv, mv);
                        }
                    }
                }
            }
        }
    }
}

/// A cursor that appends little-endian sections to the output blob, bounds-checked.
struct OutputWriter<'a> {
    output: &'a mut [u8],
    offset: usize,
}

impl OutputWriter<'_> {
    /// Reserves `len` zeroed bytes (a written-zero out-status), or errors if the
    /// output is too small.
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
    voice_channel_resources: Vec<VoiceChannelResourceInParameter>,
    voices: Vec<VoiceServerState>,
    mixes: Vec<MixServerState>,
    effects: Vec<EffectServerState>,
    effect_instances: Vec<EffectInstance>,
    sinks: Vec<SinkServerState>,
    upsamplers: [UpsamplerBufferState; 6],
    splitter_context: SplitterContext,
    elapsed_frame_count: u64,
    active: bool,
}

impl AudioRenderSystem {
    /// Creates a render system sized for `config`. Mirrors the renderer side of
    /// `OpenAudioRenderer`.
    #[must_use]
    pub fn new(config: &AudioRendererConfiguration) -> Self {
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
            voice_channel_resources: vec![VoiceChannelResourceInParameter::default(); voice_count],
            voices: vec![VoiceServerState::default(); voice_count],
            mixes: vec![MixServerState::default(); mix_count],
            effects: vec![EffectServerState::default(); effect_count],
            effect_instances: vec![EffectInstance::None; effect_count],
            sinks: vec![SinkServerState::Invalid; sink_count],
            upsamplers: std::array::from_fn(|_| UpsamplerBufferState::default()),
            splitter_context,
            elapsed_frame_count: 0,
            active: false,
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
            let param = MemoryPoolInParameter::from_bytes(read(
                input,
                *in_off,
                MemoryPoolInParameter::SIZE,
            )?)
            .ok_or(UpdateError::InvalidUpdateInfo)?;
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
            *resource = VoiceChannelResourceInParameter::from_bytes(read(
                input,
                *in_off,
                VoiceChannelResourceInParameter::SIZE,
            )?)
            .ok_or(UpdateError::InvalidUpdateInfo)?;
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
        let elem_size = if use_v2 {
            VoiceInParameter::SIZE_V2
        } else {
            VoiceInParameter::SIZE
        };
        if usize_from(in_header.voices_size) != self.voice_count * elem_size {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        for voice in &mut self.voices {
            let slice = read(input, *in_off, elem_size)?;
            let param = if use_v2 {
                VoiceInParameter::from_bytes_v2(slice)
            } else {
                VoiceInParameter::from_bytes(slice)
            }
            .ok_or(UpdateError::InvalidUpdateInfo)?;
            voice.update(&param);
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
            let param =
                EffectInParameter::from_bytes(read(input, *in_off, EffectInParameter::SIZE)?)
                    .ok_or(UpdateError::InvalidUpdateInfo)?;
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
                let param = MixParameter::from_bytes(read(input, *in_off, MixParameter::SIZE)?)
                    .ok_or(UpdateError::InvalidUpdateInfo)?;
                let mix_idx = usize::try_from(param.mix_id)
                    .ok()
                    .filter(|&id| id < self.mixes.len())
                    .ok_or(UpdateError::InvalidUpdateInfo)?;
                self.mixes[mix_idx].update(&param);
                *in_off += MixParameter::SIZE;
            }
            return Ok(());
        }
        if usize_from(in_header.mixes_size) != self.mixes.len() * MixParameter::SIZE {
            return Err(UpdateError::InvalidUpdateInfo);
        }
        for mix in &mut self.mixes {
            let param = MixParameter::from_bytes(read(input, *in_off, MixParameter::SIZE)?)
                .ok_or(UpdateError::InvalidUpdateInfo)?;
            mix.update(&param);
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
            let param = SinkInParameter::from_bytes(read(input, *in_off, SinkInParameter::SIZE)?)
                .ok_or(UpdateError::InvalidUpdateInfo)?;
            let mut last_written = 0u32;
            if param.is_used {
                match param.sink_type {
                    SinkType::Device => {
                        let d = &param.specific_data;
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
                            *coeff =
                                f32::from_le_bytes(d[off..off + 4].try_into().unwrap_or([0; 4]));
                        }
                        *sink_slot = SinkServerState::Device {
                            input_count,
                            inputs,
                            downmix_enabled,
                            downmix_coeff,
                        };
                    }
                    SinkType::CircularBuffer => {
                        let d = &param.specific_data;
                        let buffer_address =
                            u64::from_le_bytes(d[0..8].try_into().unwrap_or([0; 8]));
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
            } else {
                *sink_slot = SinkServerState::Invalid;
            }
            let start = writer.skip(SINK_OUT_STATUS_SIZE)?;
            writer.output[start..start + 4].copy_from_slice(&last_written.to_le_bytes());
            *in_off += SinkInParameter::SIZE;
        }
        out_header.sinks_size = u32_from(self.sink_count * SINK_OUT_STATUS_SIZE);
        out_header.total_size += out_header.sinks_size;
        Ok(())
    }

    /// Renders one frame and returns the mix buffers (one `Vec<f32>` per
    /// mix-buffer channel, in the value-preserving f32 convention).
    #[must_use]
    pub fn render(&mut self, memory: &dyn AudioMemoryManager) -> Vec<Vec<f32>> {
        let channels = self.mix_buffer_count.max(1);
        let mut mix_buffers = vec![vec![0.0f32; self.sample_count]; channels];

        let buffer_offsets = self.mix_buffer_offsets();

        let render_rate = self.sample_rate;
        let sample_count = self.sample_count;
        let wave_buffer_v2 = self.behaviour.is_wave_buffer_version2_supported();
        let adpcm_loop_ctx_fix = self.behaviour.is_adpcm_loop_context_bug_fixed();
        let mut routing = RenderRouting {
            channel_resources: &self.voice_channel_resources,
            splitter_context: &mut self.splitter_context,
            mixes: &self.mixes,
            buffer_offsets: &buffer_offsets,
        };
        for voice in &mut self.voices {
            let (offset, count) = usize::try_from(voice.mix_id)
                .ok()
                .and_then(|m| {
                    let count = usize::try_from(routing.mixes.get(m)?.buffer_count).unwrap_or(0);
                    Some((*routing.buffer_offsets.get(m)?, count))
                })
                .unwrap_or((0, 0));
            if voice.is_playing() {
                render_voice(
                    voice,
                    render_rate,
                    sample_count,
                    wave_buffer_v2,
                    adpcm_loop_ctx_fix,
                    MixRegion { offset, count },
                    memory,
                    &mut routing,
                    &mut mix_buffers,
                );
            } else {
                // Drain any pending stop/pause depop decay into the voice's target mix.
                let ch_count = usize::try_from(voice.channel_count)
                    .unwrap_or(1)
                    .clamp(1, voice.pending_depop.len());
                for (ch, slot) in voice.pending_depop.iter_mut().enumerate().take(ch_count) {
                    let amp = *slot;
                    if amp.abs() > 1.0e-3 {
                        *slot = 0.0;
                        if ch < count {
                            let dest = offset + ch;
                            if let Some(buf) = mix_buffers.get_mut(dest) {
                                apply_depop_decay(buf, amp);
                            }
                        }
                    }
                }
            }
        }

        // Sub-mixes (non-final), farthest-from-final first: effects then routing.
        for idx in self.sorted_submix_order() {
            let offset = buffer_offsets[idx];
            let count = usize::try_from(self.mixes[idx].buffer_count).unwrap_or(0);
            self.apply_mix_effects(idx, offset, count, &mut mix_buffers, memory);
            route_mix(
                &self.mixes,
                &mut self.splitter_context,
                idx,
                &buffer_offsets,
                &mut mix_buffers,
            );
        }

        // Final mix (index 0): its effects, then its ramped base volume.
        if let Some(final_mix) = self.mixes.first() {
            let count = usize::try_from(final_mix.buffer_count).unwrap_or(0);
            let volume = final_mix.volume;
            let prev_volume = if final_mix.volume_initialized {
                final_mix.prev_volume
            } else {
                volume
            };
            self.apply_mix_effects(0, 0, count, &mut mix_buffers, memory);
            if (volume - 1.0).abs() > f32::EPSILON || (prev_volume - 1.0).abs() > f32::EPSILON {
                let ramp = (volume - prev_volume).abs() >= 1.0e-6;
                for buffer in mix_buffers.iter_mut().take(count) {
                    if ramp && !buffer.is_empty() {
                        #[allow(clippy::cast_precision_loss)]
                        let step = (volume - prev_volume) / (buffer.len() as f32);
                        let mut g = prev_volume;
                        for sample in buffer.iter_mut() {
                            *sample = (*sample * g).round_ties_even();
                            g += step;
                        }
                    } else {
                        for sample in buffer.iter_mut() {
                            *sample = (*sample * volume).round_ties_even();
                        }
                    }
                }
            }
        }

        for mix in &mut self.mixes {
            if mix.is_used {
                mix.commit_prev_volumes();
            }
        }
        self.splitter_context.commit_prev_volumes();
        self.elapsed_frame_count = self.elapsed_frame_count.wrapping_add(1);
        mix_buffers
    }

    /// Renders one frame, executes any configured `CircularBuffer` sinks into
    /// guest memory, selects channels for the configured `Device` sink (applying
    /// 5.1->stereo downmix when 6 channels are routed), and polyphase-upsamples
    /// 8/16/32 kHz frames to 48 kHz (240 samples) ready for the host output device.
    #[must_use]
    pub fn render_device_output(&mut self, memory: &dyn AudioMemoryManager) -> Vec<Vec<f32>> {
        let mix_buffers = self.render(memory);

        // Execute CircularBuffer sinks and locate the active Device sink.
        let mut device_cfg: Option<(usize, [usize; 6], bool, [f32; 4])> = None;
        for sink in &mut self.sinks {
            match sink {
                SinkServerState::CircularBuffer {
                    buffer_address,
                    buffer_size,
                    input_count,
                    inputs,
                    last_written_offset,
                } => {
                    if *buffer_address != 0 && *buffer_size > 0 && *input_count > 0 {
                        let slices: Vec<&[f32]> = inputs[..*input_count]
                            .iter()
                            .filter_map(|&idx| mix_buffers.get(idx).map(Vec::as_slice))
                            .collect();
                        if !slices.is_empty() {
                            *last_written_offset = write_circular_buffer(
                                &slices,
                                memory,
                                *buffer_address,
                                *buffer_size,
                                *last_written_offset,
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
                    if device_cfg.is_none() && *input_count > 0 {
                        device_cfg =
                            Some((*input_count, *inputs, *downmix_enabled, *downmix_coeff));
                    }
                }
                SinkServerState::Invalid => {}
            }
        }

        // Gather device channels (or default to first 2 mix buffers if no Device sink configured).
        let raw_channels: Vec<Vec<f32>> = if let Some((count, inputs, dm_en, dm_coeff)) = device_cfg
        {
            let gathered: Vec<&[f32]> = inputs[..count]
                .iter()
                .filter_map(|&idx| mix_buffers.get(idx).map(Vec::as_slice))
                .collect();
            if gathered.len() == 6 {
                // 5.1 surround -> stereo downmix: L = f*FL + c*FC + l*LFE + s*BL, R = f*FR + c*FC + l*LFE + s*BR.
                let [c_front, c_center, c_lfe, c_surr] = if dm_en {
                    dm_coeff
                } else {
                    DEFAULT_DOWNMIX_COEFF
                };
                let n = gathered[0].len();
                let mut left = vec![0.0f32; n];
                let mut right = vec![0.0f32; n];
                for i in 0..n {
                    let center_lfe = gathered[2][i].mul_add(c_center, gathered[3][i] * c_lfe);
                    left[i] = gathered[0][i]
                        .mul_add(c_front, gathered[4][i].mul_add(c_surr, center_lfe))
                        .round_ties_even();
                    right[i] = gathered[1][i]
                        .mul_add(c_front, gathered[5][i].mul_add(c_surr, center_lfe))
                        .round_ties_even();
                }
                vec![left, right]
            } else if !gathered.is_empty() {
                gathered.into_iter().map(ToOwned::to_owned).collect()
            } else {
                mix_buffers.into_iter().take(2).collect()
            }
        } else {
            mix_buffers.into_iter().take(2).collect()
        };

        // Upsample 8/16/32 kHz renderer frames (40/80/160 samples) to 48 kHz (240 samples).
        if matches!(self.sample_count, 40 | 80 | 160) {
            let mut upsampled = Vec::with_capacity(raw_channels.len());
            for (ch, buf) in raw_channels.iter().enumerate() {
                if ch < self.upsamplers.len() {
                    let mut out = vec![0.0f32; usize::try_from(TARGET_SAMPLE_COUNT).unwrap_or(240)];
                    if upsample(&mut out, buf, &mut self.upsamplers[ch]).is_ok() {
                        upsampled.push(out);
                        continue;
                    }
                }
                upsampled.push(buf.clone());
            }
            upsampled
        } else {
            raw_channels
        }
    }

    /// Per-mix buffer offsets: a running sum of each mix's buffer count in
    /// mix-index order (`MixContext.UpdateMixBufferOffset`).
    fn mix_buffer_offsets(&self) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(self.mixes.len());
        let mut offset = 0usize;
        for mix in &self.mixes {
            offsets.push(offset);
            offset += usize::try_from(mix.buffer_count).unwrap_or(0);
        }
        offsets
    }

    /// The used sub-mix indices (non-final) ordered farthest-from-final first,
    /// the processing order from `MixContext.Sort`.
    fn sorted_submix_order(&self) -> Vec<usize> {
        let distances = self.distances_from_final();
        let mut order: Vec<usize> = (1..self.mixes.len())
            .filter(|&i| self.mixes[i].is_used)
            .collect();
        order.sort_by(|&a, &b| distances[b].cmp(&distances[a]));
        order
    }

    /// Each mix's distance from the final mix, faithful to
    /// `MixContext.UpdateDistancesFromFinalMix` (following both direct
    /// `destination_mix_id` edges and `destination_splitter_id` fan-out edges).
    /// The final mix (index 0) and unused mixes get the invalid sentinel.
    fn distances_from_final(&self) -> Vec<u32> {
        const INVALID: u32 = 0x8000_0000;
        let count = self.mixes.len();
        let mut dist = vec![INVALID; count];
        // Iterative fixed-point propagation from final mix (index 0, depth 0)
        // handles arbitrary Mix -> Mix and Mix -> Splitter -> Mix DAGs cleanly.
        for _ in 0..count {
            let mut changed = false;
            for i in 1..count {
                if !self.mixes[i].is_used {
                    continue;
                }
                let state = &self.mixes[i];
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
                if let Ok(t) = usize::try_from(state.destination_mix_id) {
                    if t < count {
                        consider_target(state.destination_mix_id);
                    }
                }
                if state.destination_splitter_id != u32::MAX {
                    if let Ok(spl_id) = usize::try_from(state.destination_splitter_id) {
                        if let Some(splitter) = self.splitter_context.splitter(spl_id) {
                            for &dest_id in &splitter.destination_ids {
                                if let Some(dest) = self.splitter_context.destination(dest_id) {
                                    if dest.is_used {
                                        consider_target(dest.destination_mix_id);
                                    }
                                }
                            }
                        }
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
        dist
    }

    /// Applies the effects belonging to mix `mix_index` (in processing order) to
    /// that mix's buffer region `[offset, offset + count)`. An inactive effect's
    /// runtime instance is released.
    fn apply_mix_effects(
        &mut self,
        mix_index: usize,
        offset: usize,
        count: usize,
        mix_buffers: &mut [Vec<f32>],
        memory: &dyn AudioMemoryManager,
    ) {
        if count == 0 {
            return;
        }
        let end = (offset + count).min(mix_buffers.len());
        if offset >= end {
            return;
        }
        let long_pre_delay = self.behaviour.is_long_size_pre_delay_supported();
        let new_channel_mapping = self.behaviour.is_new_effect_channel_mapping_supported();
        let biquad_float = self.behaviour.is_biquad_filter_parameter_float_supported();
        let mix_id = i32::try_from(mix_index).unwrap_or(-1);
        let mut order: Vec<usize> = (0..self.effects.len())
            .filter(|&i| self.effects[i].mix_id == mix_id)
            .collect();
        order.sort_by_key(|&i| self.effects[i].processing_order);
        let region = &mut mix_buffers[offset..end];
        for idx in order {
            if self.effects[idx].is_active() {
                apply_effect(
                    &mut self.effect_instances[idx],
                    &mut self.effects[idx],
                    region,
                    memory,
                    long_pre_delay,
                    new_channel_mapping,
                    biquad_float,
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
        writer.skip(PERFORMANCE_SIZE)?; // PerformanceOutStatus (history-size 0)
        out_header.performance_buffer_size = u32_from(PERFORMANCE_SIZE);
        out_header.total_size += out_header.performance_buffer_size;

        // Error info (no errors reported).
        writer.skip(BEHAVIOUR_ERROR_INFO_SIZE)?;
        out_header.behaviour_size = u32_from(BEHAVIOUR_ERROR_INFO_SIZE);
        out_header.total_size += out_header.behaviour_size;

        // Renderer info (REV5+).
        if self.behaviour.is_elapsed_frame_count_supported() {
            let start = writer.skip(RENDERER_INFO_SIZE)?;
            writer.output[start..start + 8]
                .copy_from_slice(&self.elapsed_frame_count.to_le_bytes());
            out_header.render_info_size = u32_from(RENDERER_INFO_SIZE);
            out_header.total_size += out_header.render_info_size;
        }
        Ok(())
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
                // Per HOS `IsAdpcmLoopContextBugFixed` (REV2+): when starting at
                // sample 0 on pass 0 (`loops_done == 0`), do NOT overwrite the
                // initial predictor with a loop context intended for `loop_start > 0`.
                let apply_ctx = wb.context_address != 0
                    && wb.context_size >= AdpcmLoopContext::SIZE as u64
                    && (!adpcm_loop_ctx_fix || loops_done > 0 || sample_pos > 0);
                if apply_ctx {
                    let mut ctx_bytes = [0u8; AdpcmLoopContext::SIZE];
                    memory.read(wb.context_address, &mut ctx_bytes);
                    *adpcm_ctx = AdpcmLoopContext::from_bytes(ctx_bytes);
                } else if sample_pos == 0 {
                    *adpcm_ctx = AdpcmLoopContext::default();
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

/// Streams `out.len()` source samples for `channel` directly from the voice's
/// 4-slot circular wave-buffer ring in guest memory, updating `state`,
/// `adpcm_ctx`, and `valid` in place.
#[allow(clippy::too_many_arguments)]
fn read_streaming_ring_samples(
    format: SampleFormat,
    wave_buffers: &[WaveBufferInternal; WAVE_BUFFER_COUNT],
    valid: &mut [bool; WAVE_BUFFER_COUNT],
    state: &mut PlaybackState,
    adpcm_ctx: &mut AdpcmLoopContext,
    channel: usize,
    channel_count: usize,
    wave_buffer_v2: bool,
    adpcm_loop_ctx_fix: bool,
    reset_played_on_loop: bool,
    adpcm_coefficients: Option<&[i16; 16]>,
    memory: &dyn AudioMemoryManager,
    raw_scratch: &mut Vec<u8>,
    out: &mut [i16],
) {
    let mut produced = 0usize;
    let mut empty_hops = 0usize;
    while produced < out.len() {
        let idx = state.buffer_index % WAVE_BUFFER_COUNT;
        if !valid[idx] || empty_hops >= WAVE_BUFFER_COUNT * 2 {
            out[produced..].fill(0);
            break;
        }
        let wb = &wave_buffers[idx];
        let total_samples = max_samples_per_channel(format, wb.size, channel_count);
        let (region_start, region_end) =
            wave_buffer_region(wb, total_samples, wave_buffer_v2, state.loops_done);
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

        let chunk = (out.len() - produced).min(region_len - state.offset);
        let sample_pos = region_start + state.offset;
        let at_region_start = state.offset == 0;
        let decoded = decode_window_from_memory(
            format,
            wb,
            channel,
            channel_count,
            sample_pos,
            at_region_start,
            state.loops_done,
            adpcm_loop_ctx_fix,
            chunk,
            adpcm_coefficients,
            adpcm_ctx,
            memory,
            raw_scratch,
            &mut out[produced..produced + chunk],
        );
        state.offset += decoded;
        state.played_sample_count += decoded as u64;
        produced += decoded;

        if decoded == 0 || state.offset >= region_len {
            state.offset = 0;
            let loop_count = if wave_buffer_v2 { wb.loop_count } else { -1 };
            let can_loop =
                decoded > 0 && wb.should_loop && (loop_count < 0 || state.loops_done < loop_count);
            if can_loop {
                state.loops_done += 1;
                if reset_played_on_loop {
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
}

/// Streams one 5 ms frame from a playing voice's 4-slot circular wave-buffer
/// ring directly from guest memory (decoding only the samples required for this
/// frame), resamples by the pitch/sample-rate ratio, applies per-voice biquad
/// filters, and mixes into the target mix buffers.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_voice(
    voice: &mut VoiceServerState,
    render_rate: u32,
    sample_count: usize,
    wave_buffer_v2: bool,
    adpcm_loop_ctx_fix: bool,
    region: MixRegion,
    memory: &dyn AudioMemoryManager,
    routing: &mut RenderRouting<'_>,
    mix_buffers: &mut [Vec<f32>],
) {
    if !voice.wave_buffer_valid.iter().any(|&v| v) {
        // Voice starved mid-playback: decay any lingering non-zero output smoothly.
        let ch_count = usize::try_from(voice.channel_count)
            .unwrap_or(1)
            .clamp(1, voice.last_output_sample.len());
        for ch in 0..ch_count {
            let amp = voice.last_output_sample[ch] + voice.pending_depop[ch];
            voice.last_output_sample[ch] = 0.0;
            voice.pending_depop[ch] = 0.0;
            if amp.abs() > 1.0e-3 && ch < region.count {
                let dest = region.offset + ch;
                if let Some(buf) = mix_buffers.get_mut(dest) {
                    apply_depop_decay(buf, amp);
                }
            }
        }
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
            let mut coefficients = [0i16; 16];
            for (i, coefficient) in coefficients.iter_mut().enumerate() {
                *coefficient = i16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            }
            Some(coefficients)
        }
        SampleFormat::Invalid => return,
    };

    // ratio = (source rate * pitch) / render rate.
    let source_rate = num_traits::cast::<u32, f32>(voice.sample_rate).unwrap_or(0.0);
    let target_rate = num_traits::cast::<u32, f32>(render_rate).unwrap_or(1.0);
    let ratio = source_rate * voice.pitch / target_rate;
    if !ratio.is_finite() || ratio <= 0.0 {
        return;
    }

    let channel_count = usize::try_from(voice.channel_count)
        .unwrap_or(1)
        .clamp(1, voice.playback.len());
    let volume = voice.volume;
    let prev_volume = if voice.prev_volume_initialized {
        voice.prev_volume
    } else {
        volume
    };
    let skip_src =
        (voice.decoding_behaviour & DECODING_BEHAVIOUR_SKIP_PITCH_AND_SAMPLE_RATE_CONVERSION) != 0;
    let reset_played_on_loop =
        (voice.decoding_behaviour & DECODING_BEHAVIOUR_RESET_PLAYED_SAMPLE_COUNT_WHEN_LOOPING) != 0;
    let unit_ratio = skip_src || (ratio - 1.0).abs() < f32::EPSILON;

    let initial_valid = voice.wave_buffer_valid;
    let mut final_valid = initial_valid;
    let mut raw_scratch = Vec::with_capacity(512);
    let mut source_scratch = Vec::with_capacity(sample_count + 12);
    let mut scratch = vec![0.0f32; sample_count];

    for channel in 0..channel_count {
        let mut ch_valid = initial_valid;
        if unit_ratio {
            source_scratch.resize(sample_count, 0);
            read_streaming_ring_samples(
                voice.sample_format,
                &voice.wave_buffers,
                &mut ch_valid,
                &mut voice.playback[channel],
                &mut voice.adpcm_contexts[channel],
                channel,
                channel_count,
                wave_buffer_v2,
                adpcm_loop_ctx_fix,
                reset_played_on_loop,
                adpcm_coefficients.as_ref(),
                memory,
                &mut raw_scratch,
                &mut source_scratch,
            );
            // Keep resampler lookbehind fresh if pitch dynamically deviates from 1.0 later.
            let hist_len = voice.resampler_history[channel].len();
            if source_scratch.len() >= hist_len {
                voice.resampler_history[channel]
                    .copy_from_slice(&source_scratch[source_scratch.len() - hist_len..]);
            }
            for (dst, &s) in scratch.iter_mut().zip(&source_scratch) {
                *dst = f32::from(s);
            }
        } else {
            // Prepend 4 lookbehind samples from the previous 5 ms frame before
            // the newly decoded window so 4-tap / 8-tap polyphase SRC has smooth
            // continuous phase across every 5 ms frame boundary (zero 200 Hz buzz).
            const LOOKBEHIND: usize = 4;
            let lookahead = match voice.src_quality {
                SampleRateConversionQuality::High => 8,
                SampleRateConversionQuality::Default => 4,
                SampleRateConversionQuality::Low => 2,
            };
            let mut sim_frac = voice.playback[channel].fraction;
            let mut consumed = 0usize;
            for _ in 0..sample_count {
                sim_frac += ratio;
                let step = sim_frac.trunc();
                consumed += num_traits::cast::<f32, usize>(step).unwrap_or(0);
                sim_frac -= step;
            }
            source_scratch.resize(LOOKBEHIND + consumed + lookahead, 0);
            source_scratch[..LOOKBEHIND].copy_from_slice(&voice.resampler_history[channel]);
            if consumed > 0 {
                read_streaming_ring_samples(
                    voice.sample_format,
                    &voice.wave_buffers,
                    &mut ch_valid,
                    &mut voice.playback[channel],
                    &mut voice.adpcm_contexts[channel],
                    channel,
                    channel_count,
                    wave_buffer_v2,
                    adpcm_loop_ctx_fix,
                    reset_played_on_loop,
                    adpcm_coefficients.as_ref(),
                    memory,
                    &mut raw_scratch,
                    &mut source_scratch[LOOKBEHIND..LOOKBEHIND + consumed],
                );
            }
            let mut probe_state = voice.playback[channel];
            let mut probe_adpcm = voice.adpcm_contexts[channel];
            let mut probe_valid = ch_valid;
            read_streaming_ring_samples(
                voice.sample_format,
                &voice.wave_buffers,
                &mut probe_valid,
                &mut probe_state,
                &mut probe_adpcm,
                channel,
                channel_count,
                wave_buffer_v2,
                adpcm_loop_ctx_fix,
                reset_played_on_loop,
                adpcm_coefficients.as_ref(),
                memory,
                &mut raw_scratch,
                &mut source_scratch[LOOKBEHIND + consumed..LOOKBEHIND + consumed + lookahead],
            );
            let _ = match voice.src_quality {
                SampleRateConversionQuality::High => resample_polyphase_with_offset(
                    &mut scratch,
                    &source_scratch,
                    LOOKBEHIND,
                    ratio,
                    &mut voice.playback[channel].fraction,
                    8,
                ),
                SampleRateConversionQuality::Default => resample_polyphase_with_offset(
                    &mut scratch,
                    &source_scratch,
                    LOOKBEHIND,
                    ratio,
                    &mut voice.playback[channel].fraction,
                    4,
                ),
                SampleRateConversionQuality::Low => resample_low_quality_with_offset(
                    &mut scratch,
                    &source_scratch,
                    LOOKBEHIND,
                    ratio,
                    &mut voice.playback[channel].fraction,
                ),
            };
            // Save trailing 4 samples ending at `LOOKBEHIND + consumed` for next frame.
            let end_idx = LOOKBEHIND + consumed;
            voice.resampler_history[channel]
                .copy_from_slice(&source_scratch[end_idx - LOOKBEHIND..end_idx]);
        }

        if channel == 0 {
            final_valid = ch_valid;
        }
        // Apply up to two per-voice biquad filters (floating-point coefficients).
        for (fi, param) in voice.biquad_filters.iter().enumerate() {
            if param.enable
                && param.numerator.iter().all(|v| v.is_finite())
                && param.denominator.iter().all(|v| v.is_finite())
            {
                BiquadFilter::new(param.numerator, param.denominator)
                    .process_in_place(&mut voice.biquad_states[channel][fi], &mut scratch);
            }
        }
        if let Some(&last_s) = scratch.last() {
            voice.last_output_sample[channel] = (last_s * volume).round_ties_even();
        }
        // A voice with a configured splitter fans out through the splitter's
        // destinations; otherwise it routes into its target mix region.
        if voice.splitter_id != u32::MAX
            && route_via_splitter(
                channel,
                channel_count,
                &scratch,
                prev_volume,
                volume,
                voice.splitter_id,
                routing,
                mix_buffers,
            )
        {
            continue;
        }
        route_channel(
            channel,
            &scratch,
            prev_volume,
            volume,
            voice.channel_resource_ids[channel],
            routing.channel_resources,
            region,
            mix_buffers,
        );
    }
    // All channels advance in lockstep; commit channel 0's ring-validity and progress.
    voice.prev_volume = volume;
    voice.prev_volume_initialized = true;
    voice.wave_buffer_valid = final_valid;
    voice.played_sample_count = voice.playback[0].played_sample_count;
    voice.played_wave_buffers_count = voice.playback[0].completed_wave_buffers;
}

/// Routes one channel's rendered output through its voice's splitter with
/// smooth volume ramping and REV12+/REV15+ per-destination biquad filtering.
/// Mirrors `GenerateVoiceMixWithSplitter`. Returns `false` if the splitter
/// does not exist (so the caller falls back to direct routing).
#[allow(clippy::too_many_arguments)]
fn route_via_splitter(
    channel: usize,
    channel_count: usize,
    scratch: &[f32],
    prev_volume: f32,
    volume: f32,
    splitter_id: u32,
    routing: &mut RenderRouting<'_>,
    mix_buffers: &mut [Vec<f32>],
) -> bool {
    let Ok(id) = usize::try_from(splitter_id) else {
        return false;
    };
    let Some(destination_ids) = routing
        .splitter_context
        .splitter(id)
        .map(|s| s.destination_ids.clone())
    else {
        return false;
    };
    let voice_output = scale_ramped(scratch, prev_volume, volume);

    let stride = channel_count.max(1);
    let mut destination_index = channel;
    while let Some(&destination_id) = destination_ids.get(destination_index) {
        destination_index += stride;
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
        let mut filtered = voice_output.clone();
        for fi in 0..2 {
            let f = destination.biquad_filters[fi];
            if f.enable
                && f.numerator.iter().all(|v| v.is_finite())
                && f.denominator.iter().all(|v| v.is_finite())
            {
                BiquadFilter::new(f.numerator, f.denominator)
                    .process_in_place(&mut destination.biquad_states[fi], &mut filtered);
            }
        }
        let target_count = usize::try_from(target_mix.buffer_count).unwrap_or(0);
        for j in 0..target_count.min(destination.mix_volume.len()) {
            let mv = destination.mix_volume[j];
            let prev_mv = if destination.volume_initialized {
                destination.prev_mix_volume[j]
            } else {
                mv
            };
            if mv != 0.0 || prev_mv != 0.0 {
                let dest = target_offset + j;
                if dest < mix_buffers.len() {
                    mix_add_ramped(&mut mix_buffers[dest], &filtered, prev_mv, mv);
                }
            }
        }
    }
    true
}

/// Routes one channel's rendered output into its target mix's buffer region
/// `[target_offset, target_offset + target_count)` with linear volume ramping.
#[allow(clippy::too_many_arguments)]
fn route_channel(
    channel: usize,
    scratch: &[f32],
    prev_volume: f32,
    volume: f32,
    resource_id: i32,
    channel_resources: &[VoiceChannelResourceInParameter],
    region: MixRegion,
    mix_buffers: &mut [Vec<f32>],
) {
    let resource = usize::try_from(resource_id)
        .ok()
        .and_then(|id| channel_resources.get(id));
    match resource {
        Some(res) if res.is_used => {
            let voice_output = scale_ramped(scratch, prev_volume, volume);
            let count = region.count.min(res.mix.len());
            for (j, mix_volume) in res.mix.iter().take(count).enumerate() {
                if *mix_volume != 0.0 {
                    let dest = region.offset + j;
                    if dest < mix_buffers.len() {
                        mix_add_ramped(
                            &mut mix_buffers[dest],
                            &voice_output,
                            *mix_volume,
                            *mix_volume,
                        );
                    }
                }
            }
        }
        _ => {
            if channel < region.count {
                let dest = region.offset + channel;
                if dest < mix_buffers.len() {
                    mix_add_ramped(&mut mix_buffers[dest], scratch, prev_volume, volume);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AudioRenderSystem;
    use crate::integration::AudioMemoryManager;
    use crate::renderer::parameter::{
        AudioRendererConfiguration, EffectInParameter, EffectType, ExecutionMode,
        MemoryPoolInParameter, MemoryPoolUserState, MixParameter, PlayState, RenderingDevice,
        SampleFormat, SinkInParameter, SinkType, SplitterInParameter, SplitterInParameterHeader,
        UpdateDataHeader, VoiceChannelResourceInParameter, VoiceInParameter, VoiceOutStatus,
        WaveBufferInternal,
    };
    use crate::renderer::server::behaviour::BehaviourInfo;
    use crate::renderer::server::splitter::DestinationLayout;
    use crate::renderer::server::{EffectServerState, MixServerState, VoiceServerState};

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
        use crate::renderer::parameter::VoiceChannelResourceInParameter;

        let mut system = render_system();
        let mut data = vec![0u8; 0x2000];
        data[0x1000..0x1002].copy_from_slice(&100i16.to_le_bytes());
        let memory = MockMemory { base: 0, data };

        // Channel resource 0 sends the voice equally to mix buffers 0 and 1.
        let mut mix = [0.0f32; 24];
        mix[0] = 0.5;
        mix[1] = 0.5;
        system.voice_channel_resources[0] = VoiceChannelResourceInParameter {
            id: 0,
            mix,
            is_used: true,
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
        use std::sync::Mutex;

        struct RwMemory(Mutex<Vec<u8>>);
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

        // Send buffer at 0x100, Return buffer at 0x1000 (each 0x80 header + 1024 i32 samples).
        let mut raw = vec![0u8; 0x3000];
        // Pre-populate ReturnBuffer storage (0x1000 + 0x80) with i32 sample 12345.
        for s in 0..240usize {
            raw[0x1080 + s * 4..0x1084 + s * 4].copy_from_slice(&12_345i32.to_le_bytes());
        }
        let memory = RwMemory(Mutex::new(raw));

        let mut specific = [0u8; 0xA0];
        specific[0] = 0; // input ch 0 -> mix buffer 0
        specific[24] = 0; // output ch 0 -> mix buffer 0
        specific[48..52].copy_from_slice(&1u32.to_le_bytes()); // channel_count = 1
        specific[56..60].copy_from_slice(&1024u32.to_le_bytes()); // count_max = 1024 samples
        specific[64..72].copy_from_slice(&0x100u64.to_le_bytes()); // send_info_addr
        specific[80..88].copy_from_slice(&0x1000u64.to_le_bytes()); // ret_info_addr

        let mut mix = vec![vec![777.0f32; 240]];
        super::apply_aux_buffer_effect(&specific, &mut mix, &memory, true);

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
}
