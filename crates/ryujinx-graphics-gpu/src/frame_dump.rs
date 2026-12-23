// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Temporary single-frame render-pass and compute-image dumper (`RYUJINX_FRAME_DUMP=<N>`).
//!
//! Zero overhead when `RYUJINX_FRAME_DUMP` is unset. When set to `N`, captures
//! every graphics pass (on RT change / compute / present) and every compute
//! storage-image write occurring while `present_count == N`, printing raw float
//! statistics + 3 screen probe pixels and writing tonemapped PNGs to
//! `RYUJINX_FRAME_DUMP_DIR` (default `temp/frame_dump`).

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use ryujinx_graphics_gal::{Format, Renderer, Target, Texture as GalTexture};

use crate::image::texture::Texture;

static TARGET_FRAME: OnceLock<Option<u64>> = OnceLock::new();
static TARGET_MESH_DELAY: OnceLock<Option<u64>> = OnceLock::new();
static TARGET_TIME_MS: OnceLock<Option<u64>> = OnceLock::new();
static START_TIME: OnceLock<std::time::Instant> = OnceLock::new();
static TIME_ARMED_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static DUMP_DIR: OnceLock<String> = OnceLock::new();
static PRESENT_COUNT: AtomicU64 = AtomicU64::new(0);
static MESH_SEEN_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static MESH_DRAW_COUNT: AtomicU64 = AtomicU64::new(0);
static PASS_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns the current frame-dump pass index.
#[inline]
pub fn current_pass() -> u64 {
    PASS_COUNTER.load(Ordering::Relaxed)
}

/// Returns the configured target frame index, if `RYUJINX_FRAME_DUMP=<N>` is set.
#[inline]
fn target_frame() -> Option<u64> {
    *TARGET_FRAME.get_or_init(|| {
        std::env::var("RYUJINX_FRAME_DUMP")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    })
}

/// Returns the configured post-first-mesh frame delay, if `RYUJINX_FRAME_DUMP=mesh:<N>` is set.
#[inline]
fn target_mesh_delay() -> Option<u64> {
    *TARGET_MESH_DELAY.get_or_init(|| {
        std::env::var("RYUJINX_FRAME_DUMP").ok().and_then(|s| {
            s.trim()
                .strip_prefix("mesh:")
                .and_then(|n| n.parse::<u64>().ok())
        })
    })
}

/// Called on any Ampere mesh draw to arm `RYUJINX_FRAME_DUMP=mesh:<N>`.
#[inline]
pub fn notify_mesh_draw() {
    if target_mesh_delay().is_some()
        && MESH_SEEN_FRAME.load(Ordering::Relaxed) == u64::MAX
        && MESH_DRAW_COUNT.fetch_add(1, Ordering::Relaxed) >= 600
    {
        let cur = PRESENT_COUNT.load(Ordering::Relaxed);
        if MESH_SEEN_FRAME
            .compare_exchange(u64::MAX, cur, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let delay = target_mesh_delay().unwrap_or(0);
            eprintln!(
                "[frame-dump] ARMED at present={cur} (600+ mesh draws), will capture frame={}",
                cur.saturating_add(delay)
            );
        }
    }
}

/// Returns the configured elapsed-time trigger in ms, if `RYUJINX_FRAME_DUMP=t:<ms>` is set.
#[inline]
fn target_time_ms() -> Option<u64> {
    *TARGET_TIME_MS.get_or_init(|| {
        let _ = START_TIME.get_or_init(std::time::Instant::now);
        std::env::var("RYUJINX_FRAME_DUMP").ok().and_then(|s| {
            s.trim()
                .strip_prefix("t:")
                .and_then(|n| n.parse::<u64>().ok())
        })
    })
}

#[inline]
fn resolved_target() -> Option<u64> {
    if let Some(t) = target_frame() {
        return Some(t);
    }
    if target_time_ms().is_some() {
        let armed = TIME_ARMED_FRAME.load(Ordering::Acquire);
        return (armed != u64::MAX).then_some(armed);
    }
    let delay = target_mesh_delay()?;
    let seen = MESH_SEEN_FRAME.load(Ordering::Acquire);
    (seen != u64::MAX).then_some(seen.saturating_add(delay))
}

/// Output directory for dumped PNGs.
fn dump_dir() -> &'static str {
    DUMP_DIR
        .get_or_init(|| {
            std::env::var("RYUJINX_FRAME_DUMP_DIR")
                .unwrap_or_else(|_| "temp/frame_dump".to_string())
        })
        .as_str()
}

/// Fast-path check: true only during the single target frame `N`.
#[inline]
pub fn is_active() -> bool {
    let Some(target) = resolved_target() else {
        return false;
    };
    PRESENT_COUNT.load(Ordering::Relaxed) == target
}

/// Called after each presented frame in `GpuContext::present`.
pub fn on_present() {
    let prev = PRESENT_COUNT.fetch_add(1, Ordering::AcqRel);
    if let Some(ms) = target_time_ms() {
        if TIME_ARMED_FRAME.load(Ordering::Relaxed) == u64::MAX {
            let start = *START_TIME.get_or_init(std::time::Instant::now);
            if start.elapsed().as_millis() as u64 >= ms {
                let target = prev + 2;
                if TIME_ARMED_FRAME
                    .compare_exchange(u64::MAX, target, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    eprintln!(
                        "[frame-dump] TIME ARMED at {}ms (present={prev}), will capture frame={target}",
                        start.elapsed().as_millis()
                    );
                }
            }
        }
    }
    if let Some(target) = resolved_target() {
        if prev + 1 == target {
            let dir = dump_dir();
            let _ = fs::create_dir_all(dir);
            PASS_COUNTER.store(0, Ordering::Relaxed);
            eprintln!("[frame-dump] === BEGIN CAPTURE frame={target} dir={dir} ===");
        } else if prev == target {
            let passes = PASS_COUNTER.load(Ordering::Relaxed);
            eprintln!("[frame-dump] === END CAPTURE frame={target} total_passes={passes} ===");
        }
    }
}

/// Allocates the next pass index within the captured frame.
#[inline]
pub fn next_pass_id() -> u64 {
    PASS_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// Decodes IEEE-754 binary16 into `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// Decodes unsigned 11-bit float (5-bit exp bias 15, 6-bit mantissa) into `f32`.
fn u11f_to_f32(bits: u32) -> f32 {
    let exp = (bits >> 6) & 0x1f;
    let mant = bits & 0x3f;
    if exp == 0 {
        (mant as f32) * (1.0 / ((1u32 << 20) as f32))
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        let f_mant = mant << (23 - 6);
        f32::from_bits(f_exp | f_mant)
    }
}

/// Decodes unsigned 10-bit float (5-bit exp bias 15, 5-bit mantissa) into `f32`.
fn u10f_to_f32(bits: u32) -> f32 {
    let exp = (bits >> 5) & 0x1f;
    let mant = bits & 0x1f;
    if exp == 0 {
        (mant as f32) * (1.0 / ((1u32 << 19) as f32))
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        let f_mant = mant << (23 - 5);
        f32::from_bits(f_exp | f_mant)
    }
}

/// Decodes one pixel at `off` in `data` into `[r, g, b, a]` floats, plus whether
/// the format is HDR float. Returns `None` if unsupported.
fn decode_pixel(fmt: Format, data: &[u8], off: usize) -> Option<([f32; 4], bool)> {
    match fmt {
        Format::R8G8B8A8Unorm | Format::R8G8B8A8Srgb => {
            if off + 4 > data.len() {
                return None;
            }
            Some((
                [
                    f32::from(data[off]) / 255.0,
                    f32::from(data[off + 1]) / 255.0,
                    f32::from(data[off + 2]) / 255.0,
                    f32::from(data[off + 3]) / 255.0,
                ],
                false,
            ))
        }
        Format::B8G8R8A8Unorm | Format::B8G8R8A8Srgb => {
            if off + 4 > data.len() {
                return None;
            }
            Some((
                [
                    f32::from(data[off + 2]) / 255.0,
                    f32::from(data[off + 1]) / 255.0,
                    f32::from(data[off]) / 255.0,
                    f32::from(data[off + 3]) / 255.0,
                ],
                false,
            ))
        }
        Format::R8G8B8A8Snorm => {
            if off + 4 > data.len() {
                return None;
            }
            Some((
                [
                    (f32::from(data[off] as i8) / 127.0).max(-1.0),
                    (f32::from(data[off + 1] as i8) / 127.0).max(-1.0),
                    (f32::from(data[off + 2] as i8) / 127.0).max(-1.0),
                    (f32::from(data[off + 3] as i8) / 127.0).max(-1.0),
                ],
                false,
            ))
        }
        Format::R10G10B10A2Unorm => {
            if off + 4 > data.len() {
                return None;
            }
            let w = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            Some((
                [
                    (w & 0x3ff) as f32 / 1023.0,
                    ((w >> 10) & 0x3ff) as f32 / 1023.0,
                    ((w >> 20) & 0x3ff) as f32 / 1023.0,
                    ((w >> 30) & 0x3) as f32 / 3.0,
                ],
                false,
            ))
        }
        Format::R11G11B10Float => {
            if off + 4 > data.len() {
                return None;
            }
            let w = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            Some((
                [
                    u11f_to_f32(w & 0x7ff),
                    u11f_to_f32((w >> 11) & 0x7ff),
                    u10f_to_f32((w >> 22) & 0x3ff),
                    1.0,
                ],
                true,
            ))
        }
        Format::R16G16B16A16Float => {
            if off + 8 > data.len() {
                return None;
            }
            let r = f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]]));
            let g = f16_to_f32(u16::from_le_bytes([data[off + 2], data[off + 3]]));
            let b = f16_to_f32(u16::from_le_bytes([data[off + 4], data[off + 5]]));
            let a = f16_to_f32(u16::from_le_bytes([data[off + 6], data[off + 7]]));
            Some(([r, g, b, a], true))
        }
        Format::R16G16B16A16Unorm => {
            if off + 8 > data.len() {
                return None;
            }
            let r = f32::from(u16::from_le_bytes([data[off], data[off + 1]])) / 65535.0;
            let g = f32::from(u16::from_le_bytes([data[off + 2], data[off + 3]])) / 65535.0;
            let b = f32::from(u16::from_le_bytes([data[off + 4], data[off + 5]])) / 65535.0;
            let a = f32::from(u16::from_le_bytes([data[off + 6], data[off + 7]])) / 65535.0;
            Some(([r, g, b, a], false))
        }
        Format::R16G16B16A16Snorm => {
            if off + 8 > data.len() {
                return None;
            }
            let dec =
                |lo: u8, hi: u8| (f32::from(i16::from_le_bytes([lo, hi])) / 32767.0).max(-1.0);
            let r = dec(data[off], data[off + 1]);
            let g = dec(data[off + 2], data[off + 3]);
            let b = dec(data[off + 4], data[off + 5]);
            let a = dec(data[off + 6], data[off + 7]);
            Some(([r, g, b, a], false))
        }
        Format::R32G32B32A32Float => {
            if off + 16 > data.len() {
                return None;
            }
            let r = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            let g =
                f32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
            let b =
                f32::from_le_bytes([data[off + 8], data[off + 9], data[off + 10], data[off + 11]]);
            let a = f32::from_le_bytes([
                data[off + 12],
                data[off + 13],
                data[off + 14],
                data[off + 15],
            ]);
            Some(([r, g, b, a], true))
        }
        Format::R16G16Float => {
            if off + 4 > data.len() {
                return None;
            }
            let r = f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]]));
            let g = f16_to_f32(u16::from_le_bytes([data[off + 2], data[off + 3]]));
            Some(([r, g, 0.0, 1.0], true))
        }
        Format::R32G32Float => {
            if off + 8 > data.len() {
                return None;
            }
            let r = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            let g =
                f32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
            Some(([r, g, 0.0, 1.0], true))
        }
        Format::R32Float | Format::D32Float => {
            if off + 4 > data.len() {
                return None;
            }
            let r = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            Some(([r, r, r, 1.0], true))
        }
        Format::R16Float => {
            if off + 2 > data.len() {
                return None;
            }
            let r = f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]]));
            Some(([r, r, r, 1.0], true))
        }
        Format::R8Unorm => {
            if off >= data.len() {
                return None;
            }
            let r = f32::from(data[off]) / 255.0;
            Some(([r, r, r, 1.0], false))
        }
        Format::R8G8Unorm => {
            if off + 2 > data.len() {
                return None;
            }
            let r = f32::from(data[off]) / 255.0;
            let g = f32::from(data[off + 1]) / 255.0;
            Some(([r, g, 0.0, 1.0], false))
        }
        Format::R16Unorm => {
            if off + 2 > data.len() {
                return None;
            }
            let r = f32::from(u16::from_le_bytes([data[off], data[off + 1]])) / 65535.0;
            Some(([r, r, r, 1.0], false))
        }
        _ => None,
    }
}

fn format_bpp(fmt: Format) -> Option<usize> {
    match fmt {
        Format::R8Unorm => Some(1),
        Format::R8G8Unorm | Format::R16Float | Format::R16Unorm => Some(2),
        Format::R8G8B8A8Unorm
        | Format::R8G8B8A8Srgb
        | Format::B8G8R8A8Unorm
        | Format::B8G8R8A8Srgb
        | Format::R8G8B8A8Snorm
        | Format::R10G10B10A2Unorm
        | Format::R11G11B10Float
        | Format::R16G16Float
        | Format::R32Float
        | Format::D32Float => Some(4),
        Format::R16G16B16A16Float
        | Format::R16G16B16A16Unorm
        | Format::R16G16B16A16Snorm
        | Format::R32G32Float => Some(8),
        Format::R32G32B32A32Float => Some(16),
        _ => None,
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

fn write_rgb_png(path: &Path, w: u32, h: u32, rgb: &[u8]) {
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0u8); // filter None
        let row_start = y * w as usize * 3;
        raw.extend_from_slice(&rgb[row_start..row_start + w as usize * 3]);
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    if enc.write_all(&raw).is_err() {
        return;
    }
    let Ok(compressed) = enc.finish() else {
        return;
    };
    let mut png = Vec::with_capacity(compressed.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &compressed);
    write_png_chunk(&mut png, b"IEND", &[]);
    if let Ok(mut f) = File::create(path) {
        let _ = f.write_all(&png);
    }
}

/// Dumps stats and optionally a tonemapped PNG for one GPU texture.
#[allow(clippy::many_single_char_names)]
pub fn dump_texture<R: Renderer + 'static>(
    pass_id: u64,
    tag: &str,
    tex: &Texture<R>,
    save_png: bool,
) {
    let info = tex.info();
    let fmt = info.format_info.format;
    let w = info.width.max(0) as usize;
    let h = info.height.max(0) as usize;
    let d = info.depth_or_layers.max(1);
    let gpu_va = info.gpu_address;
    let phys = tex.range().base_address();
    let samples = info.samples_in_x * info.samples_in_y;

    let Some(bpp) = format_bpp(fmt) else {
        eprintln!(
            "  [{tag}] va={gpu_va:#x} phys={phys:#x} {w}x{h}x{d} {fmt:?} {:?} s={samples} (skip unsupported fmt)",
            info.target
        );
        return;
    };
    if samples > 1 || w == 0 || h == 0 || matches!(info.target, Target::TextureBuffer) {
        eprintln!(
            "  [{tag}] va={gpu_va:#x} phys={phys:#x} {w}x{h}x{d} {fmt:?} {:?} s={samples} (skip msaa/buf)",
            info.target
        );
        return;
    }

    let Some(host) = tex.host_texture_guard() else {
        eprintln!("  [{tag}] va={gpu_va:#x} {w}x{h} {fmt:?} (no host tex)");
        return;
    };
    let hw = host.width().max(1) as usize;
    let hh = host.height().max(1) as usize;
    let bytes = host.get_data_layer_level(0, 0);
    drop(host);
    if bytes.is_empty() || bytes.len() < hh * hw * bpp {
        eprintln!(
            "  [{tag}] va={gpu_va:#x} {hw}x{hh} {fmt:?} (short read {}B)",
            bytes.len()
        );
        return;
    }
    let row_stride = bytes.len() / hh;

    // Sample stats (stride 2 on large images for speed).
    let step = if hw * hh > 600_000 { 2 } else { 1 };
    let mut sum = [0.0f64; 3];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut finite_cnt = 0u64;
    let mut nan_cnt = 0u64;
    let mut inf_cnt = 0u64;
    let mut gt1_cnt = 0u64;
    let mut gt10_cnt = 0u64;
    let mut neg_cnt = 0u64;
    let mut is_hdr = false;

    for y in (0..hh).step_by(step) {
        let row_off = y * row_stride;
        for x in (0..hw).step_by(step) {
            if let Some((rgba, hdr)) = decode_pixel(fmt, &bytes, row_off + x * bpp) {
                is_hdr = hdr;
                let has_nan = rgba[0].is_nan() || rgba[1].is_nan() || rgba[2].is_nan();
                let has_inf =
                    rgba[0].is_infinite() || rgba[1].is_infinite() || rgba[2].is_infinite();
                if has_nan {
                    nan_cnt += 1;
                } else if has_inf {
                    inf_cnt += 1;
                } else {
                    finite_cnt += 1;
                    sum[0] += f64::from(rgba[0]);
                    sum[1] += f64::from(rgba[1]);
                    sum[2] += f64::from(rgba[2]);
                    let lo = rgba[0].min(rgba[1]).min(rgba[2]);
                    let hi = rgba[0].max(rgba[1]).max(rgba[2]);
                    if lo < min_v {
                        min_v = lo;
                    }
                    if hi > max_v {
                        max_v = hi;
                    }
                    if lo < -0.001 {
                        neg_cnt += 1;
                    }
                    if hi > 1.001 {
                        gt1_cnt += 1;
                    }
                    if hi > 10.0 {
                        gt10_cnt += 1;
                    }
                }
            }
        }
    }

    let sample_probe = |fx: f32, fy: f32| -> [f32; 4] {
        let px = ((hw as f32 * fx) as usize).min(hw - 1);
        let py = ((hh as f32 * fy) as usize).min(hh - 1);
        decode_pixel(fmt, &bytes, py * row_stride + px * bpp).map_or([0.0; 4], |(p, _)| p)
    };
    // Probe spots matching shot_30:
    // A = bottom-right dirt path (looks GOOD), B = bottom-left white (BLOWN OUT), C = upper-center Deku Tree (pale blue-white)
    let p_a = sample_probe(0.65, 0.90);
    let p_b = sample_probe(0.25, 0.80);
    let p_c = sample_probe(0.55, 0.30);

    let inv = if finite_cnt > 0 {
        1.0 / (finite_cnt as f64)
    } else {
        0.0
    };
    let mean = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
    let total_s = (finite_cnt + nan_cnt + inf_cnt).max(1) as f64;
    eprintln!(
        "  [{tag}] va={gpu_va:#x} phys={phys:#x} {hw}x{hh}x{d} {fmt:?} mean=({:.3},{:.3},{:.3}) min={:.3} max={:.3} >1={:.1}% >10={:.1}% nan={nan_cnt} inf={inf_cnt} neg={neg_cnt} | dirtA=({:.3},{:.3},{:.3},{:.2}) whiteB=({:.3},{:.3},{:.3},{:.2}) treeC=({:.3},{:.3},{:.3},{:.2})",
        mean[0],
        mean[1],
        mean[2],
        if min_v.is_finite() { min_v } else { 0.0 },
        if max_v.is_finite() { max_v } else { 0.0 },
        (gt1_cnt as f64) * 100.0 / total_s,
        (gt10_cnt as f64) * 100.0 / total_s,
        p_a[0],
        p_a[1],
        p_a[2],
        p_a[3],
        p_b[0],
        p_b[1],
        p_b[2],
        p_b[3],
        p_c[0],
        p_c[1],
        p_c[2],
        p_c[3],
    );

    if save_png && hw >= 64 && hh >= 64 {
        // Downsample 2x if > 1024px wide so PNG writing stays tiny & fast.
        let ds = if hw > 1024 { 2 } else { 1 };
        let ow = (hw / ds).max(1);
        let oh = (hh / ds).max(1);
        let mut rgb = vec![0u8; ow * oh * 3];
        for oy in 0..oh {
            let row_off = (oy * ds) * row_stride;
            for ox in 0..ow {
                let Some((p, _)) = decode_pixel(fmt, &bytes, row_off + (ox * ds) * bpp) else {
                    continue;
                };
                let dst = (oy * ow + ox) * 3;
                if p[0].is_nan() || p[1].is_nan() || p[2].is_nan() {
                    rgb[dst] = 255;
                    rgb[dst + 1] = 0;
                    rgb[dst + 2] = 255;
                } else if p[0].is_infinite() || p[1].is_infinite() || p[2].is_infinite() {
                    rgb[dst] = 0;
                    rgb[dst + 1] = 255;
                    rgb[dst + 2] = 255;
                } else if is_hdr {
                    for c in 0..3 {
                        let v = p[c].max(0.0);
                        let tm = v / (1.0 + v);
                        let srgb = tm.powf(1.0 / 2.2);
                        rgb[dst + c] = (srgb.clamp(0.0, 1.0) * 255.0) as u8;
                    }
                } else {
                    for c in 0..3 {
                        rgb[dst + c] = (p[c].clamp(0.0, 1.0) * 255.0) as u8;
                    }
                }
            }
        }
        let fname = format!(
            "{}/p{:03}_{}_{}x{}_{:?}.png",
            dump_dir(),
            pass_id,
            tag,
            hw,
            hh,
            fmt
        );
        write_rgb_png(Path::new(&fname), ow as u32, oh as u32, &rgb);
    }
}
