// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Blends one source surface into the output surface.
//!
//! Applies the slot's colour-conversion matrix and soft clamp. Scalar port of C#
//! `Ryujinx.Graphics.Vic.Blender.BlendOne` (the SIMD paths are optimisations of
//! this exact mapping).
//!
//! For each pixel in the target rectangle the input R/G/B (Y/U/V for YUV inputs)
//! are run through the [`ColorMatrix`], clamped to `[clamp_low, clamp_high]`, and
//! written to the output; alpha is copied through unchanged.

use crate::config::{BlendingSlotConfig, OutputConfig, SlotConfig};
use crate::matrix::ColorMatrix;
use crate::surface::{Pixel, Rectangle, Surface};

/// Blends `src` into `dst` over `rect`, applying `matrix` and clamping each
/// output component to `[clamp_low, clamp_high]` (1:1 legacy entry point).
pub fn blend_one(
    dst: &mut Surface,
    src: &Surface,
    matrix: &ColorMatrix,
    clamp_low: u16,
    clamp_high: u16,
    rect: Rectangle,
) {
    let x1 = usize::try_from(rect.x.max(0)).unwrap_or(0);
    let y1 = usize::try_from(rect.y.max(0)).unwrap_or(0);
    let width = usize::try_from(rect.width.max(0)).unwrap_or(0);
    let height = usize::try_from(rect.height.max(0)).unwrap_or(0);

    let x2 = (x1 + width).min(src.width()).min(dst.width());
    let y2 = (y1 + height).min(src.height()).min(dst.height());

    for y in y1..y2 {
        for x in x1..x2 {
            *dst.pixel_mut(x, y) = convert_pixel(src.pixel(x, y), matrix, (clamp_low, clamp_high));
        }
    }
}

/// Runs `input` through `matrix` and the soft clamp; alpha is copied through.
fn convert_pixel(input: Pixel, matrix: &ColorMatrix, (low, high): (u16, u16)) -> Pixel {
    let (r, g, b) = matrix.multiply(i32::from(input.r), i32::from(input.g), i32::from(input.b));
    Pixel {
        r: clamp_component(r, low, high),
        g: clamp_component(g, low, high),
        b: clamp_component(b, low, high),
        a: input.a,
    }
}

/// Copies the unscaled region of `geometry` from `src` (starting at `origin`)
/// into `dst` row by row, applying `matrix` and the soft clamp.
fn copy_region(
    dst: &mut Surface,
    src: &Surface,
    matrix: &ColorMatrix,
    clamp: (u16, u16),
    geometry: &SlotGeometry,
    origin: (usize, usize),
) {
    let width = geometry.x_end - geometry.x_start;
    let (src_w, dst_w) = (src.width(), dst.width());
    for row in 0..geometry.y_end - geometry.y_start {
        let src_start = (origin.1 + row) * src_w + origin.0;
        let dst_start = (geometry.y_start + row) * dst_w + geometry.x_start;
        let src_row = &src.pixels()[src_start..src_start + width];
        let dst_row = &mut dst.pixels_mut()[dst_start..dst_start + width];
        for (out, &input) in dst_row.iter_mut().zip(src_row) {
            *out = convert_pixel(input, matrix, clamp);
        }
    }
}

/// Fills `dst` with `OutputConfig`'s background color when any channel is non-zero.
pub fn fill_background(dst: &mut Surface, output_config: &OutputConfig) {
    let bg = Pixel {
        r: output_config.background_r,
        g: output_config.background_g,
        b: output_config.background_b,
        a: output_config.background_alpha,
    };
    if bg.r != 0 || bg.g != 0 || bg.b != 0 || bg.a != 0 {
        for pixel in dst.pixels_mut() {
            *pixel = bg;
        }
    }
}

/// How a slot's source surface maps onto the output surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SlotGeometry {
    /// First output column written.
    pub(crate) x_start: usize,
    /// First output row written.
    pub(crate) y_start: usize,
    /// One past the last output column written.
    pub(crate) x_end: usize,
    /// One past the last output row written.
    pub(crate) y_end: usize,
    /// The source pixel under (`x_start`, `y_start`) when the slot needs no
    /// resampling: integer-aligned rects of equal span lying inside the source.
    pub(crate) unscaled_origin: Option<(usize, usize)>,
    dst_x0: usize,
    dst_y0: usize,
    src_left: f64,
    src_top: f64,
    step_x: f64,
    step_y: f64,
}

impl SlotGeometry {
    /// Resolves the slot's source and destination rects for a `src_w` x `src_h`
    /// source and a `dst_w` x `dst_h` output, clipped to `output_rect`. Returns
    /// `None` when no output pixel is covered.
    #[allow(clippy::cast_precision_loss, clippy::similar_names)]
    pub(crate) fn resolve(
        slot_cfg: &SlotConfig,
        (src_w, src_h): (usize, usize),
        (dst_w, dst_h): (usize, usize),
        output_rect: Rectangle,
    ) -> Option<Self> {
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return None;
        }

        let out_x0 = usize::try_from(output_rect.x).unwrap_or(0);
        let out_y0 = usize::try_from(output_rect.y).unwrap_or(0);
        let out_x1 = out_x0 + usize::try_from(output_rect.width).unwrap_or(0);
        let out_y1 = out_y0 + usize::try_from(output_rect.height).unwrap_or(0);

        // Resolve per-slot destination rectangle, falling back to `output_rect` if unset.
        let has_slot_dst = slot_cfg.dst_rect_right > 0
            || slot_cfg.dst_rect_bottom > 0
            || slot_cfg.dst_rect_left > 0
            || slot_cfg.dst_rect_top > 0;
        let (dst_x0, dst_y0, dst_x1, dst_y1) = if has_slot_dst {
            (
                field_usize(slot_cfg.dst_rect_left),
                field_usize(slot_cfg.dst_rect_top),
                field_usize(slot_cfg.dst_rect_right) + 1,
                field_usize(slot_cfg.dst_rect_bottom) + 1,
            )
        } else {
            (out_x0, out_y0, out_x1, out_y1)
        };

        // Clip to output target rect and surface bounds.
        let x_start = dst_x0.max(out_x0);
        let y_start = dst_y0.max(out_y0);
        let x_end = dst_x1.min(out_x1).min(dst_w);
        let y_end = dst_y1.min(out_y1).min(dst_h);
        if x_start >= x_end || y_start >= y_end {
            return None;
        }
        let full_dst_w = dst_x1 - dst_x0;
        let full_dst_h = dst_y1 - dst_y0;

        // Resolve 14.16 fixed-point `SourceRect` (inclusive right/bottom -> +1.0).
        let edges = [
            slot_cfg.source_rect_left,
            slot_cfg.source_rect_top,
            slot_cfg.source_rect_right,
            slot_cfg.source_rect_bottom,
        ];
        let has_src_rect = edges[2] > edges[0] && edges[3] > edges[1];
        let (src_left, src_top, src_span_x, src_span_y) = if has_src_rect {
            let [l, t, r, b] = edges.map(|edge| f64::from(edge) / 65_536.0);
            (l, t, r - l + 1.0, b - t + 1.0)
        } else {
            (0.0, 0.0, src_w as f64, src_h as f64)
        };

        let unscaled_origin = if !has_src_rect && !has_slot_dst && x_end <= src_w && y_end <= src_h
        {
            // With neither rect set the source is addressed by output position.
            Some((x_start, y_start))
        } else {
            let (left, top, span_w, span_h) = if has_src_rect {
                let [l, t, r, b] = edges.map(|edge| field_usize(edge >> 16));
                (l, t, r - l + 1, b - t + 1)
            } else {
                (0, 0, src_w, src_h)
            };
            let is_aligned = !has_src_rect || edges.iter().all(|edge| edge.trailing_zeros() >= 16);
            let (x, y) = (left + x_start - dst_x0, top + y_start - dst_y0);
            (is_aligned
                && span_w == full_dst_w
                && span_h == full_dst_h
                && x + (x_end - x_start) <= src_w
                && y + (y_end - y_start) <= src_h)
                .then_some((x, y))
        };

        Some(Self {
            x_start,
            y_start,
            x_end,
            y_end,
            unscaled_origin,
            dst_x0,
            dst_y0,
            src_left,
            src_top,
            step_x: src_span_x / (full_dst_w as f64),
            step_y: src_span_y / (full_dst_h as f64),
        })
    }
}

/// Converts a config field to `usize` (always lossless on the supported targets).
fn field_usize(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// The slot's `(low, high)` soft clamp. A `0/0` pair was never programmed, so it
/// means "no clamp" rather than "clamp everything to black".
pub(crate) const fn soft_clamp(slot_cfg: &SlotConfig) -> (u16, u16) {
    match (slot_cfg.soft_clamp_low, slot_cfg.soft_clamp_high) {
        (0, 0) => (0, 1023),
        bounds => bounds,
    }
}

/// Whether any blend constant or factor is programmed. Otherwise the slot simply
/// overwrites the destination.
const fn is_blending_configured(blending: &BlendingSlotConfig) -> bool {
    blending.alpha_k1 != 0
        || blending.alpha_k2 != 0
        || blending.src_fact_c != 0
        || blending.dst_fact_c != 0
        || blending.src_fact_a != 0
        || blending.dst_fact_a != 0
}

/// Whether the slot copies every source channel, alpha included, unmodified.
const fn is_opaque_copy_blend(slot_cfg: &SlotConfig, blending: &BlendingSlotConfig) -> bool {
    !blending.use_override_r
        && !blending.use_override_g
        && !blending.use_override_b
        && !blending.use_override_a
        && !blending.mask_r
        && !blending.mask_g
        && !blending.mask_b
        && !blending.mask_a
        && !slot_cfg.constant_alpha
        && (!is_blending_configured(blending)
            || (blending.alpha_k1 >= 1020
                && blending.src_fact_c == 0
                && blending.dst_fact_c == 5
                && blending.src_fact_a == 0
                && blending.dst_fact_a == 2))
}

/// Whether the slot's colour exactly replaces a destination of alpha `dst_a` when
/// every source pixel is opaque, as it is for YUV sources. The alpha channel is
/// not considered, so this only justifies a copy into a format without one.
pub(crate) const fn replaces_color(
    slot_cfg: &SlotConfig,
    blending: &BlendingSlotConfig,
    dst_a: u16,
) -> bool {
    if is_opaque_copy_blend(slot_cfg, blending) {
        return true;
    }
    if blending.use_override_r
        || blending.use_override_g
        || blending.use_override_b
        || blending.mask_r
        || blending.mask_g
        || blending.mask_b
    {
        return false;
    }
    let src_a = if blending.use_override_a {
        blending.override_a
    } else if slot_cfg.constant_alpha {
        slot_cfg.planar_alpha
    } else {
        1023
    };
    !is_blending_configured(blending)
        || (eval_src_fact_c(blending.src_fact_c, src_a, dst_a, blending) == 1023
            && eval_dst_fact_c(blending.dst_fact_c, src_a, dst_a, blending) == 0)
}

/// Composites one slot with full `SourceRect` (14.16 fixed-point) -> per-slot
/// `DstRect` bilinear resampling, CSC matrix, soft clamp, and Porter-Duff alpha
/// blending (`BlendingSlotConfig`).
///
/// Rects that need no resampling are sampled 1:1, which bilinear filtering at
/// whole-pixel positions would reproduce exactly.
#[allow(clippy::cast_precision_loss, clippy::similar_names)]
pub fn blend_slot(
    dst: &mut Surface,
    src: &Surface,
    slot_cfg: &SlotConfig,
    matrix: &ColorMatrix,
    blending: &BlendingSlotConfig,
    output_rect: Rectangle,
) {
    let Some(geometry) = SlotGeometry::resolve(
        slot_cfg,
        (src.width(), src.height()),
        (dst.width(), dst.height()),
        output_rect,
    ) else {
        return;
    };
    let (clamp_low, clamp_high) = soft_clamp(slot_cfg);

    if let Some(origin) = geometry.unscaled_origin {
        if is_opaque_copy_blend(slot_cfg, blending) {
            copy_region(dst, src, matrix, (clamp_low, clamp_high), &geometry, origin);
            return;
        }
    }

    let blending_configured = is_blending_configured(blending);
    for y in geometry.y_start..geometry.y_end {
        let sy =
            ((y - geometry.dst_y0) as f64 + 0.5).mul_add(geometry.step_y, geometry.src_top) - 0.5;
        for x in geometry.x_start..geometry.x_end {
            let sampled = if let Some((src_x, src_y)) = geometry.unscaled_origin {
                src.pixel(src_x + x - geometry.x_start, src_y + y - geometry.y_start)
            } else {
                let sx = ((x - geometry.dst_x0) as f64 + 0.5)
                    .mul_add(geometry.step_x, geometry.src_left)
                    - 0.5;
                sample_bilinear(src, sx, sy)
            };

            let (mr, mg, mb) = matrix.multiply(
                i32::from(sampled.r),
                i32::from(sampled.g),
                i32::from(sampled.b),
            );
            let mut sr = clamp_component(mr, clamp_low, clamp_high);
            let mut sg = clamp_component(mg, clamp_low, clamp_high);
            let mut sb = clamp_component(mb, clamp_low, clamp_high);
            let mut sa = if slot_cfg.constant_alpha {
                slot_cfg.planar_alpha
            } else {
                sampled.a
            };

            if blending.use_override_r {
                sr = blending.override_r;
            }
            if blending.use_override_g {
                sg = blending.override_g;
            }
            if blending.use_override_b {
                sb = blending.override_b;
            }
            if blending.use_override_a {
                sa = blending.override_a;
            }

            let cur = dst.pixel(x, y);
            let (out_r, out_g, out_b, out_a) = if blending_configured {
                let sc = eval_src_fact_c(blending.src_fact_c, sa, cur.a, blending);
                let dc = eval_dst_fact_c(blending.dst_fact_c, sa, cur.a, blending);
                let sa_f = eval_src_fact_a(blending.src_fact_a, cur.a, blending);
                let da_f = eval_dst_fact_a(blending.dst_fact_a, sa, blending);
                (
                    blend_channel(sr, sc, cur.r, dc),
                    blend_channel(sg, sc, cur.g, dc),
                    blend_channel(sb, sc, cur.b, dc),
                    blend_channel(sa, sa_f, cur.a, da_f),
                )
            } else {
                (sr, sg, sb, sa)
            };

            *dst.pixel_mut(x, y) = Pixel {
                r: if blending.mask_r { cur.r } else { out_r },
                g: if blending.mask_g { cur.g } else { out_g },
                b: if blending.mask_b { cur.b } else { out_b },
                a: if blending.mask_a { cur.a } else { out_a },
            };
        }
    }
}

/// Applies `OutColorMatrix`, `OutputFlipX`, `OutputFlipY`, and `OutputTranspose`
/// to the composited surface before format encoding.
#[must_use]
pub fn apply_output_postprocess(
    mut surface: Surface,
    output_config: &OutputConfig,
    out_matrix: &ColorMatrix,
) -> Surface {
    if out_matrix.is_enabled() {
        for p in surface.pixels_mut() {
            let (r, g, b) = out_matrix.multiply(i32::from(p.r), i32::from(p.g), i32::from(p.b));
            p.r = clamp_component(r, 0, 1023);
            p.g = clamp_component(g, 0, 1023);
            p.b = clamp_component(b, 0, 1023);
        }
    }

    if !output_config.output_flip_x
        && !output_config.output_flip_y
        && !output_config.output_transpose
    {
        return surface;
    }

    let w = surface.width();
    let h = surface.height();
    let (new_w, new_h) = if output_config.output_transpose {
        (h, w)
    } else {
        (w, h)
    };
    let mut out = Surface::new(new_w, new_h);
    for y in 0..h {
        let fy = if output_config.output_flip_y {
            h - 1 - y
        } else {
            y
        };
        for x in 0..w {
            let fx = if output_config.output_flip_x {
                w - 1 - x
            } else {
                x
            };
            let p = surface.pixel(x, y);
            if output_config.output_transpose {
                *out.pixel_mut(fy, fx) = p;
            } else {
                *out.pixel_mut(fx, fy) = p;
            }
        }
    }
    out
}

/// Bilinear 10-bit pixel sampling clamped to surface bounds.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn sample_bilinear(src: &Surface, x: f64, y: f64) -> Pixel {
    let max_x = (src.width() - 1) as f64;
    let max_y = (src.height() - 1) as f64;
    let cx = x.clamp(0.0, max_x);
    let cy = y.clamp(0.0, max_y);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(src.width() - 1);
    let y1 = (y0 + 1).min(src.height() - 1);
    let fx = cx - (x0 as f64);
    let fy = cy - (y0 as f64);

    let p00 = src.pixel(x0, y0);
    let p10 = src.pixel(x1, y0);
    let p01 = src.pixel(x0, y1);
    let p11 = src.pixel(x1, y1);

    let lerp4 = |c00: u16, c10: u16, c01: u16, c11: u16| -> u16 {
        let top = (f64::from(c10) - f64::from(c00)).mul_add(fx, f64::from(c00));
        let bot = (f64::from(c11) - f64::from(c01)).mul_add(fx, f64::from(c01));
        let v = (bot - top).mul_add(fy, top).round().clamp(0.0, 1023.0);
        v as u16
    };

    Pixel {
        r: lerp4(p00.r, p10.r, p01.r, p11.r),
        g: lerp4(p00.g, p10.g, p01.g, p11.g),
        b: lerp4(p00.b, p10.b, p01.b, p11.b),
        a: lerp4(p00.a, p10.a, p01.a, p11.a),
    }
}

/// Multiplies two 10-bit fixed-point factors (`0..=1023`), rounded to nearest.
const fn mul_10bit(a: u32, b: u32) -> u32 {
    (a * b + 511) / 1023
}

/// Evaluates Tegra VIC 4.0 `BLEND_SRCFACTC` into a 10-bit weight `0..=1023`.
///
/// Encoding: `0 = K1`, `1 = K1 * dst_a`, `2 = 1 - K1 * dst_a`,
/// `3 = K1 * src_a`, `4 = ZERO`.
const fn eval_src_fact_c(select: u8, src_a: u16, dst_a: u16, blending: &BlendingSlotConfig) -> u32 {
    let k1 = blending.alpha_k1 as u32;
    match select {
        1 => mul_10bit(k1, dst_a as u32),
        2 => 1023u32.saturating_sub(mul_10bit(k1, dst_a as u32)),
        3 => mul_10bit(k1, src_a as u32),
        4 => 0,
        _ => k1,
    }
}

/// Evaluates Tegra VIC 4.0 `BLEND_DSTFACTC` into a 10-bit weight `0..=1023`.
///
/// Encoding: `0 = K1`, `1 = K2`, `2 = K1 * dst_a`, `3 = 1 - K1 * dst_a`,
/// `4 = 1 - K1 * src_a`, `5 = ZERO`, `6 = ONE`.
const fn eval_dst_fact_c(select: u8, src_a: u16, dst_a: u16, blending: &BlendingSlotConfig) -> u32 {
    let k1 = blending.alpha_k1 as u32;
    let k2 = blending.alpha_k2 as u32;
    match select {
        0 => k1,
        1 => k2,
        2 => mul_10bit(k1, dst_a as u32),
        3 => 1023u32.saturating_sub(mul_10bit(k1, dst_a as u32)),
        4 => 1023u32.saturating_sub(mul_10bit(k1, src_a as u32)),
        6 => 1023,
        _ => 0,
    }
}

/// Evaluates Tegra VIC 4.0 `BLEND_SRCFACTA` into a 10-bit weight `0..=1023`.
///
/// Encoding: `0 = K1`, `1 = K2`, `2 = 1 - K1 * dst_a`, `3 = ZERO`, `7 = MAX (1.0)`.
const fn eval_src_fact_a(select: u8, dst_a: u16, blending: &BlendingSlotConfig) -> u32 {
    let k1 = blending.alpha_k1 as u32;
    let k2 = blending.alpha_k2 as u32;
    match select {
        1 => k2,
        2 => 1023u32.saturating_sub(mul_10bit(k1, dst_a as u32)),
        3 => 0,
        7 => 1023,
        _ => k1,
    }
}

/// Evaluates Tegra VIC 4.0 `BLEND_DSTFACTA` into a 10-bit weight `0..=1023`.
///
/// Encoding: `0 = K2`, `1 = 1 - K1 * src_a`, `2 = ZERO`, `3 = ONE`, `7 = MAX (1.0)`.
const fn eval_dst_fact_a(select: u8, src_a: u16, blending: &BlendingSlotConfig) -> u32 {
    let k1 = blending.alpha_k1 as u32;
    let k2 = blending.alpha_k2 as u32;
    match select {
        0 => k2,
        1 => 1023u32.saturating_sub(mul_10bit(k1, src_a as u32)),
        3 | 7 => 1023,
        _ => 0,
    }
}

/// Computes `(src * sf + dst * df) / 1023`, clamped to `0..=1023`.
fn blend_channel(src: u16, sf: u32, dst: u16, df: u32) -> u16 {
    let sum = (u32::from(src) * sf + u32::from(dst) * df + 511) / 1023;
    u16::try_from(sum.min(1023)).unwrap_or(1023)
}

/// Clamps `value` to `[low, high]` and narrows to `u16` (both bounds are 10-bit).
fn clamp_component(value: i32, low: u16, high: u16) -> u16 {
    let clamped = value.max(i32::from(low)).min(i32::from(high));
    u16::try_from(clamped).unwrap_or(high)
}

#[cfg(test)]
mod tests {
    use super::{SlotGeometry, blend_one, blend_slot, replaces_color, sample_bilinear, soft_clamp};
    use crate::config::{BlendingSlotConfig, SlotConfig};
    use crate::matrix::ColorMatrix;
    use crate::surface::{Pixel, Rectangle, Surface};

    /// An enabled `MatrixStruct` with the given coefficients (`rshift = 0`).
    fn matrix(coeff: [[i32; 4]; 3]) -> ColorMatrix {
        let mut words = [0u64; 4];
        for (row, shift) in [(0usize, 0u32), (1, 20), (2, 40)] {
            for (col, word) in (0..4).map(|c| (c, c)) {
                let bits = u64::from(u32::from_ne_bytes(coeff[row][col].to_ne_bytes())) & 0xf_ffff;
                words[word] |= bits << shift;
            }
        }
        words[1] |= 1 << 63; // enable
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ColorMatrix::parse(&bytes).unwrap()
    }

    fn filled(width: usize, height: usize, p: Pixel) -> Surface {
        let mut s = Surface::new(width, height);
        for pixel in s.pixels_mut() {
            *pixel = p;
        }
        s
    }

    #[test]
    fn identity_blend_copies_components_and_alpha() {
        let identity = matrix([[256, 0, 0, 0], [0, 256, 0, 0], [0, 0, 256, 0]]);
        let src = filled(
            4,
            4,
            Pixel {
                r: 100,
                g: 200,
                b: 300,
                a: 1023,
            },
        );
        let mut dst = Surface::new(4, 4);
        blend_one(
            &mut dst,
            &src,
            &identity,
            0,
            1023,
            Rectangle::new(0, 0, 4, 4),
        );
        assert!(dst.pixels().iter().all(|&p| p
            == Pixel {
                r: 100,
                g: 200,
                b: 300,
                a: 1023
            }));
    }

    #[test]
    fn blend_only_touches_the_target_rect() {
        let scale2 = matrix([[512, 0, 0, 0], [0, 512, 0, 0], [0, 0, 512, 0]]);
        let src = filled(
            4,
            4,
            Pixel {
                r: 10,
                g: 20,
                b: 30,
                a: 7,
            },
        );
        let mut dst = Surface::new(4, 4);
        // Only the 2x2 top-left block is blended.
        blend_one(&mut dst, &src, &scale2, 0, 1023, Rectangle::new(0, 0, 2, 2));
        assert_eq!(
            dst.pixel(0, 0),
            Pixel {
                r: 20,
                g: 40,
                b: 60,
                a: 7
            }
        );
        assert_eq!(
            dst.pixel(1, 1),
            Pixel {
                r: 20,
                g: 40,
                b: 60,
                a: 7
            }
        );
        // Outside the rect is untouched.
        assert_eq!(dst.pixel(2, 0), Pixel::default());
        assert_eq!(dst.pixel(3, 3), Pixel::default());
    }

    #[test]
    fn components_are_clamped() {
        let scale = matrix([[4096, 0, 0, 0], [0, 4096, 0, 0], [0, 0, 4096, 0]]);
        let src = filled(
            2,
            2,
            Pixel {
                r: 100,
                g: 1,
                b: 100,
                a: 0,
            },
        );
        let mut dst = Surface::new(2, 2);
        // r = (4096*100) >> 8 = 1600, clamped to 1023; g = 16, above low 8 -> 16.
        blend_one(&mut dst, &src, &scale, 8, 1023, Rectangle::new(0, 0, 2, 2));
        assert_eq!(
            dst.pixel(0, 0),
            Pixel {
                r: 1023,
                g: 16,
                b: 1023,
                a: 0
            }
        );
    }

    #[test]
    fn tegra_vic_opaque_k1_zero_and_alpha_over_blend_factors() {
        let src = filled(
            2,
            2,
            Pixel {
                r: 800,
                g: 400,
                b: 200,
                a: 512,
            },
        );
        let bg = Pixel {
            r: 100,
            g: 200,
            b: 600,
            a: 1023,
        };
        let mut dst = filled(2, 2, bg);
        let slot_cfg = SlotConfig {
            soft_clamp_high: 1023,
            dst_rect_right: 1,
            dst_rect_bottom: 1,
            ..SlotConfig::default()
        };
        // Standard Tegra VIC opaque copy: K1=1023, SRCFACTC=K1(0), DSTFACTC=ZERO(5),
        // SRCFACTA=K1(0), DSTFACTA=ZERO(2).
        let opaque = BlendingSlotConfig {
            alpha_k1: 1023,
            src_fact_c: 0,
            dst_fact_c: 5,
            src_fact_a: 0,
            dst_fact_a: 2,
            ..BlendingSlotConfig::default()
        };
        blend_slot(
            &mut dst,
            &src,
            &slot_cfg,
            &ColorMatrix::default(),
            &opaque,
            Rectangle::new(0, 0, 2, 2),
        );
        assert_eq!(dst.pixel(0, 0), src.pixel(0, 0));

        // Alpha-over: K1=1023, SRCFACTC=K1_TIMES_SRC(3), DSTFACTC=NEG_K1_TIMES_SRC(4).
        let mut dst2 = filled(2, 2, bg);
        let alpha_over = BlendingSlotConfig {
            alpha_k1: 1023,
            src_fact_c: 3,
            dst_fact_c: 4,
            src_fact_a: 0,
            dst_fact_a: 1,
            ..BlendingSlotConfig::default()
        };
        blend_slot(
            &mut dst2,
            &src,
            &slot_cfg,
            &ColorMatrix::default(),
            &alpha_over,
            Rectangle::new(0, 0, 2, 2),
        );
        let p = dst2.pixel(0, 0);
        // 50% blend between (800,400,200) and (100,200,600) => ~(450,300,400).
        assert!((i32::from(p.r) - 450).abs() <= 2, "got r={}", p.r);
        assert!((i32::from(p.g) - 300).abs() <= 2, "got g={}", p.g);
        assert!((i32::from(p.b) - 400).abs() <= 2, "got b={}", p.b);
    }

    /// A surface whose every pixel is distinct.
    fn gradient(width: usize, height: usize) -> Surface {
        let mut s = Surface::new(width, height);
        for (i, pixel) in s.pixels_mut().iter_mut().enumerate() {
            let v = u16::try_from(i * 7 % 1024).unwrap();
            *pixel = Pixel {
                r: v,
                g: 1023 - v,
                b: v / 2,
                a: 1023,
            };
        }
        s
    }

    /// A slot with inclusive pixel `[left, top, right, bottom]` source and
    /// destination rects.
    fn slot_with_rects(src: [u32; 4], dst: [u32; 4]) -> SlotConfig {
        SlotConfig {
            soft_clamp_high: 1023,
            source_rect_left: src[0] << 16,
            source_rect_top: src[1] << 16,
            source_rect_right: src[2] << 16,
            source_rect_bottom: src[3] << 16,
            dst_rect_left: dst[0],
            dst_rect_top: dst[1],
            dst_rect_right: dst[2],
            dst_rect_bottom: dst[3],
            ..SlotConfig::default()
        }
    }

    #[test]
    fn integer_aligned_equal_span_rects_are_unscaled() {
        let full = Rectangle::new(0, 0, 16, 16);
        let origin = |cfg: &SlotConfig, src: (usize, usize), rect: Rectangle| {
            SlotGeometry::resolve(cfg, src, (16, 16), rect)
                .unwrap()
                .unscaled_origin
        };

        // Explicit full-frame rects, as games program them for cutscenes.
        let cfg = slot_with_rects([0, 0, 15, 15], [0, 0, 15, 15]);
        assert_eq!(origin(&cfg, (16, 16), full), Some((0, 0)));
        // A sub-rect moved elsewhere on the output.
        let cfg = slot_with_rects([5, 3, 12, 8], [2, 6, 9, 11]);
        assert_eq!(origin(&cfg, (16, 16), full), Some((5, 3)));
        // Clipping by the output rect advances the source by the same amount.
        let clip = Rectangle::new(4, 7, 16, 16);
        assert_eq!(origin(&cfg, (16, 16), clip), Some((7, 4)));

        // Scaled, fractional and out-of-source rects still need filtering.
        let scaled = slot_with_rects([0, 0, 7, 7], [0, 0, 15, 15]);
        assert_eq!(origin(&scaled, (16, 16), full), None);
        let mut fractional = slot_with_rects([1, 1, 8, 8], [0, 0, 7, 7]);
        fractional.source_rect_left += 0x8000;
        assert_eq!(origin(&fractional, (16, 16), full), None);
        let outside = slot_with_rects([12, 0, 19, 7], [0, 0, 7, 7]);
        assert_eq!(origin(&outside, (16, 16), full), None);
    }

    #[test]
    fn unscaled_rect_copy_matches_bilinear_sampling() {
        let src = gradient(16, 16);
        let cfg = slot_with_rects([5, 3, 12, 8], [2, 6, 9, 11]);
        let rect = Rectangle::new(0, 0, 16, 16);
        let blend = |blending: &BlendingSlotConfig| {
            let mut dst = Surface::new(16, 16);
            blend_slot(
                &mut dst,
                &src,
                &cfg,
                &ColorMatrix::default(),
                blending,
                rect,
            );
            dst
        };

        let copied = blend(&BlendingSlotConfig::default());
        // K1 = 1023 with a full-weight source and no destination is an exact copy
        // that bypasses the opaque fast path, so it takes the per-pixel loop.
        let blended = blend(&BlendingSlotConfig {
            alpha_k1: 1023,
            src_fact_c: 3,
            dst_fact_c: 4,
            dst_fact_a: 2,
            ..BlendingSlotConfig::default()
        });
        let geometry = SlotGeometry::resolve(&cfg, (16, 16), (16, 16), rect).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let inside = (2..10).contains(&x) && (6..12).contains(&y);
                let expected = if inside {
                    let sx = f64::from(u32::try_from(x - geometry.dst_x0).unwrap()) + 5.0;
                    let sy = f64::from(u32::try_from(y - geometry.dst_y0).unwrap()) + 3.0;
                    sample_bilinear(&src, sx, sy)
                } else {
                    Pixel::default()
                };
                assert_eq!(copied.pixel(x, y), expected, "copy at ({x}, {y})");
                assert_eq!(blended.pixel(x, y), expected, "blend at ({x}, {y})");
            }
        }
    }

    #[test]
    fn unprogrammed_soft_clamp_is_a_full_range_clamp_on_every_path() {
        let src = gradient(4, 4);
        let rect = Rectangle::new(0, 0, 4, 4);
        let unclamped = SlotConfig::default();
        assert_eq!(soft_clamp(&unclamped), (0, 1023));
        assert_eq!(
            soft_clamp(&SlotConfig {
                soft_clamp_low: 64,
                soft_clamp_high: 940,
                ..SlotConfig::default()
            }),
            (64, 940)
        );

        for blending in [
            BlendingSlotConfig::default(), // fast copy
            BlendingSlotConfig {
                alpha_k1: 1023,
                src_fact_c: 3,
                dst_fact_c: 4,
                dst_fact_a: 2,
                ..BlendingSlotConfig::default()
            }, // per-pixel blend
        ] {
            let mut dst = Surface::new(4, 4);
            blend_slot(
                &mut dst,
                &src,
                &unclamped,
                &ColorMatrix::default(),
                &blending,
                rect,
            );
            assert_eq!(dst.pixels(), src.pixels());
        }
    }

    #[test]
    fn only_full_weight_blends_replace_the_destination_color() {
        let slot = SlotConfig::default();
        let alpha_over = BlendingSlotConfig {
            alpha_k1: 1023,
            src_fact_c: 3,
            dst_fact_c: 4,
            ..BlendingSlotConfig::default()
        };
        assert!(replaces_color(&slot, &BlendingSlotConfig::default(), 0));
        assert!(replaces_color(&slot, &alpha_over, 0));

        let half = BlendingSlotConfig {
            alpha_k1: 512,
            ..alpha_over
        };
        assert!(!replaces_color(&slot, &half, 0));
        let faded = SlotConfig {
            constant_alpha: true,
            planar_alpha: 512,
            ..SlotConfig::default()
        };
        assert!(!replaces_color(&faded, &alpha_over, 0));
        let masked = BlendingSlotConfig {
            mask_g: true,
            ..BlendingSlotConfig::default()
        };
        assert!(!replaces_color(&slot, &masked, 0));
        let overridden = BlendingSlotConfig {
            use_override_r: true,
            ..BlendingSlotConfig::default()
        };
        assert!(!replaces_color(&slot, &overridden, 0));
    }
}
