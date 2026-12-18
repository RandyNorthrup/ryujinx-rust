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
            let input = src.pixel(x, y);
            let (r, g, b) =
                matrix.multiply(i32::from(input.r), i32::from(input.g), i32::from(input.b));
            *dst.pixel_mut(x, y) = Pixel {
                r: clamp_component(r, clamp_low, clamp_high),
                g: clamp_component(g, clamp_low, clamp_high),
                b: clamp_component(b, clamp_low, clamp_high),
                a: input.a,
            };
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

/// Composites one slot with full `SourceRect` (14.16 fixed-point) -> per-slot
/// `DstRect` bilinear resampling, CSC matrix, soft clamp, and Porter-Duff alpha
/// blending (`BlendingSlotConfig`).
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
pub fn blend_slot(
    dst: &mut Surface,
    src: &Surface,
    slot_cfg: &SlotConfig,
    matrix: &ColorMatrix,
    blending: &BlendingSlotConfig,
    output_rect: Rectangle,
) {
    if src.width() == 0 || src.height() == 0 || dst.width() == 0 || dst.height() == 0 {
        return;
    }

    // Resolve per-slot destination rectangle, falling back to `output_rect` if unset.
    let has_slot_dst = slot_cfg.dst_rect_right > 0
        || slot_cfg.dst_rect_bottom > 0
        || slot_cfg.dst_rect_left > 0
        || slot_cfg.dst_rect_top > 0;
    let dst_x0 = if has_slot_dst {
        usize::try_from(slot_cfg.dst_rect_left).unwrap_or(0)
    } else {
        usize::try_from(output_rect.x.max(0)).unwrap_or(0)
    };
    let dst_y0 = if has_slot_dst {
        usize::try_from(slot_cfg.dst_rect_top).unwrap_or(0)
    } else {
        usize::try_from(output_rect.y.max(0)).unwrap_or(0)
    };
    let dst_x1_raw = if has_slot_dst {
        usize::try_from(slot_cfg.dst_rect_right)
            .unwrap_or(0)
            .saturating_add(1)
    } else {
        usize::try_from(output_rect.x.max(0) + output_rect.width.max(0)).unwrap_or(0)
    };
    let dst_y1_raw = if has_slot_dst {
        usize::try_from(slot_cfg.dst_rect_bottom)
            .unwrap_or(0)
            .saturating_add(1)
    } else {
        usize::try_from(output_rect.y.max(0) + output_rect.height.max(0)).unwrap_or(0)
    };

    // Clip to output target rect and surface bounds.
    let clip_x0 = usize::try_from(output_rect.x.max(0)).unwrap_or(0);
    let clip_y0 = usize::try_from(output_rect.y.max(0)).unwrap_or(0);
    let clip_x1 = usize::try_from(output_rect.x.max(0) + output_rect.width.max(0))
        .unwrap_or(0)
        .min(dst.width());
    let clip_y1 = usize::try_from(output_rect.y.max(0) + output_rect.height.max(0))
        .unwrap_or(0)
        .min(dst.height());

    let x_start = dst_x0.max(clip_x0);
    let y_start = dst_y0.max(clip_y0);
    let x_end = dst_x1_raw.min(clip_x1);
    let y_end = dst_y1_raw.min(clip_y1);
    if x_start >= x_end || y_start >= y_end {
        return;
    }

    let full_dst_w = dst_x1_raw.saturating_sub(dst_x0).max(1);
    let full_dst_h = dst_y1_raw.saturating_sub(dst_y0).max(1);

    // Resolve 14.16 fixed-point `SourceRect` (inclusive right/bottom -> +1.0).
    let has_src_rect = slot_cfg.source_rect_right > slot_cfg.source_rect_left
        && slot_cfg.source_rect_bottom > slot_cfg.source_rect_top;
    let (src_left, src_top, src_span_x, src_span_y) = if has_src_rect {
        let l = f64::from(slot_cfg.source_rect_left) / 65_536.0;
        let t = f64::from(slot_cfg.source_rect_top) / 65_536.0;
        let r = f64::from(slot_cfg.source_rect_right) / 65_536.0 + 1.0;
        let b = f64::from(slot_cfg.source_rect_bottom) / 65_536.0 + 1.0;
        (l, t, (r - l).max(1.0), (b - t).max(1.0))
    } else {
        (0.0, 0.0, src.width() as f64, src.height() as f64)
    };

    let is_one_to_one =
        !has_src_rect && !has_slot_dst && x_end <= src.width() && y_end <= src.height();
    let is_opaque_copy_blend = !blending.use_override_r
        && !blending.use_override_g
        && !blending.use_override_b
        && !blending.use_override_a
        && !blending.mask_r
        && !blending.mask_g
        && !blending.mask_b
        && !blending.mask_a
        && !slot_cfg.constant_alpha
        && ((blending.alpha_k1 == 0
            && blending.alpha_k2 == 0
            && blending.src_fact_c == 0
            && blending.dst_fact_c == 0
            && blending.src_fact_a == 0
            && blending.dst_fact_a == 0)
            || (blending.alpha_k1 >= 1020
                && blending.src_fact_c == 0
                && blending.dst_fact_c == 5
                && blending.src_fact_a == 0
                && blending.dst_fact_a == 2));

    if is_one_to_one && is_opaque_copy_blend {
        blend_one(
            dst,
            src,
            matrix,
            slot_cfg.soft_clamp_low,
            slot_cfg.soft_clamp_high,
            Rectangle::new(
                i32::try_from(x_start).unwrap_or(0),
                i32::try_from(y_start).unwrap_or(0),
                i32::try_from(x_end - x_start).unwrap_or(0),
                i32::try_from(y_end - y_start).unwrap_or(0),
            ),
        );
        return;
    }

    let clamp_low = slot_cfg.soft_clamp_low;
    let clamp_high = if slot_cfg.soft_clamp_high == 0 && clamp_low == 0 {
        1023
    } else {
        slot_cfg.soft_clamp_high
    };
    let step_x = src_span_x / (full_dst_w as f64);
    let step_y = src_span_y / (full_dst_h as f64);

    for y in y_start..y_end {
        let sy = ((y - dst_y0) as f64 + 0.5).mul_add(step_y, src_top) - 0.5;
        for x in x_start..x_end {
            let sx = ((x - dst_x0) as f64 + 0.5).mul_add(step_x, src_left) - 0.5;
            let sampled = if is_one_to_one {
                src.pixel(x, y)
            } else {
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
            let blending_configured = blending.alpha_k1 != 0
                || blending.alpha_k2 != 0
                || blending.src_fact_c != 0
                || blending.dst_fact_c != 0
                || blending.src_fact_a != 0
                || blending.dst_fact_a != 0;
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
    use super::blend_one;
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
        use super::blend_slot;
        use crate::config::{BlendingSlotConfig, SlotConfig};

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
}
