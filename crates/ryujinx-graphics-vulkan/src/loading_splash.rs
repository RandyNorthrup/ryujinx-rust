// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! In-window boot loading splash screen rasterizer.
//!
//! Replaces the 15–45 second solid-white / solid-black window period during
//! game startup (PPTC JIT load/compile, shader cache pre-warm, and initial
//! blank guest frames) with a crisp dark `SwitchEmu` splash card displaying:
//! - The game's embedded NACP cover icon (or `SwitchEmu` emblem fallback)
//! - The `SwitchEmu` brand header & `SWITCH 2` / `SWITCH` console badge
//! - Game title, version, title ID, and active graphics backend
//! - Live animated progress bar with smooth shimmer + real pipeline/shader
//!   compilation counters, elapsed timer, VRAM, and RAM telemetry
//!
//! Automatically dismissed at zero gameplay cost the instant the guest
//! presents its first non-blank frame (detected via [`is_frame_non_blank_rgba`]).

#![allow(clippy::suboptimal_flops)]

use std::time::Instant;

/// Loading splash canvas width in pixels (crisp 16:9).
pub const SPLASH_WIDTH: u32 = 960;
/// Loading splash canvas height in pixels (crisp 16:9).
pub const SPLASH_HEIGHT: u32 = 540;
/// Tiny downsampled blank-frame probe width in pixels.
pub const PROBE_WIDTH: u32 = 32;
/// Tiny downsampled blank-frame probe height in pixels.
pub const PROBE_HEIGHT: u32 = 18;

/// Static metadata and pre-decoded artwork for the in-window boot loading splash.
#[derive(Debug, Clone)]
pub struct LoadingSplashConfig {
    /// Human-readable game title.
    pub title_name: String,
    /// Display version from NACP (may be empty for homebrew/unversioned ROMs).
    pub display_version: String,
    /// 64-bit application title ID.
    pub title_id: u64,
    /// `true` for Nintendo Switch 2 titles (`0400...` / `.nup`).
    pub is_switch2: bool,
    /// Active graphics backend label (e.g. `"VULKAN"`).
    pub backend_label: String,
    /// Pre-decoded game cover icon `(width, height, rgba8)`.
    pub game_icon_rgba: Option<(u32, u32, Vec<u8>)>,
    /// Pre-decoded `SwitchEmu` brand emblem `(width, height, rgba8)`.
    pub brand_logo_rgba: Option<(u32, u32, Vec<u8>)>,
}

/// Live CPU-side boot splash state and reusable RGBA8 pixel canvas.
pub struct LoadingSplashOverlay {
    config: LoadingSplashConfig,
    started_at: Instant,
    last_splash_present: Option<Instant>,
    last_probe_at: Option<Instant>,
    guest_blank_frames: u64,
    probe_failures: u8,
    canvas: Vec<u8>,
}

impl LoadingSplashOverlay {
    /// Creates a new loading splash overlay initialized at `Instant::now()`.
    #[must_use]
    pub fn new(config: LoadingSplashConfig) -> Self {
        Self {
            config,
            started_at: Instant::now(),
            last_splash_present: None,
            last_probe_at: None,
            guest_blank_frames: 0,
            probe_failures: 0,
            canvas: vec![0u8; (SPLASH_WIDTH * SPLASH_HEIGHT * 4) as usize],
        }
    }

    /// Wall-clock seconds elapsed since the splash was activated.
    #[must_use]
    pub fn elapsed_secs(&self) -> f32 {
        self.started_at.elapsed().as_secs_f32()
    }

    /// Returns `true` if enough time (~32 ms / ~30 Hz) has elapsed since the
    /// last splash frame was presented to warrant rendering a fresh animation frame.
    #[must_use]
    pub fn should_present_now(&self) -> bool {
        self.last_splash_present
            .is_none_or(|t| t.elapsed().as_millis() >= 32)
    }

    /// Marks that a splash frame was just presented.
    pub fn note_splash_presented(&mut self) {
        self.last_splash_present = Some(Instant::now());
    }

    /// Returns `true` if enough time (~180 ms) has elapsed since the last
    /// blank-frame pixel probe (always `true` on the very first guest frame).
    #[must_use]
    pub fn should_probe_guest_frame(&self) -> bool {
        self.last_probe_at
            .is_none_or(|t| t.elapsed().as_millis() >= 180)
    }

    /// Records a guest frame probe attempt and whether it succeeded.
    pub fn note_probe_attempt(&mut self, failed: bool) {
        self.last_probe_at = Some(Instant::now());
        if failed {
            self.probe_failures = self.probe_failures.saturating_add(1);
        } else {
            self.probe_failures = 0;
        }
    }

    /// Records one blank (solid white/black/flat) guest frame suppressed by the splash.
    pub const fn note_blank_guest_frame(&mut self) {
        self.guest_blank_frames = self.guest_blank_frames.saturating_add(1);
    }

    /// Safety valve: dismiss automatically if probes repeatedly fail or a
    /// minimalist monochrome title stays uniform for over 90 seconds after
    /// presenting frames.
    #[must_use]
    pub fn should_force_dismiss(&self, presented_frames: u64) -> bool {
        self.probe_failures >= 3 || (presented_frames > 0 && self.elapsed_secs() >= 90.0)
    }

    /// Rasterizes one animated frame of the loading splash into `self.canvas`
    /// (`SPLASH_WIDTH x SPLASH_HEIGHT` RGBA8) and returns the raw byte slice.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    pub fn render_rgba(
        &mut self,
        compiled_pipelines: u64,
        compiling_pipelines: u64,
        gpl_fast_links: u64,
        presented_frames: u64,
        ram_mib: u64,
        vram_used_mib: u64,
        vram_budget_mib: u64,
    ) -> &[u8] {
        let elapsed = self.elapsed_secs();
        let is_s2 = self.config.is_switch2;

        // Primary & secondary accents (Switch 2 crimson-amber vs Switch 1 cyan-blue).
        let accent_a: [u8; 3] = if is_s2 { [225, 29, 72] } else { [6, 182, 212] };
        let accent_b: [u8; 3] = if is_s2 {
            [249, 115, 22]
        } else {
            [59, 130, 246]
        };

        // 1. Dark midnight vertical gradient + subtle radial glow behind the icon.
        let glow_center_x = (SPLASH_WIDTH / 2) as f32;
        let glow_center_y = 188.0_f32;
        let glow_r2 = 240.0_f32 * 240.0_f32;
        for y in 0..SPLASH_HEIGHT {
            let fy = y as f32 / SPLASH_HEIGHT as f32;
            let base_r = 9.0 + fy * 10.0;
            let base_g = 14.0 + fy * 14.0;
            let base_b = 26.0 + fy * 22.0;
            let dy = y as f32 - glow_center_y;
            let dy2 = dy * dy;
            let row_off = (y * SPLASH_WIDTH * 4) as usize;
            for x in 0..SPLASH_WIDTH {
                let dx = x as f32 - glow_center_x;
                let dist2 = dx * dx + dy2;
                let glow = if dist2 < glow_r2 {
                    let t = 1.0 - (dist2 / glow_r2);
                    t * t * 0.22
                } else {
                    0.0
                };
                let r = (base_r + glow * f32::from(accent_a[0])).min(255.0) as u8;
                let g = (base_g + glow * f32::from(accent_a[1])).min(255.0) as u8;
                let b = (base_b + glow * f32::from(accent_a[2])).min(255.0) as u8;
                let idx = row_off + (x as usize) * 4;
                self.canvas[idx] = r;
                self.canvas[idx + 1] = g;
                self.canvas[idx + 2] = b;
                self.canvas[idx + 3] = 255;
            }
        }

        // Top 3px accent strip.
        for x in 0..SPLASH_WIDTH {
            let t = x as f32 / SPLASH_WIDTH as f32;
            let col = lerp_rgb(accent_a, accent_b, t);
            fill_rect(&mut self.canvas, x, 0, 1, 3, [col[0], col[1], col[2], 255]);
        }

        // 2. Top Header: SwitchEmu brand emblem + wordmark on left, console pill on right.
        let mut header_x = 28u32;
        if let Some((lw, lh, ref lrgba)) = self.config.brand_logo_rgba {
            blit_rgba_scaled_rounded(&mut self.canvas, lrgba, lw, lh, header_x, 20, 34, 34, 7);
            header_x += 44;
        }
        draw_text(
            &mut self.canvas,
            header_x,
            30,
            "SWITCHEMU",
            2,
            [241, 245, 249, 255],
        );

        let badge_text = if is_s2 {
            "NINTENDO SWITCH 2"
        } else {
            "NINTENDO SWITCH"
        };
        let badge_w = text_width(badge_text, 1) + 24;
        let badge_x = SPLASH_WIDTH.saturating_sub(badge_w + 28);
        fill_rounded_rect(
            &mut self.canvas,
            badge_x.saturating_sub(1),
            23,
            badge_w + 2,
            26,
            7,
            [accent_a[0], accent_a[1], accent_a[2], 210],
        );
        fill_rounded_rect(
            &mut self.canvas,
            badge_x,
            24,
            badge_w,
            24,
            6,
            [accent_a[0] / 3, accent_a[1] / 3, accent_a[2] / 3, 240],
        );
        draw_text(
            &mut self.canvas,
            badge_x + 12,
            33,
            badge_text,
            1,
            [248, 250, 252, 255],
        );

        // 3. Centerpiece Game Cover Icon (184x184 framed card with drop shadow).
        let icon_size = 184u32;
        let icon_x = (SPLASH_WIDTH - icon_size) / 2;
        let icon_y = 84u32;
        // Soft shadow box behind icon.
        fill_rounded_rect(
            &mut self.canvas,
            icon_x.saturating_sub(4),
            icon_y + 4,
            icon_size + 8,
            icon_size + 8,
            18,
            [3, 6, 14, 170],
        );
        // Seamless rounded accent border around cover art.
        fill_rounded_rect(
            &mut self.canvas,
            icon_x.saturating_sub(4),
            icon_y.saturating_sub(4),
            icon_size + 8,
            icon_size + 8,
            17,
            [accent_b[0], accent_b[1], accent_b[2], 195],
        );
        // Dark matte card backing.
        fill_rounded_rect(
            &mut self.canvas,
            icon_x.saturating_sub(3),
            icon_y.saturating_sub(3),
            icon_size + 6,
            icon_size + 6,
            16,
            [24, 34, 54, 255],
        );
        if let Some((iw, ih, ref irgba)) = self.config.game_icon_rgba {
            blit_rgba_scaled_rounded(
                &mut self.canvas,
                irgba,
                iw,
                ih,
                icon_x,
                icon_y,
                icon_size,
                icon_size,
                14,
            );
        } else if let Some((lw, lh, ref lrgba)) = self.config.brand_logo_rgba {
            let pad = 28u32;
            blit_rgba_scaled_rounded(
                &mut self.canvas,
                lrgba,
                lw,
                lh,
                icon_x + pad,
                icon_y + pad,
                icon_size - pad * 2,
                icon_size - pad * 2,
                12,
            );
        } else {
            draw_text_centered(
                &mut self.canvas,
                SPLASH_WIDTH / 2,
                icon_y + icon_size / 2 - 14,
                "SE",
                4,
                [accent_a[0], accent_a[1], accent_a[2], 255],
            );
        }

        // 4. Game Title (centered, auto-scaled / wrapped cleanly).
        let title_upper = self.config.title_name.to_ascii_uppercase();
        let (title_lines, title_scale) = layout_title_lines(&title_upper, SPLASH_WIDTH - 120);
        let mut title_y = 290u32;
        for line in &title_lines {
            draw_text_centered(
                &mut self.canvas,
                SPLASH_WIDTH / 2,
                title_y,
                line,
                title_scale,
                [248, 250, 252, 255],
            );
            title_y += 7 * title_scale + 8;
        }

        // Subtitle: Version | Title ID | Backend.
        let subtitle = if self.config.display_version.is_empty() {
            format!(
                "{:016X}  |  {}",
                self.config.title_id, self.config.backend_label
            )
        } else {
            format!(
                "V{}  |  {:016X}  |  {}",
                self.config.display_version, self.config.title_id, self.config.backend_label
            )
        };
        draw_text_centered(
            &mut self.canvas,
            SPLASH_WIDTH / 2,
            title_y + 2,
            &subtitle,
            1,
            [148, 163, 184, 255],
        );

        // 5. Live Stage Label + Smooth Animated Progress Bar.
        let total_pso = compiled_pipelines.saturating_add(compiling_pipelines);
        let time_progress = 1.0 - (-elapsed / 20.0).exp();
        let stage_floor = if presented_frames > 0 {
            0.55
        } else if compiled_pipelines > 0 {
            0.30
        } else {
            0.08
        };
        let pso_ratio = if total_pso > 0 {
            (compiled_pipelines as f32 / total_pso as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let raw_progress = if compiling_pipelines > 0 {
            (stage_floor + (1.0 - stage_floor) * (0.45 * time_progress + 0.55 * pso_ratio))
                .clamp(0.08, 0.96)
        } else {
            (stage_floor + (0.94 - stage_floor) * time_progress).clamp(0.08, 0.95)
        };
        let pct_int = (raw_progress * 100.0).round() as u32;

        // Animated dots ("...", "..", ".") for unmistakable liveness.
        let dots = match ((elapsed * 2.5) as u32) % 4 {
            0 => "",
            1 => ".",
            2 => "..",
            _ => "...",
        };
        let status_label = if compiling_pipelines > 0 {
            format!(
                "COMPILING SHADERS ({compiled_pipelines} READY, +{compiling_pipelines} ACTIVE){dots}"
            )
        } else if presented_frames == 0 && compiled_pipelines == 0 {
            format!("INITIALIZING SYSTEM & CPU JIT CACHE{dots}")
        } else if presented_frames == 0 {
            format!("LOADING SHADER CACHE & GAME ENGINE ({compiled_pipelines} READY){dots}")
        } else {
            format!("LOADING TITLE SCREEN & GAME ASSETS{dots}")
        };

        let bar_w = 580u32;
        let bar_h = 14u32;
        let bar_x = (SPLASH_WIDTH - bar_w) / 2;
        let bar_y = 408u32;

        draw_text(
            &mut self.canvas,
            bar_x,
            bar_y - 18,
            &status_label,
            1,
            [226, 232, 240, 255],
        );
        let pct_label = format!("{pct_int:2}%");
        let pct_w = text_width(&pct_label, 1);
        draw_text(
            &mut self.canvas,
            bar_x + bar_w - pct_w,
            bar_y - 18,
            &pct_label,
            1,
            [accent_b[0], accent_b[1], accent_b[2], 255],
        );

        // Progress bar track.
        fill_rounded_rect(
            &mut self.canvas,
            bar_x,
            bar_y,
            bar_w,
            bar_h,
            7,
            [22, 31, 48, 255],
        );
        stroke_rect(
            &mut self.canvas,
            bar_x,
            bar_y,
            bar_w,
            bar_h,
            [47, 63, 92, 220],
        );

        // Filled bar + sweeping bright shimmer highlight.
        let fill_w = ((bar_w - 4) as f32 * raw_progress).round().max(12.0) as u32;
        let shimmer_cycle = (elapsed * 0.72).fract();
        let shimmer_cx = (bar_x + 2) as f32 + shimmer_cycle * (fill_w as f32 + 120.0) - 60.0;
        let shimmer_half = 56.0_f32;
        for dx in 0..fill_w {
            let px = bar_x + 2 + dx;
            let grad_t = dx as f32 / (bar_w - 4).max(1) as f32;
            let base = lerp_rgb(accent_a, accent_b, grad_t);
            let dist = (px as f32 - shimmer_cx).abs();
            let boost = if dist < shimmer_half {
                let s = 1.0 - dist / shimmer_half;
                s * s * 0.55
            } else {
                0.0
            };
            let col = [
                (f32::from(base[0]) + (255.0 - f32::from(base[0])) * boost) as u8,
                (f32::from(base[1]) + (255.0 - f32::from(base[1])) * boost) as u8,
                (f32::from(base[2]) + (255.0 - f32::from(base[2])) * boost) as u8,
                255,
            ];
            fill_rect(&mut self.canvas, px, bar_y + 2, 1, bar_h - 4, col);
        }

        // 6. Live Telemetry Row below the progress bar.
        let total_secs = elapsed as u64;
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        let telem = if vram_budget_mib > 0 {
            format!(
                "ELAPSED {mins:02}:{secs:02}  |  SHADERS {compiled_pipelines} (GPL {gpl_fast_links})  |  VRAM {vram_used_mib}/{vram_budget_mib}M  |  RAM {ram_mib}M"
            )
        } else {
            format!(
                "ELAPSED {mins:02}:{secs:02}  |  SHADERS {compiled_pipelines} (GPL {gpl_fast_links})  |  RAM {ram_mib}M"
            )
        };
        draw_text_centered(
            &mut self.canvas,
            SPLASH_WIDTH / 2,
            bar_y + 28,
            &telem,
            1,
            [148, 163, 184, 255],
        );

        // 7. Reassuring footer note.
        draw_text_centered(
            &mut self.canvas,
            SPLASH_WIDTH / 2,
            SPLASH_HEIGHT - 34,
            "BUILDING SHADER AND CPU CACHES - SUBSEQUENT LAUNCHES ARE MUCH FASTER",
            1,
            [100, 116, 139, 255],
        );

        &self.canvas
    }
}

/// Rasterizes a sleek mid-game cold shader compile stall card.
///
/// Produces a `SPLASH_WIDTH x SPLASH_HEIGHT` RGBA8 frame featuring a compact
/// dark translucent pill (`"COMPILING SHADERS (N READY, +M ACTIVE)..."`) with
/// an animated progress shimmer bar.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn render_shader_compile_banner_rgba(
    compiled_pipelines: u64,
    compiling_pipelines: u64,
    elapsed_secs: f32,
    is_switch2: bool,
) -> Vec<u8> {
    let mut canvas = vec![0u8; (SPLASH_WIDTH * SPLASH_HEIGHT * 4) as usize];
    let accent_a: [u8; 3] = if is_switch2 {
        [225, 29, 72]
    } else {
        [6, 182, 212]
    };
    let accent_b: [u8; 3] = if is_switch2 {
        [249, 115, 22]
    } else {
        [59, 130, 246]
    };

    // Subtle dark midnight backdrop so the compact pill pops cleanly on any display.
    for y in 0..SPLASH_HEIGHT {
        let fy = y as f32 / SPLASH_HEIGHT as f32;
        let r = (10.0 + fy * 8.0) as u8;
        let g = (15.0 + fy * 11.0) as u8;
        let b = (27.0 + fy * 18.0) as u8;
        let row = (y * SPLASH_WIDTH * 4) as usize;
        for x in 0..SPLASH_WIDTH {
            let idx = row + (x as usize) * 4;
            canvas[idx] = r;
            canvas[idx + 1] = g;
            canvas[idx + 2] = b;
            canvas[idx + 3] = 255;
        }
    }

    // Centered sleek dark translucent pill card.
    let pill_w = 660u32;
    let pill_h = 104u32;
    let pill_x = (SPLASH_WIDTH - pill_w) / 2;
    let pill_y = (SPLASH_HEIGHT - pill_h) / 2;
    fill_rounded_rect(
        &mut canvas,
        pill_x.saturating_sub(3),
        pill_y + 4,
        pill_w + 6,
        pill_h + 6,
        18,
        [2, 5, 12, 185],
    );
    fill_rounded_rect(
        &mut canvas,
        pill_x.saturating_sub(1),
        pill_y.saturating_sub(1),
        pill_w + 2,
        pill_h + 2,
        16,
        [accent_a[0], accent_a[1], accent_a[2], 195],
    );
    fill_rounded_rect(
        &mut canvas,
        pill_x,
        pill_y,
        pill_w,
        pill_h,
        15,
        [15, 23, 42, 236],
    );

    let dots = match ((elapsed_secs.max(0.0) * 2.5) as u32) % 4 {
        0 => "",
        1 => ".",
        2 => "..",
        _ => "...",
    };
    let status = format!(
        "COMPILING SHADERS ({compiled_pipelines} READY, +{compiling_pipelines} ACTIVE){dots}"
    );
    draw_text_centered(
        &mut canvas,
        SPLASH_WIDTH / 2,
        pill_y + 22,
        &status,
        1,
        [241, 245, 249, 255],
    );

    // Compact indeterminate progress bar with sweeping luminous shimmer.
    let bar_w = pill_w - 72;
    let bar_h = 12u32;
    let bar_x = (SPLASH_WIDTH - bar_w) / 2;
    let bar_y = pill_y + 48;
    fill_rounded_rect(
        &mut canvas,
        bar_x,
        bar_y,
        bar_w,
        bar_h,
        6,
        [30, 41, 59, 255],
    );
    stroke_rect(&mut canvas, bar_x, bar_y, bar_w, bar_h, [51, 65, 85, 220]);

    let inner_w = bar_w.saturating_sub(4);
    let cycle = (elapsed_secs.max(0.0) * 0.65).fract();
    let shimmer_cx = (bar_x + 2) as f32 + cycle * (inner_w as f32 + 160.0) - 80.0;
    let shimmer_half = 76.0_f32;
    for dx in 0..inner_w {
        let px = bar_x + 2 + dx;
        let grad_t = dx as f32 / inner_w.max(1) as f32;
        let base = lerp_rgb(accent_a, accent_b, grad_t);
        let dist = (px as f32 - shimmer_cx).abs();
        let boost = if dist < shimmer_half {
            let s = 1.0 - dist / shimmer_half;
            s * s
        } else {
            0.0
        };
        let alpha_mix = 0.25 + 0.75 * boost;
        let col = [
            (30.0 + (f32::from(base[0]) - 30.0) * alpha_mix + 95.0 * boost).min(255.0) as u8,
            (41.0 + (f32::from(base[1]) - 41.0) * alpha_mix + 95.0 * boost).min(255.0) as u8,
            (59.0 + (f32::from(base[2]) - 59.0) * alpha_mix + 95.0 * boost).min(255.0) as u8,
            255,
        ];
        fill_rect(&mut canvas, px, bar_y + 2, 1, bar_h - 4, col);
    }

    draw_text_centered(
        &mut canvas,
        SPLASH_WIDTH / 2,
        pill_y + 74,
        "GAMEPLAY WILL RESUME AUTOMATICALLY ONCE SHADER COMPILATION FINISHES",
        1,
        [148, 163, 184, 255],
    );

    canvas
}

/// Returns `true` when the downsampled `RGBA8` probe buffer contains real
/// visual content (logos, text, UI, or 3D artwork) rather than a flat solid
/// white, black, or gray blank boot frame.
#[must_use]
pub fn is_frame_non_blank_rgba(rgba: &[u8]) -> bool {
    if rgba.len() < 8 {
        return false;
    }
    let mut min_r = 255u8;
    let mut max_r = 0u8;
    let mut min_g = 255u8;
    let mut max_g = 0u8;
    let mut min_b = 255u8;
    let mut max_b = 0u8;
    for px in rgba.chunks_exact(4) {
        min_r = min_r.min(px[0]);
        max_r = max_r.max(px[0]);
        min_g = min_g.min(px[1]);
        max_g = max_g.max(px[1]);
        min_b = min_b.min(px[2]);
        max_b = max_b.max(px[2]);
    }
    let spread = (max_r - min_r).max(max_g - min_g).max(max_b - min_b);
    let chroma = max_r
        .abs_diff(max_g)
        .max(max_g.abs_diff(max_b))
        .max(max_r.abs_diff(max_b));
    spread >= 16 || chroma >= 24
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (f32::from(a[0]) + (f32::from(b[0]) - f32::from(a[0])) * t) as u8,
        (f32::from(a[1]) + (f32::from(b[1]) - f32::from(a[1])) * t) as u8,
        (f32::from(a[2]) + (f32::from(b[2]) - f32::from(a[2])) * t) as u8,
    ]
}

fn layout_title_lines(title: &str, max_width_px: u32) -> (Vec<String>, u32) {
    let trimmed = title.trim();
    if trimmed.is_empty() {
        return (vec!["LOADING GAME".to_owned()], 3);
    }
    // Single line at 3x scale if it fits cleanly.
    if text_width(trimmed, 3) <= max_width_px {
        return (vec![trimmed.to_owned()], 3);
    }
    // Single line at 2x scale if it fits cleanly.
    if text_width(trimmed, 2) <= max_width_px {
        return (vec![trimmed.to_owned()], 2);
    }
    // Wrap into up to 2 lines at 2x scale using character counts (never raw
    // byte lengths) so multibyte UTF-8 titles wrap accurately and never panic.
    let max_chars = (max_width_px / 12).max(16) as usize;
    let mut line1 = String::new();
    let mut line2 = String::new();
    let mut line1_chars = 0usize;
    for word in trimmed.split_whitespace() {
        let word_chars = word.chars().count();
        if line1.is_empty() || (line2.is_empty() && line1_chars + 1 + word_chars <= max_chars) {
            if !line1.is_empty() {
                line1.push(' ');
                line1_chars += 1;
            }
            line1.push_str(word);
            line1_chars += word_chars;
        } else {
            if !line2.is_empty() {
                line2.push(' ');
            }
            line2.push_str(word);
        }
    }
    // Split a single overly long whitespace-free token (e.g., CJK titles) across
    // both lines at a UTF-8 character boundary before applying ellipsis.
    if line2.is_empty() && line1_chars > max_chars {
        if let Some((split_byte, _)) = line1.char_indices().nth(max_chars) {
            line2 = line1.split_off(split_byte);
        }
    }
    truncate_chars_ellipsis(&mut line1, max_chars);
    truncate_chars_ellipsis(&mut line2, max_chars);
    if line2.is_empty() {
        (vec![line1], 2)
    } else {
        (vec![line1, line2], 2)
    }
}

fn truncate_chars_ellipsis(text: &mut String, max_chars: usize) {
    if text.chars().count() <= max_chars {
        return;
    }
    let keep = max_chars.saturating_sub(3);
    if let Some((byte_idx, _)) = text.char_indices().nth(keep) {
        text.truncate(byte_idx);
    }
    text.push_str("...");
}

#[allow(clippy::cast_possible_truncation)]
fn text_width(text: &str, scale: u32) -> u32 {
    let s = scale.max(1);
    let n = text.chars().count() as u32;
    if n == 0 {
        0
    } else {
        n.saturating_mul(6 * s).saturating_sub(s)
    }
}

fn put_pixel_blend(buf: &mut [u8], x: u32, y: u32, col: [u8; 4]) {
    if x >= SPLASH_WIDTH || y >= SPLASH_HEIGHT || col[3] == 0 {
        return;
    }
    let idx = ((y * SPLASH_WIDTH + x) * 4) as usize;
    if col[3] == 255 {
        buf[idx..idx + 4].copy_from_slice(&col);
        return;
    }
    let sa = u16::from(col[3]);
    let inv = 255 - sa;
    #[allow(clippy::cast_possible_truncation)]
    {
        buf[idx] = ((u16::from(col[0]) * sa + u16::from(buf[idx]) * inv) / 255) as u8;
        buf[idx + 1] = ((u16::from(col[1]) * sa + u16::from(buf[idx + 1]) * inv) / 255) as u8;
        buf[idx + 2] = ((u16::from(col[2]) * sa + u16::from(buf[idx + 2]) * inv) / 255) as u8;
        buf[idx + 3] = 255;
    }
}

fn fill_rect(buf: &mut [u8], x: u32, y: u32, w: u32, h: u32, col: [u8; 4]) {
    let x1 = x.saturating_add(w).min(SPLASH_WIDTH);
    let y1 = y.saturating_add(h).min(SPLASH_HEIGHT);
    for py in y..y1 {
        for px in x..x1 {
            put_pixel_blend(buf, px, py, col);
        }
    }
}

fn fill_rounded_rect(
    buf: &mut [u8],
    origin_x: u32,
    origin_y: u32,
    width: u32,
    height: u32,
    radius: u32,
    col: [u8; 4],
) {
    let radius = radius.min(width / 2).min(height / 2);
    let radius_sq = i64::from(radius) * i64::from(radius);
    for dy in 0..height {
        for dx in 0..width {
            if inside_rounded_rect(dx, dy, width, height, radius, radius_sq) {
                put_pixel_blend(buf, origin_x + dx, origin_y + dy, col);
            }
        }
    }
}

fn inside_rounded_rect(
    dx: u32,
    dy: u32,
    width: u32,
    height: u32,
    radius: u32,
    radius_sq: i64,
) -> bool {
    if radius == 0 {
        return true;
    }
    let cx = if dx < radius {
        i64::from(radius) - i64::from(dx) - 1
    } else if dx >= width - radius {
        i64::from(dx) - i64::from(width - radius)
    } else {
        return true;
    };
    let cy = if dy < radius {
        i64::from(radius) - i64::from(dy) - 1
    } else if dy >= height - radius {
        i64::from(dy) - i64::from(height - radius)
    } else {
        return true;
    };
    cx * cx + cy * cy <= radius_sq
}

fn stroke_rect(buf: &mut [u8], x: u32, y: u32, w: u32, h: u32, col: [u8; 4]) {
    if w == 0 || h == 0 {
        return;
    }
    fill_rect(buf, x, y, w, 1, col);
    fill_rect(buf, x, y + h - 1, w, 1, col);
    fill_rect(buf, x, y, 1, h, col);
    fill_rect(buf, x + w - 1, y, 1, h, col);
}

/// Bilinear-scaled RGBA8 blit clipped to a rounded rectangle.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn blit_rgba_scaled_rounded(
    dst: &mut [u8],
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_x: u32,
    dst_y: u32,
    dst_w: u32,
    dst_h: u32,
    radius: u32,
) {
    let expected = (src_w as usize)
        .saturating_mul(src_h as usize)
        .saturating_mul(4);
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || src.len() < expected {
        return;
    }
    let r = radius.min(dst_w / 2).min(dst_h / 2);
    let r2 = i64::from(r) * i64::from(r);
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * src_h as f32 / dst_h as f32) as u32;
        let sy = sy.min(src_h - 1);
        for dx in 0..dst_w {
            if !inside_rounded_rect(dx, dy, dst_w, dst_h, r, r2) {
                continue;
            }
            let sx = ((dx as f32 + 0.5) * src_w as f32 / dst_w as f32) as u32;
            let sx = sx.min(src_w - 1);
            let si = ((sy * src_w + sx) as usize) * 4;
            let col = [src[si], src[si + 1], src[si + 2], src[si + 3]];
            put_pixel_blend(dst, dst_x + dx, dst_y + dy, col);
        }
    }
}

fn draw_text_centered(buf: &mut [u8], cx: u32, y: u32, text: &str, scale: u32, col: [u8; 4]) {
    let w = text_width(text, scale);
    let x = cx.saturating_sub(w / 2);
    draw_text(buf, x, y, text, scale, col);
}

fn draw_text(buf: &mut [u8], x: u32, y: u32, text: &str, scale: u32, col: [u8; 4]) {
    let s = scale.max(1);
    let mut cx = x;
    for ch in text.chars() {
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        for (row, &bits) in glyph.iter().enumerate() {
            for col_idx in 0..5u32 {
                if (bits & (1 << (4 - col_idx))) != 0 {
                    #[allow(clippy::cast_possible_truncation)]
                    fill_rect(buf, cx + col_idx * s, y + (row as u32) * s, s, s, col);
                }
            }
        }
        cx = cx.saturating_add(6 * s);
    }
}

/// Compact 5x7 pixel font for uppercase ASCII, digits, and splash punctuation.
const fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::{
        LoadingSplashConfig, LoadingSplashOverlay, SPLASH_HEIGHT, SPLASH_WIDTH,
        is_frame_non_blank_rgba, layout_title_lines,
    };

    #[test]
    fn blank_frame_detector_distinguishes_solid_boot_screens_from_real_visuals() {
        let solid_white = [255u8, 255, 255, 255].repeat(32 * 18);
        let solid_black = [0u8, 0, 0, 255].repeat(32 * 18);
        let solid_gray = [128u8, 128, 128, 255].repeat(32 * 18);
        assert!(!is_frame_non_blank_rgba(&solid_white));
        assert!(!is_frame_non_blank_rgba(&solid_black));
        assert!(!is_frame_non_blank_rgba(&solid_gray));

        // White logo text on black background triggers non-blank immediately.
        let mut logo_on_black = solid_black;
        logo_on_black[100..104].copy_from_slice(&[240, 240, 240, 255]);
        assert!(is_frame_non_blank_rgba(&logo_on_black));

        // Saturated colored splash screen also counts as non-blank.
        let solid_red = [220u8, 20, 30, 255].repeat(32 * 18);
        assert!(is_frame_non_blank_rgba(&solid_red));
    }

    #[test]
    fn loading_splash_renders_icon_title_and_progress_bar() {
        let icon = [30u8, 200, 120, 255].repeat(16 * 16);
        let mut overlay = LoadingSplashOverlay::new(LoadingSplashConfig {
            title_name: "Mario Kart World".to_owned(),
            display_version: "1.8.0".to_owned(),
            title_id: 0x0400_C3F0_0006_E000,
            is_switch2: true,
            backend_label: "VULKAN".to_owned(),
            game_icon_rgba: Some((16, 16, icon)),
            brand_logo_rgba: None,
        });
        let rgba = overlay.render_rgba(142, 18, 120, 0, 2400, 1800, 9917);
        assert_eq!(rgba.len(), (SPLASH_WIDTH * SPLASH_HEIGHT * 4) as usize);
        assert!(is_frame_non_blank_rgba(rgba));
        // Confirm game icon pixels were composited onto the splash canvas.
        let green_icon_px = rgba
            .chunks_exact(4)
            .filter(|px| px[1] > 180 && px[0] < 60)
            .count();
        assert!(green_icon_px > 1000, "green_icon_px={green_icon_px}");
    }

    #[test]
    fn layout_title_lines_handles_multibyte_utf8_without_panicking() {
        // Exact long ASCII + CJK title that panicked when byte-indexed (92 bytes
        // on line 2, but only 32 characters so it fits cleanly without ellipsis).
        let mixed_fit = format!("{}{}", "A ".repeat(36), "あ".repeat(30));
        let (lines_fit, scale_fit) = layout_title_lines(&mixed_fit, 840);
        assert_eq!(scale_fit, 2);
        assert_eq!(lines_fit.len(), 2);
        for line in &lines_fit {
            assert!(line.chars().count() <= 70, "line too long: {line:?}");
        }
        assert!(!lines_fit[1].ends_with("..."));

        // Overlong ASCII + CJK line 2 (> 70 chars) truncates at a UTF-8 char boundary.
        let mixed_long = format!("{}{}", "A ".repeat(36), "あ".repeat(80));
        let (lines_long, scale_long) = layout_title_lines(&mixed_long, 840);
        assert_eq!(scale_long, 2);
        assert_eq!(lines_long.len(), 2);
        for line in &lines_long {
            assert!(line.chars().count() <= 70, "line too long: {line:?}");
        }
        assert_eq!(lines_long[1].chars().count(), 70);
        assert!(lines_long[1].ends_with("..."));

        // Single whitespace-free CJK title exceeding 2 lines also wraps & truncates safely.
        let cjk_only = "ゼルダの伝説ティアーズオブザキングダム".repeat(10);
        let (cjk_lines, cjk_scale) = layout_title_lines(&cjk_only, 840);
        assert_eq!(cjk_scale, 2);
        assert_eq!(cjk_lines.len(), 2);
        assert_eq!(cjk_lines[0].chars().count(), 70);
        assert_eq!(cjk_lines[1].chars().count(), 70);
        assert!(cjk_lines[1].ends_with("..."));
    }

    #[test]
    fn shader_compile_banner_renders_pill_and_animated_shimmer() {
        use super::render_shader_compile_banner_rgba;

        let frame_a = render_shader_compile_banner_rgba(320, 4, 0.25, true);
        let frame_b = render_shader_compile_banner_rgba(320, 4, 0.85, true);
        let expected_len = (SPLASH_WIDTH * SPLASH_HEIGHT * 4) as usize;
        assert_eq!(frame_a.len(), expected_len);
        assert_eq!(frame_b.len(), expected_len);
        assert!(is_frame_non_blank_rgba(&frame_a));
        assert_ne!(
            frame_a, frame_b,
            "animated shimmer and dots must advance across elapsed_secs"
        );

        let frame_s1 = render_shader_compile_banner_rgba(42, 1, 0.5, false);
        assert_eq!(frame_s1.len(), expected_len);
        assert!(is_frame_non_blank_rgba(&frame_s1));
    }
}
