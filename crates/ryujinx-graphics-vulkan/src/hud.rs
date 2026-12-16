//! Pure-Rust in-window performance HUD overlay rasterizer (`F3` toggle).
//!
//! Renders a translucent telemetry card (`344 x 128` RGBA8) containing:
//! - Live FPS, average frametime (ms), and 1% low FPS
//! - Active VSync / Turbo / Paused badge, Resolution Scale, Docked/Handheld, Backend
//! - Compiled / compiling shader & GPL fast-link count + process resident RAM (MiB)
//! - 120-frame color-coded frametime sparkline graph (`16.7 ms` & `33.3 ms` guide lines)
//!
//! Uploaded to a tiny GPU texture and alpha-blended onto the swapchain inside the
//! existing present render pass (zero extra render passes, zero overhead when hidden).

use std::collections::VecDeque;
use std::time::Instant;

/// HUD overlay surface width in pixels.
pub const HUD_WIDTH: u32 = 344;
/// HUD overlay surface height in pixels.
pub const HUD_HEIGHT: u32 = 144;
/// Number of recent frame times retained for the sparkline and 1% low metric.
const HISTORY_LEN: usize = 120;

/// Metadata shown on the HUD overlay (updated by the windowing frontend).
#[derive(Debug, Clone)]
pub struct HudMetadata {
    /// Internal resolution scale multiplier (e.g. `1.0`, `2.0`).
    pub res_scale: f32,
    /// `true` = Docked (1080p), `false` = Handheld (720p).
    pub docked: bool,
    /// Short VSync mode label (`"Switch"`, `"Unbound"`, `"120Hz"`).
    pub vsync_label: String,
    /// Whether Turbo Mode (`F4`) is active.
    pub turbo: bool,
    /// Configured Turbo speed multiplier.
    pub turbo_multiplier: f32,
    /// Whether emulation is currently paused (`F5`).
    pub paused: bool,
    /// Graphics backend label (`"VULKAN"`).
    pub backend_label: String,
}

impl Default for HudMetadata {
    fn default() -> Self {
        Self {
            res_scale: 1.0,
            docked: true,
            vsync_label: "Switch".to_owned(),
            turbo: false,
            turbo_multiplier: 2.0,
            paused: false,
            backend_label: "VULKAN".to_owned(),
        }
    }
}

/// CPU-side HUD state, frame-time ring buffer, and RGBA8 pixel canvas.
pub struct HudOverlay {
    /// Whether the HUD is currently visible (`F3` toggles).
    pub enabled: bool,
    /// Live runtime metadata displayed on the card.
    pub meta: HudMetadata,
    last_present: Option<Instant>,
    frame_times_ms: VecDeque<f32>,
    canvas: Vec<u8>,
}

impl Default for HudOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl HudOverlay {
    /// Creates a hidden HUD overlay with an initialized `344 x 128` RGBA8 canvas.
    #[must_use]
    pub fn new() -> Self {
        Self {
            enabled: false,
            meta: HudMetadata::default(),
            last_present: None,
            frame_times_ms: VecDeque::with_capacity(HISTORY_LEN),
            canvas: vec![0u8; (HUD_WIDTH * HUD_HEIGHT * 4) as usize],
        }
    }

    /// Records a newly presented frame timestamp and updates the rolling
    /// 120-frame frametime history.
    pub fn record_frame(&mut self) {
        let now = Instant::now();
        if let Some(prev) = self.last_present {
            let dt_ms = now.duration_since(prev).as_secs_f32() * 1000.0;
            self.push_frametime_ms(dt_ms);
        }
        self.last_present = Some(now);
    }

    /// Appends one explicit frametime sample in milliseconds (used by [`record_frame`]
    /// and unit tests).
    pub fn push_frametime_ms(&mut self, dt_ms: f32) {
        if !dt_ms.is_finite() || dt_ms <= 0.0 {
            return;
        }
        if self.frame_times_ms.len() >= HISTORY_LEN {
            self.frame_times_ms.pop_front();
        }
        self.frame_times_ms.push_back(dt_ms.clamp(0.1, 500.0));
    }

    /// Computes `(fps, avg_ms, low_1pct_fps)` over the rolling frame history.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn metrics(&self) -> (f32, f32, f32) {
        if self.frame_times_ms.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let sum: f32 = self.frame_times_ms.iter().copied().sum();
        let avg_ms = sum / (self.frame_times_ms.len() as f32);
        let fps = if avg_ms > 0.01 { 1000.0 / avg_ms } else { 0.0 };

        let mut sorted: Vec<f32> = self.frame_times_ms.iter().copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // 1% low FPS corresponds to the 99th percentile (worst) frametime.
        let p99_idx = ((sorted.len() * 99) / 100).min(sorted.len() - 1);
        let p99_ms = sorted[p99_idx];
        let low_1pct = if p99_ms > 0.01 { 1000.0 / p99_ms } else { 0.0 };
        (fps, avg_ms, low_1pct)
    }

    /// Rasterizes the latest HUD frame into `self.canvas` (`HUD_WIDTH x HUD_HEIGHT`
    /// RGBA8) and returns the raw byte slice ready for GPU staging upload.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn render_rgba(
        &mut self,
        compiled_pipelines: u64,
        compiling_pipelines: u64,
        gpl_fast_links: u64,
        ram_mib: u64,
        vram_used_mib: u64,
        vram_budget_mib: u64,
    ) -> &[u8] {
        // Clear translucent card background.
        fill_rect(
            &mut self.canvas,
            0,
            0,
            HUD_WIDTH,
            HUD_HEIGHT,
            [12, 16, 26, 218],
        );
        // Subtle 1px slate/blue border.
        let border_col = if self.meta.paused {
            [239, 68, 68, 255]
        } else if self.meta.turbo {
            [245, 158, 11, 255]
        } else {
            [59, 130, 246, 240]
        };
        stroke_rect(&mut self.canvas, 0, 0, HUD_WIDTH, HUD_HEIGHT, border_col);

        let (fps, avg_ms, low_1pct) = self.metrics();
        let fps_col = if self.meta.paused {
            [248, 113, 113, 255]
        } else if fps >= 55.0 || fps == 0.0 {
            [74, 222, 128, 255]
        } else if fps >= 28.0 {
            [250, 204, 21, 255]
        } else {
            [248, 113, 113, 255]
        };

        // Line 1: FPS + Frametime + 1% Low.
        let line1 = format!("FPS {:5.1}  {:4.1}ms  1%L {:4.1}", fps, avg_ms, low_1pct);
        draw_text(&mut self.canvas, 10, 9, &line1, 1, fps_col);

        // Status pill on top-right if PAUSED or TURBO.
        if self.meta.paused {
            fill_rect(&mut self.canvas, 268, 7, 66, 13, [185, 28, 28, 245]);
            draw_text(&mut self.canvas, 274, 10, "PAUSED", 1, [255, 255, 255, 255]);
        } else if self.meta.turbo {
            fill_rect(&mut self.canvas, 256, 7, 78, 13, [180, 83, 9, 245]);
            let badge = format!("TURBO {:.1}X", self.meta.turbo_multiplier);
            draw_text(&mut self.canvas, 260, 10, &badge, 1, [255, 255, 255, 255]);
        } else {
            draw_text(
                &mut self.canvas,
                282,
                9,
                &self.meta.backend_label,
                1,
                [147, 197, 253, 255],
            );
        }

        // Line 2: Resolution scale + Docked/Handheld + VSync mode.
        let mode_str = if self.meta.docked { "1080P" } else { "720P" };
        let scale_str = if self.meta.res_scale.fract().abs() < 0.01 {
            format!("{:.0}X", self.meta.res_scale)
        } else {
            format!("{:.2}X", self.meta.res_scale)
        };
        let line2 = format!(
            "RES {} {}  VSYNC {}",
            scale_str,
            mode_str,
            self.meta.vsync_label.to_ascii_uppercase()
        );
        draw_text(&mut self.canvas, 10, 25, &line2, 1, [226, 232, 240, 255]);

        // Line 3: Pipelines/GPL telemetry.
        let line3 = if compiling_pipelines > 0 {
            format!(
                "PSO {} (+{})  GPL {}",
                compiled_pipelines, compiling_pipelines, gpl_fast_links
            )
        } else {
            format!("PSO {} (GPL {})", compiled_pipelines, gpl_fast_links)
        };
        let pso_col = if compiling_pipelines > 0 {
            [250, 204, 21, 255]
        } else {
            [148, 163, 184, 255]
        };
        draw_text(&mut self.canvas, 10, 41, &line3, 1, pso_col);

        // Line 4: Live GPU VRAM (`VK_EXT_memory_budget`) + Process Resident RAM.
        let (vram_str, vram_col) = if vram_budget_mib > 0 {
            let pct = (vram_used_mib as f32) / (vram_budget_mib as f32);
            let col = if pct >= 0.88 {
                [248, 113, 113, 255]
            } else if pct >= 0.70 {
                [250, 204, 21, 255]
            } else {
                [125, 211, 252, 255]
            };
            (
                format!(
                    "VRAM {}/{}M  RAM {}M",
                    vram_used_mib, vram_budget_mib, ram_mib
                ),
                col,
            )
        } else {
            (format!("RAM {}M", ram_mib), [148, 163, 184, 255])
        };
        draw_text(&mut self.canvas, 10, 57, &vram_str, 1, vram_col);

        // Divider + Frametime Sparkline Box (x = 10..334, y = 74..134).
        let gx = 10u32;
        let gy = 74u32;
        let gw = 324u32;
        let gh = 60u32;
        fill_rect(&mut self.canvas, gx, gy, gw, gh, [6, 9, 16, 210]);
        stroke_rect(&mut self.canvas, gx, gy, gw, gh, [51, 65, 85, 220]);

        // Horizontal reference lines: 16.67ms (60fps) & 33.33ms (30fps) on 0..50ms scale.
        let max_ms = 50.0_f32;
        let y_16 = gy + gh - 2 - ((16.67 / max_ms) * (gh - 4) as f32) as u32;
        let y_33 = gy + gh - 2 - ((33.33 / max_ms) * (gh - 4) as f32) as u32;
        fill_rect(&mut self.canvas, gx + 1, y_16, gw - 2, 1, [34, 197, 94, 95]);
        fill_rect(&mut self.canvas, gx + 1, y_33, gw - 2, 1, [234, 179, 8, 95]);

        // Draw up to 120 bars from right to left (2px bar + 0px gap -> 240px, or 2px + 0.6px).
        let count = self.frame_times_ms.len();
        let start_slot = HISTORY_LEN.saturating_sub(count);
        for (i, &ms) in self.frame_times_ms.iter().enumerate() {
            let slot = start_slot + i;
            let bar_x = gx + 2 + ((slot as u32) * (gw - 4)) / (HISTORY_LEN as u32);
            let bar_w = 2u32;
            let norm = (ms / max_ms).clamp(0.02, 1.0);
            let bar_h = ((norm * (gh - 4) as f32).round() as u32).clamp(1, gh - 4);
            let bar_y = gy + gh - 2 - bar_h;
            let col = if ms <= 18.5 {
                [74, 222, 128, 235]
            } else if ms <= 35.0 {
                [250, 204, 21, 235]
            } else {
                [248, 113, 113, 240]
            };
            fill_rect(&mut self.canvas, bar_x, bar_y, bar_w, bar_h, col);
        }

        // Tiny scale legend inside sparkline top-right.
        draw_text(
            &mut self.canvas,
            gx + 4,
            gy + 3,
            "50MS",
            1,
            [100, 116, 139, 220],
        );
        draw_text(
            &mut self.canvas,
            gx + gw - 30,
            y_16.saturating_sub(8),
            "16.7",
            1,
            [74, 222, 128, 170],
        );

        &self.canvas
    }
}

fn put_pixel(buf: &mut [u8], x: u32, y: u32, col: [u8; 4]) {
    if x >= HUD_WIDTH || y >= HUD_HEIGHT {
        return;
    }
    let idx = ((y * HUD_WIDTH + x) * 4) as usize;
    buf[idx..idx + 4].copy_from_slice(&col);
}

fn fill_rect(buf: &mut [u8], x: u32, y: u32, w: u32, h: u32, col: [u8; 4]) {
    let x1 = x.saturating_add(w).min(HUD_WIDTH);
    let y1 = y.saturating_add(h).min(HUD_HEIGHT);
    for py in y..y1 {
        for px in x..x1 {
            put_pixel(buf, px, py, col);
        }
    }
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

/// Compact 5x7 pixel font for uppercase ASCII, digits, and HUD punctuation.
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
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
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
    use super::{HUD_HEIGHT, HUD_WIDTH, HudOverlay};

    #[test]
    fn hud_computes_fps_and_1pct_low_and_renders_rgba() {
        let mut hud = HudOverlay::new();
        hud.enabled = true;
        hud.meta.res_scale = 2.0;
        hud.meta.vsync_label = "Switch".to_owned();
        for _ in 0..99 {
            hud.push_frametime_ms(16.667);
        }
        hud.push_frametime_ms(33.333);

        let (fps, avg_ms, low_1pct) = hud.metrics();
        assert!((fps - 59.4).abs() < 1.0, "fps={fps}");
        assert!((avg_ms - 16.83).abs() < 0.2, "avg={avg_ms}");
        assert!((low_1pct - 30.0).abs() < 0.5, "1pct={low_1pct}");

        let rgba = hud.render_rgba(128, 2, 120, 1024, 1536, 8192);
        assert_eq!(rgba.len(), (HUD_WIDTH * HUD_HEIGHT * 4) as usize);
        // Check that border, text glyphs, and green sparkline pixels are present.
        let green_pixels = rgba
            .chunks_exact(4)
            .filter(|px| px[1] > 200 && px[0] < 120)
            .count();
        assert!(
            green_pixels > 100,
            "expected green HUD text/sparkline pixels, got {green_pixels}"
        );
    }
}
