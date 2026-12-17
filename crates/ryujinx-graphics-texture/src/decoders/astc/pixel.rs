// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A single decoded ASTC endpoint/texel colour.
//!
//! Faithful port of `Ryujinx.Graphics.Texture.Astc.AstcPixel`. The C# struct
//! lays the components out as `A, R, G, B` (sequential `short`s) and exposes
//! them both by name and by index; here they are stored as a `[i16; 4]` in that
//! same `[A, R, G, B]` order so `get_component`/`set_component` map 1:1.

/// Component order in [`AstcPixel::components`]: index 0 = A, 1 = R, 2 = G, 3 = B.
#[derive(Clone, Copy, Default)]
pub struct AstcPixel {
    components: [i16; 4],
}

impl AstcPixel {
    /// Construct a pixel from `(a, r, g, b)`, truncating each to 16 bits exactly
    /// like the C# `(short)` casts in the constructor call sites.
    pub fn new(a: i32, r: i32, g: i32, b: i32) -> Self {
        Self {
            components: [a as i16, r as i16, g as i16, b as i16],
        }
    }

    /// Clamp every component to `[0, 255]`. Direct port of `AstcPixel.ClampByte`.
    pub fn clamp_byte(&mut self) {
        for component in &mut self.components {
            *component = (*component).clamp(0, 255);
        }
    }

    /// Fetch component `index` (0 = A, 1 = R, 2 = G, 3 = B).
    pub fn get_component(&self, index: usize) -> i16 {
        self.components[index]
    }

    /// Store `value` into component `index`, truncating to 16 bits like the C#
    /// `Components[index] = (short)value`.
    pub fn set_component(&mut self, index: usize, value: i32) {
        self.components[index] = value as i16;
    }

    /// Pack into a little-endian `RGBA8` word: byte 0 = R, 1 = G, 2 = B, 3 = A.
    /// Direct port of `AstcPixel.Pack` (`A << 24 | B << 16 | G << 8 | R`).
    pub fn pack(&self) -> u32 {
        let [a, r, g, b] = self.components;

        ((i32::from(a) << 24) | (i32::from(b) << 16) | (i32::from(g) << 8) | i32::from(r)) as u32
    }

    /// Adds more precision to the blue channel as described in ASTC spec C.2.14.
    /// Direct port of `AstcPixel.BlueContract`.
    pub fn blue_contract(a: i32, r: i32, g: i32, b: i32) -> Self {
        Self::new(a, (r + b) >> 1, (g + b) >> 1, b)
    }
}
