// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A single decoded ASTC endpoint colour.
//!
//! Faithful port of `Ryujinx.Graphics.Texture.Astc.AstcPixel`. Components are
//! stored in `[A, R, G, B]` order matching the C# struct layout.

/// Component order in [`AstcPixel::components`]: index 0 = A, 1 = R, 2 = G, 3 = B.
#[derive(Clone, Copy, Default)]
pub struct AstcPixel {
    components: [i16; 4],
}

impl AstcPixel {
    /// Construct a pixel from `(a, r, g, b)`, truncating each to 16 bits exactly
    /// like the C# `(short)` casts in the constructor call sites.
    #[inline(always)]
    pub fn new(a: i32, r: i32, g: i32, b: i32) -> Self {
        Self {
            components: [a as i16, r as i16, g as i16, b as i16],
        }
    }

    /// Clamp every component to `[0, 255]`. Direct port of `AstcPixel.ClampByte`.
    #[inline(always)]
    pub fn clamp_byte(&mut self) {
        for component in &mut self.components {
            *component = (*component).clamp(0, 255);
        }
    }

    /// Return all four components in `[A, R, G, B]` order.
    #[inline(always)]
    pub fn components(&self) -> [i16; 4] {
        self.components
    }

    /// Fetch component `index` (0 = A, 1 = R, 2 = G, 3 = B).
    #[cfg(test)]
    pub fn get_component(&self, index: usize) -> i16 {
        self.components[index]
    }

    /// Pack into a little-endian `RGBA8` word: byte 0 = R, 1 = G, 2 = B, 3 = A.
    /// Direct port of `AstcPixel.Pack` (`A << 24 | B << 16 | G << 8 | R`).
    #[cfg(test)]
    pub fn pack(&self) -> u32 {
        let [a, r, g, b] = self.components;

        ((i32::from(a) << 24) | (i32::from(b) << 16) | (i32::from(g) << 8) | i32::from(r)) as u32
    }

    /// Adds more precision to the blue channel as described in ASTC spec C.2.14.
    /// Direct port of `AstcPixel.BlueContract`.
    #[inline(always)]
    pub fn blue_contract(a: i32, r: i32, g: i32, b: i32) -> Self {
        Self::new(a, (r + b) >> 1, (g + b) >> 1, b)
    }
}
