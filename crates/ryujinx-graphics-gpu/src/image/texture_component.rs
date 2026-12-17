// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_graphics_gal::SwizzleComponent;

/// Texture swizzle color component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TextureComponent {
    /// Zero.
    Zero = 0,
    /// Red channel.
    Red = 2,
    /// Green channel.
    Green = 3,
    /// Blue channel.
    Blue = 4,
    /// Alpha channel.
    Alpha = 5,
    /// Signed integer one.
    OneSI = 6,
    /// Float one.
    OneF = 7,
}

/// Texture component conversion utilities.
pub struct TextureComponentConverter;

impl TextureComponentConverter {
    /// Converts [`TextureComponent`] to host-compatible [`SwizzleComponent`].
    #[must_use]
    pub const fn convert(component: TextureComponent) -> SwizzleComponent {
        match component {
            TextureComponent::Zero => SwizzleComponent::Zero,
            TextureComponent::Red => SwizzleComponent::Red,
            TextureComponent::Green => SwizzleComponent::Green,
            TextureComponent::Blue => SwizzleComponent::Blue,
            TextureComponent::Alpha => SwizzleComponent::Alpha,
            TextureComponent::OneSI | TextureComponent::OneF => SwizzleComponent::One,
        }
    }
}
