// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture handle packing and unpacking utilities.

use crate::enums::TextureHandleType;

/// Pack two constant buffer slots into a single value.
#[must_use]
pub const fn pack_slots(cbuf_slot0: i32, cbuf_slot1: i32) -> i32 {
    cbuf_slot0 | ((cbuf_slot1 + 1) << 16)
}

/// Unpack two constant buffer slots.
///
/// Returns `(texture_slot, sampler_slot)`.
#[must_use]
pub const fn unpack_slots(slots: i32, default_texture_buffer_index: i32) -> (i32, i32) {
    if slots < 0 {
        (default_texture_buffer_index, default_texture_buffer_index)
    } else {
        let lo = slots & 0xFFFF;
        let hi = (slots >> 16) & 0xFFFF;
        let sampler = if hi != 0 { hi - 1 } else { lo };
        (lo, sampler)
    }
}

/// Pack two cbuf offsets and a handle type into a single value.
#[must_use]
pub const fn pack_offsets(
    cbuf_offset0: i32,
    cbuf_offset1: i32,
    handle_type: TextureHandleType,
) -> i32 {
    cbuf_offset0 | (cbuf_offset1 << 14) | ((handle_type as i32) << 28)
}

/// Unpack cbuf offsets and handle type.
///
/// Returns `(texture_offset, sampler_offset, handle_type)`.
#[must_use]
pub const fn unpack_offsets(handle: i32) -> (i32, i32, TextureHandleType) {
    let offset0 = handle & 0x3FFF;
    let offset1 = (handle >> 14) & 0x3FFF;
    #[allow(clippy::cast_sign_loss)]
    let type_bits = ((handle >> 28) & 0xF) as u8;
    // Safety: values 0-4 are valid TextureHandleType variants
    let handle_type = match type_bits {
        1 => TextureHandleType::SeparateSamplerHandle,
        2 => TextureHandleType::SeparateSamplerId,
        3 => TextureHandleType::SeparateConstantSamplerHandle,
        4 => TextureHandleType::Direct,
        _ => TextureHandleType::CombinedSampler,
    };
    (offset0, offset1, handle_type)
}

/// Unpack the texture ID from a packed ID value.
#[must_use]
pub const fn unpack_texture_id(packed_id: i32) -> i32 {
    packed_id & 0xF_FFFF
}

/// Unpack the sampler ID from a packed ID value.
#[must_use]
pub const fn unpack_sampler_id(packed_id: i32) -> i32 {
    (packed_id >> 20) & 0xFFF
}
