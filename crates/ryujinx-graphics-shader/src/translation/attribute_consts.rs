// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Fixed-function and user attribute byte offsets.
//!
//! These constants encode the byte offset within the Maxwell attribute
//! address space. They are used by `InstAld` / `InstAst` emitters to map
//! GPU attribute loads/stores to IR `IoVariable` operations.

/// Primitive ID attribute.
pub const PRIMITIVE_ID: u32 = 0x060;
/// Render-target layer selector.
pub const LAYER: u32 = 0x064;
/// Viewport index selector.
pub const VIEWPORT_INDEX: u32 = 0x068;
/// Point size output.
pub const POINT_SIZE: u32 = 0x06c;

/// Position.x output.
pub const POSITION_X: u32 = 0x070;
/// Position.y output.
pub const POSITION_Y: u32 = 0x074;

/// Front-facing diffuse color R.
pub const FRONT_COLOR_DIFFUSE_R: u32 = 0x280;
/// Back-facing diffuse color R.
pub const BACK_COLOR_DIFFUSE_R: u32 = 0x2a0;

/// Clip distances (0..7).
pub const CLIP_DISTANCE_0: u32 = 0x2c0;
/// Clip distance 1.
pub const CLIP_DISTANCE_1: u32 = 0x2c4;
/// Clip distance 2.
pub const CLIP_DISTANCE_2: u32 = 0x2c8;
/// Clip distance 3.
pub const CLIP_DISTANCE_3: u32 = 0x2cc;
/// Clip distance 4.
pub const CLIP_DISTANCE_4: u32 = 0x2d0;
/// Clip distance 5.
pub const CLIP_DISTANCE_5: u32 = 0x2d4;
/// Clip distance 6.
pub const CLIP_DISTANCE_6: u32 = 0x2d8;
/// Clip distance 7.
pub const CLIP_DISTANCE_7: u32 = 0x2dc;

/// Fog coordinate.
pub const FOG_COORD: u32 = 0x2e8;

/// Tessellation coordinate X.
pub const TESS_COORD_X: u32 = 0x2f0;
/// Tessellation coordinate Y.
pub const TESS_COORD_Y: u32 = 0x2f4;

/// Instance ID.
pub const INSTANCE_ID: u32 = 0x2f8;
/// Vertex ID.
pub const VERTEX_ID: u32 = 0x2fc;

/// Number of texture coordinate slots.
pub const TEX_COORD_COUNT: u32 = 10;
/// Base offset of texture coordinates.
pub const TEX_COORD_BASE: u32 = 0x300;
/// End offset of texture coordinates (exclusive).
pub const TEX_COORD_END: u32 = TEX_COORD_BASE + TEX_COORD_COUNT * 16;

/// Viewport mask.
pub const VIEWPORT_MASK: u32 = 0x3a0;
/// Front-facing boolean.
pub const FRONT_FACING: u32 = 0x3fc;

/// Number of user-defined attributes.
pub const USER_ATTRIBUTES_COUNT: u32 = 32;
/// Base offset of user-defined attributes.
pub const USER_ATTRIBUTE_BASE: u32 = 0x80;
/// End offset of user-defined attributes (exclusive).
pub const USER_ATTRIBUTE_END: u32 = USER_ATTRIBUTE_BASE + USER_ATTRIBUTES_COUNT * 16;

/// Base offset of per-patch user-defined attributes.
pub const USER_ATTRIBUTE_PER_PATCH_BASE: u32 = 0x18;
/// End offset of per-patch user-defined attributes (exclusive).
pub const USER_ATTRIBUTE_PER_PATCH_END: u32 = 0x200;
