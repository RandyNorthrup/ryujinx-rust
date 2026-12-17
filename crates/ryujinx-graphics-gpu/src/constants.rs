// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Maximum number of compute uniform buffers.
///
/// This does not reflect the hardware count. The API emulates some constant buffers
/// using global memory to make up for the low amount of compute constant buffers
/// supported by hardware (only 8).
pub const TOTAL_CP_UNIFORM_BUFFERS: usize = 17;

/// Maximum number of compute storage buffers.
///
/// The maximum number of storage buffers is API limited; the hardware supports an
/// unlimited amount.
pub const TOTAL_CP_STORAGE_BUFFERS: usize = 16;

/// Maximum number of graphics uniform buffers.
pub const TOTAL_GP_UNIFORM_BUFFERS: usize = 18;

/// Maximum number of graphics storage buffers.
///
/// The maximum number of storage buffers is API limited; the hardware supports an
/// unlimited amount.
pub const TOTAL_GP_STORAGE_BUFFERS: usize = 16;

/// Maximum number of transform feedback buffers.
pub const TOTAL_TRANSFORM_FEEDBACK_BUFFERS: usize = 4;

/// Maximum number of render target color buffers.
pub const TOTAL_RENDER_TARGETS: usize = 8;

/// Number of shader stages.
pub const SHADER_STAGES: usize = 5;

/// Maximum number of vertex attributes.
///
/// Capped at 16 to match the GAL contract and upstream Ryujinx's
/// `TotalVertexAttribs`: the host graphics backends (and the guest Maxwell
/// vertex-attribute fetch state this drives) expose 16 attribute slots.
pub const TOTAL_VERTEX_ATTRIBS: usize = 16;

/// Maximum number of vertex buffers.
pub const TOTAL_VERTEX_BUFFERS: usize = 16;

/// Maximum number of viewports.
pub const TOTAL_VIEWPORTS: usize = 16;

/// Maximum size of `gl_ClipDistance` array in shaders.
pub const TOTAL_CLIP_DISTANCES: usize = 8;

/// Byte alignment for texture stride.
pub const STRIDE_ALIGNMENT: usize = 32;

/// Byte alignment for block linear textures.
pub const GOB_ALIGNMENT: usize = 64;

/// Number of the uniform buffer reserved by the driver to store storage buffer
/// base addresses.
pub const DRIVER_RESERVED_UNIFORM_BUFFER: usize = 0;

/// Maximum size that a storage buffer is assumed to have when the correct size is
/// unknown.
pub const MAX_UNKNOWN_STORAGE_SIZE: u64 = 0x10_0000;

/// Size of a bindless texture handle as exposed by guest graphics APIs.
pub const TEXTURE_HANDLE_SIZE_IN_BYTES: usize = size_of::<u64>();
