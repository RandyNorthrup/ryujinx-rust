// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader program header parser.
//!
//! Decodes the 80-byte header that precedes every Maxwell/Turing shader
//! binary, extracting stage, memory sizes, I/O maps, and output maps.

use crate::enums::{OutputTopology, ShaderStage};
use crate::gpu_accessor::GpuAccessor;

/// Pixel interpolation mode for a fragment shader input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PixelImap {
    /// Not used.
    Unused = 0,
    /// Constant (flat) interpolation.
    Constant = 1,
    /// Perspective-correct interpolation.
    Perspective = 2,
    /// Screen-linear (noperspective) interpolation.
    ScreenLinear = 3,
}

impl PixelImap {
    /// Converts a 2-bit value to a [`PixelImap`].
    #[must_use]
    const fn from_bits(bits: u8) -> Self {
        match bits & 3 {
            0 => Self::Unused,
            1 => Self::Constant,
            2 => Self::Perspective,
            _ => Self::ScreenLinear,
        }
    }
}

/// Per-component interpolation modes for one input attribute.
#[derive(Debug, Clone, Copy)]
pub struct ImapPixelType {
    /// X component interpolation.
    pub x: PixelImap,
    /// Y component interpolation.
    pub y: PixelImap,
    /// Z component interpolation.
    pub z: PixelImap,
    /// W component interpolation.
    pub w: PixelImap,
}

impl ImapPixelType {
    /// Returns the first non-[`Unused`](PixelImap::Unused) component mode.
    #[must_use]
    pub const fn first_used_type(self) -> PixelImap {
        if !matches!(self.x, PixelImap::Unused) {
            return self.x;
        }
        if !matches!(self.y, PixelImap::Unused) {
            return self.y;
        }
        if !matches!(self.z, PixelImap::Unused) {
            return self.z;
        }
        self.w
    }
}

/// Parsed shader program header (SPH).
///
/// The first 80 bytes (0x50) of a shader binary contain metadata about
/// the shader stage, memory requirements, I/O attribute mapping, and
/// output map.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct ShaderHeader {
    /// SPH type field.
    pub sph_type: u32,
    /// SPH version.
    pub version: u32,
    /// Shader stage.
    pub stage: ShaderStage,
    /// Multiple render target enable.
    pub mrt_enable: bool,
    /// Whether the shader can kill (discard) pixels.
    pub kills_pixels: bool,
    /// Whether the shader performs global stores.
    pub does_global_store: bool,
    /// SASS version.
    pub sass_version: u32,
    /// Geometry pass-through mode.
    pub gp_passthrough: bool,
    /// Whether the shader loads or stores memory.
    pub does_load_or_store: bool,
    /// Whether the shader uses FP64 operations.
    pub does_fp64: bool,
    /// Stream-out mask.
    pub stream_out_mask: u32,
    /// Local memory low size (bytes).
    pub shader_local_memory_low_size: u32,
    /// Per-patch attribute count.
    pub per_patch_attribute_count: u32,
    /// Local memory high size (bytes).
    pub shader_local_memory_high_size: u32,
    /// Threads per input primitive.
    pub threads_per_input_primitive: u32,
    /// Call/return stack size.
    pub shader_local_memory_crs_size: u32,
    /// Output topology (for geometry shaders).
    pub output_topology: OutputTopology,
    /// Maximum output vertex count.
    pub max_output_vertex_count: u32,
    /// Store request start.
    pub store_req_start: u32,
    /// Store request end.
    pub store_req_end: u32,
    /// Input attribute interpolation types.
    pub imap_types: [ImapPixelType; 32],
    /// Output map targets (bitmask).
    pub omap_targets: i32,
    /// Whether sample mask is in the output map.
    pub omap_sample_mask: bool,
    /// Whether depth is in the output map.
    pub omap_depth: bool,
}

impl ShaderHeader {
    /// Parses a shader header from GPU memory at the given address.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn new(gpu_accessor: &dyn GpuAccessor, address: u64) -> Self {
        // Read 0x50 bytes = 10 u64s.
        let code = gpu_accessor.get_code(address, 0x50);

        // Reinterpret as i32 words (little-endian).
        let header: Vec<i32> = code
            .iter()
            .flat_map(|&qword| {
                let lo = qword as i32;
                let hi = (qword >> 32) as i32;
                [lo, hi]
            })
            .collect();

        let cw0 = header[0];
        let cw1 = header[1];
        let cw2 = header[2];
        let cw3 = header[3];
        let cw4 = header[4];

        let sph_type = extract(cw0, 0, 5);
        let version = extract(cw0, 5, 5);

        let raw_stage = extract(cw0, 10, 4);
        let stage = match raw_stage {
            2 => ShaderStage::TessellationControl,
            3 => ShaderStage::TessellationEvaluation,
            4 => ShaderStage::Geometry,
            5 => ShaderStage::Fragment,
            _ => ShaderStage::Vertex, // 0/1/other all map to Vertex (matches C#)
        };

        let mrt_enable = extract_bit(cw0, 14);
        let kills_pixels = extract_bit(cw0, 15);
        let does_global_store = extract_bit(cw0, 16);
        let sass_version = extract(cw0, 17, 4);
        let gp_passthrough = extract_bit(cw0, 24);
        let does_load_or_store = extract_bit(cw0, 26);
        let does_fp64 = extract_bit(cw0, 27);
        let stream_out_mask = extract(cw0, 28, 4);

        let shader_local_memory_low_size = extract(cw1, 0, 24);
        let per_patch_attribute_count = extract(cw1, 24, 8);

        let shader_local_memory_high_size = extract(cw2, 0, 24);
        let threads_per_input_primitive = extract(cw2, 24, 8);

        let shader_local_memory_crs_size = extract(cw3, 0, 24);

        // Maxwell SPH CommonWord3 bits 24..28 match `OutputTopology` discriminants
        // directly (PointList = 1, LineStrip = 6, TriangleStrip = 7); mirrors C#
        // `ShaderHeader.cs`: `(OutputTopology)commonWord3.Extract(24, 4)`.
        let output_topology = match extract(cw3, 24, 4) {
            6 => OutputTopology::LineStrip,
            7 => OutputTopology::TriangleStrip,
            _ => OutputTopology::PointList,
        };

        let max_output_vertex_count = extract(cw4, 0, 12);
        let store_req_start = extract(cw4, 12, 8);
        let store_req_end = extract(cw4, 24, 8);

        let mut imap_types = [ImapPixelType {
            x: PixelImap::Unused,
            y: PixelImap::Unused,
            z: PixelImap::Unused,
            w: PixelImap::Unused,
        }; 32];

        for i in 0..32 {
            let word = header[6 + (i >> 2)];
            #[allow(clippy::cast_sign_loss)]
            let imap = (word >> ((i & 3) * 8)) as u8;
            imap_types[i] = ImapPixelType {
                x: PixelImap::from_bits(imap),
                y: PixelImap::from_bits(imap >> 2),
                z: PixelImap::from_bits(imap >> 4),
                w: PixelImap::from_bits(imap >> 6),
            };
        }

        let omap_targets = header[18];
        let omap_sample_mask = extract_bit(header[19], 0);
        let omap_depth = extract_bit(header[19], 1);

        Self {
            sph_type,
            version,
            stage,
            mrt_enable,
            kills_pixels,
            does_global_store,
            sass_version,
            gp_passthrough,
            does_load_or_store,
            does_fp64,
            stream_out_mask,
            shader_local_memory_low_size,
            per_patch_attribute_count,
            shader_local_memory_high_size,
            threads_per_input_primitive,
            shader_local_memory_crs_size,
            output_topology,
            max_output_vertex_count,
            store_req_start,
            store_req_end,
            imap_types,
            omap_targets,
            omap_sample_mask,
            omap_depth,
        }
    }
}

/// Extracts `length` bits starting at `lsb` from `value`.
#[allow(clippy::cast_sign_loss)]
const fn extract(value: i32, lsb: u32, length: u32) -> u32 {
    ((value as u32) >> lsb) & ((1u32 << length) - 1)
}

/// Extracts a single bit as a boolean.
const fn extract_bit(value: i32, bit: u32) -> bool {
    extract(value, bit, 1) != 0
}

#[cfg(test)]
mod tests {
    use super::ShaderHeader;
    use crate::descriptors::SetBindingPair;
    use crate::enums::{OutputTopology, ShaderStage};
    use crate::gpu_accessor::GpuAccessor;

    struct HeaderAccessor {
        qwords: [u64; 10],
    }

    impl GpuAccessor for HeaderAccessor {
        fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
            &self.qwords
        }
        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }
        fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(0, 0)
        }
        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }
        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(0, 0)
        }
        fn query_sampler_array_length_from_pool(&self) -> i32 {
            0
        }
        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            0
        }
        fn query_texture_array_length_from_pool(&self) -> i32 {
            0
        }
    }

    #[test]
    fn decodes_maxwell_sph_output_topology_discriminants() {
        let decode_topo = |topo_bits: u32| {
            let mut qwords = [0u64; 10];
            // Geometry stage = 4 at cw0 bits 10..14 (lo 32 bits of qword 0).
            qwords[0] = 4u64 << 10;
            // OutputTopology at cw3 bits 24..28 (hi 32 bits of qword 1).
            qwords[1] = u64::from(topo_bits << 24) << 32;
            let hdr = ShaderHeader::new(&HeaderAccessor { qwords }, 0);
            assert_eq!(hdr.stage, ShaderStage::Geometry);
            hdr.output_topology
        };

        assert_eq!(decode_topo(1), OutputTopology::PointList);
        assert_eq!(decode_topo(6), OutputTopology::LineStrip);
        assert_eq!(decode_topo(7), OutputTopology::TriangleStrip);
        // Unknown / unset values default to PointList.
        assert_eq!(decode_topo(0), OutputTopology::PointList);
        assert_eq!(decode_topo(2), OutputTopology::PointList);
        assert_eq!(decode_topo(3), OutputTopology::PointList);
    }
}
