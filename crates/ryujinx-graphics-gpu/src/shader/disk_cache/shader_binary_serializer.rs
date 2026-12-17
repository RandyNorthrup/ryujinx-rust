// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Serialize and deserialize packed shader binary data.

use ryujinx_graphics_gal::{ShaderSource, ShaderStage, TargetLanguage};

/// Packs an array of shader sources into a single byte buffer.
///
/// Format: `[count: u32] [stage: u32, len: u32, binary: [u8; len]] ...`
#[must_use]
pub fn pack(sources: &[ShaderSource]) -> Vec<u8> {
    let mut output = Vec::new();

    output.extend_from_slice(&(sources.len() as u32).to_le_bytes());

    for source in sources {
        output.extend_from_slice(&(source.stage as u32).to_le_bytes());
        let binary = source.binary_code.as_deref().unwrap_or(&[]);
        output.extend_from_slice(&(binary.len() as u32).to_le_bytes());
        output.extend_from_slice(binary);
    }

    output
}

/// Unpacks shader sources from a packed byte buffer.
///
/// Returns `None` if the buffer is malformed.
#[must_use]
pub fn unpack(data: &[u8]) -> Option<Vec<ShaderSource>> {
    let mut offset = 0;

    if data.len() < 4 {
        return None;
    }

    let count = u32::from_le_bytes(data[offset..offset + 4].try_into().ok()?) as usize;
    offset += 4;

    let mut output = Vec::with_capacity(count);

    for _ in 0..count {
        if offset + 8 > data.len() {
            return None;
        }

        let stage_raw = u32::from_le_bytes(data[offset..offset + 4].try_into().ok()?);
        offset += 4;

        let binary_len = u32::from_le_bytes(data[offset..offset + 4].try_into().ok()?) as usize;
        offset += 4;

        if offset + binary_len > data.len() {
            return None;
        }

        let binary_code = data[offset..offset + binary_len].to_vec();
        offset += binary_len;

        // Validate stage value.
        let stage = match stage_raw {
            0 => ShaderStage::Compute,
            1 => ShaderStage::Vertex,
            2 => ShaderStage::TessellationControl,
            3 => ShaderStage::TessellationEvaluation,
            4 => ShaderStage::Geometry,
            5 => ShaderStage::Fragment,
            _ => return None,
        };

        output.push(ShaderSource {
            binary_code: Some(binary_code),
            code: None,
            stage,
            language: TargetLanguage::Spirv,
        });
    }

    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_empty() {
        let packed = pack(&[]);
        let unpacked = unpack(&packed).unwrap();
        assert!(unpacked.is_empty());
    }

    #[test]
    fn round_trip_single() {
        let sources = vec![ShaderSource {
            binary_code: Some(vec![0xDE, 0xAD, 0xBE, 0xEF]),
            code: None,
            stage: ShaderStage::Fragment,
            language: TargetLanguage::Spirv,
        }];

        let packed = pack(&sources);
        let unpacked = unpack(&packed).unwrap();

        assert_eq!(unpacked.len(), 1);
        assert_eq!(unpacked[0].stage, ShaderStage::Fragment);
        assert_eq!(
            unpacked[0].binary_code.as_deref(),
            Some([0xDE, 0xAD, 0xBE, 0xEF].as_slice())
        );
    }

    #[test]
    fn round_trip_multiple() {
        let sources = vec![
            ShaderSource {
                binary_code: Some(vec![1, 2, 3]),
                code: None,
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Spirv,
            },
            ShaderSource {
                binary_code: Some(vec![4, 5]),
                code: None,
                stage: ShaderStage::Geometry,
                language: TargetLanguage::Spirv,
            },
        ];

        let packed = pack(&sources);
        let unpacked = unpack(&packed).unwrap();

        assert_eq!(unpacked.len(), 2);
        assert_eq!(unpacked[0].stage, ShaderStage::Vertex);
        assert_eq!(
            unpacked[0].binary_code.as_deref(),
            Some([1u8, 2, 3].as_slice())
        );
        assert_eq!(unpacked[1].stage, ShaderStage::Geometry);
        assert_eq!(
            unpacked[1].binary_code.as_deref(),
            Some([4u8, 5].as_slice())
        );
    }

    #[test]
    fn malformed_returns_none() {
        assert!(unpack(&[]).is_none());
        assert!(unpack(&[1, 0, 0, 0]).is_none()); // count=1 but no data
    }
}
