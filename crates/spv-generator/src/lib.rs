// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SPIR-V binary module builder.
//!
//! A thin wrapper around [`rspirv`] that provides an API matching the C#
//! `Spv.Generator.Module` class from the original Ryujinx project.  Key
//! additions over raw `rspirv`:
//!
//! * **Constant deduplication** -- `rspirv` deduplicates types but not
//!   constants; this crate adds a `HashMap`-based constant cache.
//! * **GLSL.std.450 helpers** -- typed methods for every GLSL extended
//!   instruction used by the shader compiler.
//! * **C#-compatible surface** -- method names and signatures that map
//!   closely to the original C# code for easier porting.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]
#![allow(clippy::missing_errors_doc)]

pub mod glsl_std_450;
pub mod module;

pub use glsl_std_450::GlslOp;
pub use module::Module;

// Re-export key types from rspirv / spirv so downstream crates do not need
// to depend on them directly.
pub use rspirv::dr::{self, Operand};
pub use spirv;
pub use spirv::Word;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_minimal_module() {
        let mut m = Module::new(1, 5);
        m.add_capability(spirv::Capability::Shader);
        m.set_memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let bytes = m.generate();
        // SPIR-V magic number (little-endian)
        assert_eq!(&bytes[..4], &[0x03, 0x02, 0x23, 0x07]);
        // Version 1.5 in word 1
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        assert_eq!(version, 0x0001_0500);
    }

    #[test]
    fn constant_deduplication() {
        let mut m = Module::new(1, 5);
        let ty = m.type_int(32, 1);
        let c1 = m.constant_bit32(ty, 42);
        let c2 = m.constant_bit32(ty, 42);
        assert_eq!(c1, c2, "duplicate constants should return same ID");
        let c3 = m.constant_bit32(ty, 99);
        assert_ne!(c1, c3, "different values should get different IDs");
    }

    #[test]
    fn glsl_helpers_produce_valid_spirv() {
        let mut m = Module::new(1, 5);
        m.add_capability(spirv::Capability::Shader);
        m.set_memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);

        let void = m.type_void();
        let f32_ty = m.type_float(32);
        let fn_ty = m.type_function(void, &[] as &[Word]);

        let func = m
            .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
            .unwrap();
        m.begin_block(None).unwrap();

        let one = m.constant_bit32(f32_ty, 1_f32.to_bits());
        let _sin = m.glsl_sin(f32_ty, one).unwrap();
        let _cos = m.glsl_cos(f32_ty, one).unwrap();
        let _sqrt = m.glsl_sqrt(f32_ty, one).unwrap();

        m.ret().unwrap();
        m.end_function().unwrap();

        // Must name the entry point so the module is well-formed
        m.add_entry_point(spirv::ExecutionModel::GLCompute, func, "main", []);
        m.add_execution_mode(func, spirv::ExecutionMode::LocalSize);

        let words = m.generate_words();
        // Should have valid SPIR-V magic
        assert_eq!(words[0], 0x0723_0203);
    }

    #[test]
    fn type_deduplication() {
        let mut m = Module::new(1, 5);
        let a = m.type_float(32);
        let b = m.type_float(32);
        assert_eq!(a, b, "rspirv should deduplicate type declarations");
    }
}
