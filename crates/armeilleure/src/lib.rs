// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `ARMeilleure` -- ARM instruction decoding, IR translation, and JIT compilation.
//!
//! This crate implements:
//! - ARM64 (`AArch64`) and ARM32 (AArch32/Thumb) instruction decoders
//! - Intermediate Representation (IR) system with 65 opcodes
//! - Instruction emitters translating ARM -> IR (51 emitter files)
//! - Cranelift-based JIT compilation backends (`x86_64` + ARM64)
//! - Binary translation orchestration with optimization passes
//! - CPU state management and JIT memory infrastructure
//!
//! This crate contains unsafe code in modules requiring FFI or low-level
//! operations. All unsafe blocks include SAFETY comments.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// Bit-accurate ARM emulation and JIT codegen rely on intentional fixed-width
// casts: ARM registers/immediates are fixed-width and truncating/wrapping casts
// reproduce the architectural behavior. Converting these to checked conversions
// would be semantically wrong, so the cast lints are allowed crate-wide. The
// register/temporary naming (rn, rm, rd, ...) mirrors the ARM ARM and the C#
// source, which trips the name-similarity lints.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::similar_names)]
#![allow(clippy::many_single_char_names)]
// The soft-float reference implementation compares and loops on exact f32/f64
// values by design (bit-accurate IEEE-754 emulation), and instruction-encoding
// constants are grouped by hardware bit-field rather than in even nibble runs.
#![allow(clippy::float_cmp)]
#![allow(clippy::while_float)]
#![allow(clippy::unusual_byte_groupings)]
#![allow(clippy::unreadable_literal)]
// Many JIT/codegen helpers `expect()` on invariants that always hold; a
// per-function `# Panics` section would add noise without informing callers.
#![allow(clippy::missing_panics_doc)]
// The following pedantic/nursery style lints fight the faithful 1:1 mapping to
// the C# source: instruction decoders keep parallel/exhaustive match arms that
// mirror the original switch statements, emitters share uniform signatures
// (returning wrappers, taking many ref args), and lookup tables/helpers are
// defined inline next to their use sites. They are allowed crate-wide; all
// other pedantic/nursery lints remain denied.
#![allow(clippy::match_same_arms)]
#![allow(clippy::match_wildcard_for_single_variants)]
#![allow(clippy::items_after_statements)]
#![allow(clippy::manual_let_else)]
#![allow(clippy::unnecessary_wraps)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::significant_drop_tightening)]
#![allow(clippy::trivially_copy_pass_by_ref)]
// Note: unsafe_code is allowed in this crate for FFI / low-level ops.
// Individual modules should use #![deny(unsafe_code)] where possible.

pub mod codegen;
pub mod common;
pub mod decoders;
pub mod instructions;
pub mod intermediate_repr;
pub mod memory;
pub mod signal;
pub mod state;
pub mod translation;

#[cfg(test)]
mod tests {
    #[test]
    fn crate_loads() {
        // Placeholder: verifies the crate compiles and links.
    }
}
