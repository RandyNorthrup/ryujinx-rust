// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Maxwell/Turing instruction decoder subsystem.
//!
//! Decodes raw 64-bit GPU instruction words into structured representations
//! suitable for translation to GLSL or SPIR-V.

#[allow(missing_docs)]
pub mod inst_decoders;
#[allow(missing_docs)]
pub mod operand_enums;

pub mod ampere_op;
pub mod block;
pub mod decoded_program;
pub mod decoder;
pub mod decoder_ampere;
pub mod inst_name;
pub mod inst_op;
pub mod inst_props;
pub mod inst_table;
