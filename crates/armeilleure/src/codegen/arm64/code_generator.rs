// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM64 (`AArch64`) code generation backend using Cranelift.
//!
//! Thin wrapper around the shared Cranelift lowering that selects the
//! native (host) ISA for `AArch64` compilation.

use std::sync::{Arc, OnceLock};

use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::settings::{self, Configurable};

use crate::codegen::compiled_function::CompiledFunction;
use crate::codegen::cranelift_lowering::{self, CodeGenError};
use crate::translation::{CompilerContext, CompilerOptions};

static ISA_SPEED: OnceLock<Result<Arc<dyn TargetIsa>, String>> = OnceLock::new();
static ISA_NONE: OnceLock<Result<Arc<dyn TargetIsa>, String>> = OnceLock::new();

fn create_isa(opt_level: &str) -> Result<Arc<dyn TargetIsa>, String> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", opt_level)
        .map_err(|e| e.to_string())?;
    flag_builder.enable("is_pic").map_err(|e| e.to_string())?;
    flag_builder
        .set("unwind_info", "false")
        .map_err(|e| e.to_string())?;
    #[cfg(not(debug_assertions))]
    flag_builder
        .set("enable_verifier", "false")
        .map_err(|e| e.to_string())?;
    flag_builder
        .set("enable_heap_access_spectre_mitigation", "false")
        .map_err(|e| e.to_string())?;
    flag_builder
        .set("enable_table_access_spectre_mitigation", "false")
        .map_err(|e| e.to_string())?;
    if opt_level == "none" {
        flag_builder
            .set("enable_alias_analysis", "false")
            .map_err(|e| e.to_string())?;
    }

    #[cfg(target_arch = "aarch64")]
    let isa_builder = cranelift_native::builder().map_err(std::string::ToString::to_string)?;

    #[cfg(not(target_arch = "aarch64"))]
    let isa_builder = cranelift_codegen::isa::lookup_by_name("aarch64-unknown-linux-gnu")
        .map_err(|e| e.to_string())?;

    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| e.to_string())
}

/// Return a cached `AArch64` Cranelift ISA for the requested tier.
///
/// # Errors
///
/// Returns [`CodeGenError`] if the `AArch64` ISA cannot be constructed.
fn cached_isa(optimize: bool) -> Result<Arc<dyn TargetIsa>, CodeGenError> {
    let res = if optimize {
        ISA_SPEED.get_or_init(|| create_isa("speed"))
    } else {
        ISA_NONE.get_or_init(|| create_isa("none"))
    };
    res.as_ref()
        .map(Arc::clone)
        .map_err(|e| CodeGenError::IsaLookup(e.clone()))
}

/// Compile the IR in `cctx` to `AArch64` machine code.
///
/// # Errors
///
/// Returns [`CodeGenError`] if compilation fails.
pub fn generate(cctx: &CompilerContext) -> Result<CompiledFunction, CodeGenError> {
    let optimize = cctx.options.contains(CompilerOptions::OPTIMIZE);
    let isa = cached_isa(optimize)?;
    cranelift_lowering::compile_with_isa(cctx, isa)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::*;
    use crate::translation::{CompilerOptions, ControlFlowGraph};

    /// Helper: build a minimal CFG with one block, compile it.
    fn compile_single_block<F>(
        arg_types: &[OperandType],
        ret_type: OperandType,
        build: F,
    ) -> Result<CompiledFunction, CodeGenError>
    where
        F: FnOnce(&mut Vec<OperandData>, &mut Vec<OperationData>, &mut BasicBlock),
    {
        let mut operands: Vec<OperandData> = Vec::new();
        let mut operations: Vec<OperationData> = Vec::new();
        let mut block = BasicBlock::new(0);

        build(&mut operands, &mut operations, &mut block);

        #[allow(clippy::cast_possible_truncation)]
        for i in 0..operations.len() {
            let op_id = OperationId::new(i as u32);
            if i > 0 {
                operations[i].list_prev = OperationId::new((i - 1) as u32);
            }
            if i + 1 < operations.len() {
                operations[i].list_next = OperationId::new((i + 1) as u32);
            }
            if i == 0 {
                block.operations_first = op_id;
            }
            if i == operations.len() - 1 {
                block.operations_last = op_id;
            }
        }
        block.operations_count = operations.len() as u32;

        let blocks = vec![block];
        let entry = BasicBlockId::new(0);
        let cfg = ControlFlowGraph::new(operands, operations, blocks, entry, entry, entry, 1, 0);

        let cctx = CompilerContext {
            cfg,
            func_arg_types: arg_types.to_vec(),
            func_return_type: ret_type,
            options: CompilerOptions::empty(),
        };

        generate(&cctx)
    }

    #[test]
    fn compile_empty_void_function() {
        let result =
            compile_single_block(&[], OperandType::None, |operands, operations, _block| {
                _ = operands;
                operations.push(OperationData {
                    instruction: Instruction::Return,
                    sources: [].into(),
                    destinations: [OperandId::NONE].into(),
                    ..OperationData::default()
                });
            });

        assert!(result.is_ok());
        let compiled = result.unwrap();
        let code = compiled.code();
        assert!(!code.is_empty(), "compiled code should not be empty");
        assert_eq!(
            code.len() % 4,
            0,
            "AArch64 machine code must be 4-byte aligned, got {} bytes",
            code.len()
        );
        // AArch64 `RET` is 0xD65F_03C0 (little-endian: [0xC0, 0x03, 0x5F, 0xD6]).
        assert!(
            code.chunks_exact(4)
                .any(|w| w == 0xD65F_03C0_u32.to_le_bytes()),
            "expected genuine AArch64 RET (0xD65F03C0) in generated code: {code:02x?}"
        );
    }

    #[test]
    fn compile_identity_i64() {
        let result = compile_single_block(
            &[OperandType::I64],
            OperandType::I64,
            |operands, operations, _block| {
                operands.push(operand_factory::const_i32(0));
                operands.push(OperandData::new(
                    OperandKind::LocalVariable,
                    OperandType::I64,
                    0,
                ));

                operations.push(OperationData {
                    instruction: Instruction::LoadArgument,
                    destinations: [OperandId::new(1)].into(),
                    sources: [OperandId::new(0)].into(),
                    ..OperationData::default()
                });
                operations.push(OperationData {
                    instruction: Instruction::Return,
                    destinations: [OperandId::NONE].into(),
                    sources: [OperandId::new(1)].into(),
                    ..OperationData::default()
                });
            },
        );

        assert!(result.is_ok());
        assert_ne!(result.unwrap().code(), &[] as &[u8]);
    }

    #[test]
    fn compile_add_two_args() {
        let result = compile_single_block(
            &[OperandType::I64, OperandType::I64],
            OperandType::I64,
            |operands, operations, _block| {
                operands.push(operand_factory::const_i32(0));
                operands.push(operand_factory::const_i32(1));
                operands.push(OperandData::new(
                    OperandKind::LocalVariable,
                    OperandType::I64,
                    0,
                ));
                operands.push(OperandData::new(
                    OperandKind::LocalVariable,
                    OperandType::I64,
                    1,
                ));
                operands.push(OperandData::new(
                    OperandKind::LocalVariable,
                    OperandType::I64,
                    2,
                ));

                operations.push(OperationData {
                    instruction: Instruction::LoadArgument,
                    destinations: [OperandId::new(2)].into(),
                    sources: [OperandId::new(0)].into(),
                    ..OperationData::default()
                });
                operations.push(OperationData {
                    instruction: Instruction::LoadArgument,
                    destinations: [OperandId::new(3)].into(),
                    sources: [OperandId::new(1)].into(),
                    ..OperationData::default()
                });
                operations.push(OperationData {
                    instruction: Instruction::Add,
                    destinations: [OperandId::new(4)].into(),
                    sources: [OperandId::new(2), OperandId::new(3)].into(),
                    ..OperationData::default()
                });
                operations.push(OperationData {
                    instruction: Instruction::Return,
                    destinations: [OperandId::NONE].into(),
                    sources: [OperandId::new(4)].into(),
                    ..OperationData::default()
                });
            },
        );

        assert!(result.is_ok());
        assert_ne!(result.unwrap().code(), &[] as &[u8]);
    }
}
