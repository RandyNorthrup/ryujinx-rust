// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compilation pass dispatcher.
//!
//! Orchestrates the optimization pipeline and dispatches to the appropriate
//! architecture-specific code generator.
//!
//! Ported from C# `Compiler.Compile`.

use crate::codegen::compiled_function::CompiledFunction;
use crate::codegen::cranelift_lowering::CodeGenError;
use crate::codegen::optimizations::tail_merge;
use crate::translation::CompilerContext;
use crate::translation::CompilerOptions;

/// Target architecture for code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// x86-64 / AMD64.
    X64,
    /// `AArch64` / ARM64.
    Arm64,
}

/// Compile the IR in `cctx` through the optimization pipeline and code
/// generator for the given `target` architecture.
///
/// # Pipeline
///
/// 1. **Tail merge** (if `OPTIMIZE` flag is set)
/// 2. **Dominance + SSA construction** (if `SSA_FORM` flag is set)
/// 3. **Code generation** via the Cranelift backend for `target` (guest
///    register operands are lowered directly against the `NativeContext`
///    pointer)
///
/// # Errors
///
/// Returns [`CodeGenError`] if any pipeline stage fails.
pub fn compile(
    cctx: &mut CompilerContext,
    target: Architecture,
) -> Result<CompiledFunction, CodeGenError> {
    // -- Optimization passes ------------------------------------------------
    if cctx.options.contains(CompilerOptions::OPTIMIZE) {
        tail_merge::run_pass(cctx);
    }

    // Full SSA construction (phi insertion/renaming) and guest-register SSA
    // promotion are performed directly by Cranelift's `FunctionBuilder` in
    // `cranelift_lowering`, avoiding redundant IR-level dominance recomputation.

    // -- Code generation ----------------------------------------------------
    match target {
        Architecture::X64 => crate::codegen::x86::generate(cctx),
        Architecture::Arm64 => crate::codegen::arm64::generate(cctx),
    }
}

/// Detect the host architecture at compile time and return the matching
/// [`Architecture`] variant.
#[must_use]
pub const fn host_architecture() -> Architecture {
    #[cfg(target_arch = "x86_64")]
    {
        Architecture::X64
    }
    #[cfg(target_arch = "aarch64")]
    {
        Architecture::Arm64
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        // Fallback -- won't compile on unsupported architectures,
        // which is intentional.
        compile_error!("unsupported target architecture for JIT compilation");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::*;
    use crate::translation::{CompilerOptions, ControlFlowGraph};

    fn make_simple_return_cctx() -> CompilerContext {
        let operands = Vec::new();
        let operations = vec![OperationData {
            instruction: Instruction::Return,
            sources: [].into(),
            destinations: [OperandId::NONE].into(),
            ..OperationData::default()
        }];

        let mut block = BasicBlock::new(0);
        block.operations_first = OperationId::new(0);
        block.operations_last = OperationId::new(0);
        block.operations_count = 1;

        let blocks = vec![block];
        let entry = BasicBlockId::new(0);
        let cfg = ControlFlowGraph::new(operands, operations, blocks, entry, entry, entry, 1, 0);

        CompilerContext {
            cfg,
            func_arg_types: Vec::new(),
            func_return_type: OperandType::None,
            options: CompilerOptions::empty(),
        }
    }

    #[test]
    fn compile_simple_function_host() {
        let mut cctx = make_simple_return_cctx();
        let target = host_architecture();
        let result = compile(&mut cctx, target);
        assert!(result.is_ok());
        assert_ne!(result.unwrap().code(), &[] as &[u8]);
    }

    #[test]
    fn compile_with_optimize_flag() {
        let mut cctx = make_simple_return_cctx();
        cctx.options = CompilerOptions::OPTIMIZE;
        let target = host_architecture();
        let result = compile(&mut cctx, target);
        assert!(result.is_ok());
    }

    #[test]
    fn compile_with_ssa_flag() {
        let mut cctx = make_simple_return_cctx();
        cctx.options = CompilerOptions::SSA_FORM;
        let target = host_architecture();
        let result = compile(&mut cctx, target);
        assert!(result.is_ok());
    }

    #[test]
    fn host_architecture_is_valid() {
        let arch = host_architecture();
        assert!(arch == Architecture::X64 || arch == Architecture::Arm64);
    }
}
