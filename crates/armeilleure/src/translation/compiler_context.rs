// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compiler context and options for a single compilation pipeline.
//!
//! The [`CompilerContext`] bundles the [`ControlFlowGraph`], function
//! signature, and [`CompilerOptions`] flags.  It is passed by reference
//! into each optimization and code generation pass.

use crate::intermediate_repr::OperandType;
use crate::translation::ControlFlowGraph;

use bitflags::bitflags;

// ---------------------------------------------------------------------------
// CompilerOptions
// ---------------------------------------------------------------------------

bitflags! {
    /// Flags that control which compiler passes are enabled.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct CompilerOptions: u32 {
        /// Convert to SSA form before optimization.
        const SSA_FORM    = 1 << 0;
        /// Run IR-level optimization passes.
        const OPTIMIZE    = 1 << 1;
        /// Use Linear Scan Register Allocation (LSRA).
        const LSRA        = 1 << 2;
        /// Emit relocatable code.
        const RELOCATABLE = 1 << 3;
        /// Emit using the guest JIT calling convention (`CallConv::SystemV` on `x86_64`).
        const GUEST_ABI   = 1 << 4;
        /// The guest code is `AArch64`, which has no Thumb state: `PSTATE.T` is
        /// always clear, so exits need not test it before chaining.
        const A64_GUEST   = 1 << 5;
        /// The function does FP arithmetic that depends on the guest FPCR, so on
        /// `x86_64` the code generator enters the guest FP mode (host MXCSR) at
        /// function entry and after each native guest call, and leaves it before
        /// every guest call and return. Has no effect on other hosts.
        const NEEDS_FP_SYNC = 1 << 6;
    }
}

impl CompilerOptions {
    /// Medium code quality: SSA + optimize.
    pub const MEDIUM_CQ: Self = Self::SSA_FORM.union(Self::OPTIMIZE);

    /// High code quality: SSA + optimize + LSRA.
    pub const HIGH_CQ: Self = Self::SSA_FORM.union(Self::OPTIMIZE).union(Self::LSRA);
}

// ---------------------------------------------------------------------------
// CompilerContext
// ---------------------------------------------------------------------------

/// Context for a single compilation pass.
///
/// Bundles the control-flow graph, function argument/return types, and
/// compiler option flags.  Passed into optimization and code generation
/// passes.
pub struct CompilerContext {
    /// The control-flow graph.
    pub cfg: ControlFlowGraph,
    /// Types of the function's formal parameters.
    pub func_arg_types: Vec<OperandType>,
    /// Return type of the function.
    pub func_return_type: OperandType,
    /// Compilation flags.
    pub options: CompilerOptions,
}

impl CompilerContext {
    /// Create a new compiler context.
    #[must_use]
    pub const fn new(
        cfg: ControlFlowGraph,
        func_arg_types: Vec<OperandType>,
        func_return_type: OperandType,
        options: CompilerOptions,
    ) -> Self {
        Self {
            cfg,
            func_arg_types,
            func_return_type,
            options,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiler_options_medium_cq() {
        let opts = CompilerOptions::MEDIUM_CQ;
        assert!(opts.contains(CompilerOptions::SSA_FORM));
        assert!(opts.contains(CompilerOptions::OPTIMIZE));
        assert!(!opts.contains(CompilerOptions::LSRA));
    }

    #[test]
    fn compiler_options_high_cq() {
        let opts = CompilerOptions::HIGH_CQ;
        assert!(opts.contains(CompilerOptions::SSA_FORM));
        assert!(opts.contains(CompilerOptions::OPTIMIZE));
        assert!(opts.contains(CompilerOptions::LSRA));
    }
}
