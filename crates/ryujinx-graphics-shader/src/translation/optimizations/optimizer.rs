// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Optimization pass orchestrator.
//!
//! Drives all optimization sub-passes in the C# `Optimizer.RunPass` order:
//! XMAD pattern recognition, the iterated optimization round (constant
//! folding, simplification, dead-code elimination, copy/phi/pack propagation,
//! ddx/ddy recognition, branch elimination), global-to-storage, the
//! pattern-specific passes (bindless, fragment-coord-w elimination,
//! double-to-float), and a final optimization round.
//!
//! The C# original performs propagation and dead-code elimination through
//! live def-use back-references (`AsgOp` / `UseOps`) while walking a linked
//! list. This port has no back-references, so each round instead rebuilds the
//! use counts, removes all code that is dead or dies with it, applies the
//! propagation rewrites through a substitution map, and repeats until a round
//! changes nothing -- the rewrites (copy/phi propagation, DCE, folding) are
//! confluent, so both formulations reach the same fixpoint.

use std::collections::HashMap;

use crate::enums::ShaderStage;
use crate::ir::{
    BasicBlock, Instruction, IoVariable, IrNode, Operand, OperandType, Operation, StorageKind,
    TextureFlags,
};
use crate::translation::emitter_context::{IR_TRUE, local};
use crate::translation::optimizations::def_index::{LocalMap, LocalSet};
use crate::translation::optimizations::{
    bindless_elimination, bindless_to_array, branch_elimination, constant_folding, double_to_float,
    global_to_storage, simplification, utils, xmad_optimizer,
};
use crate::translation::resource_manager::ResourceManager;
use crate::translation::target::TargetApi;
use crate::translation::transform_context::TransformContext;

/// Runs all optimization passes over the shader IR in `ctx`.
///
/// # Panics
///
/// This function does not panic under normal conditions.
pub fn run_pass(ctx: &mut TransformContext<'_>) {
    // XMAD pattern recognition.
    for block in ctx.blocks.iter_mut() {
        xmad_optimizer::run_pass(block);
    }

    let mut buffers = RoundBuffers::default();
    let swizzle_rules = SwizzleRules::new(ctx.is_ampere, ctx.stage);
    run_optimization_passes(
        ctx.blocks,
        ctx.resource_manager,
        swizzle_rules,
        &mut buffers,
    );

    // Global-to-storage.
    global_to_storage::run_pass(
        ctx.hfm,
        ctx.blocks,
        ctx.resource_manager,
        ctx.gpu_accessor,
        ctx.target_language,
        ctx.is_ampere,
    );

    let host_supports_float64 = ctx.gpu_accessor.query_host_supports_shader_float64();

    // Build the global def map ONCE if any block contains a bindless texture
    // operation (avoiding O(blocks * ops) rebuilds on large ubershaders).
    let has_any_bindless = ctx.blocks.iter().any(|b| {
        b.operations.iter().any(|n| {
            n.as_texture_op()
                .is_some_and(|t| t.flags.contains(TextureFlags::BINDLESS))
        })
    });
    let mut def_map = if has_any_bindless {
        bindless_elimination::build_def_map(ctx.blocks)
    } else {
        HashMap::new()
    };

    // Those passes are looking for specific patterns and only need to run once.
    for blk_index in 0..ctx.blocks.len() {
        if has_any_bindless {
            let changed = if ctx.target_api == TargetApi::OpenGl {
                bindless_to_array::run_pass_ogl_with_maps(
                    ctx.blocks,
                    blk_index,
                    &def_map,
                    ctx.resource_manager,
                )
            } else {
                bindless_to_array::run_pass_with_maps(
                    ctx.blocks,
                    blk_index,
                    &def_map,
                    ctx.resource_manager,
                    ctx.gpu_accessor,
                )
            };
            if changed {
                bindless_elimination::update_def_map_block(&mut def_map, ctx.blocks, blk_index);
            }

            bindless_elimination::run_pass_with_maps(
                ctx.blocks,
                blk_index,
                &mut def_map,
                ctx.resource_manager,
                ctx.gpu_accessor,
            );
        }

        // FragmentCoord only exists on fragment shaders.
        if ctx.stage == ShaderStage::Fragment {
            eliminate_multiply_by_fragment_coord_w(&mut ctx.blocks[blk_index]);
        }

        if !host_supports_float64 {
            double_to_float::run_pass(ctx.hfm, &mut ctx.blocks[blk_index]);
        }
    }

    // Run optimizations one last time to remove any code that is now
    // optimizable after the above passes.
    run_optimization_passes(
        ctx.blocks,
        ctx.resource_manager,
        swizzle_rules,
        &mut buffers,
    );
}

/// One candidate for pack-to-unpack propagation: the destination local of a
/// `PackHalf2x16` plus its two packed sources.
struct PackCandidate {
    dest: i32,
    src0: Operand,
    src1: Operand,
}

/// `Shuffle` mask that selects a lane within the quad of the invocation. The
/// lane is always in range, so the `valid` result of such a shuffle is true.
pub(crate) const QUAD_SHUFFLE_MASK: i32 = 0x1c03;
/// Bits of a `Shuffle` mask that are used: the clamp and the segment mask.
const SHUFFLE_MASK_FIELDS: i32 = 0x1f1f;

/// `FSWZADD` mask of Maxwell that turns a horizontal quad swap into `ddx`.
/// Volta and later swap the encodings of `x - y` and `y - x`, so the same mask
/// is a negated `ddx` there.
const MAXWELL_DDX_MASK: i32 = 0b1001_1001;
/// Maxwell mask that turns a vertical quad swap into `ddy`.
const MAXWELL_DDY_MASK: i32 = 0b1010_0101;
/// Volta and later mask that turns a horizontal quad swap into `ddx`.
const VOLTA_DDX_MASK: i32 = 0b0110_0110;
/// Volta and later mask that turns a vertical quad swap into `ddy`.
const VOLTA_DDY_MASK: i32 = 0b0101_1010;
/// Volta and later mask that subtracts the value of lanes 1 and 2 from the
/// value of lane 0. Lane 1 of the result is `-ddx`, and lane 2 is `-ddy`.
const VOLTA_COARSE_MASK: i32 = 0b1110_1011;

/// How the masks of `SwizzleAdd` are recognized as derivatives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwizzleRules {
    /// Lane operations encoded like on Maxwell.
    Maxwell,
    /// Lane operations encoded like on Volta, Turing and Ampere.
    Volta,
    /// The stage has no derivatives.
    None,
}

impl SwizzleRules {
    const fn new(is_ampere: bool, stage: ShaderStage) -> Self {
        match (is_ampere, stage) {
            (false, _) => Self::Maxwell,
            (true, ShaderStage::Fragment) => Self::Volta,
            (true, _) => Self::None,
        }
    }

    /// Whether `SwizzleAdd(ShuffleXor(v), v, mask)` is `ddx(v)` or `ddy(v)`, and
    /// if so, whether it is negated.
    fn match_swap(self, is_ddx: bool, mask: i32) -> Option<bool> {
        let (maxwell, volta) = if is_ddx {
            (MAXWELL_DDX_MASK, VOLTA_DDX_MASK)
        } else {
            (MAXWELL_DDY_MASK, VOLTA_DDY_MASK)
        };
        match self {
            Self::Maxwell => (mask == maxwell).then_some(false),
            Self::Volta if mask == volta => Some(false),
            Self::Volta if mask == maxwell => Some(true),
            Self::Volta | Self::None => None,
        }
    }
}

/// Which lane of the quad a [`ShuffleCandidate`] reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ShuffleKind {
    /// The horizontal neighbor.
    SwapX,
    /// The vertical neighbor.
    SwapY,
    /// Lane 0.
    First,
}

/// One candidate for ddx/ddy recognition: the first source of a matching
/// `ShuffleXor` or `Shuffle`, per the C# `MatchDdxOrDdy`.
#[derive(Clone, Copy)]
struct ShuffleCandidate {
    src0: Operand,
    kind: ShuffleKind,
}

/// Working memory of the optimization round, kept between rounds so that its
/// allocations are reused.
#[derive(Default)]
struct RoundBuffers {
    /// Locals defined by comparison ops at the start of the round.
    comparison_defs: LocalSet,
    uses: LocalUses,
    /// Replacement of each local whose copy or phi node was removed.
    subst: LocalMap<Operand>,
    packs: Vec<PackCandidate>,
    /// Index in `packs` by destination local.
    packs_by_dest: LocalMap<usize>,
    /// Shuffles that may be part of a derivative, by their destination local.
    shuffles: LocalMap<ShuffleCandidate>,
}

/// The locals defined by comparison ops.
fn find_comparison_defs(blocks: &[BasicBlock]) -> impl Iterator<Item = i32> + '_ {
    blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(IrNode::as_operation)
        .filter(|op| op.inst.is_comparison())
        .filter_map(Operation::dest)
        .filter(|dest| dest.op_type == OperandType::LocalVariable)
        .map(|dest| dest.value)
}

/// The iterated optimization round (C# `RunOptimizationPasses`): constant
/// folding, simplification, dead-code elimination, copy/phi/pack propagation,
/// ddx/ddy recognition, and branch elimination, repeated until a full round
/// changes nothing.
fn run_optimization_passes(
    blocks: &mut [BasicBlock],
    resource_manager: &ResourceManager,
    swizzle_rules: SwizzleRules,
    buffers: &mut RoundBuffers,
) {
    let RoundBuffers {
        comparison_defs,
        uses,
        subst,
        packs,
        packs_by_dest,
        shuffles,
    } = buffers;

    // Track locals defined by comparison ops so `Simplification` can fold
    // `CompareNotEqual(cmp, 0)` -> `Copy(cmp)` (mirrors C# `TryEliminateCompareNotEqual`).
    // A use may come before the definition in block order, so the first round
    // needs a scan up front. Each round finds those of the next one itself.
    comparison_defs.clear();
    comparison_defs.extend(find_comparison_defs(blocks));

    loop {
        let mut modified = false;

        debug_assert_eq!(
            *comparison_defs,
            find_comparison_defs(blocks).collect::<LocalSet>(),
            "comparison definitions are outdated"
        );

        subst.clear();

        // Constant folding + simplification (C# runs them per visited node).
        // Values known to be copies are replaced on the way, so a chain of
        // foldable operations takes a single round.
        for block in blocks.iter_mut() {
            for node in &mut block.operations {
                substitute_sources(node, subst);

                // Includes texture operations (C# `TextureOperation : Operation`);
                // folding/simplification no-op on texture instructions.
                if let Some(op) = node.as_operation_mut() {
                    constant_folding::run_pass(resource_manager, op);
                    simplification::run_pass(op, comparison_defs);
                }
                if let Some((dest, source)) = propagated_source(node) {
                    subst.insert(dest, source);
                }
            }
        }

        // Use counts drive dead-code elimination.
        uses.rebuild(blocks);

        packs.clear();
        shuffles.clear();

        // Filled with the comparisons that are kept below. Nothing after that
        // adds, removes or folds one before the next round.
        comparison_defs.clear();

        // Going backwards, the code after each branch is already in its final
        // state, so a chain of redundant branches takes a single round.
        for blk_index in (0..blocks.len()).rev() {
            if branch_elimination::run_pass(blocks, blk_index) {
                if let Some(branch) = blocks[blk_index].operations.pop() {
                    uses.release_sources(&branch, &blocks[..=blk_index]);
                }
                modified = true;
            }

            blocks[blk_index].operations.retain(|node| {
                if uses.is_unused(node) {
                    modified = true;
                    return false;
                }

                // Uses that come before the definition in block order still
                // have to be replaced.
                if let Some((dest, source)) = propagated_source(node) {
                    subst.insert(dest, source);
                    modified = true;
                    return false;
                }

                if let Some(op) = node.as_operation() {
                    let dest_local = op
                        .dest()
                        .filter(|d| d.op_type == OperandType::LocalVariable);
                    let Some(dest) = dest_local else {
                        return true;
                    };
                    if op.inst.is_comparison() {
                        comparison_defs.insert(dest.value);
                    } else if op.inst.opcode() == Instruction::PACK_HALF_2X16.opcode() {
                        packs.push(PackCandidate {
                            dest: dest.value,
                            src0: *op.source(0),
                            src1: *op.source(1),
                        });
                    } else if let Some(kind) = shuffle_kind(op) {
                        let src0 = *op.source(0);
                        shuffles.insert(dest.value, ShuffleCandidate { src0, kind });
                    }
                }

                true
            });
        }

        // Pack propagation (C# `PropagatePack`): each `UnpackHalf2x16` use of
        // a pack destination becomes a copy of the packed source selected by
        // the unpack's component index. The copy is folded by the next round.
        if !packs.is_empty() {
            packs_by_dest.clear();
            packs_by_dest.extend(packs.iter().enumerate().map(|(i, p)| (p.dest, i)));
            for block in blocks.iter_mut() {
                for node in &mut block.operations {
                    let Some(op) = node.as_operation_mut() else {
                        continue;
                    };
                    if op.inst.opcode() != Instruction::UNPACK_HALF_2X16.opcode()
                        || op.sources_count() == 0
                    {
                        continue;
                    }
                    let src = *op.source(0);
                    if src.op_type != OperandType::LocalVariable {
                        continue;
                    }
                    if let Some(&pi) = packs_by_dest.get(&src.value) {
                        let pack = &packs[pi];
                        op.turn_into_copy(if op.index == 1 { pack.src1 } else { pack.src0 });
                        modified = true;
                    }
                }
            }
        }

        if !shuffles.is_empty() {
            modified |= recognize_derivatives(blocks, swizzle_rules, shuffles);
        }

        if !subst.is_empty() {
            for block in blocks.iter_mut() {
                for node in &mut block.operations {
                    substitute_sources(node, subst);
                }
            }
        }

        if !modified {
            break;
        }
    }
}

/// Which lane `op` reads, if it is a shuffle that derivatives are made of.
fn shuffle_kind(op: &Operation) -> Option<ShuffleKind> {
    match (op.inst, quad_shuffle_lane(op)?) {
        (Instruction::SHUFFLE_XOR, 1) => Some(ShuffleKind::SwapX),
        (Instruction::SHUFFLE_XOR, 2) => Some(ShuffleKind::SwapY),
        (Instruction::SHUFFLE, 0) => Some(ShuffleKind::First),
        _ => None,
    }
}

/// The constant lane source of a `Shuffle` or `ShuffleXor` within the quad.
pub(crate) fn quad_shuffle_lane(op: &Operation) -> Option<i32> {
    let is_shuffle = matches!(op.inst, Instruction::SHUFFLE | Instruction::SHUFFLE_XOR);
    if !is_shuffle || op.sources_count() < 3 {
        return None;
    }
    let lane = *op.source(1);
    let mask = *op.source(2);
    let is_quad = lane.op_type == OperandType::Constant
        && mask.op_type == OperandType::Constant
        && mask.value & SHUFFLE_MASK_FIELDS == QUAD_SHUFFLE_MASK;
    is_quad.then_some(lane.value)
}

/// Ddx/ddy recognition (C# `MatchDdxOrDdy`): a `SwizzleAdd` whose first source
/// is the shuffle output, second source is the shuffle input, and mask matches
/// the direction becomes a `Ddx`/`Ddy` of the input.
///
/// Shaders for Volta and later also calculate `v0 - v` once for all lanes, and
/// then read lane 1 of that for a coarse `-ddx(v)`, and lane 2 for `-ddy(v)`.
/// There, the shuffles reading those lanes become the derivatives.
///
/// Returns whether anything was replaced.
fn recognize_derivatives(
    blocks: &mut [BasicBlock],
    rules: SwizzleRules,
    shuffles: &LocalMap<ShuffleCandidate>,
) -> bool {
    let mut modified = false;
    // The `v` of each local that is `v0 - v`.
    let mut coarse: LocalMap<Operand> = LocalMap::default();

    for block in blocks.iter_mut() {
        let mut next_index = 0;
        while next_index < block.operations.len() {
            let index = next_index;
            next_index += 1;
            let Some(op) = block.operations[index].as_operation() else {
                continue;
            };
            if op.inst.opcode() != Instruction::SWIZZLE_ADD.opcode() || op.sources_count() < 3 {
                continue;
            }
            let lane_src = *op.source(0);
            let value = *op.source(1);
            let mask = *op.source(2);
            if lane_src.op_type != OperandType::LocalVariable
                || mask.op_type != OperandType::Constant
            {
                continue;
            }
            let Some(shuffle) = shuffles.get(&lane_src.value) else {
                continue;
            };
            if !utils::is_same_operand(value, shuffle.src0) {
                continue;
            }

            let is_ddx = match shuffle.kind {
                ShuffleKind::SwapX => true,
                ShuffleKind::SwapY => false,
                ShuffleKind::First => {
                    // Locals are the same everywhere, so the derivative can
                    // use the value where the shuffles of the result are.
                    let dest = op.dest().filter(|_| {
                        rules == SwizzleRules::Volta
                            && mask.value == VOLTA_COARSE_MASK
                            && value.op_type == OperandType::LocalVariable
                    });
                    if let Some(dest) = dest {
                        if dest.op_type == OperandType::LocalVariable {
                            coarse.insert(dest.value, value);
                        }
                    }
                    continue;
                }
            };
            if let Some(negate) = rules.match_swap(is_ddx, mask.value) {
                next_index += turn_into_derivative(block, index, value, is_ddx, negate);
                modified = true;
            }
        }
    }

    if coarse.is_empty() {
        return modified;
    }
    for block in blocks.iter_mut() {
        let mut next_index = 0;
        while next_index < block.operations.len() {
            let index = next_index;
            next_index += 1;
            let Some(op) = block.operations[index].as_operation() else {
                continue;
            };
            if op.inst != Instruction::SHUFFLE {
                continue;
            }
            let is_ddx = match quad_shuffle_lane(op) {
                Some(1) => true,
                Some(2) => false,
                _ => continue,
            };
            let source = *op.source(0);
            if source.op_type != OperandType::LocalVariable {
                continue;
            }
            if let Some(&value) = coarse.get(&source.value) {
                next_index += turn_into_derivative(block, index, value, is_ddx, true);
                modified = true;
            }
        }
    }
    modified
}

/// Replaces the shuffle or swizzle at `index` with a derivative of `value`.
///
/// Returns the number of operations that were inserted before it.
fn turn_into_derivative(
    block: &mut BasicBlock,
    index: usize,
    value: Operand,
    is_ddx: bool,
    negate: bool,
) -> usize {
    let inst = if is_ddx {
        Instruction::DDX
    } else {
        Instruction::DDY
    };
    let Some(op) = block.operations[index].as_operation_mut() else {
        return 0;
    };

    let mut inserted = Vec::new();
    if negate {
        let derivative = local();
        let derivative_op = Operation::with_dest(inst, Some(derivative), vec![value]);
        inserted.push(IrNode::Op(derivative_op));
        op.turn_into(Instruction::FP32 | Instruction::NEGATE, derivative);
    } else {
        op.turn_into(inst, value);
    }
    // Shuffles also return whether the lane they read is valid.
    for valid in op.dests.drain(1..) {
        let sources = vec![Operand::constant(IR_TRUE)];
        let valid_op = Operation::with_dest(Instruction::COPY, Some(valid), sources);
        inserted.push(IrNode::Op(valid_op));
    }

    let count = inserted.len();
    block.operations.splice(index..index, inserted);
    count
}

/// Uses of each local variable by operations, texture operations and phi nodes
/// of all blocks (the C# `Operand.UseOps` set), without the uses by dead code.
#[derive(Default)]
struct LocalUses {
    locals: LocalMap<LocalInfo>,
    /// Dead nodes whose sources still have to be released.
    dead: Vec<(usize, usize)>,
}

#[derive(Default)]
struct LocalInfo {
    uses: usize,
    /// `(block_index, op_index)` of the defining node.
    def: Option<(usize, usize)>,
}

impl LocalUses {
    /// Counts the uses in `blocks`, leaving out those by nodes that are unused
    /// themselves, or are only used by other dead nodes.
    fn rebuild(&mut self, blocks: &[BasicBlock]) {
        self.locals.clear();
        self.locals
            .reserve(blocks.iter().map(|block| block.operations.len()).sum());
        for (blk_index, block) in blocks.iter().enumerate() {
            for (op_index, node) in block.operations.iter().enumerate() {
                for dest in dests(node) {
                    if dest.op_type == OperandType::LocalVariable {
                        self.locals.entry(dest.value).or_default().def =
                            Some((blk_index, op_index));
                    }
                }
                for_each_local_source(node, |local| {
                    self.locals.entry(local).or_default().uses += 1;
                });
            }
        }

        for (blk_index, block) in blocks.iter().enumerate() {
            for (op_index, node) in block.operations.iter().enumerate() {
                if self.is_unused(node) {
                    self.dead.push((blk_index, op_index));
                }
            }
        }
        self.release_dead(blocks);
    }

    /// Drops the uses by the sources of `node`, which was removed, and by all
    /// code that is dead without it. `blocks` holds the leading blocks where the
    /// nodes are still at the positions they had in [`Self::rebuild`]. Code after
    /// those is left for the next round.
    fn release_sources(&mut self, node: &IrNode, blocks: &[BasicBlock]) {
        for_each_local_source(node, |local| self.release(local, blocks));
        self.release_dead(blocks);
    }

    fn release_dead(&mut self, blocks: &[BasicBlock]) {
        while let Some((blk_index, op_index)) = self.dead.pop() {
            for_each_local_source(&blocks[blk_index].operations[op_index], |local| {
                self.release(local, blocks);
            });
        }
    }

    /// Drops one use of `local`, and queues its definition if that is now dead.
    fn release(&mut self, local: i32, blocks: &[BasicBlock]) {
        let Some(info) = self.locals.get_mut(&local) else {
            return;
        };
        info.uses -= 1;
        if info.uses != 0 {
            return;
        }
        let Some((blk_index, op_index)) = info.def else {
            return;
        };
        if blk_index < blocks.len() && self.is_unused(&blocks[blk_index].operations[op_index]) {
            self.dead.push((blk_index, op_index));
        }
    }

    /// C# `IsUnused`: no side effects, every destination is a local variable,
    /// and no destination has any use.
    fn is_unused(&self, node: &IrNode) -> bool {
        let dests = dests(node);
        !dests.is_empty()
            && !has_side_effects(node)
            && dests.iter().all(|d| {
                d.op_type == OperandType::LocalVariable
                    && self.locals.get(&d.value).is_none_or(|info| info.uses == 0)
            })
    }
}

fn dests(node: &IrNode) -> &[Operand] {
    match node {
        IrNode::Phi(phi) => phi.dest.as_slice(),
        _ => node.as_operation().map_or(&[], |op| &op.dests),
    }
}

/// Calls `f` with the id of every local variable among the sources of `node`.
fn for_each_local_source(node: &IrNode, mut f: impl FnMut(i32)) {
    let mut visit = |src: &Operand| {
        if src.op_type == OperandType::LocalVariable {
            f(src.value);
        }
    };
    match node {
        IrNode::Phi(phi) => (0..phi.sources_count()).for_each(|i| visit(phi.source(i))),
        _ => {
            if let Some(op) = node.as_operation() {
                op.sources.iter().for_each(visit);
            }
        }
    }
}

/// C# `HasSideEffects`: atomics, calls, and image atomics must never be
/// removed even when their results are unused.
fn has_side_effects(node: &IrNode) -> bool {
    node.as_operation().is_some_and(|op| {
        op.inst.is_atomic()
            || op.inst.opcode() == Instruction::CALL.opcode()
            || op.inst.opcode() == Instruction::IMAGE_ATOMIC.opcode()
    })
}

/// C# `Utils.AreAllSourcesTheSameOperand` applied to a phi node.
fn all_phi_sources_same(phi: &crate::ir::PhiNode) -> bool {
    let first = *phi.source(0);
    (1..phi.sources_count()).all(|i| utils::is_same_operand(first, *phi.source(i)))
}

/// If `node` only forwards one operand to a local, being a copy or a phi node
/// whose sources are all the same, returns that local and the operand.
fn propagated_source(node: &IrNode) -> Option<(i32, Operand)> {
    let (dest, source) = match node {
        IrNode::Phi(phi) if phi.sources_count() > 0 && all_phi_sources_same(phi) => {
            (phi.dest?, *phi.source(0))
        }
        _ => {
            let op = node.as_operation()?;
            if op.inst != Instruction::COPY {
                return None;
            }
            (*op.dest()?, *op.source(0))
        }
    };
    (dest.op_type == OperandType::LocalVariable).then_some((dest.value, source))
}

/// Applies the round's copy/phi substitutions to the sources of `node`.
fn substitute_sources(node: &mut IrNode, subst: &LocalMap<Operand>) {
    if let Some(op) = node.as_operation_mut() {
        for src in &mut op.sources {
            *src = resolve_substitution(*src, subst);
        }
    } else if let IrNode::Phi(phi) = node {
        for i in 0..phi.sources_count() {
            phi.set_source(i, resolve_substitution(*phi.source(i), subst));
        }
    }
}

/// Resolves chains (a copy of a copy) to their final operand.
fn resolve_substitution(mut operand: Operand, subst: &LocalMap<Operand>) -> Operand {
    let mut hops = 0usize;
    while operand.op_type == OperandType::LocalVariable {
        let Some(&next) = subst.get(&operand.value) else {
            break;
        };
        operand = next;
        // SSA copies cannot cycle; the guard is belt-and-braces.
        hops += 1;
        if hops > subst.len() {
            break;
        }
    }
    operand
}

/// C# `EliminateMultiplyByFragmentCoordW`: rewrites the perspective-correction
/// pattern `v = (x * gl_FragCoord.w) * (1.0 / gl_FragCoord.w)` into `v = x`.
fn eliminate_multiply_by_fragment_coord_w(block: &mut BasicBlock) {
    let fp_multiply = Instruction::FP32 | Instruction::MULTIPLY;
    let fp_divide = Instruction::FP32 | Instruction::DIVIDE;
    if !block
        .operations
        .iter()
        .any(|n| n.as_operation().is_some_and(|op| op.inst == fp_multiply))
    {
        return;
    }

    // The def snapshot serves as the C# `AsgOp` back-reference. A rewrite
    // turns the outer multiply into a copy, which cannot invalidate other
    // matches (the pattern never chains through another match's output
    // multiply -- it would no longer be a multiply by FragCoord.w).
    let mut defs: HashMap<i32, Operation> = HashMap::new();
    for node in &block.operations {
        if let Some(op) = node.as_operation() {
            for dest in &op.dests {
                if dest.op_type == OperandType::LocalVariable {
                    defs.insert(dest.value, op.clone());
                }
            }
        }
    }

    let def_of = |defs: &HashMap<i32, Operation>, operand: Operand| -> Option<Operation> {
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        defs.get(&operand.value).cloned()
    };

    for node in &mut block.operations {
        let Some(op) = node.as_operation_mut() else {
            continue;
        };
        if op.inst != fp_multiply || op.sources_count() < 2 {
            continue;
        }

        let lhs = *op.source(0);
        let rhs = *op.source(1);

        // LHS: an input attribute multiplied by gl_FragCoord.w.
        let Some(attr_mul_op) = def_of(&defs, lhs) else {
            continue;
        };
        if attr_mul_op.inst != fp_multiply || attr_mul_op.sources_count() < 2 {
            continue;
        }
        let attr_mul_lhs = *attr_mul_op.source(0);
        let attr_mul_rhs = *attr_mul_op.source(1);
        if !def_of(&defs, attr_mul_lhs).is_some_and(|op| is_input_load(&op))
            || !def_of(&defs, attr_mul_rhs)
                .is_some_and(|op| is_input_load_of(&op, IoVariable::FragmentCoord, 3))
        {
            continue;
        }

        // RHS: the reciprocal 1.0 / gl_FragCoord.w.
        let Some(reciprocal_op) = def_of(&defs, rhs) else {
            continue;
        };
        if reciprocal_op.inst != fp_divide || reciprocal_op.sources_count() < 2 {
            continue;
        }
        let reciprocal_lhs = *reciprocal_op.source(0);
        let reciprocal_rhs = *reciprocal_op.source(1);
        // Bit-exact match of the constant 1.0f (the C# `AsFloat() != 1.0f`
        // comparison on an exact bit pattern).
        if reciprocal_lhs.op_type != OperandType::Constant
            || reciprocal_lhs.value as u32 != 1.0f32.to_bits()
        {
            continue;
        }
        if !def_of(&defs, reciprocal_rhs)
            .is_some_and(|op| is_input_load_of(&op, IoVariable::FragmentCoord, 3))
        {
            continue;
        }

        op.turn_into_copy(attr_mul_lhs);
    }
}

/// C# `Utils.IsInputLoad(node)`: a `Load` from the `Input` storage.
fn is_input_load(op: &Operation) -> bool {
    op.inst.opcode() == Instruction::LOAD.opcode() && op.storage_kind == StorageKind::Input
}

/// C# `Utils.IsInputLoad(node, ioVariable, elemIndex)`.
fn is_input_load_of(op: &Operation, io_variable: IoVariable, elem_index: i32) -> bool {
    if op.inst.opcode() != Instruction::LOAD.opcode()
        || op.storage_kind != StorageKind::Input
        || op.sources_count() != 2
    {
        return false;
    }
    let io_src = *op.source(0);
    if io_src.op_type != OperandType::Constant || io_src.value != io_variable as i32 {
        return false;
    }
    let elem_src = *op.source(1);
    elem_src.op_type == OperandType::Constant && elem_src.value == elem_index
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::descriptors::SetBindingPair;
    use crate::gpu_accessor::GpuAccessor;
    use crate::ir::PhiNode;
    use crate::translation::emitter_context::local;
    use crate::translation::feature_flags::FeatureFlags;
    use crate::translation::helper_function_manager::HelperFunctionManager;
    use crate::translation::optimizations::def_index::random_ir::{Graph, Rng};
    use crate::translation::shader_definitions::ShaderDefinitions;
    use crate::translation::target::TargetLanguage;

    struct TestGpuAccessor;

    impl GpuAccessor for TestGpuAccessor {
        fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
            &[]
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index + 1)
        }

        fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(3, 0)
        }

        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(1, index)
        }

        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(2, 0)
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

    /// Optimizes an Ampere compute shader.
    fn optimize(blocks: &mut Vec<BasicBlock>) -> ResourceManager {
        optimize_stage(blocks, ShaderStage::Compute, true)
    }

    fn optimize_stage(
        blocks: &mut Vec<BasicBlock>,
        stage: ShaderStage,
        is_ampere: bool,
    ) -> ResourceManager {
        let mut manager = ResourceManager::new(stage, Arc::new(TestGpuAccessor), None);
        run_pass(&mut TransformContext {
            hfm: &mut HelperFunctionManager::new(Vec::new(), stage),
            blocks,
            definitions: &ShaderDefinitions::compute(stage, 1, 1, 1),
            resource_manager: &mut manager,
            gpu_accessor: &TestGpuAccessor,
            target_api: TargetApi::Vulkan,
            target_language: TargetLanguage::Spirv,
            stage,
            used_features: &mut FeatureFlags::NONE.clone(),
            is_ampere,
        });
        manager
    }

    fn new_blocks(count: usize) -> Vec<BasicBlock> {
        (0..count).map(BasicBlock::with_index).collect()
    }

    fn connect(blocks: &mut [BasicBlock], from: usize, next: Option<usize>, branch: Option<usize>) {
        blocks[from].set_next(next);
        blocks[from].set_branch(branch);
        for to in next.into_iter().chain(branch) {
            blocks[to].add_predecessor(from);
        }
    }

    fn push_op(block: &mut BasicBlock, inst: Instruction, sources: &[Operand]) -> Operand {
        let dest = local();
        let op = Operation::with_dest(inst, Some(dest), sources.to_vec());
        block.operations.push(IrNode::Op(op));
        dest
    }

    fn push_branch(block: &mut BasicBlock, inst: Instruction, sources: &[Operand]) {
        let op = Operation::with_dest(inst, None, sources.to_vec());
        block.operations.push(IrNode::Op(op));
    }

    fn push_global(
        block: &mut BasicBlock,
        inst: Instruction,
        dest: Option<Operand>,
        sources: &[Operand],
    ) {
        let kind = StorageKind::GlobalMemory;
        let op = Operation::with_storage(inst, kind, dest, sources.to_vec());
        block.operations.push(IrNode::Op(op));
    }

    /// Size of a [`compute_shader`].
    struct Size {
        /// Number of diamonds in the loop.
        levels: usize,
        /// Number of loads in each block of the loop.
        loads: usize,
        /// Number of unused operations that each use the one before.
        dead: usize,
    }

    /// A loop over a pointer from a constant buffer. On the way through the loop,
    /// one of two strides is added to the pointer in each of the diamonds. All
    /// blocks sum up what is near the pointer, and store the sum there.
    fn compute_shader(size: &Size) -> Vec<BasicBlock> {
        let zero = Operand::constant(0);
        let high = Operand::from_cbuf(0, 0x59);
        let last = 1 + size.levels * 3;
        let mut blocks = new_blocks(last + 2);

        let access = |block: &mut BasicBlock, pointer: Operand| {
            let mut sum = zero;
            for i in 0..size.loads {
                let offset = Operand::constant(16 + i as i32 * 4);
                let low = push_op(block, Instruction::ADD, &[pointer, offset]);
                let value = local();
                push_global(block, Instruction::LOAD, Some(value), &[low, high]);
                sum = push_op(block, Instruction::ADD, &[sum, value]);
            }
            push_global(block, Instruction::STORE, None, &[pointer, high, sum]);
            sum
        };

        connect(&mut blocks, 0, Some(1), None);
        let first_pointer = local();
        let mut pointer = first_pointer;
        for level in 0..size.levels {
            let head = 1 + level * 3;
            let [left, right, end] = [head + 1, head + 2, head + 3];
            let sum = access(&mut blocks[head], pointer);
            let condition = push_op(&mut blocks[head], Instruction::COMPARE_EQUAL, &[sum, zero]);
            push_branch(&mut blocks[head], Instruction::BRANCH_IF_TRUE, &[condition]);
            connect(&mut blocks, head, Some(left), Some(right));

            let next_pointer = local();
            let mut phi = PhiNode::new(next_pointer);
            for (side, stride) in [(left, 0x80), (right, 0x82)] {
                let stride = Operand::from_cbuf(0, stride + level as i32 * 4);
                let stepped = push_op(&mut blocks[side], Instruction::ADD, &[pointer, stride]);
                access(&mut blocks[side], stepped);
                phi.add_source(side, stepped);
            }
            push_branch(&mut blocks[left], Instruction::BRANCH, &[]);
            connect(&mut blocks, left, None, Some(end));
            connect(&mut blocks, right, Some(end), None);

            blocks[end].operations.push(IrNode::Phi(phi));
            pointer = next_pointer;
        }

        let sum = access(&mut blocks[last], pointer);
        let mut dead = sum;
        for i in 0..size.dead {
            let word = Operand::from_cbuf(3, i as i32 % 64);
            let inst = Instruction::BITWISE_EXCLUSIVE_OR;
            dead = push_op(&mut blocks[last], inst, &[dead, word]);
        }
        let condition = push_op(
            &mut blocks[last],
            Instruction::COMPARE_NOT_EQUAL,
            &[sum, zero],
        );
        push_branch(&mut blocks[last], Instruction::BRANCH_IF_TRUE, &[condition]);
        connect(&mut blocks, last, Some(last + 1), Some(1));
        push_branch(&mut blocks[last + 1], Instruction::RETURN, &[]);

        let mut phi = PhiNode::new(first_pointer);
        phi.add_source(0, Operand::from_cbuf(0, 0x58));
        phi.add_source(last, pointer);
        blocks[1].operations.insert(0, IrNode::Phi(phi));
        blocks
    }

    fn count_ops(blocks: &[BasicBlock], inst: Instruction, kind: StorageKind) -> usize {
        let nodes = blocks.iter().flat_map(|block| &block.operations);
        nodes
            .filter_map(IrNode::as_operation)
            .filter(|op| op.inst == inst && op.storage_kind == kind)
            .count()
    }

    #[test]
    fn large_ampere_compute_shader_is_fast() {
        let size = Size {
            levels: 14,
            loads: 50,
            dead: 4000,
        };
        let mut blocks = compute_shader(&size);
        let node_count: usize = blocks.iter().map(|block| block.operations.len()).sum();
        assert!(node_count > 10_000);

        let start = Instant::now();
        let manager = optimize(&mut blocks);
        let elapsed = start.elapsed();

        let access_count = size.levels * 3 + 1;
        for (inst, count) in [
            (Instruction::LOAD, access_count * size.loads),
            (Instruction::STORE, access_count),
        ] {
            assert_eq!(count_ops(&blocks, inst, StorageKind::StorageBuffer), count);
            assert_eq!(count_ops(&blocks, inst, StorageKind::GlobalMemory), 0);
        }
        let dead = count_ops(
            &blocks,
            Instruction::BITWISE_EXCLUSIVE_OR,
            StorageKind::None,
        );
        assert_eq!(dead, 0);
        // The strides are not mistaken for pointers.
        let buffers = manager.get_storage_buffer_descriptors();
        let sources: Vec<_> = buffers
            .iter()
            .map(|buffer| (buffer.sb_cb_slot, buffer.sb_cb_offset))
            .collect();
        assert_eq!(sources, [(0, 0x58)]);

        // It takes milliseconds. The limit only has to tell that from following
        // all paths through the loop for each access.
        assert!(elapsed < Duration::from_secs(5), "took {elapsed:?}");
    }

    #[test]
    fn chain_of_redundant_branches_is_removed() {
        const COUNT: usize = 100;

        let mut blocks = new_blocks(COUNT + 3);
        for index in 0..COUNT {
            let sources = [Operand::from_cbuf(3, index as i32), Operand::constant(0)];
            let condition = push_op(&mut blocks[0], Instruction::COMPARE_EQUAL, &sources);
            push_branch(
                &mut blocks[index + 1],
                Instruction::BRANCH_IF_TRUE,
                &[condition],
            );
            connect(&mut blocks, index + 1, Some(index + 2), Some(COUNT + 2));
        }
        connect(&mut blocks, 0, Some(1), None);
        push_branch(&mut blocks[COUNT + 1], Instruction::BRANCH, &[]);
        connect(&mut blocks, COUNT + 1, None, Some(COUNT + 2));
        push_branch(&mut blocks[COUNT + 2], Instruction::RETURN, &[]);

        optimize(&mut blocks);

        // Only the last branch and the return are left.
        for (index, block) in blocks.iter().enumerate() {
            let is_kept = index > COUNT;
            assert_eq!(
                block.operations.len(),
                usize::from(is_kept),
                "block {index}"
            );
            assert_eq!(block.has_branch(), index == COUNT + 1, "block {index}");
        }
    }

    /// Adds a load of a varying, which is stored once `store_output` uses it.
    fn push_varying(block: &mut BasicBlock) -> Operand {
        let dest = local();
        let sources = [
            IoVariable::UserDefined as i32,
            0,
            0, // Component.
        ];
        let op = Operation::with_storage(
            Instruction::LOAD,
            StorageKind::Input,
            Some(dest),
            sources.map(Operand::constant).to_vec(),
        );
        block.operations.push(IrNode::Op(op));
        dest
    }

    fn store_output(block: &mut BasicBlock, component: i32, value: Operand) {
        let sources = vec![
            Operand::constant(IoVariable::FragmentOutputColor as i32),
            Operand::constant(0),
            Operand::constant(component),
            value,
        ];
        let op = Operation::with_storage(Instruction::STORE, StorageKind::Output, None, sources);
        block.operations.push(IrNode::Op(op));
    }

    /// Adds a shuffle within the quad, and returns its value and validity.
    fn push_quad_shuffle(
        block: &mut BasicBlock,
        inst: Instruction,
        value: Operand,
        lane: i32,
    ) -> (Operand, Operand) {
        let dests = vec![local(), local()];
        let result = (dests[0], dests[1]);
        let sources = vec![
            value,
            Operand::constant(lane),
            Operand::constant(QUAD_SHUFFLE_MASK),
        ];
        let op = Operation::new(inst, 0, dests, sources);
        block.operations.push(IrNode::Op(op));
        result
    }

    fn push_swizzle_add(block: &mut BasicBlock, x: Operand, y: Operand, mask: i32) -> Operand {
        let sources = [x, y, Operand::constant(mask)];
        push_op(block, Instruction::SWIZZLE_ADD, &sources)
    }

    /// `FSWZADD` of the value of the neighbor and the one of the invocation.
    fn swap_shader(lane: i32, mask: i32) -> Vec<BasicBlock> {
        let mut blocks = new_blocks(1);
        let block = &mut blocks[0];
        let value = push_varying(block);
        let (shuffled, _) = push_quad_shuffle(block, Instruction::SHUFFLE_XOR, value, lane);
        let result = push_swizzle_add(block, shuffled, value, mask);
        store_output(block, 0, result);
        push_branch(block, Instruction::RETURN, &[]);
        blocks
    }

    /// Every operation as its instruction and sources, with locals replaced by
    /// the index of the operation that defines them.
    fn listing(blocks: &[BasicBlock]) -> Vec<(Instruction, Vec<i32>)> {
        let ops: Vec<_> = blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(IrNode::as_operation)
            .collect();
        let source_index = |source: &Operand| {
            if source.op_type != OperandType::LocalVariable {
                return source.value;
            }
            let def = ops.iter().position(|op| op.dests.contains(source));
            i32::try_from(def.expect("undefined local")).unwrap()
        };
        ops.iter()
            .map(|op| (op.inst, op.sources.iter().map(source_index).collect()))
            .collect()
    }

    /// The listing of a shader that stores `derivatives` of a varying, starting
    /// with component 0. The flag tells which are negated.
    fn derivatives_listing(derivatives: &[(Instruction, bool)]) -> Vec<(Instruction, Vec<i32>)> {
        let mut ops = vec![(
            Instruction::LOAD,
            vec![IoVariable::UserDefined as i32, 0, 0],
        )];
        let mut results = Vec::new();
        for &(inst, is_negated) in derivatives {
            ops.push((inst, vec![0]));
            if is_negated {
                let source = ops.len() as i32 - 1;
                ops.push((Instruction::FP32 | Instruction::NEGATE, vec![source]));
            }
            results.push(ops.len() as i32 - 1);
        }
        for (component, result) in results.into_iter().enumerate() {
            let output = IoVariable::FragmentOutputColor as i32;
            let sources = vec![output, 0, component as i32, result];
            ops.push((Instruction::STORE, sources));
        }
        ops.push((Instruction::RETURN, vec![]));
        ops
    }

    fn assert_no_shuffles(blocks: &[BasicBlock]) {
        for inst in [
            Instruction::SHUFFLE,
            Instruction::SHUFFLE_XOR,
            Instruction::SWIZZLE_ADD,
        ] {
            assert_eq!(count_ops(blocks, inst, StorageKind::None), 0, "{inst:?}");
        }
    }

    #[test]
    fn ampere_quad_swaps_become_derivatives() {
        for (lane, mask, inst, is_negated) in [
            (1, 0x66, Instruction::DDX, false),
            (2, 0x5a, Instruction::DDY, false),
            // The opposite sign on each lane.
            (1, 0x99, Instruction::DDX, true),
            (2, 0xa5, Instruction::DDY, true),
        ] {
            let mut blocks = swap_shader(lane, mask);
            optimize_stage(&mut blocks, ShaderStage::Fragment, true);
            assert_no_shuffles(&blocks);
            assert_eq!(
                listing(&blocks),
                derivatives_listing(&[(inst, is_negated)]),
                "{lane} {mask:#x}"
            );
        }
    }

    #[test]
    fn maxwell_quad_swaps_become_derivatives() {
        for (lane, mask, inst) in [
            (1, 0x99, Some(Instruction::DDX)),
            (2, 0xa5, Some(Instruction::DDY)),
            (1, 0x66, None),
            (2, 0x5a, None),
        ] {
            let mut blocks = swap_shader(lane, mask);
            let original = listing(&blocks);
            optimize_stage(&mut blocks, ShaderStage::Fragment, false);
            let expected = inst.map_or(original, |inst| derivatives_listing(&[(inst, false)]));
            assert_eq!(listing(&blocks), expected, "{lane} {mask:#x}");
        }
    }

    #[test]
    fn other_quad_swaps_are_kept() {
        for (stage, lane, mask) in [
            // The mask of the other direction.
            (ShaderStage::Fragment, 1, 0x5a),
            (ShaderStage::Fragment, 2, 0x66),
            // The diagonal neighbor.
            (ShaderStage::Fragment, 3, 0x66),
            (ShaderStage::Fragment, 1, 0xeb),
            // There is no `OpDPdx` outside of fragment shaders.
            (ShaderStage::Compute, 1, 0x66),
            (ShaderStage::Compute, 2, 0x5a),
        ] {
            let mut blocks = swap_shader(lane, mask);
            let original = listing(&blocks);
            optimize_stage(&mut blocks, stage, true);
            assert_eq!(listing(&blocks), original, "{stage:?} {lane} {mask:#x}");
        }
    }

    #[test]
    fn swap_of_another_value_is_kept() {
        let mut blocks = new_blocks(1);
        let block = &mut blocks[0];
        let value = push_varying(block);
        let other = push_op(block, Instruction::BITWISE_NOT, &[value]);
        let (shuffled, _) = push_quad_shuffle(block, Instruction::SHUFFLE_XOR, value, 1);
        let result = push_swizzle_add(block, shuffled, other, 0x66);
        store_output(block, 0, result);
        push_branch(block, Instruction::RETURN, &[]);
        let original = listing(&blocks);

        optimize_stage(&mut blocks, ShaderStage::Fragment, true);
        assert_eq!(listing(&blocks), original);
    }

    #[test]
    fn ampere_coarse_differences_become_negated_derivatives() {
        for lanes in [vec![1], vec![2], vec![1, 2]] {
            let mut blocks = new_blocks(1);
            let block = &mut blocks[0];
            let value = push_varying(block);
            let (first, _) = push_quad_shuffle(block, Instruction::SHUFFLE, value, 0);
            let differences = push_swizzle_add(block, first, value, 0xeb);
            let results: Vec<_> = lanes
                .iter()
                .map(|&lane| push_quad_shuffle(block, Instruction::SHUFFLE, differences, lane).0)
                .collect();
            for (component, &result) in results.iter().enumerate() {
                store_output(block, component as i32, result);
            }
            push_branch(block, Instruction::RETURN, &[]);

            optimize_stage(&mut blocks, ShaderStage::Fragment, true);

            assert_no_shuffles(&blocks);
            let derivatives: Vec<_> = lanes
                .iter()
                .map(|&lane| match lane {
                    1 => (Instruction::DDX, true),
                    _ => (Instruction::DDY, true),
                })
                .collect();
            assert_eq!(listing(&blocks), derivatives_listing(&derivatives));
        }
    }

    /// The shuffle that reads the difference is in another block, and what else
    /// uses the shuffles and the difference still gets the same values.
    #[test]
    fn coarse_differences_keep_their_other_uses() {
        let mut blocks = new_blocks(2);
        connect(&mut blocks, 0, Some(1), None);
        let value = push_varying(&mut blocks[0]);
        let (first, _) = push_quad_shuffle(&mut blocks[0], Instruction::SHUFFLE, value, 0);
        let differences = push_swizzle_add(&mut blocks[0], first, value, 0xeb);
        let (result, valid) =
            push_quad_shuffle(&mut blocks[1], Instruction::SHUFFLE, differences, 1);
        // The value of lane 3 is `value` itself, and not a derivative.
        let (diagonal, _) = push_quad_shuffle(&mut blocks[1], Instruction::SHUFFLE, differences, 3);
        for (component, stored) in [result, valid, differences, diagonal]
            .into_iter()
            .enumerate()
        {
            store_output(&mut blocks[1], component as i32, stored);
        }
        push_branch(&mut blocks[1], Instruction::RETURN, &[]);

        optimize_stage(&mut blocks, ShaderStage::Fragment, true);

        let output = IoVariable::FragmentOutputColor as i32;
        assert_eq!(
            listing(&blocks),
            [
                (
                    Instruction::LOAD,
                    vec![IoVariable::UserDefined as i32, 0, 0]
                ),
                (Instruction::SHUFFLE, vec![0, 0, 0x1c03]),
                (Instruction::SWIZZLE_ADD, vec![1, 0, 0xeb]),
                (Instruction::DDX, vec![0]),
                (Instruction::FP32 | Instruction::NEGATE, vec![3]),
                (Instruction::SHUFFLE, vec![2, 3, 0x1c03]),
                (Instruction::STORE, vec![output, 0, 0, 4]),
                (Instruction::STORE, vec![output, 0, 1, IR_TRUE]),
                (Instruction::STORE, vec![output, 0, 2, 2]),
                (Instruction::STORE, vec![output, 0, 3, 5]),
                (Instruction::RETURN, vec![]),
            ]
        );
    }

    /// The masks are what the lanes of `gen_swizzle_add` calculate, given the
    /// values of a quad.
    #[test]
    fn swizzle_masks_match_the_lane_values() {
        let swizzle = |x: f32, y: f32, mask: i32, lane: usize| match (mask >> (lane * 2)) & 3 {
            0 => x + y,
            1 => y - x,
            2 => x - y,
            _ => y,
        };
        let quad = [1.0f32, 3.0, 7.0, 20.0];
        for lane in 0..4 {
            let ddx = quad[lane | 1] - quad[lane & !1];
            let ddy = quad[lane | 2] - quad[lane & !2];
            for (is_ddx, derivative) in [(true, ddx), (false, ddy)] {
                let other = quad[lane ^ if is_ddx { 1 } else { 2 }];
                let mut matched = 0;
                for mask in 0..=0xff {
                    if let Some(negate) = SwizzleRules::Volta.match_swap(is_ddx, mask) {
                        let expected = if negate { -derivative } else { derivative };
                        assert_eq!(
                            swizzle(other, quad[lane], mask, lane).to_bits(),
                            expected.to_bits()
                        );
                        matched += 1;
                    }
                }
                assert_eq!(matched, 2);
            }
        }
        let difference = |lane| swizzle(quad[0], quad[lane], VOLTA_COARSE_MASK, lane);
        assert_eq!(difference(1).to_bits(), (quad[0] - quad[1]).to_bits());
        assert_eq!(difference(2).to_bits(), (quad[0] - quad[2]).to_bits());
    }

    /// The primary destinations of the nodes of each block.
    fn all_dests(blocks: &[BasicBlock]) -> Vec<Vec<Option<Operand>>> {
        let block_dests = |block: &BasicBlock| {
            let nodes = block.operations.iter();
            nodes.map(|node| dests(node).first().copied()).collect()
        };
        blocks.iter().map(block_dests).collect()
    }

    fn node_count(blocks: &[BasicBlock]) -> usize {
        blocks.iter().map(|block| block.operations.len()).sum()
    }

    #[test]
    fn dead_code_matches_repeated_sweeps_on_random_graphs() {
        let mut removed = 0;
        let mut chained = 0;
        for seed in 0..2000 {
            let mut blocks = Graph::new(&mut Rng::new(seed)).blocks;
            let count = node_count(&blocks);

            // Removes what has no uses at all, until there is no more of that.
            let mut swept = blocks.clone();
            let mut sweeps = 0;
            loop {
                let count = node_count(&swept);
                let mut used = LocalSet::default();
                for node in swept.iter().flat_map(|block| &block.operations) {
                    for_each_local_source(node, |local| {
                        used.insert(local);
                    });
                }
                for block in &mut swept {
                    block.operations.retain(|node| {
                        let dests = dests(node);
                        dests.is_empty() || dests.iter().any(|dest| used.contains(&dest.value))
                    });
                }
                if node_count(&swept) == count {
                    break;
                }
                sweeps += 1;
            }

            let mut uses = LocalUses::default();
            uses.rebuild(&blocks);
            for block in &mut blocks {
                block.operations.retain(|node| !uses.is_unused(node));
            }

            assert_eq!(all_dests(&blocks), all_dests(&swept));
            removed += count - node_count(&blocks);
            chained += usize::from(sweeps > 2);
        }
        assert!(removed > 10_000 && chained > 500, "{removed} {chained}");
    }

    /// Adds an unpack of the half of `packed` selected by `index`.
    fn push_unpack(block: &mut BasicBlock, packed: Operand, index: i32) -> Operand {
        let dest = local();
        let inst = Instruction::UNPACK_HALF_2X16;
        let op = Operation::with_index(inst, index, Some(dest), vec![packed]);
        block.operations.push(IrNode::Op(op));
        dest
    }

    /// Runs only the iterated round, as `run_pass` does once at each end.
    fn run_rounds(blocks: &mut [BasicBlock], buffers: &mut RoundBuffers) {
        let manager = ResourceManager::new(ShaderStage::Fragment, Arc::new(TestGpuAccessor), None);
        run_optimization_passes(blocks, &manager, SwizzleRules::Volta, buffers);
    }

    /// The listing of a shader that stores loaded varyings, given by the index of
    /// their load, starting with component 0.
    fn stored_loads_listing(load_count: usize, stored: &[usize]) -> Vec<(Instruction, Vec<i32>)> {
        let load = vec![IoVariable::UserDefined as i32, 0, 0];
        let mut ops = vec![(Instruction::LOAD, load); load_count];
        for (component, &index) in stored.iter().enumerate() {
            let output = IoVariable::FragmentOutputColor as i32;
            let sources = vec![output, 0, component as i32, index as i32];
            ops.push((Instruction::STORE, sources));
        }
        ops
    }

    #[test]
    fn packs_that_appear_in_later_rounds_are_propagated() {
        let mut blocks = new_blocks(1);
        let block = &mut blocks[0];
        let [a, b, c] = [(); 3].map(|()| push_varying(block));
        let zero = Operand::constant(0);
        let pack = Instruction::PACK_HALF_2X16;

        // The halves of `outer` are those of `inner`, swapped.
        let inner = push_op(block, pack, &[a, b]);
        let [low, high] = [0, 1].map(|index| push_unpack(block, inner, index));
        let outer = push_op(block, pack, &[high, low]);
        let outer_halves = [0, 1].map(|index| push_unpack(block, outer, index));

        // The first round finds that the condition is false, the second one that
        // `selected` is `later`. By then the packs before that are gone.
        let packed_condition = push_op(block, pack, &[zero, c]);
        let condition = push_unpack(block, packed_condition, 0);
        let later = push_op(block, pack, &[c, a]);
        let select = Instruction::CONDITIONAL_SELECT;
        let selected = push_op(block, select, &[condition, inner, later]);
        let selected_halves = [0, 1].map(|index| push_unpack(block, selected, index));

        let halves = outer_halves.into_iter().chain(selected_halves);
        for (component, half) in halves.enumerate() {
            store_output(block, component as i32, half);
        }

        let expected = stored_loads_listing(3, &[1, 0, 2, 0]);
        let mut optimized = blocks.clone();
        let mut buffers = RoundBuffers::default();
        run_rounds(&mut optimized, &mut buffers);
        assert_eq!(listing(&optimized), expected);

        // Neither the last run nor the full pass makes a difference.
        run_rounds(&mut blocks, &mut buffers);
        assert_eq!(listing(&blocks), expected);
        optimize_stage(&mut blocks, ShaderStage::Fragment, true);
        assert_eq!(listing(&blocks), expected);
    }

    #[test]
    fn comparisons_with_zero_are_folded_in_any_round() {
        let zero = Operand::constant(0);
        let limit = Operand::from_cbuf(1, 0);
        let mut blocks = new_blocks(3);
        let value = push_varying(&mut blocks[0]);
        connect(&mut blocks, 0, None, Some(2));
        connect(&mut blocks, 2, None, Some(1));

        // Block 1 is executed after block 2, but comes before it.
        let less = local();
        let not_equal = Instruction::COMPARE_NOT_EQUAL;
        let first = push_op(&mut blocks[1], not_equal, &[less, zero]);
        store_output(&mut blocks[1], 0, first);
        // The packed zero is only known to be one in the second round.
        let packed = push_op(&mut blocks[1], Instruction::PACK_HALF_2X16, &[zero, value]);
        let unpacked = push_unpack(&mut blocks[1], packed, 0);
        let second = push_op(&mut blocks[1], not_equal, &[less, unpacked]);
        store_output(&mut blocks[1], 1, second);
        // This one compares a value that is not a condition.
        let kept = push_op(&mut blocks[1], not_equal, &[value, zero]);
        store_output(&mut blocks[1], 2, kept);

        let compare = Instruction::FP32 | Instruction::COMPARE_LESS;
        let op = Operation::with_dest(compare, Some(less), vec![value, limit]);
        blocks[2].operations.push(IrNode::Op(op));

        let output = IoVariable::FragmentOutputColor as i32;
        let expected = [
            (
                Instruction::LOAD,
                vec![IoVariable::UserDefined as i32, 0, 0],
            ),
            (Instruction::STORE, vec![output, 0, 0, 5]),
            (Instruction::STORE, vec![output, 0, 1, 5]),
            (not_equal, vec![0, 0]),
            (Instruction::STORE, vec![output, 0, 2, 3]),
            (compare, vec![0, limit.value]),
        ];
        run_rounds(&mut blocks, &mut RoundBuffers::default());
        assert_eq!(listing(&blocks), expected);
    }

    #[test]
    fn comparison_definitions_are_found_again_in_each_run() {
        let zero = Operand::constant(0);
        let not_equal = Instruction::COMPARE_NOT_EQUAL;
        let mut buffers = RoundBuffers::default();
        let mut blocks = new_blocks(1);
        let block = &mut blocks[0];
        let value = push_varying(block);
        let condition = push_op(block, Instruction::COMPARE_LESS, &[value, zero]);
        store_output(block, 0, condition);
        run_rounds(&mut blocks, &mut buffers);

        // Between the runs, the comparison is replaced and another one is added.
        let replacement =
            Operation::with_dest(Instruction::BITWISE_NOT, Some(condition), vec![value]);
        assert_eq!(blocks[0].operations[1].dest(), Some(&condition));
        blocks[0].operations[1] = IrNode::Op(replacement);
        let block = &mut blocks[0];
        let added = push_op(block, Instruction::COMPARE_LESS, &[zero, value]);
        for (component, operand) in [(1, condition), (2, added)] {
            let result = push_op(block, not_equal, &[operand, zero]);
            store_output(block, component, result);
        }
        run_rounds(&mut blocks, &mut buffers);

        let output = IoVariable::FragmentOutputColor as i32;
        let expected = [
            (
                Instruction::LOAD,
                vec![IoVariable::UserDefined as i32, 0, 0],
            ),
            (Instruction::BITWISE_NOT, vec![0]),
            (Instruction::STORE, vec![output, 0, 0, 1]),
            (Instruction::COMPARE_LESS, vec![0, 0]),
            (not_equal, vec![1, 0]),
            (Instruction::STORE, vec![output, 0, 1, 4]),
            (Instruction::STORE, vec![output, 0, 2, 3]),
        ];
        assert_eq!(listing(&blocks), expected);
    }

    #[test]
    fn random_graphs_keep_no_foldable_comparisons_or_packs() {
        let zero = Operand::constant(0);
        let not_equal = Instruction::COMPARE_NOT_EQUAL;
        let mut buffers = RoundBuffers::default();
        let mut folded = 0;
        for seed in 0..2000 {
            let rng = &mut Rng::new(seed);
            let Graph { mut blocks, values } = Graph::new(rng);

            // Conditions are compared, packed and stored at random places, which
            // may come before their definition.
            let mut conditions = values.clone();
            let mut added = BasicBlock::new();
            for component in 0..12 {
                let sources = [rng.pick(&conditions), zero];
                let result = push_op(&mut added, not_equal, &sources);
                let halves = [rng.pick(&[zero, result]), rng.pick(&values)];
                let packed = push_op(&mut added, Instruction::PACK_HALF_2X16, &halves);
                let unpacked = push_unpack(&mut added, packed, rng.below(2) as i32);
                store_output(&mut added, component, unpacked);
                conditions.extend([result, unpacked]);
            }
            let block_count = blocks.len();
            for node in added.operations {
                let operations = &mut blocks[rng.below(block_count)].operations;
                // Stay in front of the branch.
                let position = rng.below(operations.len().max(1));
                operations.insert(position, node);
            }

            let count = count_ops(&blocks, not_equal, StorageKind::None);
            run_rounds(&mut blocks, &mut buffers);
            folded += count - count_ops(&blocks, not_equal, StorageKind::None);

            let comparisons: LocalSet = find_comparison_defs(&blocks).collect();
            let nodes = blocks.iter().flat_map(|block| &block.operations);
            let packs: LocalSet = nodes
                .clone()
                .filter(|node| node.inst() == Some(Instruction::PACK_HALF_2X16))
                .map(|node| node.dest().unwrap().value)
                .collect();
            for op in nodes.filter_map(IrNode::as_operation) {
                let is_in = |set: &LocalSet| {
                    let is_local = op.source(0).op_type == OperandType::LocalVariable;
                    is_local && set.contains(&op.source(0).value)
                };
                let is_foldable = match op.inst {
                    Instruction::COMPARE_NOT_EQUAL => *op.source(1) == zero && is_in(&comparisons),
                    Instruction::UNPACK_HALF_2X16 => is_in(&packs),
                    _ => false,
                };
                assert!(!is_foldable, "seed {seed}: {op:?}");
            }
        }
        assert!(folded > 10_000, "only {folded} comparisons were folded");
    }
}
