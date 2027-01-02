// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Replaces constant loads that select one of many constant buffers with calls to shared
//! helper functions generated on demand by [`HelperFunctionManager`].
//!
//! Loads with a dynamic slot are emitted as one load per constant buffer, joined with
//! `ConditionalSelect` and `CompareEqual` operations. The optimizer can trace those, but
//! they read all buffers to use one of them. The helper functions search for the slot, and
//! only load from the buffer that they find.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::collections::HashSet;

use crate::gpu_accessor::GpuAccessor;
use crate::ir::{BasicBlock, Instruction, IrNode, Operand, OperandType, Operation, StorageKind};
use crate::translation::emitter_context::const_val;
use crate::translation::helper_function_manager::HelperFunctionManager;
use crate::translation::optimizations::def_index::LocalMap;
use crate::translation::resource_manager::ResourceManager;

/// Returns `true` if this pass should run.
///
/// The helper functions use dynamic vector indices, and `vector_component_select` only
/// replaces those outside of helper functions.
#[must_use]
pub fn is_enabled(gpu_accessor: &dyn GpuAccessor) -> bool {
    !gpu_accessor.query_host_has_vector_indexing_bug()
}

/// Lowers the selections between two or more constant buffers in `blocks`.
pub fn run_pass(
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    blocks: &mut [BasicBlock],
) {
    let mut locals = Locals::new(blocks);

    // The last select of a chain has its result, so that one has to be found first.
    for blk_index in (0..blocks.len()).rev() {
        for op_index in (0..blocks[blk_index].operations.len()).rev() {
            if locals.dead.contains(&(blk_index, op_index)) {
                continue;
            }
            let node = &blocks[blk_index].operations[op_index];
            let Some(load) = node
                .as_operation()
                .and_then(|op| BankLoad::find(op, blocks, &locals, resource_manager))
            else {
                continue;
            };

            let function_id =
                hfm.get_or_create_load_constant_bank_function_id(resource_manager, load.banks);
            let call = IrNode::Op(Operation::with_dest(
                Instruction::CALL,
                node.dest().copied(),
                vec![
                    const_val(function_id as i32),
                    load.slot,
                    load.vec_index,
                    load.elem_index,
                ],
            ));
            locals.add_uses(&call);
            let select = std::mem::replace(&mut blocks[blk_index].operations[op_index], call);
            locals.remove_uses(&select, blocks);
        }
    }

    if locals.dead.is_empty() {
        return;
    }
    for (blk_index, block) in blocks.iter_mut().enumerate() {
        let mut op_index = 0;
        block.operations.retain(|_| {
            let is_dead = locals.dead.contains(&(blk_index, op_index));
            op_index += 1;
            !is_dead
        });
    }
}

/// A word of the constant buffer with the index `slot`, or zero if that is none of `banks`.
struct BankLoad {
    slot: Operand,
    vec_index: Operand,
    elem_index: Operand,
    /// Bit mask of constant buffers.
    banks: u32,
}

impl BankLoad {
    /// Matches `slot == i ? c[i][vec_index][elem_index] : ...`, which ends with zero.
    fn find(
        op: &Operation,
        blocks: &[BasicBlock],
        locals: &Locals,
        resource_manager: &ResourceManager,
    ) -> Option<Self> {
        let mut load: Option<Self> = None;
        let mut select = op;
        loop {
            if select.inst != Instruction::CONDITIONAL_SELECT {
                return None;
            }
            let compare = locals.operation(blocks, select.sources[0])?;
            if compare.inst != Instruction::COMPARE_EQUAL
                || compare.sources[1].op_type != OperandType::Constant
            {
                return None;
            }
            let slot = compare.sources[0];
            let (bank, vec_index, elem_index) =
                constant_load(blocks, locals, resource_manager, select.sources[1])?;
            if compare.sources[1].value != bank {
                return None;
            }

            let load = load.get_or_insert(Self {
                slot,
                vec_index,
                elem_index,
                banks: 0,
            });
            let bit = 1u32 << bank;
            if (slot, vec_index, elem_index) != (load.slot, load.vec_index, load.elem_index)
                || load.banks & bit != 0
            {
                return None;
            }
            load.banks |= bit;

            if select.sources[2] == const_val(0) {
                break;
            }
            select = locals.operation(blocks, select.sources[2])?;
        }
        load.filter(|load| load.banks.count_ones() > 1)
    }
}

/// Returns the index of the constant buffer, the vector and the element that `value` is
/// loaded from.
fn constant_load(
    blocks: &[BasicBlock],
    locals: &Locals,
    resource_manager: &ResourceManager,
    value: Operand,
) -> Option<(i32, Operand, Operand)> {
    // Constant folding replaces loads with constant indices.
    if value.op_type == OperandType::ConstantBuffer {
        let offset = value.cbuf_offset();
        return Some((
            value.cbuf_slot(),
            const_val(offset >> 2),
            const_val(offset & 3),
        ));
    }

    let load = locals.operation(blocks, value)?;
    if load.inst != Instruction::LOAD || load.storage_kind != StorageKind::ConstantBuffer {
        return None;
    }
    let &[binding, field, vec_index, elem_index] = load.sources.as_slice() else {
        return None;
    };
    if binding.op_type != OperandType::Constant || field != const_val(0) {
        return None;
    }
    let bank = resource_manager.try_get_constant_buffer_slot(binding.value)?;
    Some((bank, vec_index, elem_index))
}

/// Uses and definitions of the locals of a function.
struct Locals {
    infos: LocalMap<LocalInfo>,
    /// `(block_index, op_index)` of the nodes that are not needed anymore.
    dead: HashSet<(usize, usize)>,
}

#[derive(Default)]
struct LocalInfo {
    uses: usize,
    /// `(block_index, op_index)` of the defining node.
    def: Option<(usize, usize)>,
}

impl Locals {
    fn new(blocks: &[BasicBlock]) -> Self {
        let mut locals = Self {
            infos: LocalMap::default(),
            dead: HashSet::new(),
        };
        for (blk_index, block) in blocks.iter().enumerate() {
            for (op_index, node) in block.operations.iter().enumerate() {
                if let Some(dest) = node.dest() {
                    if dest.op_type == OperandType::LocalVariable {
                        locals.infos.entry(dest.value).or_default().def =
                            Some((blk_index, op_index));
                    }
                }
                locals.add_uses(node);
            }
        }
        locals
    }

    /// The operation whose primary destination is `operand`.
    fn operation<'a>(&self, blocks: &'a [BasicBlock], operand: Operand) -> Option<&'a Operation> {
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        let (blk_index, op_index) = self.infos.get(&operand.value)?.def?;
        blocks[blk_index].operations[op_index].as_operation()
    }

    fn add_uses(&mut self, node: &IrNode) {
        for_each_local_source(node, |local| {
            self.infos.entry(local).or_default().uses += 1;
        });
    }

    /// Drops the uses by `select`, which was replaced, and by all selects, compares and
    /// loads that are dead without it.
    fn remove_uses(&mut self, select: &IrNode, blocks: &[BasicBlock]) {
        let mut unused = Vec::new();
        let mut remove = |node: &IrNode, unused: &mut Vec<(usize, usize)>| {
            for_each_local_source(node, |local| {
                let info = self.infos.entry(local).or_default();
                info.uses -= 1;
                if info.uses == 0 {
                    unused.extend(info.def);
                }
            });
        };

        remove(select, &mut unused);
        while let Some((blk_index, op_index)) = unused.pop() {
            let node = &blocks[blk_index].operations[op_index];
            if is_part_of_selection(node) {
                self.dead.insert((blk_index, op_index));
                remove(node, &mut unused);
            }
        }
    }
}

/// Calls `f` with the id of every local variable among the sources of `node`.
fn for_each_local_source(node: &IrNode, mut f: impl FnMut(i32)) {
    let mut visit = |src: &Operand| {
        if src.op_type == OperandType::LocalVariable {
            f(src.value);
        }
    };
    if let IrNode::Phi(phi) = node {
        (0..phi.sources_count()).for_each(|index| visit(phi.source(index)));
    } else if let Some(op) = node.as_operation() {
        op.sources.iter().for_each(visit);
    }
}

/// Returns `true` for the instructions that [`BankLoad::find`] matches, which have no side
/// effects.
fn is_part_of_selection(node: &IrNode) -> bool {
    node.as_operation().is_some_and(|op| match op.inst {
        Instruction::CONDITIONAL_SELECT | Instruction::COMPARE_EQUAL => true,
        Instruction::LOAD => op.storage_kind == StorageKind::ConstantBuffer,
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::enums::ShaderStage;
    use crate::gpu_accessor::NullGpuAccessor;
    use crate::instructions::inst_emit_memory::emit_load_constant_banks;
    use crate::ir::IrFunction;
    use crate::ir::interpreter::{Values, run_function, run_with_memory};
    use crate::translation::emitter_context::{EmitterContext, cbuf};

    /// Ten constant buffers, with gaps between them.
    const BANKS: u32 = 0b1000_0010_0000_0111_0000_0101_0000_1110;

    const SLOT: Operand = Operand::argument(0);
    const OFFSET: Operand = Operand::argument(1);

    fn new_context() -> EmitterContext {
        let mut context = EmitterContext::new();
        let (stage, accessor) = (ShaderStage::Compute, Arc::new(NullGpuAccessor));
        context.set_resource_manager(ResourceManager::new(stage, accessor, None));
        context
    }

    fn operations(context: &EmitterContext) -> Vec<IrNode> {
        context
            .operations_slice(0..context.operations_count())
            .to_vec()
    }

    /// Runs the pass on the code of `context`, and returns it with the helper functions.
    fn lower(mut context: EmitterContext) -> (Vec<IrNode>, Vec<IrFunction>) {
        let mut block = BasicBlock::new();
        block.operations = operations(&context);
        let mut hfm = HelperFunctionManager::new(Vec::new(), ShaderStage::Compute);
        let blocks = std::slice::from_mut(&mut block);
        run_pass(&mut hfm, context.resource_manager_mut(), blocks);
        (block.operations, hfm.into_function_list())
    }

    fn count(code: &[IrNode], inst: Instruction) -> usize {
        code.iter().filter(|node| node.inst() == Some(inst)).count()
    }

    /// The word of a constant buffer, which depends on all indices.
    fn word(src: &[u32]) -> u32 {
        let &[binding, 0, vec_index, elem_index] = src else {
            panic!("{src:?}");
        };
        0x8000_0000 | (binding << 16) | (vec_index << 4) | elem_index
    }

    /// Runs `code`, and returns the values and the number of executed loads.
    fn run(code: &[IrNode], functions: &[IrFunction], mut values: Values) -> (Values, usize) {
        let mut loads = 0;
        let mut load = |op: &Operation, src: &[u32]| {
            assert_eq!(op.inst, Instruction::LOAD);
            loads += 1;
            word(src)
        };
        run_with_memory(code, &mut values, &mut |op, src| {
            if op.inst == Instruction::CALL {
                let function = &functions[src[0] as usize];
                run_function(function, &src[1..], &mut load).expect("return value")
            } else {
                load(op, src)
            }
        });
        (values, loads)
    }

    #[test]
    fn dynamic_slots_only_load_from_the_selected_buffer() {
        let mut context = new_context();
        let result = emit_load_constant_banks(&mut context, SLOT, OFFSET, Some(BANKS));
        let bindings: Vec<u32> = (0..32)
            .map(|slot| {
                let resource_manager = context.resource_manager_mut();
                resource_manager.get_constant_buffer_binding(slot) as u32
            })
            .collect();
        let original = operations(&context);
        assert_eq!(count(&original, Instruction::LOAD), 10);

        let (code, functions) = lower(context);
        for inst in [
            Instruction::LOAD,
            Instruction::COMPARE_EQUAL,
            Instruction::CONDITIONAL_SELECT,
        ] {
            assert_eq!(count(&code, inst), 0);
        }
        assert_eq!(count(&code, Instruction::CALL), 1);
        assert_eq!(functions.len(), 1);

        for slot in (0..34).chain([u32::MAX, 1 << 31, (1 << 31) | 3]) {
            let offset = slot.wrapping_mul(7) & 0xff;
            let is_used = slot < 32 && BANKS & (1 << slot) != 0;
            let expected = if is_used {
                word(&[bindings[slot as usize], 0, offset >> 2, offset & 3])
            } else {
                0
            };
            let inputs = Values::from([(SLOT, slot), (OFFSET, offset)]);
            let (values, loads) = run(&original, &[], inputs.clone());
            assert_eq!((values[&result], loads), (expected, 10), "slot {slot:#x}");
            let (values, loads) = run(&code, &functions, inputs);
            let expected = (expected, usize::from(is_used));
            assert_eq!((values[&result], loads), expected, "slot {slot:#x}");
        }
    }

    #[test]
    fn loads_from_the_same_buffers_share_a_function() {
        let mut context = new_context();
        let next = context.i_add(OFFSET, const_val(1));
        let results = [
            emit_load_constant_banks(&mut context, SLOT, OFFSET, Some(BANKS)),
            emit_load_constant_banks(&mut context, SLOT, next, Some(BANKS)),
            emit_load_constant_banks(&mut context, next, OFFSET, Some(BANKS)),
            emit_load_constant_banks(&mut context, SLOT, OFFSET, Some(BANKS >> 1)),
        ];
        let original = operations(&context);
        let (code, functions) = lower(context);
        assert_eq!(count(&code, Instruction::CALL), 4);
        assert_eq!(functions.len(), 2);

        let inputs = Values::from([(SLOT, 2), (OFFSET, 7)]);
        let (expected, _) = run(&original, &[], inputs.clone());
        let (values, _) = run(&code, &functions, inputs);
        for result in results {
            assert_eq!(values[&result], expected[&result]);
        }
    }

    /// Selects between constant buffer operands, which constant folding and copy
    /// propagation make of loads at a constant offset.
    fn select_folded(context: &mut EmitterContext, loads: &[(i32, Operand)], default: i32) {
        let mut value = const_val(default);
        for &(slot, load) in loads {
            let is_current = context.i_compare_equal(SLOT, const_val(slot));
            value = context.conditional_select(is_current, load, value);
        }
    }

    #[test]
    fn folded_loads_are_replaced() {
        let mut context = new_context();
        let loads = [1, 4, 9].map(|slot| (slot, cbuf(slot, 0x46)));
        select_folded(&mut context, &loads, 0);
        let (code, functions) = lower(context);
        assert_eq!(functions.len(), 1);
        let [IrNode::Op(call)] = code.as_slice() else {
            panic!("{code:?}");
        };
        assert_eq!(call.inst, Instruction::CALL);
        let arguments = [const_val(0), SLOT, const_val(0x11), const_val(2)];
        assert_eq!(call.sources, arguments);
    }

    #[test]
    fn other_uses_keep_their_part_of_the_selection() {
        let mut context = new_context();
        emit_load_constant_banks(&mut context, SLOT, OFFSET, Some(0b1110));
        let code = operations(&context);
        let first = |inst| {
            let mut nodes = code.iter().filter(|node| node.inst() == Some(inst));
            nodes.next().and_then(|node| node.dest().copied()).unwrap()
        };
        let load = first(Instruction::LOAD);
        let compare = first(Instruction::COMPARE_EQUAL);
        let sum = context.i_add(load, compare);

        let original = operations(&context);
        let (code, functions) = lower(context);
        assert_eq!(count(&code, Instruction::LOAD), 1);
        assert_eq!(count(&code, Instruction::COMPARE_EQUAL), 1);
        assert_eq!(count(&code, Instruction::CONDITIONAL_SELECT), 0);
        let inputs = Values::from([(SLOT, 1), (OFFSET, 9)]);
        let (expected, _) = run(&original, &[], inputs.clone());
        let (values, _) = run(&code, &functions, inputs);
        assert_eq!(values[&sum], expected[&sum]);
    }

    #[test]
    fn other_selections_are_not_replaced() {
        let word = 0x46;
        for (loads, default) in [
            // Nothing to choose from.
            (vec![(3, cbuf(3, word))], 0),
            // Another word.
            (vec![(1, cbuf(1, word)), (2, cbuf(2, word + 1))], 0),
            // Another constant buffer than the one of the slot.
            (vec![(1, cbuf(1, word)), (2, cbuf(3, word))], 0),
            // Another result for the other slots.
            (vec![(1, cbuf(1, word)), (2, cbuf(2, word))], 5),
        ] {
            let mut context = new_context();
            select_folded(&mut context, &loads, default);
            let (code, functions) = lower(context);
            assert_eq!(code.len(), 2 * loads.len());
            assert!(functions.is_empty());
        }
    }
}
