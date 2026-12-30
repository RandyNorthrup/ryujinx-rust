// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Definition lookup for the index-based IR.
//!
//! The C# original reaches the node defining a local through its `AsgOp`
//! back-reference. The Rust IR has none, so the passes that trace operands
//! index the position of every definition once and look it up by local id.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ir::{BasicBlock, IrNode, Operand, OperandType, Operation, PhiNode};

/// Finds the nodes defining local variables.
pub trait DefLookup {
    /// The blocks being optimized.
    fn blocks(&self) -> &[BasicBlock];

    /// The operation whose primary destination is `operand`. Returns `None` for
    /// secondary destinations, so that two results of one operation are never
    /// mistaken for the same value.
    fn operation(&self, operand: Operand) -> Option<&Operation>;

    /// The phi node defining `operand`.
    fn phi(&self, operand: Operand) -> Option<&PhiNode>;
}

/// Definitions found by scanning all nodes on every lookup.
pub struct ScannedDefs<'a> {
    pub blocks: &'a [BasicBlock],
    pub phi_nodes: &'a [PhiNode],
}

impl DefLookup for ScannedDefs<'_> {
    fn blocks(&self) -> &[BasicBlock] {
        self.blocks
    }

    fn operation(&self, operand: Operand) -> Option<&Operation> {
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        self.blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|node| primary_def(node, operand))
    }

    fn phi(&self, operand: Operand) -> Option<&PhiNode> {
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        self.phi_nodes
            .iter()
            .find(|phi| is_local(phi.dest.as_ref(), operand.value))
    }
}

/// Definitions found through a map from local id to the
/// `(block_index, op_index)` of the defining node.
pub struct MappedDefs<'a> {
    pub blocks: &'a [BasicBlock],
    pub def_map: &'a HashMap<i32, (usize, usize)>,
}

impl MappedDefs<'_> {
    fn node(&self, operand: Operand) -> Option<&IrNode> {
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        let &(blk_idx, op_idx) = self.def_map.get(&operand.value)?;
        self.blocks[blk_idx].operations.get(op_idx)
    }
}

impl DefLookup for MappedDefs<'_> {
    fn blocks(&self) -> &[BasicBlock] {
        self.blocks
    }

    fn operation(&self, operand: Operand) -> Option<&Operation> {
        primary_def(self.node(operand)?, operand)
    }

    fn phi(&self, operand: Operand) -> Option<&PhiNode> {
        phi_def(self.node(operand)?, operand)
    }
}

/// Returns the operation of `node` if its primary destination is `operand`,
/// which must be a local.
pub fn primary_def(node: &IrNode, operand: Operand) -> Option<&Operation> {
    node.as_operation()
        .filter(|op| is_local(op.dest(), operand.value))
}

/// Returns `node` as a phi node if its destination is `operand`, which must be
/// a local.
pub fn phi_def(node: &IrNode, operand: Operand) -> Option<&PhiNode> {
    match node {
        IrNode::Phi(phi) if is_local(phi.dest.as_ref(), operand.value) => Some(phi),
        _ => None,
    }
}

fn is_local(dest: Option<&Operand>, id: i32) -> bool {
    dest.is_some_and(|d| d.op_type == OperandType::LocalVariable && d.value == id)
}

/// Map keyed by local variable id.
pub type LocalMap<V> = HashMap<i32, V, BuildHasherDefault<LocalHasher>>;

/// Set of local variable ids.
pub type LocalSet = HashSet<i32, BuildHasherDefault<LocalHasher>>;

/// Set of pairs of small integers.
pub type LocalPairSet = HashSet<(i32, i32), BuildHasherDefault<LocalHasher>>;

/// Multiplicative hasher for keys made of small integers. Local ids come from a
/// counter, so they need no protection against crafted collisions.
#[derive(Default)]
pub struct LocalHasher(u64);

impl LocalHasher {
    const fn add(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(29) ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

impl Hasher for LocalHasher {
    fn finish(&self) -> u64 {
        // The high bits are the best mixed, but the table index uses the low bits.
        self.0 ^ (self.0 >> 32)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.add(u64::from(byte));
        }
    }

    fn write_i32(&mut self, value: i32) {
        self.add(u64::from(value.unsigned_abs()));
    }

    fn write_u32(&mut self, value: u32) {
        self.add(u64::from(value));
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }
}

/// Random functions to compare the tracing helpers on.
#[cfg(test)]
pub mod random_ir {
    use super::*;
    use crate::ir::{Instruction, StorageKind};

    pub const BLOCK_COUNT: usize = 6;

    /// Number of locals that hold conditions of branches and selects.
    const CONDITION_COUNT: usize = 8;

    /// xorshift64* generator.
    pub struct Rng(u64);

    impl Rng {
        pub const fn new(seed: u64) -> Self {
            Self((seed + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        }

        pub const fn below(&mut self, limit: usize) -> usize {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % limit
        }

        pub const fn pick<T: Copy>(&mut self, items: &[T]) -> T {
            items[self.below(items.len())]
        }
    }

    /// A function with two diamonds in a row, where values depend on each other
    /// at random, including through any kind of loop.
    pub struct Graph {
        pub blocks: Vec<BasicBlock>,
        /// The locals, and some of the constant buffer words.
        pub values: Vec<Operand>,
    }

    /// Picks the operands of the instructions of a [`Graph`].
    struct Operands {
        count: usize,
        /// Locals only use those up to this many places ahead. Low values make
        /// long chains.
        reach: usize,
        /// Share of operands that are not locals, out of 24. Low values make many
        /// loops.
        leaf_share: usize,
    }

    impl Operands {
        const fn value(&self, index: usize) -> Operand {
            Operand::local(100 + (index % self.count) as i32)
        }

        /// The second destination of the operation defining a value.
        const fn secondary(&self, index: usize) -> Operand {
            Operand::local(1000 + (index % self.count) as i32)
        }

        const fn pick(&self, rng: &mut Rng, user: usize) -> Operand {
            if rng.below(24) < self.leaf_share {
                return match rng.below(8) {
                    0 => Operand::undefined(),
                    1 => Operand::constant(rng.below(3) as i32 * 4),
                    _ => {
                        // Mostly the low words of pointers.
                        let offset = rng.below(4) * 2 + rng.pick(&[0, 0, 0, 1]);
                        Operand::from_cbuf(rng.below(2) as i32, offset as i32)
                    }
                };
            }
            let index = user + 1 + rng.below(self.reach);
            if rng.below(32) == 0 {
                return self.secondary(index);
            }
            self.value(index)
        }
    }

    const fn pick_condition(rng: &mut Rng, limit: usize) -> Operand {
        Operand::local(rng.below(limit) as i32)
    }

    impl Graph {
        pub fn new(rng: &mut Rng) -> Self {
            let max_count = rng.pick(&[4, 12, 24, 90]);
            let count = 2 + rng.below(max_count);
            let operands = Operands {
                count,
                reach: rng.pick(&[1, 2, 3, count, count]),
                leaf_share: rng.pick(&[1, 2, 4, 8]),
            };

            let mut blocks: Vec<_> = (0..BLOCK_COUNT).map(BasicBlock::with_index).collect();
            for index in 0..count {
                let node = Self::value_node(rng, &operands, index);
                blocks[rng.below(BLOCK_COUNT)].operations.push(node);
            }
            for index in 0..CONDITION_COUNT {
                let op = Self::condition(rng, index);
                blocks[rng.below(BLOCK_COUNT)]
                    .operations
                    .push(IrNode::Op(op));
            }

            for (index, next, branch) in [(0, 1, 2), (3, 4, 5)] {
                let inst = rng.pick(&[Instruction::BRANCH_IF_FALSE, Instruction::BRANCH_IF_TRUE]);
                let condition = pick_condition(rng, CONDITION_COUNT);
                let op = Operation::with_dest(inst, None, vec![condition]);
                blocks[index].operations.push(IrNode::Op(op));
                blocks[index].set_next(Some(next));
                blocks[index].set_branch(Some(branch));
                blocks[next].add_predecessor(index);
                blocks[branch].add_predecessor(index);
            }
            blocks[1].set_next(Some(3));
            blocks[2].set_next(Some(3));
            blocks[3].predecessors.extend([1, 2]);

            let mut values: Vec<_> = (0..count).map(|index| operands.value(index)).collect();
            values.extend((0..2).map(|index| operands.secondary(index)));
            values.extend([0, 1].map(|offset| Operand::from_cbuf(0, offset)));
            Self { blocks, values }
        }

        fn value_node(rng: &mut Rng, operands: &Operands, index: usize) -> IrNode {
            let dest = operands.value(index);
            if rng.below(3) == 0 {
                let mut phi = PhiNode::new(dest);
                for _ in 0..=rng.below(4) {
                    phi.add_source(rng.below(BLOCK_COUNT), operands.pick(rng, index));
                }
                return IrNode::Phi(phi);
            }

            let a = operands.pick(rng, index);
            let b = operands.pick(rng, index);
            let (inst, sources) = match rng.below(24) {
                0 | 1 => (Instruction::COPY, vec![a]),
                2 | 3 => (
                    Instruction::CONDITIONAL_SELECT,
                    vec![pick_condition(rng, CONDITION_COUNT), a, b],
                ),
                4..=6 => (Instruction::SUBTRACT, vec![a, b]),
                7 => (Instruction::SHIFT_LEFT, vec![a, b]),
                8 => (Instruction::MULTIPLY, vec![a, b]),
                9 => (Instruction::BITWISE_OR, vec![a, b]),
                10 => {
                    let offset = Operand::constant(rng.below(4) as i32);
                    return IrNode::Op(Operation::with_storage(
                        Instruction::LOAD,
                        StorageKind::LocalMemory,
                        Some(dest),
                        vec![Operand::constant(0), offset],
                    ));
                }
                _ => (Instruction::ADD, vec![a, b]),
            };
            let mut op = Operation::with_dest(inst, Some(dest), sources);
            if rng.below(4) == 0 {
                op.append_dests(&[operands.secondary(index)]);
            }
            IrNode::Op(op)
        }

        /// A comparison, or a combination of the conditions before `index`.
        fn condition(rng: &mut Rng, index: usize) -> Operation {
            let (inst, sources) = if index < 2 || rng.below(3) == 0 {
                let inst = rng.pick(&[Instruction::COMPARE_EQUAL, Instruction::COMPARE_NOT_EQUAL]);
                let word = Operand::from_cbuf(2, rng.below(2) as i32);
                (inst, vec![word, Operand::constant(1)])
            } else {
                let a = pick_condition(rng, index);
                let b = pick_condition(rng, index);
                match rng.below(4) {
                    0 => (Instruction::COPY, vec![a]),
                    1 => (Instruction::LOGICAL_NOT, vec![a]),
                    2 => (Instruction::LOGICAL_AND, vec![a, b]),
                    _ => (Instruction::LOGICAL_OR, vec![a, b]),
                }
            };
            Operation::with_dest(inst, Some(Operand::local(index as i32)), sources)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::random_ir::{BLOCK_COUNT, Graph, Rng};
    use super::*;
    use crate::ir::Instruction;
    use crate::translation::optimizations::bindless_elimination;
    use crate::translation::optimizations::utils::{
        find_last_operation, find_last_operation_indexed,
    };

    /// Resolves `operand` with an index, after checking that this gives the same
    /// as scanning all blocks.
    fn resolve(blocks: &[BasicBlock], operand: Operand, block_index: usize) -> Operand {
        let phi_nodes: Vec<PhiNode> = blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|node| match node {
                IrNode::Phi(phi) => Some(phi.clone()),
                _ => None,
            })
            .collect();
        let defs = MappedDefs {
            blocks,
            def_map: &bindless_elimination::build_def_map(blocks),
        };
        let resolve_with = |recurse| {
            let indexed = find_last_operation_indexed(operand, &defs, block_index, recurse);
            let scanned = find_last_operation(operand, blocks, block_index, &phi_nodes, recurse);
            assert_eq!(indexed, scanned, "{operand:?} from block {block_index}");
            indexed
        };
        resolve_with(false);
        resolve_with(true)
    }

    fn op(inst: Instruction, dest: Operand, sources: &[Operand]) -> IrNode {
        IrNode::Op(Operation::with_dest(inst, Some(dest), sources.to_vec()))
    }

    fn phi(dest: Operand, sources: &[(usize, Operand)]) -> IrNode {
        let mut phi = PhiNode::new(dest);
        for &(block, source) in sources {
            phi.add_source(block, source);
        }
        IrNode::Phi(phi)
    }

    #[test]
    fn indexed_lookup_matches_scan_on_nested_chains() {
        let [condition, select, inner_select, copy, merged, loaded] =
            [1, 2, 3, 4, 5, 6].map(Operand::local);
        let [taken, not_taken, other] = [8, 16, 24].map(|offset| Operand::from_cbuf(2, offset));

        // Block 0 branches to block 1 if the condition is false, and else falls
        // through to block 2. Block 3 is unreachable.
        let mut blocks: Vec<_> = (0..4).map(BasicBlock::with_index).collect();
        blocks[0].operations = vec![
            op(
                Instruction::COMPARE_EQUAL,
                condition,
                &[Operand::from_cbuf(2, 0), Operand::constant(1)],
            ),
            op(
                Instruction::CONDITIONAL_SELECT,
                inner_select,
                &[condition, taken, not_taken],
            ),
            op(Instruction::COPY, copy, &[inner_select]),
            op(
                Instruction::CONDITIONAL_SELECT,
                select,
                &[condition, copy, inner_select],
            ),
            phi(merged, &[(0, select), (3, Operand::undefined())]),
            op(Instruction::ADD, loaded, &[merged, other]),
            IrNode::Op(Operation::with_dest(
                Instruction::BRANCH_IF_FALSE,
                None,
                vec![condition],
            )),
        ];
        blocks[0].set_branch(Some(1));
        blocks[0].set_next(Some(2));
        blocks[1].add_predecessor(0);
        blocks[2].add_predecessor(0);

        for operand in [select, inner_select, copy, merged] {
            assert_eq!(resolve(&blocks, operand, 1), not_taken);
            assert_eq!(resolve(&blocks, operand, 2), taken);
        }
        assert_eq!(resolve(&blocks, merged, 0), select);
        // Not a move, a constant, and a local without definition.
        for operand in [loaded, other, Operand::constant(4), Operand::local(99)] {
            assert_eq!(resolve(&blocks, operand, 2), operand);
        }
    }

    #[test]
    fn indexed_lookup_matches_scan_on_random_graphs() {
        let mut resolved = 0;
        for seed in 0..1000 {
            let graph = Graph::new(&mut Rng::new(seed));
            for &operand in &graph.values {
                for block_index in 0..BLOCK_COUNT {
                    let is_same = resolve(&graph.blocks, operand, block_index) == operand;
                    resolved += usize::from(!is_same);
                }
            }
        }
        assert!(resolved > 10_000, "only {resolved} operands were resolved");
    }
}
