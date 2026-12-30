// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bindless texture handles that are constant for a whole draw or dispatch.
//!
//! Some games compute a bindless handle from constant buffers, and optionally
//! from a table in a read-only storage buffer, without anything that varies
//! between invocations. The value of such a handle can be worked out before the
//! draw, so the shader only needs one regular texture binding rather than an
//! array with everything that is in the texture pool.
//!
//! [`HandleExpr::extract`] recognises those handles in the IR and records how
//! they are computed. The GPU emulation then calls [`HandleExpr::evaluate`] for
//! each draw, which gives the packed handle the shader would have computed.

use std::collections::HashMap;

use crate::gpu_accessor::GpuAccessor;
use crate::ir::{
    BasicBlock, Instruction, IrNode, Operand, OperandType, Operation, StorageKind, ir_consts,
};
use crate::translation::resource_manager::ResourceManager;

/// Maximum number of nodes in one expression. Constants do not need a node.
pub const MAX_NODES: usize = 32;

/// Number of constant buffer slots that guests can bind buffers to. Slots above
/// are not backed by guest memory (such as the Ampere root table).
const GUEST_CBUF_SLOTS: i32 = 18;

/// How far definitions are followed. A valid expression can only be deeper than
/// [`MAX_NODES`] because of copies.
const MAX_DEPTH: usize = MAX_NODES * 2;

/// Most operands that a node can have.
const MAX_ARGS: usize = 4;

/// Bit of the serialized operator word that is set if argument 0 is a node. The
/// bits for the other arguments follow.
const ARG_KIND_SHIFT: u32 = 8;

/// Operand of a [`HandleNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandleArg {
    /// A constant.
    Const(i32),
    /// The value of an earlier node of the expression.
    Node(u8),
}

/// Operators on 32-bit integers.
///
/// Comparisons give the IR booleans, which are all ones for true. The bitwise
/// operators thus also work as logical operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HandleOp {
    /// `a + b`, wrapping.
    Add = 0,
    /// `a - b`, wrapping.
    Sub = 1,
    /// `a * b`, wrapping.
    Mul = 2,
    /// `-a`, wrapping.
    Neg = 3,
    /// `a << b`.
    Shl = 4,
    /// Logical `a >> b`.
    ShrU32 = 5,
    /// Arithmetic `a >> b`.
    ShrS32 = 6,
    /// `a & b`.
    And = 7,
    /// `a | b`.
    Or = 8,
    /// `a ^ b`.
    Xor = 9,
    /// `!a`.
    Not = 10,
    /// `c` zero-extended bits of `a` from bit `b`.
    BitfieldExtractU32 = 11,
    /// `c` sign-extended bits of `a` from bit `b`.
    BitfieldExtractS32 = 12,
    /// `a` with the `d` bits from bit `c` replaced by the low bits of `b`.
    BitfieldInsert = 13,
    /// Signed minimum.
    MinS32 = 14,
    /// Unsigned minimum.
    MinU32 = 15,
    /// Signed maximum.
    MaxS32 = 16,
    /// Unsigned maximum.
    MaxU32 = 17,
    /// `a == b`.
    Eq = 18,
    /// `a != b`.
    Ne = 19,
    /// Unsigned `a < b`.
    ULt = 20,
    /// Unsigned `a <= b`.
    ULe = 21,
    /// Unsigned `a > b`.
    UGt = 22,
    /// Unsigned `a >= b`.
    UGe = 23,
    /// Signed `a < b`.
    SLt = 24,
    /// Signed `a <= b`.
    SLe = 25,
    /// Signed `a > b`.
    SGt = 26,
    /// Signed `a >= b`.
    SGe = 27,
    /// `b` if `a` is not zero, `c` otherwise.
    Select = 28,
}

impl HandleOp {
    /// All operators, by their serialized value.
    const ALL: [Self; 29] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Neg,
        Self::Shl,
        Self::ShrU32,
        Self::ShrS32,
        Self::And,
        Self::Or,
        Self::Xor,
        Self::Not,
        Self::BitfieldExtractU32,
        Self::BitfieldExtractS32,
        Self::BitfieldInsert,
        Self::MinS32,
        Self::MinU32,
        Self::MaxS32,
        Self::MaxU32,
        Self::Eq,
        Self::Ne,
        Self::ULt,
        Self::ULe,
        Self::UGt,
        Self::UGe,
        Self::SLt,
        Self::SLe,
        Self::SGt,
        Self::SGe,
        Self::Select,
    ];

    /// Number of operands.
    const fn arity(self) -> usize {
        match self {
            Self::Neg | Self::Not => 1,
            Self::BitfieldExtractU32 | Self::BitfieldExtractS32 | Self::Select => 3,
            Self::BitfieldInsert => 4,
            _ => 2,
        }
    }

    /// The operator for an IR instruction.
    ///
    /// The whole instruction has to match, as the same opcode with one of the
    /// floating-point flags is a different operation.
    const fn from_instruction(inst: Instruction) -> Option<Self> {
        Some(match inst {
            Instruction::ADD => Self::Add,
            Instruction::SUBTRACT => Self::Sub,
            Instruction::MULTIPLY => Self::Mul,
            Instruction::NEGATE => Self::Neg,
            Instruction::SHIFT_LEFT => Self::Shl,
            Instruction::SHIFT_RIGHT_U32 => Self::ShrU32,
            Instruction::SHIFT_RIGHT_S32 => Self::ShrS32,
            Instruction::BITWISE_AND => Self::And,
            Instruction::BITWISE_OR => Self::Or,
            Instruction::BITWISE_EXCLUSIVE_OR => Self::Xor,
            Instruction::BITWISE_NOT => Self::Not,
            Instruction::BITFIELD_EXTRACT_U32 => Self::BitfieldExtractU32,
            Instruction::BITFIELD_EXTRACT_S32 => Self::BitfieldExtractS32,
            Instruction::BITFIELD_INSERT => Self::BitfieldInsert,
            Instruction::MINIMUM => Self::MinS32,
            Instruction::MINIMUM_U32 => Self::MinU32,
            Instruction::MAXIMUM => Self::MaxS32,
            Instruction::MAXIMUM_U32 => Self::MaxU32,
            Instruction::COMPARE_EQUAL => Self::Eq,
            Instruction::COMPARE_NOT_EQUAL => Self::Ne,
            Instruction::COMPARE_LESS_U32 => Self::ULt,
            Instruction::COMPARE_LESS_OR_EQUAL_U32 => Self::ULe,
            Instruction::COMPARE_GREATER_U32 => Self::UGt,
            Instruction::COMPARE_GREATER_OR_EQUAL_U32 => Self::UGe,
            Instruction::COMPARE_LESS => Self::SLt,
            Instruction::COMPARE_LESS_OR_EQUAL => Self::SLe,
            Instruction::COMPARE_GREATER => Self::SGt,
            Instruction::COMPARE_GREATER_OR_EQUAL => Self::SGe,
            Instruction::CONDITIONAL_SELECT => Self::Select,
            _ => return None,
        })
    }

    /// Applies the operator. Arguments past its arity are ignored.
    ///
    /// Shift counts wrap like they do for constant folding, and bit fields that
    /// go past bit 31 are cut off there.
    const fn apply(self, [a, b, c, d]: [i32; MAX_ARGS]) -> i32 {
        let (ua, ub) = (a as u32, b as u32);
        match self {
            Self::Add => a.wrapping_add(b),
            Self::Sub => a.wrapping_sub(b),
            Self::Mul => a.wrapping_mul(b),
            Self::Neg => a.wrapping_neg(),
            Self::Shl => a.wrapping_shl(ub),
            Self::ShrU32 => ua.wrapping_shr(ub) as i32,
            Self::ShrS32 => a.wrapping_shr(ub),
            Self::And => a & b,
            Self::Or => a | b,
            Self::Xor => a ^ b,
            Self::Not => !a,
            Self::BitfieldExtractU32 => (shift_right(ua, ub) & low_bits(c as u32)) as i32,
            Self::BitfieldExtractS32 => {
                let bits = c as u32;
                let value = shift_right(ua, ub) & low_bits(bits);
                if bits == 0 || bits >= u32::BITS {
                    value as i32
                } else {
                    let unused = u32::BITS - bits;
                    ((value << unused) as i32) >> unused
                }
            }
            Self::BitfieldInsert => {
                let offset = c as u32;
                if offset >= u32::BITS {
                    return a;
                }
                let mask = low_bits(d as u32) << offset;
                ((ua & !mask) | ((ub << offset) & mask)) as i32
            }
            Self::MinS32 => {
                if a < b {
                    a
                } else {
                    b
                }
            }
            Self::MinU32 => {
                if ua < ub {
                    a
                } else {
                    b
                }
            }
            Self::MaxS32 => {
                if a > b {
                    a
                } else {
                    b
                }
            }
            Self::MaxU32 => {
                if ua > ub {
                    a
                } else {
                    b
                }
            }
            Self::Eq => ir_bool(a == b),
            Self::Ne => ir_bool(a != b),
            Self::ULt => ir_bool(ua < ub),
            Self::ULe => ir_bool(ua <= ub),
            Self::UGt => ir_bool(ua > ub),
            Self::UGe => ir_bool(ua >= ub),
            Self::SLt => ir_bool(a < b),
            Self::SLe => ir_bool(a <= b),
            Self::SGt => ir_bool(a > b),
            Self::SGe => ir_bool(a >= b),
            Self::Select => {
                if a == ir_consts::FALSE {
                    c
                } else {
                    b
                }
            }
        }
    }
}

/// The IR representation of a boolean.
const fn ir_bool(value: bool) -> i32 {
    if value {
        ir_consts::TRUE
    } else {
        ir_consts::FALSE
    }
}

/// `value >> count`, or 0 if everything is shifted out.
const fn shift_right(value: u32, count: u32) -> u32 {
    if count >= u32::BITS {
        0
    } else {
        value >> count
    }
}

/// A mask with the lowest `count` bits set.
const fn low_bits(count: u32) -> u32 {
    if count >= u32::BITS {
        u32::MAX
    } else {
        (1 << count) - 1
    }
}

/// A storage buffer that an expression reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HandleStorage {
    /// Constant buffer slot of the storage buffer descriptor.
    pub cbuf_slot: u8,
    /// Word offset of the storage buffer descriptor in the constant buffer.
    pub cbuf_offset: u16,
    /// Bits of the buffer address that are part of the base address that offsets
    /// are relative to. Shaders for storage buffers that are not aligned enough for
    /// the host use the address rounded down.
    pub base_mask: i32,
}

/// One step of a [`HandleExpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandleNode {
    /// A word of a constant buffer.
    Cbuf {
        /// Constant buffer slot.
        slot: u8,
        /// Word offset in the constant buffer.
        offset: u16,
    },
    /// A word of a storage buffer that the shader does not write to.
    Storage {
        /// The storage buffer.
        buffer: HandleStorage,
        /// Offset of the word, in words.
        word_offset: HandleArg,
    },
    /// An operator applied to constants or earlier nodes.
    Op {
        /// The operator.
        op: HandleOp,
        /// Its operands. Unused ones are zero constants.
        args: [HandleArg; MAX_ARGS],
    },
}

/// Serialized operator values for the nodes that are not a [`HandleOp`].
const TAG_CBUF: u32 = 0x80;
const TAG_STORAGE: u32 = 0x81;

/// Provides the memory that expressions read.
pub trait HandleExprMemory {
    /// Reads a word of a constant buffer, or 0 if there is nothing there.
    fn read_cbuf(&mut self, slot: u8, word_offset: u16) -> i32;

    /// Reads a word of a storage buffer, or 0 if that is out of bounds or unmapped.
    fn read_storage(&mut self, buffer: HandleStorage, word_offset: u32) -> i32;
}

/// How a handle that is constant for the whole draw is computed.
///
/// The nodes only refer to earlier ones, and the last one gives the packed handle.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HandleExpr {
    nodes: Vec<HandleNode>,
}

impl HandleExpr {
    /// Creates an expression from its nodes.
    ///
    /// Returns `None` if it is empty, has more than [`MAX_NODES`] nodes, or if there
    /// are nodes that refer to themselves or later ones.
    #[must_use]
    pub fn new(nodes: Vec<HandleNode>) -> Option<Self> {
        if nodes.is_empty() || nodes.len() > MAX_NODES {
            return None;
        }
        for (index, node) in nodes.iter().enumerate() {
            let is_valid =
                |arg: &HandleArg| !matches!(arg, HandleArg::Node(n) if usize::from(*n) >= index);
            let valid = match node {
                HandleNode::Cbuf { slot, .. } => i32::from(*slot) < GUEST_CBUF_SLOTS,
                HandleNode::Storage {
                    buffer,
                    word_offset,
                } => i32::from(buffer.cbuf_slot) < GUEST_CBUF_SLOTS && is_valid(word_offset),
                HandleNode::Op { args, .. } => args.iter().all(is_valid),
            };
            if !valid {
                return None;
            }
        }
        Some(Self { nodes })
    }

    /// The nodes of the expression.
    #[must_use]
    pub fn nodes(&self) -> &[HandleNode] {
        &self.nodes
    }

    /// Slots of the constant buffers that are needed to evaluate the expression.
    pub fn cbuf_slots(&self) -> impl Iterator<Item = u8> + '_ {
        self.nodes.iter().filter_map(|node| match node {
            HandleNode::Cbuf { slot, .. } => Some(*slot),
            HandleNode::Storage { buffer, .. } => Some(buffer.cbuf_slot),
            HandleNode::Op { .. } => None,
        })
    }

    /// Finds out how `handle` is computed.
    ///
    /// Returns `None` if it might not be the same for all invocations of a draw, or
    /// if it can't be known before the draw. This only allows constant buffers with
    /// constant offsets, storage buffers that the shader does not write to, and integer
    /// operations on those. Everything else is rejected, including phis, shader inputs,
    /// arguments and results of calls, and the results of texture, image and atomic
    /// operations.
    #[must_use]
    pub fn extract<S: std::hash::BuildHasher>(
        handle: Operand,
        blocks: &[BasicBlock],
        def_map: &HashMap<i32, (usize, usize), S>,
        resource_manager: &ResourceManager,
        gpu_accessor: &dyn GpuAccessor,
    ) -> Option<Self> {
        let mut extractor = Extractor {
            blocks,
            def_map,
            resource_manager,
            gpu_accessor,
            nodes: Vec::new(),
            values: HashMap::new(),
        };
        // A constant is not a handle that anything was bound for.
        let HandleArg::Node(root) = extractor.operand(handle, 0)? else {
            return None;
        };
        // Operands are added first, and nothing is added after the handle itself.
        debug_assert_eq!(usize::from(root) + 1, extractor.nodes.len());
        Self::new(extractor.nodes)
    }

    /// Computes the packed handle.
    #[must_use]
    pub fn evaluate(&self, memory: &mut impl HandleExprMemory) -> i32 {
        let mut values = [0; MAX_NODES];
        let mut result = 0;
        for (index, node) in self.nodes.iter().enumerate() {
            let value = |arg: HandleArg| match arg {
                HandleArg::Const(value) => value,
                HandleArg::Node(node) => values[usize::from(node)],
            };
            result = match *node {
                HandleNode::Cbuf { slot, offset } => memory.read_cbuf(slot, offset),
                HandleNode::Storage {
                    buffer,
                    word_offset,
                } => memory.read_storage(buffer, value(word_offset) as u32),
                HandleNode::Op { op, args } => op.apply(args.map(value)),
            };
            values[index] = result;
        }
        result
    }

    /// Serializes the expression, for [`Self::from_words`].
    #[must_use]
    pub fn to_words(&self) -> Vec<u32> {
        let mut words = Vec::with_capacity(self.nodes.len() * 3);
        for node in &self.nodes {
            match node {
                HandleNode::Cbuf { slot, offset } => {
                    words.extend([TAG_CBUF, pack_cbuf_word(*slot, *offset)]);
                }
                HandleNode::Storage {
                    buffer,
                    word_offset,
                } => {
                    let start = words.len();
                    words.extend([
                        TAG_STORAGE,
                        pack_cbuf_word(buffer.cbuf_slot, buffer.cbuf_offset),
                        buffer.base_mask as u32,
                    ]);
                    push_args(&mut words, start, &[*word_offset]);
                }
                HandleNode::Op { op, args } => {
                    let start = words.len();
                    words.push(*op as u32);
                    push_args(&mut words, start, &args[..op.arity()]);
                }
            }
        }
        words
    }

    /// Restores an expression that was serialized with [`Self::to_words`].
    ///
    /// Returns `None` if `words` is not a valid expression.
    #[must_use]
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let mut nodes = Vec::new();
        let mut words = words.iter().copied();
        while let Some(head) = words.next() {
            if nodes.len() == MAX_NODES {
                return None;
            }
            let kinds = head >> ARG_KIND_SHIFT;
            let read_args = |count: usize, words: &mut dyn Iterator<Item = u32>| {
                if kinds >> count != 0 {
                    return None;
                }
                let mut args = [HandleArg::Const(0); MAX_ARGS];
                for (index, arg) in args.iter_mut().take(count).enumerate() {
                    let word = words.next()?;
                    *arg = if kinds & (1 << index) == 0 {
                        HandleArg::Const(word as i32)
                    } else {
                        HandleArg::Node(u8::try_from(word).ok()?)
                    };
                }
                Some(args)
            };
            nodes.push(match head & ((1 << ARG_KIND_SHIFT) - 1) {
                TAG_CBUF => {
                    let (slot, offset) = unpack_cbuf_word(words.next()?)?;
                    read_args(0, &mut words)?;
                    HandleNode::Cbuf { slot, offset }
                }
                TAG_STORAGE => {
                    let (cbuf_slot, cbuf_offset) = unpack_cbuf_word(words.next()?)?;
                    let base_mask = words.next()? as i32;
                    HandleNode::Storage {
                        buffer: HandleStorage {
                            cbuf_slot,
                            cbuf_offset,
                            base_mask,
                        },
                        word_offset: read_args(1, &mut words)?[0],
                    }
                }
                op => {
                    let op = *HandleOp::ALL.get(op as usize)?;
                    HandleNode::Op {
                        op,
                        args: read_args(op.arity(), &mut words)?,
                    }
                }
            });
        }
        Self::new(nodes)
    }
}

/// Appends `args`, and records which of them are nodes in the word at `start`.
fn push_args(words: &mut Vec<u32>, start: usize, args: &[HandleArg]) {
    for (index, arg) in args.iter().enumerate() {
        let word = match arg {
            HandleArg::Const(value) => *value as u32,
            HandleArg::Node(node) => {
                words[start] |= 1 << (ARG_KIND_SHIFT + index as u32);
                u32::from(*node)
            }
        };
        words.push(word);
    }
}

const fn pack_cbuf_word(slot: u8, offset: u16) -> u32 {
    (slot as u32) << 16 | offset as u32
}

fn unpack_cbuf_word(word: u32) -> Option<(u8, u16)> {
    Some((u8::try_from(word >> 16).ok()?, word as u16))
}

/// State of [`HandleExpr::extract`].
struct Extractor<'a, S> {
    blocks: &'a [BasicBlock],
    def_map: &'a HashMap<i32, (usize, usize), S>,
    resource_manager: &'a ResourceManager,
    gpu_accessor: &'a dyn GpuAccessor,
    nodes: Vec<HandleNode>,
    /// Values of the locals that were visited.
    values: HashMap<i32, HandleArg>,
}

impl<S: std::hash::BuildHasher> Extractor<'_, S> {
    /// Adds the nodes that are needed for `operand`.
    fn operand(&mut self, operand: Operand, depth: usize) -> Option<HandleArg> {
        match operand.op_type {
            OperandType::Constant => Some(HandleArg::Const(operand.value)),
            OperandType::ConstantBuffer => {
                let (slot, offset) = cbuf_word(operand.cbuf_slot(), operand.cbuf_offset())?;
                self.add(HandleNode::Cbuf { slot, offset })
            }
            OperandType::LocalVariable => {
                if let Some(value) = self.values.get(&operand.value) {
                    return Some(*value);
                }
                if depth >= MAX_DEPTH {
                    return None;
                }
                let &(block, index) = self.def_map.get(&operand.value)?;
                let IrNode::Op(operation) = &self.blocks[block].operations[index] else {
                    return None;
                };
                let value = self.operation(operation, depth + 1)?;
                self.values.insert(operand.value, value);
                Some(value)
            }
            OperandType::Argument
            | OperandType::Label
            | OperandType::Register
            | OperandType::Undefined => None,
        }
    }

    /// Adds the nodes for the only result of `operation`.
    fn operation(&mut self, operation: &Operation, depth: usize) -> Option<HandleArg> {
        if operation.dests.len() != 1 {
            return None;
        }
        match operation.inst {
            Instruction::COPY if operation.sources_count() == 1 => {
                self.operand(*operation.source(0), depth)
            }
            Instruction::LOAD if operation.storage_kind == StorageKind::StorageBuffer => {
                self.storage_load(operation, depth)
            }
            inst => {
                let op = HandleOp::from_instruction(inst)?;
                if operation.sources_count() != op.arity() {
                    return None;
                }
                let mut args = [HandleArg::Const(0); MAX_ARGS];
                for (index, arg) in args.iter_mut().take(op.arity()).enumerate() {
                    *arg = self.operand(*operation.source(index), depth)?;
                }
                self.add(HandleNode::Op { op, args })
            }
        }
    }

    /// Adds the nodes for a load of a word from a storage buffer.
    fn storage_load(&mut self, operation: &Operation, depth: usize) -> Option<HandleArg> {
        let [binding, field, word_offset] = operation.sources[..] else {
            return None;
        };
        if binding.op_type != OperandType::Constant || field != Operand::constant(0) {
            return None;
        }
        let (slot, offset) = self
            .resource_manager
            .try_get_read_only_storage_buffer_source(binding.value)?;
        let (cbuf_slot, cbuf_offset) = cbuf_word(slot, offset)?;
        let word_offset = self.operand(word_offset, depth)?;
        // Has to match how the offset was computed for the storage buffer access.
        let base_mask = if self.gpu_accessor.query_has_unaligned_storage_buffer() {
            -self
                .gpu_accessor
                .query_host_storage_buffer_offset_alignment()
        } else {
            -1
        };
        self.add(HandleNode::Storage {
            buffer: HandleStorage {
                cbuf_slot,
                cbuf_offset,
                base_mask,
            },
            word_offset,
        })
    }

    /// Adds a node, unless there is an equal one already.
    fn add(&mut self, node: HandleNode) -> Option<HandleArg> {
        let index = match self.nodes.iter().position(|n| *n == node) {
            Some(index) => index,
            None if self.nodes.len() == MAX_NODES => return None,
            None => {
                self.nodes.push(node);
                self.nodes.len() - 1
            }
        };
        Some(HandleArg::Node(index as u8))
    }
}

/// Checks that a constant buffer word is in guest memory, and that a node can hold it.
fn cbuf_word(slot: i32, word_offset: i32) -> Option<(u8, u16)> {
    if !(0..GUEST_CBUF_SLOTS).contains(&slot) {
        return None;
    }
    Some((u8::try_from(slot).ok()?, u16::try_from(word_offset).ok()?))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI32, Ordering};

    use super::*;
    use crate::descriptors::{SetBindingPair, TextureDescriptor};
    use crate::enums::{
        OutputTopology, SamplerType, ShaderStage, TextureFormat, TextureHandleType,
    };
    use crate::ir::{IoVariable, PhiNode, TextureFlags, TextureOperation};
    use crate::texture_handle::unpack_offsets;
    use crate::translation::emitter_context::local;
    use crate::translation::feature_flags::FeatureFlags;
    use crate::translation::helper_function_manager::HelperFunctionManager;
    use crate::translation::optimizations::{bindless_elimination, optimizer};
    use crate::translation::shader_definitions::ShaderDefinitions;
    use crate::translation::target::{TargetApi, TargetLanguage};
    use crate::translation::transform_context::TransformContext;

    /// Word offset of the descriptor of the table with handles in `c0`.
    const TABLE: i32 = 0x148;

    /// Counts the bindings and the textures that are registered for specialization.
    #[derive(Default)]
    struct TestGpuAccessor {
        next_binding: AtomicI32,
        registered: AtomicI32,
        unaligned: bool,
    }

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
            SetBindingPair::new(1, index + 0x10)
        }

        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(2, self.next_binding.fetch_add(1, Ordering::Relaxed))
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            64
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            0
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            64
        }

        fn query_has_unaligned_storage_buffer(&self) -> bool {
            self.unaligned
        }

        fn register_texture(&self, _handle: i32, _cbuf_slot: i32) {
            self.registered.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The code of a shader with a single block.
    #[derive(Default)]
    struct Code(Vec<IrNode>);

    impl Code {
        fn op(&mut self, inst: Instruction, sources: &[Operand]) -> Operand {
            self.load(inst, StorageKind::None, sources)
        }

        fn load(&mut self, inst: Instruction, kind: StorageKind, sources: &[Operand]) -> Operand {
            let dest = local();
            self.0.push(IrNode::Op(Operation::with_storage(
                inst,
                kind,
                Some(dest),
                sources.to_vec(),
            )));
            dest
        }

        /// Loads a word that is `offset` bytes into the table, like guests do.
        fn load_table(&mut self, offset: Operand) -> Operand {
            let low = self.op(Instruction::ADD, &[cbuf(0, TABLE), offset]);
            let sources = [low, cbuf(0, TABLE + 1)];
            self.load(Instruction::LOAD, StorageKind::GlobalMemory, &sources)
        }

        /// Samples with a bindless handle, and writes the result to an output.
        fn sample(&mut self, handle: Operand, ty: SamplerType) {
            let dest = local();
            let zero = Operand::constant(0);
            self.0
                .push(IrNode::TextureOp(Box::new(TextureOperation::new(
                    Instruction::TEXTURE_SAMPLE,
                    ty,
                    TextureFormat::Unknown,
                    TextureFlags::BINDLESS,
                    0,
                    0,
                    1,
                    vec![dest],
                    vec![handle, zero, zero, zero],
                ))));
            let variable = Operand::constant(IoVariable::FragmentOutputColor as i32);
            self.0.push(IrNode::Op(Operation::with_storage(
                Instruction::STORE,
                StorageKind::Output,
                None,
                vec![variable, zero, zero, dest],
            )));
        }

        /// The offset of an entry of the table that Nintendo Switch Sports looks up
        /// materials with. The two shapes only differ in how the size is clamped.
        fn sports_offset(&mut self, material: Operand, clamp_with_max: bool) -> Operand {
            let c = Operand::constant;
            let size = cbuf(0, TABLE + 2);
            let kind = self.op(
                Instruction::BITWISE_AND,
                &[material, c(0xc000_0000_u32 as i32)],
            );
            let is_other = self.op(
                Instruction::COMPARE_NOT_EQUAL,
                &[kind, c(0x8000_0000_u32 as i32)],
            );
            let is_indexed = self.op(Instruction::BITWISE_NOT, &[is_other]);
            let index = self.op(Instruction::BITWISE_AND, &[material, c(0xf_ffff)]);
            let index = self.op(Instruction::ADD, &[index, cbuf(5, 0x7c)]);
            let index = self.op(Instruction::CONDITIONAL_SELECT, &[is_indexed, index, c(0)]);
            let is_negative = self.op(Instruction::COMPARE_LESS, &[index, c(0)]);
            let size = if clamp_with_max {
                self.op(Instruction::MAXIMUM, &[c(0), size])
            } else {
                let is_positive = self.op(Instruction::COMPARE_LESS, &[c(0), size]);
                let is_empty = self.op(Instruction::BITWISE_NOT, &[is_positive]);
                self.op(Instruction::CONDITIONAL_SELECT, &[is_empty, c(0), size])
            };
            let count = self.op(Instruction::SHIFT_RIGHT_U32, &[size, c(5)]);
            let is_past_end = self.op(Instruction::COMPARE_GREATER_OR_EQUAL, &[index, count]);
            let is_not_negative = self.op(Instruction::COMPARE_GREATER_OR_EQUAL, &[index, c(0)]);
            let is_past_end = self.op(Instruction::BITWISE_AND, &[is_past_end, is_not_negative]);
            let is_invalid = self.op(Instruction::BITWISE_OR, &[is_negative, is_past_end]);
            let is_valid = self.op(Instruction::BITWISE_NOT, &[is_invalid]);
            let offset = self.op(Instruction::SHIFT_LEFT, &[index, c(5)]);
            let offset = self.op(Instruction::ADD, &[offset, c(0x10)]);
            self.op(
                Instruction::CONDITIONAL_SELECT,
                &[is_valid, offset, c(0x10)],
            )
        }

        fn sports_handle(&mut self, material: Operand, clamp_with_max: bool) -> Operand {
            let offset = self.sports_offset(material, clamp_with_max);
            self.load_table(offset)
        }
    }

    const fn cbuf(slot: i32, offset: i32) -> Operand {
        Operand::from_cbuf(slot, offset)
    }

    /// What [`Code::sports_offset`] computes.
    fn expected_sports_offset(material: u32, first: i32, size: i32) -> u32 {
        let index = if material >> 30 == 2 {
            ((material & 0xf_ffff) as i32).wrapping_add(first)
        } else {
            0
        };
        if index < 0 || index >= size.max(0) >> 5 {
            0x10
        } else {
            index as u32 * 32 + 0x10
        }
    }

    /// A shader after the optimization passes.
    struct Optimized {
        accessor: Arc<TestGpuAccessor>,
        manager: ResourceManager,
        block: BasicBlock,
    }

    impl Optimized {
        fn new(code: Code) -> Self {
            Self::with_setup(code, false, |_| ())
        }

        fn with_setup(
            code: Code,
            unaligned: bool,
            setup: impl FnOnce(&mut ResourceManager),
        ) -> Self {
            let accessor = Arc::new(TestGpuAccessor {
                unaligned,
                ..TestGpuAccessor::default()
            });
            let mut manager = ResourceManager::new(ShaderStage::Fragment, accessor.clone(), None);
            setup(&mut manager);
            let mut block = BasicBlock::new();
            block.operations = code.0;
            let mut blocks = vec![block];
            let definitions = ShaderDefinitions::graphics(
                ShaderStage::Fragment,
                accessor.query_graphics_state(),
                false,
                1,
                OutputTopology::PointList,
                0,
            );
            optimizer::run_pass(&mut TransformContext {
                hfm: &mut HelperFunctionManager::new(Vec::new(), ShaderStage::Fragment),
                blocks: &mut blocks,
                definitions: &definitions,
                resource_manager: &mut manager,
                gpu_accessor: accessor.as_ref(),
                target_api: TargetApi::Vulkan,
                target_language: TargetLanguage::Spirv,
                stage: ShaderStage::Fragment,
                used_features: &mut FeatureFlags::NONE.clone(),
                is_ampere: false,
            });
            Self {
                accessor,
                manager,
                block: blocks.remove(0),
            }
        }

        fn textures(&self) -> Vec<TextureDescriptor> {
            let mut textures = self.manager.get_texture_descriptors(true);
            textures.sort_by_key(|t| t.binding);
            textures
        }

        /// The computed handles, after checking that there is nothing else.
        fn exprs(&self) -> Vec<Arc<HandleExpr>> {
            let computed = |t: TextureDescriptor| {
                assert_eq!((t.array_length, t.separate), (1, false));
                assert_eq!(
                    unpack_offsets(t.handle_index).2,
                    TextureHandleType::Computed
                );
                t.handle_expr.expect("computed handle without expression")
            };
            self.textures().into_iter().map(computed).collect()
        }

        fn assert_uses_pool_arrays(&self) {
            let textures = self.textures();
            assert_eq!(
                textures.len(),
                2,
                "one array each for textures and samplers"
            );
            for texture in textures {
                assert!(texture.array_length > 1);
                assert!(texture.handle_expr.is_none());
                assert_eq!(
                    unpack_offsets(texture.handle_index).2,
                    TextureHandleType::Direct
                );
            }
        }

        fn has_storage_load(&self) -> bool {
            self.block.operations.iter().any(|node| {
                node.as_operation()
                    .is_some_and(|op| op.storage_kind == StorageKind::StorageBuffer)
            })
        }

        fn used_cbuf_slots(&self) -> Vec<u8> {
            let buffers = self.manager.get_constant_buffer_descriptors();
            buffers.iter().map(|buffer| buffer.slot).collect()
        }
    }

    /// Constant buffers, and a table where each word has its own offset as value.
    struct TestMemory {
        material: u32,
        first: i32,
        size: i32,
        base_mask: i32,
        loads: Cell<u32>,
    }

    impl HandleExprMemory for TestMemory {
        fn read_cbuf(&mut self, slot: u8, word_offset: u16) -> i32 {
            match (slot, i32::from(word_offset)) {
                (4, 0x21 | 0x22) => self.material as i32,
                (5, 0x7c) => self.first,
                (0, TABLE) => 0x1234,
                (0, 0x14a) => self.size,
                other => panic!("unexpected constant buffer word {other:?}"),
            }
        }

        fn read_storage(&mut self, buffer: HandleStorage, word_offset: u32) -> i32 {
            assert_eq!(
                (buffer.cbuf_slot, i32::from(buffer.cbuf_offset)),
                (0, TABLE)
            );
            assert_eq!(buffer.base_mask, self.base_mask);
            self.loads.set(self.loads.get() + 1);
            (word_offset * 4) as i32
        }
    }

    fn assert_matches_sports(expr: &HandleExpr, base_mask: i32) {
        // Offsets are relative to the aligned address, which is below the actual one.
        let misalignment = 0x1234 & !base_mask;
        for material in [
            0,
            7,
            0x4000_0003,
            0x8000_0000,
            0x8000_0001,
            0x8000_002a,
            0x800f_ffff,
            0xbff0_0005,
            0xc000_0002,
            u32::MAX,
        ] {
            for first in [0, 1, 0x20, -1, -0x2b, i32::MAX] {
                for size in [0, -1, 1, 32, 0x640, 0x10_0000, i32::MAX] {
                    let mut memory = TestMemory {
                        material,
                        first,
                        size,
                        base_mask,
                        loads: Cell::new(0),
                    };
                    let expected = expected_sports_offset(material, first, size) as i32;
                    assert_eq!(
                        expr.evaluate(&mut memory),
                        expected + misalignment,
                        "material={material:#x} first={first} size={size:#x}"
                    );
                    assert_eq!(memory.loads.get(), 1);
                }
            }
        }
    }

    #[test]
    fn sports_handles_use_one_texture_and_match_the_shader() {
        for clamp_with_max in [false, true] {
            let mut code = Code::default();
            let handle = code.sports_handle(cbuf(4, 0x21), clamp_with_max);
            code.sample(handle, SamplerType::TEXTURE_2D);
            let shader = Optimized::new(code);

            let exprs = shader.exprs();
            assert_eq!(exprs.len(), 1);
            assert!(exprs[0].nodes().len() <= MAX_NODES);
            assert_matches_sports(&exprs[0], -1);
        }
    }

    #[test]
    fn unaligned_storage_buffers_are_relative_to_the_aligned_address() {
        let mut code = Code::default();
        let handle = code.sports_handle(cbuf(4, 0x21), false);
        code.sample(handle, SamplerType::TEXTURE_2D);
        let shader = Optimized::with_setup(code, true, |_| ());

        let exprs = shader.exprs();
        assert_eq!(exprs.len(), 1);
        assert_matches_sports(&exprs[0], -16);
    }

    #[test]
    fn constant_buffers_stay_in_use_when_the_shader_does_not_need_them() {
        let mut code = Code::default();
        let handle = code.sports_handle(cbuf(4, 0x21), false);
        code.sample(handle, SamplerType::TEXTURE_2D);
        let shader = Optimized::new(code);

        // The code for the handle is gone.
        assert!(!shader.has_storage_load());
        let mut sources = shader
            .block
            .operations
            .iter()
            .filter_map(IrNode::as_operation)
            .flat_map(|op| &op.sources);
        assert!(!sources.any(|s| s.op_type == OperandType::ConstantBuffer));
        // The buffers are still needed to compute it before the draw.
        assert_eq!(shader.used_cbuf_slots(), [0, 4, 5]);
    }

    #[test]
    fn computed_handles_are_not_registered_for_specialization() {
        let mut code = Code::default();
        let handle = code.sports_handle(cbuf(4, 0x21), false);
        code.sample(handle, SamplerType::TEXTURE_2D);
        let shader = Optimized::new(code);

        assert_eq!(shader.accessor.registered.load(Ordering::Relaxed), 0);
        let binding = shader.textures()[0].binding;
        assert_eq!(
            shader
                .manager
                .try_get_cbuf_slot_and_handle_for_texture(binding),
            None
        );
    }

    #[test]
    fn equal_handles_share_a_binding_per_texture_type() {
        let mut code = Code::default();
        for (offset, ty) in [
            (0x21, SamplerType::TEXTURE_2D),
            (0x21, SamplerType::TEXTURE_2D),
            (0x21, SamplerType::TEXTURE_CUBE),
            (0x22, SamplerType::TEXTURE_2D),
        ] {
            let handle = code.sports_handle(cbuf(4, offset), false);
            code.sample(handle, ty);
        }
        let shader = Optimized::new(code);

        let exprs = shader.exprs();
        assert_eq!(exprs.len(), 3);
        assert_eq!(exprs[0], exprs[1]);
        assert_ne!(exprs[0], exprs[2]);
        let textures = shader.textures();
        let index = |i: usize| unpack_offsets(textures[i].handle_index).0;
        assert_eq!([index(0), index(1), index(2)], [0, 1, 2]);
        assert_eq!(textures[1].sampler_type, SamplerType::TEXTURE_CUBE);
    }

    #[test]
    fn handles_that_vary_between_invocations_use_the_pool() {
        for variable in [IoVariable::FragmentCoord, IoVariable::UserDefined] {
            let mut code = Code::default();
            let zero = Operand::constant(0);
            let input = [Operand::constant(variable as i32), zero, zero];
            let varying = code.load(Instruction::LOAD, StorageKind::Input, &input);
            let handle = code.sports_handle(varying, false);
            code.sample(handle, SamplerType::TEXTURE_2D);

            Optimized::new(code).assert_uses_pool_arrays();
        }
    }

    #[test]
    fn storage_buffers_that_are_written_use_the_pool() {
        // One with a store after the handle is used, and one with an atomic operation.
        for inst in [Instruction::STORE, Instruction::ATOMIC_OR] {
            let mut code = Code::default();
            let handle = code.sports_handle(cbuf(4, 0x21), false);
            code.sample(handle, SamplerType::TEXTURE_2D);
            let address = code.op(
                Instruction::ADD,
                &[cbuf(0, TABLE), Operand::constant(0x100)],
            );
            code.0.push(IrNode::Op(Operation::with_storage(
                inst,
                StorageKind::GlobalMemory,
                (inst != Instruction::STORE).then(local),
                vec![address, cbuf(0, TABLE + 1), Operand::constant(1)],
            )));

            Optimized::new(code).assert_uses_pool_arrays();
        }

        // Writes to another storage buffer do not matter.
        let mut code = Code::default();
        let handle = code.sports_handle(cbuf(4, 0x21), false);
        code.sample(handle, SamplerType::TEXTURE_2D);
        code.0.push(IrNode::Op(Operation::with_storage(
            Instruction::STORE,
            StorageKind::GlobalMemory,
            None,
            vec![cbuf(0, TABLE + 4), cbuf(0, TABLE + 5), Operand::constant(1)],
        )));
        assert_eq!(Optimized::new(code).exprs().len(), 1);
    }

    #[test]
    fn storage_buffers_that_other_code_might_write_use_the_pool() {
        type Setup = fn(&mut ResourceManager);
        let setups: [Setup; 3] = [
            ResourceManager::set_has_unknown_storage_writes,
            ResourceManager::disallow_computed_handles,
            |manager| manager.uses_global_bda_write = true,
        ];
        for setup in setups {
            let mut code = Code::default();
            let handle = code.sports_handle(cbuf(4, 0x21), false);
            code.sample(handle, SamplerType::TEXTURE_2D);
            Optimized::with_setup(code, false, setup).assert_uses_pool_arrays();
        }
    }

    #[test]
    fn stages_with_many_textures_use_the_pool() {
        let mut code = Code::default();
        for offset in 0..32 {
            let handle = code.op(
                Instruction::BITWISE_EXCLUSIVE_OR,
                &[cbuf(4, offset), cbuf(5, offset)],
            );
            let handle = code.load_table(handle);
            code.sample(handle, SamplerType::TEXTURE_2D);
        }
        let textures = Optimized::new(code).textures();
        let single = textures.iter().filter(|t| t.array_length == 1).count();
        assert_eq!((single, textures.len()), (24, 26));
    }

    /// Extracts a handle that is not in a table.
    fn extract(code: Code, handle: Operand) -> Option<HandleExpr> {
        let mut block = BasicBlock::new();
        block.operations = code.0;
        let blocks = [block];
        let accessor = Arc::new(TestGpuAccessor::default());
        let manager = ResourceManager::new(ShaderStage::Fragment, accessor.clone(), None);
        let defs = bindless_elimination::build_def_map(&blocks);
        HandleExpr::extract(handle, &blocks, &defs, &manager, accessor.as_ref())
    }

    #[test]
    fn values_that_are_not_known_before_the_draw_are_rejected() {
        use Instruction as I;
        let c = cbuf(4, 0);
        let zero = Operand::constant(0);

        for (inst, kind, sources) in [
            (I::CALL, StorageKind::None, vec![zero, c]),
            (I::LOAD, StorageKind::SharedMemory, vec![zero, zero]),
            (I::LOAD, StorageKind::LocalMemory, vec![zero, zero]),
            (I::LOAD, StorageKind::GlobalMemory, vec![c, c]),
            (I::LOAD, StorageKind::ConstantBuffer, vec![zero, zero, c, c]),
            // Not a storage buffer of the guest.
            (I::LOAD, StorageKind::StorageBuffer, vec![zero, zero, c]),
            (I::ATOMIC_ADD, StorageKind::StorageBuffer, vec![zero, c, c]),
            (I::FP32 | I::ADD, StorageKind::None, vec![c, c]),
            (I::FP32 | I::COMPARE_EQUAL, StorageKind::None, vec![c, c]),
            (I::DDX, StorageKind::None, vec![c]),
            (I::BALLOT, StorageKind::None, vec![c]),
        ] {
            let mut code = Code::default();
            let value = code.load(inst, kind, &sources);
            let handle = code.op(I::BITWISE_OR, &[value, c]);
            assert_eq!(extract(code, handle), None, "{inst:?} {kind:?}");
        }

        for operand in [
            Operand::undefined(),
            Operand::with_value(OperandType::Argument, 0),
            local(),
            // Not in guest memory.
            cbuf(24, 0),
        ] {
            let mut code = Code::default();
            let handle = code.op(I::BITWISE_OR, &[operand, c]);
            assert_eq!(extract(code, handle), None, "{operand:?}");
        }

        // Constant, so there is nothing to compute.
        assert_eq!(extract(Code::default(), Operand::constant(5)), None);
    }

    #[test]
    fn phis_and_texture_results_are_rejected() {
        let mut code = Code::default();
        let phi = local();
        let mut node = PhiNode::new(phi);
        node.add_source(0, cbuf(4, 0));
        node.add_source(1, cbuf(4, 1));
        code.0.push(IrNode::Phi(node));
        let handle = code.op(Instruction::BITWISE_AND, &[phi, Operand::constant(-1)]);
        assert_eq!(extract(code, handle), None);

        let mut code = Code::default();
        code.sample(cbuf(4, 0), SamplerType::TEXTURE_2D);
        let sampled = *code.0[0].dest().unwrap();
        let handle = code.op(Instruction::BITWISE_AND, &[sampled, Operand::constant(-1)]);
        assert_eq!(extract(code, handle), None);
    }

    #[test]
    fn expressions_have_a_limited_size() {
        let sum = |count: i32| {
            let mut code = Code::default();
            let mut value = cbuf(4, 0);
            for i in 1..count {
                // Constants do not count.
                value = code.op(Instruction::ADD, &[value, Operand::constant(i)]);
            }
            extract(code, value)
        };
        let expr = sum(MAX_NODES as i32).unwrap();
        assert_eq!(expr.nodes().len(), MAX_NODES);
        assert_eq!(sum(MAX_NODES as i32 + 1), None);

        // Copies do not count either, but can't go on forever.
        let copies = |count: usize| {
            let mut code = Code::default();
            let mut value = cbuf(4, 0);
            for _ in 0..count {
                value = code.op(Instruction::COPY, &[value]);
            }
            extract(code, value)
        };
        assert_eq!(copies(40).unwrap().nodes().len(), 1);
        assert_eq!(copies(10_000), None);
    }

    #[test]
    fn shared_values_are_only_computed_once() {
        // This would have 2^20 nodes without that.
        let mut code = Code::default();
        let mut value = cbuf(4, 0);
        for _ in 0..20 {
            value = code.op(Instruction::ADD, &[value, value]);
        }
        let expr = extract(code, value).unwrap();
        assert_eq!(expr.nodes().len(), 21);
    }

    #[test]
    fn operators_match_the_ir() {
        const HIGH: i32 = i32::MIN;
        for (op, args, expected) in [
            (HandleOp::Add, [i32::MAX, 1, 0, 0], HIGH),
            (HandleOp::Sub, [HIGH, 1, 0, 0], i32::MAX),
            (HandleOp::Mul, [0x1_0001, 0x1_0001, 0, 0], 0x2_0001),
            (HandleOp::Neg, [HIGH, 0, 0, 0], HIGH),
            (HandleOp::Shl, [3, 31, 0, 0], HIGH),
            (HandleOp::Shl, [3, 33, 0, 0], 6),
            (HandleOp::ShrU32, [HIGH, 31, 0, 0], 1),
            (HandleOp::ShrS32, [HIGH, 31, 0, 0], -1),
            (HandleOp::And, [6, 3, 0, 0], 2),
            (HandleOp::Or, [6, 3, 0, 0], 7),
            (HandleOp::Xor, [6, 3, 0, 0], 5),
            (HandleOp::Not, [0, 0, 0, 0], -1),
            (HandleOp::BitfieldExtractU32, [-1, 28, 8, 0], 0xf),
            (HandleOp::BitfieldExtractU32, [-1, 0, 32, 0], -1),
            (HandleOp::BitfieldExtractU32, [-1, 32, 8, 0], 0),
            (HandleOp::BitfieldExtractS32, [0xf0, 4, 4, 0], -1),
            (HandleOp::BitfieldExtractS32, [0x70, 4, 4, 0], 7),
            (HandleOp::BitfieldExtractS32, [-1, 4, 0, 0], 0),
            (HandleOp::BitfieldInsert, [-1, 0x5a, 8, 8], !0xa500),
            (HandleOp::BitfieldInsert, [1, 2, 0, 32], 2),
            (HandleOp::BitfieldInsert, [1, 2, 32, 8], 1),
            (HandleOp::MinS32, [-1, 1, 0, 0], -1),
            (HandleOp::MinU32, [-1, 1, 0, 0], 1),
            (HandleOp::MaxS32, [-1, 1, 0, 0], 1),
            (HandleOp::MaxU32, [-1, 1, 0, 0], -1),
            (HandleOp::Eq, [1, 1, 0, 0], -1),
            (HandleOp::Ne, [1, 1, 0, 0], 0),
            (HandleOp::ULt, [-1, 1, 0, 0], 0),
            (HandleOp::ULe, [1, 1, 0, 0], -1),
            (HandleOp::UGt, [-1, 1, 0, 0], -1),
            (HandleOp::UGe, [1, -1, 0, 0], 0),
            (HandleOp::SLt, [-1, 1, 0, 0], -1),
            (HandleOp::SLe, [2, 1, 0, 0], 0),
            (HandleOp::SGt, [-1, 1, 0, 0], 0),
            (HandleOp::SGe, [1, 1, 0, 0], -1),
            (HandleOp::Select, [-1, 5, 6, 0], 5),
            (HandleOp::Select, [0, 5, 6, 0], 6),
        ] {
            assert_eq!(op.apply(args), expected, "{op:?} {args:x?}");
        }
        for (index, op) in HandleOp::ALL.iter().enumerate() {
            assert_eq!(*op as usize, index);
        }
    }

    #[test]
    fn serialization_round_trips() {
        let mut code = Code::default();
        for clamp_with_max in [false, true] {
            let handle = code.sports_handle(cbuf(4, 0x22), clamp_with_max);
            code.sample(handle, SamplerType::TEXTURE_2D);
        }
        let mut exprs: Vec<_> = Optimized::with_setup(code, true, |_| ())
            .exprs()
            .iter()
            .map(|expr| expr.as_ref().clone())
            .collect();
        assert_eq!(exprs.len(), 2);

        // All operators, with each combination of nodes and constants.
        for op in HandleOp::ALL {
            for kinds in 0..1 << op.arity() {
                let mut args = [HandleArg::Const(0); MAX_ARGS];
                for (i, arg) in args.iter_mut().take(op.arity()).enumerate() {
                    *arg = if kinds & (1 << i) == 0 {
                        HandleArg::Const(-(i as i32))
                    } else {
                        HandleArg::Node(0)
                    };
                }
                let cbuf = HandleNode::Cbuf {
                    slot: 17,
                    offset: u16::MAX,
                };
                exprs.push(HandleExpr::new(vec![cbuf, HandleNode::Op { op, args }]).unwrap());
            }
        }

        for expr in exprs {
            let words = expr.to_words();
            assert_eq!(HandleExpr::from_words(&words).as_ref(), Some(&expr));
            // The last node is cut off.
            assert_ne!(
                HandleExpr::from_words(&words[..words.len() - 1]).as_ref(),
                Some(&expr)
            );
        }
    }

    #[test]
    fn invalid_serialized_expressions_are_rejected() {
        let node = 1 << ARG_KIND_SHIFT;
        let not = HandleOp::Not as u32;
        let invalid: [&[u32]; 10] = [
            &[],
            // Not an operator.
            &[29, 0],
            &[0x82, 0],
            // Missing words.
            &[TAG_CBUF],
            &[TAG_STORAGE, 0, 0],
            &[HandleOp::Add as u32, 0],
            // Not a slot.
            &[TAG_CBUF, 18 << 16],
            &[TAG_CBUF, 0x100_0000],
            // Refers to itself.
            &[TAG_CBUF, 0, not | node, 1],
            // Has a flag for an argument that it doesn't have.
            &[TAG_CBUF, 0, not | node << 1, 0],
        ];
        for words in invalid {
            assert_eq!(HandleExpr::from_words(words), None, "{words:x?}");
        }

        let nodes = |count: usize| [TAG_CBUF, 0].repeat(count);
        assert!(HandleExpr::from_words(&nodes(MAX_NODES)).is_some());
        assert_eq!(HandleExpr::from_words(&nodes(MAX_NODES + 1)), None);
    }
}
