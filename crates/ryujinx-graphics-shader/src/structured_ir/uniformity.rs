// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Workgroup-uniformity analysis for structured shader ASTs.
//!
//! Used when the host GPU does not support barriers on divergent control-flow
//! paths (`!host_capabilities.supports_shader_barrier_divergence`, e.g. Intel
//! Vulkan drivers). Rather than blindly dropping every `OpControlBarrier`
//! inside any non-`Main` block or after any early `return`—which breaks
//! workgroup-uniform compute loops and workgroup-uniform early-exit guards
//! (such as GPU radix sort and parallel prefix-sum kernels)—this pass
//! conservatively identifies which `Instruction::BARRIER` nodes in `main` are
//! provably workgroup-uniform.
//!
//! Any barrier whose control-flow path depends on per-invocation state (thread
//! ID, lane ID, memory/texture loads, atomics, subgroup ops, divergent
//! `break`/`continue`/`return`/`discard`, or helper function calls) is omitted
//! as before.

#![allow(clippy::similar_names)]

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::mem;

use crate::ir::{Instruction, IoVariable, OperandType, StorageKind};
use crate::structured_ir::definitions::{IoDefinition, MemoryDefinition};
use crate::structured_ir::shader_properties::ShaderProperties;
use crate::structured_ir::structured_function::StructuredFunction;
use crate::structured_ir::structured_program_info::StructuredProgramInfo;
use crate::structured_ir::{AstArena, AstBlockType, AstNodeData, NodeId};
use crate::translation::aggregate_type::AggregateType;
use crate::translation::optimizations::def_index::LocalHasher;

/// Map with a cheap unseeded hasher, for keys made of node ids and small integers.
///
/// The analysis only looks up keys, or merges whole maps and sets, so its results
/// do not depend on the iteration order.
type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<LocalHasher>>;

/// Set counterpart of [`FastMap`].
type FastSet<T> = HashSet<T, BuildHasherDefault<LocalHasher>>;

/// Canonical workgroup-unique thread-index shape used as the base of a
/// compiler-generated per-thread `SharedMemory` register-spill frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TidShape {
    /// `ThreadId.x` (unique per invocation when `ThreadId.y` and `ThreadId.z`
    /// are unused).
    X,
    /// `ThreadId.y * stride_x + ThreadId.x` (unique per invocation when
    /// `ThreadId.z` is unused).
    Yx(i32),
    /// `(ThreadId.z * stride_y + ThreadId.y) * stride_x + ThreadId.x`.
    Zyx(i32, i32),
}

/// Identifies a per-thread `SharedMemory` spill frame (`tid_linear * stride +
/// base_byte`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SharedSpillFrame {
    tid_shape: TidShape,
    stride: i32,
}

/// A thread-private register spill slot in either `LocalMemory` or a provably
/// disjoint per-thread `SharedMemory` spill frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SpillSlot {
    Local(i32),
    Shared {
        frame: SharedSpillFrame,
        byte_offset: i32,
    },
}

/// Pre-scanned shader-wide facts used to prove workgroup uniformity of
/// read-only memory loads, pure helper calls, and thread-private register
/// spill slots.
#[derive(Debug, Default)]
#[allow(clippy::struct_excessive_bools)]
struct UniformityInfo {
    /// Function indices whose return value is workgroup-uniform whenever all
    /// input arguments are workgroup-uniform (e.g. `BdaGlobalConstLoad32` for
    /// Ampere hardware constant cache `cx[UR]`, or pure FP64 conversion helpers).
    uniform_return_funcs: FastSet<i32>,
    /// True if the shader contains any `BdaGlobalStore*` or `BdaGlobalAtomic*`
    /// helper (meaning arbitrary BDA writes may alias a storage buffer).
    has_any_bda_write: bool,
    /// Storage-buffer bindings that are written or atomically updated anywhere
    /// in the shader.
    written_ssbos: FastSet<i32>,
    /// True if any storage-buffer write/atomic uses a non-constant binding.
    has_dynamic_ssbo_write: bool,
    /// Single-definition `LocalVariable`s in `main_block` (`dst -> src`), used
    /// to unwrap address expressions when recognizing per-thread spill frames.
    single_def_locals: FastMap<NodeId, NodeId>,
    /// `LocalVariable`s assigned more than once or passed as a `CALL` out-arg.
    multi_def_locals: FastSet<NodeId>,
    /// Whether `ThreadId.y` or `ThreadId.z` is referenced anywhere in the shader.
    uses_tid_y: bool,
    uses_tid_z: bool,
    /// True if any `LocalMemory` write/atomic uses a non-constant offset or
    /// occurs in a helper function.
    has_dynamic_lmem_write: bool,
    /// `LocalMemory` constant word offsets touched by atomics (always tainted).
    atomic_lmem_slots: FastSet<i32>,
    /// Highest exclusive byte offset written/atomically-updated via constant
    /// `SharedMemory` offsets (`(max_const_word + 1) * 4`).
    max_const_smem_byte: i32,
    /// True if any unstructured dynamic `SharedMemory` write/atomic (including
    /// `SharedMemory8`/`SharedMemory16` or helper-function writes) could alias
    /// a per-thread spill frame.
    has_unstructured_smem_write: bool,
    /// Explicit positive constant base bytes of non-spill dynamic `SharedMemory`
    /// writes/atomics (e.g. workgroup header bitmask arrays at `40 + ...` or
    /// `64 + ...`), which must all lie strictly below a valid spill frame.
    other_dyn_smem_bases: Vec<i32>,
    /// Observed `(min_byte, max_byte)` constant-offset span for each candidate
    /// per-thread `SharedMemory` spill frame.
    smem_frame_bounds: FastMap<SharedSpillFrame, (i32, i32)>,
    /// Candidate `SharedMemory` spill frames that have at least one `STORE`.
    written_smem_frames: FastSet<SharedSpillFrame>,
    /// Spill slots validated as provably disjoint and written at least once.
    written_spill_slots: FastSet<SpillSlot>,
    /// Spill slots touched by atomics (pre-tainted in the fixed point).
    atomic_spill_slots: FastSet<SpillSlot>,
    /// Validated disjoint per-thread `SharedMemory` spill frames.
    valid_smem_frames: FastSet<SharedSpillFrame>,
}

impl UniformityInfo {
    fn analyze(arena: &AstArena, main_block: NodeId, functions: &[StructuredFunction]) -> Self {
        let mut info = Self::default();
        for (idx, func) in functions.iter().enumerate() {
            if func.name == "BdaGlobalConstLoad32"
                || func.name == "ConvertDoubleToFloat"
                || func.name == "ConvertFloatToDouble"
                || func.name.starts_with("LoadConstantBank")
            {
                if let Ok(fid) = i32::try_from(idx) {
                    info.uniform_return_funcs.insert(fid);
                }
            }
            if func.name.starts_with("BdaGlobalStore") || func.name.starts_with("BdaGlobalAtomic") {
                info.has_any_bda_write = true;
            }
        }
        // Pass 1: collect single-definition locals in `main_block` and scan
        // SSBO/ThreadId usage across all functions.
        info.collect_defs_and_globals(arena, main_block, true);
        for func in functions {
            if func.main_block != main_block {
                info.collect_defs_and_globals(arena, func.main_block, false);
            }
        }
        // Pass 2: classify all `LocalMemory` and `SharedMemory` accesses now
        // that `single_def_locals` is complete.
        let mut raw_lmem_writes: FastSet<i32> = FastSet::default();
        let mut raw_smem_writes: FastSet<(SharedSpillFrame, i32)> = FastSet::default();
        let mut raw_smem_atomics: FastSet<(SharedSpillFrame, i32)> = FastSet::default();
        info.scan_memory_accesses(
            arena,
            main_block,
            true,
            &mut raw_lmem_writes,
            &mut raw_smem_writes,
            &mut raw_smem_atomics,
        );
        for func in functions {
            if func.main_block != main_block {
                info.scan_memory_accesses(
                    arena,
                    func.main_block,
                    false,
                    &mut raw_lmem_writes,
                    &mut raw_smem_writes,
                    &mut raw_smem_atomics,
                );
            }
        }

        // Validate LocalMemory spill slots.
        if !info.has_dynamic_lmem_write {
            for w in raw_lmem_writes {
                info.written_spill_slots.insert(SpillSlot::Local(w));
            }
            for &w in &info.atomic_lmem_slots {
                info.atomic_spill_slots.insert(SpillSlot::Local(w));
            }
        }

        // Validate disjoint per-thread SharedMemory spill frame.
        // Restricting to a single written frame guarantees no two frames can
        // overlap in shared memory.
        if !info.has_unstructured_smem_write && info.written_smem_frames.len() == 1 {
            if let Some(&frame) = info.written_smem_frames.iter().next() {
                let tid_unique = match frame.tid_shape {
                    TidShape::X => !info.uses_tid_y && !info.uses_tid_z,
                    TidShape::Yx(_) => !info.uses_tid_z,
                    TidShape::Zyx(_, _) => true,
                };
                if tid_unique && frame.stride >= 4 && frame.stride.trailing_zeros() >= 2 {
                    if let Some(&(min_byte, max_byte)) = info.smem_frame_bounds.get(&frame) {
                        let span_ok = max_byte >= min_byte
                            && (max_byte - min_byte) < frame.stride
                            && min_byte.trailing_zeros() >= 2;
                        let above_consts = min_byte >= info.max_const_smem_byte;
                        let above_other_dyn = info
                            .other_dyn_smem_bases
                            .iter()
                            .all(|&b| b > 0 && b < min_byte);
                        if span_ok && above_consts && above_other_dyn {
                            info.valid_smem_frames.insert(frame);
                            for (f, byte_offset) in raw_smem_writes {
                                if f == frame {
                                    info.written_spill_slots
                                        .insert(SpillSlot::Shared { frame, byte_offset });
                                }
                            }
                            for (f, byte_offset) in raw_smem_atomics {
                                if f == frame {
                                    info.atomic_spill_slots
                                        .insert(SpillSlot::Shared { frame, byte_offset });
                                }
                            }
                        }
                    }
                }
            }
        }

        info
    }

    fn record_local_def(&mut self, arena: &AstArena, dst: NodeId, src: Option<NodeId>) {
        if let AstNodeData::Operand(op) = arena.get(dst) {
            if op.op_type == OperandType::LocalVariable {
                match src {
                    Some(s) if !self.multi_def_locals.contains(&dst) => {
                        match self.single_def_locals.entry(dst) {
                            Entry::Occupied(entry) => {
                                entry.remove();
                                self.multi_def_locals.insert(dst);
                            }
                            Entry::Vacant(entry) => {
                                entry.insert(s);
                            }
                        }
                    }
                    _ => {
                        self.single_def_locals.remove(&dst);
                        self.multi_def_locals.insert(dst);
                    }
                }
            }
        }
    }

    fn collect_defs_and_globals(&mut self, arena: &AstArena, node: NodeId, is_main: bool) {
        if !node.is_valid() {
            return;
        }
        match arena.get(node) {
            AstNodeData::Block { condition, .. } => {
                let condition = *condition;
                if let Some(c) = condition {
                    self.collect_defs_and_globals(arena, c, is_main);
                }
                for ch in arena.iter_block_children(node) {
                    self.collect_defs_and_globals(arena, ch, is_main);
                }
            }
            AstNodeData::Assignment {
                destination,
                source,
            } => {
                let dst = *destination;
                let src = *source;
                if is_main {
                    self.record_local_def(arena, dst, Some(src));
                }
                self.collect_defs_and_globals(arena, src, is_main);
            }
            AstNodeData::Operation {
                inst,
                storage_kind,
                sources,
                sources_count,
                ..
            } => {
                let op = inst.opcode();
                let storage_kind = *storage_kind;
                let in_count = (*sources_count).min(sources.len());
                let sources_vec: Vec<NodeId> = sources.clone();

                if storage_kind == StorageKind::StorageBuffer
                    && (op == Instruction::STORE.opcode() || inst.is_atomic())
                {
                    if let Some(&bnode) = sources_vec.first() {
                        if let AstNodeData::Operand(bop) = arena.get(bnode) {
                            if bop.op_type == OperandType::Constant {
                                self.written_ssbos.insert(bop.value);
                            } else {
                                self.has_dynamic_ssbo_write = true;
                            }
                        } else {
                            self.has_dynamic_ssbo_write = true;
                        }
                    } else {
                        self.has_dynamic_ssbo_write = true;
                    }
                } else if storage_kind == StorageKind::Input
                    && op == Instruction::LOAD.opcode()
                    && in_count >= 2
                {
                    if let (AstNodeData::Operand(vop), AstNodeData::Operand(cop)) =
                        (arena.get(sources_vec[0]), arena.get(sources_vec[1]))
                    {
                        if vop.op_type == OperandType::Constant
                            && cop.op_type == OperandType::Constant
                            && IoVariable::from_i32(vop.value) == Some(IoVariable::ThreadId)
                        {
                            match cop.value {
                                1 => self.uses_tid_y = true,
                                2 => self.uses_tid_z = true,
                                _ => {}
                            }
                        }
                    }
                } else if op == Instruction::CALL.opcode() && is_main {
                    for &arg in &sources_vec[in_count..] {
                        self.record_local_def(arena, arg, None);
                    }
                }

                for &s in &sources_vec[..in_count] {
                    self.collect_defs_and_globals(arena, s, is_main);
                }
            }
            AstNodeData::TextureOperation {
                sources,
                sources_count,
                ..
            } => {
                let in_count = (*sources_count).min(sources.len());
                let sources_vec: Vec<NodeId> = sources[..in_count].to_vec();
                for s in sources_vec {
                    self.collect_defs_and_globals(arena, s, is_main);
                }
            }
            AstNodeData::Comment(_) | AstNodeData::Operand(_) => {}
        }
    }

    fn record_smem_frame_byte(&mut self, frame: SharedSpillFrame, byte_offset: i32) {
        self.smem_frame_bounds
            .entry(frame)
            .and_modify(|(min_b, max_b)| {
                *min_b = (*min_b).min(byte_offset);
                *max_b = (*max_b).max(byte_offset);
            })
            .or_insert((byte_offset, byte_offset));
    }

    fn scan_memory_accesses(
        &mut self,
        arena: &AstArena,
        node: NodeId,
        is_main: bool,
        raw_lmem_writes: &mut FastSet<i32>,
        raw_smem_writes: &mut FastSet<(SharedSpillFrame, i32)>,
        raw_smem_atomics: &mut FastSet<(SharedSpillFrame, i32)>,
    ) {
        if !node.is_valid() {
            return;
        }
        match arena.get(node) {
            AstNodeData::Block { condition, .. } => {
                let condition = *condition;
                if let Some(c) = condition {
                    self.scan_memory_accesses(
                        arena,
                        c,
                        is_main,
                        raw_lmem_writes,
                        raw_smem_writes,
                        raw_smem_atomics,
                    );
                }
                for ch in arena.iter_block_children(node) {
                    self.scan_memory_accesses(
                        arena,
                        ch,
                        is_main,
                        raw_lmem_writes,
                        raw_smem_writes,
                        raw_smem_atomics,
                    );
                }
            }
            AstNodeData::Assignment { source, .. } => {
                let src = *source;
                self.scan_memory_accesses(
                    arena,
                    src,
                    is_main,
                    raw_lmem_writes,
                    raw_smem_writes,
                    raw_smem_atomics,
                );
            }
            AstNodeData::Operation {
                inst,
                storage_kind,
                sources,
                sources_count,
                ..
            } => {
                let op = inst.opcode();
                let is_atomic = inst.is_atomic();
                let is_store = op == Instruction::STORE.opcode();
                let is_load = op == Instruction::LOAD.opcode();
                let storage_kind = *storage_kind;
                let in_count = (*sources_count).min(sources.len());
                let sources_vec: Vec<NodeId> = sources[..in_count].to_vec();

                match storage_kind {
                    StorageKind::LocalMemory if is_store || is_atomic => {
                        if !is_main {
                            self.has_dynamic_lmem_write = true;
                        } else if let Some(&word_off) = sources_vec.get(1) {
                            if let Some(w) =
                                eval_const_i32(arena, word_off, &self.single_def_locals, 0)
                            {
                                if is_store {
                                    raw_lmem_writes.insert(w);
                                } else {
                                    self.atomic_lmem_slots.insert(w);
                                }
                            } else {
                                self.has_dynamic_lmem_write = true;
                            }
                        } else {
                            self.has_dynamic_lmem_write = true;
                        }
                    }
                    StorageKind::SharedMemory8 | StorageKind::SharedMemory16
                        if is_store || is_atomic =>
                    {
                        self.has_unstructured_smem_write = true;
                    }
                    StorageKind::SharedMemory if is_load || is_store || is_atomic => {
                        // Scalar internal `Workgroup` variables (e.g. `ryu_wg_any`,
                        // accessed without an element index: 1 source for `LOAD`,
                        // 2 for `STORE`/atomic) live in a distinct SPIR-V global and
                        // cannot alias guest shared-memory arrays.
                        if (is_load && in_count < 2) || ((is_store || is_atomic) && in_count < 3) {
                            // Intentionally skip array-frame aliasing classification.
                        } else if !is_main {
                            if is_store || is_atomic {
                                self.has_unstructured_smem_write = true;
                            }
                        } else if let Some(&word_off) = sources_vec.get(1) {
                            if let Some(w) =
                                eval_const_i32(arena, word_off, &self.single_def_locals, 0)
                            {
                                if is_store || is_atomic {
                                    let end_byte = w.saturating_add(1).saturating_mul(4);
                                    self.max_const_smem_byte =
                                        self.max_const_smem_byte.max(end_byte);
                                }
                            } else if let Some((frame, byte_offset)) =
                                extract_smem_spill(arena, word_off, &self.single_def_locals)
                            {
                                self.record_smem_frame_byte(frame, byte_offset);
                                if is_store {
                                    self.written_smem_frames.insert(frame);
                                    raw_smem_writes.insert((frame, byte_offset));
                                } else if is_atomic {
                                    raw_smem_atomics.insert((frame, byte_offset));
                                }
                            } else if is_store || is_atomic {
                                if let Some(base) = extract_smem_dynamic_base(
                                    arena,
                                    word_off,
                                    &self.single_def_locals,
                                ) {
                                    self.other_dyn_smem_bases.push(base);
                                } else {
                                    self.has_unstructured_smem_write = true;
                                }
                            }
                        } else if is_store || is_atomic {
                            self.has_unstructured_smem_write = true;
                        }
                    }
                    _ => {}
                }

                for s in sources_vec {
                    self.scan_memory_accesses(
                        arena,
                        s,
                        is_main,
                        raw_lmem_writes,
                        raw_smem_writes,
                        raw_smem_atomics,
                    );
                }
            }
            AstNodeData::TextureOperation {
                sources,
                sources_count,
                ..
            } => {
                let in_count = (*sources_count).min(sources.len());
                let sources_vec: Vec<NodeId> = sources[..in_count].to_vec();
                for s in sources_vec {
                    self.scan_memory_accesses(
                        arena,
                        s,
                        is_main,
                        raw_lmem_writes,
                        raw_smem_writes,
                        raw_smem_atomics,
                    );
                }
            }
            AstNodeData::Comment(_) | AstNodeData::Operand(_) => {}
        }
    }
}

/// Unwraps `COPY` operations and single-definition `LocalVariable`s up to a
/// small depth limit to avoid cycles.
fn unwrap_node(
    arena: &AstArena,
    mut node: NodeId,
    single_def_locals: &FastMap<NodeId, NodeId>,
    depth: u32,
) -> NodeId {
    let mut d = depth;
    while d < 16 && node.is_valid() {
        match arena.get(node) {
            AstNodeData::Operand(op) if op.op_type == OperandType::LocalVariable => {
                if let Some(&def) = single_def_locals.get(&node) {
                    node = def;
                    d += 1;
                    continue;
                }
            }
            AstNodeData::Operation {
                inst,
                sources,
                sources_count,
                ..
            } if inst.opcode() == Instruction::COPY.opcode()
                && *sources_count >= 1
                && !sources.is_empty() =>
            {
                node = sources[0];
                d += 1;
                continue;
            }
            _ => {}
        }
        break;
    }
    node
}

/// Evaluates a purely constant 32-bit integer AST expression (including
/// unfolded `emit_load`/`emit_store` address arithmetic on constant offsets).
fn eval_const_i32(
    arena: &AstArena,
    node: NodeId,
    single_def_locals: &FastMap<NodeId, NodeId>,
    depth: u32,
) -> Option<i32> {
    if depth >= 16 || !node.is_valid() {
        return None;
    }
    let node = unwrap_node(arena, node, single_def_locals, depth);
    match arena.get(node) {
        AstNodeData::Operand(op) if op.op_type == OperandType::Constant => Some(op.value),
        AstNodeData::Operation {
            inst,
            sources,
            sources_count,
            ..
        } => {
            let op = inst.opcode();
            let in_count = (*sources_count).min(sources.len());
            if in_count < 2 {
                return None;
            }
            let a = eval_const_i32(arena, sources[0], single_def_locals, depth + 1)?;
            let b = eval_const_i32(arena, sources[1], single_def_locals, depth + 1)?;
            if op == Instruction::ADD.opcode() {
                Some(a.wrapping_add(b))
            } else if op == Instruction::SUBTRACT.opcode() {
                Some(a.wrapping_sub(b))
            } else if op == Instruction::MULTIPLY.opcode() {
                Some(a.wrapping_mul(b))
            } else if op == Instruction::SHIFT_LEFT.opcode() {
                let sh = u32::try_from(b).ok()?;
                if sh < 32 {
                    Some(a.wrapping_shl(sh))
                } else {
                    None
                }
            } else if op == Instruction::SHIFT_RIGHT_U32.opcode() {
                let sh = u32::try_from(b).ok()?;
                if sh < 32 {
                    Some(((a as u32) >> sh) as i32)
                } else {
                    None
                }
            } else if op == Instruction::SHIFT_RIGHT_S32.opcode() {
                let sh = u32::try_from(b).ok()?;
                if sh < 32 { Some(a >> sh) } else { None }
            } else if op == Instruction::BITWISE_OR.opcode() {
                Some(a | b)
            } else if op == Instruction::BITWISE_AND.opcode() {
                Some(a & b)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Peels additive/subtractive integer constants off `node`, returning
/// `(non_const_core, summed_constant)`.
fn peel_const_addend(
    arena: &AstArena,
    node: NodeId,
    single_def_locals: &FastMap<NodeId, NodeId>,
    depth: u32,
) -> (NodeId, i32) {
    let node = unwrap_node(arena, node, single_def_locals, depth);
    if depth >= 16 || !node.is_valid() {
        return (node, 0);
    }
    if let AstNodeData::Operation {
        inst,
        sources,
        sources_count,
        ..
    } = arena.get(node)
    {
        let op = inst.opcode();
        let in_count = (*sources_count).min(sources.len());
        if in_count >= 2 {
            if op == Instruction::ADD.opcode() {
                if let Some(cb) = eval_const_i32(arena, sources[1], single_def_locals, depth + 1) {
                    let (core, ca) =
                        peel_const_addend(arena, sources[0], single_def_locals, depth + 1);
                    return (core, ca.wrapping_add(cb));
                }
                if let Some(ca) = eval_const_i32(arena, sources[0], single_def_locals, depth + 1) {
                    let (core, cb) =
                        peel_const_addend(arena, sources[1], single_def_locals, depth + 1);
                    return (core, ca.wrapping_add(cb));
                }
            } else if op == Instruction::SUBTRACT.opcode() {
                if let Some(cb) = eval_const_i32(arena, sources[1], single_def_locals, depth + 1) {
                    let (core, ca) =
                        peel_const_addend(arena, sources[0], single_def_locals, depth + 1);
                    return (core, ca.wrapping_sub(cb));
                }
            }
        }
    }
    (node, 0)
}

/// Extracts `(byte_core, total_const_byte)` from a 32-bit word-offset AST node
/// of the form `((byte_core + c_byte) >> 2) + c_word`.
fn extract_word_as_byte_addr(
    arena: &AstArena,
    word_off: NodeId,
    single_def_locals: &FastMap<NodeId, NodeId>,
) -> Option<(NodeId, i32)> {
    let (word_core, word_add) = peel_const_addend(arena, word_off, single_def_locals, 0);
    let AstNodeData::Operation {
        inst,
        sources,
        sources_count,
        ..
    } = arena.get(word_core)
    else {
        return None;
    };
    let in_count = (*sources_count).min(sources.len());
    if inst.opcode() != Instruction::SHIFT_RIGHT_U32.opcode() || in_count < 2 {
        return None;
    }
    if eval_const_i32(arena, sources[1], single_def_locals, 1) != Some(2) {
        return None;
    }
    let (byte_core, byte_add) = peel_const_addend(arena, sources[0], single_def_locals, 1);
    let total_byte = byte_add.checked_add(word_add.checked_mul(4)?)?;
    Some((byte_core, total_byte))
}

/// Matches `node * C` (or `C * node` or `node << k` with `0 < k < 20`),
/// returning `(inner_node, multiplier)`.
fn extract_scaled_factor(
    arena: &AstArena,
    node: NodeId,
    single_def_locals: &FastMap<NodeId, NodeId>,
    depth: u32,
) -> Option<(NodeId, i32)> {
    if depth >= 16 || !node.is_valid() {
        return None;
    }
    let node = unwrap_node(arena, node, single_def_locals, depth);
    let AstNodeData::Operation {
        inst,
        sources,
        sources_count,
        ..
    } = arena.get(node)
    else {
        return None;
    };
    let op = inst.opcode();
    let in_count = (*sources_count).min(sources.len());
    if in_count < 2 {
        return None;
    }
    if op == Instruction::MULTIPLY.opcode() {
        if let Some(c) = eval_const_i32(arena, sources[1], single_def_locals, depth + 1) {
            if c > 0 {
                return Some((sources[0], c));
            }
        }
        if let Some(c) = eval_const_i32(arena, sources[0], single_def_locals, depth + 1) {
            if c > 0 {
                return Some((sources[1], c));
            }
        }
    } else if op == Instruction::SHIFT_LEFT.opcode() {
        if let Some(k) = eval_const_i32(arena, sources[1], single_def_locals, depth + 1) {
            if (1..20).contains(&k) {
                return Some((sources[0], 1_i32 << k));
            }
        }
    }
    None
}

/// Returns `Some(component)` (`0` = x, `1` = y, `2` = z) if `node` is a load of
/// `IoVariable::ThreadId`.
fn extract_tid_component(
    arena: &AstArena,
    node: NodeId,
    single_def_locals: &FastMap<NodeId, NodeId>,
    depth: u32,
) -> Option<i32> {
    if depth >= 16 || !node.is_valid() {
        return None;
    }
    let node = unwrap_node(arena, node, single_def_locals, depth);
    let AstNodeData::Operation {
        inst,
        storage_kind,
        sources,
        sources_count,
        ..
    } = arena.get(node)
    else {
        return None;
    };
    let in_count = (*sources_count).min(sources.len());
    if inst.opcode() != Instruction::LOAD.opcode()
        || *storage_kind != StorageKind::Input
        || in_count < 2
    {
        return None;
    }
    let var = eval_const_i32(arena, sources[0], single_def_locals, depth + 1)?;
    let comp = eval_const_i32(arena, sources[1], single_def_locals, depth + 1)?;
    if IoVariable::from_i32(var) == Some(IoVariable::ThreadId) && (0..=2).contains(&comp) {
        Some(comp)
    } else {
        None
    }
}

/// Recognizes canonical workgroup-unique linearized thread-index expressions:
/// `tid.x`, `tid.y * W + tid.x`, or `(tid.z * H + tid.y) * W + tid.x`.
fn extract_tid_shape(
    arena: &AstArena,
    node: NodeId,
    single_def_locals: &FastMap<NodeId, NodeId>,
    depth: u32,
) -> Option<TidShape> {
    if depth >= 16 || !node.is_valid() {
        return None;
    }
    let node = unwrap_node(arena, node, single_def_locals, depth);
    if extract_tid_component(arena, node, single_def_locals, depth) == Some(0) {
        return Some(TidShape::X);
    }
    let AstNodeData::Operation {
        inst,
        sources,
        sources_count,
        ..
    } = arena.get(node)
    else {
        return None;
    };
    let op = inst.opcode();
    let in_count = (*sources_count).min(sources.len());
    if (op != Instruction::ADD.opcode() && op != Instruction::BITWISE_OR.opcode()) || in_count < 2 {
        return None;
    }

    // Try both operand orders for `scaled_hi + tid.x`.
    for &(hi_node, lo_node) in &[(sources[0], sources[1]), (sources[1], sources[0])] {
        if extract_tid_component(arena, lo_node, single_def_locals, depth + 1) != Some(0) {
            continue;
        }
        let Some((hi_inner, stride_x)) =
            extract_scaled_factor(arena, hi_node, single_def_locals, depth + 1)
        else {
            continue;
        };
        if extract_tid_component(arena, hi_inner, single_def_locals, depth + 2) == Some(1) {
            return Some(TidShape::Yx(stride_x));
        }
        // Check 3D: `(tid.z * stride_y + tid.y) * stride_x + tid.x`.
        let hi_inner = unwrap_node(arena, hi_inner, single_def_locals, depth + 2);
        if let AstNodeData::Operation {
            inst: hi_inst,
            sources: hi_src,
            sources_count: hi_cnt,
            ..
        } = arena.get(hi_inner)
        {
            let hi_op = hi_inst.opcode();
            let hi_in = (*hi_cnt).min(hi_src.len());
            if (hi_op == Instruction::ADD.opcode() || hi_op == Instruction::BITWISE_OR.opcode())
                && hi_in >= 2
            {
                for &(z_scaled, y_node) in &[(hi_src[0], hi_src[1]), (hi_src[1], hi_src[0])] {
                    if extract_tid_component(arena, y_node, single_def_locals, depth + 3) != Some(1)
                    {
                        continue;
                    }
                    if let Some((z_node, stride_y)) =
                        extract_scaled_factor(arena, z_scaled, single_def_locals, depth + 3)
                    {
                        if extract_tid_component(arena, z_node, single_def_locals, depth + 4)
                            == Some(2)
                        {
                            return Some(TidShape::Zyx(stride_x, stride_y));
                        }
                    }
                }
            }
        }
    }
    None
}

/// Recognizes a per-thread `SharedMemory` spill slot
/// `((tid_linear * stride) + byte_offset) >> 2`.
fn extract_smem_spill(
    arena: &AstArena,
    word_off: NodeId,
    single_def_locals: &FastMap<NodeId, NodeId>,
) -> Option<(SharedSpillFrame, i32)> {
    let (byte_core, byte_offset) = extract_word_as_byte_addr(arena, word_off, single_def_locals)?;
    if byte_offset < 0 || (byte_offset & 3) != 0 {
        return None;
    }
    let (tid_node, stride) = extract_scaled_factor(arena, byte_core, single_def_locals, 1)?;
    if stride < 4 || (stride & 3) != 0 {
        return None;
    }
    let tid_shape = extract_tid_shape(arena, tid_node, single_def_locals, 2)?;
    Some((SharedSpillFrame { tid_shape, stride }, byte_offset))
}

/// Extracts an explicit positive constant base byte offset from a non-spill
/// dynamic `SharedMemory` address (e.g. `((dyn + 64) >> 2)` -> `Some(64)`).
fn extract_smem_dynamic_base(
    arena: &AstArena,
    word_off: NodeId,
    single_def_locals: &FastMap<NodeId, NodeId>,
) -> Option<i32> {
    let (_, byte_offset) = extract_word_as_byte_addr(arena, word_off, single_def_locals)?;
    (byte_offset > 0).then_some(byte_offset)
}

/// Resolves a `LocalMemory` or `SharedMemory` word-offset node into a validated
/// thread-private [`SpillSlot`].
fn resolve_spill_slot(
    arena: &AstArena,
    storage_kind: StorageKind,
    word_off: NodeId,
    info: &UniformityInfo,
) -> Option<SpillSlot> {
    match storage_kind {
        StorageKind::LocalMemory if !info.has_dynamic_lmem_write => {
            eval_const_i32(arena, word_off, &info.single_def_locals, 0).map(SpillSlot::Local)
        }
        StorageKind::SharedMemory if !info.valid_smem_frames.is_empty() => {
            let (frame, byte_offset) =
                extract_smem_spill(arena, word_off, &info.single_def_locals)?;
            info.valid_smem_frames
                .contains(&frame)
                .then_some(SpillSlot::Shared { frame, byte_offset })
        }
        _ => None,
    }
}

/// Mutable fixed-point taint state carried during workgroup-uniformity
/// propagation.
#[derive(Debug, Default)]
struct PropagationState {
    non_uniform_locals: FastSet<NodeId>,
    non_uniform_loops: FastSet<NodeId>,
}

/// Flow-sensitive must-equal alias map tracking which canonical `LocalVariable`
/// value a `LocalVariable` or thread-private `SpillSlot` currently holds.
///
/// Used to prove that compiler-inserted callee-save / restore pairs inside a
/// divergent branch (e.g. `v = u; if (tid == 0) { spill[k] = u; ...; v = spill[k]; }`)
/// leave `v` equal to the same uniform value `u` across every invocation.
#[derive(Debug, Default)]
struct AliasState {
    local_eq: FastMap<NodeId, NodeId>,
    spill_eq: FastMap<SpillSlot, NodeId>,
    /// Reference counts of canonical targets in `local_eq` for O(1) `invalidate_local`.
    local_val_counts: FastMap<NodeId, u32>,
    /// Reference counts of canonical targets in `spill_eq` for O(1) `invalidate_local`.
    spill_val_counts: FastMap<NodeId, u32>,
}

impl Clone for AliasState {
    fn clone(&self) -> Self {
        Self {
            local_eq: self.local_eq.clone(),
            spill_eq: self.spill_eq.clone(),
            local_val_counts: self.local_val_counts.clone(),
            spill_val_counts: self.spill_val_counts.clone(),
        }
    }

    /// Reuses the allocations of `self`, unlike the derived implementation.
    fn clone_from(&mut self, source: &Self) {
        self.local_eq.clone_from(&source.local_eq);
        self.spill_eq.clone_from(&source.spill_eq);
        self.local_val_counts.clone_from(&source.local_val_counts);
        self.spill_val_counts.clone_from(&source.spill_val_counts);
    }
}

impl AliasState {
    #[inline]
    fn dec_count(counts: &mut FastMap<NodeId, u32>, canon: NodeId) {
        if let Some(c) = counts.get_mut(&canon) {
            if *c <= 1 {
                counts.remove(&canon);
            } else {
                *c -= 1;
            }
        }
    }

    #[inline]
    fn set_local_eq(&mut self, dst: NodeId, canon: NodeId) {
        if let Some(old) = self.local_eq.insert(dst, canon) {
            Self::dec_count(&mut self.local_val_counts, old);
        }
        *self.local_val_counts.entry(canon).or_insert(0) += 1;
    }

    #[inline]
    fn set_spill_eq(&mut self, slot: SpillSlot, canon: NodeId) {
        if let Some(old) = self.spill_eq.insert(slot, canon) {
            Self::dec_count(&mut self.spill_val_counts, old);
        }
        *self.spill_val_counts.entry(canon).or_insert(0) += 1;
    }

    #[inline]
    fn remove_spill_eq(&mut self, slot: &SpillSlot) {
        if let Some(old) = self.spill_eq.remove(slot) {
            Self::dec_count(&mut self.spill_val_counts, old);
        }
    }

    fn canonical_local(&self, local: NodeId) -> NodeId {
        self.local_eq.get(&local).copied().unwrap_or(local)
    }

    fn resolve_rhs_local(
        &self,
        arena: &AstArena,
        mut rhs: NodeId,
        info: &UniformityInfo,
    ) -> Option<NodeId> {
        let mut depth = 0;
        while depth < 16 && rhs.is_valid() {
            match arena.get(rhs) {
                AstNodeData::Operand(op) if op.op_type == OperandType::LocalVariable => {
                    return Some(self.canonical_local(rhs));
                }
                AstNodeData::Operation {
                    inst,
                    storage_kind,
                    sources,
                    sources_count,
                    ..
                } => {
                    let op = inst.opcode();
                    let in_count = (*sources_count).min(sources.len());
                    if op == Instruction::COPY.opcode() && in_count >= 1 {
                        rhs = sources[0];
                        depth += 1;
                        continue;
                    }
                    if op == Instruction::LOAD.opcode()
                        && matches!(
                            storage_kind,
                            StorageKind::LocalMemory | StorageKind::SharedMemory
                        )
                        && in_count >= 2
                    {
                        if let Some(slot) =
                            resolve_spill_slot(arena, *storage_kind, sources[1], info)
                        {
                            if !info.atomic_spill_slots.contains(&slot) {
                                return self.spill_eq.get(&slot).copied();
                            }
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn invalidate_local(&mut self, local: NodeId) {
        if let Some(old) = self.local_eq.remove(&local) {
            Self::dec_count(&mut self.local_val_counts, old);
        }
        if self.local_val_counts.remove(&local).is_some() {
            self.local_eq.retain(|_, val| *val != local);
        }
        if self.spill_val_counts.remove(&local).is_some() {
            self.spill_eq.retain(|_, val| *val != local);
        }
    }

    fn intersect_with(&mut self, other: &Self) {
        if !self.local_eq.is_empty() {
            let counts = &mut self.local_val_counts;
            self.local_eq.retain(|k, v| {
                let keep = other.local_eq.get(k) == Some(v);
                if !keep {
                    Self::dec_count(counts, *v);
                }
                keep
            });
        }
        if !self.spill_eq.is_empty() {
            let counts = &mut self.spill_val_counts;
            self.spill_eq.retain(|k, v| {
                let keep = other.spill_eq.get(k) == Some(v);
                if !keep {
                    Self::dec_count(counts, *v);
                }
                keep
            });
        }
    }

    fn entry_count(&self) -> usize {
        self.local_eq.len() + self.spill_eq.len()
    }
}

/// Returns `true` for control-barrier opcodes (`Instruction::BARRIER` and
/// `Instruction::SUBGROUP_BARRIER`) that require workgroup-uniform reachability
/// when `supports_shader_barrier_divergence` is `false`.
const fn is_control_barrier_opcode(op: u32) -> bool {
    op == Instruction::BARRIER.opcode() || op == Instruction::SUBGROUP_BARRIER.opcode()
}

fn block_contains_barrier(arena: &AstArena, block_id: NodeId) -> bool {
    for child in arena.iter_block_children(block_id) {
        match arena.get(child) {
            AstNodeData::Operation { inst, .. } if is_control_barrier_opcode(inst.opcode()) => {
                return true;
            }
            AstNodeData::Block { .. } if block_contains_barrier(arena, child) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn is_local_operand(arena: &AstArena, node: NodeId) -> bool {
    matches!(
        arena.get(node),
        AstNodeData::Operand(op) if op.op_type == OperandType::LocalVariable
    )
}

/// Computes the set of `Instruction::BARRIER` statement [`NodeId`]s in
/// `main_block` that are provably workgroup-uniform.
///
/// Only barriers in this set are safe to emit on hosts with
/// `supports_shader_barrier_divergence == false`.
#[must_use]
pub fn analyze_uniform_barriers(arena: &AstArena, main_block: NodeId) -> HashSet<NodeId> {
    analyze_uniform_barriers_with_functions(arena, main_block, &[])
}

/// Detailed uniformity classification returned on the converged fixed-point pass.
#[derive(Debug, Default)]
struct BarrierAnalysis {
    /// `Instruction::BARRIER` statement nodes provably workgroup-uniform.
    uniform_barriers: FastSet<NodeId>,
    /// `If`/`ElseIf`/`Else` blocks whose condition chain itself is provably
    /// workgroup-uniform (independent of earlier divergent exits).
    uniform_cond_blocks: FastSet<NodeId>,
    /// `RETURN`/`DISCARD` statements reached under non-uniform control flow.
    non_uniform_exits: FastSet<NodeId>,
}

/// Computes workgroup-uniform `Instruction::BARRIER` nodes using helper metadata.
///
/// Identifies every `Instruction::BARRIER` statement [`NodeId`] in `main_block`
/// that is provably workgroup-uniform, using helper-function metadata
/// (`functions`) to recognize read-only `cx[UR]` constant-cache loads
/// (`BdaGlobalConstLoad32`), read-only storage buffers, and thread-private
/// register spill slots.
#[must_use]
pub fn analyze_uniform_barriers_with_functions(
    arena: &AstArena,
    main_block: NodeId,
    functions: &[StructuredFunction],
) -> HashSet<NodeId> {
    let analysis = analyze_barriers_detailed(arena, main_block, functions);
    analysis.uniform_barriers.into_iter().collect()
}

fn analyze_barriers_detailed(
    arena: &AstArena,
    main_block: NodeId,
    functions: &[StructuredFunction],
) -> BarrierAnalysis {
    if !block_contains_barrier(arena, main_block) {
        return BarrierAnalysis::default();
    }
    let info = UniformityInfo::analyze(arena, main_block, functions);
    let mut state = PropagationState::default();

    // Every spill slot begins tainted (uninitialized) at function entry until
    // an unconditional workgroup-uniform store overwrites it.
    let initial_tainted_spills: FastSet<SpillSlot> = info
        .written_spill_slots
        .iter()
        .chain(info.atomic_spill_slots.iter())
        .copied()
        .collect();

    // Monotonic fixed-point iteration: each pass can only add to
    // `non_uniform_locals` and `non_uniform_loops`, both bounded by the arena
    // node count, so termination is guaranteed. Flow-sensitive spill-slot
    // taint is recomputed monotonically on every pass from
    // `initial_tainted_spills`.
    let mut tainted_spills = FastSet::default();
    loop {
        let prev_locals = state.non_uniform_locals.len();
        let prev_loops = state.non_uniform_loops.len();

        tainted_spills.clone_from(&initial_tainted_spills);
        let mut aliases = AliasState::default();
        let _ = walk_block(
            arena,
            main_block,
            true,
            false,
            &info,
            &mut state,
            &mut tainted_spills,
            &mut aliases,
            None,
        );

        if state.non_uniform_locals.len() == prev_locals
            && state.non_uniform_loops.len() == prev_loops
        {
            break;
        }
    }

    let mut analysis = BarrierAnalysis::default();
    tainted_spills.clone_from(&initial_tainted_spills);
    let mut aliases = AliasState::default();
    let _ = walk_block(
        arena,
        main_block,
        true,
        false,
        &info,
        &mut state,
        &mut tainted_spills,
        &mut aliases,
        Some(&mut analysis),
    );
    analysis
}

/// Control-flow side effects observed while walking a block during fixed-point
/// taint propagation.
#[derive(Debug, Default)]
struct WalkEffects {
    /// A `return` or `discard` executed under a non-uniform control-flow path
    /// (so lanes may have diverged permanently after this block).
    divergent_exit: bool,
    /// A `break` or `continue` targeting an enclosing loop executed under a
    /// non-uniform control-flow path.
    divergent_loop_jump: bool,
    /// Union of `tainted_spills` at every `LOOP_BREAK` targeting the enclosing
    /// loop.
    break_spills: FastSet<SpillSlot>,
    /// Union of `tainted_spills` at every `LOOP_CONTINUE` targeting the
    /// enclosing loop.
    continue_spills: FastSet<SpillSlot>,
    /// Intersection of `AliasState` at every `LOOP_BREAK` targeting the
    /// enclosing loop.
    break_aliases: Option<AliasState>,
    /// Intersection of `AliasState` at every `LOOP_CONTINUE` targeting the
    /// enclosing loop.
    continue_aliases: Option<AliasState>,
}

fn intersect_opt_aliases(dst: &mut Option<AliasState>, src: &AliasState) {
    match dst {
        Some(existing) => existing.intersect_with(src),
        None => *dst = Some(src.clone()),
    }
}

/// Like [`intersect_opt_aliases`], for a `src` that is not needed anymore.
fn merge_opt_aliases(dst: &mut Option<AliasState>, src: Option<AliasState>) {
    match (dst.as_mut(), src) {
        (Some(existing), Some(src)) => existing.intersect_with(&src),
        (None, src) => *dst = src,
        (Some(_), None) => {}
    }
}

/// Adds `other` to `spills`, moving the larger of both sets instead of copying it.
fn merge_spills(spills: &mut FastSet<SpillSlot>, mut other: FastSet<SpillSlot>) {
    if spills.len() < other.len() {
        mem::swap(spills, &mut other);
    }
    spills.extend(other);
}

impl WalkEffects {
    fn merge(&mut self, other: Self) {
        self.divergent_exit |= other.divergent_exit;
        self.divergent_loop_jump |= other.divergent_loop_jump;
        merge_spills(&mut self.break_spills, other.break_spills);
        merge_spills(&mut self.continue_spills, other.continue_spills);
        merge_opt_aliases(&mut self.break_aliases, other.break_aliases);
        merge_opt_aliases(&mut self.continue_aliases, other.continue_aliases);
    }
}

/// Active `If` / `ElseIf` / `Else` chain state for flow-sensitive spill-slot
/// join, must-equal alias intersection, and condition-chain uniformity.
///
/// Holds the state of the enclosing walk until [`flush_if_chain`] puts back the
/// joined one.
struct IfChainState {
    cond_chain_uniform: bool,
    pre_spills: FastSet<SpillSlot>,
    join_spills: FastSet<SpillSlot>,
    pre_aliases: AliasState,
    join_aliases: AliasState,
    has_else: bool,
}

fn flush_if_chain(
    if_chain: &mut Option<IfChainState>,
    tainted_spills: &mut FastSet<SpillSlot>,
    aliases: &mut AliasState,
) {
    if let Some(mut chain) = if_chain.take() {
        if !chain.has_else {
            merge_spills(&mut chain.join_spills, chain.pre_spills);
            chain.join_aliases.intersect_with(&chain.pre_aliases);
        }
        *tainted_spills = chain.join_spills;
        *aliases = chain.join_aliases;
    }
}

/// Walks `block_id`, propagating flow-insensitive taint for `LocalVariable`s
/// and loops alongside flow-sensitive strong-update taint for thread-private
/// register spill slots and must-equal alias tracking for divergent register
/// save/restore pairs.
///
/// When `out_analysis` is `Some`, records every `Instruction::BARRIER` reached
/// under proven workgroup-uniform control flow with no preceding divergent
/// exit, uniform `If`/`ElseIf`/`Else` condition chains, and non-uniform exits
/// (used on the final converged pass).
#[allow(clippy::too_many_arguments)]
fn walk_block(
    arena: &AstArena,
    block_id: NodeId,
    enclosing_uniform: bool,
    mut divergently_exited: bool,
    info: &UniformityInfo,
    state: &mut PropagationState,
    tainted_spills: &mut FastSet<SpillSlot>,
    aliases: &mut AliasState,
    mut out_analysis: Option<&mut BarrierAnalysis>,
) -> WalkEffects {
    let mut effects = WalkEffects::default();
    let mut if_chain: Option<IfChainState> = None;

    for child in arena.iter_block_children(block_id) {
        let cur_uniform = enclosing_uniform && !divergently_exited;
        match arena.get(child) {
            AstNodeData::Block {
                block_type,
                condition,
                ..
            } => {
                let block_type = *block_type;
                let condition = *condition;

                match block_type {
                    AstBlockType::If => {
                        flush_if_chain(&mut if_chain, tainted_spills, aliases);
                        let cond_uniform = condition
                            .is_none_or(|c| is_expr_uniform(arena, c, info, state, tainted_spills));
                        if cond_uniform {
                            if let Some(res) = out_analysis.as_deref_mut() {
                                res.uniform_cond_blocks.insert(child);
                            }
                        }
                        let pre_spills = mem::take(tainted_spills);
                        let pre_aliases = mem::take(aliases);
                        let mut branch_spills = pre_spills.clone();
                        let mut branch_aliases = pre_aliases.clone();
                        let child_uniform = cur_uniform && cond_uniform;
                        let sub = walk_block(
                            arena,
                            child,
                            child_uniform,
                            divergently_exited,
                            info,
                            state,
                            &mut branch_spills,
                            &mut branch_aliases,
                            out_analysis.as_deref_mut(),
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                        if_chain = Some(IfChainState {
                            cond_chain_uniform: cond_uniform,
                            pre_spills,
                            join_spills: branch_spills,
                            pre_aliases,
                            join_aliases: branch_aliases,
                            has_else: false,
                        });
                    }
                    AstBlockType::ElseIf => {
                        let (prev_cond_uniform, mut branch_spills, mut branch_aliases) =
                            if_chain.as_ref().map_or_else(
                                || (true, mem::take(tainted_spills), mem::take(aliases)),
                                |chain| {
                                    (
                                        chain.cond_chain_uniform,
                                        chain.pre_spills.clone(),
                                        chain.pre_aliases.clone(),
                                    )
                                },
                            );
                        let cond_uniform = condition
                            .is_none_or(|c| is_expr_uniform(arena, c, info, state, &branch_spills));
                        let chain_uniform = prev_cond_uniform && cond_uniform;
                        if chain_uniform {
                            if let Some(res) = out_analysis.as_deref_mut() {
                                res.uniform_cond_blocks.insert(child);
                            }
                        }
                        let child_uniform = cur_uniform && chain_uniform;
                        let sub = walk_block(
                            arena,
                            child,
                            child_uniform,
                            divergently_exited,
                            info,
                            state,
                            &mut branch_spills,
                            &mut branch_aliases,
                            out_analysis.as_deref_mut(),
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                        if let Some(ref mut chain) = if_chain {
                            chain.cond_chain_uniform = chain_uniform;
                            merge_spills(&mut chain.join_spills, branch_spills);
                            chain.join_aliases.intersect_with(&branch_aliases);
                        } else {
                            *tainted_spills = branch_spills;
                            *aliases = branch_aliases;
                        }
                    }
                    AstBlockType::Else => {
                        // Nothing follows in the chain, so its initial state can
                        // be moved.
                        let (prev_cond_uniform, mut branch_spills, mut branch_aliases) =
                            if_chain.as_mut().map_or_else(
                                || (true, mem::take(tainted_spills), mem::take(aliases)),
                                |chain| {
                                    (
                                        chain.cond_chain_uniform,
                                        mem::take(&mut chain.pre_spills),
                                        mem::take(&mut chain.pre_aliases),
                                    )
                                },
                            );
                        if prev_cond_uniform {
                            if let Some(res) = out_analysis.as_deref_mut() {
                                res.uniform_cond_blocks.insert(child);
                            }
                        }
                        let child_uniform = cur_uniform && prev_cond_uniform;
                        let sub = walk_block(
                            arena,
                            child,
                            child_uniform,
                            divergently_exited,
                            info,
                            state,
                            &mut branch_spills,
                            &mut branch_aliases,
                            out_analysis.as_deref_mut(),
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                        if let Some(ref mut chain) = if_chain {
                            merge_spills(&mut chain.join_spills, branch_spills);
                            chain.join_aliases.intersect_with(&branch_aliases);
                            chain.has_else = true;
                        } else {
                            *tainted_spills = branch_spills;
                            *aliases = branch_aliases;
                        }
                        flush_if_chain(&mut if_chain, tainted_spills, aliases);
                    }
                    AstBlockType::DoWhile | AstBlockType::While => {
                        flush_if_chain(&mut if_chain, tainted_spills, aliases);
                        // Compute the flow-sensitive fixed point across loop
                        // back-edges (`loop_in` grows monotonically while
                        // `loop_aliases` shrinks monotonically).
                        let mut loop_in = mem::take(tainted_spills);
                        let mut loop_aliases = mem::take(aliases);
                        let mut body_spills = FastSet::default();
                        let mut body_aliases = AliasState::default();
                        let final_sub = loop {
                            let cond_uniform = condition
                                .is_none_or(|c| is_expr_uniform(arena, c, info, state, &loop_in));
                            if !cur_uniform || !cond_uniform {
                                state.non_uniform_loops.insert(child);
                            }
                            let loop_uniform = cur_uniform
                                && cond_uniform
                                && !state.non_uniform_loops.contains(&child);
                            body_spills.clone_from(&loop_in);
                            body_aliases.clone_from(&loop_aliases);
                            let sub = walk_block(
                                arena,
                                child,
                                loop_uniform,
                                divergently_exited,
                                info,
                                state,
                                &mut body_spills,
                                &mut body_aliases,
                                None,
                            );
                            if sub.divergent_loop_jump || sub.divergent_exit {
                                state.non_uniform_loops.insert(child);
                            }
                            let prev_spill_len = loop_in.len();
                            let prev_alias_len = loop_aliases.entry_count();
                            loop_in.extend(body_spills.iter().copied());
                            loop_in.extend(sub.continue_spills.iter().copied());
                            loop_aliases.intersect_with(&body_aliases);
                            if let Some(ref ca) = sub.continue_aliases {
                                loop_aliases.intersect_with(ca);
                            }
                            if loop_in.len() == prev_spill_len
                                && loop_aliases.entry_count() == prev_alias_len
                            {
                                break sub;
                            }
                        };

                        // Re-check condition against the converged `loop_in`
                        // and collect barriers once on the converged pass.
                        let cond_uniform = condition
                            .is_none_or(|c| is_expr_uniform(arena, c, info, state, &loop_in));
                        if !cur_uniform || !cond_uniform {
                            state.non_uniform_loops.insert(child);
                        }
                        let loop_uniform = cur_uniform
                            && cond_uniform
                            && !state.non_uniform_loops.contains(&child);
                        let is_while = block_type == AstBlockType::While;
                        if let Some(res) = out_analysis.as_deref_mut() {
                            // Only one of both states is needed after the loop.
                            let (collect_spills, collect_aliases) = if is_while {
                                body_spills.clone_from(&loop_in);
                                body_aliases.clone_from(&loop_aliases);
                                (&mut body_spills, &mut body_aliases)
                            } else {
                                (&mut loop_in, &mut loop_aliases)
                            };
                            let _ = walk_block(
                                arena,
                                child,
                                loop_uniform,
                                divergently_exited,
                                info,
                                state,
                                collect_spills,
                                collect_aliases,
                                Some(res),
                            );
                        }

                        if final_sub.divergent_exit {
                            divergently_exited = true;
                            effects.divergent_exit = true;
                        }

                        // Compute post-loop spill taint and aliases.
                        (*tainted_spills, *aliases) = if is_while {
                            (loop_in, loop_aliases)
                        } else {
                            (body_spills, body_aliases)
                        };
                        merge_spills(tainted_spills, final_sub.break_spills);
                        if let Some(ref ba) = final_sub.break_aliases {
                            aliases.intersect_with(ba);
                        }
                        // `break`/`continue` only target this loop, not outer loops.
                    }
                    AstBlockType::Main => {
                        flush_if_chain(&mut if_chain, tainted_spills, aliases);
                        let sub = walk_block(
                            arena,
                            child,
                            cur_uniform,
                            divergently_exited,
                            info,
                            state,
                            tainted_spills,
                            aliases,
                            out_analysis.as_deref_mut(),
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                    }
                }
            }
            AstNodeData::Assignment {
                destination,
                source,
            } => {
                flush_if_chain(&mut if_chain, tainted_spills, aliases);
                let dst = *destination;
                let src = *source;
                let rhs_canonical = aliases.resolve_rhs_local(arena, src, info);
                let is_identity_restore = is_local_operand(arena, dst)
                    && rhs_canonical.is_some_and(|canon| {
                        canon == aliases.canonical_local(dst)
                            && !state.non_uniform_locals.contains(&canon)
                    });
                if !is_identity_restore {
                    if !cur_uniform || !is_expr_uniform(arena, src, info, state, tainted_spills) {
                        mark_operand_non_uniform(arena, dst, &mut state.non_uniform_locals);
                    }
                    if is_local_operand(arena, dst) {
                        aliases.invalidate_local(dst);
                        if let Some(canon) = rhs_canonical {
                            if canon != dst && !state.non_uniform_locals.contains(&canon) {
                                aliases.set_local_eq(dst, canon);
                            }
                        }
                    }
                }
                // Calls with both a return value and out-parameters appear on
                // the RHS of an Assignment; taint only their out-parameters
                // (`sources[sources_count..]`), never by-value `in_arguments`.
                if let AstNodeData::Operation {
                    inst,
                    sources,
                    sources_count,
                    ..
                } = arena.get(src)
                {
                    if inst.opcode() == Instruction::CALL.opcode() {
                        let out_start = (*sources_count).min(sources.len());
                        let out_args: Vec<NodeId> = sources[out_start..].to_vec();
                        for arg in out_args {
                            mark_operand_non_uniform(arena, arg, &mut state.non_uniform_locals);
                            if is_local_operand(arena, arg) {
                                aliases.invalidate_local(arg);
                            }
                        }
                    }
                }
            }
            AstNodeData::Operation {
                inst,
                storage_kind,
                sources,
                sources_count,
                ..
            } => {
                flush_if_chain(&mut if_chain, tainted_spills, aliases);
                let op = inst.opcode();
                let storage_kind = *storage_kind;
                if is_control_barrier_opcode(op) {
                    if cur_uniform {
                        if let Some(res) = out_analysis.as_deref_mut() {
                            res.uniform_barriers.insert(child);
                        }
                    }
                } else if op == Instruction::RETURN.opcode() || op == Instruction::DISCARD.opcode()
                {
                    if !cur_uniform {
                        divergently_exited = true;
                        effects.divergent_exit = true;
                        if let Some(res) = out_analysis.as_deref_mut() {
                            res.non_uniform_exits.insert(child);
                        }
                    }
                } else if op == Instruction::LOOP_BREAK.opcode() {
                    effects.break_spills.extend(tainted_spills.iter().copied());
                    intersect_opt_aliases(&mut effects.break_aliases, aliases);
                    if !cur_uniform {
                        effects.divergent_loop_jump = true;
                    }
                } else if op == Instruction::LOOP_CONTINUE.opcode() {
                    effects
                        .continue_spills
                        .extend(tainted_spills.iter().copied());
                    intersect_opt_aliases(&mut effects.continue_aliases, aliases);
                    if !cur_uniform {
                        effects.divergent_loop_jump = true;
                    }
                } else if op == Instruction::CALL.opcode() {
                    // Both SPIR-V and GLSL pass `in_arguments` (`sources[1..sources_count]`)
                    // by value; only `out_arguments` (`sources[sources_count..]`) are
                    // passed by pointer and can be mutated by the callee.
                    let out_start = (*sources_count).min(sources.len());
                    let out_args: Vec<NodeId> = sources[out_start..].to_vec();
                    for arg in out_args {
                        mark_operand_non_uniform(arena, arg, &mut state.non_uniform_locals);
                        if is_local_operand(arena, arg) {
                            aliases.invalidate_local(arg);
                        }
                    }
                } else if op == Instruction::STORE.opcode()
                    && matches!(
                        storage_kind,
                        StorageKind::LocalMemory | StorageKind::SharedMemory
                    )
                {
                    let in_count = (*sources_count).min(sources.len());
                    if in_count >= 3 {
                        let word_off = sources[1];
                        let val_node = sources[2];
                        if let Some(slot) = resolve_spill_slot(arena, storage_kind, word_off, info)
                        {
                            if info.atomic_spill_slots.contains(&slot)
                                || !cur_uniform
                                || !is_expr_uniform(arena, val_node, info, state, tainted_spills)
                            {
                                tainted_spills.insert(slot);
                            } else {
                                // Unconditional workgroup-uniform write to a
                                // provably disjoint per-thread spill slot
                                // performs a strong update, clearing any
                                // earlier non-uniform reuse of the same slot.
                                tainted_spills.remove(&slot);
                            }
                            if info.atomic_spill_slots.contains(&slot) {
                                aliases.remove_spill_eq(&slot);
                            } else if let Some(canon) =
                                aliases.resolve_rhs_local(arena, val_node, info)
                            {
                                if state.non_uniform_locals.contains(&canon) {
                                    aliases.remove_spill_eq(&slot);
                                } else {
                                    aliases.set_spill_eq(slot, canon);
                                }
                            } else {
                                aliases.remove_spill_eq(&slot);
                            }
                        }
                    }
                }
            }
            AstNodeData::TextureOperation { .. }
            | AstNodeData::Comment(_)
            | AstNodeData::Operand(_) => {
                flush_if_chain(&mut if_chain, tainted_spills, aliases);
            }
        }
    }

    flush_if_chain(&mut if_chain, tainted_spills, aliases);
    effects
}

fn mark_operand_non_uniform(
    arena: &AstArena,
    node: NodeId,
    non_uniform_locals: &mut FastSet<NodeId>,
) {
    if let AstNodeData::Operand(op) = arena.get(node) {
        if op.op_type == OperandType::LocalVariable {
            non_uniform_locals.insert(node);
        }
    }
}

/// Returns `true` iff `node` is provably workgroup-uniform given the current
/// taint state and flow-sensitive `tainted_spills`.
fn is_expr_uniform(
    arena: &AstArena,
    node: NodeId,
    info: &UniformityInfo,
    state: &PropagationState,
    tainted_spills: &FastSet<SpillSlot>,
) -> bool {
    match arena.get(node) {
        AstNodeData::Operand(op) => match op.op_type {
            OperandType::Constant | OperandType::ConstantBuffer | OperandType::Undefined => true,
            OperandType::LocalVariable => !state.non_uniform_locals.contains(&node),
            OperandType::Argument | OperandType::Label | OperandType::Register => false,
        },
        AstNodeData::Operation {
            inst,
            storage_kind,
            sources,
            sources_count,
            ..
        } => {
            let op = inst.opcode();
            let in_count = (*sources_count).min(sources.len());
            if op == Instruction::LOAD.opcode() {
                return is_load_uniform(
                    arena,
                    *storage_kind,
                    &sources[..in_count],
                    info,
                    state,
                    tainted_spills,
                );
            }
            if op == Instruction::CALL.opcode() {
                if in_count >= 1 && sources.len() == in_count {
                    if let AstNodeData::Operand(fn_op) = arena.get(sources[0]) {
                        if fn_op.op_type == OperandType::Constant
                            && info.uniform_return_funcs.contains(&fn_op.value)
                        {
                            return sources[1..in_count]
                                .iter()
                                .all(|&s| is_expr_uniform(arena, s, info, state, tainted_spills));
                        }
                    }
                }
                return false;
            }
            if !is_pure_uniform_op(op) {
                return false;
            }
            sources[..in_count]
                .iter()
                .all(|&s| is_expr_uniform(arena, s, info, state, tainted_spills))
        }
        AstNodeData::TextureOperation { .. }
        | AstNodeData::Block { .. }
        | AstNodeData::Assignment { .. }
        | AstNodeData::Comment(_) => false,
    }
}

/// Returns `true` iff a `LOAD` from `storage_kind` with `sources` produces a
/// workgroup-uniform value.
fn is_load_uniform(
    arena: &AstArena,
    storage_kind: StorageKind,
    sources: &[NodeId],
    info: &UniformityInfo,
    state: &PropagationState,
    tainted_spills: &FastSet<SpillSlot>,
) -> bool {
    match storage_kind {
        StorageKind::ConstantBuffer => sources
            .iter()
            .all(|&s| is_expr_uniform(arena, s, info, state, tainted_spills)),
        StorageKind::LocalMemory => sources.get(1).is_some_and(|&word_off| {
            resolve_spill_slot(arena, StorageKind::LocalMemory, word_off, info).is_some_and(
                |slot| info.written_spill_slots.contains(&slot) && !tainted_spills.contains(&slot),
            )
        }),
        // In a data-race-free compute shader, reading a workgroup-uniform
        // offset from workgroup shared memory yields the same value for every
        // active invocation in the workgroup (e.g. thread 0 initializes a
        // workgroup header/batch slot in shared memory followed by `BAR.SYNC`,
        // then all threads read that slot to drive a uniform loop or break).
        // Additionally, when the guest shader compiler spills uniform loop
        // state into a provably disjoint per-thread shared-memory frame
        // (`(tid_linear * stride + base + slot) >> 2`), reading a slot whose
        // reaching writes are all workgroup-uniform is also uniform.
        StorageKind::SharedMemory => {
            if sources
                .iter()
                .all(|&s| is_expr_uniform(arena, s, info, state, tainted_spills))
            {
                return true;
            }
            sources.get(1).is_some_and(|&word_off| {
                resolve_spill_slot(arena, StorageKind::SharedMemory, word_off, info).is_some_and(
                    |slot| {
                        info.written_spill_slots.contains(&slot) && !tainted_spills.contains(&slot)
                    },
                )
            })
        }
        StorageKind::StorageBuffer => {
            if info.has_any_bda_write || info.has_dynamic_ssbo_write {
                return false;
            }
            let Some(&binding_node) = sources.first() else {
                return false;
            };
            let AstNodeData::Operand(binding_op) = arena.get(binding_node) else {
                return false;
            };
            if binding_op.op_type != OperandType::Constant
                || info.written_ssbos.contains(&binding_op.value)
            {
                return false;
            }
            sources[1..]
                .iter()
                .all(|&s| is_expr_uniform(arena, s, info, state, tainted_spills))
        }
        StorageKind::Input => {
            let Some(&var_node) = sources.first() else {
                return false;
            };
            let AstNodeData::Operand(var_op) = arena.get(var_node) else {
                return false;
            };
            if var_op.op_type != OperandType::Constant {
                return false;
            }
            let Some(io_var) = IoVariable::from_i32(var_op.value) else {
                return false;
            };
            let var_uniform = matches!(
                io_var,
                IoVariable::CtaId
                    | IoVariable::BaseInstance
                    | IoVariable::BaseVertex
                    | IoVariable::DrawIndex
                    | IoVariable::PatchVertices
            );
            var_uniform
                && sources[1..]
                    .iter()
                    .all(|&s| is_expr_uniform(arena, s, info, state, tainted_spills))
        }
        _ => false,
    }
}

/// Conservative allowlist of pure, lane-independent scalar instructions: if
/// every input operand is workgroup-uniform, the result is workgroup-uniform.
const fn is_pure_uniform_op(op: u32) -> bool {
    matches!(
        op,
        x if x == Instruction::ABSOLUTE.opcode()
            || x == Instruction::ADD.opcode()
            || x == Instruction::BITFIELD_EXTRACT_S32.opcode()
            || x == Instruction::BITFIELD_EXTRACT_U32.opcode()
            || x == Instruction::BITFIELD_INSERT.opcode()
            || x == Instruction::BITFIELD_REVERSE.opcode()
            || x == Instruction::BIT_COUNT.opcode()
            || x == Instruction::BITWISE_AND.opcode()
            || x == Instruction::BITWISE_EXCLUSIVE_OR.opcode()
            || x == Instruction::BITWISE_NOT.opcode()
            || x == Instruction::BITWISE_OR.opcode()
            || x == Instruction::CEILING.opcode()
            || x == Instruction::CLAMP.opcode()
            || x == Instruction::CLAMP_U32.opcode()
            || x == Instruction::COMPARE_EQUAL.opcode()
            || x == Instruction::COMPARE_GREATER.opcode()
            || x == Instruction::COMPARE_GREATER_OR_EQUAL.opcode()
            || x == Instruction::COMPARE_GREATER_OR_EQUAL_U32.opcode()
            || x == Instruction::COMPARE_GREATER_U32.opcode()
            || x == Instruction::COMPARE_LESS.opcode()
            || x == Instruction::COMPARE_LESS_OR_EQUAL.opcode()
            || x == Instruction::COMPARE_LESS_OR_EQUAL_U32.opcode()
            || x == Instruction::COMPARE_LESS_U32.opcode()
            || x == Instruction::COMPARE_NOT_EQUAL.opcode()
            || x == Instruction::CONDITIONAL_SELECT.opcode()
            || x == Instruction::CONVERT_FP32_TO_FP64.opcode()
            || x == Instruction::CONVERT_FP64_TO_FP32.opcode()
            || x == Instruction::CONVERT_FP32_TO_S32.opcode()
            || x == Instruction::CONVERT_FP32_TO_U32.opcode()
            || x == Instruction::CONVERT_FP64_TO_S32.opcode()
            || x == Instruction::CONVERT_FP64_TO_U32.opcode()
            || x == Instruction::CONVERT_S32_TO_FP32.opcode()
            || x == Instruction::CONVERT_S32_TO_FP64.opcode()
            || x == Instruction::CONVERT_U32_TO_FP32.opcode()
            || x == Instruction::CONVERT_U32_TO_FP64.opcode()
            || x == Instruction::COPY.opcode()
            || x == Instruction::COSINE.opcode()
            || x == Instruction::DIVIDE.opcode()
            || x == Instruction::EXPONENT_B2.opcode()
            || x == Instruction::FIND_LSB.opcode()
            || x == Instruction::FIND_MSB_S32.opcode()
            || x == Instruction::FIND_MSB_U32.opcode()
            || x == Instruction::FLOOR.opcode()
            || x == Instruction::FUSED_MULTIPLY_ADD.opcode()
            || x == Instruction::IS_NAN.opcode()
            || x == Instruction::LOGARITHM_B2.opcode()
            || x == Instruction::LOGICAL_AND.opcode()
            || x == Instruction::LOGICAL_EXCLUSIVE_OR.opcode()
            || x == Instruction::LOGICAL_NOT.opcode()
            || x == Instruction::LOGICAL_OR.opcode()
            || x == Instruction::MAXIMUM.opcode()
            || x == Instruction::MAXIMUM_U32.opcode()
            || x == Instruction::MINIMUM.opcode()
            || x == Instruction::MINIMUM_U32.opcode()
            || x == Instruction::MODULO.opcode()
            || x == Instruction::MULTIPLY.opcode()
            || x == Instruction::MULTIPLY_HIGH_S32.opcode()
            || x == Instruction::MULTIPLY_HIGH_U32.opcode()
            || x == Instruction::NEGATE.opcode()
            || x == Instruction::PACK_DOUBLE_2X32.opcode()
            || x == Instruction::PACK_HALF_2X16.opcode()
            || x == Instruction::HALF2_ADD.opcode()
            || x == Instruction::HALF2_MUL.opcode()
            || x == Instruction::HALF2_FMA.opcode()
            || x == Instruction::RECIPROCAL_SQUARE_ROOT.opcode()
            || x == Instruction::ROUND.opcode()
            || x == Instruction::SHIFT_LEFT.opcode()
            || x == Instruction::SHIFT_RIGHT_S32.opcode()
            || x == Instruction::SHIFT_RIGHT_U32.opcode()
            || x == Instruction::SINE.opcode()
            || x == Instruction::SQUARE_ROOT.opcode()
            || x == Instruction::SUBTRACT.opcode()
            || x == Instruction::TRUNCATE.opcode()
            || x == Instruction::UNPACK_DOUBLE_2X32.opcode()
            || x == Instruction::UNPACK_HALF_2X16.opcode()
            || x == Instruction::VECTOR_EXTRACT.opcode()
    )
}

// ---------------------------------------------------------------------------
// Structured Barrier Uniformization (`demote_divergent_barriers`)
// ---------------------------------------------------------------------------

/// Internal native `Workgroup` shared-memory variable name used to compute
/// workgroup-wide `any(in_loop)` for uniformized barrier-containing loops.
const WG_ANY_VAR_NAME: &str = "ryu_wg_any";

/// Logical top-level statement unit within a block: keeps an `If` and its
/// consecutive `ElseIf*` / `Else?` siblings inseparable during AST rewrites.
#[derive(Debug, Clone)]
enum StmtItem {
    Single(NodeId),
    IfChain(Vec<NodeId>),
}

impl StmtItem {
    fn first_node(&self) -> NodeId {
        match self {
            Self::Single(n) => *n,
            Self::IfChain(chain) => chain[0],
        }
    }

    fn nodes(&self) -> &[NodeId] {
        match self {
            Self::Single(n) => std::slice::from_ref(n),
            Self::IfChain(chain) => chain.as_slice(),
        }
    }
}

/// Active predicate stack entry maintained during structured barrier
/// uniformization.
///
/// Invariant: every entry pushed onto the stack implies every entry beneath it,
/// and any demoted jump that clears entry `k` also clears `stack[k..]`. Thus
/// the top entry alone is exact for guarding active invocations.
#[derive(Debug, Clone, Copy)]
enum PredEntry {
    /// Function-level `alive` predicate (cleared by `RETURN`).
    Alive(NodeId),
    /// Loop-level `in_loop` predicate (cleared by `RETURN` and `LOOP_BREAK`).
    InLoop(NodeId),
    /// Iteration-level `iter_alive` predicate (cleared by `RETURN`,
    /// `LOOP_BREAK`, and `LOOP_CONTINUE`).
    IterAlive(NodeId),
    /// Demoted non-uniform `If`/`ElseIf`/`Else` branch predicate.
    Branch(NodeId),
}

impl PredEntry {
    const fn node(self) -> NodeId {
        match self {
            Self::Alive(n) | Self::InLoop(n) | Self::IterAlive(n) | Self::Branch(n) => n,
        }
    }
}

fn collect_barriers_in_node(arena: &AstArena, node: NodeId, out: &mut Vec<NodeId>) {
    if !node.is_valid() {
        return;
    }
    match arena.get(node) {
        AstNodeData::Operation { inst, .. } if is_control_barrier_opcode(inst.opcode()) => {
            out.push(node);
        }
        AstNodeData::Block { .. } => {
            for child in arena.iter_block_children(node) {
                collect_barriers_in_node(arena, child, out);
            }
        }
        _ => {}
    }
}

fn node_contains_barrier(arena: &AstArena, node: NodeId) -> bool {
    if !node.is_valid() {
        return false;
    }
    match arena.get(node) {
        AstNodeData::Operation { inst, .. } => is_control_barrier_opcode(inst.opcode()),
        AstNodeData::Block { .. } => block_contains_barrier(arena, node),
        _ => false,
    }
}

fn item_contains_barrier(arena: &AstArena, item: &StmtItem) -> bool {
    item.nodes()
        .iter()
        .any(|&n| node_contains_barrier(arena, n))
}

fn node_contains_non_uniform_barrier(
    arena: &AstArena,
    node: NodeId,
    uniform_barriers: &FastSet<NodeId>,
) -> bool {
    if !node.is_valid() {
        return false;
    }
    match arena.get(node) {
        AstNodeData::Operation { inst, .. } => {
            is_control_barrier_opcode(inst.opcode()) && !uniform_barriers.contains(&node)
        }
        AstNodeData::Block { .. } => arena
            .iter_block_children(node)
            .any(|c| node_contains_non_uniform_barrier(arena, c, uniform_barriers)),
        _ => false,
    }
}

fn item_contains_non_uniform_barrier(
    arena: &AstArena,
    item: &StmtItem,
    uniform_barriers: &FastSet<NodeId>,
) -> bool {
    item.nodes()
        .iter()
        .any(|&n| node_contains_non_uniform_barrier(arena, n, uniform_barriers))
}

fn node_contains_any_in_set(arena: &AstArena, node: NodeId, set: &FastSet<NodeId>) -> bool {
    if !node.is_valid() {
        return false;
    }
    if set.contains(&node) {
        return true;
    }
    if arena.is_block(node) {
        return arena
            .iter_block_children(node)
            .any(|c| node_contains_any_in_set(arena, c, set));
    }
    false
}

fn item_contains_any_in_set(arena: &AstArena, item: &StmtItem, set: &FastSet<NodeId>) -> bool {
    item.nodes()
        .iter()
        .any(|&n| node_contains_any_in_set(arena, n, set))
}

fn node_contains_opcode(arena: &AstArena, node: NodeId, target_opcode: u32) -> bool {
    if !node.is_valid() {
        return false;
    }
    match arena.get(node) {
        AstNodeData::Operation { inst, .. } => inst.opcode() == target_opcode,
        AstNodeData::Block { .. } => arena
            .iter_block_children(node)
            .any(|c| node_contains_opcode(arena, c, target_opcode)),
        _ => false,
    }
}

fn item_contains_opcode(arena: &AstArena, item: &StmtItem, target_opcode: u32) -> bool {
    item.nodes()
        .iter()
        .any(|&n| node_contains_opcode(arena, n, target_opcode))
}

/// Returns `true` if `block` contains a `LOOP_CONTINUE` targeting the loop
/// represented by `block` (ignoring `LOOP_CONTINUE` inside nested loops).
fn block_has_direct_loop_continue(arena: &AstArena, block: NodeId) -> bool {
    for child in arena.iter_block_children(block) {
        match arena.get(child) {
            AstNodeData::Operation { inst, .. }
                if inst.opcode() == Instruction::LOOP_CONTINUE.opcode() =>
            {
                return true;
            }
            AstNodeData::Block { block_type, .. }
                if !matches!(block_type, AstBlockType::DoWhile | AstBlockType::While)
                    && block_has_direct_loop_continue(arena, child) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn group_block_children(arena: &AstArena, block: NodeId) -> Option<Vec<StmtItem>> {
    let mut items = Vec::new();
    for child in arena.iter_block_children(block) {
        if let AstNodeData::Block { block_type, .. } = arena.get(child) {
            match block_type {
                AstBlockType::If => items.push(StmtItem::IfChain(vec![child])),
                AstBlockType::ElseIf | AstBlockType::Else => match items.last_mut() {
                    Some(StmtItem::IfChain(chain)) => chain.push(child),
                    _ => return None,
                },
                AstBlockType::DoWhile | AstBlockType::While | AstBlockType::Main => {
                    items.push(StmtItem::Single(child));
                }
            }
        } else {
            items.push(StmtItem::Single(child));
        }
    }
    Some(items)
}

fn can_clone_expr(arena: &AstArena, node: NodeId) -> bool {
    if !node.is_valid() {
        return false;
    }
    match arena.get(node) {
        AstNodeData::Operand(op) => matches!(
            op.op_type,
            OperandType::Constant
                | OperandType::LocalVariable
                | OperandType::Argument
                | OperandType::Undefined
        ),
        AstNodeData::Operation {
            inst,
            sources,
            sources_count,
            ..
        } => {
            let op = inst.opcode();
            if op == Instruction::STORE.opcode()
                || op == Instruction::CALL.opcode()
                || is_control_barrier_opcode(op)
                || op == Instruction::RETURN.opcode()
                || op == Instruction::DISCARD.opcode()
                || op == Instruction::LOOP_BREAK.opcode()
                || op == Instruction::LOOP_CONTINUE.opcode()
                || inst.is_atomic()
            {
                return false;
            }
            let in_count = (*sources_count).min(sources.len());
            sources[..in_count]
                .iter()
                .all(|&s| can_clone_expr(arena, s))
        }
        _ => false,
    }
}

fn clone_expr(arena: &mut AstArena, node: NodeId) -> NodeId {
    match arena.get(node).clone() {
        AstNodeData::Operand(op) => {
            if op.op_type == OperandType::Constant {
                let copy = arena.alloc_operand(OperandType::Constant, op.value);
                arena.operand_mut(copy).var_type = op.var_type;
                copy
            } else {
                node
            }
        }
        AstNodeData::Operation {
            inst,
            storage_kind,
            force_precise,
            index,
            sources,
            sources_count,
        } => {
            let in_count = sources_count.min(sources.len());
            let mut cloned_sources = Vec::with_capacity(in_count);
            for &s in &sources[..in_count] {
                cloned_sources.push(clone_expr(arena, s));
            }
            arena.alloc_operation(
                inst,
                storage_kind,
                force_precise,
                index,
                cloned_sources,
                in_count,
            )
        }
        _ => unreachable!("pre-flight verified cloneable expression"),
    }
}

fn expr_uses_any_local(arena: &AstArena, node: NodeId, locals: &FastSet<NodeId>) -> bool {
    if !node.is_valid() || locals.is_empty() {
        return false;
    }
    match arena.get(node) {
        AstNodeData::Operand(op) => {
            op.op_type == OperandType::LocalVariable && locals.contains(&node)
        }
        AstNodeData::Operation {
            sources,
            sources_count,
            ..
        }
        | AstNodeData::TextureOperation {
            sources,
            sources_count,
            ..
        } => {
            let in_count = (*sources_count).min(sources.len());
            sources[..in_count]
                .iter()
                .any(|&s| expr_uses_any_local(arena, s, locals))
        }
        _ => false,
    }
}

fn collect_written_locals(arena: &AstArena, node: NodeId, out: &mut FastSet<NodeId>) {
    if !node.is_valid() {
        return;
    }
    match arena.get(node) {
        AstNodeData::Block { .. } => {
            for child in arena.iter_block_children(node) {
                collect_written_locals(arena, child, out);
            }
        }
        AstNodeData::Assignment {
            destination,
            source,
        } => {
            if is_local_operand(arena, *destination) {
                out.insert(*destination);
            }
            collect_written_locals(arena, *source, out);
        }
        AstNodeData::Operation {
            inst,
            sources,
            sources_count,
            ..
        } if inst.opcode() == Instruction::CALL.opcode() => {
            let out_start = (*sources_count).min(sources.len());
            for &arg in &sources[out_start..] {
                if is_local_operand(arena, arg) {
                    out.insert(arg);
                }
            }
        }
        _ => {}
    }
}

/// Conservatively verifies that every construct in `items` can be lowered
/// without corrupting the AST or violating barrier synchronization semantics.
fn preflight_items(
    arena: &AstArena,
    items: &[StmtItem],
    analysis: &BarrierAnalysis,
    loop_depth: usize,
) -> bool {
    for item in items {
        if !preflight_item(arena, item, analysis, loop_depth) {
            return false;
        }
    }
    true
}

fn preflight_item(
    arena: &AstArena,
    item: &StmtItem,
    analysis: &BarrierAnalysis,
    loop_depth: usize,
) -> bool {
    match item {
        StmtItem::Single(node) => match arena.get(*node) {
            AstNodeData::Operation {
                inst,
                sources_count,
                ..
            } => {
                let op = inst.opcode();
                if op == Instruction::DISCARD.opcode() {
                    return false;
                }
                if op == Instruction::RETURN.opcode() && *sources_count != 0 {
                    return false;
                }
                if (op == Instruction::LOOP_BREAK.opcode()
                    || op == Instruction::LOOP_CONTINUE.opcode())
                    && loop_depth == 0
                {
                    return false;
                }
                true
            }
            AstNodeData::Block {
                block_type,
                condition,
                ..
            } => {
                let block_type = *block_type;
                let condition = *condition;
                let Some(children) = group_block_children(arena, *node) else {
                    return false;
                };
                match block_type {
                    AstBlockType::DoWhile | AstBlockType::While => {
                        let has_bar = block_contains_barrier(arena, *node);
                        if has_bar {
                            let Some(cond) = condition else {
                                return false;
                            };
                            if block_type == AstBlockType::While && !can_clone_expr(arena, cond) {
                                return false;
                            }
                            preflight_items(arena, &children, analysis, loop_depth + 1)
                        } else {
                            let has_ret =
                                node_contains_opcode(arena, *node, Instruction::RETURN.opcode());
                            if has_ret && block_type != AstBlockType::DoWhile {
                                return false;
                            }
                            preflight_non_barrier_items(arena, &children, loop_depth + 1)
                        }
                    }
                    AstBlockType::Main => preflight_items(arena, &children, analysis, loop_depth),
                    AstBlockType::If | AstBlockType::ElseIf | AstBlockType::Else => false,
                }
            }
            _ => true,
        },
        StmtItem::IfChain(chain) => {
            let barrier_branches = chain
                .iter()
                .filter(|&&b| block_contains_barrier(arena, b))
                .count();
            if barrier_branches > 1
                && !chain
                    .iter()
                    .all(|b| analysis.uniform_cond_blocks.contains(b))
            {
                // Two or more branches contain barriers under a non-uniform
                // condition; bail out conservatively rather than reordering
                // cross-branch barriers.
                return false;
            }
            for &branch in chain {
                let bt = arena.block_type(branch);
                if matches!(bt, AstBlockType::If | AstBlockType::ElseIf)
                    && arena.block_condition(branch).is_none()
                {
                    return false;
                }
                let Some(children) = group_block_children(arena, branch) else {
                    return false;
                };
                if block_contains_barrier(arena, branch) {
                    if !preflight_items(arena, &children, analysis, loop_depth) {
                        return false;
                    }
                } else if !preflight_non_barrier_items(arena, &children, loop_depth) {
                    return false;
                }
            }
            true
        }
    }
}

fn preflight_non_barrier_items(arena: &AstArena, items: &[StmtItem], loop_depth: usize) -> bool {
    for item in items {
        for &node in item.nodes() {
            match arena.get(node) {
                AstNodeData::Operation {
                    inst,
                    sources_count,
                    ..
                } => {
                    let op = inst.opcode();
                    if op == Instruction::DISCARD.opcode() {
                        return false;
                    }
                    if op == Instruction::RETURN.opcode() && *sources_count != 0 {
                        return false;
                    }
                    if (op == Instruction::LOOP_BREAK.opcode()
                        || op == Instruction::LOOP_CONTINUE.opcode())
                        && loop_depth == 0
                    {
                        return false;
                    }
                }
                AstNodeData::Block { block_type, .. } => {
                    let bt = *block_type;
                    let is_loop = matches!(bt, AstBlockType::DoWhile | AstBlockType::While);
                    if is_loop
                        && bt != AstBlockType::DoWhile
                        && node_contains_opcode(arena, node, Instruction::RETURN.opcode())
                    {
                        return false;
                    }
                    let Some(children) = group_block_children(arena, node) else {
                        return false;
                    };
                    let next_depth = loop_depth + usize::from(is_loop);
                    if !preflight_non_barrier_items(arena, &children, next_depth) {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Stateful AST rewriter for [`demote_divergent_barriers`].
struct BarrierUniformizer<'a> {
    arena: &'a mut AstArena,
    main_locals: &'a mut HashSet<NodeId>,
    io_definitions: &'a mut HashSet<IoDefinition>,
    properties: &'a mut ShaderProperties,
    analysis: &'a BarrierAnalysis,
    local_size: [i32; 3],
    /// Stack of active boolean predicates (invariant: top implies all below).
    pred_stack: Vec<PredEntry>,
    /// Lazily allocated 4-byte native `Workgroup` `u32` flag (`ryu_wg_any`).
    wg_any_id: Option<i32>,
    /// True if `ryu_wg_any` was read since the last unconditional barrier.
    wg_any_dirty_read: bool,
    /// Locals written inside any predicated `if (pred)` wrapper emitted so far.
    wrapped_assigned_locals: FastSet<NodeId>,
}

/// Result of lowering a sequence of statements inside a block.
struct SequenceOutcome {
    /// True if any demoted jump cleared an outer predicate below the stack
    /// depth at entry to the sequence.
    cleared_outer_pred: bool,
    /// Number of direct unconditional `Instruction::BARRIER` statements
    /// emitted directly into `target_block` since the last `ryu_wg_any` read.
    direct_barriers_since_wg_read: usize,
    /// Most recent direct `Instruction::BARRIER` in `target_block` since the
    /// last `ryu_wg_any` read.
    last_direct_barrier: Option<NodeId>,
}

impl BarrierUniformizer<'_> {
    fn alloc_bool_local(&mut self) -> NodeId {
        let id = self.arena.alloc_local(AggregateType::BOOL);
        self.main_locals.insert(id);
        id
    }

    fn alloc_bool_const(&mut self, value: bool) -> NodeId {
        let c = self
            .arena
            .alloc_operand(OperandType::Constant, i32::from(value));
        self.arena.operand_mut(c).var_type = AggregateType::BOOL;
        c
    }

    fn emit_assign_bool(&mut self, block: NodeId, dst: NodeId, value: bool) {
        let c = self.alloc_bool_const(value);
        let asg = self.arena.alloc_assignment(dst, c);
        self.arena.block_add(block, asg);
    }

    fn alloc_barrier_node(&mut self) -> NodeId {
        self.arena
            .alloc_operation(Instruction::BARRIER, StorageKind::None, false, 0, vec![], 0)
    }

    fn current_pred(&self) -> Option<NodeId> {
        self.pred_stack.last().map(|e| e.node())
    }

    fn ensure_wg_any(&mut self) -> i32 {
        if let Some(id) = self.wg_any_id {
            return id;
        }
        let id = self
            .properties
            .add_native_shared_memory(MemoryDefinition::new(
                WG_ANY_VAR_NAME.to_owned(),
                AggregateType::U32,
                1,
            ));
        if self.local_size[0] != 1 || self.local_size[1] != 1 || self.local_size[2] != 1 {
            self.io_definitions.insert(IoDefinition::simple(
                StorageKind::Input,
                IoVariable::ThreadId,
            ));
        }
        self.wg_any_id = Some(id);
        id
    }

    fn build_is_leader_cond(&mut self) -> Option<NodeId> {
        let mut terms = Vec::new();
        for (comp, &size) in self.local_size.iter().enumerate() {
            if size != 1 {
                let var_node = self
                    .arena
                    .alloc_operand(OperandType::Constant, IoVariable::ThreadId as i32);
                let comp_node = self.arena.alloc_operand(OperandType::Constant, comp as i32);
                let ld = self.arena.alloc_operation(
                    Instruction::LOAD,
                    StorageKind::Input,
                    false,
                    0,
                    vec![var_node, comp_node],
                    2,
                );
                terms.push(ld);
            }
        }
        let first = *terms.first()?;
        let mut acc = first;
        for &t in &terms[1..] {
            acc = self.arena.alloc_operation(
                Instruction::BITWISE_OR,
                StorageKind::None,
                false,
                0,
                vec![acc, t],
                2,
            );
        }
        let c0 = self.arena.alloc_operand(OperandType::Constant, 0);
        Some(self.arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![acc, c0],
            2,
        ))
    }

    fn build_reset_wg_any(&mut self, wg_any_id: i32) -> NodeId {
        let id_node = self.arena.alloc_operand(OperandType::Constant, wg_any_id);
        let c0 = self.arena.alloc_operand(OperandType::Constant, 0);
        let st = self.arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![id_node, c0],
            2,
        );
        if let Some(cond) = self.build_is_leader_cond() {
            let if_blk = self.arena.alloc_block(AstBlockType::If, Some(cond));
            self.arena.block_add(if_blk, st);
            if_blk
        } else {
            st
        }
    }

    fn build_mark_wg_any(&mut self, wg_any_id: i32, in_loop: NodeId) -> NodeId {
        let if_blk = self.arena.alloc_block(AstBlockType::If, Some(in_loop));
        let id_node = self.arena.alloc_operand(OperandType::Constant, wg_any_id);
        let c1 = self.arena.alloc_operand(OperandType::Constant, 1);
        let atom = self.arena.alloc_operation(
            Instruction::ATOMIC_OR,
            StorageKind::SharedMemory,
            false,
            0,
            vec![id_node, c1],
            2,
        );
        self.arena.block_add(if_blk, atom);
        if_blk
    }

    fn build_wg_any_ne_zero(&mut self, wg_any_id: i32) -> NodeId {
        let id_node = self.arena.alloc_operand(OperandType::Constant, wg_any_id);
        let ld = self.arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![id_node],
            1,
        );
        let c0 = self.arena.alloc_operand(OperandType::Constant, 0);
        self.arena.alloc_operation(
            Instruction::COMPARE_NOT_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![ld, c0],
            2,
        )
    }

    /// Returns the index in `pred_stack` of the lowest entry cleared by `opcode`,
    /// or `None` if `opcode` is not a jump targeting `pred_stack`.
    fn jump_clear_index(&self, opcode: u32, non_barrier_loop_depth: usize) -> Option<usize> {
        if opcode == Instruction::RETURN.opcode() {
            (!self.pred_stack.is_empty()).then_some(0)
        } else if non_barrier_loop_depth == 0 && opcode == Instruction::LOOP_BREAK.opcode() {
            self.pred_stack
                .iter()
                .rposition(|e| matches!(e, PredEntry::InLoop(_)))
        } else if non_barrier_loop_depth == 0 && opcode == Instruction::LOOP_CONTINUE.opcode() {
            self.pred_stack
                .iter()
                .rposition(|e| matches!(e, PredEntry::IterAlive(_)))
        } else {
            None
        }
    }

    /// Emits `pred = false;` assignments for `pred_stack[clear_from..]`.
    fn build_clear_stmts(&mut self, clear_from: usize) -> Vec<NodeId> {
        let targets: Vec<NodeId> = self.pred_stack[clear_from..]
            .iter()
            .rev()
            .map(|e| e.node())
            .collect();
        let mut stmts = Vec::with_capacity(targets.len());
        for dst in targets {
            let c_false = self.alloc_bool_const(false);
            stmts.push(self.arena.alloc_assignment(dst, c_false));
        }
        stmts
    }

    /// Demotes `RETURN` (always) and `LOOP_BREAK`/`LOOP_CONTINUE` (when
    /// `non_barrier_loop_depth == 0`) inside a non-barrier block `block`.
    ///
    /// Returns the lowest `pred_stack` index cleared inside `block`, if any.
    fn demote_jumps_in_non_barrier_block(
        &mut self,
        block: NodeId,
        non_barrier_loop_depth: usize,
    ) -> Option<usize> {
        let items = group_block_children(self.arena, block)?;
        let mut min_cleared: Option<usize> = None;

        for (idx, item) in items.iter().enumerate() {
            match item {
                StmtItem::Single(node) => {
                    let op_opt = match self.arena.get(*node) {
                        AstNodeData::Operation { inst, .. } => Some(inst.opcode()),
                        _ => None,
                    };
                    if let Some(op) = op_opt {
                        if let Some(clear_from) = self.jump_clear_index(op, non_barrier_loop_depth)
                        {
                            min_cleared =
                                Some(min_cleared.map_or(clear_from, |m| m.min(clear_from)));
                            let stmts = self.build_clear_stmts(clear_from);
                            for s in stmts {
                                self.arena.block_add_before(block, *node, s);
                            }
                            if non_barrier_loop_depth > 0 && op == Instruction::RETURN.opcode() {
                                let brk = self.arena.alloc_operation(
                                    Instruction::LOOP_BREAK,
                                    StorageKind::None,
                                    false,
                                    0,
                                    vec![],
                                    0,
                                );
                                self.arena.block_add_before(block, *node, brk);
                            }
                            // Remove the original jump and any unreachable trailing
                            // statements in the same block.
                            self.arena.block_remove(block, *node);
                            for dead in &items[idx + 1..] {
                                for &dn in dead.nodes() {
                                    self.arena.block_remove(block, dn);
                                }
                            }
                            return min_cleared;
                        }
                    } else if self.arena.is_block(*node) {
                        let bt = self.arena.block_type(*node);
                        let is_loop = matches!(bt, AstBlockType::DoWhile | AstBlockType::While);
                        let sub_cleared = self.demote_jumps_in_non_barrier_block(
                            *node,
                            non_barrier_loop_depth + usize::from(is_loop),
                        );
                        if let Some(cf) = sub_cleared {
                            min_cleared = Some(min_cleared.map_or(cf, |m| m.min(cf)));
                            if is_loop && non_barrier_loop_depth > 0 {
                                // Unwind enclosing non-barrier loop immediately.
                                if let Some(p) = self.current_pred() {
                                    let not_p = self.arena.alloc_operation(
                                        Instruction::LOGICAL_NOT,
                                        StorageKind::None,
                                        false,
                                        0,
                                        vec![p],
                                        1,
                                    );
                                    let if_brk =
                                        self.arena.alloc_block(AstBlockType::If, Some(not_p));
                                    let brk = self.arena.alloc_operation(
                                        Instruction::LOOP_BREAK,
                                        StorageKind::None,
                                        false,
                                        0,
                                        vec![],
                                        0,
                                    );
                                    self.arena.block_add(if_brk, brk);
                                    self.arena.block_add_after(block, *node, if_brk);
                                }
                            } else if non_barrier_loop_depth == 0 && idx + 1 < items.len() {
                                // Guard all remaining siblings in `block` with `if (P_top)`.
                                if let Some(p) = self.current_pred() {
                                    let guard = self.arena.alloc_block(AstBlockType::If, Some(p));
                                    for rem in &items[idx + 1..] {
                                        for &rn in rem.nodes() {
                                            self.arena.block_remove(block, rn);
                                            self.arena.block_add(guard, rn);
                                        }
                                    }
                                    self.arena.block_add(block, guard);
                                    if let Some(rem_cf) =
                                        self.demote_jumps_in_non_barrier_block(guard, 0)
                                    {
                                        min_cleared =
                                            Some(min_cleared.map_or(rem_cf, |m| m.min(rem_cf)));
                                    }
                                    return min_cleared;
                                }
                            }
                        }
                    }
                }
                StmtItem::IfChain(chain) => {
                    let mut chain_cleared: Option<usize> = None;
                    for &branch in chain {
                        if let Some(cf) =
                            self.demote_jumps_in_non_barrier_block(branch, non_barrier_loop_depth)
                        {
                            chain_cleared = Some(chain_cleared.map_or(cf, |m| m.min(cf)));
                        }
                    }
                    if let Some(cf) = chain_cleared {
                        min_cleared = Some(min_cleared.map_or(cf, |m| m.min(cf)));
                        if non_barrier_loop_depth == 0 && idx + 1 < items.len() {
                            if let Some(p) = self.current_pred() {
                                let guard = self.arena.alloc_block(AstBlockType::If, Some(p));
                                for rem in &items[idx + 1..] {
                                    for &rn in rem.nodes() {
                                        self.arena.block_remove(block, rn);
                                        self.arena.block_add(guard, rn);
                                    }
                                }
                                self.arena.block_add(block, guard);
                                if let Some(rem_cf) =
                                    self.demote_jumps_in_non_barrier_block(guard, 0)
                                {
                                    min_cleared =
                                        Some(min_cleared.map_or(rem_cf, |m| m.min(rem_cf)));
                                }
                                return min_cleared;
                            }
                        }
                    }
                }
            }
        }
        min_cleared
    }

    /// Flushes consecutive non-barrier nodes into a single `if (P_top) { ... }`
    /// block appended to `target_block`.
    fn flush_guarded(&mut self, target_block: NodeId, pending: &mut Vec<NodeId>) {
        if pending.is_empty() {
            return;
        }
        let nodes = std::mem::take(pending);
        if let Some(p) = self.current_pred() {
            let guard = self.arena.alloc_block(AstBlockType::If, Some(p));
            for n in nodes {
                collect_written_locals(self.arena, n, &mut self.wrapped_assigned_locals);
                self.arena.block_add(guard, n);
            }
            self.arena.block_add(target_block, guard);
        } else {
            for n in nodes {
                self.arena.block_add(target_block, n);
            }
        }
    }

    /// Lowers a detached sequence of `items` into `target_block`, keeping every
    /// `Instruction::BARRIER` under workgroup-uniform control flow.
    #[allow(clippy::too_many_lines)]
    fn lower_sequence(
        &mut self,
        items: Vec<StmtItem>,
        target_block: NodeId,
        mut need_guard: bool,
        outer_stack_len: usize,
    ) -> SequenceOutcome {
        let mut pending: Vec<NodeId> = Vec::new();
        let mut cleared_outer_pred = false;
        let mut direct_barriers_since_wg_read = 0usize;
        let mut last_direct_barrier: Option<NodeId> = None;

        for item in items {
            // 1. Direct control-barrier statement: always emitted outside `if (pred)`.
            if let StmtItem::Single(node) = &item {
                let barrier_op = match self.arena.get(*node) {
                    AstNodeData::Operation { inst, .. }
                        if is_control_barrier_opcode(inst.opcode()) =>
                    {
                        Some(inst.opcode())
                    }
                    _ => None,
                };
                if let Some(op) = barrier_op {
                    self.flush_guarded(target_block, &mut pending);
                    self.arena.block_add(target_block, *node);
                    // Only a workgroup-scope `BARRIER` fences workgroup-wide
                    // `ryu_wg_any` reads across all subgroups.
                    if op == Instruction::BARRIER.opcode() {
                        self.wg_any_dirty_read = false;
                        direct_barriers_since_wg_read += 1;
                        last_direct_barrier = Some(*node);
                    }
                    continue;
                }
            }

            // 2. Non-barrier item: demote internal jumps and guard if needed.
            if !item_contains_barrier(self.arena, &item) {
                match item {
                    StmtItem::Single(node) => {
                        let op_opt = match self.arena.get(node) {
                            AstNodeData::Operation { inst, .. } => Some(inst.opcode()),
                            _ => None,
                        };
                        if let Some(op) = op_opt {
                            if let Some(clear_from) = self.jump_clear_index(op, 0) {
                                if clear_from < outer_stack_len {
                                    cleared_outer_pred = true;
                                }
                                let stmts = self.build_clear_stmts(clear_from);
                                if need_guard {
                                    pending.extend(stmts);
                                    self.flush_guarded(target_block, &mut pending);
                                } else {
                                    for s in stmts {
                                        self.arena.block_add(target_block, s);
                                    }
                                    need_guard = true;
                                }
                                continue;
                            }
                        }

                        let cleared = if self.arena.is_block(node) {
                            let bt = self.arena.block_type(node);
                            let is_loop = matches!(bt, AstBlockType::DoWhile | AstBlockType::While);
                            self.demote_jumps_in_non_barrier_block(node, usize::from(is_loop))
                        } else {
                            None
                        };
                        if let Some(cf) = cleared {
                            if cf < outer_stack_len {
                                cleared_outer_pred = true;
                            }
                        }

                        if need_guard {
                            pending.push(node);
                            if cleared.is_some() {
                                self.flush_guarded(target_block, &mut pending);
                            }
                        } else {
                            self.arena.block_add(target_block, node);
                            if cleared.is_some() {
                                need_guard = true;
                            }
                        }
                    }
                    StmtItem::IfChain(chain) => {
                        let mut cleared: Option<usize> = None;
                        for &branch in &chain {
                            if let Some(cf) = self.demote_jumps_in_non_barrier_block(branch, 0) {
                                cleared = Some(cleared.map_or(cf, |m| m.min(cf)));
                            }
                        }
                        if let Some(cf) = cleared {
                            if cf < outer_stack_len {
                                cleared_outer_pred = true;
                            }
                        }
                        if need_guard {
                            pending.extend(chain);
                            if cleared.is_some() {
                                self.flush_guarded(target_block, &mut pending);
                            }
                        } else {
                            for b in chain {
                                self.arena.block_add(target_block, b);
                            }
                            if cleared.is_some() {
                                need_guard = true;
                            }
                        }
                    }
                }
                continue;
            }

            // 3. Barrier-containing structured control flow: flush pending first.
            self.flush_guarded(target_block, &mut pending);

            match item {
                StmtItem::Single(node) => {
                    let bt = self.arena.block_type(node);
                    match bt {
                        AstBlockType::DoWhile | AstBlockType::While => {
                            if !need_guard
                                && self.pred_stack.is_empty()
                                && !node_contains_non_uniform_barrier(
                                    self.arena,
                                    node,
                                    &self.analysis.uniform_barriers,
                                )
                            {
                                // Already completely uniform with no active predicate.
                                self.arena.block_add(target_block, node);
                                continue;
                            }
                            let loop_cleared =
                                self.lower_barrier_loop(node, target_block, need_guard);
                            if loop_cleared {
                                cleared_outer_pred = true;
                                need_guard = true;
                            }
                            // The transformed loop read `ryu_wg_any` at exit.
                            direct_barriers_since_wg_read = 0;
                            last_direct_barrier = None;
                        }
                        AstBlockType::Main => {
                            let sub_items = group_block_children(self.arena, node)
                                .expect("pre-flight verified");
                            for it in &sub_items {
                                for &n in it.nodes() {
                                    self.arena.block_remove(node, n);
                                }
                            }
                            let sub = self.lower_sequence(
                                sub_items,
                                target_block,
                                need_guard,
                                outer_stack_len,
                            );
                            if sub.cleared_outer_pred {
                                cleared_outer_pred = true;
                                need_guard = true;
                            }
                            if sub.direct_barriers_since_wg_read > 0 {
                                direct_barriers_since_wg_read += sub.direct_barriers_since_wg_read;
                                last_direct_barrier = sub.last_direct_barrier;
                            } else if self.wg_any_dirty_read {
                                direct_barriers_since_wg_read = 0;
                                last_direct_barrier = None;
                            }
                        }
                        _ => unreachable!("non-loop single block with barrier"),
                    }
                }
                StmtItem::IfChain(chain) => {
                    let chain_uniform = chain.iter().all(|&b| {
                        self.analysis.uniform_cond_blocks.contains(&b)
                            && self.arena.block_condition(b).is_none_or(|c| {
                                !expr_uses_any_local(self.arena, c, &self.wrapped_assigned_locals)
                            })
                    });

                    if chain_uniform {
                        // Keep the uniform `If`/`ElseIf`/`Else` intact and
                        // recurse into each branch independently.
                        let pre_dirty = self.wg_any_dirty_read;
                        let mut post_dirty = pre_dirty;
                        let mut any_cleared = false;
                        let branch_outer_len = self.pred_stack.len();
                        for branch in chain {
                            let sub_items = group_block_children(self.arena, branch)
                                .expect("pre-flight verified");
                            for it in &sub_items {
                                for &n in it.nodes() {
                                    self.arena.block_remove(branch, n);
                                }
                            }
                            self.wg_any_dirty_read = pre_dirty;
                            let sub = self.lower_sequence(
                                sub_items,
                                branch,
                                need_guard,
                                branch_outer_len,
                            );
                            if sub.cleared_outer_pred {
                                any_cleared = true;
                            }
                            post_dirty |= self.wg_any_dirty_read;
                            self.arena.block_add(target_block, branch);
                        }
                        self.wg_any_dirty_read = post_dirty;
                        if any_cleared {
                            cleared_outer_pred = true;
                            need_guard = true;
                        }
                        if self.wg_any_dirty_read {
                            direct_barriers_since_wg_read = 0;
                            last_direct_barrier = None;
                        }
                    } else {
                        // Non-uniform `IfChain` with exactly one barrier branch:
                        // flatten using disjoint branch predicates.
                        let sub = self.lower_non_uniform_if_chain(
                            &chain,
                            target_block,
                            need_guard,
                            self.pred_stack.len(),
                        );
                        if sub.cleared_outer_pred {
                            cleared_outer_pred = true;
                            need_guard = true;
                        }
                        if sub.direct_barriers_since_wg_read > 0 {
                            direct_barriers_since_wg_read += sub.direct_barriers_since_wg_read;
                            last_direct_barrier = sub.last_direct_barrier;
                        } else if self.wg_any_dirty_read {
                            direct_barriers_since_wg_read = 0;
                            last_direct_barrier = None;
                        }
                    }
                }
            }
        }

        self.flush_guarded(target_block, &mut pending);
        SequenceOutcome {
            cleared_outer_pred,
            direct_barriers_since_wg_read,
            last_direct_barrier,
        }
    }

    /// Flattens a non-uniform `If` / `ElseIf*` / `Else?` chain where exactly
    /// one branch contains a `BARRIER` into disjoint branch predicates, keeping
    /// the barrier branch's barriers at `target_block` level.
    #[allow(clippy::too_many_lines)]
    fn lower_non_uniform_if_chain(
        &mut self,
        chain: &[NodeId],
        target_block: NodeId,
        need_guard: bool,
        outer_stack_len: usize,
    ) -> SequenceOutcome {
        let outer_pred = if need_guard {
            self.current_pred()
        } else {
            None
        };
        let barrier_idx = chain
            .iter()
            .position(|&b| block_contains_barrier(self.arena, b))
            .expect("pre-flight verified barrier branch");

        // Fast path: single `if (cond) { ... barrier(); ... }` with no `else`.
        if chain.len() == 1 {
            let branch = chain[0];
            let cond = self
                .arena
                .block_condition(branch)
                .expect("pre-flight verified condition");
            self.arena.set_block_condition(branch, None);

            let branch_pred = self.alloc_bool_local();
            if let Some(p) = outer_pred {
                self.emit_assign_bool(target_block, branch_pred, false);
                let guard = self.arena.alloc_block(AstBlockType::If, Some(p));
                let asg = self.arena.alloc_assignment(branch_pred, cond);
                self.arena.block_add(guard, asg);
                self.arena.block_add(target_block, guard);
            } else {
                let asg = self.arena.alloc_assignment(branch_pred, cond);
                self.arena.block_add(target_block, asg);
            }

            let sub_items = group_block_children(self.arena, branch).expect("pre-flight verified");
            for it in &sub_items {
                for &n in it.nodes() {
                    self.arena.block_remove(branch, n);
                }
            }
            self.pred_stack.push(PredEntry::Branch(branch_pred));
            let outcome = self.lower_sequence(sub_items, target_block, true, outer_stack_len);
            self.pred_stack.pop();
            return outcome;
        }

        // General multi-branch chain: compute pairwise-disjoint branch
        // predicates upfront while preserving short-circuit condition order.
        let taken = self.alloc_bool_local();
        self.emit_assign_bool(target_block, taken, false);
        let mut branch_preds = Vec::with_capacity(chain.len());

        for (i, &branch) in chain.iter().enumerate() {
            let bp = self.alloc_bool_local();
            branch_preds.push(bp);
            self.emit_assign_bool(target_block, bp, false);

            let cond_opt = self.arena.block_condition(branch);
            self.arena.set_block_condition(branch, None);

            let eval_guard_cond = if i == 0 {
                outer_pred
            } else {
                let not_taken = self.arena.alloc_operation(
                    Instruction::LOGICAL_NOT,
                    StorageKind::None,
                    false,
                    0,
                    vec![taken],
                    1,
                );
                if let Some(p) = outer_pred {
                    Some(self.arena.alloc_operation(
                        Instruction::LOGICAL_AND,
                        StorageKind::None,
                        false,
                        0,
                        vec![p, not_taken],
                        2,
                    ))
                } else {
                    Some(not_taken)
                }
            };

            let emit_into = if let Some(gcond) = eval_guard_cond {
                let guard = self.arena.alloc_block(AstBlockType::If, Some(gcond));
                self.arena.block_add(target_block, guard);
                guard
            } else {
                target_block
            };

            if let Some(c) = cond_opt {
                let asg = self.arena.alloc_assignment(bp, c);
                self.arena.block_add(emit_into, asg);
                if i + 1 < chain.len() {
                    let set_taken = self.arena.alloc_block(AstBlockType::If, Some(bp));
                    self.emit_assign_bool(set_taken, taken, true);
                    self.arena.block_add(emit_into, set_taken);
                }
            } else {
                self.emit_assign_bool(emit_into, bp, true);
            }
        }

        // Emit all non-barrier branches first under their disjoint predicates.
        let mut cleared_outer = false;
        for (i, &branch) in chain.iter().enumerate() {
            if i == barrier_idx {
                continue;
            }
            let bp = branch_preds[i];
            self.pred_stack.push(PredEntry::Branch(bp));
            if let Some(cf) = self.demote_jumps_in_non_barrier_block(branch, 0) {
                if cf < outer_stack_len {
                    cleared_outer = true;
                }
            }
            self.pred_stack.pop();
            self.arena.turn_into_if(branch, bp);
            collect_written_locals(self.arena, branch, &mut self.wrapped_assigned_locals);
            self.arena.block_add(target_block, branch);
        }

        // Flatten the single barrier-containing branch directly into `target_block`.
        let bar_branch = chain[barrier_idx];
        let bar_pred = branch_preds[barrier_idx];
        let sub_items = group_block_children(self.arena, bar_branch).expect("pre-flight verified");
        for it in &sub_items {
            for &n in it.nodes() {
                self.arena.block_remove(bar_branch, n);
            }
        }
        self.pred_stack.push(PredEntry::Branch(bar_pred));
        let mut outcome = self.lower_sequence(sub_items, target_block, true, outer_stack_len);
        self.pred_stack.pop();
        outcome.cleared_outer_pred |= cleared_outer;
        outcome
    }

    /// Transform B: uniformizes a barrier-containing `DoWhile` or `While` loop
    /// using an active `in_loop` predicate (plus optional `iter_alive` for
    /// `LOOP_CONTINUE`) and a 4-byte native `Workgroup` `ryu_wg_any` flag.
    ///
    /// Returns `true` if any demoted `RETURN` inside the loop cleared an outer
    /// predicate.
    #[allow(clippy::too_many_lines)]
    fn lower_barrier_loop(
        &mut self,
        loop_node: NodeId,
        target_block: NodeId,
        need_guard: bool,
    ) -> bool {
        let block_type = self.arena.block_type(loop_node);
        let orig_cond = self
            .arena
            .block_condition(loop_node)
            .expect("pre-flight verified loop condition");
        self.arena.set_block_condition(loop_node, None);

        let wg_any_id = self.ensure_wg_any();
        let in_loop = self.alloc_bool_local();
        let has_continue = block_has_direct_loop_continue(self.arena, loop_node);
        let iter_alive = has_continue.then(|| self.alloc_bool_local());

        let outer_pred = if need_guard {
            self.current_pred()
        } else {
            None
        };
        let outer_stack_len = self.pred_stack.len();

        // 1. Initialize `in_loop` before loop entry.
        let needs_pre_check = block_type == AstBlockType::While || outer_pred.is_some();
        match block_type {
            AstBlockType::DoWhile => {
                if let Some(p) = outer_pred {
                    let asg = self.arena.alloc_assignment(in_loop, p);
                    self.arena.block_add(target_block, asg);
                } else {
                    self.emit_assign_bool(target_block, in_loop, true);
                }
            }
            AstBlockType::While => {
                let pre_cond = clone_expr(self.arena, orig_cond);
                if let Some(p) = outer_pred {
                    self.emit_assign_bool(target_block, in_loop, false);
                    let guard = self.arena.alloc_block(AstBlockType::If, Some(p));
                    let asg = self.arena.alloc_assignment(in_loop, pre_cond);
                    self.arena.block_add(guard, asg);
                    self.arena.block_add(target_block, guard);
                } else {
                    let asg = self.arena.alloc_assignment(in_loop, pre_cond);
                    self.arena.block_add(target_block, asg);
                }
            }
            _ => unreachable!("lower_barrier_loop only handles DoWhile/While"),
        }

        // 2. If zero threads might enter iteration 0, compute pre-loop
        //    `ryu_wg_any = any(in_loop)` and guard the loop with `if (ryu_wg_any != 0u)`.
        let loop_parent = if needs_pre_check {
            if self.wg_any_dirty_read {
                let b = self.alloc_barrier_node();
                self.arena.block_add(target_block, b);
            }
            let reset = self.build_reset_wg_any(wg_any_id);
            self.arena.block_add(target_block, reset);
            let b1 = self.alloc_barrier_node();
            self.arena.block_add(target_block, b1);
            let mark = self.build_mark_wg_any(wg_any_id, in_loop);
            self.arena.block_add(target_block, mark);
            let b2 = self.alloc_barrier_node();
            self.arena.block_add(target_block, b2);

            let enter_cond = self.build_wg_any_ne_zero(wg_any_id);
            let enter_if = self.arena.alloc_block(AstBlockType::If, Some(enter_cond));
            self.arena.block_add(target_block, enter_if);
            self.wg_any_dirty_read = true;
            enter_if
        } else {
            target_block
        };

        // 3. Build the uniform `do { ... } while (ryu_wg_any != 0u);` loop.
        let latch_cond = self.build_wg_any_ne_zero(wg_any_id);
        let new_loop = self
            .arena
            .alloc_block(AstBlockType::DoWhile, Some(latch_cond));

        if let Some(ia) = iter_alive {
            let init_ia = self.arena.alloc_assignment(ia, in_loop);
            self.arena.block_add(new_loop, init_ia);
        }

        // Detach original loop body children and lower them into `new_loop`.
        let body_items = group_block_children(self.arena, loop_node).expect("pre-flight verified");
        for it in &body_items {
            for &n in it.nodes() {
                self.arena.block_remove(loop_node, n);
            }
        }

        // Entering the loop header/latch just read `ryu_wg_any` (on iter > 0, or
        // on iter 0 when `needs_pre_check`).
        self.wg_any_dirty_read = true;
        self.pred_stack.push(PredEntry::InLoop(in_loop));
        if let Some(ia) = iter_alive {
            self.pred_stack.push(PredEntry::IterAlive(ia));
        }
        let body_outcome = self.lower_sequence(body_items, new_loop, true, outer_stack_len);
        if iter_alive.is_some() {
            self.pred_stack.pop();
        }
        self.pred_stack.pop();

        // 4. Evaluate original loop condition under `if (in_loop)` (runs even
        //    for invocations that executed `continue`, skipped for `break`/`return`).
        let const_cond = match self.arena.get(orig_cond) {
            AstNodeData::Operand(op) if op.op_type == OperandType::Constant => Some(op.value != 0),
            _ => None,
        };
        match const_cond {
            Some(true) => {
                // `while (true)`: `in_loop` is controlled solely by demoted `break`/`return`.
            }
            Some(false) => {
                // `do { ... } while (false)`: single iteration only.
                self.emit_assign_bool(new_loop, in_loop, false);
            }
            None => {
                let cond_guard = self.arena.alloc_block(AstBlockType::If, Some(in_loop));
                let asg = self.arena.alloc_assignment(in_loop, orig_cond);
                self.arena.block_add(cond_guard, asg);
                self.arena.block_add(new_loop, cond_guard);
            }
        }

        // 5. Recompute `ryu_wg_any = any(in_loop)` at loop tail.
        //
        // Fast path: if the loop body executed >= 2 direct unconditional
        // barriers since the last `ryu_wg_any` read, we can reset
        // `ryu_wg_any = 0u` right before the LAST direct barrier (after the
        // first direct barrier already fenced all prior reads of `ryu_wg_any`),
        // adding only ONE extra barrier per iteration instead of two!
        if body_outcome.direct_barriers_since_wg_read >= 2 {
            if let Some(last_bar) = body_outcome.last_direct_barrier {
                let reset = self.build_reset_wg_any(wg_any_id);
                self.arena.block_add_before(new_loop, last_bar, reset);
                let mark = self.build_mark_wg_any(wg_any_id, in_loop);
                self.arena.block_add(new_loop, mark);
                let b_tail = self.alloc_barrier_node();
                self.arena.block_add(new_loop, b_tail);
            }
        } else {
            if body_outcome.direct_barriers_since_wg_read == 0 {
                // Fence all threads' read of `ryu_wg_any` from header/latch
                // before the leader resets `ryu_wg_any = 0u`.
                let b_pre_reset = self.alloc_barrier_node();
                self.arena.block_add(new_loop, b_pre_reset);
            }
            let reset = self.build_reset_wg_any(wg_any_id);
            self.arena.block_add(new_loop, reset);
            let b_after_reset = self.alloc_barrier_node();
            self.arena.block_add(new_loop, b_after_reset);
            let mark = self.build_mark_wg_any(wg_any_id, in_loop);
            self.arena.block_add(new_loop, mark);
            let b_tail = self.alloc_barrier_node();
            self.arena.block_add(new_loop, b_tail);
        }

        self.arena.block_add(loop_parent, new_loop);
        // Exiting the loop just read `ryu_wg_any` in `while (ryu_wg_any != 0u)`.
        self.wg_any_dirty_read = true;
        body_outcome.cleared_outer_pred
    }
}

/// Result of [`demote_divergent_barriers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum BarrierDemotion {
    /// Every control barrier already executes under workgroup-uniform control
    /// flow. The shader was not changed.
    AlreadyUniform,
    /// `main` was transformed so that all control barriers are uniform.
    Rewritten,
    /// Some control barriers can not be made uniform, so code generation only
    /// emits memory barriers for them. Synchronization that relies on them is
    /// lost, but a divergent control barrier could hang the GPU.
    BailedOut,
}

/// Uniformizes divergent control flow around `Instruction::BARRIER` nodes in a
/// compute shader's `main` function so that every barrier executes under
/// provably workgroup-uniform control flow.
///
/// Used when `!host_capabilities.supports_shader_barrier_divergence` (e.g.
/// Intel Gen12/Iris Xe), where emitting raw `OpControlBarrier` after a
/// divergent `return` or inside a divergently exiting loop deadlocks the GPU,
/// while silently dropping those barriers corrupts workgroup shared-memory
/// synchronization.
///
/// Fast path: runs [`analyze_uniform_barriers_with_functions`] first; if every
/// `Instruction::BARRIER` in `main_block` is already proven workgroup-uniform,
/// returns [`BarrierDemotion::AlreadyUniform`] without modifying `info`, `arena`,
/// or `properties`.
///
/// Barriers in helper functions are never known to be uniform. If there are any,
/// this returns [`BarrierDemotion::BailedOut`] even if `main` was transformed.
pub fn demote_divergent_barriers(
    info: &mut StructuredProgramInfo,
    arena: &mut AstArena,
    properties: &mut ShaderProperties,
    local_size: [i32; 3],
) -> BarrierDemotion {
    let mut helpers = info.functions.iter().skip(1);
    let has_helper_barriers = helpers.any(|func| node_contains_barrier(arena, func.main_block));
    let demotion = demote_divergent_main_barriers(info, arena, properties, local_size);
    if has_helper_barriers {
        BarrierDemotion::BailedOut
    } else {
        demotion
    }
}

/// Implements [`demote_divergent_barriers`] for the barriers in `main`.
fn demote_divergent_main_barriers(
    info: &mut StructuredProgramInfo,
    arena: &mut AstArena,
    properties: &mut ShaderProperties,
    local_size: [i32; 3],
) -> BarrierDemotion {
    let Some(main_block) = info.functions.first().map(|f| f.main_block) else {
        return BarrierDemotion::AlreadyUniform;
    };

    let mut all_barriers = Vec::new();
    collect_barriers_in_node(arena, main_block, &mut all_barriers);
    if all_barriers.is_empty() {
        return BarrierDemotion::AlreadyUniform;
    }

    // Zero-overhead fast path: already uniform shaders return untouched.
    let analysis = analyze_barriers_detailed(arena, main_block, &info.functions);
    if all_barriers
        .iter()
        .all(|b| analysis.uniform_barriers.contains(b))
    {
        return BarrierDemotion::AlreadyUniform;
    }

    let Some(items) = group_block_children(arena, main_block) else {
        return BarrierDemotion::BailedOut;
    };
    let Some(last_barrier_idx) = items
        .iter()
        .rposition(|it| item_contains_barrier(arena, it))
    else {
        return BarrierDemotion::BailedOut;
    };
    let Some(first_idx) = items[..=last_barrier_idx].iter().position(|it| {
        item_contains_any_in_set(arena, it, &analysis.non_uniform_exits)
            || item_contains_non_uniform_barrier(arena, it, &analysis.uniform_barriers)
    }) else {
        return BarrierDemotion::BailedOut;
    };

    // Pre-flight validation: ensure every construct in the barrier region is
    // cleanly supported before mutating any arena/properties state.
    if !preflight_items(arena, &items[first_idx..=last_barrier_idx], &analysis, 0) {
        return BarrierDemotion::BailedOut;
    }

    let has_return_to_demote = items[first_idx..=last_barrier_idx]
        .iter()
        .any(|it| item_contains_opcode(arena, it, Instruction::RETURN.opcode()));

    let after_anchor = items.get(last_barrier_idx + 1).map(StmtItem::first_node);
    let region_items: Vec<StmtItem> = items[first_idx..=last_barrier_idx].to_vec();

    // Detach only `items[first_idx..=last_barrier_idx]` from `main_block`.
    for it in &region_items {
        for &n in it.nodes() {
            arena.block_remove(main_block, n);
        }
    }

    let temp_block = arena.alloc_block(AstBlockType::Main, None);
    let main_locals = &mut info.functions[0].locals;
    let io_definitions = &mut info.io_definitions;

    let mut uniformizer = BarrierUniformizer {
        arena,
        main_locals,
        io_definitions,
        properties,
        analysis: &analysis,
        local_size,
        pred_stack: Vec::new(),
        wg_any_id: None,
        wg_any_dirty_read: false,
        wrapped_assigned_locals: FastSet::default(),
    };

    let alive = if has_return_to_demote {
        let a = uniformizer.alloc_bool_local();
        uniformizer.emit_assign_bool(temp_block, a, true);
        uniformizer.pred_stack.push(PredEntry::Alive(a));
        Some(a)
    } else {
        None
    };

    let top_stack_len = uniformizer.pred_stack.len();
    let _ = uniformizer.lower_sequence(region_items, temp_block, false, top_stack_len);

    // After the last top-level barrier-containing node, exit early for any
    // invocation whose `return` was demoted if further statements follow.
    if let (Some(a), Some(_)) = (alive, after_anchor) {
        let not_alive = uniformizer.arena.alloc_operation(
            Instruction::LOGICAL_NOT,
            StorageKind::None,
            false,
            0,
            vec![a],
            1,
        );
        let exit_if = uniformizer
            .arena
            .alloc_block(AstBlockType::If, Some(not_alive));
        let ret = uniformizer.arena.alloc_operation(
            Instruction::RETURN,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        uniformizer.arena.block_add(exit_if, ret);
        uniformizer.arena.block_add(temp_block, exit_if);
    }

    // Splice lowered nodes back into `main_block` right before `after_anchor`.
    let lowered_nodes = arena.block_children(temp_block);
    for n in lowered_nodes {
        arena.block_remove(temp_block, n);
        if let Some(anchor) = after_anchor {
            arena.block_add_before(main_block, anchor, n);
        } else {
            arena.block_add(main_block, n);
        }
    }

    BarrierDemotion::Rewritten
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translation::optimizations::def_index::random_ir::Rng;

    fn alloc_load_input(arena: &mut AstArena, io_var: IoVariable, comp: i32) -> NodeId {
        let var_node = arena.alloc_operand(OperandType::Constant, io_var as i32);
        let comp_node = arena.alloc_operand(OperandType::Constant, comp);
        arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::Input,
            false,
            0,
            vec![var_node, comp_node],
            2,
        )
    }

    fn alloc_load_cbuf(arena: &mut AstArena, binding: i32, offset: i32) -> NodeId {
        let b = arena.alloc_operand(OperandType::Constant, binding);
        let o = arena.alloc_operand(OperandType::Constant, offset);
        arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::ConstantBuffer,
            false,
            0,
            vec![b, o],
            2,
        )
    }

    fn alloc_barrier(arena: &mut AstArena) -> NodeId {
        arena.alloc_operation(Instruction::BARRIER, StorageKind::None, false, 0, vec![], 0)
    }

    fn alloc_return(arena: &mut AstArena) -> NodeId {
        arena.alloc_operation(Instruction::RETURN, StorageKind::None, false, 0, vec![], 0)
    }

    #[test]
    fn uniform_loop_and_uniform_early_return_preserve_barriers() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        // wg = CtaId.x; n = cbuf[3][4];
        let wg = arena.alloc_operand(OperandType::LocalVariable, 0);
        let load_wg = alloc_load_input(&mut arena, IoVariable::CtaId, 0);
        let a1 = arena.alloc_assignment(wg, load_wg);
        arena.block_add(main, a1);

        let n = arena.alloc_operand(OperandType::LocalVariable, 1);
        let load_n = alloc_load_cbuf(&mut arena, 3, 4);
        let a2 = arena.alloc_assignment(n, load_n);
        arena.block_add(main, a2);

        // do { barrier(); } while (wg < n);
        let cmp_loop = arena.alloc_operation(
            Instruction::COMPARE_LESS_U32,
            StorageKind::None,
            false,
            0,
            vec![wg, n],
            2,
        );
        let loop_blk = arena.alloc_block(AstBlockType::DoWhile, Some(cmp_loop));
        let b_loop = alloc_barrier(&mut arena);
        arena.block_add(loop_blk, b_loop);
        arena.block_add(main, loop_blk);

        // if (wg == n) { return; }
        let cmp_ret = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![wg, n],
            2,
        );
        let if_ret = arena.alloc_block(AstBlockType::If, Some(cmp_ret));
        let ret = alloc_return(&mut arena);
        arena.block_add(if_ret, ret);
        arena.block_add(main, if_ret);

        // barrier() after uniform early return
        let b_after = alloc_barrier(&mut arena);
        arena.block_add(main, b_after);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            uniform.contains(&b_loop),
            "uniform DoWhile barrier preserved"
        );
        assert!(
            uniform.contains(&b_after),
            "barrier after uniform early return preserved"
        );
    }

    #[test]
    fn divergent_if_else_and_divergent_return_drop_barriers() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        let tid = arena.alloc_operand(OperandType::LocalVariable, 0);
        let load_tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a1 = arena.alloc_assignment(tid, load_tid);
        arena.block_add(main, a1);

        let c16 = arena.alloc_operand(OperandType::Constant, 16);
        let cmp = arena.alloc_operation(
            Instruction::COMPARE_LESS_U32,
            StorageKind::None,
            false,
            0,
            vec![tid, c16],
            2,
        );

        let if_blk = arena.alloc_block(AstBlockType::If, Some(cmp));
        let b_if = alloc_barrier(&mut arena);
        arena.block_add(if_blk, b_if);
        arena.block_add(main, if_blk);

        let else_blk = arena.alloc_block(AstBlockType::Else, None);
        let b_else = alloc_barrier(&mut arena);
        arena.block_add(else_blk, b_else);
        let ret = alloc_return(&mut arena);
        arena.block_add(else_blk, ret);
        arena.block_add(main, else_blk);

        // Barrier in Main after divergent return must be dropped.
        let b_after = alloc_barrier(&mut arena);
        arena.block_add(main, b_after);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(!uniform.contains(&b_if));
        assert!(!uniform.contains(&b_else));
        assert!(!uniform.contains(&b_after));
    }

    #[test]
    fn uniform_loop_with_divergent_break_drops_barrier() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        let tid = arena.alloc_operand(OperandType::LocalVariable, 0);
        let load_tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a1 = arena.alloc_assignment(tid, load_tid);
        arena.block_add(main, a1);

        let c1 = arena.alloc_operand(OperandType::Constant, 1);
        let loop_blk = arena.alloc_block(AstBlockType::DoWhile, Some(c1));
        let b_before_break = alloc_barrier(&mut arena);
        arena.block_add(loop_blk, b_before_break);

        let cmp = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![tid, c1],
            2,
        );
        let if_break = arena.alloc_block(AstBlockType::If, Some(cmp));
        let brk = arena.alloc_operation(
            Instruction::LOOP_BREAK,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(if_break, brk);
        arena.block_add(loop_blk, if_break);
        arena.block_add(main, loop_blk);

        // Barrier AFTER loop reconverges is still uniform (no divergent return).
        let b_after_loop = alloc_barrier(&mut arena);
        arena.block_add(main, b_after_loop);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            !uniform.contains(&b_before_break),
            "barrier inside loop with divergent break must be dropped"
        );
        assert!(
            uniform.contains(&b_after_loop),
            "barrier after reconverged loop remains uniform"
        );
    }

    #[test]
    fn loop_carried_taint_marks_loop_non_uniform() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        // x = 0; tid = ThreadId.x;
        let x = arena.alloc_operand(OperandType::LocalVariable, 0);
        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let a0 = arena.alloc_assignment(x, c0);
        arena.block_add(main, a0);

        let tid = arena.alloc_operand(OperandType::LocalVariable, 1);
        let load_tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a1 = arena.alloc_assignment(tid, load_tid);
        arena.block_add(main, a1);

        // do { barrier(); x = x + tid; } while (x < 10);
        let c10 = arena.alloc_operand(OperandType::Constant, 10);
        let cmp = arena.alloc_operation(
            Instruction::COMPARE_LESS,
            StorageKind::None,
            false,
            0,
            vec![x, c10],
            2,
        );
        let loop_blk = arena.alloc_block(AstBlockType::DoWhile, Some(cmp));
        let b_in = alloc_barrier(&mut arena);
        arena.block_add(loop_blk, b_in);
        let add = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![x, tid],
            2,
        );
        let a2 = arena.alloc_assignment(x, add);
        arena.block_add(loop_blk, a2);
        arena.block_add(main, loop_blk);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            !uniform.contains(&b_in),
            "fixed-point must detect loop-carried non-uniform induction variable"
        );
    }

    #[test]
    fn call_by_value_in_args_not_tainted_while_out_args_are_tainted() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        // Uniform counter `k = 0;`, uniform `out_v = 0;`
        let k = arena.alloc_operand(OperandType::LocalVariable, 0);
        let out_v = arena.alloc_operand(OperandType::LocalVariable, 1);
        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let c1 = arena.alloc_operand(OperandType::Constant, 1);
        let c8 = arena.alloc_operand(OperandType::Constant, 8);
        let a_k0 = arena.alloc_assignment(k, c0);
        let a_o0 = arena.alloc_assignment(out_v, c0);
        arena.block_add(main, a_k0);
        arena.block_add(main, a_o0);

        // do { CALL(1, in: k, out: out_v); barrier(); k = k + 1; } while (k < 8);
        let cmp_k = arena.alloc_operation(
            Instruction::COMPARE_LESS,
            StorageKind::None,
            false,
            0,
            vec![k, c8],
            2,
        );
        let loop_k = arena.alloc_block(AstBlockType::DoWhile, Some(cmp_k));
        let fn1 = arena.alloc_operand(OperandType::Constant, 1);
        let call_node = arena.alloc_operation(
            Instruction::CALL,
            StorageKind::None,
            false,
            0,
            vec![fn1, k, out_v],
            2, // sources[0]=fn1, sources[1]=k (by-value in); sources[2]=out_v (out)
        );
        arena.block_add(loop_k, call_node);
        let b_k = alloc_barrier(&mut arena);
        arena.block_add(loop_k, b_k);
        let add_k = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![k, c1],
            2,
        );
        let a_k1 = arena.alloc_assignment(k, add_k);
        arena.block_add(loop_k, a_k1);
        arena.block_add(main, loop_k);

        // if (out_v == 0) { barrier(); } -- `out_v` WAS mutated by CALL, so dropped!
        let cmp_out = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![out_v, c0],
            2,
        );
        let if_out = arena.alloc_block(AstBlockType::If, Some(cmp_out));
        let b_out = alloc_barrier(&mut arena);
        arena.block_add(if_out, b_out);
        arena.block_add(main, if_out);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            uniform.contains(&b_k),
            "by-value CALL input argument must not taint uniform loop counter"
        );
        assert!(
            !uniform.contains(&b_out),
            "CALL out-argument must still be tainted as non-uniform"
        );
    }

    #[test]
    fn bda_const_load_preserves_uniform_loop_barrier() {
        use crate::translation::aggregate_type::AggregateType;

        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);
        let helper_blk = arena.alloc_block(AstBlockType::Main, None);

        let functions = vec![
            StructuredFunction::new(main, "main".to_owned(), AggregateType::VOID, vec![], vec![]),
            StructuredFunction::new(
                helper_blk,
                "BdaGlobalConstLoad32".to_owned(),
                AggregateType::S32,
                vec![AggregateType::S32, AggregateType::S32],
                vec![],
            ),
            StructuredFunction::new(
                helper_blk,
                "BdaGlobalStore32".to_owned(),
                AggregateType::VOID,
                vec![AggregateType::S32, AggregateType::S32, AggregateType::S32],
                vec![],
            ),
        ];

        // n = BdaGlobalConstLoad32(cbuf[0][4], cbuf[0][5]);
        let lo = alloc_load_cbuf(&mut arena, 0, 4);
        let hi = alloc_load_cbuf(&mut arena, 0, 5);
        let fn_const = arena.alloc_operand(OperandType::Constant, 1);
        let call_const = arena.alloc_operation(
            Instruction::CALL,
            StorageKind::None,
            false,
            0,
            vec![fn_const, lo, hi],
            3,
        );
        let n = arena.alloc_operand(OperandType::LocalVariable, 0);
        let a_n = arena.alloc_assignment(n, call_const);
        arena.block_add(main, a_n);

        // do { barrier(); } while (0 < n);
        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let cmp = arena.alloc_operation(
            Instruction::COMPARE_LESS,
            StorageKind::None,
            false,
            0,
            vec![c0, n],
            2,
        );
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(cmp));
        let b_in = alloc_barrier(&mut arena);
        arena.block_add(lp, b_in);
        arena.block_add(main, lp);

        let uniform = analyze_uniform_barriers_with_functions(&arena, main, &functions);
        assert!(
            uniform.contains(&b_in),
            "BdaGlobalConstLoad32 (cx[UR]) with uniform address must preserve loop barrier even when BdaGlobalStore32 exists"
        );
    }

    #[test]
    fn readonly_ssbo_preserves_barrier_while_written_ssbo_drops_it() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        // Read-only binding 0 vs written binding 1.
        let b0 = arena.alloc_operand(OperandType::Constant, 0);
        let b1 = arena.alloc_operand(OperandType::Constant, 1);
        let off = arena.alloc_operand(OperandType::Constant, 4);
        let c0 = arena.alloc_operand(OperandType::Constant, 0);

        let ld_ro = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::StorageBuffer,
            false,
            0,
            vec![b0, off],
            2,
        );
        let cmp_ro = arena.alloc_operation(
            Instruction::COMPARE_NOT_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![ld_ro, c0],
            2,
        );
        let if_ro = arena.alloc_block(AstBlockType::If, Some(cmp_ro));
        let b_ro = alloc_barrier(&mut arena);
        arena.block_add(if_ro, b_ro);
        arena.block_add(main, if_ro);

        let st_rw = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::StorageBuffer,
            false,
            0,
            vec![b1, off, c0],
            3,
        );
        arena.block_add(main, st_rw);

        let ld_rw = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::StorageBuffer,
            false,
            0,
            vec![b1, off],
            2,
        );
        let cmp_rw = arena.alloc_operation(
            Instruction::COMPARE_NOT_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![ld_rw, c0],
            2,
        );
        let if_rw = arena.alloc_block(AstBlockType::If, Some(cmp_rw));
        let b_rw = alloc_barrier(&mut arena);
        arena.block_add(if_rw, b_rw);
        arena.block_add(main, if_rw);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(uniform.contains(&b_ro), "read-only SSBO preserves barrier");
        assert!(!uniform.contains(&b_rw), "written SSBO drops barrier");
    }

    #[test]
    fn uniform_shared_memory_load_preserves_loop_barrier() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        let tid = arena.alloc_operand(OperandType::LocalVariable, 0);
        let load_tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a_tid = arena.alloc_assignment(tid, load_tid);
        arena.block_add(main, a_tid);

        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let c2 = arena.alloc_operand(OperandType::Constant, 2);

        // do {
        //   if (tid == 0) { shared_mem[0] = 0; }
        //   barrier();
        //   if (shared_mem[0] != 0) { break; }
        // } while (shared_mem[2] != 0);
        let ld_smem_2 = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, c2],
            2,
        );
        let loop_cond = arena.alloc_operation(
            Instruction::COMPARE_NOT_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![ld_smem_2, c0],
            2,
        );
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(loop_cond));

        let tid_eq_0 = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![tid, c0],
            2,
        );
        let if_t0 = arena.alloc_block(AstBlockType::If, Some(tid_eq_0));
        let st_smem = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, c0, c0],
            3,
        );
        arena.block_add(if_t0, st_smem);
        arena.block_add(lp, if_t0);

        let b_in = alloc_barrier(&mut arena);
        arena.block_add(lp, b_in);

        let ld_smem_0 = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, c0],
            2,
        );
        let brk_cond = arena.alloc_operation(
            Instruction::COMPARE_NOT_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![ld_smem_0, c0],
            2,
        );
        let if_brk = arena.alloc_block(AstBlockType::If, Some(brk_cond));
        let brk = arena.alloc_operation(
            Instruction::LOOP_BREAK,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(if_brk, brk);
        arena.block_add(lp, if_brk);
        arena.block_add(main, lp);

        // Divergent shared_mem[tid] load must still drop a guarded barrier.
        let ld_smem_tid = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, tid],
            2,
        );
        let div_cond = arena.alloc_operation(
            Instruction::COMPARE_NOT_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![ld_smem_tid, c0],
            2,
        );
        let if_div = arena.alloc_block(AstBlockType::If, Some(div_cond));
        let b_div = alloc_barrier(&mut arena);
        arena.block_add(if_div, b_div);
        arena.block_add(main, if_div);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            uniform.contains(&b_in),
            "uniform shared-memory loop/break must preserve workgroup barrier"
        );
        assert!(
            !uniform.contains(&b_div),
            "thread-indexed shared-memory load must still drop guarded barrier"
        );
    }

    #[test]
    fn per_thread_shared_memory_spill_preserves_uniform_loop_barrier() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        let tid_x = arena.alloc_operand(OperandType::LocalVariable, 0);
        let ld_tx = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a_tx = arena.alloc_assignment(tid_x, ld_tx);
        arena.block_add(main, a_tx);

        let tid_y = arena.alloc_operand(OperandType::LocalVariable, 1);
        let ld_ty = alloc_load_input(&mut arena, IoVariable::ThreadId, 1);
        let a_ty = arena.alloc_assignment(tid_y, ld_ty);
        arena.block_add(main, a_ty);

        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let c1 = arena.alloc_operand(OperandType::Constant, 1);
        let c2 = arena.alloc_operand(OperandType::Constant, 2);
        let c4 = arena.alloc_operand(OperandType::Constant, 4);
        let c36 = arena.alloc_operand(OperandType::Constant, 36);
        let c64 = arena.alloc_operand(OperandType::Constant, 64);
        let c368 = arena.alloc_operand(OperandType::Constant, 368);

        // spill_base = ((tid_y * 64 + tid_x) * 36) + 368
        let ty64 = arena.alloc_operation(
            Instruction::MULTIPLY,
            StorageKind::None,
            false,
            0,
            vec![tid_y, c64],
            2,
        );
        let tid_lin = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![ty64, tid_x],
            2,
        );
        let scaled = arena.alloc_operation(
            Instruction::MULTIPLY,
            StorageKind::None,
            false,
            0,
            vec![tid_lin, c36],
            2,
        );
        let base_expr = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![scaled, c368],
            2,
        );
        let spill_base = arena.alloc_operand(OperandType::LocalVariable, 2);
        let a_base = arena.alloc_assignment(spill_base, base_expr);
        arena.block_add(main, a_base);

        // Header constant write at word 2 (byte 8..12 < 368) and dynamic atomic
        // bitmask at byte 64 + (tid_x >> 2) < 368.
        let st_hdr = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, c2, c0],
            3,
        );
        arena.block_add(main, st_hdr);
        let atom_byte = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![tid_x, c64],
            2,
        );
        let atom_word = arena.alloc_operation(
            Instruction::SHIFT_RIGHT_U32,
            StorageKind::None,
            false,
            0,
            vec![atom_byte, c2],
            2,
        );
        let atom_hdr = arena.alloc_operation(
            Instruction::ATOMIC_OR,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, atom_word, c1],
            3,
        );
        arena.block_add(main, atom_hdr);

        // Slot 0 (uniform loop counter) & Slot 4 (non-uniform thread value).
        let slot0_word = arena.alloc_operation(
            Instruction::SHIFT_RIGHT_U32,
            StorageKind::None,
            false,
            0,
            vec![spill_base, c2],
            2,
        );
        let slot4_byte = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![spill_base, c4],
            2,
        );
        let slot4_word = arena.alloc_operation(
            Instruction::SHIFT_RIGHT_U32,
            StorageKind::None,
            false,
            0,
            vec![slot4_byte, c2],
            2,
        );

        let st_s0_init = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot0_word, c0],
            3,
        );
        arena.block_add(main, st_s0_init);
        let st_s4_tid = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot4_word, tid_x],
            3,
        );
        arena.block_add(main, st_s4_tid);

        // do { barrier(); spill[0] = spill[0] + 1; } while (spill[0] < cbuf[0][4]);
        let ld_s0_cond = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot0_word],
            2,
        );
        let count_cb = alloc_load_cbuf(&mut arena, 0, 4);
        let cmp_lp = arena.alloc_operation(
            Instruction::COMPARE_LESS,
            StorageKind::None,
            false,
            0,
            vec![ld_s0_cond, count_cb],
            2,
        );
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(cmp_lp));
        let b_in = alloc_barrier(&mut arena);
        arena.block_add(lp, b_in);
        let ld_s0_inc = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot0_word],
            2,
        );
        let inc = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![ld_s0_inc, c1],
            2,
        );
        let st_s0_inc = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot0_word, inc],
            3,
        );
        arena.block_add(lp, st_s0_inc);
        arena.block_add(main, lp);

        // Divergent spill slot 4 (holds tid_x) must still drop a guarded barrier.
        let ld_s4 = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot4_word],
            2,
        );
        let cmp_div = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![ld_s4, c0],
            2,
        );
        let if_div = arena.alloc_block(AstBlockType::If, Some(cmp_div));
        let b_div = alloc_barrier(&mut arena);
        arena.block_add(if_div, b_div);
        arena.block_add(main, if_div);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            uniform.contains(&b_in),
            "uniform per-thread shared-memory spill slot must preserve loop barrier"
        );
        assert!(
            !uniform.contains(&b_div),
            "non-uniform per-thread shared-memory spill slot must still drop barrier"
        );
    }

    #[test]
    fn reused_shared_memory_spill_slot_strong_update_preserves_loop_barrier() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        let tid_x = arena.alloc_operand(OperandType::LocalVariable, 0);
        let ld_tx = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a_tx = arena.alloc_assignment(tid_x, ld_tx);
        arena.block_add(main, a_tx);

        let tid_y = arena.alloc_operand(OperandType::LocalVariable, 1);
        let ld_ty = alloc_load_input(&mut arena, IoVariable::ThreadId, 1);
        let a_ty = arena.alloc_assignment(tid_y, ld_ty);
        arena.block_add(main, a_ty);

        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let c1 = arena.alloc_operand(OperandType::Constant, 1);
        let c2 = arena.alloc_operand(OperandType::Constant, 2);
        let c4 = arena.alloc_operand(OperandType::Constant, 4);
        let c64 = arena.alloc_operand(OperandType::Constant, 64);
        let c108 = arena.alloc_operand(OperandType::Constant, 108);
        let c368 = arena.alloc_operand(OperandType::Constant, 368);

        // spill_base = ((tid_y * 64 + tid_x) * 108) + 368
        let ty64 = arena.alloc_operation(
            Instruction::MULTIPLY,
            StorageKind::None,
            false,
            0,
            vec![tid_y, c64],
            2,
        );
        let tid_lin = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![ty64, tid_x],
            2,
        );
        let scaled = arena.alloc_operation(
            Instruction::MULTIPLY,
            StorageKind::None,
            false,
            0,
            vec![tid_lin, c108],
            2,
        );
        let base_expr = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![scaled, c368],
            2,
        );
        let slot4_byte = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![base_expr, c4],
            2,
        );
        let slot4_word = arena.alloc_operation(
            Instruction::SHIFT_RIGHT_U32,
            StorageKind::None,
            false,
            0,
            vec![slot4_byte, c2],
            2,
        );

        // Phase 1: slot 4 holds a non-uniform per-thread value before the loop.
        let st_tainted = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot4_word, tid_x],
            3,
        );
        arena.block_add(main, st_tainted);

        // Guarded barrier BEFORE strong update must be dropped.
        let ld_before = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot4_word],
            2,
        );
        let cmp_before = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![ld_before, c0],
            2,
        );
        let if_before = arena.alloc_block(AstBlockType::If, Some(cmp_before));
        let b_before = alloc_barrier(&mut arena);
        arena.block_add(if_before, b_before);
        arena.block_add(main, if_before);

        // Phase 2: unconditional uniform strong update `slot 4 = 0` before loop.
        let st_reset = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot4_word, c0],
            3,
        );
        arena.block_add(main, st_reset);

        // do { barrier(); slot4 += 1; if (slot4 >= cbuf[0][4]) break; } while (true);
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(c1));
        let b_in = alloc_barrier(&mut arena);
        arena.block_add(lp, b_in);
        let ld_inc = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot4_word],
            2,
        );
        let add1 = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![ld_inc, c1],
            2,
        );
        let st_inc = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot4_word, add1],
            3,
        );
        arena.block_add(lp, st_inc);

        let ld_brk = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot4_word],
            2,
        );
        let count_cb = alloc_load_cbuf(&mut arena, 0, 4);
        let cmp_brk = arena.alloc_operation(
            Instruction::COMPARE_GREATER_OR_EQUAL_U32,
            StorageKind::None,
            false,
            0,
            vec![ld_brk, count_cb],
            2,
        );
        let if_brk = arena.alloc_block(AstBlockType::If, Some(cmp_brk));
        let brk = arena.alloc_operation(
            Instruction::LOOP_BREAK,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(if_brk, brk);
        arena.block_add(lp, if_brk);
        arena.block_add(main, lp);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            !uniform.contains(&b_before),
            "spill slot holding non-uniform value before strong update must drop barrier"
        );
        assert!(
            uniform.contains(&b_in),
            "strong uniform overwrite of reused per-thread spill slot must preserve loop barrier"
        );
    }

    #[test]
    fn divergent_callee_save_restore_preserves_uniform_loop_barrier() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        let tid_x = arena.alloc_operand(OperandType::LocalVariable, 0);
        let ld_tx = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a_tx = arena.alloc_assignment(tid_x, ld_tx);
        arena.block_add(main, a_tx);

        let tid_y = arena.alloc_operand(OperandType::LocalVariable, 1);
        let ld_ty = alloc_load_input(&mut arena, IoVariable::ThreadId, 1);
        let a_ty = arena.alloc_assignment(tid_y, ld_ty);
        arena.block_add(main, a_ty);

        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let c1 = arena.alloc_operand(OperandType::Constant, 1);
        let c2 = arena.alloc_operand(OperandType::Constant, 2);
        let c8 = arena.alloc_operand(OperandType::Constant, 8);
        let c36 = arena.alloc_operand(OperandType::Constant, 36);
        let c64 = arena.alloc_operand(OperandType::Constant, 64);
        let c368 = arena.alloc_operand(OperandType::Constant, 368);

        let ty64 = arena.alloc_operation(
            Instruction::MULTIPLY,
            StorageKind::None,
            false,
            0,
            vec![tid_y, c64],
            2,
        );
        let tid_lin = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![ty64, tid_x],
            2,
        );
        let scaled = arena.alloc_operation(
            Instruction::MULTIPLY,
            StorageKind::None,
            false,
            0,
            vec![tid_lin, c36],
            2,
        );
        let base_expr = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![scaled, c368],
            2,
        );
        let slot8_byte = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![base_expr, c8],
            2,
        );
        let slot8_word = arena.alloc_operation(
            Instruction::SHIFT_RIGHT_U32,
            StorageKind::None,
            false,
            0,
            vec![slot8_byte, c2],
            2,
        );

        // u = 0; do { v = u; if (tid_x == 0) { spill[8] = u; v = spill[8]; } barrier(); u = v + 1; if (v >= cbuf) break; } while (true);
        let u = arena.alloc_operand(OperandType::LocalVariable, 2);
        let v = arena.alloc_operand(OperandType::LocalVariable, 3);
        let a_u0 = arena.alloc_assignment(u, c0);
        arena.block_add(main, a_u0);

        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(c1));
        let a_vu = arena.alloc_assignment(v, u);
        arena.block_add(lp, a_vu);

        let cmp_t0 = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![tid_x, c0],
            2,
        );
        let if_t0 = arena.alloc_block(AstBlockType::If, Some(cmp_t0));
        let st_save = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot8_word, u],
            3,
        );
        arena.block_add(if_t0, st_save);
        let ld_restore = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![c0, slot8_word],
            2,
        );
        let a_restore = arena.alloc_assignment(v, ld_restore);
        arena.block_add(if_t0, a_restore);
        arena.block_add(lp, if_t0);

        let b_in = alloc_barrier(&mut arena);
        arena.block_add(lp, b_in);

        let v_p1 = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![v, c1],
            2,
        );
        let a_u1 = arena.alloc_assignment(u, v_p1);
        arena.block_add(lp, a_u1);

        let count_cb = alloc_load_cbuf(&mut arena, 0, 4);
        let cmp_brk = arena.alloc_operation(
            Instruction::COMPARE_GREATER_OR_EQUAL_U32,
            StorageKind::None,
            false,
            0,
            vec![v, count_cb],
            2,
        );
        let if_brk = arena.alloc_block(AstBlockType::If, Some(cmp_brk));
        let brk = arena.alloc_operation(
            Instruction::LOOP_BREAK,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(if_brk, brk);
        arena.block_add(lp, if_brk);
        arena.block_add(main, lp);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            uniform.contains(&b_in),
            "callee-save/restore of an unchanged uniform local inside a divergent branch must preserve loop barrier"
        );
    }

    fn make_program_with_main(main_block: NodeId, locals: &[NodeId]) -> StructuredProgramInfo {
        let mut func = StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        );
        for &l in locals {
            func.locals.insert(l);
        }
        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        info
    }

    fn all_barriers_in(arena: &AstArena, block: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        collect_barriers_in_node(arena, block, &mut out);
        out
    }

    #[test]
    fn demote_divergent_barriers_fast_path_leaves_uniform_shader_untouched() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);
        let wg = arena.alloc_local(AggregateType::U32);
        let ld_wg = alloc_load_input(&mut arena, IoVariable::CtaId, 0);
        let a_wg = arena.alloc_assignment(wg, ld_wg);
        arena.block_add(main, a_wg);

        let n = alloc_load_cbuf(&mut arena, 0, 4);
        let cmp = arena.alloc_operation(
            Instruction::COMPARE_LESS_U32,
            StorageKind::None,
            false,
            0,
            vec![wg, n],
            2,
        );
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(cmp));
        let b = alloc_barrier(&mut arena);
        arena.block_add(lp, b);
        arena.block_add(main, lp);

        let mut info = make_program_with_main(main, &[wg]);
        let mut props = ShaderProperties::new();
        let locals_before = info.functions[0].locals.len();

        let demotion = demote_divergent_barriers(&mut info, &mut arena, &mut props, [64, 1, 1]);
        assert_eq!(
            demotion,
            BarrierDemotion::AlreadyUniform,
            "already-uniform shader must take fast path"
        );
        assert_eq!(info.functions[0].locals.len(), locals_before);
        assert_eq!(props.native_shared_memory_bytes(), 0);
        assert!(props.shared_memories().is_empty());
    }

    #[test]
    fn demote_divergent_barriers_mkw_family1_return_and_divergent_break_loop() {
        // MKW Family 1 (`idx=78`, `idx=3221`):
        // if (tid.z >= dim_z) return;
        // z = tid.z;
        // do { WG_ST; barrier(); if (tid.z == 0) { WG_LD; WG_ST; } barrier(); WG_LD; z += 4; if (z >= dim_z) break; } while (true);
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        let mut props = ShaderProperties::new();
        let smem_id = props.add_shared_memory(MemoryDefinition::new(
            "shared_memory".to_owned(),
            AggregateType::ARRAY | AggregateType::U32,
            1024,
        ));

        let tid_z = arena.alloc_local(AggregateType::U32);
        let ld_tz = alloc_load_input(&mut arena, IoVariable::ThreadId, 2);
        let a_tz = arena.alloc_assignment(tid_z, ld_tz);
        arena.block_add(main, a_tz);

        let dim_z = arena.alloc_local(AggregateType::U32);
        let ld_dim = alloc_load_cbuf(&mut arena, 3, 0);
        let a_dim = arena.alloc_assignment(dim_z, ld_dim);
        arena.block_add(main, a_dim);

        let cmp_ret = arena.alloc_operation(
            Instruction::COMPARE_GREATER_OR_EQUAL_U32,
            StorageKind::None,
            false,
            0,
            vec![tid_z, dim_z],
            2,
        );
        let if_ret = arena.alloc_block(AstBlockType::If, Some(cmp_ret));
        let ret = alloc_return(&mut arena);
        arena.block_add(if_ret, ret);
        arena.block_add(main, if_ret);

        let z = arena.alloc_local(AggregateType::U32);
        let a_z0 = arena.alloc_assignment(z, tid_z);
        arena.block_add(main, a_z0);

        let c_true = arena.alloc_operand(OperandType::Constant, 1);
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(c_true));

        let sm_c = arena.alloc_operand(OperandType::Constant, smem_id);
        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let c1 = arena.alloc_operand(OperandType::Constant, 1);
        let c4 = arena.alloc_operand(OperandType::Constant, 4);

        // WG_ST
        let st1 = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![sm_c, tid_z, z],
            3,
        );
        arena.block_add(lp, st1);

        // Barrier 1
        let b1 = alloc_barrier(&mut arena);
        arena.block_add(lp, b1);

        // if (tid.z == 0) { t = smem[0]; smem[1] = t; }
        let cmp_z0 = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![tid_z, c0],
            2,
        );
        let if_z0 = arena.alloc_block(AstBlockType::If, Some(cmp_z0));
        let t = arena.alloc_local(AggregateType::U32);
        let ld_sm0 = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![sm_c, c0],
            2,
        );
        let a_t = arena.alloc_assignment(t, ld_sm0);
        arena.block_add(if_z0, a_t);
        let st_sm1 = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![sm_c, c1, t],
            3,
        );
        arena.block_add(if_z0, st_sm1);
        arena.block_add(lp, if_z0);

        // Barrier 2
        let b2 = alloc_barrier(&mut arena);
        arena.block_add(lp, b2);

        // WG_LD + z += 4 + if (z >= dim_z) break;
        let out_v = arena.alloc_local(AggregateType::U32);
        let ld_sm1 = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![sm_c, c1],
            2,
        );
        let a_out = arena.alloc_assignment(out_v, ld_sm1);
        arena.block_add(lp, a_out);
        let z_plus_4 = arena.alloc_operation(
            Instruction::ADD,
            StorageKind::None,
            false,
            0,
            vec![z, c4],
            2,
        );
        let a_z1 = arena.alloc_assignment(z, z_plus_4);
        arena.block_add(lp, a_z1);
        let cmp_brk = arena.alloc_operation(
            Instruction::COMPARE_GREATER_OR_EQUAL_U32,
            StorageKind::None,
            false,
            0,
            vec![z, dim_z],
            2,
        );
        let if_brk = arena.alloc_block(AstBlockType::If, Some(cmp_brk));
        let brk = arena.alloc_operation(
            Instruction::LOOP_BREAK,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(if_brk, brk);
        arena.block_add(lp, if_brk);
        arena.block_add(main, lp);

        let mut info = make_program_with_main(main, &[tid_z, dim_z, z, t, out_v]);

        // Before pass: both barriers are dropped!
        let before = analyze_uniform_barriers_with_functions(&arena, main, &info.functions);
        assert!(
            before.is_empty(),
            "both Family 1 barriers start non-uniform"
        );

        let demotion = demote_divergent_barriers(&mut info, &mut arena, &mut props, [8, 8, 4]);
        assert_eq!(demotion, BarrierDemotion::Rewritten);
        assert_eq!(props.native_shared_memory_bytes(), 4);
        assert!(!props.is_native_shared_memory(smem_id));
        assert!(info.io_definitions.contains(&IoDefinition::simple(
            StorageKind::Input,
            IoVariable::ThreadId,
        )));

        // Re-running uniformity analysis must prove 100% of barriers uniform!
        let all_after = all_barriers_in(&arena, main);
        assert_eq!(
            all_after.len(),
            5,
            "expected 2 original + 2 pre-loop + 1 optimized tail barrier"
        );
        assert!(all_after.contains(&b1));
        assert!(all_after.contains(&b2));
        let uniform_after = analyze_uniform_barriers_with_functions(&arena, main, &info.functions);
        for &bar in &all_after {
            assert!(
                uniform_after.contains(&bar),
                "every barrier in transformed Family 1 AST must be workgroup-uniform"
            );
        }
    }

    #[test]
    fn demote_divergent_barriers_mkw_family2_early_return_before_barrier() {
        // MKW Family 2 (`idx=128, 692, ...`):
        // if (gid.x >= count) return;
        // shared_mem[gid.x] = gid.x;
        // barrier();
        // if (gid.x == 0) { out = shared_mem[0]; }
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);
        let mut props = ShaderProperties::new();
        let smem_id = props.add_shared_memory(MemoryDefinition::new(
            "shared_memory".to_owned(),
            AggregateType::ARRAY | AggregateType::U32,
            12288,
        ));

        let gid = arena.alloc_local(AggregateType::U32);
        let ld_gid = alloc_load_input(&mut arena, IoVariable::GlobalId, 0);
        let a_gid = arena.alloc_assignment(gid, ld_gid);
        arena.block_add(main, a_gid);

        let count = alloc_load_cbuf(&mut arena, 3, 0);
        let cmp_ret = arena.alloc_operation(
            Instruction::COMPARE_GREATER_OR_EQUAL_U32,
            StorageKind::None,
            false,
            0,
            vec![gid, count],
            2,
        );
        let if_ret = arena.alloc_block(AstBlockType::If, Some(cmp_ret));
        let ret = alloc_return(&mut arena);
        arena.block_add(if_ret, ret);
        arena.block_add(main, if_ret);

        let sm_c = arena.alloc_operand(OperandType::Constant, smem_id);
        let c0 = arena.alloc_operand(OperandType::Constant, 0);
        let st = arena.alloc_operation(
            Instruction::STORE,
            StorageKind::SharedMemory,
            false,
            0,
            vec![sm_c, gid, gid],
            3,
        );
        arena.block_add(main, st);

        let bar = alloc_barrier(&mut arena);
        arena.block_add(main, bar);

        let cmp_0 = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![gid, c0],
            2,
        );
        let if_0 = arena.alloc_block(AstBlockType::If, Some(cmp_0));
        let out_v = arena.alloc_local(AggregateType::U32);
        let ld = arena.alloc_operation(
            Instruction::LOAD,
            StorageKind::SharedMemory,
            false,
            0,
            vec![sm_c, c0],
            2,
        );
        let a_out = arena.alloc_assignment(out_v, ld);
        arena.block_add(if_0, a_out);
        arena.block_add(main, if_0);

        let mut info = make_program_with_main(main, &[gid, out_v]);

        assert!(analyze_uniform_barriers_with_functions(&arena, main, &info.functions).is_empty());
        let demotion = demote_divergent_barriers(&mut info, &mut arena, &mut props, [64, 1, 1]);
        assert_eq!(demotion, BarrierDemotion::Rewritten);
        assert_eq!(
            props.native_shared_memory_bytes(),
            0,
            "Family 2 has no barrier loop so must not allocate ryu_wg_any"
        );

        let all_after = all_barriers_in(&arena, main);
        assert_eq!(all_after, vec![bar]);
        let uniform_after = analyze_uniform_barriers_with_functions(&arena, main, &info.functions);
        assert!(uniform_after.contains(&bar));

        // Verify a deferred `if (!alive) { return; }` exists after `bar` and before `if_0`.
        let top_children = arena.block_children(main);
        let bar_pos = top_children.iter().position(|&n| n == bar).unwrap();
        let if0_pos = top_children.iter().position(|&n| n == if_0).unwrap();
        assert!(
            if0_pos > bar_pos + 1,
            "deferred return must sit between barrier and tail"
        );
        let deferred = top_children[bar_pos + 1];
        assert!(node_contains_opcode(
            &arena,
            deferred,
            Instruction::RETURN.opcode()
        ));
    }

    #[test]
    fn demote_divergent_barriers_handles_negated_if_loop_continue_while_and_non_barrier_loop_return()
     {
        // 1. Negated guard `if (tid.z < dim_z) { do { barrier(); if (tid.z == 1) continue; z += 4; } while (z < dim_z); }`
        {
            let mut arena = AstArena::new();
            let main = arena.alloc_block(AstBlockType::Main, None);
            let tid_z = arena.alloc_local(AggregateType::U32);
            let ld_tz = alloc_load_input(&mut arena, IoVariable::ThreadId, 2);
            let a_tz = arena.alloc_assignment(tid_z, ld_tz);
            arena.block_add(main, a_tz);

            let dim_z = arena.alloc_local(AggregateType::U32);
            let ld_dim = alloc_load_cbuf(&mut arena, 0, 0);
            let a_dim = arena.alloc_assignment(dim_z, ld_dim);
            arena.block_add(main, a_dim);

            let cmp_in = arena.alloc_operation(
                Instruction::COMPARE_LESS_U32,
                StorageKind::None,
                false,
                0,
                vec![tid_z, dim_z],
                2,
            );
            let if_in = arena.alloc_block(AstBlockType::If, Some(cmp_in));
            let z = arena.alloc_local(AggregateType::U32);
            let a_z0 = arena.alloc_assignment(z, tid_z);
            arena.block_add(if_in, a_z0);

            let cmp_lp = arena.alloc_operation(
                Instruction::COMPARE_LESS_U32,
                StorageKind::None,
                false,
                0,
                vec![z, dim_z],
                2,
            );
            let lp = arena.alloc_block(AstBlockType::DoWhile, Some(cmp_lp));
            let b = alloc_barrier(&mut arena);
            arena.block_add(lp, b);
            let c1 = arena.alloc_operand(OperandType::Constant, 1);
            let cmp_cont = arena.alloc_operation(
                Instruction::COMPARE_EQUAL,
                StorageKind::None,
                false,
                0,
                vec![tid_z, c1],
                2,
            );
            let if_cont = arena.alloc_block(AstBlockType::If, Some(cmp_cont));
            let cont = arena.alloc_operation(
                Instruction::LOOP_CONTINUE,
                StorageKind::None,
                false,
                0,
                vec![],
                0,
            );
            arena.block_add(if_cont, cont);
            arena.block_add(lp, if_cont);
            let c4 = arena.alloc_operand(OperandType::Constant, 4);
            let add4 = arena.alloc_operation(
                Instruction::ADD,
                StorageKind::None,
                false,
                0,
                vec![z, c4],
                2,
            );
            let a_z1 = arena.alloc_assignment(z, add4);
            arena.block_add(lp, a_z1);
            arena.block_add(if_in, lp);
            arena.block_add(main, if_in);

            let mut info = make_program_with_main(main, &[tid_z, dim_z, z]);
            let mut props = ShaderProperties::new();
            assert_eq!(
                demote_divergent_barriers(&mut info, &mut arena, &mut props, [8, 8, 4]),
                BarrierDemotion::Rewritten
            );
            let all_b = all_barriers_in(&arena, main);
            let uni = analyze_uniform_barriers_with_functions(&arena, main, &info.functions);
            assert!(all_b.contains(&b));
            assert!(all_b.iter().all(|bar| uni.contains(bar)));
        }

        // 2. `While` loop with divergent condition + barrier.
        {
            let mut arena = AstArena::new();
            let main = arena.alloc_block(AstBlockType::Main, None);
            let x = arena.alloc_local(AggregateType::U32);
            let ld_tx = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
            let a_x = arena.alloc_assignment(x, ld_tx);
            arena.block_add(main, a_x);
            let c8 = arena.alloc_operand(OperandType::Constant, 8);
            let cmp = arena.alloc_operation(
                Instruction::COMPARE_LESS_U32,
                StorageKind::None,
                false,
                0,
                vec![x, c8],
                2,
            );
            let wh = arena.alloc_block(AstBlockType::While, Some(cmp));
            let b = alloc_barrier(&mut arena);
            arena.block_add(wh, b);
            let c1 = arena.alloc_operand(OperandType::Constant, 1);
            let inc = arena.alloc_operation(
                Instruction::ADD,
                StorageKind::None,
                false,
                0,
                vec![x, c1],
                2,
            );
            let a_inc = arena.alloc_assignment(x, inc);
            arena.block_add(wh, a_inc);
            arena.block_add(main, wh);

            let mut info = make_program_with_main(main, &[x]);
            let mut props = ShaderProperties::new();
            assert_eq!(
                demote_divergent_barriers(&mut info, &mut arena, &mut props, [64, 1, 1]),
                BarrierDemotion::Rewritten
            );
            let all_b = all_barriers_in(&arena, main);
            let uni = analyze_uniform_barriers_with_functions(&arena, main, &info.functions);
            assert!(all_b.contains(&b));
            assert!(all_b.iter().all(|bar| uni.contains(bar)));
        }

        // 3. `RETURN` inside a non-barrier `DoWhile` loop followed by a `BARRIER`.
        {
            let mut arena = AstArena::new();
            let main = arena.alloc_block(AstBlockType::Main, None);
            let tid = arena.alloc_local(AggregateType::U32);
            let ld_tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
            let a_tid = arena.alloc_assignment(tid, ld_tid);
            arena.block_add(main, a_tid);
            let i = arena.alloc_local(AggregateType::S32);
            let c0 = arena.alloc_operand(OperandType::Constant, 0);
            let c1 = arena.alloc_operand(OperandType::Constant, 1);
            let c3 = arena.alloc_operand(OperandType::Constant, 3);
            let c4 = arena.alloc_operand(OperandType::Constant, 4);
            let a_i0 = arena.alloc_assignment(i, c0);
            arena.block_add(main, a_i0);

            let cmp_lp = arena.alloc_operation(
                Instruction::COMPARE_LESS,
                StorageKind::None,
                false,
                0,
                vec![i, c4],
                2,
            );
            let lp = arena.alloc_block(AstBlockType::DoWhile, Some(cmp_lp));
            let cmp_bad = arena.alloc_operation(
                Instruction::COMPARE_EQUAL,
                StorageKind::None,
                false,
                0,
                vec![tid, c3],
                2,
            );
            let if_bad = arena.alloc_block(AstBlockType::If, Some(cmp_bad));
            let ret = alloc_return(&mut arena);
            arena.block_add(if_bad, ret);
            arena.block_add(lp, if_bad);
            let inc = arena.alloc_operation(
                Instruction::ADD,
                StorageKind::None,
                false,
                0,
                vec![i, c1],
                2,
            );
            let a_i1 = arena.alloc_assignment(i, inc);
            arena.block_add(lp, a_i1);
            arena.block_add(main, lp);

            let bar = alloc_barrier(&mut arena);
            arena.block_add(main, bar);

            let mut info = make_program_with_main(main, &[tid, i]);
            let mut props = ShaderProperties::new();
            assert_eq!(
                demote_divergent_barriers(&mut info, &mut arena, &mut props, [64, 1, 1]),
                BarrierDemotion::Rewritten
            );
            assert_eq!(props.native_shared_memory_bytes(), 0);
            let uni = analyze_uniform_barriers_with_functions(&arena, main, &info.functions);
            assert!(uni.contains(&bar));
        }
    }

    #[test]
    fn demote_divergent_barriers_fails_safe_on_divergent_if_else_with_barriers_in_both_branches() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);
        let tid = arena.alloc_local(AggregateType::U32);
        let ld_tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let a_tid = arena.alloc_assignment(tid, ld_tid);
        arena.block_add(main, a_tid);
        let c16 = arena.alloc_operand(OperandType::Constant, 16);
        let cmp = arena.alloc_operation(
            Instruction::COMPARE_LESS_U32,
            StorageKind::None,
            false,
            0,
            vec![tid, c16],
            2,
        );
        let if_blk = arena.alloc_block(AstBlockType::If, Some(cmp));
        let b1 = alloc_barrier(&mut arena);
        arena.block_add(if_blk, b1);
        arena.block_add(main, if_blk);
        let else_blk = arena.alloc_block(AstBlockType::Else, None);
        let b2 = alloc_barrier(&mut arena);
        arena.block_add(else_blk, b2);
        arena.block_add(main, else_blk);

        let mut info = make_program_with_main(main, &[tid]);
        let mut props = ShaderProperties::new();
        let demotion = demote_divergent_barriers(&mut info, &mut arena, &mut props, [64, 1, 1]);
        assert_eq!(
            demotion,
            BarrierDemotion::BailedOut,
            "divergent if/else with barriers in both branches must fail safe"
        );
        assert_eq!(info.functions[0].locals.len(), 1);
        assert_eq!(props.native_shared_memory_bytes(), 0);
    }

    /// A shader that keeps values in the spill slots of each thread.
    struct SpillShader {
        arena: AstArena,
        main: NodeId,
        /// Memory of the spill slots.
        storage_kind: StorageKind,
        /// Local with the byte offset of the first spill slot in shared memory.
        spill_base: NodeId,
        /// Local with a value that differs between threads.
        thread_id: NodeId,
        /// Local with a value that is the same for the whole workgroup.
        uniform: NodeId,
        locals: Vec<NodeId>,
    }

    impl SpillShader {
        fn new(storage_kind: StorageKind) -> Self {
            let mut arena = AstArena::new();
            let main = arena.alloc_block(AstBlockType::Main, None);
            let locals: Vec<_> = (0..3)
                .map(|_| arena.alloc_local(AggregateType::S32))
                .collect();
            let mut shader = Self {
                arena,
                main,
                storage_kind,
                spill_base: locals[0],
                thread_id: locals[1],
                uniform: locals[2],
                locals,
            };
            let thread_id = alloc_load_input(&mut shader.arena, IoVariable::ThreadId, 0);
            shader.assign(main, shader.thread_id, thread_id);
            let uniform = alloc_load_cbuf(&mut shader.arena, 0, 0);
            shader.assign(main, shader.uniform, uniform);
            let [stride, start] = [64, 256].map(|value| shader.constant(value));
            let frame = shader.op(Instruction::MULTIPLY, &[shader.thread_id, stride]);
            let spill_base = shader.op(Instruction::ADD, &[frame, start]);
            shader.assign(main, shader.spill_base, spill_base);
            shader
        }

        fn constant(&mut self, value: i32) -> NodeId {
            self.arena.alloc_operand(OperandType::Constant, value)
        }

        fn local(&mut self) -> NodeId {
            let local = self.arena.alloc_local(AggregateType::S32);
            self.locals.push(local);
            local
        }

        fn op(&mut self, inst: Instruction, sources: &[NodeId]) -> NodeId {
            self.memory_op(inst, StorageKind::None, sources)
        }

        fn memory_op(
            &mut self,
            inst: Instruction,
            storage_kind: StorageKind,
            sources: &[NodeId],
        ) -> NodeId {
            let count = sources.len();
            self.arena
                .alloc_operation(inst, storage_kind, false, 0, sources.to_vec(), count)
        }

        /// The memory id and the word offset of a spill slot.
        fn slot_address(&mut self, slot: i32) -> [NodeId; 2] {
            let memory = self.constant(0);
            if self.storage_kind == StorageKind::LocalMemory {
                return [memory, self.constant(slot)];
            }
            let [offset, shift] = [slot * 4, 2].map(|value| self.constant(value));
            let byte_offset = self.op(Instruction::ADD, &[self.spill_base, offset]);
            let word_offset = self.op(Instruction::SHIFT_RIGHT_U32, &[byte_offset, shift]);
            [memory, word_offset]
        }

        fn load(&mut self, slot: i32) -> NodeId {
            let address = self.slot_address(slot);
            self.memory_op(Instruction::LOAD, self.storage_kind, &address)
        }

        fn store(&mut self, block: NodeId, slot: i32, value: NodeId) {
            let [memory, offset] = self.slot_address(slot);
            let sources = [memory, offset, value];
            let store = self.memory_op(Instruction::STORE, self.storage_kind, &sources);
            self.arena.block_add(block, store);
        }

        fn assign(&mut self, block: NodeId, local: NodeId, value: NodeId) {
            let assignment = self.arena.alloc_assignment(local, value);
            self.arena.block_add(block, assignment);
        }

        fn block(
            &mut self,
            parent: NodeId,
            block_type: AstBlockType,
            condition: Option<NodeId>,
        ) -> NodeId {
            let block = self.arena.alloc_block(block_type, condition);
            self.arena.block_add(parent, block);
            block
        }

        /// Adds an instruction without operands.
        fn statement(&mut self, block: NodeId, inst: Instruction) -> NodeId {
            let node = self.op(inst, &[]);
            self.arena.block_add(block, node);
            node
        }

        /// Adds a barrier that is executed if the value of `slot` is not zero.
        fn barrier_if_slot(&mut self, parent: NodeId, slot: i32) -> NodeId {
            let condition = self.load(slot);
            let block = self.block(parent, AstBlockType::If, Some(condition));
            self.statement(block, Instruction::BARRIER)
        }

        /// Finds the uniform ones of `barriers`, given by their name.
        fn uniform_barriers<'a>(&self, barriers: &[(&'a str, NodeId)]) -> Vec<&'a str> {
            let uniform = analyze_uniform_barriers(&self.arena, self.main);
            barriers
                .iter()
                .filter(|(_, barrier)| uniform.contains(barrier))
                .map(|&(name, _)| name)
                .collect()
        }
    }

    const SPILL_MEMORIES: [StorageKind; 2] = [StorageKind::LocalMemory, StorageKind::SharedMemory];

    #[test]
    fn if_chains_join_the_spill_slots_of_all_branches() {
        for storage_kind in SPILL_MEMORIES {
            let mut shader = SpillShader::new(storage_kind);
            let SpillShader {
                main,
                thread_id,
                uniform,
                ..
            } = shader;
            // Slot 4 is cleaned by all branches, slot 5 by all except for one.
            for slot in 0..4 {
                shader.store(main, slot, uniform);
            }
            for slot in 4..6 {
                shader.store(main, slot, thread_id);
            }

            let branch = shader.block(main, AstBlockType::If, Some(uniform));
            shader.store(branch, 0, thread_id);
            shader.store(branch, 4, uniform);
            shader.store(branch, 5, uniform);
            // The previous branch was not executed if this condition is evaluated.
            let condition = shader.load(0);
            let branch = shader.block(main, AstBlockType::ElseIf, Some(condition));
            let in_else_if = shader.statement(branch, Instruction::BARRIER);
            shader.store(branch, 1, thread_id);
            shader.store(branch, 4, uniform);
            let branch = shader.block(main, AstBlockType::Else, None);
            let in_else = shader.barrier_if_slot(branch, 1);
            shader.store(branch, 2, thread_id);
            shader.store(branch, 2, uniform);
            shader.store(branch, 4, uniform);
            shader.store(branch, 5, uniform);
            let joined = [0, 1, 2, 3, 4, 5].map(|slot| shader.barrier_if_slot(main, slot));

            // Without an `else`, the state before the chain is part of the result.
            let branch = shader.block(main, AstBlockType::If, Some(uniform));
            shader.store(branch, 0, uniform);
            shader.store(branch, 3, thread_id);
            let branch = shader.block(main, AstBlockType::ElseIf, Some(uniform));
            shader.store(branch, 0, uniform);
            let open = [0, 2, 3].map(|slot| shader.barrier_if_slot(main, slot));

            let barriers = [
                ("in else-if", in_else_if),
                ("in else", in_else),
                ("joined 0", joined[0]),
                ("joined 1", joined[1]),
                ("joined 2", joined[2]),
                ("joined 3", joined[3]),
                ("joined 4", joined[4]),
                ("joined 5", joined[5]),
                ("open 0", open[0]),
                ("open 2", open[1]),
                ("open 3", open[2]),
            ];
            let expected = [
                "in else-if",
                "in else",
                "joined 2",
                "joined 3",
                "joined 4",
                "open 2",
            ];
            assert_eq!(shader.uniform_barriers(&barriers), expected);
        }
    }

    #[test]
    fn loops_carry_spill_slots_over_all_edges() {
        let loop_types = [AstBlockType::While, AstBlockType::DoWhile];
        for (storage_kind, loop_type) in SPILL_MEMORIES
            .into_iter()
            .flat_map(|kind| loop_types.map(|loop_type| (kind, loop_type)))
        {
            let mut shader = SpillShader::new(storage_kind);
            let SpillShader {
                main,
                thread_id,
                uniform,
                ..
            } = shader;
            for slot in 0..5 {
                shader.store(main, slot, uniform);
            }
            shader.store(main, 5, thread_id);

            let body = shader.block(main, loop_type, Some(uniform));
            let at_start = [0, 1, 2, 3, 4, 5].map(|slot| shader.barrier_if_slot(body, slot));
            // Slot 1 only gets the value of slot 0 in the next iteration.
            let previous = shader.load(0);
            shader.store(body, 1, previous);
            shader.store(body, 0, thread_id);
            shader.store(body, 5, uniform);
            // Slots 2 and 3 only differ between threads right after the jumps.
            for (slot, jump) in [
                (2, Instruction::LOOP_CONTINUE),
                (3, Instruction::LOOP_BREAK),
            ] {
                let branch = shader.block(body, AstBlockType::If, Some(uniform));
                shader.store(branch, slot, thread_id);
                shader.statement(branch, jump);
                shader.store(body, slot, uniform);
            }
            let at_end = [2, 3, 4, 5].map(|slot| shader.barrier_if_slot(body, slot));
            let after = [2, 3, 4, 5].map(|slot| shader.barrier_if_slot(main, slot));

            let barriers = [
                ("start 0", at_start[0]),
                ("start 1", at_start[1]),
                ("start 2", at_start[2]),
                ("start 3", at_start[3]),
                ("start 4", at_start[4]),
                ("start 5", at_start[5]),
                ("end 2", at_end[0]),
                ("end 3", at_end[1]),
                ("end 4", at_end[2]),
                ("end 5", at_end[3]),
                ("after 2", after[0]),
                ("after 3", after[1]),
                ("after 4", after[2]),
                ("after 5", after[3]),
            ];
            let mut expected = vec!["start 3", "start 4", "end 2", "end 3", "end 4", "end 5"];
            if loop_type == AstBlockType::While {
                // The loop may end after `continue`, or before the first iteration.
                expected.push("after 4");
            } else {
                expected.extend(["after 2", "after 4", "after 5"]);
            }
            assert_eq!(
                shader.uniform_barriers(&barriers),
                expected,
                "{storage_kind:?} {loop_type:?}"
            );
        }
    }

    #[test]
    fn restored_locals_stay_uniform_if_all_paths_agree() {
        for storage_kind in SPILL_MEMORIES {
            // Whether both branches save the same value, and whether the slot is
            // overwritten in a loop before it is restored.
            for (is_same, is_overwritten) in [(true, false), (false, false), (true, true)] {
                let mut shader = SpillShader::new(storage_kind);
                let SpillShader {
                    main,
                    thread_id,
                    uniform,
                    ..
                } = shader;
                let [restored, other] = [(); 2].map(|()| shader.local());
                shader.assign(main, restored, uniform);
                let value = alloc_load_cbuf(&mut shader.arena, 0, 1);
                shader.assign(main, other, value);

                let branch = shader.block(main, AstBlockType::If, Some(thread_id));
                shader.store(branch, 0, uniform);
                let branch = shader.block(main, AstBlockType::Else, None);
                shader.store(branch, 0, if is_same { restored } else { other });
                let body = shader.block(main, AstBlockType::While, Some(uniform));
                shader.store(body, 1, thread_id);
                if is_overwritten {
                    shader.store(body, 0, thread_id);
                }
                let saved = shader.load(0);
                shader.assign(main, restored, saved);

                let block = shader.block(main, AstBlockType::If, Some(restored));
                let barrier = shader.statement(block, Instruction::BARRIER);
                let is_uniform = !shader.uniform_barriers(&[("restored", barrier)]).is_empty();
                assert_eq!(is_uniform, is_same && !is_overwritten);
            }
        }
    }

    /// Generates statements that read and write some locals and spill slots at
    /// random, below nested branches and loops.
    struct RandomShader<'a> {
        rng: &'a mut Rng,
        shader: SpillShader,
        variables: Vec<NodeId>,
    }

    impl<'a> RandomShader<'a> {
        fn generate(rng: &'a mut Rng) -> SpillShader {
            let mut shader = SpillShader::new(rng.pick(&SPILL_MEMORIES));
            let main = shader.main;
            let mut variables: Vec<_> = (0..4).map(|_| shader.local()).collect();
            for &variable in &variables {
                shader.assign(main, variable, shader.uniform);
            }
            for slot in 0..4 {
                shader.store(main, slot, shader.uniform);
            }
            variables.push(shader.uniform);
            let mut random = Self {
                rng,
                shader,
                variables,
            };
            random.add_statements(main, 0, false);
            random.add_statements(main, 0, false);
            random.shader
        }

        fn value(&mut self) -> NodeId {
            match self.rng.below(24) {
                0 if self.rng.below(2) == 0 => self.shader.thread_id,
                1 | 2 => self.shader.constant(1),
                3..=9 => {
                    let slot = self.rng.below(4) as i32;
                    self.shader.load(slot)
                }
                10 => {
                    let source = self.value();
                    self.shader.op(Instruction::COPY, &[source])
                }
                11..=13 => {
                    let sources = [self.value(), self.value()];
                    self.shader.op(Instruction::ADD, &sources)
                }
                _ => self.rng.pick(&self.variables),
            }
        }

        fn add_block(
            &mut self,
            parent: NodeId,
            block_type: AstBlockType,
            depth: usize,
            is_in_loop: bool,
        ) {
            let condition = (block_type != AstBlockType::Else).then(|| self.value());
            let block = self.shader.block(parent, block_type, condition);
            self.add_statements(block, depth + 1, is_in_loop);
        }

        fn add_statements(&mut self, block: NodeId, depth: usize, is_in_loop: bool) {
            for _ in 0..=self.rng.below(4) {
                match self.rng.below(if depth < 3 { 20 } else { 14 }) {
                    0..=4 => {
                        let value = self.value();
                        let variable = self.rng.pick(&self.variables[..4]);
                        self.shader.assign(block, variable, value);
                    }
                    5..=8 => {
                        let value = self.value();
                        let slot = self.rng.below(4) as i32;
                        self.shader.store(block, slot, value);
                    }
                    9..=11 => {
                        self.shader.statement(block, Instruction::BARRIER);
                    }
                    12 => {
                        let jumps = if is_in_loop {
                            vec![Instruction::LOOP_BREAK, Instruction::LOOP_CONTINUE]
                        } else {
                            vec![Instruction::RETURN]
                        };
                        let condition = self.value();
                        let branch = self.shader.block(block, AstBlockType::If, Some(condition));
                        let slot = self.rng.below(4) as i32;
                        let value = self.value();
                        self.shader.store(branch, slot, value);
                        self.shader.statement(branch, self.rng.pick(&jumps));
                    }
                    13 => {
                        // Rarely, a function writes to a local.
                        if self.rng.below(4) == 0 {
                            let function = self.shader.constant(1);
                            let output = self.rng.pick(&self.variables[..4]);
                            let call = self.shader.arena.alloc_operation(
                                Instruction::CALL,
                                StorageKind::None,
                                false,
                                0,
                                vec![function, output],
                                1,
                            );
                            self.shader.arena.block_add(block, call);
                        }
                    }
                    14..=17 => {
                        self.add_block(block, AstBlockType::If, depth, is_in_loop);
                        for _ in 0..self.rng.below(3) {
                            self.add_block(block, AstBlockType::ElseIf, depth, is_in_loop);
                        }
                        if self.rng.below(2) == 0 {
                            self.add_block(block, AstBlockType::Else, depth, is_in_loop);
                        }
                    }
                    18 => self.add_block(block, AstBlockType::While, depth, true),
                    _ => self.add_block(block, AstBlockType::DoWhile, depth, true),
                }
            }
        }
    }

    /// Describes a node and its children, with locals and barriers given by id.
    fn describe(arena: &AstArena, node: NodeId, out: &mut String) {
        let (name, children) = match arena.get(node) {
            AstNodeData::Block {
                block_type,
                condition,
                ..
            } => {
                let mut children: Vec<_> = condition.iter().copied().collect();
                children.extend(arena.iter_block_children(node));
                (format!("{block_type:?}"), children)
            }
            AstNodeData::Assignment {
                destination,
                source,
            } => ("Assign".to_owned(), vec![*destination, *source]),
            AstNodeData::Operation {
                inst,
                storage_kind,
                sources,
                ..
            } => (format!("{inst:?} {storage_kind:?}"), sources.clone()),
            AstNodeData::Operand(op) if op.op_type != OperandType::LocalVariable => {
                (format!("{:?} {}", op.op_type, op.value), Vec::new())
            }
            _ => (format!("{node:?}"), Vec::new()),
        };
        out.push_str(&name);
        out.push('(');
        for child in children {
            describe(arena, child, out);
            out.push(';');
        }
        out.push(')');
    }

    #[test]
    fn random_shaders_are_classified_the_same_each_time() {
        let mut totals = [0; 3];
        for seed in 0..300 {
            let shader = RandomShader::generate(&mut Rng::new(seed));
            let barriers = all_barriers_in(&shader.arena, shader.main);
            let uniform = analyze_uniform_barriers(&shader.arena, shader.main);
            assert_eq!(
                uniform,
                analyze_uniform_barriers(&shader.arena, shader.main)
            );

            let [first, second] = [(); 2].map(|()| {
                let mut arena = shader.arena.clone();
                let mut info = make_program_with_main(shader.main, &shader.locals);
                let mut properties = ShaderProperties::new();
                let demotion =
                    demote_divergent_barriers(&mut info, &mut arena, &mut properties, [64, 1, 1]);
                let mut description = String::new();
                describe(&arena, shader.main, &mut description);
                (demotion, description, info.functions[0].locals.len())
            });
            assert_eq!(first, second, "seed {seed}");

            totals[0] += barriers.len();
            totals[1] += uniform.len();
            totals[2] += usize::from(first.0 == BarrierDemotion::Rewritten);
        }
        // Barriers, uniform ones, and shaders where the others are demoted. Only
        // change these if the analysis is meant to have other results.
        assert_eq!(totals, [2311, 598, 23]);
    }

    #[test]
    fn subgroup_barrier_preserved_in_uniform_analysis_and_uniformizer() {
        let mut arena = AstArena::new();
        let main = arena.alloc_block(AstBlockType::Main, None);

        // Top-level uniform `SUBGROUP_BARRIER` (e.g. `LDSM` subgroup sync).
        let sb_top = arena.alloc_operation(
            Instruction::SUBGROUP_BARRIER,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(main, sb_top);

        // Divergent `if (tid.x == 0) { subgroupBarrier(); }`.
        let tid = alloc_load_input(&mut arena, IoVariable::ThreadId, 0);
        let zero = arena.alloc_operand(OperandType::Constant, 0);
        let cond = arena.alloc_operation(
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            false,
            0,
            vec![tid, zero],
            2,
        );
        let if_blk = arena.alloc_block(AstBlockType::If, Some(cond));
        let sb_div = arena.alloc_operation(
            Instruction::SUBGROUP_BARRIER,
            StorageKind::None,
            false,
            0,
            vec![],
            0,
        );
        arena.block_add(if_blk, sb_div);
        arena.block_add(main, if_blk);

        let uniform = analyze_uniform_barriers(&arena, main);
        assert!(
            uniform.contains(&sb_top),
            "uniform SUBGROUP_BARRIER must be preserved in uniform_barriers"
        );
        assert!(
            !uniform.contains(&sb_div),
            "divergent SUBGROUP_BARRIER must not be classified as uniform before demotion"
        );

        let mut info = make_program_with_main(main, &[]);
        let mut props = ShaderProperties::new();
        assert_eq!(
            demote_divergent_barriers(&mut info, &mut arena, &mut props, [64, 1, 1]),
            BarrierDemotion::Rewritten,
            "divergent SUBGROUP_BARRIER should be hoisted by demote_divergent_barriers"
        );
        let uniform_after = analyze_uniform_barriers_with_functions(&arena, main, &info.functions);
        assert!(uniform_after.contains(&sb_top));
        assert!(uniform_after.contains(&sb_div));
    }

    #[test]
    fn barriers_in_helper_functions_are_reported() {
        for has_main_barrier in [false, true] {
            let mut arena = AstArena::new();
            let main = arena.alloc_block(AstBlockType::Main, None);
            if has_main_barrier {
                let barrier = alloc_barrier(&mut arena);
                arena.block_add(main, barrier);
            }
            let mut info = make_program_with_main(main, &[]);
            let mut props = ShaderProperties::new();
            let mut demote = |info: &mut StructuredProgramInfo, arena: &mut AstArena| {
                demote_divergent_barriers(info, arena, &mut props, [64, 1, 1])
            };
            assert_eq!(
                demote(&mut info, &mut arena),
                BarrierDemotion::AlreadyUniform
            );

            // Also if it is not at the top level of the function.
            let helper = arena.alloc_block(AstBlockType::Main, None);
            let condition = arena.alloc_operand(OperandType::Constant, 1);
            let if_block = arena.alloc_block(AstBlockType::If, Some(condition));
            let barrier = alloc_barrier(&mut arena);
            arena.block_add(if_block, barrier);
            arena.block_add(helper, if_block);
            info.functions.push(StructuredFunction::new(
                helper,
                "fun1".to_string(),
                AggregateType::VOID,
                vec![],
                vec![],
            ));
            assert_eq!(demote(&mut info, &mut arena), BarrierDemotion::BailedOut);
        }
    }
}
