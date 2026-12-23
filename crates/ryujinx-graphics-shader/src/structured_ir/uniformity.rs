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

use std::collections::{HashMap, HashSet};

use crate::ir::{Instruction, IoVariable, OperandType, StorageKind};
use crate::structured_ir::structured_function::StructuredFunction;
use crate::structured_ir::{AstArena, AstBlockType, AstNodeData, NodeId};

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
    uniform_return_funcs: HashSet<i32>,
    /// True if the shader contains any `BdaGlobalStore*` or `BdaGlobalAtomic*`
    /// helper (meaning arbitrary BDA writes may alias a storage buffer).
    has_any_bda_write: bool,
    /// Storage-buffer bindings that are written or atomically updated anywhere
    /// in the shader.
    written_ssbos: HashSet<i32>,
    /// True if any storage-buffer write/atomic uses a non-constant binding.
    has_dynamic_ssbo_write: bool,
    /// Single-definition `LocalVariable`s in `main_block` (`dst -> src`), used
    /// to unwrap address expressions when recognizing per-thread spill frames.
    single_def_locals: HashMap<NodeId, NodeId>,
    /// `LocalVariable`s assigned more than once or passed as a `CALL` out-arg.
    multi_def_locals: HashSet<NodeId>,
    /// Whether `ThreadId.y` or `ThreadId.z` is referenced anywhere in the shader.
    uses_tid_y: bool,
    uses_tid_z: bool,
    /// True if any `LocalMemory` write/atomic uses a non-constant offset or
    /// occurs in a helper function.
    has_dynamic_lmem_write: bool,
    /// `LocalMemory` constant word offsets touched by atomics (always tainted).
    atomic_lmem_slots: HashSet<i32>,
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
    smem_frame_bounds: HashMap<SharedSpillFrame, (i32, i32)>,
    /// Candidate `SharedMemory` spill frames that have at least one `STORE`.
    written_smem_frames: HashSet<SharedSpillFrame>,
    /// Spill slots validated as provably disjoint and written at least once.
    written_spill_slots: HashSet<SpillSlot>,
    /// Spill slots touched by atomics (pre-tainted in the fixed point).
    atomic_spill_slots: HashSet<SpillSlot>,
    /// Validated disjoint per-thread `SharedMemory` spill frames.
    valid_smem_frames: HashSet<SharedSpillFrame>,
}

impl UniformityInfo {
    fn analyze(arena: &AstArena, main_block: NodeId, functions: &[StructuredFunction]) -> Self {
        let mut info = Self::default();
        for (idx, func) in functions.iter().enumerate() {
            if func.name == "BdaGlobalConstLoad32"
                || func.name == "ConvertDoubleToFloat"
                || func.name == "ConvertFloatToDouble"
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
        let mut raw_lmem_writes: HashSet<i32> = HashSet::new();
        let mut raw_smem_writes: HashSet<(SharedSpillFrame, i32)> = HashSet::new();
        let mut raw_smem_atomics: HashSet<(SharedSpillFrame, i32)> = HashSet::new();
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
                            std::collections::hash_map::Entry::Occupied(entry) => {
                                entry.remove();
                                self.multi_def_locals.insert(dst);
                            }
                            std::collections::hash_map::Entry::Vacant(entry) => {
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
        raw_lmem_writes: &mut HashSet<i32>,
        raw_smem_writes: &mut HashSet<(SharedSpillFrame, i32)>,
        raw_smem_atomics: &mut HashSet<(SharedSpillFrame, i32)>,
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
                        if !is_main {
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
    single_def_locals: &HashMap<NodeId, NodeId>,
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
    single_def_locals: &HashMap<NodeId, NodeId>,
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
    single_def_locals: &HashMap<NodeId, NodeId>,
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
    single_def_locals: &HashMap<NodeId, NodeId>,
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
    single_def_locals: &HashMap<NodeId, NodeId>,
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
    single_def_locals: &HashMap<NodeId, NodeId>,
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
    single_def_locals: &HashMap<NodeId, NodeId>,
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
    single_def_locals: &HashMap<NodeId, NodeId>,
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
    single_def_locals: &HashMap<NodeId, NodeId>,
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
    non_uniform_locals: HashSet<NodeId>,
    non_uniform_loops: HashSet<NodeId>,
}

/// Flow-sensitive must-equal alias map tracking which canonical `LocalVariable`
/// value a `LocalVariable` or thread-private `SpillSlot` currently holds.
///
/// Used to prove that compiler-inserted callee-save / restore pairs inside a
/// divergent branch (e.g. `v = u; if (tid == 0) { spill[k] = u; ...; v = spill[k]; }`)
/// leave `v` equal to the same uniform value `u` across every invocation.
#[derive(Debug, Default, Clone)]
struct AliasState {
    local_eq: HashMap<NodeId, NodeId>,
    spill_eq: HashMap<SpillSlot, NodeId>,
    /// Reference counts of canonical targets in `local_eq` for O(1) `invalidate_local`.
    local_val_counts: HashMap<NodeId, u32>,
    /// Reference counts of canonical targets in `spill_eq` for O(1) `invalidate_local`.
    spill_val_counts: HashMap<NodeId, u32>,
}

impl AliasState {
    #[inline]
    fn dec_count(counts: &mut HashMap<NodeId, u32>, canon: NodeId) {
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

fn block_contains_barrier(arena: &AstArena, block_id: NodeId) -> bool {
    for child in arena.iter_block_children(block_id) {
        match arena.get(child) {
            AstNodeData::Operation { inst, .. }
                if inst.opcode() == Instruction::BARRIER.opcode() =>
            {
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
    if !block_contains_barrier(arena, main_block) {
        return HashSet::new();
    }
    let info = UniformityInfo::analyze(arena, main_block, functions);
    let mut state = PropagationState::default();

    // Every spill slot begins tainted (uninitialized) at function entry until
    // an unconditional workgroup-uniform store overwrites it.
    let initial_tainted_spills: HashSet<SpillSlot> = info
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
    loop {
        let prev_locals = state.non_uniform_locals.len();
        let prev_loops = state.non_uniform_loops.len();

        let mut tainted_spills = initial_tainted_spills.clone();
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

    let mut uniform_barriers = HashSet::new();
    let mut tainted_spills = initial_tainted_spills;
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
        Some(&mut uniform_barriers),
    );
    uniform_barriers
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
    break_spills: HashSet<SpillSlot>,
    /// Union of `tainted_spills` at every `LOOP_CONTINUE` targeting the
    /// enclosing loop.
    continue_spills: HashSet<SpillSlot>,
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

impl WalkEffects {
    fn merge(&mut self, other: Self) {
        self.divergent_exit |= other.divergent_exit;
        self.divergent_loop_jump |= other.divergent_loop_jump;
        self.break_spills.extend(other.break_spills);
        self.continue_spills.extend(other.continue_spills);
        if let Some(ref ba) = other.break_aliases {
            intersect_opt_aliases(&mut self.break_aliases, ba);
        }
        if let Some(ref ca) = other.continue_aliases {
            intersect_opt_aliases(&mut self.continue_aliases, ca);
        }
    }
}

/// Active `If` / `ElseIf` / `Else` chain state for flow-sensitive spill-slot
/// join, must-equal alias intersection, and condition-chain uniformity.
struct IfChainState {
    cond_chain_uniform: bool,
    pre_spills: HashSet<SpillSlot>,
    join_spills: HashSet<SpillSlot>,
    pre_aliases: AliasState,
    join_aliases: AliasState,
    has_else: bool,
}

fn flush_if_chain(
    if_chain: &mut Option<IfChainState>,
    tainted_spills: &mut HashSet<SpillSlot>,
    aliases: &mut AliasState,
) {
    if let Some(mut chain) = if_chain.take() {
        if !chain.has_else {
            chain.join_spills.extend(chain.pre_spills);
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
/// When `out_barriers` is `Some`, records every `Instruction::BARRIER` reached
/// under proven workgroup-uniform control flow with no preceding divergent
/// exit (used on the final converged pass).
#[allow(clippy::too_many_arguments)]
fn walk_block(
    arena: &AstArena,
    block_id: NodeId,
    enclosing_uniform: bool,
    mut divergently_exited: bool,
    info: &UniformityInfo,
    state: &mut PropagationState,
    tainted_spills: &mut HashSet<SpillSlot>,
    aliases: &mut AliasState,
    mut out_barriers: Option<&mut HashSet<NodeId>>,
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
                        let pre_spills = tainted_spills.clone();
                        let pre_aliases = aliases.clone();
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
                            out_barriers.as_deref_mut(),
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
                        let (prev_cond_uniform, pre_spills, pre_aliases) =
                            if_chain.as_ref().map_or_else(
                                || (true, tainted_spills.clone(), aliases.clone()),
                                |chain| {
                                    (
                                        chain.cond_chain_uniform,
                                        chain.pre_spills.clone(),
                                        chain.pre_aliases.clone(),
                                    )
                                },
                            );
                        let cond_uniform = condition
                            .is_none_or(|c| is_expr_uniform(arena, c, info, state, &pre_spills));
                        let chain_uniform = prev_cond_uniform && cond_uniform;
                        let child_uniform = cur_uniform && chain_uniform;
                        let mut branch_spills = pre_spills;
                        let mut branch_aliases = pre_aliases;
                        let sub = walk_block(
                            arena,
                            child,
                            child_uniform,
                            divergently_exited,
                            info,
                            state,
                            &mut branch_spills,
                            &mut branch_aliases,
                            out_barriers.as_deref_mut(),
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                        if let Some(ref mut chain) = if_chain {
                            chain.cond_chain_uniform = chain_uniform;
                            chain.join_spills.extend(branch_spills);
                            chain.join_aliases.intersect_with(&branch_aliases);
                        } else {
                            *tainted_spills = branch_spills;
                            *aliases = branch_aliases;
                        }
                    }
                    AstBlockType::Else => {
                        let (prev_cond_uniform, pre_spills, pre_aliases) =
                            if_chain.as_ref().map_or_else(
                                || (true, tainted_spills.clone(), aliases.clone()),
                                |chain| {
                                    (
                                        chain.cond_chain_uniform,
                                        chain.pre_spills.clone(),
                                        chain.pre_aliases.clone(),
                                    )
                                },
                            );
                        let child_uniform = cur_uniform && prev_cond_uniform;
                        let mut branch_spills = pre_spills;
                        let mut branch_aliases = pre_aliases;
                        let sub = walk_block(
                            arena,
                            child,
                            child_uniform,
                            divergently_exited,
                            info,
                            state,
                            &mut branch_spills,
                            &mut branch_aliases,
                            out_barriers.as_deref_mut(),
                        );
                        if sub.divergent_exit {
                            divergently_exited = true;
                        }
                        effects.merge(sub);
                        if let Some(ref mut chain) = if_chain {
                            chain.join_spills.extend(branch_spills);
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
                        let mut loop_in = tainted_spills.clone();
                        let mut loop_aliases = aliases.clone();
                        let (final_body_spills, final_body_aliases, final_sub) = loop {
                            let cond_uniform = condition
                                .is_none_or(|c| is_expr_uniform(arena, c, info, state, &loop_in));
                            if !cur_uniform || !cond_uniform {
                                state.non_uniform_loops.insert(child);
                            }
                            let loop_uniform = cur_uniform
                                && cond_uniform
                                && !state.non_uniform_loops.contains(&child);
                            let mut body_spills = loop_in.clone();
                            let mut body_aliases = loop_aliases.clone();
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
                                break (body_spills, body_aliases, sub);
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
                        if let Some(barriers) = out_barriers.as_deref_mut() {
                            let mut collect_spills = loop_in.clone();
                            let mut collect_aliases = loop_aliases.clone();
                            let _ = walk_block(
                                arena,
                                child,
                                loop_uniform,
                                divergently_exited,
                                info,
                                state,
                                &mut collect_spills,
                                &mut collect_aliases,
                                Some(barriers),
                            );
                        }

                        if final_sub.divergent_exit {
                            divergently_exited = true;
                            effects.divergent_exit = true;
                        }

                        // Compute post-loop spill taint and aliases.
                        let mut post_loop = if block_type == AstBlockType::While {
                            loop_in
                        } else {
                            final_body_spills
                        };
                        post_loop.extend(final_sub.break_spills);
                        *tainted_spills = post_loop;

                        let mut post_aliases = if block_type == AstBlockType::While {
                            loop_aliases
                        } else {
                            final_body_aliases
                        };
                        if let Some(ref ba) = final_sub.break_aliases {
                            post_aliases.intersect_with(ba);
                        }
                        *aliases = post_aliases;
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
                            out_barriers.as_deref_mut(),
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
                if op == Instruction::BARRIER.opcode() {
                    if cur_uniform {
                        if let Some(barriers) = out_barriers.as_deref_mut() {
                            barriers.insert(child);
                        }
                    }
                } else if op == Instruction::RETURN.opcode() || op == Instruction::DISCARD.opcode()
                {
                    if !cur_uniform {
                        divergently_exited = true;
                        effects.divergent_exit = true;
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
    non_uniform_locals: &mut HashSet<NodeId>,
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
    tainted_spills: &HashSet<SpillSlot>,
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
    tainted_spills: &HashSet<SpillSlot>,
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
