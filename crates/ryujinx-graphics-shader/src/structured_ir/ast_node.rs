// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Arena-based AST nodes for the structured IR.
//!
//! The C# code uses `LinkedList<IAstNode>` with mutable parent pointers.
//! In Rust we use an arena with integer handles (`NodeId`) to avoid
//! borrow-checker issues during tree transformations such as goto
//! elimination.

// Arena internals use panics for invariant violations and casts for indexing.
#![allow(
    clippy::missing_panics_doc,
    clippy::missing_const_for_fn,
    clippy::cast_possible_truncation
)]

use std::collections::HashSet;

use crate::enums::{SamplerType, TextureFormat};
use crate::ir::TextureFlags;
use crate::ir::{Instruction, OperandType, StorageKind};
use crate::translation::aggregate_type::AggregateType;

// ---------------------------------------------------------------------------
// NodeId
// ---------------------------------------------------------------------------

/// Handle into the AST arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(u32);

impl NodeId {
    /// Sentinel value for "no node".
    pub const INVALID: Self = Self(u32::MAX);

    /// Returns `true` if this handle is valid (not the sentinel).
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0 != u32::MAX
    }

    /// Raw index into the arena (for diagnostics).
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

// ---------------------------------------------------------------------------
// AstBlockType
// ---------------------------------------------------------------------------

/// Kind of structured control-flow block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AstBlockType {
    /// `do { ... } while (cond);`
    DoWhile,
    /// `if (cond) { ... }`
    If,
    /// `else { ... }`
    Else,
    /// `else if (cond) { ... }`
    ElseIf,
    /// Top-level function body.
    Main,
    /// `while (cond) { ... }` (unused in practice but kept for parity).
    While,
}

// ---------------------------------------------------------------------------
// AstOperandData
// ---------------------------------------------------------------------------

/// Data for an operand node.  Operands appear as sources in operations
/// and as destinations in assignments.
#[derive(Debug, Clone)]
pub struct AstOperandData {
    /// Operand type (constant, local variable, etc.).
    pub op_type: OperandType,
    /// Variable type (set during structuring).
    pub var_type: AggregateType,
    /// Packed value (interpretation depends on `op_type`).
    pub value: i32,
    /// Assignments that define this operand.
    pub defs: HashSet<NodeId>,
    /// Operations / assignments that use this operand.
    pub uses: HashSet<NodeId>,
}

// ---------------------------------------------------------------------------
// AstTextureOperationData
// ---------------------------------------------------------------------------

/// Extra fields for texture/image operations (extends `AstOperation` data).
#[derive(Debug, Clone)]
pub struct AstTextureOperationData {
    /// Sampler dimensionality and flags.
    pub sampler_type: SamplerType,
    /// Image format.
    pub format: TextureFormat,
    /// Texture operation flags.
    pub flags: TextureFlags,
    /// Texture descriptor set.
    pub set: i32,
    /// Texture binding.
    pub binding: i32,
    /// Sampler descriptor set.
    pub sampler_set: i32,
    /// Sampler binding.
    pub sampler_binding: i32,
}

// ---------------------------------------------------------------------------
// AstNodeData
// ---------------------------------------------------------------------------

/// Payload for each node in the AST arena.
#[derive(Debug, Clone)]
pub enum AstNodeData {
    /// A structured control-flow block containing child statements stored as an
    /// O(1) intrusive doubly-linked list through `AstEntry` sibling links.
    Block {
        /// Kind of block.
        block_type: AstBlockType,
        /// Condition expression (operand or operation node).
        condition: Option<NodeId>,
        /// First child statement in this block, if any.
        first_child: Option<NodeId>,
        /// Last child statement in this block, if any.
        last_child: Option<NodeId>,
        /// Number of direct children in this block.
        child_count: usize,
    },
    /// A single IR operation.
    Operation {
        /// Instruction opcode.
        inst: Instruction,
        /// Storage kind (for load/store).
        storage_kind: StorageKind,
        /// Full-precision flag.
        force_precise: bool,
        /// Secondary index.
        index: i32,
        /// Source operand/operation nodes.
        sources: Vec<NodeId>,
        /// Number of "real" sources (rest are out-dest operands).
        sources_count: usize,
    },
    /// A texture/image operation (superset of Operation).
    TextureOperation {
        /// Instruction opcode.
        inst: Instruction,
        /// Storage kind.
        storage_kind: StorageKind,
        /// Full-precision flag.
        force_precise: bool,
        /// Secondary index.
        index: i32,
        /// Source operand/operation nodes.
        sources: Vec<NodeId>,
        /// Number of "real" sources.
        sources_count: usize,
        /// Texture-specific data.
        tex_data: AstTextureOperationData,
    },
    /// Variable assignment: `dest = source;`
    Assignment {
        /// Destination operand node.
        destination: NodeId,
        /// Source expression node.
        source: NodeId,
    },
    /// Debug comment.
    Comment(String),
    /// An operand (variable reference, constant, etc.).
    Operand(AstOperandData),
}

// ---------------------------------------------------------------------------
// Arena entry
// ---------------------------------------------------------------------------

/// Internal arena entry.
#[derive(Debug, Clone)]
struct AstEntry {
    /// Parent block (if this node is a child of a block).
    parent: Option<NodeId>,
    /// Previous sibling in the parent block's intrusive child list.
    prev_sibling: Option<NodeId>,
    /// Next sibling in the parent block's intrusive child list.
    next_sibling: Option<NodeId>,
    /// Node payload.
    data: AstNodeData,
}

/// Zero-allocation iterator over a block's direct children.
pub struct BlockChildrenIter<'a> {
    arena: &'a AstArena,
    current: Option<NodeId>,
}

impl Iterator for BlockChildrenIter<'_> {
    type Item = NodeId;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let cur = self.current?;
        self.current = self.arena.entries[cur.0 as usize].next_sibling;
        Some(cur)
    }
}

// ---------------------------------------------------------------------------
// AstArena
// ---------------------------------------------------------------------------

/// Arena that owns all AST nodes.
///
/// Every node is identified by a [`NodeId`] handle.  The arena provides
/// methods mirroring the C# `AstBlock` / `AstHelper` APIs for tree
/// manipulation required by goto elimination and the optimiser.
#[derive(Debug, Clone)]
pub struct AstArena {
    entries: Vec<AstEntry>,
}

impl AstArena {
    /// Creates an empty arena.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    // -- allocation ---------------------------------------------------------

    /// Allocates a new node and returns its handle.
    pub fn alloc(&mut self, data: AstNodeData) -> NodeId {
        let id = NodeId(self.entries.len() as u32);
        self.entries.push(AstEntry {
            parent: None,
            prev_sibling: None,
            next_sibling: None,
            data,
        });
        id
    }

    /// Allocates a block node.
    pub fn alloc_block(&mut self, block_type: AstBlockType, condition: Option<NodeId>) -> NodeId {
        let id = self.alloc(AstNodeData::Block {
            block_type,
            condition,
            first_child: None,
            last_child: None,
            child_count: 0,
        });
        // A block is a use of its condition operand (mirrors the C#
        // `AstBlock` constructor / `Condition` setter use tracking).
        if let Some(cond) = condition {
            if cond != NodeId::INVALID {
                self.add_use(cond, id);
            }
        }
        id
    }

    /// Allocates an operand node.
    pub fn alloc_operand(&mut self, op_type: OperandType, value: i32) -> NodeId {
        self.alloc(AstNodeData::Operand(AstOperandData {
            op_type,
            var_type: AggregateType::S32,
            value,
            defs: HashSet::new(),
            uses: HashSet::new(),
        }))
    }

    /// Allocates a local-variable operand with a specific type.
    pub fn alloc_local(&mut self, var_type: AggregateType) -> NodeId {
        self.alloc(AstNodeData::Operand(AstOperandData {
            op_type: OperandType::LocalVariable,
            var_type,
            value: 0,
            defs: HashSet::new(),
            uses: HashSet::new(),
        }))
    }

    /// Allocates an operation node.
    pub fn alloc_operation(
        &mut self,
        inst: Instruction,
        storage_kind: StorageKind,
        force_precise: bool,
        index: i32,
        sources: Vec<NodeId>,
        sources_count: usize,
    ) -> NodeId {
        // The operation node is a use of each of its source operands
        // (mirrors the C# `AstOperation` constructor's `AddUse(source, this)`),
        // so the AST optimizer's dead-assignment removal sees operation uses.
        let source_ids = sources.clone();
        let id = self.alloc(AstNodeData::Operation {
            inst,
            storage_kind,
            force_precise,
            index,
            sources,
            sources_count,
        });
        for s in source_ids {
            if s != NodeId::INVALID {
                self.add_use(s, id);
            }
        }
        id
    }

    /// Allocates a texture operation node.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_texture_operation(
        &mut self,
        inst: Instruction,
        sampler_type: SamplerType,
        format: TextureFormat,
        flags: TextureFlags,
        set: i32,
        binding: i32,
        sampler_set: i32,
        sampler_binding: i32,
        index: i32,
        sources: Vec<NodeId>,
        sources_count: usize,
    ) -> NodeId {
        // As for `alloc_operation`: register this node as a use of each source
        // (the C# `TextureOperation` inherits `AstOperation`'s constructor).
        let source_ids = sources.clone();
        let id = self.alloc(AstNodeData::TextureOperation {
            inst,
            storage_kind: StorageKind::None,
            force_precise: false,
            index,
            sources,
            sources_count,
            tex_data: AstTextureOperationData {
                sampler_type,
                format,
                flags,
                set,
                binding,
                sampler_set,
                sampler_binding,
            },
        });
        for s in source_ids {
            if s != NodeId::INVALID {
                self.add_use(s, id);
            }
        }
        id
    }

    /// Allocates an assignment node and updates def/use tracking.
    pub fn alloc_assignment(&mut self, destination: NodeId, source: NodeId) -> NodeId {
        let id = self.alloc(AstNodeData::Assignment {
            destination,
            source,
        });
        self.add_def(destination, id);
        self.add_use(source, id);
        id
    }

    /// Allocates a comment node.
    pub fn alloc_comment(&mut self, text: String) -> NodeId {
        self.alloc(AstNodeData::Comment(text))
    }

    // -- read access --------------------------------------------------------

    /// Returns a reference to the node data.
    ///
    /// # Panics
    /// Panics if `id` is invalid.
    #[must_use]
    pub fn get(&self, id: NodeId) -> &AstNodeData {
        &self.entries[id.0 as usize].data
    }

    /// Returns a mutable reference to the node data.
    ///
    /// # Panics
    /// Panics if `id` is invalid.
    pub fn get_mut(&mut self, id: NodeId) -> &mut AstNodeData {
        &mut self.entries[id.0 as usize].data
    }

    /// Returns the parent block, if any.
    #[must_use]
    pub fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.entries[id.0 as usize].parent
    }

    /// Sets the parent of a node.
    pub fn set_parent(&mut self, id: NodeId, parent: Option<NodeId>) {
        self.entries[id.0 as usize].parent = parent;
    }

    // -- operand helpers ----------------------------------------------------

    /// Returns a reference to the operand data.
    ///
    /// # Panics
    /// Panics if the node is not an operand.
    #[must_use]
    pub fn operand(&self, id: NodeId) -> &AstOperandData {
        match &self.entries[id.0 as usize].data {
            AstNodeData::Operand(o) => o,
            _ => panic!("node {id:?} is not an operand"),
        }
    }

    /// Returns a mutable reference to the operand data.
    ///
    /// # Panics
    /// Panics if the node is not an operand.
    pub fn operand_mut(&mut self, id: NodeId) -> &mut AstOperandData {
        match &mut self.entries[id.0 as usize].data {
            AstNodeData::Operand(o) => o,
            _ => panic!("node {id:?} is not an operand"),
        }
    }

    /// Returns `true` if this node is an operand.
    #[must_use]
    pub fn is_operand(&self, id: NodeId) -> bool {
        matches!(&self.entries[id.0 as usize].data, AstNodeData::Operand(_))
    }

    /// Returns `true` if this node is a block.
    #[must_use]
    pub fn is_block(&self, id: NodeId) -> bool {
        matches!(&self.entries[id.0 as usize].data, AstNodeData::Block { .. })
    }

    // -- block child list manipulation (mirrors C# AstBlock) ----------------

    /// Appends a child to a block in O(1).
    pub fn block_add(&mut self, block: NodeId, child: NodeId) {
        let old_last = match &self.entries[block.0 as usize].data {
            AstNodeData::Block { last_child, .. } => *last_child,
            _ => panic!("node {block:?} is not a block"),
        };
        let entry = &mut self.entries[child.0 as usize];
        entry.parent = Some(block);
        entry.prev_sibling = old_last;
        entry.next_sibling = None;
        if let Some(last) = old_last {
            self.entries[last.0 as usize].next_sibling = Some(child);
        }
        if let AstNodeData::Block {
            first_child,
            last_child,
            child_count,
            ..
        } = &mut self.entries[block.0 as usize].data
        {
            if first_child.is_none() {
                *first_child = Some(child);
            }
            *last_child = Some(child);
            *child_count += 1;
        }
    }

    /// Prepends a child to a block in O(1).
    pub fn block_add_first(&mut self, block: NodeId, child: NodeId) {
        let old_first = match &self.entries[block.0 as usize].data {
            AstNodeData::Block { first_child, .. } => *first_child,
            _ => panic!("node {block:?} is not a block"),
        };
        let entry = &mut self.entries[child.0 as usize];
        entry.parent = Some(block);
        entry.prev_sibling = None;
        entry.next_sibling = old_first;
        if let Some(first) = old_first {
            self.entries[first.0 as usize].prev_sibling = Some(child);
        }
        if let AstNodeData::Block {
            first_child,
            last_child,
            child_count,
            ..
        } = &mut self.entries[block.0 as usize].data
        {
            *first_child = Some(child);
            if last_child.is_none() {
                *last_child = Some(child);
            }
            *child_count += 1;
        }
    }

    /// Inserts `new_child` before `reference` in a block's child list in O(1).
    pub fn block_add_before(&mut self, block: NodeId, reference: NodeId, new_child: NodeId) {
        assert!(self.is_block(block), "node {block:?} is not a block");
        if self.entries[reference.0 as usize].parent != Some(block) {
            self.entries[new_child.0 as usize].parent = Some(block);
            return;
        }
        let prev = self.entries[reference.0 as usize].prev_sibling;
        {
            let entry = &mut self.entries[new_child.0 as usize];
            entry.parent = Some(block);
            entry.prev_sibling = prev;
            entry.next_sibling = Some(reference);
        }
        self.entries[reference.0 as usize].prev_sibling = Some(new_child);
        if let Some(p) = prev {
            self.entries[p.0 as usize].next_sibling = Some(new_child);
        }
        if let AstNodeData::Block {
            first_child,
            child_count,
            ..
        } = &mut self.entries[block.0 as usize].data
        {
            if prev.is_none() {
                *first_child = Some(new_child);
            }
            *child_count += 1;
        }
    }

    /// Inserts `new_child` after `reference` in a block's child list in O(1).
    pub fn block_add_after(&mut self, block: NodeId, reference: NodeId, new_child: NodeId) {
        assert!(self.is_block(block), "node {block:?} is not a block");
        if self.entries[reference.0 as usize].parent != Some(block) {
            self.entries[new_child.0 as usize].parent = Some(block);
            return;
        }
        let next = self.entries[reference.0 as usize].next_sibling;
        {
            let entry = &mut self.entries[new_child.0 as usize];
            entry.parent = Some(block);
            entry.prev_sibling = Some(reference);
            entry.next_sibling = next;
        }
        self.entries[reference.0 as usize].next_sibling = Some(new_child);
        if let Some(n) = next {
            self.entries[n.0 as usize].prev_sibling = Some(new_child);
        }
        if let AstNodeData::Block {
            last_child,
            child_count,
            ..
        } = &mut self.entries[block.0 as usize].data
        {
            if next.is_none() {
                *last_child = Some(new_child);
            }
            *child_count += 1;
        }
    }

    /// Removes a child from a block in O(1).
    pub fn block_remove(&mut self, block: NodeId, child: NodeId) {
        assert!(self.is_block(block), "node {block:?} is not a block");
        if self.entries[child.0 as usize].parent != Some(block) {
            self.entries[child.0 as usize].parent = None;
            return;
        }
        let (prev, next) = {
            let entry = &mut self.entries[child.0 as usize];
            entry.parent = None;
            (entry.prev_sibling.take(), entry.next_sibling.take())
        };
        if let Some(p) = prev {
            self.entries[p.0 as usize].next_sibling = next;
        }
        if let Some(n) = next {
            self.entries[n.0 as usize].prev_sibling = prev;
        }
        if let AstNodeData::Block {
            first_child,
            last_child,
            child_count,
            ..
        } = &mut self.entries[block.0 as usize].data
        {
            if prev.is_none() {
                *first_child = next;
            }
            if next.is_none() {
                *last_child = prev;
            }
            *child_count -= 1;
        }
    }

    /// Iterates direct children of a block with zero allocation.
    #[must_use]
    pub fn iter_block_children(&self, block: NodeId) -> BlockChildrenIter<'_> {
        let current = match &self.entries[block.0 as usize].data {
            AstNodeData::Block { first_child, .. } => *first_child,
            _ => panic!("node {block:?} is not a block"),
        };
        BlockChildrenIter {
            arena: self,
            current,
        }
    }

    /// Returns the children of a block (collected list).
    #[must_use]
    pub fn block_children(&self, block: NodeId) -> Vec<NodeId> {
        let (mut cur, cap) = match &self.entries[block.0 as usize].data {
            AstNodeData::Block {
                first_child,
                child_count,
                ..
            } => (*first_child, *child_count),
            _ => panic!("node {block:?} is not a block"),
        };
        let mut out = Vec::with_capacity(cap);
        while let Some(id) = cur {
            out.push(id);
            cur = self.entries[id.0 as usize].next_sibling;
        }
        out
    }

    /// Returns the number of children in a block.
    #[must_use]
    pub fn block_child_count(&self, block: NodeId) -> usize {
        match &self.entries[block.0 as usize].data {
            AstNodeData::Block { child_count, .. } => *child_count,
            _ => 0,
        }
    }

    /// Returns the block type.
    #[must_use]
    pub fn block_type(&self, block: NodeId) -> AstBlockType {
        match &self.entries[block.0 as usize].data {
            AstNodeData::Block { block_type, .. } => *block_type,
            _ => panic!("node {block:?} is not a block"),
        }
    }

    /// Returns the condition of a block.
    #[must_use]
    pub fn block_condition(&self, block: NodeId) -> Option<NodeId> {
        match &self.entries[block.0 as usize].data {
            AstNodeData::Block { condition, .. } => *condition,
            _ => None,
        }
    }

    /// Sets the condition of a block.
    pub fn set_block_condition(&mut self, block: NodeId, cond: Option<NodeId>) {
        let old = if let AstNodeData::Block { condition, .. } =
            &mut self.entries[block.0 as usize].data
        {
            let old = *condition;
            *condition = cond;
            old
        } else {
            return;
        };
        // Maintain condition use tracking (C# `AstBlock.Condition` setter).
        if let Some(o) = old {
            self.remove_use(o, block);
        }
        if let Some(c) = cond {
            if c != NodeId::INVALID {
                self.add_use(c, block);
            }
        }
    }

    /// Sets the block type.
    pub fn set_block_type(&mut self, block: NodeId, bt: AstBlockType) {
        if let AstNodeData::Block { block_type, .. } = &mut self.entries[block.0 as usize].data {
            *block_type = bt;
        }
    }

    /// Combines the block's condition with `cond` via `LogicalAnd`
    /// (mirrors C# `AstBlock.AndCondition`).
    pub fn and_block_condition(&mut self, block: NodeId, cond: NodeId) {
        let new_cond = self.block_condition(block).map_or(cond, |existing| {
            self.alloc_operation(
                Instruction::LOGICAL_AND,
                StorageKind::None,
                false,
                0,
                vec![existing, cond],
                2,
            )
        });
        self.set_block_condition(block, Some(new_cond));
    }

    /// Combines the block's condition with `cond` via `LogicalOr`
    /// (mirrors C# `AstBlock.OrCondition`).
    pub fn or_block_condition(&mut self, block: NodeId, cond: NodeId) {
        let new_cond = self.block_condition(block).map_or(cond, |existing| {
            self.alloc_operation(
                Instruction::LOGICAL_OR,
                StorageKind::None,
                false,
                0,
                vec![existing, cond],
                2,
            )
        });
        self.set_block_condition(block, Some(new_cond));
    }

    /// Converts a block to `If` type (mirrors C# `TurnIntoIf`).
    pub fn turn_into_if(&mut self, block: NodeId, cond: NodeId) {
        self.set_block_condition(block, Some(cond));
        self.set_block_type(block, AstBlockType::If);
    }

    /// Converts a block to `ElseIf` type (mirrors C# `TurnIntoElseIf`).
    pub fn turn_into_else_if(&mut self, block: NodeId, cond: NodeId) {
        self.set_block_condition(block, Some(cond));
        self.set_block_type(block, AstBlockType::ElseIf);
    }

    // -- use/def tracking (mirrors C# AstHelper) ---------------------------

    /// Records that `assignment_id` defines operand `dest_id`.
    pub fn add_def(&mut self, dest_id: NodeId, assignment_id: NodeId) {
        if let AstNodeData::Operand(o) = &mut self.entries[dest_id.0 as usize].data {
            o.defs.insert(assignment_id);
        }
    }

    /// Records that `user_id` uses operand `source_id`.
    pub fn add_use(&mut self, source_id: NodeId, user_id: NodeId) {
        if let AstNodeData::Operand(o) = &mut self.entries[source_id.0 as usize].data {
            o.uses.insert(user_id);
        }
    }

    /// Removes a def record.
    pub fn remove_def(&mut self, dest_id: NodeId, assignment_id: NodeId) {
        if let AstNodeData::Operand(o) = &mut self.entries[dest_id.0 as usize].data {
            o.defs.remove(&assignment_id);
        }
    }

    /// Removes a use record.
    pub fn remove_use(&mut self, source_id: NodeId, user_id: NodeId) {
        if let AstNodeData::Operand(o) = &mut self.entries[source_id.0 as usize].data {
            o.uses.remove(&user_id);
        }
    }

    // -- assignment source replacement (for optimizer) ----------------------

    /// Returns the destination of an assignment node.
    #[must_use]
    pub fn assignment_destination(&self, id: NodeId) -> NodeId {
        match &self.entries[id.0 as usize].data {
            AstNodeData::Assignment { destination, .. } => *destination,
            _ => panic!("node {id:?} is not an assignment"),
        }
    }

    /// Returns the source of an assignment node.
    #[must_use]
    pub fn assignment_source(&self, id: NodeId) -> NodeId {
        match &self.entries[id.0 as usize].data {
            AstNodeData::Assignment { source, .. } => *source,
            _ => panic!("node {id:?} is not an assignment"),
        }
    }

    /// Replaces the source of an assignment, updating use tracking.
    pub fn set_assignment_source(&mut self, id: NodeId, new_source: NodeId) {
        if let AstNodeData::Assignment { source, .. } = &mut self.entries[id.0 as usize].data {
            let old = *source;
            *source = new_source;
            self.remove_use(old, id);
            self.add_use(new_source, id);
        }
    }

    // -- operation helpers --------------------------------------------------

    /// Returns the instruction of an operation or texture-operation node.
    #[must_use]
    pub fn operation_inst(&self, id: NodeId) -> Instruction {
        match &self.entries[id.0 as usize].data {
            AstNodeData::Operation { inst, .. } | AstNodeData::TextureOperation { inst, .. } => {
                *inst
            }
            _ => panic!("node {id:?} is not an operation"),
        }
    }

    /// Returns the sources of an operation or texture-operation.
    #[must_use]
    pub fn operation_sources(&self, id: NodeId) -> &[NodeId] {
        match &self.entries[id.0 as usize].data {
            AstNodeData::Operation { sources, .. }
            | AstNodeData::TextureOperation { sources, .. } => sources,
            _ => panic!("node {id:?} is not an operation"),
        }
    }

    /// Returns the sources count of an operation (real sources, not out-dests).
    #[must_use]
    pub fn operation_sources_count(&self, id: NodeId) -> usize {
        match &self.entries[id.0 as usize].data {
            AstNodeData::Operation { sources_count, .. }
            | AstNodeData::TextureOperation { sources_count, .. } => *sources_count,
            _ => panic!("node {id:?} is not an operation"),
        }
    }

    /// Returns the vector type component count from the operation index.
    #[must_use]
    pub fn operation_vector_type(&self, id: NodeId) -> u32 {
        let index = match &self.entries[id.0 as usize].data {
            AstNodeData::Operation { index, .. } | AstNodeData::TextureOperation { index, .. } => {
                *index
            }
            _ => return 0,
        };
        #[allow(clippy::cast_sign_loss)]
        {
            (index as u32).count_ones()
        }
    }

    // -- next/previous sibling helpers (mirrors C# AstHelper) ---------------

    /// Returns the next sibling after `id` within its parent block in O(1).
    #[must_use]
    #[inline]
    pub fn next_sibling(&self, id: NodeId) -> Option<NodeId> {
        self.entries[id.0 as usize].next_sibling
    }

    /// Returns the previous sibling before `id` within its parent block in O(1).
    #[must_use]
    #[inline]
    pub fn previous_sibling(&self, id: NodeId) -> Option<NodeId> {
        self.entries[id.0 as usize].prev_sibling
    }

    /// Returns the first child of a block in O(1).
    #[must_use]
    #[inline]
    pub fn block_first_child(&self, block: NodeId) -> Option<NodeId> {
        match &self.entries[block.0 as usize].data {
            AstNodeData::Block { first_child, .. } => *first_child,
            _ => None,
        }
    }

    /// Returns the last child of a block in O(1).
    #[must_use]
    #[inline]
    pub fn block_last_child(&self, block: NodeId) -> Option<NodeId> {
        match &self.entries[block.0 as usize].data {
            AstNodeData::Block { last_child, .. } => *last_child,
            _ => None,
        }
    }

    /// Creates a `LogicalNot` operation wrapping `cond`.
    ///
    /// Equivalent to C# `AstHelper.InverseCond`.
    pub fn inverse_cond(&mut self, cond: NodeId) -> NodeId {
        self.alloc_operation(
            Instruction::LOGICAL_NOT,
            StorageKind::None,
            false,
            0,
            vec![cond],
            1,
        )
    }
}

impl Default for AstArena {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Constants (mirrors C# IrConsts)
// ---------------------------------------------------------------------------

/// IR constant values.
pub mod ir_consts {
    /// Boolean true (as i32).
    pub const TRUE: i32 = -1; // ~0 in C#
    /// Boolean false (as i32).
    pub const FALSE: i32 = 0;
}
