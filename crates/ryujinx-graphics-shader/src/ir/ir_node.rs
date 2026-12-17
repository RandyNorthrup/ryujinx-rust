// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Unified IR node type.
//!
//! Replaces the C# `INode` interface with an enum that dispatches to
//! [`Operation`], [`PhiNode`], [`CommentNode`], or [`TextureOperation`].

use super::instruction::Instruction;
use super::operand::Operand;
use super::operation::Operation;
use super::texture_operation::TextureOperation;

/// A phi-function source: one incoming value per predecessor block.
#[derive(Debug, Clone)]
pub struct PhiSource {
    /// Index of the predecessor basic block.
    pub block_index: usize,
    /// The incoming operand from that predecessor.
    pub operand: Operand,
}

/// SSA phi node.
///
/// Each source pairs a predecessor block index with an operand. A phi
/// node has exactly one destination.
#[derive(Debug, Clone)]
pub struct PhiNode {
    /// Destination operand.
    pub dest: Option<Operand>,
    /// Incoming (block, operand) pairs.
    sources: Vec<PhiSource>,
    /// Set of block indices already added (for dedup).
    blocks: Vec<usize>,
}

impl PhiNode {
    /// Creates a new phi node with the given destination.
    #[must_use]
    pub const fn new(dest: Operand) -> Self {
        Self {
            dest: Some(dest),
            sources: Vec::new(),
            blocks: Vec::new(),
        }
    }

    /// Adds a source from `block_index` with the given `operand`.
    ///
    /// Duplicate blocks are ignored.
    pub fn add_source(&mut self, block_index: usize, operand: Operand) {
        if !self.blocks.contains(&block_index) {
            self.blocks.push(block_index);
            self.sources.push(PhiSource {
                block_index,
                operand,
            });
        }
    }

    /// Returns the number of sources.
    #[must_use]
    pub fn sources_count(&self) -> usize {
        self.sources.len()
    }

    /// Returns the source operand at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds.
    #[must_use]
    pub fn source(&self, index: usize) -> &Operand {
        &self.sources[index].operand
    }

    /// Returns the block index for source at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds.
    #[must_use]
    pub fn block(&self, index: usize) -> usize {
        self.sources[index].block_index
    }

    /// Sets the source operand at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds.
    pub fn set_source(&mut self, index: usize, operand: Operand) {
        self.sources[index].operand = operand;
    }
}

/// A comment annotation node (no operation, just metadata).
#[derive(Debug, Clone)]
pub struct CommentNode {
    /// The comment text.
    pub comment: String,
}

impl CommentNode {
    /// Creates a new comment node.
    #[must_use]
    pub const fn new(comment: String) -> Self {
        Self { comment }
    }
}

/// Unified IR node -- one of operation, phi, comment, or texture operation.
///
/// Replaces the C# `INode` interface. The [`BasicBlock`](super::basic_block::BasicBlock)
/// stores a list of these.
#[derive(Debug, Clone)]
pub enum IrNode {
    /// A regular operation.
    Op(Operation),
    /// An SSA phi function.
    Phi(PhiNode),
    /// A comment annotation.
    Comment(CommentNode),
    /// A texture or image operation (superset of `Op`).
    TextureOp(Box<TextureOperation>),
}

impl IrNode {
    /// Returns the primary destination operand, if any.
    #[must_use]
    pub fn dest(&self) -> Option<&Operand> {
        match self {
            Self::Op(op) => op.dest(),
            Self::Phi(phi) => phi.dest.as_ref(),
            Self::Comment(_) => None,
            Self::TextureOp(t) => t.op.dest(),
        }
    }

    /// Returns the number of destinations.
    #[must_use]
    #[allow(clippy::cast_lossless)]
    pub fn dests_count(&self) -> usize {
        match self {
            Self::Op(op) => op.dests_count(),
            Self::Phi(phi) => phi.dest.is_some() as usize,
            Self::Comment(_) => 0,
            Self::TextureOp(t) => t.op.dests_count(),
        }
    }

    /// Returns the number of sources.
    #[must_use]
    pub fn sources_count(&self) -> usize {
        match self {
            Self::Op(op) => op.sources_count(),
            Self::Phi(phi) => phi.sources_count(),
            Self::Comment(_) => 0,
            Self::TextureOp(t) => t.op.sources_count(),
        }
    }

    /// Returns the instruction if this is an [`Op`](Self::Op) or [`TextureOp`](Self::TextureOp) variant.
    #[must_use]
    pub const fn inst(&self) -> Option<Instruction> {
        match self {
            Self::Op(op) => Some(op.inst),
            Self::TextureOp(t) => Some(t.op.inst),
            Self::Phi(_) | Self::Comment(_) => None,
        }
    }

    /// Returns a reference to the inner [`Operation`], if applicable.
    ///
    /// Also returns the inner operation for [`TextureOp`](Self::TextureOp) variants.
    #[must_use]
    pub const fn as_operation(&self) -> Option<&Operation> {
        match self {
            Self::Op(op) => Some(op),
            Self::TextureOp(t) => Some(&t.op),
            _ => None,
        }
    }

    /// Returns a mutable reference to the inner [`Operation`], if applicable.
    ///
    /// Also returns the inner operation for [`TextureOp`](Self::TextureOp) variants.
    #[must_use]
    pub const fn as_operation_mut(&mut self) -> Option<&mut Operation> {
        match self {
            Self::Op(op) => Some(op),
            Self::TextureOp(t) => Some(&mut t.op),
            _ => None,
        }
    }

    /// Returns a reference to the inner [`PhiNode`], if applicable.
    #[must_use]
    pub const fn as_phi(&self) -> Option<&PhiNode> {
        match self {
            Self::Phi(phi) => Some(phi),
            _ => None,
        }
    }

    /// Returns a mutable reference to the inner [`PhiNode`], if applicable.
    #[must_use]
    pub const fn as_phi_mut(&mut self) -> Option<&mut PhiNode> {
        match self {
            Self::Phi(phi) => Some(phi),
            _ => None,
        }
    }

    /// Returns a reference to the inner [`TextureOperation`], if applicable.
    #[must_use]
    pub fn as_texture_op(&self) -> Option<&TextureOperation> {
        match self {
            Self::TextureOp(t) => Some(t),
            _ => None,
        }
    }

    /// Returns a mutable reference to the inner [`TextureOperation`], if applicable.
    #[must_use]
    pub fn as_texture_op_mut(&mut self) -> Option<&mut TextureOperation> {
        match self {
            Self::TextureOp(t) => Some(t),
            _ => None,
        }
    }
}
