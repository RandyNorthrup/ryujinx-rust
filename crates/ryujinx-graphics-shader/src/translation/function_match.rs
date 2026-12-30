// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Pattern matching for Fragment Shader Interlock (FSI) recognition.
//!
//! Scans decoded shader functions, builds use-def trees from instruction
//! blocks, and matches them against known FSI pattern trees to identify
//! built-in FSI begin/end functions.

#![allow(clippy::similar_names)]

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use crate::decoders::block::Block;
use crate::decoders::decoded_program::{DecodedProgram, FunctionType};
use crate::decoders::inst_decoders::{
    InstBfiI, InstBra, InstCal, InstFloR, InstIadd32i, InstIaddC, InstIscaddC, InstIscaddR,
    InstIsetpR, InstLdg, InstLop32i, InstLopR, InstMembar, InstPopcR, InstRed, InstRet, InstS2r,
    InstShrI, InstVote, InstXmadR,
};
use crate::decoders::inst_name::InstName;
use crate::decoders::inst_op::InstOp;
use crate::decoders::inst_props::InstProps;
use crate::decoders::operand_enums::{
    AtomSize, AvgMode, BoolOp, CacheOpLd, Ccc, IComp, LogicOp, LsSize, MembarScope, PredicateOp,
    RedOp, SReg, VoteMode, XmadCop,
};

use super::register_consts;

// ---------------------------------------------------------------------------
// Lazily-built FSI pattern trees
// ---------------------------------------------------------------------------

static FSI_GET_ADDRESS_TREE: LazyLock<Vec<PatternTreeNode>> =
    LazyLock::new(pattern_trees::fsi_get_address);
static FSI_GET_ADDRESS_V2_TREE: LazyLock<Vec<PatternTreeNode>> =
    LazyLock::new(pattern_trees::fsi_get_address_v2);
static FSI_IS_LAST_WARP_THREAD_TREE: LazyLock<Vec<PatternTreeNode>> =
    LazyLock::new(pattern_trees::fsi_is_last_warp_thread);
static FSI_BEGIN_PATTERN_TREE: LazyLock<Vec<PatternTreeNode>> =
    LazyLock::new(pattern_trees::fsi_begin_pattern);
static FSI_END_PATTERN_TREE: LazyLock<Vec<PatternTreeNode>> =
    LazyLock::new(pattern_trees::fsi_end_pattern);

// ---------------------------------------------------------------------------
// Tree nodes (built from decoded blocks)
// ---------------------------------------------------------------------------

/// Type discriminator for tree nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TreeNodeType {
    /// An instruction operation.
    Op,
    /// A label (merge point).
    Label,
}

/// A reference to a tree node with an index and inversion flag.
#[derive(Clone)]
struct TreeNodeUse {
    index: i32,
    inverted: bool,
    node: Option<Box<TreeNode>>,
}

impl TreeNodeUse {
    const fn new(index: i32, node: Option<Box<TreeNode>>) -> Self {
        Self {
            index,
            inverted: false,
            node,
        }
    }

    fn flip(self) -> Self {
        Self {
            index: self.index,
            inverted: !self.inverted,
            node: self.node,
        }
    }
}

/// A node in the instruction use-def tree.
#[derive(Clone)]
struct TreeNode {
    op: InstOp,
    uses: Vec<TreeNodeUse>,
    node_type: TreeNodeType,
    order: u8,
}

impl TreeNode {
    const fn new_label(order: u8) -> Self {
        Self {
            op: InstOp::new(0, 0, InstName::Invalid, InstProps::NONE),
            uses: Vec::new(),
            node_type: TreeNodeType::Label,
            order,
        }
    }

    const fn new_op(op: InstOp, order: u8) -> Self {
        Self {
            op,
            uses: Vec::new(),
            node_type: TreeNodeType::Op,
            order,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    const fn get_pd(&self) -> u8 {
        ((self.op.raw_op_code >> 3) & 7) as u8
    }

    #[allow(clippy::cast_possible_truncation)]
    const fn get_rd(&self) -> u8 {
        self.op.raw_op_code as u8
    }
}

// ---------------------------------------------------------------------------
// Pattern tree nodes (expected patterns)
// ---------------------------------------------------------------------------

/// A reference to a pattern tree node.
#[derive(Clone)]
struct PatternTreeNodeUse {
    index: i32,
    inverted: bool,
    node: Option<Arc<PatternTreeNode>>,
}

impl PatternTreeNodeUse {
    const fn new(index: i32, node: Option<Arc<PatternTreeNode>>) -> Self {
        Self {
            index,
            inverted: false,
            node,
        }
    }

    fn inv(self) -> Self {
        Self {
            index: self.index,
            inverted: !self.inverted,
            node: self.node,
        }
    }
}

/// A pattern tree node used for matching against instruction trees.
struct PatternTreeNode {
    uses: Vec<PatternTreeNodeUse>,
    name: InstName,
    node_type: TreeNodeType,
    order: u8,
    is_imm: bool,
    match_fn: Box<dyn Fn(u64) -> bool + Send + Sync>,
}

impl PatternTreeNode {
    fn new(
        name: InstName,
        match_fn: Box<dyn Fn(u64) -> bool + Send + Sync>,
        node_type: TreeNodeType,
        order: u8,
        is_imm: bool,
    ) -> Self {
        Self {
            uses: Vec::new(),
            name,
            node_type,
            order,
            is_imm,
            match_fn,
        }
    }

    fn matches_op(&self, op_info: &InstOp) -> bool {
        op_info.name == self.name && (self.match_fn)(op_info.raw_op_code)
    }

    /// Add a use and return self for chaining.
    fn with_use(mut self, u: PatternTreeNodeUse) -> Self {
        self.uses.push(u);
        self
    }

    /// Wrap in `Arc` and return output at index 0.
    fn out(self) -> PatternTreeNodeUse {
        PatternTreeNodeUse {
            index: 0,
            inverted: false,
            node: Some(Arc::new(self)),
        }
    }

    /// Wrap in `Arc` and return output at a specific index.
    fn out_at(self, index: i32) -> PatternTreeNodeUse {
        PatternTreeNodeUse {
            index,
            inverted: false,
            node: Some(Arc::new(self)),
        }
    }
}

// ---------------------------------------------------------------------------
// Definition tracker
// ---------------------------------------------------------------------------

/// Tracks predicate and GPR definitions during tree building.
struct DefTracker {
    pred_defs: Vec<Option<(i32, usize)>>,
    gpr_defs: Vec<Option<(i32, usize)>>,
}

impl DefTracker {
    fn new() -> Self {
        Self {
            pred_defs: vec![None; register_consts::PREDS_COUNT as usize + 1],
            gpr_defs: vec![None; register_consts::GPRS_COUNT as usize + 1],
        }
    }

    fn def_pred(&mut self, pred_index: u8, index: i32, node_idx: usize) {
        if u32::from(pred_index) != register_consts::PREDICATE_TRUE_INDEX {
            self.pred_defs[pred_index as usize] = Some((index, node_idx));
        }
    }

    fn def_gpr(&mut self, reg_index: u8, index: i32, node_idx: usize) {
        if u32::from(reg_index) != register_consts::REGISTER_ZERO_INDEX {
            self.gpr_defs[reg_index as usize] = Some((index, node_idx));
        }
    }

    fn use_pred(
        &mut self,
        nodes: &mut Vec<TreeNode>,
        pred_index: u8,
        pred_inv: bool,
    ) -> TreeNodeUse {
        if u32::from(pred_index) != register_consts::PREDICATE_TRUE_INDEX {
            if let Some((def_idx, node_idx)) = self.pred_defs[pred_index as usize].take() {
                let node = nodes.remove(node_idx);
                self.fixup_after_remove(node_idx);
                let u = TreeNodeUse::new(def_idx, Some(Box::new(node)));
                return if pred_inv { u.flip() } else { u };
            }
            let u = TreeNodeUse::new(-(i32::from(pred_index) + 2), None);
            return if pred_inv { u.flip() } else { u };
        }
        TreeNodeUse::new(-1, None)
    }

    fn use_gpr(&mut self, nodes: &mut Vec<TreeNode>, reg_index: u8) -> TreeNodeUse {
        if u32::from(reg_index) != register_consts::REGISTER_ZERO_INDEX {
            if let Some((def_idx, node_idx)) = self.gpr_defs[reg_index as usize].take() {
                let node = nodes.remove(node_idx);
                self.fixup_after_remove(node_idx);
                return TreeNodeUse::new(def_idx, Some(Box::new(node)));
            }
            return TreeNodeUse::new(-(i32::from(reg_index) + 2), None);
        }
        TreeNodeUse::new(-1, None)
    }

    /// After removing a node from `nodes` at `removed_idx`, fix all
    /// stored positions that pointed past the removed index.
    fn fixup_after_remove(&mut self, removed_idx: usize) {
        for def in self.pred_defs.iter_mut().flatten() {
            if def.1 > removed_idx {
                def.1 -= 1;
            }
        }
        for def in self.gpr_defs.iter_mut().flatten() {
            if def.1 > removed_idx {
                def.1 -= 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Build tree from decoded blocks
// ---------------------------------------------------------------------------

#[allow(clippy::cast_possible_truncation)]
fn build_tree(blocks: &[Block]) -> Vec<TreeNode> {
    let mut nodes: Vec<TreeNode> = Vec::new();
    let mut labels: HashMap<u64, usize> = HashMap::new();
    let mut defs = DefTracker::new();
    let mut order: u8 = 0;

    for block in blocks {
        if block.predecessors.len() > 1 {
            let idx = nodes.len();
            labels.insert(block.address, idx);
            nodes.push(TreeNode::new_label(order));
            order = order.wrapping_add(1);
        }

        for op in &block.op_codes {
            let node_order = if is_order_dependant(op.name) {
                order
            } else {
                0
            };
            let mut node = TreeNode::new_op(*op, node_order);

            // Add uses.
            if !op.props.contains(InstProps::NO_PRED) {
                let pred_index = ((op.raw_op_code >> 16) & 7) as u8;
                let pred_inv = (op.raw_op_code & 0x80000) != 0;
                node.uses
                    .push(defs.use_pred(&mut nodes, pred_index, pred_inv));
            }

            if op.props.contains(InstProps::PS) {
                let pred_index = ((op.raw_op_code >> 39) & 7) as u8;
                let pred_inv = (op.raw_op_code & 0x40_000_000_000) != 0;
                node.uses
                    .push(defs.use_pred(&mut nodes, pred_index, pred_inv));
            }

            if op.props.contains(InstProps::RA) {
                let ra = (op.raw_op_code >> 8) as u8;
                node.uses.push(defs.use_gpr(&mut nodes, ra));
            }

            if op.props.intersects(InstProps::RB | InstProps::RB2) {
                let rb = if op.props.contains(InstProps::RB2) {
                    op.raw_op_code as u8
                } else {
                    (op.raw_op_code >> 20) as u8
                };
                node.uses.push(defs.use_gpr(&mut nodes, rb));
            }

            if op.props.contains(InstProps::RC) {
                let rc = (op.raw_op_code >> 39) as u8;
                node.uses.push(defs.use_gpr(&mut nodes, rc));
            }

            if op.name == InstName::Bra {
                if let Some(&label_idx) = labels.get(&op.get_absolute_address()) {
                    let label_node = nodes[label_idx].clone();
                    node.uses
                        .push(TreeNodeUse::new(0, Some(Box::new(label_node))));
                }
            }

            // Make definitions.
            let mut def_index: i32 = 0;
            let pd_type = op.props & InstProps::PD_MASK;

            if !pd_type.is_empty() {
                let bit = match pd_type {
                    InstProps::PD => 3,
                    InstProps::LPD => 48,
                    InstProps::SPD => 30,
                    InstProps::TPD => 51,
                    InstProps::VPD => 45,
                    _ => panic!("Table has unknown predicate destination {pd_type:?}."),
                };
                let pred_index = ((op.raw_op_code >> bit) & 7) as u8;
                defs.def_pred(pred_index, def_index, nodes.len());
                def_index += 1;
            }

            if op.props.contains(InstProps::RD) {
                let rd = op.raw_op_code as u8;
                defs.def_gpr(rd, def_index, nodes.len());
            }

            nodes.push(node);
        }
    }

    nodes
}

const fn is_order_dependant(name: InstName) -> bool {
    matches!(
        name,
        InstName::Atom
            | InstName::AtomCas
            | InstName::Atoms
            | InstName::AtomsCas
            | InstName::Ld
            | InstName::Ldg
            | InstName::Ldl
            | InstName::Lds
            | InstName::Suatom
            | InstName::SuatomB
            | InstName::SuatomB2
            | InstName::SuatomCas
            | InstName::SuatomCasB
            | InstName::Suld
            | InstName::SuldB
            | InstName::SuldD
            | InstName::SuldDB
    )
}

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

fn matches_tree(p_tree: &[PatternTreeNode], c_tree: &[TreeNode]) -> bool {
    matches_tree_with_regs(p_tree, c_tree, None)
}

fn matches_tree_with_regs(
    p_tree: &[PatternTreeNode],
    c_tree: &[TreeNode],
    external_regs: Option<&[u8]>,
) -> bool {
    if p_tree.len() != c_tree.len() {
        return false;
    }
    p_tree
        .iter()
        .zip(c_tree.iter())
        .all(|(p, c)| matches_node(p, c, external_regs))
}

fn matches_node(p_node: &PatternTreeNode, c_node: &TreeNode, external_regs: Option<&[u8]>) -> bool {
    if !p_node.matches_op(&c_node.op)
        || p_node.node_type != c_node.node_type
        || p_node.order != c_node.order
        || p_node.is_imm != c_node.op.props.contains(InstProps::IB)
    {
        return false;
    }

    if p_node.node_type == TreeNodeType::Op {
        if p_node.uses.len() != c_node.uses.len() {
            return false;
        }

        for (p_use, c_use) in p_node.uses.iter().zip(c_node.uses.iter()) {
            if p_use.index <= -2 {
                if let Some(regs) = external_regs {
                    #[allow(clippy::cast_sign_loss)]
                    let reg_idx = (-p_use.index - 2) as usize;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let c_val = (-c_use.index - 2) as u8;
                    if reg_idx < regs.len() && regs[reg_idx] != c_val {
                        return false;
                    }
                } else if p_use.index != c_use.index {
                    return false;
                }
            } else if p_use.index != c_use.index {
                return false;
            }

            if p_use.inverted != c_use.inverted || p_use.node.is_some() != c_use.node.is_some() {
                return false;
            }

            if let (Some(p_child), Some(c_child)) = (&p_use.node, &c_use.node) {
                if !matches_node(p_child, c_child, external_regs) {
                    return false;
                }
            }
        }
    }

    true
}

/// Check if a function matches an FSI pattern (begin/end). Returns the
/// call target address if matched, so the caller can update function types.
fn matches_fsi(
    pattern: &[PatternTreeNode],
    program: &DecodedProgram,
    function_tree: &[TreeNode],
    external_regs: &mut [u8],
    blocks: &[Block],
) -> Option<u64> {
    if blocks.is_empty() {
        return None;
    }

    let call_op = blocks[0].get_last_op();
    if call_op.name != InstName::Cal {
        return None;
    }

    let call_target_addr = call_op.get_absolute_address();
    let call_target = program.get_function_by_address(call_target_addr)?;
    let call_target_blocks = call_target.blocks.as_ref()?;

    let call_target_tree = build_tree(call_target_blocks);
    if !matches_tree(&FSI_IS_LAST_WARP_THREAD_TREE, &call_target_tree) {
        return None;
    }

    external_regs[0] = call_target_tree[0].get_pd();

    if matches_tree_with_regs(pattern, function_tree, Some(external_regs)) {
        return Some(call_target_addr);
    }

    None
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Scans all functions in `program` for FSI patterns, marking matched
/// functions with the appropriate [`FunctionType`].
pub fn run_pass(program: &mut DecodedProgram) {
    let mut external_regs: [u8; 4] = [0; 4];

    let unused_address = find_fsi_get_address(program, &mut external_regs);

    if let Some(addr) = unused_address {
        if let Some(f) = program.get_function_by_address_mut(addr) {
            f.function_type = FunctionType::Unused;
        }
        match_fsi_begin_end(program, &mut external_regs);
    }
}

/// Phase 1: Find FSI get-address pattern among non-main functions.
#[allow(clippy::cast_possible_truncation)]
fn find_fsi_get_address(program: &DecodedProgram, external_regs: &mut [u8; 4]) -> Option<u64> {
    let rz = register_consts::REGISTER_ZERO_INDEX as u8;
    let mut func_addrs: Vec<u64> = program
        .functions()
        .filter(|f| f.address != program.main_function_address())
        .map(|f| f.address)
        .collect();
    func_addrs.sort_unstable();

    for &addr in &func_addrs {
        let Some(func) = program.get_function_by_address(addr) else {
            continue;
        };
        let Some(blocks) = &func.blocks else {
            continue;
        };

        let tree = build_tree(blocks);

        let ext_reg_4 = if matches_tree(&FSI_GET_ADDRESS_TREE, &tree) {
            external_regs[1] = tree[0].get_rd();
            external_regs[2] = tree[2].get_rd();
            external_regs[3] = tree[1].get_rd();
            tree[3].get_rd()
        } else if matches_tree(&FSI_GET_ADDRESS_V2_TREE, &tree) {
            external_regs[1] = tree[2].get_rd();
            external_regs[2] = tree[1].get_rd();
            external_regs[3] = tree[0].get_rd();
            tree[3].get_rd()
        } else {
            continue;
        };

        if external_regs[1] != external_regs[2]
            && external_regs[2] != external_regs[3]
            && external_regs[1] != external_regs[3]
            && external_regs[1] + 1 != external_regs[2]
            && external_regs[1] + 1 != external_regs[3]
            && external_regs[1] + 1 == ext_reg_4
            && external_regs[2] != rz
            && external_regs[3] != rz
            && ext_reg_4 != rz
        {
            return Some(addr);
        }
    }

    None
}

/// Phase 2: Match FSI begin/end patterns among non-main, non-compiler-generated functions.
fn match_fsi_begin_end(program: &mut DecodedProgram, external_regs: &mut [u8; 4]) {
    let mut func_addrs: Vec<u64> = program
        .functions()
        .filter(|f| !f.is_compiler_generated() && f.address != program.main_function_address())
        .map(|f| f.address)
        .collect();
    func_addrs.sort_unstable();

    for &addr in &func_addrs {
        let blocks_owned = {
            let Some(func) = program.get_function_by_address(addr) else {
                continue;
            };
            let Some(blocks) = &func.blocks else {
                continue;
            };
            clone_blocks(blocks)
        };

        let function_tree = build_tree(&blocks_owned);

        if let Some(target) = matches_fsi(
            &FSI_BEGIN_PATTERN_TREE,
            program,
            &function_tree,
            external_regs,
            &blocks_owned,
        ) {
            if let Some(f) = program.get_function_by_address_mut(addr) {
                f.function_type = FunctionType::BuiltInFsiBegin;
            }
            if let Some(t) = program.get_function_by_address_mut(target) {
                t.remove_caller(addr);
            }
            continue;
        }

        if let Some(target) = matches_fsi(
            &FSI_END_PATTERN_TREE,
            program,
            &function_tree,
            external_regs,
            &blocks_owned,
        ) {
            if let Some(f) = program.get_function_by_address_mut(addr) {
                f.function_type = FunctionType::BuiltInFsiEnd;
            }
            if let Some(t) = program.get_function_by_address_mut(target) {
                t.remove_caller(addr);
            }
        }
    }
}

/// Clone blocks (needed to avoid borrow conflicts with `DecodedProgram`).
fn clone_blocks(blocks: &[Block]) -> Vec<Block> {
    blocks
        .iter()
        .map(|b| {
            let mut nb = Block::new(b.address);
            nb.end_address = b.end_address;
            nb.predecessors.clone_from(&b.predecessors);
            nb.successors.clone_from(&b.successors);
            nb.op_codes.clone_from(&b.op_codes);
            nb
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Pattern tree constructor helpers
// ---------------------------------------------------------------------------

/// `PT` or `RZ` (always-true pred / zero register).
const fn pt_or_rz() -> PatternTreeNodeUse {
    PatternTreeNodeUse::new(-1, None)
}

/// Always-true predicate.
const fn pt() -> PatternTreeNodeUse {
    pt_or_rz()
}

/// Zero register.
const fn rz() -> PatternTreeNodeUse {
    pt_or_rz()
}

/// External register (call argument) at given index.
const fn call_arg(index: i32) -> PatternTreeNodeUse {
    PatternTreeNodeUse::new(-(index + 2), None)
}

fn pat_bfi(imm: u32) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Bfi,
        Box::new(move |raw| {
            let op = InstBfiI::new(raw);
            !op.write_cc() && op.imm20() == imm
        }),
        TreeNodeType::Op,
        0,
        true,
    )
}

fn pat_bra() -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Bra,
        Box::new(|raw| {
            let op = InstBra::new(raw);
            op.ccc() == Ccc::T && !op.ca()
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_cal() -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Cal,
        Box::new(|raw| {
            let op = InstCal::new(raw);
            !op.ca() && op.inc()
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_flo_u32() -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Flo,
        Box::new(|raw| {
            let op = InstFloR::new(raw);
            !op.signed() && !op.sh() && !op.neg_b() && !op.write_cc()
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_iadd(x: bool, cbuf_slot: u32, cbuf_offset: u32) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Iadd,
        Box::new(move |raw| {
            let op = InstIaddC::new(raw);
            !op.sat()
                && !op.write_cc()
                && op.x() == x
                && op.avg_mode() == AvgMode::NoNeg
                && op.cbuf_slot() == cbuf_slot
                && op.cbuf_offset() == cbuf_offset
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

#[allow(clippy::cast_sign_loss)]
fn pat_iadd32i(imm: i32) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Iadd32i,
        Box::new(move |raw| {
            let op = InstIadd32i::new(raw);
            !op.sat()
                && !op.write_cc()
                && !op.x()
                && op.avg_mode() == AvgMode::NoNeg
                && op.imm32() == imm as u32
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_iscadd_r(cc: bool, imm: u32) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Iscadd,
        Box::new(move |raw| {
            let op = InstIscaddR::new(raw);
            op.write_cc() == cc && op.avg_mode() == AvgMode::NoNeg && op.imm5() == imm
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_iscadd_c(cc: bool, imm: u32, cbuf_slot: u32, cbuf_offset: u32) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Iscadd,
        Box::new(move |raw| {
            let op = InstIscaddC::new(raw);
            op.write_cc() == cc
                && op.avg_mode() == AvgMode::NoNeg
                && op.imm5() == imm
                && op.cbuf_slot() == cbuf_slot
                && op.cbuf_offset() == cbuf_offset
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_isetp_u32(comp: IComp) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Isetp,
        Box::new(move |raw| {
            let op = InstIsetpR::new(raw);
            !op.signed() && op.i_comp() == comp && op.bop() == BoolOp::And
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_label() -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Invalid,
        Box::new(|_| true),
        TreeNodeType::Label,
        0,
        false,
    )
}

fn pat_lop(neg_b: bool, logic_op: LogicOp) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Lop,
        Box::new(move |raw| {
            let op = InstLopR::new(raw);
            !op.neg_a()
                && op.neg_b() == neg_b
                && !op.write_cc()
                && !op.x()
                && op.lop() == logic_op
                && op.predicate_op() == PredicateOp::F
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

#[allow(clippy::cast_sign_loss)]
fn pat_lop32i(logic_op: LogicOp, imm: i32) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Lop32i,
        Box::new(move |raw| {
            let op = InstLop32i::new(raw);
            !op.neg_a()
                && !op.neg_b()
                && !op.x()
                && !op.write_cc()
                && op.logic_op() == logic_op
                && op.imm32() == imm as u32
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_membar(scope: MembarScope) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Membar,
        Box::new(move |raw| InstMembar::new(raw).membar() == scope),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_popc() -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Popc,
        Box::new(|raw| !InstPopcR::new(raw).neg_b()),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_ret() -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Ret,
        Box::new(|raw| InstRet::new(raw).ccc() == Ccc::T),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_s2r(reg: SReg) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::S2r,
        Box::new(move |raw| InstS2r::new(raw).s_reg() == reg),
        TreeNodeType::Op,
        0,
        false,
    )
}

fn pat_shr_u32_w(imm: u32) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Shr,
        Box::new(move |raw| {
            let op = InstShrI::new(raw);
            // XMode == 0 means no extended mode; check raw bits since enum has no 0 variant.
            !op.signed()
                && !op.brev()
                && op.m()
                && (raw >> 43).trailing_zeros() >= 2
                && op.imm20() == imm
        }),
        TreeNodeType::Op,
        0,
        true,
    )
}

fn pat_ldg_e(cache_op: CacheOpLd, size: LsSize, order: u8) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Ldg,
        Box::new(move |raw| {
            let op = InstLdg::new(raw);
            op.e() && op.cache_op() == cache_op && op.ls_size() == size
        }),
        TreeNodeType::Op,
        order,
        false,
    )
}

fn pat_red_e(red_op: RedOp, size: AtomSize, order: u8) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Red,
        Box::new(move |raw| {
            let op = InstRed::new(raw);
            op.e() && op.red_op() == red_op && op.red_size() == size
        }),
        TreeNodeType::Op,
        order,
        false,
    )
}

fn pat_vote(mode: VoteMode) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Vote,
        Box::new(move |raw| InstVote::new(raw).vote_mode() == mode),
        TreeNodeType::Op,
        0,
        false,
    )
}

/// XMAD pattern node.
#[allow(clippy::fn_params_excessive_bools)]
fn pat_xmad(cop: XmadCop, psl: bool, mrg: bool, hilo_a: bool, hilo_b: bool) -> PatternTreeNode {
    PatternTreeNode::new(
        InstName::Xmad,
        Box::new(move |raw| {
            let op = InstXmadR::new(raw);
            op.xmad_cop() == cop
                && op.psl() == psl
                && op.mrg() == mrg
                && op.hilo_a() == hilo_a
                && op.hilo_b() == hilo_b
        }),
        TreeNodeType::Op,
        0,
        false,
    )
}

// ---------------------------------------------------------------------------
// FSI pattern trees
// ---------------------------------------------------------------------------

#[allow(clippy::wildcard_imports)]
mod pattern_trees {
    use super::*;

    pub(super) fn fsi_get_address() -> Vec<PatternTreeNode> {
        let affinity = pat_s2r(SReg::Affinity).with_use(pt()).out();
        let ticket = pat_s2r(SReg::OrderingTicket).with_use(pt()).out();

        #[allow(clippy::cast_possible_wrap)]
        let fe00 = 0xfe00_u32 as i32;

        vec![
            pat_iscadd_c(true, 2, 0, 404).with_use(pt()).with_use(
                pat_iscadd_r(false, 8)
                    .with_use(pt())
                    .with_use(
                        pat_lop32i(LogicOp::And, 0xff)
                            .with_use(pt())
                            .with_use(affinity)
                            .out(),
                    )
                    .with_use(
                        pat_lop32i(LogicOp::And, 0xff)
                            .with_use(pt())
                            .with_use(ticket.clone())
                            .out(),
                    )
                    .out(),
            ),
            pat_shr_u32_w(16).with_use(pt()).with_use(ticket.clone()),
            pat_iadd32i(0x200).with_use(pt()).with_use(
                pat_lop32i(LogicOp::And, fe00)
                    .with_use(pt())
                    .with_use(ticket)
                    .out(),
            ),
            pat_iadd(true, 0, 405).with_use(pt()).with_use(rz()),
            pat_ret().with_use(pt()),
        ]
    }

    pub(super) fn fsi_get_address_v2() -> Vec<PatternTreeNode> {
        let affinity = pat_s2r(SReg::Affinity).with_use(pt()).out();
        let ticket = pat_s2r(SReg::OrderingTicket).with_use(pt()).out();

        #[allow(clippy::cast_possible_wrap)]
        let fe00 = 0xfe00_u32 as i32;

        vec![
            pat_shr_u32_w(16).with_use(pt()).with_use(ticket.clone()),
            pat_iadd32i(0x200).with_use(pt()).with_use(
                pat_lop32i(LogicOp::And, fe00)
                    .with_use(pt())
                    .with_use(ticket.clone())
                    .out(),
            ),
            pat_iscadd_c(true, 2, 0, 404).with_use(pt()).with_use(
                pat_bfi(0x808)
                    .with_use(pt())
                    .with_use(affinity)
                    .with_use(
                        pat_lop32i(LogicOp::And, 0xff)
                            .with_use(pt())
                            .with_use(ticket)
                            .out(),
                    )
                    .out(),
            ),
            pat_iadd(true, 0, 405).with_use(pt()).with_use(rz()),
            pat_ret().with_use(pt()),
        ]
    }

    pub(super) fn fsi_is_last_warp_thread() -> Vec<PatternTreeNode> {
        let kill = pat_s2r(SReg::ThreadKill).with_use(pt()).out();
        let lane = pat_s2r(SReg::LaneId).with_use(pt()).out();

        vec![
            pat_isetp_u32(IComp::Eq)
                .with_use(pt())
                .with_use(pt())
                .with_use(
                    pat_flo_u32()
                        .with_use(pt())
                        .with_use(
                            pat_vote(VoteMode::Any)
                                .with_use(pt())
                                .with_use(
                                    pat_isetp_u32(IComp::Ne)
                                        .with_use(pt())
                                        .with_use(pt())
                                        .with_use(
                                            pat_lop(true, LogicOp::PassB)
                                                .with_use(pt())
                                                .with_use(rz())
                                                .with_use(kill)
                                                .out_at(1),
                                        )
                                        .with_use(rz())
                                        .out(),
                                )
                                .out_at(1),
                        )
                        .out(),
                )
                .with_use(lane),
            pat_ret().with_use(pt()),
        ]
    }

    /// Build the high-u16 comparison sub-pattern.
    fn high_u16_equals(x: PatternTreeNodeUse) -> PatternTreeNodeUse {
        pat_isetp_u32(IComp::Eq)
            .with_use(pt())
            .with_use(pt())
            .with_use(pat_shr_u32_w(16).with_use(pt()).with_use(x).out())
            .with_use(call_arg(3))
            .out()
    }

    pub(super) fn fsi_begin_pattern() -> Vec<PatternTreeNode> {
        let addr_lo = call_arg(1);

        let label_arc = Arc::new(pat_label());
        let label_out = PatternTreeNodeUse {
            index: 0,
            inverted: false,
            node: Some(Arc::clone(&label_arc)),
        };
        let label_for_vec = Arc::try_unwrap(label_arc).unwrap_or_else(|arc| {
            PatternTreeNode::new(
                arc.name,
                Box::new(|_| true),
                arc.node_type,
                arc.order,
                arc.is_imm,
            )
        });

        vec![
            pat_cal(),
            pat_ret().with_use(call_arg(0).inv()),
            pat_ret().with_use(high_u16_equals(
                pat_ldg_e(CacheOpLd::Cg, LsSize::B32, 0)
                    .with_use(pt())
                    .with_use(addr_lo.clone())
                    .out(),
            )),
            label_for_vec,
            pat_bra()
                .with_use(
                    high_u16_equals(
                        pat_ldg_e(CacheOpLd::Cg, LsSize::B32, 1)
                            .with_use(pt())
                            .with_use(addr_lo)
                            .out(),
                    )
                    .inv(),
                )
                .with_use(label_out),
            pat_ret().with_use(pt()),
        ]
    }

    pub(super) fn fsi_end_pattern() -> Vec<PatternTreeNode> {
        let vote_r = pat_vote(VoteMode::All)
            .with_use(pt())
            .with_use(pt())
            .out_at(1);
        let popc_r = pat_popc().with_use(pt()).with_use(vote_r).out();
        let kill = pat_s2r(SReg::ThreadKill).with_use(pt()).out();
        let lane = pat_s2r(SReg::LaneId).with_use(pt()).out();
        let addr_lo = call_arg(1);
        let inc = call_arg(2);

        vec![
            pat_cal(),
            pat_ret().with_use(call_arg(0).inv()),
            pat_membar(MembarScope::Vc).with_use(pt()),
            pat_ret().with_use(
                pat_isetp_u32(IComp::Ne)
                    .with_use(pt())
                    .with_use(pt())
                    .with_use(kill)
                    .with_use(rz())
                    .out(),
            ),
            pat_red_e(RedOp::Add, AtomSize::U32, 0)
                .with_use(
                    pat_isetp_u32(IComp::Eq)
                        .with_use(pt())
                        .with_use(pt())
                        .with_use(pat_flo_u32().with_use(pt()).with_use(popc_r.clone()).out())
                        .with_use(lane)
                        .out(),
                )
                .with_use(addr_lo)
                .with_use(
                    pat_xmad(XmadCop::Cbcc, true, false, true, true)
                        .with_use(pt())
                        .with_use(inc.clone())
                        .with_use(
                            pat_xmad(XmadCop::Cfull, false, true, false, true)
                                .with_use(pt())
                                .with_use(inc.clone())
                                .with_use(popc_r.clone())
                                .with_use(rz())
                                .out(),
                        )
                        .with_use(
                            pat_xmad(XmadCop::Cfull, false, false, false, false)
                                .with_use(pt())
                                .with_use(inc)
                                .with_use(popc_r)
                                .with_use(rz())
                                .out(),
                        )
                        .out(),
                ),
            pat_ret().with_use(pt()),
        ]
    }
}
