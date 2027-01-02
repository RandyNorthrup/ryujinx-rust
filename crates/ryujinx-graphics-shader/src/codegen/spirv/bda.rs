// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Global memory access through the guest-VA -> host `VkDeviceAddress` page table.
//!
//! Every `BdaGlobal*` call is split into a page walk (two dependent
//! `PhysicalStorageBuffer` loads) and an access through the resolved page. The
//! address of the level-1 table comes from the support buffer. Each function loads
//! it once, in its entry block, and passes it to the helpers: drivers cannot hoist
//! the load out of helpers that are kept out of line.
//!
//! A walk is reused by each access it dominates whose address is a nearby constant
//! offset from the same base. Reuse is only ever a hint: [`BdaHelper::Access`]
//! compares guest page numbers at run time and walks again when an address lies on
//! another page. An access to the very address that was walked needs no such check
//! and goes through [`BdaHelper::DirectAccess`].
//!
//! Naturally aligned 64-bit and 128-bit accesses are a single vector load or store.

use spv_generator::{Module, Word, spirv};

use crate::translation::aggregate_type::AggregateType;

use super::context::CodeGenContext;
use super::operation_result::OperationResult;

type AtomicFn =
    fn(&mut Module, Word, Word, Word, Word, Word) -> Result<Word, spv_generator::dr::Error>;

/// Guest bytes covered by one level-2 page-table entry.
pub const PAGE_SIZE: u32 = 0x1000;

/// Access performed by a `BdaGlobal*` helper function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BdaGlobalKind {
    /// 32-bit load.
    Load32,
    /// Zero-extended 8-bit load.
    LoadU8,
    /// Sign-extended 8-bit load.
    LoadS8,
    /// Zero-extended 16-bit load.
    LoadU16,
    /// Sign-extended 16-bit load.
    LoadS16,
    /// 8-byte aligned `v2uint` load.
    Load64,
    /// 16-byte aligned `v4uint` load.
    Load128,
    /// 32-bit store.
    Store32,
    /// 8-bit store.
    Store8,
    /// 16-bit store.
    Store16,
    /// 8-byte aligned `v2uint` store, taking one operand per word.
    Store64,
    /// 16-byte aligned `v4uint` store, taking one operand per word.
    Store128,
    /// Atomic add.
    AtomicAdd,
    /// Atomic bitwise AND.
    AtomicAnd,
    /// Atomic bitwise OR.
    AtomicOr,
    /// Atomic bitwise XOR.
    AtomicXor,
    /// Atomic unsigned minimum.
    AtomicMinU32,
    /// Atomic unsigned maximum.
    AtomicMaxU32,
    /// Atomic signed minimum.
    AtomicMinS32,
    /// Atomic signed maximum.
    AtomicMaxS32,
    /// Atomic exchange.
    AtomicSwap,
    /// Atomic compare-and-swap.
    AtomicCas,
}

impl BdaGlobalKind {
    /// Parses the helper names registered by `GlobalToStorage`.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "BdaGlobalLoad32" | "BdaGlobalConstLoad32" => Some(Self::Load32),
            "BdaGlobalLoadU8" => Some(Self::LoadU8),
            "BdaGlobalLoadS8" => Some(Self::LoadS8),
            "BdaGlobalLoadU16" => Some(Self::LoadU16),
            "BdaGlobalLoadS16" => Some(Self::LoadS16),
            "BdaGlobalLoad64" => Some(Self::Load64),
            "BdaGlobalLoad128" => Some(Self::Load128),
            "BdaGlobalStore32" => Some(Self::Store32),
            "BdaGlobalStore8" => Some(Self::Store8),
            "BdaGlobalStore16" => Some(Self::Store16),
            "BdaGlobalStore64" => Some(Self::Store64),
            "BdaGlobalStore128" => Some(Self::Store128),
            "BdaGlobalAtomicAdd" => Some(Self::AtomicAdd),
            "BdaGlobalAtomicAnd" => Some(Self::AtomicAnd),
            "BdaGlobalAtomicOr" => Some(Self::AtomicOr),
            "BdaGlobalAtomicXor" => Some(Self::AtomicXor),
            "BdaGlobalAtomicMinU32" => Some(Self::AtomicMinU32),
            "BdaGlobalAtomicMaxU32" => Some(Self::AtomicMaxU32),
            "BdaGlobalAtomicMinS32" => Some(Self::AtomicMinS32),
            "BdaGlobalAtomicMaxS32" => Some(Self::AtomicMaxS32),
            "BdaGlobalAtomicSwap" => Some(Self::AtomicSwap),
            "BdaGlobalAtomicCas" => Some(Self::AtomicCas),
            _ => None,
        }
    }

    /// Whether this is a load or an atomic.
    #[must_use]
    pub const fn returns_value(self) -> bool {
        !matches!(
            self,
            Self::Store32 | Self::Store8 | Self::Store16 | Self::Store64 | Self::Store128
        )
    }

    /// Whether this is a store narrower than a word, which loops around a
    /// compare-and-swap.
    #[must_use]
    pub const fn is_subword_store(self) -> bool {
        matches!(self, Self::Store8 | Self::Store16)
    }

    /// Whether this is a single atomic operation.
    #[must_use]
    pub const fn is_atomic(self) -> bool {
        matches!(
            self,
            Self::AtomicAdd
                | Self::AtomicAnd
                | Self::AtomicOr
                | Self::AtomicXor
                | Self::AtomicMinU32
                | Self::AtomicMaxU32
                | Self::AtomicMinS32
                | Self::AtomicMaxS32
                | Self::AtomicSwap
                | Self::AtomicCas
        )
    }

    /// Number of 32-bit operands that follow the address pair.
    const fn value_operands(self) -> usize {
        match self {
            Self::Load32
            | Self::LoadU8
            | Self::LoadS8
            | Self::LoadU16
            | Self::LoadS16
            | Self::Load64
            | Self::Load128 => 0,
            Self::AtomicCas | Self::Store64 => 2,
            Self::Store128 => 4,
            _ => 1,
        }
    }

    /// Number of 32-bit words moved by the memory operation.
    const fn words(self) -> u32 {
        match self {
            Self::Load64 | Self::Store64 => 2,
            Self::Load128 | Self::Store128 => 4,
            _ => 1,
        }
    }

    /// Type of the memory operation's value.
    const fn value_type(self) -> AggregateType {
        match self.words() {
            2 => AggregateType::U32.union(AggregateType::VECTOR2),
            4 => AggregateType::U32.union(AggregateType::VECTOR4),
            _ => AggregateType::U32,
        }
    }
}

/// Memory operation of an access helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BdaAccess {
    /// Access performed by the helper.
    pub kind: BdaGlobalKind,
    /// Whether the access uses a `Coherent` pointer type.
    pub is_coherent: bool,
}

/// SPIR-V helper function emitted on demand for global memory accesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BdaHelper {
    /// `(l1_bda, lo, hi) -> u64` page walk, called where a page is first touched.
    Walk,
    /// Same body as [`Self::Walk`], kept out of line for the page-crossing path
    /// so inlining an access never drags a second walk along with it.
    ColdWalk,
    /// `(page, lo, values..)` access to the very address `page` was walked for.
    DirectAccess(BdaAccess),
    /// `(page, l1_bda, page_lo, page_hi, lo, hi, values..)` access through the page
    /// of a nearby address.
    Access(BdaAccess),
}

/// Function controls of the helpers, except for [`BdaHelper::ColdWalk`], which always
/// stays out of line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BdaHelperControls {
    /// Control of [`BdaHelper::Walk`].
    pub walk: spirv::FunctionControl,
    /// Control of [`BdaHelper::Access`], except for sub-word stores.
    pub access: spirv::FunctionControl,
    /// Control of [`BdaHelper::DirectAccess`], except for sub-word stores.
    pub direct_access: spirv::FunctionControl,
    /// Control of both access helpers for sub-word stores.
    pub subword_store: spirv::FunctionControl,
}

/// A guest page already resolved at some point dominating the current block.
#[derive(Debug, Clone, Copy)]
pub struct BdaPage {
    /// Constant offset of `addr_lo` from its address base.
    pub offset: i32,
    /// Host address of the page (`0` when unmapped).
    pub host: Word,
    /// Low half of the guest address that was walked.
    pub addr_lo: Word,
    /// High half of the guest address that was walked.
    pub addr_hi: Word,
}

/// Lowers a `BdaGlobal*` call whose `args` are `[lo, hi, values..]`, all `U32`.
pub fn gen_call(ctx: &mut CodeGenContext<'_>, access: BdaAccess, args: &[Word]) -> OperationResult {
    let kind = access.kind;
    let (addr_lo, addr_hi) = (args[0], args[1]);
    let (base, offset) = ctx.resolve_address_offset(addr_lo);
    let page = ctx
        .get_cached_bda_page(base, offset, addr_hi)
        .unwrap_or_else(|| walk_page(ctx, base, offset, addr_lo, addr_hi));

    let is_direct = page.offset == offset && page.addr_hi == addr_hi;
    if kind.is_subword_store() {
        ctx.bda_subword_store_calls += 1;
    } else if is_direct {
        ctx.bda_direct_access_calls += 1;
    } else {
        ctx.bda_access_calls += 1;
    }
    let (helper, mut call_args) = if is_direct {
        (BdaHelper::DirectAccess(access), vec![page.host, addr_lo])
    } else {
        let l1_bda = ctx.get_or_load_bda_l1();
        (
            BdaHelper::Access(access),
            vec![
                page.host,
                l1_bda,
                page.addr_lo,
                page.addr_hi,
                addr_lo,
                addr_hi,
            ],
        )
    };
    call_args.extend_from_slice(&args[2..]);
    let function = ctx.bda_helper(helper);
    if kind.returns_value() {
        let value_ty = ctx.get_type(kind.value_type(), 1);
        let value = ctx
            .module
            .function_call(value_ty, function, &call_args)
            .expect("bda access");
        OperationResult::new(kind.value_type(), value)
    } else {
        let void_ty = ctx.module.type_void();
        ctx.module
            .function_call(void_ty, function, &call_args)
            .expect("bda store");
        OperationResult::INVALID
    }
}

fn walk_page(
    ctx: &mut CodeGenContext<'_>,
    base: Word,
    offset: i32,
    addr_lo: Word,
    addr_hi: Word,
) -> BdaPage {
    let l1_bda = ctx.get_or_load_bda_l1();
    let walk = ctx.bda_helper(BdaHelper::Walk);
    ctx.bda_walk_calls += 1;
    let u64_ty = ctx.module.type_int(64, 0);
    let host = ctx
        .module
        .function_call(u64_ty, walk, [l1_bda, addr_lo, addr_hi])
        .expect("bda page walk");
    let page = BdaPage {
        offset,
        host,
        addr_lo,
        addr_hi,
    };
    ctx.cache_bda_page(base, page);
    page
}

/// Loads the host address of the level-1 page table from `support_buffer[8].xy`.
pub fn load_l1_table(ctx: &mut CodeGenContext<'_>) -> Word {
    let u32_ty = ctx.type_u32();
    let s32_ty = ctx.type_s32();
    let u32v4_ty = ctx.module.type_vector(u32_ty, 4);
    let sup_var = ctx.constant_buffers[&(crate::constants::SUPPORT_BUFFER_BINDING as i32)];
    let ptr_u32v4 = ctx
        .module
        .type_pointer(None, spirv::StorageClass::Uniform, u32v4_ty);
    let field_idx = ctx.module.constant_bit32(
        s32_ty,
        crate::constants::support_buffer_field::BDA_PAGE_TABLE_ADDR as u32,
    );
    let sup_ptr = ctx
        .module
        .access_chain(ptr_u32v4, sup_var, [field_idx])
        .expect("ac bda pt");
    let sup_vec = ctx
        .module
        .load(u32v4_ty, sup_ptr, None)
        .expect("load bda pt");
    let pt_lo = ctx
        .module
        .composite_extract(u32_ty, sup_vec, [0])
        .expect("bda pt lo");
    let pt_hi = ctx
        .module
        .composite_extract(u32_ty, sup_vec, [1])
        .expect("bda pt hi");
    join_u64(ctx, pt_lo, pt_hi)
}

/// Emits the body of every helper requested so far, including helpers requested
/// by other helpers.
pub fn emit_helpers(ctx: &mut CodeGenContext<'_>, controls: BdaHelperControls) {
    let for_access = |kind: BdaGlobalKind, control| {
        if kind.is_subword_store() {
            controls.subword_store
        } else {
            control
        }
    };
    let mut index = 0;
    while let Some(&(helper, id)) = ctx.bda_helpers.get(index) {
        index += 1;
        match helper {
            BdaHelper::Walk => emit_page_walk(ctx, id, controls.walk),
            BdaHelper::ColdWalk => {
                emit_page_walk(ctx, id, spirv::FunctionControl::DONT_INLINE);
            }
            BdaHelper::DirectAccess(access) => {
                let control = for_access(access.kind, controls.direct_access);
                emit_direct_access(ctx, id, access, control);
            }
            BdaHelper::Access(access) => {
                let control = for_access(access.kind, controls.access);
                emit_page_access(ctx, id, access, control);
            }
        }
    }
}

/// Opens helper function `id` and returns its parameters.
fn begin_helper(
    ctx: &mut CodeGenContext<'_>,
    id: Word,
    return_ty: Word,
    param_tys: &[Word],
    control: spirv::FunctionControl,
) -> Vec<Word> {
    let func_ty = ctx.module.type_function(return_ty, param_tys);
    ctx.module
        .begin_function(return_ty, Some(id), control, func_ty)
        .expect("begin bda helper");
    param_tys
        .iter()
        .map(|&ty| ctx.module.function_parameter(ty).expect("bda param"))
        .collect()
}

/// Zero-extends and joins two `U32` halves into a `U64`.
fn join_u64(ctx: &mut CodeGenContext<'_>, lo: Word, hi: Word) -> Word {
    let u64_ty = ctx.module.type_int(64, 0);
    let c32 = ctx.module.constant_bit64(u64_ty, 32);
    let lo64 = ctx.module.u_convert(u64_ty, lo).expect("u64 lo");
    let hi64 = ctx.module.u_convert(u64_ty, hi).expect("u64 hi");
    let hi_sh = ctx
        .module
        .shift_left_logical(u64_ty, hi64, c32)
        .expect("shl hi");
    ctx.module.bitwise_or(u64_ty, lo64, hi_sh).expect("or u64")
}

/// Loads `((u64 *)table)[index]` from a page-table level.
fn load_table_entry(ctx: &mut CodeGenContext<'_>, table: Word, index: Word) -> Word {
    let (u64_block_ptr, u64_field_ptr) = ctx.ensure_bda_table_pointer_types();
    let s32_ty = ctx.type_s32();
    let u64_ty = ctx.module.type_int(64, 0);
    let field_zero = ctx.module.constant_bit32(s32_ty, 0);
    let shift_three = ctx.module.constant_bit64(u64_ty, 3);
    let offset = ctx
        .module
        .shift_left_logical(u64_ty, index, shift_three)
        .expect("table off");
    let addr = ctx
        .module
        .i_add(u64_ty, table, offset)
        .expect("table entry addr");
    let block = ctx
        .module
        .convert_u_to_ptr(u64_block_ptr, addr)
        .expect("u2p table entry");
    let ptr = ctx
        .module
        .access_chain(u64_field_ptr, block, [field_zero])
        .expect("ac table entry");
    ctx.module
        .load_aligned(u64_ty, ptr, 8)
        .expect("load table entry")
}

/// Emits the 2-level 40-bit guest-VA walk rooted at the `l1_bda` parameter,
/// returning the host address of the guest page or `0` when it is unmapped.
fn emit_page_walk(ctx: &mut CodeGenContext<'_>, id: Word, control: spirv::FunctionControl) {
    let u32_ty = ctx.type_u32();
    let u64_ty = ctx.module.type_int(64, 0);
    let bool_ty = ctx.module.type_bool();
    let c0_u64 = ctx.module.constant_bit64(u64_ty, 0);
    let c12_u64 = ctx.module.constant_bit64(u64_ty, 12);
    let c26_u64 = ctx.module.constant_bit64(u64_ty, 26);
    let c_l1_max = ctx.module.constant_bit64(u64_ty, 16384);
    let c_l2_mask = ctx.module.constant_bit64(u64_ty, 0x3FFF);

    let params = begin_helper(ctx, id, u64_ty, &[u64_ty, u32_ty, u32_ty], control);
    let lbl_entry = ctx.module.begin_block(None).expect("blk walk");
    let l1_bda = params[0];
    let guest_va = join_u64(ctx, params[1], params[2]);

    let l1_idx = ctx
        .module
        .shift_right_logical(u64_ty, guest_va, c26_u64)
        .expect("l1 idx");
    let l1_valid = ctx
        .module
        .i_not_equal(bool_ty, l1_bda, c0_u64)
        .expect("l1 != 0");
    let l1_in_bounds = ctx
        .module
        .u_less_than(bool_ty, l1_idx, c_l1_max)
        .expect("l1 < 16384");
    let has_l1 = ctx
        .module
        .logical_and(bool_ty, l1_valid, l1_in_bounds)
        .expect("has l1");

    let lbl_l1 = ctx.module.id();
    let lbl_l2 = ctx.module.id();
    let lbl_l1_end = ctx.module.id();
    let lbl_end = ctx.module.id();
    ctx.module
        .selection_merge(lbl_end, spirv::SelectionControl::NONE)
        .expect("sel merge l1");
    ctx.module
        .branch_conditional(has_l1, lbl_l1, lbl_end, [])
        .expect("br cond l1");

    // Level 1 lookup: `l2_bda = l1_bda[guest_va >> 26]`
    ctx.module.begin_block(Some(lbl_l1)).expect("blk l1");
    let l2_bda = load_table_entry(ctx, l1_bda, l1_idx);
    let has_l2 = ctx
        .module
        .i_not_equal(bool_ty, l2_bda, c0_u64)
        .expect("has l2");
    ctx.module
        .selection_merge(lbl_l1_end, spirv::SelectionControl::NONE)
        .expect("sel merge l2");
    ctx.module
        .branch_conditional(has_l2, lbl_l2, lbl_l1_end, [])
        .expect("br cond l2");

    // Level 2 lookup: `page_bda = l2_bda[(guest_va >> 12) & 0x3FFF]`
    ctx.module.begin_block(Some(lbl_l2)).expect("blk l2");
    let page_num = ctx
        .module
        .shift_right_logical(u64_ty, guest_va, c12_u64)
        .expect("page num");
    let l2_idx = ctx
        .module
        .bitwise_and(u64_ty, page_num, c_l2_mask)
        .expect("l2 idx");
    let page_bda = load_table_entry(ctx, l2_bda, l2_idx);
    ctx.module.branch(lbl_l1_end).expect("br l1 end");

    ctx.module
        .begin_block(Some(lbl_l1_end))
        .expect("blk l1 end");
    let l1_result = ctx
        .module
        .phi(u64_ty, [(page_bda, lbl_l2), (c0_u64, lbl_l1)])
        .expect("phi l1");
    ctx.module.branch(lbl_end).expect("br end");

    ctx.module.begin_block(Some(lbl_end)).expect("blk end");
    let result = ctx
        .module
        .phi(u64_ty, [(l1_result, lbl_l1_end), (c0_u64, lbl_entry)])
        .expect("phi end");
    ctx.module.ret_value(result).expect("ret page");
    ctx.module.end_function().expect("end page walk");
}

/// Opens access helper `id`, whose parameters are `prefix_tys` plus the values of `kind`.
fn begin_access_helper(
    ctx: &mut CodeGenContext<'_>,
    id: Word,
    kind: BdaGlobalKind,
    prefix_tys: &[Word],
    control: spirv::FunctionControl,
) -> Vec<Word> {
    let return_ty = if kind.returns_value() {
        ctx.get_type(kind.value_type(), 1)
    } else {
        ctx.module.type_void()
    };
    let mut param_tys = prefix_tys.to_vec();
    param_tys.resize(prefix_tys.len() + kind.value_operands(), ctx.type_u32());
    begin_helper(ctx, id, return_ty, &param_tys, control)
}

/// Emits an access to an address that lies on `known_page` for certain.
fn emit_direct_access(
    ctx: &mut CodeGenContext<'_>,
    id: Word,
    access: BdaAccess,
    control: spirv::FunctionControl,
) {
    let u32_ty = ctx.type_u32();
    let u64_ty = ctx.module.type_int(64, 0);
    let params = begin_access_helper(ctx, id, access.kind, &[u64_ty, u32_ty], control);
    let lbl_entry = ctx.module.begin_block(None).expect("blk direct");
    emit_mapped_access(ctx, access, (params[0], lbl_entry), params[1], &params[2..]);
    ctx.module.end_function().expect("end direct access");
}

/// Emits an access to `(lo, hi)`. The caller passes the page it resolved for
/// `(page_lo, page_hi)`; the page is walked again only when `(lo, hi)` lies elsewhere.
fn emit_page_access(
    ctx: &mut CodeGenContext<'_>,
    id: Word,
    access: BdaAccess,
    control: spirv::FunctionControl,
) {
    let u32_ty = ctx.type_u32();
    let u64_ty = ctx.module.type_int(64, 0);
    let bool_ty = ctx.module.type_bool();
    let c0_u32 = ctx.module.constant_bit32(u32_ty, 0);
    let c_page_mask = ctx.module.constant_bit32(u32_ty, !(PAGE_SIZE - 1));

    let prefix_tys = [u64_ty, u64_ty, u32_ty, u32_ty, u32_ty, u32_ty];
    let params = begin_access_helper(ctx, id, access.kind, &prefix_tys, control);
    let (known_page, l1_bda) = (params[0], params[1]);
    let (page_lo, page_hi) = (params[2], params[3]);
    let (addr_lo, addr_hi) = (params[4], params[5]);

    let lbl_entry = ctx.module.begin_block(None).expect("blk access");
    let lbl_crossed = ctx.module.id();
    let lbl_resolved = ctx.module.id();

    // Same guest page iff bits 12.. of both addresses match.
    let diff_lo = ctx
        .module
        .bitwise_xor(u32_ty, addr_lo, page_lo)
        .expect("xor lo");
    let diff_page = ctx
        .module
        .bitwise_and(u32_ty, diff_lo, c_page_mask)
        .expect("and page");
    let diff_hi = ctx
        .module
        .bitwise_xor(u32_ty, addr_hi, page_hi)
        .expect("xor hi");
    let diff = ctx
        .module
        .bitwise_or(u32_ty, diff_page, diff_hi)
        .expect("or diff");
    let same_page = ctx
        .module
        .i_equal(bool_ty, diff, c0_u32)
        .expect("same page");
    ctx.module
        .selection_merge(lbl_resolved, spirv::SelectionControl::NONE)
        .expect("sel merge page");
    ctx.module
        .branch_conditional(same_page, lbl_resolved, lbl_crossed, [])
        .expect("br cond page");

    ctx.module
        .begin_block(Some(lbl_crossed))
        .expect("blk crossed");
    let cold_walk = ctx.bda_helper(BdaHelper::ColdWalk);
    let other_page = ctx
        .module
        .function_call(u64_ty, cold_walk, [l1_bda, addr_lo, addr_hi])
        .expect("bda cold walk");
    ctx.module.branch(lbl_resolved).expect("br resolved");

    ctx.module
        .begin_block(Some(lbl_resolved))
        .expect("blk resolved");
    let page = ctx
        .module
        .phi(u64_ty, [(known_page, lbl_entry), (other_page, lbl_crossed)])
        .expect("phi page");
    emit_mapped_access(ctx, access, (page, lbl_resolved), addr_lo, &params[6..]);
    ctx.module.end_function().expect("end page access");
}

/// Emits the access at `addr_lo`'s offset within `page` and returns from the helper.
/// Unmapped loads return `0`, unmapped stores are dropped. `page` comes with the label
/// of the current block.
fn emit_mapped_access(
    ctx: &mut CodeGenContext<'_>,
    BdaAccess { kind, is_coherent }: BdaAccess,
    (page, lbl_page): (Word, Word),
    addr_lo: Word,
    values: &[Word],
) {
    let (block_ptr_ty, field_ptr_ty) = ctx.ensure_bda_word_pointer_types(kind.words(), is_coherent);
    let u32_ty = ctx.type_u32();
    let s32_ty = ctx.type_s32();
    let u64_ty = ctx.module.type_int(64, 0);
    let bool_ty = ctx.module.type_bool();
    let zero_i32 = ctx.module.constant_bit32(s32_ty, 0);
    let c0_u64 = ctx.module.constant_bit64(u64_ty, 0);
    // Keeps the access aligned, and thereby within the page.
    let c_offset_mask = ctx
        .module
        .constant_bit32(u32_ty, PAGE_SIZE - kind.words() * 4);

    let lbl_hit = ctx.module.id();
    let lbl_end = ctx.module.id();
    let mapped = ctx
        .module
        .i_not_equal(bool_ty, page, c0_u64)
        .expect("mapped");
    ctx.module
        .selection_merge(lbl_end, spirv::SelectionControl::NONE)
        .expect("sel merge mapped");
    ctx.module
        .branch_conditional(mapped, lbl_hit, lbl_end, [])
        .expect("br cond mapped");

    // Hit block: execute the aligned PhysicalStorageBuffer access.
    ctx.module.begin_block(Some(lbl_hit)).expect("blk hit");
    let page_off = ctx
        .module
        .bitwise_and(u32_ty, addr_lo, c_offset_mask)
        .expect("page off");
    let page_off = ctx.module.u_convert(u64_ty, page_off).expect("u64 off");
    let host_addr = ctx.module.i_add(u64_ty, page, page_off).expect("host addr");
    let block_ptr = ctx
        .module
        .convert_u_to_ptr(block_ptr_ty, host_addr)
        .expect("u2p access");
    let ptr = ctx
        .module
        .access_chain(field_ptr_ty, block_ptr, [zero_i32])
        .expect("ac access");
    let hit_val = emit_memory_access(ctx, kind, ptr, addr_lo, values, lbl_hit);
    ctx.module.branch(lbl_end).expect("br end");

    ctx.module.begin_block(Some(lbl_end)).expect("blk end");
    if let Some(value) = hit_val {
        let value_ty = ctx.get_type(kind.value_type(), 1);
        let zero = if kind.words() == 1 {
            ctx.module.constant_bit32(value_ty, 0)
        } else {
            ctx.module.constant_null(value_ty)
        };
        let result = ctx
            .module
            .phi(value_ty, [(value, lbl_hit), (zero, lbl_page)])
            .expect("phi end");
        ctx.module.ret_value(result).expect("bda ret val");
    } else {
        ctx.module.ret().expect("bda ret void");
    }
}

/// Emits the memory operation of `kind` on `ptr`. Kinds that return a value never
/// open a new block, so the caller can use its current label in `OpPhi`.
fn emit_memory_access(
    ctx: &mut CodeGenContext<'_>,
    kind: BdaGlobalKind,
    ptr: Word,
    addr_lo: Word,
    values: &[Word],
    lbl_pre: Word,
) -> Option<Word> {
    let u32_ty = ctx.type_u32();
    let scope_dev = ctx
        .module
        .constant_bit32(u32_ty, spirv::Scope::Device as u32);
    let sem_none = ctx.module.constant_bit32(u32_ty, 0);

    let atomic_op: AtomicFn = match kind {
        BdaGlobalKind::Load32 | BdaGlobalKind::Load64 | BdaGlobalKind::Load128 => {
            let value_ty = ctx.get_type(kind.value_type(), 1);
            return Some(
                ctx.module
                    .load_aligned(value_ty, ptr, kind.words() * 4)
                    .expect("bda load"),
            );
        }
        BdaGlobalKind::LoadU8
        | BdaGlobalKind::LoadS8
        | BdaGlobalKind::LoadU16
        | BdaGlobalKind::LoadS16 => {
            return Some(emit_sub_word_load(ctx, kind, ptr, addr_lo));
        }
        BdaGlobalKind::Store32 => {
            ctx.module
                .store_aligned(ptr, values[0], 4)
                .expect("bda store32");
            return None;
        }
        BdaGlobalKind::Store64 | BdaGlobalKind::Store128 => {
            let value_ty = ctx.get_type(kind.value_type(), 1);
            let value = ctx
                .module
                .composite_construct(value_ty, values)
                .expect("bda store value");
            ctx.module
                .store_aligned(ptr, value, kind.words() * 4)
                .expect("bda store vector");
            return None;
        }
        BdaGlobalKind::Store8 | BdaGlobalKind::Store16 => {
            emit_sub_word_store(ctx, kind, ptr, addr_lo, values[0], lbl_pre);
            return None;
        }
        BdaGlobalKind::AtomicCas => {
            // `values` are `[compare, swap]`.
            return Some(
                ctx.module
                    .atomic_compare_exchange(
                        u32_ty, ptr, scope_dev, sem_none, sem_none, values[1], values[0],
                    )
                    .expect("bda atomic cas"),
            );
        }
        BdaGlobalKind::AtomicAdd => Module::atomic_i_add,
        BdaGlobalKind::AtomicAnd => Module::atomic_and,
        BdaGlobalKind::AtomicOr => Module::atomic_or,
        BdaGlobalKind::AtomicXor => Module::atomic_xor,
        BdaGlobalKind::AtomicMinU32 => Module::atomic_u_min,
        BdaGlobalKind::AtomicMaxU32 => Module::atomic_u_max,
        BdaGlobalKind::AtomicMinS32 => Module::atomic_s_min,
        BdaGlobalKind::AtomicMaxS32 => Module::atomic_s_max,
        BdaGlobalKind::AtomicSwap => Module::atomic_exchange,
    };
    Some(
        atomic_op(&mut ctx.module, u32_ty, ptr, scope_dev, sem_none, values[0])
            .expect("bda atomic"),
    )
}

/// Returns the bit position of the addressed byte within its 32-bit word.
fn emit_bit_offset(ctx: &mut CodeGenContext<'_>, addr_lo: Word) -> Word {
    let u32_ty = ctx.type_u32();
    let c3 = ctx.module.constant_bit32(u32_ty, 3);
    let byte_off = ctx
        .module
        .bitwise_and(u32_ty, addr_lo, c3)
        .expect("byte off");
    ctx.module
        .shift_left_logical(u32_ty, byte_off, c3)
        .expect("bit off")
}

fn emit_sub_word_load(
    ctx: &mut CodeGenContext<'_>,
    kind: BdaGlobalKind,
    word_ptr: Word,
    addr_lo: Word,
) -> Word {
    let u32_ty = ctx.type_u32();
    let is_byte = matches!(kind, BdaGlobalKind::LoadU8 | BdaGlobalKind::LoadS8);
    let bits = ctx
        .module
        .constant_bit32(u32_ty, if is_byte { 8 } else { 16 });
    let word = ctx
        .module
        .load_aligned(u32_ty, word_ptr, 4)
        .expect("bda load sub");
    let bit_off = emit_bit_offset(ctx, addr_lo);
    if matches!(kind, BdaGlobalKind::LoadU8 | BdaGlobalKind::LoadU16) {
        ctx.module
            .bit_field_u_extract(u32_ty, word, bit_off, bits)
            .expect("bfu")
    } else {
        let s32_ty = ctx.type_s32();
        let word = ctx.module.bitcast(s32_ty, word).expect("bc s32");
        let ext = ctx
            .module
            .bit_field_s_extract(s32_ty, word, bit_off, bits)
            .expect("bfs");
        ctx.module.bitcast(u32_ty, ext).expect("bc u32")
    }
}

/// Emits a compare-and-swap loop that replaces 8 or 16 bits of the word.
///
/// The initial value is read once via `OpAtomicLoad` before entering the loop,
/// and retries reuse the value returned by `OpAtomicCompareExchange` via `OpPhi`
/// so pre-Volta GPUs (such as Pascal `sm_61`) with non-coherent L1 caches never
/// spin forever on stale plain `OpLoad` data.
fn emit_sub_word_store(
    ctx: &mut CodeGenContext<'_>,
    kind: BdaGlobalKind,
    word_ptr: Word,
    addr_lo: Word,
    value: Word,
    lbl_pre: Word,
) {
    let u32_ty = ctx.type_u32();
    let bool_ty = ctx.module.type_bool();
    let scope_dev = ctx
        .module
        .constant_bit32(u32_ty, spirv::Scope::Device as u32);
    let sem_none = ctx.module.constant_bit32(u32_ty, 0);
    let elem_mask = ctx.module.constant_bit32(
        u32_ty,
        if kind == BdaGlobalKind::Store8 {
            0xFF
        } else {
            0xFFFF
        },
    );
    let bit_off = emit_bit_offset(ctx, addr_lo);
    let mask = ctx
        .module
        .shift_left_logical(u32_ty, elem_mask, bit_off)
        .expect("shl mask");
    let inv_mask = ctx.module.not(u32_ty, mask).expect("not mask");
    let masked_val = ctx
        .module
        .bitwise_and(u32_ty, value, elem_mask)
        .expect("mask val");
    let shifted_val = ctx
        .module
        .shift_left_logical(u32_ty, masked_val, bit_off)
        .expect("shl val");

    let init_old = ctx
        .module
        .atomic_load(u32_ty, word_ptr, scope_dev, sem_none)
        .expect("cas init load");

    let lbl_cas_hdr = ctx.module.id();
    let lbl_cas_body = ctx.module.id();
    let lbl_cas_cont = ctx.module.id();
    let lbl_cas_end = ctx.module.id();
    let prev = ctx.module.id();
    ctx.module.branch(lbl_cas_hdr).expect("br cas hdr");

    ctx.module
        .begin_block(Some(lbl_cas_hdr))
        .expect("blk cas hdr");
    let old = ctx
        .module
        .phi(u32_ty, [(init_old, lbl_pre), (prev, lbl_cas_cont)])
        .expect("cas phi");
    ctx.module
        .loop_merge(lbl_cas_end, lbl_cas_cont, spirv::LoopControl::NONE)
        .expect("cas loop merge");
    ctx.module.branch(lbl_cas_body).expect("br cas body");

    ctx.module
        .begin_block(Some(lbl_cas_body))
        .expect("blk cas body");
    let cleared = ctx
        .module
        .bitwise_and(u32_ty, old, inv_mask)
        .expect("cas clr");
    let new_v = ctx
        .module
        .bitwise_or(u32_ty, cleared, shifted_val)
        .expect("cas or");
    let _ = ctx
        .module
        .inner()
        .atomic_compare_exchange(
            u32_ty,
            Some(prev),
            word_ptr,
            scope_dev,
            sem_none,
            sem_none,
            new_v,
            old,
        )
        .expect("cas xchg");
    let done = ctx.module.i_equal(bool_ty, prev, old).expect("cas eq");
    ctx.module
        .branch_conditional(done, lbl_cas_end, lbl_cas_cont, [])
        .expect("cas br");

    ctx.module
        .begin_block(Some(lbl_cas_cont))
        .expect("blk cas cont");
    ctx.module.branch(lbl_cas_hdr).expect("br cas back");

    ctx.module
        .begin_block(Some(lbl_cas_end))
        .expect("blk cas end");
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;

    use spv_generator::dr;
    use spv_generator::spirv::Op;

    use super::*;
    use crate::codegen::CodeGenParameters;
    use crate::descriptors::SetBindingPair;
    use crate::enums::ShaderStage;
    use crate::gpu_accessor::GpuAccessor;
    use crate::instructions::ampere;
    use crate::ir::{
        Instruction, IoVariable, IrFunction, Operand, Operation, RegisterType, StorageKind,
    };
    use crate::structured_ir::definitions::{
        BufferDefinition, BufferLayout, StructureField, StructureType,
    };
    use crate::structured_ir::structured_program::make_structured_program;
    use crate::translation::attribute_usage::AttributeUsage;
    use crate::translation::control_flow_graph::ControlFlowGraph;
    use crate::translation::emitter_context::{EmitterContext, const_val, label, local, register};
    use crate::translation::feature_flags::FeatureFlags;
    use crate::translation::helper_function_manager::HelperFunctionManager;
    use crate::translation::host_capabilities::HostCapabilities;
    use crate::translation::optimizations::optimizer;
    use crate::translation::resource_manager::ResourceManager;
    use crate::translation::shader_definitions::ShaderDefinitions;
    use crate::translation::target::{TargetApi, TargetLanguage};
    use crate::translation::transform_context::TransformContext;
    use crate::translation::{dominance, ssa};

    /// Binding of the storage buffer that receives all loaded values.
    const OUTPUT_BINDING: i32 = 9;

    const LDG: u64 = 0x381;
    const STG: u64 = 0x386;
    /// Values of the size field of `LDG` and `STG`.
    const B64: u64 = 5;
    const B128: u64 = 6;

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

        fn query_host_supports_buffer_device_address(&self) -> bool {
            true
        }
    }

    /// Emits the code of a function.
    type EmitFn<'a> = &'a dyn Fn(&mut EmitterContext);

    /// Same as [`compile_named_functions`], for functions whose names do not matter.
    fn compile_functions(functions: &[EmitFn], has_vec4_buffer: bool) -> Shader {
        let functions: Vec<_> = functions.iter().map(|&emit| ("fun", emit)).collect();
        compile_named_functions(&functions, has_vec4_buffer)
    }

    /// Compiles a compute shader the way the translator does. The first function is the
    /// entry point. `has_vec4_buffer` adds a constant buffer with a single `uvec4`.
    fn compile_named_functions(functions: &[(&str, EmitFn)], has_vec4_buffer: bool) -> Shader {
        let stage = ShaderStage::Compute;
        let definitions = ShaderDefinitions::compute(stage, 1, 1, 1);
        let mut manager = ResourceManager::new(stage, Arc::new(TestGpuAccessor), None);
        let data = |ty, length| {
            StructureType::new(vec![StructureField::new(ty, "data".to_owned(), length)])
        };
        manager
            .properties
            .add_or_update_storage_buffer(BufferDefinition::new(
                BufferLayout::Std430,
                1,
                OUTPUT_BINDING,
                "output".to_owned(),
                data(AggregateType::ARRAY | AggregateType::U32, 0),
            ));
        if has_vec4_buffer {
            manager
                .properties
                .add_or_update_constant_buffer(BufferDefinition::new(
                    BufferLayout::Std140,
                    0,
                    1,
                    "vec4_buffer".to_owned(),
                    data(AggregateType::VECTOR4 | AggregateType::U32, 1),
                ));
        }

        let placeholders = functions
            .iter()
            .map(|_| IrFunction::new(Vec::new(), String::new(), false, 0, 0))
            .collect();
        let mut hfm = HelperFunctionManager::new(placeholders, stage);
        for (index, (name, emit)) in functions.iter().enumerate() {
            let mut ctx = EmitterContext::new();
            emit(&mut ctx);
            ctx.return_void();
            let mut cfg = ControlFlowGraph::create(ctx.get_operations());
            dominance::find_dominators(&mut cfg);
            dominance::find_dominance_frontiers(&mut cfg.blocks);
            ssa::rename(&mut cfg.blocks);
            optimizer::run_pass(&mut TransformContext {
                hfm: &mut hfm,
                blocks: &mut cfg.blocks,
                definitions: &definitions,
                resource_manager: &mut manager,
                gpu_accessor: &TestGpuAccessor,
                target_api: TargetApi::Vulkan,
                target_language: TargetLanguage::Spirv,
                stage,
                used_features: &mut FeatureFlags::NONE.clone(),
                is_ampere: true,
            });
            hfm.function_list_mut()[index] =
                IrFunction::new(cfg.blocks, (*name).to_owned(), false, 0, 0);
        }

        let attribute_usage = AttributeUsage::new();
        let (mut info, arena) = make_structured_program(
            &mut hfm.into_function_list(),
            &attribute_usage,
            definitions.clone(),
            &mut manager,
            TargetLanguage::Spirv,
            false,
        );
        let bytes = crate::codegen::spirv::generate(
            &mut info,
            &arena,
            &CodeGenParameters {
                attribute_usage: &attribute_usage,
                definitions: &definitions,
                properties: &manager.properties,
                host_capabilities: &HostCapabilities {
                    supports_buffer_device_address: true,
                    ..HostCapabilities::default()
                },
                target_api: TargetApi::Vulkan,
            },
        );
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        Shader::new(dr::load_words(&words).expect("well-formed SPIR-V"))
    }

    fn compile(emit: impl Fn(&mut EmitterContext)) -> Shader {
        compile_functions(&[&emit], false)
    }

    /// Purpose of a function in the module.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Role {
        Guest,
        Walk,
        ColdWalk,
        DirectAccess,
        Access,
    }

    /// A call of a global memory helper.
    #[derive(Debug)]
    struct Call {
        /// Number of the block with the call.
        block: usize,
        role: Role,
        args: Vec<Word>,
    }

    /// The function of a global memory helper.
    #[derive(Debug, PartialEq, Eq)]
    struct Helper {
        role: Role,
        is_subword_store: bool,
        control: spirv::FunctionControl,
    }

    /// A helper for anything but sub-word stores.
    const fn helper(role: Role, control: spirv::FunctionControl) -> Helper {
        Helper {
            role,
            is_subword_store: false,
            control,
        }
    }

    const fn subword_store_helper(role: Role, control: spirv::FunctionControl) -> Helper {
        Helper {
            role,
            is_subword_store: true,
            control,
        }
    }

    /// Leaves the choice to the driver.
    const ANY: spirv::FunctionControl = spirv::FunctionControl::NONE;
    const OUT_OF_LINE: spirv::FunctionControl = spirv::FunctionControl::DONT_INLINE;

    /// The control of a helper with `count` calls that may be inlined up to `limit`.
    const fn control_at(count: usize, limit: usize) -> spirv::FunctionControl {
        if count > limit { OUT_OF_LINE } else { ANY }
    }

    /// A module that passed [`Self::check`].
    struct Shader {
        module: dr::Module,
        definitions: HashMap<Word, dr::Instruction>,
    }

    impl Shader {
        fn new(module: dr::Module) -> Self {
            let mut definitions = HashMap::new();
            for inst in module.all_inst_iter() {
                if let Some(id) = inst.result_id {
                    let previous = definitions.insert(id, inst.clone());
                    assert!(previous.is_none(), "%{id} is defined twice");
                }
            }
            let shader = Self {
                module,
                definitions,
            };
            shader.check();
            shader
        }

        fn def(&self, id: Word) -> &dr::Instruction {
            &self.definitions[&id]
        }

        fn type_of(&self, id: Word) -> Word {
            self.def(id)
                .result_type
                .unwrap_or_else(|| panic!("%{id} has no type"))
        }

        /// Storage class and pointee type of a pointer.
        fn pointer(&self, id: Word) -> (spirv::StorageClass, Word) {
            let ty = self.def(self.type_of(id));
            assert_eq!(ty.class.opcode, Op::TypePointer, "%{id}");
            (
                ty.operands[0].unwrap_storage_class(),
                ty.operands[1].unwrap_id_ref(),
            )
        }

        /// Bits per component and number of components of a scalar or vector type.
        fn shape(&self, ty: Word) -> (u32, u32) {
            let ty = self.def(ty);
            match ty.class.opcode {
                Op::TypeBool => (1, 1),
                Op::TypeInt | Op::TypeFloat => (ty.operands[0].unwrap_literal_bit32(), 1),
                Op::TypeVector => (
                    self.shape(ty.operands[0].unwrap_id_ref()).0,
                    ty.operands[1].unwrap_literal_bit32(),
                ),
                op => panic!("{op:?} is neither a scalar nor a vector"),
            }
        }

        /// Checks the rules of SPIR-V that the code for global memory accesses could
        /// break. The parser already checked the grammar.
        fn check(&self) {
            let header = self.module.header.as_ref().expect("header");
            assert_eq!(header.version(), (1, 3));
            for inst in self.module.all_inst_iter() {
                assert!(inst.result_id.is_none_or(|id| id < header.bound));
                for id in inst.operands.iter().filter_map(dr::Operand::id_ref_any) {
                    assert!(self.definitions.contains_key(&id), "%{id} in {inst:?}");
                }
            }
            self.check_types();
            for function in &self.module.functions {
                self.check_function(function);
            }
        }

        fn check_types(&self) {
            let mut decorations = HashSet::new();
            for inst in &self.module.annotations {
                let key_length = match inst.class.opcode {
                    Op::Decorate => 2,
                    Op::MemberDecorate => 3,
                    op => panic!("unexpected {op:?}"),
                };
                let key = inst.operands[..key_length].to_vec();
                assert!(decorations.insert(key), "repeated {inst:?}");
            }

            let mut declared = HashSet::new();
            let mut unique_types = HashSet::new();
            for inst in &self.module.types_global_values {
                for id in inst.operands.iter().filter_map(dr::Operand::id_ref_any) {
                    assert!(declared.contains(&id), "%{id} is not yet declared");
                }
                declared.extend(inst.result_id);
                match inst.class.opcode {
                    Op::TypeVoid
                    | Op::TypeBool
                    | Op::TypeInt
                    | Op::TypeFloat
                    | Op::TypeVector
                    | Op::TypeFunction => {
                        let key = (inst.class.opcode, inst.operands.clone());
                        assert!(unique_types.insert(key), "repeated {inst:?}");
                    }
                    Op::TypePointer
                        if inst.operands[0].unwrap_storage_class()
                            == spirv::StorageClass::PhysicalStorageBuffer =>
                    {
                        let pointee = &inst.operands[1];
                        if self.def(pointee.unwrap_id_ref()).class.opcode == Op::TypeStruct {
                            let block = dr::Operand::Decoration(spirv::Decoration::Block);
                            assert!(decorations.contains(&vec![pointee.clone(), block]));
                            let offset = dr::Operand::Decoration(spirv::Decoration::Offset);
                            let member = dr::Operand::LiteralBit32(0);
                            let key = vec![pointee.clone(), member, offset];
                            assert!(decorations.contains(&key));
                        }
                    }
                    _ => {}
                }
            }
        }

        fn check_function(&self, function: &dr::Function) {
            let blocks = &function.blocks;
            let labels: HashMap<Word, usize> =
                (0..).zip(blocks).map(|(i, b)| (label_of(b), i)).collect();
            let mut predecessors = vec![HashSet::new(); blocks.len()];
            for (index, block) in blocks.iter().enumerate() {
                let end = block.instructions.last().expect("terminator");
                let targets = match end.class.opcode {
                    Op::Branch => &end.operands[..1],
                    Op::BranchConditional => &end.operands[1..3],
                    Op::Return | Op::ReturnValue | Op::Unreachable => &[],
                    op => panic!("unexpected terminator {op:?}"),
                };
                for target in targets {
                    predecessors[labels[&target.unwrap_id_ref()]].insert(index);
                }
            }

            // Values available at the end of each block, which are the ones defined in
            // the blocks that dominate it. `None` stands for all of them.
            let defined_ids = |instructions: &[dr::Instruction]| -> HashSet<Word> {
                instructions.iter().filter_map(|i| i.result_id).collect()
            };
            let params = defined_ids(&function.parameters);
            let mut available: Vec<Option<HashSet<Word>>> = vec![None; blocks.len()];
            let available_on_entry = |available: &[Option<HashSet<Word>>], index: usize| {
                if index == 0 {
                    return Some(params.clone());
                }
                predecessors[index]
                    .iter()
                    .filter_map(|&p: &usize| available[p].clone())
                    .reduce(|a, b| &a & &b)
            };
            loop {
                let previous = available.clone();
                for (index, block) in blocks.iter().enumerate() {
                    available[index] = available_on_entry(&available, index)
                        .map(|ids| &ids | &defined_ids(&block.instructions));
                }
                if available == previous {
                    break;
                }
            }

            let mut locals = params.clone();
            for block in blocks {
                locals.extend(defined_ids(&block.instructions));
            }
            for (index, block) in blocks.iter().enumerate() {
                let Some(mut ids) = available_on_entry(&available, index) else {
                    continue;
                };
                for inst in &block.instructions {
                    if inst.class.opcode == Op::Phi {
                        let mut parents = HashSet::new();
                        for pair in inst.operands.chunks_exact(2) {
                            let value = pair[0].unwrap_id_ref();
                            let parent = labels[&pair[1].unwrap_id_ref()];
                            assert!(parents.insert(parent), "repeated parent in {inst:?}");
                            assert_eq!(Some(self.type_of(value)), inst.result_type);
                            let is_available = available[parent]
                                .as_ref()
                                .is_none_or(|v| v.contains(&value));
                            assert!(!locals.contains(&value) || is_available, "{inst:?}");
                        }
                        assert_eq!(parents, predecessors[index], "{inst:?}");
                    } else {
                        for id in inst.operands.iter().filter_map(dr::Operand::id_ref_any) {
                            let is_available = !locals.contains(&id) || ids.contains(&id);
                            assert!(is_available, "%{id} does not dominate {inst:?}");
                        }
                        self.check_instruction(function, inst);
                    }
                    ids.extend(inst.result_id);
                }
            }
        }

        fn check_instruction(&self, function: &dr::Function, inst: &dr::Instruction) {
            let id = |index: usize| inst.operands[index].unwrap_id_ref();
            let operand_shape = |index: usize| self.shape(self.type_of(id(index)));
            let result_type = || inst.result_type.expect("result type");
            match inst.class.opcode {
                Op::FunctionCall => {
                    let callee = self.def(id(0));
                    assert_eq!(callee.class.opcode, Op::Function);
                    let ty = self.def(callee.operands[1].unwrap_id_ref());
                    let types = ty.operands.iter().map(dr::Operand::unwrap_id_ref);
                    let args = inst.operands[1..].iter().map(dr::Operand::unwrap_id_ref);
                    let used = args.map(|arg| self.type_of(arg));
                    assert!(
                        types.eq(std::iter::once(result_type()).chain(used)),
                        "{inst:?} does not match {ty:?}"
                    );
                }
                Op::Load | Op::Store => {
                    let (class, pointee) = self.pointer(id(0));
                    let (value_type, access) = if inst.class.opcode == Op::Load {
                        (result_type(), &inst.operands[1..])
                    } else {
                        (self.type_of(id(1)), &inst.operands[2..])
                    };
                    assert_eq!(value_type, pointee, "{inst:?}");
                    if class == spirv::StorageClass::PhysicalStorageBuffer {
                        let (bits, components) = self.shape(pointee);
                        let alignment = access[1].unwrap_literal_bit32();
                        assert!(alignment.is_power_of_two());
                        assert_eq!(alignment, bits / 8 * components, "{inst:?}");
                    }
                }
                Op::AccessChain => {
                    let (class, mut ty) = self.pointer(id(0));
                    for index in inst.operands[1..].iter().map(dr::Operand::unwrap_id_ref) {
                        let composite = self.def(ty);
                        let member = if composite.class.opcode == Op::TypeStruct {
                            self.def(index).operands[0].unwrap_literal_bit32() as usize
                        } else {
                            0
                        };
                        ty = composite.operands[member].unwrap_id_ref();
                    }
                    let result = self.pointer(inst.result_id.expect("pointer"));
                    assert_eq!(result, (class, ty), "{inst:?}");
                }
                Op::ConvertUToPtr => {
                    let (class, _) = self.pointer(inst.result_id.expect("pointer"));
                    assert_eq!(class, spirv::StorageClass::PhysicalStorageBuffer);
                    assert_eq!(operand_shape(0), (64, 1));
                }
                Op::CompositeConstruct => {
                    let ty = self.def(result_type());
                    assert_eq!(ty.class.opcode, Op::TypeVector);
                    let count = ty.operands[1].unwrap_literal_bit32() as usize;
                    assert_eq!(inst.operands.len(), count);
                    for index in 0..count {
                        assert_eq!(self.type_of(id(index)), ty.operands[0].unwrap_id_ref());
                    }
                }
                Op::CompositeExtract => {
                    let ty = self.def(self.type_of(id(0)));
                    assert_eq!(ty.class.opcode, Op::TypeVector);
                    assert_eq!(ty.operands[0].unwrap_id_ref(), result_type());
                    let index = inst.operands[1].unwrap_literal_bit32();
                    assert!(index < ty.operands[1].unwrap_literal_bit32(), "{inst:?}");
                }
                Op::Bitcast => {
                    let (from, to) = (operand_shape(0), self.shape(result_type()));
                    assert_eq!(from.0 * from.1, to.0 * to.1, "{inst:?}");
                }
                Op::IAdd | Op::BitwiseAnd | Op::BitwiseOr | Op::BitwiseXor => {
                    assert_eq!(operand_shape(0), self.shape(result_type()), "{inst:?}");
                    assert_eq!(operand_shape(1), self.shape(result_type()), "{inst:?}");
                }
                Op::IEqual | Op::INotEqual | Op::ULessThan | Op::SLessThan => {
                    assert_eq!(operand_shape(0), operand_shape(1), "{inst:?}");
                }
                Op::ReturnValue => {
                    let ty = function.def.as_ref().and_then(|def| def.result_type);
                    assert_eq!(Some(self.type_of(id(0))), ty);
                }
                _ => {}
            }
        }

        /// Tells a function's role by its signature. The two walks have the same one, but
        /// only guest functions call the first.
        fn role(&self, function: &dr::Function) -> Role {
            let def = function.def.as_ref().expect("OpFunction");
            let returns_u64 = self.def(def.result_type.expect("return type")).operands
                == [dr::Operand::LiteralBit32(64), dr::Operand::LiteralBit32(0)];
            let widths: Vec<u32> = function
                .parameters
                .iter()
                .map(|param| self.shape(param.result_type.expect("parameter type")).0)
                .collect();
            match widths[..] {
                [] => Role::Guest,
                [64, 32, 32] if returns_u64 => {
                    let callee = dr::Operand::IdRef(def.result_id.expect("function"));
                    let mut functions = self.module.functions.iter();
                    let is_called_by_guest = functions.any(|caller| {
                        caller.parameters.is_empty()
                            && instructions(caller).any(|(_, inst)| {
                                inst.class.opcode == Op::FunctionCall && inst.operands[0] == callee
                            })
                    });
                    if is_called_by_guest {
                        Role::Walk
                    } else {
                        Role::ColdWalk
                    }
                }
                [64, 64, 32, 32, 32, 32, ..] => Role::Access,
                [64, 32, ..] => Role::DirectAccess,
                _ => panic!("unexpected parameters {widths:?}"),
            }
        }

        fn roles(&self) -> Vec<Role> {
            let functions = self.module.functions.iter();
            functions.map(|function| self.role(function)).collect()
        }

        /// The only function with the given role.
        fn function(&self, role: Role) -> &dr::Function {
            let mut functions = self.module.functions.iter();
            let function = functions.find(|function| self.role(function) == role);
            assert!(functions.all(|function| self.role(function) != role));
            function.unwrap_or_else(|| panic!("no {role:?}"))
        }

        /// Global memory helpers called by `function`.
        fn calls(&self, function: &dr::Function) -> Vec<Call> {
            let mut calls = Vec::new();
            for (block, inst) in instructions(function) {
                if inst.class.opcode != Op::FunctionCall {
                    continue;
                }
                let mut ids = inst.operands.iter().map(dr::Operand::unwrap_id_ref);
                let callee = ids.next();
                let callee = self
                    .module
                    .functions
                    .iter()
                    .find(|function| function.def.as_ref().and_then(|d| d.result_id) == callee)
                    .expect("callee");
                calls.push(Call {
                    block,
                    role: self.role(callee),
                    args: ids.collect(),
                });
            }
            calls.retain(|call| call.role != Role::Guest);
            calls
        }

        fn called_roles(&self, function: &dr::Function) -> Vec<Role> {
            let calls = self.calls(function);
            calls.iter().map(|call| call.role).collect()
        }

        /// Function controls of the global memory helpers.
        fn helpers(&self) -> Vec<Helper> {
            let functions = self.module.functions.iter();
            functions
                .map(|function| Helper {
                    role: self.role(function),
                    is_subword_store: count_ops(function, Op::AtomicCompareExchange) != 0,
                    control: function.def.as_ref().expect("OpFunction").operands[0]
                        .unwrap_function_control(),
                })
                .filter(|helper| helper.role != Role::Guest)
                .collect()
        }

        /// Number of calls in all guest functions of helpers with the given role.
        fn count_calls(&self, role: Role) -> usize {
            let functions = self.module.functions.iter();
            functions
                .filter(|function| self.role(function) == Role::Guest)
                .flat_map(|function| self.called_roles(function))
                .filter(|&called| called == role)
                .count()
        }

        /// Numbers of the blocks in which `function` loads the address of the page table.
        fn table_address_loads(&self, function: &dr::Function) -> Vec<usize> {
            let field = crate::constants::support_buffer_field::BDA_PAGE_TABLE_ADDR as u32;
            instructions(function)
                .filter(|(_, inst)| inst.class.opcode == Op::Load)
                .filter(|(_, inst)| {
                    let pointer = inst.operands[0].unwrap_id_ref();
                    self.pointer(pointer).0 == spirv::StorageClass::Uniform
                        && self
                            .def(self.def(pointer).operands[1].unwrap_id_ref())
                            .operands
                            == [dr::Operand::LiteralBit32(field)]
                })
                .map(|(block, _)| block)
                .collect()
        }

        /// Loads and stores of `function` through physical pointers, along with the
        /// number of words and the alignment.
        fn physical_accesses(&self, function: &dr::Function) -> Vec<(Op, u32, u32)> {
            instructions(function)
                .map(|(_, inst)| inst)
                .filter(|inst| matches!(inst.class.opcode, Op::Load | Op::Store))
                .filter_map(|inst| {
                    let (class, ty) = self.pointer(inst.operands[0].unwrap_id_ref());
                    let alignment = inst.operands.last()?;
                    (class == spirv::StorageClass::PhysicalStorageBuffer).then(|| {
                        let (bits, components) = self.shape(ty);
                        assert_eq!(bits, 32);
                        let alignment = alignment.unwrap_literal_bit32();
                        (inst.class.opcode, components, alignment)
                    })
                })
                .collect()
        }
    }

    fn label_of(block: &dr::Block) -> Word {
        let label = block.label.as_ref().and_then(|label| label.result_id);
        label.expect("label")
    }

    /// All instructions of a function, along with the numbers of their blocks.
    fn instructions(function: &dr::Function) -> impl Iterator<Item = (usize, &dr::Instruction)> {
        let blocks = function.blocks.iter().enumerate();
        blocks.flat_map(|(index, block)| block.instructions.iter().map(move |inst| (index, inst)))
    }

    fn count_ops(function: &dr::Function, op: Op) -> usize {
        instructions(function)
            .filter(|(_, inst)| inst.class.opcode == op)
            .count()
    }

    /// Emits an address that cannot be traced to a buffer.
    fn unknown_address(ctx: &mut EmitterContext) -> (Operand, Operand) {
        let variable = const_val(IoVariable::GlobalId as i32);
        [0, 1]
            .map(|index| ctx.load_io_indexed(StorageKind::Input, &[variable, const_val(index)]))
            .into()
    }

    /// Uses `value`, which keeps the operation that defines it.
    fn output(ctx: &mut EmitterContext, index: i32, value: Operand) {
        let (field, index) = (const_val(0), const_val(index));
        ctx.store_binding_2(
            StorageKind::StorageBuffer,
            OUTPUT_BINDING,
            field,
            index,
            value,
        );
    }

    fn load_word(ctx: &mut EmitterContext, lo: Operand, hi: Operand) {
        let value = ctx.load_2(StorageKind::GlobalMemory, lo, hi);
        output(ctx, 0, value);
    }

    fn gpr(index: i32) -> Operand {
        register(index, RegisterType::Gpr)
    }

    /// Emits `LDG.<size> R4, [R2 + offset]` or `STG.<size> [R2 + offset], R4`, with the
    /// address `(lo, hi)` in `R2`.
    fn emit_global_access(
        ctx: &mut EmitterContext,
        (lo, hi): (Operand, Operand),
        opcode: u64,
        size: u64,
        offset: i32,
    ) {
        ctx.copy_to(gpr(2), lo);
        ctx.copy_to(gpr(3), hi);
        let words = if size == B64 { 2 } else { 4 };
        if opcode == STG {
            for index in 0..words {
                let value = ctx.i_add(lo, const_val(index + 1));
                ctx.copy_to(gpr(4 + index), value);
            }
        }
        #[allow(clippy::cast_sign_loss)]
        let offset = (offset as u64 & 0xFF_FFFF) << 40;
        ctx.curr_op = ampere::get_op(
            0,
            opcode | 4 << 16 | 2 << 24 | 4 << 32 | offset,
            size << 9 | 1 << 8,
        );
        if opcode == LDG {
            ampere::mem::a_ldg(ctx);
            for index in 0..words {
                output(ctx, index, gpr(4 + index));
            }
        } else {
            ampere::mem::a_stg(ctx);
        }
    }

    #[test]
    fn aligned_vector_accesses_are_a_single_memory_operation() {
        for (opcode, op) in [(LDG, Op::Load), (STG, Op::Store)] {
            for (size, words, alignment) in [(B64, 2, 8), (B128, 4, 16)] {
                for offset in [0, 0x40, -0x40] {
                    // The constant buffer needs the same struct type as the `uvec4` access.
                    for has_vec4_buffer in [false, true] {
                        let emit = |ctx: &mut EmitterContext| {
                            let address = unknown_address(ctx);
                            emit_global_access(ctx, address, opcode, size, offset);
                        };
                        let shader = compile_functions(&[&emit], has_vec4_buffer);
                        assert_eq!(
                            shader.roles(),
                            [Role::Guest, Role::Walk, Role::DirectAccess]
                        );
                        assert_eq!(
                            shader.called_roles(shader.function(Role::Guest)),
                            [Role::Walk, Role::DirectAccess]
                        );
                        assert_eq!(
                            shader.physical_accesses(shader.function(Role::DirectAccess)),
                            [(op, words, alignment)]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn walked_addresses_are_accessed_without_page_check() {
        let shader = compile(|ctx| {
            let (lo, hi) = unknown_address(ctx);
            load_word(ctx, lo, hi);
            ctx.memory_barrier();
            load_word(ctx, lo, hi);
            // The walk also dominates nested blocks.
            let skip = label();
            let condition = ctx.i_compare_less(lo, const_val(64));
            ctx.branch_if_false(skip, condition);
            load_word(ctx, lo, hi);
            ctx.mark_label(skip);
        });
        assert_eq!(
            shader.roles(),
            [Role::Guest, Role::Walk, Role::DirectAccess]
        );
        assert_eq!(
            shader.called_roles(shader.function(Role::Guest)),
            [
                Role::Walk,
                Role::DirectAccess,
                Role::DirectAccess,
                Role::DirectAccess
            ]
        );
        let access = shader.function(Role::DirectAccess);
        assert_eq!(count_ops(access, Op::BitwiseXor), 0);
        assert_eq!(count_ops(access, Op::FunctionCall), 0);
        // Only the loaded value is merged with the `0` of unmapped pages.
        assert_eq!(count_ops(access, Op::Phi), 1);
        assert_eq!(count_ops(access, Op::BranchConditional), 1);
    }

    #[test]
    fn other_addresses_are_accessed_with_page_check() {
        type Emit = fn(&mut EmitterContext, Operand, Operand);
        let next_word: Emit = |ctx, lo, hi| {
            let lo = ctx.i_add(lo, const_val(4));
            load_word(ctx, lo, hi);
        };
        let other_high_half: Emit = |ctx, lo, hi| {
            let hi = ctx.i_add(hi, const_val(1));
            load_word(ctx, lo, hi);
        };
        for emit in [next_word, other_high_half] {
            let shader = compile(|ctx| {
                let (lo, hi) = unknown_address(ctx);
                load_word(ctx, lo, hi);
                emit(ctx, lo, hi);
            });
            assert_eq!(
                shader.roles(),
                [
                    Role::Guest,
                    Role::Walk,
                    Role::DirectAccess,
                    Role::Access,
                    Role::ColdWalk
                ]
            );
            let guest = shader.function(Role::Guest);
            assert_eq!(
                shader.called_roles(guest),
                [Role::Walk, Role::DirectAccess, Role::Access]
            );
            let access = shader.function(Role::Access);
            assert_eq!(count_ops(access, Op::BitwiseXor), 2);
            assert_eq!(shader.called_roles(access), [Role::ColdWalk]);
        }
    }

    #[test]
    fn distant_addresses_are_walked_again() {
        let shader = compile(|ctx| {
            let (lo, hi) = unknown_address(ctx);
            for offset in [0, 0x1000, -0x1000] {
                let lo = ctx.i_add(lo, const_val(offset));
                load_word(ctx, lo, hi);
            }
        });
        assert_eq!(
            shader.called_roles(shader.function(Role::Guest)),
            [Role::Walk, Role::DirectAccess].repeat(3)
        );
    }

    #[test]
    fn table_address_is_loaded_once_on_function_entry() {
        // All accesses of this function are in nested blocks.
        let nested = |ctx: &mut EmitterContext| {
            let (lo, hi) = unknown_address(ctx);
            let (lbl_else, lbl_end, lbl_loop) = (label(), label(), label());
            let condition = ctx.i_compare_less(lo, const_val(64));
            ctx.branch_if_false(lbl_else, condition);
            load_word(ctx, lo, hi);
            ctx.branch(lbl_end);
            ctx.mark_label(lbl_else);
            let other = ctx.i_add(lo, const_val(0x1_0000));
            load_word(ctx, other, hi);
            ctx.mark_label(lbl_end);

            let counter = gpr(0);
            ctx.copy_to(counter, const_val(0));
            ctx.mark_label(lbl_loop);
            let address = ctx.i_add(lo, counter);
            load_word(ctx, address, hi);
            let next = ctx.i_add(address, const_val(4));
            load_word(ctx, next, hi);
            let count = ctx.i_add(counter, const_val(0x2000));
            ctx.copy_to(counter, count);
            let condition = ctx.i_compare_less(count, const_val(0x8000));
            ctx.branch_if_true(lbl_loop, condition);
        };
        let main = |ctx: &mut EmitterContext| {
            nested(ctx);
            ctx.call(1, false, &[]);
        };
        let shader = compile_functions(&[&main, &nested], false);

        let mut guest_functions = 0;
        for function in &shader.module.functions {
            let calls = shader.calls(function);
            // Position of the table address among the arguments.
            let table_address = |call: &Call| match call.role {
                Role::Walk | Role::ColdWalk => Some(call.args[0]),
                Role::Access => Some(call.args[1]),
                _ => None,
            };
            let addresses: HashSet<Word> = calls.iter().filter_map(table_address).collect();
            match shader.role(function) {
                Role::Guest => {
                    guest_functions += 1;
                    assert_eq!(shader.table_address_loads(function), [0]);
                    assert_eq!(addresses.len(), 1);
                    let walks: Vec<&Call> = calls.iter().filter(|c| c.role == Role::Walk).collect();
                    assert_eq!(walks.len(), 3);
                    assert!(walks.iter().all(|walk| walk.block != 0));
                }
                role => {
                    let uniform_loads = instructions(function)
                        .filter(|(_, inst)| inst.class.opcode == Op::Load)
                        .map(|(_, inst)| shader.pointer(inst.operands[0].unwrap_id_ref()).0)
                        .filter(|&class| class == spirv::StorageClass::Uniform);
                    assert_eq!(uniform_loads.count(), 0);
                    if role == Role::Access {
                        let param = function.parameters[1].result_id;
                        assert_eq!(addresses, param.into_iter().collect());
                    }
                }
            }
        }
        assert_eq!(guest_functions, 2);
    }

    #[test]
    fn table_address_is_not_loaded_without_global_accesses() {
        let access = |ctx: &mut EmitterContext| {
            let (lo, hi) = unknown_address(ctx);
            load_word(ctx, lo, hi);
        };
        let main = |ctx: &mut EmitterContext| {
            let (lo, _) = unknown_address(ctx);
            output(ctx, 1, lo);
            ctx.call(1, false, &[]);
        };
        let shader = compile_functions(&[&main, &access], false);
        let loads: Vec<usize> = shader
            .module
            .functions
            .iter()
            .map(|function| shader.table_address_loads(function).len())
            .collect();
        // Entry point, second function, walk, and access.
        assert_eq!(loads, [0, 1, 0, 0]);
    }

    #[test]
    fn all_access_kinds_generate_valid_modules() {
        const SIZES: [StorageKind; 5] = [
            StorageKind::GlobalMemory,
            StorageKind::GlobalMemoryU8,
            StorageKind::GlobalMemoryS8,
            StorageKind::GlobalMemoryU16,
            StorageKind::GlobalMemoryS16,
        ];
        const ATOMICS: [Instruction; 10] = [
            Instruction::ATOMIC_ADD,
            Instruction::ATOMIC_AND,
            Instruction::ATOMIC_OR,
            Instruction::ATOMIC_XOR,
            Instruction::ATOMIC_MIN_U32,
            Instruction::ATOMIC_MAX_U32,
            Instruction::ATOMIC_MIN_S32,
            Instruction::ATOMIC_MAX_S32,
            Instruction::ATOMIC_SWAP,
            Instruction::ATOMIC_COMPARE_AND_SWAP,
        ];
        let all_roles = [
            Role::Guest,
            Role::Walk,
            Role::DirectAccess,
            Role::Access,
            Role::ColdWalk,
        ];

        let loads = SIZES.map(|kind| (Instruction::LOAD, kind));
        let stores = SIZES.map(|kind| (Instruction::STORE, kind));
        let atomics = ATOMICS.map(|inst| (inst, StorageKind::GlobalMemory));
        for (inst, kind) in loads.into_iter().chain(stores).chain(atomics) {
            let shader = compile(|ctx| {
                let (lo, hi) = unknown_address(ctx);
                for offset in [0, 0x100] {
                    let mut sources = vec![ctx.i_add(lo, const_val(offset)), hi];
                    let values = match inst {
                        Instruction::LOAD => 0,
                        Instruction::ATOMIC_COMPARE_AND_SWAP => 2,
                        _ => 1,
                    };
                    sources.resize(2 + values, lo);
                    let dest = (inst != Instruction::STORE).then(local);
                    ctx.add_operation(Operation::with_storage(inst, kind, dest, sources));
                    if let Some(dest) = dest {
                        output(ctx, 0, dest);
                    }
                }
            });
            assert_eq!(shader.roles(), all_roles, "{inst:?} {kind:?}");
        }

        for (opcode, op) in [(LDG, Op::Load), (STG, Op::Store)] {
            for (size, words, alignment) in [(B64, 2, 8), (B128, 4, 16)] {
                let shader = compile(|ctx| {
                    let address = unknown_address(ctx);
                    for offset in [0, 0x100] {
                        emit_global_access(ctx, address, opcode, size, offset);
                    }
                });
                assert_eq!(shader.roles(), all_roles, "{op:?} of {words} words");
                let accesses = shader.physical_accesses(shader.function(Role::Access));
                assert_eq!(accesses, [(op, words, alignment)]);
            }
        }
    }

    /// Loads the word `offset` bytes after `lo`. The barrier keeps loads of the same word.
    fn load_word_at(ctx: &mut EmitterContext, (lo, hi): (Operand, Operand), offset: usize) {
        let lo = ctx.i_add(lo, const_val(i32::try_from(offset).expect("offset")));
        load_word(ctx, lo, hi);
        ctx.memory_barrier();
    }

    fn store_subword_at(
        ctx: &mut EmitterContext,
        (lo, hi): (Operand, Operand),
        kind: StorageKind,
        offset: usize,
    ) {
        let address = ctx.i_add(lo, const_val(i32::try_from(offset).expect("offset")));
        let sources = vec![address, hi, lo];
        ctx.add_operation(Operation::with_storage(
            Instruction::STORE,
            kind,
            None,
            sources,
        ));
        ctx.memory_barrier();
    }

    /// Compiles a shader that also calls a function named like a matrix helper.
    fn compile_with_matrix_helper(name: &str, emit: impl Fn(&mut EmitterContext)) -> Shader {
        let main = |ctx: &mut EmitterContext| {
            emit(ctx);
            ctx.call(1, false, &[]);
        };
        let matrix_helper = |ctx: &mut EmitterContext| {
            let (lo, _) = unknown_address(ctx);
            output(ctx, 1, lo);
        };
        compile_named_functions(&[("main", &main), (name, &matrix_helper)], false)
    }

    #[test]
    fn matrix_helpers_keep_all_but_direct_accesses_out_of_line() {
        let emit = |ctx: &mut EmitterContext| {
            let address = unknown_address(ctx);
            load_word_at(ctx, address, 0);
            load_word_at(ctx, address, 4);
            store_subword_at(ctx, address, StorageKind::GlobalMemoryU8, 0);
            store_subword_at(ctx, address, StorageKind::GlobalMemoryU8, 4);
        };
        let helpers = |others| {
            [
                helper(Role::Walk, others),
                helper(Role::DirectAccess, ANY),
                helper(Role::Access, others),
                subword_store_helper(Role::DirectAccess, others),
                subword_store_helper(Role::Access, others),
                helper(Role::ColdWalk, OUT_OF_LINE),
            ]
        };
        for name in ["Hmma1688F16", "Imma1688", "Movm"] {
            let shader = compile_with_matrix_helper(name, emit);
            assert_eq!(shader.helpers(), helpers(OUT_OF_LINE), "{name}");
        }
        let shader = compile_with_matrix_helper("Other", emit);
        assert_eq!(shader.helpers(), helpers(ANY));
    }

    #[test]
    fn coalesced_loads_only_keep_page_checks_out_of_line() {
        let shader = compile(|ctx| {
            let address = unknown_address(ctx);
            for page in 0..10 {
                for index in 0..30 {
                    load_word_at(ctx, address, page * 0x1_0000 + index * 0x80);
                }
            }
        });
        assert_eq!(shader.count_calls(Role::Walk), 10);
        assert_eq!(shader.count_calls(Role::DirectAccess), 10);
        assert_eq!(shader.count_calls(Role::Access), 290);
        assert_eq!(
            shader.helpers(),
            [
                helper(Role::Walk, ANY),
                helper(Role::DirectAccess, ANY),
                helper(Role::Access, OUT_OF_LINE),
                helper(Role::ColdWalk, OUT_OF_LINE),
            ]
        );
    }

    #[test]
    fn many_walks_stay_out_of_line() {
        for count in [256, 257, 260] {
            let shader = compile(|ctx| {
                let address = unknown_address(ctx);
                for page in 0..count {
                    load_word_at(ctx, address, page * 0x1000);
                }
            });
            assert_eq!(shader.count_calls(Role::Walk), count);
            assert_eq!(shader.count_calls(Role::DirectAccess), count);
            assert_eq!(
                shader.helpers(),
                [
                    helper(Role::Walk, control_at(count, 256)),
                    helper(Role::DirectAccess, ANY),
                ]
            );
        }
    }

    #[test]
    fn many_page_checks_stay_out_of_line() {
        for count in [256, 257] {
            let shader = compile(|ctx| {
                let address = unknown_address(ctx);
                for index in 0..=count {
                    load_word_at(ctx, address, index * 4);
                }
            });
            assert_eq!(shader.count_calls(Role::Access), count);
            assert_eq!(
                shader.helpers(),
                [
                    helper(Role::Walk, ANY),
                    helper(Role::DirectAccess, ANY),
                    helper(Role::Access, control_at(count, 256)),
                    helper(Role::ColdWalk, OUT_OF_LINE),
                ]
            );
        }
    }

    #[test]
    fn many_direct_accesses_stay_out_of_line() {
        let load = |count| {
            move |ctx: &mut EmitterContext| {
                let address = unknown_address(ctx);
                for _ in 0..count {
                    load_word_at(ctx, address, 0);
                }
            }
        };
        for count in [1024, 1025] {
            let shader = compile(load(count));
            assert_eq!(shader.count_calls(Role::Walk), 1);
            assert_eq!(shader.count_calls(Role::DirectAccess), count);
            assert_eq!(
                shader.helpers(),
                [
                    helper(Role::Walk, ANY),
                    helper(Role::DirectAccess, control_at(count, 1024)),
                ]
            );
        }
        for count in [512, 513] {
            let shader = compile_with_matrix_helper("Movm", load(count));
            assert_eq!(shader.count_calls(Role::DirectAccess), count);
            assert_eq!(
                shader.helpers(),
                [
                    helper(Role::Walk, OUT_OF_LINE),
                    helper(Role::DirectAccess, control_at(count, 512)),
                ]
            );
        }
    }

    #[test]
    fn many_subword_stores_stay_out_of_line() {
        for kind in [StorageKind::GlobalMemoryU8, StorageKind::GlobalMemoryU16] {
            for count in [64, 65] {
                // Both access helpers share the limit.
                let shader = compile(|ctx| {
                    let address = unknown_address(ctx);
                    for index in 0..count {
                        store_subword_at(ctx, address, kind, index % 2 * 4);
                    }
                    load_word_at(ctx, address, 0);
                    load_word_at(ctx, address, 4);
                });
                let stores = control_at(count, 64);
                assert_eq!(
                    shader.helpers(),
                    [
                        helper(Role::Walk, ANY),
                        subword_store_helper(Role::DirectAccess, stores),
                        subword_store_helper(Role::Access, stores),
                        helper(Role::DirectAccess, ANY),
                        helper(Role::Access, ANY),
                        helper(Role::ColdWalk, OUT_OF_LINE),
                    ],
                    "{count} of {kind:?}"
                );
            }
        }
    }

    #[test]
    fn subword_stores_do_not_count_as_other_accesses() {
        let shader = compile(|ctx| {
            let address = unknown_address(ctx);
            for offset in [0, 4] {
                store_subword_at(ctx, address, StorageKind::GlobalMemoryU8, offset);
            }
            for index in 0..=256 {
                load_word_at(ctx, address, index * 4);
            }
            for _ in 1..1024 {
                load_word_at(ctx, address, 0);
            }
        });
        assert_eq!(shader.count_calls(Role::DirectAccess), 1025);
        assert_eq!(shader.count_calls(Role::Access), 257);
        assert_eq!(
            shader.helpers(),
            [
                helper(Role::Walk, ANY),
                subword_store_helper(Role::DirectAccess, ANY),
                subword_store_helper(Role::Access, ANY),
                helper(Role::DirectAccess, ANY),
                helper(Role::Access, ANY),
                helper(Role::ColdWalk, OUT_OF_LINE),
            ]
        );
    }

    #[test]
    fn calls_of_all_functions_count() {
        // Each function has half of the walks that are too many.
        let walks = |ctx: &mut EmitterContext| {
            let address = unknown_address(ctx);
            for page in 0..130 {
                load_word_at(ctx, address, page * 0x1000);
            }
        };
        let main = |ctx: &mut EmitterContext| {
            walks(ctx);
            ctx.call(1, false, &[]);
        };
        let shader = compile_functions(&[&main, &walks], false);
        assert_eq!(shader.count_calls(Role::Walk), 260);
        assert_eq!(
            shader.helpers(),
            [
                helper(Role::Walk, OUT_OF_LINE),
                helper(Role::DirectAccess, ANY),
            ]
        );
    }
}
