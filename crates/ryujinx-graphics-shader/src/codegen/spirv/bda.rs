// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Global memory access through the guest-VA -> host `VkDeviceAddress` page table.
//!
//! Every `BdaGlobal*` call is split into a page walk (one support-buffer load
//! plus two dependent `PhysicalStorageBuffer` loads) and an access through the
//! resolved page. A walk is reused by each access it dominates whose address is a
//! nearby constant offset from the same base, so `LDG.128` costs one walk instead
//! of four. Reuse is only ever a hint: the access helper compares guest page
//! numbers at run time and walks again when an address lies on another page.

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
    /// 32-bit store.
    Store32,
    /// 8-bit store.
    Store8,
    /// 16-bit store.
    Store16,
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
            "BdaGlobalStore32" => Some(Self::Store32),
            "BdaGlobalStore8" => Some(Self::Store8),
            "BdaGlobalStore16" => Some(Self::Store16),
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

    const fn returns_value(self) -> bool {
        !matches!(self, Self::Store32 | Self::Store8 | Self::Store16)
    }

    /// Number of 32-bit operands that follow the address pair.
    const fn value_operands(self) -> usize {
        match self {
            Self::Load32 | Self::LoadU8 | Self::LoadS8 | Self::LoadU16 | Self::LoadS16 => 0,
            Self::AtomicCas => 2,
            _ => 1,
        }
    }
}

/// SPIR-V helper function emitted on demand for global memory accesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BdaHelper {
    /// `(lo, hi) -> u64` page walk, called where a page is first touched.
    Walk,
    /// Same body as [`Self::Walk`], kept out of line for the page-crossing path
    /// so inlining an access never drags a second walk along with it.
    ColdWalk,
    /// `(page, page_lo, page_hi, lo, hi, values..)` access through a known page.
    Access(BdaGlobalKind),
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
pub fn gen_call(
    ctx: &mut CodeGenContext<'_>,
    kind: BdaGlobalKind,
    args: &[Word],
) -> OperationResult {
    let (addr_lo, addr_hi) = (args[0], args[1]);
    let (base, offset) = ctx.resolve_address_offset(addr_lo);
    let page = ctx
        .get_cached_bda_page(base, offset)
        .unwrap_or_else(|| walk_page(ctx, base, offset, addr_lo, addr_hi));

    let access = ctx.bda_helper(BdaHelper::Access(kind));
    let mut call_args = vec![page.host, page.addr_lo, page.addr_hi];
    call_args.extend_from_slice(args);
    if kind.returns_value() {
        let u32_ty = ctx.type_u32();
        let value = ctx
            .module
            .function_call(u32_ty, access, &call_args)
            .expect("bda access");
        OperationResult::new(AggregateType::U32, value)
    } else {
        let void_ty = ctx.module.type_void();
        ctx.module
            .function_call(void_ty, access, &call_args)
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
    let walk = ctx.bda_helper(BdaHelper::Walk);
    let u64_ty = ctx.module.type_int(64, 0);
    let host = ctx
        .module
        .function_call(u64_ty, walk, [addr_lo, addr_hi])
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

/// Emits the body of every helper requested so far, including helpers requested
/// by other helpers. `control` applies to everything but the cold walk.
pub fn emit_helpers(ctx: &mut CodeGenContext<'_>, control: spirv::FunctionControl) {
    let mut index = 0;
    while let Some(&(helper, id)) = ctx.bda_helpers.get(index) {
        index += 1;
        match helper {
            BdaHelper::Walk => emit_page_walk(ctx, id, control),
            BdaHelper::ColdWalk => {
                emit_page_walk(ctx, id, spirv::FunctionControl::DONT_INLINE);
            }
            BdaHelper::Access(kind) => emit_page_access(ctx, id, kind, control),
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
    let (u64_block_ptr, u64_field_ptr, _, _) = ctx.ensure_bda_pointer_types();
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

/// Emits the 2-level 40-bit guest-VA walk rooted at
/// `support_buffer.bda_page_table_addr`, returning the host address of the guest
/// page or `0` when it is unmapped.
fn emit_page_walk(ctx: &mut CodeGenContext<'_>, id: Word, control: spirv::FunctionControl) {
    let u32_ty = ctx.type_u32();
    let s32_ty = ctx.type_s32();
    let u64_ty = ctx.module.type_int(64, 0);
    let bool_ty = ctx.module.type_bool();
    let u32v4_ty = ctx.module.type_vector(u32_ty, 4);
    let c0_u64 = ctx.module.constant_bit64(u64_ty, 0);
    let c12_u64 = ctx.module.constant_bit64(u64_ty, 12);
    let c26_u64 = ctx.module.constant_bit64(u64_ty, 26);
    let c_l1_max = ctx.module.constant_bit64(u64_ty, 16384);
    let c_l2_mask = ctx.module.constant_bit64(u64_ty, 0x3FFF);

    let params = begin_helper(ctx, id, u64_ty, &[u32_ty, u32_ty], control);
    let lbl_entry = ctx.module.begin_block(None).expect("blk walk");

    // Load 64-bit L1 page-table directory host BDA from `support_buffer[8].xy`.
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
    let l1_bda = join_u64(ctx, pt_lo, pt_hi);
    let guest_va = join_u64(ctx, params[0], params[1]);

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

/// Emits an access to the 32-bit word holding `(lo, hi)`. The caller passes the
/// page it resolved for `(page_lo, page_hi)`; the page is walked again only when
/// `(lo, hi)` lies elsewhere. Unmapped loads return `0`, unmapped stores are dropped.
fn emit_page_access(
    ctx: &mut CodeGenContext<'_>,
    id: Word,
    kind: BdaGlobalKind,
    control: spirv::FunctionControl,
) {
    let (_, _, u32_block_ptr, u32_field_ptr) = ctx.ensure_bda_pointer_types();
    #[allow(clippy::similar_names)]
    let u32_ty = ctx.type_u32();
    let s32_ty = ctx.type_s32();
    let u64_ty = ctx.module.type_int(64, 0);
    let bool_ty = ctx.module.type_bool();
    let c0_u32 = ctx.module.constant_bit32(u32_ty, 0);
    let zero_i32 = ctx.module.constant_bit32(s32_ty, 0);
    let c0_u64 = ctx.module.constant_bit64(u64_ty, 0);
    let c_page_mask = ctx.module.constant_bit32(u32_ty, !(PAGE_SIZE - 1));
    let c_page_word_mask = ctx.module.constant_bit32(u32_ty, PAGE_SIZE - 4);

    let return_ty = if kind.returns_value() {
        u32_ty
    } else {
        ctx.module.type_void()
    };
    let mut param_tys = vec![u64_ty];
    param_tys.resize(5 + kind.value_operands(), u32_ty);
    let params = begin_helper(ctx, id, return_ty, &param_tys, control);
    let (known_page, page_lo, page_hi) = (params[0], params[1], params[2]);
    let (addr_lo, addr_hi) = (params[3], params[4]);
    let values = &params[5..];

    let lbl_entry = ctx.module.begin_block(None).expect("blk access");
    let lbl_crossed = ctx.module.id();
    let lbl_resolved = ctx.module.id();
    let lbl_hit = ctx.module.id();
    let lbl_end = ctx.module.id();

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
        .function_call(u64_ty, cold_walk, [addr_lo, addr_hi])
        .expect("bda cold walk");
    ctx.module.branch(lbl_resolved).expect("br resolved");

    ctx.module
        .begin_block(Some(lbl_resolved))
        .expect("blk resolved");
    let page = ctx
        .module
        .phi(u64_ty, [(known_page, lbl_entry), (other_page, lbl_crossed)])
        .expect("phi page");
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

    // Hit block: execute aligned 32-bit PhysicalStorageBuffer access.
    ctx.module.begin_block(Some(lbl_hit)).expect("blk hit");
    let word_off = ctx
        .module
        .bitwise_and(u32_ty, addr_lo, c_page_word_mask)
        .expect("page word off");
    let word_off = ctx.module.u_convert(u64_ty, word_off).expect("u64 off");
    let word_addr = ctx
        .module
        .i_add(u64_ty, page, word_off)
        .expect("host word addr");
    let word_blk_ptr = ctx
        .module
        .convert_u_to_ptr(u32_block_ptr, word_addr)
        .expect("u2p word");
    let word_ptr = ctx
        .module
        .access_chain(u32_field_ptr, word_blk_ptr, [zero_i32])
        .expect("ac word");
    let hit_val = emit_word_access(ctx, kind, word_ptr, addr_lo, values);
    ctx.module.branch(lbl_end).expect("br end");

    ctx.module.begin_block(Some(lbl_end)).expect("blk end");
    if let Some(value) = hit_val {
        let result = ctx
            .module
            .phi(u32_ty, [(value, lbl_hit), (c0_u32, lbl_resolved)])
            .expect("phi end");
        ctx.module.ret_value(result).expect("bda ret val");
    } else {
        ctx.module.ret().expect("bda ret void");
    }
    ctx.module.end_function().expect("end page access");
}

/// Emits the memory operation of `kind` on `word_ptr`. Kinds that return a value
/// never open a new block, so the caller can use its current label in `OpPhi`.
fn emit_word_access(
    ctx: &mut CodeGenContext<'_>,
    kind: BdaGlobalKind,
    word_ptr: Word,
    addr_lo: Word,
    values: &[Word],
) -> Option<Word> {
    let u32_ty = ctx.type_u32();
    let scope_dev = ctx
        .module
        .constant_bit32(u32_ty, spirv::Scope::Device as u32);
    let sem_none = ctx.module.constant_bit32(u32_ty, 0);

    let atomic_op: AtomicFn = match kind {
        BdaGlobalKind::Load32 => {
            return Some(
                ctx.module
                    .load_aligned(u32_ty, word_ptr, 4)
                    .expect("bda load32"),
            );
        }
        BdaGlobalKind::LoadU8
        | BdaGlobalKind::LoadS8
        | BdaGlobalKind::LoadU16
        | BdaGlobalKind::LoadS16 => {
            return Some(emit_sub_word_load(ctx, kind, word_ptr, addr_lo));
        }
        BdaGlobalKind::Store32 => {
            ctx.module
                .store_aligned(word_ptr, values[0], 4)
                .expect("bda store32");
            return None;
        }
        BdaGlobalKind::Store8 | BdaGlobalKind::Store16 => {
            emit_sub_word_store(ctx, kind, word_ptr, addr_lo, values[0]);
            return None;
        }
        BdaGlobalKind::AtomicCas => {
            // `values` are `[compare, swap]`.
            return Some(
                ctx.module
                    .atomic_compare_exchange(
                        u32_ty, word_ptr, scope_dev, sem_none, sem_none, values[1], values[0],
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
        atomic_op(
            &mut ctx.module,
            u32_ty,
            word_ptr,
            scope_dev,
            sem_none,
            values[0],
        )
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
fn emit_sub_word_store(
    ctx: &mut CodeGenContext<'_>,
    kind: BdaGlobalKind,
    word_ptr: Word,
    addr_lo: Word,
    value: Word,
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

    let lbl_cas_hdr = ctx.module.id();
    let lbl_cas_body = ctx.module.id();
    let lbl_cas_cont = ctx.module.id();
    let lbl_cas_end = ctx.module.id();
    ctx.module.branch(lbl_cas_hdr).expect("br cas hdr");

    ctx.module
        .begin_block(Some(lbl_cas_hdr))
        .expect("blk cas hdr");
    ctx.module
        .loop_merge(lbl_cas_end, lbl_cas_cont, spirv::LoopControl::NONE)
        .expect("cas loop merge");
    ctx.module.branch(lbl_cas_body).expect("br cas body");

    ctx.module
        .begin_block(Some(lbl_cas_body))
        .expect("blk cas body");
    let old = ctx
        .module
        .load_aligned(u32_ty, word_ptr, 4)
        .expect("cas load");
    let cleared = ctx
        .module
        .bitwise_and(u32_ty, old, inv_mask)
        .expect("cas clr");
    let new_v = ctx
        .module
        .bitwise_or(u32_ty, cleared, shifted_val)
        .expect("cas or");
    let prev = ctx
        .module
        .atomic_compare_exchange(u32_ty, word_ptr, scope_dev, sem_none, sem_none, new_v, old)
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
