// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Clean-room Rust port informed by Mesa's MIT-licensed `nouveau/mme/mme_tu104*`
// (Copyright (c) 2022 Collabora Ltd., MIT) and NVIDIA `open-gpu-doc` `clc797.h` (MIT).

//! Turing / Ampere MMEv2 (96-bit VLIW) GPU macro interpreter.
//!
//! Used by Switch 2 (`AMPERE_B` / `0xC797`, `AMPERE_COMPUTE_B` / `0xC7C0`).
//! Each instruction occupies 3 x 32-bit words in reversed word order and encodes
//! a 4-lane predicate, 2 ALU operations, 2 16-bit immediates, and 2 method/data
//! output slots, plus access to channel-shared 3,072-word MME Data RAM and DMA
//! memory transfers.

use std::collections::VecDeque;

use ryujinx_graphics_device::IDeviceState;

use super::FifoWord;
use super::macro_jit::RegisterWindow;
use crate::memory::MemoryManager;
use crate::synchronization::{SynchronizationManager, try_decode_syncpt_shim};

/// Number of 32-bit words in Ampere `MMEv2` Data RAM (`0xC00` = 3,072 words).
pub const MME2_DRAM_COUNT: usize = 0xC00;

/// Maximum instructions executed in a single macro invocation (safety guard).
pub(super) const MAX_MME2_STEPS: u32 = 1_000_000;

/// Maximum words that a single DMA operation transfers (safety guard). This is far more
/// than Data RAM and the load FIFO hold, so only malformed macros ask for more.
const MAX_MME2_DMA_WORDS: u32 = 1 << 20;

/// `MMEv2` DMA register byte offsets (`clc797.h`).
mod dma_offsets {
    pub const SET_MME_MEM_ADDRESS_A: i32 = 0x0550;
    pub const SET_MME_MEM_ADDRESS_B: i32 = 0x0554;
    pub const SET_MME_DATA_RAM_ADDRESS: i32 = 0x0558;
    pub const MME_DMA_READ: i32 = 0x055C;
    pub const MME_DMA_READ_FIFOED: i32 = 0x0560;
    pub const MME_DMA_WRITE: i32 = 0x0564;
    pub const MME_DMA_REDUCTION: i32 = 0x0568;
    pub const MME_DMA_SYSMEMBAR: i32 = 0x056C;
    pub const MME_DMA_SYNC: i32 = 0x0570;
    pub const SET_MME_DATA_FIFO_CONFIG: i32 = 0x0574;
}

/// Limits the word count that a macro passed to the DMA `method`.
fn clamp_dma_words(method: &str, count: u32) -> usize {
    if count > MAX_MME2_DMA_WORDS {
        tracing::warn!(
            target: "gpu",
            "{method} of {count:#x} words limited to {MAX_MME2_DMA_WORDS:#x}"
        );
    }
    count.min(MAX_MME2_DMA_WORDS) as usize
}

/// Predicate lookup strings (4 lanes: `[alu0, alu1, out0, out1]`).
/// Matches hardware-verified Mesa `mme_tu104.c` `pred_to_str`.
const PRED_LANES: [[u8; 4]; 16] = [
    *b"UUUU", // 0
    *b"TTTT", // 1
    *b"FFFF", // 2
    *b"TTUU", // 3
    *b"FFUU", // 4
    *b"TFUU", // 5
    *b"TUUU", // 6
    *b"FUUU", // 7
    *b"UUTT", // 8
    *b"UUTF", // 9
    *b"UUTU", // 10
    *b"UUFT", // 11
    *b"UUFF", // 12
    *b"UUFU", // 13
    *b"UUUT", // 14
    *b"UUUF", // 15
];

/// Register indices in `MMEv2` (`R0..=R23` are GPRs `0..=23`).
pub(super) mod reg {
    pub const R23: u8 = 23;
    pub const ZERO: u8 = 24;
    pub const IMM: u8 = 25;
    pub const IMMPAIR: u8 = 26;
    pub const IMM32: u8 = 27;
    pub const LOAD0: u8 = 28;
    pub const LOAD1: u8 = 29;
}

/// ALU opcodes in `MMEv2` (5-bit field).
pub(super) mod alu_op {
    pub const ADD: u8 = 0;
    pub const ADDC: u8 = 1;
    pub const SUB: u8 = 2;
    pub const SUBB: u8 = 3;
    pub const MUL: u8 = 4;
    pub const MULH: u8 = 5;
    pub const MULU: u8 = 6;
    pub const EXTENDED: u8 = 7;
    pub const CLZ: u8 = 8;
    pub const SLL: u8 = 9;
    pub const SRL: u8 = 10;
    pub const SRA: u8 = 11;
    pub const AND: u8 = 12;
    pub const NAND: u8 = 13;
    pub const OR: u8 = 14;
    pub const XOR: u8 = 15;
    pub const MERGE: u8 = 16;
    pub const SLT: u8 = 17;
    pub const SLTU: u8 = 18;
    pub const SLE: u8 = 19;
    pub const SLEU: u8 = 20;
    pub const SEQ: u8 = 21;
    pub const STATE: u8 = 22;
    pub const LOOP: u8 = 23;
    pub const JAL: u8 = 24;
    pub const BLT: u8 = 25;
    pub const BLTU: u8 = 26;
    pub const BLE: u8 = 27;
    pub const BLEU: u8 = 28;
    pub const BEQ: u8 = 29;
    pub const DREAD: u8 = 30;
    pub const DWRITE: u8 = 31;
}

/// Output multiplexer source selectors in `MMEv2`.
pub(super) mod out_op {
    pub const NONE: u8 = 0;
    pub const ALU0: u8 = 1;
    pub const ALU1: u8 = 2;
    pub const LOAD0: u8 = 3;
    pub const LOAD1: u8 = 4;
    pub const IMM0: u8 = 5;
    pub const IMM1: u8 = 6;
    pub const IMMHIGH0: u8 = 8;
    pub const IMMHIGH1: u8 = 9;
    pub const IMM32: u8 = 10;
}

/// Decoded `MMEv2` ALU lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mme2Alu {
    /// ALU opcode (`0..=31`).
    pub op: u8,
    /// Destination register (`0..=24`).
    pub dst: u8,
    /// Source operands (`src[0]`, `src[1]`).
    pub src: [u8; 2],
}

/// Decoded `MMEv2` output lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mme2Out {
    /// Method address/increment source selector (`0..=7`).
    pub mthd: u8,
    /// Emitted method data source selector (`0..=15`).
    pub emit: u8,
}

/// Decoded 96-bit Turing/Ampere `MMEv2` VLIW instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mme2Inst {
    /// Exit after executing the next instruction (1-instruction delay slot).
    pub end_next: bool,
    /// 4-bit predicate mode index into `PRED_LANES`.
    pub pred_mode: u8,
    /// 5-bit predicate source register.
    pub pred: u8,
    /// 16-bit immediate operands for ALU0 / ALU1.
    pub imm: [u16; 2],
    /// Two parallel ALU lanes.
    pub alu: [Mme2Alu; 2],
    /// Two parallel method/emit output lanes.
    pub out: [Mme2Out; 2],
}

impl Mme2Inst {
    /// Decodes a 96-bit VLIW instruction from three pushbuffer words `[w0, w1, w2]`.
    ///
    /// Hardware encodes the three words in reversed order: `b = [w2, w1, w0]`.
    #[inline]
    #[must_use]
    pub const fn decode(w0: u32, w1: u32, w2: u32) -> Self {
        const fn unpack(bits: u128, lo: u32, hi: u32) -> u32 {
            let width = hi - lo + 1;
            ((bits >> lo) & ((1u128 << width) - 1)) as u32
        }

        let bits = (w2 as u128) | ((w1 as u128) << 32) | ((w0 as u128) << 64);

        Self {
            end_next: unpack(bits, 0, 0) != 0,
            pred_mode: unpack(bits, 1, 4) as u8,
            pred: unpack(bits, 5, 9) as u8,
            alu: [
                Mme2Alu {
                    op: unpack(bits, 10, 14) as u8,
                    dst: unpack(bits, 15, 19) as u8,
                    src: [unpack(bits, 20, 24) as u8, unpack(bits, 25, 29) as u8],
                },
                Mme2Alu {
                    op: unpack(bits, 46, 50) as u8,
                    dst: unpack(bits, 51, 55) as u8,
                    src: [unpack(bits, 56, 60) as u8, unpack(bits, 61, 65) as u8],
                },
            ],
            imm: [unpack(bits, 30, 45) as u16, unpack(bits, 66, 81) as u16],
            out: [
                Mme2Out {
                    mthd: unpack(bits, 82, 84) as u8,
                    emit: unpack(bits, 85, 88) as u8,
                },
                Mme2Out {
                    mthd: unpack(bits, 89, 91) as u8,
                    emit: unpack(bits, 92, 95) as u8,
                },
            ],
        }
    }

    /// Whether ALU lane `lane` computes `ZERO = ADD(ZERO, ZERO)`.
    #[inline]
    pub(super) const fn is_lane_idle(&self, lane: usize) -> bool {
        let alu = self.alu[lane];
        alu.op == alu_op::ADD
            && alu.dst == reg::ZERO
            && alu.src[0] == reg::ZERO
            && alu.src[1] == reg::ZERO
    }

    #[inline]
    pub(super) const fn uses_reg(&self, r: u8) -> bool {
        self.pred == r
            || self.alu[0].src[0] == r
            || self.alu[0].src[1] == r
            || self.alu[1].src[0] == r
            || self.alu[1].src[1] == r
    }

    #[inline]
    pub(super) const fn uses_out(&self, o: u8) -> bool {
        self.out[0].mthd == o
            || self.out[0].emit == o
            || self.out[1].mthd == o
            || self.out[1].emit == o
    }
}

/// Device-state target for Ampere `MMEv2` execution, extending [`IDeviceState`]
/// with optional GPU memory coherence hooks for MME DMA reads and writes.
pub trait Mme2Target: IDeviceState {
    /// Ensures GPU-side writes overlapping `[gpu_va, gpu_va + byte_len)` are
    /// visible in guest physical memory before an MME DMA read.
    fn sync_dma_read(&mut self, _gpu_va: u64, _byte_len: u64, _shared: &mut Mme2SharedState) {}
    /// Marks cached GPU buffers overlapping `[gpu_va, gpu_va + byte_len)` dirty
    /// after an MME DMA write or reduction.
    fn notify_dma_write(&mut self, _gpu_va: u64, _byte_len: u64) {}
    /// Increments the syncpoint `id`, which an MME DMA write or reduction was for.
    ///
    /// Channels have to do so on their own behalf, for others that wait for it to be able
    /// to tell this from an increment by the guest CPU.
    fn increment_syncpoint(&mut self, sync_mgr: &SynchronizationManager, id: u32) {
        sync_mgr.increment_syncpoint(id);
    }
    /// Writes a register if that takes no more than storing the value, and returns
    /// whether it did. Otherwise nothing happened yet, and [`IDeviceState::write`]
    /// has to be used.
    ///
    /// This only serves to tell the time a macro takes from that of the engine work
    /// it causes.
    fn try_write_plain(&mut self, _offset: i32, _data: i32) -> bool {
        false
    }
    /// Direct access to the registers for macros compiled to native code, if the
    /// engine can give it. Has to be all or none of the time.
    fn register_window(&mut self) -> Option<RegisterWindow> {
        None
    }
}

/// Precomputed 4-bit lane masks `[when_pred_is_zero, when_pred_is_nonzero]` for
/// each of the 16 `PRED_LANES` modes (`bit i = 1` means lane `i` executes).
pub(super) const PRED_LANE_MASKS: [[u8; 2]; 16] = {
    let mut table = [[0u8; 2]; 16];
    let mut m = 0usize;
    while m < 16 {
        let lanes = PRED_LANES[m];
        let mut z = 0u8;
        let mut nz = 0u8;
        let mut i = 0usize;
        while i < 4 {
            if lanes[i] != b'F' {
                z |= 1 << i;
            }
            if lanes[i] != b'T' {
                nz |= 1 << i;
            }
            i += 1;
        }
        table[m] = [z, nz];
        m += 1;
    }
    table
};

/// Lazily populated per-PC decoded `MMEv2` instruction slot verified against
/// the raw 96-bit word triple in O(1) without hashing the full 256 KiB macro RAM.
#[derive(Clone, Copy)]
struct DecodedMme2Slot {
    valid: bool,
    w0: u32,
    w1: u32,
    w2: u32,
    inst: Mme2Inst,
    has_load0: bool,
    has_load1: bool,
    has_out: bool,
    /// ALU lanes that are `ZERO = ADD(ZERO, ZERO)`, the encoding of an unused
    /// lane (bit `i` = lane `i`).
    idle_lanes: u8,
    pred_z_mask: u8,
    pred_nz_mask: u8,
}

impl Default for DecodedMme2Slot {
    fn default() -> Self {
        Self {
            valid: false,
            w0: 0,
            w1: 0,
            w2: 0,
            inst: Mme2Inst::decode(0, 0, 0),
            has_load0: false,
            has_load1: false,
            has_out: false,
            idle_lanes: 0,
            pred_z_mask: 0xF,
            pred_nz_mask: 0xF,
        }
    }
}

/// Per-channel persistent `MMEv2` state shared across all macros on a GPU channel
/// (both 3D subchannel 0 and Compute subchannel 1).
pub struct Mme2SharedState {
    /// 3,072-word MME Data RAM accessed by `DREAD`/`DWRITE` and MME DMA.
    pub dram: Box<[u32; MME2_DRAM_COUNT]>,
    /// Current MME Data RAM word index (`SET_MME_DATA_RAM_ADDRESS`).
    pub dram_addr: u32,
    /// Upper bits of MME DMA GPU VA (`SET_MME_MEM_ADDRESS_A`).
    pub mem_addr_hi: u32,
    /// Lower 32 bits of MME DMA GPU VA (`SET_MME_MEM_ADDRESS_B`).
    pub mem_addr_lo: u32,
    /// Pending word count queued by `MME_DMA_READ_FIFOED` for the next `EXTENDED` barrier.
    pub dma_read_fifo_count: u32,
    /// Last `GpuContext::gpu_write_epoch()` already synchronized for MME DMA reads.
    pub synced_gpu_write_epoch: u64,
    /// Last `GpuContext::bda_write_epoch()` already synchronized for un-cached BDA DMA reads.
    pub synced_bda_write_epoch: u64,
    /// Physical address ranges `[start, end)` already read back from `BufferCache`
    /// during `synced_gpu_write_epoch` (avoids redundant GPU readbacks across
    /// back-to-back per-draw MME visibility reads).
    pub flushed_pa_ranges: Vec<(u64, u64)>,
    /// The subset of `flushed_pa_ranges` read back because a BDA shader may have
    /// written them, which holds for all of `synced_bda_write_epoch`.
    pub flushed_bda_pa_ranges: Vec<(u64, u64)>,
    /// Lazily populated per-PC `Mme2Inst` decode cache indexed directly by `ip`
    /// (O(1) verification against the 3 raw words, zero full-RAM hashing).
    decoded_slots: Vec<DecodedMme2Slot>,
    /// Reusable LIFO stack holding `MME_DMA_READ_FIFOED` words ahead of the
    /// caller's parameter FIFO (avoids copying `fifo` on 99.9%+ of macro calls).
    pub(super) scratch_dma_front: Vec<u32>,
    /// Reusable scratch buffer for contiguous bulk DMA word reads.
    scratch_dma_bytes: Vec<u8>,
    /// Active GPU VA of a 12-byte GPU-written indirect compute dispatch grid
    /// (`[grid_x, grid_y, grid_z]`) installed by NVN2 `slot=0x3a`
    /// (`SetComputeIndirectGrid`), cleared automatically whenever MME2 DRAM
    /// `0x20..=0x22` is overwritten by another macro.
    indirect_grid_gpu_va: Option<u64>,
}

impl Default for Mme2SharedState {
    fn default() -> Self {
        Self::new()
    }
}

impl Mme2SharedState {
    /// Allocates zero-initialized channel `MMEv2` state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            dram: Box::new([0u32; MME2_DRAM_COUNT]),
            dram_addr: 0,
            mem_addr_hi: 0,
            mem_addr_lo: 0,
            dma_read_fifo_count: 0,
            synced_gpu_write_epoch: 0,
            synced_bda_write_epoch: 0,
            flushed_pa_ranges: Vec::new(),
            flushed_bda_pa_ranges: Vec::new(),
            decoded_slots: Vec::new(),
            scratch_dma_front: Vec::with_capacity(64),
            scratch_dma_bytes: Vec::new(),
            indirect_grid_gpu_va: None,
        }
    }

    /// Ensures `self.decoded_slots` has capacity for `total_insts` entries in O(1)
    /// on steady-state calls.
    #[inline]
    fn ensure_decoded_slots(&mut self, total_insts: usize) {
        if self.decoded_slots.len() < total_insts {
            self.decoded_slots
                .resize(total_insts, DecodedMme2Slot::default());
        }
    }

    /// Returns the combined GPU VA configured by `SET_MME_MEM_ADDRESS_A/B`.
    #[inline]
    #[must_use]
    pub const fn mem_addr(&self) -> u64 {
        (((self.mem_addr_hi & 0x1_FFFF) as u64) << 32) | (self.mem_addr_lo as u64)
    }

    /// Reads a word from MME Data RAM (returns 0 if out of range).
    #[inline]
    #[must_use]
    pub fn dram_read(&self, idx: u32) -> u32 {
        self.dram.get(idx as usize).copied().unwrap_or(0)
    }

    /// Writes a word to MME Data RAM (ignores out-of-range indices).
    #[inline]
    pub fn dram_write(&mut self, idx: u32, val: u32) {
        if matches!(idx, 0x20..=0x22) {
            self.indirect_grid_gpu_va = None;
        }
        if let Some(slot) = self.dram.get_mut(idx as usize) {
            *slot = val;
        }
    }

    /// Sets the indirect compute dispatch grid GPU VA (or `None` for CPU-written
    /// grids) and stores the 3 fallback grid words in MME Data RAM `0x20..=0x22`.
    #[inline]
    pub fn set_indirect_grid(&mut self, gpu_va: Option<u64>, grid: [u32; 3]) {
        self.dram[0x20] = grid[0];
        self.dram[0x21] = grid[1];
        self.dram[0x22] = grid[2];
        self.indirect_grid_gpu_va = gpu_va;
    }

    /// Active 12-byte GPU-written indirect compute grid GPU VA, if any.
    #[inline]
    #[must_use]
    pub const fn indirect_grid_gpu_va(&self) -> Option<u64> {
        self.indirect_grid_gpu_va
    }

    /// Clears any pending GPU-written indirect compute dispatch grid VA after
    /// the corresponding compute dispatch consumes it.
    #[inline]
    pub const fn clear_indirect_grid(&mut self) {
        self.indirect_grid_gpu_va = None;
    }

    /// Whether writing to byte `offset` is an `MMEv2` DMA method, which
    /// [`Self::handle_dma_method`] takes care of.
    #[inline]
    #[must_use]
    pub const fn is_dma_method(offset: i32) -> bool {
        offset >= dma_offsets::SET_MME_MEM_ADDRESS_A
            && offset <= dma_offsets::SET_MME_DATA_FIFO_CONFIG
    }

    /// Performs the read that was queued by `MME_DMA_READ_FIFOED`, if any. The words
    /// go on top of the LIFO `dma_front`.
    pub(super) fn run_dma_barrier(
        &mut self,
        target: &mut dyn Mme2Target,
        memory: Option<&MemoryManager>,
        dma_front: &mut Vec<u32>,
    ) {
        let count = std::mem::take(&mut self.dma_read_fifo_count);
        if count == 0 {
            return;
        }
        let count = clamp_dma_words("MME_DMA_READ_FIFOED", count);
        let base_va = self.mem_addr();
        target.sync_dma_read(base_va, (count as u64) * 4, self);
        if let Some(mm) = memory {
            push_dma_words(mm, base_va, count, &mut self.scratch_dma_bytes, dma_front);
            if crate::frame_dump::is_active() {
                let words: Vec<u32> = dma_front.iter().rev().take(count.min(4)).copied().collect();
                eprintln!(
                    "[frame-dump] MME_DMA_READ_FIFOED va={base_va:#x} cnt={count} words={words:#x?}"
                );
            }
        }
    }

    /// Handles `MMEv2` DMA method writes (`0x0550..=0x0574`).
    ///
    /// Returns `true` if `offset` was an MME DMA method and was consumed.
    pub fn handle_dma_method(
        &mut self,
        offset: i32,
        data: i32,
        target: &mut dyn Mme2Target,
        memory: Option<&MemoryManager>,
        sync: Option<&SynchronizationManager>,
    ) -> bool {
        if !Self::is_dma_method(offset) {
            return false;
        }
        let udata = data as u32;
        match offset {
            dma_offsets::SET_MME_MEM_ADDRESS_A => {
                self.mem_addr_hi = udata & 0x1_FFFF;
                true
            }
            dma_offsets::SET_MME_MEM_ADDRESS_B => {
                self.mem_addr_lo = udata;
                true
            }
            dma_offsets::SET_MME_DATA_RAM_ADDRESS => {
                self.dram_addr = udata;
                true
            }
            dma_offsets::MME_DMA_READ => {
                let count = clamp_dma_words("MME_DMA_READ", udata);
                let base_va = self.mem_addr();
                if count > 0 {
                    target.sync_dma_read(base_va, (count as u64) * 4, self);
                }
                if let Some(mm) = memory {
                    let start = self.dram_addr as usize;
                    let max_words = count.min(MME2_DRAM_COUNT.saturating_sub(start));
                    if max_words > 0 {
                        let byte_len = max_words * 4;
                        if self.scratch_dma_bytes.len() < byte_len {
                            self.scratch_dma_bytes.resize(byte_len, 0);
                        }
                        let dst_bytes = &mut self.scratch_dma_bytes[..byte_len];
                        // Fast path: if the entire span fits in a single mapped 4 KiB
                        // page or contiguous range, read in bulk via `read_bytes_into`
                        // instead of per-word `is_mapped` + `read_val`.
                        let same_page =
                            (base_va >> 12) == (base_va.wrapping_add(byte_len as u64 - 1) >> 12);
                        if same_page && mm.is_mapped(base_va) {
                            mm.read_bytes_into(base_va, dst_bytes, false);
                            for (i, chunk) in dst_bytes.chunks_exact(4).enumerate() {
                                self.dram[start + i] =
                                    u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            }
                        } else {
                            for i in 0..max_words {
                                let va = base_va.wrapping_add((i as u64) * 4);
                                let word = if mm.is_mapped(va) {
                                    // SAFETY: Verified mapped 32-bit word in GPU memory.
                                    unsafe { mm.read_val::<u32>(va, false) }
                                } else {
                                    0
                                };
                                self.dram[start + i] = word;
                            }
                        }
                    }
                    if crate::frame_dump::is_active() {
                        let n = count.min(4).min(MME2_DRAM_COUNT.saturating_sub(start));
                        eprintln!(
                            "[frame-dump] MME_DMA_READ va={base_va:#x} dram={:#x} cnt={count} words={:#x?}",
                            self.dram_addr,
                            &self.dram[start..start + n]
                        );
                    }
                }
                true
            }
            dma_offsets::MME_DMA_READ_FIFOED => {
                self.dma_read_fifo_count = udata;
                true
            }
            dma_offsets::MME_DMA_WRITE => {
                let base_va = self.mem_addr();
                if let Some(syncpt_id) = try_decode_syncpt_shim(base_va) {
                    if let Some(sync_mgr) = sync {
                        target.increment_syncpoint(sync_mgr, syncpt_id);
                    }
                    return true;
                }
                if let Some(mm) = memory {
                    let count = clamp_dma_words("MME_DMA_WRITE", udata);
                    for i in 0..count {
                        let src = (self.dram_addr as usize).wrapping_add(i);
                        let word = self.dram.get(src).copied().unwrap_or(0);
                        let va = base_va.wrapping_add((i as u64) * 4);
                        if mm.is_mapped(va) {
                            // SAFETY: Verified mapped 32-bit word in GPU memory.
                            unsafe {
                                mm.write_val::<u32>(va, word);
                            }
                        }
                    }
                    if count > 0 {
                        target.notify_dma_write(base_va, (count as u64) * 4);
                    }
                }
                true
            }
            dma_offsets::MME_DMA_REDUCTION => {
                let base_va = self.mem_addr();
                if let Some(syncpt_id) = try_decode_syncpt_shim(base_va) {
                    if let Some(sync_mgr) = sync {
                        target.increment_syncpoint(sync_mgr, syncpt_id);
                    }
                    return true;
                }
                if let Some(mm) = memory.filter(|mm| mm.is_mapped(base_va)) {
                    let op = udata & 0x7;
                    let signed = ((udata >> 4) & 0x3) == 1;
                    let size_8 = ((udata >> 8) & 1) != 0;
                    let byte_len = if size_8 { 8 } else { 4 };
                    target.sync_dma_read(base_va, byte_len, self);
                    let operand = self.dram_read(self.dram_addr);
                    if size_8 {
                        let op_hi = self.dram_read(self.dram_addr.wrapping_add(1));
                        let val = u64::from(operand) | (u64::from(op_hi) << 32);
                        // SAFETY: Verified mapped 64-bit word in GPU memory.
                        let mem = unsafe { mm.read_val::<u64>(base_va, false) };
                        let out = apply_reduction_u64(op, signed, mem, val);
                        // SAFETY: Verified mapped 64-bit word in GPU memory.
                        unsafe {
                            mm.write_val::<u64>(base_va, out);
                        }
                    } else {
                        // SAFETY: Verified mapped 32-bit word in GPU memory.
                        let mem = unsafe { mm.read_val::<u32>(base_va, false) };
                        let out = apply_reduction_u32(op, signed, mem, operand);
                        // SAFETY: Verified mapped 32-bit word in GPU memory.
                        unsafe {
                            mm.write_val::<u32>(base_va, out);
                        }
                    }
                    target.notify_dma_write(base_va, byte_len);
                }
                true
            }
            dma_offsets::MME_DMA_SYNC => {
                self.dram_write(self.dram_addr, udata);
                true
            }
            dma_offsets::MME_DMA_SYSMEMBAR | dma_offsets::SET_MME_DATA_FIFO_CONFIG => true,
            _ => false,
        }
    }
}

#[inline]
const fn apply_reduction_u32(op: u32, signed: bool, mem: u32, val: u32) -> u32 {
    match op {
        0 => mem.wrapping_add(val),
        1 => {
            if signed {
                let a = mem as i32;
                let b = val as i32;
                (if a < b { a } else { b }) as u32
            } else if mem < val {
                mem
            } else {
                val
            }
        }
        2 => {
            if signed {
                let a = mem as i32;
                let b = val as i32;
                (if a > b { a } else { b }) as u32
            } else if mem > val {
                mem
            } else {
                val
            }
        }
        3 => {
            if mem < val {
                mem.wrapping_add(1)
            } else {
                0
            }
        }
        4 => {
            if mem > 0 && mem <= val {
                mem.wrapping_sub(1)
            } else {
                val
            }
        }
        5 => mem & val,
        6 => mem | val,
        _ => mem ^ val,
    }
}

#[inline]
const fn apply_reduction_u64(op: u32, signed: bool, mem: u64, val: u64) -> u64 {
    match op {
        0 => mem.wrapping_add(val),
        1 => {
            if signed {
                let a = mem as i64;
                let b = val as i64;
                (if a < b { a } else { b }) as u64
            } else if mem < val {
                mem
            } else {
                val
            }
        }
        2 => {
            if signed {
                let a = mem as i64;
                let b = val as i64;
                (if a > b { a } else { b }) as u64
            } else if mem > val {
                mem
            } else {
                val
            }
        }
        3 => {
            if mem < val {
                mem.wrapping_add(1)
            } else {
                0
            }
        }
        4 => {
            if mem > 0 && mem <= val {
                mem.wrapping_sub(1)
            } else {
                val
            }
        }
        5 => mem & val,
        6 => mem | val,
        _ => mem ^ val,
    }
}

/// Sign-extends the low 13 bits of a 16-bit branch immediate.
#[inline]
pub(super) const fn sign_extend_13(imm: u16) -> i32 {
    (((imm as i16) << 3) >> 3) as i32
}

/// Evaluates an `MMEv2` comparison condition.
#[inline]
const fn eval_cond(op: u8, x: u32, y: u32) -> bool {
    match op {
        alu_op::BLT | alu_op::SLT => (x as i32) < (y as i32),
        alu_op::BLTU | alu_op::SLTU => x < y,
        alu_op::BLE | alu_op::SLE => (x as i32) <= (y as i32),
        alu_op::BLEU | alu_op::SLEU => x <= y,
        alu_op::BEQ | alu_op::SEQ => x == y,
        _ => false,
    }
}

/// Per-invocation `MMEv2` execution state.
struct Mme2Exec {
    load: [u32; 2],
    mthd_byte: u16,
    mthd_inc: u8,
    regs: [u32; 24],
    alu_res: [u32; 2],
    alu_carry: u32,
    ip: usize,
    next_ip: usize,
    stop: bool,
    loop_count: u32,
    loop_start: usize,
    loop_end: usize,
}

impl Mme2Exec {
    const fn new(start_ip: usize) -> Self {
        Self {
            load: [0; 2],
            mthd_byte: 0,
            mthd_inc: 0,
            regs: [0; 24],
            alu_res: [0; 2],
            alu_carry: 0,
            ip: start_ip,
            next_ip: start_ip,
            stop: false,
            loop_count: 0,
            loop_start: 0,
            loop_end: 0,
        }
    }

    #[inline]
    fn load_reg(&self, inst: &Mme2Inst, imm_idx: Option<usize>, r: u8) -> u32 {
        if r <= reg::R23 {
            return self.regs[r as usize];
        }
        match r {
            reg::ZERO => 0,
            reg::IMM => {
                let idx = imm_idx.unwrap_or(0);
                i32::from(inst.imm[idx] as i16) as u32
            }
            reg::IMMPAIR => {
                let idx = 1 - imm_idx.unwrap_or(0);
                i32::from(inst.imm[idx] as i16) as u32
            }
            reg::IMM32 => (u32::from(inst.imm[0]) << 16) | u32::from(inst.imm[1]),
            reg::LOAD0 => self.load[0],
            reg::LOAD1 => self.load[1],
            _ => 0,
        }
    }

    #[inline]
    fn store_reg(&mut self, r: u8, val: u32) {
        if r <= reg::R23 {
            self.regs[r as usize] = val;
        }
    }

    #[inline]
    fn load_pred_fast(&self, slot: &DecodedMme2Slot) -> u8 {
        if slot.inst.pred_mode == 0 {
            return 0xF;
        }
        if self.load_reg(&slot.inst, None, slot.inst.pred) != 0 {
            slot.pred_nz_mask
        } else {
            slot.pred_z_mask
        }
    }

    #[inline]
    const fn load_out(&self, inst: &Mme2Inst, op: u8) -> u32 {
        match op {
            out_op::ALU0 => self.alu_res[0],
            out_op::ALU1 => self.alu_res[1],
            out_op::LOAD0 => self.load[0],
            out_op::LOAD1 => self.load[1],
            out_op::IMM0 => inst.imm[0] as u32,
            out_op::IMM1 => inst.imm[1] as u32,
            out_op::IMMHIGH0 => (inst.imm[0] >> 12) as u32,
            out_op::IMMHIGH1 => (inst.imm[1] >> 12) as u32,
            out_op::IMM32 => ((inst.imm[0] as u32) << 16) | (inst.imm[1] as u32),
            _ => 0,
        }
    }
}

/// Pushes the `count` words at `base_va` onto the LIFO `dma_front`, in reverse so
/// that they are consumed next in order. Unmapped words read as zero.
fn push_dma_words(
    mm: &MemoryManager,
    base_va: u64,
    count: usize,
    scratch: &mut Vec<u8>,
    dma_front: &mut Vec<u32>,
) {
    if count == 0 {
        return;
    }
    let byte_len = count * 4;
    // Fast path: same as for `MME_DMA_READ`, read spans within a single mapped
    // 4 KiB page in bulk. This also bounds the size of `scratch`.
    let same_page = (base_va >> 12) == (base_va.wrapping_add(byte_len as u64 - 1) >> 12);
    if same_page && mm.is_mapped(base_va) {
        if scratch.len() < byte_len {
            scratch.resize(byte_len, 0);
        }
        let bytes = &mut scratch[..byte_len];
        mm.read_bytes_into(base_va, bytes, false);
        dma_front.extend(
            bytes
                .chunks_exact(4)
                .rev()
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
        );
    } else {
        for i in (0..count).rev() {
            let va = base_va.wrapping_add((i as u64) * 4);
            let word = if mm.is_mapped(va) {
                // SAFETY: Verified mapped 32-bit word in GPU memory.
                unsafe { mm.read_val::<u32>(va, false) }
            } else {
                0
            };
            dma_front.push(word);
        }
    }
}

/// Source of trailing macro parameters for `execute_mme2_core`.
trait Mme2ArgSource {
    fn next_word(&mut self) -> u32;
    fn clear(&mut self);
}

impl Mme2ArgSource for &mut VecDeque<FifoWord> {
    #[inline]
    fn next_word(&mut self) -> u32 {
        self.pop_front().map_or(0, |fw| fw.word as u32)
    }

    #[inline]
    fn clear(&mut self) {
        VecDeque::clear(self);
    }
}

struct SliceArgSource<'a> {
    words: &'a [i32],
    pos: usize,
}

impl Mme2ArgSource for SliceArgSource<'_> {
    #[inline]
    fn next_word(&mut self) -> u32 {
        let w = self.words.get(self.pos).map_or(0, |&w| w as u32);
        if self.pos < self.words.len() {
            self.pos += 1;
        }
        w
    }

    #[inline]
    fn clear(&mut self) {}
}

/// Executes a Turing/Ampere `MMEv2` macro starting at instruction index `start_inst`
/// within `code` (where each instruction occupies 3 words `code[ip*3 .. ip*3+3]`).
///
/// `arg0` (from `CALL_MME_MACRO`) is placed at the head of the parameter FIFO
/// ahead of all words pushed via `CALL_MME_DATA`.
#[allow(clippy::too_many_arguments)]
pub fn execute_mme2<S: Mme2Target>(
    code: &[i32],
    start_inst: usize,
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    state: &mut S,
    memory: Option<&MemoryManager>,
    sync: Option<&SynchronizationManager>,
) {
    let ended = execute_mme2_limited(
        code,
        start_inst,
        arg0,
        fifo,
        shared,
        state,
        memory,
        sync,
        MAX_MME2_STEPS,
    );
    if !ended {
        warn_endless(start_inst);
    }
}

/// Logs that a macro was stopped by [`MAX_MME2_STEPS`].
#[cold]
fn warn_endless(start_inst: usize) {
    tracing::warn!(
        target: "gpu",
        "MMEv2 macro at {start_inst:#x} stopped after {MAX_MME2_STEPS} instructions"
    );
}

/// Executes a Turing/Ampere `MMEv2` macro directly over a raw trailing-argument
/// slice without `VecDeque<FifoWord>` traffic.
#[allow(clippy::too_many_arguments)]
pub fn execute_mme2_slice<S: Mme2Target>(
    code: &[i32],
    start_inst: usize,
    arg0: i32,
    args: &[i32],
    shared: &mut Mme2SharedState,
    state: &mut S,
    memory: Option<&MemoryManager>,
    sync: Option<&SynchronizationManager>,
) {
    let ended = execute_mme2_core(
        code,
        start_inst,
        arg0,
        SliceArgSource {
            words: args,
            pos: 0,
        },
        shared,
        state,
        memory,
        sync,
        MAX_MME2_STEPS,
    );
    if !ended {
        warn_endless(start_inst);
    }
}

/// Like [`execute_mme2`], stopping after `max_steps` instructions. Returns whether
/// the macro ended before that.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_mme2_limited<S: Mme2Target>(
    code: &[i32],
    start_inst: usize,
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    state: &mut S,
    memory: Option<&MemoryManager>,
    sync: Option<&SynchronizationManager>,
    max_steps: u32,
) -> bool {
    execute_mme2_core(
        code, start_inst, arg0, fifo, shared, state, memory, sync, max_steps,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_mme2_core<S: Mme2Target, A: Mme2ArgSource>(
    code: &[i32],
    start_inst: usize,
    arg0: i32,
    mut fifo: A,
    shared: &mut Mme2SharedState,
    state: &mut S,
    memory: Option<&MemoryManager>,
    sync: Option<&SynchronizationManager>,
    max_steps: u32,
) -> bool {
    let total_insts = code.len() / 3;
    if start_inst >= total_insts {
        fifo.clear();
        return true;
    }

    // Ensure per-PC decode slot table is sized once. Read `arg0` and `fifo`
    // directly without copying into a temporary `VecDeque` (using a reusable
    // `dma_front` LIFO stack only when `MME_DMA_READ_FIFOED` injects words).
    shared.ensure_decoded_slots(total_insts);
    let mut dma_front = std::mem::take(&mut shared.scratch_dma_front);
    dma_front.clear();
    let mut arg0_pending = Some(arg0 as u32);

    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let trace = *TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some());

    let mut exec = Mme2Exec::new(start_inst);
    let mut end_next = false;
    let mut steps = 0u32;

    loop {
        if exec.ip >= total_insts || steps >= max_steps {
            break;
        }
        steps += 1;

        let base = exec.ip * 3;
        let w0 = code[base] as u32;
        let w1 = code[base + 1] as u32;
        let w2 = code[base + 2] as u32;
        let slot = &mut shared.decoded_slots[exec.ip];
        if !slot.valid || slot.w0 != w0 || slot.w1 != w1 || slot.w2 != w2 {
            let decoded = Mme2Inst::decode(w0, w1, w2);
            let masks = PRED_LANE_MASKS[(decoded.pred_mode & 0xF) as usize];
            slot.w0 = w0;
            slot.w1 = w1;
            slot.w2 = w2;
            slot.inst = decoded;
            slot.has_load0 = decoded.uses_reg(reg::LOAD0) || decoded.uses_out(out_op::LOAD0);
            slot.has_load1 = decoded.uses_reg(reg::LOAD1) || decoded.uses_out(out_op::LOAD1);
            slot.has_out = decoded.out[0].mthd != out_op::NONE
                || decoded.out[0].emit != out_op::NONE
                || decoded.out[1].mthd != out_op::NONE
                || decoded.out[1].emit != out_op::NONE;
            slot.idle_lanes =
                u8::from(decoded.is_lane_idle(0)) | (u8::from(decoded.is_lane_idle(1)) << 1);
            slot.pred_z_mask = masks[0];
            slot.pred_nz_mask = masks[1];
            slot.valid = true;
        }
        let slot_copy = *slot;
        let inst = slot_copy.inst;
        exec.next_ip = exec.ip + 1;

        // Fetch LOAD0 / LOAD1 if referenced by any predicate, ALU, or output slot.
        if slot_copy.has_load0 {
            exec.load[0] = if let Some(w) = dma_front.pop() {
                w
            } else if let Some(a0) = arg0_pending.take() {
                a0
            } else {
                fifo.next_word()
            };
        }
        if slot_copy.has_load1 {
            exec.load[1] = if let Some(w) = dma_front.pop() {
                w
            } else if let Some(a0) = arg0_pending.take() {
                a0
            } else {
                fifo.next_word()
            };
        }

        let pred = exec.load_pred_fast(&slot_copy);
        let mut cond_branch_taken = false;

        // Execute ALU0 and ALU1 against the pre-instruction register file
        // (NVIDIA MMEv2 VLIW executes both ALU lanes in parallel, so ALU1 reads
        // pre-instruction GPRs before ALU0's writeback commits, while dedicated
        // carry/high-product forwarding still flows from ALU0 to ALU1).
        let mut pending_writes: [(bool, u8, u32); 2] = [(false, 0, 0); 2];
        for alu_idx in 0..2 {
            if (pred & (1 << alu_idx)) == 0 {
                continue;
            }
            if (slot_copy.idle_lanes & (1 << alu_idx)) != 0 {
                // 0 + 0: no carry, no register written.
                exec.alu_res[alu_idx] = 0;
                exec.alu_carry = 0;
                continue;
            }
            let alu = inst.alu[alu_idx];
            let x = exec.load_reg(&inst, Some(alu_idx), alu.src[0]);
            let y = exec.load_reg(&inst, Some(alu_idx), alu.src[1]);

            let mut res = 0u32;
            match alu.op {
                alu_op::ADD => {
                    let (sum, carry) = x.overflowing_add(y);
                    res = sum;
                    exec.alu_carry = u32::from(carry);
                }
                alu_op::ADDC => {
                    res = x.wrapping_add(y).wrapping_add(exec.alu_carry);
                }
                alu_op::SUB => {
                    let (diff, borrow) = x.overflowing_sub(y);
                    res = diff;
                    exec.alu_carry = u32::from(borrow);
                }
                alu_op::SUBB => {
                    res = x.wrapping_sub(y).wrapping_sub(exec.alu_carry);
                }
                alu_op::MUL => {
                    let prod = (i64::from(x as i32)).wrapping_mul(i64::from(y as i32)) as u64;
                    res = prod as u32;
                    exec.alu_carry = (prod >> 32) as u32;
                }
                alu_op::MULH => {
                    res = exec.alu_carry;
                }
                alu_op::MULU => {
                    let prod = u64::from(x).wrapping_mul(u64::from(y));
                    res = prod as u32;
                    exec.alu_carry = (prod >> 32) as u32;
                }
                alu_op::EXTENDED => {
                    // Barrier synchronizing MME_DMA_READ_FIFOED into the load FIFO.
                    shared.run_dma_barrier(state, memory, &mut dma_front);
                }
                alu_op::CLZ => {
                    res = x.leading_zeros();
                }
                alu_op::SLL => {
                    res = x << (y & 31);
                }
                alu_op::SRL => {
                    res = x >> (y & 31);
                }
                alu_op::SRA => {
                    res = ((x as i32) >> (y & 31)) as u32;
                }
                alu_op::AND => {
                    res = x & y;
                }
                alu_op::NAND => {
                    res = !(x & y);
                }
                alu_op::OR => {
                    res = x | y;
                }
                alu_op::XOR => {
                    res = x ^ y;
                }
                alu_op::MERGE => {
                    let immed = inst.imm[alu_idx];
                    let dst_pos = u32::from((immed >> 10) & 0x3F);
                    let bits = u32::from((immed >> 5) & 0x1F);
                    let src_pos = u32::from(immed & 0x1F);
                    let mask = if bits == 0 { 0 } else { (1u32 << bits) - 1 };
                    if dst_pos < 32 {
                        let extracted = (y >> src_pos) & mask;
                        res = (x & !(mask << dst_pos)) | (extracted << dst_pos);
                    } else {
                        res = x;
                    }
                }
                alu_op::SLT | alu_op::SLTU | alu_op::SLE | alu_op::SLEU | alu_op::SEQ => {
                    res = if eval_cond(alu.op, x, y) { u32::MAX } else { 0 };
                }
                alu_op::STATE => {
                    let reg_byte_off = i32::from(x.wrapping_add(y) as u16) * 4;
                    res = state.read(reg_byte_off) as u32;
                }
                alu_op::LOOP => {
                    // Hardware Turing/Ampere MMEv2 uses a 16-bit loop counter (`x & 0xFFFF`);
                    // e.g. NVN2 `ClearDepthStencil` feeds `STATE(0x48c)` (`Size3D` depth[15:0]
                    // | non_layered[16]) directly into `LOOP` without masking bit 16.
                    let count = x & 0xFFFF;
                    let span = usize::from(inst.imm[alu_idx]);
                    if count == 0 {
                        // Zero iterations: skip the loop body.
                        exec.next_ip = exec.ip.wrapping_add(span);
                    } else {
                        exec.loop_count = count - 1;
                        exec.loop_start = exec.ip;
                        exec.loop_end = exec.ip.saturating_add(span).saturating_sub(1);
                    }
                }
                alu_op::JAL => {
                    let offset = usize::from(inst.imm[alu_idx] & 0x7FFF);
                    exec.next_ip = exec.ip.wrapping_add(offset);
                }
                alu_op::BLT | alu_op::BLTU | alu_op::BLE | alu_op::BLEU | alu_op::BEQ => {
                    let expect = (inst.imm[alu_idx] & 0x8000) != 0;
                    if eval_cond(alu.op, x, y) == expect {
                        cond_branch_taken = true;
                        let offset = sign_extend_13(inst.imm[alu_idx]);
                        if (offset as u16) == 0xF000 {
                            exec.stop = true;
                        } else {
                            let target = (exec.ip as isize).wrapping_add(offset as isize);
                            if target >= 0 {
                                exec.next_ip = target as usize;
                            } else {
                                exec.stop = true;
                            }
                        }
                    }
                }
                alu_op::DREAD => {
                    res = shared.dram_read(x);
                }
                alu_op::DWRITE => {
                    shared.dram_write(x, y);
                }
                _ => {}
            }

            exec.alu_res[alu_idx] = res;
            pending_writes[alu_idx] = (true, alu.dst, res);
        }
        for &(valid, dst, val) in &pending_writes {
            if valid {
                exec.store_reg(dst, val);
            }
        }

        // Execute OUT0 and OUT1.
        if slot_copy.has_out {
            for out_idx in 0..2 {
                if (pred & (1 << (out_idx + 2))) == 0 {
                    continue;
                }
                let out = inst.out[out_idx];
                if out.mthd != out_op::NONE {
                    let data = exec.load_out(&inst, out.mthd);
                    exec.mthd_byte = ((data & 0xFFF) << 2) as u16;
                    exec.mthd_inc = ((data >> 12) & 0xF) as u8;
                }
                if out.emit != out_op::NONE {
                    let data = exec.load_out(&inst, out.emit) as i32;
                    let byte_off = i32::from(exec.mthd_byte);
                    if trace {
                        eprintln!(
                            "[mme2-emit] ip={:#x} off={byte_off:#x} data={:#x}",
                            exec.ip, data as u32
                        );
                    }
                    if !Mme2SharedState::is_dma_method(byte_off)
                        || !shared.handle_dma_method(byte_off, data, state, memory, sync)
                    {
                        state.write(byte_off, data);
                    }
                    exec.mthd_byte = exec.mthd_byte.wrapping_add(u16::from(exec.mthd_inc) * 4);
                }
            }
        }

        if end_next || exec.stop {
            break;
        }
        // In Ampere MMEv2 hardware, `end_next` on a conditional branch only
        // applies on the fall-through path (e.g. a loop-closing BNE with
        // `end_next=true` continues looping while taken and exits via the
        // delay slot once the branch is not taken).
        if !cond_branch_taken {
            end_next = inst.end_next;
        }

        if exec.loop_count > 0 && exec.ip == exec.loop_end {
            exec.loop_count -= 1;
            exec.next_ip = exec.loop_start + 1;
        }

        exec.ip = exec.next_ip;
    }

    fifo.clear();
    dma_front.clear();
    shared.scratch_dma_front = dma_front;
    steps < max_steps
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::synchronization::{SYNCPT_SHIM_BASE, SyncpointOrigin};

    struct RecordingState {
        writes: Vec<(i32, i32)>,
        regs: std::collections::HashMap<i32, i32>,
    }

    impl RecordingState {
        fn new() -> Self {
            Self {
                writes: Vec::new(),
                regs: std::collections::HashMap::new(),
            }
        }
    }

    impl IDeviceState for RecordingState {
        fn read(&self, offset: i32) -> i32 {
            self.regs.get(&offset).copied().unwrap_or(0)
        }
        fn write(&mut self, offset: i32, data: i32) {
            self.writes.push((offset, data));
            self.regs.insert(offset, data);
        }
    }

    impl Mme2Target for RecordingState {}

    /// Engine of a channel that increments syncpoints on its own behalf.
    struct OriginTarget {
        state: RecordingState,
        origin: SyncpointOrigin,
    }

    impl IDeviceState for OriginTarget {
        fn read(&self, offset: i32) -> i32 {
            self.state.read(offset)
        }
        fn write(&mut self, offset: i32, data: i32) {
            self.state.write(offset, data);
        }
    }

    impl Mme2Target for OriginTarget {
        fn increment_syncpoint(&mut self, sync_mgr: &SynchronizationManager, id: u32) {
            sync_mgr.increment_syncpoint_by(id, self.origin);
        }
    }

    #[test]
    fn dma_syncpoint_shim_uses_target_origin() {
        const ID: u32 = 5;
        let shim = SYNCPT_SHIM_BASE + u64::from(ID) * 0x1000;
        assert_eq!(try_decode_syncpt_shim(shim), Some(ID));

        let run = |target: &mut dyn Mme2Target, method: i32| {
            let sync = SynchronizationManager::new();
            let mut shared = Mme2SharedState::new();
            for (offset, data) in [
                (dma_offsets::SET_MME_MEM_ADDRESS_A, (shim >> 32) as i32),
                (dma_offsets::SET_MME_MEM_ADDRESS_B, shim as i32),
                (method, 1),
            ] {
                assert!(shared.handle_dma_method(offset, data, target, None, Some(&sync)));
            }
            assert_eq!(sync.get_syncpoint_value(ID), 1);
            sync.last_increment_run(ID).origin()
        };
        for method in [dma_offsets::MME_DMA_WRITE, dma_offsets::MME_DMA_REDUCTION] {
            let origin = SyncpointOrigin::unique();
            let mut target = OriginTarget {
                state: RecordingState::new(),
                origin,
            };
            assert_eq!(run(&mut target, method), origin, "{method:#x}");
            // Nobody in particular, unless the target says so.
            let default = run(&mut RecordingState::new(), method);
            assert_eq!(default, SyncpointOrigin::OTHER, "{method:#x}");
        }
    }

    #[test]
    fn decodes_live_ampere_nop_and_end_next() {
        let nop_end = Mme2Inst::decode(0x0000_0003, 0x18c0_0000, 0x318c_0301);
        assert!(nop_end.end_next);
        assert_eq!(nop_end.pred_mode, 0);
        assert_eq!(nop_end.pred, reg::ZERO);
        assert_eq!(nop_end.alu[0].op, alu_op::ADD);
        assert_eq!(nop_end.alu[0].dst, reg::ZERO);
        assert_eq!(nop_end.alu[0].src, [reg::ZERO, reg::ZERO]);

        let nop = Mme2Inst::decode(0x0000_0003, 0x18c0_0000, 0x318c_0300);
        assert!(!nop.end_next);
    }

    #[test]
    fn executes_predicated_merge_branch_and_dwrite() {
        // Real 8-instruction Ampere MMEv2 sequence: selects bit 0/4/6/8 of R2
        // based on R0 and bits 5/7 of R2, emits method 0x11F0, and DWRITEs R2 to dram[0x545].
        let code: Vec<i32> = [
            0x0000_0003u32,
            0x18c0_0001,
            0x700c_7700, // 0: BEQ r0, 0 -> +5 if r0 != 0
            0x0000_0094,
            0x5804_0008,
            0x0580_c300, // 1: r1=bit0(r2), r0=bit5(r2)
            0x0000_009c,
            0x5804_0009,
            0x0580_c00e, // 2: pred FUUU(r0): r1=bit4(r2), r0=bit7(r2)
            0x0000_0003,
            0x18c0_0009,
            0x8580_c004, // 3: pred FFFF(r0): r1=bit6(r2)
            0x0000_0003,
            0x18c0_2000,
            0xb18c_6300, // 4: JAL +2 -> 6
            0x0000_0003,
            0x18c0_000a,
            0x0580_c300, // 5: r1=bit8(r2)
            0x0034_1514,
            0x59c7_c11f,
            0x301c_0301, // 6: end_next; emit(0x11F0, r1); DWRITE(0x545, r2)
            0x0000_0003,
            0x18c0_0000,
            0x318c_0300, // 7: delay slot NOP
        ]
        .iter()
        .map(|&w| w as i32)
        .collect();

        let mut shared = Mme2SharedState::new();
        let mut state = RecordingState::new();
        let mut fifo = VecDeque::new();
        execute_mme2(&code, 0, 0, &mut fifo, &mut shared, &mut state, None, None);
        assert_eq!(state.writes, vec![(0x11F0, 0)]);
        assert_eq!(shared.dram_read(0x545), 0);
    }

    #[test]
    fn vliw_alu1_reads_pre_instruction_register_written_by_alu0() {
        // Mirrors NVN2 BindConstantBuffer ip=0x27:
        //   r0 = 0x520; r1 = 0x480;
        //   ALU0: ADD r0, r1, IMM(1)  |  ALU1: DREAD r5, r0, ZERO
        // ALU1 must read dram[0x520] (old r0), NOT dram[0x481] (new r0).
        let mut shared = Mme2SharedState::new();
        shared.dram_write(0x520, 0x1234_5678);
        shared.dram_write(0x481, 0xDEAD_BEEF);

        let pack = |end: u32,
                    a0_op: u32,
                    a0_d: u32,
                    a0_s0: u32,
                    a0_s1: u32,
                    imm0: u32,
                    a1_op: u32,
                    a1_d: u32,
                    a1_s0: u32,
                    a1_s1: u32,
                    imm1: u32,
                    o0_m: u32,
                    o0_e: u32|
         -> [i32; 3] {
            let bits: u128 = u128::from(end)
                | (u128::from(a0_op) << 10)
                | (u128::from(a0_d) << 15)
                | (u128::from(a0_s0) << 20)
                | (u128::from(a0_s1) << 25)
                | (u128::from(imm0) << 30)
                | (u128::from(a1_op) << 46)
                | (u128::from(a1_d) << 51)
                | (u128::from(a1_s0) << 56)
                | (u128::from(a1_s1) << 61)
                | (u128::from(imm1) << 66)
                | (u128::from(o0_m) << 82)
                | (u128::from(o0_e) << 85);
            [
                (bits >> 64) as u32 as i32,
                (bits >> 32) as u32 as i32,
                bits as u32 as i32,
            ]
        };

        let mut code = Vec::new();
        // 0: r0 = 0x520, r1 = 0x480
        code.extend_from_slice(&pack(
            0,
            u32::from(alu_op::ADD),
            0,
            u32::from(reg::ZERO),
            u32::from(reg::IMM),
            0x520,
            u32::from(alu_op::ADD),
            1,
            u32::from(reg::ZERO),
            u32::from(reg::IMM),
            0x480,
            0,
            0,
        ));
        // 1 (end_next): ALU0 r0 = r1 + 1; ALU1 r5 = dram[old r0]; emit(mthd=0x100<<2, ALU1)
        code.extend_from_slice(&pack(
            1,
            u32::from(alu_op::ADD),
            0,
            1,
            u32::from(reg::IMM),
            1,
            u32::from(alu_op::DREAD),
            5,
            0,
            u32::from(reg::ZERO),
            0x0100,
            u32::from(out_op::IMM1),
            u32::from(out_op::ALU1),
        ));
        // 2: delay slot emit r0 via mthd=0x101<<2
        code.extend_from_slice(&pack(
            0,
            u32::from(alu_op::ADD),
            u32::from(reg::ZERO),
            0,
            u32::from(reg::ZERO),
            0x0101,
            u32::from(alu_op::ADD),
            u32::from(reg::ZERO),
            u32::from(reg::ZERO),
            u32::from(reg::ZERO),
            0,
            u32::from(out_op::IMM0),
            u32::from(out_op::ALU0),
        ));

        let mut state = RecordingState::new();
        let mut fifo = VecDeque::new();
        execute_mme2(&code, 0, 0, &mut fifo, &mut shared, &mut state, None, None);
        assert_eq!(state.writes, vec![(0x0400, 0x1234_5678), (0x0404, 0x0481)]);
    }

    #[test]
    fn loops_with_the_highest_count_end() {
        use crate::engine::mme::macro_jit::tests::{encode, idle_inst};

        // LOOP(LOAD0) { R1 += 1 }, and R1 is sent.
        let mut start = idle_inst();
        start.alu[0].op = alu_op::LOOP;
        start.alu[0].src[0] = reg::LOAD0;
        start.imm[0] = 2;
        let mut body = idle_inst();
        body.alu[0].dst = 1;
        body.alu[0].src = [1, reg::IMM];
        body.imm[0] = 1;
        let mut send = idle_inst();
        send.alu[0].src[0] = 1;
        send.imm[0] = 0x100;
        (send.out[0].mthd, send.out[0].emit) = (out_op::IMM0, out_op::ALU0);
        send.end_next = true;
        let code = encode(&[start, body, send, idle_inst()]);

        let run = |code: &[i32], count: u32| {
            let mut shared = Mme2SharedState::new();
            let mut state = RecordingState::new();
            let ended = execute_mme2_limited(
                code,
                0,
                count as i32,
                &mut VecDeque::new(),
                &mut shared,
                &mut state,
                None,
                None,
                MAX_MME2_STEPS,
            );
            (ended, state.writes)
        };
        for (count, iterations) in [(0, 0), (3, 3), (0xFFFF, 0xFFFF), (u32::MAX, 0xFFFF)] {
            assert_eq!(run(&code, count), (true, vec![(0x400, iterations)]));
        }

        // Starting the loop over and over is cut off.
        let mut again = body;
        again.alu[1].op = alu_op::JAL;
        again.imm[1] = 0;
        assert_eq!(run(&encode(&[start, again]), u32::MAX), (false, vec![]));
    }

    /// Engine that keeps track of the sizes of DMA reads and writes.
    #[derive(Default)]
    struct DmaTarget {
        reads: Vec<u64>,
        writes: Vec<u64>,
    }

    impl IDeviceState for DmaTarget {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, _offset: i32, _data: i32) {}
    }

    impl Mme2Target for DmaTarget {
        fn sync_dma_read(&mut self, _gpu_va: u64, byte_len: u64, _shared: &mut Mme2SharedState) {
            self.reads.push(byte_len);
        }
        fn notify_dma_write(&mut self, _gpu_va: u64, byte_len: u64) {
            self.writes.push(byte_len);
        }
    }

    #[test]
    fn dma_word_counts_are_limited() {
        const MAX: usize = MAX_MME2_DMA_WORDS as usize;
        const MAX_BYTES: u64 = MAX as u64 * 4;

        let mm = fifoed_memory();
        let mut shared = Mme2SharedState::new();
        let mut target = DmaTarget::default();
        let mut dma = |method: i32, count: u32| {
            for (offset, data) in [
                (dma_offsets::SET_MME_MEM_ADDRESS_B, FIFOED_VA as u32),
                (method, count),
            ] {
                let data = data as i32;
                assert!(shared.handle_dma_method(offset, data, &mut target, Some(&mm), None));
            }
            let mut front = Vec::new();
            shared.run_dma_barrier(&mut target, Some(&mm), &mut front);
            front
        };

        // The last words that were read are the first ones.
        let front = dma(dma_offsets::MME_DMA_READ_FIFOED, u32::MAX);
        assert_eq!(front.len(), MAX);
        assert_eq!(front.last(), Some(&word_at(FIFOED_VA)));
        assert_eq!(dma(dma_offsets::MME_DMA_READ_FIFOED, 2).len(), 2);

        for count in [u32::MAX, MAX_MME2_DMA_WORDS, 3] {
            assert_eq!(dma(dma_offsets::MME_DMA_READ, count), []);
            assert_eq!(dma(dma_offsets::MME_DMA_WRITE, count), []);
        }
        assert_eq!(target.reads, [MAX_BYTES, 8, MAX_BYTES, MAX_BYTES, 12]);
        assert_eq!(target.writes, [MAX_BYTES, MAX_BYTES, 12]);
        // What was read into Data RAM came back.
        assert_eq!(shared.dram_read(2), word_at(FIFOED_VA + 8));
    }

    /// Two pages at `FIFOED_VA` holding `word_at` in every word, followed by an
    /// unmapped one.
    pub const FIFOED_VA: u64 = 0x1_0000;

    const fn word_at(va: u64) -> u32 {
        (va as u32).wrapping_mul(0x9E37_79B1)
    }

    pub fn fifoed_memory() -> MemoryManager {
        use crate::memory::PteKind;
        use crate::memory::physical_memory::tests::make_test_physical_memory;

        let phys = std::sync::Arc::new(make_test_physical_memory(0x4000));
        let mm = MemoryManager::new(Box::new(phys));
        mm.map(0x1000, FIFOED_VA, 0x2000, PteKind::Pitch);
        for va in (FIFOED_VA..FIFOED_VA + 0x2000).step_by(4) {
            mm.write(va, &word_at(va).to_le_bytes());
        }
        mm
    }

    #[test]
    fn fifoed_bulk_read_matches_per_word_reads() {
        let mm = fifoed_memory();
        let mut scratch = Vec::new();
        for (base_va, count, bulk) in [
            (FIFOED_VA, 0, false),
            (FIFOED_VA + 0x10, 1, true),
            (FIFOED_VA + 0x20, 7, true),
            (FIFOED_VA, 1024, true),
            (FIFOED_VA + 0xFFC, 1, true),
            // Shorter than the read before, so stale scratch bytes would show.
            (FIFOED_VA + 0x1FF0, 4, true),
            // Crossing pages, into unmapped memory, and unmapped altogether.
            (FIFOED_VA + 0xFF8, 4, false),
            (FIFOED_VA + 0x1FF8, 4, false),
            (FIFOED_VA + 0x2000, 3, false),
        ] {
            let mut front = vec![0xAAAA_AAAA];
            scratch.fill(0xCC);
            push_dma_words(&mm, base_va, count, &mut scratch, &mut front);
            assert_eq!(
                scratch.iter().any(|&b| b != 0xCC),
                bulk,
                "va={base_va:#x} count={count}"
            );

            let words: Vec<u32> = (0..count).map(|_| front.pop().unwrap()).collect();
            let expected: Vec<u32> = (0..count as u64)
                .map(|i| base_va + i * 4)
                .map(|va| {
                    if va < FIFOED_VA + 0x2000 {
                        word_at(va)
                    } else {
                        0
                    }
                })
                .collect();
            assert_eq!(words, expected, "va={base_va:#x} count={count}");
            assert_eq!(front, [0xAAAA_AAAA], "words queued before stay below");
        }
    }

    #[test]
    fn macro_consumes_fifoed_words_before_its_parameters() {
        // `ALU0` does `alu0_op` on ZERO, and output slot 0 emits LOAD0 to `mthd`.
        let inst = |end_next: bool, alu0_op: u8, mthd: Option<u16>| -> [i32; 3] {
            let zero = u128::from(reg::ZERO);
            let mut bits = u128::from(end_next)
                | (u128::from(alu0_op) << 10)
                | (zero << 15)
                | (zero << 20)
                | (zero << 25)
                | (zero << 51)
                | (zero << 56)
                | (zero << 61);
            if let Some(mthd) = mthd {
                bits |= (u128::from(mthd) << 30)
                    | (u128::from(out_op::IMM0) << 82)
                    | (u128::from(out_op::LOAD0) << 85);
            }
            [
                (bits >> 64) as u32 as i32,
                (bits >> 32) as u32 as i32,
                bits as u32 as i32,
            ]
        };
        let code = [
            inst(false, alu_op::EXTENDED, None),
            inst(false, alu_op::ADD, Some(0x100)),
            inst(false, alu_op::ADD, Some(0x101)),
            inst(false, alu_op::ADD, Some(0x102)),
            inst(true, alu_op::ADD, Some(0x103)),
            inst(false, alu_op::ADD, None),
        ]
        .concat();

        let mm = fifoed_memory();
        // Within a page, and crossing into the next one.
        for base_va in [FIFOED_VA + 0x40, FIFOED_VA + 0xFF8] {
            let mut shared = Mme2SharedState::new();
            shared.mem_addr_hi = (base_va >> 32) as u32;
            shared.mem_addr_lo = base_va as u32;
            shared.dma_read_fifo_count = 3;
            let mut state = RecordingState::new();
            let mut fifo = VecDeque::new();
            execute_mme2(
                &code,
                0,
                0x55,
                &mut fifo,
                &mut shared,
                &mut state,
                Some(&mm),
                None,
            );
            assert_eq!(
                state.writes,
                vec![
                    (0x0400, word_at(base_va) as i32),
                    (0x0404, word_at(base_va + 4) as i32),
                    (0x0408, word_at(base_va + 8) as i32),
                    (0x040C, 0x55),
                ]
            );
            assert_eq!(shared.dma_read_fifo_count, 0);
        }
    }
}
