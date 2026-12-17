// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host1x GPFIFO command execution -- the GPU->CPU synchronization subset.
//!
//! When a guest submits a GPFIFO (`nvhost-gpu` `SubmitGpfifo`/`SubmitGpfifoEx`),
//! the GPU processes the pushbuffer command stream. Most methods drive the
//! rendering engines (3D/compute/copy), which need the host GPU backend (a
//! separate frontier). But every pushbuffer also carries **host1x** FIFO-class
//! methods -- semaphore releases and syncpoint increments -- that signal work
//! completion back to the CPU. A guest thread then busy-waits on those memory
//! values; until they are executed the wait never completes and the boot stalls.
//!
//! This is a faithful port of the FIFO-class sync subset of C#
//! `Ryujinx.Graphics.Gpu.Engine.GPFifo.GPFifoProcessor` + `GPFifoClass`, localised
//! to the `nvdrv` layer where the GPU-VA -> guest-memory mapping chain
//! (`as_gpu` / `nvmap` / [`GuestMemory`](super::guest_memory::GuestMemory)) lives.
//! The project's dependency inversion keeps the graphics stack out of
//! `ryujinx-horizon`, so the small sync subset is ported here rather than reusing
//! the full `GPFifoProcessor` (which needs the GPU `MemoryManager`). Engine and
//! macro methods are skipped -- deferred to the renderer backend; only the
//! semaphore/syncpoint methods that drive CPU-visible synchronization are decoded.

/// Reinterpret an `i32` pushbuffer word as its `u32` bits (a lossless
/// reinterpretation for bitfield extraction; MSRV-safe, no `as`-cast lint).
const fn to_u32(word: i32) -> u32 {
    u32::from_ne_bytes(word.to_ne_bytes())
}

/// Reinterpret `u32` bits back to an `i32` (the inverse of [`to_u32`]).
const fn to_i32(bits: u32) -> i32 {
    i32::from_ne_bytes(bits.to_ne_bytes())
}

/// A semaphore reduction operation (`Semaphored` register bits 30:27).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionOp {
    /// Minimum of memory and payload.
    Min,
    /// Maximum of memory and payload.
    Max,
    /// Bitwise xor.
    Xor,
    /// Bitwise and.
    And,
    /// Bitwise or.
    Or,
    /// Wrapping add.
    Add,
    /// Saturating increment.
    Inc,
    /// Saturating decrement.
    Dec,
}

/// A GPU->CPU synchronization effect decoded from a pushbuffer.
///
/// The caller applies it against guest memory / the syncpoint set (the host1x
/// parser is pure so it can be unit-tested without a memory backend).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Host1xEffect {
    /// Release: write `payload` to the semaphore at GPU VA `address`. A 16-byte
    /// release additionally writes a zero word at `+4` and the GPU timestamp at
    /// `+8` (mirrors C# `GPFifoClass.Semaphored`).
    SemaphoreRelease {
        /// GPU virtual address of the semaphore.
        address: u64,
        /// Payload value written.
        payload: i32,
        /// Whether the 16-byte (payload + reserved + timestamp) form is used.
        sixteen_bytes: bool,
    },
    /// Reduction: read-modify-write `op(mem, payload)` at the semaphore GPU VA.
    SemaphoreReduction {
        /// GPU virtual address of the semaphore.
        address: u64,
        /// Payload operand.
        payload: i32,
        /// The reduction operation.
        op: ReductionOp,
        /// Whether the operation is unsigned (affects Min/Max).
        unsigned: bool,
        /// Whether the 16-byte form is used.
        sixteen_bytes: bool,
    },
    /// Increment the host syncpoint `id` (a unit of GPU work completion).
    SyncpointIncrement {
        /// Syncpoint id.
        id: u32,
    },
}

/// `SecOp` field of a compressed method word (bits 31:29). Mirrors C#
/// `CompressedMethod.SecOp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SecOp {
    Grp0UseTert,
    IncMethod,
    Grp2UseTert,
    NonIncMethod,
    ImmdDataMethod,
    OneInc,
    Reserved,
    EndPbSegment,
}

impl SecOp {
    const fn from_bits(bits: u32) -> Self {
        match bits & 0x7 {
            0 => Self::Grp0UseTert,
            1 => Self::IncMethod,
            2 => Self::Grp2UseTert,
            3 => Self::NonIncMethod,
            4 => Self::ImmdDataMethod,
            5 => Self::OneInc,
            6 => Self::Reserved,
            _ => Self::EndPbSegment,
        }
    }
}

/// FIFO-class register byte offsets (method-offset * 4) we decode.
mod reg {
    /// Semaphore A: upper 8 bits of the semaphore address.
    pub const SEMAPHORE_A: i32 = 0x10;
    /// Semaphore B: lower 32 bits of the semaphore address.
    pub const SEMAPHORE_B: i32 = 0x14;
    /// Semaphore C: payload.
    pub const SEMAPHORE_C: i32 = 0x18;
    /// Semaphore D: operation/flags (trigger).
    pub const SEMAPHORE_D: i32 = 0x1C;
    /// Syncpoint A: payload (threshold).
    pub const SYNCPOINT_A: i32 = 0x70;
    /// Syncpoint B: operation/index (trigger).
    pub const SYNCPOINT_B: i32 = 0x74;
    /// First engine (non-FIFO-class) *method* offset (in words). FIFO-class
    /// registers occupy method offsets `0..0x60` (byte offsets `0..0x180`), so
    /// the semaphore (byte `0x10..0x1C`) and syncpoint (byte `0x70..0x74`)
    /// registers are all inside it. Mirrors C# `GPFifoProcessor.Send`'s
    /// `offset < 0x60` test (`offset` there is the method/word offset).
    pub const ENGINE_METHOD_START: i32 = 0x60;
}

/// Internal DMA state machine (mirrors C# `GPFifoProcessor.DmaState`).
#[derive(Debug, Default, Clone, Copy)]
struct DmaState {
    method: i32,
    sub_channel: i32,
    method_count: i32,
    non_incrementing: bool,
    increment_once: bool,
}

/// Host1x GPFIFO command processor (sync subset).
///
/// Parses pushbuffer command streams across submissions, accumulating the FIFO
/// class's semaphore/syncpoint registers, and emits the [`Host1xEffect`]s for
/// each semaphore release/reduction and syncpoint increment. Engine and macro
/// methods are parsed (to keep the stream in sync) but not executed.
#[derive(Debug, Default)]
pub struct Host1xProcessor {
    dma: DmaState,
    semaphore_a: i32,
    semaphore_b: i32,
    semaphore_c: i32,
    syncpoint_a: i32,
}

impl Host1xProcessor {
    /// Creates a processor with cleared register state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Processes one pushbuffer's command words, appending the decoded
    /// synchronization effects to `effects`.
    pub fn process(&mut self, words: &[i32], effects: &mut Vec<Host1xEffect>) {
        let mut index = 0;
        while index < words.len() {
            let command = words[index];

            if self.dma.method_count != 0 {
                let is_last = self.dma.method_count <= 1;
                self.send(self.dma.method, command, is_last, effects);

                if !self.dma.non_incrementing {
                    self.dma.method += 1;
                }
                if self.dma.increment_once {
                    self.dma.non_incrementing = true;
                }
                self.dma.method_count -= 1;
            } else {
                let word = to_u32(command);
                let sec_op = SecOp::from_bits(word >> 29);
                let method_address = to_i32(word & 0x1FFF);
                let sub_channel = to_i32((word >> 13) & 0x7);
                let count_or_immd = to_i32((word >> 16) & 0x1FFF);

                match sec_op {
                    SecOp::IncMethod | SecOp::NonIncMethod | SecOp::OneInc => {
                        self.dma.method = method_address;
                        self.dma.sub_channel = sub_channel;
                        self.dma.method_count = count_or_immd;
                        self.dma.increment_once = sec_op == SecOp::OneInc;
                        self.dma.non_incrementing = sec_op == SecOp::NonIncMethod;
                    }
                    SecOp::ImmdDataMethod => {
                        self.dma.sub_channel = sub_channel;
                        self.send(method_address, count_or_immd, true, effects);
                    }
                    // Grp0/Grp2 tertiary ops, Reserved and EndPbSegment carry no
                    // FIFO-class method writes we model.
                    _ => {}
                }
            }

            index += 1;
        }
    }

    /// Dispatches one method write. Only FIFO-class registers (`offset < 0x60`)
    /// are decoded; engine and macro methods are skipped (the renderer frontier).
    fn send(
        &mut self,
        offset: i32,
        argument: i32,
        _is_last: bool,
        effects: &mut Vec<Host1xEffect>,
    ) {
        gpu_method_trace(self.dma.sub_channel, offset, argument);
        if offset >= reg::ENGINE_METHOD_START {
            return;
        }
        match offset * 4 {
            reg::SEMAPHORE_A => self.semaphore_a = argument,
            reg::SEMAPHORE_B => self.semaphore_b = argument,
            reg::SEMAPHORE_C => self.semaphore_c = argument,
            reg::SEMAPHORE_D => {
                if let Some(effect) = self.decode_semaphored(argument) {
                    effects.push(effect);
                }
            }
            reg::SYNCPOINT_A => self.syncpoint_a = argument,
            reg::SYNCPOINT_B => {
                if let Some(effect) = decode_syncpointb(argument) {
                    effects.push(effect);
                }
            }
            _ => {}
        }
    }

    /// The 40-bit semaphore GPU virtual address (mirrors C#
    /// `GPFifoClass.SemaphoreAddress`).
    fn semaphore_address(&self) -> u64 {
        let upper = u64::from(to_u32(self.semaphore_a) & 0xFF);
        let lower = u64::from(to_u32(self.semaphore_b) & 0xFFFF_FFFC);
        (upper << 32) | lower
    }

    /// Decodes a `Semaphored` register write into a semaphore effect.
    fn decode_semaphored(&self, semaphore_d: i32) -> Option<Host1xEffect> {
        let bits = to_u32(semaphore_d);
        let address = self.semaphore_address();
        let payload = self.semaphore_c;
        let sixteen_bytes = (bits >> 24) & 1 == 0;
        match bits & 0x1F {
            // Release.
            2 => Some(Host1xEffect::SemaphoreRelease {
                address,
                payload,
                sixteen_bytes,
            }),
            // Reduction.
            16 => {
                let op = match (bits >> 27) & 0xF {
                    1 => ReductionOp::Max,
                    2 => ReductionOp::Xor,
                    3 => ReductionOp::And,
                    4 => ReductionOp::Or,
                    5 => ReductionOp::Add,
                    6 => ReductionOp::Inc,
                    7 => ReductionOp::Dec,
                    // 0 and any reserved encoding fall back to Min, matching C#.
                    _ => ReductionOp::Min,
                };
                Some(Host1xEffect::SemaphoreReduction {
                    address,
                    payload,
                    op,
                    unsigned: (bits >> 31) & 1 == 1,
                    sixteen_bytes,
                })
            }
            // Acquire / AcqGeq / AcqAnd are GPU-side waits (the GPU blocks until
            // the semaphore reaches a value); with synchronous HLE completion they
            // are already satisfied, so no CPU-visible effect is emitted.
            _ => None,
        }
    }
}

/// Env-gated (`RYUJINX_GPU_METHODS`) trace of every decoded method write
/// (`subchannel`, byte method offset, argument), so the exact engine-class methods
/// a submitted pushbuffer uses -- including the `SetObject` class bindings (method
/// `0x0`) and any engine semaphore/report -- are visible while extending the
/// FIFO-class decoder. Off (zero cost) by default.
fn gpu_method_trace(sub_channel: i32, offset: i32, argument: i32) {
    if std::env::var_os("RYUJINX_GPU_METHODS").is_none() {
        return;
    }
    eprintln!(
        "[gpu-method] sub={sub_channel} method={:#06x} arg={:#x}",
        offset * 4,
        to_u32(argument),
    );
}

/// Decodes a `Syncpointb` register write into a syncpoint effect (mirrors C#
/// `GPFifoClass.SyncpointbAction`). Only `Incr` advances a CPU-visible value;
/// `Wait` is a GPU-side wait, already satisfied under synchronous completion.
fn decode_syncpointb(syncpoint_b: i32) -> Option<Host1xEffect> {
    let bits = to_u32(syncpoint_b);
    let incr = bits & 1 == 1;
    let id = (bits >> 8) & 0xFFF;
    incr.then_some(Host1xEffect::SyncpointIncrement { id })
}

#[cfg(test)]
mod tests {
    use super::{Host1xEffect, Host1xProcessor, ReductionOp, to_i32, to_u32};

    /// Build a compressed method word for `sec_op` (bits 31:29).
    fn method_word(sec_op: u32, sub_channel: i32, method: i32, count: i32) -> i32 {
        to_i32(
            (to_u32(method) & 0x1FFF)
                | ((to_u32(sub_channel) & 0x7) << 13)
                | ((to_u32(count) & 0x1FFF) << 16)
                | (sec_op << 29),
        )
    }

    /// Build an `IncMethod` compressed word.
    fn inc_method(sub_channel: i32, method: i32, count: i32) -> i32 {
        method_word(1, sub_channel, method, count)
    }

    /// Build a `NonIncMethod` compressed word.
    fn non_inc_method(sub_channel: i32, method: i32, count: i32) -> i32 {
        method_word(3, sub_channel, method, count)
    }

    /// Build an `ImmdDataMethod` compressed word.
    fn immd(sub_channel: i32, method: i32, immd: i32) -> i32 {
        method_word(4, sub_channel, method, immd)
    }

    fn run(words: &[i32]) -> Vec<Host1xEffect> {
        let mut proc = Host1xProcessor::new();
        let mut effects = Vec::new();
        proc.process(words, &mut effects);
        effects
    }

    #[test]
    fn semaphore_release_decodes_address_and_payload() {
        // SemaphoreA=0x42 (offset 0x10/4=4), B=0x1000 (5), C=0xDEAD (6),
        // D=Release|FourBytes (7). Methods 4..=7 inc from a single IncMethod.
        let words = vec![
            inc_method(0, 4, 4),
            0x42,          // semaphore_a
            0x1000,        // semaphore_b
            0xDEAD,        // semaphore_c (payload)
            2 | (1 << 24), // semaphore_d: Release, FourBytes
        ];
        assert_eq!(
            run(&words),
            vec![Host1xEffect::SemaphoreRelease {
                address: (0x42u64 << 32) | 0x1000,
                payload: 0xDEAD,
                sixteen_bytes: false,
            }]
        );
    }

    #[test]
    fn semaphore_release_sixteen_bytes_flagged() {
        let words = vec![inc_method(0, 4, 4), 0, 0x2000, 7, 2];
        assert_eq!(
            run(&words),
            vec![Host1xEffect::SemaphoreRelease {
                address: 0x2000,
                payload: 7,
                sixteen_bytes: true,
            }]
        );
    }

    #[test]
    fn semaphore_reduction_add_decodes_op() {
        let words = vec![
            inc_method(0, 4, 4),
            0,
            0x3000,
            5,
            16 | (1 << 24) | (5 << 27), // Reduction, FourBytes, Add
        ];
        assert_eq!(
            run(&words),
            vec![Host1xEffect::SemaphoreReduction {
                address: 0x3000,
                payload: 5,
                op: ReductionOp::Add,
                unsigned: false,
                sixteen_bytes: false,
            }]
        );
    }

    #[test]
    fn syncpoint_increment_decodes_id() {
        // SyncpointB at byte 0x74 = method offset 0x1D. bit0=1 (Incr), id=7<<8.
        let words = vec![inc_method(0, 0x1D, 1), 1 | (7 << 8)];
        assert_eq!(
            run(&words),
            vec![Host1xEffect::SyncpointIncrement { id: 7 }]
        );
    }

    #[test]
    fn syncpoint_wait_emits_nothing() {
        // bit0=0 => Wait, no CPU-visible effect.
        let words = vec![inc_method(0, 0x1D, 1), 5 << 8];
        assert_eq!(run(&words), vec![]);
    }

    #[test]
    fn engine_methods_are_skipped() {
        // A 3D-class state write (offset 0x200, >= 0x60/4) emits no sync effect.
        let words = vec![inc_method(0, 0x200, 2), 0x1234, 0x5678];
        assert_eq!(run(&words), vec![]);
    }

    #[test]
    fn immd_engine_method_skipped_but_keeps_stream_aligned() {
        // An immediate engine write, then a real semaphore release after it.
        let words = vec![
            immd(0, 0x100, 9), // engine immediate -> skipped
            inc_method(0, 4, 4),
            0,
            0x4000,
            0x11,
            2 | (1 << 24),
        ];
        assert_eq!(
            run(&words),
            vec![Host1xEffect::SemaphoreRelease {
                address: 0x4000,
                payload: 0x11,
                sixteen_bytes: false,
            }]
        );
    }

    #[test]
    fn non_incrementing_block_then_semaphore() {
        // NonInc engine block (same offset), then a separate semaphore release --
        // exercises the method-count state machine across a real-shaped stream.
        let words = vec![
            non_inc_method(2, 0x6D, 3), // load-inline-data-like, engine -> skipped
            1,
            2,
            3,
            inc_method(0, 4, 4),
            0,
            0x5000,
            0x22,
            2 | (1 << 24),
        ];
        assert_eq!(
            run(&words),
            vec![Host1xEffect::SemaphoreRelease {
                address: 0x5000,
                payload: 0x22,
                sixteen_bytes: false,
            }]
        );
    }

    #[test]
    fn register_state_persists_across_process_calls() {
        // Address/payload set in one pushbuffer, triggered in the next (the GPU
        // FIFO registers are sticky across submissions).
        let mut proc = Host1xProcessor::new();
        let mut effects = Vec::new();
        proc.process(&[inc_method(0, 4, 3), 0, 0x6000, 0x33], &mut effects);
        assert_eq!(effects, [] as [Host1xEffect; 0]);
        proc.process(&[inc_method(0, 7, 1), 2 | (1 << 24)], &mut effects);
        assert_eq!(
            effects,
            vec![Host1xEffect::SemaphoreRelease {
                address: 0x6000,
                payload: 0x33,
                sixteen_bytes: false,
            }]
        );
    }
}
