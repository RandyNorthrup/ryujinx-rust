// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Pre-decoded Maxwell `MMEv1` macros.
//!
//! [`MacroCompiled::compile`] decodes a macro once into basic blocks of `Op`s.
//! The one-instruction delay slot of branches and exits only decides which
//! instruction runs next, so it is resolved while decoding: the machine state it
//! depends on is part of the identity of a block (see `Flow`), and neither the
//! prefetched instruction nor the exit flags exist at run time.
//!
//! Decoding also tracks constants within a block. Most macros set the method
//! address from an immediate, which turns their sends into writes to a fixed
//! register (`Op::SendAt`), and those into the superinstructions
//! `Op::FetchAndSendRun` and `Op::SetUboSelectorAndBind`.
//!
//! [`MacroCompiled::execute`] interprets the result. `macro_jit` translates the same
//! blocks to native code.

use std::collections::{HashMap, VecDeque};

use ryujinx_graphics_device::IDeviceState;

use super::FifoWord;

/// Number of instructions after which a macro that does not end is stopped.
///
/// The interpreter counts single instructions. Compiled macros count blocks as a
/// whole, so they may stop up to one block away from where the interpreter does.
pub(super) const MAX_STEPS: u32 = 1_000_000;

/// Number of blocks and of decoded instructions after which a macro is left to the
/// interpreter. Real macros stay far below; code that was never loaded does not.
const MAX_BLOCKS: usize = 512;
const MAX_DECODED: usize = 8192;

/// Register that holds values the macro uses once, without assigning them to one of
/// its own registers.
const TMP: u8 = 8;
/// Last one of the registers after [`TMP`] that serve to keep several such values at
/// once, which takes one for each operand of [`Op::SetUboSelectorAndBind`].
pub(super) const TMP_LAST: u8 = TMP + 4;
/// Size of the register file: `R0` (always zero) to [`TMP_LAST`], rounded up so that
/// masking an index is enough to keep it in bounds.
pub(super) const REG_COUNT: usize = 16;

/// Uniform buffer selector registers (`SET_CONSTANT_BUFFER_SELECTOR_A..C`).
pub(super) const UBO_SELECTOR: [i32; 3] = [0x2380, 0x2384, 0x2388];
/// Uniform buffer bind registers of the five graphics stages.
const UBO_BIND_START: i32 = 0x2410;
const UBO_BIND_END: i32 = 0x2490;
const UBO_BIND_STRIDE: i32 = 0x20;

/// Register liveness masks: bit `n` is register `n`.
const LIVE_CARRY: u16 = 1 << 13;
const LIVE_METHOD: u16 = 1 << 14;

/// Drops the first `consumed` arguments, which is almost always all of them.
pub(super) fn consume_arguments(fifo: &mut VecDeque<FifoWord>, consumed: usize) {
    if consumed >= fifo.len() {
        fifo.clear();
    } else {
        fifo.drain(..consumed);
    }
}

/// The value `registers[reg] + imm`. Register zero makes it a constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Operand {
    pub reg: u8,
    pub imm: i32,
}

impl Operand {
    const fn constant(imm: i32) -> Self {
        Self { reg: 0, imm }
    }

    const fn register(reg: u8) -> Self {
        Self { reg, imm: 0 }
    }

    const fn as_constant(self) -> Option<i32> {
        if self.reg == 0 { Some(self.imm) } else { None }
    }

    const fn mask(self) -> u16 {
        reg_mask(self.reg)
    }

    #[inline]
    const fn get(self, regs: &[i32; REG_COUNT]) -> i32 {
        regs[self.reg as usize & (REG_COUNT - 1)].wrapping_add(self.imm)
    }
}

const fn reg_mask(reg: u8) -> u16 {
    if reg == 0 { 0 } else { 1 << reg }
}

/// Register-to-register operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AluOp {
    Add,
    AddWithCarry,
    Subtract,
    SubtractWithBorrow,
    Xor,
    Or,
    And,
    AndNot,
    NotAnd,
}

impl AluOp {
    const fn decode(raw: u32) -> Option<Self> {
        Some(match raw {
            0 => Self::Add,
            1 => Self::AddWithCarry,
            2 => Self::Subtract,
            3 => Self::SubtractWithBorrow,
            8 => Self::Xor,
            9 => Self::Or,
            10 => Self::And,
            11 => Self::AndNot,
            12 => Self::NotAnd,
            _ => return None,
        })
    }

    /// Whether the operation sets the carry flag.
    pub const fn sets_carry(self) -> bool {
        matches!(
            self,
            Self::Add | Self::AddWithCarry | Self::Subtract | Self::SubtractWithBorrow
        )
    }

    /// Whether the operation depends on the carry flag.
    pub const fn uses_carry(self) -> bool {
        matches!(self, Self::AddWithCarry | Self::SubtractWithBorrow)
    }

    #[inline]
    const fn eval(self, a: i32, b: i32, carry: &mut bool) -> i32 {
        match self {
            Self::Add => {
                let (sum, overflow) = (a as u32).overflowing_add(b as u32);
                *carry = overflow;
                sum as i32
            }
            Self::AddWithCarry => {
                let sum = a as u32 as u64 + b as u32 as u64 + *carry as u64;
                *carry = sum > u32::MAX as u64;
                sum as i32
            }
            Self::Subtract => {
                let (difference, borrow) = (a as u32).overflowing_sub(b as u32);
                *carry = !borrow;
                difference as i32
            }
            Self::SubtractWithBorrow => {
                let difference = (a as u32 as u64)
                    .wrapping_sub(b as u32 as u64)
                    .wrapping_sub(!*carry as u64);
                *carry = difference <= u32::MAX as u64;
                difference as i32
            }
            Self::Xor => a ^ b,
            Self::Or => a | b,
            Self::And => a & b,
            Self::AndNot => a & !b,
            Self::NotAnd => !(a & b),
        }
    }
}

/// One step of a decoded macro. Never writes register zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Op {
    /// `dst = val`
    Move { dst: u8, val: Operand },
    /// `dst = a op b`
    Alu { op: AluOp, dst: u8, a: u8, b: u8 },
    /// `dst = a` with the bits of `mask << dst_bit` taken from `b >> src_bit`
    BitfieldReplace {
        dst: u8,
        a: u8,
        b: u8,
        src_bit: u8,
        dst_bit: u8,
        mask: i32,
    },
    /// `dst = ((b >> a) & mask) << dst_bit`
    BitfieldExtractLslImm {
        dst: u8,
        a: u8,
        b: u8,
        dst_bit: u8,
        mask: i32,
    },
    /// `dst = ((b >> src_bit) & mask) << a`
    BitfieldExtractLslReg {
        dst: u8,
        a: u8,
        b: u8,
        src_bit: u8,
        mask: i32,
    },
    /// `dst` = the register of method `method`
    Read { dst: u8, method: Operand },
    /// `dst` = the next argument
    Fetch { dst: u8 },
    /// Unpacks the method address and increment from `val`.
    SetMethod { val: Operand },
    /// Sets the method address and increment.
    SetMethodState { addr: i32, incr: i32 },
    /// Writes `val` to the current method and increments its address.
    Send { val: Operand },
    /// Writes `val` to a register known in advance.
    SendAt { byte_off: i32, val: Operand },
    /// Writes the next `count` arguments to registers `byte_incr` bytes apart.
    FetchAndSendRun {
        base_byte_off: i32,
        byte_incr: i32,
        count: u16,
    },
    /// Performs the writes of entry `index` of [`MacroCompiled::ubo_binds`].
    SetUboSelectorAndBind { index: u16 },
}

const _: () = assert!(size_of::<Op>() <= 16);

impl Op {
    /// Registers and flags the operation reads.
    fn uses(&self, ubo_binds: &[UboBind]) -> u16 {
        match *self {
            Self::Move { val, .. } | Self::SetMethod { val } | Self::SendAt { val, .. } => {
                val.mask()
            }
            Self::Alu { op, a, b, .. } => {
                reg_mask(a) | reg_mask(b) | if op.uses_carry() { LIVE_CARRY } else { 0 }
            }
            Self::BitfieldReplace { a, b, .. }
            | Self::BitfieldExtractLslImm { a, b, .. }
            | Self::BitfieldExtractLslReg { a, b, .. } => reg_mask(a) | reg_mask(b),
            Self::Read { method, .. } => method.mask(),
            Self::Send { val } => val.mask() | LIVE_METHOD,
            Self::Fetch { .. } | Self::SetMethodState { .. } | Self::FetchAndSendRun { .. } => 0,
            Self::SetUboSelectorAndBind { index } => ubo_binds[index as usize].uses(),
        }
    }

    /// Registers and flags the operation overwrites.
    fn defs(&self, ubo_binds: &[UboBind]) -> u16 {
        match *self {
            Self::Alu { op, dst, .. } => {
                reg_mask(dst) | if op.sets_carry() { LIVE_CARRY } else { 0 }
            }
            Self::Move { dst, .. }
            | Self::BitfieldReplace { dst, .. }
            | Self::BitfieldExtractLslImm { dst, .. }
            | Self::BitfieldExtractLslReg { dst, .. }
            | Self::Read { dst, .. }
            | Self::Fetch { dst } => reg_mask(dst),
            Self::SetMethod { .. } | Self::SetMethodState { .. } | Self::Send { .. } => LIVE_METHOD,
            Self::SendAt { .. } | Self::FetchAndSendRun { .. } => 0,
            Self::SetUboSelectorAndBind { index } => {
                if matches!(ubo_binds[index as usize].bind, StageBind::Dynamic { .. }) {
                    LIVE_METHOD
                } else {
                    0
                }
            }
        }
    }

    /// The operation with its result in another register.
    const fn with_dst(mut self, new: u8) -> Self {
        match &mut self {
            Self::Move { dst, .. }
            | Self::Alu { dst, .. }
            | Self::BitfieldReplace { dst, .. }
            | Self::BitfieldExtractLslImm { dst, .. }
            | Self::BitfieldExtractLslReg { dst, .. }
            | Self::Read { dst, .. }
            | Self::Fetch { dst } => *dst = new,
            _ => {}
        }
        self
    }

    /// Whether the operation only computes registers from registers.
    const fn is_pure(&self) -> bool {
        matches!(
            self,
            Self::Move { .. }
                | Self::Alu { .. }
                | Self::BitfieldReplace { .. }
                | Self::BitfieldExtractLslImm { .. }
                | Self::BitfieldExtractLslReg { .. }
        )
    }

    /// Whether the operation can go if nothing uses what it defines.
    const fn is_removable(&self) -> bool {
        self.is_pure()
            || matches!(
                self,
                Self::Read { .. } | Self::SetMethod { .. } | Self::SetMethodState { .. }
            )
    }

    /// Whether the operation writes to the device.
    const fn is_write(&self) -> bool {
        matches!(
            self,
            Self::Send { .. }
                | Self::SendAt { .. }
                | Self::FetchAndSendRun { .. }
                | Self::SetUboSelectorAndBind { .. }
        )
    }
}

/// Selection of a uniform buffer, usually followed by binding it to a stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct UboBind {
    /// Size, high and low half of the address.
    pub selector: [Operand; 3],
    pub bind: StageBind,
}

/// How [`UboBind`] addresses the stage it binds the buffer to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StageBind {
    /// The buffer is only selected.
    None,
    /// The stage is known in advance.
    At { byte_off: i32, val: Operand },
    /// The stage depends on the arguments: [`Op::SetMethod`] and [`Op::Send`].
    Dynamic { method: Operand, val: Operand },
}

impl UboBind {
    const fn uses(&self) -> u16 {
        let selector = self.selector[0].mask() | self.selector[1].mask() | self.selector[2].mask();
        selector
            | match self.bind {
                StageBind::None => 0,
                StageBind::At { val, .. } => val.mask(),
                StageBind::Dynamic { method, val } => method.mask() | val.mask(),
            }
    }
}

/// What a block does after its operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Terminator {
    /// The macro is over.
    Exit,
    /// Continues with a block.
    Jump(usize),
    /// Continues with `taken` if `reg` is zero, or not zero if `on_not_zero`.
    Branch {
        reg: u8,
        on_not_zero: bool,
        taken: usize,
        fallthrough: usize,
    },
    /// Fused [`Op::Read`], comparison and [`Self::Branch`] where one of the sides
    /// ends the macro. NVN uses this to skip binding what is already bound.
    ///
    /// `value` = the register of `method`, `difference = value - other` (or
    /// `value ^ other` if `is_xor`), whose being zero decides the branch.
    ReadScratchCompareExit {
        method: Operand,
        value: u8,
        other: u8,
        difference: u8,
        kind: CompareKind,
        on_not_zero: bool,
        taken: usize,
        fallthrough: usize,
    },
}

/// Operation behind the comparison of [`Terminator::ReadScratchCompareExit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CompareKind {
    Xor,
    /// `value - other`
    Subtract,
    /// `other - value`
    SubtractReversed,
}

impl Terminator {
    const fn uses(&self) -> u16 {
        match *self {
            Self::Exit | Self::Jump(_) => 0,
            Self::Branch { reg, .. } => reg_mask(reg),
            Self::ReadScratchCompareExit { method, other, .. } => method.mask() | reg_mask(other),
        }
    }

    const fn successors(&self) -> [Option<usize>; 2] {
        match *self {
            Self::Exit => [None, None],
            Self::Jump(target) => [Some(target), None],
            Self::Branch {
                taken, fallthrough, ..
            }
            | Self::ReadScratchCompareExit {
                taken, fallthrough, ..
            } => [Some(taken), Some(fallthrough)],
        }
    }
}

/// Basic block of a decoded macro.
#[derive(Debug, Clone)]
pub(super) struct Block {
    /// First and one past the last operation in [`MacroCompiled::ops`].
    pub start: usize,
    pub end: usize,
    /// Number of macro instructions this stands for.
    pub steps: u32,
    pub terminator: Terminator,
}

/// Decoded macro.
#[derive(Debug, Clone)]
pub struct MacroCompiled {
    /// The operations of all blocks.
    pub(super) ops: Vec<Op>,
    /// Operands of [`Op::SetUboSelectorAndBind`], which would not fit in an [`Op`].
    pub(super) ubo_binds: Vec<UboBind>,
    /// The blocks. The macro starts with the first one.
    pub(super) blocks: Vec<Block>,
    /// The code this was decoded from, up to the last instruction that can run.
    source: Box<[i32]>,
}

impl MacroCompiled {
    /// Decodes the macro that `code` starts with.
    ///
    /// Returns `None` if this does not look like a macro, as there is no end to it.
    #[must_use]
    pub fn compile(code: &[i32]) -> Option<Self> {
        let mut decoder = Decoder::new(code);
        decoder.decode()?;
        Some(decoder.finish())
    }

    /// Number of code words up to the last instruction that can run.
    #[must_use]
    pub const fn code_len(&self) -> usize {
        self.source.len()
    }

    /// Whether decoding `code` would give this again.
    #[must_use]
    pub fn matches(&self, code: &[i32]) -> bool {
        code.get(..self.source.len()) == Some(&*self.source)
    }

    /// Runs the macro, removing the arguments it fetched from `fifo`.
    pub fn execute<S: IDeviceState>(
        &self,
        fifo: &mut VecDeque<FifoWord>,
        state: &mut S,
        arg0: i32,
    ) {
        let consumed = self.run(&*fifo.make_contiguous(), state, arg0);
        consume_arguments(fifo, consumed);
    }

    /// Runs the macro directly over a contiguous slice of command-buffer words,
    /// returning how many arguments it tried to fetch.
    pub fn execute_slice<S: IDeviceState>(&self, args: &[i32], state: &mut S, arg0: i32) -> usize {
        self.run(args, state, arg0)
    }

    /// Runs the macro and returns how many arguments it tried to fetch.
    fn run<S: IDeviceState, A: ArgWords>(&self, args: A, state: &mut S, arg0: i32) -> usize {
        const MASK: usize = REG_COUNT - 1;

        let mut regs = [0i32; REG_COUNT];
        regs[1] = arg0;
        let mut method_addr = 0i32;
        let mut method_incr = 0i32;
        let mut carry = false;
        let mut next_arg = 0usize;
        let mut steps = 0u32;
        let mut block = &self.blocks[0];

        macro_rules! set {
            ($dst:expr, $value:expr) => {
                regs[$dst as usize & MASK] = $value
            };
        }
        macro_rules! get {
            ($src:expr) => {
                regs[$src as usize & MASK]
            };
        }

        loop {
            for op in &self.ops[block.start..block.end] {
                match *op {
                    Op::Move { dst, val } => set!(dst, val.get(&regs)),
                    Op::Alu { op, dst, a, b } => {
                        set!(dst, op.eval(get!(a), get!(b), &mut carry));
                    }
                    Op::BitfieldReplace {
                        dst,
                        a,
                        b,
                        src_bit,
                        dst_bit,
                        mask,
                    } => {
                        set!(
                            dst,
                            bitfield_replace(get!(a), get!(b), src_bit, dst_bit, mask)
                        );
                    }
                    Op::BitfieldExtractLslImm {
                        dst,
                        a,
                        b,
                        dst_bit,
                        mask,
                    } => {
                        set!(
                            dst,
                            bitfield_extract(get!(b), get!(a), i32::from(dst_bit), mask)
                        );
                    }
                    Op::BitfieldExtractLslReg {
                        dst,
                        a,
                        b,
                        src_bit,
                        mask,
                    } => {
                        set!(
                            dst,
                            bitfield_extract(get!(b), i32::from(src_bit), get!(a), mask)
                        );
                    }
                    Op::Read { dst, method } => {
                        set!(dst, state.read(method.get(&regs).wrapping_mul(4)));
                    }
                    Op::Fetch { dst } => {
                        set!(dst, args.get_word(next_arg));
                        next_arg += 1;
                    }
                    Op::SetMethod { val } => {
                        (method_addr, method_incr) = unpack_method(val.get(&regs));
                    }
                    Op::SetMethodState { addr, incr } => {
                        method_addr = addr;
                        method_incr = incr;
                    }
                    Op::Send { val } => {
                        state.write(method_addr.wrapping_mul(4), val.get(&regs));
                        method_addr = method_addr.wrapping_add(method_incr);
                    }
                    Op::SendAt { byte_off, val } => state.write(byte_off, val.get(&regs)),
                    Op::FetchAndSendRun {
                        base_byte_off,
                        byte_incr,
                        count,
                    } => {
                        args.send_run(
                            state,
                            next_arg,
                            base_byte_off,
                            byte_incr,
                            usize::from(count),
                        );
                        next_arg += usize::from(count);
                    }
                    Op::SetUboSelectorAndBind { index } => {
                        let ubo = &self.ubo_binds[usize::from(index)];
                        for (byte_off, val) in UBO_SELECTOR.into_iter().zip(ubo.selector) {
                            state.write(byte_off, val.get(&regs));
                        }
                        match ubo.bind {
                            StageBind::None => {}
                            StageBind::At { byte_off, val } => {
                                state.write(byte_off, val.get(&regs));
                            }
                            StageBind::Dynamic { method, val } => {
                                (method_addr, method_incr) = unpack_method(method.get(&regs));
                                state.write(method_addr.wrapping_mul(4), val.get(&regs));
                                method_addr = method_addr.wrapping_add(method_incr);
                            }
                        }
                    }
                }
            }

            steps += block.steps;
            let next = match block.terminator {
                Terminator::Exit => break,
                Terminator::Jump(target) => target,
                Terminator::Branch {
                    reg,
                    on_not_zero,
                    taken,
                    fallthrough,
                } => {
                    if (get!(reg) != 0) == on_not_zero {
                        taken
                    } else {
                        fallthrough
                    }
                }
                Terminator::ReadScratchCompareExit {
                    method,
                    value,
                    other,
                    difference,
                    kind,
                    on_not_zero,
                    taken,
                    fallthrough,
                } => {
                    let read = state.read(method.get(&regs).wrapping_mul(4));
                    let compared = get!(other);
                    let result = match kind {
                        CompareKind::Xor => read ^ compared,
                        CompareKind::Subtract => read.wrapping_sub(compared),
                        CompareKind::SubtractReversed => compared.wrapping_sub(read),
                    };
                    set!(value, read);
                    set!(difference, result);
                    if (result != 0) == on_not_zero {
                        taken
                    } else {
                        fallthrough
                    }
                }
            };
            if steps >= MAX_STEPS {
                break;
            }
            block = &self.blocks[next];
        }
        next_arg
    }
}

/// Contiguous macro argument view, avoiding `FifoWord` copies on complete
/// command-buffer calls.
trait ArgWords: Copy {
    fn get_word(self, index: usize) -> i32;
    fn send_run<S: IDeviceState>(
        self,
        state: &mut S,
        first: usize,
        base_byte_off: i32,
        byte_incr: i32,
        count: usize,
    );
}

impl ArgWords for &[FifoWord] {
    #[inline]
    fn get_word(self, index: usize) -> i32 {
        self.get(index).map_or(0, |arg| arg.word)
    }

    #[inline]
    fn send_run<S: IDeviceState>(
        self,
        state: &mut S,
        first: usize,
        base_byte_off: i32,
        byte_incr: i32,
        count: usize,
    ) {
        let mut byte_off = base_byte_off;
        let available = self.get(first..).unwrap_or(&[]);
        for arg in available.iter().take(count) {
            state.write(byte_off, arg.word);
            byte_off = byte_off.wrapping_add(byte_incr);
        }
        for _ in available.len()..count {
            state.write(byte_off, 0);
            byte_off = byte_off.wrapping_add(byte_incr);
        }
    }
}

impl ArgWords for &[i32] {
    #[inline]
    fn get_word(self, index: usize) -> i32 {
        self.get(index).copied().unwrap_or(0)
    }

    #[inline]
    fn send_run<S: IDeviceState>(
        self,
        state: &mut S,
        first: usize,
        base_byte_off: i32,
        byte_incr: i32,
        count: usize,
    ) {
        send_word_arguments(state, self, first, base_byte_off, byte_incr, count);
    }
}

/// Writes `count` raw word arguments, starting with the one at `first`, to
/// registers `byte_incr` bytes apart. Missing arguments are zero.
#[inline]
pub(super) fn send_word_arguments<S: IDeviceState>(
    state: &mut S,
    args: &[i32],
    first: usize,
    base_byte_off: i32,
    byte_incr: i32,
    count: usize,
) {
    let mut byte_off = base_byte_off;
    let available = args.get(first..).unwrap_or(&[]);
    for &word in available.iter().take(count) {
        state.write(byte_off, word);
        byte_off = byte_off.wrapping_add(byte_incr);
    }
    for _ in available.len()..count {
        state.write(byte_off, 0);
        byte_off = byte_off.wrapping_add(byte_incr);
    }
}

/// Splits a packed method into its address and increment.
#[inline]
const fn unpack_method(packed: i32) -> (i32, i32) {
    (packed & 0xfff, (packed >> 12) & 0x3f)
}

#[inline]
const fn bitfield_replace(a: i32, b: i32, src_bit: u8, dst_bit: u8, mask: i32) -> i32 {
    let field = (b as u32).wrapping_shr(src_bit as u32) as i32 & mask;
    (a & !mask.wrapping_shl(dst_bit as u32)) | field.wrapping_shl(dst_bit as u32)
}

#[inline]
const fn bitfield_extract(b: i32, right: i32, left: i32, mask: i32) -> i32 {
    ((b as u32).wrapping_shr(right as u32) as i32 & mask).wrapping_shl(left as u32)
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

/// Everything apart from registers that decides how the macro goes on: a macro in
/// the same `Flow` runs the same instructions from there, as far as registers allow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Flow {
    /// Address of the instruction to run. The hardware fetched it already.
    op: usize,
    /// Address of the instruction fetched while that one runs. Unless in the delay
    /// slot of a branch, this is the one after it.
    fetch: usize,
    /// Whether the exit flag of the instruction has no effect, as in the delay slot
    /// of a branch.
    ignore_exit: bool,
    /// Whether this is the delay slot of an exit, so nothing comes after it.
    exiting: bool,
}

impl Flow {
    const fn at(address: usize) -> Self {
        Self {
            op: address,
            fetch: address + 1,
            ignore_exit: false,
            exiting: false,
        }
    }
}

/// Block while it is decoded and optimized.
#[derive(Debug)]
struct DecodedBlock {
    ops: Vec<Op>,
    steps: u32,
    terminator: Terminator,
}

/// What is known about the registers at some point of a block.
struct Known {
    /// Values of the registers that are constant.
    regs: [Option<i32>; TMP as usize + 1],
    /// Method address and increment, if constant.
    method: Option<(i32, i32)>,
    /// Whether `method` was not written back to the machine state yet.
    method_pending: bool,
}

impl Known {
    /// At the start of the macro.
    const fn entry() -> Self {
        let mut regs = [Some(0); TMP as usize + 1];
        regs[1] = None;
        Self {
            regs,
            method: Some((0, 0)),
            method_pending: false,
        }
    }

    /// At the start of any other block.
    const fn nothing() -> Self {
        let mut regs = [None; TMP as usize + 1];
        regs[0] = Some(0);
        Self {
            regs,
            method: None,
            method_pending: false,
        }
    }

    const fn operand(&self, reg: u8) -> Operand {
        match self.regs[reg as usize] {
            Some(value) => Operand::constant(value),
            None => Operand::register(reg),
        }
    }
}

struct Decoder<'a> {
    code: &'a [i32],
    blocks: Vec<Option<DecodedBlock>>,
    /// Blocks by what they start with.
    leaders: HashMap<Flow, usize>,
    /// Blocks that were referred to but not decoded yet.
    queue: Vec<(usize, Flow)>,
    /// Block that only ends the macro, if there is one.
    exit_block: Option<usize>,
    decoded: usize,
    /// One past the last instruction decoded.
    source_end: usize,
    ubo_binds: Vec<UboBind>,
}

impl<'a> Decoder<'a> {
    fn new(code: &'a [i32]) -> Self {
        Self {
            code,
            blocks: Vec::new(),
            leaders: HashMap::new(),
            queue: Vec::new(),
            exit_block: None,
            decoded: 0,
            source_end: 0,
            ubo_binds: Vec::new(),
        }
    }

    /// Decodes everything reachable. `None` if that is too much.
    fn decode(&mut self) -> Option<()> {
        // The entry is not in `leaders`, so a branch back to it gets a block that
        // does not assume the initial register values.
        self.blocks.push(None);
        let entry = self.decode_block(Flow::at(0), Known::entry())?;
        self.blocks[0] = Some(entry);
        while let Some((index, flow)) = self.queue.pop() {
            let block = self.decode_block(flow, Known::nothing())?;
            self.blocks[index] = Some(block);
        }
        Some(())
    }

    /// Index of the block starting with `flow`, or of one that ends the macro.
    fn block_index(&mut self, flow: Option<Flow>) -> Option<usize> {
        let Some(flow) = flow.filter(|flow| flow.fetch < self.code.len()) else {
            if let Some(index) = self.exit_block {
                return Some(index);
            }
            let index = self.blocks.len();
            self.blocks.push(Some(DecodedBlock {
                ops: Vec::new(),
                steps: 0,
                terminator: Terminator::Exit,
            }));
            self.exit_block = Some(index);
            return Some(index);
        };
        if let Some(&index) = self.leaders.get(&flow) {
            return Some(index);
        }
        if self.blocks.len() >= MAX_BLOCKS {
            return None;
        }
        let index = self.blocks.len();
        self.blocks.push(None);
        self.leaders.insert(flow, index);
        self.queue.push((index, flow));
        Some(index)
    }

    fn decode_block(&mut self, start: Flow, mut known: Known) -> Option<DecodedBlock> {
        let mut ops = Vec::new();
        let mut steps = 0u32;
        let mut flow = start;

        let terminator = loop {
            if flow.fetch >= self.code.len() {
                break Terminator::Exit;
            }
            if self.decoded >= MAX_DECODED {
                return None;
            }
            self.decoded += 1;
            self.source_end = self.source_end.max(flow.op + 1);
            steps += 1;

            let word = self.code[flow.op];
            let next = Flow {
                op: flow.fetch,
                fetch: flow.fetch + 1,
                ignore_exit: false,
                exiting: (word & 0x80) != 0 && !flow.ignore_exit,
            };

            if (word & 7) != 7 {
                lower_instruction(word, &mut known, &mut ops);
                if flow.exiting {
                    break Terminator::Exit;
                }
                flow = next;
                continue;
            }

            let target = usize::try_from(flow.fetch as i64 - 1 + i64::from(word >> 14)).ok();
            let taken = target
                .filter(|&target| target < self.code.len() && !flow.exiting)
                .map(|target| {
                    if (word & 0x20) != 0 {
                        Flow {
                            ignore_exit: flow.ignore_exit,
                            ..Flow::at(target)
                        }
                    } else {
                        Flow {
                            op: flow.fetch,
                            fetch: target,
                            ignore_exit: true,
                            exiting: false,
                        }
                    }
                });
            let fallthrough = (!flow.exiting).then_some(next);

            let reg = ((word >> 11) & 7) as u8;
            let on_not_zero = (word & 0x10) != 0;
            if let Some(value) = known.regs[usize::from(reg)] {
                let next = if (value != 0) == on_not_zero {
                    taken
                } else {
                    fallthrough
                };
                let Some(next) = next else {
                    break Terminator::Exit;
                };
                if next.fetch > flow.fetch {
                    flow = next;
                    continue;
                }
                flush_method(&mut known, &mut ops);
                break Terminator::Jump(self.block_index(Some(next))?);
            }

            flush_method(&mut known, &mut ops);
            break Terminator::Branch {
                reg,
                on_not_zero,
                taken: self.block_index(taken)?,
                fallthrough: self.block_index(fallthrough)?,
            };
        };

        Some(DecodedBlock {
            ops,
            steps,
            terminator,
        })
    }

    /// Optimizes the decoded blocks and puts them together.
    fn finish(mut self) -> MacroCompiled {
        let mut decoded: Vec<DecodedBlock> = self.blocks.drain(..).flatten().collect();
        let live_out = live_out(&decoded);

        for (block, &live_out) in decoded.iter_mut().zip(&live_out) {
            remove_dead_ops(block, live_out);
            fuse_argument_runs(&mut block.ops, live_out | block.terminator.uses());
            fuse_ubo_binds(&mut block.ops, &mut self.ubo_binds);
        }
        let ends_macro: Vec<bool> = decoded
            .iter()
            .map(|block| {
                block.terminator == Terminator::Exit && !block.ops.iter().any(Op::is_write)
            })
            .collect();
        for (block, &live_out) in decoded.iter_mut().zip(&live_out) {
            fuse_compare_exit(block, live_out, &ends_macro, &self.ubo_binds);
        }

        let mut ops = Vec::new();
        let blocks = decoded
            .into_iter()
            .map(|block| {
                let start = ops.len();
                ops.extend(block.ops);
                Block {
                    start,
                    end: ops.len(),
                    steps: block.steps,
                    terminator: block.terminator,
                }
            })
            .collect();
        MacroCompiled {
            ops,
            ubo_binds: self.ubo_binds,
            blocks,
            source: self.code[..self.source_end].into(),
        }
    }
}

/// Writes a method address back that is only known to the decoder.
fn flush_method(known: &mut Known, ops: &mut Vec<Op>) {
    if let (Some((addr, incr)), true) = (known.method, known.method_pending) {
        ops.push(Op::SetMethodState { addr, incr });
        known.method_pending = false;
    }
}

/// Lowers an instruction that is not a branch.
///
/// Fetching an argument and accessing the device do not affect each other, so sends
/// go first. The operand they send can then refer to registers which the same
/// instruction overwrites.
fn lower_instruction(word: i32, known: &mut Known, ops: &mut Vec<Op>) {
    let dst = ((word >> 8) & 7) as u8;
    let assignment = (word >> 4) & 7;
    // The instruction either assigns the result or an argument.
    let assigns_result = matches!(assignment, 1 | 2 | 4 | 6 | 7);
    let result_reg = if assigns_result && dst != 0 { dst } else { TMP };
    let result = lower_alu(word, result_reg, known, ops);

    match assignment {
        0 => fetch(dst, known, ops),
        1 => assign(dst, result, known, ops),
        2 => {
            set_method(result, known, ops);
            assign(dst, result, known, ops);
        }
        3 => {
            send(result, known, ops);
            fetch(dst, known, ops);
        }
        4 => {
            send(result, known, ops);
            assign(dst, result, known, ops);
        }
        5 => {
            set_method(result, known, ops);
            fetch(dst, known, ops);
        }
        6 => {
            set_method(result, known, ops);
            assign(dst, result, known, ops);
            fetch(0, known, ops);
            send(Operand::register(TMP), known, ops);
        }
        _ => {
            set_method(result, known, ops);
            assign(dst, result, known, ops);
            if let Some(value) = result.as_constant() {
                send(Operand::constant((value >> 12) & 0x3f), known, ops);
            } else {
                // What `result` refers to may just have been overwritten.
                ops.push(Op::BitfieldExtractLslReg {
                    dst: TMP,
                    a: 0,
                    b: if dst == 0 { TMP } else { dst },
                    src_bit: 12,
                    mask: 0x3f,
                });
                known.regs[usize::from(TMP)] = None;
                send(Operand::register(TMP), known, ops);
            }
        }
    }
}

/// Assigns `val` to `dst`, or to [`TMP`] if that is register zero.
fn assign(dst: u8, val: Operand, known: &mut Known, ops: &mut Vec<Op>) {
    let dst = if dst == 0 { TMP } else { dst };
    if val != Operand::register(dst) {
        ops.push(Op::Move { dst, val });
        known.regs[usize::from(dst)] = val.as_constant();
    }
}

fn fetch(dst: u8, known: &mut Known, ops: &mut Vec<Op>) {
    let dst = if dst == 0 { TMP } else { dst };
    ops.push(Op::Fetch { dst });
    known.regs[usize::from(dst)] = None;
}

fn set_method(val: Operand, known: &mut Known, ops: &mut Vec<Op>) {
    if let Some(packed) = val.as_constant() {
        known.method = Some(unpack_method(packed));
        known.method_pending = true;
    } else {
        ops.push(Op::SetMethod { val });
        known.method = None;
        known.method_pending = false;
    }
}

fn send(val: Operand, known: &mut Known, ops: &mut Vec<Op>) {
    if let Some((addr, incr)) = &mut known.method {
        ops.push(Op::SendAt {
            byte_off: addr.wrapping_mul(4),
            val,
        });
        *addr = addr.wrapping_add(*incr);
        known.method_pending = true;
    } else {
        ops.push(Op::Send { val });
    }
}

/// Lowers the ALU part of an instruction, which may put its result into
/// `result_reg`, and returns where the result is.
fn lower_alu(word: i32, result_reg: u8, known: &mut Known, ops: &mut Vec<Op>) -> Operand {
    let a = ((word >> 11) & 7) as u8;
    let b = ((word >> 14) & 7) as u8;
    let imm = word >> 14;
    let (known_a, known_b) = (known.regs[usize::from(a)], known.regs[usize::from(b)]);
    let src_bit = ((word >> 17) & 0x1f) as u8;
    let mask = (1i32 << ((word >> 22) & 0x1f)).wrapping_sub(1);
    let dst_bit = ((word >> 27) & 0x1f) as u8;

    let (op, value) = match word & 7 {
        0 => {
            let Some(op) = AluOp::decode((word >> 17) as u32 & 0x1f) else {
                return Operand::constant(0);
            };
            let value = match (known_a, known_b) {
                (Some(a), Some(b)) if !op.uses_carry() => Some(op.eval(a, b, &mut false)),
                _ => None,
            };
            let dst = result_reg;
            (Op::Alu { op, dst, a, b }, value)
        }
        1 => {
            let mut operand = known.operand(a);
            operand.imm = operand.imm.wrapping_add(imm);
            return operand;
        }
        2 => (
            Op::BitfieldReplace {
                dst: result_reg,
                a,
                b,
                src_bit,
                dst_bit,
                mask,
            },
            known_a
                .zip(known_b)
                .map(|(a, b)| bitfield_replace(a, b, src_bit, dst_bit, mask)),
        ),
        3 => (
            Op::BitfieldExtractLslImm {
                dst: result_reg,
                a,
                b,
                dst_bit,
                mask,
            },
            known_a
                .zip(known_b)
                .map(|(a, b)| bitfield_extract(b, a, i32::from(dst_bit), mask)),
        ),
        4 => (
            Op::BitfieldExtractLslReg {
                dst: result_reg,
                a,
                b,
                src_bit,
                mask,
            },
            known_a
                .zip(known_b)
                .map(|(a, b)| bitfield_extract(b, i32::from(src_bit), a, mask)),
        ),
        5 => {
            let mut method = known.operand(a);
            method.imm = method.imm.wrapping_add(imm);
            let dst = result_reg;
            (Op::Read { dst, method }, None)
        }
        _ => return Operand::constant(0),
    };

    // Kept even if the result is known, for the carry flag. It goes if that is unused.
    ops.push(op);
    known.regs[usize::from(result_reg)] = value;
    known.operand(result_reg)
}

// ---------------------------------------------------------------------------
// Optimization
// ---------------------------------------------------------------------------

/// Registers and flags in use after each block, not counting its terminator.
fn live_out(blocks: &[DecodedBlock]) -> Vec<u16> {
    let mut live_in = vec![0u16; blocks.len()];
    let mut live_out = vec![0u16; blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (index, block) in blocks.iter().enumerate().rev() {
            let out = block
                .terminator
                .successors()
                .into_iter()
                .flatten()
                .fold(0, |live, successor| live | live_in[successor]);
            let live = block
                .ops
                .iter()
                .rev()
                .fold(out | block.terminator.uses(), |live, op| {
                    (live & !op.defs(&[])) | op.uses(&[])
                });
            live_out[index] = out;
            if live != live_in[index] {
                live_in[index] = live;
                changed = true;
            }
        }
    }
    live_out
}

fn remove_dead_ops(block: &mut DecodedBlock, live_out: u16) {
    let mut live = live_out | block.terminator.uses();
    let mut kept = Vec::with_capacity(block.ops.len());
    for op in block.ops.drain(..).rev() {
        if op.is_removable() && (op.defs(&[]) & live) == 0 {
            continue;
        }
        live = (live & !op.defs(&[])) | op.uses(&[]);
        kept.push(op);
    }
    kept.reverse();
    block.ops = kept;
}

/// Fuses fetches of an argument that is only sent, then neighbouring ones that send
/// to evenly spaced registers.
fn fuse_argument_runs(ops: &mut Vec<Op>, live_after: u16) {
    let is_dead = |ops: &[Op], reg: u8| {
        for op in ops {
            if op.uses(&[]) & reg_mask(reg) != 0 {
                return false;
            }
            if op.defs(&[]) & reg_mask(reg) != 0 {
                return true;
            }
        }
        live_after & reg_mask(reg) == 0
    };

    let mut fused: Vec<Op> = Vec::with_capacity(ops.len());
    // Index in `fused` of a run that nothing but pure operations came after.
    let mut open_run: Option<usize> = None;
    let mut index = 0;
    while index < ops.len() {
        let op = ops[index];
        let run = match (op, ops.get(index + 1)) {
            (Op::Fetch { dst }, Some(&Op::SendAt { byte_off, val }))
                if val == Operand::register(dst) && is_dead(&ops[index + 2..], dst) =>
            {
                byte_off
            }
            _ => {
                if !op.is_pure() {
                    open_run = None;
                }
                fused.push(op);
                index += 1;
                continue;
            }
        };
        index += 2;

        if let Some(Op::FetchAndSendRun {
            base_byte_off,
            byte_incr,
            count,
        }) = open_run.map(|open| &mut fused[open])
        {
            let distance = run.wrapping_sub(*base_byte_off);
            if *count == 1 {
                *byte_incr = distance;
                *count = 2;
                continue;
            }
            if *count < u16::MAX && distance == byte_incr.wrapping_mul(i32::from(*count)) {
                *count += 1;
                continue;
            }
        }
        open_run = Some(fused.len());
        fused.push(Op::FetchAndSendRun {
            base_byte_off: run,
            byte_incr: 0,
            count: 1,
        });
    }
    *ops = fused;
}

/// Fuses the selection of a uniform buffer with binding it.
fn fuse_ubo_binds(ops: &mut Vec<Op>, ubo_binds: &mut Vec<UboBind>) {
    let mut start = 0;
    while start < ops.len() {
        if let Some((bind, moved, end)) = match_ubo_bind(&ops[start..]) {
            if let Ok(index) = u16::try_from(ubo_binds.len()) {
                ubo_binds.push(bind);
                let replacement = moved
                    .into_iter()
                    .chain([Op::SetUboSelectorAndBind { index }]);
                let fused_len = replacement.clone().count();
                ops.splice(start..start + end, replacement);
                start += fused_len;
                continue;
            }
        }
        start += 1;
    }
}

/// Matches the start of `ops`. Returns the fused writes, the operations between them
/// that have to go first, and the number of operations all that replaces.
fn match_ubo_bind(ops: &[Op]) -> Option<(UboBind, Vec<Op>, usize)> {
    let mut moved = Vec::new();
    let mut selector = [Operand::constant(0); 3];
    let mut selected = 0;
    let mut method = None;
    // Registers which the operations in between must leave alone.
    let mut pending = 0u16;
    // What `TMP` is called by now. Nothing uses its value after it was sent.
    let mut tmp = TMP;
    let mut complete = None;

    for (index, &op) in ops.iter().enumerate() {
        let end = index + 1;
        let mut take = |val: Operand| {
            let reg = if val.reg == TMP { tmp } else { val.reg };
            pending |= reg_mask(reg);
            Operand { reg, ..val }
        };
        match op {
            Op::SendAt { byte_off, val } if selected < 3 && byte_off == UBO_SELECTOR[selected] => {
                selector[selected] = take(val);
                selected += 1;
                if selected == 3 {
                    let bind = StageBind::None;
                    complete = Some((UboBind { selector, bind }, moved.clone(), end));
                }
            }
            Op::SendAt { byte_off, val }
                if selected == 3
                    && method.is_none()
                    && (UBO_BIND_START..=UBO_BIND_END).contains(&byte_off)
                    && (byte_off - UBO_BIND_START) % UBO_BIND_STRIDE == 0 =>
            {
                let val = take(val);
                let bind = StageBind::At { byte_off, val };
                return Some((UboBind { selector, bind }, moved, end));
            }
            Op::SetMethod { val } if selected == 3 && method.is_none() => {
                method = Some(take(val));
            }
            Op::Send { val } => {
                let Some(method) = method else {
                    break;
                };
                let val = take(val);
                let bind = StageBind::Dynamic { method, val };
                return Some((UboBind { selector, bind }, moved, end));
            }
            // The first operation has to be a send, or this would never move on.
            _ if selected > 0 && (op.is_pure() || matches!(op, Op::Fetch { .. })) => {
                if tmp != TMP && op.uses(&[]) & reg_mask(TMP) != 0 {
                    break;
                }
                let mut op = op;
                if op.defs(&[]) & reg_mask(TMP) != 0 {
                    if pending & reg_mask(tmp) != 0 {
                        tmp += 1;
                    }
                    op = op.with_dst(tmp);
                }
                if tmp > TMP_LAST || op.defs(&[]) & pending != 0 {
                    break;
                }
                moved.push(op);
            }
            _ => break,
        }
    }
    complete
}

/// Fuses reading a register, comparing it and ending the macro depending on that.
fn fuse_compare_exit(
    block: &mut DecodedBlock,
    live_out: u16,
    ends_macro: &[bool],
    ubo_binds: &[UboBind],
) {
    let Terminator::Branch {
        reg,
        on_not_zero,
        taken,
        fallthrough,
    } = block.terminator
    else {
        return;
    };
    let Some(&Op::Alu { op, dst, a, b }) = block.ops.last() else {
        return;
    };
    let (is_xor, is_subtract) = (op == AluOp::Xor, op == AluOp::Subtract);
    if dst != reg
        || !(is_xor || (is_subtract && live_out & LIVE_CARRY == 0))
        || !(ends_macro[taken] || ends_macro[fallthrough])
    {
        return;
    }

    // Reading has no side effects, so it only has to stay behind preceding writes
    // and whatever computes the address.
    let compare = block.ops.len() - 1;
    let mut between = 0u16;
    for index in (0..compare).rev() {
        let candidate = block.ops[index];
        if let Op::Read { dst: value, method } = candidate {
            let is_first = value == a;
            let other = if is_first { b } else { a };
            if (is_first || value == b)
                && other != value
                && between & (reg_mask(value) | method.mask()) == 0
            {
                let kind = match (is_xor, is_first) {
                    (true, _) => CompareKind::Xor,
                    (false, true) => CompareKind::Subtract,
                    (false, false) => CompareKind::SubtractReversed,
                };
                block.terminator = Terminator::ReadScratchCompareExit {
                    method,
                    value,
                    other,
                    difference: dst,
                    kind,
                    on_not_zero,
                    taken,
                    fallthrough,
                };
                block.ops.pop();
                block.ops.remove(index);
                return;
            }
        }
        if candidate.is_write() {
            return;
        }
        between |= candidate.defs(ubo_binds) | candidate.uses(ubo_binds);
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::engine::mme::{IMacroEE, MacroInterpreter};

    /// Register file recording every write.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Recorder {
        pub regs: Vec<i32>,
        pub writes: Vec<(i32, i32)>,
    }

    impl Recorder {
        /// Registers with contents depending on `seed`.
        pub fn new(seed: u32) -> Self {
            let mut random = Random(u64::from(seed) | 1 << 40);
            Self {
                regs: (0..0x1100).map(|_| random.value()).collect(),
                writes: Vec::new(),
            }
        }
    }

    impl IDeviceState for Recorder {
        fn read(&self, offset: i32) -> i32 {
            usize::try_from(offset)
                .ok()
                .and_then(|offset| self.regs.get(offset / 4))
                .copied()
                .unwrap_or(0)
        }
        fn write(&mut self, offset: i32, data: i32) {
            self.writes.push((offset, data));
            if let Some(reg) = usize::try_from(offset)
                .ok()
                .and_then(|offset| self.regs.get_mut(offset / 4))
            {
                *reg = data;
            }
        }
    }

    impl crate::engine::mme::Mme2Target for Recorder {}

    /// Deterministic random numbers (xorshift64*).
    pub struct Random(pub u64);

    impl Random {
        pub fn next(&mut self) -> u32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        }

        pub fn below(&mut self, limit: u32) -> u32 {
            self.next() % limit
        }

        /// Value that is likely to be an edge case.
        pub fn value(&mut self) -> i32 {
            match self.below(8) {
                0 => 0,
                1 => 1,
                2 => -1,
                3 => i32::MIN,
                4 => self.below(16) as i32,
                _ => self.next() as i32,
            }
        }
    }

    /// Number of random programs to test, `RYUJINX_TEST_FUZZ` times the usual `count`.
    pub fn fuzz_count(count: usize) -> usize {
        let factor = std::env::var("RYUJINX_TEST_FUZZ").ok();
        count * factor.and_then(|factor| factor.parse().ok()).unwrap_or(1)
    }

    pub const R0: u32 = 0;

    /// Instruction with an 18-bit signed immediate.
    pub const fn imm_op(alu: u32, assignment: u32, dst: u32, a: u32, imm: i32) -> i32 {
        ((alu | assignment << 4 | dst << 8 | a << 11) | (imm as u32) << 14) as i32
    }

    /// Register-to-register instruction.
    pub const fn reg_op(op: u32, assignment: u32, dst: u32, a: u32, b: u32) -> i32 {
        (assignment << 4 | dst << 8 | a << 11 | b << 14 | op << 17) as i32
    }

    /// Bitfield instruction.
    #[allow(clippy::too_many_arguments)]
    pub const fn bitfield_op(
        alu: u32,
        assignment: u32,
        dst: u32,
        a: u32,
        b: u32,
        src_bit: u32,
        size: u32,
        dst_bit: u32,
    ) -> i32 {
        (alu | assignment << 4
            | dst << 8
            | a << 11
            | b << 14
            | src_bit << 17
            | size << 22
            | dst_bit << 27) as i32
    }

    pub const fn branch(on_not_zero: bool, no_delay: bool, reg: u32, distance: i32) -> i32 {
        ((7 | (on_not_zero as u32) << 4 | (no_delay as u32) << 5 | reg << 11)
            | (distance as u32) << 14) as i32
    }

    pub const fn exit(word: i32) -> i32 {
        word | 0x80
    }

    pub const NOP: i32 = imm_op(1, 1, R0, R0, 0);

    /// Packed method: address of the register at `byte_off`, and increment.
    pub const fn method(byte_off: i32, incr: i32) -> i32 {
        (byte_off / 4) | (incr << 12)
    }

    pub fn arguments(words: &[i32]) -> VecDeque<FifoWord> {
        words
            .iter()
            .enumerate()
            .map(|(i, &word)| FifoWord::new(i as u64 * 4, word))
            .collect()
    }

    /// What running a macro looks like from the outside.
    #[derive(Debug, PartialEq, Eq)]
    pub struct Outcome {
        pub state: Recorder,
        pub left: VecDeque<FifoWord>,
    }

    pub fn interpret(code: &[i32], seed: u32, arg0: i32, args: &[i32]) -> Outcome {
        interpret_from(Recorder::new(seed), code, arg0, args)
    }

    pub fn interpret_from(mut state: Recorder, code: &[i32], arg0: i32, args: &[i32]) -> Outcome {
        let mut interpreter = MacroInterpreter::new();
        *interpreter.fifo_mut() = arguments(args);
        interpreter.execute(code, &mut state, arg0);
        Outcome {
            state,
            left: std::mem::take(interpreter.fifo_mut()),
        }
    }

    fn execute(program: &MacroCompiled, seed: u32, arg0: i32, args: &[i32]) -> Outcome {
        let mut state = Recorder::new(seed);
        let mut left = arguments(args);
        program.execute(&mut left, &mut state, arg0);
        Outcome { state, left }
    }

    /// Macros covering each of the features, by name.
    pub fn sample_macros() -> Vec<(&'static str, Vec<i32>)> {
        let set = |byte_off, incr| imm_op(1, 2, R0, R0, method(byte_off, incr));
        vec![
            (
                "exit runs its delay slot",
                vec![
                    set(0x400, 1),
                    exit(imm_op(1, 4, R0, 1, 0)),
                    imm_op(1, 4, R0, 1, 1),
                    imm_op(1, 4, R0, 1, 2),
                    NOP,
                ],
            ),
            (
                "exit flag in the delay slot of a branch has no effect",
                vec![
                    set(0x400, 1),
                    branch(false, false, R0, 3),
                    exit(imm_op(1, 4, R0, 1, 1)),
                    imm_op(1, 4, R0, 1, 2),
                    imm_op(1, 4, R0, 1, 3),
                    exit(imm_op(1, 4, R0, 1, 4)),
                    imm_op(1, 4, R0, 1, 5),
                    NOP,
                ],
            ),
            (
                "branch in the delay slot of a branch",
                vec![
                    set(0x400, 1),
                    branch(false, false, R0, 3),
                    branch(false, false, R0, 2),
                    imm_op(1, 4, R0, 1, 2),
                    imm_op(1, 4, R0, 1, 3),
                    exit(imm_op(1, 4, R0, 1, 4)),
                    imm_op(1, 4, R0, 1, 5),
                    exit(NOP),
                    NOP,
                    NOP,
                ],
            ),
            (
                "taken branch in the delay slot of an exit ends the macro",
                vec![
                    set(0x400, 1),
                    exit(imm_op(1, 4, R0, 1, 1)),
                    branch(true, true, 1, 2),
                    imm_op(1, 4, R0, 1, 2),
                    imm_op(1, 4, R0, 1, 3),
                    NOP,
                ],
            ),
            (
                "exit flag of a branch",
                vec![
                    set(0x400, 1),
                    exit(branch(true, false, 1, 3)),
                    imm_op(1, 4, R0, 1, 2),
                    imm_op(1, 4, R0, 1, 3),
                    exit(imm_op(1, 4, R0, 1, 4)),
                    imm_op(1, 4, R0, 1, 5),
                    NOP,
                ],
            ),
            (
                "loop over the arguments",
                vec![
                    imm_op(1, 0, 2, R0, 0),
                    set(0x1000, 1),
                    imm_op(1, 1, 1, 1, -1),
                    branch(true, false, 1, -1),
                    imm_op(1, 3, 2, 2, 0),
                    exit(NOP),
                    NOP,
                    NOP,
                ],
            ),
            (
                "64-bit arithmetic",
                vec![
                    imm_op(1, 0, 2, R0, 0),
                    imm_op(1, 0, 3, R0, 0),
                    imm_op(1, 0, 4, R0, 0),
                    set(0x500, 1),
                    reg_op(0, 4, 5, 2, 3),
                    reg_op(1, 4, 6, 1, 4),
                    reg_op(2, 4, 5, 5, 4),
                    reg_op(3, 4, 6, 6, 3),
                    reg_op(1, 4, R0, R0, R0),
                    exit(NOP),
                    NOP,
                    NOP,
                ],
            ),
            (
                "bitfields",
                vec![
                    imm_op(1, 0, 2, R0, 0),
                    set(0x500, 1),
                    bitfield_op(2, 4, 3, 1, 2, 4, 8, 12),
                    bitfield_op(3, 4, 4, 1, 2, 0, 9, 5),
                    bitfield_op(4, 4, 5, 1, 2, 7, 13, 0),
                    bitfield_op(2, 4, 6, 3, 4, 31, 31, 31),
                    exit(bitfield_op(4, 4, 7, R0, 3, 0, 0, 0)),
                    NOP,
                    NOP,
                ],
            ),
            (
                "burst of arguments",
                vec![
                    set(0x1000, 1),
                    imm_op(1, 3, 1, 1, 0),
                    imm_op(1, 3, 1, 1, 0),
                    imm_op(1, 3, 1, 1, 0),
                    imm_op(1, 3, 1, 1, 0),
                    imm_op(1, 6, R0, R0, method(0x1010, 0)),
                    imm_op(1, 6, 2, R0, method(0x1014, 0)),
                    exit(imm_op(1, 6, R0, R0, method(0x1018, 0))),
                    imm_op(1, 4, R0, 1, 0),
                    NOP,
                ],
            ),
            (
                "skip binding what is bound",
                vec![
                    imm_op(5, 1, 3, 1, 0x3470 / 4),
                    imm_op(1, 0, 2, R0, 0),
                    reg_op(8, 1, 4, 2, 3),
                    branch(false, false, 4, 4),
                    imm_op(1, 2, R0, 1, method(0x3470, 0)),
                    imm_op(1, 3, 2, 2, 0),
                    imm_op(1, 4, R0, 2, 0),
                    exit(NOP),
                    NOP,
                    NOP,
                ],
            ),
            (
                "compare by subtraction",
                vec![
                    imm_op(5, 1, 3, 1, 0x3470 / 4),
                    imm_op(1, 0, 2, R0, 0),
                    reg_op(2, 1, 4, 2, 3),
                    branch(false, false, 4, 3),
                    imm_op(1, 2, R0, R0, method(0x3470, 0)),
                    imm_op(1, 4, R0, 4, 0),
                    exit(NOP),
                    NOP,
                    NOP,
                ],
            ),
            (
                "compare by subtraction, the other way round",
                vec![
                    imm_op(5, 1, 3, 1, 0x3470 / 4),
                    imm_op(1, 0, 2, R0, 0),
                    reg_op(2, 1, 4, 3, 2),
                    branch(false, false, 4, 3),
                    imm_op(1, 2, R0, R0, method(0x3470, 0)),
                    imm_op(1, 4, R0, 4, 0),
                    exit(NOP),
                    NOP,
                    NOP,
                ],
            ),
            (
                "bind uniform buffer",
                vec![
                    imm_op(1, 0, 2, R0, 0),
                    imm_op(1, 0, 3, R0, 0),
                    imm_op(1, 0, 4, R0, 0),
                    set(0x2380, 1),
                    bitfield_op(4, 4, R0, R0, 4, 12, 20, 0),
                    bitfield_op(4, 4, R0, R0, 4, 0, 8, 0),
                    imm_op(1, 4, R0, 3, 0),
                    bitfield_op(4, 1, 1, R0, 1, 0, 3, 0),
                    bitfield_op(3, 1, 1, R0, 1, 0, 3, 3),
                    imm_op(1, 2, R0, 1, method(0x2410, 0)),
                    bitfield_op(3, 1, 2, R0, 2, 0, 5, 4),
                    exit(imm_op(1, 4, R0, 2, 1)),
                    NOP,
                    NOP,
                ],
            ),
            (
                "method increment is sent",
                vec![
                    imm_op(1, 0, 2, R0, 0),
                    imm_op(1, 7, 3, R0, method(0x600, 5)),
                    imm_op(1, 4, R0, 3, 0),
                    imm_op(1, 7, 2, 2, 7),
                    imm_op(1, 4, R0, 2, 0),
                    exit(imm_op(1, 7, R0, 1, 1)),
                    imm_op(1, 5, 4, 1, 3),
                    NOP,
                ],
            ),
        ]
    }

    /// Program out of random instructions, which mostly ends.
    pub fn random_macro(random: &mut Random) -> Vec<i32> {
        let len = 4 + random.below(28) as usize;
        let mut code: Vec<i32> = (0..len)
            .map(|_| {
                let (assignment, dst, a) = (random.below(8), random.below(8), random.below(8));
                let word = match random.below(16) {
                    0..=4 => {
                        // Addresses of the registers in the special ranges.
                        let imm = match random.below(5) {
                            0 => method(0x2380 + random.below(4) as i32 * 4, 1),
                            1 => method(0x2410 + random.below(5) as i32 * 0x20, 0),
                            2 => method(0x1000, random.below(3) as i32),
                            3 => random.below(9) as i32 - 4,
                            _ => random.next() as i32 & 0x3ffff,
                        };
                        let a = if random.below(2) == 0 { R0 } else { a };
                        imm_op(1, assignment, dst, a, imm)
                    }
                    5..=7 => reg_op(random.below(14), assignment, dst, a, random.below(8)),
                    8..=10 => bitfield_op(
                        2 + random.below(3),
                        assignment,
                        dst,
                        a,
                        random.below(8),
                        random.below(32),
                        random.below(32),
                        random.below(32),
                    ),
                    11 | 12 => imm_op(5, assignment, dst, a, random.below(0x1000) as i32),
                    13 => random.next() as i32,
                    _ => {
                        // Mostly forward, as most backward branches never end.
                        let distance = random.below(9) as i32 - 2;
                        branch(random.below(2) == 0, random.below(2) == 0, a, distance)
                    }
                };
                if random.below(12) == 0 {
                    exit(word)
                } else {
                    word & !0x80
                }
            })
            .collect();
        code.extend([exit(NOP), NOP, NOP]);
        code
    }

    /// Random programs with arguments, except for those that take very long.
    pub fn for_random_macros(seed: u64, count: usize, mut check: impl FnMut(&[i32], u32, &[i32])) {
        let mut random = Random(seed);
        let mut checked = 0;
        while checked < count {
            let code = random_macro(&mut random);
            let seed = random.next();
            let args: Vec<i32> = (0..random.below(24)).map(|_| random.value()).collect();
            let mut interpreter = MacroInterpreter::new();
            *interpreter.fifo_mut() = arguments(&args);
            let arg0 = Random(u64::from(seed) | 1).value();
            if interpreter.execute_limited(&code, &mut Recorder::new(seed), arg0, 5_000) {
                check(&code, seed, &args);
                checked += 1;
            }
        }
    }

    pub fn arg0_for(seed: u32) -> i32 {
        Random(u64::from(seed) | 1).value()
    }

    /// Every sample with a few sets of arguments.
    pub fn for_sample_macros(mut check: impl FnMut(&str, &[i32], u32, i32, &[i32])) {
        let mut random = Random(77);
        for (name, code) in sample_macros() {
            for seed in 0..32 {
                let args: Vec<i32> = (0..random.below(12)).map(|_| random.value()).collect();
                let arg0 = random.below(6) as i32;
                check(name, &code, seed, arg0, &args);
            }
            // What the macro wants to bind is bound already.
            let bound = Recorder::new(1).read(0x3470);
            check(name, &code, 1, 0, &[bound, 2, 3, 4]);
        }
    }

    #[test]
    fn sample_macros_match_the_interpreter() {
        for_sample_macros(|name, code, seed, arg0, args| {
            let program = MacroCompiled::compile(code).unwrap();
            assert_eq!(
                execute(&program, seed, arg0, args),
                interpret(code, seed, arg0, args),
                "{name}: arg0={arg0:#x} args={args:x?} {program:#?}"
            );
        });
    }

    #[test]
    fn random_macros_match_the_interpreter() {
        for_random_macros(0x1234_5678_9ABC, fuzz_count(20_000), |code, seed, args| {
            let program = MacroCompiled::compile(code).unwrap();
            let arg0 = arg0_for(seed);
            assert_eq!(
                execute(&program, seed, arg0, args),
                interpret(code, seed, arg0, args),
                "arg0={arg0:#x} args={args:x?} code={code:#010x?} {program:#?}"
            );
        });
    }

    fn compile_sample(name: &str) -> MacroCompiled {
        let (_, code) = sample_macros().into_iter().find(|s| s.0 == name).unwrap();
        MacroCompiled::compile(&code).unwrap()
    }

    #[test]
    fn hot_idioms_are_fused() {
        let burst = compile_sample("burst of arguments");
        assert_eq!(
            burst.ops,
            [
                Op::SendAt {
                    byte_off: 0x1000,
                    val: Operand::register(1),
                },
                Op::FetchAndSendRun {
                    base_byte_off: 0x1004,
                    byte_incr: 4,
                    count: 3,
                },
                Op::Fetch { dst: 1 },
                Op::FetchAndSendRun {
                    base_byte_off: 0x1010,
                    byte_incr: 4,
                    count: 3,
                },
                Op::SendAt {
                    byte_off: 0x1018,
                    val: Operand::register(1),
                },
            ]
        );
        assert_eq!(burst.blocks.len(), 1);

        let bind = compile_sample("bind uniform buffer");
        assert_eq!(bind.ubo_binds.len(), 1);
        assert!(matches!(
            bind.ubo_binds[0].bind,
            StageBind::Dynamic { method, .. } if method == Operand { reg: 1, imm: 0x2410 / 4 }
        ));
        assert_eq!(bind.ops.iter().filter(|op| op.is_write()).count(), 1);

        let skip = compile_sample("skip binding what is bound");
        assert!(matches!(
            skip.blocks[0].terminator,
            Terminator::ReadScratchCompareExit {
                kind: CompareKind::Xor,
                on_not_zero: false,
                ..
            }
        ));
    }

    #[test]
    fn comparisons_keep_their_direction() {
        for (name, expected) in [
            ("compare by subtraction", CompareKind::SubtractReversed),
            (
                "compare by subtraction, the other way round",
                CompareKind::Subtract,
            ),
        ] {
            assert!(matches!(
                compile_sample(name).blocks[0].terminator,
                Terminator::ReadScratchCompareExit { kind, .. } if kind == expected
            ));
        }
    }

    #[test]
    fn only_fetched_arguments_are_removed() {
        let code = [exit(imm_op(1, 0, 2, R0, 0)), imm_op(1, 0, 3, R0, 0), NOP];
        let program = MacroCompiled::compile(&code).unwrap();
        for (count, left) in [(0, 0), (1, 0), (2, 0), (3, 1), (5, 3)] {
            let args: Vec<i32> = (0..count).collect();
            assert_eq!(execute(&program, 0, 0, &args).left.len(), left);
        }
    }

    #[test]
    fn endless_macros_are_stopped() {
        let code = [branch(false, false, R0, 0), NOP, NOP, NOP];
        let program = MacroCompiled::compile(&code).unwrap();
        assert_eq!(execute(&program, 0, 0, &[]).state.writes, []);
    }

    #[test]
    fn code_without_an_end_is_left_to_the_interpreter() {
        assert!(MacroCompiled::compile(&vec![0; 0x10000]).is_none());
        // Running into the end of the code is fine, on the other hand.
        assert!(MacroCompiled::compile(&[0; 16]).is_some());
        assert!(MacroCompiled::compile(&[]).is_some());
    }

    #[test]
    fn source_is_the_code_that_can_run() {
        let (_, mut code) = sample_macros().swap_remove(0);
        let program = MacroCompiled::compile(&code).unwrap();
        assert_eq!(program.code_len(), 3);
        assert!(program.matches(&code));
        code[3] ^= 0x100;
        assert!(program.matches(&code), "never runs");
        code[2] ^= 0x100;
        assert!(!program.matches(&code), "delay slot of the exit");
        assert!(!program.matches(&code[..2]));
    }
}
