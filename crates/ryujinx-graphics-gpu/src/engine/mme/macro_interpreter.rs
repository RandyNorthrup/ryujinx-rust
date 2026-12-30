// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Macro code interpreter.
//!
//! Executes NVIDIA GPU macro programs instruction-by-instruction.

use std::collections::VecDeque;

use ryujinx_graphics_device::IDeviceState;

use super::macro_compiled::{MAX_STEPS, consume_arguments};
use super::{FifoWord, IMacroEE};

/// Macro code interpreter.
pub struct MacroInterpreter {
    fifo: VecDeque<FifoWord>,
    gprs: [i32; 8],
    meth_addr: i32,
    meth_incr: i32,
    carry: bool,
    op_code: i32,
    pipe_op: i32,
    ignore_exit_flag: bool,
    pc: usize,
}

impl MacroInterpreter {
    /// Creates a new macro code interpreter.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            fifo: VecDeque::new(),
            gprs: [0; 8],
            meth_addr: 0,
            meth_incr: 0,
            carry: false,
            op_code: 0,
            pipe_op: 0,
            ignore_exit_flag: false,
            pc: 0,
        }
    }

    /// Resets internal state for a new program run.
    const fn reset(&mut self) {
        self.gprs = [0; 8];
        self.meth_addr = 0;
        self.meth_incr = 0;
        self.carry = false;
    }

    /// Executes a single instruction.
    ///
    /// Returns `true` to continue, `false` if the program exited.
    fn step(&mut self, code: &[i32], state: &mut dyn IDeviceState) -> bool {
        // Zero after a branch to the start of the macro.
        let base_addr = self.pc.wrapping_sub(1);

        self.fetch_op_code(code);

        if (self.op_code & 7) < 7 {
            let asg_op = ((self.op_code >> 4) & 7) as u32;
            let result = self.get_alu_result(state);

            match asg_op {
                // IgnoreAndFetch
                0 => {
                    let param = self.fetch_param();
                    self.set_dst_gpr(param);
                }
                // Move
                1 => {
                    self.set_dst_gpr(result);
                }
                // MoveAndSetMaddr
                2 => {
                    self.set_dst_gpr(result);
                    self.set_meth_addr(result);
                }
                // FetchAndSend
                3 => {
                    let param = self.fetch_param();
                    self.set_dst_gpr(param);
                    Self::send(state, &mut self.meth_addr, &mut self.meth_incr, result);
                }
                // MoveAndSend
                4 => {
                    self.set_dst_gpr(result);
                    Self::send(state, &mut self.meth_addr, &mut self.meth_incr, result);
                }
                // FetchAndSetMaddr
                5 => {
                    let param = self.fetch_param();
                    self.set_dst_gpr(param);
                    self.set_meth_addr(result);
                }
                // MoveAndSetMaddrThenFetchAndSend
                6 => {
                    self.set_dst_gpr(result);
                    self.set_meth_addr(result);
                    let param = self.fetch_param();
                    Self::send(state, &mut self.meth_addr, &mut self.meth_incr, param);
                }
                // MoveAndSetMaddrThenSendHigh
                7 => {
                    self.set_dst_gpr(result);
                    self.set_meth_addr(result);
                    Self::send(
                        state,
                        &mut self.meth_addr,
                        &mut self.meth_incr,
                        (result >> 12) & 0x3f,
                    );
                }
                _ => {}
            }
        } else {
            // Branch.
            let on_not_zero = ((self.op_code >> 4) & 1) != 0;
            let gpr_a = self.get_gpr_a();

            let taken = if on_not_zero { gpr_a != 0 } else { gpr_a == 0 };

            if taken {
                self.pc = (base_addr as i32 + self.get_imm()) as usize;

                let no_delays = (self.op_code & 0x20) != 0;

                if no_delays {
                    self.fetch_op_code(code);
                } else {
                    self.ignore_exit_flag = true;
                }

                return true;
            }
        }

        let exit = (self.op_code & 0x80) != 0 && !self.ignore_exit_flag;
        self.ignore_exit_flag = false;

        !exit
    }

    /// Fetches a single operation code from program code.
    fn fetch_op_code(&mut self, code: &[i32]) {
        self.op_code = self.pipe_op;
        self.pipe_op = code[self.pc];
        self.pc += 1;
    }

    /// Gets the result of the current ALU operation.
    fn get_alu_result(&mut self, state: &dyn IDeviceState) -> i32 {
        let op = (self.op_code & 7) as u32;

        match op {
            // AluReg
            0 => {
                let reg_op = ((self.op_code >> 17) & 0x1f) as u32;
                let a = self.get_gpr_a();
                let b = self.get_gpr_b();
                self.get_alu_reg_result(reg_op, a, b)
            }
            // AddImmediate
            1 => self.get_gpr_a().wrapping_add(self.get_imm()),
            // BitfieldReplace / BitfieldExtractLslImm / BitfieldExtractLslReg
            2..=4 => {
                let bf_src_bit = (self.op_code >> 17) & 0x1f;
                let bf_size = (self.op_code >> 22) & 0x1f;
                let bf_dst_bit = (self.op_code >> 27) & 0x1f;
                let bf_mask = (1i32 << bf_size).wrapping_sub(1);

                let dst = self.get_gpr_a();
                let src = self.get_gpr_b();

                match op {
                    // BitfieldReplace
                    2 => {
                        let s = (src as u32).wrapping_shr(bf_src_bit as u32) as i32 & bf_mask;
                        (dst & !bf_mask.wrapping_shl(bf_dst_bit as u32))
                            | s.wrapping_shl(bf_dst_bit as u32)
                    }
                    // BitfieldExtractLslImm
                    3 => {
                        let s = (src as u32).wrapping_shr(dst as u32) as i32 & bf_mask;
                        s.wrapping_shl(bf_dst_bit as u32)
                    }
                    // BitfieldExtractLslReg
                    4 => {
                        let s = (src as u32).wrapping_shr(bf_src_bit as u32) as i32 & bf_mask;
                        s.wrapping_shl(dst as u32)
                    }
                    _ => unreachable!(),
                }
            }
            // ReadImmediate
            5 => Self::read(state, self.get_gpr_a().wrapping_add(self.get_imm())),
            _ => 0,
        }
    }

    /// Gets the result of an ALU register-to-register operation.
    fn get_alu_reg_result(&mut self, alu_op: u32, a: i32, b: i32) -> i32 {
        // Zero-extend 32-bit operands before 64-bit arithmetic so values with
        // bit 31 set (e.g. GPU VA low words >= 0x8000_0000) do not sign-extend
        // and corrupt the 32-bit carry/borrow flag (matches hardware MME and
        // C# `MacroJitCompiler` `OpCodes.Conv_U8`).
        let a_u64 = u64::from(a as u32);
        let b_u64 = u64::from(b as u32);

        match alu_op {
            // Add
            0 => {
                let result = a_u64.wrapping_add(b_u64);
                self.carry = result > 0xffff_ffff;
                result as i32
            }
            // AddWithCarry
            1 => {
                let c = u64::from(self.carry);
                let result = a_u64.wrapping_add(b_u64).wrapping_add(c);
                self.carry = result > 0xffff_ffff;
                result as i32
            }
            // Subtract
            2 => {
                let result = a_u64.wrapping_sub(b_u64);
                self.carry = result < 0x1_0000_0000;
                result as i32
            }
            // SubtractWithBorrow
            3 => {
                let c = u64::from(!self.carry);
                let result = a_u64.wrapping_sub(b_u64).wrapping_sub(c);
                self.carry = result < 0x1_0000_0000;
                result as i32
            }
            // BitwiseExclusiveOr
            8 => a ^ b,
            // BitwiseOr
            9 => a | b,
            // BitwiseAnd
            10 => a & b,
            // BitwiseAndNot
            11 => a & !b,
            // BitwiseNotAnd
            12 => !(a & b),
            _ => 0,
        }
    }

    /// Extracts the signed immediate from the current op code.
    const fn get_imm(&self) -> i32 {
        self.op_code >> 14
    }

    /// Sets the method address and increment from a packed value.
    const fn set_meth_addr(&mut self, value: i32) {
        self.meth_addr = value & 0xfff;
        self.meth_incr = (value >> 12) & 0x3f;
    }

    /// Sets the destination register.
    const fn set_dst_gpr(&mut self, value: i32) {
        let idx = ((self.op_code >> 8) & 7) as usize;
        self.gprs[idx] = value;
    }

    /// Gets the first operand (`GprA`).
    const fn get_gpr_a(&self) -> i32 {
        let idx = ((self.op_code >> 11) & 7) as usize;
        self.get_gpr_value(idx)
    }

    /// Gets the second operand (`GprB`).
    const fn get_gpr_b(&self) -> i32 {
        let idx = ((self.op_code >> 14) & 7) as usize;
        self.get_gpr_value(idx)
    }

    /// Gets a register value, or 0 for R0.
    const fn get_gpr_value(&self, index: usize) -> i32 {
        if index != 0 { self.gprs[index] } else { 0 }
    }

    /// Fetches an argument from the FIFO.
    fn fetch_param(&mut self) -> i32 {
        match self.fifo.pop_front() {
            Some(w) => w.word,
            None => 0,
        }
    }

    /// Reads a GPU register.
    fn read(state: &dyn IDeviceState, reg: i32) -> i32 {
        state.read(reg.wrapping_mul(4))
    }

    /// Executes a macro program with all hot MME registers kept in locals so
    /// LLVM does not reload struct fields across every device state write.
    ///
    /// Stops after `max_steps` instructions, and returns whether the macro ended
    /// before that.
    #[inline]
    pub(super) fn execute_limited<S: IDeviceState + ?Sized>(
        &mut self,
        code: &[i32],
        state: &mut S,
        arg0: i32,
        max_steps: u32,
    ) -> bool {
        let mut gprs = [0i32; 8];
        gprs[1] = arg0;
        let mut meth_addr = 0i32;
        let mut meth_incr = 0i32;
        let mut carry = false;
        let mut ignore_exit_flag = false;
        let mut op_code: i32 = 0;
        let mut pipe_op = code.first().copied().unwrap_or(0);
        let mut pc = 1usize;
        let mut exiting = false;
        let mut steps = 0u32;

        // Read the arguments through a slice cursor; the consumed ones are
        // dropped from the FIFO once the program finished.
        let args: &[FifoWord] = self.fifo.make_contiguous();
        let mut next_arg = 0usize;
        let mut fetch = || {
            let word = args.get(next_arg).map_or(0, |w| w.word);
            next_arg += 1;
            word
        };

        #[inline]
        const fn gpr(gprs: &[i32; 8], idx: usize) -> i32 {
            if idx != 0 { gprs[idx] } else { 0 }
        }

        loop {
            steps += 1;
            if steps > max_steps || pc >= code.len() {
                break;
            }
            // Zero after a branch to the start of the macro.
            let base_addr = pc.wrapping_sub(1);
            op_code = pipe_op;
            pipe_op = code[pc];
            pc += 1;

            let op = (op_code & 7) as u32;
            if op < 7 {
                let asg_op = ((op_code >> 4) & 7) as u32;
                let a = gpr(&gprs, ((op_code >> 11) & 7) as usize);
                let result = match op {
                    // AluReg
                    0 => {
                        let reg_op = ((op_code >> 17) & 0x1f) as u32;
                        let b = gpr(&gprs, ((op_code >> 14) & 7) as usize);
                        let a_u64 = u64::from(a as u32);
                        let b_u64 = u64::from(b as u32);
                        match reg_op {
                            0 => {
                                let r = a_u64.wrapping_add(b_u64);
                                carry = r > 0xffff_ffff;
                                r as i32
                            }
                            1 => {
                                let r = a_u64.wrapping_add(b_u64).wrapping_add(u64::from(carry));
                                carry = r > 0xffff_ffff;
                                r as i32
                            }
                            2 => {
                                let r = a_u64.wrapping_sub(b_u64);
                                carry = r < 0x1_0000_0000;
                                r as i32
                            }
                            3 => {
                                let r = a_u64.wrapping_sub(b_u64).wrapping_sub(u64::from(!carry));
                                carry = r < 0x1_0000_0000;
                                r as i32
                            }
                            8 => a ^ b,
                            9 => a | b,
                            10 => a & b,
                            11 => a & !b,
                            12 => !(a & b),
                            _ => 0,
                        }
                    }
                    // AddImmediate
                    1 => a.wrapping_add(op_code >> 14),
                    // BitfieldReplace / BitfieldExtractLslImm / BitfieldExtractLslReg
                    2..=4 => {
                        let bf_src_bit = (op_code >> 17) & 0x1f;
                        let bf_size = (op_code >> 22) & 0x1f;
                        let bf_dst_bit = (op_code >> 27) & 0x1f;
                        let bf_mask = (1i32 << bf_size).wrapping_sub(1);
                        let src = gpr(&gprs, ((op_code >> 14) & 7) as usize);
                        match op {
                            2 => {
                                let s =
                                    (src as u32).wrapping_shr(bf_src_bit as u32) as i32 & bf_mask;
                                (a & !bf_mask.wrapping_shl(bf_dst_bit as u32))
                                    | s.wrapping_shl(bf_dst_bit as u32)
                            }
                            3 => {
                                let s = (src as u32).wrapping_shr(a as u32) as i32 & bf_mask;
                                s.wrapping_shl(bf_dst_bit as u32)
                            }
                            _ => {
                                let s =
                                    (src as u32).wrapping_shr(bf_src_bit as u32) as i32 & bf_mask;
                                s.wrapping_shl(a as u32)
                            }
                        }
                    }
                    // ReadImmediate
                    5 => state.read(a.wrapping_add(op_code >> 14).wrapping_mul(4)),
                    _ => 0,
                };

                let dst = ((op_code >> 8) & 7) as usize;
                match asg_op {
                    // IgnoreAndFetch
                    0 => {
                        gprs[dst] = fetch();
                    }
                    // Move
                    1 => {
                        gprs[dst] = result;
                    }
                    // MoveAndSetMaddr
                    2 => {
                        gprs[dst] = result;
                        meth_addr = result & 0xfff;
                        meth_incr = (result >> 12) & 0x3f;
                    }
                    // FetchAndSend
                    3 => {
                        gprs[dst] = fetch();
                        state.write(meth_addr.wrapping_mul(4), result);
                        meth_addr = meth_addr.wrapping_add(meth_incr);
                    }
                    // MoveAndSend
                    4 => {
                        gprs[dst] = result;
                        state.write(meth_addr.wrapping_mul(4), result);
                        meth_addr = meth_addr.wrapping_add(meth_incr);
                    }
                    // FetchAndSetMaddr
                    5 => {
                        gprs[dst] = fetch();
                        meth_addr = result & 0xfff;
                        meth_incr = (result >> 12) & 0x3f;
                    }
                    // MoveAndSetMaddrThenFetchAndSend
                    6 => {
                        gprs[dst] = result;
                        meth_addr = result & 0xfff;
                        meth_incr = (result >> 12) & 0x3f;
                        let param = fetch();
                        state.write(meth_addr.wrapping_mul(4), param);
                        meth_addr = meth_addr.wrapping_add(meth_incr);
                    }
                    // MoveAndSetMaddrThenSendHigh
                    7 => {
                        gprs[dst] = result;
                        meth_addr = result & 0xfff;
                        meth_incr = (result >> 12) & 0x3f;
                        state.write(meth_addr.wrapping_mul(4), (result >> 12) & 0x3f);
                        meth_addr = meth_addr.wrapping_add(meth_incr);
                    }
                    _ => {}
                }
            } else {
                // Branch.
                let on_not_zero = ((op_code >> 4) & 1) != 0;
                let gpr_a = gpr(&gprs, ((op_code >> 11) & 7) as usize);
                let taken = if on_not_zero { gpr_a != 0 } else { gpr_a == 0 };

                if taken {
                    pc = (base_addr as i32 + (op_code >> 14)) as usize;
                    if pc >= code.len() {
                        break;
                    }
                    if (op_code & 0x20) != 0 {
                        op_code = pipe_op;
                        pipe_op = code[pc];
                        pc += 1;
                    } else {
                        ignore_exit_flag = true;
                    }
                    if exiting {
                        break;
                    }
                    continue;
                }
            }

            let exit = (op_code & 0x80) != 0 && !ignore_exit_flag;
            ignore_exit_flag = false;
            if exiting {
                break;
            }
            if exit {
                exiting = true;
            }
        }

        let consumed = next_arg;
        consume_arguments(&mut self.fifo, consumed);

        self.gprs = gprs;
        self.meth_addr = meth_addr;
        self.meth_incr = meth_incr;
        self.carry = carry;
        self.op_code = op_code;
        self.pipe_op = pipe_op;
        self.ignore_exit_flag = ignore_exit_flag;
        self.pc = pc;
        steps <= max_steps
    }

    /// Performs a GPU method call.
    fn send(state: &mut dyn IDeviceState, meth_addr: &mut i32, meth_incr: &mut i32, value: i32) {
        state.write(meth_addr.wrapping_mul(4), value);
        *meth_addr = meth_addr.wrapping_add(*meth_incr);
    }
}

impl IMacroEE for MacroInterpreter {
    fn fifo_mut(&mut self) -> &mut VecDeque<FifoWord> {
        &mut self.fifo
    }

    fn execute(&mut self, code: &[i32], state: &mut dyn IDeviceState, arg0: i32) {
        // Env-gated bring-up trace (cached once): the first steps plus a
        // periodic heartbeat, so a macro that never terminates shows its loop
        // shape (pc/opcode/gprs) instead of a silent hot thread.
        static METHOD_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *METHOD_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some()) {
            self.reset();
            self.gprs[1] = arg0;
            self.pc = 0;
            self.fetch_op_code(code);
            let mut steps = 0u64;
            loop {
                if steps < 48 || steps % 1_000_000 == 0 {
                    eprintln!(
                        "[mme-step] n={steps} pc={} opcode={:#010x} gprs={:x?} carry={}",
                        self.pc, self.op_code, self.gprs, self.carry
                    );
                }
                if !self.step(code, state) {
                    break;
                }
                steps += 1;
            }
            self.step(code, state);
            return;
        }

        self.execute_limited(code, state, arg0, MAX_STEPS);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mock device state for testing — just a register file.
    struct MockState {
        regs: [i32; 256],
    }

    impl MockState {
        fn new() -> Self {
            Self { regs: [0; 256] }
        }
    }

    impl IDeviceState for MockState {
        fn read(&self, offset: i32) -> i32 {
            let idx = (offset / 4) as usize;
            if idx < self.regs.len() {
                self.regs[idx]
            } else {
                0
            }
        }

        fn write(&mut self, offset: i32, data: i32) {
            let idx = (offset / 4) as usize;
            if idx < self.regs.len() {
                self.regs[idx] = data;
            }
        }
    }

    /// Encodes a macro instruction.
    ///
    /// Bits layout:
    /// - [2:0] ALU op (7 = branch)
    /// - [6:4] assignment op
    /// - [7]   exit flag
    /// - [10:8] dst register
    /// - [13:11] `gpr_a`
    /// - [31:14] immediate (for non-AluReg ops) / [16:14] `gpr_b` + [21:17] `alu_reg_op` (for `AluReg`)
    fn encode(
        alu_op: u32,
        asg_op: u32,
        exit: bool,
        dst: u32,
        gpr_a: u32,
        imm_or_gpr_b: u32,
    ) -> i32 {
        let mut v = alu_op & 7;
        v |= (asg_op & 7) << 4;
        if exit {
            v |= 0x80;
        }
        v |= (dst & 7) << 8;
        v |= (gpr_a & 7) << 11;
        v |= (imm_or_gpr_b & 0x3ffff) << 14;
        v as i32
    }

    /// Encodes an `AluReg` instruction with a specific register ALU operation.
    fn encode_alu_reg(
        alu_reg_op: u32,
        asg_op: u32,
        exit: bool,
        dst: u32,
        gpr_a: u32,
        gpr_b: u32,
    ) -> i32 {
        let mut v = 0u32; // AluReg = 0
        v |= (asg_op & 7) << 4;
        if exit {
            v |= 0x80;
        }
        v |= (dst & 7) << 8;
        v |= (gpr_a & 7) << 11;
        v |= (gpr_b & 7) << 14;
        v |= (alu_reg_op & 0x1f) << 17;
        v as i32
    }

    #[test]
    fn add_immediate_and_move() {
        // Program: R2 = R1 + 5, then exit.
        // R1 starts at arg0 = 10.
        // Instruction encoding: ALU op = AddImmediate(1), assign = Move(1), exit.
        let code = [
            encode(1, 1, true, 2, 1, 5), // R2 = R1 + 5 (move), exit
            0,
            0,
            0, // padding: pipe fill + delay slot
        ];

        let mut interp = MacroInterpreter::new();
        let mut state = MockState::new();
        interp.execute(&code, &mut state, 10);

        assert_eq!(interp.gprs[2], 15);
    }

    #[test]
    fn move_and_send() {
        // Program: compute R1 + 3, send to method address, then exit.
        // arg0 = 100, so R1 = 100. AddImmediate with imm=3 gives 103.
        // First set meth_addr: MoveAndSetMaddr(2), then MoveAndSend(4).
        let code = [
            // Instruction 0: R2 = R1 + 0 (AddImm, MoveAndSetMaddr) — sets meth_addr = 100
            encode(1, 2, false, 2, 1, 0),
            // Instruction 1: R3 = R1 + 3 (AddImm, MoveAndSend, exit) — sends 103 to meth_addr=100
            encode(1, 4, true, 3, 1, 3),
            0,
            0,
            0, // padding
        ];

        let mut interp = MacroInterpreter::new();
        let mut state = MockState::new();
        interp.execute(&code, &mut state, 100);

        // Check register 100 got written with 103.
        assert_eq!(state.regs[100], 103);
        assert_eq!(interp.gprs[3], 103);
    }

    #[test]
    fn alu_reg_xor() {
        // R1 = arg0 = 0xFF00, R2 = R1 + 0x00FF.
        // R3 = R1 XOR R2 = 0xFF00 ^ 0xFFFF = 0x00FF.
        let code = [
            // R2 = R1 + 0xFF (AddImm, Move)
            encode(1, 1, false, 2, 1, 0xFF),
            // R3 = R1 XOR R2 (AluReg, BitwiseExclusiveOr=8, Move, exit)
            encode_alu_reg(8, 1, true, 3, 1, 2),
            0,
            0,
            0, // padding
        ];

        let mut interp = MacroInterpreter::new();
        let mut state = MockState::new();
        interp.execute(&code, &mut state, 0xFF00u32 as i32);

        assert_eq!(interp.gprs[2], 0xFFFFu32 as i32);
        assert_eq!(interp.gprs[3], 0x00FF);
    }

    #[test]
    fn fetch_param_from_fifo() {
        // Program: IgnoreAndFetch(0) puts FIFO value in dst, then exit.
        let code = [
            encode(1, 0, true, 2, 0, 0), // R2 = fifo.pop(); (IgnoreAndFetch, AddImm with gprA=R0)
            0,
            0,
            0, // padding
        ];

        let mut interp = MacroInterpreter::new();
        let mut state = MockState::new();
        interp.fifo_mut().push_back(FifoWord::new(0, 42));
        interp.execute(&code, &mut state, 0);

        assert_eq!(interp.gprs[2], 42);
    }

    #[test]
    fn unconsumed_arguments_stay_queued_and_missing_ones_read_zero() {
        // R2 = fifo.pop(), R3 = fifo.pop() in the exit delay slot.
        let code = [
            encode(1, 0, true, 2, 0, 0),
            encode(1, 0, false, 3, 0, 0),
            0,
            0,
        ];

        let mut interp = MacroInterpreter::new();
        let mut state = MockState::new();
        for word in [7, 8, 9] {
            interp.fifo_mut().push_back(FifoWord::new(0, word));
        }

        interp.execute(&code, &mut state, 0);
        assert_eq!((interp.gprs[2], interp.gprs[3]), (7, 8));
        assert_eq!(interp.fifo_mut().len(), 1);

        // The leftover argument comes first, then the FIFO runs dry.
        interp.execute(&code, &mut state, 0);
        assert_eq!((interp.gprs[2], interp.gprs[3]), (9, 0));
        assert!(interp.fifo_mut().is_empty());
    }

    #[test]
    fn branch_on_zero() {
        // R1 = 0 (arg0=0). Branch if zero to PC+2.
        // If branch taken, skip the "R2 = 999" instruction.
        // After branch target, R3 = 0 + 7 = 7 and exit.
        let code = [
            // Instruction 0: Branch if R1 == 0, target = pc(0) + imm(2) = 2.
            // op = 7 (branch), bit 4 = 0 (on-zero), bit 5 = 1 (no delay), imm = 2
            (7u32 | (1 << 5) | (1 << 11) | (2 << 14)) as i32,
            // Instruction 1: R2 = 999 (should be skipped).
            encode(1, 1, true, 2, 0, 999),
            // Instruction 2: R3 = R0 + 7, exit.
            encode(1, 1, true, 3, 0, 7),
            0,
            0,
            0, // padding
        ];

        let mut interp = MacroInterpreter::new();
        let mut state = MockState::new();
        interp.execute(&code, &mut state, 0);

        // R2 should remain 0 (skipped), R3 = 7.
        assert_eq!(interp.gprs[2], 0);
        assert_eq!(interp.gprs[3], 7);
    }

    #[test]
    fn alu_carry_and_borrow_do_not_sign_extend_bit31() {
        let mut interp = MacroInterpreter::new();

        // 64-bit address calculation mirroring NVN's BindVertexBuffer macro:
        // start = 0x1_cc0a_0000, size = 0x00a0_0000 -> end = 0x1_cca9_ffff.
        let lo_sum = interp.get_alu_reg_result(0, 0xcc0a_0000_u32 as i32, 0x00a0_0000);
        assert_eq!(lo_sum as u32, 0xccaa_0000);
        assert!(!interp.carry, "0xcc0a_0000 + 0x00a0_0000 must not carry");
        let hi_sum = interp.get_alu_reg_result(1, 1, 0);
        assert_eq!(hi_sum as u32, 1);

        // Subtract 1 from 0x1_ccaa_0000 -> 0x1_cca9_ffff (no borrow -> carry=true).
        let lo_end = interp.get_alu_reg_result(2, lo_sum, 1);
        assert_eq!(lo_end as u32, 0xcca9_ffff);
        assert!(interp.carry, "0xccaa_0000 - 1 must not borrow");
        let hi_end = interp.get_alu_reg_result(3, hi_sum, 0);
        assert_eq!(hi_end as u32, 1);

        // Genuine unsigned overflow: 0xffff_0000 + 0x0002_0000 carries into hi.
        let lo_ovf = interp.get_alu_reg_result(0, 0xffff_0000_u32 as i32, 0x0002_0000);
        assert_eq!(lo_ovf as u32, 0x0001_0000);
        assert!(interp.carry);
        let hi_ovf = interp.get_alu_reg_result(1, 1, 0);
        assert_eq!(hi_ovf as u32, 2);

        // Genuine unsigned underflow: 0x0000_0000 - 1 borrows from hi.
        let lo_udf = interp.get_alu_reg_result(2, 0, 1);
        assert_eq!(lo_udf as u32, 0xffff_ffff);
        assert!(!interp.carry);
        let hi_udf = interp.get_alu_reg_result(3, 1, 0);
        assert_eq!(hi_udf as u32, 0);
    }
}
