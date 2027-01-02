// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Recognition of the jump tables that compilers emit for `switch` statements.
//!
//! Such code checks that the index is within the table, loads an offset from there,
//! and jumps to the sum of that and a base address:
//!
//! ```text
//! CMP  W8, #15
//! B.HI default
//! ADRP X9, table
//! ADD  X9, X9, :lo12:table
//! ADR  X10, cases            ; or the table is the base, too
//! LDRB W11, [X9, X8]         ; or LDRH, LDR, LDRSW
//! ADD  X10, X10, X11, LSL #2
//! BR   X10
//! ```
//!
//! The result is a prediction. Nothing here can tell whether the table is in
//! read-only memory, nor whether the `BR` is reached only through the code before it.
//! It must therefore never decide where a `BR` goes: the guest code still loads the
//! entry and computes the address, and a translated `BR` takes the shortcut to a case
//! only if that is the address it got (see
//! [`BranchTable`](crate::intermediate_repr::Instruction::BranchTable)).

use super::decoder::INSTRUCTION_SIZE;

/// How many instructions before a `BR` are searched for what sets up the jump. Loops
/// keep the addresses in registers that they set up front.
const LOOKBACK_INSTRUCTIONS: u64 = 256;

/// How close to the `BR` the `ADD` of the base and the offset is. Most `BR`s, foremost
/// those of PLT stubs, have none and are dismissed by that.
const TARGET_LOOKBACK_INSTRUCTIONS: u64 = 4;

/// Most cases of a jump table. Any others are left to the dispatcher.
const MAX_CASES: u64 = 256;

/// Register number of `XZR` and `SP`.
const ZERO_REGISTER: u32 = 31;

/// The cases of a `BR` that jumps through a table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JumpTable {
    /// Address of the instruction that loads the table entry.
    pub load_address: u64,
    /// The register whose low 32 bits index the table when that instruction runs.
    pub index_register: u8,
    /// Where the `BR` leads for each index, according to the table as it is now.
    pub targets: Vec<u64>,
}

/// What is known about the contents of a register.
#[derive(Debug, Clone, Copy)]
enum Value {
    /// Nothing, except that registers with the same number hold the same value.
    Unknown(u32),
    /// This address.
    Address(u64),
    /// The entry of a table.
    Entry(Entry),
    /// The sum of the base address and the offset in the entry of a table.
    Target { base: u64, offset: Offset },
}

/// An entry loaded from a table.
#[derive(Debug, Clone, Copy)]
struct Entry {
    load_address: u64,
    index_register: u32,
    /// Number of entries, given by the check of the index.
    count: u64,
    table: u64,
    size_log2: u32,
    sign_extends: bool,
}

/// A table entry extended and shifted like the operand of an `ADD`.
#[derive(Debug, Clone, Copy)]
struct Offset {
    entry: Entry,
    /// Extension in the encoding of `ADD` (extended register).
    option: u32,
    shift: u32,
}

/// Predict the cases of the `BR` at `branch_address` from the code that leads up to it.
///
/// `read` fetches the 32-bit word at a guest virtual address.
#[must_use]
pub fn find_jump_table(
    branch_address: u64,
    read: impl Fn(u64) -> Option<u32>,
) -> Option<JumpTable> {
    let register = (read(branch_address)? >> 5) & 0x1F;
    let before = |count: u64| {
        (1..=count)
            .map(|distance| branch_address.checked_sub(distance * INSTRUCTION_SIZE))
            .map_while(|address| Some((address?, read(address?)?)))
    };
    // ADD Xregister, Xn, Xm{, extend|shift}
    if !before(TARGET_LOOKBACK_INSTRUCTIONS)
        .any(|(_, word)| word & 0xFF00_001F == 0x8B00_0000 | register)
    {
        return None;
    }

    let mut code: Vec<(u64, u32)> = before(LOOKBACK_INSTRUCTIONS).collect();
    code.reverse();
    let mut registers = RegisterValues::new();
    for (address, word) in code {
        registers.execute(address, word);
    }
    let Value::Target { base, offset } = registers.get(register) else {
        return None;
    };
    Some(JumpTable {
        load_address: offset.entry.load_address,
        index_register: offset.entry.index_register as u8,
        targets: read_targets(base, offset, read)?,
    })
}

/// The addresses that `base` and the entries of the table behind `offset` add up to,
/// if they all can be instructions.
fn read_targets(base: u64, offset: Offset, read: impl Fn(u64) -> Option<u32>) -> Option<Vec<u64>> {
    let Entry {
        count,
        table,
        size_log2,
        sign_extends,
        ..
    } = offset.entry;
    (0..count.min(MAX_CASES))
        .map(|index| {
            let address = table.checked_add(index << size_log2)?;
            let in_word = address % INSTRUCTION_SIZE;
            let word = read(address - in_word)? >> (in_word * 8);
            let entry = extend(u64::from(word), size_log2 | (u32::from(sign_extends) << 2));
            let target = base.wrapping_add(extend(entry, offset.option) << offset.shift);
            (target % INSTRUCTION_SIZE == 0).then_some(target)
        })
        .collect()
}

/// Extend the low bits of `value` as given by `option` in the encoding of `ADD`
/// (extended register): bits 1:0 are the binary logarithm of the size in bytes, and
/// bit 2 is set for a sign extension.
const fn extend(value: u64, option: u32) -> u64 {
    let unused_bits = 64 - (8 << (option & 0b11));
    let value = value << unused_bits;
    if option & 0b100 == 0 {
        value >> unused_bits
    } else {
        (value as i64 >> unused_bits) as u64
    }
}

/// The values of all general-purpose registers in straight-line code.
struct RegisterValues {
    values: [Value; 32],
    next_number: u32,
    /// The value and the immediate last compared.
    compared: Option<(u32, u64)>,
    /// Numbers of the values known to be below a limit, and the limit.
    limits: Vec<(u32, u64)>,
}

impl RegisterValues {
    fn new() -> Self {
        Self {
            values: std::array::from_fn(|register| Value::Unknown(register as u32)),
            next_number: 32,
            compared: None,
            limits: Vec::new(),
        }
    }

    const fn get(&self, register: u32) -> Value {
        self.values[register as usize]
    }

    const fn set(&mut self, register: u32, value: Value) {
        self.values[register as usize] = value;
    }

    const fn forget(&mut self, register: u32) {
        self.set(register, Value::Unknown(self.next_number));
        self.next_number += 1;
    }

    /// Update the values for the instruction `word` at `address`, which did not branch.
    fn execute(&mut self, address: u64, word: u32) {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        if word & 0x1F00_0000 == 0x1000_0000 {
            // ADR, ADRP
            let immediate = i64::from((word as i32) << 8 >> 13 << 2 | (word >> 29 & 0b11) as i32);
            let value = if word >> 31 == 0 {
                address.wrapping_add_signed(immediate)
            } else {
                (address & !0xFFF).wrapping_add_signed(immediate << 12)
            };
            self.set(rd, Value::Address(value));
        } else if word & 0xFF80_0000 == 0x9100_0000 {
            // ADD Xd, Xn, #imm
            if let Value::Address(base) = self.get(rn) {
                self.set(rd, Value::Address(base.wrapping_add(add_immediate(word))));
            } else {
                self.forget(rd);
            }
        } else if word & 0x7FE0_FFE0 == 0x2A00_03E0 && rm != ZERO_REGISTER {
            // MOV d, m
            self.set(rd, self.get(rm));
        } else if word & 0xFFFF_FC00 == 0x9340_7C00 {
            // SXTW Xd, Wn
            self.set(rd, self.get(rn));
        } else if word & 0x7F80_001F == 0x7100_001F {
            // CMP n, #imm
            self.compared = match self.get(rn) {
                Value::Unknown(number) => Some((number, add_immediate(word))),
                _ => None,
            };
        } else if word & 0xFF00_001F == 0x5400_0008 {
            // B.HI
            if let Some((number, last)) = self.compared {
                self.limits.push((number, last + 1));
            }
        } else if word & 0x3F20_0C00 == 0x3820_0800 {
            self.load(address, word);
        } else if word & 0xFF00_0000 == 0x8B00_0000 {
            self.add(word);
        } else if word & 0xFC00_0000 == 0x9400_0000 || word & 0xFFFF_FC1F == 0xD63F_0000 {
            // BL, BLR
            for register in (0..=18).chain([30]) {
                self.forget(register);
            }
        } else if word & 0xFFFF_FC1F == 0xD65F_0000 {
            // RET: what follows may be another function.
            for register in 0..=30 {
                self.forget(register);
            }
        } else {
            for register in written_registers(word).into_iter().flatten() {
                self.forget(register);
            }
        }
    }

    /// `LDR{B,H,SB,SH,SW}` and `STR{B,H}` (register offset).
    fn load(&mut self, address: u64, word: u32) {
        let (rt, rn, rm) = (word & 0x1F, (word >> 5) & 0x1F, (word >> 16) & 0x1F);
        let size_log2 = word >> 30;
        let operation = (word >> 22) & 0b11;
        let is_scaled = word & (1 << 12) != 0;
        if operation == 0 {
            return; // A store.
        }
        let limit = |number| {
            let limit = self.limits.iter().rev().find(|(n, _)| *n == number);
            limit.map(|&(_, limit)| limit)
        };
        match (self.get(rn), self.get(rm)) {
            (Value::Address(table), Value::Unknown(number))
                if size_log2 < 3
                    && operation < 3
                    && (is_scaled || size_log2 == 0)
                    && table % (1 << size_log2) == 0
                    && rm != ZERO_REGISTER =>
            {
                if let Some(count) = limit(number) {
                    self.set(
                        rt,
                        Value::Entry(Entry {
                            load_address: address,
                            index_register: rm,
                            count,
                            table,
                            size_log2,
                            sign_extends: operation == 2,
                        }),
                    );
                    return;
                }
            }
            _ => {}
        }
        self.forget(rt);
    }

    /// `ADD Xd, Xn, Xm` (shifted or extended register).
    const fn add(&mut self, word: u32) {
        let (rd, rn, rm) = (word & 0x1F, (word >> 5) & 0x1F, (word >> 16) & 0x1F);
        let is_extended = word & (1 << 21) != 0;
        let (option, shift) = if is_extended {
            ((word >> 13) & 0b111, (word >> 10) & 0b111)
        } else {
            (0b011, (word >> 10) & 0x3F)
        };
        let value = match (self.get(rn), self.get(rm)) {
            // Shifts other than LSL
            _ if !is_extended && word & 0x00C0_0000 != 0 => None,
            (Value::Address(base), Value::Entry(entry)) => Some((base, entry, option, shift)),
            (Value::Entry(entry), Value::Address(base)) if option == 0b011 && shift == 0 => {
                Some((base, entry, option, shift))
            }
            _ => None,
        };
        if let Some((base, entry, option, shift)) = value {
            let offset = Offset {
                entry,
                option,
                shift,
            };
            self.set(rd, Value::Target { base, offset });
        } else {
            self.forget(rd);
        }
    }
}

/// The immediate operand of an `ADD` or `SUBS`.
const fn add_immediate(word: u32) -> u64 {
    let immediate = ((word >> 10) & 0xFFF) as u64;
    if word & (1 << 22) == 0 {
        immediate
    } else {
        immediate << 12
    }
}

/// The general-purpose registers that the instruction `word` writes, as far as this
/// shows in the class of the instruction. Base registers that are written back to are
/// left out.
const fn written_registers(word: u32) -> [Option<u32>; 2] {
    let first = Some(word & 0x1F);
    let is_vector = word & (1 << 26) != 0;
    match (word >> 25) & 0xF {
        // Branches and system instructions
        0b1010 | 0b1011 => [None; 2],
        // Loads and stores
        0b0100 | 0b0110 | 0b1100 | 0b1110 => {
            let is_pair = word & 0x3A00_0000 == 0x2800_0000;
            let is_store = if is_pair {
                word & (1 << 22) == 0
            } else {
                word & 0x3800_0000 == 0x3800_0000 && word & 0x00C0_0000 == 0
            };
            match (is_store || is_vector, is_pair) {
                (true, _) => [None; 2],
                (false, true) => [first, Some((word >> 10) & 0x1F)],
                (false, false) => [first, None],
            }
        }
        // Vector and floating-point data processing
        0b0111 | 0b1111 => [None; 2],
        _ => [first, None],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CODE: u64 = 0x1000;
    const TABLE: u64 = 0x2040;

    /// The jump table found for the last word of `code` at [`CODE`], given the bytes
    /// `table` at [`TABLE`].
    fn find(code: &[u32], table: &[u8]) -> Option<JumpTable> {
        let read = |address: u64| {
            if let Some(offset) = address.checked_sub(TABLE) {
                let bytes = table.get(offset as usize..)?.first_chunk()?;
                return Some(u32::from_le_bytes(*bytes));
            }
            code.get((address.checked_sub(CODE)? / 4) as usize).copied()
        };
        find_jump_table(CODE + (code.len() as u64 - 1) * 4, read)
    }

    #[test]
    fn word_tables_relative_to_themselves_are_found() {
        let code = [
            0x7100_0D1F, // CMP  W8, #3
            0x5400_0108, // B.HI
            0xB000_0009, // ADRP X9, 0x2000
            0x9101_0129, // ADD  X9, X9, #0x40
            0xB8A8_7928, // LDRSW X8, [X9, X8, LSL #2]
            0x8B09_0108, // ADD  X8, X8, X9
            0xD61F_0100, // BR   X8
        ];
        let targets = [0x1020u64, 0x1034, 0x1020, 0x2000];
        let table: Vec<u8> = targets
            .iter()
            .flat_map(|target| (*target as i32 - TABLE as i32).to_le_bytes())
            .collect();
        let expected = JumpTable {
            load_address: 0x1010,
            index_register: 8,
            targets: targets.to_vec(),
        };
        assert_eq!(find(&code, &table), Some(expected));

        // The same with the operands of the last ADD exchanged.
        let mut swapped = code;
        swapped[5] = 0x8B08_0128; // ADD X8, X9, X8
        assert_eq!(find(&swapped, &table).unwrap().targets, targets);

        // Entries that do not lead to instructions.
        assert_eq!(find(&code, &table[..12]), None, "unreadable");
        let mut misaligned = table;
        misaligned[4] += 2;
        assert_eq!(find(&code, &misaligned), None);
    }

    #[test]
    fn compressed_tables_are_found() {
        // LLVM: unsigned offsets in instructions.
        let bytes = [
            0x2A00_03E8, // MOV  W8, W0
            0x7100_0C1F, // CMP  W0, #3
            0x5400_0108, // B.HI
            0xB000_0009, // ADRP X9, 0x2000
            0x9101_0129, // ADD  X9, X9, #0x40
            0x1000_008A, // ADR  X10, 0x1024
            0x3868_692B, // LDRB W11, [X9, X8]
            0x8B0B_094A, // ADD  X10, X10, X11, LSL #2
            0xD61F_0140, // BR   X10
        ];
        let found = find(&bytes, &[0, 3, 1, 0xFF]).unwrap();
        assert_eq!(found.targets, [0x1024, 0x1030, 0x1028, 0x1024 + 0x3FC]);
        assert_eq!((found.load_address, found.index_register), (0x1018, 8));

        let mut halfwords = bytes;
        halfwords[6] = 0x7868_792B; // LDRH W11, [X9, X8, LSL #1]
        let table = [0, 0, 3, 0, 1, 0, 0, 1];
        let found = find(&halfwords, &table).unwrap();
        assert_eq!(found.targets, [0x1024, 0x1030, 0x1028, 0x1424]);

        // GCC: signed offsets in instructions.
        let mut signed = bytes;
        signed[6] = 0x3860_492B; // LDRB W11, [X9, W0, UXTW]
        signed[7] = 0x8B2B_894A; // ADD  X10, X10, W11, SXTB #2
        let found = find(&signed, &[0, 3, 1, 0xFF]).unwrap();
        assert_eq!(found.targets, [0x1024, 0x1030, 0x1028, 0x1020]);
        assert_eq!(found.index_register, 0);
    }

    #[test]
    fn addresses_set_up_before_other_code_are_found() {
        let code = [
            0xB000_0013, // ADRP X19, 0x2000
            0x9101_0273, // ADD  X19, X19, #0x40
            0x1000_0194, // ADR  X20, 0x1038
            0x9400_0100, // BL
            0xF940_0668, // LDR  X8, [X19, #8]
            0xA940_2FEA, // LDP  X10, X11, [SP]
            0x7100_051F, // CMP  W8, #1
            0xB900_03E8, // STR  W8, [SP]
            0x5400_0108, // B.HI
            0xB400_006A, // CBZ  X10
            0x3868_6A69, // LDRB W9, [X19, X8]
            0x8B09_0A89, // ADD  X9, X20, X9, LSL #2
            0xD61F_0120, // BR   X9
        ];
        let targets = find(&code, &[1, 2, 0, 0]).unwrap().targets;
        assert_eq!(targets, [0x103C, 0x1040]);

        // The callee may change these.
        let mut volatile = code;
        volatile[0] = 0xB000_0009; // ADRP X9, 0x2000
        volatile[1] = 0x9101_0129; // ADD  X9, X9, #0x40
        volatile[10] = 0x3868_6929; // LDRB W9, [X9, X8]
        assert_eq!(find(&volatile, &[1, 2, 0, 0]), None);
    }

    #[test]
    fn other_indirect_branches_have_no_table() {
        let code = [
            0x7100_0D1F, // CMP  W8, #3
            0x5400_0108, // B.HI
            0xB000_0009, // ADRP X9, 0x2000
            0x9101_0129, // ADD  X9, X9, #0x40
            0xB8A8_7928, // LDRSW X8, [X9, X8, LSL #2]
            0x8B09_0108, // ADD  X8, X8, X9
            0xD61F_0100, // BR   X8
        ];
        let table = [0; 16];
        assert!(find(&code, &table).is_some());
        for (index, word, name) in [
            (0, 0xD503_201Fu32, "no comparison"),
            (1, 0x5400_0101, "B.NE instead of B.HI"),
            (2, 0xF940_0009, "a table anywhere: LDR X9, [X0]"),
            (4, 0xF868_7928, "addresses: LDR X8, [X9, X8, LSL #3]"),
            (4, 0xB8A8_6928, "byte offsets: LDRSW X8, [X9, X8]"),
            (
                4,
                0xB8AA_7928,
                "an unchecked index: LDRSW X8, [X9, X10, LSL #2]",
            ),
            (5, 0x8B49_0108, "ADD X8, X8, X9, LSR #0"),
            (5, 0xD503_201F, "no sum"),
            (6, 0xD61F_0120, "another register: BR X9"),
        ] {
            let mut code = code;
            code[index] = word;
            assert_eq!(find(&code, &table), None, "{name}");
        }

        // A PLT stub.
        let stub = [0xB000_0010, 0xF940_2211, 0x9101_0210, 0xD61F_0220];
        assert_eq!(find(&stub, &table), None);
    }
}
