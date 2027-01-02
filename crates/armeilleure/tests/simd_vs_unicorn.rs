// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Strict differential tests for the SIMD/FP, crypto and structure load/store
//! emitters.
//!
//! Unlike the helpers in `jit_vs_unicorn.rs`, [`Pair`] never skips: the word must
//! decode to the expected instruction and must translate. It also compares every
//! register of both engines, plus `FPSR.QC`, so a stray write or a lost
//! saturation flag fails the test. Each encoding is compiled once and then run
//! over many operand sets.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::unreadable_literal
)]
mod common;

use armeilleure::decoders::{InstName, OpCodeTable};
use armeilleure::state::{NativeContext, V128};
use armeilleure::translation::{TranslatedFunction, Translator};
use common::UnicornAArch64;
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

/// `RET` (X30), which ends each translated block.
const RET: u32 = 0xD65F_03C0;
/// `FPSR.QC`.
const QC: u32 = 1 << 27;
/// `FPSR.{IDC, IXC, UFC, OFC, DZC, IOC}`.
const EXCEPTIONS: u32 = 0x9F;
/// `FPCR.FZ`.
const FZ: u32 = 1 << 24;
/// `FPCR.DN`.
const DN: u32 = 1 << 25;
/// Every rounding mode, and `FZ`.
const FPCRS: [u32; 5] = [0, 1 << 22, 2 << 22, 3 << 22, FZ];
/// Modes in which every NaN result is the default NaN.
const DN_FPCRS: [u32; 2] = [DN, FZ | DN];
/// Bytes of guest memory each engine sees.
const MEM_SIZE: usize = 256;
/// Register-field choices `(rd, rn, rm)`, covering every kind of aliasing.
const ALIASES: [(u32, u32, u32); 5] = [(0, 1, 2), (1, 1, 2), (2, 1, 2), (4, 3, 3), (5, 5, 5)];

type Q = (u64, u64);

/// A tiny deterministic PRNG (xorshift64*) so fuzzing is reproducible.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[(self.next() >> 33) as usize % from.len()]
    }

    /// 64 bits built from boundary values of one lane width, or plain noise.
    fn half(&mut self) -> u64 {
        const B8: [u8; 8] = [0, 1, 0x7F, 0x80, 0x81, 0xFF, 0x40, 0xC0];
        const B16: [u16; 10] = [
            0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0x4000, 0xC000, 0x7F, 0xFF80,
        ];
        const B32: [u32; 11] = [
            0,
            1,
            0x7FFF_FFFF,
            0x8000_0000,
            0x8000_0001,
            0xFFFF_FFFF,
            0x4000_0000,
            0xC000_0000,
            0x7FFF,
            0xFFFF_8000,
            0x0001_0000,
        ];
        const B64: [u64; 11] = [
            0,
            1,
            i64::MAX as u64,
            i64::MIN as u64,
            i64::MIN as u64 + 1,
            u64::MAX,
            1 << 62,
            3 << 62,
            0x7FFF_FFFF,
            0xFFFF_FFFF_8000_0000,
            1 << 32,
        ];
        match (self.next() >> 40) % 8 {
            0..=2 => self.next(),
            3 => u64::from_le_bytes(std::array::from_fn(|_| self.pick(&B8))),
            4 => (0..4).fold(0, |a, _| (a << 16) | u64::from(self.pick(&B16))),
            5 | 6 => (0..2).fold(0, |a, _| (a << 32) | u64::from(self.pick(&B32))),
            _ => self.pick(&B64),
        }
    }

    /// One FP value of this width: a special one, one of moderate size, or noise.
    fn fp(&mut self, bits: u32) -> u64 {
        let fraction = match bits {
            16 => 10,
            32 => 23,
            _ => 52,
        };
        let exponent_bits = bits - 1 - fraction;
        let infinity = ((1u64 << exponent_bits) - 1) << fraction;
        let bias = (1u64 << (exponent_bits - 1)) - 1;
        let one = bias << fraction;
        let quiet = 1 << (fraction - 1);
        let noise = self.next() >> (64 - bits);
        let low = noise & ((1 << fraction) - 1);
        let magnitude = match (self.next() >> 40) % 24 {
            0 | 1 => 0,
            2 => infinity,
            3 => infinity | quiet,
            4 => infinity | quiet | low,
            // Signaling unless `low` happens to have the quiet bit set.
            5 => infinity | 1 | (low & !quiet),
            6 => 1,
            7 => low,
            8 => (1 << fraction) - 1,
            9 => 1 << fraction,
            10 => infinity - 1,
            11 | 12 => one,
            13 => one + (1 << fraction),
            14 => one | quiet,
            // Exponents close enough to interact in an addition.
            15..=20 => ((bias - 3 + (noise >> fraction) % 7) << fraction) | low,
            _ => return noise,
        };
        magnitude | (self.next() >> 63) << (bits - 1)
    }

    /// 64 bits of FP lanes.
    fn fp_half(&mut self, bits: u32) -> u64 {
        (0..64 / bits).fold(0, |a, i| a | self.fp(bits) << (i * bits))
    }

    fn q(&mut self) -> Q {
        (self.half(), self.half())
    }
}

/// Register, flag and memory state shared by both engines.
#[derive(Clone)]
struct State {
    v: [Q; 32],
    x: [u64; 31],
    fpcr: u32,
    fpsr: u32,
    mem: Vec<u8>,
}

impl State {
    fn random(rng: &mut Rng) -> Self {
        Self {
            v: std::array::from_fn(|_| rng.q()),
            x: std::array::from_fn(|_| rng.half()),
            fpcr: 0,
            fpsr: 0,
            mem: (0..MEM_SIZE).map(|_| rng.next() as u8).collect(),
        }
    }

    /// Vector registers full of `bits`-wide floating-point values instead.
    fn random_fp(rng: &mut Rng, bits: u32) -> Self {
        let v = std::array::from_fn(|_| (rng.fp_half(bits), rng.fp_half(bits)));
        Self {
            v,
            ..Self::random(rng)
        }
    }

    const fn qc(&self) -> bool {
        self.fpsr & QC != 0
    }
}

/// How vector registers are compared.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Nan {
    /// Every bit must match.
    Exact,
    /// Lanes of this width (in bits) match if both are NaN.
    Any(u32),
}

fn is_nan_bits(value: u64, bits: u32) -> bool {
    match bits {
        16 => value & 0x7FFF > 0x7C00,
        32 => f32::from_bits(value as u32).is_nan(),
        64 => f64::from_bits(value).is_nan(),
        _ => unreachable!("FP lanes are 16, 32 or 64 bits"),
    }
}

fn half_matches(a: u64, b: u64, nan: Nan) -> bool {
    let Nan::Any(bits) = nan else {
        return a == b;
    };
    let mask = u64::MAX >> (64 - bits);
    (0..64 / bits).all(|i| {
        let (a, b) = ((a >> (i * bits)) & mask, (b >> (i * bits)) & mask);
        a == b || (is_nan_bits(a, bits) && is_nan_bits(b, bits))
    })
}

/// The Unicorn instance that all tests take turns to use.
///
/// On Windows every instance adds a process-wide exception handler through which
/// it grows its code buffer. Instances on several threads run each other's
/// handlers, even while another thread is destroying one, which crashes now and
/// then.
struct SharedUnicorn {
    emu: UnicornAArch64<'static>,
    /// The code that `emu` ran last.
    words: Vec<u32>,
}

// SAFETY: an instance is not tied to the thread that made it, and all access goes
// through the mutex.
unsafe impl Send for SharedUnicorn {}

impl SharedUnicorn {
    fn lock() -> MutexGuard<'static, Self> {
        static SHARED: LazyLock<Mutex<SharedUnicorn>> = LazyLock::new(|| {
            Mutex::new(SharedUnicorn {
                emu: UnicornAArch64::new_max(),
                words: Vec::new(),
            })
        });
        // Every run sets all the state it uses, so a failed test does no harm.
        SHARED.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Shared because setting one up costs far more than translating a few
/// instructions. It owns the code that every [`Pair::func`] points into.
static TRANSLATOR: LazyLock<Translator> = LazyLock::new(Translator::new);

/// One instruction sequence, compiled by the JIT.
struct Pair {
    words: Vec<u32>,
    func: TranslatedFunction,
    /// The FPSR bits to compare.
    fpsr_mask: u32,
}

impl Pair {
    fn new(words: &[u32]) -> Self {
        let code: Vec<u32> = words.iter().copied().chain([RET]).collect();
        let func = TRANSLATOR
            .translate_function(0, true, |a| code.get(usize::try_from(a / 4).ok()?).copied())
            .unwrap_or_else(|e| panic!("{words:08x?} does not translate: {e:?}"));
        Self {
            words: words.to_vec(),
            func,
            fpsr_mask: QC,
        }
    }

    /// Compare the cumulative FP exception flags as well.
    fn with_exceptions(mut self) -> Self {
        self.fpsr_mask |= EXCEPTIONS;
        self
    }

    /// Run the JIT code. Guest addresses in `addr_regs` start at guest VA 0.
    fn run_jit(&self, input: &State, addr_regs: &[usize]) -> State {
        let mut mem = input.mem.clone();
        let ctx = NativeContext::new();
        ctx.set_memory_base(mem.as_mut_ptr() as u64);
        for (i, &(lo, hi)) in input.v.iter().enumerate() {
            ctx.set_v(i, V128::from_u64(lo, hi));
        }
        for (i, &x) in input.x.iter().enumerate() {
            ctx.set_x(i, if addr_regs.contains(&i) { 0 } else { x });
        }
        ctx.set_fp_state(input.fpcr, 0x07C0_0000);
        ctx.set_fp_state(input.fpsr, QC | EXCEPTIONS);
        // SAFETY: guest ABI; `ctx` and `mem` outlive the call, and the generated
        // accesses stay inside `mem`.
        unsafe { self.func.execute(ctx.base_ptr()) };
        State {
            v: std::array::from_fn(|i| {
                let v = ctx.get_v(i);
                (v.extract_u64(0), v.extract_u64(1))
            }),
            x: std::array::from_fn(|i| ctx.get_x(i)),
            fpcr: input.fpcr,
            fpsr: ctx.get_fp_state(QC | EXCEPTIONS),
            mem,
        }
    }

    fn run_unicorn(
        &self,
        unicorn: &mut SharedUnicorn,
        input: &State,
        addr_regs: &[usize],
    ) -> State {
        let base = UnicornAArch64::data_base();
        let SharedUnicorn { emu, words } = unicorn;
        if *words != self.words {
            words.clone_from(&self.words);
            emu.flush_code();
        }
        for (i, &(lo, hi)) in input.v.iter().enumerate() {
            emu.set_q(i, lo, hi);
        }
        for (i, &x) in input.x.iter().enumerate() {
            emu.set_x(i, if addr_regs.contains(&i) { base } else { x });
        }
        emu.set_fpcr(input.fpcr);
        emu.set_fpsr(input.fpsr);
        emu.write_data(0, &input.mem);
        emu.run_opcodes(&self.words);
        State {
            v: std::array::from_fn(|i| emu.get_q(i)),
            x: std::array::from_fn(|i| {
                let x = emu.get_x(i);
                if addr_regs.contains(&i) {
                    x.wrapping_sub(base)
                } else {
                    x
                }
            }),
            fpcr: input.fpcr,
            fpsr: emu.get_fpsr() & (QC | EXCEPTIONS),
            mem: emu.read_data(0, input.mem.len()),
        }
    }

    /// Run both engines and require identical results. Returns the JIT's.
    fn check(&self, input: &State, addr_regs: &[usize], nan: Nan) -> State {
        self.check_with(&mut SharedUnicorn::lock(), input, addr_regs, nan)
    }

    fn check_with(
        &self,
        unicorn: &mut SharedUnicorn,
        input: &State,
        addr_regs: &[usize],
        nan: Nan,
    ) -> State {
        let jit = self.run_jit(input, addr_regs);
        let uni = self.run_unicorn(unicorn, input, addr_regs);
        for i in 0..32 {
            assert!(
                half_matches(jit.v[i].0, uni.v[i].0, nan)
                    && half_matches(jit.v[i].1, uni.v[i].1, nan),
                "{:08x?}: V{i} jit={:016x?} unicorn={:016x?}\n fpcr={:#x} inputs V0-V5={:016x?}",
                self.words,
                jit.v[i],
                uni.v[i],
                input.fpcr,
                &input.v[..6]
            );
        }
        // X30 is the RET target, which only the JIT block consumes.
        assert_eq!(jit.x[..30], uni.x[..30], "{:08x?}: X registers", self.words);
        assert_eq!(
            jit.fpsr & self.fpsr_mask,
            uni.fpsr & self.fpsr_mask,
            "{:08x?}: FPSR, fpcr={:#x} inputs V0-V5={:016x?}",
            self.words,
            input.fpcr,
            &input.v[..6]
        );
        assert_eq!(jit.mem, uni.mem, "{:08x?}: memory", self.words);
        jit
    }

    /// Check `rounds` random operand sets; returns how many of them set QC.
    fn fuzz(&self, rounds: usize, nan: Nan) -> usize {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ u64::from(self.words[0]));
        // Switching code is slow, so keep the emulator for all the rounds.
        let mut unicorn = SharedUnicorn::lock();
        (0..rounds)
            .filter(|_| {
                let input = State::random(&mut rng);
                self.check_with(&mut unicorn, &input, &[], nan).qc()
            })
            .count()
    }

    /// Check `rounds` sets of `bits`-wide FP operands under each of `fpcrs`.
    fn fuzz_fp(&self, bits: u32, rounds: usize, fpcrs: &[u32], nan: Nan) {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ u64::from(self.words[0]));
        let mut unicorn = SharedUnicorn::lock();
        for &fpcr in fpcrs {
            for _ in 0..rounds {
                let mut input = State::random_fp(&mut rng, bits);
                input.fpcr = fpcr;
                self.check_with(&mut unicorn, &input, &[], nan);
            }
        }
    }
}

/// Assert `word` decodes to `expected`, so a mis-encoded test cannot pass by
/// exercising some other instruction in both engines.
fn assert_decodes(word: u32, expected: InstName) {
    static TABLE: LazyLock<OpCodeTable> = LazyLock::new(OpCodeTable::new_a64);
    let got = TABLE.decode(0, word).inst_name();
    assert_eq!(got, expected, "{word:#010x} decoded as {got:?}");
}

/// Fuzz `word(rd, rn, rm)` under every register aliasing. Returns the QC count.
fn fuzz_rrr(name: InstName, rounds: usize, nan: Nan, word: impl Fn(u32, u32, u32) -> u32) -> usize {
    ALIASES
        .iter()
        .map(|&(rd, rn, rm)| {
            let word = word(rd, rn, rm);
            assert_decodes(word, name);
            Pair::new(&[word]).fuzz(rounds, nan)
        })
        .sum()
}

/// The FP counterpart of [`fuzz_rrr`], under each of `fpcrs`.
fn fuzz_rrr_fp(
    name: InstName,
    bits: u32,
    rounds: usize,
    fpcrs: &[u32],
    nan: Nan,
    word: impl Fn(u32, u32, u32) -> u32,
) {
    for (rd, rn, rm) in ALIASES {
        let word = word(rd, rn, rm);
        assert_decodes(word, name);
        Pair::new(&[word]).fuzz_fp(bits, rounds, fpcrs, nan);
    }
}

// ---------------------------------------------------------------------------
// Encodings
// ---------------------------------------------------------------------------

/// `0 Q U 01110 size 1 Rm opcode(6) Rn Rd` (three same / three different).
const fn three(q: u32, u: u32, size: u32, opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x0E20_0000
        | (q << 30)
        | (u << 29)
        | (size << 22)
        | (rm << 16)
        | (opcode << 10)
        | (rn << 5)
        | rd
}

/// The scalar counterpart of [`three`].
const fn three_s(u: u32, size: u32, opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    three(1, u, size, opcode, rd, rn, rm) | 0x1000_0000
}

/// `0 Q U 01111 immh:immb opcode(6) Rn Rd` (shift by immediate).
const fn shift_imm(q: u32, u: u32, imm7: u32, opcode: u32, rd: u32, rn: u32) -> u32 {
    0x0F00_0000 | (q << 30) | (u << 29) | (imm7 << 16) | (opcode << 10) | (rn << 5) | rd
}

/// The scalar counterpart of [`shift_imm`].
const fn shift_imm_s(u: u32, imm7: u32, opcode: u32, rd: u32, rn: u32) -> u32 {
    shift_imm(1, u, imm7, opcode, rd, rn) | 0x1000_0000
}

/// `0 Q U 01111 size L M Rm opcode(4) H 0 Rn Rd` (by element), for 16-bit
/// (`size` 1, `Rm` < 16) and 32-bit (`size` 2) elements.
const fn by_elem(
    q: u32,
    u: u32,
    size: u32,
    opcode: u32,
    index: u32,
    rd: u32,
    rn: u32,
    rm: u32,
) -> u32 {
    let (h, lm) = if size == 1 {
        (index >> 2, (index & 3) << 20)
    } else {
        (index >> 1, (index & 1) << 21)
    };
    0x0F00_0000
        | (q << 30)
        | (u << 29)
        | (size << 22)
        | lm
        | (rm << 16)
        | (opcode << 12)
        | (h << 11)
        | (rn << 5)
        | rd
}

/// The scalar counterpart of [`by_elem`].
const fn by_elem_s(u: u32, size: u32, opcode: u32, index: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    by_elem(1, u, size, opcode, index, rd, rn, rm) | 0x1000_0000
}

// ---------------------------------------------------------------------------
// Correctness fixes
// ---------------------------------------------------------------------------

#[test]
fn shift_right_immediate_64bit_covers_every_amount() {
    // (vector name, scalar name, U, opcode)
    let forms = [
        (InstName::Sshr_V, InstName::Sshr_S, 0, 0b000001),
        (InstName::Ushr_V, InstName::Ushr_S, 1, 0b000001),
        (InstName::Ssra_V, InstName::Ssra_S, 0, 0b000101),
        (InstName::Usra_V, InstName::Usra_S, 1, 0b000101),
        (InstName::Srshr_V, InstName::Srshr_S, 0, 0b001001),
        (InstName::Urshr_V, InstName::Urshr_S, 1, 0b001001),
        (InstName::Srsra_V, InstName::Srsra_S, 0, 0b001101),
        (InstName::Ursra_V, InstName::Ursra_S, 1, 0b001101),
    ];
    for (vector, scalar, u, opcode) in forms {
        for shift in [1, 2, 31, 32, 33, 62, 63, 64] {
            let (v, s) = (
                shift_imm(1, u, 128 - shift, opcode, 0, 1),
                shift_imm_s(u, 128 - shift, opcode, 0, 1),
            );
            assert_decodes(v, vector);
            assert_decodes(s, scalar);
            Pair::new(&[v]).fuzz(60, Nan::Exact);
            Pair::new(&[s]).fuzz(60, Nan::Exact);
        }
    }
}

#[test]
fn shift_right_immediate_64bit_known_values() {
    let run = |word: u32, n: u64, d: u64| {
        let mut state = State::random(&mut Rng(1));
        state.v[1] = (n, n);
        state.v[0] = (d, d);
        Pair::new(&[word]).check(&state, &[], Nan::Exact).v[0].0
    };
    let (sshr, srshr) = (0b000001, 0b001001);
    // URSHR D0, D1, #1: the carry out of bit 63 must survive.
    assert_eq!(run(shift_imm_s(1, 127, srshr, 0, 1), u64::MAX, 0), 1 << 63);
    // URSHR #64 keeps only the rounding bit; SRSHR #64 is always zero.
    assert_eq!(run(shift_imm_s(1, 64, srshr, 0, 1), 1 << 63, 0), 1);
    assert_eq!(run(shift_imm_s(1, 64, srshr, 0, 1), (1 << 63) - 1, 0), 0);
    assert_eq!(run(shift_imm_s(0, 64, srshr, 0, 1), u64::MAX, 0), 0);
    assert_eq!(run(shift_imm_s(0, 64, srshr, 0, 1), 1 << 63, 0), 0);
    // SSHR #64 is a sign fill; USHR #64 is zero.
    assert_eq!(run(shift_imm_s(0, 64, sshr, 0, 1), 1 << 63, 0), u64::MAX);
    assert_eq!(run(shift_imm_s(0, 64, sshr, 0, 1), 5, 0), 0);
    assert_eq!(run(shift_imm_s(1, 64, sshr, 0, 1), u64::MAX, 0), 0);
    // URSRA D0, D1, #1 accumulates the corrected value.
    assert_eq!(
        run(shift_imm_s(1, 127, 0b001101, 0, 1), u64::MAX, 7),
        (1 << 63) + 7
    );
}

#[test]
fn saturating_rounding_narrow_from_64bit_matches() {
    // (vector name, scalar name, U, opcode)
    for (name, scalar, u, opcode) in [
        (InstName::Sqrshrn_V, InstName::Sqrshrn_S, 0, 0b100111),
        (InstName::Uqrshrn_V, InstName::Uqrshrn_S, 1, 0b100111),
        (InstName::Sqrshrun_V, InstName::Sqrshrun_S, 1, 0b100011),
    ] {
        let mut saturated = 0;
        for shift in [1, 2, 16, 31, 32] {
            for q in [0, 1] {
                let word = shift_imm(q, u, 64 - shift, opcode, 0, 1);
                assert_decodes(word, name);
                saturated += Pair::new(&[word]).fuzz(60, Nan::Exact);
            }
            let word = shift_imm_s(u, 64 - shift, opcode, 0, 1);
            assert_decodes(word, scalar);
            Pair::new(&[word]).fuzz(60, Nan::Exact);
        }
        assert!(saturated > 0, "{name:?} never saturated");
    }
}

#[test]
fn sqshlu_matches_at_every_element_size() {
    for size in 0..4u32 {
        let bits = 8 << size;
        for shift in [0, 1, bits / 2, bits - 2, bits - 1] {
            let scalar = shift_imm_s(1, bits + shift, 0b011001, 0, 1);
            assert_decodes(scalar, InstName::Sqshlu_Si);
            assert!(Pair::new(&[scalar]).fuzz(100, Nan::Exact) > 0);
            for q in [0, 1] {
                if size == 3 && q == 0 {
                    continue;
                }
                let word = shift_imm(q, 1, bits + shift, 0b011001, 0, 1);
                assert_decodes(word, InstName::Sqshlu_Vi);
                assert!(Pair::new(&[word]).fuzz(100, Nan::Exact) > 0);
            }
        }
    }
}

#[test]
fn sqshlu_64bit_known_values() {
    let run = |shift: u32, n: u64| {
        let mut state = State::random(&mut Rng(1));
        state.v[1] = (n, 0);
        let word = shift_imm_s(1, 64 + shift, 0b011001, 0, 1);
        let out = Pair::new(&[word]).check(&state, &[], Nan::Exact);
        (out.v[0], out.qc())
    };
    assert_eq!(run(0, u64::MAX), ((0, 0), true));
    assert_eq!(run(1, i64::MIN as u64), ((0, 0), true));
    assert_eq!(run(0, 5), ((5, 0), false));
    assert_eq!(run(1, i64::MAX as u64), ((u64::MAX - 1, 0), false));
    assert_eq!(run(2, i64::MAX as u64), ((u64::MAX, 0), true));
    assert_eq!(run(63, 1), ((1 << 63, 0), false));
    assert_eq!(run(63, 2), ((u64::MAX, 0), true));
}

#[test]
fn crc32x_ignores_the_upper_half_of_the_accumulator() {
    for (word, name) in [
        (0x9AC2_4C20, InstName::Crc32x),
        (0x9AC2_5C20, InstName::Crc32cx),
        (0x1AC2_4820, InstName::Crc32w),
        (0x1AC2_5820, InstName::Crc32cw),
        (0x1AC2_4020, InstName::Crc32b),
        (0x1AC2_5420, InstName::Crc32ch),
    ] {
        assert_decodes(word, name);
        let pair = Pair::new(&[word]);
        pair.fuzz(200, Nan::Exact);

        let mut state = State::random(&mut Rng(3));
        (state.x[1], state.x[2]) = (0x1234_5678, 0x0123_4567_89AB_CDEF);
        let clean = pair.check(&state, &[], Nan::Exact).x[0];
        state.x[1] |= 0xDEAD_BEEF << 32;
        assert_eq!(pair.check(&state, &[], Nan::Exact).x[0], clean);
    }
}

#[test]
fn variable_shifts_read_rn31_as_zero() {
    for (opcode, name) in [
        (0b001000, InstName::Lslv),
        (0b001001, InstName::Lsrv),
        (0b001010, InstName::Asrv),
        (0b001011, InstName::Rorv),
    ] {
        for sf in [0u32, 1] {
            let word = 0x1AC0_0000 | (sf << 31) | (2 << 16) | (opcode << 10) | (31 << 5);
            assert_decodes(word, name);
            let mut state = State::random(&mut Rng(5));
            (state.x[2], state.x[5]) = (3, 0x1234_5670_1234_5670);
            // MOV SP, X5 first, so a read of SP would be visible.
            let out = Pair::new(&[0x9100_00BF, word]).check(&state, &[], Nan::Exact);
            assert_eq!(out.x[0], 0, "{name:?} read SP");
        }
    }
}

/// `(name, by-element name, opcode, by-element opcode)` of the vector forms.
const SQD_LONG: [(InstName, InstName, u32, u32); 3] = [
    (InstName::Sqdmlal_V, InstName::Sqdmlal_Ve, 0b100100, 0b0011),
    (InstName::Sqdmlsl_V, InstName::Sqdmlsl_Ve, 0b101100, 0b0111),
    (InstName::Sqdmull_V, InstName::Sqdmull_Ve, 0b110100, 0b1011),
];

#[test]
fn sqdmlal_sqdmlsl_sqdmull_saturate_twice_and_set_qc() {
    for (name, name_e, opcode, opcode_e) in SQD_LONG {
        for size in [1, 2] {
            for q in [0, 1] {
                assert!(
                    fuzz_rrr(name, 100, Nan::Exact, |d, n, m| three(
                        q, 0, size, opcode, d, n, m
                    )) > 0
                );
                for index in [0, (8 >> size) - 1] {
                    fuzz_rrr(name_e, 60, Nan::Exact, |d, n, m| {
                        by_elem(q, 0, size, opcode_e, index, d, n, m)
                    });
                }
            }
        }
    }
}

#[test]
fn sqdmlal_known_values() {
    // MIN * MIN * 2 saturates to MAX before the accumulator is applied, so a
    // negative accumulator must see MAX, not 1 << 31.
    let mut state = State::random(&mut Rng(1));
    state.v[1] = (0x8000, 0);
    state.v[2] = (0x8000, 0);
    state.v[0] = (0xFFFF_FFFF, 0);
    let run = |opcode: u32| {
        let out = Pair::new(&[three(0, 0, 1, opcode, 0, 1, 2)]).check(&state, &[], Nan::Exact);
        (out.v[0].0 as u32, out.qc())
    };
    assert_eq!(run(0b110100), (0x7FFF_FFFF, true));
    assert_eq!(run(0b100100), (0x7FFF_FFFE, true));
    assert_eq!(run(0b101100), (0x8000_0000, true));
}

// ---------------------------------------------------------------------------
// Integer identity folds
// ---------------------------------------------------------------------------

#[test]
fn mov_register_and_bitmask_immediate_match() {
    for (name, word) in [
        // MOV X0, X1 / MOV W0, W1 / MOV X0, XZR / MOV XZR, X1.
        (InstName::Orr, 0xAA01_03E0),
        (InstName::Orr, 0x2A01_03E0),
        (InstName::Orr, 0xAA1F_03E0),
        (InstName::Orr, 0xAA01_03FF),
        // ORR X0, XZR, X1, LSL #3 / ROR #64-1; ORR W0, WZR, W1, ASR #5.
        (InstName::Orr, 0xAA01_0FE0),
        (InstName::Orr, 0xAAC1_FFE0),
        (InstName::Orr, 0x2A81_17E0),
        // MOV X0, #0x5555555555555555 / MOV W0, #0xFF; ORR X0, X1, X2 stays.
        (InstName::Orr, 0xB200_F3E0),
        (InstName::Orr, 0x3200_1FE0),
        (InstName::Orr, 0xAA02_0020),
    ] {
        assert_decodes(word, name);
        Pair::new(&[word]).fuzz(50, Nan::Exact);
    }
    // MOV SP, #0xFF; MOV X0, SP: a bitmask-immediate Rd of 31 is SP.
    let out =
        Pair::new(&[0xB240_1FFF, 0x9100_03E0]).check(&State::random(&mut Rng(1)), &[], Nan::Exact);
    assert_eq!(out.x[0], 0xFF);
}

#[test]
fn multiply_with_and_without_accumulator_matches() {
    // (name, sf:op bits, o0)
    for (name, base) in [
        (InstName::Madd, 0x9B00_0000u32),
        (InstName::Madd, 0x1B00_0000),
        (InstName::Msub, 0x9B00_8000),
        (InstName::Msub, 0x1B00_8000),
        (InstName::Smaddl, 0x9B20_0000),
        (InstName::Smsubl, 0x9B20_8000),
        (InstName::Umaddl, 0x9BA0_0000),
        (InstName::Umsubl, 0x9BA0_8000),
    ] {
        for ra in [31, 3, 0] {
            let word = base | (2 << 16) | (ra << 10) | (1 << 5);
            assert_decodes(word, name);
            Pair::new(&[word]).fuzz(60, Nan::Exact);
        }
    }
}

#[test]
fn cset_and_csetm_match_for_every_condition() {
    const MSR_NZCV_X1: u32 = 0xD51B_4201;
    const CMP_X1_X2: u32 = 0xEB02_003F;
    const ADDS_W4_W1_W2: u32 = 0x2B02_0024;
    const FCMP_D1_D2: u32 = 0x1E62_2020;
    for cond in 0..16u32 {
        for sf in [0u32, 1] {
            for (name, base) in [
                (InstName::Csinc, 0x1A80_0400),
                (InstName::Csinv, 0x5A80_0000),
                (InstName::Csel, 0x1A80_0000),
                (InstName::Csneg, 0x5A80_0400),
            ] {
                let word = base | (sf << 31) | (31 << 16) | (cond << 12) | (31 << 5);
                assert_decodes(word, name);
                for setter in [CMP_X1_X2, ADDS_W4_W1_W2, FCMP_D1_D2] {
                    Pair::new(&[setter, word]).fuzz(25, Nan::Exact);
                }
                // Flags of unknown origin, in all 16 combinations.
                let pair = Pair::new(&[MSR_NZCV_X1, word]);
                let mut state = State::random(&mut Rng(1));
                for nzcv in 0..16u64 {
                    state.x[1] = nzcv << 28;
                    pair.check(&state, &[], Nan::Exact);
                }
            }
        }
    }
}

#[test]
fn sbfx_and_sbfiz_match_at_every_position() {
    for (sf, bits) in [(0u32, 32u32), (1, 64)] {
        for immr in (0..bits).step_by(3).chain([bits - 1]) {
            for imms in (0..bits).step_by(5).chain([7, 15, 31, bits - 1]) {
                let word =
                    0x1300_0000 | (sf << 31) | (sf << 22) | (immr << 16) | (imms << 10) | (1 << 5);
                assert_decodes(word, InstName::Sbfm);
                Pair::new(&[word]).fuzz(8, Nan::Exact);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Crypto
// ---------------------------------------------------------------------------

/// `AESE`, `AESD`, `AESMC` or `AESIMC` (`opcode` 4 to 7).
const fn aes(opcode: u32, rd: u32, rn: u32) -> u32 {
    0x4E28_0800 | (opcode << 12) | (rn << 5) | rd
}

#[test]
fn aes_rounds_match_fused_and_separate() {
    const E: u32 = 4;
    const D: u32 = 5;
    const MC: u32 = 6;
    const IMC: u32 = 7;
    for (opcode, name) in [
        (E, InstName::Aese_V),
        (D, InstName::Aesd_V),
        (MC, InstName::Aesmc_V),
        (IMC, InstName::Aesimc_V),
    ] {
        assert_decodes(aes(opcode, 0, 1), name);
        Pair::new(&[aes(opcode, 0, 1)]).fuzz(50, Nan::Exact);
    }
    for words in [
        // Fusible pairs, including a round whose key is its own state.
        vec![aes(E, 0, 1), aes(MC, 0, 0)],
        vec![aes(D, 0, 1), aes(IMC, 0, 0)],
        vec![aes(E, 2, 2), aes(MC, 2, 2)],
        // Three rounds back to back, as in AES-CTR inner loops.
        vec![
            aes(E, 0, 1),
            aes(MC, 0, 0),
            aes(E, 0, 2),
            aes(MC, 0, 0),
            aes(E, 0, 3),
        ],
        // Not fusible: a live intermediate, another register, the wrong mix.
        vec![aes(E, 0, 1), aes(MC, 2, 0)],
        vec![aes(E, 0, 1), aes(MC, 0, 2)],
        vec![aes(E, 0, 1), aes(MC, 2, 2)],
        vec![aes(E, 0, 1), aes(IMC, 0, 0)],
        vec![aes(D, 0, 1), aes(MC, 0, 0)],
        // The mark must not leak to a later mix.
        vec![aes(E, 0, 1), aes(MC, 0, 0), aes(MC, 0, 0)],
        vec![aes(D, 0, 1), aes(IMC, 0, 0), aes(IMC, 3, 0)],
    ] {
        Pair::new(&words).fuzz(40, Nan::Exact);
    }
}

#[test]
fn aes_mix_reached_by_a_branch_is_not_fused_away() {
    // CBZ X1, #8 ; AESE V0, V1 ; AESMC V0, V0
    let pair = Pair::new(&[0xB400_0041, aes(4, 0, 1), aes(6, 0, 0)]);
    let mut state = State::random(&mut Rng(1));
    for x1 in [0, 1] {
        state.x[1] = x1;
        pair.check(&state, &[], Nan::Exact);
    }
}

#[test]
fn pmull_64bit_matches_for_both_halves() {
    for q in [0, 1] {
        fuzz_rrr(InstName::Pmull_V, 60, Nan::Exact, |d, n, m| {
            three(q, 0, 3, 0b111000, d, n, m)
        });
    }
}

// ---------------------------------------------------------------------------
// Packed integer arithmetic
// ---------------------------------------------------------------------------

/// Register widths `q` and element sizes `0..count`, without the reserved
/// one-lane `.1D` arrangement.
fn arrangements(count: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..2)
        .flat_map(move |q| (0..count).map(move |size| (q, size)))
        .filter(|&a| a != (0, 3))
}

/// Register widths and the element sizes that have by-element forms.
const ELEM_ARRANGEMENTS: [(u32, u32); 4] = [(0, 1), (0, 2), (1, 1), (1, 2)];

#[test]
fn saturating_add_and_sub_match_at_every_element_size() {
    for (name, u, opcode) in [
        (InstName::Sqadd_V, 0, 0b000011),
        (InstName::Uqadd_V, 1, 0b000011),
        (InstName::Sqsub_V, 0, 0b001011),
        (InstName::Uqsub_V, 1, 0b001011),
    ] {
        for (q, size) in arrangements(4) {
            let qc = fuzz_rrr(name, 150, Nan::Exact, |d, n, m| {
                three(q, u, size, opcode, d, n, m)
            });
            assert!(qc > 0, "{name:?} q={q} size={size} never saturated");
        }
    }
}

#[test]
fn saturating_add_known_values_and_sticky_qc() {
    let run = |word: u32, n: Q, m: Q, qc: bool| {
        let mut input = State::random(&mut Rng(1));
        input.v[1] = n;
        input.v[2] = m;
        input.fpsr = if qc { QC } else { 0 };
        let out = Pair::new(&[word]).check(&input, &[], Nan::Exact);
        (out.v[0], out.qc())
    };
    let sqadd_16b = three(1, 0, 0, 0b000011, 0, 1, 2);
    // Low lanes: 0x7F + 1, 0x80 + 0xFF, 1 + 1.
    let (n, m) = ((0x0001_807F, 0), (0x0001_FF01, 0));
    assert_eq!(run(sqadd_16b, n, m, false), ((0x0002_807F, 0), true));
    // Nothing saturates: QC keeps its old value.
    assert_eq!(run(sqadd_16b, (1, 2), (3, 4), false), ((4, 6), false));
    assert_eq!(run(sqadd_16b, (1, 2), (3, 4), true), ((4, 6), true));
    // The ignored upper half of a 64-bit vector must not set QC.
    let sqadd_8b = three(0, 0, 0, 0b000011, 0, 1, 2);
    assert_eq!(run(sqadd_8b, (1, 0x7F), (1, 0x7F), false), ((2, 0), false));
    let uqsub_2d = three(1, 1, 3, 0b001011, 0, 1, 2);
    assert_eq!(
        run(uqsub_2d, (0, u64::MAX), (1, 1), false),
        ((0, u64::MAX - 1), true)
    );
}

#[test]
fn saturating_narrow_matches_at_every_element_size() {
    for (name, u, opcode) in [
        (InstName::Sqxtn_V, 0, 0b010010),
        (InstName::Uqxtn_V, 1, 0b010010),
        (InstName::Sqxtun_V, 1, 0b001010),
    ] {
        for (q, size) in arrangements(3) {
            let qc = fuzz_rrr(name, 150, Nan::Exact, |d, n, _| {
                three(q, u, size, opcode, d, n, 1)
            });
            assert!(qc > 0, "{name:?} q={q} size={size} never saturated");
        }
    }
}

#[test]
fn doubling_multiply_high_matches() {
    for (name, name_elem, u, opcode_elem) in [
        (InstName::Sqdmulh_V, InstName::Sqdmulh_Ve, 0, 0b1100),
        (InstName::Sqrdmulh_V, InstName::Sqrdmulh_Ve, 1, 0b1101),
    ] {
        for (q, size) in ELEM_ARRANGEMENTS {
            let qc = fuzz_rrr(name, 200, Nan::Exact, |d, n, m| {
                three(q, u, size, 0b101101, d, n, m)
            });
            assert!(qc > 0, "{name:?} q={q} size={size} never saturated");
            for index in 0..16 >> size {
                fuzz_rrr(name_elem, 60, Nan::Exact, |d, n, m| {
                    by_elem(q, 0, size, opcode_elem, index, d, n, m)
                });
            }
        }
    }
}

#[test]
fn sqrdmulh_16bit_known_values() {
    let mut input = State::random(&mut Rng(1));
    // MIN * MIN saturates; 1 * 0x4000 is exactly half and rounds up; the
    // next-smaller product rounds down; -1 * 0x4000 is exactly -half.
    input.v[1] = (0xFFFF_0001_0001_8000, 0);
    input.v[2] = (0x4000_3FFF_4000_8000, 0);
    let word = three(1, 1, 1, 0b101101, 0, 1, 2);
    let out = Pair::new(&[word]).check(&input, &[], Nan::Exact);
    assert_eq!(out.v[0], (0x0000_0000_0001_7FFF, 0));
    assert!(out.qc());
}

#[test]
fn dot_product_matches() {
    for (name, name_elem, u) in [
        (InstName::Sdot_V, InstName::Sdot_Ve, 0),
        (InstName::Udot_V, InstName::Udot_Ve, 1),
    ] {
        for q in 0..2 {
            fuzz_rrr(name, 300, Nan::Exact, |d, n, m| {
                three(q, u, 2, 0b100101, d, n, m) ^ (1 << 21)
            });
            for index in 0..4 {
                fuzz_rrr(name_elem, 100, Nan::Exact, |d, n, m| {
                    by_elem(q, u, 2, 0b1110, index, d, n, m)
                });
            }
        }
    }
}

#[test]
fn dot_product_extreme_values() {
    let run = |u: u32, n: u8, m: u8| {
        let mut input = State::random(&mut Rng(1));
        input.v[0] = (0, 0);
        input.v[1] = (u64::from_ne_bytes([n; 8]), u64::from_ne_bytes([n; 8]));
        input.v[2] = (u64::from_ne_bytes([m; 8]), u64::from_ne_bytes([m; 8]));
        let word = three(1, u, 2, 0b100101, 0, 1, 2) ^ (1 << 21);
        let out = Pair::new(&[word]).check(&input, &[], Nan::Exact);
        out.v[0].0 as u32 as i32
    };
    assert_eq!(run(1, 0xFF, 0xFF), 4 * 255 * 255);
    assert_eq!(run(0, 0x80, 0x80), 4 * 128 * 128);
    assert_eq!(run(0, 0x80, 0x7F), -4 * 128 * 127);
}

#[test]
fn abs_and_rounding_halving_add_match() {
    for (q, size) in arrangements(4) {
        fuzz_rrr(InstName::Abs_V, 100, Nan::Exact, |d, n, _| {
            three(q, 0, size, 0b101110, d, n, 0)
        });
    }
    for (name, u) in [(InstName::Srhadd_V, 0), (InstName::Urhadd_V, 1)] {
        for (q, size) in arrangements(3) {
            fuzz_rrr(name, 200, Nan::Exact, |d, n, m| {
                three(q, u, size, 0b000101, d, n, m)
            });
        }
    }
}

#[test]
fn across_vector_reductions_match() {
    for (name, u, rm, opcode) in [
        (InstName::Addv_V, 0, 17, 0b101110),
        (InstName::Smaxv_V, 0, 16, 0b101010),
        (InstName::Umaxv_V, 1, 16, 0b101010),
        (InstName::Sminv_V, 0, 17, 0b101010),
        (InstName::Uminv_V, 1, 17, 0b101010),
    ] {
        for (q, size) in [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)] {
            fuzz_rrr(name, 150, Nan::Exact, |d, n, _| {
                three(q, u, size, opcode, d, n, rm)
            });
        }
    }
}

#[test]
fn integer_multiplies_match_vector_and_by_element() {
    for (name, u, opcode) in [
        (InstName::Mul_V, 0, 0b100111),
        (InstName::Mla_V, 0, 0b100101),
        (InstName::Mls_V, 1, 0b100101),
        (InstName::Smull_V, 0, 0b110000),
        (InstName::Umull_V, 1, 0b110000),
        (InstName::Smlal_V, 0, 0b100000),
        (InstName::Umlal_V, 1, 0b100000),
        (InstName::Smlsl_V, 0, 0b101000),
        (InstName::Umlsl_V, 1, 0b101000),
    ] {
        for (q, size) in arrangements(3) {
            fuzz_rrr(name, 80, Nan::Exact, |d, n, m| {
                three(q, u, size, opcode, d, n, m)
            });
        }
    }
    for (name, u, opcode) in [
        (InstName::Mul_Ve, 0, 0b1000),
        (InstName::Mla_Ve, 1, 0b0000),
        (InstName::Mls_Ve, 1, 0b0100),
        (InstName::Smull_Ve, 0, 0b1010),
        (InstName::Umull_Ve, 1, 0b1010),
        (InstName::Smlal_Ve, 0, 0b0010),
        (InstName::Umlal_Ve, 1, 0b0010),
        (InstName::Smlsl_Ve, 0, 0b0110),
        (InstName::Umlsl_Ve, 1, 0b0110),
    ] {
        for (q, size) in ELEM_ARRANGEMENTS {
            for index in 0..16 >> size {
                fuzz_rrr(name, 40, Nan::Exact, |d, n, m| {
                    by_elem(q, u, size, opcode, index, d, n, m)
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Newly decoded instructions
// ---------------------------------------------------------------------------

#[test]
fn pac_with_zero_modifier_is_a_no_op() {
    // PACIZA, PACIZB, PACDZA, PACDZB, AUTIZA, AUTIZB, AUTDZA, AUTDZB X3.
    for opcode in 0b001000..=0b001111 {
        let word = 0xDAC1_03E3 | (opcode << 10);
        assert_decodes(word, InstName::Nop);
        let input = State::random(&mut Rng(7));
        let out = Pair::new(&[word]).check(&input, &[], Nan::Exact);
        assert_eq!(out.x[3], input.x[3]);
    }
}

#[test]
fn ldraa_and_ldrab_match_for_both_offset_signs() {
    // ADD X1, X1, #128, so that negative offsets stay inside memory.
    let add = 0x9102_0021;
    for (b_key, offset, wback) in
        (0..16).map(|i| (i & 1, [-128, -8, 0, 120][i as usize >> 2], i >> 1 & 1))
    {
        let simm10 = (offset / 8) as u32;
        let word = 0xF820_0400
            | (b_key << 23)
            | (simm10 >> 9 & 1) << 22
            | (simm10 & 0x1FF) << 12
            | (wback << 11)
            | (1 << 5)
            | 2;
        assert_decodes(word, InstName::Ldr);
        let input = State::random(&mut Rng(7));
        let out = Pair::new(&[add, word]).check(&input, &[1], Nan::Exact);
        let address = (128 + offset) as usize;
        let expected = u64::from_le_bytes(input.mem[address..address + 8].try_into().unwrap());
        assert_eq!(out.x[2], expected);
        assert_eq!(out.x[1], if wback == 1 { address as u64 } else { 128 });
    }
}

#[test]
fn scalar_register_shifts_match() {
    for (name, u, opcode, sizes, saturates) in [
        (InstName::Sqshl_S, 0, 0b010011, 0..4, true),
        (InstName::Uqshl_S, 1, 0b010011, 0..4, true),
        (InstName::Srshl_S, 0, 0b010101, 3..4, false),
        (InstName::Urshl_S, 1, 0b010101, 3..4, false),
        (InstName::Sqrshl_S, 0, 0b010111, 0..4, true),
        (InstName::Uqrshl_S, 1, 0b010111, 0..4, true),
    ] {
        for size in sizes {
            let qc = fuzz_rrr(name, 300, Nan::Exact, |d, n, m| {
                three_s(u, size, opcode, d, n, m)
            });
            assert_eq!(qc > 0, saturates, "{name:?} size={size}");
        }
    }
}

#[test]
fn scalar_register_shifts_match_for_every_amount() {
    for (name, u, opcode) in [
        (InstName::Sqshl_S, 0, 0b010011),
        (InstName::Uqshl_S, 1, 0b010011),
        (InstName::Srshl_S, 0, 0b010101),
        (InstName::Urshl_S, 1, 0b010101),
        (InstName::Sqrshl_S, 0, 0b010111),
        (InstName::Uqrshl_S, 1, 0b010111),
    ] {
        let word = three_s(u, 3, opcode, 0, 1, 2);
        assert_decodes(word, name);
        let pair = Pair::new(&[word]);
        let mut unicorn = SharedUnicorn::lock();
        let mut input = State::random(&mut Rng(1));
        for amount in -66i64..=66 {
            for n in [1, u64::MAX, 1 << 63, i64::MAX as u64, 0x8000_0000] {
                input.v[1] = (n, 0);
                // Only the lowest byte counts.
                input.v[2] = (0x5500 | (amount as u64 & 0xFF), 0);
                pair.check_with(&mut unicorn, &input, &[], Nan::Exact);
            }
        }
    }
}

#[test]
fn scalar_saturating_doubling_multiplies_match() {
    for (name, name_elem, opcode, opcode_elem) in [
        (InstName::Sqdmlal_S, InstName::Sqdmlal_Se, 0b100100, 0b0011),
        (InstName::Sqdmlsl_S, InstName::Sqdmlsl_Se, 0b101100, 0b0111),
        (InstName::Sqdmull_S, InstName::Sqdmull_Se, 0b110100, 0b1011),
    ] {
        for size in [1, 2] {
            let qc = fuzz_rrr(name, 300, Nan::Exact, |d, n, m| {
                three_s(0, size, opcode, d, n, m)
            });
            assert!(qc > 0, "{name:?} size={size} never saturated");
            for index in 0..16 >> size {
                fuzz_rrr(name_elem, 60, Nan::Exact, |d, n, m| {
                    by_elem_s(0, size, opcode_elem, index, d, n, m)
                });
            }
        }
    }
    for (name, opcode) in [
        (InstName::Sqdmulh_Se, 0b1100),
        (InstName::Sqrdmulh_Se, 0b1101),
    ] {
        for size in [1, 2] {
            let qc: usize = (0..16 >> size)
                .map(|index| {
                    fuzz_rrr(name, 60, Nan::Exact, |d, n, m| {
                        by_elem_s(0, size, opcode, index, d, n, m)
                    })
                })
                .sum();
            assert!(qc > 0, "{name:?} size={size} never saturated");
        }
    }
}

/// `SQRDMLAH`/`SQRDMLSH` names (vector, scalar, by element), and the opcodes of
/// the register and by-element forms.
const SQRDML: [([InstName; 4], u32, u32); 2] = [
    (
        [
            InstName::Sqrdmlah_V,
            InstName::Sqrdmlah_S,
            InstName::Sqrdmlah_Ve,
            InstName::Sqrdmlah_Se,
        ],
        0b100001,
        0b1101,
    ),
    (
        [
            InstName::Sqrdmlsh_V,
            InstName::Sqrdmlsh_S,
            InstName::Sqrdmlsh_Ve,
            InstName::Sqrdmlsh_Se,
        ],
        0b100011,
        0b1111,
    ),
];

#[test]
fn sqrdmlah_and_sqrdmlsh_match() {
    // These clear bit 21, unlike the other three-register instructions.
    const BIT21: u32 = 1 << 21;
    for ([vector, scalar, vector_elem, scalar_elem], opcode, opcode_elem) in SQRDML {
        for (q, size) in ELEM_ARRANGEMENTS {
            let qc = fuzz_rrr(vector, 300, Nan::Exact, |d, n, m| {
                three(q, 1, size, opcode, d, n, m) ^ BIT21
            });
            assert!(qc > 0, "{vector:?} q={q} size={size} never saturated");
            for index in 0..16 >> size {
                fuzz_rrr(vector_elem, 60, Nan::Exact, |d, n, m| {
                    by_elem(q, 1, size, opcode_elem, index, d, n, m)
                });
            }
        }
        for size in [1, 2] {
            let qc = fuzz_rrr(scalar, 300, Nan::Exact, |d, n, m| {
                three_s(1, size, opcode, d, n, m) ^ BIT21
            });
            assert!(qc > 0, "{scalar:?} size={size} never saturated");
            for index in 0..16 >> size {
                fuzz_rrr(scalar_elem, 60, Nan::Exact, |d, n, m| {
                    by_elem_s(1, size, opcode_elem, index, d, n, m)
                });
            }
        }
    }
}

#[test]
fn sqrdmlah_saturates_only_the_final_sum() {
    let run = |size: u32, d: u64, n: u64, m: u64| {
        let mut input = State::random(&mut Rng(1));
        (input.v[0], input.v[1], input.v[2]) = ((d, 0), (n, 0), (m, 0));
        let word = three_s(1, size, 0b100001, 0, 1, 2) ^ (1 << 21);
        let out = Pair::new(&[word]).check(&input, &[], Nan::Exact);
        (out.v[0].0, out.qc())
    };
    // MIN * MIN doubled is one more than MAX, which a negative addend absorbs.
    assert_eq!(run(1, 0x8000, 0x8000, 0x8000), (0, false));
    assert_eq!(run(1, 0xFFFF, 0x8000, 0x8000), (0x7FFF, false));
    assert_eq!(run(1, 0, 0x8000, 0x8000), (0x7FFF, true));
    let min = 0x8000_0000;
    assert_eq!(run(2, min, min, min), (0, false));
    assert_eq!(run(2, 0, min, min), (0x7FFF_FFFF, true));
    // Rounds the sum: 1 * 0x4000 is exactly half.
    assert_eq!(run(1, 5, 1, 0x4000), (6, false));
    assert_eq!(run(1, 5, 1, 0x3FFF), (5, false));
}

#[test]
fn polynomial_multiply_matches() {
    for q in 0..2 {
        fuzz_rrr(InstName::Pmul_V, 300, Nan::Exact, |d, n, m| {
            three(q, 1, 0, 0b100111, d, n, m)
        });
    }
    let mut input = State::random(&mut Rng(1));
    (input.v[1], input.v[2]) = ((0xFF03, 0), (0xFF03, 0));
    let out = Pair::new(&[three(0, 1, 0, 0b100111, 0, 1, 2)]).check(&input, &[], Nan::Exact);
    // (x + 1)^2 = x^2 + 1, and squaring 0xFF spreads its bits to 0x5555.
    assert_eq!(out.v[0], (0x5505, 0));
}

#[test]
fn unsigned_estimates_match() {
    for (name, u) in [(InstName::Urecpe_V, 0), (InstName::Ursqrte_V, 1)] {
        for q in 0..2 {
            fuzz_rrr(name, 400, Nan::Exact, |d, n, _| {
                three(q, u, 2, 0b110010, d, n, 1)
            });
        }
    }
}

#[test]
fn fcvtxn_matches_with_exceptions() {
    for (d, n, _) in ALIASES {
        for (name, word) in [
            (InstName::Fcvtxn_V, three(0, 1, 1, 0b011010, d, n, 1)),
            (InstName::Fcvtxn_V, three(1, 1, 1, 0b011010, d, n, 1)),
            (InstName::Fcvtxn_S, three_s(1, 1, 0b011010, d, n, 1)),
        ] {
            assert_decodes(word, name);
            let pair = Pair::new(&[word]).with_exceptions();
            pair.fuzz_fp(64, 200, &FPCRS, Nan::Exact);
            pair.fuzz_fp(64, 200, &DN_FPCRS, Nan::Exact);
        }
    }
}

#[test]
fn fcvtxn_matches_across_the_single_precision_range() {
    let pair = Pair::new(&[three_s(1, 1, 0b011010, 0, 1, 1)]).with_exceptions();
    let mut unicorn = SharedUnicorn::lock();
    let mut input = State::random(&mut Rng(1));
    let fractions = [
        0,
        1,
        1 << 28,
        1 << 29,
        (1 << 29) + 1,
        1 << 51,
        (1 << 52) - 1,
    ];
    // From below the smallest denormal to above the largest normal.
    for exponent in (1023 - 152..1023 - 124).chain(1023 + 125..1023 + 130) {
        for (fraction, fpcr) in fractions.into_iter().flat_map(|f| [(f, 0), (f, FZ)]) {
            input.v[1].0 = 1 << 63 | exponent << 52 | fraction;
            input.fpcr = fpcr;
            pair.check_with(&mut unicorn, &input, &[], Nan::Exact);
        }
    }
}

#[test]
fn scalar_fixed_point_fcvtz_matches() {
    for (name, u) in [(InstName::Fcvtzs_S_Fixed, 0), (InstName::Fcvtzu_S_Fixed, 1)] {
        for (bits, fbits) in [(32, [1, 7, 16, 32]), (64, [1, 21, 40, 64])] {
            for fbits in fbits {
                fuzz_rrr_fp(name, bits, 60, &FPCRS, Nan::Exact, |d, n, _| {
                    shift_imm_s(u, 2 * bits - fbits, 0b111111, d, n)
                });
            }
        }
    }
}

#[test]
fn vector_register_shifts_match() {
    for (name, u, opcode) in [
        (InstName::Sqshl_V, 0, 0b010011),
        (InstName::Uqshl_V, 1, 0b010011),
        (InstName::Srshl_V, 0, 0b010101),
        (InstName::Urshl_V, 1, 0b010101),
        (InstName::Sqrshl_V, 0, 0b010111),
        (InstName::Uqrshl_V, 1, 0b010111),
    ] {
        for (q, size) in arrangements(4) {
            fuzz_rrr(name, 60, Nan::Exact, |d, n, m| {
                three(q, u, size, opcode, d, n, m)
            });
        }
    }
}

#[test]
fn reserved_encodings_stay_undefined() {
    for word in [
        // SQRDMLAH .8B and .2D, vector and by element.
        three(0, 1, 0, 0b100001, 0, 1, 2) ^ (1 << 21),
        three(1, 1, 3, 0b100001, 0, 1, 2) ^ (1 << 21),
        by_elem(1, 1, 0, 0b1101, 0, 0, 1, 2),
        by_elem(1, 1, 3, 0b1101, 0, 0, 1, 2),
        // PMUL .8H.
        three(1, 1, 1, 0b100111, 0, 1, 2),
        // SRSHL B0, B1, B2.
        three_s(0, 0, 0b010101, 0, 1, 2),
        // SQDMULL from bytes.
        three_s(0, 0, 0b110100, 0, 1, 2),
    ] {
        assert_decodes(word, InstName::Und);
    }
}

// ---------------------------------------------------------------------------
// Floating-point minimum, maximum, pairwise add and reciprocal steps
// ---------------------------------------------------------------------------

/// `0001 1110 type 1 Rm opcode(4) 10 Rn Rd` (FP data processing, 2 sources).
const fn fp_2_source(ftype: u32, opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x1E20_0800 | (ftype << 22) | (rm << 16) | (opcode << 12) | (rn << 5) | rd
}

/// The arrangements `(q, sz)` `.2S`, `.4S` and `.2D`.
const FP_ARRANGEMENTS: [(u32, u32); 3] = [(0, 0), (1, 0), (1, 1)];

/// Fuzz one encoding in all FPCR modes. NaN results must match bit for bit,
/// except that `FPCR.DN` only has to give some NaN.
fn fuzz_max_min(name: InstName, sz: u32, rounds: usize, word: impl Fn(u32, u32, u32) -> u32) {
    let bits = 32 << sz;
    fuzz_rrr_fp(name, bits, rounds, &FPCRS, Nan::Exact, &word);
    fuzz_rrr_fp(name, bits, rounds, &DN_FPCRS, Nan::Any(bits), &word);
}

#[test]
fn fp_max_and_min_match() {
    for (vector, scalar, is_min, opcode, opcode_s) in [
        (InstName::Fmax_V, InstName::Fmax_S, 0, 0b111101, 0b0100),
        (InstName::Fmin_V, InstName::Fmin_S, 2, 0b111101, 0b0101),
        (InstName::Fmaxnm_V, InstName::Fmaxnm_S, 0, 0b110001, 0b0110),
        (InstName::Fminnm_V, InstName::Fminnm_S, 2, 0b110001, 0b0111),
    ] {
        for (q, sz) in FP_ARRANGEMENTS {
            fuzz_max_min(vector, sz, 120, |d, n, m| {
                three(q, 0, is_min | sz, opcode, d, n, m)
            });
        }
        for sz in 0..2 {
            fuzz_max_min(scalar, sz, 200, |d, n, m| {
                fp_2_source(sz, opcode_s, d, n, m)
            });
        }
    }
}

#[test]
fn fp_pairwise_and_across_vector_max_and_min_match() {
    use InstName as N;
    for (vector, scalar, across, is_min, opcode, opcode_reduce) in [
        (N::Fmaxp_V, N::Fmaxp_S, N::Fmaxv_V, 0, 0b111101, 0b111110),
        (N::Fminp_V, N::Fminp_S, N::Fminv_V, 2, 0b111101, 0b111110),
        (
            N::Fmaxnmp_V,
            N::Fmaxnmp_S,
            N::Fmaxnmv_V,
            0,
            0b110001,
            0b110010,
        ),
        (
            N::Fminnmp_V,
            N::Fminnmp_S,
            N::Fminnmv_V,
            2,
            0b110001,
            0b110010,
        ),
    ] {
        for (q, sz) in FP_ARRANGEMENTS {
            fuzz_max_min(vector, sz, 100, |d, n, m| {
                three(q, 1, is_min | sz, opcode, d, n, m)
            });
        }
        for sz in 0..2 {
            fuzz_max_min(scalar, sz, 120, |d, n, _| {
                three_s(1, is_min | sz, opcode_reduce, d, n, 16)
            });
        }
        fuzz_max_min(across, 0, 120, |d, n, _| {
            three(1, 1, is_min, opcode_reduce, d, n, 16)
        });
    }
}

#[test]
fn fp_max_and_min_known_values() {
    const QNAN: u64 = 0x7FC0_1234;
    const SNAN: u64 = 0x7F80_4321;
    const NEG: u64 = 0x8000_0000;
    const ONE: u64 = 0x3F80_0000;
    let (fmax, fmin, fmaxnm, fminnm) = (0b0100, 0b0101, 0b0110, 0b0111);
    for (opcode, n, m, expected) in [
        // The operand order never decides the sign of a zero.
        (fmax, 0, NEG, 0),
        (fmax, NEG, 0, 0),
        (fmin, 0, NEG, NEG),
        (fmin, NEG, 0, NEG),
        (fmaxnm, NEG, 0, 0),
        (fminnm, 0, NEG, NEG),
        // NaNs propagate, a signaling one first and always quietened.
        (fmax, QNAN, ONE, QNAN),
        (fmax, ONE, QNAN, QNAN),
        (fmin, QNAN, SNAN, SNAN | 0x40_0000),
        (fmin, SNAN, QNAN, SNAN | 0x40_0000),
        // A quiet NaN loses against a number, a signaling one does not.
        (fmaxnm, QNAN, ONE, ONE),
        (fminnm, ONE, QNAN, ONE),
        (fmaxnm, SNAN, ONE, SNAN | 0x40_0000),
        (fmaxnm, QNAN, QNAN | 1, QNAN),
    ] {
        let mut input = State::random(&mut Rng(1));
        (input.v[1].0, input.v[2].0) = (n, m);
        let word = fp_2_source(0, opcode, 0, 1, 2);
        let out = Pair::new(&[word]).check(&input, &[], Nan::Exact);
        assert_eq!(out.v[0], (expected, 0), "{opcode:#b} {n:#x} {m:#x}");
    }
}

#[test]
fn fp_max_ignores_nans_outside_the_operation() {
    // NaNs above the .2S and S operands take no part in the result.
    let two_lanes = 0x4000_0000_3F80_0000;
    for (word, n, expected) in [
        (three(0, 0, 0, 0b111101, 0, 1, 2), two_lanes, two_lanes),
        (
            fp_2_source(0, 0b0100, 0, 1, 2),
            0x7FC0_0000_3F80_0000,
            0x3F80_0000,
        ),
    ] {
        let mut input = State::random(&mut Rng(1));
        input.v[1] = (n, u64::MAX);
        input.v[2] = (0, u64::MAX);
        let out = Pair::new(&[word]).check(&input, &[], Nan::Exact);
        assert_eq!(out.v[0], (expected, 0));
    }
}

#[test]
fn faddp_matches() {
    for fpcrs in [&FPCRS[..], &DN_FPCRS] {
        for (q, sz) in FP_ARRANGEMENTS {
            let bits = 32 << sz;
            fuzz_rrr_fp(
                InstName::Faddp_V,
                bits,
                150,
                fpcrs,
                Nan::Any(bits),
                |d, n, m| three(q, 1, sz, 0b110101, d, n, m),
            );
        }
        for sz in 0..2 {
            let bits = 32 << sz;
            fuzz_rrr_fp(
                InstName::Faddp_S,
                bits,
                150,
                fpcrs,
                Nan::Any(bits),
                |d, n, _| three_s(1, sz, 0b110110, d, n, 16),
            );
        }
    }
}

/// Whether `n * m` is finite but, in some lane, at least half the largest value.
fn has_huge_product(n: Q, m: Q, bits: u32) -> bool {
    let huge = |n: f64, m: f64, limit: f64| n.is_finite() && m.is_finite() && (n * m).abs() > limit;
    [(n.0, m.0), (n.1, m.1)].into_iter().any(|(n, m)| {
        if bits == 64 {
            // Halve first, so that the product itself does not overflow.
            huge(f64::from_bits(n) / 4.0, f64::from_bits(m), f64::MAX / 8.0)
        } else {
            [0, 32].into_iter().any(|lane| {
                let value = |v: u64| f64::from(f32::from_bits((v >> lane) as u32));
                huge(value(n), value(m), f64::from(f32::MAX) / 2.0)
            })
        }
    })
}

#[test]
fn frecps_and_frsqrts_match() {
    for (vector, scalar, a) in [
        (InstName::Frecps_V, InstName::Frecps_S, 0),
        (InstName::Frsqrts_V, InstName::Frsqrts_S, 2),
    ] {
        for (q, sz) in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1)] {
            let bits = 32 << sz;
            for (d, n, m) in ALIASES {
                let (name, word) = if q == 2 {
                    (scalar, three_s(0, a | sz, 0b111111, d, n, m))
                } else {
                    (vector, three(q, 0, a | sz, 0b111111, d, n, m))
                };
                assert_decodes(word, name);
                let pair = Pair::new(&[word]);
                let mut rng = Rng(u64::from(word));
                let mut unicorn = SharedUnicorn::lock();
                for fpcr in FPCRS.into_iter().chain(DN_FPCRS) {
                    for _ in 0..150 {
                        let mut input = State::random_fp(&mut rng, bits);
                        input.fpcr = fpcr;
                        // FRSQRTS halves only after rounding `3 - n * m`, which
                        // overflows for the very largest products.
                        if !has_huge_product(input.v[n as usize], input.v[m as usize], bits) {
                            pair.check_with(&mut unicorn, &input, &[], Nan::Any(bits));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn recip_steps_of_zero_times_infinity_are_exact() {
    let pack = |v: [f32; 4]| {
        let [a, b, c, d] = v.map(|x| u64::from(x.to_bits()));
        (a | b << 32, c | d << 32)
    };
    for (a, default) in [(0, 2f32), (2, 1.5f32)] {
        let mut input = State::random(&mut Rng(1));
        input.v[1] = pack([0.0, f32::INFINITY, -0.0, f32::NEG_INFINITY]);
        input.v[2] = pack([f32::INFINITY, -0.0, f32::NEG_INFINITY, 0.0]);
        let pair = Pair::new(&[three(1, 0, a, 0b111111, 0, 1, 2)]);
        let out = pair.check(&input, &[], Nan::Exact);
        assert_eq!(out.v[0], pack([default; 4]));
    }
}

// ---------------------------------------------------------------------------
// Structure loads and stores
// ---------------------------------------------------------------------------

/// `0 Q 001100 post L 0 Rm opcode size Rn Rt` (multiple structures). `rm` is
/// `None` without writeback; `Some(31)` advances by the transfer size.
fn structures(q: u32, load: u32, opcode: u32, size: u32, rm: Option<u32>, rt: u32) -> u32 {
    let post = rm.map_or(0, |rm| 1 << 23 | rm << 16);
    0x0C00_0000 | (q << 30) | post | (load << 22) | (opcode << 12) | (size << 10) | (1 << 5) | rt
}

/// `0 Q 001101 post L R Rm opcode S size Rn Rt` (single structure).
fn structure(
    q: u32,
    load: u32,
    elems: u32,
    scale: u32,
    s_size: u32,
    rm: Option<u32>,
    rt: u32,
) -> u32 {
    let post = rm.map_or(0, |rm| 1 << 23 | rm << 16);
    let (r, opcode0) = ((elems - 1) & 1, (elems - 1) >> 1);
    0x0D00_0000
        | (q << 30)
        | post
        | (load << 22)
        | (r << 21)
        | (scale << 14)
        | (opcode0 << 13)
        | (s_size << 10)
        | (1 << 5)
        | rt
}

/// Check a structure access at `[X1]` = 64, with random registers and memory.
fn check_structure_access(name: InstName, word: u32, transferred: u64, rm: Option<u32>) {
    // ADD X1, X1, #64, so that stray accesses on both sides are noticed.
    let add = 0x9101_0021;
    assert_decodes(word, name);
    let pair = Pair::new(&[add, word]);
    let mut rng = Rng(u64::from(word));
    for _ in 0..3 {
        let input = State::random(&mut rng);
        let out = pair.check(&input, &[1], Nan::Exact);
        let advance = match rm {
            None => 0,
            Some(31) => transferred,
            Some(rm) => input.x[rm as usize],
        };
        assert_eq!(out.x[1], advance.wrapping_add(64), "{word:#010x}");
    }
}

/// No writeback, writeback of the transfer size, and of a register.
const STRUCTURE_POST: [Option<u32>; 3] = [None, Some(31), Some(2)];

#[test]
fn multiple_structure_loads_and_stores_match() {
    // (opcode, registers, structure elements)
    for (opcode, regs, elems) in [
        (0b0111, 1, 1),
        (0b1010, 2, 1),
        (0b0110, 3, 1),
        (0b0010, 4, 1),
        (0b1000, 2, 2),
        (0b0100, 3, 3),
        (0b0000, 4, 4),
    ] {
        for (q, size) in (0..2).flat_map(|q| (0..4).map(move |size| (q, size))) {
            if elems > 1 && (q, size) == (0, 3) {
                continue;
            }
            for (load, name) in [(1, InstName::Ld__Vms), (0, InstName::St__Vms)] {
                // Register numbers wrap around after V31.
                for (rt, rm) in [0, 30, 31]
                    .into_iter()
                    .flat_map(|rt| STRUCTURE_POST.map(|rm| (rt, rm)))
                {
                    let word = structures(q, load, opcode, size, rm, rt);
                    check_structure_access(name, word, regs * (8 << q), rm);
                }
            }
        }
    }
}

#[test]
fn structure_loads_place_every_byte() {
    // Every memory byte is distinct, so a misplaced element cannot go unnoticed.
    let mut input = State::random(&mut Rng(1));
    input.mem = (0..=255).collect();
    for (opcode, elems) in [(0b0100, 3), (0b0000, 4)] {
        for size in 0..4 {
            let word = structures(1, 1, opcode, size, None, 0);
            let out = Pair::new(&[word]).check(&input, &[1], Nan::Exact);
            for (r, (low, high)) in out.v.into_iter().take(elems).enumerate() {
                let expected: [u8; 16] = std::array::from_fn(|i| {
                    let (elem, byte) = (i >> size, i & ((1 << size) - 1));
                    (((elem * elems + r) << size) + byte) as u8
                });
                let expected = u128::from_le_bytes(expected);
                assert_eq!(u128::from(high) << 64 | u128::from(low), expected);
            }
        }
    }
}

#[test]
fn replicating_loads_match() {
    for (q, size, elems) in (0..32).map(|i| (i & 1, i >> 1 & 3, (i >> 3) + 1)) {
        for (rt, rm) in [0, 29, 31]
            .into_iter()
            .flat_map(|rt| STRUCTURE_POST.map(|rm| (rt, rm)))
        {
            let word = structure(q, 1, elems, 3, size, rm, rt);
            check_structure_access(InstName::Ld__Vss, word, u64::from(elems << size), rm);
        }
    }
}

#[test]
fn single_structure_loads_and_stores_match() {
    for size in 0..4 {
        for (index, elems) in (0..16u32 >> size).flat_map(|i| (1..5).map(move |n| (i, n))) {
            // The index fills Q:S:size from the top; D has `size` 01.
            let fields = index << size;
            let (q, s_size) = (fields >> 3, fields & 7);
            let (scale, s_size) = if size == 3 { (2, 1) } else { (size, s_size) };
            for (load, name) in [(1, InstName::Ld__Vss), (0, InstName::St__Vss)] {
                for rm in STRUCTURE_POST {
                    let word = structure(q, load, elems, scale, s_size, rm, 30);
                    check_structure_access(name, word, u64::from(elems << size), rm);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Half-precision arithmetic
// ---------------------------------------------------------------------------

/// Fuzz a half-precision encoding in all FPCR modes, NaNs bit for bit.
fn fuzz_half(name: InstName, rounds: usize, word: impl Fn(u32, u32, u32) -> u32) {
    fuzz_rrr_fp(name, 16, rounds, &FPCRS, Nan::Exact, &word);
    fuzz_rrr_fp(name, 16, rounds, &DN_FPCRS, Nan::Exact, &word);
}

/// `0 Q U 01110 a 10 Rm 00 opcode(3) 1 Rn Rd`.
const fn three_half(q: u32, u: u32, a: u32, opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x0E40_0400 | (q << 30) | (u << 29) | (a << 23) | (rm << 16) | (opcode << 11) | (rn << 5) | rd
}

#[test]
fn half_scalar_arithmetic_matches() {
    use InstName as N;
    for (opcode, name) in (0..).zip([
        N::Fmul_S,
        N::Fdiv_S,
        N::Fadd_S,
        N::Fsub_S,
        N::Fmax_S,
        N::Fmin_S,
        N::Fmaxnm_S,
        N::Fminnm_S,
        N::Fnmul_S,
    ]) {
        fuzz_half(name, 400, |d, n, m| fp_2_source(3, opcode, d, n, m));
    }
}

#[test]
fn half_vector_arithmetic_matches() {
    use InstName as N;
    for (u, a, opcode, name) in [
        (0, 0, 0b000, N::Fmaxnm_V),
        (0, 1, 0b000, N::Fminnm_V),
        (0, 0, 0b001, N::Fmla_V),
        (0, 1, 0b001, N::Fmls_V),
        (0, 0, 0b010, N::Fadd_V),
        (0, 1, 0b010, N::Fsub_V),
        (1, 0, 0b011, N::Fmul_V),
        (0, 0, 0b110, N::Fmax_V),
        (0, 1, 0b110, N::Fmin_V),
        (1, 0, 0b111, N::Fdiv_V),
    ] {
        for q in 0..2 {
            fuzz_half(name, 120, |d, n, m| three_half(q, u, a, opcode, d, n, m));
        }
    }
}

#[test]
fn half_scalar_fused_multiply_add_matches() {
    use InstName as N;
    for (o, name) in (0..).zip([N::Fmadd_S, N::Fmsub_S, N::Fnmadd_S, N::Fnmsub_S]) {
        // `0001 1111 11 o1 Rm o0 Ra Rn Rd`, with Ra = V6, and with Ra = Rd.
        for ra_is_rd in [false, true] {
            fuzz_half(name, 200, |d, n, m| {
                let ra = if ra_is_rd { d } else { 6 };
                0x1FC0_0000 | (o >> 1) << 21 | m << 16 | (o & 1) << 15 | ra << 10 | n << 5 | d
            });
        }
    }
}

#[test]
fn half_by_element_arithmetic_matches() {
    use InstName as N;
    for (opcode, scalar, vector) in [
        (0b0001, N::Fmla_Se, N::Fmla_Ve),
        (0b0101, N::Fmls_Se, N::Fmls_Ve),
        (0b1001, N::Fmul_Se, N::Fmul_Ve),
    ] {
        for index in 0..8 {
            // `size` 00, with the index in H:L:M as for 16-bit integer elements.
            let fields = (index >> 2) << 11 | (index & 3) << 20 | opcode << 12;
            for (name, base) in [
                (scalar, 0x5F00_0000),
                (vector, 0x0F00_0000),
                (vector, 0x4F00_0000),
            ] {
                fuzz_half(name, 40, |d, n, m| base | fields | m << 16 | n << 5 | d);
            }
        }
    }
}

#[test]
fn half_compare_matches() {
    // FCMP or FCMPE, then CSET X3-X6 on MI, EQ, CS and VS.
    let cset = |rd: u32, cond: u32| 0x9A9F_07E0 | (cond ^ 1) << 12 | rd;
    for (opcode2, name) in [
        (0b00000, InstName::Fcmp_S),
        (0b01000, InstName::Fcmp_S),
        (0b10000, InstName::Fcmpe_S),
        (0b11000, InstName::Fcmpe_S),
    ] {
        for (n, m) in [(1, 2), (1, 1)] {
            // The form that compares with zero has Rm = 0.
            let m = if opcode2 & 0b01000 == 0 { m } else { 0 };
            let word = 0x1EE0_2000 | m << 16 | n << 5 | opcode2;
            assert_decodes(word, name);
            let words = [word, cset(3, 4), cset(4, 0), cset(5, 2), cset(6, 6)];
            let pair = Pair::new(&words);
            pair.fuzz_fp(16, 400, &FPCRS, Nan::Exact);
            pair.fuzz_fp(16, 100, &DN_FPCRS, Nan::Exact);
        }
    }
}

#[test]
fn half_fmov_to_and_from_general_registers_matches() {
    for (name, word) in [
        (InstName::Fmov_Ftoi, 0x1EE6_0000),
        (InstName::Fmov_Ftoi, 0x9EE6_0000),
        (InstName::Fmov_Itof, 0x1EE7_0000),
        (InstName::Fmov_Itof, 0x9EE7_0000),
    ] {
        for (rd, rn) in [(0, 1), (3, 3)] {
            let word = word | rn << 5 | rd;
            assert_decodes(word, name);
            Pair::new(&[word]).fuzz(50, Nan::Exact);
        }
    }
}

#[test]
fn half_arithmetic_known_values() {
    let (fmul, fdiv, fadd) = (0b0000, 0b0001, 0b0010);
    for (opcode, n, m, expected) in [
        (fadd, 0x3C00, 0x3C00, 0x4000), // 1 + 1
        (fadd, 0x7BFF, 0x5000, 0x7C00), // 65504 + 32 overflows
        (fadd, 0x0001, 0x83FF, 0x83FE), // subnormals
        (fmul, 0x3E00, 0x4100, 0x4380), // 1.5 * 2.5
        (fmul, 0x0400, 0x3800, 0x0200), // 2^-14 / 2 is subnormal
        (fdiv, 0x3C00, 0x4200, 0x3555), // 1 / 3
        (fdiv, 0x3C00, 0x8000, 0xFC00), // 1 / -0
        (fdiv, 0x0000, 0x0000, 0x7E00), // the default NaN
    ] {
        let mut input = State::random(&mut Rng(1));
        // Ignored upper lanes, which scalar instructions clear in the result.
        (input.v[1].0, input.v[2].0) = (n | 0x1234_0000, m | 0x5678_0000);
        // `FPCR.FZ` does not apply to halves.
        for fpcr in [0, FZ] {
            input.fpcr = fpcr;
            let pair = Pair::new(&[fp_2_source(3, opcode, 0, 1, 2)]);
            let out = pair.check(&input, &[], Nan::Exact);
            assert_eq!(out.v[0], (expected, 0), "{opcode:#b} {n:#x} {m:#x}");
        }
    }
}
