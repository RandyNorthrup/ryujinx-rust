// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Operand-level enums extracted from instruction bit-fields.
//!
//! These enums encode the various modes, sizes, operations, and formats
//! that appear as fields within Maxwell/Turing GPU instruction encodings.

/// Attribute load/store size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AlSize {
    B32 = 0,
    B64 = 1,
    B96 = 2,
    B128 = 3,
}

/// Atomic operation data size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum AtomSize {
    U32 = 0,
    S32 = 1,
    U64 = 2,
    F32FtzRn = 3,
    F16x2FtzRn = 4,
    S64 = 5,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Atomic operation type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum AtomOp {
    Add = 0,
    Min = 1,
    Max = 2,
    Inc = 3,
    Dec = 4,
    And = 5,
    Or = 6,
    Xor = 7,
    Exch = 8,
    Safeadd = 10,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Shared-memory atomic size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AtomsSize {
    U32 = 0,
    S32 = 1,
    U64 = 2,
    S64 = 3,
}

/// Barrier mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum BarMode {
    Bar = 0,
    Result = 1,
    Warp = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Barrier operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum BarOp {
    Sync = 0,
    Arv = 1,
    Red = 2,
    Scan = 3,
    SyncAll = 4,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Barrier reduction operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum BarRedOp {
    Popc = 0,
    And = 1,
    Or = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Breakpoint type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum BptOp {
    DrainIllegal = 0,
    Cal = 1,
    Pause = 2,
    Trap = 3,
    Int = 4,
    Drain = 5,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Condition code for conditional execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Ccc {
    F = 0,
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
    Num = 7,
    Nan = 8,
    Ltu = 9,
    Equ = 10,
    Leu = 11,
    Gtu = 12,
    Neu = 13,
    Geu = 14,
    T = 15,
    Off = 16,
    Lo = 17,
    Sff = 18,
    Ls = 19,
    Hi = 20,
    Sft = 21,
    Hs = 22,
    Oft = 23,
    CsmTa = 24,
    CsmTr = 25,
    CsmMx = 26,
    FcsmTa = 27,
    FcsmTr = 28,
    FcsmMx = 29,
    Rle = 30,
    Rgt = 31,
}

/// Cache type for constant loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum CacheType {
    U = 1,
    C = 2,
    I = 3,
    Crs = 4,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Cache control operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum CctlOp {
    Pf1 = 1,
    Pf1_5 = 2,
    Pf2 = 3,
    Wb = 4,
    Iv = 5,
    Ivall = 6,
    Rs = 7,
    Rslb = 9,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Cache control (texture) operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum CctltOp {
    Ivth = 1,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Boolean operation (2-input).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum BoolOp {
    And = 0,
    Or = 1,
    Xor = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// System register identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum SReg {
    LaneId = 0,
    Clock = 1,
    VirtCfg = 2,
    VirtId = 3,
    Pm0 = 4,
    Pm1 = 5,
    Pm2 = 6,
    Pm3 = 7,
    Pm4 = 8,
    Pm5 = 9,
    Pm6 = 10,
    Pm7 = 11,
    OrderingTicket = 15,
    PrimType = 16,
    InvocationId = 17,
    YDirection = 18,
    ThreadKill = 19,
    ShaderType = 20,
    DirectCbeWriteAddressLow = 21,
    DirectCbeWriteAddressHigh = 22,
    DirectCbeWriteEnabled = 23,
    MachineId0 = 24,
    MachineId1 = 25,
    MachineId2 = 26,
    MachineId3 = 27,
    Affinity = 28,
    InvocationInfo = 29,
    WScaleFactorXY = 30,
    WScaleFactorZ = 31,
    TId = 32,
    TIdX = 33,
    TIdY = 34,
    TIdZ = 35,
    CtaParam = 36,
    CtaIdX = 37,
    CtaIdY = 38,
    CtaIdZ = 39,
    Ntid = 40,
    CirQueueIncrMinusOne = 41,
    Nlatc = 42,
    Swinlo = 48,
    Swinsz = 49,
    Smemsz = 50,
    Smembanks = 51,
    LWinLo = 52,
    LWinSz = 53,
    LMemLoSz = 54,
    LMemHiOff = 55,
    EqMask = 56,
    LtMask = 57,
    LeMask = 58,
    GtMask = 59,
    GeMask = 60,
    RegAlloc = 61,
    CtxAddr = 62,
    GlobalErrorStatus = 64,
    WarpErrorStatus = 66,
    WarpErrorStatusClear = 67,
    PmHi0 = 72,
    PmHi1 = 73,
    PmHi2 = 74,
    PmHi3 = 75,
    PmHi4 = 76,
    PmHi5 = 77,
    PmHi6 = 78,
    PmHi7 = 79,
    ClockLo = 80,
    ClockHi = 81,
    GlobalTimerLo = 82,
    GlobalTimerHi = 83,
    HwTaskId = 96,
    CircularQueueEntryIndex = 97,
    CircularQueueEntryAddressLow = 98,
    CircularQueueEntryAddressHigh = 99,
    /// Ampere variable-rate shading pixel footprint (`X` in bits 8..15, `Y` in bits 16..23; `0x10100` = 1x1).
    VariableRate = 132,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Rounding mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RoundMode {
    Rn = 0,
    Rm = 1,
    Rp = 2,
    Rz = 3,
}

/// Float comparison operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FComp {
    F = 0,
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
    Num = 7,
    Nan = 8,
    Ltu = 9,
    Equ = 10,
    Leu = 11,
    Gtu = 12,
    Neu = 13,
    Geu = 14,
    T = 15,
}

/// Integer rounding mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum IntegerRound {
    Pass = 1,
    Round = 4,
    Floor = 5,
    Ceil = 6,
    Trunc = 7,
    /// Unmodeled/pass-through rounding bit encoding (e.g. `0`, `2`, `3`).
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Integer destination format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum IDstFmt {
    U16 = 1,
    U32 = 2,
    U64 = 3,
    S16 = 5,
    S32 = 6,
    S64 = 7,
    /// Unmodeled integer destination format encoding (`0`, `4`).
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Integer source format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ISrcFmt {
    U8 = 0,
    U16 = 1,
    U32 = 2,
    U64 = 3,
    S8 = 4,
    S16 = 5,
    S32 = 6,
    S64 = 7,
}

/// Integer source/destination format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum ISrcDstFmt {
    U8 = 0,
    U16 = 1,
    U32 = 2,
    S8 = 4,
    S16 = 5,
    S32 = 6,
    /// Unmodeled/64-bit integer source/destination format encoding (`3`, `7`).
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Rounding mode (variant 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RoundMode2 {
    Round = 0,
    Floor = 1,
    Ceil = 2,
    Trunc = 3,
}

/// Float check mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum ChkModeF {
    Divide = 0,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Flush-to-zero / multiply-zero mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum FmzMode {
    Ftz = 1,
    Fmz = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Multiply scale factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum MultiplyScale {
    NoScale = 0,
    D2 = 1,
    D4 = 2,
    D8 = 3,
    M8 = 4,
    M4 = 5,
    M2 = 6,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OFmt {
    F16 = 0,
    F32 = 1,
    MrgH0 = 2,
    MrgH1 = 3,
}

/// Half-precision swizzle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HalfSwizzle {
    F16 = 0,
    F32 = 1,
    H0H0 = 2,
    H1H1 = 3,
}

/// Byte selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ByteSel {
    B0 = 0,
    B1 = 1,
    B2 = 2,
    B3 = 3,
}

/// Destination float format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum DstFmt {
    F16 = 1,
    F32 = 2,
    F64 = 3,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Average mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AvgMode {
    NoNeg = 0,
    NegB = 1,
    NegA = 2,
    PlusOne = 3,
}

/// Left/right shift selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum Lrs {
    None = 0,
    RightShift = 1,
    LeftShift = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Half-word selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum HalfSelect {
    B32 = 0,
    H0 = 1,
    H1 = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Integer comparison operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IComp {
    F = 0,
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
    T = 7,
}

/// Extended precision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum XMode {
    Xlo = 1,
    Xmed = 2,
    Xhi = 3,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Interpolation operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IpaOp {
    Pass = 0,
    Multiply = 1,
    Constant = 2,
    Sc = 3,
}

/// Interpolation base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum IBase {
    Patch = 1,
    Prim = 2,
    Attr = 3,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Cache operation for loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CacheOpLd {
    Ca = 0,
    Cg = 1,
    Ci = 2,
    Cv = 3,
}

/// Cache operation for stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CacheOpSt {
    Wb = 0,
    Cg = 1,
    Ci = 2,
    Wt = 3,
}

/// Load/store size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LsSize {
    U8 = 0,
    S8 = 1,
    U16 = 2,
    S16 = 3,
    B32 = 4,
    B64 = 5,
    B128 = 6,
    UB128 = 7,
}

/// Load/store size (variant 2).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive, num_enum::IntoPrimitive,
)]
#[repr(u8)]
pub enum LsSize2 {
    U8 = 0,
    S8 = 1,
    U16 = 2,
    S16 = 3,
    B32 = 4,
    B64 = 5,
    B128 = 6,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Address mode.
///
/// The encoding is a 2-bit field. C# `AddressMode` only names values 1-3 and
/// relies on C# enums tolerating the undefined value `0`; the Rust decoder
/// builds this enum by `transmute` from the raw bits, so the `0` case (the
/// immediate constant-buffer offset, used by e.g. BRX jump-table `LDC` loads)
/// MUST be a named variant or that decode aborts. Hence [`AddressMode::Imm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AddressMode {
    /// Immediate offset, no index register (encoding `0`).
    Imm = 0,
    Il = 1,
    Is = 2,
    Isl = 3,
}

/// Cache operation (variant 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum CacheOp2 {
    Lu = 1,
    Ci = 2,
    Cv = 3,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Predicate operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PredicateOp {
    F = 0,
    T = 1,
    Z = 2,
    Nz = 3,
}

/// Logic operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LogicOp {
    And = 0,
    Or = 1,
    Xor = 2,
    PassB = 3,
}

/// Memory barrier scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MembarScope {
    Cta = 0,
    Gl = 1,
    Sys = 2,
    Vc = 3,
}

/// Invalidation scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum Ivall {
    Ivalld = 1,
    Ivallt = 2,
    Ivalltd = 3,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Multi-function unit operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum MufuOp {
    Cos = 0,
    Sin = 1,
    Ex2 = 2,
    Lg2 = 3,
    Rcp = 4,
    Rsq = 5,
    Rcp64h = 6,
    Rsq64h = 7,
    Sqrt = 8,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Geometry output type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum OutType {
    Emit = 1,
    Cut = 2,
    EmitThenCut = 3,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Pixel operation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum PixMode {
    Covmask = 1,
    Covered = 2,
    Offset = 3,
    CentroidOffset = 4,
    MyIndex = 5,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Permute mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum PMode {
    F4e = 1,
    B4e = 2,
    Rc8 = 3,
    Ecl = 4,
    Ecr = 5,
    Rc16 = 6,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Reduction operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RedOp {
    Add = 0,
    Min = 1,
    Max = 2,
    Inc = 3,
    Dec = 4,
    And = 5,
    Or = 6,
    Xor = 7,
}

/// Shift funnel extended mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum XModeShf {
    Hi = 1,
    X = 2,
    Xhi = 3,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Maximum shift size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum MaxShift {
    U64 = 2,
    S64 = 3,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Shuffle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShflMode {
    Idx = 0,
    Up = 1,
    Down = 2,
    Bfly = 3,
}

/// Clamp mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum Clamp {
    Ign = 0,
    Trap = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Surface atomic size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SuatomSize {
    U32 = 0,
    S32 = 1,
    U64 = 2,
    F32FtzRn = 3,
    F16x2FtzRn = 4,
    S64 = 5,
    Sd32 = 6,
    Sd64 = 7,
}

/// Surface dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum SuDim {
    Dim1d = 0,
    Dim1dBuffer = 1,
    Dim1dArray = 2,
    Dim2d = 3,
    Dim2dArray = 4,
    Dim3d = 5,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Surface atomic operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum SuatomOp {
    Add = 0,
    Min = 1,
    Max = 2,
    Inc = 3,
    Dec = 4,
    And = 5,
    Or = 6,
    Xor = 7,
    Exch = 8,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Surface load/store size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SuSize {
    U8 = 0,
    S8 = 1,
    U16 = 2,
    S16 = 3,
    B32 = 4,
    B64 = 5,
    B128 = 6,
    UB128 = 7,
}

/// Surface RGBA component mask.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive, num_enum::IntoPrimitive,
)]
#[repr(u8)]
pub enum SuRgba {
    R = 1,
    G = 2,
    Rg = 3,
    B = 4,
    Rb = 5,
    Gb = 6,
    Rgb = 7,
    A = 8,
    Ra = 9,
    Ga = 10,
    Rga = 11,
    Ba = 12,
    Rba = 13,
    Gba = 14,
    Rgba = 15,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Level of detail mode.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive, num_enum::IntoPrimitive,
)]
#[repr(u8)]
pub enum Lod {
    Lz = 1,
    Lb = 2,
    Ll = 3,
    Lba = 6,
    Lla = 7,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Texture dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TexDim {
    Dim1d = 0,
    Array1d = 1,
    Dim2d = 2,
    Array2d = 3,
    Dim3d = 4,
    Array3d = 5,
    Cube = 6,
    ArrayCube = 7,
}

/// TEXS instruction target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum TexsTarget {
    Texture1DLodZero = 0,
    Texture2D = 1,
    Texture2DLodZero = 2,
    Texture2DLodLevel = 3,
    Texture2DDepthCompare = 4,
    Texture2DLodLevelDepthCompare = 5,
    Texture2DLodZeroDepthCompare = 6,
    Texture2DArray = 7,
    Texture2DArrayLodZero = 8,
    Texture2DArrayLodZeroDepthCompare = 9,
    Texture3D = 10,
    Texture3DLodZero = 11,
    TextureCube = 12,
    TextureCubeLodLevel = 13,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// TLDS instruction target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum TldsTarget {
    Texture1DLodZero = 0x0,
    Texture1DLodLevel = 0x1,
    Texture2DLodZero = 0x2,
    Texture2DLodZeroOffset = 0x4,
    Texture2DLodLevel = 0x5,
    Texture2DLodZeroMultisample = 0x6,
    Texture3DLodZero = 0x7,
    Texture2DArrayLodZero = 0x8,
    Texture2DLodLevelOffset = 0xc,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Texture component selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TexComp {
    R = 0,
    G = 1,
    B = 2,
    A = 3,
}

/// Texture offset mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum TexOffset {
    None = 0,
    Aoffi = 1,
    Ptp = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Texture query type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
#[allow(clippy::enum_variant_names)]
pub enum TexQuery {
    TexHeaderDimension = 1,
    TexHeaderTextureType = 2,
    TexHeaderSamplerPos = 5,
    TexSamplerFilter = 16,
    TexSamplerLod = 18,
    TexSamplerWrap = 20,
    TexSamplerBorderColor = 22,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Video vector select.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive, num_enum::IntoPrimitive,
)]
#[repr(u8)]
pub enum VectorSelect {
    U8B0 = 0,
    U8B1 = 1,
    U8B2 = 2,
    U8B3 = 3,
    U16H0 = 4,
    U16H1 = 5,
    U32 = 6,
    S8B0 = 8,
    S8B1 = 9,
    S8B2 = 10,
    S8B3 = 11,
    S16H0 = 12,
    S16H1 = 13,
    S32 = 14,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Video operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum VideoOp {
    Mrg16h = 0,
    Mrg16l = 1,
    Mrg8b0 = 2,
    Mrg8b2 = 3,
    Acc = 4,
    Min = 5,
    Max = 6,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Video reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum VideoRed {
    Acc = 1,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// 4-bit lane mask for XYZW components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum LaneMask4 {
    Z = 1,
    W = 2,
    Zw = 3,
    X = 4,
    Xz = 5,
    Xw = 6,
    Xzw = 7,
    Y = 8,
    Yz = 9,
    Yw = 10,
    Yzw = 11,
    Xy = 12,
    Xyz = 13,
    Xyw = 14,
    Xyzw = 15,
    /// Empty or unmodeled lane mask (`0`).
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Video A-select swizzle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum ASelect4 {
    S0000 = 0,
    S1111 = 1,
    S2222 = 2,
    S3333 = 3,
    S3210 = 4,
    S5432 = 6,
    S6543 = 7,
    S3201 = 8,
    S3012 = 9,
    S0213 = 10,
    S3120 = 11,
    S1230 = 12,
    S2310 = 13,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Video B-select swizzle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum BSelect4 {
    S4444 = 0,
    S5555 = 1,
    S6666 = 2,
    S7777 = 3,
    S7654 = 4,
    S5432 = 6,
    S4321 = 7,
    S4567 = 8,
    S6745 = 9,
    S5476 = 10,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Video scale factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum VideoScale {
    None = 0,
    Shr7 = 1,
    Shr15 = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// Vote mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum VoteMode {
    All = 0,
    Any = 1,
    Eq = 2,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// XMAD carry-out operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_enum::FromPrimitive)]
#[repr(u8)]
pub enum XmadCop {
    Cfull = 0,
    Clo = 1,
    Chi = 2,
    Csfu = 3,
    Cbcc = 4,
    /// Catch-all for an instruction-field encoding this enum does not yet
    /// model, preserving the raw value so the gap is visible (not silently
    /// defaulted) and can be diagnosed/closed.
    #[num_enum(catch_all)]
    Unknown(u8),
}

/// XMAD carry-out operation (variant 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum XmadCop2 {
    Cfull = 0,
    Clo = 1,
    Chi = 2,
    Csfu = 3,
}

/// IMADSP A-operand selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ImadspASelect {
    U32 = 0,
    S32 = 1,
    U24 = 2,
    S24 = 3,
    U16h0 = 4,
    S16h0 = 5,
    U16h1 = 6,
    S16h1 = 7,
}

/// IMADSP B-operand selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ImadspBSelect {
    U24 = 0,
    S24 = 1,
    U16h0 = 2,
    S16h0 = 3,
}
