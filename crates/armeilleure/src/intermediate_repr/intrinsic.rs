// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Intrinsic (hardware-specific) operations for the IR.
//
//! This file is auto-generated from the C# `Intrinsic.cs` source.
//! The `Intrinsic` type is a newtype around `u16` because the C# version
//! uses `[Flags]` to combine an opcode index (bits 0-12) with ARM64
//! vector-type/element-size metadata in bits 13-15.

/// An intrinsic (hardware-specific) IR operation.
///
/// Layout for ARM64 intrinsics:
/// - Bits 0..12: base opcode index
/// - Bit 13: vector type (0 = V64, 1 = V128)
/// - Bits 14..15: element size (0 = byte/float, 1 = halfword/double, 2 = word, 3 = doubleword)
///
/// X86 intrinsics use only bits 0..12 (no metadata flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct Intrinsic(u16);

// 611 opcode variants + flag constants
#[allow(non_upper_case_globals)]
impl Intrinsic {
    // -- X86 (SSE and AVX) --
    /// `X86Addpd` (C# ordinal 0).
    pub const X86_ADDPD: Self = Self(0);
    /// `X86Addps` (C# ordinal 1).
    pub const X86_ADDPS: Self = Self(1);
    /// `X86Addsd` (C# ordinal 2).
    pub const X86_ADDSD: Self = Self(2);
    /// `X86Addss` (C# ordinal 3).
    pub const X86_ADDSS: Self = Self(3);
    /// `X86Aesdec` (C# ordinal 4).
    pub const X86_AESDEC: Self = Self(4);
    /// `X86Aesdeclast` (C# ordinal 5).
    pub const X86_AESDECLAST: Self = Self(5);
    /// `X86Aesenc` (C# ordinal 6).
    pub const X86_AESENC: Self = Self(6);
    /// `X86Aesenclast` (C# ordinal 7).
    pub const X86_AESENCLAST: Self = Self(7);
    /// `X86Aesimc` (C# ordinal 8).
    pub const X86_AESIMC: Self = Self(8);
    /// `X86Andnpd` (C# ordinal 9).
    pub const X86_ANDNPD: Self = Self(9);
    /// `X86Andnps` (C# ordinal 10).
    pub const X86_ANDNPS: Self = Self(10);
    /// `X86Andpd` (C# ordinal 11).
    pub const X86_ANDPD: Self = Self(11);
    /// `X86Andps` (C# ordinal 12).
    pub const X86_ANDPS: Self = Self(12);
    /// `X86Blendvpd` (C# ordinal 13).
    pub const X86_BLENDVPD: Self = Self(13);
    /// `X86Blendvps` (C# ordinal 14).
    pub const X86_BLENDVPS: Self = Self(14);
    /// `X86Cmppd` (C# ordinal 15).
    pub const X86_CMPPD: Self = Self(15);
    /// `X86Cmpps` (C# ordinal 16).
    pub const X86_CMPPS: Self = Self(16);
    /// `X86Cmpsd` (C# ordinal 17).
    pub const X86_CMPSD: Self = Self(17);
    /// `X86Cmpss` (C# ordinal 18).
    pub const X86_CMPSS: Self = Self(18);
    /// `X86Comisdeq` (C# ordinal 19).
    pub const X86_COMISDEQ: Self = Self(19);
    /// `X86Comisdge` (C# ordinal 20).
    pub const X86_COMISDGE: Self = Self(20);
    /// `X86Comisdlt` (C# ordinal 21).
    pub const X86_COMISDLT: Self = Self(21);
    /// `X86Comisseq` (C# ordinal 22).
    pub const X86_COMISSEQ: Self = Self(22);
    /// `X86Comissge` (C# ordinal 23).
    pub const X86_COMISSGE: Self = Self(23);
    /// `X86Comisslt` (C# ordinal 24).
    pub const X86_COMISSLT: Self = Self(24);
    /// `X86Crc32` (C# ordinal 25).
    pub const X86_CRC32: Self = Self(25);
    /// `X86Crc32_16` (C# ordinal 26).
    pub const X86_CRC32_16: Self = Self(26);
    /// `X86Crc32_8` (C# ordinal 27).
    pub const X86_CRC32_8: Self = Self(27);
    /// `X86Cvtdq2pd` (C# ordinal 28).
    pub const X86_CVTDQ2PD: Self = Self(28);
    /// `X86Cvtdq2ps` (C# ordinal 29).
    pub const X86_CVTDQ2PS: Self = Self(29);
    /// `X86Cvtpd2dq` (C# ordinal 30).
    pub const X86_CVTPD2DQ: Self = Self(30);
    /// `X86Cvtpd2ps` (C# ordinal 31).
    pub const X86_CVTPD2PS: Self = Self(31);
    /// `X86Cvtps2dq` (C# ordinal 32).
    pub const X86_CVTPS2DQ: Self = Self(32);
    /// `X86Cvtps2pd` (C# ordinal 33).
    pub const X86_CVTPS2PD: Self = Self(33);
    /// `X86Cvtsd2si` (C# ordinal 34).
    pub const X86_CVTSD2SI: Self = Self(34);
    /// `X86Cvtsd2ss` (C# ordinal 35).
    pub const X86_CVTSD2SS: Self = Self(35);
    /// `X86Cvtsi2sd` (C# ordinal 36).
    pub const X86_CVTSI2SD: Self = Self(36);
    /// `X86Cvtsi2si` (C# ordinal 37).
    pub const X86_CVTSI2SI: Self = Self(37);
    /// `X86Cvtsi2ss` (C# ordinal 38).
    pub const X86_CVTSI2SS: Self = Self(38);
    /// `X86Cvtss2sd` (C# ordinal 39).
    pub const X86_CVTSS2SD: Self = Self(39);
    /// `X86Cvtss2si` (C# ordinal 40).
    pub const X86_CVTSS2SI: Self = Self(40);
    /// `X86Divpd` (C# ordinal 41).
    pub const X86_DIVPD: Self = Self(41);
    /// `X86Divps` (C# ordinal 42).
    pub const X86_DIVPS: Self = Self(42);
    /// `X86Divsd` (C# ordinal 43).
    pub const X86_DIVSD: Self = Self(43);
    /// `X86Divss` (C# ordinal 44).
    pub const X86_DIVSS: Self = Self(44);
    /// `X86Gf2p8affineqb` (C# ordinal 45).
    pub const X86_GF2P8AFFINEQB: Self = Self(45);
    /// `X86Haddpd` (C# ordinal 46).
    pub const X86_HADDPD: Self = Self(46);
    /// `X86Haddps` (C# ordinal 47).
    pub const X86_HADDPS: Self = Self(47);
    /// `X86Insertps` (C# ordinal 48).
    pub const X86_INSERTPS: Self = Self(48);
    /// `X86Ldmxcsr` (C# ordinal 49).
    pub const X86_LDMXCSR: Self = Self(49);
    /// `X86Maxpd` (C# ordinal 50).
    pub const X86_MAXPD: Self = Self(50);
    /// `X86Maxps` (C# ordinal 51).
    pub const X86_MAXPS: Self = Self(51);
    /// `X86Maxsd` (C# ordinal 52).
    pub const X86_MAXSD: Self = Self(52);
    /// `X86Maxss` (C# ordinal 53).
    pub const X86_MAXSS: Self = Self(53);
    /// `X86Minpd` (C# ordinal 54).
    pub const X86_MINPD: Self = Self(54);
    /// `X86Minps` (C# ordinal 55).
    pub const X86_MINPS: Self = Self(55);
    /// `X86Minsd` (C# ordinal 56).
    pub const X86_MINSD: Self = Self(56);
    /// `X86Minss` (C# ordinal 57).
    pub const X86_MINSS: Self = Self(57);
    /// `X86Movhlps` (C# ordinal 58).
    pub const X86_MOVHLPS: Self = Self(58);
    /// `X86Movlhps` (C# ordinal 59).
    pub const X86_MOVLHPS: Self = Self(59);
    /// `X86Movss` (C# ordinal 60).
    pub const X86_MOVSS: Self = Self(60);
    /// `X86Mulpd` (C# ordinal 61).
    pub const X86_MULPD: Self = Self(61);
    /// `X86Mulps` (C# ordinal 62).
    pub const X86_MULPS: Self = Self(62);
    /// `X86Mulsd` (C# ordinal 63).
    pub const X86_MULSD: Self = Self(63);
    /// `X86Mulss` (C# ordinal 64).
    pub const X86_MULSS: Self = Self(64);
    /// `X86Paddb` (C# ordinal 65).
    pub const X86_PADDB: Self = Self(65);
    /// `X86Paddd` (C# ordinal 66).
    pub const X86_PADDD: Self = Self(66);
    /// `X86Paddq` (C# ordinal 67).
    pub const X86_PADDQ: Self = Self(67);
    /// `X86Paddw` (C# ordinal 68).
    pub const X86_PADDW: Self = Self(68);
    /// `X86Palignr` (C# ordinal 69).
    pub const X86_PALIGNR: Self = Self(69);
    /// `X86Pand` (C# ordinal 70).
    pub const X86_PAND: Self = Self(70);
    /// `X86Pandn` (C# ordinal 71).
    pub const X86_PANDN: Self = Self(71);
    /// `X86Pavgb` (C# ordinal 72).
    pub const X86_PAVGB: Self = Self(72);
    /// `X86Pavgw` (C# ordinal 73).
    pub const X86_PAVGW: Self = Self(73);
    /// `X86Pblendvb` (C# ordinal 74).
    pub const X86_PBLENDVB: Self = Self(74);
    /// `X86Pclmulqdq` (C# ordinal 75).
    pub const X86_PCLMULQDQ: Self = Self(75);
    /// `X86Pcmpeqb` (C# ordinal 76).
    pub const X86_PCMPEQB: Self = Self(76);
    /// `X86Pcmpeqd` (C# ordinal 77).
    pub const X86_PCMPEQD: Self = Self(77);
    /// `X86Pcmpeqq` (C# ordinal 78).
    pub const X86_PCMPEQQ: Self = Self(78);
    /// `X86Pcmpeqw` (C# ordinal 79).
    pub const X86_PCMPEQW: Self = Self(79);
    /// `X86Pcmpgtb` (C# ordinal 80).
    pub const X86_PCMPGTB: Self = Self(80);
    /// `X86Pcmpgtd` (C# ordinal 81).
    pub const X86_PCMPGTD: Self = Self(81);
    /// `X86Pcmpgtq` (C# ordinal 82).
    pub const X86_PCMPGTQ: Self = Self(82);
    /// `X86Pcmpgtw` (C# ordinal 83).
    pub const X86_PCMPGTW: Self = Self(83);
    /// `X86Pmaxsb` (C# ordinal 84).
    pub const X86_PMAXSB: Self = Self(84);
    /// `X86Pmaxsd` (C# ordinal 85).
    pub const X86_PMAXSD: Self = Self(85);
    /// `X86Pmaxsw` (C# ordinal 86).
    pub const X86_PMAXSW: Self = Self(86);
    /// `X86Pmaxub` (C# ordinal 87).
    pub const X86_PMAXUB: Self = Self(87);
    /// `X86Pmaxud` (C# ordinal 88).
    pub const X86_PMAXUD: Self = Self(88);
    /// `X86Pmaxuw` (C# ordinal 89).
    pub const X86_PMAXUW: Self = Self(89);
    /// `X86Pminsb` (C# ordinal 90).
    pub const X86_PMINSB: Self = Self(90);
    /// `X86Pminsd` (C# ordinal 91).
    pub const X86_PMINSD: Self = Self(91);
    /// `X86Pminsw` (C# ordinal 92).
    pub const X86_PMINSW: Self = Self(92);
    /// `X86Pminub` (C# ordinal 93).
    pub const X86_PMINUB: Self = Self(93);
    /// `X86Pminud` (C# ordinal 94).
    pub const X86_PMINUD: Self = Self(94);
    /// `X86Pminuw` (C# ordinal 95).
    pub const X86_PMINUW: Self = Self(95);
    /// `X86Pmovsxbw` (C# ordinal 96).
    pub const X86_PMOVSXBW: Self = Self(96);
    /// `X86Pmovsxdq` (C# ordinal 97).
    pub const X86_PMOVSXDQ: Self = Self(97);
    /// `X86Pmovsxwd` (C# ordinal 98).
    pub const X86_PMOVSXWD: Self = Self(98);
    /// `X86Pmovzxbw` (C# ordinal 99).
    pub const X86_PMOVZXBW: Self = Self(99);
    /// `X86Pmovzxdq` (C# ordinal 100).
    pub const X86_PMOVZXDQ: Self = Self(100);
    /// `X86Pmovzxwd` (C# ordinal 101).
    pub const X86_PMOVZXWD: Self = Self(101);
    /// `X86Pmulld` (C# ordinal 102).
    pub const X86_PMULLD: Self = Self(102);
    /// `X86Pmullw` (C# ordinal 103).
    pub const X86_PMULLW: Self = Self(103);
    /// `X86Popcnt` (C# ordinal 104).
    pub const X86_POPCNT: Self = Self(104);
    /// `X86Por` (C# ordinal 105).
    pub const X86_POR: Self = Self(105);
    /// `X86Pshufb` (C# ordinal 106).
    pub const X86_PSHUFB: Self = Self(106);
    /// `X86Pshufd` (C# ordinal 107).
    pub const X86_PSHUFD: Self = Self(107);
    /// `X86Pslld` (C# ordinal 108).
    pub const X86_PSLLD: Self = Self(108);
    /// `X86Pslldq` (C# ordinal 109).
    pub const X86_PSLLDQ: Self = Self(109);
    /// `X86Psllq` (C# ordinal 110).
    pub const X86_PSLLQ: Self = Self(110);
    /// `X86Psllw` (C# ordinal 111).
    pub const X86_PSLLW: Self = Self(111);
    /// `X86Psrad` (C# ordinal 112).
    pub const X86_PSRAD: Self = Self(112);
    /// `X86Psraw` (C# ordinal 113).
    pub const X86_PSRAW: Self = Self(113);
    /// `X86Psrld` (C# ordinal 114).
    pub const X86_PSRLD: Self = Self(114);
    /// `X86Psrlq` (C# ordinal 115).
    pub const X86_PSRLQ: Self = Self(115);
    /// `X86Psrldq` (C# ordinal 116).
    pub const X86_PSRLDQ: Self = Self(116);
    /// `X86Psrlw` (C# ordinal 117).
    pub const X86_PSRLW: Self = Self(117);
    /// `X86Psubb` (C# ordinal 118).
    pub const X86_PSUBB: Self = Self(118);
    /// `X86Psubd` (C# ordinal 119).
    pub const X86_PSUBD: Self = Self(119);
    /// `X86Psubq` (C# ordinal 120).
    pub const X86_PSUBQ: Self = Self(120);
    /// `X86Psubw` (C# ordinal 121).
    pub const X86_PSUBW: Self = Self(121);
    /// `X86Punpckhbw` (C# ordinal 122).
    pub const X86_PUNPCKHBW: Self = Self(122);
    /// `X86Punpckhdq` (C# ordinal 123).
    pub const X86_PUNPCKHDQ: Self = Self(123);
    /// `X86Punpckhqdq` (C# ordinal 124).
    pub const X86_PUNPCKHQDQ: Self = Self(124);
    /// `X86Punpckhwd` (C# ordinal 125).
    pub const X86_PUNPCKHWD: Self = Self(125);
    /// `X86Punpcklbw` (C# ordinal 126).
    pub const X86_PUNPCKLBW: Self = Self(126);
    /// `X86Punpckldq` (C# ordinal 127).
    pub const X86_PUNPCKLDQ: Self = Self(127);
    /// `X86Punpcklqdq` (C# ordinal 128).
    pub const X86_PUNPCKLQDQ: Self = Self(128);
    /// `X86Punpcklwd` (C# ordinal 129).
    pub const X86_PUNPCKLWD: Self = Self(129);
    /// `X86Pxor` (C# ordinal 130).
    pub const X86_PXOR: Self = Self(130);
    /// `X86Rcpps` (C# ordinal 131).
    pub const X86_RCPPS: Self = Self(131);
    /// `X86Rcpss` (C# ordinal 132).
    pub const X86_RCPSS: Self = Self(132);
    /// `X86Roundpd` (C# ordinal 133).
    pub const X86_ROUNDPD: Self = Self(133);
    /// `X86Roundps` (C# ordinal 134).
    pub const X86_ROUNDPS: Self = Self(134);
    /// `X86Roundsd` (C# ordinal 135).
    pub const X86_ROUNDSD: Self = Self(135);
    /// `X86Roundss` (C# ordinal 136).
    pub const X86_ROUNDSS: Self = Self(136);
    /// `X86Rsqrtps` (C# ordinal 137).
    pub const X86_RSQRTPS: Self = Self(137);
    /// `X86Rsqrtss` (C# ordinal 138).
    pub const X86_RSQRTSS: Self = Self(138);
    /// `X86Sha256Msg1` (C# ordinal 139).
    pub const X86_SHA256_MSG1: Self = Self(139);
    /// `X86Sha256Msg2` (C# ordinal 140).
    pub const X86_SHA256_MSG2: Self = Self(140);
    /// `X86Sha256Rnds2` (C# ordinal 141).
    pub const X86_SHA256_RNDS2: Self = Self(141);
    /// `X86Shufpd` (C# ordinal 142).
    pub const X86_SHUFPD: Self = Self(142);
    /// `X86Shufps` (C# ordinal 143).
    pub const X86_SHUFPS: Self = Self(143);
    /// `X86Sqrtpd` (C# ordinal 144).
    pub const X86_SQRTPD: Self = Self(144);
    /// `X86Sqrtps` (C# ordinal 145).
    pub const X86_SQRTPS: Self = Self(145);
    /// `X86Sqrtsd` (C# ordinal 146).
    pub const X86_SQRTSD: Self = Self(146);
    /// `X86Sqrtss` (C# ordinal 147).
    pub const X86_SQRTSS: Self = Self(147);
    /// `X86Stmxcsr` (C# ordinal 148).
    pub const X86_STMXCSR: Self = Self(148);
    /// `X86Subpd` (C# ordinal 149).
    pub const X86_SUBPD: Self = Self(149);
    /// `X86Subps` (C# ordinal 150).
    pub const X86_SUBPS: Self = Self(150);
    /// `X86Subsd` (C# ordinal 151).
    pub const X86_SUBSD: Self = Self(151);
    /// `X86Subss` (C# ordinal 152).
    pub const X86_SUBSS: Self = Self(152);
    /// `X86Unpckhpd` (C# ordinal 153).
    pub const X86_UNPCKHPD: Self = Self(153);
    /// `X86Unpckhps` (C# ordinal 154).
    pub const X86_UNPCKHPS: Self = Self(154);
    /// `X86Unpcklpd` (C# ordinal 155).
    pub const X86_UNPCKLPD: Self = Self(155);
    /// `X86Unpcklps` (C# ordinal 156).
    pub const X86_UNPCKLPS: Self = Self(156);
    /// `X86Vcvtph2ps` (C# ordinal 157).
    pub const X86_VCVTPH2PS: Self = Self(157);
    /// `X86Vcvtps2ph` (C# ordinal 158).
    pub const X86_VCVTPS2PH: Self = Self(158);
    /// `X86Vfmadd231pd` (C# ordinal 159).
    pub const X86_VFMADD231PD: Self = Self(159);
    /// `X86Vfmadd231ps` (C# ordinal 160).
    pub const X86_VFMADD231PS: Self = Self(160);
    /// `X86Vfmadd231sd` (C# ordinal 161).
    pub const X86_VFMADD231SD: Self = Self(161);
    /// `X86Vfmadd231ss` (C# ordinal 162).
    pub const X86_VFMADD231SS: Self = Self(162);
    /// `X86Vfmsub231sd` (C# ordinal 163).
    pub const X86_VFMSUB231SD: Self = Self(163);
    /// `X86Vfmsub231ss` (C# ordinal 164).
    pub const X86_VFMSUB231SS: Self = Self(164);
    /// `X86Vfnmadd231pd` (C# ordinal 165).
    pub const X86_VFNMADD231PD: Self = Self(165);
    /// `X86Vfnmadd231ps` (C# ordinal 166).
    pub const X86_VFNMADD231PS: Self = Self(166);
    /// `X86Vfnmadd231sd` (C# ordinal 167).
    pub const X86_VFNMADD231SD: Self = Self(167);
    /// `X86Vfnmadd231ss` (C# ordinal 168).
    pub const X86_VFNMADD231SS: Self = Self(168);
    /// `X86Vfnmsub231sd` (C# ordinal 169).
    pub const X86_VFNMSUB231SD: Self = Self(169);
    /// `X86Vfnmsub231ss` (C# ordinal 170).
    pub const X86_VFNMSUB231SS: Self = Self(170);
    /// `X86Vpternlogd` (C# ordinal 171).
    pub const X86_VPTERNLOGD: Self = Self(171);
    /// `X86Xorpd` (C# ordinal 172).
    pub const X86_XORPD: Self = Self(172);
    /// `X86Xorps` (C# ordinal 173).
    pub const X86_XORPS: Self = Self(173);

    // -- Arm64 (FP and Advanced SIMD) --
    /// `Arm64AbsS` (C# ordinal 174).
    pub const ARM64_ABS_S: Self = Self(174);
    /// `Arm64AbsV` (C# ordinal 175).
    pub const ARM64_ABS_V: Self = Self(175);
    /// `Arm64AddhnV` (C# ordinal 176).
    pub const ARM64_ADDHN_V: Self = Self(176);
    /// `Arm64AddpS` (C# ordinal 177).
    pub const ARM64_ADDP_S: Self = Self(177);
    /// `Arm64AddpV` (C# ordinal 178).
    pub const ARM64_ADDP_V: Self = Self(178);
    /// `Arm64AddvV` (C# ordinal 179).
    pub const ARM64_ADDV_V: Self = Self(179);
    /// `Arm64AddS` (C# ordinal 180).
    pub const ARM64_ADD_S: Self = Self(180);
    /// `Arm64AddV` (C# ordinal 181).
    pub const ARM64_ADD_V: Self = Self(181);
    /// `Arm64AesdV` (C# ordinal 182).
    pub const ARM64_AESD_V: Self = Self(182);
    /// `Arm64AeseV` (C# ordinal 183).
    pub const ARM64_AESE_V: Self = Self(183);
    /// `Arm64AesimcV` (C# ordinal 184).
    pub const ARM64_AESIMC_V: Self = Self(184);
    /// `Arm64AesmcV` (C# ordinal 185).
    pub const ARM64_AESMC_V: Self = Self(185);
    /// `Arm64AndV` (C# ordinal 186).
    pub const ARM64_AND_V: Self = Self(186);
    /// `Arm64BicVi` (C# ordinal 187).
    pub const ARM64_BIC_VI: Self = Self(187);
    /// `Arm64BicV` (C# ordinal 188).
    pub const ARM64_BIC_V: Self = Self(188);
    /// `Arm64BifV` (C# ordinal 189).
    pub const ARM64_BIF_V: Self = Self(189);
    /// `Arm64BitV` (C# ordinal 190).
    pub const ARM64_BIT_V: Self = Self(190);
    /// `Arm64BslV` (C# ordinal 191).
    pub const ARM64_BSL_V: Self = Self(191);
    /// `Arm64ClsV` (C# ordinal 192).
    pub const ARM64_CLS_V: Self = Self(192);
    /// `Arm64ClzV` (C# ordinal 193).
    pub const ARM64_CLZ_V: Self = Self(193);
    /// `Arm64CmeqS` (C# ordinal 194).
    pub const ARM64_CMEQ_S: Self = Self(194);
    /// `Arm64CmeqV` (C# ordinal 195).
    pub const ARM64_CMEQ_V: Self = Self(195);
    /// `Arm64CmeqSz` (C# ordinal 196).
    pub const ARM64_CMEQ_SZ: Self = Self(196);
    /// `Arm64CmeqVz` (C# ordinal 197).
    pub const ARM64_CMEQ_VZ: Self = Self(197);
    /// `Arm64CmgeS` (C# ordinal 198).
    pub const ARM64_CMGE_S: Self = Self(198);
    /// `Arm64CmgeV` (C# ordinal 199).
    pub const ARM64_CMGE_V: Self = Self(199);
    /// `Arm64CmgeSz` (C# ordinal 200).
    pub const ARM64_CMGE_SZ: Self = Self(200);
    /// `Arm64CmgeVz` (C# ordinal 201).
    pub const ARM64_CMGE_VZ: Self = Self(201);
    /// `Arm64CmgtS` (C# ordinal 202).
    pub const ARM64_CMGT_S: Self = Self(202);
    /// `Arm64CmgtV` (C# ordinal 203).
    pub const ARM64_CMGT_V: Self = Self(203);
    /// `Arm64CmgtSz` (C# ordinal 204).
    pub const ARM64_CMGT_SZ: Self = Self(204);
    /// `Arm64CmgtVz` (C# ordinal 205).
    pub const ARM64_CMGT_VZ: Self = Self(205);
    /// `Arm64CmhiS` (C# ordinal 206).
    pub const ARM64_CMHI_S: Self = Self(206);
    /// `Arm64CmhiV` (C# ordinal 207).
    pub const ARM64_CMHI_V: Self = Self(207);
    /// `Arm64CmhsS` (C# ordinal 208).
    pub const ARM64_CMHS_S: Self = Self(208);
    /// `Arm64CmhsV` (C# ordinal 209).
    pub const ARM64_CMHS_V: Self = Self(209);
    /// `Arm64CmleSz` (C# ordinal 210).
    pub const ARM64_CMLE_SZ: Self = Self(210);
    /// `Arm64CmleVz` (C# ordinal 211).
    pub const ARM64_CMLE_VZ: Self = Self(211);
    /// `Arm64CmltSz` (C# ordinal 212).
    pub const ARM64_CMLT_SZ: Self = Self(212);
    /// `Arm64CmltVz` (C# ordinal 213).
    pub const ARM64_CMLT_VZ: Self = Self(213);
    /// `Arm64CmtstS` (C# ordinal 214).
    pub const ARM64_CMTST_S: Self = Self(214);
    /// `Arm64CmtstV` (C# ordinal 215).
    pub const ARM64_CMTST_V: Self = Self(215);
    /// `Arm64CntV` (C# ordinal 216).
    pub const ARM64_CNT_V: Self = Self(216);
    /// `Arm64DupSe` (C# ordinal 217).
    pub const ARM64_DUP_SE: Self = Self(217);
    /// `Arm64DupVe` (C# ordinal 218).
    pub const ARM64_DUP_VE: Self = Self(218);
    /// `Arm64DupGp` (C# ordinal 219).
    pub const ARM64_DUP_GP: Self = Self(219);
    /// `Arm64EorV` (C# ordinal 220).
    pub const ARM64_EOR_V: Self = Self(220);
    /// `Arm64ExtV` (C# ordinal 221).
    pub const ARM64_EXT_V: Self = Self(221);
    /// `Arm64FabdS` (C# ordinal 222).
    pub const ARM64_FABD_S: Self = Self(222);
    /// `Arm64FabdV` (C# ordinal 223).
    pub const ARM64_FABD_V: Self = Self(223);
    /// `Arm64FabsV` (C# ordinal 224).
    pub const ARM64_FABS_V: Self = Self(224);
    /// `Arm64FabsS` (C# ordinal 225).
    pub const ARM64_FABS_S: Self = Self(225);
    /// `Arm64FacgeS` (C# ordinal 226).
    pub const ARM64_FACGE_S: Self = Self(226);
    /// `Arm64FacgeV` (C# ordinal 227).
    pub const ARM64_FACGE_V: Self = Self(227);
    /// `Arm64FacgtS` (C# ordinal 228).
    pub const ARM64_FACGT_S: Self = Self(228);
    /// `Arm64FacgtV` (C# ordinal 229).
    pub const ARM64_FACGT_V: Self = Self(229);
    /// `Arm64FaddpS` (C# ordinal 230).
    pub const ARM64_FADDP_S: Self = Self(230);
    /// `Arm64FaddpV` (C# ordinal 231).
    pub const ARM64_FADDP_V: Self = Self(231);
    /// `Arm64FaddV` (C# ordinal 232).
    pub const ARM64_FADD_V: Self = Self(232);
    /// `Arm64FaddS` (C# ordinal 233).
    pub const ARM64_FADD_S: Self = Self(233);
    /// `Arm64FccmpeS` (C# ordinal 234).
    pub const ARM64_FCCMPE_S: Self = Self(234);
    /// `Arm64FccmpS` (C# ordinal 235).
    pub const ARM64_FCCMP_S: Self = Self(235);
    /// `Arm64FcmeqS` (C# ordinal 236).
    pub const ARM64_FCMEQ_S: Self = Self(236);
    /// `Arm64FcmeqV` (C# ordinal 237).
    pub const ARM64_FCMEQ_V: Self = Self(237);
    /// `Arm64FcmeqSz` (C# ordinal 238).
    pub const ARM64_FCMEQ_SZ: Self = Self(238);
    /// `Arm64FcmeqVz` (C# ordinal 239).
    pub const ARM64_FCMEQ_VZ: Self = Self(239);
    /// `Arm64FcmgeS` (C# ordinal 240).
    pub const ARM64_FCMGE_S: Self = Self(240);
    /// `Arm64FcmgeV` (C# ordinal 241).
    pub const ARM64_FCMGE_V: Self = Self(241);
    /// `Arm64FcmgeSz` (C# ordinal 242).
    pub const ARM64_FCMGE_SZ: Self = Self(242);
    /// `Arm64FcmgeVz` (C# ordinal 243).
    pub const ARM64_FCMGE_VZ: Self = Self(243);
    /// `Arm64FcmgtS` (C# ordinal 244).
    pub const ARM64_FCMGT_S: Self = Self(244);
    /// `Arm64FcmgtV` (C# ordinal 245).
    pub const ARM64_FCMGT_V: Self = Self(245);
    /// `Arm64FcmgtSz` (C# ordinal 246).
    pub const ARM64_FCMGT_SZ: Self = Self(246);
    /// `Arm64FcmgtVz` (C# ordinal 247).
    pub const ARM64_FCMGT_VZ: Self = Self(247);
    /// `Arm64FcmleSz` (C# ordinal 248).
    pub const ARM64_FCMLE_SZ: Self = Self(248);
    /// `Arm64FcmleVz` (C# ordinal 249).
    pub const ARM64_FCMLE_VZ: Self = Self(249);
    /// `Arm64FcmltSz` (C# ordinal 250).
    pub const ARM64_FCMLT_SZ: Self = Self(250);
    /// `Arm64FcmltVz` (C# ordinal 251).
    pub const ARM64_FCMLT_VZ: Self = Self(251);
    /// `Arm64FcmpeS` (C# ordinal 252).
    pub const ARM64_FCMPE_S: Self = Self(252);
    /// `Arm64FcmpS` (C# ordinal 253).
    pub const ARM64_FCMP_S: Self = Self(253);
    /// `Arm64FcselS` (C# ordinal 254).
    pub const ARM64_FCSEL_S: Self = Self(254);
    /// `Arm64FcvtasS` (C# ordinal 255).
    pub const ARM64_FCVTAS_S: Self = Self(255);
    /// `Arm64FcvtasV` (C# ordinal 256).
    pub const ARM64_FCVTAS_V: Self = Self(256);
    /// `Arm64FcvtasGp` (C# ordinal 257).
    pub const ARM64_FCVTAS_GP: Self = Self(257);
    /// `Arm64FcvtauS` (C# ordinal 258).
    pub const ARM64_FCVTAU_S: Self = Self(258);
    /// `Arm64FcvtauV` (C# ordinal 259).
    pub const ARM64_FCVTAU_V: Self = Self(259);
    /// `Arm64FcvtauGp` (C# ordinal 260).
    pub const ARM64_FCVTAU_GP: Self = Self(260);
    /// `Arm64FcvtlV` (C# ordinal 261).
    pub const ARM64_FCVTL_V: Self = Self(261);
    /// `Arm64FcvtmsS` (C# ordinal 262).
    pub const ARM64_FCVTMS_S: Self = Self(262);
    /// `Arm64FcvtmsV` (C# ordinal 263).
    pub const ARM64_FCVTMS_V: Self = Self(263);
    /// `Arm64FcvtmsGp` (C# ordinal 264).
    pub const ARM64_FCVTMS_GP: Self = Self(264);
    /// `Arm64FcvtmuS` (C# ordinal 265).
    pub const ARM64_FCVTMU_S: Self = Self(265);
    /// `Arm64FcvtmuV` (C# ordinal 266).
    pub const ARM64_FCVTMU_V: Self = Self(266);
    /// `Arm64FcvtmuGp` (C# ordinal 267).
    pub const ARM64_FCVTMU_GP: Self = Self(267);
    /// `Arm64FcvtnsS` (C# ordinal 268).
    pub const ARM64_FCVTNS_S: Self = Self(268);
    /// `Arm64FcvtnsV` (C# ordinal 269).
    pub const ARM64_FCVTNS_V: Self = Self(269);
    /// `Arm64FcvtnsGp` (C# ordinal 270).
    pub const ARM64_FCVTNS_GP: Self = Self(270);
    /// `Arm64FcvtnuS` (C# ordinal 271).
    pub const ARM64_FCVTNU_S: Self = Self(271);
    /// `Arm64FcvtnuV` (C# ordinal 272).
    pub const ARM64_FCVTNU_V: Self = Self(272);
    /// `Arm64FcvtnuGp` (C# ordinal 273).
    pub const ARM64_FCVTNU_GP: Self = Self(273);
    /// `Arm64FcvtnV` (C# ordinal 274).
    pub const ARM64_FCVTN_V: Self = Self(274);
    /// `Arm64FcvtpsS` (C# ordinal 275).
    pub const ARM64_FCVTPS_S: Self = Self(275);
    /// `Arm64FcvtpsV` (C# ordinal 276).
    pub const ARM64_FCVTPS_V: Self = Self(276);
    /// `Arm64FcvtpsGp` (C# ordinal 277).
    pub const ARM64_FCVTPS_GP: Self = Self(277);
    /// `Arm64FcvtpuS` (C# ordinal 278).
    pub const ARM64_FCVTPU_S: Self = Self(278);
    /// `Arm64FcvtpuV` (C# ordinal 279).
    pub const ARM64_FCVTPU_V: Self = Self(279);
    /// `Arm64FcvtpuGp` (C# ordinal 280).
    pub const ARM64_FCVTPU_GP: Self = Self(280);
    /// `Arm64FcvtxnS` (C# ordinal 281).
    pub const ARM64_FCVTXN_S: Self = Self(281);
    /// `Arm64FcvtxnV` (C# ordinal 282).
    pub const ARM64_FCVTXN_V: Self = Self(282);
    /// `Arm64FcvtzsSFixed` (C# ordinal 283).
    pub const ARM64_FCVTZS_S_FIXED: Self = Self(283);
    /// `Arm64FcvtzsVFixed` (C# ordinal 284).
    pub const ARM64_FCVTZS_V_FIXED: Self = Self(284);
    /// `Arm64FcvtzsS` (C# ordinal 285).
    pub const ARM64_FCVTZS_S: Self = Self(285);
    /// `Arm64FcvtzsV` (C# ordinal 286).
    pub const ARM64_FCVTZS_V: Self = Self(286);
    /// `Arm64FcvtzsGpFixed` (C# ordinal 287).
    pub const ARM64_FCVTZS_GP_FIXED: Self = Self(287);
    /// `Arm64FcvtzsGp` (C# ordinal 288).
    pub const ARM64_FCVTZS_GP: Self = Self(288);
    /// `Arm64FcvtzuSFixed` (C# ordinal 289).
    pub const ARM64_FCVTZU_S_FIXED: Self = Self(289);
    /// `Arm64FcvtzuVFixed` (C# ordinal 290).
    pub const ARM64_FCVTZU_V_FIXED: Self = Self(290);
    /// `Arm64FcvtzuS` (C# ordinal 291).
    pub const ARM64_FCVTZU_S: Self = Self(291);
    /// `Arm64FcvtzuV` (C# ordinal 292).
    pub const ARM64_FCVTZU_V: Self = Self(292);
    /// `Arm64FcvtzuGpFixed` (C# ordinal 293).
    pub const ARM64_FCVTZU_GP_FIXED: Self = Self(293);
    /// `Arm64FcvtzuGp` (C# ordinal 294).
    pub const ARM64_FCVTZU_GP: Self = Self(294);
    /// `Arm64FcvtS` (C# ordinal 295).
    pub const ARM64_FCVT_S: Self = Self(295);
    /// `Arm64FdivV` (C# ordinal 296).
    pub const ARM64_FDIV_V: Self = Self(296);
    /// `Arm64FdivS` (C# ordinal 297).
    pub const ARM64_FDIV_S: Self = Self(297);
    /// `Arm64FmaddS` (C# ordinal 298).
    pub const ARM64_FMADD_S: Self = Self(298);
    /// `Arm64FmaxnmpS` (C# ordinal 299).
    pub const ARM64_FMAXNMP_S: Self = Self(299);
    /// `Arm64FmaxnmpV` (C# ordinal 300).
    pub const ARM64_FMAXNMP_V: Self = Self(300);
    /// `Arm64FmaxnmvV` (C# ordinal 301).
    pub const ARM64_FMAXNMV_V: Self = Self(301);
    /// `Arm64FmaxnmV` (C# ordinal 302).
    pub const ARM64_FMAXNM_V: Self = Self(302);
    /// `Arm64FmaxnmS` (C# ordinal 303).
    pub const ARM64_FMAXNM_S: Self = Self(303);
    /// `Arm64FmaxpS` (C# ordinal 304).
    pub const ARM64_FMAXP_S: Self = Self(304);
    /// `Arm64FmaxpV` (C# ordinal 305).
    pub const ARM64_FMAXP_V: Self = Self(305);
    /// `Arm64FmaxvV` (C# ordinal 306).
    pub const ARM64_FMAXV_V: Self = Self(306);
    /// `Arm64FmaxV` (C# ordinal 307).
    pub const ARM64_FMAX_V: Self = Self(307);
    /// `Arm64FmaxS` (C# ordinal 308).
    pub const ARM64_FMAX_S: Self = Self(308);
    /// `Arm64FminnmpS` (C# ordinal 309).
    pub const ARM64_FMINNMP_S: Self = Self(309);
    /// `Arm64FminnmpV` (C# ordinal 310).
    pub const ARM64_FMINNMP_V: Self = Self(310);
    /// `Arm64FminnmvV` (C# ordinal 311).
    pub const ARM64_FMINNMV_V: Self = Self(311);
    /// `Arm64FminnmV` (C# ordinal 312).
    pub const ARM64_FMINNM_V: Self = Self(312);
    /// `Arm64FminnmS` (C# ordinal 313).
    pub const ARM64_FMINNM_S: Self = Self(313);
    /// `Arm64FminpS` (C# ordinal 314).
    pub const ARM64_FMINP_S: Self = Self(314);
    /// `Arm64FminpV` (C# ordinal 315).
    pub const ARM64_FMINP_V: Self = Self(315);
    /// `Arm64FminvV` (C# ordinal 316).
    pub const ARM64_FMINV_V: Self = Self(316);
    /// `Arm64FminV` (C# ordinal 317).
    pub const ARM64_FMIN_V: Self = Self(317);
    /// `Arm64FminS` (C# ordinal 318).
    pub const ARM64_FMIN_S: Self = Self(318);
    /// `Arm64FmlaSe` (C# ordinal 319).
    pub const ARM64_FMLA_SE: Self = Self(319);
    /// `Arm64FmlaVe` (C# ordinal 320).
    pub const ARM64_FMLA_VE: Self = Self(320);
    /// `Arm64FmlaV` (C# ordinal 321).
    pub const ARM64_FMLA_V: Self = Self(321);
    /// `Arm64FmlsSe` (C# ordinal 322).
    pub const ARM64_FMLS_SE: Self = Self(322);
    /// `Arm64FmlsVe` (C# ordinal 323).
    pub const ARM64_FMLS_VE: Self = Self(323);
    /// `Arm64FmlsV` (C# ordinal 324).
    pub const ARM64_FMLS_V: Self = Self(324);
    /// `Arm64FmovVi` (C# ordinal 325).
    pub const ARM64_FMOV_VI: Self = Self(325);
    /// `Arm64FmovS` (C# ordinal 326).
    pub const ARM64_FMOV_S: Self = Self(326);
    /// `Arm64FmovGp` (C# ordinal 327).
    pub const ARM64_FMOV_GP: Self = Self(327);
    /// `Arm64FmovSi` (C# ordinal 328).
    pub const ARM64_FMOV_SI: Self = Self(328);
    /// `Arm64FmsubS` (C# ordinal 329).
    pub const ARM64_FMSUB_S: Self = Self(329);
    /// `Arm64FmulxSe` (C# ordinal 330).
    pub const ARM64_FMULX_SE: Self = Self(330);
    /// `Arm64FmulxVe` (C# ordinal 331).
    pub const ARM64_FMULX_VE: Self = Self(331);
    /// `Arm64FmulxS` (C# ordinal 332).
    pub const ARM64_FMULX_S: Self = Self(332);
    /// `Arm64FmulxV` (C# ordinal 333).
    pub const ARM64_FMULX_V: Self = Self(333);
    /// `Arm64FmulSe` (C# ordinal 334).
    pub const ARM64_FMUL_SE: Self = Self(334);
    /// `Arm64FmulVe` (C# ordinal 335).
    pub const ARM64_FMUL_VE: Self = Self(335);
    /// `Arm64FmulV` (C# ordinal 336).
    pub const ARM64_FMUL_V: Self = Self(336);
    /// `Arm64FmulS` (C# ordinal 337).
    pub const ARM64_FMUL_S: Self = Self(337);
    /// `Arm64FnegV` (C# ordinal 338).
    pub const ARM64_FNEG_V: Self = Self(338);
    /// `Arm64FnegS` (C# ordinal 339).
    pub const ARM64_FNEG_S: Self = Self(339);
    /// `Arm64FnmaddS` (C# ordinal 340).
    pub const ARM64_FNMADD_S: Self = Self(340);
    /// `Arm64FnmsubS` (C# ordinal 341).
    pub const ARM64_FNMSUB_S: Self = Self(341);
    /// `Arm64FnmulS` (C# ordinal 342).
    pub const ARM64_FNMUL_S: Self = Self(342);
    /// `Arm64FrecpeS` (C# ordinal 343).
    pub const ARM64_FRECPE_S: Self = Self(343);
    /// `Arm64FrecpeV` (C# ordinal 344).
    pub const ARM64_FRECPE_V: Self = Self(344);
    /// `Arm64FrecpsS` (C# ordinal 345).
    pub const ARM64_FRECPS_S: Self = Self(345);
    /// `Arm64FrecpsV` (C# ordinal 346).
    pub const ARM64_FRECPS_V: Self = Self(346);
    /// `Arm64FrecpxS` (C# ordinal 347).
    pub const ARM64_FRECPX_S: Self = Self(347);
    /// `Arm64FrintaV` (C# ordinal 348).
    pub const ARM64_FRINTA_V: Self = Self(348);
    /// `Arm64FrintaS` (C# ordinal 349).
    pub const ARM64_FRINTA_S: Self = Self(349);
    /// `Arm64FrintiV` (C# ordinal 350).
    pub const ARM64_FRINTI_V: Self = Self(350);
    /// `Arm64FrintiS` (C# ordinal 351).
    pub const ARM64_FRINTI_S: Self = Self(351);
    /// `Arm64FrintmV` (C# ordinal 352).
    pub const ARM64_FRINTM_V: Self = Self(352);
    /// `Arm64FrintmS` (C# ordinal 353).
    pub const ARM64_FRINTM_S: Self = Self(353);
    /// `Arm64FrintnV` (C# ordinal 354).
    pub const ARM64_FRINTN_V: Self = Self(354);
    /// `Arm64FrintnS` (C# ordinal 355).
    pub const ARM64_FRINTN_S: Self = Self(355);
    /// `Arm64FrintpV` (C# ordinal 356).
    pub const ARM64_FRINTP_V: Self = Self(356);
    /// `Arm64FrintpS` (C# ordinal 357).
    pub const ARM64_FRINTP_S: Self = Self(357);
    /// `Arm64FrintxV` (C# ordinal 358).
    pub const ARM64_FRINTX_V: Self = Self(358);
    /// `Arm64FrintxS` (C# ordinal 359).
    pub const ARM64_FRINTX_S: Self = Self(359);
    /// `Arm64FrintzV` (C# ordinal 360).
    pub const ARM64_FRINTZ_V: Self = Self(360);
    /// `Arm64FrintzS` (C# ordinal 361).
    pub const ARM64_FRINTZ_S: Self = Self(361);
    /// `Arm64FrsqrteS` (C# ordinal 362).
    pub const ARM64_FRSQRTE_S: Self = Self(362);
    /// `Arm64FrsqrteV` (C# ordinal 363).
    pub const ARM64_FRSQRTE_V: Self = Self(363);
    /// `Arm64FrsqrtsS` (C# ordinal 364).
    pub const ARM64_FRSQRTS_S: Self = Self(364);
    /// `Arm64FrsqrtsV` (C# ordinal 365).
    pub const ARM64_FRSQRTS_V: Self = Self(365);
    /// `Arm64FsqrtV` (C# ordinal 366).
    pub const ARM64_FSQRT_V: Self = Self(366);
    /// `Arm64FsqrtS` (C# ordinal 367).
    pub const ARM64_FSQRT_S: Self = Self(367);
    /// `Arm64FsubV` (C# ordinal 368).
    pub const ARM64_FSUB_V: Self = Self(368);
    /// `Arm64FsubS` (C# ordinal 369).
    pub const ARM64_FSUB_S: Self = Self(369);
    /// `Arm64InsVe` (C# ordinal 370).
    pub const ARM64_INS_VE: Self = Self(370);
    /// `Arm64InsGp` (C# ordinal 371).
    pub const ARM64_INS_GP: Self = Self(371);
    /// `Arm64Ld1rV` (C# ordinal 372).
    pub const ARM64_LD1R_V: Self = Self(372);
    /// `Arm64Ld1Vms` (C# ordinal 373).
    pub const ARM64_LD1_VMS: Self = Self(373);
    /// `Arm64Ld1Vss` (C# ordinal 374).
    pub const ARM64_LD1_VSS: Self = Self(374);
    /// `Arm64Ld2rV` (C# ordinal 375).
    pub const ARM64_LD2R_V: Self = Self(375);
    /// `Arm64Ld2Vms` (C# ordinal 376).
    pub const ARM64_LD2_VMS: Self = Self(376);
    /// `Arm64Ld2Vss` (C# ordinal 377).
    pub const ARM64_LD2_VSS: Self = Self(377);
    /// `Arm64Ld3rV` (C# ordinal 378).
    pub const ARM64_LD3R_V: Self = Self(378);
    /// `Arm64Ld3Vms` (C# ordinal 379).
    pub const ARM64_LD3_VMS: Self = Self(379);
    /// `Arm64Ld3Vss` (C# ordinal 380).
    pub const ARM64_LD3_VSS: Self = Self(380);
    /// `Arm64Ld4rV` (C# ordinal 381).
    pub const ARM64_LD4R_V: Self = Self(381);
    /// `Arm64Ld4Vms` (C# ordinal 382).
    pub const ARM64_LD4_VMS: Self = Self(382);
    /// `Arm64Ld4Vss` (C# ordinal 383).
    pub const ARM64_LD4_VSS: Self = Self(383);
    /// `Arm64MlaVe` (C# ordinal 384).
    pub const ARM64_MLA_VE: Self = Self(384);
    /// `Arm64MlaV` (C# ordinal 385).
    pub const ARM64_MLA_V: Self = Self(385);
    /// `Arm64MlsVe` (C# ordinal 386).
    pub const ARM64_MLS_VE: Self = Self(386);
    /// `Arm64MlsV` (C# ordinal 387).
    pub const ARM64_MLS_V: Self = Self(387);
    /// `Arm64MoviV` (C# ordinal 388).
    pub const ARM64_MOVI_V: Self = Self(388);
    /// `Arm64MrsFpcr` (C# ordinal 389).
    pub const ARM64_MRS_FPCR: Self = Self(389);
    /// `Arm64MsrFpcr` (C# ordinal 390).
    pub const ARM64_MSR_FPCR: Self = Self(390);
    /// `Arm64MrsFpsr` (C# ordinal 391).
    pub const ARM64_MRS_FPSR: Self = Self(391);
    /// `Arm64MsrFpsr` (C# ordinal 392).
    pub const ARM64_MSR_FPSR: Self = Self(392);
    /// `Arm64MulVe` (C# ordinal 393).
    pub const ARM64_MUL_VE: Self = Self(393);
    /// `Arm64MulV` (C# ordinal 394).
    pub const ARM64_MUL_V: Self = Self(394);
    /// `Arm64MvniV` (C# ordinal 395).
    pub const ARM64_MVNI_V: Self = Self(395);
    /// `Arm64NegS` (C# ordinal 396).
    pub const ARM64_NEG_S: Self = Self(396);
    /// `Arm64NegV` (C# ordinal 397).
    pub const ARM64_NEG_V: Self = Self(397);
    /// `Arm64NotV` (C# ordinal 398).
    pub const ARM64_NOT_V: Self = Self(398);
    /// `Arm64OrnV` (C# ordinal 399).
    pub const ARM64_ORN_V: Self = Self(399);
    /// `Arm64OrrVi` (C# ordinal 400).
    pub const ARM64_ORR_VI: Self = Self(400);
    /// `Arm64OrrV` (C# ordinal 401).
    pub const ARM64_ORR_V: Self = Self(401);
    /// `Arm64PmullV` (C# ordinal 402).
    pub const ARM64_PMULL_V: Self = Self(402);
    /// `Arm64PmulV` (C# ordinal 403).
    pub const ARM64_PMUL_V: Self = Self(403);
    /// `Arm64RaddhnV` (C# ordinal 404).
    pub const ARM64_RADDHN_V: Self = Self(404);
    /// `Arm64RbitV` (C# ordinal 405).
    pub const ARM64_RBIT_V: Self = Self(405);
    /// `Arm64Rev16V` (C# ordinal 406).
    pub const ARM64_REV16V: Self = Self(406);
    /// `Arm64Rev32V` (C# ordinal 407).
    pub const ARM64_REV32V: Self = Self(407);
    /// `Arm64Rev64V` (C# ordinal 408).
    pub const ARM64_REV64V: Self = Self(408);
    /// `Arm64RshrnV` (C# ordinal 409).
    pub const ARM64_RSHRN_V: Self = Self(409);
    /// `Arm64RsubhnV` (C# ordinal 410).
    pub const ARM64_RSUBHN_V: Self = Self(410);
    /// `Arm64SabalV` (C# ordinal 411).
    pub const ARM64_SABAL_V: Self = Self(411);
    /// `Arm64SabaV` (C# ordinal 412).
    pub const ARM64_SABA_V: Self = Self(412);
    /// `Arm64SabdlV` (C# ordinal 413).
    pub const ARM64_SABDL_V: Self = Self(413);
    /// `Arm64SabdV` (C# ordinal 414).
    pub const ARM64_SABD_V: Self = Self(414);
    /// `Arm64SadalpV` (C# ordinal 415).
    pub const ARM64_SADALP_V: Self = Self(415);
    /// `Arm64SaddlpV` (C# ordinal 416).
    pub const ARM64_SADDLP_V: Self = Self(416);
    /// `Arm64SaddlvV` (C# ordinal 417).
    pub const ARM64_SADDLV_V: Self = Self(417);
    /// `Arm64SaddlV` (C# ordinal 418).
    pub const ARM64_SADDL_V: Self = Self(418);
    /// `Arm64SaddwV` (C# ordinal 419).
    pub const ARM64_SADDW_V: Self = Self(419);
    /// `Arm64ScvtfSFixed` (C# ordinal 420).
    pub const ARM64_SCVTF_S_FIXED: Self = Self(420);
    /// `Arm64ScvtfVFixed` (C# ordinal 421).
    pub const ARM64_SCVTF_V_FIXED: Self = Self(421);
    /// `Arm64ScvtfS` (C# ordinal 422).
    pub const ARM64_SCVTF_S: Self = Self(422);
    /// `Arm64ScvtfV` (C# ordinal 423).
    pub const ARM64_SCVTF_V: Self = Self(423);
    /// `Arm64ScvtfGpFixed` (C# ordinal 424).
    pub const ARM64_SCVTF_GP_FIXED: Self = Self(424);
    /// `Arm64ScvtfGp` (C# ordinal 425).
    pub const ARM64_SCVTF_GP: Self = Self(425);
    /// `Arm64Sha1cV` (C# ordinal 426).
    pub const ARM64_SHA1C_V: Self = Self(426);
    /// `Arm64Sha1hV` (C# ordinal 427).
    pub const ARM64_SHA1H_V: Self = Self(427);
    /// `Arm64Sha1mV` (C# ordinal 428).
    pub const ARM64_SHA1M_V: Self = Self(428);
    /// `Arm64Sha1pV` (C# ordinal 429).
    pub const ARM64_SHA1P_V: Self = Self(429);
    /// `Arm64Sha1su0V` (C# ordinal 430).
    pub const ARM64_SHA1SU0V: Self = Self(430);
    /// `Arm64Sha1su1V` (C# ordinal 431).
    pub const ARM64_SHA1SU1V: Self = Self(431);
    /// `Arm64Sha256h2V` (C# ordinal 432).
    pub const ARM64_SHA256H2V: Self = Self(432);
    /// `Arm64Sha256hV` (C# ordinal 433).
    pub const ARM64_SHA256H_V: Self = Self(433);
    /// `Arm64Sha256su0V` (C# ordinal 434).
    pub const ARM64_SHA256SU0V: Self = Self(434);
    /// `Arm64Sha256su1V` (C# ordinal 435).
    pub const ARM64_SHA256SU1V: Self = Self(435);
    /// `Arm64ShaddV` (C# ordinal 436).
    pub const ARM64_SHADD_V: Self = Self(436);
    /// `Arm64ShllV` (C# ordinal 437).
    pub const ARM64_SHLL_V: Self = Self(437);
    /// `Arm64ShlS` (C# ordinal 438).
    pub const ARM64_SHL_S: Self = Self(438);
    /// `Arm64ShlV` (C# ordinal 439).
    pub const ARM64_SHL_V: Self = Self(439);
    /// `Arm64ShrnV` (C# ordinal 440).
    pub const ARM64_SHRN_V: Self = Self(440);
    /// `Arm64ShsubV` (C# ordinal 441).
    pub const ARM64_SHSUB_V: Self = Self(441);
    /// `Arm64SliS` (C# ordinal 442).
    pub const ARM64_SLI_S: Self = Self(442);
    /// `Arm64SliV` (C# ordinal 443).
    pub const ARM64_SLI_V: Self = Self(443);
    /// `Arm64SmaxpV` (C# ordinal 444).
    pub const ARM64_SMAXP_V: Self = Self(444);
    /// `Arm64SmaxvV` (C# ordinal 445).
    pub const ARM64_SMAXV_V: Self = Self(445);
    /// `Arm64SmaxV` (C# ordinal 446).
    pub const ARM64_SMAX_V: Self = Self(446);
    /// `Arm64SminpV` (C# ordinal 447).
    pub const ARM64_SMINP_V: Self = Self(447);
    /// `Arm64SminvV` (C# ordinal 448).
    pub const ARM64_SMINV_V: Self = Self(448);
    /// `Arm64SminV` (C# ordinal 449).
    pub const ARM64_SMIN_V: Self = Self(449);
    /// `Arm64SmlalVe` (C# ordinal 450).
    pub const ARM64_SMLAL_VE: Self = Self(450);
    /// `Arm64SmlalV` (C# ordinal 451).
    pub const ARM64_SMLAL_V: Self = Self(451);
    /// `Arm64SmlslVe` (C# ordinal 452).
    pub const ARM64_SMLSL_VE: Self = Self(452);
    /// `Arm64SmlslV` (C# ordinal 453).
    pub const ARM64_SMLSL_V: Self = Self(453);
    /// `Arm64SmovV` (C# ordinal 454).
    pub const ARM64_SMOV_V: Self = Self(454);
    /// `Arm64SmullVe` (C# ordinal 455).
    pub const ARM64_SMULL_VE: Self = Self(455);
    /// `Arm64SmullV` (C# ordinal 456).
    pub const ARM64_SMULL_V: Self = Self(456);
    /// `Arm64SqabsS` (C# ordinal 457).
    pub const ARM64_SQABS_S: Self = Self(457);
    /// `Arm64SqabsV` (C# ordinal 458).
    pub const ARM64_SQABS_V: Self = Self(458);
    /// `Arm64SqaddS` (C# ordinal 459).
    pub const ARM64_SQADD_S: Self = Self(459);
    /// `Arm64SqaddV` (C# ordinal 460).
    pub const ARM64_SQADD_V: Self = Self(460);
    /// `Arm64SqdmlalSe` (C# ordinal 461).
    pub const ARM64_SQDMLAL_SE: Self = Self(461);
    /// `Arm64SqdmlalVe` (C# ordinal 462).
    pub const ARM64_SQDMLAL_VE: Self = Self(462);
    /// `Arm64SqdmlalS` (C# ordinal 463).
    pub const ARM64_SQDMLAL_S: Self = Self(463);
    /// `Arm64SqdmlalV` (C# ordinal 464).
    pub const ARM64_SQDMLAL_V: Self = Self(464);
    /// `Arm64SqdmlslSe` (C# ordinal 465).
    pub const ARM64_SQDMLSL_SE: Self = Self(465);
    /// `Arm64SqdmlslVe` (C# ordinal 466).
    pub const ARM64_SQDMLSL_VE: Self = Self(466);
    /// `Arm64SqdmlslS` (C# ordinal 467).
    pub const ARM64_SQDMLSL_S: Self = Self(467);
    /// `Arm64SqdmlslV` (C# ordinal 468).
    pub const ARM64_SQDMLSL_V: Self = Self(468);
    /// `Arm64SqdmulhSe` (C# ordinal 469).
    pub const ARM64_SQDMULH_SE: Self = Self(469);
    /// `Arm64SqdmulhVe` (C# ordinal 470).
    pub const ARM64_SQDMULH_VE: Self = Self(470);
    /// `Arm64SqdmulhS` (C# ordinal 471).
    pub const ARM64_SQDMULH_S: Self = Self(471);
    /// `Arm64SqdmulhV` (C# ordinal 472).
    pub const ARM64_SQDMULH_V: Self = Self(472);
    /// `Arm64SqdmullSe` (C# ordinal 473).
    pub const ARM64_SQDMULL_SE: Self = Self(473);
    /// `Arm64SqdmullVe` (C# ordinal 474).
    pub const ARM64_SQDMULL_VE: Self = Self(474);
    /// `Arm64SqdmullS` (C# ordinal 475).
    pub const ARM64_SQDMULL_S: Self = Self(475);
    /// `Arm64SqdmullV` (C# ordinal 476).
    pub const ARM64_SQDMULL_V: Self = Self(476);
    /// `Arm64SqnegS` (C# ordinal 477).
    pub const ARM64_SQNEG_S: Self = Self(477);
    /// `Arm64SqnegV` (C# ordinal 478).
    pub const ARM64_SQNEG_V: Self = Self(478);
    /// `Arm64SqrdmulhSe` (C# ordinal 479).
    pub const ARM64_SQRDMULH_SE: Self = Self(479);
    /// `Arm64SqrdmulhVe` (C# ordinal 480).
    pub const ARM64_SQRDMULH_VE: Self = Self(480);
    /// `Arm64SqrdmulhS` (C# ordinal 481).
    pub const ARM64_SQRDMULH_S: Self = Self(481);
    /// `Arm64SqrdmulhV` (C# ordinal 482).
    pub const ARM64_SQRDMULH_V: Self = Self(482);
    /// `Arm64SqrshlS` (C# ordinal 483).
    pub const ARM64_SQRSHL_S: Self = Self(483);
    /// `Arm64SqrshlV` (C# ordinal 484).
    pub const ARM64_SQRSHL_V: Self = Self(484);
    /// `Arm64SqrshrnS` (C# ordinal 485).
    pub const ARM64_SQRSHRN_S: Self = Self(485);
    /// `Arm64SqrshrnV` (C# ordinal 486).
    pub const ARM64_SQRSHRN_V: Self = Self(486);
    /// `Arm64SqrshrunS` (C# ordinal 487).
    pub const ARM64_SQRSHRUN_S: Self = Self(487);
    /// `Arm64SqrshrunV` (C# ordinal 488).
    pub const ARM64_SQRSHRUN_V: Self = Self(488);
    /// `Arm64SqshluS` (C# ordinal 489).
    pub const ARM64_SQSHLU_S: Self = Self(489);
    /// `Arm64SqshluV` (C# ordinal 490).
    pub const ARM64_SQSHLU_V: Self = Self(490);
    /// `Arm64SqshlSi` (C# ordinal 491).
    pub const ARM64_SQSHL_SI: Self = Self(491);
    /// `Arm64SqshlVi` (C# ordinal 492).
    pub const ARM64_SQSHL_VI: Self = Self(492);
    /// `Arm64SqshlS` (C# ordinal 493).
    pub const ARM64_SQSHL_S: Self = Self(493);
    /// `Arm64SqshlV` (C# ordinal 494).
    pub const ARM64_SQSHL_V: Self = Self(494);
    /// `Arm64SqshrnS` (C# ordinal 495).
    pub const ARM64_SQSHRN_S: Self = Self(495);
    /// `Arm64SqshrnV` (C# ordinal 496).
    pub const ARM64_SQSHRN_V: Self = Self(496);
    /// `Arm64SqshrunS` (C# ordinal 497).
    pub const ARM64_SQSHRUN_S: Self = Self(497);
    /// `Arm64SqshrunV` (C# ordinal 498).
    pub const ARM64_SQSHRUN_V: Self = Self(498);
    /// `Arm64SqsubS` (C# ordinal 499).
    pub const ARM64_SQSUB_S: Self = Self(499);
    /// `Arm64SqsubV` (C# ordinal 500).
    pub const ARM64_SQSUB_V: Self = Self(500);
    /// `Arm64SqxtnS` (C# ordinal 501).
    pub const ARM64_SQXTN_S: Self = Self(501);
    /// `Arm64SqxtnV` (C# ordinal 502).
    pub const ARM64_SQXTN_V: Self = Self(502);
    /// `Arm64SqxtunS` (C# ordinal 503).
    pub const ARM64_SQXTUN_S: Self = Self(503);
    /// `Arm64SqxtunV` (C# ordinal 504).
    pub const ARM64_SQXTUN_V: Self = Self(504);
    /// `Arm64SrhaddV` (C# ordinal 505).
    pub const ARM64_SRHADD_V: Self = Self(505);
    /// `Arm64SriS` (C# ordinal 506).
    pub const ARM64_SRI_S: Self = Self(506);
    /// `Arm64SriV` (C# ordinal 507).
    pub const ARM64_SRI_V: Self = Self(507);
    /// `Arm64SrshlS` (C# ordinal 508).
    pub const ARM64_SRSHL_S: Self = Self(508);
    /// `Arm64SrshlV` (C# ordinal 509).
    pub const ARM64_SRSHL_V: Self = Self(509);
    /// `Arm64SrshrS` (C# ordinal 510).
    pub const ARM64_SRSHR_S: Self = Self(510);
    /// `Arm64SrshrV` (C# ordinal 511).
    pub const ARM64_SRSHR_V: Self = Self(511);
    /// `Arm64SrsraS` (C# ordinal 512).
    pub const ARM64_SRSRA_S: Self = Self(512);
    /// `Arm64SrsraV` (C# ordinal 513).
    pub const ARM64_SRSRA_V: Self = Self(513);
    /// `Arm64SshllV` (C# ordinal 514).
    pub const ARM64_SSHLL_V: Self = Self(514);
    /// `Arm64SshlS` (C# ordinal 515).
    pub const ARM64_SSHL_S: Self = Self(515);
    /// `Arm64SshlV` (C# ordinal 516).
    pub const ARM64_SSHL_V: Self = Self(516);
    /// `Arm64SshrS` (C# ordinal 517).
    pub const ARM64_SSHR_S: Self = Self(517);
    /// `Arm64SshrV` (C# ordinal 518).
    pub const ARM64_SSHR_V: Self = Self(518);
    /// `Arm64SsraS` (C# ordinal 519).
    pub const ARM64_SSRA_S: Self = Self(519);
    /// `Arm64SsraV` (C# ordinal 520).
    pub const ARM64_SSRA_V: Self = Self(520);
    /// `Arm64SsublV` (C# ordinal 521).
    pub const ARM64_SSUBL_V: Self = Self(521);
    /// `Arm64SsubwV` (C# ordinal 522).
    pub const ARM64_SSUBW_V: Self = Self(522);
    /// `Arm64St1Vms` (C# ordinal 523).
    pub const ARM64_ST1_VMS: Self = Self(523);
    /// `Arm64St1Vss` (C# ordinal 524).
    pub const ARM64_ST1_VSS: Self = Self(524);
    /// `Arm64St2Vms` (C# ordinal 525).
    pub const ARM64_ST2_VMS: Self = Self(525);
    /// `Arm64St2Vss` (C# ordinal 526).
    pub const ARM64_ST2_VSS: Self = Self(526);
    /// `Arm64St3Vms` (C# ordinal 527).
    pub const ARM64_ST3_VMS: Self = Self(527);
    /// `Arm64St3Vss` (C# ordinal 528).
    pub const ARM64_ST3_VSS: Self = Self(528);
    /// `Arm64St4Vms` (C# ordinal 529).
    pub const ARM64_ST4_VMS: Self = Self(529);
    /// `Arm64St4Vss` (C# ordinal 530).
    pub const ARM64_ST4_VSS: Self = Self(530);
    /// `Arm64SubhnV` (C# ordinal 531).
    pub const ARM64_SUBHN_V: Self = Self(531);
    /// `Arm64SubS` (C# ordinal 532).
    pub const ARM64_SUB_S: Self = Self(532);
    /// `Arm64SubV` (C# ordinal 533).
    pub const ARM64_SUB_V: Self = Self(533);
    /// `Arm64SuqaddS` (C# ordinal 534).
    pub const ARM64_SUQADD_S: Self = Self(534);
    /// `Arm64SuqaddV` (C# ordinal 535).
    pub const ARM64_SUQADD_V: Self = Self(535);
    /// `Arm64TblV` (C# ordinal 536).
    pub const ARM64_TBL_V: Self = Self(536);
    /// `Arm64TbxV` (C# ordinal 537).
    pub const ARM64_TBX_V: Self = Self(537);
    /// `Arm64Trn1V` (C# ordinal 538).
    pub const ARM64_TRN1V: Self = Self(538);
    /// `Arm64Trn2V` (C# ordinal 539).
    pub const ARM64_TRN2V: Self = Self(539);
    /// `Arm64UabalV` (C# ordinal 540).
    pub const ARM64_UABAL_V: Self = Self(540);
    /// `Arm64UabaV` (C# ordinal 541).
    pub const ARM64_UABA_V: Self = Self(541);
    /// `Arm64UabdlV` (C# ordinal 542).
    pub const ARM64_UABDL_V: Self = Self(542);
    /// `Arm64UabdV` (C# ordinal 543).
    pub const ARM64_UABD_V: Self = Self(543);
    /// `Arm64UadalpV` (C# ordinal 544).
    pub const ARM64_UADALP_V: Self = Self(544);
    /// `Arm64UaddlpV` (C# ordinal 545).
    pub const ARM64_UADDLP_V: Self = Self(545);
    /// `Arm64UaddlvV` (C# ordinal 546).
    pub const ARM64_UADDLV_V: Self = Self(546);
    /// `Arm64UaddlV` (C# ordinal 547).
    pub const ARM64_UADDL_V: Self = Self(547);
    /// `Arm64UaddwV` (C# ordinal 548).
    pub const ARM64_UADDW_V: Self = Self(548);
    /// `Arm64UcvtfSFixed` (C# ordinal 549).
    pub const ARM64_UCVTF_S_FIXED: Self = Self(549);
    /// `Arm64UcvtfVFixed` (C# ordinal 550).
    pub const ARM64_UCVTF_V_FIXED: Self = Self(550);
    /// `Arm64UcvtfS` (C# ordinal 551).
    pub const ARM64_UCVTF_S: Self = Self(551);
    /// `Arm64UcvtfV` (C# ordinal 552).
    pub const ARM64_UCVTF_V: Self = Self(552);
    /// `Arm64UcvtfGpFixed` (C# ordinal 553).
    pub const ARM64_UCVTF_GP_FIXED: Self = Self(553);
    /// `Arm64UcvtfGp` (C# ordinal 554).
    pub const ARM64_UCVTF_GP: Self = Self(554);
    /// `Arm64UhaddV` (C# ordinal 555).
    pub const ARM64_UHADD_V: Self = Self(555);
    /// `Arm64UhsubV` (C# ordinal 556).
    pub const ARM64_UHSUB_V: Self = Self(556);
    /// `Arm64UmaxpV` (C# ordinal 557).
    pub const ARM64_UMAXP_V: Self = Self(557);
    /// `Arm64UmaxvV` (C# ordinal 558).
    pub const ARM64_UMAXV_V: Self = Self(558);
    /// `Arm64UmaxV` (C# ordinal 559).
    pub const ARM64_UMAX_V: Self = Self(559);
    /// `Arm64UminpV` (C# ordinal 560).
    pub const ARM64_UMINP_V: Self = Self(560);
    /// `Arm64UminvV` (C# ordinal 561).
    pub const ARM64_UMINV_V: Self = Self(561);
    /// `Arm64UminV` (C# ordinal 562).
    pub const ARM64_UMIN_V: Self = Self(562);
    /// `Arm64UmlalVe` (C# ordinal 563).
    pub const ARM64_UMLAL_VE: Self = Self(563);
    /// `Arm64UmlalV` (C# ordinal 564).
    pub const ARM64_UMLAL_V: Self = Self(564);
    /// `Arm64UmlslVe` (C# ordinal 565).
    pub const ARM64_UMLSL_VE: Self = Self(565);
    /// `Arm64UmlslV` (C# ordinal 566).
    pub const ARM64_UMLSL_V: Self = Self(566);
    /// `Arm64UmovV` (C# ordinal 567).
    pub const ARM64_UMOV_V: Self = Self(567);
    /// `Arm64UmullVe` (C# ordinal 568).
    pub const ARM64_UMULL_VE: Self = Self(568);
    /// `Arm64UmullV` (C# ordinal 569).
    pub const ARM64_UMULL_V: Self = Self(569);
    /// `Arm64UqaddS` (C# ordinal 570).
    pub const ARM64_UQADD_S: Self = Self(570);
    /// `Arm64UqaddV` (C# ordinal 571).
    pub const ARM64_UQADD_V: Self = Self(571);
    /// `Arm64UqrshlS` (C# ordinal 572).
    pub const ARM64_UQRSHL_S: Self = Self(572);
    /// `Arm64UqrshlV` (C# ordinal 573).
    pub const ARM64_UQRSHL_V: Self = Self(573);
    /// `Arm64UqrshrnS` (C# ordinal 574).
    pub const ARM64_UQRSHRN_S: Self = Self(574);
    /// `Arm64UqrshrnV` (C# ordinal 575).
    pub const ARM64_UQRSHRN_V: Self = Self(575);
    /// `Arm64UqshlSi` (C# ordinal 576).
    pub const ARM64_UQSHL_SI: Self = Self(576);
    /// `Arm64UqshlVi` (C# ordinal 577).
    pub const ARM64_UQSHL_VI: Self = Self(577);
    /// `Arm64UqshlS` (C# ordinal 578).
    pub const ARM64_UQSHL_S: Self = Self(578);
    /// `Arm64UqshlV` (C# ordinal 579).
    pub const ARM64_UQSHL_V: Self = Self(579);
    /// `Arm64UqshrnS` (C# ordinal 580).
    pub const ARM64_UQSHRN_S: Self = Self(580);
    /// `Arm64UqshrnV` (C# ordinal 581).
    pub const ARM64_UQSHRN_V: Self = Self(581);
    /// `Arm64UqsubS` (C# ordinal 582).
    pub const ARM64_UQSUB_S: Self = Self(582);
    /// `Arm64UqsubV` (C# ordinal 583).
    pub const ARM64_UQSUB_V: Self = Self(583);
    /// `Arm64UqxtnS` (C# ordinal 584).
    pub const ARM64_UQXTN_S: Self = Self(584);
    /// `Arm64UqxtnV` (C# ordinal 585).
    pub const ARM64_UQXTN_V: Self = Self(585);
    /// `Arm64UrecpeV` (C# ordinal 586).
    pub const ARM64_URECPE_V: Self = Self(586);
    /// `Arm64UrhaddV` (C# ordinal 587).
    pub const ARM64_URHADD_V: Self = Self(587);
    /// `Arm64UrshlS` (C# ordinal 588).
    pub const ARM64_URSHL_S: Self = Self(588);
    /// `Arm64UrshlV` (C# ordinal 589).
    pub const ARM64_URSHL_V: Self = Self(589);
    /// `Arm64UrshrS` (C# ordinal 590).
    pub const ARM64_URSHR_S: Self = Self(590);
    /// `Arm64UrshrV` (C# ordinal 591).
    pub const ARM64_URSHR_V: Self = Self(591);
    /// `Arm64UrsqrteV` (C# ordinal 592).
    pub const ARM64_URSQRTE_V: Self = Self(592);
    /// `Arm64UrsraS` (C# ordinal 593).
    pub const ARM64_URSRA_S: Self = Self(593);
    /// `Arm64UrsraV` (C# ordinal 594).
    pub const ARM64_URSRA_V: Self = Self(594);
    /// `Arm64UshllV` (C# ordinal 595).
    pub const ARM64_USHLL_V: Self = Self(595);
    /// `Arm64UshlS` (C# ordinal 596).
    pub const ARM64_USHL_S: Self = Self(596);
    /// `Arm64UshlV` (C# ordinal 597).
    pub const ARM64_USHL_V: Self = Self(597);
    /// `Arm64UshrS` (C# ordinal 598).
    pub const ARM64_USHR_S: Self = Self(598);
    /// `Arm64UshrV` (C# ordinal 599).
    pub const ARM64_USHR_V: Self = Self(599);
    /// `Arm64UsqaddS` (C# ordinal 600).
    pub const ARM64_USQADD_S: Self = Self(600);
    /// `Arm64UsqaddV` (C# ordinal 601).
    pub const ARM64_USQADD_V: Self = Self(601);
    /// `Arm64UsraS` (C# ordinal 602).
    pub const ARM64_USRA_S: Self = Self(602);
    /// `Arm64UsraV` (C# ordinal 603).
    pub const ARM64_USRA_V: Self = Self(603);
    /// `Arm64UsublV` (C# ordinal 604).
    pub const ARM64_USUBL_V: Self = Self(604);
    /// `Arm64UsubwV` (C# ordinal 605).
    pub const ARM64_USUBW_V: Self = Self(605);
    /// `Arm64Uzp1V` (C# ordinal 606).
    pub const ARM64_UZP1V: Self = Self(606);
    /// `Arm64Uzp2V` (C# ordinal 607).
    pub const ARM64_UZP2V: Self = Self(607);
    /// `Arm64XtnV` (C# ordinal 608).
    pub const ARM64_XTN_V: Self = Self(608);
    /// `Arm64Zip1V` (C# ordinal 609).
    pub const ARM64_ZIP1V: Self = Self(609);
    /// `Arm64Zip2V` (C# ordinal 610).
    pub const ARM64_ZIP2V: Self = Self(610);

    // -- ARM64 vector metadata flag bits --

    /// C#: `Arm64VTypeShift = 13`
    pub const ARM64_V_TYPE_SHIFT: u16 = 0x000d;
    /// C#: `Arm64VTypeMask = 1 << Arm64VTypeShift`
    pub const ARM64_V_TYPE_MASK: u16 = 0x2000;
    /// C#: `Arm64V64 = 0 << Arm64VTypeShift`
    pub const ARM64_V64: u16 = 0x0000;
    /// C#: `Arm64V128 = 1 << Arm64VTypeShift`
    pub const ARM64_V128: u16 = 0x2000;
    /// C#: `Arm64VSizeShift = 14`
    pub const ARM64_V_SIZE_SHIFT: u16 = 0x000e;
    /// C#: `Arm64VSizeMask = 3 << Arm64VSizeShift`
    pub const ARM64_V_SIZE_MASK: u16 = 0xc000;
    /// C#: `Arm64VFloat = 0 << Arm64VSizeShift`
    pub const ARM64_V_FLOAT: u16 = 0x0000;
    /// C#: `Arm64VDouble = 1 << Arm64VSizeShift`
    pub const ARM64_V_DOUBLE: u16 = 0x4000;
    /// C#: `Arm64VByte = 0 << Arm64VSizeShift`
    pub const ARM64_V_BYTE: u16 = 0x0000;
    /// C#: `Arm64VHWord = 1 << Arm64VSizeShift`
    pub const ARM64_VH_WORD: u16 = 0x4000;
    /// C#: `Arm64VWord = 2 << Arm64VSizeShift`
    pub const ARM64_V_WORD: u16 = 0x8000;
    /// C#: `Arm64VDWord = 3 << Arm64VSizeShift`
    pub const ARM64_VD_WORD: u16 = 0xc000;

    /// Create from a raw `u16` value.
    #[must_use]
    pub const fn from_raw(value: u16) -> Self {
        Self(value)
    }

    /// Return the raw `u16` value.
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Extract the base opcode index (bits 0..12).
    #[must_use]
    pub const fn opcode(self) -> u16 {
        self.0 & 0x1FFF
    }

    /// Combine this intrinsic opcode with ARM64 flag bits.
    #[must_use]
    pub const fn with_flags(self, flags: u16) -> Self {
        Self(self.0 | flags)
    }
}

impl core::ops::BitOr<u16> for Intrinsic {
    type Output = Self;

    fn bitor(self, rhs: u16) -> Self {
        Self(self.0 | rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_count() {
        // The C# enum has 611 opcode variants (sequential from 0).
        // Last variant has index 610.
        assert_eq!(Intrinsic::ARM64_ZIP2V.raw(), 610);
    }

    #[test]
    fn first_is_zero() {
        assert_eq!(Intrinsic::X86_ADDPD.raw(), 0);
    }

    #[test]
    fn opcode_extracts_bottom_13_bits() {
        let intr = Intrinsic::from_raw(0xE042);
        assert_eq!(intr.opcode(), 0x0042);
    }

    #[test]
    fn with_flags_combines() {
        let base = Intrinsic::X86_ADDPD;
        let combined = base | Intrinsic::ARM64_V128;
        assert_eq!(combined.raw(), Intrinsic::ARM64_V128);
        assert_eq!(combined.opcode(), 0);
    }

    #[test]
    fn default_is_zero() {
        assert_eq!(Intrinsic::default().raw(), 0);
    }
}
