// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute Queue Meta Data (QMD) bitfield struct.

use super::compute_qmd_enums::{
    ApiVisibleCallLimit, CwdMembarType, DependentQmdType, Fp32F2iNanBehavior, Fp32NanBehavior,
    Fp32NarrowInstruction, L1Configuration, ReductionFormat, ReductionOp, ReleaseMembarType,
    SharedMemoryBankMapping, StructureSize,
};
use crate::engine::types::SamplerIndex;

/// Number of 32-bit words in the QMD.
const QMD_WORD_COUNT: usize = 64;

/// Compute Queue Meta Data.
///
/// A 64-word (256-byte) packed bitfield block describing a compute dispatch.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct ComputeQmd {
    words: [i32; QMD_WORD_COUNT],
}

impl ComputeQmd {
    /// Constructs a [`ComputeQmd`] from its 64 packed 32-bit words (e.g. from
    /// Ampere `NVC7C0_LOAD_INLINE_QMD_DATA(0..63)`).
    #[must_use]
    pub const fn from_words(words: [i32; QMD_WORD_COUNT]) -> Self {
        Self { words }
    }

    /// Serializes the 64 packed QMD words into a little-endian 256-byte block.
    #[must_use]
    #[allow(clippy::wrong_self_convention)]
    pub fn to_le_bytes(&self) -> [u8; QMD_WORD_COUNT * 4] {
        let mut out = [0u8; QMD_WORD_COUNT * 4];
        for (i, &w) in self.words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Extracts a single bit from the packed words.
    #[inline]
    #[must_use]
    const fn bit(&self, bit: usize) -> bool {
        (self.words[bit >> 5] & (1 << (bit & 31))) != 0
    }

    /// Extracts a bit range `[lower..=upper]` from the packed words.
    #[inline]
    #[must_use]
    const fn bit_range(&self, upper: usize, lower: usize) -> i32 {
        let mask = (u32::MAX >> (32 - (upper - lower + 1))) as i32;
        (self.words[lower >> 5] >> (lower & 31)) & mask
    }

    // -- accessors sorted by bit offset --

    /// Outer put pointer (bits 30..0).
    #[must_use]
    pub const fn outer_put(&self) -> i32 {
        self.bit_range(30, 0)
    }

    /// Outer overflow flag (bit 31).
    #[must_use]
    pub const fn outer_overflow(&self) -> bool {
        self.bit(31)
    }

    /// Outer get pointer (bits 62..32).
    #[must_use]
    pub const fn outer_get(&self) -> i32 {
        self.bit_range(62, 32)
    }

    /// Outer sticky overflow flag (bit 63).
    #[must_use]
    pub const fn outer_sticky_overflow(&self) -> bool {
        self.bit(63)
    }

    /// Inner get pointer (bits 94..64).
    #[must_use]
    pub const fn inner_get(&self) -> i32 {
        self.bit_range(94, 64)
    }

    /// Inner overflow flag (bit 95).
    #[must_use]
    pub const fn inner_overflow(&self) -> bool {
        self.bit(95)
    }

    /// Inner put pointer (bits 126..96).
    #[must_use]
    pub const fn inner_put(&self) -> i32 {
        self.bit_range(126, 96)
    }

    /// Inner sticky overflow flag (bit 127).
    #[must_use]
    pub const fn inner_sticky_overflow(&self) -> bool {
        self.bit(127)
    }

    /// Reserved A field (bits 159..128).
    #[must_use]
    pub const fn qmd_reserved_aa(&self) -> i32 {
        self.bit_range(159, 128)
    }

    /// Dependent QMD pointer (bits 191..160).
    #[must_use]
    pub const fn dependent_qmd_pointer(&self) -> i32 {
        self.bit_range(191, 160)
    }

    /// QMD group ID (bits 197..192).
    #[must_use]
    pub const fn qmd_group_id(&self) -> i32 {
        self.bit_range(197, 192)
    }

    /// SM global caching enable (bit 198).
    #[must_use]
    pub const fn sm_global_caching_enable(&self) -> bool {
        self.bit(198)
    }

    /// Run CTA in one SM partition (bit 199).
    #[must_use]
    pub const fn run_cta_in_one_sm_partition(&self) -> bool {
        self.bit(199)
    }

    /// Is queue (bit 200).
    #[must_use]
    pub const fn is_queue(&self) -> bool {
        self.bit(200)
    }

    /// Add to head of QMD group linked list (bit 201).
    #[must_use]
    pub const fn add_to_head_of_qmd_group_linked_list(&self) -> bool {
        self.bit(201)
    }

    /// Semaphore release enable 0 (bit 202).
    #[must_use]
    pub const fn semaphore_release_enable0(&self) -> bool {
        self.bit(202)
    }

    /// Semaphore release enable 1 (bit 203).
    #[must_use]
    pub const fn semaphore_release_enable1(&self) -> bool {
        self.bit(203)
    }

    /// Require scheduling PCAS (bit 204).
    #[must_use]
    pub const fn require_scheduling_pcas(&self) -> bool {
        self.bit(204)
    }

    /// Dependent QMD schedule enable (bit 205).
    #[must_use]
    pub const fn dependent_qmd_schedule_enable(&self) -> bool {
        self.bit(205)
    }

    /// Dependent QMD type (bit 206).
    #[must_use]
    pub const fn dependent_qmd_type(&self) -> DependentQmdType {
        unsafe { core::mem::transmute(self.bit_range(206, 206) as u8) }
    }

    /// Dependent QMD field copy (bit 207).
    #[must_use]
    pub const fn dependent_qmd_field_copy(&self) -> bool {
        self.bit(207)
    }

    /// Reserved B field (bits 223..208).
    #[must_use]
    pub const fn qmd_reserved_b(&self) -> i32 {
        self.bit_range(223, 208)
    }

    /// Circular queue size (bits 248..224).
    #[must_use]
    pub const fn circular_queue_size(&self) -> i32 {
        self.bit_range(248, 224)
    }

    /// Reserved C (bit 249).
    #[must_use]
    pub const fn qmd_reserved_c(&self) -> bool {
        self.bit(249)
    }

    /// Invalidate texture header cache (bit 250).
    #[must_use]
    pub const fn invalidate_texture_header_cache(&self) -> bool {
        self.bit(250)
    }

    /// Invalidate texture sampler cache (bit 251).
    #[must_use]
    pub const fn invalidate_texture_sampler_cache(&self) -> bool {
        self.bit(251)
    }

    /// Invalidate texture data cache (bit 252).
    #[must_use]
    pub const fn invalidate_texture_data_cache(&self) -> bool {
        self.bit(252)
    }

    /// Invalidate shader data cache (bit 253).
    #[must_use]
    pub const fn invalidate_shader_data_cache(&self) -> bool {
        self.bit(253)
    }

    /// Invalidate instruction cache (bit 254).
    #[must_use]
    pub const fn invalidate_instruction_cache(&self) -> bool {
        self.bit(254)
    }

    /// Invalidate shader constant cache (bit 255).
    #[must_use]
    pub const fn invalidate_shader_constant_cache(&self) -> bool {
        self.bit(255)
    }

    /// Program offset (bits 287..256).
    #[must_use]
    pub const fn program_offset(&self) -> i32 {
        self.bit_range(287, 256)
    }

    /// Circular queue address lower (bits 319..288).
    #[must_use]
    pub const fn circular_queue_addr_lower(&self) -> i32 {
        self.bit_range(319, 288)
    }

    /// Circular queue address upper (bits 327..320).
    #[must_use]
    pub const fn circular_queue_addr_upper(&self) -> i32 {
        self.bit_range(327, 320)
    }

    /// Reserved D (bits 335..328).
    #[must_use]
    pub const fn qmd_reserved_d(&self) -> i32 {
        self.bit_range(335, 328)
    }

    /// Circular queue entry size (bits 351..336).
    #[must_use]
    pub const fn circular_queue_entry_size(&self) -> i32 {
        self.bit_range(351, 336)
    }

    /// CWD reference count ID (bits 357..352).
    #[must_use]
    pub const fn cwd_reference_count_id(&self) -> i32 {
        self.bit_range(357, 352)
    }

    /// CWD reference count delta minus one (bits 365..358).
    #[must_use]
    pub const fn cwd_reference_count_delta_minus_one(&self) -> i32 {
        self.bit_range(365, 358)
    }

    /// Release memory barrier type (bit 366).
    #[must_use]
    pub const fn release_membar_type(&self) -> ReleaseMembarType {
        unsafe { core::mem::transmute(self.bit_range(366, 366) as u8) }
    }

    /// CWD reference count increment enable (bit 367).
    #[must_use]
    pub const fn cwd_reference_count_incr_enable(&self) -> bool {
        self.bit(367)
    }

    /// CWD memory barrier type (bits 369..368).
    #[must_use]
    pub const fn cwd_membar_type(&self) -> CwdMembarType {
        unsafe { core::mem::transmute(self.bit_range(369, 368) as u8) }
    }

    /// Sequentially run CTAs (bit 370).
    #[must_use]
    pub const fn sequentially_run_ctas(&self) -> bool {
        self.bit(370)
    }

    /// CWD reference count decrement enable (bit 371).
    #[must_use]
    pub const fn cwd_reference_count_decr_enable(&self) -> bool {
        self.bit(371)
    }

    /// Throttled (bit 372).
    #[must_use]
    pub const fn throttled(&self) -> bool {
        self.bit(372)
    }

    /// FP32 NaN behavior (bit 376).
    #[must_use]
    pub const fn fp32_nan_behavior(&self) -> Fp32NanBehavior {
        unsafe { core::mem::transmute(self.bit_range(376, 376) as u8) }
    }

    /// FP32 float-to-int NaN behavior (bit 377).
    #[must_use]
    pub const fn fp32_f2i_nan_behavior(&self) -> Fp32F2iNanBehavior {
        unsafe { core::mem::transmute(self.bit_range(377, 377) as u8) }
    }

    /// API visible call limit (bit 378).
    #[must_use]
    pub const fn api_visible_call_limit(&self) -> ApiVisibleCallLimit {
        unsafe { core::mem::transmute(self.bit_range(378, 378) as u8) }
    }

    /// Shared memory bank mapping (bit 379).
    #[must_use]
    pub const fn shared_memory_bank_mapping(&self) -> SharedMemoryBankMapping {
        unsafe { core::mem::transmute(self.bit_range(379, 379) as u8) }
    }

    /// Sampler index mode (bit 382).
    #[must_use]
    pub const fn sampler_index(&self) -> SamplerIndex {
        unsafe { core::mem::transmute(self.bit_range(382, 382) as u32) }
    }

    /// FP32 narrow instruction behavior (bit 383).
    #[must_use]
    pub const fn fp32_narrow_instruction(&self) -> Fp32NarrowInstruction {
        unsafe { core::mem::transmute(self.bit_range(383, 383) as u8) }
    }

    /// CTA raster width (bits 415..384).
    #[must_use]
    pub const fn cta_raster_width(&self) -> i32 {
        self.bit_range(415, 384)
    }

    /// CTA raster height (bits 431..416).
    #[must_use]
    pub const fn cta_raster_height(&self) -> i32 {
        self.bit_range(431, 416)
    }

    /// CTA raster depth (bits 447..432).
    #[must_use]
    pub const fn cta_raster_depth(&self) -> i32 {
        self.bit_range(447, 432)
    }

    /// CTA raster width resume (bits 479..448).
    #[must_use]
    pub const fn cta_raster_width_resume(&self) -> i32 {
        self.bit_range(479, 448)
    }

    /// CTA raster height resume (bits 495..480).
    #[must_use]
    pub const fn cta_raster_height_resume(&self) -> i32 {
        self.bit_range(495, 480)
    }

    /// CTA raster depth resume (bits 511..496).
    #[must_use]
    pub const fn cta_raster_depth_resume(&self) -> i32 {
        self.bit_range(511, 496)
    }

    /// Queue entries per CTA minus one (bits 518..512).
    #[must_use]
    pub const fn queue_entries_per_cta_minus_one(&self) -> i32 {
        self.bit_range(518, 512)
    }

    /// Coalesce waiting period (bits 529..522).
    #[must_use]
    pub const fn coalesce_waiting_period(&self) -> i32 {
        self.bit_range(529, 522)
    }

    /// Shared memory size (bits 561..544).
    #[must_use]
    pub const fn shared_memory_size(&self) -> i32 {
        self.bit_range(561, 544)
    }

    /// Reserved G (bits 575..562).
    #[must_use]
    pub const fn qmd_reserved_g(&self) -> i32 {
        self.bit_range(575, 562)
    }

    /// QMD version (bits 579..576).
    #[must_use]
    pub const fn qmd_version(&self) -> i32 {
        self.bit_range(579, 576)
    }

    /// QMD major version (bits 583..580).
    #[must_use]
    pub const fn qmd_major_version(&self) -> i32 {
        self.bit_range(583, 580)
    }

    /// Reserved H (bits 591..584).
    #[must_use]
    pub const fn qmd_reserved_h(&self) -> i32 {
        self.bit_range(591, 584)
    }

    /// CTA thread dimension X (bits 607..592).
    #[must_use]
    pub const fn cta_thread_dimension0(&self) -> i32 {
        self.bit_range(607, 592)
    }

    /// CTA thread dimension Y (bits 623..608).
    #[must_use]
    pub const fn cta_thread_dimension1(&self) -> i32 {
        self.bit_range(623, 608)
    }

    /// CTA thread dimension Z (bits 639..624).
    #[must_use]
    pub const fn cta_thread_dimension2(&self) -> i32 {
        self.bit_range(639, 624)
    }

    /// Whether constant buffer `i` is valid.
    #[must_use]
    pub const fn constant_buffer_valid(&self, i: usize) -> bool {
        self.bit(640 + i)
    }

    /// Reserved I (bits 668..648).
    #[must_use]
    pub const fn qmd_reserved_i(&self) -> i32 {
        self.bit_range(668, 648)
    }

    /// L1 cache configuration (bits 671..669).
    #[must_use]
    pub const fn l1_configuration(&self) -> L1Configuration {
        unsafe { core::mem::transmute(self.bit_range(671, 669) as u8) }
    }

    /// SM disable mask lower (bits 703..672).
    #[must_use]
    pub const fn sm_disable_mask_lower(&self) -> i32 {
        self.bit_range(703, 672)
    }

    /// SM disable mask upper (bits 735..704).
    #[must_use]
    pub const fn sm_disable_mask_upper(&self) -> i32 {
        self.bit_range(735, 704)
    }

    /// Release 0 address lower (bits 767..736).
    #[must_use]
    pub const fn release0_address_lower(&self) -> i32 {
        self.bit_range(767, 736)
    }

    /// Release 0 address upper (bits 775..768).
    #[must_use]
    pub const fn release0_address_upper(&self) -> i32 {
        self.bit_range(775, 768)
    }

    /// Reserved J (bits 783..776).
    #[must_use]
    pub const fn qmd_reserved_j(&self) -> i32 {
        self.bit_range(783, 776)
    }

    /// Release 0 reduction op (bits 790..788).
    #[must_use]
    pub const fn release0_reduction_op(&self) -> ReductionOp {
        unsafe { core::mem::transmute(self.bit_range(790, 788) as u8) }
    }

    /// Reserved K (bit 791).
    #[must_use]
    pub const fn qmd_reserved_k(&self) -> bool {
        self.bit(791)
    }

    /// Release 0 reduction format (bits 793..792).
    #[must_use]
    pub const fn release0_reduction_format(&self) -> ReductionFormat {
        unsafe { core::mem::transmute(self.bit_range(793, 792) as u8) }
    }

    /// Release 0 reduction enable (bit 794).
    #[must_use]
    pub const fn release0_reduction_enable(&self) -> bool {
        self.bit(794)
    }

    /// Release 0 structure size (bit 799).
    #[must_use]
    pub const fn release0_structure_size(&self) -> StructureSize {
        unsafe { core::mem::transmute(self.bit_range(799, 799) as u8) }
    }

    /// Release 0 payload (bits 831..800).
    #[must_use]
    pub const fn release0_payload(&self) -> i32 {
        self.bit_range(831, 800)
    }

    /// Release 1 address lower (bits 863..832).
    #[must_use]
    pub const fn release1_address_lower(&self) -> i32 {
        self.bit_range(863, 832)
    }

    /// Release 1 address upper (bits 871..864).
    #[must_use]
    pub const fn release1_address_upper(&self) -> i32 {
        self.bit_range(871, 864)
    }

    /// Reserved L (bits 879..872).
    #[must_use]
    pub const fn qmd_reserved_l(&self) -> i32 {
        self.bit_range(879, 872)
    }

    /// Release 1 reduction op (bits 886..884).
    #[must_use]
    pub const fn release1_reduction_op(&self) -> ReductionOp {
        unsafe { core::mem::transmute(self.bit_range(886, 884) as u8) }
    }

    /// Reserved M (bit 887).
    #[must_use]
    pub const fn qmd_reserved_m(&self) -> bool {
        self.bit(887)
    }

    /// Release 1 reduction format (bits 889..888).
    #[must_use]
    pub const fn release1_reduction_format(&self) -> ReductionFormat {
        unsafe { core::mem::transmute(self.bit_range(889, 888) as u8) }
    }

    /// Release 1 reduction enable (bit 890).
    #[must_use]
    pub const fn release1_reduction_enable(&self) -> bool {
        self.bit(890)
    }

    /// Release 1 structure size (bit 895).
    #[must_use]
    pub const fn release1_structure_size(&self) -> StructureSize {
        unsafe { core::mem::transmute(self.bit_range(895, 895) as u8) }
    }

    /// Release 1 payload (bits 927..896).
    #[must_use]
    pub const fn release1_payload(&self) -> i32 {
        self.bit_range(927, 896)
    }

    /// Constant buffer address lower for buffer `i`.
    #[must_use]
    pub const fn constant_buffer_addr_lower(&self, i: usize) -> i32 {
        self.bit_range(959 + i * 64, 928 + i * 64)
    }

    /// Constant buffer address upper for buffer `i`.
    #[must_use]
    pub const fn constant_buffer_addr_upper(&self, i: usize) -> i32 {
        self.bit_range(967 + i * 64, 960 + i * 64)
    }

    /// Constant buffer reserved address for buffer `i`.
    #[must_use]
    pub const fn constant_buffer_reserved_addr(&self, i: usize) -> i32 {
        self.bit_range(973 + i * 64, 968 + i * 64)
    }

    /// Constant buffer invalidate for buffer `i`.
    #[must_use]
    pub const fn constant_buffer_invalidate(&self, i: usize) -> bool {
        self.bit(974 + i * 64)
    }

    /// Constant buffer size for buffer `i`.
    #[must_use]
    pub const fn constant_buffer_size(&self, i: usize) -> i32 {
        self.bit_range(991 + i * 64, 975 + i * 64)
    }

    /// Shader local memory low size (bits 1463..1440).
    #[must_use]
    pub const fn shader_local_memory_low_size(&self) -> i32 {
        self.bit_range(1463, 1440)
    }

    /// Reserved N (bits 1466..1464).
    #[must_use]
    pub const fn qmd_reserved_n(&self) -> i32 {
        self.bit_range(1466, 1464)
    }

    /// Barrier count (bits 1471..1467).
    #[must_use]
    pub const fn barrier_count(&self) -> i32 {
        self.bit_range(1471, 1467)
    }

    /// Shader local memory high size (bits 1495..1472).
    #[must_use]
    pub const fn shader_local_memory_high_size(&self) -> i32 {
        self.bit_range(1495, 1472)
    }

    /// Register count (bits 1503..1496).
    #[must_use]
    pub const fn register_count(&self) -> i32 {
        self.bit_range(1503, 1496)
    }

    /// Shader local memory CRS size (bits 1527..1504).
    #[must_use]
    pub const fn shader_local_memory_crs_size(&self) -> i32 {
        self.bit_range(1527, 1504)
    }

    /// SASS version (bits 1535..1528).
    #[must_use]
    pub const fn sass_version(&self) -> i32 {
        self.bit_range(1535, 1528)
    }

    /// HW-only inner get (bits 1566..1536).
    #[must_use]
    pub const fn hw_only_inner_get(&self) -> i32 {
        self.bit_range(1566, 1536)
    }

    /// HW-only require scheduling PCAS (bit 1567).
    #[must_use]
    pub const fn hw_only_require_scheduling_pcas(&self) -> bool {
        self.bit(1567)
    }

    /// HW-only inner put (bits 1598..1568).
    #[must_use]
    pub const fn hw_only_inner_put(&self) -> i32 {
        self.bit_range(1598, 1568)
    }

    /// HW-only SCG type (bit 1599).
    #[must_use]
    pub const fn hw_only_scg_type(&self) -> bool {
        self.bit(1599)
    }

    /// HW-only span list head index (bits 1629..1600).
    #[must_use]
    pub const fn hw_only_span_list_head_index(&self) -> i32 {
        self.bit_range(1629, 1600)
    }

    /// Reserved Q (bit 1630).
    #[must_use]
    pub const fn qmd_reserved_q(&self) -> bool {
        self.bit(1630)
    }

    /// HW-only span list head index valid (bit 1631).
    #[must_use]
    pub const fn hw_only_span_list_head_index_valid(&self) -> bool {
        self.bit(1631)
    }

    /// HW-only sked next QMD pointer (bits 1663..1632).
    #[must_use]
    pub const fn hw_only_sked_next_qmd_pointer(&self) -> i32 {
        self.bit_range(1663, 1632)
    }

    /// Spare E (bits 1695..1664).
    #[must_use]
    pub const fn qmd_spare_e(&self) -> i32 {
        self.bit_range(1695, 1664)
    }

    /// Spare F (bits 1727..1696).
    #[must_use]
    pub const fn qmd_spare_f(&self) -> i32 {
        self.bit_range(1727, 1696)
    }

    /// Spare G (bits 1759..1728).
    #[must_use]
    pub const fn qmd_spare_g(&self) -> i32 {
        self.bit_range(1759, 1728)
    }

    /// Spare H (bits 1791..1760).
    #[must_use]
    pub const fn qmd_spare_h(&self) -> i32 {
        self.bit_range(1791, 1760)
    }

    /// Spare I (bits 1823..1792).
    #[must_use]
    pub const fn qmd_spare_i(&self) -> i32 {
        self.bit_range(1823, 1792)
    }

    /// Spare J (bits 1855..1824).
    #[must_use]
    pub const fn qmd_spare_j(&self) -> i32 {
        self.bit_range(1855, 1824)
    }

    /// Spare K (bits 1887..1856).
    #[must_use]
    pub const fn qmd_spare_k(&self) -> i32 {
        self.bit_range(1887, 1856)
    }

    /// Spare L (bits 1919..1888).
    #[must_use]
    pub const fn qmd_spare_l(&self) -> i32 {
        self.bit_range(1919, 1888)
    }

    /// Spare M (bits 1951..1920).
    #[must_use]
    pub const fn qmd_spare_m(&self) -> i32 {
        self.bit_range(1951, 1920)
    }

    /// Spare N (bits 1983..1952).
    #[must_use]
    pub const fn qmd_spare_n(&self) -> i32 {
        self.bit_range(1983, 1952)
    }

    /// Debug ID upper (bits 2015..1984).
    #[must_use]
    pub const fn debug_id_upper(&self) -> i32 {
        self.bit_range(2015, 1984)
    }

    /// Debug ID lower (bits 2047..2016).
    #[must_use]
    pub const fn debug_id_lower(&self) -> i32 {
        self.bit_range(2047, 2016)
    }

    // -----------------------------------------------------------------------
    // Ampere QMDv3 (`NVC7C0_QMDV03_00`, `clc7c0qmd.h`) accessors
    // -----------------------------------------------------------------------

    /// `QMDv3` major version (bits 583..580; `3` for `NVC7C0_QMDV03_00`).
    #[must_use]
    pub const fn v3_major_version(&self) -> i32 {
        self.bit_range(583, 580)
    }

    /// `QMDv3` minor version (bits 579..576).
    #[must_use]
    pub const fn v3_minor_version(&self) -> i32 {
        self.bit_range(579, 576)
    }

    /// Returns `true` when this 64-word QMD uses the Ampere `NVC7C0_QMDV03_00` layout.
    #[must_use]
    pub const fn is_qmd_v3(&self) -> bool {
        self.v3_major_version() >= 3
    }

    /// `QMDv3` initial dependence counter (bits 157..142).
    #[must_use]
    pub const fn v3_dependence_counter(&self) -> u32 {
        self.bit_range(157, 142) as u32
    }

    /// `QMDv3` sampler index mode (bit 382).
    #[must_use]
    pub const fn v3_sampler_index(&self) -> SamplerIndex {
        if self.bit(382) {
            SamplerIndex::ViaHeaderIndex
        } else {
            SamplerIndex::Independently
        }
    }

    /// `QMDv3` CTA raster width (bits 415..384).
    #[must_use]
    pub const fn v3_cta_raster_width(&self) -> i32 {
        self.words[12]
    }

    /// `QMDv3` CTA raster height (bits 431..416).
    #[must_use]
    pub const fn v3_cta_raster_height(&self) -> i32 {
        self.bit_range(431, 416)
    }

    /// `QMDv3` CTA raster depth (bits 463..448).
    #[must_use]
    pub const fn v3_cta_raster_depth(&self) -> i32 {
        self.bit_range(463, 448)
    }

    /// `QMDv3` dependent QMD0 pointer shifted right by 8 (bits 511..480).
    #[must_use]
    pub const fn v3_dependent_qmd0_pointer(&self) -> u32 {
        self.words[15] as u32
    }

    /// `QMDv3` dependent QMD0 enable (bit 512).
    #[must_use]
    pub const fn v3_dependent_qmd0_enable(&self) -> bool {
        self.bit(512)
    }

    /// `QMDv3` dependent QMD0 action (bits 515..513: 1=Schedule, 3=InvCopySched, 4=DecDep).
    #[must_use]
    pub const fn v3_dependent_qmd0_action(&self) -> u32 {
        self.bit_range(515, 513) as u32
    }

    /// `QMDv3` shared memory size in bytes (bits 561..544).
    #[must_use]
    pub const fn v3_shared_memory_size(&self) -> i32 {
        self.bit_range(561, 544)
    }

    /// `QMDv3` CTA thread X dimension (bits 607..592).
    #[must_use]
    pub const fn v3_cta_thread_dimension0(&self) -> i32 {
        self.bit_range(607, 592)
    }

    /// `QMDv3` CTA thread Y dimension (bits 623..608).
    #[must_use]
    pub const fn v3_cta_thread_dimension1(&self) -> i32 {
        self.bit_range(623, 608)
    }

    /// `QMDv3` CTA thread Z dimension (bits 639..624).
    #[must_use]
    pub const fn v3_cta_thread_dimension2(&self) -> i32 {
        self.bit_range(639, 624)
    }

    /// `QMDv3` constant buffer valid flag for slot `i` (`0..8`, bit `640 + i`).
    #[must_use]
    pub const fn v3_constant_buffer_valid(&self, i: usize) -> bool {
        self.bit(640 + i)
    }

    /// `QMDv3` constant buffer 49-bit GPU VA for slot `i` (`0..8`).
    #[must_use]
    pub const fn v3_constant_buffer_addr(&self, i: usize) -> u64 {
        let lo = self.words[32 + i * 2] as u32;
        let hi = (self.words[33 + i * 2] as u32) & 0x1_FFFF;
        ((hi as u64) << 32) | (lo as u64)
    }

    /// `QMDv3` constant buffer byte size for slot `i` (`0..8`, 13-bit shifted4).
    #[must_use]
    pub const fn v3_constant_buffer_size(&self, i: usize) -> u64 {
        let shifted4 = (self.words[33 + i * 2] as u32) >> 19;
        (shifted4 as u64) << 4
    }

    /// `QMDv3` shader local memory low size (bits 759..736).
    #[must_use]
    pub const fn v3_shader_local_memory_low_size(&self) -> i32 {
        self.bit_range(759, 736)
    }

    /// `QMDv3` shader local memory high size (bits 1623..1600).
    #[must_use]
    pub const fn v3_shader_local_memory_high_size(&self) -> i32 {
        self.bit_range(1623, 1600)
    }

    /// `QMDv3` 49-bit compute shader entry GPU VA (`words[48]` + `words[49][16:0]`).
    #[must_use]
    pub const fn v3_program_address(&self) -> u64 {
        let lo = self.words[48] as u32;
        let hi = (self.words[49] as u32) & 0x1_FFFF;
        ((hi as u64) << 32) | (lo as u64)
    }

    /// Decodes `QMDv3` semaphore release slot `idx` (`0` = words 24..27,
    /// `1` = words 28..31, `2` = words 52..55), returning `None` if disabled.
    #[must_use]
    pub const fn v3_release(&self, idx: usize) -> Option<QmdV3Release> {
        let base = match idx {
            0 => 24,
            1 => 28,
            2 => 52,
            _ => return None,
        };
        let w1 = self.words[base + 1] as u32;
        if ((w1 >> 23) & 1) == 0 {
            return None;
        }
        let addr_lo = self.words[base] as u32;
        let addr_hi = w1 & 0x1_FFFF;
        Some(QmdV3Release {
            address: ((addr_hi as u64) << 32) | (addr_lo as u64),
            payload_lo: self.words[base + 2] as u32,
            payload_hi: self.words[base + 3] as u32,
            reduction_op: (w1 >> 20) & 0x7,
            reduction_format: (w1 >> 24) & 0x3,
            reduction_enable: ((w1 >> 26) & 1) != 0,
            payload64: ((w1 >> 29) & 1) != 0,
            structure_size: (w1 >> 30) & 0x3,
        })
    }
}

/// Decoded Ampere `NVC7C0_QMDV03_00` completion semaphore release descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QmdV3Release {
    /// 49-bit target GPU VA (or Tegra Orin syncpoint shim address).
    pub address: u64,
    /// Lower 32 bits of semaphore payload.
    pub payload_lo: u32,
    /// Upper 32 bits of semaphore payload (used when `payload64` is set).
    pub payload_hi: u32,
    /// Reduction op (`0=ADD..7=XOR`).
    pub reduction_op: u32,
    /// Reduction format (`0=UNSIGNED`, `1=SIGNED`).
    pub reduction_format: u32,
    /// Whether atomic memory reduction is enabled.
    pub reduction_enable: bool,
    /// Whether the payload/reduction is 64-bit.
    pub payload64: bool,
    /// Structure size (`0=FOUR_WORDS`, `1=ONE_WORD`, `2=TWO_WORDS`).
    pub structure_size: u32,
}

impl core::fmt::Debug for ComputeQmd {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ComputeQmd")
            .field("program_offset", &self.program_offset())
            .field("cta_thread_dimension0", &self.cta_thread_dimension0())
            .field("cta_thread_dimension1", &self.cta_thread_dimension1())
            .field("cta_thread_dimension2", &self.cta_thread_dimension2())
            .field("shared_memory_size", &self.shared_memory_size())
            .field("register_count", &self.register_count())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_qmd() -> ComputeQmd {
        ComputeQmd {
            words: [0i32; QMD_WORD_COUNT],
        }
    }

    #[test]
    fn bit_extraction() {
        let mut qmd = make_qmd();
        // set bit 31 (outer_overflow)
        qmd.words[0] |= 1 << 31;
        assert!(qmd.outer_overflow());
        assert!(!qmd.outer_sticky_overflow());
    }

    #[test]
    fn bit_range_extraction() {
        let mut qmd = make_qmd();
        // program_offset at bits 287..256 = word 8
        qmd.words[8] = 0x1234;
        assert_eq!(qmd.program_offset(), 0x1234);
    }

    #[test]
    fn cta_thread_dimensions() {
        let mut qmd = make_qmd();
        // dim0 bits 607..592 = word 18 bits 16..0 (592/32=18, 592%32=16)
        // wait: 592/32 = 18.5, so word 18, bit offset 16
        qmd.words[18] = 128 << 16; // dim0 = 128
        // dim1 bits 623..608 = word 19 bits 0..15
        qmd.words[19] = 64; // dim1 = 64
        // dim2 bits 639..624 = word 19 bits 16..31
        qmd.words[19] |= 32 << 16; // dim2 = 32
        assert_eq!(qmd.cta_thread_dimension0(), 128);
        assert_eq!(qmd.cta_thread_dimension1(), 64);
        assert_eq!(qmd.cta_thread_dimension2(), 32);
    }

    #[test]
    fn constant_buffer_valid() {
        let mut qmd = make_qmd();
        // bit 640 = word 20, bit 0
        qmd.words[20] = 0b101; // buffers 0 and 2 valid
        assert!(qmd.constant_buffer_valid(0));
        assert!(!qmd.constant_buffer_valid(1));
        assert!(qmd.constant_buffer_valid(2));
    }

    #[test]
    fn release0_reduction_op() {
        let mut qmd = make_qmd();
        // bits 790..788 = word 24 (788/32=24.625), bit offset 20
        // 788 / 32 = 24, 788 % 32 = 20
        qmd.words[24] = 5 << 20; // RedAnd = 5
        assert_eq!(qmd.release0_reduction_op(), ReductionOp::RedAnd);
    }

    #[test]
    fn register_count() {
        let mut qmd = make_qmd();
        // bits 1503..1496 = word 46 (1496/32=46.75), bit offset 24
        // 1496 / 32 = 46, 1496 % 32 = 24
        qmd.words[46] = 32 << 24; // 32 registers
        assert_eq!(qmd.register_count(), 32);
    }
}
