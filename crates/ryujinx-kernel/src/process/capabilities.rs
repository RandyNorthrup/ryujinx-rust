// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Kernel-capability (KAC) descriptor parsing. Mirrors C#
//! `KProcessCapabilities`/`CapabilityType`.
//!
//! A process's NPDM/KIP carries an array of 32-bit capability descriptors that
//! grant SVC access, CPU-core/priority ranges, IRQ access, memory mappings, and
//! misc flags. This parses them into the masks/fields the kernel enforces.
//! Memory-mapping capabilities are collected into [`MemoryMapRequest`]s for the
//! caller to apply to the process page table (rather than mapping inline as C#
//! does), keeping the parser independent of the page table.
//!
//! Capability payloads are small and bounded, so the integer casts cannot lose
//! information.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

use crate::constants::{CPU_CORES_COUNT, SUPERVISOR_CALL_COUNT};
use crate::memory::KMemoryPermission;

const SVC_MASK_ELEMENT_BITS: usize = 8;
const SVC_MASK_LEN: usize = SUPERVISOR_CALL_COUNT / SVC_MASK_ELEMENT_BITS;

/// The kind of a capability descriptor, identified by its trailing-ones pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CapabilityType {
    CorePriority,
    SyscallMask,
    MapRange,
    MapIoPage,
    MapRegion,
    InterruptPair,
    ProgramType,
    KernelVersion,
    HandleTable,
    DebugFlags,
    Invalid,
    Padding,
}

impl CapabilityType {
    /// Decodes the capability type from a descriptor (the `(cap+1) & !cap - 1`
    /// trailing-ones pattern).
    const fn of(cap: u32) -> Self {
        match (cap.wrapping_add(1) & !cap).wrapping_sub(1) {
            0x7 => Self::CorePriority,
            0xf => Self::SyscallMask,
            0x3f => Self::MapRange,
            0x7f => Self::MapIoPage,
            0x3ff => Self::MapRegion,
            0x7ff => Self::InterruptPair,
            0x1fff => Self::ProgramType,
            0x3fff => Self::KernelVersion,
            0x7fff => Self::HandleTable,
            0xffff => Self::DebugFlags,
            0xffff_ffff => Self::Padding,
            _ => Self::Invalid,
        }
    }

    /// The single-flag value `(type_value) + 1`, used for the duplicate-detection
    /// code mask.
    const fn flag(self) -> u32 {
        let value: u32 = match self {
            Self::CorePriority => 0x7,
            Self::SyscallMask => 0xf,
            Self::MapRange => 0x3f,
            Self::MapIoPage => 0x7f,
            Self::MapRegion => 0x3ff,
            Self::InterruptPair => 0x7ff,
            Self::ProgramType => 0x1fff,
            Self::KernelVersion => 0x3fff,
            Self::HandleTable => 0x7fff,
            Self::DebugFlags => 0xffff,
            Self::Invalid => 0,
            Self::Padding => 0xffff_ffff,
        };
        value + 1
    }
}

/// A memory mapping requested by a capability, for the caller to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryMapRequest {
    /// Physical/guest address to map.
    pub address: u64,
    /// Size in bytes.
    pub size: u64,
    /// Permission.
    pub permission: KMemoryPermission,
    /// `true` for normal memory, `false` for I/O memory.
    pub is_normal: bool,
}

/// The parsed kernel capabilities of a process.
#[derive(Debug, Clone)]
pub struct KProcessCapabilities {
    /// Bitmap of permitted SVC ids.
    pub svc_access_mask: [u8; SVC_MASK_LEN],
    /// Bitmap of permitted IRQs.
    pub irq_access_mask: [u8; 0x80],
    /// Mask of CPU cores the process may run on.
    pub allowed_cpu_cores_mask: u64,
    /// Mask of thread priorities the process may use.
    pub allowed_thread_prios_mask: u64,
    /// Debug flags.
    pub debugging_flags: u32,
    /// Requested handle-table size.
    pub handle_table_size: u32,
    /// Kernel release version.
    pub kernel_release_version: u32,
    /// Application type.
    pub application_type: u32,
    /// Memory mappings requested by `MapRange`/`MapIoPage` capabilities.
    pub memory_map_requests: Vec<MemoryMapRequest>,
}

impl Default for KProcessCapabilities {
    fn default() -> Self {
        Self {
            svc_access_mask: [0; SVC_MASK_LEN],
            irq_access_mask: [0; 0x80],
            allowed_cpu_cores_mask: 0,
            allowed_thread_prios_mask: 0,
            debugging_flags: 0,
            handle_table_size: 0,
            kernel_release_version: 0,
            application_type: 0,
            memory_map_requests: Vec::new(),
        }
    }
}

impl KProcessCapabilities {
    /// Parses user-process capabilities (Switch 1 4-core ceiling).
    ///
    /// # Errors
    ///
    /// Returns a kernel error code if a descriptor is invalid or inconsistent.
    pub fn parse_user(&mut self, capabilities: &[u32]) -> Result<(), ResultCode> {
        self.parse_with_max_cores(capabilities, CPU_CORES_COUNT)
    }

    /// Parses user-process capabilities allowing up to `max_cores` CPU cores
    /// (e.g. `8` for Switch 2 `Ounce` titles declaring cores `0..=5`).
    ///
    /// # Errors
    ///
    /// Returns a kernel error code if a descriptor is invalid or inconsistent.
    pub fn parse_user_with_max_cores(
        &mut self,
        capabilities: &[u32],
        max_cores: u32,
    ) -> Result<(), ResultCode> {
        self.parse_with_max_cores(capabilities, max_cores)
    }

    /// `true` if `svc_id` is permitted by these capabilities.
    #[must_use]
    pub const fn is_svc_permitted(&self, svc_id: usize) -> bool {
        svc_id < SUPERVISOR_CALL_COUNT
            && (self.svc_access_mask[svc_id / SVC_MASK_ELEMENT_BITS]
                & (1 << (svc_id % SVC_MASK_ELEMENT_BITS)))
                != 0
    }

    fn parse_with_max_cores(
        &mut self,
        capabilities: &[u32],
        max_cores: u32,
    ) -> Result<(), ResultCode> {
        let mut mask0 = 0i32;
        let mut mask1 = 0i32;

        let mut index = 0;
        while index < capabilities.len() {
            let cap = capabilities[index];
            if CapabilityType::of(cap) == CapabilityType::MapRange {
                // MapRange spans two descriptors.
                index += 1;
                if index >= capabilities.len() {
                    return Err(kernel_result::INVALID_COMBINATION);
                }
                let prev_cap = cap;
                let cap = capabilities[index];

                if (cap.wrapping_add(1) & !cap) != 0x40 {
                    return Err(kernel_result::INVALID_COMBINATION);
                }
                if cap & 0x7800_0000 != 0 {
                    return Err(kernel_result::MAXIMUM_EXCEEDED);
                }
                if cap & 0x7ff_ff80 == 0 {
                    return Err(kernel_result::INVALID_SIZE);
                }

                let address = (u64::from(prev_cap) << 5) & 0xf_ffff_f000;
                let size = (u64::from(cap) << 5) & 0xffff_f000;
                if (address + size - 1) >> 36 != 0 {
                    return Err(kernel_result::INVALID_ADDRESS);
                }
                let permission = if prev_cap >> 31 != 0 {
                    KMemoryPermission::READ
                } else {
                    KMemoryPermission::READ_AND_WRITE
                };
                self.memory_map_requests.push(MemoryMapRequest {
                    address,
                    size,
                    permission,
                    is_normal: cap >> 31 != 0,
                });
            } else {
                self.parse_capability(cap, &mut mask0, &mut mask1, max_cores)?;
            }
            index += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn parse_capability(
        &mut self,
        cap: u32,
        mask0: &mut i32,
        mask1: &mut i32,
        max_cores: u32,
    ) -> Result<(), ResultCode> {
        let code = CapabilityType::of(cap);
        match code {
            CapabilityType::Invalid => return Err(kernel_result::INVALID_CAPABILITY),
            CapabilityType::Padding => return Ok(()),
            _ => {}
        }

        let code_mask = 1i32 << code.flag().ilog2();
        // Single-instance capabilities must not be repeated.
        if (*mask0 & code_mask) & 0x1_e008 != 0 {
            return Err(kernel_result::INVALID_COMBINATION);
        }
        *mask0 |= code_mask;

        match code {
            CapabilityType::CorePriority => {
                if self.allowed_cpu_cores_mask != 0 || self.allowed_thread_prios_mask != 0 {
                    return Err(kernel_result::INVALID_CAPABILITY);
                }
                let lowest_cpu_core = (cap >> 16) & 0xff;
                let highest_cpu_core = (cap >> 24) & 0xff;
                if lowest_cpu_core > highest_cpu_core {
                    return Err(kernel_result::INVALID_COMBINATION);
                }
                let highest_thread_prio = (cap >> 4) & 0x3f;
                let lowest_thread_prio = (cap >> 10) & 0x3f;
                if lowest_thread_prio > highest_thread_prio {
                    return Err(kernel_result::INVALID_COMBINATION);
                }
                if highest_cpu_core >= max_cores {
                    return Err(kernel_result::INVALID_CPU_CORE);
                }
                self.allowed_cpu_cores_mask = mask_from_min_max(lowest_cpu_core, highest_cpu_core);
                self.allowed_thread_prios_mask =
                    mask_from_min_max(lowest_thread_prio, highest_thread_prio);
            }
            CapabilityType::SyscallMask => {
                let slot = ((cap >> 29) & 7) as i32;
                let svc_slot_mask = 1 << slot;
                if *mask1 & svc_slot_mask != 0 {
                    return Err(kernel_result::INVALID_COMBINATION);
                }
                *mask1 |= svc_slot_mask;

                let svc_mask = (cap >> 5) & 0xff_ffff;
                let base_svc = slot as usize * 24;
                for i in 0..24 {
                    if (svc_mask >> i) & 1 == 0 {
                        continue;
                    }
                    let svc_id = base_svc + i;
                    if svc_id >= SUPERVISOR_CALL_COUNT {
                        return Err(kernel_result::MAXIMUM_EXCEEDED);
                    }
                    self.svc_access_mask[svc_id / SVC_MASK_ELEMENT_BITS] |=
                        1 << (svc_id % SVC_MASK_ELEMENT_BITS);
                }
            }
            CapabilityType::MapIoPage => {
                let address = (u64::from(cap) << 4) & 0xf_ffff_f000;
                self.memory_map_requests.push(MemoryMapRequest {
                    address,
                    size: crate::memory::PAGE_SIZE,
                    permission: KMemoryPermission::READ_AND_WRITE,
                    is_normal: false,
                });
            }
            CapabilityType::MapRegion => {
                // TODO: MapRegion capabilities (no-op in Ryujinx too).
            }
            CapabilityType::InterruptPair => {
                let irq0 = ((cap >> 12) & 0x3ff) as usize;
                let irq1 = ((cap >> 22) & 0x3ff) as usize;
                if irq0 != 0x3ff {
                    self.irq_access_mask[irq0 / 8] |= 1 << (irq0 & 7);
                }
                if irq1 != 0x3ff {
                    self.irq_access_mask[irq1 / 8] |= 1 << (irq1 & 7);
                }
            }
            CapabilityType::ProgramType => {
                let application_type = cap >> 14;
                if application_type > 7 {
                    return Err(kernel_result::RESERVED_VALUE);
                }
                self.application_type = application_type;
            }
            CapabilityType::KernelVersion => {
                if (self.kernel_release_version >> 17) != 0 || cap < 0x8_0000 {
                    return Err(kernel_result::RESERVED_VALUE);
                }
                self.kernel_release_version = cap;
            }
            CapabilityType::HandleTable => {
                if (cap >> 26) != 0 {
                    return Err(kernel_result::RESERVED_VALUE);
                }
                self.handle_table_size = (cap >> 16) & 0x3ff;
            }
            CapabilityType::DebugFlags => {
                // Bit 17 = AllowDebug, Bit 18 = ForceDebug, Bit 19 = ForceDebugProd (FW 13+).
                let debugging_flags = cap >> 17;
                if debugging_flags > 7 {
                    return Err(kernel_result::RESERVED_VALUE);
                }
                self.debugging_flags &= !7u32;
                self.debugging_flags |= debugging_flags;
            }
            // MapRange is consumed in `parse`; Invalid/Padding return early above.
            CapabilityType::MapRange | CapabilityType::Invalid | CapabilityType::Padding => {
                unreachable!()
            }
        }
        Ok(())
    }
}

const fn mask_from_min_max(min: u32, max: u32) -> u64 {
    let range = max - min + 1;
    if range == 64 {
        return u64::MAX;
    }
    ((1u64 << range) - 1) << min
}

#[cfg(test)]
mod tests {
    use super::{KMemoryPermission, KProcessCapabilities};

    #[test]
    fn parses_syscall_mask() {
        let mut caps = KProcessCapabilities::default();
        // SyscallMask (4 trailing ones, bit4=0), slot 0, permit SVC 0 and 3.
        let svc_mask = 1u32 | (1u32 << 3);
        let cap = 0x0f | (svc_mask << 5);
        caps.parse_user(&[cap]).unwrap();
        assert!(caps.is_svc_permitted(0));
        assert!(caps.is_svc_permitted(3));
        assert!(!caps.is_svc_permitted(1));
    }

    #[test]
    fn parses_core_priority() {
        let mut caps = KProcessCapabilities::default();
        // CorePriority (3 trailing ones): cores 0..=3, prios 0..=63.
        let cap = 0x07 | (63 << 4) | (3 << 24);
        caps.parse_user(&[cap]).unwrap();
        assert_eq!(caps.allowed_cpu_cores_mask, 0xf);
        assert_eq!(caps.allowed_thread_prios_mask, u64::MAX);
    }

    #[test]
    fn rejects_core_above_count() {
        let mut caps = KProcessCapabilities::default();
        // highest_cpu_core = 5 (>= 4) -> InvalidCpuCore.
        let cap = 0x07 | (63 << 4) | (5 << 24);
        assert!(caps.parse_user(&[cap]).is_err());
    }

    #[test]
    fn map_range_collects_request() {
        let mut caps = KProcessCapabilities::default();
        // MapRange (6 trailing ones) pair: prev describes address, next size.
        // Both descriptors carry the 0x3f trailing-ones marker (bit 6 clear).
        let prev = 0x3f; // address 0, read/write (bit31 = 0)
        let next = 0x3f | (1 << 12) | (1u32 << 31); // size bit set, is_normal
        caps.parse_user(&[prev, next]).unwrap();
        assert_eq!(caps.memory_map_requests.len(), 1);
        let req = caps.memory_map_requests[0];
        assert!(req.is_normal);
        assert_eq!(req.permission, KMemoryPermission::READ_AND_WRITE);
    }

    #[test]
    fn handle_table_and_program_type() {
        let mut caps = KProcessCapabilities::default();
        let handle_cap = 0x7fff | (40 << 16); // HandleTable size 40 in bits [25:16]
        let prog_cap = 0x1fff | (3 << 14); // ProgramType 3
        let dbg_cap = 0xffff | (5 << 17); // AllowDebug | ForceDebugProd in bits [19:17]
        caps.parse_user(&[handle_cap, prog_cap, dbg_cap]).unwrap();
        assert_eq!(caps.handle_table_size, 40);
        assert_eq!(caps.application_type, 3);
        assert_eq!(caps.debugging_flags, 5);
        // Duplicate single-instance HandleTable must be rejected.
        assert!(caps.parse_user(&[handle_cap, handle_cap]).is_err());
        // Non-zero reserved high bits [31:26] on HandleTable must be rejected.
        assert!(
            KProcessCapabilities::default()
                .parse_user(&[0x7fff | (1 << 26)])
                .is_err()
        );
    }
}
