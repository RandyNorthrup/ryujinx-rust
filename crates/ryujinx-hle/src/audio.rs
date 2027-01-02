// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host audio integration: guest-memory adapter and default backend selection.
//!
//! Bridges `ryujinx-cpu`'s [`GuestMemoryView`] to `ryujinx-audio`'s
//! [`AudioMemoryManager`] (so `audout:u`, `audin:u`, `audren:u`, and `hwopus`
//! read and write real guest RAM instead of zeros) and selects the host
//! [`HardwareDeviceDriver`] (`cpal` when available, falling back cleanly to
//! [`DummyHardwareDeviceDriver`] on headless machines or when
//! `RYUJINX_AUDIO=dummy`).

use std::sync::Arc;

use ryujinx_audio::backends::DummyHardwareDeviceDriver;
use ryujinx_audio::integration::{AudioMemoryManager, HardwareDeviceDriver};
use ryujinx_cpu::GuestMemoryView;

/// Guest-RAM backing for `ryujinx-audio` (`audout:u`, `audin:u`, `audren:u`, `hwopus`).
pub struct GuestAudioMemory {
    view: GuestMemoryView,
}

impl GuestAudioMemory {
    /// Wraps a [`GuestMemoryView`] as an [`AudioMemoryManager`].
    #[must_use]
    pub const fn new(view: GuestMemoryView) -> Self {
        Self { view }
    }
}

impl AudioMemoryManager for GuestAudioMemory {
    fn read(&self, address: u64, data: &mut [u8]) {
        self.view.read(address, data);
    }

    fn write(&self, address: u64, data: &[u8]) {
        self.view.write(address, data);
    }

    fn resolve_direct_write_ptr(&self, va: u64, len: usize) -> Option<(usize, u64)> {
        if len == 0 {
            return None;
        }
        let gen_before = self.view.cpu_remap_generation();
        let (backing_base, backing_size) = self.view.backing_host_info();
        if backing_base == 0 || backing_size < len {
            return None;
        }
        let pa0 = self.view.translate_to_backing_pa(va)?;
        let len_u64 = u64::try_from(len).ok()?;
        let end_va = va.checked_add(len_u64)?;
        let first_page = va & !0xFFF;
        let last_page = (end_va - 1) & !0xFFF;
        if last_page != first_page {
            let mut page_va = first_page.checked_add(0x1000)?;
            let mut expected_pa = (pa0 & !0xFFF).checked_add(0x1000)?;
            while page_va <= last_page {
                if self.view.translate_to_backing_pa(page_va)? != expected_pa {
                    return None;
                }
                page_va = page_va.checked_add(0x1000)?;
                expected_pa = expected_pa.checked_add(0x1000)?;
            }
        }
        let pa0_usize = usize::try_from(pa0).ok()?;
        if pa0_usize.checked_add(len)? > backing_size {
            return None;
        }
        let host_ptr = backing_base.checked_add(pa0_usize)?;
        if self.view.cpu_remap_generation() != gen_before {
            return None;
        }
        Some((host_ptr, gen_before))
    }

    fn remap_generation(&self) -> u64 {
        self.view.cpu_remap_generation()
    }

    fn direct_backing_bounds(&self) -> (usize, usize) {
        self.view.backing_host_info()
    }
}

/// Selects the host audio output driver (`cpal` when compiled in and a default
/// output device is available, unless `RYUJINX_AUDIO=dummy`; otherwise
/// [`DummyHardwareDeviceDriver`]).
#[must_use]
pub fn default_audio_driver() -> Arc<dyn HardwareDeviceDriver> {
    audio_driver_with_options(None, true)
}

/// Selects the host audio output driver with an explicit optional output device
/// name (`None` or empty / `"Auto"` uses the system default device) and
/// WSOLA adaptive time-stretching toggle.
#[must_use]
pub fn audio_driver_with_options(
    preferred_device: Option<&str>,
    time_stretching: bool,
) -> Arc<dyn HardwareDeviceDriver> {
    let choice = std::env::var("RYUJINX_AUDIO").unwrap_or_default();
    if choice.eq_ignore_ascii_case("dummy") {
        eprintln!("[audio] backend: Dummy (RYUJINX_AUDIO=dummy)");
        return Arc::new(DummyHardwareDeviceDriver::new_paced());
    }
    if ryujinx_audio::backends::cpal::CpalHardwareDeviceDriver::is_supported() {
        let dev = preferred_device
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
        eprintln!(
            "[audio] backend: cpal (device={}, time_stretch={time_stretching})",
            dev.unwrap_or("default")
        );
        Arc::new(
            ryujinx_audio::backends::cpal::CpalHardwareDeviceDriver::with_options(
                dev.map(str::to_owned),
                time_stretching,
            ),
        )
    } else {
        eprintln!("[audio] no host output device detected; backend: Dummy (real-time paced)");
        Arc::new(DummyHardwareDeviceDriver::new_paced())
    }
}

#[cfg(test)]
mod tests {
    use super::GuestAudioMemory;
    use ryujinx_audio::integration::AudioMemoryManager;
    use ryujinx_cpu::HostMappedAddressSpace;
    use ryujinx_kernel::memory::KMemoryPermission;

    #[test]
    fn guest_audio_memory_reads_and_writes_mapped_ram() {
        let mut space = HostMappedAddressSpace::new(4);
        let base = space.guest_base();
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");

        let mem = GuestAudioMemory::new(space.memory_view());
        let samples = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        mem.write(base + 0x100, &samples);

        let mut read_back = [0u8; 8];
        mem.read(base + 0x100, &mut read_back);
        assert_eq!(read_back, samples);

        // Unmapped address safely reads zeros without faulting.
        let mut zero = [0xFFu8; 4];
        mem.read(0, &mut zero);
        assert_eq!(zero, [0u8; 4]);
    }

    #[test]
    fn guest_audio_memory_resolves_direct_write_ptr_and_tracks_remap_generation() {
        let mut space = HostMappedAddressSpace::new(4);
        let base = space.guest_base();
        space
            .map_heap(base, 2, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");

        let mem = GuestAudioMemory::new(space.memory_view());
        let gen0 = mem.remap_generation();
        assert!(gen0 > 0);
        let (ptr, resolved_gen) = mem
            .resolve_direct_write_ptr(base + 0x40, 192 * 8)
            .expect("mapped page must resolve direct host backing ptr");
        assert_eq!(resolved_gen, gen0);
        assert_eq!(ptr & 7, 0);
        assert!(mem.write_direct_u64_le(ptr + 5 * 8, 0x1234_5678));

        let mut read_back = [0u8; 8];
        mem.read(base + 0x40 + 5 * 8, &mut read_back);
        assert_eq!(u64::from_le_bytes(read_back), 0x1234_5678);

        // Unmapped VA and out-of-bounds/unaligned direct writes are rejected safely.
        assert!(mem.resolve_direct_write_ptr(0, 8).is_none());
        assert!(!mem.write_direct_u64_le(ptr + 1, 1));
        assert!(!mem.write_direct_u64_le(0, 1));

        // Additional mapping mutates remap_generation.
        space
            .map_heap(base + 0x2000, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map second page");
        assert!(mem.remap_generation() > gen0);
    }
}
