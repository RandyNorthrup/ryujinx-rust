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
}
