// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! End-to-end: the host1x command processor drives the VIC engine.
//!
//! A guest command stream selects the `Vic` class, programs VIC's registers
//! through the THI method-forwarding path (`Method0` = register index, `Method1`
//! = value), and triggers `Execute`. This exercises the whole chain:
//! host1x opcode decode -> THI -> `VicDevice` (`IDeviceState`) -> composite.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use ryujinx_graphics_device::DeviceMemory;
use ryujinx_graphics_device::SynchronizationManager;
use ryujinx_graphics_host1x::{ClassId, Host1xDevice};
use ryujinx_graphics_vic::VicDevice;

/// A shareable `Send + Sync` flat guest memory (the engine is moved into host1x,
/// so we keep a clone to read the result back).
#[derive(Clone)]
struct SharedMemory {
    bytes: Arc<Mutex<Vec<u8>>>,
}
impl SharedMemory {
    fn new(size: usize) -> Self {
        Self {
            bytes: Arc::new(Mutex::new(vec![0; size])),
        }
    }
}
impl DeviceMemory for SharedMemory {
    fn read(&self, address: u64, buffer: &mut [u8]) {
        let bytes = self.bytes.lock().unwrap();
        let base = usize::try_from(address).unwrap();
        for (i, out) in buffer.iter_mut().enumerate() {
            *out = bytes.get(base + i).copied().unwrap_or(0);
        }
    }
    fn write(&self, address: u64, data: &[u8]) {
        let mut bytes = self.bytes.lock().unwrap();
        let base = usize::try_from(address).unwrap();
        for (i, &b) in data.iter().enumerate() {
            if let Some(slot) = bytes.get_mut(base + i) {
                *slot = b;
            }
        }
    }
}

struct MockSync;
impl SynchronizationManager for MockSync {
    fn increment_syncpoint(&self, _id: u32) -> u32 {
        0
    }
    fn get_syncpoint_value(&self, _id: u32) -> u32 {
        0
    }
    fn wait_on_syncpoint(&self, _id: u32, _threshold: u32, _timeout: Duration) -> bool {
        true
    }
}

/// ORs `value << (bit % 64)` into the 64-bit word at byte offset `word`.
fn set(buf: &mut [u8], word: usize, bit: u32, value: u64) {
    let mut w = u64::from_le_bytes(buf[word..word + 8].try_into().unwrap());
    w |= value << (bit & 63);
    buf[word..word + 8].copy_from_slice(&w.to_le_bytes());
}

/// A 64x64 config: NV12 linear input slot 0, identity colour matrix, A8B8G8R8
/// linear output (the VIC config-struct byte layout).
fn build_config() -> Vec<u8> {
    let mut c = vec![0u8; 0x610];
    set(&mut c, 0x18, 80, 63); // OutputConfig target right
    set(&mut c, 0x18, 112, 63); // target bottom
    set(&mut c, 0x20, 0, 31); // OutputSurfaceConfig A8B8G8R8
    set(&mut c, 0x20, 32, 63); // surface_width - 1
    set(&mut c, 0x20, 46, 63); // surface_height - 1
    set(&mut c, 0x90, 0, 1); // slot 0 enable
    set(&mut c, 0xA0, 138, 1023); // soft_clamp_high
    set(&mut c, 0xD0, 0, 68); // SlotSurfaceConfig NV12
    set(&mut c, 0xD0, 32, 63); // luma_width - 1
    set(&mut c, 0xD0, 46, 63); // luma_height - 1
    set(&mut c, 0xD8, 96, 31); // chroma_width - 1
    set(&mut c, 0xD8, 110, 31); // chroma_height - 1
    set(&mut c, 0xF0, 0, 256); // color matrix c00
    set(&mut c, 0xF8, 84, 256); // c11
    set(&mut c, 0xF8, 127, 1); // enable
    set(&mut c, 0x100, 168, 256); // c22
    c
}

const SET_CLASS: u32 = 0; // OpCode::SetClass
const INCR: u32 = 1; // OpCode::Incr

fn make_set_class(class_id: u32, offset: u32, mask: u32) -> i32 {
    ((SET_CLASS << 28) | (offset << 16) | ((class_id & 0x3FF) << 6) | (mask & 0x3F)) as i32
}
fn make_incr(offset: u32, count: u32) -> i32 {
    ((INCR << 28) | (offset << 16) | (count & 0xFFFF)) as i32
}

/// One register write via the THI method path: `Method0` (index 0x10) = register
/// index, `Method1` (index 0x11) = value (the `Incr` writes both in order).
fn program(reg_byte_offset: u32, value: u32) -> [i32; 3] {
    [
        make_incr(0x10, 2),
        (reg_byte_offset / 4) as i32,
        value as i32,
    ]
}

#[test]
fn host1x_command_stream_composites_vic_frame() {
    let mem = SharedMemory::new(0x20000);
    mem.write(0x1000, &build_config());
    mem.write(0x4000, &vec![0x40u8; 256 * 64]); // Y plane (pitch 256)
    mem.write(0x8000, &[0x80u8, 0xC0].repeat(256 * 32 / 2)); // UV plane

    let mut host1x = Host1xDevice::new(Arc::new(MockSync));
    host1x.register_device(ClassId::Vic, VicDevice::new(mem.clone()));

    // Select VIC, program its registers via THI, then Execute.
    let mut commands = vec![make_set_class(ClassId::Vic as u32, 0, 0)];
    commands.extend(program(0x708, 0x10)); // SetConfigStructOffset -> 0x1000
    commands.extend(program(0x400, 0x40)); // slot 0 luma -> 0x4000
    commands.extend(program(0x404, 0x80)); // slot 0 chroma -> 0x8000
    commands.extend(program(0x720, 0x100)); // output surface -> 0x10000
    commands.extend(program(0x300, 0x0)); // Execute
    host1x.submit(&commands);

    // The composited A8B8G8R8 frame is in guest memory at 0x10000.
    let mut out = vec![0u8; 4];
    mem.read(0x10000, &mut out);
    assert_eq!(out, [0x40, 0x80, 0xC0, 0xFF]);
}
