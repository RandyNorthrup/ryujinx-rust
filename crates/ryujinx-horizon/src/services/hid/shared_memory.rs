// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The HID shared-memory block the guest reads controller input from. Port of
//! C# `Hid/Types/SharedMemory/SharedMemory` + `Npad/NpadState` /
//! `NpadInternalState`, byte-exact per the C# explicit layout:
//!
//! | offset   | section                                        |
//! |----------|------------------------------------------------|
//! | 0x00000  | debug pad ring                                 |
//! | 0x00400  | touch-screen ring                              |
//! | 0x03400  | mouse ring                                     |
//! | 0x03800  | keyboard ring                                  |
//! | 0x09A00  | 10 npads, stride 0x5000 (handheld = index 8)   |
//! | 0x3DC00  | debug-mouse ring                               |
//! | 0x3E200  | `NpadCondition`                                |
//!
//! Each npad's `NpadInternalState` carries the style set, joy-assignment mode,
//! colors, the 7 `NpadCommonState` rings, the 6 six-axis rings, `DeviceType`,
//! `SystemProperties`, battery levels, and the applet footer UI type, at the
//! exact C# offsets (`DeviceType` at +0x4188, ...).

use bitflags::bitflags;

use ryujinx_input::{KeyboardStateSnapshot, MouseStateSnapshot};

use super::devices::{
    DebugPadState, KeyboardState, MouseState, TouchPoint, TouchScreenState, keyboard_state,
    mouse_state_with_delta,
};
use super::npad::{
    DeviceType, NpadCommonState, NpadGcTriggerState, NpadSystemProperties, SixAxisSensorState,
};
use super::ring_lifo::{RingLifo, RingRevision};
use crate::sf::memory::PublishCursor;

/// Total size of the HID shared memory.
pub const SHARED_MEMORY_SIZE: usize = 0x40000;
/// The number of npads (`Array10<NpadState>`); index 8 is handheld.
pub const NPAD_COUNT: usize = 10;
/// Offset of the debug-pad `RingLifo`.
const DEBUG_PAD_SECTION_OFFSET: usize = 0;
/// Offset of the touch-screen `RingLifo`.
const TOUCH_SECTION_OFFSET: usize = 0x400;
/// Offset of the mouse `RingLifo` within the shared memory.
const MOUSE_SECTION_OFFSET: usize = 0x3400;
/// Offset of the keyboard `RingLifo` within the shared memory.
const KEYBOARD_SECTION_OFFSET: usize = 0x3800;
/// Offset of the npad array within the shared memory.
const NPAD_SECTION_OFFSET: usize = 0x9A00;
/// Stride between npads (`sizeof(NpadState)`).
const NPAD_STRIDE: usize = 0x5000;
/// Offset of the debug-mouse `RingLifo`.
const DEBUG_MOUSE_SECTION_OFFSET: usize = 0x3DC00;
/// Offset of the `NpadCondition` block.
const CONDITION_SECTION_OFFSET: usize = 0x3E200;

/// Offset of the first `NpadCommonState` ring (`FullKey`) within an
/// `NpadInternalState` (after style set + assignment mode + colors).
const COMMON_RING_BASE: usize = 0x28;
/// Offset of the first six-axis ring (`FullKeySixAxisSensor`).
const SIX_AXIS_RING_BASE: usize = 0x1758;
/// Offset of `DeviceType`.
const DEVICE_TYPE_OFFSET: usize = 0x4188;
/// Offset of `SystemProperties`.
const SYSTEM_PROPERTIES_OFFSET: usize = 0x4190;
/// Offset of `SystemButtonProperties`.
const SYSTEM_BUTTON_PROPERTIES_OFFSET: usize = 0x4198;
/// Offset of `BatteryLevelJoyDual` (Left/Right follow at +4/+8).
const BATTERY_LEVEL_OFFSET: usize = 0x419C;
/// Offset of `AppletFooterUiAttributes`.
const FOOTER_UI_ATTRIBUTES_OFFSET: usize = 0x41A8;
/// Offset of `AppletFooterUiType` (a single byte).
const FOOTER_UI_TYPE_OFFSET: usize = 0x41AC;
/// Offset of the (never-written) `GcTrigger` ring.
const GC_TRIGGER_OFFSET: usize = 0x4228;

/// Driven rings outside the npads (debug pad, touch, mouse, keyboard).
const TOP_LEVEL_RINGS: usize = 4;
/// Driven common-state rings per npad.
const NPAD_COMMON_RINGS: usize = 7;
/// Driven rings per npad, the six six-axis ones included.
const NPAD_RINGS: usize = NPAD_COMMON_RINGS + 6;
/// Ring revisions a [`PublishCursor`] tracks for the whole block.
const PUBLISHED_RINGS: usize = TOP_LEVEL_RINGS + NPAD_COUNT * NPAD_RINGS;

/// Writes `bytes` at `offset` unless they are already there, so unchanged fields
/// never dirty the cache lines guest threads are reading.
fn update_bytes(block: &mut [u8], offset: usize, bytes: &[u8]) {
    let field = &mut block[offset..offset + bytes.len()];
    if *field != *bytes {
        field.copy_from_slice(bytes);
    }
}

bitflags! {
    /// The controller style(s) an npad presents. Port of C# `NpadStyleTag`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct NpadStyleTag: u32 {
        /// Pro Controller / full-key.
        const FULL_KEY = 1 << 0;
        /// Handheld mode.
        const HANDHELD = 1 << 1;
        /// Dual Joy-Con.
        const JOY_DUAL = 1 << 2;
        /// Single left Joy-Con.
        const JOY_LEFT = 1 << 3;
        /// Single right Joy-Con.
        const JOY_RIGHT = 1 << 4;
        /// GameCube controller.
        const GC = 1 << 5;
        /// Palma (Poké Ball Plus).
        const PALMA = 1 << 6;
        /// System-extension controller.
        const SYSTEM_EXT = 1 << 29;
        /// System controller.
        const SYSTEM = 1 << 30;
    }
}

/// One npad's full shared state. Port of C# `NpadInternalState`; the field
/// order matches the C# sequential layout and `write_into` serializes
/// each field at its exact offset.
#[derive(Debug, Clone)]
pub struct NpadInternalState {
    /// The connected controller's style (`None` = disconnected).
    pub style_set: NpadStyleTag,
    /// `NpadJoyAssignmentMode` (0 = Dual, 1 = Single).
    pub joy_assignment_mode: u32,
    /// `NpadFullKeyColorState`: attribute, body, buttons.
    pub full_key_color: [u32; 3],
    /// `NpadJoyColorState`: attribute, left body/buttons, right body/buttons.
    pub joy_color: [u32; 5],
    /// The Pro-Controller sample ring.
    pub full_key: RingLifo<NpadCommonState>,
    /// The handheld sample ring.
    pub handheld: RingLifo<NpadCommonState>,
    /// The dual-Joy-Con sample ring.
    pub joy_dual: RingLifo<NpadCommonState>,
    /// The single-left-Joy-Con sample ring.
    pub joy_left: RingLifo<NpadCommonState>,
    /// The single-right-Joy-Con sample ring.
    pub joy_right: RingLifo<NpadCommonState>,
    /// The Palma sample ring.
    pub palma: RingLifo<NpadCommonState>,
    /// The system/default mirror ring.
    pub system_ext: RingLifo<NpadCommonState>,
    /// Six-axis ring: Pro Controller.
    pub full_key_six_axis: RingLifo<SixAxisSensorState>,
    /// Six-axis ring: handheld.
    pub handheld_six_axis: RingLifo<SixAxisSensorState>,
    /// Six-axis ring: dual pair, left Joy-Con.
    pub joy_dual_six_axis: RingLifo<SixAxisSensorState>,
    /// Six-axis ring: dual pair, right Joy-Con.
    pub joy_dual_right_six_axis: RingLifo<SixAxisSensorState>,
    /// Six-axis ring: single left Joy-Con.
    pub joy_left_six_axis: RingLifo<SixAxisSensorState>,
    /// Six-axis ring: single right Joy-Con.
    pub joy_right_six_axis: RingLifo<SixAxisSensorState>,
    /// The connected device kind(s).
    pub device_type: DeviceType,
    /// Static capability/power flags.
    pub system_properties: NpadSystemProperties,
    /// Bit 0 = unintended-home-button protection enabled.
    pub system_button_properties: u32,
    /// Battery quarters (0..=4) for the dual pair.
    pub battery_level_joy_dual: u32,
    /// Battery quarters for the left Joy-Con.
    pub battery_level_joy_left: u32,
    /// Battery quarters for the right Joy-Con.
    pub battery_level_joy_right: u32,
    /// `AppletFooterUiAttributes` (never written by C# `NpadDevices`).
    pub applet_footer_ui_attributes: u32,
    /// The footer UI glyph for this controller type.
    pub applet_footer_ui_type: u8,
}

impl Default for NpadInternalState {
    fn default() -> Self {
        Self::new()
    }
}

impl NpadInternalState {
    /// A freshly-created npad (C# `NpadInternalState.Create()`): disconnected,
    /// all rings empty (their serialized `bufferCount` is 17 regardless).
    #[must_use]
    pub fn new() -> Self {
        Self {
            style_set: NpadStyleTag::empty(),
            joy_assignment_mode: 0,
            full_key_color: [0; 3],
            joy_color: [0; 5],
            full_key: RingLifo::new(),
            handheld: RingLifo::new(),
            joy_dual: RingLifo::new(),
            joy_left: RingLifo::new(),
            joy_right: RingLifo::new(),
            palma: RingLifo::new(),
            system_ext: RingLifo::new(),
            full_key_six_axis: RingLifo::new(),
            handheld_six_axis: RingLifo::new(),
            joy_dual_six_axis: RingLifo::new(),
            joy_dual_right_six_axis: RingLifo::new(),
            joy_left_six_axis: RingLifo::new(),
            joy_right_six_axis: RingLifo::new(),
            device_type: DeviceType::empty(),
            system_properties: NpadSystemProperties::empty(),
            system_button_properties: 0,
            battery_level_joy_dual: 0,
            battery_level_joy_left: 0,
            battery_level_joy_right: 0,
            applet_footer_ui_attributes: 0,
            applet_footer_ui_type: 0,
        }
    }

    /// Serializes this npad into `block` (its `0x5000`-byte region) at the
    /// exact C# `NpadInternalState` offsets.
    fn write_into(&self, block: &mut [u8]) {
        self.publish_into(block, &mut [RingRevision::default(); NPAD_RINGS]);

        // The GcTrigger ring is present but never written (its serialized
        // header still carries `bufferCount = 17`, as after `Create()`).
        let gc_size = RingLifo::<NpadGcTriggerState>::byte_size();
        RingLifo::<NpadGcTriggerState>::new()
            .write_into(&mut block[GC_TRIGGER_OFFSET..GC_TRIGGER_OFFSET + gc_size]);
        // LarkTypes/LuciaType/SixAxisSensorProperties (0x43E0..0x43F8) stay 0.
    }

    /// Brings `block`, which held this npad's rings as of `published` (one
    /// revision per driven ring), up to date. Never touches the undriven
    /// `GcTrigger` ring.
    fn publish_into(&self, block: &mut [u8], published: &mut [RingRevision]) {
        update_bytes(block, 0, &self.style_set.bits().to_le_bytes());
        update_bytes(block, 4, &self.joy_assignment_mode.to_le_bytes());
        for (i, c) in self.full_key_color.iter().enumerate() {
            update_bytes(block, 8 + i * 4, &c.to_le_bytes());
        }
        for (i, c) in self.joy_color.iter().enumerate() {
            update_bytes(block, 0x14 + i * 4, &c.to_le_bytes());
        }

        let (common_published, six_published) = published.split_at_mut(NPAD_COMMON_RINGS);
        let common_size = RingLifo::<NpadCommonState>::byte_size();
        let commons = [
            &self.full_key,
            &self.handheld,
            &self.joy_dual,
            &self.joy_left,
            &self.joy_right,
            &self.palma,
            &self.system_ext,
        ];
        for (i, (ring, revision)) in commons.into_iter().zip(common_published).enumerate() {
            let base = COMMON_RING_BASE + i * common_size;
            ring.publish_into(&mut block[base..base + common_size], revision);
        }

        let six_size = RingLifo::<SixAxisSensorState>::byte_size();
        let sixes = [
            &self.full_key_six_axis,
            &self.handheld_six_axis,
            &self.joy_dual_six_axis,
            &self.joy_dual_right_six_axis,
            &self.joy_left_six_axis,
            &self.joy_right_six_axis,
        ];
        for (i, (ring, revision)) in sixes.into_iter().zip(six_published).enumerate() {
            let base = SIX_AXIS_RING_BASE + i * six_size;
            ring.publish_into(&mut block[base..base + six_size], revision);
        }

        update_bytes(
            block,
            DEVICE_TYPE_OFFSET,
            &self.device_type.bits().to_le_bytes(),
        );
        update_bytes(
            block,
            SYSTEM_PROPERTIES_OFFSET,
            &self.system_properties.bits().to_le_bytes(),
        );
        update_bytes(
            block,
            SYSTEM_BUTTON_PROPERTIES_OFFSET,
            &self.system_button_properties.to_le_bytes(),
        );
        for (i, level) in [
            self.battery_level_joy_dual,
            self.battery_level_joy_left,
            self.battery_level_joy_right,
        ]
        .into_iter()
        .enumerate()
        {
            update_bytes(block, BATTERY_LEVEL_OFFSET + i * 4, &level.to_le_bytes());
        }
        update_bytes(
            block,
            FOOTER_UI_ATTRIBUTES_OFFSET,
            &self.applet_footer_ui_attributes.to_le_bytes(),
        );
        update_bytes(block, FOOTER_UI_TYPE_OFFSET, &[self.applet_footer_ui_type]);
    }
}

/// The HID shared memory: the full input block the guest maps and reads. The
/// emulator updates it each input tick; [`Self::serialize`] renders the
/// `0x40000`-byte block.
#[derive(Debug, Clone)]
pub struct HidSharedMemory {
    /// The 10 npads (players 1-8, handheld at index 8).
    pub npads: [NpadInternalState; NPAD_COUNT],
    touch_screen: RingLifo<TouchScreenState>,
    debug_pad: RingLifo<DebugPadState>,
    keyboard: RingLifo<KeyboardState>,
    keyboard_sampling: u64,
    mouse: RingLifo<MouseState>,
    mouse_sampling: u64,
    last_mouse_pos: Option<(i32, i32)>,
    /// Live `NpadJoyHoldType` mirrored into `NpadCondition` (`0x3E200`): `0` = Vertical, `1` = Horizontal.
    pub joy_hold_type: u32,
}

impl Default for HidSharedMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl HidSharedMemory {
    /// Creates empty shared memory (all devices disconnected / idle).
    #[must_use]
    pub fn new() -> Self {
        Self {
            npads: std::array::from_fn(|_| NpadInternalState::new()),
            touch_screen: RingLifo::new(),
            debug_pad: RingLifo::new(),
            keyboard: RingLifo::new(),
            keyboard_sampling: 0,
            mouse: RingLifo::new(),
            mouse_sampling: 0,
            last_mouse_pos: None,
            joy_hold_type: 1,
        }
    }

    /// Writes one empty touch sample (no touches, advancing sampling number) —
    /// what C# `TouchDevice.Update()` does every frame with no active touch.
    pub fn update_empty_touch(&mut self) {
        let sampling_number = self.touch_screen.latest().sampling_number + 1;
        self.touch_screen.write(TouchScreenState {
            sampling_number,
            touches_count: 0,
            touches: [TouchPoint::default(); 16],
        });
    }

    /// Writes a touch-screen sample with up to 16 active [`TouchPoint`]s.
    pub fn update_touch(&mut self, points: &[TouchPoint]) {
        let sampling_number = self.touch_screen.latest().sampling_number + 1;
        let mut touches = [TouchPoint::default(); 16];
        let count = points.len().min(16);
        touches[..count].copy_from_slice(&points[..count]);
        self.touch_screen.write(TouchScreenState {
            sampling_number,
            touches_count: i32::try_from(count).unwrap_or(0),
            touches,
        });
    }

    /// Returns the most recently written touch-screen sample.
    #[must_use]
    pub const fn latest_touch(&self) -> TouchScreenState {
        self.touch_screen.latest()
    }

    /// Writes one empty debug-pad sample (C# `DebugPadDevice.Update()` runs
    /// every frame; no debug-pad input exists).
    pub const fn update_debug_pad(&mut self) {
        let sampling_number = self.debug_pad.latest().sampling_number + 1;
        self.debug_pad.write(DebugPadState { sampling_number });
    }

    /// Writes a new keyboard sample from a host snapshot.
    pub fn update_keyboard(&mut self, snapshot: &KeyboardStateSnapshot) {
        self.keyboard_sampling += 1;
        self.keyboard
            .write(keyboard_state(snapshot, self.keyboard_sampling));
    }

    /// Writes a new mouse sample from a host snapshot, computing per-sample
    /// cursor deltas from the previously sampled coordinates.
    pub fn update_mouse(&mut self, snapshot: &MouseStateSnapshot) {
        self.update_mouse_with_delta(snapshot, None);
    }

    /// Writes a new mouse sample from a host snapshot, optionally supplying an
    /// explicit relative `(delta_x, delta_y)` impulse (used by Switch 2 Joy-Con 2
    /// Optical Mouse so border-clamped `(x, y)` never suppresses turning deltas).
    pub fn update_mouse_with_delta(
        &mut self,
        snapshot: &MouseStateSnapshot,
        extra_delta: Option<(i32, i32)>,
    ) {
        self.mouse_sampling += 1;
        let state = mouse_state_with_delta(
            snapshot,
            self.mouse_sampling,
            self.last_mouse_pos,
            extra_delta,
        );
        self.last_mouse_pos = Some((state.x, state.y));
        self.mouse.write(state);
    }

    /// Returns the most recently written mouse sample.
    #[must_use]
    pub const fn latest_mouse(&self) -> MouseState {
        self.mouse.latest()
    }

    /// Serializes the full `0x40000`-byte block directly into `block` in place
    /// (zero heap allocation when called via `MemorySource::copy_into`).
    ///
    /// Never pre-zeros `block`: `block` is live `MAP_SHARED` guest memory read
    /// concurrently by guest threads via `LDAR`, so clearing it would transiently
    /// expose `count == 0` / zeroed ring headers (causing Switch 2 `nn::hid`
    /// readers like `GetTouchScreenState` to skip populating caller buffers).
    pub fn serialize_into(&self, block: &mut [u8]) {
        let len = block.len().min(SHARED_MEMORY_SIZE);
        if len < SHARED_MEMORY_SIZE {
            return;
        }
        let debug_pad_size = RingLifo::<DebugPadState>::byte_size();
        self.debug_pad.write_into(
            &mut block[DEBUG_PAD_SECTION_OFFSET..DEBUG_PAD_SECTION_OFFSET + debug_pad_size],
        );
        let touch_size = RingLifo::<TouchScreenState>::byte_size();
        self.touch_screen
            .write_into(&mut block[TOUCH_SECTION_OFFSET..TOUCH_SECTION_OFFSET + touch_size]);
        let mouse_size = RingLifo::<MouseState>::byte_size();
        self.mouse
            .write_into(&mut block[MOUSE_SECTION_OFFSET..MOUSE_SECTION_OFFSET + mouse_size]);
        let keyboard_size = RingLifo::<KeyboardState>::byte_size();
        self.keyboard.write_into(
            &mut block[KEYBOARD_SECTION_OFFSET..KEYBOARD_SECTION_OFFSET + keyboard_size],
        );
        for (i, npad) in self.npads.iter().enumerate() {
            let base = NPAD_SECTION_OFFSET + i * NPAD_STRIDE;
            npad.write_into(&mut block[base..base + NPAD_STRIDE]);
        }
        // Debug mouse: never driven; a Create()'d empty ring.
        RingLifo::<MouseState>::new().write_into(
            &mut block[DEBUG_MOUSE_SECTION_OFFSET..DEBUG_MOUSE_SECTION_OFFSET + mouse_size],
        );
        self.update_condition(block);
    }

    /// Brings the live mapping `block`, last published through `cursor`, up to
    /// date.
    ///
    /// Every tick appends one sample to each ring (disconnected npads included,
    /// as on hardware), so rewriting only those samples and the ring positions
    /// replaces a `256 KiB` copy with a few kilobytes.
    pub fn publish_into(&self, block: &mut [u8], cursor: &mut PublishCursor) {
        if block.len() < SHARED_MEMORY_SIZE {
            return;
        }
        if cursor.sections.len() != PUBLISHED_RINGS {
            // First publish to this mapping: the undriven sections are only ever
            // written here.
            self.serialize_into(block);
            cursor.sections.clear();
            cursor
                .sections
                .resize(PUBLISHED_RINGS, RingRevision::default());
        }
        let (top_level, npads) = cursor.sections.split_at_mut(TOP_LEVEL_RINGS);
        self.debug_pad
            .publish_into(&mut block[DEBUG_PAD_SECTION_OFFSET..], &mut top_level[0]);
        self.touch_screen
            .publish_into(&mut block[TOUCH_SECTION_OFFSET..], &mut top_level[1]);
        self.mouse
            .publish_into(&mut block[MOUSE_SECTION_OFFSET..], &mut top_level[2]);
        self.keyboard
            .publish_into(&mut block[KEYBOARD_SECTION_OFFSET..], &mut top_level[3]);
        for (i, (npad, published)) in self
            .npads
            .iter()
            .zip(npads.chunks_exact_mut(NPAD_RINGS))
            .enumerate()
        {
            let base = NPAD_SECTION_OFFSET + i * NPAD_STRIDE;
            npad.publish_into(&mut block[base..base + NPAD_STRIDE], published);
        }
        self.update_condition(block);
    }

    /// Writes `NpadCondition` = `{ 0, 1, holdType (0=Vertical, 1=Horizontal), 1 }`.
    fn update_condition(&self, block: &mut [u8]) {
        for (i, word) in [0u32, 1, self.joy_hold_type, 1].into_iter().enumerate() {
            update_bytes(block, CONDITION_SECTION_OFFSET + i * 4, &word.to_le_bytes());
        }
    }

    /// Serializes the full `0x40000`-byte block: every section at its C#
    /// `SharedMemory` offset, with `Create()`d (empty, `bufferCount = 17`)
    /// rings for the sections nothing drives.
    #[must_use]
    pub fn serialize(&self) -> Vec<u8> {
        let mut block = vec![0u8; SHARED_MEMORY_SIZE];
        self.serialize_into(&mut block);
        block
    }
}

#[cfg(test)]
mod tests {
    use super::{
        COMMON_RING_BASE, DEVICE_TYPE_OFFSET, HidSharedMemory, NPAD_SECTION_OFFSET, NPAD_STRIDE,
        NpadInternalState, NpadStyleTag, SYSTEM_PROPERTIES_OFFSET,
    };
    use crate::services::hid::npad::{
        DeviceType, NpadCommonState, NpadSystemProperties, SixAxisSensorState,
    };
    use crate::services::hid::ring_lifo::RingLifo;

    fn u32_at(block: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(block[offset..offset + 4].try_into().unwrap())
    }

    fn u64_at(block: &[u8], offset: usize) -> u64 {
        u64::from_le_bytes(block[offset..offset + 8].try_into().unwrap())
    }

    /// The serialized npad layout must land every field at the C# offset
    /// (`DeviceType` at +0x4188 requires the ring sizes to be byte-exact).
    #[test]
    fn npad_layout_matches_the_csharp_offsets() {
        assert_eq!(RingLifo::<NpadCommonState>::byte_size(), 0x350);
        assert_eq!(RingLifo::<SixAxisSensorState>::byte_size(), 0x708);
        // 0x28 + 7 rings + 6 six-axis rings = DeviceType's offset.
        assert_eq!(COMMON_RING_BASE + 7 * 0x350 + 6 * 0x708, DEVICE_TYPE_OFFSET);

        let mut shared = HidSharedMemory::new();
        let npad = &mut shared.npads[0];
        npad.style_set = NpadStyleTag::FULL_KEY;
        npad.device_type = DeviceType::FULL_KEY;
        npad.system_properties = NpadSystemProperties::IS_ABXY_BUTTON_ORIENTED;
        npad.battery_level_joy_dual = 4;
        npad.applet_footer_ui_type = 12;

        let block = shared.serialize();
        let base = NPAD_SECTION_OFFSET;
        assert_eq!(u32_at(&block, base), 1, "StyleSet = FullKey");
        assert_eq!(
            u32_at(&block, base + DEVICE_TYPE_OFFSET),
            1,
            "DeviceType at 0x4188"
        );
        assert_eq!(
            u64_at(&block, base + SYSTEM_PROPERTIES_OFFSET),
            1 << 11,
            "SystemProperties at 0x4190"
        );
        assert_eq!(
            u32_at(&block, base + 0x419C),
            4,
            "BatteryLevelJoyDual at 0x419C"
        );
        assert_eq!(block[base + 0x41AC], 12, "AppletFooterUiType at 0x41AC");
        // Every ring header carries bufferCount = 17 (Create semantics), e.g.
        // the FullKey common ring and the GcTrigger ring.
        assert_eq!(u64_at(&block, base + COMMON_RING_BASE + 8), 17);
        assert_eq!(u64_at(&block, base + 0x4228 + 8), 17);
    }

    /// Top-level sections land at the C# `SharedMemory` field offsets, with
    /// `Create()` semantics for the undriven ones.
    #[test]
    fn top_level_sections_match_the_layout() {
        let mut shared = HidSharedMemory::new();
        shared.update_empty_touch();
        shared.update_empty_touch();
        shared.update_debug_pad();
        let block = shared.serialize();

        assert_eq!(block.len(), super::SHARED_MEMORY_SIZE);
        // Debug pad ring at 0: bufferCount 17, one sample written.
        assert_eq!(u64_at(&block, 8), 17);
        assert_eq!(u64_at(&block, 24), 1, "debug pad count");
        // Touch ring at 0x400: two samples; entry 2's object sampling number is
        // 2 and its atomic header is 2 << 1 (the C# SDK20 shift).
        assert_eq!(u64_at(&block, 0x400 + 24), 2, "touch count");
        let entry2 = 0x400 + 32 + 2 * (8 + 0x290);
        assert_eq!(u64_at(&block, entry2), 4, "atomic header = sampling << 1");
        assert_eq!(u64_at(&block, entry2 + 8), 2, "object sampling number");
        // Mouse/keyboard/debug-mouse rings: Create()'d bufferCount 17.
        assert_eq!(u64_at(&block, 0x3400 + 8), 17);
        assert_eq!(u64_at(&block, 0x3800 + 8), 17);
        assert_eq!(u64_at(&block, 0x3DC00 + 8), 17);
        // NpadCondition at 0x3E200 = {0, 1, 1, 1}.
        assert_eq!(u32_at(&block, 0x3E200), 0);
        assert_eq!(u32_at(&block, 0x3E204), 1);
        assert_eq!(u32_at(&block, 0x3E208), 1);
        assert_eq!(u32_at(&block, 0x3E20C), 1);
        // Handheld npad (index 8) sits at 0x9A00 + 8 * 0x5000 = 0x31A00.
        assert_eq!(NPAD_SECTION_OFFSET + 8 * NPAD_STRIDE, 0x31A00);
    }

    /// A mapping kept current through a cursor always equals a full
    /// serialization: across ordinary ticks, more ticks than a ring holds, and an
    /// npad reset by a reconnect.
    #[test]
    fn incremental_publish_matches_full_serialization() {
        use crate::sf::memory::PublishCursor;

        fn tick(shared: &mut HidSharedMemory, n: u64) {
            shared.update_empty_touch();
            shared.update_debug_pad();
            for npad in &mut shared.npads {
                let sampling_number = npad.full_key.latest().sampling_number + 1;
                let state = NpadCommonState {
                    sampling_number,
                    buttons: crate::services::hid::npad::NpadButton::from_bits_truncate(n),
                    ..NpadCommonState::default()
                };
                npad.full_key.write(state);
                npad.system_ext.write(state);
                npad.joy_right_six_axis.write(SixAxisSensorState {
                    sampling_number,
                    delta_time: n,
                    ..SixAxisSensorState::default()
                });
            }
        }

        let mut shared = HidSharedMemory::new();
        let mut cursor = PublishCursor::default();
        let mut live = vec![0u8; super::SHARED_MEMORY_SIZE];
        for n in 1..=50u64 {
            // Some publishes cover several ticks, one covers more than a ring.
            for i in 0..[1, 1, 4, 1, 20][usize::try_from(n % 5).unwrap()] {
                tick(&mut shared, n * 100 + i);
            }
            if n % 7 == 0 {
                shared.npads[3] = NpadInternalState::new();
                shared.npads[3].style_set = NpadStyleTag::JOY_DUAL;
                shared.npads[3].battery_level_joy_left = 4;
                shared.joy_hold_type ^= 1;
                tick(&mut shared, n);
            }
            shared.publish_into(&mut live, &mut cursor);
            assert_eq!(live, shared.serialize(), "publish {n}");
        }
    }

    /// A fresh npad is disconnected with every ring empty but `Create()`d.
    #[test]
    fn fresh_npad_is_disconnected() {
        let npad = NpadInternalState::new();
        assert_eq!(npad.style_set, NpadStyleTag::empty());
        assert_eq!(npad.full_key.count(), 0);
        assert_eq!(npad.joy_dual_right_six_axis.count(), 0);
    }
}
