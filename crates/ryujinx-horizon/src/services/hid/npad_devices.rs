// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Controller connection and per-tick input for the npad shared memory.
//!
//! Port of C# `HidDevices/NpadDevices` (`Configure` / `Remap` / `SetupNpad` /
//! `Update` / `UpdateSixAxis`) plus the per-player style-set-update events.
//!
//! The frontend configures desired controller types per player; every input
//! tick, [`NpadDevices::update`] re-matches them against the game's
//! `SupportedStyleSets` / supported players (connecting or disconnecting pads
//! and signalling their style-set events), then writes each connected pad's
//! sample — and empty samples for everything else — into the shared memory.

use crate::sf::event::ServiceEvent;

use super::mapping::GamepadInput;
use super::npad::{
    BATTERY_PERCENT_100, DeviceType, JOY_ASSIGNMENT_DUAL, JOY_ASSIGNMENT_SINGLE, NpadAttribute,
    NpadButton, NpadSystemProperties, SixAxisSensorAttribute, SixAxisSensorState,
    applet_footer_ui_type, npad_color,
};
use super::ring_lifo::RingLifo;
use super::shared_memory::{HidSharedMemory, NpadInternalState, NpadStyleTag};

/// The configured controller types (C# `ControllerType`, bit-identical to the
/// game-facing `NpadStyleTag` for the low bits).
pub mod controller_type {
    /// No controller.
    pub const NONE: u32 = 0;
    /// Pro Controller.
    pub const PRO_CONTROLLER: u32 = 1 << 0;
    /// Handheld.
    pub const HANDHELD: u32 = 1 << 1;
    /// Dual Joy-Cons.
    pub const JOYCON_PAIR: u32 = 1 << 2;
    /// Single left Joy-Con.
    pub const JOYCON_LEFT: u32 = 1 << 3;
    /// Single right Joy-Con.
    pub const JOYCON_RIGHT: u32 = 1 << 4;
    /// `GameCube` controller (`NpadStyleTag::GC`).
    pub const GC_CONTROLLER: u32 = 1 << 5;
    /// Poké Ball Plus.
    pub const POKEBALL: u32 = 1 << 6;
}

/// Configurable players (C# `NpadDevices.MaxControllers`): players 1-8 plus
/// handheld (index 8).
pub const MAX_CONTROLLERS: usize = 9;
/// Npad shared-memory slots (including the trailing `Unknown` slot's index
/// space; only [`MAX_CONTROLLERS`] are configurable).
pub const NPAD_INDEX_COUNT: usize = 10;

/// Converts a wire `NpadIdType` to its npad index (C#
/// `HidUtils.GetIndexFromNpadIdType`): `Player1..=Player8` are `0..=7`,
/// `Handheld` (32) is 8, anything else (`Unknown` = 16) is 9.
#[must_use]
pub const fn npad_id_to_index(npad_id: u32) -> usize {
    match npad_id {
        0..=7 => npad_id as usize,
        32 => 8,
        _ => 9,
    }
}

/// Live six-axis (accelerometer + gyroscope) sample for a player's controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionInput {
    /// Linear acceleration `(x, y, z)` in G.
    pub acceleration: [f32; 3],
    /// Angular velocity `(x, y, z)` in revolutions per second.
    pub angular_velocity: [f32; 3],
    /// Integrated rotation angles `(x, y, z)`.
    pub angle: [f32; 3],
    /// 3x3 orientation direction matrix (row-major).
    pub direction: [f32; 9],
}

impl Default for MotionInput {
    fn default() -> Self {
        Self {
            acceleration: [0.0, 0.0, -1.0],
            angular_velocity: [0.0, 0.0, 0.0],
            angle: [0.0, 0.0, 0.0],
            direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// The C# `NpadDevices` model: configured controllers, the game's support
/// masks, and the per-player style-set-update events.
#[derive(Debug)]
pub struct NpadDevices {
    /// The frontend-configured controller type per player (handheld config is
    /// forced onto index 8 by [`Self::configure`], as C# `Configure`).
    configured_types: [u32; MAX_CONTROLLERS],
    /// The game's `SetSupportedNpadStyleSet` mask, stored raw (C# keeps the
    /// uncast bits). Defaults to every common style until the game narrows it.
    pub supported_style_sets: u32,
    /// The game's `SetSupportedNpadIdType` players. Defaults to all supported.
    supported_players: [bool; MAX_CONTROLLERS],
    /// `Npads.Active`: set by `ActivateNpad`.
    pub active: bool,
    /// Docked-mode state (C# `State.DockedMode`; the default configuration
    /// enables docked mode). While docked, handheld configs disconnect.
    pub docked: bool,
    /// Single Joy-Con hold orientation set by `SetNpadJoyHoldType`
    /// (`0` = `Vertical`, `1` = `Horizontal`).
    pub joy_hold_type: u64,
    /// Per-npad style-set-update events, signalled on connect/disconnect and
    /// at acquire time (C# `_styleSetUpdateEvents`).
    style_set_update_events: [ServiceEvent; NPAD_INDEX_COUNT],
}

impl Default for NpadDevices {
    fn default() -> Self {
        Self::new()
    }
}

impl NpadDevices {
    /// Creates the default state: no controllers configured, every common
    /// style and every player supported (C# `NpadDevices` ctor).
    #[must_use]
    pub fn new() -> Self {
        Self {
            configured_types: [controller_type::NONE; MAX_CONTROLLERS],
            supported_style_sets: controller_type::PRO_CONTROLLER
                | controller_type::HANDHELD
                | controller_type::JOYCON_PAIR
                | controller_type::JOYCON_LEFT
                | controller_type::JOYCON_RIGHT,
            supported_players: [true; MAX_CONTROLLERS],
            active: false,
            docked: true,
            joy_hold_type: 0,
            style_set_update_events: std::array::from_fn(|_| ServiceEvent::new()),
        }
    }

    /// Configures `player`'s desired controller type (C# `Configure`): a
    /// handheld-type config is forced onto the handheld slot (index 8). The
    /// actual connect happens on the next [`Self::update`].
    pub const fn configure(&mut self, player: usize, controller: u32) {
        let slot = if controller == controller_type::HANDHELD {
            8
        } else {
            player
        };
        if slot < MAX_CONTROLLERS {
            self.configured_types[slot] = controller;
        }
    }

    /// Whether `player` has a configured controller type (a C# `_inputConfig`
    /// entry exists for it).
    #[must_use]
    pub const fn is_configured(&self, player: usize) -> bool {
        player < MAX_CONTROLLERS && self.configured_types[player] != controller_type::NONE
    }

    /// Clears the supported-player set (C# `ClearSupportedPlayers`, the first
    /// half of `SetSupportedNpadIdType`).
    pub const fn clear_supported_players(&mut self) {
        let mut i = 0;
        while i < MAX_CONTROLLERS {
            self.supported_players[i] = false;
            i += 1;
        }
    }

    /// Marks one npad index as supported (`SetSupportedPlayer`).
    pub const fn set_supported_player(&mut self, index: usize) {
        if index < MAX_CONTROLLERS {
            self.supported_players[index] = true;
        }
    }

    /// The style-set-update event for the npad `index` (C#
    /// `GetStyleSetUpdateEvent`).
    #[must_use]
    pub fn style_set_update_event(&self, index: usize) -> ServiceEvent {
        self.style_set_update_events[index.min(NPAD_INDEX_COUNT - 1)].clone()
    }

    /// One input tick (C# `NpadDevices.Update` + `UpdateSixAxis`): re-match
    /// configured controllers against the game's masks, then write each
    /// configured player's input sample (and six-axis sample) into the shared
    /// memory; every other npad gets disconnected-input entries.
    pub fn update(&self, shared: &mut HidSharedMemory, inputs: &[(usize, GamepadInput)]) {
        self.update_with_motion(shared, inputs, &[]);
    }

    /// Like [`Self::update`], also supplying optional live six-axis motion samples
    /// per player index.
    pub fn update_with_motion(
        &self,
        shared: &mut HidSharedMemory,
        inputs: &[(usize, GamepadInput)],
        motions: &[(usize, MotionInput)],
    ) {
        self.remap(shared);

        let mut updated = [false; NPAD_INDEX_COUNT];
        for &(player, input) in inputs {
            if player < NPAD_INDEX_COUNT {
                updated[player] = true;
                let motion = motions.iter().find(|&&(p, _)| p == player).map(|&(_, m)| m);
                let configured = if player < MAX_CONTROLLERS {
                    self.configured_types[player]
                } else {
                    controller_type::NONE
                };
                Self::update_input(
                    &mut shared.npads[player],
                    input,
                    configured,
                    self.joy_hold_type,
                );
                Self::update_six_axis(&mut shared.npads[player], motion);
            }
        }
        for (player, done) in updated.iter().enumerate() {
            if !done {
                Self::update_disconnected_input(&mut shared.npads[player]);
                Self::update_disconnected_six_axis(&mut shared.npads[player]);
            }
        }
    }

    /// C# `ActiveNpadImpl`'s priming loop body: one update pass with an empty
    /// input for every configurable player (all marked updated, so connected
    /// pads get `IsConnected` entries and nothing gets disconnected entries).
    pub fn update_all_players_empty(&self, shared: &mut HidSharedMemory) {
        let inputs: Vec<(usize, GamepadInput)> = (0..MAX_CONTROLLERS)
            .map(|player| (player, GamepadInput::default()))
            .collect();
        self.update(shared, &inputs);
    }

    /// C# `Remap` + single-Joy-Con auto-fallback: docked mode removes handheld
    /// configs; `ProController` and `JoyconPair` auto-swap when the game supports
    /// only the other; if a title restricts docked play to single Joy-Con only
    /// (e.g. `Super Mario Party`, `Pokemon: Let's Go`), fall back from
    /// `ProController`/`JoyconPair` to `JoyconRight` (or `JoyconLeft`); anything
    /// still outside the game's style/player masks disconnects.
    fn remap(&self, shared: &mut HidSharedMemory) {
        for player in 0..MAX_CONTROLLERS {
            let mut config = self.configured_types[player];

            if config == controller_type::HANDHELD && self.docked {
                config = controller_type::NONE;
            }

            if config == controller_type::JOYCON_PAIR
                && self.supported_style_sets & controller_type::JOYCON_PAIR == 0
                && self.supported_style_sets & controller_type::PRO_CONTROLLER != 0
            {
                config = controller_type::PRO_CONTROLLER;
            } else if config == controller_type::PRO_CONTROLLER
                && self.supported_style_sets & controller_type::PRO_CONTROLLER == 0
                && self.supported_style_sets & controller_type::JOYCON_PAIR != 0
            {
                config = controller_type::JOYCON_PAIR;
            } else if (config == controller_type::PRO_CONTROLLER
                || config == controller_type::JOYCON_PAIR)
                && self.supported_style_sets
                    & (controller_type::PRO_CONTROLLER | controller_type::JOYCON_PAIR)
                    == 0
            {
                if self.supported_style_sets & controller_type::JOYCON_RIGHT != 0 {
                    config = controller_type::JOYCON_RIGHT;
                } else if self.supported_style_sets & controller_type::JOYCON_LEFT != 0 {
                    config = controller_type::JOYCON_LEFT;
                }
            }

            if config & self.supported_style_sets == 0 || !self.supported_players[player] {
                config = controller_type::NONE;
            }

            self.setup_npad(shared, player, config);
        }
    }

    /// C# `SetupNpad`: on a type transition, reset the npad state, write the
    /// static connect fields, and signal the player's style-set event (on both
    /// connect and disconnect; an unchanged type writes and signals nothing).
    #[allow(clippy::too_many_lines)] // one C# switch, ported arm for arm
    fn setup_npad(&self, shared: &mut HidSharedMemory, player: usize, controller: u32) {
        let npad = &mut shared.npads[player];
        let old_style = npad.style_set;
        let new_style = match controller {
            controller_type::PRO_CONTROLLER => NpadStyleTag::FULL_KEY,
            controller_type::HANDHELD => NpadStyleTag::HANDHELD,
            controller_type::JOYCON_PAIR => NpadStyleTag::JOY_DUAL,
            controller_type::JOYCON_LEFT => NpadStyleTag::JOY_LEFT,
            controller_type::JOYCON_RIGHT => NpadStyleTag::JOY_RIGHT,
            controller_type::GC_CONTROLLER => NpadStyleTag::GC,
            controller_type::POKEBALL => NpadStyleTag::PALMA,
            _ => NpadStyleTag::empty(),
        };
        if old_style == new_style {
            return;
        }

        *npad = NpadInternalState::new();

        if new_style.is_empty() {
            self.style_set_update_events[player].signal();
            return;
        }

        npad.joy_assignment_mode = JOY_ASSIGNMENT_DUAL;
        npad.full_key_color = [0, npad_color::BODY_GRAY, npad_color::BUTTON_GRAY];
        npad.joy_color = [
            0,
            npad_color::BODY_NEON_BLUE,
            npad_color::BUTTON_GRAY,
            npad_color::BODY_NEON_RED,
            npad_color::BUTTON_GRAY,
        ];
        npad.system_properties = NpadSystemProperties::IS_POWERED_JOY_DUAL
            | NpadSystemProperties::IS_POWERED_JOY_LEFT
            | NpadSystemProperties::IS_POWERED_JOY_RIGHT;
        npad.battery_level_joy_dual = BATTERY_PERCENT_100;
        npad.battery_level_joy_left = BATTERY_PERCENT_100;
        npad.battery_level_joy_right = BATTERY_PERCENT_100;

        let abxy_plus_minus = NpadSystemProperties::IS_ABXY_BUTTON_ORIENTED
            | NpadSystemProperties::IS_PLUS_AVAILABLE
            | NpadSystemProperties::IS_MINUS_AVAILABLE;
        match controller {
            controller_type::PRO_CONTROLLER => {
                npad.style_set = NpadStyleTag::FULL_KEY;
                npad.device_type = DeviceType::FULL_KEY;
                npad.system_properties |= abxy_plus_minus;
                npad.applet_footer_ui_type = applet_footer_ui_type::SWITCH_PRO_CONTROLLER;
            }
            controller_type::HANDHELD => {
                npad.style_set = NpadStyleTag::HANDHELD;
                npad.device_type = DeviceType::HANDHELD_LEFT | DeviceType::HANDHELD_RIGHT;
                npad.system_properties |= abxy_plus_minus;
                npad.applet_footer_ui_type =
                    applet_footer_ui_type::HANDHELD_JOY_CON_LEFT_JOY_CON_RIGHT;
            }
            controller_type::JOYCON_PAIR => {
                npad.style_set = NpadStyleTag::JOY_DUAL;
                npad.device_type = DeviceType::JOY_LEFT | DeviceType::JOY_RIGHT;
                npad.system_properties |= abxy_plus_minus;
                npad.applet_footer_ui_type = if self.docked {
                    applet_footer_ui_type::JOY_DUAL
                } else {
                    applet_footer_ui_type::HANDHELD_JOY_CON_LEFT_JOY_CON_RIGHT
                };
            }
            controller_type::JOYCON_LEFT => {
                npad.style_set = NpadStyleTag::JOY_LEFT;
                npad.joy_assignment_mode = JOY_ASSIGNMENT_SINGLE;
                npad.device_type = DeviceType::JOY_LEFT;
                npad.system_properties |= NpadSystemProperties::IS_SL_SR_BUTTON_ORIENTED
                    | NpadSystemProperties::IS_MINUS_AVAILABLE;
                npad.applet_footer_ui_type = if self.docked {
                    applet_footer_ui_type::JOY_DUAL_LEFT_ONLY
                } else {
                    applet_footer_ui_type::HANDHELD_JOY_CON_LEFT_ONLY
                };
            }
            controller_type::JOYCON_RIGHT => {
                npad.style_set = NpadStyleTag::JOY_RIGHT;
                npad.joy_assignment_mode = JOY_ASSIGNMENT_SINGLE;
                npad.device_type = DeviceType::JOY_RIGHT;
                npad.system_properties |= NpadSystemProperties::IS_SL_SR_BUTTON_ORIENTED
                    | NpadSystemProperties::IS_PLUS_AVAILABLE;
                npad.applet_footer_ui_type = if self.docked {
                    applet_footer_ui_type::JOY_DUAL_RIGHT_ONLY
                } else {
                    applet_footer_ui_type::HANDHELD_JOY_CON_RIGHT_ONLY
                };
            }
            controller_type::GC_CONTROLLER => {
                npad.style_set = NpadStyleTag::GC;
                npad.device_type = DeviceType::FULL_KEY;
                npad.system_properties |= abxy_plus_minus;
                npad.applet_footer_ui_type = applet_footer_ui_type::SWITCH_PRO_CONTROLLER;
            }
            _ => {
                // Pokeball (the only remaining connectable type here).
                npad.style_set = NpadStyleTag::PALMA;
                npad.device_type = DeviceType::PALMA;
                npad.applet_footer_ui_type = applet_footer_ui_type::NONE;
            }
        }

        self.style_set_update_events[player].signal();
    }

    /// The common-state ring matching the npad's style (C#
    /// `GetCommonStateLifo`; anything unmatched falls to `SystemExt`).
    fn common_ring(npad: &mut NpadInternalState) -> &mut RingLifo<super::npad::NpadCommonState> {
        match Self::ring_index(npad.style_set) {
            Some(index) => Self::ring_at(npad, index),
            None => &mut npad.system_ext,
        }
    }

    /// C# `WriteNewInputEntry`: chain the sampling number off the ring's
    /// previous entry, then write.
    const fn write_entry(
        ring: &mut RingLifo<super::npad::NpadCommonState>,
        mut state: super::npad::NpadCommonState,
    ) {
        state.sampling_number = ring.latest().sampling_number + 1;
        ring.write(state);
    }

    /// C# `WriteNewSixInputEntry`.
    const fn write_six_entry(
        ring: &mut RingLifo<SixAxisSensorState>,
        mut state: SixAxisSensorState,
    ) {
        state.sampling_number = ring.latest().sampling_number + 1;
        ring.write(state);
    }

    /// C# `UpdateInput` for one connected pad: the real sample (flagged with
    /// the style's connection attributes) goes into the style's ring and is
    /// mirrored into `SystemExt`; every other ring gets an empty entry.
    ///
    /// When a `ProController`/`JoyconPair` config was auto-adapted to a single
    /// Joy-Con (`JOY_RIGHT` / `JOY_LEFT`), mirrors left-stick & L/R shoulders
    /// (and rotates face buttons/stick 90 degrees when `joy_hold_type == 1`
    /// `Horizontal`) so both horizontal (`Super Mario Party`) and vertical
    /// (`Pokemon: Let's Go`) single-Joy-Con titles remain directly playable on
    /// a standard controller or keyboard.
    fn update_input(
        npad: &mut NpadInternalState,
        input: GamepadInput,
        configured: u32,
        joy_hold_type: u64,
    ) {
        if npad.style_set.is_empty() {
            return;
        }

        let style = npad.style_set;
        let extra = if style == NpadStyleTag::HANDHELD || style == NpadStyleTag::FULL_KEY {
            NpadAttribute::IS_WIRED
        } else if style == NpadStyleTag::JOY_DUAL {
            NpadAttribute::IS_LEFT_CONNECTED | NpadAttribute::IS_RIGHT_CONNECTED
        } else if style == NpadStyleTag::JOY_LEFT {
            NpadAttribute::IS_LEFT_CONNECTED
        } else if style == NpadStyleTag::JOY_RIGHT {
            NpadAttribute::IS_RIGHT_CONNECTED
        } else {
            NpadAttribute::empty()
        };
        let mut state = input.to_npad_state(0);

        let auto_adapted = configured == controller_type::PRO_CONTROLLER
            || configured == controller_type::JOYCON_PAIR;
        let horizontal = joy_hold_type == 1;
        if auto_adapted && style == NpadStyleTag::JOY_RIGHT {
            if horizontal {
                // Horizontal Right Joy-Con (rail/SL/SR on top, stick on left,
                // buttons on right -> rotated 90 deg CW from vertical):
                // Right(Confirm)=X, Bottom(Cancel)=A, Left=B, Top=Y.
                let orig = state.buttons;
                state.buttons.remove(
                    NpadButton::A
                        | NpadButton::B
                        | NpadButton::X
                        | NpadButton::Y
                        | NpadButton::R_STICK_LEFT
                        | NpadButton::R_STICK_UP
                        | NpadButton::R_STICK_RIGHT
                        | NpadButton::R_STICK_DOWN,
                );
                if orig.contains(NpadButton::A) {
                    state.buttons |= NpadButton::X;
                }
                if orig.contains(NpadButton::B) {
                    state.buttons |= NpadButton::A;
                }
                if orig.contains(NpadButton::Y) {
                    state.buttons |= NpadButton::B;
                }
                if orig.contains(NpadButton::X) {
                    state.buttons |= NpadButton::Y;
                }
                if state.analog_stick_r.x == 0
                    && state.analog_stick_r.y == 0
                    && (state.analog_stick_l.x != 0 || state.analog_stick_l.y != 0)
                {
                    state.analog_stick_r.x = state.analog_stick_l.y.saturating_neg();
                    state.analog_stick_r.y = state.analog_stick_l.x;
                }
                if orig.contains(NpadButton::L_STICK_RIGHT) {
                    state.buttons |= NpadButton::R_STICK_UP;
                }
                if orig.contains(NpadButton::L_STICK_UP) {
                    state.buttons |= NpadButton::R_STICK_LEFT;
                }
                if orig.contains(NpadButton::L_STICK_LEFT) {
                    state.buttons |= NpadButton::R_STICK_DOWN;
                }
                if orig.contains(NpadButton::L_STICK_DOWN) {
                    state.buttons |= NpadButton::R_STICK_RIGHT;
                }
            } else {
                if state.analog_stick_r.x == 0
                    && state.analog_stick_r.y == 0
                    && (state.analog_stick_l.x != 0 || state.analog_stick_l.y != 0)
                {
                    state.analog_stick_r = state.analog_stick_l;
                }
                if state.buttons.contains(NpadButton::L_STICK_LEFT) {
                    state.buttons |= NpadButton::R_STICK_LEFT;
                }
                if state.buttons.contains(NpadButton::L_STICK_UP) {
                    state.buttons |= NpadButton::R_STICK_UP;
                }
                if state.buttons.contains(NpadButton::L_STICK_RIGHT) {
                    state.buttons |= NpadButton::R_STICK_RIGHT;
                }
                if state.buttons.contains(NpadButton::L_STICK_DOWN) {
                    state.buttons |= NpadButton::R_STICK_DOWN;
                }
            }
            if state.buttons.contains(NpadButton::L_STICK) {
                state.buttons |= NpadButton::R_STICK;
            }
            if state.buttons.contains(NpadButton::L) {
                state.buttons |= NpadButton::SL_RIGHT;
            }
            if state.buttons.contains(NpadButton::R) {
                state.buttons |= NpadButton::SR_RIGHT;
            }
        } else if auto_adapted && style == NpadStyleTag::JOY_LEFT {
            if state.buttons.contains(NpadButton::L) {
                state.buttons |= NpadButton::SL_LEFT;
            }
            if state.buttons.contains(NpadButton::R) {
                state.buttons |= NpadButton::SR_LEFT;
            }
            if horizontal {
                let orig = state.buttons;
                state.buttons.remove(
                    NpadButton::A
                        | NpadButton::B
                        | NpadButton::X
                        | NpadButton::Y
                        | NpadButton::L_STICK_LEFT
                        | NpadButton::L_STICK_UP
                        | NpadButton::L_STICK_RIGHT
                        | NpadButton::L_STICK_DOWN,
                );
                let lx = state.analog_stick_l.x;
                let ly = state.analog_stick_l.y;
                state.analog_stick_l.x = ly;
                state.analog_stick_l.y = lx.saturating_neg();
                if orig.contains(NpadButton::L_STICK_UP) {
                    state.buttons |= NpadButton::L_STICK_RIGHT;
                }
                if orig.contains(NpadButton::L_STICK_RIGHT) {
                    state.buttons |= NpadButton::L_STICK_DOWN;
                }
                if orig.contains(NpadButton::L_STICK_DOWN) {
                    state.buttons |= NpadButton::L_STICK_LEFT;
                }
                if orig.contains(NpadButton::L_STICK_LEFT) {
                    state.buttons |= NpadButton::L_STICK_UP;
                }
                if orig.contains(NpadButton::A) {
                    state.buttons |= NpadButton::DPAD_DOWN;
                }
                if orig.contains(NpadButton::B) {
                    state.buttons |= NpadButton::DPAD_LEFT;
                }
                if orig.contains(NpadButton::X) {
                    state.buttons |= NpadButton::DPAD_RIGHT;
                }
                if orig.contains(NpadButton::Y) {
                    state.buttons |= NpadButton::DPAD_UP;
                }
            }
        }

        state.attributes = NpadAttribute::IS_CONNECTED | extra;

        Self::write_entry(Self::common_ring(npad), state);
        if !style.contains(NpadStyleTag::SYSTEM_EXT) {
            Self::write_entry(&mut npad.system_ext, state);
        }
        // Every ring other than the active style's gets an empty entry.
        let active = Self::ring_index(style);
        for i in 0..6 {
            if Some(i) != active {
                Self::write_entry(
                    Self::ring_at(npad, i),
                    super::npad::NpadCommonState::default(),
                );
            }
        }
    }

    /// Ring index for the six unused-update candidates (C# passes `FullKey`,
    /// `Handheld`, `JoyDual`, `JoyLeft`, `JoyRight`, `Palma` to
    /// `UpdateUnusedInputIfNotEqual`).
    fn ring_index(style: NpadStyleTag) -> Option<usize> {
        [
            NpadStyleTag::FULL_KEY,
            NpadStyleTag::HANDHELD,
            NpadStyleTag::JOY_DUAL,
            NpadStyleTag::JOY_LEFT,
            NpadStyleTag::JOY_RIGHT,
            NpadStyleTag::PALMA,
        ]
        .into_iter()
        .position(|s| s == style)
    }

    const fn ring_at(
        npad: &mut NpadInternalState,
        index: usize,
    ) -> &mut RingLifo<super::npad::NpadCommonState> {
        match index {
            0 => &mut npad.full_key,
            1 => &mut npad.handheld,
            2 => &mut npad.joy_dual,
            3 => &mut npad.joy_left,
            4 => &mut npad.joy_right,
            _ => &mut npad.palma,
        }
    }

    const fn six_ring_at(
        npad: &mut NpadInternalState,
        index: usize,
    ) -> &mut RingLifo<SixAxisSensorState> {
        match index {
            0 => &mut npad.full_key_six_axis,
            1 => &mut npad.handheld_six_axis,
            2 => &mut npad.joy_dual_six_axis,
            3 => &mut npad.joy_left_six_axis,
            _ => &mut npad.joy_right_six_axis,
        }
    }

    /// Six-axis ring index for the active style (C# `GetSixAxisSensorLifo`,
    /// left-pair variant) within [`Self::six_ring_at`]'s order.
    fn six_ring_index(style: NpadStyleTag) -> Option<usize> {
        [
            NpadStyleTag::FULL_KEY,
            NpadStyleTag::HANDHELD,
            NpadStyleTag::JOY_DUAL,
            NpadStyleTag::JOY_LEFT,
            NpadStyleTag::JOY_RIGHT,
        ]
        .into_iter()
        .position(|s| s == style)
    }

    /// C# `SetSixAxisState` (+ the dual-right handling) for a connected pad:
    /// writes live motion (or physically valid rest gravity `(0, 0, -1)` +
    /// orthonormal identity orientation) flagged `IsConnected` into the style's
    /// ring, empty entries into the other five, and the dual-right ring served
    /// either way.
    fn update_six_axis(npad: &mut NpadInternalState, motion: Option<MotionInput>) {
        let Some(active) = Self::six_ring_index(npad.style_set) else {
            return;
        };
        let connected = motion.map_or_else(
            || {
                let rest = MotionInput::default();
                SixAxisSensorState {
                    delta_time: 5_000, // 200 Hz HID tick step in microseconds
                    sampling_number: 0,
                    acceleration: rest.acceleration,
                    angular_velocity: rest.angular_velocity,
                    angle: rest.angle,
                    direction: rest.direction,
                    attributes: SixAxisSensorAttribute::IS_CONNECTED,
                }
            },
            |m| SixAxisSensorState {
                delta_time: 5_000, // 200 Hz HID tick step in microseconds
                sampling_number: 0,
                acceleration: m.acceleration,
                angular_velocity: m.angular_velocity,
                angle: m.angle,
                direction: m.direction,
                attributes: SixAxisSensorAttribute::IS_CONNECTED,
            },
        );
        Self::write_six_entry(Self::six_ring_at(npad, active), connected);
        for i in 0..5 {
            if i != active {
                Self::write_six_entry(Self::six_ring_at(npad, i), SixAxisSensorState::default());
            }
        }
        Self::write_six_entry(&mut npad.joy_dual_right_six_axis, connected);
    }

    /// C# `UpdateDisconnectedInput`: empty (unconnected) entries into the six
    /// primary rings each tick.
    fn update_disconnected_input(npad: &mut NpadInternalState) {
        for i in 0..6 {
            Self::write_entry(
                Self::ring_at(npad, i),
                super::npad::NpadCommonState::default(),
            );
        }
    }

    /// C# `UpdateDisconnectedInputSixAxis`: entries into all six six-axis
    /// rings — flagged `IsConnected` (the C# quirk) — each tick.
    fn update_disconnected_six_axis(npad: &mut NpadInternalState) {
        let state = SixAxisSensorState {
            attributes: SixAxisSensorAttribute::IS_CONNECTED,
            ..SixAxisSensorState::default()
        };
        for i in 0..5 {
            Self::write_six_entry(Self::six_ring_at(npad, i), state);
        }
        Self::write_six_entry(&mut npad.joy_dual_right_six_axis, state);
    }
}

#[cfg(test)]
mod tests {
    use super::super::mapping::GamepadInput;
    use super::super::npad::{DeviceType, NpadAttribute, NpadSystemProperties};
    use super::super::shared_memory::{HidSharedMemory, NpadStyleTag};
    use super::{NpadDevices, controller_type, npad_id_to_index};

    /// The default config connects Player1's `ProController` on the first update
    /// (C# `Remap`/`SetupNpad`) and signals its style-set event; the sample
    /// carries `IsConnected | IsWired`.
    #[test]
    fn configured_pro_controller_connects_on_update() {
        let mut devices = NpadDevices::new();
        let mut shared = HidSharedMemory::new();
        devices.configure(0, controller_type::PRO_CONTROLLER);
        let event = devices.style_set_update_event(0);
        assert!(!event.is_signaled(), "no connect yet");

        devices.update(&mut shared, &[(0, GamepadInput::default())]);

        let npad = &shared.npads[0];
        assert_eq!(npad.style_set, NpadStyleTag::FULL_KEY);
        assert_eq!(npad.device_type, DeviceType::FULL_KEY);
        assert!(
            npad.system_properties
                .contains(NpadSystemProperties::IS_ABXY_BUTTON_ORIENTED)
        );
        assert_eq!(npad.battery_level_joy_dual, 4);
        assert_eq!(npad.applet_footer_ui_type, 12);
        assert!(event.is_signaled(), "connect signalled the style-set event");

        let latest = npad.full_key.latest();
        assert!(latest.attributes.contains(NpadAttribute::IS_CONNECTED));
        assert!(latest.attributes.contains(NpadAttribute::IS_WIRED));
        assert_eq!(latest.sampling_number, 1);
        // Mirrored into SystemExt; other rings got empty entries.
        assert!(
            shared.npads[0]
                .system_ext
                .latest()
                .attributes
                .contains(NpadAttribute::IS_CONNECTED)
        );
        assert!(shared.npads[0].handheld.latest().attributes.is_empty());
        // Six-axis: the FullKey ring has a connected zero-motion sample.
        assert!(
            shared.npads[0]
                .full_key_six_axis
                .latest()
                .attributes
                .contains(super::super::npad::SixAxisSensorAttribute::IS_CONNECTED)
        );
    }

    /// A `ProController` config auto-remaps to `JoyDual` when the game supports
    /// `JoyconPair` but not `ProController` (C# `Remap`), and disconnects (with an
    /// event signal) when the game supports neither.
    #[test]
    fn remap_swaps_pro_controller_and_joycon_pair() {
        let mut devices = NpadDevices::new();
        let mut shared = HidSharedMemory::new();
        devices.configure(0, controller_type::PRO_CONTROLLER);
        devices.supported_style_sets = controller_type::JOYCON_PAIR;
        devices.update(&mut shared, &[(0, GamepadInput::default())]);
        assert_eq!(shared.npads[0].style_set, NpadStyleTag::JOY_DUAL);
        assert_eq!(
            shared.npads[0].device_type,
            DeviceType::JOY_LEFT | DeviceType::JOY_RIGHT
        );
        let latest = shared.npads[0].joy_dual.latest();
        assert!(latest.attributes.contains(NpadAttribute::IS_LEFT_CONNECTED));

        // Narrow the support to handheld only: the pad disconnects and the
        // event fires again.
        devices.supported_style_sets = controller_type::HANDHELD;
        devices.update(&mut shared, &[(0, GamepadInput::default())]);
        assert_eq!(shared.npads[0].style_set, NpadStyleTag::empty());
        assert_eq!(shared.npads[0].device_type, DeviceType::empty());
    }

    /// An unsupported player index disconnects its pad (C# `_supportedPlayers`
    /// gating), and re-supporting reconnects it.
    #[test]
    fn supported_player_gating_connects_and_disconnects() {
        let mut devices = NpadDevices::new();
        let mut shared = HidSharedMemory::new();
        devices.configure(0, controller_type::PRO_CONTROLLER);
        devices.clear_supported_players();
        devices.set_supported_player(1);
        devices.update(&mut shared, &[(0, GamepadInput::default())]);
        assert_eq!(
            shared.npads[0].style_set,
            NpadStyleTag::empty(),
            "player 0 unsupported"
        );

        devices.set_supported_player(0);
        devices.update(&mut shared, &[(0, GamepadInput::default())]);
        assert_eq!(shared.npads[0].style_set, NpadStyleTag::FULL_KEY);
    }

    /// Handheld configs land on slot 8 and evaporate while docked.
    #[test]
    fn handheld_config_uses_slot_8_and_respects_docked_mode() {
        let mut devices = NpadDevices::new();
        let mut shared = HidSharedMemory::new();
        devices.configure(0, controller_type::HANDHELD); // forced to slot 8
        devices.update(&mut shared, &[]);
        assert_eq!(
            shared.npads[8].style_set,
            NpadStyleTag::empty(),
            "docked: no handheld"
        );

        devices.docked = false;
        devices.update(&mut shared, &[]);
        assert_eq!(shared.npads[8].style_set, NpadStyleTag::HANDHELD);
        assert_eq!(
            shared.npads[8].device_type,
            DeviceType::HANDHELD_LEFT | DeviceType::HANDHELD_RIGHT
        );
    }

    /// `npad_id_to_index` follows C# `HidUtils.GetIndexFromNpadIdType`.
    #[test]
    fn npad_id_conversion() {
        assert_eq!(npad_id_to_index(0), 0);
        assert_eq!(npad_id_to_index(7), 7);
        assert_eq!(npad_id_to_index(32), 8, "handheld");
        assert_eq!(npad_id_to_index(16), 9, "unknown");
    }

    /// The 17-pass priming loop (`ActiveNpadImpl`) leaves a connected pad's
    /// ring saturated with `IsConnected` entries and chained sampling numbers.
    #[test]
    fn priming_updates_fill_the_rings() {
        let mut devices = NpadDevices::new();
        let mut shared = HidSharedMemory::new();
        devices.configure(0, controller_type::PRO_CONTROLLER);
        devices.active = true;
        for _ in 0..17 {
            devices.update_all_players_empty(&mut shared);
        }
        let ring = &shared.npads[0].full_key;
        assert_eq!(ring.count(), 16, "count saturates at MaxEntries - 1");
        assert_eq!(ring.latest().sampling_number, 17);
        assert!(
            ring.latest()
                .attributes
                .contains(NpadAttribute::IS_CONNECTED)
        );
    }

    /// Single-Joy-Con-only docked titles (e.g. `Super Mario Party`, `Pokemon: Let's Go`)
    /// auto-adapt a configured `ProController` to `JoyRight` (or `JoyLeft`) and
    /// mirror left stick & L/R shoulders onto the single Joy-Con's right stick & SL/SR.
    #[test]
    fn remap_falls_back_to_single_joycon_and_adapts_inputs() {
        use super::super::npad::NpadButton;
        let mut devices = NpadDevices::new();
        let mut shared = HidSharedMemory::new();
        devices.configure(0, controller_type::PRO_CONTROLLER);
        devices.supported_style_sets = controller_type::JOYCON_LEFT | controller_type::JOYCON_RIGHT;

        let input = GamepadInput {
            buttons: NpadButton::A | NpadButton::L | NpadButton::R,
            l_stick: super::super::mapping::JoystickPosition {
                dx: 12000,
                dy: -8000,
            },
            r_stick: super::super::mapping::JoystickPosition::default(),
        };
        devices.update(&mut shared, &[(0, input)]);

        assert_eq!(shared.npads[0].style_set, NpadStyleTag::JOY_RIGHT);
        assert_eq!(shared.npads[0].device_type, DeviceType::JOY_RIGHT);
        let latest = shared.npads[0].joy_right.latest();
        assert!(
            latest
                .attributes
                .contains(NpadAttribute::IS_RIGHT_CONNECTED)
        );
        assert_eq!(latest.analog_stick_r.x, 12000);
        assert_eq!(latest.analog_stick_r.y, -8000);
        assert!(latest.buttons.contains(NpadButton::A));
        assert!(latest.buttons.contains(NpadButton::SL_RIGHT));
        assert!(latest.buttons.contains(NpadButton::SR_RIGHT));

        // Horizontal Right Joy-Con (Super Mario Party) rotates A -> X and stick 90 deg CW.
        devices.joy_hold_type = 1;
        devices.update(&mut shared, &[(0, input)]);
        let horiz = shared.npads[0].joy_right.latest();
        assert!(horiz.buttons.contains(NpadButton::X));
        assert!(!horiz.buttons.contains(NpadButton::A));
        assert_eq!(horiz.analog_stick_r.x, 8000);
        assert_eq!(horiz.analog_stick_r.y, 12000);

        // Left-only games fall back to JOY_LEFT and mirror L/R -> SL_LEFT/SR_LEFT.
        devices.supported_style_sets = controller_type::JOYCON_LEFT;
        devices.update(&mut shared, &[(0, input)]);
        assert_eq!(shared.npads[0].style_set, NpadStyleTag::JOY_LEFT);
        let left_latest = shared.npads[0].joy_left.latest();
        assert!(left_latest.buttons.contains(NpadButton::SL_LEFT));
        assert!(left_latest.buttons.contains(NpadButton::SR_LEFT));
        assert!(left_latest.buttons.contains(NpadButton::DPAD_DOWN));
    }
}
