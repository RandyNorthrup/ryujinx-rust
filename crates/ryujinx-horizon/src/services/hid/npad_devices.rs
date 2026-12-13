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
    NpadSystemProperties, SixAxisSensorAttribute, SixAxisSensorState, applet_footer_ui_type,
    npad_color,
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
                Self::update_input(&mut shared.npads[player], input);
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

    /// C# `Remap`: docked mode removes handheld configs; `ProController` and
    /// `JoyconPair` auto-swap when the game supports only the other; anything
    /// not in the game's style/player masks disconnects.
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
    fn update_input(npad: &mut NpadInternalState, input: GamepadInput) {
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
    /// writes live motion (or neutral zero-motion) flagged `IsConnected` into
    /// the style's ring, empty entries into the other five, and the dual-right
    /// ring served either way.
    fn update_six_axis(npad: &mut NpadInternalState, motion: Option<MotionInput>) {
        let Some(active) = Self::six_ring_index(npad.style_set) else {
            return;
        };
        let connected = motion.map_or_else(
            || SixAxisSensorState {
                attributes: SixAxisSensorAttribute::IS_CONNECTED,
                ..SixAxisSensorState::default()
            },
            |m| SixAxisSensorState {
                delta_time: 16_666_667, // ~60 Hz frame step in ns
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
}
