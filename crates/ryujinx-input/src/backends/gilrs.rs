// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The gilrs-backed gamepad driver (the default cross-platform input backend).
//!
//! gilrs's context is polled on a dedicated owner thread: it pumps gilrs events,
//! maps each connected pad to a [`GamepadStateSnapshot`], and publishes the
//! snapshots into shared state the [`GamepadDriver`] reads. This mirrors the
//! audio cpal backend (the library object stays on its thread; only `Send`
//! cached state crosses threads).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use parking_lot::Mutex;

use crate::button::{GamepadButtonInputId, MotionInputId, StickInputId};
use crate::driver::{Gamepad, GamepadDriver, GamepadFeaturesFlag};
use crate::snapshot::GamepadStateSnapshot;

/// How often the owner thread polls gilrs (~250 Hz).
const POLL_INTERVAL: Duration = Duration::from_millis(4);

/// A force-feedback rumble command forwarded to the gilrs owner thread.
struct RumbleCommand {
    gamepad_id: String,
    low_frequency: f32,
    high_frequency: f32,
    duration_ms: u32,
}

/// A connected gamepad's cached state, published by the owner thread.
#[derive(Debug, Clone)]
struct CachedGamepad {
    id: String,
    name: String,
    features: GamepadFeaturesFlag,
    snapshot: GamepadStateSnapshot,
}

/// The shared state the owner thread publishes and the driver/gamepads read.
#[derive(Debug)]
struct SharedState {
    gamepads: Vec<CachedGamepad>,
    trigger_threshold: f32,
}

impl Default for SharedState {
    fn default() -> Self {
        Self {
            gamepads: Vec::new(),
            trigger_threshold: 0.5,
        }
    }
}

/// A gilrs-backed [`GamepadDriver`].
pub struct GilrsGamepadDriver {
    state: Arc<Mutex<SharedState>>,
    rumble_tx: mpsc::Sender<RumbleCommand>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl GilrsGamepadDriver {
    /// Spawns the gilrs polling thread. Returns an error string if gilrs cannot
    /// initialise (e.g. no input subsystem).
    ///
    /// # Errors
    ///
    /// Returns the gilrs initialisation error message.
    pub fn new() -> Result<Self, String> {
        let state = Arc::new(Mutex::new(SharedState::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (result_tx, result_rx) = mpsc::channel::<Result<(), String>>();
        let (rumble_tx, rumble_rx) = mpsc::channel::<RumbleCommand>();

        let thread_state = Arc::clone(&state);
        let thread_stop = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("ryujinx-input-gilrs".to_owned())
            .spawn(move || run_owner_thread(&thread_state, &thread_stop, &result_tx, &rumble_rx))
            .map_err(|e| e.to_string())?;

        match result_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                state,
                rumble_tx,
                stop,
                thread: Some(thread),
            }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(_) => Err("gilrs owner thread exited".to_owned()),
        }
    }
}

impl Drop for GilrsGamepadDriver {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl GamepadDriver for GilrsGamepadDriver {
    fn driver_name(&self) -> &'static str {
        "gilrs"
    }

    fn gamepad_ids(&self) -> Vec<String> {
        self.state
            .lock()
            .gamepads
            .iter()
            .map(|g| g.id.clone())
            .collect()
    }

    fn gamepad(&self, id: &str) -> Option<Arc<dyn Gamepad>> {
        self.state
            .lock()
            .gamepads
            .iter()
            .find(|g| g.id == id)
            .map(|g| -> Arc<dyn Gamepad> {
                Arc::new(GilrsGamepad {
                    id: g.id.clone(),
                    name: g.name.clone(),
                    state: Arc::clone(&self.state),
                    rumble_tx: self.rumble_tx.clone(),
                })
            })
    }
}

/// A handle to one gilrs gamepad: reads its cached snapshot from the shared state.
struct GilrsGamepad {
    id: String,
    name: String,
    state: Arc<Mutex<SharedState>>,
    rumble_tx: mpsc::Sender<RumbleCommand>,
}

impl GilrsGamepad {
    /// Runs `read` against this gamepad's current cached entry, if connected.
    fn with_cached<T>(&self, default: T, read: impl FnOnce(&CachedGamepad) -> T) -> T {
        self.state
            .lock()
            .gamepads
            .iter()
            .find(|g| g.id == self.id)
            .map_or(default, read)
    }
}

impl Gamepad for GilrsGamepad {
    fn id(&self) -> &str {
        &self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn is_connected(&self) -> bool {
        self.with_cached(false, |_| true)
    }

    fn features(&self) -> GamepadFeaturesFlag {
        self.with_cached(GamepadFeaturesFlag::empty(), |g| g.features)
    }

    fn is_pressed(&self, button: GamepadButtonInputId) -> bool {
        self.with_cached(false, |g| g.snapshot.is_pressed(button))
    }

    fn stick(&self, stick: StickInputId) -> (f32, f32) {
        self.with_cached((0.0, 0.0), |g| g.snapshot.stick(stick))
    }

    fn motion(&self, _source: MotionInputId) -> [f32; 3] {
        [0.0; 3] // gilrs does not expose motion data
    }

    fn set_trigger_threshold(&self, threshold: f32) {
        self.state.lock().trigger_threshold = threshold.clamp(0.0, 1.0);
    }

    fn set_led(&self, _packed_rgb: u32) {}

    fn rumble(&self, low_frequency: f32, high_frequency: f32, duration_ms: u32) {
        let _ = self.rumble_tx.send(RumbleCommand {
            gamepad_id: self.id.clone(),
            low_frequency: low_frequency.clamp(0.0, 1.0),
            high_frequency: high_frequency.clamp(0.0, 1.0),
            duration_ms,
        });
    }
}

/// Apply one force-feedback rumble command on the gilrs owner thread.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn apply_rumble(
    gilrs: &mut gilrs::Gilrs,
    active_effects: &mut HashMap<gilrs::GamepadId, gilrs::ff::Effect>,
    cmd: &RumbleCommand,
) {
    use gilrs::ff::{BaseEffect, BaseEffectType, EffectBuilder, Replay, Ticks};

    let target_id = gilrs
        .gamepads()
        .find(|(id, pad)| {
            format!("{}", usize::from(*id)) == cmd.gamepad_id && pad.is_ff_supported()
        })
        .map(|(id, _)| id);
    let Some(gid) = target_id else {
        return;
    };

    if cmd.duration_ms == 0 || (cmd.low_frequency <= 0.0 && cmd.high_frequency <= 0.0) {
        if let Some(prev) = active_effects.remove(&gid) {
            let _ = prev.stop();
        }
        return;
    }

    let dur = Ticks::from_ms(cmd.duration_ms.min(5000));
    let strong = (cmd.low_frequency * f32::from(u16::MAX)) as u16;
    let weak = (cmd.high_frequency * f32::from(u16::MAX)) as u16;
    let scheduling = Replay {
        play_for: dur,
        ..Replay::default()
    };
    let mut builder = EffectBuilder::new();
    if strong > 0 {
        builder.add_effect(BaseEffect {
            kind: BaseEffectType::Strong { magnitude: strong },
            scheduling,
            ..BaseEffect::default()
        });
    }
    if weak > 0 {
        builder.add_effect(BaseEffect {
            kind: BaseEffectType::Weak { magnitude: weak },
            scheduling,
            ..BaseEffect::default()
        });
    }
    if let Ok(effect) = builder.gamepads(&[gid]).finish(gilrs) {
        if effect.play().is_ok() {
            active_effects.insert(gid, effect);
        }
    }
}

/// The owner thread: creates the gilrs context, signals init success/failure, and
/// polls it into the shared state until stopped.
fn run_owner_thread(
    state: &Arc<Mutex<SharedState>>,
    stop: &Arc<AtomicBool>,
    result_tx: &mpsc::Sender<Result<(), String>>,
    rumble_rx: &mpsc::Receiver<RumbleCommand>,
) {
    let mut gilrs = match gilrs::Gilrs::new() {
        Ok(gilrs) => {
            let _ = result_tx.send(Ok(()));
            gilrs
        }
        Err(err) => {
            let _ = result_tx.send(Err(err.to_string()));
            return;
        }
    };

    let mut active_effects: HashMap<gilrs::GamepadId, gilrs::ff::Effect> = HashMap::new();

    while !stop.load(Ordering::Acquire) {
        while gilrs.next_event().is_some() {} // drain the event queue (updates state)
        while let Ok(cmd) = rumble_rx.try_recv() {
            apply_rumble(&mut gilrs, &mut active_effects, &cmd);
        }
        let trigger_threshold = state.lock().trigger_threshold;
        let mut cached = Vec::new();
        for (id, gamepad) in gilrs.gamepads() {
            let mut features = GamepadFeaturesFlag::empty();
            if gamepad.is_ff_supported() {
                features |= GamepadFeaturesFlag::RUMBLE;
            }
            cached.push(CachedGamepad {
                id: format!("{}", usize::from(id)),
                name: gamepad.name().to_owned(),
                features,
                snapshot: snapshot_of(&gamepad, trigger_threshold),
            });
        }
        state.lock().gamepads = cached;
        std::thread::sleep(POLL_INTERVAL);
    }
}

/// Maps a gilrs gamepad's current state to a [`GamepadStateSnapshot`].
fn snapshot_of(gamepad: &gilrs::Gamepad<'_>, trigger_threshold: f32) -> GamepadStateSnapshot {
    use GamepadButtonInputId as G;
    use gilrs::{Axis, Button};

    let mut snapshot = GamepadStateSnapshot::default();
    let buttons = [
        (G::A, Button::East), // Nintendo layout: A is the right (east) button
        (G::B, Button::South),
        (G::X, Button::North),
        (G::Y, Button::West),
        (G::LeftStick, Button::LeftThumb),
        (G::RightStick, Button::RightThumb),
        (G::LeftShoulder, Button::LeftTrigger),
        (G::RightShoulder, Button::RightTrigger),
        (G::DpadUp, Button::DPadUp),
        (G::DpadDown, Button::DPadDown),
        (G::DpadLeft, Button::DPadLeft),
        (G::DpadRight, Button::DPadRight),
        (G::Minus, Button::Select),
        (G::Plus, Button::Start),
        (G::Guide, Button::Mode),
    ];
    for (ours, theirs) in buttons {
        snapshot.set_pressed(ours, gamepad.is_pressed(theirs));
    }
    let lt_pressed = gamepad.is_pressed(Button::LeftTrigger2)
        || gamepad
            .button_data(Button::LeftTrigger2)
            .is_some_and(|d| d.value() >= trigger_threshold);
    let rt_pressed = gamepad.is_pressed(Button::RightTrigger2)
        || gamepad
            .button_data(Button::RightTrigger2)
            .is_some_and(|d| d.value() >= trigger_threshold);
    snapshot.set_pressed(G::LeftTrigger, lt_pressed);
    snapshot.set_pressed(G::RightTrigger, rt_pressed);

    snapshot.set_stick(
        StickInputId::Left,
        gamepad.value(Axis::LeftStickX),
        gamepad.value(Axis::LeftStickY),
    );
    snapshot.set_stick(
        StickInputId::Right,
        gamepad.value(Axis::RightStickX),
        gamepad.value(Axis::RightStickY),
    );
    snapshot
}

#[cfg(test)]
mod tests {
    use super::GilrsGamepadDriver;
    use crate::driver::GamepadDriver;

    #[test]
    fn driver_constructs_or_reports_no_subsystem() {
        // On headless CI gilrs may fail to init; either way the API is exercised
        // (a successful driver reports its name and an enumerable -- possibly
        // empty -- gamepad list).
        if let Ok(driver) = GilrsGamepadDriver::new() {
            assert_eq!(driver.driver_name(), "gilrs");
            let _ = driver.gamepad_ids();
        }
    }
}
