//! The SDL3-backed gamepad driver. Port of the role of C# `Ryujinx.Input.SDL3`.
//!
//! Mirrors the [gilrs backend](super::gilrs): SDL's gamepad subsystem lives on a
//! dedicated owner thread (it is not `Send`); the thread pumps gamepad state with
//! `update()`, maps each open gamepad to a [`GamepadStateSnapshot`], and
//! publishes the snapshots into shared state the [`GamepadDriver`] reads.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use parking_lot::Mutex;

use crate::button::{GamepadButtonInputId, MotionInputId, StickInputId};
use crate::driver::{Gamepad, GamepadDriver, GamepadFeaturesFlag};
use crate::snapshot::GamepadStateSnapshot;

/// How often the owner thread polls SDL (~250 Hz).
const POLL_INTERVAL: Duration = Duration::from_millis(4);
/// Full-scale magnitude of an SDL stick/trigger axis.
const AXIS_SCALE: f32 = 32767.0;
/// Trigger-axis value past which `ZL`/`ZR` register as pressed (half travel).
const TRIGGER_THRESHOLD: i16 = 16384;

/// A connected gamepad's cached state, published by the owner thread.
#[derive(Debug, Clone)]
struct CachedGamepad {
    id: String,
    name: String,
    features: GamepadFeaturesFlag,
    snapshot: GamepadStateSnapshot,
}

/// The shared state the owner thread publishes and the driver/gamepads read.
#[derive(Debug, Default)]
struct SharedState {
    gamepads: Vec<CachedGamepad>,
}

/// An SDL3-backed [`GamepadDriver`].
pub struct Sdl3GamepadDriver {
    state: Arc<Mutex<SharedState>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Sdl3GamepadDriver {
    /// Spawns the SDL polling thread.
    ///
    /// # Errors
    ///
    /// Returns the SDL initialisation error message if the gamepad subsystem
    /// cannot be created.
    pub fn new() -> Result<Self, String> {
        let state = Arc::new(Mutex::new(SharedState::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (result_tx, result_rx) = std::sync::mpsc::channel::<Result<(), String>>();

        let thread_state = Arc::clone(&state);
        let thread_stop = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("ryujinx-input-sdl3".to_owned())
            .spawn(move || run_owner_thread(&thread_state, &thread_stop, &result_tx))
            .map_err(|e| e.to_string())?;

        match result_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                state,
                stop,
                thread: Some(thread),
            }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(_) => Err("sdl3 owner thread exited".to_owned()),
        }
    }
}

impl Drop for Sdl3GamepadDriver {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl GamepadDriver for Sdl3GamepadDriver {
    fn driver_name(&self) -> &'static str {
        "SDL3"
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
                Arc::new(Sdl3Gamepad {
                    id: g.id.clone(),
                    name: g.name.clone(),
                    state: Arc::clone(&self.state),
                })
            })
    }
}

/// A handle to one SDL gamepad: reads its cached snapshot from the shared state.
struct Sdl3Gamepad {
    id: String,
    name: String,
    state: Arc<Mutex<SharedState>>,
}

impl Sdl3Gamepad {
    fn with_cached<T>(&self, default: T, read: impl FnOnce(&CachedGamepad) -> T) -> T {
        self.state
            .lock()
            .gamepads
            .iter()
            .find(|g| g.id == self.id)
            .map_or(default, read)
    }
}

impl Gamepad for Sdl3Gamepad {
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
        [0.0; 3]
    }

    fn set_trigger_threshold(&self, _threshold: f32) {}

    fn set_led(&self, _packed_rgb: u32) {}

    fn rumble(&self, _low_frequency: f32, _high_frequency: f32, _duration_ms: u32) {
        // Rumble through the SDL gamepad (which lives on the owner thread) is a
        // follow-up.
    }
}

/// The owner thread: inits SDL's gamepad subsystem, signals success/failure, and
/// polls open gamepads into the shared state until stopped.
fn run_owner_thread(
    state: &Arc<Mutex<SharedState>>,
    stop: &Arc<AtomicBool>,
    result_tx: &std::sync::mpsc::Sender<Result<(), String>>,
) {
    let subsystem = match sdl3::init().and_then(|sdl| sdl.gamepad()) {
        Ok(subsystem) => {
            let _ = result_tx.send(Ok(()));
            subsystem
        }
        Err(err) => {
            let _ = result_tx.send(Err(err.to_string()));
            return;
        }
    };

    let mut open: Vec<(sdl3::joystick::JoystickId, sdl3::gamepad::Gamepad)> = Vec::new();
    while !stop.load(Ordering::Acquire) {
        subsystem.update();
        let ids = subsystem.gamepads().unwrap_or_default();
        open.retain(|(id, _)| ids.contains(id));
        for id in &ids {
            if !open.iter().any(|(open_id, _)| open_id == id) {
                if let Ok(gamepad) = subsystem.open(*id) {
                    open.push((*id, gamepad));
                }
            }
        }

        let cached = open
            .iter()
            .map(|(id, gamepad)| CachedGamepad {
                id: format!("{}", id.0),
                name: gamepad.name().unwrap_or_default(),
                features: GamepadFeaturesFlag::RUMBLE,
                snapshot: snapshot_of(gamepad),
            })
            .collect();
        state.lock().gamepads = cached;
        std::thread::sleep(POLL_INTERVAL);
    }
}

/// Scales an SDL stick axis (`i16`) to `-1.0..=1.0`.
fn scale_axis(value: i16) -> f32 {
    (f32::from(value) / AXIS_SCALE).clamp(-1.0, 1.0)
}

/// Maps an SDL gamepad's current state to a [`GamepadStateSnapshot`].
fn snapshot_of(gamepad: &sdl3::gamepad::Gamepad) -> GamepadStateSnapshot {
    use GamepadButtonInputId as G;
    use sdl3::gamepad::{Axis, Button};

    let mut snapshot = GamepadStateSnapshot::default();
    let buttons = [
        (G::A, Button::East), // Nintendo layout
        (G::B, Button::South),
        (G::X, Button::North),
        (G::Y, Button::West),
        (G::LeftStick, Button::LeftStick),
        (G::RightStick, Button::RightStick),
        (G::LeftShoulder, Button::LeftShoulder),
        (G::RightShoulder, Button::RightShoulder),
        (G::DpadUp, Button::DPadUp),
        (G::DpadDown, Button::DPadDown),
        (G::DpadLeft, Button::DPadLeft),
        (G::DpadRight, Button::DPadRight),
        (G::Minus, Button::Back),
        (G::Plus, Button::Start),
        (G::Guide, Button::Guide),
    ];
    for (ours, theirs) in buttons {
        snapshot.set_pressed(ours, gamepad.button(theirs));
    }
    // ZL/ZR are analog triggers; treat them as pressed past half travel.
    snapshot.set_pressed(
        G::LeftTrigger,
        gamepad.axis(Axis::TriggerLeft) > TRIGGER_THRESHOLD,
    );
    snapshot.set_pressed(
        G::RightTrigger,
        gamepad.axis(Axis::TriggerRight) > TRIGGER_THRESHOLD,
    );

    // SDL's Y axis is positive-down; the snapshot convention is positive-up.
    snapshot.set_stick(
        StickInputId::Left,
        scale_axis(gamepad.axis(Axis::LeftX)),
        -scale_axis(gamepad.axis(Axis::LeftY)),
    );
    snapshot.set_stick(
        StickInputId::Right,
        scale_axis(gamepad.axis(Axis::RightX)),
        -scale_axis(gamepad.axis(Axis::RightY)),
    );
    snapshot
}

#[cfg(test)]
mod tests {
    use super::scale_axis;

    #[test]
    fn axis_scaling_is_normalized() {
        assert!((scale_axis(32767) - 1.0).abs() < 1e-4);
        assert!((scale_axis(-32767) + 1.0).abs() < 1e-4);
        assert!(scale_axis(0).abs() < 1e-6);
    }
}
