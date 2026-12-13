//! Backend threading mode.

use serde::{Deserialize, Serialize};

/// GPU backend threading mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BackendThreading {
    /// Let the emulator choose.
    #[default]
    Auto,
    /// Disable threaded backend.
    Off,
    /// Force threaded backend.
    On,
}
