// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The audio renderer's server-side state and orchestration. Port of C#
//! `Renderer/Server`.
//!
//! This is the layer that the `audren:u` IPC service drives: it tracks the
//! renderer's revision/feature set ([`behaviour`]), and (as follow-ups) the
//! voice/mix/effect/splitter state and the command generator that builds the
//! per-frame command list from the guest's update parameters.

pub mod behaviour;
pub mod effect;
pub mod memory_pool;
pub mod mix;
pub mod splitter;
pub mod system;
pub mod voice;

pub use behaviour::BehaviourInfo;
pub use effect::EffectServerState;
pub use memory_pool::MemoryPoolState;
pub use mix::MixServerState;
pub use splitter::{DestinationLayout, SplitterContext};
pub use system::{AudioRenderSystem, UpdateError};
pub use voice::VoiceServerState;
