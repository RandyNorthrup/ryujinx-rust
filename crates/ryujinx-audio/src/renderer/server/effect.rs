// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Server-side effect state. Port of the relevant parts of C#
//! `Server/Effect/BaseEffect` + `EffectContext`.
//!
//! The guest's per-update [`EffectInParameter`] is folded into this state, which
//! tracks the effect's type, target mix, processing order, and enabled flag; the
//! render path applies the matching DSP effect. The per-update reply is an
//! [`EffectOutStatus`] reporting the enabled/disabled state.

use crate::renderer::parameter::{EffectInParameter, EffectOutStatus, EffectState, EffectType};

/// The size of an effect's type-specific parameter data.
pub const SPECIFIC_DATA_SIZE: usize = 0xA0;

/// The server-side state of one effect. Mirrors the persistent fields of C#
/// `BaseEffect`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectServerState {
    /// The effect type.
    pub effect_type: EffectType,
    /// Whether the effect is enabled.
    pub is_enabled: bool,
    /// Whether the guest marked this effect newly created on the last update.
    pub is_new: bool,
    /// Whether parameters changed since the DSP instance last applied them.
    pub params_dirty: bool,
    /// The target mix id (`-1` = none).
    pub mix_id: i32,
    /// Position in the processing order.
    pub processing_order: u32,
    /// Guest address of the effect's work buffer.
    pub buffer_base: u64,
    /// Size of the effect's work buffer.
    pub buffer_size: u64,
    /// Type-specific parameter data.
    pub specific_data: [u8; SPECIFIC_DATA_SIZE],
}

impl Default for EffectServerState {
    fn default() -> Self {
        Self {
            effect_type: EffectType::Invalid,
            is_enabled: false,
            is_new: false,
            params_dirty: true,
            mix_id: -1,
            processing_order: 0,
            buffer_base: 0,
            buffer_size: 0,
            specific_data: [0; SPECIFIC_DATA_SIZE],
        }
    }
}

impl EffectServerState {
    /// Folds a guest update parameter into this effect state. Mirrors
    /// `StateUpdater.UpdateEffects`, setting `params_dirty` only when the
    /// effect is new, changed type/enabled state, or updated its specific data.
    pub fn update(&mut self, parameter: &EffectInParameter) {
        let changed = parameter.is_new
            || self.effect_type != parameter.effect_type
            || self.is_enabled != parameter.is_enabled
            || self.specific_data != parameter.specific_data;
        self.effect_type = parameter.effect_type;
        self.is_enabled = parameter.is_enabled;
        self.is_new = parameter.is_new;
        if changed {
            self.params_dirty = true;
        }
        self.mix_id = parameter.mix_id;
        self.processing_order = parameter.processing_order;
        self.buffer_base = parameter.buffer_base;
        self.buffer_size = parameter.buffer_size;
        self.specific_data = parameter.specific_data;
    }

    /// Whether the effect is active (a real type and enabled).
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.is_enabled && self.effect_type != EffectType::Invalid
    }

    /// The per-update reply for this effect.
    #[must_use]
    pub const fn out_status(&self) -> EffectOutStatus {
        EffectOutStatus {
            state: if self.is_enabled {
                EffectState::Enabled
            } else {
                EffectState::Disabled
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::EffectServerState;
    use crate::renderer::parameter::{EffectInParameter, EffectState, EffectType};

    #[test]
    fn update_folds_parameter_and_reports_state() {
        let mut effect = EffectServerState::default();
        assert!(!effect.is_active());
        assert_eq!(effect.out_status().state, EffectState::Disabled);

        let param = EffectInParameter {
            effect_type: EffectType::Reverb,
            is_enabled: true,
            mix_id: 2,
            processing_order: 1,
            buffer_base: 0x4000,
            buffer_size: 0x1000,
            ..EffectInParameter::default()
        };
        effect.update(&param);
        assert!(effect.is_active());
        assert_eq!(effect.effect_type, EffectType::Reverb);
        assert_eq!(effect.mix_id, 2);
        assert_eq!(effect.out_status().state, EffectState::Enabled);
    }

    #[test]
    fn disabled_or_invalid_is_not_active() {
        let mut effect = EffectServerState::default();
        let mut param = EffectInParameter {
            effect_type: EffectType::Delay,
            is_enabled: false,
            ..EffectInParameter::default()
        };
        effect.update(&param);
        assert!(!effect.is_active()); // disabled

        param.is_enabled = true;
        param.effect_type = EffectType::Invalid;
        effect.update(&param);
        assert!(!effect.is_active()); // invalid type
    }
}
