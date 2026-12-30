// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Tracks which input/output user attributes are actually read or written.

#![allow(
    clippy::missing_const_for_fn,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::collections::{HashMap, HashSet};

use crate::constants;
use crate::translation::attribute_consts;

/// Tracks shader attribute usage for input/output linking.
#[derive(Debug, Clone)]
pub struct AttributeUsage {
    /// Whether the next pipeline stage uses fixed-function attributes.
    pub next_uses_fixed_func_attributes: bool,
    /// Bitmask of used input user attributes (bit N = attribute N).
    pub used_input_attributes: u32,
    /// Bitmask of used output user attributes (bit N = attribute N).
    pub used_output_attributes: u32,
    /// Per-patch input attribute indices.
    pub used_input_attributes_per_patch: HashSet<i32>,
    /// Per-patch output attribute indices.
    pub used_output_attributes_per_patch: HashSet<i32>,
    /// Per-patch input attributes from the next stage.
    pub next_used_input_attributes_per_patch: HashSet<i32>,
    /// Bitmask of passthrough attributes (geometry shader).
    pub passthrough_attributes: u32,
    next_used_input_attributes: u32,
    this_used_input_attributes: u32,
    per_patch_attribute_locations: Option<HashMap<i32, i32>>,
    /// Per-component usage of next stage input attributes (128-bit: 4 bits per attr * 32 attrs).
    pub next_input_attributes_components: u128,
    /// Per-component usage of this stage input attributes.
    pub this_input_attributes_components: u128,
}

impl Default for AttributeUsage {
    fn default() -> Self {
        Self::new()
    }
}

impl AttributeUsage {
    /// Creates a new empty attribute usage tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_uses_fixed_func_attributes: false,
            used_input_attributes: 0,
            used_output_attributes: 0,
            used_input_attributes_per_patch: HashSet::new(),
            used_output_attributes_per_patch: HashSet::new(),
            next_used_input_attributes_per_patch: HashSet::new(),
            passthrough_attributes: 0,
            next_used_input_attributes: 0,
            this_used_input_attributes: 0,
            per_patch_attribute_locations: None,
            next_input_attributes_components: 0,
            this_input_attributes_components: 0,
        }
    }

    /// Marks an input user attribute component as used.
    pub fn set_input_user_attribute(&mut self, index: u32, component: u32) {
        let mask = 1u32 << index;
        self.used_input_attributes |= mask;
        self.this_used_input_attributes |= mask;
        self.this_input_attributes_components |= 1u128 << (index * 4 + component);
    }

    /// Marks an input per-patch attribute as used.
    pub fn set_input_user_attribute_per_patch(&mut self, index: i32) {
        self.used_input_attributes_per_patch.insert(index);
    }

    /// Marks an output user attribute as used.
    pub fn set_output_user_attribute(&mut self, index: u32) {
        self.used_output_attributes |= 1u32 << index;
    }

    /// Marks an output per-patch attribute as used.
    pub fn set_output_user_attribute_per_patch(&mut self, index: i32) {
        self.used_output_attributes_per_patch.insert(index);
    }

    /// Merges usage information from the next pipeline stage.
    pub fn merge_from_next_stage(
        &mut self,
        gp_passthrough: bool,
        next_uses_fixed_function_attributes: bool,
        next_stage: &mut Self,
    ) {
        self.next_input_attributes_components = next_stage.this_input_attributes_components;
        self.next_used_input_attributes_per_patch
            .clone_from(&next_stage.used_input_attributes_per_patch);
        self.next_uses_fixed_func_attributes = next_uses_fixed_function_attributes;
        self.merge_output_user_attributes(
            gp_passthrough,
            next_stage.used_input_attributes,
            &next_stage.used_input_attributes_per_patch.clone(),
        );

        if !self.used_output_attributes_per_patch.is_empty() {
            let mut locations_map = HashMap::new();
            let mut free_mask = !self.used_output_attributes;
            let mut per_patch_attrs: Vec<i32> = self
                .used_output_attributes_per_patch
                .iter()
                .copied()
                .collect();
            per_patch_attrs.sort_unstable();

            for attr in per_patch_attrs {
                let location = free_mask.trailing_zeros();
                if location == 32 {
                    break;
                }
                locations_map.insert(attr, location as i32);
                free_mask &= !(1u32 << location);
            }

            let locations = Some(locations_map);
            self.per_patch_attribute_locations.clone_from(&locations);
            next_stage.per_patch_attribute_locations = locations;
        }
    }

    fn merge_output_user_attributes(
        &mut self,
        gp_passthrough: bool,
        mask: u32,
        per_patch: &HashSet<i32>,
    ) {
        self.next_used_input_attributes = mask;

        if gp_passthrough {
            self.passthrough_attributes = mask & !self.used_output_attributes;
        } else {
            self.used_output_attributes |= mask;
            self.used_output_attributes_per_patch
                .extend(per_patch.iter().copied());
        }
    }

    /// Returns the remapped location for a per-patch attribute.
    #[must_use]
    pub fn get_per_patch_attribute_location(&self, index: i32) -> i32 {
        self.per_patch_attribute_locations
            .as_ref()
            .and_then(|m| m.get(&index).copied())
            .unwrap_or(index)
    }

    /// Checks whether an output attribute at the given byte offset is used.
    #[must_use]
    pub fn is_used_output_attribute(&self, attr: u32) -> bool {
        if self.next_uses_fixed_func_attributes
            && (attribute_consts::USER_ATTRIBUTE_BASE..attribute_consts::USER_ATTRIBUTE_END)
                .contains(&attr)
        {
            let index = (attr - attribute_consts::USER_ATTRIBUTE_BASE) >> 4;
            return (self.next_used_input_attributes & (1 << index)) != 0;
        }
        true
    }

    /// Returns the index of a free user attribute slot.
    #[must_use]
    pub fn get_free_user_attribute(&self, is_output: bool, mut index: i32) -> i32 {
        let use_mask = if is_output {
            self.next_used_input_attributes
        } else {
            self.this_used_input_attributes
        };
        let mut mask = use_mask;
        let mut bit: i32 = -1;

        while mask != u32::MAX {
            bit = (!mask).trailing_zeros() as i32;
            if bit == 32 {
                bit = -1;
                break;
            } else if index < 1 {
                break;
            }
            mask |= 1u32 << bit;
            index -= 1;
        }

        bit
    }

    /// Marks all 16 input user attributes as used.
    pub fn set_all_input_user_attributes(&mut self) {
        self.used_input_attributes |= constants::ALL_ATTRIBUTES_MASK;
        self.this_input_attributes_components |= !0u128 >> (128 - constants::MAX_ATTRIBUTES * 4);
    }

    /// Marks all 16 output user attributes as used.
    pub fn set_all_output_user_attributes(&mut self) {
        self.used_output_attributes |= constants::ALL_ATTRIBUTES_MASK;
    }
}

#[cfg(test)]
mod tests {
    use super::AttributeUsage;

    #[test]
    fn get_free_user_attribute_skips_used_slots_and_handles_empty_mask() {
        let mut usage = AttributeUsage::new();
        // When no attributes are used, slots 0, 1, 2... are all free.
        assert_eq!(usage.get_free_user_attribute(false, 0), 0);
        assert_eq!(usage.get_free_user_attribute(false, 5), 5);

        // Mark slots 0 and 2 used: free slots are 1, 3, 4, ...
        usage.set_input_user_attribute(0, 0);
        usage.set_input_user_attribute(2, 0);
        assert_eq!(usage.get_free_user_attribute(false, 0), 1);
        assert_eq!(usage.get_free_user_attribute(false, 1), 3);
        assert_eq!(usage.get_free_user_attribute(false, 2), 4);

        // Output path uses `next_used_input_attributes` merged from next stage.
        let mut prev = AttributeUsage::new();
        prev.merge_from_next_stage(false, true, &mut usage);
        assert_eq!(prev.get_free_user_attribute(true, 0), 1);
        assert_eq!(prev.get_free_user_attribute(true, 1), 3);
    }
}
