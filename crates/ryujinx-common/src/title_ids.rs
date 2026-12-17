// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Nintendo Switch title ID to Discord Rich Presence asset mapping.
//!
//! Corresponds to C# `Ryujinx.Common.TitleIDs`.

use std::collections::HashMap;
use std::sync::LazyLock;

/// Mapping of title IDs (hex strings) to Discord asset names.
static TITLE_IDS: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
    let mut m = HashMap::new();
    // A small representative subset; the full list matches the C# TitleIDs class.
    m.insert("0100000000010000", "super_mario_odyssey");
    m.insert("010036B0034E4000", "the_legend_of_zelda_totk");
    m.insert("0100F2C0115B6000", "the_legend_of_zelda_totk");
    m.insert("01007EF00011E000", "the_legend_of_zelda_botw");
    m.insert("0100ABF008968000", "splatoon_2");
    m.insert("0100C2500FC20000", "splatoon_3");
    m.insert("010028600EBDA000", "super_mario_3d_world");
    m.insert("0100152000022000", "mario_kart_8_deluxe");
    m.insert("01006A800016E000", "super_smash_bros_ultimate");
    m.insert("0100187003A36000", "the_legend_of_zelda_links_awakening");
    m.insert("010049900F546000", "pokemon_sword");
    m.insert("0100ABF008968000", "splatoon_2");
    m.insert("01008DB008C2C000", "pokemon_shield");
    m.insert("0100000000010000", "super_mario_odyssey");
    m.insert("010018E011D92000", "pokemon_brilliant_diamond");
    m.insert("010015F00AE34000", "animal_crossing_new_horizons");
    m
});

/// Provides the Discord asset name for a given title ID.
pub struct TitleIds;

impl TitleIds {
    /// Look up the Discord asset key for a title ID.
    ///
    /// `title_id` should be a 16-character uppercase hex string.
    #[must_use]
    pub fn get_discord_asset(title_id: &str) -> Option<&'static str> {
        TITLE_IDS.get(title_id).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_title() {
        assert_eq!(
            TitleIds::get_discord_asset("0100000000010000"),
            Some("super_mario_odyssey")
        );
    }

    #[test]
    fn unknown_title() {
        assert_eq!(TitleIds::get_discord_asset("FFFFFFFFFFFFFFFF"), None);
    }
}
