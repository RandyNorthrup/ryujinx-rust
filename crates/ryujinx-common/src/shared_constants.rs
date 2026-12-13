//! Shared constants for the Ryujinx emulator.
//!
//! Contains well-known URLs, ports, and other application-wide constants
//! that do not belong to any specific subsystem.

/// Application-wide constants.
pub struct SharedConstants;

impl SharedConstants {
    /// Default LAN play relay host.
    pub const DEFAULT_LAN_PLAY_HOST: &str = "ldn.ryujinx.app";

    /// LAN play relay port.
    pub const LAN_PLAY_PORT: i16 = 30456;

    /// Default LAN play web host (same as relay host).
    pub const DEFAULT_LAN_PLAY_WEB_HOST: &str = Self::DEFAULT_LAN_PLAY_HOST;

    /// URL for Amiibo NFC tag data.
    pub const AMIIBO_TAGS_URL: &str =
        "https://raw.githubusercontent.com/Ryubing/Nfc/refs/heads/main/tags.json";

    /// FAQ & Troubleshooting wiki page.
    pub const FAQ_WIKI_URL: &str =
        "https://git.ryujinx.app/ryubing/ryujinx/-/wikis/FAQ-&-Troubleshooting";

    /// Setup & Configuration Guide wiki page.
    pub const SETUP_GUIDE_WIKI_URL: &str =
        "https://git.ryujinx.app/ryubing/ryujinx/-/wikis/Setup-&-Configuration-Guide";

    /// Multiplayer (LDN) guide wiki page.
    pub const MULTIPLAYER_WIKI_URL: &str =
        "https://git.ryujinx.app/ryubing/ryujinx/-/wikis/Multiplayer-(LDN-Local-Wireless)-Guide";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lan_play_port_is_positive() {
        const { assert!(SharedConstants::LAN_PLAY_PORT > 0) };
    }

    #[test]
    fn urls_are_not_empty() {
        assert!(!SharedConstants::AMIIBO_TAGS_URL.is_empty());
        assert!(!SharedConstants::FAQ_WIKI_URL.is_empty());
        assert!(!SharedConstants::SETUP_GUIDE_WIKI_URL.is_empty());
        assert!(!SharedConstants::MULTIPLAYER_WIKI_URL.is_empty());
    }
}
