// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The software-keyboard applet. Port of C#
//! `Ryujinx.HLE.HOS.Applets.SoftwareKeyboard.SoftwareKeyboardApplet`.
//!
//! The system launches this applet to enter text. With no on-screen keyboard the
//! host supplies the typed text ([`crate::applets::AppletContext::keyboard_text`]),
//! defaulting to `"Ryujinx"` -- upstream's no-UI fallback.
//!
//! Two modes are supported:
//! - **Foreground** (non-inline): parses the `SoftwareKeyboardConfig`, applies the
//!   min/max length rules, encodes the text (UTF-16 or UTF-8) and pushes the
//!   standard response buffer (plus the interactive validation buffer when the
//!   config sets `CheckText`).
//! - **Inline** (background): runs a request/response protocol over the
//!   interactive channel (`on_interactive_data`). It answers `Calc` requests with
//!   `FinishedInitialize` / `DecidedEnter` (auto-confirming the host text when the
//!   keyboard is asked to show, since there is no live input) and completes on an
//!   explicit `Finalize`. The on-surface `SoftwareKeyboardRenderer` (the
//!   keyboard's graphics) is not part of this; the host supplies the text.

use super::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
use super::session::AppletSession;

/// The default text returned when the host supplies none (upstream's no-UI
/// fallback).
const DEFAULT_INPUT_TEXT: &str = "Ryujinx";

/// Size of `SoftwareKeyboardInitialize`; a config of exactly this size selects
/// background (inline) mode.
const INITIALIZE_SIZE: usize = 8;

/// The standard (non-interactive) response buffer size.
const STANDARD_BUFFER_SIZE: usize = 0x7D8;
/// The interactive (text-check) response buffer size.
const INTERACTIVE_BUFFER_SIZE: usize = 0x7D4;

/// Default `StringLengthMax` when the config leaves it unset (`0`).
const DEFAULT_STRING_LENGTH_MAX: usize = 100;

/// Response result code: the user accepted the entered text.
const RESULT_ACCEPT: u32 = 0;

// Field byte offsets within `SoftwareKeyboardConfig` (sequential layout, UTF-16
// `ByValTStr` strings). Only the fields the foreground path needs are read.
const OFF_STRING_LENGTH_MAX: usize = 940;
const OFF_STRING_LENGTH_MIN: usize = 944;
const OFF_USE_UTF8: usize = 957;
const OFF_CHECK_TEXT: usize = 976;

/// The text encoding the keyboard returns.
#[derive(Clone, Copy)]
enum Encoding {
    /// UTF-16 little-endian (the default).
    Utf16,
    /// UTF-8 (when the config sets `UseUtf8`).
    Utf8,
}

impl Encoding {
    fn encode(self, text: &str) -> Vec<u8> {
        match self {
            Self::Utf16 => text.encode_utf16().flat_map(u16::to_le_bytes).collect(),
            Self::Utf8 => text.as_bytes().to_vec(),
        }
    }
}

/// The fields of `SoftwareKeyboardConfig` the foreground path reads.
struct ForegroundConfig {
    string_length_min: usize,
    string_length_max: usize,
    use_utf8: bool,
    check_text: bool,
}

fn read_i32(bytes: &[u8], offset: usize) -> i32 {
    bytes
        .get(offset..offset + 4)
        .map_or(0, |b| i32::from_le_bytes(b.try_into().expect("4 bytes")))
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    bytes
        .get(offset..offset + 4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    bytes
        .get(offset..offset + 8)
        .map_or(0, |b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
}

/// Inline-mode keyboard state, sent at the head of every inline response. Port of
/// C# `SoftwareKeyboard.InlineKeyboardState`; the headless path only enters these
/// three of the five states (the transient `Appearing` = 2 and `Disappearing` = 4
/// are not used without an on-screen keyboard).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum InlineKeyboardState {
    Uninitialized = 0,
    Initialized = 1,
    Shown = 3,
}

/// Inline-mode request codes (the first `u32` of an interactive request). Port of
/// C# `SoftwareKeyboard.InlineKeyboardRequest`.
mod request {
    /// Finalize the keyboard applet.
    pub const FINALIZE: u32 = 0x4;
    /// Set user words for text prediction.
    pub const SET_USER_WORD_INFO: u32 = 0x6;
    /// Configure the keyboard and put it in a processing state.
    pub const CALC: u32 = 0xA;
}

/// `KeyboardCalcFlags` bits used by the inline path.
mod calc_flags {
    /// Initialize the keyboard.
    pub const INITIALIZE: u64 = 0x1;
    /// Switch the communicated strings to UTF-8.
    pub const SET_UTF8_MODE: u64 = 0x20;
    /// Show the keyboard (`Appear | AppearTrigger`; `SetInputText` `0x8` is intentionally
    /// excluded so startup pre-fill does not prematurely submit text).
    pub const MUST_SHOW: u64 = 0x4 | 0x1_0000;
}

/// Builders for the inline-mode responses pushed on the interactive channel. Port
/// of C# `SoftwareKeyboard.InlineResponses`.
mod inline {
    use super::{Encoding, InlineKeyboardState, utf16_len};

    /// Max UTF-16 string-field size in a `ChangedString`/`DecidedEnter` response.
    const MAX_STR_LEN_UTF16: usize = 0x3EC;
    /// Max UTF-8 string-field size.
    const MAX_STR_LEN_UTF8: usize = 0x7D4;

    /// Inline response codes.
    const RES_FINISHED_INITIALIZE: u32 = 0x0;
    const RES_DEFAULT: u32 = 0x1;
    const RES_DECIDED_ENTER: u32 = 0x5;
    const RES_DECIDED_ENTER_UTF8: u32 = 0x9;
    const RES_RELEASED_USER_WORD_INFO: u32 = 0xB;

    /// The 8-byte response header: `[u32 state][u32 response_code]`.
    fn header(state: InlineKeyboardState, response_code: u32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8);
        bytes.extend_from_slice(&(state as u32).to_le_bytes());
        bytes.extend_from_slice(&response_code.to_le_bytes());
        bytes
    }

    /// `FinishedInitialize` -- the keyboard finished an `Initialize` calc.
    pub fn finished_initialize(state: InlineKeyboardState) -> Vec<u8> {
        let mut bytes = header(state, RES_FINISHED_INITIALIZE);
        bytes.push(1); // data, ignored by the program
        bytes
    }

    /// `Default` -- acknowledge a request with no further data.
    pub fn default(state: InlineKeyboardState) -> Vec<u8> {
        header(state, RES_DEFAULT)
    }

    /// `ReleasedUserWordInfo` -- the previously-set user words were released.
    pub fn released_user_word_info(state: InlineKeyboardState) -> Vec<u8> {
        header(state, RES_RELEASED_USER_WORD_INFO)
    }

    /// `DecidedEnter` -- the user confirmed `text` (UTF-16 or UTF-8): the header,
    /// the encoded text padded to the fixed field size, then the UTF-16 length.
    pub fn decided_enter(text: &str, state: InlineKeyboardState, encoding: Encoding) -> Vec<u8> {
        let (response_code, max_size) = match encoding {
            Encoding::Utf16 => (RES_DECIDED_ENTER, MAX_STR_LEN_UTF16),
            Encoding::Utf8 => (RES_DECIDED_ENTER_UTF8, MAX_STR_LEN_UTF8),
        };
        let mut buffer = header(state, response_code);
        buffer.resize(8 + max_size + 4, 0);

        let body = encoding.encode(text);
        let copy_len = body.len().min(max_size);
        buffer[8..8 + copy_len].copy_from_slice(&body[..copy_len]);

        let length = u32::try_from(utf16_len(text)).unwrap_or(0);
        buffer[8 + max_size..8 + max_size + 4].copy_from_slice(&length.to_le_bytes());
        buffer
    }
}

impl ForegroundConfig {
    fn parse(bytes: &[u8]) -> Self {
        let string_length_min =
            usize::try_from(read_i32(bytes, OFF_STRING_LENGTH_MIN)).unwrap_or(0);
        let raw_max = read_i32(bytes, OFF_STRING_LENGTH_MAX);
        // A max of 0 means "unset"; fall back to the default length.
        let string_length_max = if raw_max == 0 {
            DEFAULT_STRING_LENGTH_MAX
        } else {
            usize::try_from(raw_max).unwrap_or(DEFAULT_STRING_LENGTH_MAX)
        };
        Self {
            string_length_min,
            string_length_max,
            use_utf8: bytes.get(OFF_USE_UTF8).copied().unwrap_or(0) != 0,
            check_text: bytes.get(OFF_CHECK_TEXT).copied().unwrap_or(0) != 0,
        }
    }
}

/// The number of UTF-16 code units in `text` (matching C# `string.Length`).
fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

/// Truncates `text` to at most `max` UTF-16 code units.
fn truncate_utf16(text: &str, max: usize) -> String {
    let units: Vec<u16> = text.encode_utf16().take(max).collect();
    String::from_utf16_lossy(&units)
}

/// The software-keyboard applet (foreground and inline modes).
pub struct SoftwareKeyboardApplet {
    state_changed: AppletStateChangedEvent,
    text: Option<String>,
    /// Inline-mode background state; tracked across interactive requests.
    inline_state: InlineKeyboardState,
    /// Inline-mode string encoding (set by an inline `Calc` `SetUtf8Mode` flag).
    inline_encoding: Encoding,
    /// Pending foreground text awaiting `TextCheckResult` on the interactive channel.
    pending_check_text: Option<(String, Encoding)>,
}

impl SoftwareKeyboardApplet {
    /// Creates a keyboard applet that returns `text` (or the default `"Ryujinx"`
    /// when `None`) and signals `state_changed` when it completes.
    #[must_use]
    pub const fn new(state_changed: AppletStateChangedEvent, text: Option<String>) -> Self {
        Self {
            state_changed,
            text,
            inline_state: InlineKeyboardState::Uninitialized,
            inline_encoding: Encoding::Utf16,
            pending_check_text: None,
        }
    }

    /// The text the keyboard returns: the host-supplied text, or the default.
    fn entered_text(&self) -> String {
        self.text
            .clone()
            .unwrap_or_else(|| DEFAULT_INPUT_TEXT.to_owned())
    }

    /// Handles an inline-mode `Calc` request, pushing the matching responses.
    fn handle_calc(&mut self, data: &[u8], interactive: &AppletSession) {
        // In the interactive buffer the Calc struct follows the 4-byte request
        // code, so its `Flags` (offset 8 in the struct) sit at buffer offset 12.
        let flags = read_u64(data, 12);

        if flags & calc_flags::INITIALIZE != 0 {
            interactive.push(inline::finished_initialize(self.inline_state));
            self.inline_state = InlineKeyboardState::Initialized;
        }
        if flags & calc_flags::SET_UTF8_MODE != 0 {
            self.inline_encoding = Encoding::Utf8;
        }
        if flags & calc_flags::MUST_SHOW != 0 {
            // With no on-screen keyboard, confirm the host text immediately.
            self.inline_state = InlineKeyboardState::Shown;
            interactive.push(inline::decided_enter(
                &self.entered_text(),
                self.inline_state,
                self.inline_encoding,
            ));
        }
        interactive.push(inline::default(self.inline_state));
    }

    /// Shapes the host text to the configured length range.
    fn resolve_text(&self, config: &ForegroundConfig) -> String {
        let mut text = self.entered_text();

        // Repeat the text until it meets the minimum length (matching the C#
        // `String.Join(" ", text, text)` doubling).
        while utf16_len(&text) < config.string_length_min {
            text = format!("{text} {text}");
        }
        if utf16_len(&text) > config.string_length_max {
            text = truncate_utf16(&text, config.string_length_max);
        }
        text
    }
}

/// Builds a response buffer: the standard buffer is `[u32 result][text]`, the
/// interactive (text-check) buffer is `[u64 text_len + 8][text]`. Both are
/// zero-padded to their fixed size.
fn build_response(text: &str, encoding: Encoding, interactive: bool) -> Vec<u8> {
    let size = if interactive {
        INTERACTIVE_BUFFER_SIZE
    } else {
        STANDARD_BUFFER_SIZE
    };
    let body = encoding.encode(text);
    let mut buffer = vec![0u8; size];

    let offset = if interactive {
        // The length field is inclusive of its own 64 bits.
        let length = (body.len() as u64).saturating_add(8);
        buffer[0..8].copy_from_slice(&length.to_le_bytes());
        8
    } else {
        buffer[0..4].copy_from_slice(&RESULT_ACCEPT.to_le_bytes());
        4
    };

    let copy_len = body.len().min(size - offset);
    buffer[offset..offset + copy_len].copy_from_slice(&body[..copy_len]);
    buffer
}

impl IApplet for SoftwareKeyboardApplet {
    fn start(&mut self, normal: &AppletSession, interactive: &AppletSession) -> u32 {
        let _launch_params = normal.pop();
        let config_bytes = normal.pop().unwrap_or_default();
        // The foreground path also receives a work-buffer (transfer memory) for
        // the initial text; the host-supplied text takes precedence, so it is
        // popped and ignored.
        let _work_buffer = normal.pop();

        if config_bytes.len() == INITIALIZE_SIZE {
            // Background (inline) mode: the keyboard runs in the background,
            // driven by interactive `Calc` requests (see `on_interactive_data`).
            // It completes only on an explicit `Finalize`, so do not signal here.
            self.inline_state = InlineKeyboardState::Uninitialized;
            return RESULT_SUCCESS;
        }

        let config = ForegroundConfig::parse(&config_bytes);
        let encoding = if config.use_utf8 {
            Encoding::Utf8
        } else {
            Encoding::Utf16
        };
        let text = self.resolve_text(&config);

        if config.check_text {
            // Submit the candidate text on the interactive channel and wait for
            // the application's `TextCheckResult` callback in `on_interactive_data`.
            self.pending_check_text = Some((text.clone(), encoding));
            interactive.push(build_response(&text, encoding, true));
            return RESULT_SUCCESS;
        }
        normal.push(build_response(&text, encoding, false));
        self.state_changed.signal();
        RESULT_SUCCESS
    }

    fn on_interactive_data(&mut self, normal: &AppletSession, interactive: &AppletSession) {
        let Some(data) = interactive.pop() else {
            return;
        };
        if let Some((text, encoding)) = self.pending_check_text.take() {
            // Foreground `TextCheckResult`: 0 = Success -> Accept; otherwise Cancel
            // so games with custom validators never hang waiting for re-entry.
            let check_result = read_u32(&data, 0);
            let mut resp = build_response(&text, encoding, false);
            if check_result != 0 {
                resp[0..4].copy_from_slice(&1u32.to_le_bytes()); // Cancel
            }
            normal.push(resp);
            self.state_changed.signal();
            return;
        }
        match read_u32(&data, 0) {
            request::CALC => self.handle_calc(&data, interactive),
            request::SET_USER_WORD_INFO => {
                interactive.push(inline::released_user_word_info(self.inline_state));
            }
            request::FINALIZE => {
                // The explicit finalize ends the inline session.
                self.inline_state = InlineKeyboardState::Uninitialized;
                self.state_changed.signal();
            }
            // Other inline requests (dictionary/config) need no response here.
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_INPUT_TEXT, Encoding, INTERACTIVE_BUFFER_SIZE, OFF_CHECK_TEXT,
        OFF_STRING_LENGTH_MAX, OFF_STRING_LENGTH_MIN, OFF_USE_UTF8, STANDARD_BUFFER_SIZE,
        SoftwareKeyboardApplet, build_response,
    };
    use crate::applets::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
    use crate::applets::session::AppletSession;

    /// A `SoftwareKeyboardConfig` buffer (980 bytes) with the given foreground
    /// fields.
    fn config(min: i32, max: i32, use_utf8: bool, check_text: bool) -> Vec<u8> {
        let mut bytes = vec![0u8; 980];
        bytes[OFF_STRING_LENGTH_MAX..OFF_STRING_LENGTH_MAX + 4].copy_from_slice(&max.to_le_bytes());
        bytes[OFF_STRING_LENGTH_MIN..OFF_STRING_LENGTH_MIN + 4].copy_from_slice(&min.to_le_bytes());
        bytes[OFF_USE_UTF8] = u8::from(use_utf8);
        bytes[OFF_CHECK_TEXT] = u8::from(check_text);
        bytes
    }

    fn run(text: Option<String>, config_bytes: Vec<u8>) -> (Vec<u8>, Option<Vec<u8>>, bool) {
        let event = AppletStateChangedEvent::new();
        let mut applet = SoftwareKeyboardApplet::new(event.clone(), text);
        let host = AppletSession::new();
        let interactive_host = AppletSession::new();
        host.push(vec![]); // launch params
        host.push(config_bytes);
        host.push(vec![]); // work buffer
        assert_eq!(
            applet.start(&host.consumer(), &interactive_host.consumer()),
            RESULT_SUCCESS
        );
        (
            host.pop().unwrap_or_default(),
            interactive_host.pop(),
            event.is_signaled(),
        )
    }

    #[test]
    fn default_text_is_returned_utf16() {
        let (response, interactive, signaled) = run(None, config(0, 0, false, false));
        assert!(signaled);
        assert!(interactive.is_none());
        assert_eq!(response.len(), STANDARD_BUFFER_SIZE);
        assert_eq!(&response[0..4], &0u32.to_le_bytes()); // Accept
        let expected = Encoding::Utf16.encode(DEFAULT_INPUT_TEXT);
        assert_eq!(&response[4..4 + expected.len()], &expected[..]);
    }

    #[test]
    fn host_text_is_returned() {
        let (response, _, _) = run(Some("hello".to_owned()), config(0, 0, false, false));
        let expected = Encoding::Utf16.encode("hello");
        assert_eq!(&response[4..4 + expected.len()], &expected[..]);
    }

    #[test]
    fn utf8_encoding_is_used_when_configured() {
        let (response, _, _) = run(Some("hello".to_owned()), config(0, 0, true, false));
        assert_eq!(&response[4..9], b"hello");
    }

    #[test]
    fn text_is_truncated_to_the_max_length() {
        // "Ryujinx" truncated to 3 UTF-16 units -> "Ryu".
        let (response, _, _) = run(None, config(0, 3, true, false));
        assert_eq!(&response[4..7], b"Ryu");
        assert_eq!(&response[7..8], b"\0"); // nothing past the truncation
    }

    #[test]
    fn text_is_padded_to_the_min_length() {
        // "Ryujinx" (7) doubled to meet a minimum of 10 -> "Ryujinx Ryujinx" (15).
        let (response, _, _) = run(None, config(10, 100, true, false));
        assert_eq!(&response[4..19], b"Ryujinx Ryujinx");
    }

    #[test]
    fn check_text_also_pushes_the_interactive_buffer() {
        let (_, interactive, _) = run(Some("hi".to_owned()), config(0, 0, false, true));
        let interactive = interactive.expect("interactive validation buffer");
        assert_eq!(interactive.len(), INTERACTIVE_BUFFER_SIZE);
        // The length field is the UTF-16 byte length (4) plus the 8-byte field.
        assert_eq!(&interactive[0..8], &12u64.to_le_bytes());
    }

    #[test]
    fn interactive_buffer_layout() {
        let buffer = build_response("ab", Encoding::Utf8, true);
        assert_eq!(buffer.len(), INTERACTIVE_BUFFER_SIZE);
        assert_eq!(&buffer[0..8], &10u64.to_le_bytes()); // 2 bytes + 8
        assert_eq!(&buffer[8..10], b"ab");
    }

    /// An inline-mode `Calc` request buffer: `[u32 request][.. Flags @ offset 12]`.
    fn calc_request(flags: u64) -> Vec<u8> {
        let mut data = vec![0u8; 4 + 64];
        data[0..4].copy_from_slice(&super::request::CALC.to_le_bytes());
        data[12..20].copy_from_slice(&flags.to_le_bytes());
        data
    }

    #[test]
    fn inline_mode_initialize_show_finalize() {
        use super::{InlineKeyboardState, calc_flags, request};

        let event = AppletStateChangedEvent::new();
        let mut applet = SoftwareKeyboardApplet::new(event.clone(), Some("Zelda".to_owned()));
        let normal = AppletSession::new();
        let interactive = AppletSession::new();

        // Inline mode (config == SoftwareKeyboardInitialize size): start neither
        // signals nor pushes a normal response -- it waits for interactive calcs.
        host_inline_start(&mut applet, &normal, &interactive);
        assert!(!event.is_signaled());
        assert!(normal.pop().is_none());

        // Calc(Initialize) -> FinishedInitialize(Uninitialized=0) then Default(Initialized=1).
        interactive.push(calc_request(calc_flags::INITIALIZE));
        applet.on_interactive_data(&normal.consumer(), &interactive.consumer());
        let finished = interactive.pop().unwrap();
        assert_eq!(finished.len(), 9);
        assert_eq!(
            &finished[0..4],
            &(InlineKeyboardState::Uninitialized as u32).to_le_bytes()
        );
        assert_eq!(&finished[4..8], &0u32.to_le_bytes()); // FinishedInitialize
        let default = interactive.pop().unwrap();
        assert_eq!(
            &default[0..4],
            &(InlineKeyboardState::Initialized as u32).to_le_bytes()
        );
        assert_eq!(&default[4..8], &1u32.to_le_bytes()); // Default
        assert!(interactive.pop().is_none());

        // Calc(MustShow) -> DecidedEnter("Zelda") then Default(Shown). Still running.
        interactive.push(calc_request(calc_flags::MUST_SHOW));
        applet.on_interactive_data(&normal.consumer(), &interactive.consumer());
        let enter = interactive.pop().unwrap();
        assert_eq!(&enter[4..8], &5u32.to_le_bytes()); // DecidedEnter
        let expected = Encoding::Utf16.encode("Zelda");
        assert_eq!(&enter[8..8 + expected.len()], &expected[..]);
        assert_eq!(&enter[enter.len() - 4..], &5u32.to_le_bytes()); // UTF-16 length
        assert_eq!(&interactive.pop().unwrap()[4..8], &1u32.to_le_bytes()); // Default
        assert!(!event.is_signaled());

        // Finalize -> signal completion.
        let mut finalize = vec![0u8; 4];
        finalize[0..4].copy_from_slice(&request::FINALIZE.to_le_bytes());
        interactive.push(finalize);
        applet.on_interactive_data(&normal.consumer(), &interactive.consumer());
        assert!(event.is_signaled());
    }

    #[test]
    fn inline_utf8_mode_and_user_word_info() {
        use super::{calc_flags, request};

        let mut applet =
            SoftwareKeyboardApplet::new(AppletStateChangedEvent::new(), Some("hi".to_owned()));
        let normal = AppletSession::new();
        let interactive = AppletSession::new();
        host_inline_start(&mut applet, &normal, &interactive);

        // SetUserWordInfo -> ReleasedUserWordInfo (response code 0xB).
        let mut user_words = vec![0u8; 4];
        user_words[0..4].copy_from_slice(&request::SET_USER_WORD_INFO.to_le_bytes());
        interactive.push(user_words);
        applet.on_interactive_data(&normal.consumer(), &interactive.consumer());
        assert_eq!(&interactive.pop().unwrap()[4..8], &0xBu32.to_le_bytes());

        // Calc(SetUtf8Mode | MustShow) -> DecidedEnterUtf8 (code 0x9) with UTF-8 text.
        interactive.push(calc_request(
            calc_flags::SET_UTF8_MODE | calc_flags::MUST_SHOW,
        ));
        applet.on_interactive_data(&normal.consumer(), &interactive.consumer());
        let enter = interactive.pop().unwrap();
        assert_eq!(&enter[4..8], &0x9u32.to_le_bytes()); // DecidedEnterUtf8
        assert_eq!(&enter[8..10], b"hi");
    }

    /// Drives inline-mode `start` (config sized as `SoftwareKeyboardInitialize`).
    fn host_inline_start(
        applet: &mut SoftwareKeyboardApplet,
        normal: &AppletSession,
        interactive: &AppletSession,
    ) {
        normal.push(vec![]); // launch params
        normal.push(vec![0u8; 8]); // SoftwareKeyboardInitialize (selects inline mode)
        assert_eq!(
            applet.start(&normal.consumer(), &interactive.consumer()),
            RESULT_SUCCESS
        );
    }
}
