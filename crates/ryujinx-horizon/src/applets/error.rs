// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The error-display applet. Port of C#
//! `Ryujinx.HLE.HOS.Applets.Error.ErrorApplet`.
//!
//! The system launches this applet to show an error. It pops the common
//! arguments and the error storage (an `ErrorCommonHeader`-prefixed argument)
//! from its normal session, parses the error, and -- on real hardware -- shows a
//! dialog with a localized message read from a firmware title. Headless, there
//! is no UI and no message database, so this records and logs the parsed error
//! (module/description or application error number) and returns success.

use super::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
use super::session::AppletSession;

/// Size of the `ErrorCommonHeader` (`Pack = 1`): a type byte + 7 flag bytes.
const ERROR_HEADER_SIZE: usize = 8;
/// Byte offset of the `MessageFlag` within the header.
const MESSAGE_FLAG_OFFSET: usize = 6;
/// Offset of the per-type argument (after the header).
const ARG_OFFSET: usize = ERROR_HEADER_SIZE;

/// `ErrorType` values (the header's first byte). Port of C# `ErrorType`.
mod error_type {
    /// `ErrorCommonArg` -- a module/description or packed result code.
    pub const COMMON_ARG: u8 = 0;
    /// `ApplicationErrorArg` -- an application error number + message text.
    pub const APPLICATION_ARG: u8 = 2;
}

/// Maximum length of an `ApplicationErrorArg` text field.
const APPLICATION_TEXT_SIZE: usize = 0x800;

/// The error an [`ErrorApplet`] parsed and displayed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorInfo {
    /// A common error identified by module and description.
    Common {
        /// Error module.
        module: u32,
        /// Error description.
        description: u32,
    },
    /// An application error identified by its number, with its message text.
    Application {
        /// The application error number.
        error_number: u32,
        /// The (ASCII, NUL-terminated) message text.
        message: String,
    },
    /// An error type this headless applet does not parse.
    Unsupported(u8),
}

impl ErrorInfo {
    /// The error code the applet displays, e.g. `2168-0002`.
    fn code(&self) -> String {
        match self {
            Self::Common {
                module,
                description,
            } => format!("{module:04}-{description:04}"),
            Self::Application { error_number, .. } => error_number.to_string(),
            Self::Unsupported(_) => "unknown".to_owned(),
        }
    }

    /// Log the error, so a crash log names what the guest showed the user.
    fn log(&self) {
        let error_code = self.code();
        match self {
            Self::Common {
                module,
                description,
            } => tracing::error!(
                %error_code,
                module,
                description,
                "the guest displayed an error"
            ),
            Self::Application {
                error_number,
                message,
            } => tracing::error!(
                %error_code,
                error_number,
                %message,
                "the guest displayed an application error"
            ),
            Self::Unsupported(error_type) => tracing::error!(
                %error_code,
                error_type,
                "the guest displayed an error of an unsupported type"
            ),
        }
    }
}

/// The error-display applet.
pub struct ErrorApplet {
    state_changed: AppletStateChangedEvent,
    last_error: Option<ErrorInfo>,
}

impl ErrorApplet {
    /// Creates an error applet.
    #[must_use]
    pub const fn new(state_changed: AppletStateChangedEvent) -> Self {
        Self {
            state_changed,
            last_error: None,
        }
    }

    /// The error parsed by the most recent [`start`](IApplet::start), if any.
    #[must_use]
    pub const fn last_error(&self) -> Option<&ErrorInfo> {
        self.last_error.as_ref()
    }

    /// Parses the error storage (header + per-type argument).
    fn parse(storage: &[u8]) -> ErrorInfo {
        if storage.len() < ERROR_HEADER_SIZE {
            return ErrorInfo::Unsupported(0);
        }
        let error_type = storage[0];
        let message_flag = storage[MESSAGE_FLAG_OFFSET];
        let arg = &storage[ARG_OFFSET..];

        match error_type {
            error_type::COMMON_ARG => Self::parse_common(arg, message_flag),
            error_type::APPLICATION_ARG => Self::parse_application(arg),
            other => ErrorInfo::Unsupported(other),
        }
    }

    /// Parses an `ErrorCommonArg` (`module`, `description`, `result_code`).
    fn parse_common(arg: &[u8], message_flag: u8) -> ErrorInfo {
        let module = read_u32(arg, 0);
        let description = read_u32(arg, 4);
        let result_code = read_u32(arg, 8);
        // When there is no message, the module/description come from the packed
        // result code instead. Port of `HexToResultCode`.
        let (module, description) = if message_flag == 0 {
            ((result_code & 0x1FF) + 2000, (result_code >> 9) & 0x3FFF)
        } else {
            (module, description)
        };
        ErrorInfo::Common {
            module,
            description,
        }
    }

    /// Parses an `ApplicationErrorArg` (`error_number` + the message text).
    fn parse_application(arg: &[u8]) -> ErrorInfo {
        let error_number = read_u32(arg, 0);
        // ErrorNumber(4) + LanguageCode(8), then the 0x800-byte message text.
        let text = arg.get(12..).unwrap_or(&[]);
        let text = &text[..text.len().min(APPLICATION_TEXT_SIZE)];
        let end = text.iter().position(|&b| b == 0).unwrap_or(text.len());
        let message = String::from_utf8_lossy(&text[..end]).into_owned();
        ErrorInfo::Application {
            error_number,
            message,
        }
    }
}

impl IApplet for ErrorApplet {
    fn start(&mut self, normal: &AppletSession, _interactive: &AppletSession) -> u32 {
        // The first item is the common arguments header (consumed); the second is
        // the error storage.
        let _common_arguments = normal.pop();
        let error = normal
            .pop()
            .map_or(ErrorInfo::Unsupported(0), |storage| Self::parse(&storage));
        error.log();
        self.last_error = Some(error);
        self.state_changed.signal();
        RESULT_SUCCESS
    }
}

/// Reads a little-endian `u32` at `offset` (out-of-range reads as 0).
fn read_u32(buf: &[u8], offset: usize) -> u32 {
    buf.get(offset..offset + 4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
}

#[cfg(test)]
mod tests {
    use super::{ErrorApplet, ErrorInfo, error_type};
    use crate::applets::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
    use crate::applets::session::AppletSession;

    /// Builds an error storage: an 8-byte header (`type`, `message_flag` at 6)
    /// followed by `arg`.
    fn storage(error_type: u8, message_flag: u8, arg: &[u8]) -> Vec<u8> {
        let mut data = vec![0u8; 8];
        data[0] = error_type;
        data[6] = message_flag;
        data.extend_from_slice(arg);
        data
    }

    fn run(storage: Vec<u8>) -> ErrorApplet {
        let event = AppletStateChangedEvent::new();
        let mut applet = ErrorApplet::new(event.clone());
        let host = AppletSession::new();
        host.push(b"common-arguments".to_vec()); // consumed first
        host.push(storage);
        assert_eq!(
            applet.start(&host.consumer(), &AppletSession::new()),
            RESULT_SUCCESS
        );
        assert!(event.is_signaled());
        applet
    }

    #[test]
    fn common_arg_with_message_uses_module_and_description() {
        let mut arg = Vec::new();
        arg.extend_from_slice(&2002u32.to_le_bytes()); // module
        arg.extend_from_slice(&1234u32.to_le_bytes()); // description
        arg.extend_from_slice(&0u32.to_le_bytes()); // result code (unused, message_flag=1)
        let applet = run(storage(error_type::COMMON_ARG, 1, &arg));
        assert_eq!(
            applet.last_error(),
            Some(&ErrorInfo::Common {
                module: 2002,
                description: 1234
            })
        );
    }

    #[test]
    fn common_arg_without_message_unpacks_result_code() {
        // result code 0x1234: module = (0x1234 & 0x1FF) + 2000, desc = 0x1234 >> 9.
        let result_code = 0x1234u32;
        let mut arg = vec![0u8; 8];
        arg.extend_from_slice(&result_code.to_le_bytes());
        let applet = run(storage(error_type::COMMON_ARG, 0, &arg));
        let expected = ErrorInfo::Common {
            module: (result_code & 0x1FF) + 2000,
            description: (result_code >> 9) & 0x3FFF,
        };
        assert_eq!(applet.last_error(), Some(&expected));
    }

    #[test]
    fn application_arg_reads_number_and_message() {
        let mut arg = Vec::new();
        arg.extend_from_slice(&42u32.to_le_bytes()); // error number
        arg.extend_from_slice(&0u64.to_le_bytes()); // language code
        arg.extend_from_slice(b"Something failed\0padding"); // message text (NUL-terminated)
        let applet = run(storage(error_type::APPLICATION_ARG, 0, &arg));
        assert_eq!(
            applet.last_error(),
            Some(&ErrorInfo::Application {
                error_number: 42,
                message: "Something failed".to_owned()
            })
        );
    }

    #[test]
    fn error_codes_match_what_the_console_shows() {
        let common = ErrorInfo::Common {
            module: 2168,
            description: 2,
        };
        assert_eq!(common.code(), "2168-0002");
        let application = ErrorInfo::Application {
            error_number: 42,
            message: "Something failed".to_owned(),
        };
        assert_eq!(application.code(), "42");
        assert_eq!(ErrorInfo::Unsupported(7).code(), "unknown");
    }

    #[test]
    fn unknown_type_is_unsupported() {
        let applet = run(storage(7, 0, &[]));
        assert_eq!(applet.last_error(), Some(&ErrorInfo::Unsupported(7)));
    }
}
