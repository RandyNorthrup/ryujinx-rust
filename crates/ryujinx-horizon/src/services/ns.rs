// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `ns` -- the application management service.
//!
//! `ns:am2` is C# `IServiceGetterInterface` ([`ServiceGetterInterface`]): it vends
//! the [`ApplicationManager`] (`IApplicationManagerInterface`) sub-object via
//! `GetApplicationManagerInterface` (7996). `ApplicationManager` holds the installed
//! application records and answers the queries the home menu makes about installed
//! titles. Mirrors C# `Ryujinx.HLE.HOS.Services.Ns`.

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `ns` command ids (this HLE subset).
pub mod command {
    /// `GetApplicationRecordCount() -> u32` (`IApplicationManagerInterface`).
    pub const GET_APPLICATION_RECORD_COUNT: u32 = 1;
    /// `ListApplicationRecord(offset: i32) -> [ApplicationRecord]` (`IApplicationManagerInterface`).
    pub const LIST_APPLICATION_RECORD: u32 = 0;
    /// `GetApplicationManagerInterface() -> object<IApplicationManagerInterface>`
    /// (`ns:am2` `IServiceGetterInterface`).
    pub const GET_APPLICATION_MANAGER_INTERFACE: u32 = 7996;
}

/// An installed application record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApplicationRecord {
    /// Application title id.
    pub title_id: u64,
    /// Record type (3 = Installed).
    pub record_type: u8,
}

impl ApplicationRecord {
    /// Serialize to the 24-byte on-wire record (`title_id`, type, padding).
    fn to_bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..8].copy_from_slice(&self.title_id.to_le_bytes());
        out[8] = self.record_type;
        out
    }
}

/// The application-management service.
#[derive(Debug, Default, Clone)]
pub struct ApplicationManager {
    records: Vec<ApplicationRecord>,
}

impl ApplicationManager {
    /// Create with the given installed `records`.
    #[must_use]
    pub const fn with_records(records: Vec<ApplicationRecord>) -> Self {
        Self { records }
    }
}

impl IpcService for ApplicationManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            command::GET_APPLICATION_RECORD_COUNT => {
                #[allow(clippy::cast_possible_truncation)]
                let count = self.records.len() as u32;
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            command::LIST_APPLICATION_RECORD => {
                let offset = ctx.input.get(0..4).map_or(0, |b| {
                    let o = i32::from_le_bytes(b.try_into().expect("4 bytes"));
                    // A negative entry offset addresses past the record list,
                    // so the enumeration yields no records (Success).
                    usize::try_from(o).unwrap_or(usize::MAX)
                });
                if let Some((_, buf_size)) = ctx.request.out_buffer(0) {
                    let max_records = usize::try_from(buf_size / 24).unwrap_or(0);
                    let mut recv_data = Vec::new();
                    let mut count = 0u32;
                    for rec in self.records.iter().skip(offset).take(max_records) {
                        recv_data.extend_from_slice(&rec.to_bytes());
                        count += 1;
                    }
                    ServiceReply {
                        recv_data,
                        ..ServiceReply::ok(count.to_le_bytes().to_vec())
                    }
                } else {
                    let mut out = Vec::new();
                    for rec in self.records.iter().skip(offset) {
                        out.extend_from_slice(&rec.to_bytes());
                    }
                    ServiceReply::ok(out)
                }
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `ns:am2` -- C# `IServiceGetterInterface`: vends the application-management
/// sub-interfaces. `GetApplicationManagerInterface` (7996) returns an
/// [`ApplicationManager`] (`IApplicationManagerInterface`).
///
/// The direct `IApplicationManagerInterface` record commands (`ListApplicationRecord`
/// 0 / `GetApplicationRecordCount` 1) are also answered here, delegated to the inner
/// manager: hardware exposes them only on the 7996 sub-object, but retaining the
/// direct path keeps any caller that reached them during bring-up working.
/// `GetReadOnlyApplicationControlDataInterface` (7989) needs the application NACP
/// (not modelled in `ns`) and so falls through to an unknown-command reply.
pub struct ServiceGetterInterface {
    inner: ApplicationManager,
    pending: Vec<Box<dyn IpcService>>,
}

impl ServiceGetterInterface {
    /// Create the getter over the installed application `records`.
    #[must_use]
    pub const fn with_records(records: Vec<ApplicationRecord>) -> Self {
        Self {
            inner: ApplicationManager::with_records(records),
            pending: Vec::new(),
        }
    }
}

impl IpcService for ServiceGetterInterface {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            command::GET_APPLICATION_MANAGER_INTERFACE => {
                self.pending.push(Box::new(self.inner.clone()));
                ServiceReply::ok(vec![])
            }
            // The record commands (0/1) and any other id are handled by the inner
            // `IApplicationManagerInterface`.
            _ => self.inner.dispatch(ctx),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::{ApplicationManager, ApplicationRecord, ServiceGetterInterface, command};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    fn call(svc: &mut ApplicationManager, id: u32, input: &[u8]) -> super::ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id: id,
            input,
            request: &request,
        })
    }

    #[test]
    fn lists_installed_records() {
        let mut ns = ApplicationManager::with_records(vec![
            ApplicationRecord {
                title_id: 0x0100_0000_0000_8000,
                record_type: 3,
            },
            ApplicationRecord {
                title_id: 0x0100_0000_0000_9000,
                record_type: 3,
            },
        ]);
        let r = call(&mut ns, command::GET_APPLICATION_RECORD_COUNT, &[]);
        assert_eq!(u32::from_le_bytes(r.output[0..4].try_into().unwrap()), 2);

        let r = call(
            &mut ns,
            command::LIST_APPLICATION_RECORD,
            &0i32.to_le_bytes(),
        );
        assert_eq!(r.output.len(), 48); // 2 * 24-byte records
        assert_eq!(
            u64::from_le_bytes(r.output[0..8].try_into().unwrap()),
            0x0100_0000_0000_8000
        );

        // Offset past the end -> empty list.
        let r = call(
            &mut ns,
            command::LIST_APPLICATION_RECORD,
            &5i32.to_le_bytes(),
        );
        assert_eq!(r.output, [] as [u8; 0]);

        // Real HIPC receive-buffer wire format: returns count inline and records in recv_data.
        let recv_req = HipcMessage {
            recv_buffers: vec![crate::sf::hipc::HipcBufferDescriptor {
                address: 0x1000,
                size: 24,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        let r = ns.dispatch(&ServiceContext {
            command_id: command::LIST_APPLICATION_RECORD,
            input: &0i32.to_le_bytes(),
            request: &recv_req,
        });
        assert_eq!(r.result, 0);
        assert_eq!(u32::from_le_bytes(r.output[0..4].try_into().unwrap()), 1);
        assert_eq!(r.recv_data.len(), 24);
        assert_eq!(
            u64::from_le_bytes(r.recv_data[0..8].try_into().unwrap()),
            0x0100_0000_0000_8000
        );
    }

    #[test]
    fn service_getter_vends_application_manager_interface() {
        let records = vec![ApplicationRecord {
            title_id: 0x0100_0000_0000_8000,
            record_type: 3,
        }];
        let mut getter = ServiceGetterInterface::with_records(records);
        let request = HipcMessage::default();
        let dispatch = |svc: &mut dyn IpcService, id: u32, input: &[u8]| -> super::ServiceReply {
            svc.dispatch(&ServiceContext {
                command_id: id,
                input,
                request: &request,
            })
        };

        // GetApplicationManagerInterface (7996) vends an IApplicationManagerInterface
        // sub-object that answers the record queries.
        assert_eq!(
            dispatch(&mut getter, command::GET_APPLICATION_MANAGER_INTERFACE, &[]).result,
            0
        );
        let mut manager = getter
            .take_pending_objects()
            .pop()
            .expect("IApplicationManagerInterface");
        let count = dispatch(manager.as_mut(), command::GET_APPLICATION_RECORD_COUNT, &[]);
        assert_eq!(
            u32::from_le_bytes(count.output[0..4].try_into().unwrap()),
            1
        );

        // The record commands are also answered directly on ns:am2 (retained path).
        let direct = dispatch(&mut getter, command::GET_APPLICATION_RECORD_COUNT, &[]);
        assert_eq!(
            u32::from_le_bytes(direct.output[0..4].try_into().unwrap()),
            1
        );
    }
}
