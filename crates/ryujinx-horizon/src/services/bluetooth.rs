// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bluetooth services: `bt`, `btdrv` and the `btm` manager family.
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Bluetooth` (`IBluetoothUser`,
//! `IBluetoothDriver`, `BluetoothEventManager`) +
//! `Ryujinx.HLE.HOS.Services.BluetoothManager` (`IBtm`, `IBtmUser`,
//! `IBtmUserCore`, `IBtmSystem`, `IBtmDebug`).
//!
//! Games with BLE peripherals (Let's Go Pikachu/Eevee for the Poke Ball Plus)
//! initialize `nn::bluetooth` at startup: `bt.RegisterBleEvent`,
//! `btdrv.InitializeBluetoothLe` and the `btm:u` core's `AcquireBle*Event`
//! commands all just hand back waitable events the real Bluetooth stack would
//! signal; HLE never signals them (no BLE hardware), exactly as C#.
//!
//! C# keys the `bt`/`btdrv` events on the `bluetooth_debug!skip_boot` firmware
//! setting, hardcoded `false` in its `NxSettings` table -- so only the
//! non-debug ("real") event set is reachable, and that is what this port
//! implements. C# shares those events between `bt` and `btdrv` through
//! `BluetoothEventManager` statics: `btdrv.InitializeBluetoothLe` creates them
//! once, `bt.RegisterBleEvent` returns whatever the register-event slot holds
//! (the null handle 0 if `btdrv` has not initialized yet). [`BleEventSet`]
//! mirrors that shared state.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `bt` (`IBluetoothUser`) command ids.
mod bt_command {
    /// `RegisterBleEvent(pid) -> handle<copy>`.
    pub const REGISTER_BLE_EVENT: u32 = 9;
}

/// `btdrv` (`IBluetoothDriver`) command ids.
mod btdrv_command {
    /// `InitializeBluetoothLe() -> handle<copy>`.
    pub const INITIALIZE_BLUETOOTH_LE: u32 = 46;
}

/// `btm:u` (`IBtmUser`) command ids.
mod btm_user_command {
    /// `GetCore() -> object<nn::btm::IBtmUserCore>`.
    pub const GET_CORE: u32 = 0;
}

/// `IBtmUserCore` command ids.
mod btm_core_command {
    /// `AcquireBleScanEvent() -> (u8 success, handle<copy>)`.
    pub const ACQUIRE_BLE_SCAN_EVENT: u32 = 0;
    /// `AcquireBleConnectionEvent() -> (u8 success, handle<copy>)`.
    pub const ACQUIRE_BLE_CONNECTION_EVENT: u32 = 17;
    /// `AcquireBleServiceDiscoveryEvent() -> (u8 success, handle<copy>)`.
    pub const ACQUIRE_BLE_SERVICE_DISCOVERY_EVENT: u32 = 26;
    /// `AcquireBleMtuConfigEvent() -> (u8 success, handle<copy>)`.
    pub const ACQUIRE_BLE_MTU_CONFIG_EVENT: u32 = 33;
}

/// The BLE driver events `bt` and `btdrv` share (C# `BluetoothEventManager`
/// statics, non-debug set). All three slots are empty until
/// `btdrv.InitializeBluetoothLe` creates them.
#[derive(Default)]
pub struct BleEventSet {
    /// `InitializeBleEvent` -- returned by `btdrv.InitializeBluetoothLe`.
    initialize: Option<ServiceEvent>,
    /// `UnknownBleEvent` -- created alongside the others, never handed out by a
    /// command C# implements.
    unknown: Option<ServiceEvent>,
    /// `RegisterBleEvent` -- returned by `bt.RegisterBleEvent`.
    register: Option<ServiceEvent>,
}

/// The `bt`/`btdrv` shared event state (one per boot, like C#'s statics).
pub type SharedBleEvents = Arc<Mutex<BleEventSet>>;

fn locked(events: &SharedBleEvents) -> MutexGuard<'_, BleEventSet> {
    events.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `bt` -- C# `IBluetoothUser`.
pub struct BluetoothUser {
    events: SharedBleEvents,
    pending_events: Vec<ServiceEvent>,
}

impl BluetoothUser {
    /// Creates the service over the shared `bt`/`btdrv` event state.
    #[must_use]
    pub const fn new(events: SharedBleEvents) -> Self {
        Self {
            events,
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for BluetoothUser {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // RegisterBleEvent(pid) -> handle<copy>. C# copies whatever handle
            // `BluetoothEventManager.RegisterBleEventHandle` holds -- the real
            // event if `btdrv.InitializeBluetoothLe` ran, else the null handle.
            bt_command::REGISTER_BLE_EVENT => {
                let register = locked(&self.events).register.clone();
                match register {
                    Some(event) => {
                        self.pending_events.push(event);
                        ServiceReply::ok(vec![])
                    }
                    None => ServiceReply {
                        copy_handles: vec![0],
                        ..ServiceReply::ok(vec![])
                    },
                }
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `btdrv` -- C# `IBluetoothDriver`.
pub struct BluetoothDriver {
    events: SharedBleEvents,
    pending_events: Vec<ServiceEvent>,
}

impl BluetoothDriver {
    /// Creates the service over the shared `bt`/`btdrv` event state.
    #[must_use]
    pub const fn new(events: SharedBleEvents) -> Self {
        Self {
            events,
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for BluetoothDriver {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // InitializeBluetoothLe() -> handle<copy>. Creates the three shared
            // BLE events once (C# generates each handle only when still 0) and
            // returns the initialize event.
            btdrv_command::INITIALIZE_BLUETOOTH_LE => {
                let initialize = {
                    let mut events = locked(&self.events);
                    events.initialize.get_or_insert_with(ServiceEvent::new);
                    events.unknown.get_or_insert_with(ServiceEvent::new);
                    events.register.get_or_insert_with(ServiceEvent::new);
                    events.initialize.clone().expect("just created")
                };
                self.pending_events.push(initialize);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `btm` -- C# `IBtm` (no commands).
#[derive(Default)]
pub struct Btm;

impl IpcService for Btm {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        ServiceReply::err(UNKNOWN_COMMAND)
    }
}

/// `btm:sys` -- C# `IBtmSystem` (no commands).
#[derive(Default)]
pub struct BtmSystem;

impl IpcService for BtmSystem {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        ServiceReply::err(UNKNOWN_COMMAND)
    }
}

/// `btm:dbg` -- C# `IBtmDebug` (no commands).
#[derive(Default)]
pub struct BtmDebug;

impl IpcService for BtmDebug {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        ServiceReply::err(UNKNOWN_COMMAND)
    }
}

/// `btm:u` -- C# `IBtmUser`.
#[derive(Default)]
pub struct BtmUser {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for BtmUser {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetCore() -> object<nn::btm::IBtmUserCore>.
            btm_user_command::GET_CORE => {
                self.pending.push(Box::new(BtmUserCore::default()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `IBtmUserCore` -- vends the per-session BLE state events (scan, connection,
/// service discovery, MTU config), each created once on first acquire.
#[derive(Default)]
pub struct BtmUserCore {
    scan: Option<ServiceEvent>,
    connection: Option<ServiceEvent>,
    service_discovery: Option<ServiceEvent>,
    mtu_config: Option<ServiceEvent>,
    pending_events: Vec<ServiceEvent>,
}

impl BtmUserCore {
    /// `AcquireBle*Event() -> (u8 success, handle<copy>)`: create the event on
    /// first acquire (C# generates the handle only while it is still 0), hand
    /// it back, and report success. C# writes `1` as a 4-byte int and only
    /// writes `0` when the kernel handle table is exhausted, which cannot
    /// happen here.
    fn acquire(slot: &mut Option<ServiceEvent>, pending: &mut Vec<ServiceEvent>) -> ServiceReply {
        let event = slot.get_or_insert_with(ServiceEvent::new).clone();
        pending.push(event);
        ServiceReply::ok(1u32.to_le_bytes().to_vec())
    }
}

impl IpcService for BtmUserCore {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            btm_core_command::ACQUIRE_BLE_SCAN_EVENT => {
                Self::acquire(&mut self.scan, &mut self.pending_events)
            }
            btm_core_command::ACQUIRE_BLE_CONNECTION_EVENT => {
                Self::acquire(&mut self.connection, &mut self.pending_events)
            }
            btm_core_command::ACQUIRE_BLE_SERVICE_DISCOVERY_EVENT => {
                Self::acquire(&mut self.service_discovery, &mut self.pending_events)
            }
            btm_core_command::ACQUIRE_BLE_MTU_CONFIG_EVENT => {
                Self::acquire(&mut self.mtu_config, &mut self.pending_events)
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BluetoothDriver, BluetoothUser, Btm, BtmUser, BtmUserCore, SharedBleEvents, bt_command,
        btdrv_command, btm_core_command, btm_user_command,
    };
    use crate::services::UNKNOWN_COMMAND;
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

    fn dispatch(service: &mut dyn IpcService, command_id: u32) -> ServiceReply {
        let request = HipcMessage::default();
        service.dispatch(&ServiceContext {
            command_id,
            input: &[],
            request: &request,
        })
    }

    #[test]
    fn register_ble_event_before_driver_init_returns_the_null_handle() {
        // C#: `BluetoothEventManager.RegisterBleEventHandle` is still 0 until
        // `btdrv.InitializeBluetoothLe` runs; `bt` copies that 0 verbatim.
        let events = SharedBleEvents::default();
        let mut bt = BluetoothUser::new(events);
        let reply = dispatch(&mut bt, bt_command::REGISTER_BLE_EVENT);
        assert_eq!(reply.result, 0);
        assert_eq!(reply.copy_handles, vec![0]);
        assert_eq!(bt.take_pending_events().len(), 0);
    }

    #[test]
    fn driver_init_creates_the_shared_events_bt_then_hands_out() {
        let events = SharedBleEvents::default();
        let mut btdrv = BluetoothDriver::new(events.clone());
        let mut bt = BluetoothUser::new(events);

        let reply = dispatch(&mut btdrv, btdrv_command::INITIALIZE_BLUETOOTH_LE);
        assert_eq!(reply.result, 0);
        let init_events = btdrv.take_pending_events();
        assert_eq!(
            init_events.len(),
            1,
            "InitializeBluetoothLe returns the initialize event"
        );

        let reply = dispatch(&mut bt, bt_command::REGISTER_BLE_EVENT);
        assert_eq!(reply.result, 0);
        assert!(
            reply.copy_handles.is_empty(),
            "a real event replaces the null handle"
        );
        let register_events = bt.take_pending_events();
        assert_eq!(register_events.len(), 1);

        // The initialize and register events are distinct waitables.
        init_events[0].signal();
        assert!(!register_events[0].is_signaled());
    }

    #[test]
    fn driver_init_is_idempotent_over_the_same_events() {
        // C# only generates a handle while the static slot is still 0; a second
        // init must hand back the same underlying event.
        let events = SharedBleEvents::default();
        let mut btdrv = BluetoothDriver::new(events);
        dispatch(&mut btdrv, btdrv_command::INITIALIZE_BLUETOOTH_LE);
        let first = btdrv.take_pending_events().remove(0);
        dispatch(&mut btdrv, btdrv_command::INITIALIZE_BLUETOOTH_LE);
        let second = btdrv.take_pending_events().remove(0);
        first.signal();
        assert!(second.is_signaled(), "both handles observe the same event");
    }

    #[test]
    fn btm_user_get_core_vends_the_core_object() {
        let mut btm_u = BtmUser::default();
        let reply = dispatch(&mut btm_u, btm_user_command::GET_CORE);
        assert_eq!(reply.result, 0);
        assert_eq!(btm_u.take_pending_objects().len(), 1);
    }

    #[test]
    fn btm_core_acquires_report_success_and_one_event_each() {
        let mut core = BtmUserCore::default();
        for command in [
            btm_core_command::ACQUIRE_BLE_SCAN_EVENT,
            btm_core_command::ACQUIRE_BLE_CONNECTION_EVENT,
            btm_core_command::ACQUIRE_BLE_SERVICE_DISCOVERY_EVENT,
            btm_core_command::ACQUIRE_BLE_MTU_CONFIG_EVENT,
        ] {
            let reply = dispatch(&mut core, command);
            assert_eq!(reply.result, 0);
            assert_eq!(
                reply.output,
                1u32.to_le_bytes(),
                "C# writes int 1 on success"
            );
            assert_eq!(core.take_pending_events().len(), 1);
        }
    }

    #[test]
    fn btm_core_reacquire_hands_back_the_same_event() {
        let mut core = BtmUserCore::default();
        dispatch(&mut core, btm_core_command::ACQUIRE_BLE_SCAN_EVENT);
        let first = core.take_pending_events().remove(0);
        dispatch(&mut core, btm_core_command::ACQUIRE_BLE_SCAN_EVENT);
        let second = core.take_pending_events().remove(0);
        first.signal();
        assert!(
            second.is_signaled(),
            "both handles observe the same scan event"
        );
    }

    #[test]
    fn command_less_services_reject_unknown_commands() {
        assert_eq!(dispatch(&mut Btm, 0).result, UNKNOWN_COMMAND);
        assert_eq!(
            dispatch(&mut BluetoothUser::new(SharedBleEvents::default()), 0).result,
            UNKNOWN_COMMAND
        );
    }
}
