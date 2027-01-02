// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The applet proxy IPC: `appletOE` / `appletAE` and the proxy objects they vend.
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Am` `IApplicationProxyService`
//! (`appletOE`), `IAllSystemAppletProxiesService` (`appletAE`) and the
//! `IApplicationProxy` / `ILibraryAppletProxy` / `ISystemAppletProxy` objects.
//!
//! On hardware a client reaches the applet sub-interfaces through this chain: it
//! opens `appletOE`/`appletAE` via `sm`, calls `OpenXxxProxy` to obtain a proxy
//! object, then `GetXxx` on that proxy for each sub-interface. This module builds
//! that structure: every sub-interface is vended at its real command id --
//! [`CommonStateGetter`] (`GetCommonStateGetter`), [`ILibraryAppletCreator`]
//! (`GetLibraryAppletCreator`), the self / audio / window / display / debug
//! controllers (see [`crate::services::am_controllers`]) and, on the application
//! proxy, [`ApplicationFunctions`] (`GetApplicationFunctions`).

use std::collections::VecDeque;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::applets::{AppletContext, AppletId};
use crate::services::UNKNOWN_COMMAND;
use crate::services::am::{
    AccountSaveSizeSlot, ApplicationFunctions, CommonStateGetter, DEFAULT_ACCOUNT_SAVE_SIZES,
    SharedApplet, SharedUserChannelPersistence, UserChannelPersistence, make_launch_params,
};
use crate::services::am_applet::ILibraryAppletCreator;
use crate::services::am_controllers::{
    IAudioController, IDebugFunctions, IDisplayController, ISelfController, IWindowController,
    applet_capture_buffer,
};
use crate::services::am_storage::IStorage;
use crate::services::display::{DisplayManager, SharedDisplay};
use crate::services::gsv::{GsvBridge, NvDrvFactory};
use crate::sf::event::ServiceEvent;
use crate::sf::memory::ServiceMemory;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// System language used when the settings name none: a packed
/// `nn::settings::LanguageCode` for `en-US`.
pub const DEFAULT_LANGUAGE_CODE: u64 = u64::from_le_bytes(*b"en-US\0\0\0");

/// `TitleLanguage` bit index (`0..=17`) to packed `nn::settings::LanguageCode`.
///
/// Mirrors C# `Ryujinx.Horizon.Sdk.Ns.Types.TitleLanguage` mapped through
/// `SystemStateMgr.LanguageCodes`. Bit 0 is `AmericanEnglish` (`en-US`), bit 1
/// is `BritishEnglish` (`en-GB`), bit 2 is `Japanese` (`ja`), etc.
const TITLE_LANGUAGE_CODES: [u64; 18] = [
    u64::from_le_bytes(*b"en-US\0\0\0"),    // 0: AmericanEnglish
    u64::from_le_bytes(*b"en-GB\0\0\0"),    // 1: BritishEnglish
    u64::from_le_bytes(*b"ja\0\0\0\0\0\0"), // 2: Japanese
    u64::from_le_bytes(*b"fr\0\0\0\0\0\0"), // 3: French
    u64::from_le_bytes(*b"de\0\0\0\0\0\0"), // 4: German
    u64::from_le_bytes(*b"es-419\0\0"),     // 5: LatinAmericanSpanish
    u64::from_le_bytes(*b"es\0\0\0\0\0\0"), // 6: Spanish
    u64::from_le_bytes(*b"it\0\0\0\0\0\0"), // 7: Italian
    u64::from_le_bytes(*b"nl\0\0\0\0\0\0"), // 8: Dutch
    u64::from_le_bytes(*b"fr-CA\0\0\0"),    // 9: CanadianFrench
    u64::from_le_bytes(*b"pt\0\0\0\0\0\0"), // 10: Portuguese
    u64::from_le_bytes(*b"ru\0\0\0\0\0\0"), // 11: Russian
    u64::from_le_bytes(*b"ko\0\0\0\0\0\0"), // 12: Korean
    u64::from_le_bytes(*b"zh-Hant\0"),      // 13: TraditionalChinese
    u64::from_le_bytes(*b"zh-Hans\0"),      // 14: SimplifiedChinese
    u64::from_le_bytes(*b"pt-BR\0\0\0"),    // 15: BrazilianPortuguese
    u64::from_le_bytes(*b"pl\0\0\0\0\0\0"), // 16: Polish
    u64::from_le_bytes(*b"th\0\0\0\0\0\0"), // 17: Thai
];

/// The packed `nn::settings::LanguageCode` for a system language named as in the
/// emulator settings (e.g. `"Japanese"`), or `None` for an unknown name.
#[must_use]
pub fn system_language_code(name: &str) -> Option<u64> {
    let bit = match name {
        "AmericanEnglish" => 0,
        "BritishEnglish" => 1,
        "Japanese" => 2,
        "French" => 3,
        "German" => 4,
        "LatinAmericanSpanish" => 5,
        "Spanish" => 6,
        "Italian" => 7,
        "Dutch" => 8,
        "CanadianFrench" => 9,
        "Portuguese" => 10,
        "Russian" => 11,
        "Korean" => 12,
        "TraditionalChinese" | "Taiwanese" => 13,
        "SimplifiedChinese" | "Chinese" => 14,
        "BrazilianPortuguese" => 15,
        "Polish" => 16,
        "Thai" => 17,
        _ => return None,
    };
    Some(TITLE_LANGUAGE_CODES[bit])
}

/// Resolve the packed `nn::settings::LanguageCode` returned by
/// `IApplicationFunctions::GetDesiredLanguage` given the system language and an
/// application's NACP `SupportedLanguageFlag` bitmask.
///
/// Mirrors Ryubing `ApplicationFunctions.GetDesiredLanguage`: if the system
/// language is supported (or no NACP flag is present), return it; otherwise fall
/// back to the first supported `TitleLanguage` bit (e.g. `en-GB` for titles that
/// ship British English rather than US English).
#[must_use]
pub fn resolve_desired_language(system_language: u64, supported_language_flag: u32) -> u64 {
    let supported = |bit: usize| supported_language_flag & (1u32 << bit) != 0;
    let system_bit = TITLE_LANGUAGE_CODES
        .iter()
        .position(|&code| code == system_language);
    if supported_language_flag == 0 || system_bit.is_some_and(supported) {
        return system_language;
    }
    TITLE_LANGUAGE_CODES
        .get(supported_language_flag.trailing_zeros() as usize)
        .copied()
        .unwrap_or(DEFAULT_LANGUAGE_CODE)
}

/// Default applet resource user id for the single headless applet (Horizon's id
/// allocator hands out the first id as `1`); a real multi-process boot assigns
/// one per process.
const DEFAULT_APPLET_RESOURCE_USER_ID: u64 = 1;

/// The shared host state every applet proxy hands to the sub-interfaces it vends.
///
/// Carries the applet lifecycle state and the applet-creation context, plus
/// the application launch parameter / desired language used by the
/// application functions.
#[derive(Clone)]
pub struct AppletProxyState {
    applet: SharedApplet,
    context: AppletContext,
    launch_parameter: Option<Vec<u8>>,
    desired_language: u64,
    /// The loaded title's NACP `DisplayVersion` reported by `GetDisplayVersion`.
    display_version: String,
    /// Loaded title's NACP `CacheStorageIndexMax`, reported by `GetCacheStorageMax`.
    cache_storage_index_max: i32,
    /// Loaded title's NACP `CacheStorageDataAndJournalSizeMax`, reported by `GetCacheStorageMax`.
    cache_storage_data_and_journal_size_max: i64,
    applet_resource_user_id: u64,
    displays: SharedDisplay,
    nvdrv_factory: Option<NvDrvFactory>,
    gsv_bridge: Option<Arc<GsvBridge>>,
    /// The system-wide applet screenshot capture buffer, shared by every
    /// `IDisplayController` this proxy state vends (upstream's single
    /// `AppletCaptureBufferTransfer`).
    capture_buffer: ServiceMemory,
    /// The boot's save-data store + running-application program id, threaded to
    /// [`ApplicationFunctions`] for `EnsureSaveData`. A standalone proxy gets a
    /// store over the default data root (a real boot shares the host's).
    save_data: crate::services::save_data::SharedSaveData,
    program_id: crate::services::fs_proxy::ProgramIdSlot,
    /// The loaded title's NACP account-save sizes, also for `EnsureSaveData`.
    account_save_sizes: AccountSaveSizeSlot,
    user_channel: SharedUserChannelPersistence,
}

impl AppletProxyState {
    /// Build the proxy state from the applet lifecycle and the applet-creation
    /// context, using the default language, applet resource user id, and no
    /// application launch parameter.
    #[must_use]
    pub fn new(applet: SharedApplet, context: AppletContext) -> Self {
        Self {
            applet,
            context,
            launch_parameter: None,
            desired_language: DEFAULT_LANGUAGE_CODE,
            display_version: String::new(),
            cache_storage_index_max: 0,
            cache_storage_data_and_journal_size_max: 0,
            applet_resource_user_id: DEFAULT_APPLET_RESOURCE_USER_ID,
            // A standalone proxy gets its own compositor; a real boot shares one
            // with `vi` via `with_displays`.
            displays: Arc::new(Mutex::new(DisplayManager::new())),
            nvdrv_factory: None,
            gsv_bridge: None,
            capture_buffer: applet_capture_buffer(),
            save_data: Arc::new(crate::services::save_data::SaveDataStore::new(
                crate::services::save_data::default_data_root(),
            )),
            program_id: Arc::new(Mutex::new(0)),
            account_save_sizes: Arc::new(Mutex::new(DEFAULT_ACCOUNT_SAVE_SIZES)),
            user_channel: Arc::new(std::sync::Mutex::new(UserChannelPersistence::new())),
        }
    }

    /// Share the emulator's persistent [`UserChannelPersistence`] state across
    /// sub-program relaunches (`ExecuteProgram` / `UnpopToUserChannel`).
    #[must_use]
    pub fn with_user_channel(mut self, user_channel: SharedUserChannelPersistence) -> Self {
        self.user_channel = user_channel;
        self
    }

    /// Share the `displays` compositor (with `vi`) for managed display layers.
    #[must_use]
    pub fn with_displays(mut self, displays: SharedDisplay) -> Self {
        self.displays = displays;
        self
    }

    /// Share the host's `nvdrv` session factory with Switch 2 `GSV` sessions.
    #[must_use]
    pub fn with_nvdrv_factory(mut self, factory: NvDrvFactory) -> Self {
        self.nvdrv_factory = Some(factory);
        self
    }

    /// Share the host's Switch 2 [`GsvBridge`] with `GSV` sessions.
    #[must_use]
    pub fn with_gsv_bridge(mut self, bridge: Arc<GsvBridge>) -> Self {
        self.gsv_bridge = Some(bridge);
        self
    }

    /// Share the boot's save-data store and running-application program id
    /// (used by [`ApplicationFunctions`]'s `EnsureSaveData`).
    #[must_use]
    pub fn with_save_data(
        mut self,
        save_data: crate::services::save_data::SharedSaveData,
        program_id: crate::services::fs_proxy::ProgramIdSlot,
    ) -> Self {
        self.save_data = save_data;
        self.program_id = program_id;
        self
    }

    /// Share the loaded title's NACP account-save sizes (used by
    /// [`ApplicationFunctions`]'s `EnsureSaveData`).
    #[must_use]
    pub fn with_account_save_sizes(mut self, sizes: AccountSaveSizeSlot) -> Self {
        self.account_save_sizes = sizes;
        self
    }

    /// Set the application launch parameter handed to [`ApplicationFunctions`].
    #[must_use]
    pub fn with_launch_parameter(mut self, launch_parameter: Vec<u8>) -> Self {
        self.launch_parameter = Some(launch_parameter);
        self
    }

    /// Set the desired language reported by [`ApplicationFunctions`].
    #[must_use]
    pub const fn with_desired_language(mut self, desired_language: u64) -> Self {
        self.desired_language = desired_language;
        self
    }

    /// Set the application `DisplayVersion` reported by [`ApplicationFunctions`]'s
    /// `GetDisplayVersion` (the loaded title's NACP display version).
    #[must_use]
    pub fn with_display_version(mut self, display_version: String) -> Self {
        self.display_version = display_version;
        self
    }

    /// Set the NACP cache-storage limits reported by [`ApplicationFunctions`]'s
    /// `GetCacheStorageMax` (cmd 29).
    #[must_use]
    pub const fn with_cache_storage_max(
        mut self,
        index_max: i32,
        data_and_journal_size_max: i64,
    ) -> Self {
        self.cache_storage_index_max = index_max;
        self.cache_storage_data_and_journal_size_max = data_and_journal_size_max;
        self
    }

    /// Set the applet resource user id reported by [`IWindowController`].
    #[must_use]
    pub const fn with_applet_resource_user_id(mut self, applet_resource_user_id: u64) -> Self {
        self.applet_resource_user_id = applet_resource_user_id;
        self
    }

    fn common_state_getter(&self) -> Box<dyn IpcService> {
        Box::new(CommonStateGetter::new(self.applet.clone()))
    }

    fn library_applet_creator(&self) -> Box<dyn IpcService> {
        Box::new(ILibraryAppletCreator::new(self.context.clone()))
    }

    fn application_functions(&self) -> Box<dyn IpcService> {
        // The preselected-user launch parameter: a configured one if any, else one
        // built from the selected account (the user that launched the game). A
        // game's `PopLaunchParameter` reads it to learn its account.
        let launch_parameter = self
            .launch_parameter
            .clone()
            .or_else(|| self.context.selected_user.map(make_launch_params));
        Box::new(
            ApplicationFunctions::new(
                launch_parameter,
                self.desired_language,
                self.display_version.clone(),
                Arc::clone(&self.save_data),
                Arc::clone(&self.program_id),
            )
            .with_cache_storage_max(
                self.cache_storage_index_max,
                self.cache_storage_data_and_journal_size_max,
            )
            .with_account_save_sizes(Arc::clone(&self.account_save_sizes))
            .with_user_channel(Arc::clone(&self.user_channel)),
        )
    }

    fn window_controller(&self) -> Box<dyn IpcService> {
        Box::new(IWindowController::new(self.applet_resource_user_id))
    }

    fn self_controller(&self) -> Box<dyn IpcService> {
        let mut ctrl = ISelfController::new(Arc::clone(&self.displays));
        if let Some(ref factory) = self.nvdrv_factory {
            ctrl = ctrl.with_nvdrv_factory(Arc::clone(factory));
        }
        if let Some(ref bridge) = self.gsv_bridge {
            ctrl = ctrl.with_gsv_bridge(Arc::clone(bridge));
        }
        Box::new(ctrl)
    }

    fn display_controller(&self) -> Box<dyn IpcService> {
        Box::new(IDisplayController::new(self.capture_buffer.clone()))
    }
}

/// The stateless controllers a proxy vends at commands 3 / 1000 (audio / debug).
/// The window / display controllers carry per-state data, so they stay
/// [`AppletProxyState`] methods.
fn audio_controller() -> Box<dyn IpcService> {
    Box::new(IAudioController::new())
}

fn debug_functions() -> Box<dyn IpcService> {
    Box::new(IDebugFunctions::new())
}

/// Stage `object` as the command's output sub-object (the server assigns it a
/// session handle), replying success.
fn vend(pending: &mut Vec<Box<dyn IpcService>>, object: Box<dyn IpcService>) -> ServiceReply {
    pending.push(object);
    ServiceReply::ok(vec![])
}

/// `appletOE` -- `IApplicationProxyService`: opens the application's applet proxy.
pub struct IApplicationProxyService {
    state: AppletProxyState,
    pending: Vec<Box<dyn IpcService>>,
}

impl IApplicationProxyService {
    /// Create the service over the shared applet proxy `state`.
    #[must_use]
    pub fn new(state: AppletProxyState) -> Self {
        Self {
            state,
            pending: Vec::new(),
        }
    }
}

impl IpcService for IApplicationProxyService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // OpenApplicationProxy (0) and Switch 2 (`Ounce`) variant (10).
            0 | 10 => vend(
                &mut self.pending,
                Box::new(IApplicationProxy::new(self.state.clone())),
            ),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `appletAE` -- `IAllSystemAppletProxiesService`: opens the system / library /
/// application applet proxies.
pub struct IAllSystemAppletProxiesService {
    state: AppletProxyState,
    pending: Vec<Box<dyn IpcService>>,
}

impl IAllSystemAppletProxiesService {
    /// Create the service over the shared applet proxy `state`.
    #[must_use]
    pub fn new(state: AppletProxyState) -> Self {
        Self {
            state,
            pending: Vec::new(),
        }
    }
}

impl IpcService for IAllSystemAppletProxiesService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // OpenSystemAppletProxy (100) and its newer-firmware variant (110, the
            // one the 22.1.0 home menu uses): both vend the system-applet proxy.
            // The 8-byte input is a reserved value; the caller's pid arrives via the
            // request's special header.
            100 | 110 => vend(
                &mut self.pending,
                Box::new(ISystemAppletProxy::new(self.state.clone())),
            ),
            // OpenLibraryAppletProxyOld (200) / OpenLibraryAppletProxy (201).
            200 | 201 => vend(
                &mut self.pending,
                Box::new(ILibraryAppletProxy::new(self.state.clone())),
            ),
            350 => vend(
                &mut self.pending,
                Box::new(IApplicationProxy::new(self.state.clone())),
            ),
            // GetSystemProcessCommonFunctions (newer firmware): common functions for
            // a system process (the home menu).
            450 => vend(
                &mut self.pending,
                Box::new(ISystemProcessCommonFunctions::new()),
            ),
            // Vends IAppletAlternativeFunctions (firmware 20.0.0+, no input); the home
            // menu opens it alongside the other system-process interfaces during init.
            460 => vend(
                &mut self.pending,
                Box::new(IAppletAlternativeFunctions::new()),
            ),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `ISystemProcessCommonFunctions` -- common functions for a system process (the
/// home menu), vended by `appletAE` `GetSystemProcessCommonFunctions` (command 450).
#[derive(Default)]
pub struct ISystemProcessCommonFunctions;

impl ISystemProcessCommonFunctions {
    /// Create the service.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl IpcService for ISystemProcessCommonFunctions {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        // The home menu opens this interface during init; its commands are filled in
        // as a booted guest reaches them (an unknown command is reported, as for any
        // service).
        ServiceReply::err(UNKNOWN_COMMAND)
    }
}

/// `IAppletAlternativeFunctions` -- alternative applet functions for a system
/// process, vended by `appletAE` command 460 (firmware 20.0.0+; absent upstream).
#[derive(Default)]
pub struct IAppletAlternativeFunctions;

impl IAppletAlternativeFunctions {
    /// Create the service.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl IpcService for IAppletAlternativeFunctions {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        // The home menu opens this interface during init; its commands are filled in
        // as a booted guest reaches them (an unknown command is reported, as for any
        // service).
        ServiceReply::err(UNKNOWN_COMMAND)
    }
}

/// `IHomeMenuFunctions` -- the home menu's lifecycle / general-channel functions,
/// vended by the system applet proxy's `GetHomeMenuFunctions` (command 20).
pub struct IHomeMenuFunctions {
    /// The general-channel pop event: handed to the home menu as a copy handle and
    /// signalled when a message is posted to the general channel. Nothing posts to
    /// the channel here, so it stays unsignalled (matching upstream).
    channel_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl IHomeMenuFunctions {
    /// Create the home-menu functions with a fresh general-channel event.
    #[must_use]
    pub fn new() -> Self {
        Self {
            channel_event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl Default for IHomeMenuFunctions {
    fn default() -> Self {
        Self::new()
    }
}

impl IpcService for IHomeMenuFunctions {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // RequestToGetForeground(): acknowledged (no observable HLE state, as
            // upstream -- the home menu is always the foreground system applet here).
            10 => ServiceReply::ok(vec![]),
            // GetPopFromGeneralChannelEvent() -> handle<copy>: hand back the general-
            // channel event (left unsignalled -- no general-channel messages exist).
            21 => {
                self.pending_events.push(self.channel_event.clone());
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `IGlobalStateController` -- global applet-state control, vended by the system
/// applet proxy's `GetGlobalStateController` (command 21).
#[derive(Default)]
pub struct IGlobalStateController;

impl IGlobalStateController {
    /// Create the service.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl IpcService for IGlobalStateController {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        // The home menu opens this interface during init; its commands are filled in
        // as a booted guest reaches them (an unknown command is reported, as for any
        // service).
        ServiceReply::err(UNKNOWN_COMMAND)
    }
}

/// `IApplicationCreator` -- creates application instances, vended by the system
/// applet proxy's `GetApplicationCreator` (command 22).
#[derive(Default)]
pub struct IApplicationCreator;

impl IApplicationCreator {
    /// Create the service.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl IpcService for IApplicationCreator {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        // The home menu opens this interface during init; its commands are filled in
        // as a booted guest reaches them (an unknown command is reported, as for any
        // service).
        ServiceReply::err(UNKNOWN_COMMAND)
    }
}

/// `IAppletCommonFunctions` -- common applet functions, vended by the system
/// applet proxy's `GetAppletCommonFunctions` (command 23).
#[derive(Default)]
pub struct IAppletCommonFunctions;

impl IAppletCommonFunctions {
    /// Create the service.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl IpcService for IAppletCommonFunctions {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // Command 350 (firmware 20.0.0+): the home menu calls it during init with
            // no input. Its name and semantics are undocumented (switchbrew lists the
            // command unnamed; libnx has no wrapper), so it is acknowledged as a no-op
            // -- no fabricated return value -- matching the HLE treatment of am
            // configuration commands that have no observable host state.
            350 => ServiceReply::ok(vec![]),
            // Other commands are filled in as a booted guest reaches them (reported as
            // unknown, as for any service).
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `IApplicationProxy` -- the application's applet proxy.
pub struct IApplicationProxy {
    state: AppletProxyState,
    pending: Vec<Box<dyn IpcService>>,
}

impl IApplicationProxy {
    /// Create the proxy over the shared applet proxy `state`.
    #[must_use]
    pub fn new(state: AppletProxyState) -> Self {
        Self {
            state,
            pending: Vec::new(),
        }
    }
}

/// `IPerformanceFunctions` -- Switch 2 (`Ounce`) CPU overclock query/control
/// interface vended by `IApplicationProxy` command 40.
#[derive(Default)]
pub struct IPerformanceFunctions {
    cpu_overclock_enabled: bool,
}

impl IpcService for IPerformanceFunctions {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // IsCpuOverclockEnabled() -> bool.
            0 => ServiceReply::ok(vec![u8::from(self.cpu_overclock_enabled)]),
            // SetCpuOverclockEnabled(bool).
            1 => {
                self.cpu_overclock_enabled = ctx.input.first().is_some_and(|&b| b != 0);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `IGraphicsScalingParametersFunctions` -- Switch 2 (`Ounce`) dynamic
/// graphics scaling parameters interface vended by `IApplicationProxy`
/// command 60 (`GetGraphicsScalingParametersFunctions`).
#[derive(Default)]
pub struct IGraphicsScalingParametersFunctions {
    notify_enabled: bool,
}

impl IpcService for IGraphicsScalingParametersFunctions {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetGraphicsScalingParameters() -> (u32 scale_percent, u32 unk1, u32 unk2).
            // The Switch 2 SDK (`nn::oe::GetCurrentGraphicsScale`) validates
            // the first word as 10, 20, or 30 (scale 0/1/2) and aborts otherwise.
            10 => {
                let mut out = Vec::with_capacity(12);
                out.extend_from_slice(&10u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                ServiceReply::ok(out)
            }
            // Debug scaling overrides (1000..=1040): acknowledged no-ops.
            1000 | 1010 | 1020 | 1030 | 1040 => ServiceReply::ok(vec![]),
            // SetGraphicsScaleChangedNotificationEnabled(bool).
            1050 => {
                self.notify_enabled = ctx.input.first().is_some_and(|&b| b != 0);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl IpcService for IApplicationProxy {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 => vend(&mut self.pending, self.state.common_state_getter()),
            1 => vend(&mut self.pending, self.state.self_controller()),
            2 => vend(&mut self.pending, self.state.window_controller()),
            3 => vend(&mut self.pending, audio_controller()),
            4 => vend(&mut self.pending, self.state.display_controller()),
            11 => vend(&mut self.pending, self.state.library_applet_creator()),
            20 => vend(&mut self.pending, self.state.application_functions()),
            // Switch 2 (`Ounce`): GetPerformanceFunctions (40),
            // GetGraphicsScalingParametersFunctions (60).
            40 => vend(&mut self.pending, Box::<IPerformanceFunctions>::default()),
            60 => vend(
                &mut self.pending,
                Box::<IGraphicsScalingParametersFunctions>::default(),
            ),
            1000 => vend(&mut self.pending, debug_functions()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `ILibraryAppletProxy` -- a library applet's applet proxy.
pub struct ILibraryAppletProxy {
    state: AppletProxyState,
    pending: Vec<Box<dyn IpcService>>,
}

impl ILibraryAppletProxy {
    /// Create the proxy over the shared applet proxy `state`.
    #[must_use]
    pub fn new(state: AppletProxyState) -> Self {
        Self {
            state,
            pending: Vec::new(),
        }
    }
}

impl IpcService for ILibraryAppletProxy {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 => vend(&mut self.pending, self.state.common_state_getter()),
            1 => vend(&mut self.pending, self.state.self_controller()),
            2 => vend(&mut self.pending, self.state.window_controller()),
            3 => vend(&mut self.pending, audio_controller()),
            4 => vend(&mut self.pending, self.state.display_controller()),
            11 => vend(&mut self.pending, self.state.library_applet_creator()),
            // OpenLibraryAppletSelfAccessor (20): vends `ILibraryAppletSelfAccessor`
            // (Ryubing #79 & #96: `PopInData`, `PushOutData`, `ExitProcessAndReturn`,
            // `GetLibraryAppletInfo`, `GetCallerAppletIdentityInfo`).
            20 => {
                let program_id = *self.state.program_id.lock();
                vend(
                    &mut self.pending,
                    Box::new(ILibraryAppletSelfAccessor::new(program_id)),
                )
            }
            // GetAppletCommonFunctions (21): the same interface the system-applet
            // proxy vends at command 23.
            21 => vend(&mut self.pending, Box::new(IAppletCommonFunctions::new())),
            1000 => vend(&mut self.pending, debug_functions()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `ILibraryAppletSelfAccessor` -- a library applet's self-accessor interface
/// vended by [`ILibraryAppletProxy`] command 20.
///
/// Mirrors C# `LibraryAppletSelfAccessor` (including Ryubing Canary `#79`
/// `PushOutData` and `#96` `ExitProcessAndReturn`).
pub struct ILibraryAppletSelfAccessor {
    applet_id: u32,
    library_applet_mode: u32,
    input_data: VecDeque<Vec<u8>>,
    pending: Vec<Box<dyn IpcService>>,
}

impl ILibraryAppletSelfAccessor {
    /// `MiiEdit` system library applet program ID.
    const MII_EDIT_PROGRAM_ID: u64 = 0x0100_0000_0000_1009;
    /// `QLaunch` (Home Menu) system applet title ID.
    const QLAUNCH_TITLE_ID: u64 = 0x0100_0000_0000_1000;
    /// `AmResult::NotAvailable` (module 128, desc 2).
    const RC_NOT_AVAILABLE: u32 = crate::services::result(128, 2);
    /// `AmResult::NullObject` (module 128, desc 518).
    const RC_NULL_OBJECT: u32 = crate::services::result(128, 518);

    /// Creates a self-accessor for `program_id`.
    ///
    /// When `program_id` is `MiiEdit` (`0x0100000000001009`), seeds the standard
    /// 0x100-byte `MiiEdit` startup input block just like upstream C#.
    #[must_use]
    pub fn new(program_id: u64) -> Self {
        let mut input_data = VecDeque::new();
        let (applet_id, library_applet_mode) = if program_id == Self::MII_EDIT_PROGRAM_ID {
            let mut mii_edit_input = vec![0u8; 0x100];
            mii_edit_input[0] = 0x03;
            input_data.push_back(mii_edit_input);
            (AppletId::MiiEdit as u32, 0u32) // LibraryAppletMode::AllForeground = 0
        } else {
            (0u32, 0u32)
        };
        Self {
            applet_id,
            library_applet_mode,
            input_data,
            pending: Vec::new(),
        }
    }
}

impl IpcService for ILibraryAppletSelfAccessor {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_with_memory(ctx, &[], None)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
        _memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            // PopInData(0) -> object<IStorage>
            0 => {
                let Some(data) = self.input_data.pop_front() else {
                    return ServiceReply::err(Self::RC_NOT_AVAILABLE);
                };
                if data.is_empty() {
                    return ServiceReply::err(Self::RC_NOT_AVAILABLE);
                }
                self.pending.push(Box::new(IStorage::new(data, true)));
                ServiceReply::ok(vec![])
            }
            // PushOutData(1)(object<IStorage>) (Ryubing #79)
            1 => {
                let Some(data) = in_objects
                    .first()
                    .and_then(|obj| obj.as_any())
                    .and_then(|any| any.downcast_ref::<IStorage>())
                    .map(IStorage::data)
                else {
                    return ServiceReply::err(Self::RC_NULL_OBJECT);
                };
                if data.is_empty() {
                    return ServiceReply::err(Self::RC_NULL_OBJECT);
                }
                self.input_data.push_back(data);
                ServiceReply::ok(vec![])
            }
            // ExitProcessAndReturn(10) (Ryubing #96)
            10 => ServiceReply::ok(vec![]),
            // GetLibraryAppletInfo(11) -> LibraryAppletInfo { AppletId(u32), Mode(u32) }
            11 => {
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&self.applet_id.to_le_bytes());
                out.extend_from_slice(&self.library_applet_mode.to_le_bytes());
                ServiceReply::ok(out)
            }
            // GetCallerAppletIdentityInfo(14) -> AppletIdentifyInfo { AppletId(u32), pad(4), TitleId(u64) }
            14 => {
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&(AppletId::QLaunch as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&Self::QLAUNCH_TITLE_ID.to_le_bytes());
                ServiceReply::ok(out)
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `ISystemAppletProxy` -- the system applet's (home menu's) applet proxy.
pub struct ISystemAppletProxy {
    state: AppletProxyState,
    pending: Vec<Box<dyn IpcService>>,
}

impl ISystemAppletProxy {
    /// Create the proxy over the shared applet proxy `state`.
    #[must_use]
    pub fn new(state: AppletProxyState) -> Self {
        Self {
            state,
            pending: Vec::new(),
        }
    }
}

impl IpcService for ISystemAppletProxy {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 => vend(&mut self.pending, self.state.common_state_getter()),
            1 => vend(&mut self.pending, self.state.self_controller()),
            2 => vend(&mut self.pending, self.state.window_controller()),
            3 => vend(&mut self.pending, audio_controller()),
            4 => vend(&mut self.pending, self.state.display_controller()),
            11 => vend(&mut self.pending, self.state.library_applet_creator()),
            // The system-applet-only interfaces (the home menu reaches these through
            // its system-applet proxy):
            //   20 GetHomeMenuFunctions / 21 GetGlobalStateController
            //   22 GetApplicationCreator / 23 GetAppletCommonFunctions
            20 => vend(&mut self.pending, Box::new(IHomeMenuFunctions::new())),
            21 => vend(&mut self.pending, Box::new(IGlobalStateController::new())),
            22 => vend(&mut self.pending, Box::new(IApplicationCreator::new())),
            23 => vend(&mut self.pending, Box::new(IAppletCommonFunctions::new())),
            1000 => vend(&mut self.pending, debug_functions()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AppletProxyState, DEFAULT_LANGUAGE_CODE, IAllSystemAppletProxiesService,
        IApplicationProxyService,
    };
    use crate::applets::{AppletContext, AppletId};
    use crate::services::am::{af_command, csg_command};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};
    use std::sync::{Arc, Mutex};

    fn state() -> AppletProxyState {
        let applet = Arc::new(Mutex::new(crate::services::am::AppletStateMachine::new()));
        AppletProxyState::new(applet, AppletContext::new())
    }

    fn call(svc: &mut dyn IpcService, command_id: u32, input: &[u8]) -> super::ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id,
            input,
            request: &request,
        })
    }

    /// `appletOE` opens an application proxy that vends the common-state-getter,
    /// the library-applet-creator and the application-functions sub-interfaces,
    /// each reachable and answering on its own object.
    #[test]
    fn application_proxy_vends_the_ported_sub_interfaces() {
        let mut service = IApplicationProxyService::new(state());

        // OpenApplicationProxy -> IApplicationProxy.
        assert_eq!(call(&mut service, 0, &[]).result, 0);
        let mut proxy = service
            .take_pending_objects()
            .pop()
            .expect("application proxy");

        // GetCommonStateGetter (0): the vended object answers GetOperationMode
        // (Docked = 1, the C# reference default `EnableDockedMode = true`).
        assert_eq!(call(proxy.as_mut(), 0, &[]).result, 0);
        let mut csg = proxy
            .take_pending_objects()
            .pop()
            .expect("common state getter");
        assert_eq!(
            call(csg.as_mut(), csg_command::GET_OPERATION_MODE, &[]).output,
            vec![1]
        );

        // GetApplicationFunctions (20): the vended object reports the language.
        assert_eq!(call(proxy.as_mut(), 20, &[]).result, 0);
        let mut af = proxy
            .take_pending_objects()
            .pop()
            .expect("application functions");
        assert_eq!(
            call(af.as_mut(), af_command::GET_DESIRED_LANGUAGE, &[]).output,
            DEFAULT_LANGUAGE_CODE.to_le_bytes()
        );

        // GetLibraryAppletCreator (11): the vended creator builds an accessor.
        assert_eq!(call(proxy.as_mut(), 11, &[]).result, 0);
        let mut creator = proxy
            .take_pending_objects()
            .pop()
            .expect("library applet creator");
        let mut args = Vec::new();
        args.extend_from_slice(&(AppletId::Error as u32).to_le_bytes());
        args.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(call(creator.as_mut(), 0, &args).result, 0);
        assert_eq!(creator.take_pending_objects().len(), 1);
    }

    /// The application proxy vends each controller sub-interface, and the vended
    /// object answers on its own handle.
    #[test]
    fn application_proxy_vends_the_controllers() {
        let mut service = IApplicationProxyService::new(state());
        assert_eq!(call(&mut service, 0, &[]).result, 0);
        let mut proxy = service
            .take_pending_objects()
            .pop()
            .expect("application proxy");

        // GetSelfController (1): CreateManagedDisplayLayer reports a layer id.
        assert_eq!(call(proxy.as_mut(), 1, &[]).result, 0);
        let mut sc = proxy.take_pending_objects().pop().expect("self controller");
        assert_eq!(call(sc.as_mut(), 40, &[]).output, 1u64.to_le_bytes());

        // GetWindowController (2): GetAppletResourceUserId reports the default id.
        assert_eq!(call(proxy.as_mut(), 2, &[]).result, 0);
        let mut wc = proxy
            .take_pending_objects()
            .pop()
            .expect("window controller");
        assert_eq!(
            call(wc.as_mut(), 1, &[]).output,
            super::DEFAULT_APPLET_RESOURCE_USER_ID.to_le_bytes()
        );

        // GetAudioController (3): the master volume defaults to 1.0.
        assert_eq!(call(proxy.as_mut(), 3, &[]).result, 0);
        let mut ac = proxy
            .take_pending_objects()
            .pop()
            .expect("audio controller");
        assert_eq!(call(ac.as_mut(), 1, &[]).output, 1.0f32.to_le_bytes());

        // GetDisplayController (4): the capture buffer can be acquired.
        assert_eq!(call(proxy.as_mut(), 4, &[]).result, 0);
        let mut dc = proxy
            .take_pending_objects()
            .pop()
            .expect("display controller");
        assert_eq!(call(dc.as_mut(), 16, &[]).result, 0);

        // GetDebugFunctions (1000): vends an object (with no production commands).
        assert_eq!(call(proxy.as_mut(), 1000, &[]).result, 0);
        assert_eq!(proxy.take_pending_objects().len(), 1);
    }

    /// `appletAE` opens a library-applet proxy that reaches the library-applet
    /// creator -- the path a library applet uses to launch a nested applet.
    #[test]
    fn library_applet_proxy_reaches_the_creator() {
        let mut service = IAllSystemAppletProxiesService::new(state());

        // OpenLibraryAppletProxy (201) -> ILibraryAppletProxy.
        assert_eq!(call(&mut service, 201, &[]).result, 0);
        let mut proxy = service
            .take_pending_objects()
            .pop()
            .expect("library applet proxy");

        // GetLibraryAppletCreator (11) -> ILibraryAppletCreator.
        assert_eq!(call(proxy.as_mut(), 11, &[]).result, 0);
        assert_eq!(proxy.take_pending_objects().len(), 1);

        // GetAppletCommonFunctions (21) -> IAppletCommonFunctions (the same
        // interface the system-applet proxy vends at 23); it acks command 350.
        assert_eq!(call(proxy.as_mut(), 21, &[]).result, 0);
        let mut acf = proxy
            .take_pending_objects()
            .pop()
            .expect("applet common functions");
        assert_eq!(call(acf.as_mut(), 350, &[]).result, 0);
    }

    /// `appletAE` opens each proxy kind (system [100 and its newer-firmware variant
    /// 110, which the 22.1.0 home menu uses] / library / application).
    #[test]
    fn all_system_applet_proxies_open_each_proxy_kind() {
        let mut service = IAllSystemAppletProxiesService::new(state());
        for open in [100, 110, 200, 201, 350] {
            assert_eq!(call(&mut service, open, &[]).result, 0, "open {open}");
            assert_eq!(
                service.take_pending_objects().len(),
                1,
                "open {open} vends a proxy"
            );
        }
        // An unknown open command is rejected.
        assert_eq!(call(&mut service, 999, &[]).result, super::UNKNOWN_COMMAND);
    }

    /// `appletAE` `GetSystemProcessCommonFunctions` (450) vends the system-process
    /// common-functions interface -- the home menu opens it during init.
    #[test]
    fn all_system_applet_proxies_vend_system_process_common_functions() {
        let mut service = IAllSystemAppletProxiesService::new(state());
        assert_eq!(call(&mut service, 450, &[]).result, 0);
        assert_eq!(
            service.take_pending_objects().len(),
            1,
            "GetSystemProcessCommonFunctions vends an object"
        );
    }

    /// `appletAE` command 460 (firmware 20.0.0+) vends the applet-alternative-functions
    /// interface -- another interface the home menu opens during init.
    #[test]
    fn all_system_applet_proxies_vend_applet_alternative_functions() {
        let mut service = IAllSystemAppletProxiesService::new(state());
        assert_eq!(call(&mut service, 460, &[]).result, 0);
        assert_eq!(
            service.take_pending_objects().len(),
            1,
            "command 460 vends an object"
        );
    }

    /// The system-applet proxy (the home menu's) vends the system-applet-only
    /// interfaces upstream's proxy has: home-menu functions (20), global-state
    /// controller (21), application creator (22), applet-common functions (23).
    #[test]
    fn system_applet_proxy_vends_the_system_only_interfaces() {
        let mut service = IAllSystemAppletProxiesService::new(state());
        assert_eq!(call(&mut service, 100, &[]).result, 0);
        let mut proxy = service
            .take_pending_objects()
            .pop()
            .expect("system applet proxy");
        for cmd in [20, 21, 22, 23] {
            assert_eq!(call(proxy.as_mut(), cmd, &[]).result, 0, "GetXxx {cmd}");
            assert_eq!(
                proxy.take_pending_objects().len(),
                1,
                "command {cmd} vends an object"
            );
        }
    }

    /// `IHomeMenuFunctions` acknowledges `RequestToGetForeground` (10) and hands the
    /// general-channel event back as a copy handle (`GetPopFromGeneralChannelEvent`,
    /// 21).
    #[test]
    fn home_menu_functions_vend_the_general_channel_event() {
        let mut hmf = super::IHomeMenuFunctions::new();
        assert_eq!(call(&mut hmf, 10, &[]).result, 0);
        assert_eq!(call(&mut hmf, 21, &[]).result, 0);
        assert_eq!(
            hmf.take_pending_events().len(),
            1,
            "general-channel event handed back"
        );
    }

    /// `IAppletCommonFunctions` acknowledges command 350 (firmware 20.0.0+, no input)
    /// as a no-op; an unmodelled command is still reported as unknown.
    #[test]
    fn applet_common_functions_acknowledges_command_350() {
        let mut acf = super::IAppletCommonFunctions::new();
        let reply = call(&mut acf, 350, &[]);
        assert_eq!(reply.result, 0);
        assert!(reply.output.is_empty(), "command 350 returns no output");
        assert_eq!(call(&mut acf, 999, &[]).result, super::UNKNOWN_COMMAND);
    }

    /// `ILibraryAppletProxy` command 20 vends `ILibraryAppletSelfAccessor`,
    /// supporting `PopInData` (0), `PushOutData` (1), `ExitProcessAndReturn` (10),
    /// `GetLibraryAppletInfo` (11), and `GetCallerAppletIdentityInfo` (14).
    #[test]
    fn library_applet_proxy_vends_self_accessor_with_canary_commands() {
        let save = Arc::new(crate::services::save_data::SaveDataStore::new(
            std::env::temp_dir().join(format!("ryujinx-amproxy-test-{}", std::process::id())),
        ));
        let pid = Arc::new(parking_lot::Mutex::new(0x0100_0000_0000_1009_u64));
        let mut service = IAllSystemAppletProxiesService::new(state().with_save_data(save, pid));

        // OpenLibraryAppletProxy (200) -> ILibraryAppletProxy.
        assert_eq!(call(&mut service, 200, &[]).result, 0);
        let mut proxy = service
            .take_pending_objects()
            .pop()
            .expect("library applet proxy");

        // OpenLibraryAppletSelfAccessor (20) -> ILibraryAppletSelfAccessor.
        assert_eq!(call(proxy.as_mut(), 20, &[]).result, 0);
        let mut self_acc = proxy
            .take_pending_objects()
            .pop()
            .expect("library applet self accessor");

        // PopInData (0) returns MiiEdit's initial 0x100-byte input block.
        assert_eq!(call(self_acc.as_mut(), 0, &[]).result, 0);
        let in_storage = self_acc.take_pending_objects().pop().expect("IStorage");
        let bytes = in_storage
            .as_any()
            .and_then(|a| a.downcast_ref::<super::IStorage>())
            .expect("downcast IStorage")
            .data();
        assert_eq!(bytes.len(), 0x100);
        assert_eq!(bytes[0], 0x03);

        // PushOutData (1) with null object returns NullObject, with non-empty IStorage succeeds.
        let req = HipcMessage::default();
        assert_eq!(
            self_acc
                .dispatch_with_memory(
                    &ServiceContext {
                        command_id: 1,
                        input: &[],
                        request: &req,
                    },
                    &[],
                    None,
                )
                .result,
            super::ILibraryAppletSelfAccessor::RC_NULL_OBJECT
        );
        let out_storage = super::IStorage::new(vec![0xAA, 0xBB, 0xCC], false);
        assert_eq!(
            self_acc
                .dispatch_with_memory(
                    &ServiceContext {
                        command_id: 1,
                        input: &[],
                        request: &req,
                    },
                    &[&out_storage],
                    None,
                )
                .result,
            0
        );

        // ExitProcessAndReturn (10) succeeds cleanly.
        assert_eq!(call(self_acc.as_mut(), 10, &[]).result, 0);

        // GetLibraryAppletInfo (11) returns MiiEdit applet id + AllForeground (0).
        let info = call(self_acc.as_mut(), 11, &[]);
        assert_eq!(info.result, 0);
        assert_eq!(
            u32::from_le_bytes(info.output[0..4].try_into().unwrap()),
            AppletId::MiiEdit as u32
        );
        assert_eq!(u32::from_le_bytes(info.output[4..8].try_into().unwrap()), 0);

        // GetCallerAppletIdentityInfo (14) reports QLaunch + title id.
        let caller = call(self_acc.as_mut(), 14, &[]);
        assert_eq!(caller.result, 0);
        assert_eq!(
            u32::from_le_bytes(caller.output[0..4].try_into().unwrap()),
            AppletId::QLaunch as u32
        );
        assert_eq!(
            u64::from_le_bytes(caller.output[8..16].try_into().unwrap()),
            0x0100_0000_0000_1000
        );
    }

    #[test]
    fn resolve_desired_language_respects_supported_flag() {
        use super::resolve_desired_language;
        let en_us = u64::from_le_bytes(*b"en-US\0\0\0");
        let en_gb = u64::from_le_bytes(*b"en-GB\0\0\0");
        let ja = u64::from_le_bytes(*b"ja\0\0\0\0\0\0");

        // Zero / no NACP -> default en-US.
        assert_eq!(resolve_desired_language(en_us, 0), en_us);
        // AmericanEnglish (bit 0) supported -> en-US.
        assert_eq!(resolve_desired_language(en_us, 0b111), en_us);
        // BritishEnglish + Japanese (no AmericanEnglish, e.g. Xenoblade Chronicles 3) -> en-GB.
        assert_eq!(resolve_desired_language(en_us, 0b110), en_gb);
        // Japanese-only title -> ja.
        assert_eq!(resolve_desired_language(en_us, 1 << 2), ja);
        // Only out-of-range bits -> default en-US.
        assert_eq!(resolve_desired_language(en_us, 1 << 30), en_us);
    }

    #[test]
    fn resolve_desired_language_prefers_the_system_language() {
        use super::{DEFAULT_LANGUAGE_CODE, resolve_desired_language, system_language_code};
        let ja = system_language_code("Japanese").expect("a known language");
        assert_eq!(ja, u64::from_le_bytes(*b"ja\0\0\0\0\0\0"));

        // Supported, or no NACP: the language the user picked.
        assert_eq!(resolve_desired_language(ja, 0b111), ja);
        assert_eq!(resolve_desired_language(ja, 0), ja);
        // Unsupported: the title's first language.
        assert_eq!(resolve_desired_language(ja, 0b11), DEFAULT_LANGUAGE_CODE);

        assert_eq!(
            system_language_code("SimplifiedChinese"),
            Some(u64::from_le_bytes(*b"zh-Hans\0"))
        );
        assert_eq!(system_language_code("Klingon"), None);
    }
}
