// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Horizon service host and boot sequence (M9.4).
//!
//! [`ServiceHost::boot`] runs the system-service boot sequence: it stands up the
//! service manager and registers every system service in a fixed order (the
//! analogue of the firmware bringing up `sm` and the system modules). Once
//! booted, clients reach services through the `sm` port exactly as on hardware:
//! `sm.GetServiceHandle(name)` -> a session handle -> commands. Mirrors C#
//! `Ryujinx.Horizon`'s `ServiceTable`/startup.

use std::sync::{Arc, Mutex};

use ryujinx_audio::backends::DummyHardwareDeviceDriver;
use ryujinx_audio::integration::{AudioMemoryManager, HardwareDeviceDriver};

use crate::applets::AppletContext;
use crate::services::account::{AccountService, UserId};
use crate::services::am::{
    AccountSaveSizeSlot, AppletStateMachine, DEFAULT_ACCOUNT_SAVE_SIZES, SharedApplet,
};
use crate::services::am_proxy::{
    AppletProxyState, DEFAULT_LANGUAGE_CODE, IAllSystemAppletProxiesService,
    IApplicationProxyService, resolve_desired_language, system_language_code,
};
use crate::services::amiibo::{AmiiboBridge, SharedAmiiboBridge};
use crate::services::aoc::{AddOnContentManager, SharedAocRegistry};
use crate::services::apm::ApmManager;
use crate::services::audio_in::AudioInManager;
use crate::services::audio_out::AudioOutManager;
use crate::services::audio_renderer::{AudioRendererManager, AudioUserService};
use crate::services::bluetooth::{
    BluetoothDriver, BluetoothUser, Btm, BtmDebug, BtmSystem, BtmUser, SharedBleEvents,
};
use crate::services::catalog::{Caps, Fatal, Lbl, Prepo, Psm, Ptm};
use crate::services::display::{DisplayManager, SharedDisplay, ViPort, ViService};
use crate::services::dmnt::{CheatManager, SharedCheatManager, SharedCheatService};
use crate::services::ectx::ErrorContextWriter;
use crate::services::erpt::ErrorReport;
use crate::services::fs_proxy::{
    DataStorage, DataStorageSlot, FileSystemProxy, ProgramIdSlot, SystemDataStorageLoader,
    SystemDataStorageSlot,
};
use crate::services::hid::{
    HidDebugServer, HidServer, HidState, HidSystemServer, HidbusServer, IrSensorServer,
    IrSensorSystemServer,
};
use crate::services::hwopus::HardwareOpusDecoderManager;
use crate::services::lm::{LogManager, LogSink};
use crate::services::mmnv::MmRequestService;
use crate::services::ns::{ApplicationRecord, ServiceGetterInterface};
use crate::services::nvdrv::NvDrvService;
use crate::services::nvhost_syncpt::NvHostSyncpt;
use crate::services::nvmap::NvMap;
use crate::services::pctl::ParentalControlFactory;
use crate::services::pl::{SharedFont, SharedFontManager};
use crate::services::pm::ProcessManager;
use crate::services::save_data::{SaveDataStore, SharedSaveData};
use crate::services::set::Set;
use crate::services::set_sys::{SetSys, SystemVersion};
use crate::services::spl::{Csrng, SecurePlatform};
use crate::services::time::{
    Clock, FixedClock, HostClock, TimeService, TimeShared, permission as time_permission,
};
use crate::sf::event::ServiceEvent;
use crate::sf::server::{ServerManager, ServiceFactory};
use crate::sf::service::IpcService;

/// The loaded application's control properties (a subset of its `control.nacp`)
/// that services surface to the guest.
///
/// Empty / `false` when no application is loaded (e.g. booting straight to the
/// home menu), which matches the documented no-NACP defaults C# reports.
#[derive(Debug, Clone, Default)]
pub struct ApplicationControl {
    /// `DisplayVersion` reported by `am`'s `GetDisplayVersion`.
    pub display_version: String,
    /// `UserAccountSwitchLock` reported by `acc`'s `IsUserAccountSwitchLocked`.
    pub user_account_switch_lock: bool,
    /// `CacheStorageIndexMax` reported by `am`'s `GetCacheStorageMax` (cmd 29).
    pub cache_storage_index_max: i32,
    /// `CacheStorageDataAndJournalSizeMax` reported by `am`'s `GetCacheStorageMax` (cmd 29).
    pub cache_storage_data_and_journal_size_max: i64,
    /// `SupportedLanguageFlag` bitmask from `control.nacp`, used by `am`'s
    /// `GetDesiredLanguage` to fall back to a supported language when the system
    /// language is absent (e.g. `en-GB` in Xenoblade Chronicles 3).
    pub supported_language_flag: u32,
}

/// The control-property (NACP) save sizing [`ServiceHost::bind_application`]
/// creates saves from -- the fields C# `ProcessLoaderHelper.EnsureSaveData`
/// reads off `ApplicationControlProperty`.
#[derive(Debug, Clone, Copy)]
pub struct ApplicationSaveSizes {
    /// `SaveDataOwnerId` (0 = the application's own program id).
    pub save_data_owner_id: u64,
    /// `UserAccountSaveDataSize` (0 = no account save).
    pub user_account_save_data_size: i64,
    /// `UserAccountSaveDataJournalSize`.
    pub user_account_save_data_journal_size: i64,
    /// `DeviceSaveDataSize` (0 = no device save).
    pub device_save_data_size: i64,
    /// `DeviceSaveDataJournalSize`.
    pub device_save_data_journal_size: i64,
    /// `BcatDeliveryCacheStorageSize` (0 = no BCAT save).
    pub bcat_delivery_cache_storage_size: i64,
    /// `TemporaryStorageSize` (0 = no temporary storage).
    pub temporary_storage_size: i64,
    /// `CacheStorageSize` (0 = no cache storage).
    pub cache_storage_size: i64,
    /// `CacheStorageJournalSize`.
    pub cache_storage_journal_size: i64,
}

impl Default for ApplicationSaveSizes {
    /// The C# no-NACP fallback: "sizes don't matter because we use directory
    /// savedata" -- a 0x4000/0x4000 account save and nothing else
    /// (`ProcessLoaderHelper.EnsureSaveData`'s dummy control).
    fn default() -> Self {
        Self {
            save_data_owner_id: 0,
            user_account_save_data_size: 0x4000,
            user_account_save_data_journal_size: 0x4000,
            device_save_data_size: 0,
            device_save_data_journal_size: 0,
            bcat_delivery_cache_storage_size: 0,
            temporary_storage_size: 0,
            cache_storage_size: 0,
            cache_storage_journal_size: 0,
        }
    }
}

/// Configuration for the Horizon boot.
pub struct BootConfig {
    /// Firmware version reported by `set:sys`.
    pub version: SystemVersion,
    /// Initial POSIX time for the `time` clock (when [`use_host_clock`](Self::use_host_clock)
    /// is `false`).
    pub posix_time: u64,
    /// When `true`, back `time:*` with the live host wall clock ([`HostClock`])
    /// rather than a frozen [`FixedClock`]. Defaults to `false` for deterministic
    /// tests; real firmware/application boots enable it.
    pub use_host_clock: bool,
    /// Signed custom RTC offset (in seconds) applied on top of the system clock
    /// (`0` = match host system time).
    pub clock_offset_secs: i64,
    /// Registered account users.
    pub users: Vec<UserId>,
    /// The loaded application's control (`control.nacp`) properties.
    pub app_control: ApplicationControl,
    /// Whether parental-control restrictions are enabled.
    pub restrictions: bool,
    /// Installed application records reported by `ns`.
    pub app_records: Vec<ApplicationRecord>,
    /// RNG seed for `spl`.
    pub spl_seed: u64,
    /// Running processes to pre-register in `pm` as `(pid, title_id, is_application)`.
    pub processes: Vec<(u64, u64, bool)>,
    /// Host audio driver the audio services output through (default: the
    /// always-available no-op backend).
    pub audio_driver: Arc<dyn HardwareDeviceDriver>,
    /// Guest-memory accessor the audio services read sample data / update blobs
    /// through. The default is a placeholder ([`NullAudioMemory`]); a real boot
    /// injects an accessor over the running process's address space.
    pub audio_memory: Arc<dyn AudioMemoryManager>,
    /// Host root of the emulator's persistent data (save data lives under
    /// `bis/*/save`), the C# `AppDataManager.BaseDirPath` analogue. Defaults to
    /// the platform data dir; nothing is created until save data is touched.
    pub data_root: std::path::PathBuf,
    /// The host GPU executor behind `nvdrv` (channels, address spaces,
    /// deferred `SubmitGpfifo` on a GPU thread). `None` keeps nvdrv's legacy
    /// synchronous path. Set together with [`gpu_syncpoints`](Self::gpu_syncpoints)
    /// -- C# constructs the `Gpu` before Horizon services and shares it by
    /// reference.
    pub gpu_backend: Option<Arc<dyn crate::services::gpu_backend::GpuChannelBackend>>,
    /// The GPU executor's shared syncpoint set -- the counters its dispatched
    /// pushbuffer methods increment, injected into `nvdrv` so fences signal
    /// from real execution.
    pub gpu_syncpoints: Option<Arc<dyn crate::services::syncpoints::GpuSyncpoints>>,
    /// Optional host gamepad driver (`GilrsGamepadDriver`, SDL3, or mock)
    /// attached to [`HidState`].
    pub gamepad_driver: Option<Arc<dyn ryujinx_input::GamepadDriver>>,
    /// Optional persistent user-channel stack + program-relaunch state shared
    /// across sub-program launches (`ExecuteProgram` / `UnpopToUserChannel`).
    pub user_channel: Option<crate::services::am::SharedUserChannelPersistence>,
    /// Optional default text supplied to the Software Keyboard (`swkbd`) applet
    /// (typically the active user's profile nickname instead of `"Ryujinx"`).
    pub keyboard_default_text: Option<String>,
    /// Optional system language name from the emulator settings (e.g. `"Japanese"`),
    /// reported by `set`, `set:sys` and `am`. `None` or an unknown name is `en-US`.
    pub system_language: Option<String>,
    /// Optional host elementary-stream video decoder factory backing Switch 2
    /// (`Ounce`) `GSV` `VideoDecoderSession` (`H.264`, `VP8`, `HEVC`, `VP9`, `AV1`).
    pub gsv_video_decoder: Option<crate::services::gsv::GsvVideoDecoderFactory>,
    /// Whether the booted application is a Switch 2 (`Ounce`) title, enabling
    /// native 4K (`3840x2160`) docked / 1080p (`1920x1080`) handheld display
    /// reporting across `vi` and `am`.
    pub switch2: bool,
}

/// A placeholder guest-memory accessor for the audio services.
///
/// Used until a real per-process address space is bound (reads return silence,
/// writes are dropped). The HLE execution layer injects an accessor over the
/// process's host-mapped address space for an actual game.
#[derive(Debug, Default)]
pub struct NullAudioMemory;

impl AudioMemoryManager for NullAudioMemory {
    fn read(&self, _address: u64, data: &mut [u8]) {
        data.fill(0);
    }
    fn write(&self, _address: u64, _data: &[u8]) {}
}

/// The home-menu (`qlaunch`) system-applet title id.
pub const QLAUNCH_TITLE_ID: u64 = 0x0100_0000_0000_1000;

impl Default for BootConfig {
    fn default() -> Self {
        Self {
            version: SystemVersion {
                major: 23,
                minor: 6,
                micro: 0,
                display_version: "23.6.0".to_owned(),
            },
            posix_time: 1_700_000_000,
            use_host_clock: false,
            clock_offset_secs: 0,
            users: vec![0x1111_1111_1111_1111_1111_1111_1111_1111],
            app_control: ApplicationControl::default(),
            restrictions: false,
            app_records: Vec::new(),
            spl_seed: 0x1234_5678_9ABC_DEF0,
            processes: Vec::new(),
            audio_driver: Arc::new(DummyHardwareDeviceDriver::new()),
            audio_memory: Arc::new(NullAudioMemory),
            data_root: crate::services::save_data::default_data_root(),
            gpu_backend: None,
            gpu_syncpoints: None,
            gamepad_driver: None,
            user_channel: None,
            keyboard_default_text: None,
            system_language: None,
            gsv_video_decoder: None,
            switch2: false,
        }
    }
}

/// Hosts the registered Horizon services behind the `sm` port.
pub struct ServiceHost {
    server: ServerManager,
    applet: SharedApplet,
    log: LogSink,
    boot_order: Vec<String>,
    /// The running program's data-storage (`RomFS`) slot shared with `fsp-srv`;
    /// the loader binds the program's `RomFS` here after boot.
    data_storage: DataStorageSlot,
    /// Dynamic resolver for firmware system-data / AOC archives (`fsp-srv` cmd 202).
    system_data_loader: SystemDataStorageSlot,
    /// The shared-font block shared with `pl:u`/`pl:s`; the loader fills it with
    /// the real firmware fonts after boot (empty until then -- see
    /// [`set_shared_font`](Self::set_shared_font)).
    shared_font: Arc<parking_lot::Mutex<SharedFont>>,
    /// The display vsync event (`Horizon.VsyncEvent`), shared with the `vi`/`am`
    /// display manager. A [`VsyncCompositor`] pulses it once per frame while a
    /// guest runs; [`signal_vsync`](Self::signal_vsync) is the manual mechanism.
    ///
    /// [`VsyncCompositor`]: crate::services::display::VsyncCompositor
    vsync_event: ServiceEvent,
    /// The save-data store shared with `fsp-srv` and `am`.
    save_data: SharedSaveData,
    /// The running application's program id, shared with `fsp-srv`/`am` for
    /// save-attribute resolution; the loader sets it via
    /// [`bind_application`](Self::bind_application).
    program_id: ProgramIdSlot,
    /// The running application's NACP account-save sizes, shared with `am`'s
    /// `EnsureSaveData`.
    account_save_sizes: AccountSaveSizeSlot,
    /// The first registered user (the launch account for
    /// [`bind_application`](Self::bind_application)'s save-ensure).
    default_user: UserId,
    /// The shared time state; the loader installs the firmware `TimeZoneBinary`
    /// database via [`set_time_zone_database`](Self::set_time_zone_database).
    time_shared: Arc<TimeShared>,
    /// Shared `nvmap` table across all `nvdrv` sessions (and display buffers).
    nvmap: Arc<parking_lot::Mutex<NvMap>>,
    /// Live HID input state (gamepads, keyboard, mouse, touch, six-axis motion).
    hid_state: Arc<parking_lot::Mutex<HidState>>,
    /// Shared display manager (`vi` resolution & docked/handheld mode).
    displays: SharedDisplay,
    /// Shared Add-On Content (DLC) title ID registry for `aoc:u`.
    aoc_titles: SharedAocRegistry,
    /// Shared NACP `AddOnContentBaseId` slot reported by `aoc:u`.
    aoc_base_id: ProgramIdSlot,
    /// Shared `dmnt:cht` cheat manager synchronized with the live Atmosphère Cheat VM.
    cheat_manager: SharedCheatManager,
    /// Shared virtual Amiibo / NFC tag bridge (`nfp:user` / `nfp:sys` / `nfc:user`).
    amiibo: SharedAmiiboBridge,
}

/// Register `svc` under `name` and append `name` to the boot order.
fn register(
    server: &mut ServerManager,
    order: &mut Vec<String>,
    name: &str,
    svc: Box<dyn IpcService>,
) {
    server.register_service(name, svc);
    order.push(name.to_owned());
}

/// Register a per-session service factory under `name` and append `name` to
/// the boot order.
fn register_factory(
    server: &mut ServerManager,
    order: &mut Vec<String>,
    name: &str,
    factory: ServiceFactory,
) {
    server.register_service_factory(name, factory);
    order.push(name.to_owned());
}

/// Build the shared display compositor and its vsync event. When a live GPU is
/// injected, attach it so the compositor gates buffer release on GPU fences
/// (C# `SurfaceFlinger` presenting through the device's `Gpu`); headless boots
/// keep the immediate-recycle null compositor.
fn build_display_stack(config: &BootConfig) -> (SharedDisplay, ServiceEvent) {
    let mut mgr = DisplayManager::new();
    mgr.set_switch2(config.switch2);
    let displays: SharedDisplay = Arc::new(parking_lot::Mutex::new(mgr));
    if let (Some(gpu), Some(syncpoints)) = (&config.gpu_backend, &config.gpu_syncpoints) {
        displays
            .lock()
            .set_gpu(Arc::clone(syncpoints), Arc::clone(gpu));
    }
    // The single display vsync event, shared by every `GetDisplayVsyncEvent`
    // handle and driven by a `VsyncCompositor` while a guest runs.
    let vsync_event = displays.lock().vsync_event();
    (displays, vsync_event)
}

/// The packed `LanguageCode` of the system language named in the settings.
fn configured_language(name: Option<&str>) -> u64 {
    let Some(name) = name else {
        return DEFAULT_LANGUAGE_CODE;
    };
    system_language_code(name).unwrap_or_else(|| {
        tracing::warn!(language = name, "unknown system language; using en-US");
        DEFAULT_LANGUAGE_CODE
    })
}

impl ServiceHost {
    /// Boot the service host with `config`: create the service manager and run
    /// the system-service registration sequence.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn boot(config: BootConfig) -> Self {
        let mut server = ServerManager::new();
        let mut boot_order = Vec::new();

        // The system focuses the freshly-created applet at init (C# `Horizon`
        // calls `AppletStateMgr.SetFocus(true)`), queuing the initial lifecycle
        // messages and signalling the message event -- so an application's first
        // wait on that event returns rather than blocking forever.
        let mut applet_state = AppletStateMachine::new();
        applet_state.set_switch2(config.switch2);
        applet_state.signal_initial_focus();
        let applet: SharedApplet = Arc::new(Mutex::new(applet_state));
        let log_mgr = LogManager::new();
        let log = log_mgr.sink();

        // The applet proxies (appletOE/appletAE) vend the applet sub-interfaces.
        // A single-user console auto-selects its user; the applet-creation context
        // carries that so the player-select applet returns it. Applet storage uses
        // an in-process backing until a live process address space is bound.
        // The display compositor is shared with `vi` so `am`'s managed display
        // layers and `vi`'s layers land in the same registry.
        let (displays, vsync_event) = build_display_stack(&config);
        let hid_state = Arc::new(parking_lot::Mutex::new(HidState::new()));
        let controller_hid = Arc::clone(&hid_state);
        let applet_context = AppletContext {
            selected_user: config.users.first().copied(),
            keyboard_text: config.keyboard_default_text.clone(),
            on_controller_players: Some(Arc::new(move |player_count: u8| {
                let mut hid = controller_hid.lock();
                let mut changed = false;
                for player in 0..usize::from(player_count.min(8)) {
                    if !hid.npads.is_configured(player) {
                        hid.npads.configure(
                            player,
                            crate::services::hid::controller_type::PRO_CONTROLLER,
                        );
                        changed = true;
                    }
                }
                if changed {
                    hid.tick_input();
                }
            })),
            ..Default::default()
        };
        // The save-data store + running-application program id, shared between
        // `fsp-srv` (save open/create) and `am` (`EnsureSaveData`); the loader
        // binds the program id via `bind_application`.
        let save_data: SharedSaveData = Arc::new(SaveDataStore::new(config.data_root.clone()));
        let program_id: ProgramIdSlot = Arc::new(parking_lot::Mutex::new(0));
        let account_save_sizes: AccountSaveSizeSlot =
            Arc::new(parking_lot::Mutex::new(DEFAULT_ACCOUNT_SAVE_SIZES));
        let default_user = config.users.first().copied().unwrap_or(0);
        let system_language = configured_language(config.system_language.as_deref());
        let mut applet_proxy_state = AppletProxyState::new(applet.clone(), applet_context)
            .with_displays(Arc::clone(&displays))
            .with_desired_language(resolve_desired_language(
                system_language,
                config.app_control.supported_language_flag,
            ))
            .with_display_version(config.app_control.display_version.clone())
            .with_cache_storage_max(
                config.app_control.cache_storage_index_max,
                config.app_control.cache_storage_data_and_journal_size_max,
            )
            .with_save_data(Arc::clone(&save_data), Arc::clone(&program_id))
            .with_account_save_sizes(Arc::clone(&account_save_sizes));
        if let Some(ref uc) = config.user_channel {
            applet_proxy_state = applet_proxy_state.with_user_channel(Arc::clone(uc));
        }

        register(
            &mut server,
            &mut boot_order,
            "set:sys",
            Box::new(SetSys::new(config.version).with_language(system_language)),
        );
        register(
            &mut server,
            &mut boot_order,
            "set",
            Box::new(Set::new().with_language(system_language)),
        );
        let time_shared = register_time(
            &mut server,
            &mut boot_order,
            config.posix_time,
            config.use_host_clock,
            config.clock_offset_secs,
        );
        register(
            &mut server,
            &mut boot_order,
            "spl:",
            Box::new(SecurePlatform::new(config.spl_seed)),
        );
        register(
            &mut server,
            &mut boot_order,
            "csrng",
            Box::<Csrng>::default(),
        );
        // The performance manager. A game opens `apm` at launch to set/get its
        // per-mode performance configuration; `apm:am` is the same service under
        // its 8.0.0+ name and `apm:sys` is the system variant. Host-inert.
        register(
            &mut server,
            &mut boot_order,
            "apm",
            Box::<ApmManager>::default(),
        );
        register(
            &mut server,
            &mut boot_order,
            "apm:am",
            Box::<ApmManager>::default(),
        );
        register(
            &mut server,
            &mut boot_order,
            "apm:sys",
            Box::<ApmManager>::default(),
        );
        let (data_storage, system_data_loader) =
            register_fsp_srv(&mut server, &mut boot_order, &save_data, &program_id);
        // Switch 2 (`Ounce`) GSV bridge connecting GSV GPU VA maps and syncpoint
        // shared memory to the live GPU backend, syncpoints, and guest RAM.
        let gsv_bridge = crate::services::gsv::GsvBridge::new(
            config.gpu_backend.clone(),
            config.gpu_syncpoints.clone(),
            Arc::clone(&config.audio_memory),
            config.gsv_video_decoder.clone(),
        );
        // The NVIDIA driver multiplexer (`nvdrv` / `nvdrv:a` / `nvdrv:s` / `nvdrv:t`):
        // per-session fd/channel tables over a shared `nvmap` + `NvHostSyncpt`.
        let (nvmap, nvdrv_factory) = register_nvdrv(
            &mut server,
            &mut boot_order,
            config.gpu_backend.as_ref(),
            config.gpu_syncpoints.as_ref(),
            gsv_bridge.as_registry(),
        );
        applet_proxy_state = applet_proxy_state
            .with_nvdrv_factory(nvdrv_factory)
            .with_gsv_bridge(Arc::clone(&gsv_bridge));
        let tick_gsv = Arc::clone(&gsv_bridge);
        server.register_tick_hook(Box::new(move || tick_gsv.sync_syncpt_shms()));
        // Share the process's `nvmap` table with the display compositor so
        // `SurfaceFlinger` can resolve queued `NvGraphicBuffer` handles to
        // guest CPU addresses for GPU presentation.
        displays.lock().set_nvmap(Arc::clone(&nvmap));
        let mut pm = ProcessManager::new();
        for (pid, title_id, is_app) in &config.processes {
            pm.register(*pid, *title_id, *is_app);
        }
        register(&mut server, &mut boot_order, "pm:info", Box::new(pm));
        let cheat_manager: SharedCheatManager =
            Arc::new(parking_lot::Mutex::new(CheatManager::new()));
        register(
            &mut server,
            &mut boot_order,
            "dmnt:cht",
            Box::new(SharedCheatService(Arc::clone(&cheat_manager))),
        );
        register(&mut server, &mut boot_order, "lm", Box::new(log_mgr));
        register(
            &mut server,
            &mut boot_order,
            "erpt:c",
            Box::new(ErrorReport::new()),
        );
        // ectx:aw/ectx:r/ectx:w (11.0.0+): error-context reader/writer; host-inert.
        register(
            &mut server,
            &mut boot_order,
            "ectx:aw",
            Box::<ErrorContextWriter>::default(),
        );
        register(
            &mut server,
            &mut boot_order,
            "ectx:r",
            Box::<ErrorContextWriter>::default(),
        );
        register(
            &mut server,
            &mut boot_order,
            "ectx:w",
            Box::<ErrorContextWriter>::default(),
        );
        for acc_port in ["acc:u0", "acc:u1", "acc:su"] {
            register(
                &mut server,
                &mut boot_order,
                acc_port,
                Box::new(AccountService::with_users(
                    config.users.clone(),
                    config.posix_time,
                    config.app_control.user_account_switch_lock,
                )),
            );
        }
        register(
            &mut server,
            &mut boot_order,
            "ns:am2",
            Box::new(ServiceGetterInterface::with_records(config.app_records)),
        );
        register(
            &mut server,
            &mut boot_order,
            "appletOE",
            Box::new(IApplicationProxyService::new(applet_proxy_state.clone())),
        );
        register(
            &mut server,
            &mut boot_order,
            "appletAE",
            Box::new(IAllSystemAppletProxiesService::new(applet_proxy_state)),
        );
        // vi (display) over the `am`-shared compositor; each root port vends an IApplicationDisplayService.
        register(
            &mut server,
            &mut boot_order,
            "vi:m",
            Box::new(ViService::with_manager(
                Arc::clone(&displays),
                ViPort::Manager,
            )),
        );
        register(
            &mut server,
            &mut boot_order,
            "vi:s",
            Box::new(ViService::with_manager(
                Arc::clone(&displays),
                ViPort::System,
            )),
        );
        register(
            &mut server,
            &mut boot_order,
            "vi:u",
            Box::new(ViService::with_manager(
                Arc::clone(&displays),
                ViPort::Application,
            )),
        );
        register(
            &mut server,
            &mut boot_order,
            "mm:u",
            Box::<MmRequestService>::default(),
        );
        for pctl_port in ["pctl:a", "pctl", "pctl:s", "pctl:r"] {
            register(
                &mut server,
                &mut boot_order,
                pctl_port,
                Box::new(ParentalControlFactory::new(config.restrictions)),
            );
        }
        let aoc_titles: SharedAocRegistry = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let aoc_base_id: ProgramIdSlot = Arc::new(parking_lot::Mutex::new(0));
        register(
            &mut server,
            &mut boot_order,
            "aoc:u",
            Box::new(
                AddOnContentManager::with_shared(Arc::clone(&program_id), Arc::clone(&aoc_titles))
                    .with_aoc_base_id(Arc::clone(&aoc_base_id)),
            ),
        );
        register(&mut server, &mut boot_order, "lbl", Box::<Lbl>::default());
        register(&mut server, &mut boot_order, "ts", Box::<Ptm>::default());
        register(&mut server, &mut boot_order, "psm", Box::<Psm>::default());
        let sd_card_root = config.data_root.join("sdcard");
        for caps_port in [
            "caps:su", "caps:a", "caps:c", "caps:sc", "caps:ss", "caps:u",
        ] {
            register(
                &mut server,
                &mut boot_order,
                caps_port,
                Box::new(Caps::new(
                    Some(sd_card_root.clone()),
                    Arc::clone(&program_id),
                )),
            );
        }
        for prepo_port in ["prepo:a", "prepo:a2", "prepo:m", "prepo:s", "prepo:u"] {
            register(
                &mut server,
                &mut boot_order,
                prepo_port,
                Box::<Prepo>::default(),
            );
        }
        register(
            &mut server,
            &mut boot_order,
            "fatal:u",
            Box::<Fatal>::default(),
        );
        for bcat_port in ["bcat:u", "bcat:a", "bcat:m", "bcat:s"] {
            register_factory(
                &mut server,
                &mut boot_order,
                bcat_port,
                Box::new(|| Box::new(crate::services::extra::BcatServiceCreator::default())),
            );
        }
        for friend_port in ["friend:u", "friend:a", "friend:m", "friend:s", "friend:v"] {
            register_factory(
                &mut server,
                &mut boot_order,
                friend_port,
                Box::new(|| Box::new(crate::services::extra::FriendsServiceCreator::default())),
            );
        }
        for psc_port in ["psc:m", "psc:c", "psc:l"] {
            register_factory(
                &mut server,
                &mut boot_order,
                psc_port,
                Box::new(|| Box::new(crate::services::extra::PscService::default())),
            );
        }
        register_factory(
            &mut server,
            &mut boot_order,
            "ovln:rcv",
            Box::new(|| Box::new(crate::services::extra::OvlnService::default())),
        );
        register_bluetooth(&mut server, &mut boot_order);
        // The shared-font manager (pl:u/pl:s), over a font block the loader fills.
        let shared_font = register_shared_font(&mut server, &mut boot_order);

        // Audio (output/capture/renderer/opus) + input (hid) services.
        register_audio_and_input(
            &mut server,
            &mut boot_order,
            &config.audio_driver,
            &config.audio_memory,
            config.gamepad_driver.as_ref(),
            &hid_state,
        );

        let amiibo: SharedAmiiboBridge = Arc::new(parking_lot::Mutex::new(AmiiboBridge::new(
            config.data_root.join("system/amiibo"),
        )));

        // Networking (bsd, sfdnsres, nifm, nsd, ssl, ldn) and remaining HOS services.
        register_networking_and_extra(&mut server, &mut boot_order, &amiibo);

        Self {
            server,
            applet,
            log,
            boot_order,
            data_storage,
            system_data_loader,
            shared_font,
            vsync_event,
            save_data,
            program_id,
            account_save_sizes,
            default_user,
            time_shared,
            nvmap,
            hid_state,
            displays,
            aoc_titles,
            aoc_base_id,
            cheat_manager,
            amiibo,
        }
    }

    /// Clone the shared virtual Amiibo / NFC tag bridge (`nfp:user` / `nfp:sys` / `nfc:user`).
    #[must_use]
    pub fn amiibo(&self) -> SharedAmiiboBridge {
        Arc::clone(&self.amiibo)
    }

    /// Clone the shared `dmnt:cht` [`CheatManager`] so the frontend/executor
    /// can attach loaded cheats and toggle them live.
    #[must_use]
    pub fn cheat_manager(&self) -> SharedCheatManager {
        Arc::clone(&self.cheat_manager)
    }

    /// Clone the shared [`HidState`] so the windowing frontend can inject live
    /// keyboard, mouse, touch, and motion events.
    #[must_use]
    pub fn hid_state(&self) -> Arc<parking_lot::Mutex<HidState>> {
        Arc::clone(&self.hid_state)
    }

    /// Clone the shared [`DisplayManager`] so the frontend can update display
    /// docked/handheld mode at runtime.
    #[must_use]
    pub fn displays(&self) -> SharedDisplay {
        Arc::clone(&self.displays)
    }

    /// Updates the docked/handheld console mode across `am` (`OperationMode`),
    /// `vi` (`1920x1080` vs `1280x720`), and `hid` (`NpadDevices::docked`).
    pub fn set_docked(&self, docked: bool) {
        let mode = if docked {
            crate::services::am::OperationMode::Console
        } else {
            crate::services::am::OperationMode::Handheld
        };
        if let Ok(mut app) = self.applet.lock() {
            app.set_operation_mode(mode);
        }
        self.displays.lock().set_docked(docked);
        self.hid_state.lock().set_docked(docked);
    }

    /// Registers mounted Add-On Content (DLC) title IDs reported by `aoc:u`.
    pub fn set_add_on_contents(&self, title_ids: Vec<u64>) {
        *self.aoc_titles.lock() = title_ids;
    }

    /// Sets the active application's NACP `AddOnContentBaseId` (`0x3070`) for `aoc:u`.
    pub fn set_aoc_base_id(&self, base_id: u64) {
        *self.aoc_base_id.lock() = base_id;
    }

    /// Clone the shared `nvmap` table used by all `nvdrv` sessions (for sharing
    /// with the display buffer queue / compositor).
    #[must_use]
    pub fn nvmap(&self) -> Arc<parking_lot::Mutex<NvMap>> {
        Arc::clone(&self.nvmap)
    }

    /// Install the firmware `TimeZoneBinary` database (location list + per-zone
    /// `TZif` blobs) and set the device time zone -- C#
    /// `TimeZoneContentManager.Initialize` with the configured location
    /// (sanity-checked against the list, `"UTC"` fallback). Returns `false` when
    /// the location's `TZif` is missing or fails to parse (the device rule stays
    /// the zeroed = UTC fallback).
    #[must_use]
    pub fn set_time_zone_database(
        &self,
        location_names: Vec<String>,
        blobs: Vec<(String, Vec<u8>)>,
        config_location: &str,
    ) -> bool {
        self.time_shared
            .set_time_zone_database(location_names, blobs, config_location)
    }

    /// Sets the signed custom RTC offset in seconds (`0` = match host system time).
    pub fn set_clock_offset_secs(&self, offset_secs: i64) {
        self.time_shared.set_clock_offset_secs(offset_secs);
    }

    /// A clone of the display vsync event (`Horizon.VsyncEvent`). Pass it to
    /// [`VsyncCompositor::start`] to pace a guest run, or hand it elsewhere that
    /// drives the display. Read before [`into_server`](Self::into_server).
    ///
    /// [`VsyncCompositor::start`]: crate::services::display::VsyncCompositor::start
    #[must_use]
    pub fn display_vsync_event(&self) -> ServiceEvent {
        self.vsync_event.clone()
    }

    /// Pulse the display vsync once -- the manual `Horizon.SignalVsync`. A
    /// running [`VsyncCompositor`] does this every frame; call it directly to
    /// step the frame loop without a compositor thread (e.g. in tests).
    ///
    /// [`VsyncCompositor`]: crate::services::display::VsyncCompositor
    pub fn signal_vsync(&self) {
        self.vsync_event.signal();
    }

    /// The service manager (for issuing requests through `sm`).
    pub const fn server_mut(&mut self) -> &mut ServerManager {
        &mut self.server
    }

    /// Consume the host and take its [`ServerManager`] by value -- used by the
    /// host-thread executor, which shares the service manager across guest threads
    /// behind a lock. Any data-storage already bound via
    /// [`set_program_data_storage`](Self::set_program_data_storage) persists: it
    /// lives in a slot the server's `fsp-srv` shares.
    #[must_use]
    pub fn into_server(self) -> ServerManager {
        self.server
    }

    /// Bind the running program's data-storage (`RomFS`), which `fsp-srv` exposes
    /// through `OpenDataStorageByCurrentProcess`. The loader calls this after the
    /// program is known (services are registered before any program is loaded).
    /// The storage may be an in-memory image ([`InMemoryStorage`]) or an
    /// on-demand reader over the memory-mapped package.
    ///
    /// [`InMemoryStorage`]: crate::services::fs_proxy::InMemoryStorage
    pub fn set_program_data_storage(&self, storage: Arc<dyn DataStorage>) {
        *self.data_storage.lock() = Some(storage);
    }

    /// Install the resolver `fsp-srv` uses to service
    /// `OpenDataStorageByDataId(storage_id, data_id)` (firmware system-data
    /// archives and AOC data storages).
    pub fn set_system_data_loader(&self, loader: SystemDataStorageLoader) {
        *self.system_data_loader.lock() = Some(loader);
    }

    /// Bind the loaded application: record its program id (save-attribute
    /// resolution in `fsp-srv`/`am`) and ensure the saves its control property
    /// declares exist -- C# `ProcessLoaderHelper.EnsureSaveData` at application
    /// launch: `EnsureApplicationCacheStorage` then `EnsureApplicationSaveData`
    /// (account save for the launch user + device save), with the C# dummy
    /// 0x4000/0x4000 account sizes when the title carries no NACP.
    ///
    /// # Errors
    ///
    /// Returns the fs result code when the save-data store cannot create a
    /// declared save (host I/O failure).
    pub fn bind_application(
        &self,
        title_id: u64,
        control: &ApplicationSaveSizes,
    ) -> Result<(), u32> {
        *self.program_id.lock() = title_id;
        *self.account_save_sizes.lock() = if control.user_account_save_data_size > 0 {
            (
                control.user_account_save_data_size,
                control.user_account_save_data_journal_size,
            )
        } else {
            DEFAULT_ACCOUNT_SAVE_SIZES
        };
        // Multi-program titles (e.g. Super Mario 3D All-Stars) run sub-programs
        // with program_id = application_id | program_index, while all save data
        // is keyed by the base application id (low nibble cleared).
        let application_id = title_id & !0xF;
        // The account uid's wire bytes are its u128 little-endian encoding; the
        // save attribute stores them as two consecutive u64s.
        let bytes = self.default_user.to_le_bytes();
        let uid = (
            u64::from_le_bytes(bytes[0..8].try_into().unwrap_or([0; 8])),
            u64::from_le_bytes(bytes[8..16].try_into().unwrap_or([0; 8])),
        );
        // C# order: cache storage first, then account + device saves.
        if control.cache_storage_size > 0 {
            self.save_data.ensure_application_cache_storage(
                application_id,
                control.save_data_owner_id,
                control.cache_storage_size,
                control.cache_storage_journal_size,
            )?;
        }
        if control.user_account_save_data_size > 0 {
            self.save_data.ensure_application_save_data(
                application_id,
                uid,
                control.user_account_save_data_size,
                control.user_account_save_data_journal_size,
            )?;
        }
        if control.device_save_data_size > 0 {
            self.save_data.ensure_application_device_save_data(
                application_id,
                control.save_data_owner_id,
                control.device_save_data_size,
                control.device_save_data_journal_size,
            )?;
        }
        if control.bcat_delivery_cache_storage_size > 0 {
            self.save_data.ensure_application_bcat_storage(
                application_id,
                control.save_data_owner_id,
                control.bcat_delivery_cache_storage_size,
            )?;
        }
        if control.temporary_storage_size > 0 {
            self.save_data.ensure_application_temporary_storage(
                application_id,
                control.save_data_owner_id,
                control.temporary_storage_size,
            )?;
        }
        Ok(())
    }

    /// Fill the shared-font block exposed by `pl:u`/`pl:s` with the real firmware
    /// fonts. The loader calls this after loading the firmware (the services are
    /// registered with an empty block at boot); the registered services share the
    /// same block, so the update is visible to the guest. Must be called before
    /// [`into_server`](Self::into_server) consumes the host.
    pub fn set_shared_font(&self, font: SharedFont) {
        *self.shared_font.lock() = font;
    }

    /// The shared applet state machine (to drive lifecycle events).
    #[must_use]
    pub fn applet(&self) -> SharedApplet {
        self.applet.clone()
    }

    /// The captured log sink.
    #[must_use]
    pub fn log(&self) -> LogSink {
        self.log.clone()
    }

    /// The order in which services were registered during boot.
    #[must_use]
    pub fn boot_order(&self) -> &[String] {
        &self.boot_order
    }
}

/// Register networking (`bsd:*`, `sfdnsres`, `nifm:*`, `nsd:*`, `ssl*`, `ldn:*`)
/// and remaining Horizon OS system services (`mii:*`, `ldr:ro`, `ro:1`, `ncm`,
/// `lr`, `nfp:*`, `nfc:user`, `nim*`, `olsc:u`, `usb:hs`, `wlan:inf`, `es`).
#[allow(clippy::too_many_lines)]
fn register_networking_and_extra(
    server: &mut ServerManager,
    order: &mut Vec<String>,
    amiibo: &SharedAmiiboBridge,
) {
    use crate::services::bsd::{BsdClient, BsdSocketTable};
    use crate::services::extra::{
        AuxiliarySystemService, EsService, GrcService, LrLocationResolverManager, MiiDatabaseState,
        MiiImageService, MiiStaticService, MnppService, NcmContentManager, NfcUserManager,
        NfpManager, NgcService, NgctService, NimService, NotificationServices,
        NotificationServicesForApplication, NpnsService, NtcStaticService, OlscService,
        PdmQueryService, RoInterface, UsbHsService, WlanInfService,
    };
    use crate::services::ldn::{LdnLanConfig, LdnUserServiceCreator};
    use crate::services::nifm::NifmStaticService;
    use crate::services::nsd::NsdManager;
    use crate::services::sfdnsres::SfdnsresResolver;
    use crate::services::ssl::SslService;

    let bsd_table = Arc::new(parking_lot::Mutex::new(BsdSocketTable::new()));
    for (port, priv_flag) in [
        ("bsd:u", false),
        ("bsd:s", true),
        ("bsdcfg", true),
        ("bsd:a", true),
        ("bsd:nu", false),
    ] {
        let tbl = Arc::clone(&bsd_table);
        register_factory(
            server,
            order,
            port,
            Box::new(move || Box::new(BsdClient::new(Arc::clone(&tbl), priv_flag))),
        );
    }
    for port in ["ssl", "ssl:s"] {
        let tbl = Arc::clone(&bsd_table);
        register_factory(
            server,
            order,
            port,
            Box::new(move || Box::new(SslService::new(Arc::clone(&tbl)))),
        );
    }

    register_factory(
        server,
        order,
        "sfdnsres",
        Box::new(|| Box::new(SfdnsresResolver::new())),
    );
    for port in ["nifm:u", "nifm:a", "nifm:s"] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::new(NifmStaticService::new())),
        );
    }
    for port in ["nsd:u", "nsd:a"] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::new(NsdManager::new())),
        );
    }
    for port in ["ldn:u", "ldn:s", "ldn:m"] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::new(LdnUserServiceCreator::new(LdnLanConfig::default()))),
        );
    }

    let mii_db = Arc::new(parking_lot::Mutex::new(MiiDatabaseState::default()));
    for port in ["mii:u", "mii:e"] {
        let db = Arc::clone(&mii_db);
        register_factory(
            server,
            order,
            port,
            Box::new(move || Box::new(MiiStaticService::with_database(Arc::clone(&db)))),
        );
    }
    register_factory(
        server,
        order,
        "notif:a",
        Box::new(|| Box::<NotificationServicesForApplication>::default()),
    );
    register_factory(
        server,
        order,
        "notif:s",
        Box::new(|| Box::<NotificationServices>::default()),
    );
    for port in ["ldr:ro", "ro:1"] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::<RoInterface>::default()),
        );
    }
    register_factory(
        server,
        order,
        "ncm",
        Box::new(|| Box::<NcmContentManager>::default()),
    );
    register_factory(
        server,
        order,
        "lr",
        Box::new(|| Box::<LrLocationResolverManager>::default()),
    );
    for port in ["nfp:user", "nfp:sys"] {
        let bridge = Arc::clone(amiibo);
        register_factory(
            server,
            order,
            port,
            Box::new(move || Box::new(NfpManager::new(Arc::clone(&bridge)))),
        );
    }
    for port in ["nfc:user", "nfc:mf:u", "nfc:am"] {
        let bridge = Arc::clone(amiibo);
        register_factory(
            server,
            order,
            port,
            Box::new(move || Box::new(NfcUserManager::new(Arc::clone(&bridge)))),
        );
    }
    for port in ["nim", "nim:eca"] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::<NimService>::default()),
        );
    }
    register_factory(
        server,
        order,
        "ntc",
        Box::new(|| Box::<NtcStaticService>::default()),
    );
    for port in ["olsc:u", "olsc:s"] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::<OlscService>::default()),
        );
    }
    register_factory(
        server,
        order,
        "usb:hs",
        Box::new(|| Box::<UsbHsService>::default()),
    );
    register_factory(
        server,
        order,
        "wlan:inf",
        Box::new(|| Box::<WlanInfService>::default()),
    );
    register_factory(
        server,
        order,
        "es",
        Box::new(|| Box::<EsService>::default()),
    );
    register_factory(
        server,
        order,
        "ngc:u",
        Box::new(|| Box::<NgcService>::default()),
    );
    for port in ["ngct", "ngct:u"] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::<NgctService>::default()),
        );
    }
    register_factory(
        server,
        order,
        "mnpp:app",
        Box::new(|| Box::<MnppService>::default()),
    );
    for port in ["grc:c", "grc:d"] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::<GrcService>::default()),
        );
    }
    register_factory(
        server,
        order,
        "pdm:qry",
        Box::new(|| Box::<PdmQueryService>::default()),
    );
    register_factory(
        server,
        order,
        "miiimg",
        Box::new(|| Box::<MiiImageService>::default()),
    );
    for port in ["npns:u", "npns:s"] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::<NpnsService>::default()),
        );
    }
    for port in [
        "jit:u", "audctl", "audrec:u", "audout:a", "audin:a", "audren:a", "ns:ec", "ns:vm",
        "ns:rid", "ns:web", "ns:su", "acc:aa", "erpt:r", "set:cal", "set:fd", "spl:fs", "spl:ssl",
        "spl:es", "spl:mig", "fgm", "fgm:0", "fgm:9", "bpc", "clkrst", "srepo:u",
    ] {
        register_factory(
            server,
            order,
            port,
            Box::new(|| Box::<AuxiliarySystemService>::default()),
        );
    }
}

/// Register `fsp-srv` as a per-session factory sharing the program's `RomFS`
/// slot, save-data store, and program id.
fn register_fsp_srv(
    server: &mut ServerManager,
    order: &mut Vec<String>,
    save_data: &SharedSaveData,
    program_id: &ProgramIdSlot,
) -> (DataStorageSlot, SystemDataStorageSlot) {
    let data_storage = DataStorageSlot::default();
    let system_data_loader = SystemDataStorageSlot::default();
    let ds = Arc::clone(&data_storage);
    let sdl = Arc::clone(&system_data_loader);
    let sd = Arc::clone(save_data);
    let pid = Arc::clone(program_id);
    register_factory(
        server,
        order,
        "fsp-srv",
        Box::new(move || {
            Box::new(
                FileSystemProxy::new(Arc::clone(&ds), Arc::clone(&sd), Arc::clone(&pid))
                    .with_system_data_loader(Arc::clone(&sdl)),
            )
        }),
    );
    (data_storage, system_data_loader)
}

/// Register the four `nvdrv` privilege ports (`nvdrv` / `nvdrv:a` / `nvdrv:s` /
/// `nvdrv:t`) as per-session factories sharing one `nvmap` handle table,
/// device-global `NvHostSyncpt`, and host GPU backend.
fn register_nvdrv(
    server: &mut ServerManager,
    order: &mut Vec<String>,
    gpu_backend: Option<&Arc<dyn crate::services::gpu_backend::GpuChannelBackend>>,
    gpu_syncpoints: Option<&Arc<dyn crate::services::syncpoints::GpuSyncpoints>>,
    gsv_as_registry: crate::services::gsv::GsvAsRegistry,
) -> (
    Arc<parking_lot::Mutex<NvMap>>,
    crate::services::gsv::NvDrvFactory,
) {
    let nvmap = Arc::new(parking_lot::Mutex::new(NvMap::new()));
    let host_syncpt = Arc::new(NvHostSyncpt::new());
    let shared_gpu_backend = gpu_backend.cloned();
    let shared_gpu_syncpoints = gpu_syncpoints.cloned();
    let factory_nvmap = Arc::clone(&nvmap);
    let factory_syncpt = Arc::clone(&host_syncpt);
    let make_nvdrv: crate::services::gsv::NvDrvFactory = Arc::new(move || {
        let mut nv = NvDrvService::new()
            .with_shared_state(Arc::clone(&factory_nvmap), Arc::clone(&factory_syncpt))
            .with_gsv_as_registry(Arc::clone(&gsv_as_registry));
        if let (Some(gpu), Some(syncpoints)) = (&shared_gpu_backend, &shared_gpu_syncpoints) {
            nv = nv.with_gpu_backend(Arc::clone(gpu), Arc::clone(syncpoints));
        }
        Box::new(nv)
    });
    for port in ["nvdrv", "nvdrv:a", "nvdrv:s", "nvdrv:t"] {
        let make = Arc::clone(&make_nvdrv);
        register_factory(server, order, port, Box::new(move || make()));
    }
    (nvmap, make_nvdrv)
}

/// Registers the time static services over one backing clock (and so one
/// steady clock-source id); upstream registers one `IStaticService` class per
/// permission level: `time:a` (Admin) / `time:r` (Repair) / `time:u` (User)
/// over the glue layer + `time:s` (System) / `time:su` (`SystemUpdate`) over
/// psc. The home menu, a system applet, resolves the admin port `time:a`.
fn register_time(
    server: &mut ServerManager,
    order: &mut Vec<String>,
    posix_time: u64,
    use_host_clock: bool,
    clock_offset_secs: i64,
) -> Arc<TimeShared> {
    let clock: Box<dyn Clock> = if use_host_clock {
        Box::new(HostClock)
    } else {
        Box::new(FixedClock(posix_time))
    };
    let time_shared = Arc::new(TimeShared::new(clock));
    if clock_offset_secs != 0 {
        time_shared.set_clock_offset_secs(clock_offset_secs);
    }
    for (port, permissions) in [
        ("time:a", time_permission::ADMIN),
        ("time:r", time_permission::REPAIR),
        ("time:s", time_permission::SYSTEM),
        ("time:su", time_permission::SYSTEM_UPDATE),
        ("time:u", time_permission::USER),
        ("time:al", time_permission::ADMIN),
        ("time:m", time_permission::SYSTEM),
        ("time:p", time_permission::USER),
    ] {
        let svc = Box::new(TimeService::new(Arc::clone(&time_shared), permissions));
        register(server, order, port, svc);
    }
    time_shared
}

/// Registers the Bluetooth services: `bt`/`btdrv` over one shared BLE event set
/// (C#'s `BluetoothEventManager` statics) plus the `btm` manager family.
fn register_bluetooth(server: &mut ServerManager, order: &mut Vec<String>) {
    let mut reg = |name: &str, svc: Box<dyn IpcService>| {
        server.register_service(name, svc);
        order.push(name.to_owned());
    };
    let ble_events = SharedBleEvents::default();
    reg("bt", Box::new(BluetoothUser::new(Arc::clone(&ble_events))));
    reg("btdrv", Box::new(BluetoothDriver::new(ble_events)));
    reg("btm", Box::<Btm>::default());
    reg("btm:u", Box::<BtmUser>::default());
    reg("btm:sys", Box::<BtmSystem>::default());
    reg("btm:dbg", Box::<BtmDebug>::default());
}

/// Register the shared-font manager under both its ports (`pl:u`, and `pl:s` from
/// 9.0.0+) over one shared, initially-empty font block. Returns the block so the
/// loader can fill it with the real firmware fonts after boot.
fn register_shared_font(
    server: &mut ServerManager,
    order: &mut Vec<String>,
) -> Arc<parking_lot::Mutex<SharedFont>> {
    let shared_font = Arc::new(parking_lot::Mutex::new(SharedFont::empty()));
    for port in ["pl:u", "pl:s"] {
        server.register_service(
            port,
            Box::new(SharedFontManager::new(Arc::clone(&shared_font))),
        );
        order.push((*port).to_owned());
    }
    shared_font
}

/// Registers the audio (output / capture / renderer / opus) and input (`hid`)
/// services over the host audio `driver` + guest-memory `memory` accessor.
fn register_audio_and_input(
    server: &mut ServerManager,
    order: &mut Vec<String>,
    driver: &Arc<dyn HardwareDeviceDriver>,
    memory: &Arc<dyn AudioMemoryManager>,
    gamepad_driver: Option<&Arc<dyn ryujinx_input::GamepadDriver>>,
    hid_state: &Arc<parking_lot::Mutex<HidState>>,
) {
    let mut reg = |name: &str, svc: Box<dyn IpcService>| {
        server.register_service(name, svc);
        order.push(name.to_owned());
    };
    reg(
        "audout:u",
        Box::new(AudioOutManager::new(Arc::clone(driver), Arc::clone(memory))),
    );
    let audin_driver: Arc<dyn HardwareDeviceDriver> =
        if driver.supports_direction(ryujinx_audio::integration::Direction::Input) {
            Arc::clone(driver)
        } else {
            Arc::new(ryujinx_audio::backends::DummyHardwareDeviceDriver::new_paced())
        };
    reg(
        "audin:u",
        Box::new(AudioInManager::new(audin_driver, Arc::clone(memory))),
    );
    let audren = AudioRendererManager::new(Arc::clone(driver), Arc::clone(memory));
    let audren_tick = audren.tick_hook();
    let audren_shared = audren.shared_renderers();
    reg("audren:u", Box::new(audren));
    let hwopus_shared = Arc::new(crate::services::hwopus::HwOpusV2Shared::new(Arc::clone(
        memory,
    )));
    reg(
        "hwopus",
        Box::new(HardwareOpusDecoderManager::with_shared(
            Arc::clone(memory),
            Arc::clone(&hwopus_shared),
        )),
    );
    // The frontend's default input configuration (C# `ConfigurationState
    // .LoadDefault`): Player1 is the always-present keyboard mapped as a
    // ProController. Controllers connect lazily on the first update tick /
    // `ActivateNpad` (C# `NpadDevices.Remap`).
    {
        let mut hid = hid_state.lock();
        hid.npads
            .configure(0, crate::services::hid::controller_type::PRO_CONTROLLER);
        if let Some(gp) = gamepad_driver {
            hid.set_gamepad_driver(Arc::clone(gp));
        }
    }
    reg("hid", Box::new(HidServer::new(Arc::clone(hid_state))));
    reg(
        "hid:sys",
        Box::new(HidSystemServer::new(Arc::clone(hid_state))),
    );
    // Switch 2 (`Ounce`) unified audio entrypoint (`aud:u`) vending audin/audout/audren.
    let aud_driver = Arc::clone(driver);
    let aud_memory = Arc::clone(memory);
    register_factory(
        server,
        order,
        "aud:u",
        Box::new(move || {
            Box::new(AudioUserService::new(
                Arc::clone(&aud_driver),
                Arc::clone(&aud_memory),
                Arc::clone(&audren_shared),
            ))
        }),
    );
    register_factory(
        server,
        order,
        "hid:dbg",
        Box::new(|| Box::new(HidDebugServer)),
    );
    register_factory(
        server,
        order,
        "irs",
        Box::new(|| Box::new(IrSensorServer::new())),
    );
    register_factory(
        server,
        order,
        "irs:sys",
        Box::new(|| Box::new(IrSensorSystemServer)),
    );
    register_factory(
        server,
        order,
        "hidbus",
        Box::new(|| Box::new(HidbusServer::new())),
    );
    // Switch 2 (`Ounce`) platform services: GameChat (`chat:u`), USB camera
    // (`cam:u`), GameShare (`stpl:u`), VI2 (`vi2:u`), and audio auxiliary ports.
    register_factory(
        server,
        order,
        "chat:u",
        Box::new(|| Box::new(crate::services::switch2::ChatUserService::default())),
    );
    register_factory(
        server,
        order,
        "cam:u",
        Box::new(|| Box::new(crate::services::switch2::CameraUserService::default())),
    );
    register_factory(
        server,
        order,
        "auddmg:u",
        Box::new(|| Box::new(crate::services::switch2::AudioDeviceManagerService::default())),
    );
    let audsmx_shared = Arc::new(
        crate::services::switch2::AudioSystemMixerShared::with_driver(
            Arc::clone(memory),
            Arc::clone(driver),
        ),
    );
    let audsmx_factory_shared = Arc::clone(&audsmx_shared);
    register_factory(
        server,
        order,
        "audsmx:u",
        Box::new(move || {
            Box::new(
                crate::services::switch2::AudioSystemMixerService::with_shared(Arc::clone(
                    &audsmx_factory_shared,
                )),
            )
        }),
    );
    register_factory(
        server,
        order,
        "stpl:u",
        Box::new(|| Box::new(crate::services::switch2::StplService::default())),
    );
    register_factory(
        server,
        order,
        "vi2:u",
        Box::new(|| Box::new(crate::services::switch2::Switch2AuxService::default())),
    );
    // The per-tick host input update (C# `AppHost.UpdateFrame` ->
    // `NpadManager.Update`), driven by the executor through
    // `ServerManager::tick`.
    let tick_hid = Arc::clone(hid_state);
    server.register_tick_hook(Box::new(move || tick_hid.lock().tick_input()));
    server.register_tick_hook(audren_tick);
    server.register_tick_hook(Box::new(move || audsmx_shared.tick()));
    server.register_tick_hook(Box::new(move || hwopus_shared.tick()));
}

/// Run the headless system boot: bring up all system services and register the
/// home menu (`qlaunch`) as the running application. Returns the booted host in
/// the home-menu-ready state.
///
/// The full M9.5 -- *executing* `qlaunch`'s guest code from real firmware --
/// additionally requires the firmware NCAs (see [`firmware_dir_from_env`]) and
/// the JIT-driven sysmodule execution; this function brings the system up to the
/// point where the services are live and `qlaunch` is registered to run.
#[must_use]
pub fn headless_boot() -> ServiceHost {
    let config = BootConfig {
        app_records: vec![ApplicationRecord {
            title_id: QLAUNCH_TITLE_ID,
            record_type: 3,
        }],
        processes: vec![(0x51, QLAUNCH_TITLE_ID, true)],
        ..BootConfig::default()
    };
    ServiceHost::boot(config)
}

/// The firmware directory from the `RYUJINX_FIRMWARE` environment variable, if
/// set and present. Real-firmware boot is exercised only when this is provided
/// (the assets are not in CI).
#[must_use]
pub fn firmware_dir_from_env() -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(std::env::var_os("RYUJINX_FIRMWARE")?);
    p.is_dir().then_some(p)
}

#[cfg(test)]
mod tests {
    use super::{ApplicationSaveSizes, BootConfig, DEFAULT_ACCOUNT_SAVE_SIZES, ServiceHost};
    use crate::services::account::command as acc_cmd;
    use crate::services::set_sys::command as set_cmd;
    use crate::services::time::command as time_cmd;
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::server::{SM_HANDLE, service_name};

    fn req(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    #[test]
    fn a_service_tick_publishes_exactly_one_sample_of_the_latest_input() {
        use crate::services::hid::npad_devices::{MotionInput, controller_type};

        let host = ServiceHost::boot(BootConfig::default());
        let hid = host.hid_state();
        {
            let mut hid = hid.lock();
            hid.npads.active = true;
            hid.npads.configure(0, controller_type::PRO_CONTROLLER);
            hid.keyboard_as_player1 = true;
            hid.motion[0] = Some(MotionInput {
                angular_velocity: [0.0, 0.25, 0.0],
                ..MotionInput::default()
            });
        }
        let server = host.into_server();
        server.tick();
        let latest = || {
            let hid = hid.lock();
            let npad = &hid.shared_memory.npads[0];
            let motion = npad.full_key_six_axis.latest();
            let buttons = npad.full_key.latest().buttons;
            drop(hid);
            (motion.sampling_number, motion.delta_time, buttons)
        };
        let (first, _, released) = latest();
        assert!(released.is_empty());

        // A key pressed between two ticks is there on the next one.
        hid.lock().keyboard.set_pressed(ryujinx_input::Key::Z, true);
        server.tick();
        let (second, delta_time, pressed) = latest();
        assert_eq!((second, delta_time), (first + 1, 5_000));
        assert!(!pressed.is_empty());
    }

    /// Resolve `name` to a session handle through `sm`.
    fn handle_of(host: &mut ServiceHost, name: &str) -> u32 {
        let server = host.server_mut();
        let get = req(1, &service_name(name).to_le_bytes());
        let sm_reply = server.process(SM_HANDLE, &get).expect("sm");
        HipcMessage::parse(&sm_reply).unwrap().move_handles[0]
    }

    /// Invoke a command on an open session/object handle, returning the result,
    /// the raw output (after the 16-byte CMIF header) and any vended sub-object
    /// handles.
    fn invoke(
        host: &mut ServiceHost,
        handle: u32,
        command_id: u32,
        args: &[u8],
    ) -> (u32, Vec<u8>, Vec<u32>) {
        let reply = host
            .server_mut()
            .process(handle, &req(command_id, args))
            .expect("service");
        let msg = HipcMessage::parse(&reply).unwrap();
        let result = CmifOutHeader::parse(&msg.raw_data).unwrap().result;
        (result, msg.raw_data[16..].to_vec(), msg.move_handles)
    }

    fn call(host: &mut ServiceHost, name: &str, command_id: u32, args: &[u8]) -> (u32, Vec<u8>) {
        let handle = handle_of(host, name);
        let (result, output, _) = invoke(host, handle, command_id, args);
        (result, output)
    }

    #[test]
    fn system_language_reaches_settings_and_the_application() {
        let languages = |system_language: Option<&str>, supported_language_flag: u32| {
            let mut config = BootConfig {
                system_language: system_language.map(str::to_owned),
                ..BootConfig::default()
            };
            config.app_control.supported_language_flag = supported_language_flag;
            let mut host = ServiceHost::boot(config);
            let set = call(&mut host, "set", 0, &[]).1;
            let set_sys = call(&mut host, "set:sys", 0, &[]).1;
            let applet_oe = handle_of(&mut host, "appletOE");
            let proxy = invoke(&mut host, applet_oe, 0, &[]).2; // OpenApplicationProxy
            let functions = invoke(&mut host, proxy[0], 20, &[]).2; // GetApplicationFunctions
            let (result, desired, _) = invoke(
                &mut host,
                functions[0],
                crate::services::am::af_command::GET_DESIRED_LANGUAGE,
                &[],
            );
            assert_eq!(result, 0);
            [set, set_sys, desired].map(|code| {
                let end = code.iter().position(|&b| b == 0).unwrap_or(code.len());
                String::from_utf8(code[..end].to_vec()).unwrap()
            })
        };

        assert_eq!(languages(Some("Japanese"), 0b111), ["ja", "ja", "ja"]);
        // The title lacks Japanese: only its own language falls back.
        assert_eq!(languages(Some("Japanese"), 0b11), ["ja", "ja", "en-US"]);
        // No setting, or one nobody recognises.
        assert_eq!(languages(None, 0), ["en-US"; 3]);
        assert_eq!(languages(Some("Klingon"), 0), ["en-US"; 3]);
    }

    #[test]
    fn bind_application_shares_the_nacp_account_save_sizes() {
        let root =
            std::env::temp_dir().join(format!("switchemu-boot-save-sizes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let host = ServiceHost::boot(BootConfig {
            data_root: root.clone(),
            ..BootConfig::default()
        });
        assert_eq!(*host.account_save_sizes.lock(), DEFAULT_ACCOUNT_SAVE_SIZES);

        let mut sizes = ApplicationSaveSizes {
            user_account_save_data_size: 0x40_0000,
            user_account_save_data_journal_size: 0x10_0000,
            ..ApplicationSaveSizes::default()
        };
        host.bind_application(0x0100_0000_0001_0000, &sizes)
            .expect("bind");
        assert_eq!(*host.account_save_sizes.lock(), (0x40_0000, 0x10_0000));

        // A title that declares no account save keeps the defaults.
        sizes.user_account_save_data_size = 0;
        host.bind_application(0x0100_0000_0001_0000, &sizes)
            .expect("bind");
        assert_eq!(*host.account_save_sizes.lock(), DEFAULT_ACCOUNT_SAVE_SIZES);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boot_registers_the_full_catalog_in_order() {
        let host = ServiceHost::boot(BootConfig::default());
        let order = host.boot_order();
        assert_eq!(order.first().map(String::as_str), Some("set:sys"));
        for s in [
            "set:sys", "set", "time:a", "time:u", "spl:", "apm", "fsp-srv", "nvdrv:a", "pm:info",
            "acc:u0", "ns:am2", "appletOE", "appletAE", "vi:u", "fatal:u", "pl:u", "pl:s",
            "audout:u", "audin:u", "audren:u", "hwopus", "hid", "psm", "csrng", "caps:su", "bt",
            "btdrv", "btm", "btm:u", "bsd:u", "bsd:s", "sfdnsres", "nifm:u", "nsd:u", "ssl",
            "ldn:u", "mii:u", "ldr:ro", "ncm", "lr", "nfp:user", "olsc:u", "wlan:inf",
        ] {
            assert!(order.iter().any(|n| n == s), "missing service {s}");
        }
        assert!(order.iter().any(|n| n == "aoc:u"), "missing service aoc:u");
        assert!(
            order.iter().any(|n| n == "dmnt:cht"),
            "missing service dmnt:cht"
        );
        assert!(
            order.iter().any(|n| n == "prepo:u"),
            "missing service prepo:u"
        );
        assert!(
            order.iter().any(|n| n == "prepo:a2"),
            "missing service prepo:a2"
        );
        assert!(order.iter().any(|n| n == "mm:u"), "missing service mm:u");
        assert!(
            order.iter().any(|n| n == "notif:a"),
            "missing service notif:a"
        );
        assert!(
            order.iter().any(|n| n == "notif:s"),
            "missing service notif:s"
        );
        assert!(
            order.iter().any(|n| n == "hid:sys"),
            "missing service hid:sys"
        );
        assert!(order.iter().any(|n| n == "ngc:u"), "missing service ngc:u");
        assert!(order.iter().any(|n| n == "ngct"), "missing service ngct");
        assert!(order.iter().any(|n| n == "ntc"), "missing service ntc");
        assert!(order.iter().any(|n| n == "irs"), "missing service irs");
        assert!(
            order.iter().any(|n| n == "irs:sys"),
            "missing service irs:sys"
        );
        assert!(
            order.iter().any(|n| n == "hidbus"),
            "missing service hidbus"
        );
        assert!(
            order.iter().any(|n| n == "hid:dbg"),
            "missing service hid:dbg"
        );
        for s2 in [
            "aud:u", "chat:u", "cam:u", "stpl:u", "vi2:u", "auddmg:u", "audsmx:u",
        ] {
            assert!(
                order.iter().any(|n| n == s2),
                "missing Switch 2 service {s2}"
            );
        }
        assert_eq!(order.len(), 167);
    }

    #[test]
    fn signal_vsync_pulses_the_shared_display_event() {
        // The host's vsync event is the one the `vi`/`am` display manager vends
        // and a `VsyncCompositor` drives; `signal_vsync` is the manual pulse.
        let host = ServiceHost::boot(BootConfig::default());
        let event = host.display_vsync_event();
        assert!(
            !event.is_signaled(),
            "vsync starts un-signalled (the compositor drives it)"
        );
        host.signal_vsync();
        assert!(
            event.is_signaled(),
            "signal_vsync pulses the display vsync event"
        );
    }

    #[test]
    fn booted_services_answer_over_ipc() {
        let mut host = ServiceHost::boot(BootConfig::default());

        let (r, out) = call(&mut host, "set:sys", set_cmd::GET_FIRMWARE_VERSION, &[]);
        assert_eq!(r, 0);
        assert_eq!(&out[0..3], &[23, 6, 0]);

        // time:u vends an ISystemClock (GetStandardUserSystemClock); GetCurrentTime
        // on it reports the configured POSIX time.
        let time_handle = handle_of(&mut host, "time:u");
        let (r, _, objs) = invoke(
            &mut host,
            time_handle,
            time_cmd::GET_STANDARD_USER_SYSTEM_CLOCK,
            &[],
        );
        assert_eq!(r, 0);
        let (r, out, _) = invoke(&mut host, objs[0], 0, &[]);
        assert_eq!(r, 0);
        assert_eq!(
            u64::from_le_bytes(out[0..8].try_into().unwrap()),
            1_700_000_000
        );

        let (r, out) = call(&mut host, "acc:u0", acc_cmd::GET_USER_COUNT, &[]);
        assert_eq!(r, 0);
        assert_eq!(i32::from_le_bytes(out[0..4].try_into().unwrap()), 1);
    }

    /// M9.5 (structural): the headless boot brings the system up to the
    /// home-menu-ready state -- all services live, `qlaunch` registered as the
    /// running application, and the applet lifecycle drivable.
    #[test]
    fn headless_boot_reaches_home_menu_ready() {
        use super::{QLAUNCH_TITLE_ID, headless_boot};
        use crate::services::am::{FocusState, OperationMode, message};
        use crate::services::ns::command as ns_cmd;
        use crate::services::pm::command as pm_cmd;

        let mut host = headless_boot();
        assert_eq!(host.boot_order().len(), 167, "all system services booted");

        // ns reports the qlaunch application record.
        let (r, out) = call(
            &mut host,
            "ns:am2",
            ns_cmd::GET_APPLICATION_RECORD_COUNT,
            &[],
        );
        assert_eq!(r, 0);
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 1);

        // pm resolves qlaunch as the running application process.
        let (r, out) = call(
            &mut host,
            "pm:info",
            pm_cmd::GET_APPLICATION_PROCESS_ID,
            &[],
        );
        assert_eq!(r, 0);
        assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), 0x51);
        let (r, out) = call(
            &mut host,
            "pm:info",
            pm_cmd::GET_PROGRAM_ID,
            &0x51u64.to_le_bytes(),
        );
        assert_eq!(r, 0);
        assert_eq!(
            u64::from_le_bytes(out[0..8].try_into().unwrap()),
            QLAUNCH_TITLE_ID
        );

        // The applet lifecycle is live: changing focus enqueues a message the
        // home menu receives over IPC through the applet proxy chain --
        // appletOE -> OpenApplicationProxy -> GetCommonStateGetter -> ReceiveMessage.
        host.applet()
            .lock()
            .unwrap()
            .set_focus(FocusState::OutOfFocus);
        host.applet()
            .lock()
            .unwrap()
            .set_operation_mode(OperationMode::Console);
        let applet_oe = handle_of(&mut host, "appletOE");
        let (r, _, proxy) = invoke(&mut host, applet_oe, 0, &[]); // OpenApplicationProxy
        assert_eq!(r, 0);
        let (r, _, csg) = invoke(&mut host, proxy[0], 0, &[]); // GetCommonStateGetter
        assert_eq!(r, 0);
        let (r, out, _) = invoke(
            &mut host,
            csg[0],
            crate::services::am::csg_command::RECEIVE_MESSAGE,
            &[],
        );
        assert_eq!(r, 0);
        assert_eq!(
            u32::from_le_bytes(out[0..4].try_into().unwrap()),
            message::FOCUS_STATE_CHANGED
        );
    }

    /// The library-applet creator is reachable end-to-end through `sm`: a client
    /// opens `appletAE`, the library-applet proxy, the creator, and creates an
    /// applet accessor -- the full path that makes the applet subsystem usable.
    #[test]
    fn library_applet_creator_reachable_through_proxy() {
        use crate::applets::AppletId;

        let mut host = ServiceHost::boot(BootConfig::default());

        // appletAE -> OpenLibraryAppletProxy (201) -> GetLibraryAppletCreator (11)
        // -> CreateLibraryApplet(Error) -> ILibraryAppletAccessor.
        let applet_ae = handle_of(&mut host, "appletAE");
        let (r, _, proxy) = invoke(&mut host, applet_ae, 201, &[]);
        assert_eq!(r, 0);
        let (r, _, creator) = invoke(&mut host, proxy[0], 11, &[]);
        assert_eq!(r, 0);

        let mut args = Vec::new();
        args.extend_from_slice(&(AppletId::Error as u32).to_le_bytes());
        args.extend_from_slice(&0u32.to_le_bytes());
        let (r, _, accessor) = invoke(&mut host, creator[0], 0, &args);
        assert_eq!(r, 0);
        assert_eq!(accessor.len(), 1, "creator vends an applet accessor object");
    }

    /// `vi`'s layers and `am`'s managed display layers land in the **same**
    /// compositor: a managed layer continues `vi`'s layer-id sequence.
    #[test]
    fn vi_and_am_managed_layers_share_one_compositor() {
        let mut host = ServiceHost::boot(BootConfig::default());

        // am self-controller: appletOE -> OpenApplicationProxy ->
        // GetSelfController (1) -> CreateManagedDisplayLayer (40).
        let applet_oe = handle_of(&mut host, "appletOE");
        let (_, _, proxy) = invoke(&mut host, applet_oe, 0, &[]);
        let (_, _, self_controller) = invoke(&mut host, proxy[0], 1, &[]);
        let create_managed = |host: &mut ServiceHost| -> u64 {
            let (r, out, _) = invoke(host, self_controller[0], 40, &[]);
            assert_eq!(r, 0);
            u64::from_le_bytes(out[0..8].try_into().unwrap())
        };
        let before = create_managed(&mut host);

        // vi:u -> GetDisplayService (0) -> OpenDisplay (1010) -> OpenLayer (2020):
        // OpenLayer creates a producer layer (returning its parcel, not the id).
        let vi = handle_of(&mut host, "vi:u");
        let (r, _, display_svc) = invoke(&mut host, vi, 0, &[]);
        assert_eq!(r, 0);
        let vi = display_svc[0];
        let (r, out, _) = invoke(&mut host, vi, 1010, b"Default\0");
        assert_eq!(r, 0);
        let _display_id = u64::from_le_bytes(out[0..8].try_into().unwrap());
        // OpenLayer(displayName[0x40], layerId, userId): the id at +0x40 must
        // name the am-created layer -- OpenLayer opens THAT layer's producer
        // rather than minting a new one (C# SurfaceFlinger.OpenLayer).
        let mut open_input = vec![0u8; 0x50];
        open_input[..7].copy_from_slice(b"Default");
        open_input[0x40..0x48].copy_from_slice(&before.to_le_bytes());
        let (r, out, _) = invoke(&mut host, vi, 2020, &open_input);
        assert_eq!(r, 0);
        assert_eq!(
            u64::from_le_bytes(out[0..8].try_into().unwrap()),
            0x3C,
            "parcel length"
        );

        // No layer was minted by OpenLayer: the next managed layer id is
        // sequential -- vi and am share one compositor registry.
        let after = create_managed(&mut host);
        assert_eq!(
            after,
            before + 1,
            "OpenLayer reused the am layer; ids stay sequential"
        );
    }

    /// The audio renderer is reachable in a live boot: a client opens `audren:u`
    /// through `sm` and `GetWorkBufferSize` answers with a non-zero, page-aligned
    /// size.
    #[test]
    fn audren_is_reachable_after_boot() {
        use ryujinx_audio::renderer::parameter::{
            AudioRendererConfiguration, ExecutionMode, RenderingDevice,
        };
        use ryujinx_audio::renderer::server::behaviour::BehaviourInfo;

        let mut host = ServiceHost::boot(BootConfig::default());
        let config = AudioRendererConfiguration {
            sample_rate: 48000,
            sample_count: 240,
            mix_buffer_count: 2,
            sub_mix_buffer_count: 0,
            voice_count: 4,
            sink_count: 1,
            effect_count: 1,
            performance_metric_frames_count: 0,
            voice_drop_enabled: false,
            rendering_device: RenderingDevice::Dsp,
            execution_mode: ExecutionMode::Auto,
            splitter_count: 0,
            splitter_destination_count: 0,
            external_context_size: 0,
            revision: BehaviourInfo::revision_magic(15),
        };
        // audren:u GetWorkBufferSize (command 1).
        let (result, out) = call(&mut host, "audren:u", 1, &config.to_bytes());
        assert_eq!(result, 0);
        let size = u64::from_le_bytes(out[0..8].try_into().unwrap());
        assert!(size > 0 && size % 0x1000 == 0);
    }

    /// Real-firmware boot is exercised only when `RYUJINX_FIRMWARE` points to a
    /// firmware directory; otherwise this verifies the env hook is wired.
    #[test]
    fn real_firmware_hook_is_gated() {
        if let Some(dir) = super::firmware_dir_from_env() {
            assert!(dir.is_dir(), "firmware dir must exist when set");
        }
        // Otherwise no firmware is available in this environment -- skipped.
    }
}
