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

use std::sync::Arc;

use parking_lot::Mutex;

use crate::applets::AppletContext;
use crate::services::UNKNOWN_COMMAND;
use crate::services::am::{
    ApplicationFunctions, CommonStateGetter, SharedApplet, make_launch_params,
};
use crate::services::am_applet::ILibraryAppletCreator;
use crate::services::am_controllers::{
    IAudioController, IDebugFunctions, IDisplayController, ISelfController, IWindowController,
    applet_capture_buffer,
};
use crate::services::display::{DisplayManager, SharedDisplay};
use crate::sf::event::ServiceEvent;
use crate::sf::memory::ServiceMemory;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// Default desired language reported to applications: a packed
/// `nn::settings::LanguageCode` for `en-US` (the host language settings feed this
/// once they are wired through).
const DEFAULT_LANGUAGE_CODE: u64 = u64::from_le_bytes(*b"en-US\0\0\0");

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
    applet_resource_user_id: u64,
    displays: SharedDisplay,
    /// The system-wide applet screenshot capture buffer, shared by every
    /// `IDisplayController` this proxy state vends (upstream's single
    /// `AppletCaptureBufferTransfer`).
    capture_buffer: ServiceMemory,
    /// The boot's save-data store + running-application program id, threaded to
    /// [`ApplicationFunctions`] for `EnsureSaveData`. A standalone proxy gets a
    /// store over the default data root (a real boot shares the host's).
    save_data: crate::services::save_data::SharedSaveData,
    program_id: crate::services::fs_proxy::ProgramIdSlot,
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
            applet_resource_user_id: DEFAULT_APPLET_RESOURCE_USER_ID,
            // A standalone proxy gets its own compositor; a real boot shares one
            // with `vi` via `with_displays`.
            displays: Arc::new(Mutex::new(DisplayManager::new())),
            capture_buffer: applet_capture_buffer(),
            save_data: Arc::new(crate::services::save_data::SaveDataStore::new(
                crate::services::save_data::default_data_root(),
            )),
            program_id: Arc::new(Mutex::new(0)),
        }
    }

    /// Share the `displays` compositor (with `vi`) for managed display layers.
    #[must_use]
    pub fn with_displays(mut self, displays: SharedDisplay) -> Self {
        self.displays = displays;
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
        Box::new(ApplicationFunctions::new(
            launch_parameter,
            self.desired_language,
            self.display_version.clone(),
            Arc::clone(&self.save_data),
            Arc::clone(&self.program_id),
        ))
    }

    fn window_controller(&self) -> Box<dyn IpcService> {
        Box::new(IWindowController::new(self.applet_resource_user_id))
    }

    fn self_controller(&self) -> Box<dyn IpcService> {
        Box::new(ISelfController::new(Arc::clone(&self.displays)))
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
            // OpenApplicationProxy / OpenSystemApplicationProxy.
            0 => vend(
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
            // GetAppletCommonFunctions (21): the same interface the system-applet
            // proxy vends at command 23.
            21 => vend(&mut self.pending, Box::new(IAppletCommonFunctions::new())),
            1000 => vend(&mut self.pending, debug_functions()),
            // GetProcessWindingController (10) and OpenLibraryAppletSelfAccessor
            // (20) vend a library-applet *process's* own introspection interfaces.
            // This HLE runs library applets in-process (`ILibraryAppletAccessor`),
            // so no guest opens `ILibraryAppletProxy` as a standalone library-applet
            // process and these are unreachable -- see FAITHFULNESS_AUDIT §7.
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
}
