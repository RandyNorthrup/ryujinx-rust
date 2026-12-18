// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `acc` -- the user account service.
//!
//! Manages the console's user profiles (128-bit account UIDs) and which are
//! open, and vends the per-user baas (online account) manager and the async
//! result contexts that back the network-service commands. Mirrors C#
//! `Ryujinx.HLE` account services (`IAccountServiceForApplication`,
//! `AccountService.ManagerServer`, `IAsyncContext`).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// A 128-bit account user id.
pub type UserId = u128;

/// `acc` `IAccountServiceForApplication` command ids (this HLE subset).
pub mod command {
    /// `GetUserCount() -> i32`.
    pub const GET_USER_COUNT: u32 = 0;
    /// `GetUserExistence(UserId) -> bool`.
    pub const GET_USER_EXISTENCE: u32 = 1;
    /// `ListAllUsers() -> [UserId; n]`.
    pub const LIST_ALL_USERS: u32 = 2;
    /// `ListOpenUsers() -> [UserId; n]`.
    pub const LIST_OPEN_USERS: u32 = 3;
    /// `GetLastOpenedUser() -> UserId`.
    pub const GET_LAST_OPENED_USER: u32 = 4;
    /// `GetProfile(UserId) -> object<IProfile>`.
    pub const GET_PROFILE: u32 = 5;
    /// `IsUserRegistrationRequestPermitted(pid) -> bool`.
    pub const IS_USER_REGISTRATION_REQUEST_PERMITTED: u32 = 50;
    /// `TrySelectUserWithoutInteraction(bool) -> UserId`.
    pub const TRY_SELECT_USER_WITHOUT_INTERACTION: u32 = 51;
    /// `ListOpenContextStoredUsers() -> [UserId; n]` (5.0.0-5.1.0 alias).
    pub const LIST_OPEN_CONTEXT_STORED_USERS_V1: u32 = 60;
    /// `InitializeApplicationInfo(u64, pid)`: a no-op that acks Success.
    ///
    /// Faithful to C# `IAccountServiceForApplication`, which only logs. C# aliases
    /// the same handler across firmware versions -- 100 / 140 (6.0.0+) / 160 (13.0.0+).
    pub const INITIALIZE_APPLICATION_INFO_V1: u32 = 100;
    /// `GetBaasAccountManagerForApplication(UserId) -> object<IManagerForApplication>`.
    pub const GET_BAAS_ACCOUNT_MANAGER_FOR_APPLICATION: u32 = 101;
    /// `CheckNetworkServiceAvailabilityAsync() -> object<IAsyncContext>` (4.0.0+).
    pub const CHECK_NETWORK_SERVICE_AVAILABILITY_ASYNC: u32 = 103;
    /// `StoreSaveDataThumbnail(UserId, buffer<bytes, 5>)`.
    pub const STORE_SAVE_DATA_THUMBNAIL: u32 = 110;
    /// `ClearSaveDataThumbnail(UserId)`.
    pub const CLEAR_SAVE_DATA_THUMBNAIL: u32 = 111;
    /// `LoadOpenContext(UserId) -> object<IManagerForApplication>` (5.0.0+).
    pub const LOAD_OPEN_CONTEXT: u32 = 130;
    /// `ListOpenContextStoredUsers() -> [UserId; n]` (6.0.0+ alias).
    pub const LIST_OPEN_CONTEXT_STORED_USERS: u32 = 131;
    /// `InitializeApplicationInfo` (6.0.0+ alias); see [`INITIALIZE_APPLICATION_INFO_V1`].
    pub const INITIALIZE_APPLICATION_INFO_V2: u32 = 140;
    /// `ListQualifiedUsers() -> [UserId; n]` (6.0.0+).
    pub const LIST_QUALIFIED_USERS: u32 = 141;
    /// `IsUserAccountSwitchLocked() -> bool` (6.0.0+).
    pub const IS_USER_ACCOUNT_SWITCH_LOCKED: u32 = 150;
    /// `InitializeApplicationInfo` (13.0.0+ alias); see [`INITIALIZE_APPLICATION_INFO_V1`].
    pub const INITIALIZE_APPLICATION_INFO: u32 = 160;
}

/// `acc` module result codes (module 124, C# `Account/ResultCode.cs`).
mod rc {
    use crate::services::result;
    /// `NullArgument` -- a required user id was null.
    pub const NULL_ARGUMENT: u32 = result(124, 20);
    /// `InvalidBufferSize` -- an input buffer had the wrong size.
    pub const INVALID_BUFFER_SIZE: u32 = result(124, 31);
    /// `InvalidBuffer` -- a required input buffer was missing.
    pub const INVALID_BUFFER: u32 = result(124, 32);
    /// `Unknown41` -- an async result was queried before completion.
    pub const UNKNOWN41: u32 = result(124, 41);
    /// `UserNotFound` -- the requested user id is not registered.
    pub const USER_NOT_FOUND: u32 = result(124, 100);
    /// `MissingNetworkServiceLicenseKind` -- the async license context has no kind.
    pub const MISSING_NETWORK_SERVICE_LICENSE_KIND: u32 = result(124, 400);
}

/// The default profile nickname Ryujinx registers for the console's user
/// (C# `AccountManager` `AddUser("RyuPlayer", ...)`).
const DEFAULT_NICKNAME: &str = "RyuPlayer";

/// The default profile avatar (the JPEG C# embeds and hands to `AddUser`).
///
/// Byte-identical to `Ryujinx.HLE/.../Account/Acc/DefaultUserImage.jpg`, embedded
/// so `IProfile::GetImageSize`/`LoadImage` return the real avatar (its length and
/// its bytes) exactly as the reference does.
const DEFAULT_USER_IMAGE: &[u8] = include_bytes!("DefaultUserImage.jpg");

/// The fixed network-service account id C# reports (`ManagerServer`
/// `NetworkServiceAccountId = 0xcafe`).
const NETWORK_SERVICE_ACCOUNT_ID: i64 = 0xcafe;

/// Upper bound on the bytes materialised for a user-list receive buffer.
///
/// C# zero-fills the guest's whole recv buffer then writes each 16-byte uid; the
/// console has at most a handful of users, so 256 entries covers every real case
/// while bounding the host allocation for an over-large (or hostile) guest buffer.
const MAX_USER_LIST_BYTES: usize = 0x1000;

/// Device-global account state, mirroring the single C# `AccountManager`.
///
/// The top-level `acc:u0` service and every [`IManagerForApplication`] it vends
/// share one instance (via `Arc<Mutex<_>>`), so `StoreOpenContext` on a manager
/// and `ListOpenContextStoredUsers` on the top-level service observe the same
/// stored-open-user set -- exactly as C#'s shared `AccountManager` does.
#[derive(Default)]
struct AccountInner {
    /// Registered users.
    users: Vec<UserId>,
    /// Users currently signed in (C# `AccountState.Open`).
    open: Vec<UserId>,
    /// The most recently opened user, if any.
    last_opened: Option<UserId>,
    /// The open-user set captured by the last `StoreOpenContext` (starts empty).
    stored_opened: Vec<UserId>,
    /// Profile last-modified timestamp (Unix seconds); the boot POSIX time, the
    /// faithful analogue of C#'s per-profile `LastModifiedTimestamp` (set from the
    /// wall clock when a profile is created/modified).
    last_modified: i64,
    /// The loaded title's NACP `UserAccountSwitchLock` flag (false when no
    /// application is loaded), reported by `IsUserAccountSwitchLocked`.
    user_account_switch_lock: bool,
}

/// The account service: a set of users, some of which are open.
pub struct AccountService {
    /// The shared device-global account state.
    state: Arc<Mutex<AccountInner>>,
    /// Sub-objects (`IProfile`/`IManagerForApplication`/`IAsyncContext`) staged as
    /// move handles for the server to register after dispatch.
    pending: Vec<Box<dyn IpcService>>,
}

impl Default for AccountService {
    fn default() -> Self {
        Self {
            state: Arc::new(Mutex::new(AccountInner::default())),
            pending: Vec::new(),
        }
    }
}

impl AccountService {
    /// Create an account service with the given registered `users`, stamping
    /// profiles with `posix_time` (the boot Unix time) as their last-modified
    /// time, and reporting the loaded title's `switch_lock` NACP flag.
    #[must_use]
    pub fn with_users(users: Vec<UserId>, posix_time: u64, switch_lock: bool) -> Self {
        let last_modified = i64::try_from(posix_time).unwrap_or(i64::MAX);
        // C# `AccountManager`'s constructor signs the default/last user in
        // (`OpenUser(DefaultUserId)`) before any application launches, so a game
        // that lists open users at boot finds its preselected user already open.
        let first = users.first().copied();
        Self {
            state: Arc::new(Mutex::new(AccountInner {
                users,
                open: first.into_iter().collect(),
                last_opened: first,
                last_modified,
                user_account_switch_lock: switch_lock,
                ..AccountInner::default()
            })),
            pending: Vec::new(),
        }
    }

    /// Mark `user` as open (signed in), recording it as last opened.
    pub fn open_user(&self, user: UserId) {
        let mut state = self.locked();
        if state.users.contains(&user) && !state.open.contains(&user) {
            state.open.push(user);
            state.last_opened = Some(user);
        }
    }

    fn locked(&self) -> MutexGuard<'_, AccountInner> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn user_count(&self) -> usize {
        self.locked().users.len()
    }

    fn contains_user(&self, uid: UserId) -> bool {
        self.locked().users.contains(&uid)
    }

    fn all_users(&self) -> Vec<UserId> {
        self.locked().users.clone()
    }

    fn open_user_list(&self) -> Vec<UserId> {
        self.locked().open.clone()
    }

    fn stored_opened_users(&self) -> Vec<UserId> {
        self.locked().stored_opened.clone()
    }

    fn last_opened(&self) -> UserId {
        self.locked().last_opened.unwrap_or(0)
    }

    fn first_user(&self) -> Option<UserId> {
        self.locked().users.first().copied()
    }

    fn last_modified(&self) -> i64 {
        self.locked().last_modified
    }

    fn user_account_switch_lock(&self) -> bool {
        self.locked().user_account_switch_lock
    }

    /// Write a user-id array into the caller's receive-list buffer.
    ///
    /// Mirrors C# `ApplicationServiceServer.WriteUserList`: an absent recv buffer
    /// is `InvalidBuffer`; otherwise the buffer is zero-filled and each 16-byte
    /// uid written in turn, stopping at the buffer's capacity. The array is a
    /// `0xa` (recv-list) out buffer, so it goes in `recv_data` (which the bridge
    /// writes to the guest buffer) -- never the inline CMIF response.
    fn write_user_list(ctx: &ServiceContext, ids: &[UserId]) -> ServiceReply {
        let Some((_, size)) = ctx.request.out_buffer(0) else {
            return ServiceReply::err(rc::INVALID_BUFFER);
        };
        let cap_bytes = usize::try_from(size).unwrap_or(0).min(MAX_USER_LIST_BYTES);
        let count = ids.len().min(cap_bytes / 16);
        let mut data = vec![0u8; cap_bytes]; // C# FillWithZeros
        for (i, id) in ids[..count].iter().enumerate() {
            data[i * 16..i * 16 + 16].copy_from_slice(&id.to_le_bytes());
        }
        ServiceReply {
            recv_data: data,
            ..ServiceReply::ok(vec![])
        }
    }

    /// The online / open-context command family (baas manager, async network
    /// checks, save-data thumbnails, stored/qualified user lists). Split from
    /// [`IpcService::dispatch`] to keep each handler small.
    fn online(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetBaasAccountManagerForApplication / LoadOpenContext: CheckUserId
            // (null -> NullArgument), then vend an IManagerForApplication for the
            // user (no existence check, matching C#).
            command::GET_BAAS_ACCOUNT_MANAGER_FOR_APPLICATION | command::LOAD_OPEN_CONTEXT => {
                match check_user_id(ctx.input) {
                    Ok(uid) => {
                        self.pending.push(Box::new(IManagerForApplication::new(
                            uid,
                            Arc::clone(&self.state),
                        )));
                        ServiceReply::ok(vec![])
                    }
                    Err(e) => ServiceReply::err(e),
                }
            }
            // CheckNetworkServiceAvailabilityAsync -> a completed async context.
            command::CHECK_NETWORK_SERVICE_AVAILABILITY_ASYNC => {
                self.pending.push(Box::new(IAsyncContext::plain()));
                ServiceReply::ok(vec![])
            }
            // StoreSaveDataThumbnail: CheckUserId, then require a 0x24000-byte send
            // buffer (the thumbnail). No album backing here, so it is a validated
            // no-op (C# reads the buffer and returns Success without persisting).
            command::STORE_SAVE_DATA_THUMBNAIL => {
                if let Err(e) = check_user_id(ctx.input) {
                    return ServiceReply::err(e);
                }
                let Some(desc) = ctx.request.send_buffers.first() else {
                    return ServiceReply::err(rc::INVALID_BUFFER);
                };
                if desc.size != 0x2_4000 {
                    return ServiceReply::err(rc::INVALID_BUFFER_SIZE);
                }
                ServiceReply::ok(vec![])
            }
            // ClearSaveDataThumbnail: CheckUserId, then Success (no album backing).
            command::CLEAR_SAVE_DATA_THUMBNAIL => match check_user_id(ctx.input) {
                Ok(_) => ServiceReply::ok(vec![]),
                Err(e) => ServiceReply::err(e),
            },
            // ListOpenContextStoredUsers -> the stored open-user set (empty until a
            // manager's StoreOpenContext runs).
            command::LIST_OPEN_CONTEXT_STORED_USERS_V1
            | command::LIST_OPEN_CONTEXT_STORED_USERS => {
                Self::write_user_list(ctx, &self.stored_opened_users())
            }
            // ListQualifiedUsers -> all users (C# treats every user as qualified).
            command::LIST_QUALIFIED_USERS => Self::write_user_list(ctx, &self.all_users()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl IpcService for AccountService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            command::GET_USER_COUNT => {
                let count = i32::try_from(self.user_count()).unwrap_or(i32::MAX);
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            command::GET_USER_EXISTENCE => match check_user_id(ctx.input) {
                Ok(uid) => ServiceReply::ok(vec![u8::from(self.contains_user(uid))]),
                Err(e) => ServiceReply::err(e),
            },
            command::LIST_ALL_USERS => Self::write_user_list(ctx, &self.all_users()),
            command::LIST_OPEN_USERS => Self::write_user_list(ctx, &self.open_user_list()),
            command::GET_LAST_OPENED_USER => {
                ServiceReply::ok(self.last_opened().to_le_bytes().to_vec())
            }
            // GetProfile(UserId) -> IProfile: the game reads the user's nickname
            // through the returned object. Null id -> NullArgument, unknown user ->
            // UserNotFound (C# CheckUserId then TryGetUser).
            command::GET_PROFILE => match check_user_id(ctx.input) {
                Err(e) => ServiceReply::err(e),
                Ok(uid) if self.contains_user(uid) => {
                    self.pending
                        .push(Box::new(IProfile::new(uid, self.last_modified())));
                    ServiceReply::ok(vec![])
                }
                Ok(_) => ServiceReply::err(rc::USER_NOT_FOUND),
            },
            // IsUserRegistrationRequestPermitted(50): the acc:u0 service flag is
            // `Application`, and C# returns `_serviceFlag != Application` -> false.
            command::IS_USER_REGISTRATION_REQUEST_PERMITTED => ServiceReply::ok(vec![0]),
            // IsUserAccountSwitchLocked(150): the loaded title's NACP
            // `UserAccountSwitchLock` flag (false when no application is loaded).
            command::IS_USER_ACCOUNT_SWITCH_LOCKED => {
                ServiceReply::ok(vec![u8::from(self.user_account_switch_lock())])
            }
            // TrySelectUserWithoutInteraction(bool) -> UserId: with no users, a null
            // id + UserNotFound; otherwise the first registered user (C# `GetFirst`).
            command::TRY_SELECT_USER_WITHOUT_INTERACTION => self.first_user().map_or_else(
                || ServiceReply {
                    result: rc::USER_NOT_FOUND,
                    output: 0u128.to_le_bytes().to_vec(),
                    ..ServiceReply::default()
                },
                |uid| ServiceReply::ok(uid.to_le_bytes().to_vec()),
            ),
            // InitializeApplicationInfo(u64, pid): a no-op returning Success,
            // faithful to C# `IAccountServiceForApplication` (which only logs). The
            // guest's account init calls it during launch and aborts (`svcBreak`)
            // on any non-Success result.
            command::INITIALIZE_APPLICATION_INFO_V1
            | command::INITIALIZE_APPLICATION_INFO_V2
            | command::INITIALIZE_APPLICATION_INFO => ServiceReply::ok(vec![]),
            // The online / open-context family, delegated to keep this handler small.
            command::GET_BAAS_ACCOUNT_MANAGER_FOR_APPLICATION
            | command::CHECK_NETWORK_SERVICE_AVAILABILITY_ASYNC
            | command::STORE_SAVE_DATA_THUMBNAIL
            | command::CLEAR_SAVE_DATA_THUMBNAIL
            | command::LOAD_OPEN_CONTEXT
            | command::LIST_OPEN_CONTEXT_STORED_USERS_V1
            | command::LIST_OPEN_CONTEXT_STORED_USERS
            | command::LIST_QUALIFIED_USERS => self.online(ctx),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// Read a `UserId` from the front of a request's input, rejecting a null id.
///
/// Mirrors C# `ApplicationServiceServer.CheckUserId`: a missing/zero id is
/// `NullArgument`; any non-zero id is accepted (existence is checked separately
/// by the commands that need it).
fn check_user_id(input: &[u8]) -> Result<UserId, u32> {
    let uid = input
        .get(0..16)
        .map_or(0, |b| u128::from_le_bytes(b.try_into().expect("16 bytes")));
    if uid == 0 {
        Err(rc::NULL_ARGUMENT)
    } else {
        Ok(uid)
    }
}

/// `acc` `IProfile` command ids.
mod profile_command {
    /// `Get() -> (ProfileBase, buffer<UserData, 0x1a>)`.
    pub const GET: u32 = 0;
    /// `GetBase() -> ProfileBase`.
    pub const GET_BASE: u32 = 1;
    /// `GetImageSize() -> u32`.
    pub const GET_IMAGE_SIZE: u32 = 10;
    /// `LoadImage(buffer<bytes>) -> u32`.
    pub const LOAD_IMAGE: u32 = 11;
}

/// `IProfile` -- a user profile, vended by `GetProfile`. Exposes the profile base
/// (uid + last-modified timestamp + nickname) and the profile avatar image.
pub struct IProfile {
    uid: UserId,
    nickname: String,
    /// Last-modified timestamp (Unix seconds) written into the `ProfileBase`.
    last_modified: i64,
    /// The avatar image bytes (the embedded default user image).
    image: &'static [u8],
}

impl IProfile {
    /// Create a profile object for `uid` with the default nickname, avatar, and
    /// the given `last_modified` timestamp.
    #[must_use]
    pub fn new(uid: UserId, last_modified: i64) -> Self {
        Self {
            uid,
            nickname: DEFAULT_NICKNAME.to_owned(),
            last_modified,
            image: DEFAULT_USER_IMAGE,
        }
    }

    /// The 0x38-byte `ProfileBase`: uid (16) + last-modified timestamp (i64) +
    /// nickname (0x20-byte UTF-8, null-padded).
    fn profile_base(&self) -> Vec<u8> {
        let mut out = self.uid.to_le_bytes().to_vec();
        out.extend_from_slice(&self.last_modified.to_le_bytes()); // LastModifiedTimestamp
        let mut name = [0u8; 0x20];
        let bytes = self.nickname.as_bytes();
        let n = bytes.len().min(0x20 - 1); // null-terminated
        name[..n].copy_from_slice(&bytes[..n]);
        out.extend_from_slice(&name);
        out
    }

    /// `LoadImage`: write the avatar into the caller's receive buffer, replying
    /// with its byte length. C# returns `InvalidBufferSize` when the image does
    /// not fit the guest buffer.
    fn load_image(&self, ctx: &ServiceContext) -> ServiceReply {
        let buf_size = ctx.request.out_buffer(0).map_or(0, |(_, size)| size);
        if u64::try_from(self.image.len()).unwrap_or(u64::MAX) > buf_size {
            return ServiceReply::err(rc::INVALID_BUFFER_SIZE);
        }
        let len = u32::try_from(self.image.len()).unwrap_or(u32::MAX);
        ServiceReply {
            recv_data: self.image.to_vec(),
            ..ServiceReply::ok(len.to_le_bytes().to_vec())
        }
    }
}

impl IpcService for IProfile {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            profile_command::GET_BASE => ServiceReply::ok(self.profile_base()),
            // Get(): the ProfileBase plus a 0x80-byte UserData buffer. C# fills the
            // first fields (icon id 1, background colour id 1) and zeros the rest.
            profile_command::GET => {
                let mut user_data = vec![0u8; 0x80];
                user_data[4..8].copy_from_slice(&1u32.to_le_bytes()); // Icon ID
                user_data[8] = 1; // background colour id
                ServiceReply {
                    recv_data: user_data,
                    ..ServiceReply::ok(self.profile_base())
                }
            }
            // GetImageSize -> the avatar byte length (C# writes `Image.Length`).
            profile_command::GET_IMAGE_SIZE => {
                let len = u32::try_from(self.image.len()).unwrap_or(u32::MAX);
                ServiceReply::ok(len.to_le_bytes().to_vec())
            }
            // LoadImage -> the avatar bytes into the recv buffer + the length.
            profile_command::LOAD_IMAGE => self.load_image(ctx),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `IManagerForApplication` command ids (C# `AccountService.ManagerServer`).
mod manager_command {
    /// `CheckAvailability()`.
    pub const CHECK_AVAILABILITY: u32 = 0;
    /// `GetAccountId() -> NetworkServiceAccountId`.
    pub const GET_ACCOUNT_ID: u32 = 1;
    /// `EnsureIdTokenCacheAsync() -> object<IAsyncContext>`.
    pub const ENSURE_ID_TOKEN_CACHE_ASYNC: u32 = 2;
    /// `LoadIdTokenCacheDeprecated() -> (u32 size, buffer<bytes, 6>)`.
    pub const LOAD_ID_TOKEN_CACHE_DEPRECATED: u32 = 3;
    /// `LoadIdTokenCache() -> (u32 size, buffer<bytes, 6>)` (19.0.0+).
    pub const LOAD_ID_TOKEN_CACHE: u32 = 4;
    /// `GetNintendoAccountUserResourceCacheForApplication() -> (NintendoAccountId, ...)`.
    pub const GET_NINTENDO_ACCOUNT_USER_RESOURCE_CACHE_FOR_APPLICATION: u32 = 130;
    /// `StoreOpenContext()` (5.0.0+).
    pub const STORE_OPEN_CONTEXT: u32 = 160;
    /// `LoadNetworkServiceLicenseKindAsync() -> object<IAsyncNetworkServiceLicenseKindContext>` (6.0.0+).
    pub const LOAD_NETWORK_SERVICE_LICENSE_KIND_ASYNC: u32 = 170;
}

/// `IManagerForApplication` -- the per-user baas (online account) manager vended
/// by `GetBaasAccountManagerForApplication` / `LoadOpenContext`.
///
/// Offline it serves the account-availability + id-token-cache contract without
/// contacting any network service. Mirrors C# `AccountService.ManagerServer`.
pub struct IManagerForApplication {
    user_id: UserId,
    state: Arc<Mutex<AccountInner>>,
    /// The generated id-token, cached after the first `LoadIdTokenCache`
    /// (C# `_cachedTokenData`).
    cached_token: Option<Vec<u8>>,
    /// Async sub-contexts vended by this manager, staged as move handles.
    pending: Vec<Box<dyn IpcService>>,
}

impl IManagerForApplication {
    fn new(user_id: UserId, state: Arc<Mutex<AccountInner>>) -> Self {
        Self {
            user_id,
            state,
            cached_token: None,
            pending: Vec::new(),
        }
    }

    /// `LoadIdTokenCache`: write the (cached) id-token to the receive buffer and
    /// its byte length to the response. C# generates the token on first use and
    /// caches it; we do the same.
    fn load_id_token_cache(&mut self) -> ServiceReply {
        let uid = self.user_id;
        let token = self
            .cached_token
            .get_or_insert_with(|| generate_id_token(uid))
            .clone();
        let len = i32::try_from(token.len()).unwrap_or(i32::MAX);
        ServiceReply {
            recv_data: token,
            ..ServiceReply::ok(len.to_le_bytes().to_vec())
        }
    }
}

impl IpcService for IManagerForApplication {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CheckAvailability: online availability is not modelled; C# returns
            // Success unconditionally (even an error still needs the later calls).
            manager_command::CHECK_AVAILABILITY => ServiceReply::ok(vec![]),
            // GetAccountId and GetNintendoAccountUserResourceCacheForApplication
            // both write the fixed i64 NetworkServiceAccountId (the latter leaves
            // its NasUserBase struct + buffer unfilled in C#, so the output is the
            // same 8 bytes).
            manager_command::GET_ACCOUNT_ID
            | manager_command::GET_NINTENDO_ACCOUNT_USER_RESOURCE_CACHE_FOR_APPLICATION => {
                ServiceReply::ok(NETWORK_SERVICE_ACCOUNT_ID.to_le_bytes().to_vec())
            }
            // EnsureIdTokenCacheAsync -> a completed async context.
            manager_command::ENSURE_ID_TOKEN_CACHE_ASYNC => {
                self.pending.push(Box::new(IAsyncContext::plain()));
                ServiceReply::ok(vec![])
            }
            manager_command::LOAD_ID_TOKEN_CACHE_DEPRECATED
            | manager_command::LOAD_ID_TOKEN_CACHE => self.load_id_token_cache(),
            // StoreOpenContext: capture the currently-open users into the shared
            // stored set (C# `AccountManager.StoreOpenedUsers`).
            manager_command::STORE_OPEN_CONTEXT => {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                let open = state.open.clone();
                state.stored_opened = open;
                drop(state);
                ServiceReply::ok(vec![])
            }
            // LoadNetworkServiceLicenseKindAsync -> a completed async context that
            // additionally reports the license kind (Subscribed).
            manager_command::LOAD_NETWORK_SERVICE_LICENSE_KIND_ASYNC => {
                self.pending.push(Box::new(IAsyncContext::license(
                    NETWORK_SERVICE_LICENSE_SUBSCRIBED,
                )));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `NetworkServiceLicenseKind::Subscribed` (C# enum value 1); the only kind the
/// offline license context reports.
const NETWORK_SERVICE_LICENSE_SUBSCRIBED: u32 = 1;

/// `IAsyncContext` command ids (C# `IAsyncContext` + the license extension).
mod async_command {
    /// `GetSystemEvent() -> handle<copy>`.
    pub const GET_SYSTEM_EVENT: u32 = 0;
    /// `Cancel()`.
    pub const CANCEL: u32 = 1;
    /// `HasDone() -> bool`.
    pub const HAS_DONE: u32 = 2;
    /// `GetResult()`.
    pub const GET_RESULT: u32 = 3;
    /// `GetNetworkServiceLicenseKind() -> u32` (license contexts only).
    pub const GET_NETWORK_SERVICE_LICENSE_KIND: u32 = 100;
}

/// Which async context a given [`IAsyncContext`] is.
enum AsyncKind {
    /// A plain async context (`CheckNetworkServiceAvailabilityAsync`,
    /// `EnsureIdTokenCacheAsync`): only commands 0-3.
    Plain,
    /// A license-kind async context (`LoadNetworkServiceLicenseKindAsync`): also
    /// answers `GetNetworkServiceLicenseKind`(100). The inner `Option` mirrors
    /// C#'s `NetworkServiceLicenseKind?` (always `Some` in the offline vend path).
    License(Option<u32>),
}

/// `IAsyncContext` -- the result handle for an account async operation.
///
/// The offline async work has no remote to contact, so it completes immediately
/// (C#'s task body is `Task.CompletedTask`, which signals the system event at
/// once). The completion event is therefore created already signalled, and a
/// guest waiting on it returns straight away. Mirrors C# `IAsyncContext` and its
/// `IAsyncNetworkServiceLicenseKindContext` subclass.
pub struct IAsyncContext {
    /// The completion event (created signalled: the work is already done).
    event: ServiceEvent,
    /// Which context this is (plain, or license-kind reporting).
    kind: AsyncKind,
    /// The completion event, staged for the server to hand back as a copy handle.
    pending_events: Vec<ServiceEvent>,
}

impl IAsyncContext {
    fn new(kind: AsyncKind) -> Self {
        let event = ServiceEvent::new();
        event.signal();
        Self {
            event,
            kind,
            pending_events: Vec::new(),
        }
    }

    /// A plain async context (network-availability / id-token cache).
    fn plain() -> Self {
        Self::new(AsyncKind::Plain)
    }

    /// A license-kind async context reporting `kind`.
    fn license(kind: u32) -> Self {
        Self::new(AsyncKind::License(Some(kind)))
    }

    /// `GetNetworkServiceLicenseKind`: valid only on a license context, and only
    /// once the work has completed (always, here).
    fn get_license_kind(&self) -> ServiceReply {
        match self.kind {
            // A plain context does not expose this command at all.
            AsyncKind::Plain => ServiceReply::err(UNKNOWN_COMMAND),
            AsyncKind::License(kind) => {
                if !self.event.is_signaled() {
                    ServiceReply::err(rc::UNKNOWN41)
                } else if let Some(k) = kind {
                    ServiceReply::ok(k.to_le_bytes().to_vec())
                } else {
                    ServiceReply::err(rc::MISSING_NETWORK_SERVICE_LICENSE_KIND)
                }
            }
        }
    }
}

impl IpcService for IAsyncContext {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetSystemEvent -> the (signalled) completion event, as a copy handle.
            async_command::GET_SYSTEM_EVENT => {
                self.pending_events.push(self.event.clone());
                ServiceReply::ok(vec![])
            }
            // Cancel: the work is always initialized and already complete, so there
            // is nothing to cancel (C# succeeds once initialized).
            async_command::CANCEL => ServiceReply::ok(vec![]),
            // HasDone -> the completion event's signalled state (always true here).
            async_command::HAS_DONE => ServiceReply::ok(vec![u8::from(self.event.is_signaled())]),
            // GetResult: Success once signalled (always), else Unknown41.
            async_command::GET_RESULT => {
                if self.event.is_signaled() {
                    ServiceReply::ok(vec![])
                } else {
                    ServiceReply::err(rc::UNKNOWN41)
                }
            }
            async_command::GET_NETWORK_SERVICE_LICENSE_KIND => self.get_license_kind(),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

// ---------------------------------------------------------------------------
// baas id-token
// ---------------------------------------------------------------------------

/// The baas id-token issuer (C# `ManagerServer.GenerateIdToken`).
const TOKEN_ISSUER: &str = "https://e0d67c509fb203858ebcb2fe3f88c2aa.baas.nintendo.com";
/// The baas id-token audience.
const TOKEN_AUDIENCE: &str = "ed9e2f05d286f7b8";
/// The device serial number claim (C# `sn`).
const TOKEN_SERIAL: &str = "XAW10000000000";

/// The HMAC key used to sign the offline id-token.
///
/// C# signs the token with a throwaway RSA key generated per call; offline no
/// network service validates the signature, so the port signs a structurally
/// identical token (same claim set) with a fixed HS256 key. The observable
/// contract -- a valid, cached JWT and its byte length -- is preserved.
const TOKEN_SIGNING_KEY: &[u8] = b"ryujinx-rust.offline-baas-id-token";

/// Build the cached baas id-token for `user_id`.
///
/// A well-formed JWT (`base64url(header).base64url(payload).base64url(sig)`) whose
/// claims mirror C# `ManagerServer.GenerateIdToken`. The random device ids C#
/// fills are derived deterministically from the user id (offline nothing consumes
/// them), and the timestamps are fixed since the service layer has no injected
/// wall clock -- the token is never validated offline.
fn generate_id_token(user_id: UserId) -> Vec<u8> {
    let uid_bytes = user_id.to_le_bytes();
    let device_id = derive_device_bytes(&uid_bytes, b"di");
    let device_account_id = derive_device_bytes(&uid_bytes, b"bs:did");

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1_700_000_000, |d| d.as_secs());
    let header = serde_json::json!({ "alg": "HS256", "typ": "id_token" });
    let payload = serde_json::json!({
        "sub": hex_lower(&uid_bytes),
        "aud": TOKEN_AUDIENCE,
        "iss": TOKEN_ISSUER,
        "iat": now,
        "exp": now.saturating_add(10_800), // valid for 3 hours from issuance
        "jku": format!("{TOKEN_ISSUER}/1.0.0/certificates"),
        "di": hex_lower(&device_id),
        "sn": TOKEN_SERIAL,
        "bs:did": hex_lower(&device_account_id),
    });

    let signing_input = format!(
        "{}.{}",
        base64url(header.to_string().as_bytes()),
        base64url(payload.to_string().as_bytes())
    );
    let signature = base64url(&hmac_sha256(TOKEN_SIGNING_KEY, signing_input.as_bytes()));
    format!("{signing_input}.{signature}").into_bytes()
}

/// Derive a stable 16-byte device identifier from the user id and a `tag`.
///
/// C# fills these with random bytes; offline they are not consumed, so a
/// deterministic derivation keeps the token reproducible and testable.
fn derive_device_bytes(uid_bytes: &[u8], tag: &[u8]) -> [u8; 16] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(tag);
    hasher.update(uid_bytes);
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

/// HMAC-SHA256 of `msg` under `key` (the JWT HS256 signature).
fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    use hmac::{Hmac, Mac};
    use sha2::Sha256;
    let mut mac = <Hmac<Sha256>>::new_from_slice(key).expect("HMAC accepts any key length");
    mac.update(msg);
    mac.finalize().into_bytes().into()
}

/// Lower-case hex encoding (C# `Convert.ToHexString(...).ToLower()`).
fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// URL-safe base64 without padding (JWT segment encoding, RFC 7515).
fn base64url(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(ALPHABET[(n >> 18) as usize & 0x3F]));
        out.push(char::from(ALPHABET[(n >> 12) as usize & 0x3F]));
        if chunk.len() > 1 {
            out.push(char::from(ALPHABET[(n >> 6) as usize & 0x3F]));
        }
        if chunk.len() > 2 {
            out.push(char::from(ALPHABET[n as usize & 0x3F]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        AccountService, DEFAULT_USER_IMAGE, IAsyncContext, IManagerForApplication, async_command,
        base64url, command, generate_id_token, manager_command,
    };
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage, HipcRecvListDescriptor};
    use crate::sf::service::{IpcService, ServiceContext};

    fn call(svc: &mut dyn IpcService, id: u32, input: &[u8]) -> super::ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id: id,
            input,
            request: &request,
        })
    }

    fn call_with(
        svc: &mut dyn IpcService,
        id: u32,
        input: &[u8],
        request: &HipcMessage,
    ) -> super::ServiceReply {
        svc.dispatch(&ServiceContext {
            command_id: id,
            input,
            request,
        })
    }

    /// A request offering a single `size`-byte receive(-list) output buffer, for
    /// the commands that return an `array<Uid, 0xa>` or the profile image.
    fn recv_request(size: u64) -> HipcMessage {
        HipcMessage {
            recv_list: vec![HipcRecvListDescriptor {
                address: 0x1000,
                size,
            }],
            ..HipcMessage::default()
        }
    }

    /// Dispatch a list command with a receive buffer large enough for all users.
    fn call_list(svc: &mut dyn IpcService, id: u32) -> super::ServiceReply {
        let request = recv_request(u64::try_from(super::MAX_USER_LIST_BYTES).unwrap());
        svc.dispatch(&ServiceContext {
            command_id: id,
            input: &[],
            request: &request,
        })
    }

    #[test]
    fn tracks_users_and_open_state() {
        let alice: u128 = 0x1111_1111_1111_1111_1111_1111_1111_1111;
        let bob: u128 = 0x2222_2222_2222_2222_2222_2222_2222_2222;
        let mut svc = AccountService::with_users(vec![alice, bob], 0, false);

        assert_eq!(
            call(&mut svc, command::GET_USER_COUNT, &[]).output,
            2i32.to_le_bytes()
        );
        assert_eq!(
            call(&mut svc, command::GET_USER_EXISTENCE, &alice.to_le_bytes()).output,
            vec![1]
        );
        let carol: u128 = 0x3333_3333_3333_3333_3333_3333_3333_3333;
        assert_eq!(
            call(&mut svc, command::GET_USER_EXISTENCE, &carol.to_le_bytes()).output,
            vec![0]
        );

        // The first user is signed in at construction (C# `AccountManager`'s
        // constructor calls `OpenUser(DefaultUserId)` before any game runs).
        let boot_open = call_list(&mut svc, command::LIST_OPEN_USERS);
        assert!(
            boot_open.output.is_empty(),
            "the array goes in the recv buffer, not the inline response"
        );
        assert_eq!(boot_open.recv_data[0..16], alice.to_le_bytes());
        assert!(boot_open.recv_data[16..].iter().all(|&b| b == 0));
        assert_eq!(
            call(&mut svc, command::GET_LAST_OPENED_USER, &[]).output,
            alice.to_le_bytes()
        );

        svc.open_user(bob);
        // ListOpenUsers now also writes bob into the recv buffer.
        let open = call_list(&mut svc, command::LIST_OPEN_USERS);
        assert_eq!(open.recv_data[0..16], alice.to_le_bytes());
        assert_eq!(open.recv_data[16..32], bob.to_le_bytes());
        assert!(open.recv_data[32..].iter().all(|&b| b == 0));
        assert_eq!(
            call(&mut svc, command::GET_LAST_OPENED_USER, &[]).output,
            bob.to_le_bytes()
        );

        // ListAllUsers writes both uids (16 bytes each) into the recv buffer.
        let all = call_list(&mut svc, command::LIST_ALL_USERS);
        assert_eq!(all.recv_data[0..16], alice.to_le_bytes());
        assert_eq!(all.recv_data[16..32], bob.to_le_bytes());
    }

    /// The `array<Uid, 0xa>` list commands require a receive buffer (else
    /// `InvalidBuffer`) and fill it up to its capacity, never overflowing.
    #[test]
    fn list_commands_require_and_bound_the_recv_buffer() {
        let a: u128 = 0xA;
        let b: u128 = 0xB;
        let mut svc = AccountService::with_users(vec![a, b], 0, false);

        // No receive buffer -> InvalidBuffer (C# WriteUserList RecvListBuff.Count==0).
        assert_eq!(
            call(&mut svc, command::LIST_ALL_USERS, &[]).result,
            super::rc::INVALID_BUFFER
        );

        // A buffer that holds only one uid gets exactly one, and is not overrun.
        let one = call_with(&mut svc, command::LIST_ALL_USERS, &[], &recv_request(16));
        assert_eq!(one.recv_data.len(), 16);
        assert_eq!(one.recv_data[0..16], a.to_le_bytes());
    }

    /// `InitializeApplicationInfo` acks Success under all three firmware-version
    /// aliases (100 / 140 / 160). The guest aborts on any non-Success result; 160
    /// was the boot's `svcBreak` once `pl:u` was registered.
    #[test]
    fn initialize_application_info_acks_under_all_aliases() {
        let mut svc = AccountService::default();
        for id in [
            command::INITIALIZE_APPLICATION_INFO_V1,
            command::INITIALIZE_APPLICATION_INFO_V2,
            command::INITIALIZE_APPLICATION_INFO,
        ] {
            let reply = call(&mut svc, id, &[0u8; 16]);
            assert_eq!(reply.result, 0, "cmd {id} acks Success");
            assert_eq!(reply.output, [] as [u8; 0]);
        }
    }

    #[test]
    fn get_profile_vends_iprofile_with_nickname() {
        use super::{DEFAULT_NICKNAME, profile_command};
        let alice: u128 = 0x1111_1111_1111_1111_1111_1111_1111_1111;
        let posix_time: u64 = 1_700_000_000;
        let mut svc = AccountService::with_users(vec![alice], posix_time, false);

        // GetProfile for an unknown user fails; for a known user it vends IProfile.
        let bob: u128 = 0x2222_2222_2222_2222_2222_2222_2222_2222;
        assert_eq!(
            call(&mut svc, command::GET_PROFILE, &bob.to_le_bytes()).result,
            super::rc::USER_NOT_FOUND
        );
        assert_eq!(
            call(&mut svc, command::GET_PROFILE, &alice.to_le_bytes()).result,
            0
        );
        let mut profile = svc.take_pending_objects().pop().expect("IProfile");

        // GetBase: uid (16) + last-modified timestamp (8, the boot time) + 0x20-byte
        // nickname = 0x38 bytes.
        let request = HipcMessage::default();
        let base = profile.dispatch(&ServiceContext {
            command_id: profile_command::GET_BASE,
            input: &[],
            request: &request,
        });
        assert_eq!(base.result, 0);
        assert_eq!(base.output.len(), 0x38);
        assert_eq!(
            u128::from_le_bytes(base.output[0..16].try_into().unwrap()),
            alice
        );
        assert_eq!(
            i64::from_le_bytes(base.output[16..24].try_into().unwrap()),
            i64::try_from(posix_time).unwrap(),
            "LastModifiedTimestamp is the real boot time, not 0"
        );
        let name_end = base.output[24..]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(0x20);
        assert_eq!(&base.output[24..24 + name_end], DEFAULT_NICKNAME.as_bytes());

        // Get returns the same 0x38 ProfileBase in the response AND a 0x80-byte
        // UserData buffer (icon id 1, bg colour id 1).
        let got = profile.dispatch(&ServiceContext {
            command_id: profile_command::GET,
            input: &[],
            request: &request,
        });
        assert_eq!(got.result, 0);
        assert_eq!(got.output, base.output, "Get's ProfileBase matches GetBase");
        assert_eq!(got.recv_data.len(), 0x80);
        assert_eq!(
            u32::from_le_bytes(got.recv_data[4..8].try_into().unwrap()),
            1
        ); // icon
        assert_eq!(got.recv_data[8], 1); // background colour id

        // GetImageSize reports the real embedded avatar length; LoadImage writes the
        // avatar bytes when the buffer fits, else InvalidBufferSize.
        let size = profile.dispatch(&ServiceContext {
            command_id: profile_command::GET_IMAGE_SIZE,
            input: &[],
            request: &request,
        });
        let image_len = u32::try_from(DEFAULT_USER_IMAGE.len()).unwrap();
        assert_eq!(
            u32::from_le_bytes(size.output[0..4].try_into().unwrap()),
            image_len
        );
        assert!(
            image_len >= 1000,
            "the default avatar is a real multi-KB JPEG"
        );

        let big = recv_request(u64::from(image_len));
        let load = profile.dispatch(&ServiceContext {
            command_id: profile_command::LOAD_IMAGE,
            input: &[],
            request: &big,
        });
        assert_eq!(load.result, 0);
        assert_eq!(load.recv_data, DEFAULT_USER_IMAGE);
        assert_eq!(
            u32::from_le_bytes(load.output[0..4].try_into().unwrap()),
            image_len
        );

        // A too-small buffer -> InvalidBufferSize (no partial write).
        let small = recv_request(u64::from(image_len) - 1);
        let load_small = profile.dispatch(&ServiceContext {
            command_id: profile_command::LOAD_IMAGE,
            input: &[],
            request: &small,
        });
        assert_eq!(load_small.result, super::rc::INVALID_BUFFER_SIZE);
        assert_eq!(load_small.recv_data, [] as [u8; 0]);
    }

    #[test]
    fn user_selection_and_lock_queries() {
        let alice: u128 = 0xABCD;
        let mut svc = AccountService::with_users(vec![alice], 0, false);
        // Registration not permitted + switch not locked (no NACP lock) -> false.
        assert_eq!(
            call(
                &mut svc,
                command::IS_USER_REGISTRATION_REQUEST_PERMITTED,
                &[0u8; 8]
            )
            .output,
            vec![0]
        );
        assert_eq!(
            call(&mut svc, command::IS_USER_ACCOUNT_SWITCH_LOCKED, &[]).output,
            vec![0]
        );
        // A title whose NACP sets UserAccountSwitchLock reports locked (1).
        let mut locked = AccountService::with_users(vec![alice], 0, true);
        assert_eq!(
            call(&mut locked, command::IS_USER_ACCOUNT_SWITCH_LOCKED, &[]).output,
            vec![1]
        );
        // TrySelectUserWithoutInteraction returns the first registered user.
        let sel = call(
            &mut svc,
            command::TRY_SELECT_USER_WITHOUT_INTERACTION,
            &[0u8],
        );
        assert_eq!(sel.result, 0);
        assert_eq!(
            u128::from_le_bytes(sel.output[0..16].try_into().unwrap()),
            alice
        );
        // With no users, a null id + UserNotFound.
        let mut empty = AccountService::default();
        let none = call(
            &mut empty,
            command::TRY_SELECT_USER_WITHOUT_INTERACTION,
            &[0u8],
        );
        assert_eq!(none.result, super::rc::USER_NOT_FOUND);
        assert_eq!(
            u128::from_le_bytes(none.output[0..16].try_into().unwrap()),
            0
        );
    }

    /// The baas manager is vended by 101/130, rejects a null user id, and its
    /// commands report the fixed network-service account id.
    #[test]
    fn vends_baas_manager_and_reports_account_id() {
        let alice: u128 = 0x1234;
        let mut svc = AccountService::with_users(vec![alice], 0, false);

        // Null user id -> NullArgument, no object vended.
        assert_eq!(
            call(
                &mut svc,
                command::GET_BAAS_ACCOUNT_MANAGER_FOR_APPLICATION,
                &[0u8; 16]
            )
            .result,
            super::rc::NULL_ARGUMENT
        );
        assert!(svc.take_pending_objects().is_empty());

        // A valid id vends an IManagerForApplication.
        assert_eq!(
            call(
                &mut svc,
                command::GET_BAAS_ACCOUNT_MANAGER_FOR_APPLICATION,
                &alice.to_le_bytes()
            )
            .result,
            0
        );
        let mut manager = svc
            .take_pending_objects()
            .pop()
            .expect("IManagerForApplication");

        // CheckAvailability succeeds; GetAccountId and the resource-cache getter
        // both report NetworkServiceAccountId (0xcafe).
        assert_eq!(
            call(manager.as_mut(), manager_command::CHECK_AVAILABILITY, &[]).result,
            0
        );
        for id in [
            manager_command::GET_ACCOUNT_ID,
            manager_command::GET_NINTENDO_ACCOUNT_USER_RESOURCE_CACHE_FOR_APPLICATION,
        ] {
            let out = call(manager.as_mut(), id, &[]).output;
            assert_eq!(i64::from_le_bytes(out[0..8].try_into().unwrap()), 0xcafe);
        }
    }

    /// `LoadIdTokenCache` returns a well-formed, stable JWT and reports its length;
    /// the async getters vend a completed context.
    #[test]
    fn load_id_token_cache_and_async_contexts() {
        let alice: u128 = 0x5678;
        let mut manager = IManagerForApplication::new(alice, std::sync::Arc::default());

        let first = call(&mut manager, manager_command::LOAD_ID_TOKEN_CACHE, &[]);
        assert_eq!(first.result, 0);
        // The response is the token length; the token itself goes to the recv buffer.
        assert_eq!(
            usize::try_from(i32::from_le_bytes(first.output[0..4].try_into().unwrap())).unwrap(),
            first.recv_data.len()
        );
        // A well-formed JWT: three non-empty base64url segments.
        let token = String::from_utf8(first.recv_data.clone()).expect("ascii token");
        let segments: Vec<&str> = token.split('.').collect();
        assert_eq!(segments.len(), 3);
        assert!(segments.iter().all(|s| !s.is_empty()));

        // Cached: a second call returns the identical token (C# caches it).
        let second = call(
            &mut manager,
            manager_command::LOAD_ID_TOKEN_CACHE_DEPRECATED,
            &[],
        );
        assert_eq!(second.recv_data, first.recv_data);

        // EnsureIdTokenCacheAsync vends a completed IAsyncContext.
        assert_eq!(
            call(
                &mut manager,
                manager_command::ENSURE_ID_TOKEN_CACHE_ASYNC,
                &[]
            )
            .result,
            0
        );
        let mut ctx = manager.take_pending_objects().pop().expect("IAsyncContext");
        // GetSystemEvent hands back a signalled completion event (copy handle).
        assert_eq!(
            call(ctx.as_mut(), async_command::GET_SYSTEM_EVENT, &[]).result,
            0
        );
        let events = ctx.take_pending_events();
        assert_eq!(events.len(), 1);
        assert!(events[0].is_signaled());
        // HasDone -> true, GetResult -> Success, Cancel -> Success.
        assert_eq!(
            call(ctx.as_mut(), async_command::HAS_DONE, &[]).output,
            vec![1]
        );
        assert_eq!(call(ctx.as_mut(), async_command::GET_RESULT, &[]).result, 0);
        assert_eq!(call(ctx.as_mut(), async_command::CANCEL, &[]).result, 0);
    }

    /// The license async context reports Subscribed(1) from command 100; a plain
    /// context does not expose that command.
    #[test]
    fn license_kind_context_reports_subscription() {
        let alice: u128 = 0x9abc;
        let mut manager = IManagerForApplication::new(alice, std::sync::Arc::default());
        assert_eq!(
            call(
                &mut manager,
                manager_command::LOAD_NETWORK_SERVICE_LICENSE_KIND_ASYNC,
                &[]
            )
            .result,
            0
        );
        let mut ctx = manager
            .take_pending_objects()
            .pop()
            .expect("license IAsyncContext");
        let kind = call(
            ctx.as_mut(),
            async_command::GET_NETWORK_SERVICE_LICENSE_KIND,
            &[],
        );
        assert_eq!(kind.result, 0);
        assert_eq!(u32::from_le_bytes(kind.output[0..4].try_into().unwrap()), 1);

        // A plain context rejects command 100 (it does not implement it).
        let mut plain = IAsyncContext::plain();
        assert_eq!(
            call(
                &mut plain,
                async_command::GET_NETWORK_SERVICE_LICENSE_KIND,
                &[]
            )
            .result,
            crate::services::UNKNOWN_COMMAND
        );
    }

    /// `StoreOpenContext` on a manager captures the open users into the shared
    /// state that `ListOpenContextStoredUsers` on the top-level service reads;
    /// `ListQualifiedUsers` returns every registered user.
    #[test]
    fn store_open_context_shares_state_with_top_level() {
        let alice: u128 = 0xAAAA;
        let bob: u128 = 0xBBBB;
        let mut svc = AccountService::with_users(vec![alice, bob], 0, false);
        svc.open_user(alice);

        // Before StoreOpenContext the stored set is empty (recv buffer all-zero).
        assert!(
            call_list(&mut svc, command::LIST_OPEN_CONTEXT_STORED_USERS)
                .recv_data
                .iter()
                .all(|&b| b == 0)
        );

        // Vend a manager (via LoadOpenContext) and run StoreOpenContext.
        assert_eq!(
            call(&mut svc, command::LOAD_OPEN_CONTEXT, &alice.to_le_bytes()).result,
            0
        );
        let mut manager = svc
            .take_pending_objects()
            .pop()
            .expect("IManagerForApplication");
        assert_eq!(
            call(manager.as_mut(), manager_command::STORE_OPEN_CONTEXT, &[]).result,
            0
        );

        // Now the top-level service reports the (single) stored open user, and both
        // the 5.x (60) and 6.x (131) aliases agree.
        let stored = call_list(&mut svc, command::LIST_OPEN_CONTEXT_STORED_USERS);
        assert_eq!(stored.recv_data[0..16], alice.to_le_bytes());
        assert!(stored.recv_data[16..].iter().all(|&b| b == 0));
        let v1 = call_list(&mut svc, command::LIST_OPEN_CONTEXT_STORED_USERS_V1);
        assert_eq!(v1.recv_data, stored.recv_data);

        // ListQualifiedUsers returns both registered users.
        let qualified = call_list(&mut svc, command::LIST_QUALIFIED_USERS);
        assert_eq!(qualified.recv_data[0..16], alice.to_le_bytes());
        assert_eq!(qualified.recv_data[16..32], bob.to_le_bytes());
    }

    /// `CheckNetworkServiceAvailabilityAsync` (103) vends a completed async context
    /// (the offline network-availability probe always succeeds immediately).
    #[test]
    fn check_network_service_availability_async_vends_context() {
        let alice: u128 = 0xFACE;
        let mut svc = AccountService::with_users(vec![alice], 0, false);
        assert_eq!(
            call(
                &mut svc,
                command::CHECK_NETWORK_SERVICE_AVAILABILITY_ASYNC,
                &[]
            )
            .result,
            0
        );
        let mut ctx = svc.take_pending_objects().pop().expect("IAsyncContext");
        // The completion event is already signalled: HasDone -> true, GetResult -> ok.
        assert_eq!(
            call(ctx.as_mut(), async_command::HAS_DONE, &[]).output,
            vec![1]
        );
        assert_eq!(call(ctx.as_mut(), async_command::GET_RESULT, &[]).result, 0);
        // Being a plain (non-license) context, it rejects GetNetworkServiceLicenseKind.
        assert_eq!(
            call(
                ctx.as_mut(),
                async_command::GET_NETWORK_SERVICE_LICENSE_KIND,
                &[]
            )
            .result,
            crate::services::UNKNOWN_COMMAND
        );
    }

    /// `StoreSaveDataThumbnail` validates the 0x24000-byte send buffer; the clear
    /// variant only needs a valid user id.
    #[test]
    fn save_data_thumbnail_validation() {
        let alice: u128 = 0xC0DE;
        let mut svc = AccountService::with_users(vec![alice], 0, false);

        // Null user id -> NullArgument.
        assert_eq!(
            call(&mut svc, command::STORE_SAVE_DATA_THUMBNAIL, &[0u8; 16]).result,
            super::rc::NULL_ARGUMENT
        );
        // Valid id, but no send buffer -> InvalidBuffer.
        assert_eq!(
            call(
                &mut svc,
                command::STORE_SAVE_DATA_THUMBNAIL,
                &alice.to_le_bytes()
            )
            .result,
            super::rc::INVALID_BUFFER
        );
        // Wrong-size buffer -> InvalidBufferSize.
        let wrong = HipcMessage {
            send_buffers: vec![HipcBufferDescriptor {
                address: 0x1000,
                size: 0x100,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        assert_eq!(
            call_with(
                &mut svc,
                command::STORE_SAVE_DATA_THUMBNAIL,
                &alice.to_le_bytes(),
                &wrong
            )
            .result,
            super::rc::INVALID_BUFFER_SIZE
        );
        // Correct size -> Success.
        let ok = HipcMessage {
            send_buffers: vec![HipcBufferDescriptor {
                address: 0x1000,
                size: 0x2_4000,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        assert_eq!(
            call_with(
                &mut svc,
                command::STORE_SAVE_DATA_THUMBNAIL,
                &alice.to_le_bytes(),
                &ok
            )
            .result,
            0
        );

        // ClearSaveDataThumbnail: null -> NullArgument, valid -> Success.
        assert_eq!(
            call(&mut svc, command::CLEAR_SAVE_DATA_THUMBNAIL, &[0u8; 16]).result,
            super::rc::NULL_ARGUMENT
        );
        assert_eq!(
            call(
                &mut svc,
                command::CLEAR_SAVE_DATA_THUMBNAIL,
                &alice.to_le_bytes()
            )
            .result,
            0
        );
    }

    /// The id-token is a valid, stable JWT whose segments are URL-safe base64.
    #[test]
    fn id_token_is_well_formed_and_deterministic() {
        let token = generate_id_token(0x1357);
        let token2 = generate_id_token(0x1357);
        assert_eq!(token, token2, "token generation is deterministic");
        let text = String::from_utf8(token).expect("ascii");
        assert_eq!(text.split('.').count(), 3);
        // Only URL-safe base64 characters (plus the two dot separators).
        assert!(
            text.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        );

        // The base64url encoder matches the RFC 4648 vectors (URL-safe, no padding).
        assert_eq!(base64url(b""), "");
        assert_eq!(base64url(b"f"), "Zg");
        assert_eq!(base64url(b"fo"), "Zm8");
        assert_eq!(base64url(b"foo"), "Zm9v");
        assert_eq!(base64url(b"foob"), "Zm9vYg");
        assert_eq!(base64url(b"fooba"), "Zm9vYmE");
        assert_eq!(base64url(b"foobar"), "Zm9vYmFy");
    }
}
