// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Procedural macros for the Horizon IPC service framework.
//!
//! [`macro@commands`] turns an `impl` block whose methods are tagged
//! `#[command(N)]` into an `IpcService` implementation: it generates a
//! `dispatch` method that routes a CMIF command id to the matching method.
//! This removes the hand-written `match` boilerplate (the Rust analogue of
//! Ryujinx's `CmifCommandAttribute` / `HipcCommandHandler` generation).

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

use proc_macro::TokenStream;
use quote::quote;
use syn::{ImplItem, ItemImpl, LitInt, parse_macro_input};

/// Generate an `IpcService` implementation from an `impl` block.
///
/// Each method tagged `#[command(N)]` (with signature
/// `fn(&mut self, ctx: &ServiceContext) -> ServiceReply`) becomes a `dispatch`
/// arm for CMIF command id `N`. Unmatched command ids return an "unknown
/// command" error reply.
///
/// `IpcService`, `ServiceContext` and `ServiceReply` must be in scope at the
/// use site.
///
/// ```ignore
/// #[commands]
/// impl MyService {
///     #[command(0)]
///     fn initialize(&mut self, _ctx: &ServiceContext) -> ServiceReply { ServiceReply::ok(vec![]) }
///     #[command(1)]
///     fn get_value(&mut self, ctx: &ServiceContext) -> ServiceReply { /* ... */ }
/// }
/// ```
#[proc_macro_attribute]
pub fn commands(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut input = parse_macro_input!(item as ItemImpl);
    let self_ty = input.self_ty.clone();

    let mut arms = Vec::new();
    let mut errors = Vec::new();

    for impl_item in &mut input.items {
        let ImplItem::Fn(method) = impl_item else {
            continue;
        };
        // Find and strip a `#[command(N)]` attribute on this method.
        let mut command_id: Option<LitInt> = None;
        method.attrs.retain(|attr| {
            if attr.path().is_ident("command") {
                match attr.parse_args::<LitInt>() {
                    Ok(lit) => command_id = Some(lit),
                    Err(e) => errors.push(e.to_compile_error()),
                }
                false // remove the attribute
            } else {
                true
            }
        });

        if let Some(id) = command_id {
            let name = &method.sig.ident;
            arms.push(quote! { #id => self.#name(ctx), });
        }
    }

    let expanded = quote! {
        #input

        impl IpcService for #self_ty {
            fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
                #(#errors)*
                match ctx.command_id {
                    #(#arms)*
                    _ => ServiceReply::err(0xF601),
                }
            }
        }
    };
    expanded.into()
}
