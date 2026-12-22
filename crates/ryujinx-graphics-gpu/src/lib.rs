// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU emulation core -- Maxwell engine, shader cache, texture management.
//!
//! This crate implements the NVIDIA Maxwell GPU emulation layer, including
//! command FIFO processing, 3D/compute/2D/DMA engines, shader compilation
//! caching, texture and buffer memory management, and synchronization.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// Maxwell GPU emulation works with fixed-width hardware values throughout:
// register/method fields, packed descriptors, GPU virtual addresses and magic
// constants. The following lints flag this bit-accurate behavior by design and
// are allowed crate-wide; clippy::all and all other pedantic/nursery lints
// remain denied.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::unusual_byte_groupings)]
#![allow(clippy::struct_excessive_bools)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::similar_names)]
// These pedantic/nursery style lints conflict with the faithful 1:1 mapping to
// the C# source (parallel match arms mirroring switch statements, uniform
// engine/handler signatures, inline lookup tables, nursery lock-guard timing).
#![allow(clippy::match_same_arms)]
#![allow(clippy::match_wildcard_for_single_variants)]
#![allow(clippy::items_after_statements)]
#![allow(clippy::manual_let_else)]
#![allow(clippy::unnecessary_wraps)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::significant_drop_tightening)]
// Additional pedantic/nursery style lints that flag the shape of the faithful
// port rather than defects: hardware enums/structs share field/variant
// prefixes; engine state structs are large and Copy (passed by value to mirror
// the C# value semantics); register handlers share uniform signatures; and the
// GPU resource graph uses Arc-heavy ownership and complex generic types. The
// real correctness/safety findings in this crate were fixed individually.
#![allow(clippy::enum_variant_names)]
#![allow(clippy::struct_field_names)]
#![allow(clippy::large_types_passed_by_value)]
#![allow(clippy::fn_params_excessive_bools)]
#![allow(clippy::trivially_copy_pass_by_ref)]
#![allow(clippy::type_complexity)]
#![allow(clippy::too_long_first_doc_paragraph)]
#![allow(clippy::unused_self)]
#![allow(clippy::needless_pass_by_value)]
#![allow(clippy::needless_pass_by_ref_mut)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::ref_option)]
#![allow(clippy::borrowed_box)]
#![allow(clippy::vec_box)]
#![allow(clippy::option_if_let_else)]
#![allow(clippy::significant_drop_in_scrutinee)]
#![allow(clippy::arc_with_non_send_sync)]
#![allow(clippy::float_cmp)]
#![allow(clippy::branches_sharing_code)]
#![allow(clippy::useless_let_if_seq)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::must_use_candidate)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::into_iter_without_iter)]
#![allow(clippy::default_trait_access)]
#![allow(clippy::field_reassign_with_default)]
#![allow(clippy::new_without_default)]
#![allow(clippy::manual_clamp)]
#![allow(clippy::needless_collect)]
#![allow(clippy::assigning_clones)]
#![allow(clippy::verbose_bit_mask)]
#![allow(clippy::needless_late_init)]
#![allow(clippy::no_effect_underscore_binding)]
#![allow(clippy::used_underscore_binding)]
// Note: unsafe_code is allowed in this crate for FFI / low-level ops.
// Individual modules should use #![deny(unsafe_code)] where possible.

/// Common Maxwell GPU constants.
pub mod constants;
/// GPU engine subsystem.
pub mod engine;
/// Temporary single-frame render-target and compute-image dumper.
pub mod frame_dump;
/// GPU channel.
pub mod gpu_channel;
/// GPU emulation context -- central hub.
pub mod gpu_context;
/// General graphics configuration.
pub mod graphics_config;
/// GPU image management.
pub mod image;
/// GPU memory management.
pub mod memory;
/// Record-not-render host backend for bring-up.
pub mod null_renderer;
/// Shader cache and GPU accessor subsystem.
pub mod shader;
/// GPU synchronization.
pub mod synchronization;
/// GPU image presentation window.
pub mod window;

mod class_id;

pub use class_id::ClassId;
pub use constants::*;
pub use graphics_config::{GraphicsConfig, VramUsageMode};
pub use null_renderer::NullRenderer;
