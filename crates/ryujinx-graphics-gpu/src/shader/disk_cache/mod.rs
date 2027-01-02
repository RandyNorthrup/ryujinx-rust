// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader disk cache types.

mod background_disk_cache_writer;
mod binary_serializer;
mod compression_algorithm;
mod disk_cache_common;
mod disk_cache_gpu_accessor;
mod disk_cache_guest_storage;
mod disk_cache_host_storage;
mod disk_cache_load_error;
mod disk_cache_load_result;
mod disk_cache_output_streams;
mod guest_code_and_cb_data;
mod parallel_disk_cache_loader;
mod portable_validator;
mod shader_binary_serializer;

pub use background_disk_cache_writer::BackgroundDiskCacheWriter;
pub use binary_serializer::BinarySerializer;
pub use compression_algorithm::CompressionAlgorithm;
pub use disk_cache_common::{get_compression_algorithm, open_file};
pub use disk_cache_gpu_accessor::DiskCacheGpuAccessor;
pub use disk_cache_guest_storage::DiskCacheGuestStorage;
pub use disk_cache_host_storage::{
    CODEGEN_VERSION, DiskCacheHeaderSummary, DiskCacheHostStorage, FILE_FORMAT_VERSION_PACKED,
    HostCacheEntry, SharedCacheEntry, host_codegen_caps, is_compatible_shared_version,
    read_shader_program_info, write_shader_program_info,
};
pub use disk_cache_load_error::DiskCacheLoadError;
pub use disk_cache_load_result::DiskCacheLoadResult;
pub use disk_cache_output_streams::DiskCacheOutputStreams;
pub use guest_code_and_cb_data::GuestCodeAndCbData;
pub use parallel_disk_cache_loader::ParallelDiskCacheLoader;
pub use portable_validator::{
    MAX_GUEST_CB1_BYTES, MAX_GUEST_CODE_BYTES, validate_portable_cache_bodies,
};
pub use shader_binary_serializer::{
    pack as pack_shader_binaries, unpack as unpack_shader_binaries,
};
