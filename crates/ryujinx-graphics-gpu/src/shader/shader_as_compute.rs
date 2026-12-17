// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader program compiled as a compute shader.

use std::sync::Arc;

use ryujinx_graphics_gal::Program;
use ryujinx_graphics_shader::program::ShaderProgramInfo;
use ryujinx_graphics_shader::translation::resource_reservations::ResourceReservations;

/// A shader program that has been compiled as a compute shader.
// `Clone` mirrors the C# reference-sharing of `ShaderAsCompute` between the
// cached program and `DrawState` (the host program is an `Arc`).
#[derive(Clone)]
pub struct ShaderAsCompute {
    /// The host GPU program.
    pub host_program: Arc<dyn Program>,
    /// Shader program information.
    pub info: ShaderProgramInfo,
    /// Resource reservations for this shader.
    pub reservations: ResourceReservations,
}

impl ShaderAsCompute {
    /// Creates a new compute-compiled shader.
    pub fn new(
        host_program: Arc<dyn Program>,
        info: ShaderProgramInfo,
        reservations: ResourceReservations,
    ) -> Self {
        Self {
            host_program,
            info,
            reservations,
        }
    }
}
