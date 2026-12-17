// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The GL `Program`: a linked GLSL vertex+fragment program implementing the GAL
//! [`Program`] trait.
//!
//! The OpenGL shader translator emits GLSL, so a [`GlProgram`] compiles + links
//! the GLSL `code` of its [`ShaderSource`] stages. Mirrors `VulkanProgram` and
//! the program half of C# `Ryujinx.Graphics.OpenGL.Program`.

use ryujinx_graphics_gal::{Program, ProgramLinkStatus, ShaderSource, ShaderStage};

use crate::context::{compile_compute_program, compile_program};

/// A linked GL program (vertex + fragment).
pub struct GlProgram {
    program: u32,
    status: ProgramLinkStatus,
}

impl GlProgram {
    /// Compile + link the GLSL stages in `shaders`: a single `Compute` stage
    /// yields a compute program, otherwise `Vertex`+`Fragment` a graphics one. A
    /// missing stage or a compile/link error yields a program with
    /// [`ProgramLinkStatus::Failure`].
    #[must_use]
    pub fn new(shaders: &[ShaderSource]) -> Self {
        let stage_src = |stage| {
            shaders
                .iter()
                .find(|s| s.stage == stage)
                .and_then(|s| s.code.clone())
        };
        let failed = Self {
            program: 0,
            status: ProgramLinkStatus::Failure,
        };
        if let Some(comp) = stage_src(ShaderStage::Compute) {
            return compile_compute_program(&comp).map_or(failed, |program| Self {
                program,
                status: ProgramLinkStatus::Success,
            });
        }
        let Some((vert, frag)) =
            stage_src(ShaderStage::Vertex).zip(stage_src(ShaderStage::Fragment))
        else {
            return failed;
        };
        compile_program(&vert, &frag).map_or(failed, |program| Self {
            program,
            status: ProgramLinkStatus::Success,
        })
    }

    /// The linked GL program name (0 if linking failed).
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.program
    }

    /// Whether the program linked successfully.
    #[must_use]
    pub const fn is_linked(&self) -> bool {
        matches!(self.status, ProgramLinkStatus::Success)
    }

    /// Reconstruct a linked program from a blob produced by
    /// [`Program::get_binary`] (`[u32 format-le][program binary]`), via
    /// `glProgramBinary`. A truncated blob or a driver rejection (e.g. a binary
    /// from a different GPU/driver) yields a [`ProgramLinkStatus::Failure`]
    /// program, so the caller falls back to recompiling from source.
    #[must_use]
    pub fn from_binary(blob: &[u8]) -> Self {
        let failed = Self {
            program: 0,
            status: ProgramLinkStatus::Failure,
        };
        let Some(format_bytes) = blob.get(0..4) else {
            return failed;
        };
        let format = u32::from_le_bytes([
            format_bytes[0],
            format_bytes[1],
            format_bytes[2],
            format_bytes[3],
        ]);
        let binary = &blob[4..];
        let Ok(len) = i32::try_from(binary.len()) else {
            return failed;
        };
        // SAFETY: a GL context is current. `glProgramBinary` validates the blob
        // and sets `GL_LINK_STATUS` to false on rejection, which we check before
        // accepting the program.
        unsafe {
            let program = gl::CreateProgram();
            if program == 0 {
                return failed;
            }
            gl::ProgramBinary(program, format, binary.as_ptr().cast(), len);
            let mut status = 0i32;
            gl::GetProgramiv(program, gl::LINK_STATUS, &raw mut status);
            if status == i32::from(gl::TRUE) {
                Self {
                    program,
                    status: ProgramLinkStatus::Success,
                }
            } else {
                gl::DeleteProgram(program);
                failed
            }
        }
    }
}

impl Drop for GlProgram {
    fn drop(&mut self) {
        // SAFETY: a GL context is current; deleting 0 is a no-op.
        unsafe { gl::DeleteProgram(self.program) };
    }
}

impl Program for GlProgram {
    fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
        self.status
    }

    fn get_binary(&self) -> Vec<u8> {
        if !self.is_linked() {
            return Vec::new();
        }
        // SAFETY: a GL context is current and `program` is a linked program.
        unsafe {
            let mut len = 0i32;
            gl::GetProgramiv(self.program, gl::PROGRAM_BINARY_LENGTH, &raw mut len);
            if len <= 0 {
                return Vec::new();
            }
            let mut buf = vec![0u8; usize::try_from(len).unwrap_or(0)];
            let mut format = 0u32;
            let mut written = 0i32;
            gl::GetProgramBinary(
                self.program,
                len,
                &raw mut written,
                &raw mut format,
                buf.as_mut_ptr().cast(),
            );
            buf.truncate(usize::try_from(written).unwrap_or(0));
            // Prepend the driver's binary-format token; `from_binary` needs it to
            // feed `glProgramBinary`. Layout: `[u32 format-le][program binary]`.
            let mut out = Vec::with_capacity(buf.len() + 4);
            out.extend_from_slice(&format.to_le_bytes());
            out.extend_from_slice(&buf);
            out
        }
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::GlProgram;
    use crate::context::GlContext;
    use ryujinx_graphics_gal::{
        Program, ProgramLinkStatus, ShaderSource, ShaderStage, TargetLanguage,
    };

    fn glsl(code: &str, stage: ShaderStage) -> ShaderSource {
        ShaderSource {
            code: Some(code.to_owned()),
            binary_code: None,
            stage,
            language: TargetLanguage::Glsl,
        }
    }

    #[test]
    fn links_a_glsl_program() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let shaders = [
            glsl(
                "#version 430 core\nvoid main() { gl_Position = vec4(0.0); }\n",
                ShaderStage::Vertex,
            ),
            glsl(
                "#version 430 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n",
                ShaderStage::Fragment,
            ),
        ];
        let program = GlProgram::new(&shaders);
        assert_eq!(program.check_program_link(true), ProgramLinkStatus::Success);
        assert_ne!(program.id(), 0);
        // The driver emits a program binary for the linked program (length is
        // driver-dependent); just exercise the path.
        program.get_binary();
    }

    #[test]
    fn program_binary_round_trips_via_get_and_from_binary() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let shaders = [
            glsl(
                "#version 430 core\nvoid main() { gl_Position = vec4(0.0); }\n",
                ShaderStage::Vertex,
            ),
            glsl(
                "#version 430 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n",
                ShaderStage::Fragment,
            ),
        ];
        let program = GlProgram::new(&shaders);
        assert!(program.is_linked());
        let blob = program.get_binary();
        // Some drivers expose no program binary; only round-trip when one exists.
        if blob.len() <= 4 {
            eprintln!("skipping: driver exposes no program binary");
            return;
        }
        let reloaded = GlProgram::from_binary(&blob);
        assert_eq!(
            reloaded.check_program_link(true),
            ProgramLinkStatus::Success
        );
        assert_ne!(reloaded.id(), 0);
        // A truncated/garbage blob is rejected, never accepted as linked.
        assert_eq!(
            GlProgram::from_binary(&[]).check_program_link(true),
            ProgramLinkStatus::Failure
        );
        assert_eq!(
            GlProgram::from_binary(&[1, 2, 3]).check_program_link(true),
            ProgramLinkStatus::Failure
        );
    }

    #[test]
    fn reports_link_failure_for_bad_glsl() {
        let Ok(_ctx) = GlContext::new() else {
            eprintln!("skipping: headless GL unavailable");
            return;
        };
        let shaders = [
            glsl("#version 430 core\nnonsense not glsl", ShaderStage::Vertex),
            glsl(
                "#version 430 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n",
                ShaderStage::Fragment,
            ),
        ];
        let program = GlProgram::new(&shaders);
        assert_eq!(program.check_program_link(true), ProgramLinkStatus::Failure);
        assert_eq!(program.id(), 0);
    }
}
