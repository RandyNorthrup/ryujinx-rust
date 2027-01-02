// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Integration tests proving Maxwell fragment shaders emit real color/depth/alpha-test
//! outputs in both SPIR-V and GLSL, and that generated SPIR-V and GLSL pass external
//! Khronos validators (`spirv-val`, `glslangValidator`) on synthetic and retail shaders.

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicI32, Ordering};

use ryujinx_graphics_shader::descriptors::SetBindingPair;
use ryujinx_graphics_shader::enums::AlphaTestOp;
use ryujinx_graphics_shader::gpu_accessor::GpuAccessor;
use ryujinx_graphics_shader::program::GpuGraphicsState;
use ryujinx_graphics_shader::translation::target::{TargetApi, TargetLanguage, TranslationFlags};
use ryujinx_graphics_shader::translation::translation_options::TranslationOptions;
use ryujinx_graphics_shader::translation::translator;

struct SliceGpuAccessor {
    code: Vec<u64>,
    state: GpuGraphicsState,
    supports_bgra: bool,
    supports_demote: bool,
    supports_subgroup_quad: bool,
    next_tex_binding: AtomicI32,
    next_img_binding: AtomicI32,
}

impl SliceGpuAccessor {
    fn new(code: Vec<u64>, state: GpuGraphicsState) -> Self {
        Self {
            code,
            state,
            supports_bgra: true,
            supports_demote: false,
            supports_subgroup_quad: false,
            next_tex_binding: AtomicI32::new(0),
            next_img_binding: AtomicI32::new(0),
        }
    }
}

impl GpuAccessor for SliceGpuAccessor {
    fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
        let start = (address / 8) as usize;
        if start < self.code.len() {
            &self.code[start..]
        } else {
            &[]
        }
    }

    fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
        SetBindingPair::new(0, index + 1)
    }

    fn create_image_binding(&self, count: i32, _is_buffer: bool) -> SetBindingPair {
        let b = self
            .next_img_binding
            .fetch_add(count.max(1), Ordering::Relaxed);
        SetBindingPair::new(3, b)
    }

    fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
        SetBindingPair::new(1, index)
    }

    fn create_texture_binding(&self, count: i32, _is_buffer: bool) -> SetBindingPair {
        let b = self
            .next_tex_binding
            .fetch_add(count.max(1), Ordering::Relaxed);
        SetBindingPair::new(2, b)
    }

    fn query_graphics_state(&self) -> GpuGraphicsState {
        self.state.clone()
    }

    fn query_host_supports_bgra_format(&self) -> bool {
        self.supports_bgra
    }

    fn query_host_supports_demote_to_helper_invocation(&self) -> bool {
        self.supports_demote
    }

    fn query_host_supports_subgroup_quad(&self) -> bool {
        self.supports_subgroup_quad
    }

    fn query_sampler_array_length_from_pool(&self) -> i32 {
        64
    }

    fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
        64
    }

    fn query_texture_array_length_from_pool(&self) -> i32 {
        64
    }
}

/// Encode Maxwell `MOV32I Rd, imm32` (unconditional PT predicate).
fn mov32i(rd: u32, imm: f32) -> u64 {
    let bits = imm.to_bits();
    (0b00_0000_0100_0000_u64 << 50)
        | (u64::from(bits) << 20)
        | (7u64 << 16)
        | (0xFu64 << 12)
        | u64::from(rd & 0xFF)
}

/// Encode Maxwell `EXIT` (unconditional PT predicate, CCC=T=0xF).
const fn exit_inst() -> u64 {
    (0b11_1000_1100_0000_u64 << 50) | (7u64 << 16) | 0xFu64
}

/// Build an 80-byte (10 qword) SPH header for a fragment shader + Maxwell packets.
fn build_fragment_shader(omap_targets: i32, omap_depth: bool, insts: &[u64]) -> Vec<u64> {
    let mut header = [0i32; 20];
    // cw0: stage=5 (Fragment) at bits 10..14
    header[0] = 5 << 10;
    header[18] = omap_targets;
    header[19] = if omap_depth { 1 << 1 } else { 0 };

    let mut qwords = Vec::with_capacity(10 + insts.len() + insts.len() / 3 + 2);
    for pair in header.chunks_exact(2) {
        let lo = u64::from(u32::from_ne_bytes(pair[0].to_ne_bytes()));
        let hi = u64::from(u32::from_ne_bytes(pair[1].to_ne_bytes()));
        qwords.push(lo | (hi << 32));
    }

    // Maxwell bundles: 1 control word + 3 instructions per 32 bytes.
    for chunk in insts.chunks(3) {
        qwords.push(0); // scheduling control word
        qwords.extend_from_slice(chunk);
        for _ in chunk.len()..3 {
            qwords.push(exit_inst());
        }
    }
    qwords
}

fn validate_spirv(bytes: &[u8]) {
    let Ok(mut child) = Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return; // spirv-val not installed
    };
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(bytes)
        .expect("write spirv");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn validate_glsl(source: &str, stage: &str) {
    let Ok(mut child) = Command::new("glslangValidator")
        .arg("--stdin")
        .arg("-S")
        .arg(stage)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return; // glslangValidator not installed
    };
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(source.as_bytes())
        .expect("write glsl");
    let out = child.wait_with_output().expect("wait glslangValidator");
    assert!(
        out.status.success(),
        "glslangValidator failed on GLSL:\n{}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        source,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

const fn glsl_opts() -> TranslationOptions {
    TranslationOptions {
        target_language: TargetLanguage::Glsl,
        target_api: TargetApi::OpenGl,
        flags: TranslationFlags::NONE,
    }
}

const fn spv_opts() -> TranslationOptions {
    TranslationOptions {
        target_language: TargetLanguage::Spirv,
        target_api: TargetApi::Vulkan,
        flags: TranslationFlags::NONE,
    }
}

fn vulkan_state() -> GpuGraphicsState {
    GpuGraphicsState {
        origin_upper_left: true,
        ..Default::default()
    }
}

#[test]
fn fragment_shader_emits_real_color_outputs_in_spirv_and_glsl() {
    let code = build_fragment_shader(
        0xF, // RT0 RGBA
        false,
        &[
            mov32i(0, 1.0),
            mov32i(1, 0.25),
            mov32i(2, 0.5),
            mov32i(3, 1.0),
            exit_inst(),
        ],
    );

    // 1. GLSL path
    let mut ctx = translator::create_context(
        0,
        Box::new(SliceGpuAccessor::new(
            code.clone(),
            GpuGraphicsState::default(),
        )),
        glsl_opts(),
    );
    let glsl_prog = ctx.translate(false);
    let glsl = glsl_prog.code.as_deref().expect("GLSL source");

    assert!(
        !glsl.contains("/* LOAD */") && !glsl.contains("/* STORE */"),
        "GLSL must not emit placeholder load/store comments:\n{glsl}"
    );
    assert!(
        glsl.contains("out_attr0.x =")
            && glsl.contains("out_attr0.y =")
            && glsl.contains("out_attr0.z =")
            && glsl.contains("out_attr0.w ="),
        "Fragment GLSL must write all 4 RT0 color channels:\n{glsl}"
    );
    validate_glsl(glsl, "frag");

    // 2. SPIR-V path
    let mut spv_ctx = translator::create_context(
        0,
        Box::new(SliceGpuAccessor::new(code, vulkan_state())),
        spv_opts(),
    );
    let spv_prog = spv_ctx.translate(false);
    let spv = spv_prog.binary_code.as_deref().expect("SPIR-V binary");
    assert!(spv.len() >= 20, "SPIR-V binary too small");

    // Verify SPIR-V contains OpStore (opcode 62) instructions for fragment outputs!
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut idx = 5;
    let mut store_count = 0usize;
    while idx < words.len() {
        let word_count = (words[idx] >> 16) as usize;
        let opcode = words[idx] & 0xFFFF;
        assert!(word_count > 0, "invalid SPIR-V word count");
        if opcode == 62 {
            // OpStore
            store_count += 1;
        }
        idx += word_count;
    }
    assert!(
        store_count >= 4,
        "Expected >= 4 OpStore instructions for RGBA fragment outputs, got {store_count}"
    );
    validate_spirv(spv);
}

#[test]
fn fragment_shader_emits_depth_alpha_test_and_a2c_dither() {
    // RT0 RGBA (popcount = 4) => depth register = popcount(0xF) + 1 = R5.
    let code = build_fragment_shader(
        0xF,
        true,
        &[
            mov32i(0, 0.2),
            mov32i(1, 0.4),
            mov32i(2, 0.6),
            mov32i(3, 0.75),
            mov32i(5, 0.5),
            exit_inst(),
        ],
    );
    let mut state = vulkan_state();
    state.alpha_test_compare = AlphaTestOp::Greater;
    state.alpha_test_reference = 0.25;
    state.alpha_to_coverage_enable = true;
    state.alpha_to_coverage_dither_enable = true;

    let mut ctx = translator::create_context(
        0,
        Box::new(SliceGpuAccessor::new(code.clone(), state.clone())),
        glsl_opts(),
    );
    let glsl = ctx.translate(false).code.expect("GLSL");
    assert!(
        glsl.contains("gl_FragDepth ="),
        "missing gl_FragDepth:\n{glsl}"
    );
    assert!(
        glsl.contains("discard;"),
        "missing discard for alpha test / a2c:\n{glsl}"
    );
    assert!(
        glsl.contains("gl_FragCoord"),
        "missing gl_FragCoord for a2c dither:\n{glsl}"
    );
    validate_glsl(&glsl, "frag");

    let mut spv_ctx =
        translator::create_context(0, Box::new(SliceGpuAccessor::new(code, state)), spv_opts());
    let spv = spv_ctx.translate(false).binary_code.expect("SPIR-V");
    validate_spirv(&spv);
}

#[test]
fn fragment_shader_stores_the_sample_mask_from_the_register_after_the_colors() {
    const OP_STORE: u32 = 62;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_DECORATE: u32 = 71;
    const OP_VARIABLE: u32 = 59;
    const DECORATION_BUILT_IN: u32 = 11;
    const BUILT_IN_SAMPLE_MASK: u32 = 20;
    const STORAGE_CLASS_OUTPUT: u32 = 3;

    for (has_sample_mask, has_depth) in [(false, true), (true, false), (true, true)] {
        // RT0 and RT2, so the sample mask is in R8 and the depth in R9.
        let mut code = build_fragment_shader(
            0xF0F,
            has_depth,
            &[
                mov32i(7, 0.25),
                mov32i(8, f32::from_bits(0x5)),
                mov32i(9, 0.5),
                exit_inst(),
            ],
        );
        if has_sample_mask {
            code[9] |= 1 << 32; // Bit 0 of the last header word.
        }

        let insts = translate_spirv(code.clone(), TranslationFlags::NONE, false);
        let variable = operands_of(&insts, OP_DECORATE)
            .into_iter()
            .find(|args| args[1..] == [DECORATION_BUILT_IN, BUILT_IN_SAMPLE_MASK])
            .map(|args| args[0]);
        assert_eq!(variable.is_some(), has_sample_mask);
        if let Some(variable) = variable {
            let constant = |id: u32| {
                let constants = operands_of(&insts, OP_CONSTANT);
                let mut matching = constants.iter().filter(|args| args[1] == id);
                matching.next().expect("constant")[2]
            };
            let is_output = |args: &&[u32]| args[1..] == [variable, STORAGE_CLASS_OUTPUT];
            assert!(operands_of(&insts, OP_VARIABLE).iter().any(is_output));

            let chains = operands_of(&insts, OP_ACCESS_CHAIN);
            let elements: Vec<_> = chains.iter().filter(|args| args[2] == variable).collect();
            assert_eq!(elements.len(), 1);
            assert_eq!(constant(elements[0][3]), 0);
            let stores = operands_of(&insts, OP_STORE);
            let values: Vec<_> = stores
                .iter()
                .filter(|args| args[0] == elements[0][1])
                .map(|args| constant(args[1]))
                .collect();
            assert_eq!(values, [0x5]);
        }

        let accessor = SliceGpuAccessor::new(code, GpuGraphicsState::default());
        let mut ctx = translator::create_context(0, Box::new(accessor), glsl_opts());
        let glsl = ctx.translate(false).code.expect("GLSL");
        assert_eq!(
            glsl.contains("gl_SampleMask[0] ="),
            has_sample_mask,
            "{glsl}"
        );
        assert_eq!(glsl.contains("gl_FragDepth ="), has_depth, "{glsl}");
        validate_glsl(&glsl, "frag");
    }
}

/// Opcodes of a SPIR-V module, in order.
fn spirv_opcodes(bytes: &[u8]) -> Vec<u32> {
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut opcodes = Vec::new();
    let mut idx = 5;
    while idx < words.len() {
        opcodes.push(words[idx] & 0xFFFF);
        idx += ((words[idx] >> 16) as usize).max(1);
    }
    opcodes
}

#[test]
fn conditional_discard_demotes_when_the_host_can() {
    const OP_KILL: u32 = 252;
    const OP_DEMOTE: u32 = 5380;

    let code = build_fragment_shader(
        0xF,
        false,
        &[
            mov32i(0, 0.2),
            mov32i(1, 0.4),
            mov32i(2, 0.6),
            mov32i(3, 0.75),
            exit_inst(),
        ],
    );
    let mut state = vulkan_state();
    state.alpha_to_coverage_enable = true;
    state.alpha_to_coverage_dither_enable = true;

    for supports_demote in [false, true] {
        let mut accessor = SliceGpuAccessor::new(code.clone(), state.clone());
        accessor.supports_demote = supports_demote;
        let mut ctx = translator::create_context(0, Box::new(accessor), spv_opts());
        let spv = ctx.translate(false).binary_code.expect("SPIR-V");
        validate_spirv(&spv);
        let opcodes = spirv_opcodes(&spv);
        assert_eq!(opcodes.contains(&OP_DEMOTE), supports_demote);
        assert_eq!(opcodes.contains(&OP_KILL), !supports_demote);
    }
}

/// Mode of a Maxwell `SHFL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shfl {
    Idx = 0,
    Bfly = 3,
}

/// Encode Maxwell `SHFL.mode P0, Rd, Ra, lane, mask` (unconditional PT predicate).
fn shfl(mode: Shfl, rd: u32, ra: u32, lane: u32, mask: u32) -> u64 {
    (0b1_1101_1110_0010_u64 << 51)
        | (u64::from(mask & 0x1FFF) << 34)
        | ((mode as u64) << 30)
        | (3u64 << 28) // Both the lane and the mask are immediates.
        | (u64::from(lane & 0x1F) << 20)
        | (7u64 << 16)
        | (u64::from(ra & 0xFF) << 8)
        | u64::from(rd & 0xFF)
}

/// Encode Maxwell `STS.32 [offset], Rd` (unconditional PT predicate).
fn sts32(rd: u32, offset: u32) -> u64 {
    (0b1_1101_1110_1011_u64 << 51)
        | (4u64 << 48)
        | (u64::from(offset & 0xFF_FFFF) << 20)
        | (7u64 << 16)
        | (0xFFu64 << 8)
        | u64::from(rd & 0xFF)
}

/// Runs an instruction only if `P0` is true.
const fn if_p0(inst: u64) -> u64 {
    inst & !(7 << 16)
}

/// Instructions that use both results of a shuffle.
fn shuffle_insts(mode: Shfl, lane: u32, mask: u32) -> Vec<u64> {
    vec![
        mov32i(1, 0.5),
        mov32i(2, 0.0),
        mov32i(3, 1.0),
        shfl(mode, 0, 1, lane, mask),
        if_p0(mov32i(2, 0.25)),
        exit_inst(),
    ]
}

/// Translates to SPIR-V, and returns the operands of each instruction with its opcode.
fn translate_spirv(
    code: Vec<u64>,
    flags: TranslationFlags,
    supports_subgroup_quad: bool,
) -> Vec<(u32, Vec<u32>)> {
    let mut accessor = SliceGpuAccessor::new(code, vulkan_state());
    accessor.supports_subgroup_quad = supports_subgroup_quad;
    let options = TranslationOptions {
        flags,
        ..spv_opts()
    };
    let mut ctx = translator::create_context(0, Box::new(accessor), options);
    let spv = ctx.translate(false).binary_code.expect("SPIR-V");
    validate_spirv(&spv);
    // Fails for unknown operands or a wrong operand count.
    spv_generator::dr::load_bytes(&spv).expect("valid SPIR-V grammar");

    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut insts = Vec::new();
    let mut idx = 5;
    while idx < words.len() {
        let len = ((words[idx] >> 16) as usize).max(1);
        insts.push((words[idx] & 0xFFFF, words[idx + 1..idx + len].to_vec()));
        idx += len;
    }
    insts
}

const OP_CAPABILITY: u32 = 17;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION_CALL: u32 = 57;
const OP_SELECT: u32 = 169;
const OP_GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u32 = 366;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

fn operands_of(insts: &[(u32, Vec<u32>)], opcode: u32) -> Vec<&[u32]> {
    insts
        .iter()
        .filter(|(op, _)| *op == opcode)
        .map(|(_, operands)| operands.as_slice())
        .collect()
}

/// Subgroup capabilities, from `GroupNonUniform` to `GroupNonUniformQuad`.
fn subgroup_capabilities(insts: &[(u32, Vec<u32>)]) -> Vec<u32> {
    operands_of(insts, OP_CAPABILITY)
        .into_iter()
        .map(|operands| operands[0])
        .filter(|cap| (61..=68).contains(cap))
        .collect()
}

#[test]
fn fragment_quad_shuffles_use_quad_operations() {
    const SCOPE_SUBGROUP: u32 = 3;

    let swap = OP_GROUP_NON_UNIFORM_QUAD_SWAP;
    let broadcast = OP_GROUP_NON_UNIFORM_QUAD_BROADCAST;
    for (mode, lane, expected) in [
        (Shfl::Bfly, 0, None),
        (Shfl::Bfly, 1, Some((swap, 0))),
        (Shfl::Bfly, 2, Some((swap, 1))),
        (Shfl::Bfly, 3, Some((swap, 2))),
        (Shfl::Idx, 0, Some((broadcast, 0))),
        (Shfl::Idx, 1, Some((broadcast, 1))),
        (Shfl::Idx, 2, Some((broadcast, 2))),
        (Shfl::Idx, 3, Some((broadcast, 3))),
    ] {
        let name = format!("{mode:?} {lane}");
        let code = build_fragment_shader(0xF, false, &shuffle_insts(mode, lane, 0x1c03));
        let insts = translate_spirv(code, TranslationFlags::NONE, true);
        let constant = |id: u32| {
            operands_of(&insts, OP_CONSTANT)
                .into_iter()
                .find(|operands| operands[1] == id)
                .map(|operands| operands[2])
        };

        let quad_ops: Vec<_> = [swap, broadcast]
            .into_iter()
            .flat_map(|opcode| {
                let ops = operands_of(&insts, opcode);
                ops.into_iter().map(move |operands| (opcode, operands))
            })
            .map(|(opcode, operands)| {
                assert_eq!(constant(operands[2]), Some(SCOPE_SUBGROUP), "{name}");
                assert_eq!(constant(operands[3]), Some(0.5f32.to_bits()), "{name}");
                (opcode, constant(operands[4]).expect("constant operand"))
            })
            .collect();
        assert_eq!(quad_ops, Vec::from_iter(expected), "{name}");

        let caps = expected.map(|_| CAP_GROUP_NON_UNIFORM_QUAD);
        assert_eq!(
            subgroup_capabilities(&insts),
            Vec::from_iter(caps),
            "{name}"
        );
        assert!(operands_of(&insts, OP_FUNCTION_CALL).is_empty(), "{name}");

        // The predicate selects the result of the predicated move, and is always true.
        let true_ids = operands_of(&insts, OP_CONSTANT_TRUE);
        assert_eq!(true_ids.len(), 1, "{name}");
        let selects = operands_of(&insts, OP_SELECT);
        assert_eq!(selects.len(), 1, "{name}");
        assert_eq!(selects[0][2], true_ids[0][1], "{name}");
        assert_eq!(constant(selects[0][3]), Some(0.25f32.to_bits()), "{name}");
    }
}

#[test]
fn other_shuffles_do_not_use_quad_operations() {
    let fragment = TranslationFlags::NONE;
    for mode in [Shfl::Idx, Shfl::Bfly] {
        for (flags, mask, supports_subgroup_quad) in [
            // All lanes, and segments of 8.
            (fragment, 0x001f, true),
            (fragment, 0x1807, true),
            // Without support for quad operations.
            (fragment, 0x1c03, false),
            // Only fragment shaders have quads.
            (TranslationFlags::COMPUTE, 0x1c03, true),
        ] {
            let name = format!("{mode:?} {flags:?} {mask:#x} {supports_subgroup_quad}");
            let mut insts = shuffle_insts(mode, 1, mask);
            let code = if flags == fragment {
                build_fragment_shader(0xF, false, &insts)
            } else {
                insts.pop();
                insts.extend([sts32(0, 0), sts32(2, 4), exit_inst()]);
                // Without the header.
                build_fragment_shader(0, false, &insts).split_off(10)
            };
            let insts = translate_spirv(code, flags, supports_subgroup_quad);

            assert!(
                operands_of(&insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP).is_empty()
                    && operands_of(&insts, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST).is_empty(),
                "{name}"
            );
            let shuffles = operands_of(&insts, OP_GROUP_NON_UNIFORM_SHUFFLE);
            assert_eq!(shuffles.len(), 1, "{name}");
            assert!(
                operands_of(&insts, OP_GROUP_NON_UNIFORM_BROADCAST).is_empty(),
                "{name}"
            );
            let caps = subgroup_capabilities(&insts);
            assert!(caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE), "{name}");
            assert!(!caps.contains(&CAP_GROUP_NON_UNIFORM_QUAD), "{name}");
        }
    }
}

#[test]
fn glsl_quad_shuffles_do_not_need_quad_operations() {
    for mode in [Shfl::Idx, Shfl::Bfly] {
        let code = build_fragment_shader(0xF, false, &shuffle_insts(mode, 1, 0x1c03));
        let mut accessor = SliceGpuAccessor::new(code, GpuGraphicsState::default());
        accessor.supports_subgroup_quad = true;
        let mut ctx = translator::create_context(0, Box::new(accessor), glsl_opts());
        let glsl = ctx.translate(false).code.expect("GLSL");
        assert!(!glsl.contains("subgroupQuad"), "{glsl}");
        validate_glsl(&glsl, "frag");
    }
}

#[test]
fn retail_corpus_fragment_shaders_emit_non_empty_outputs_and_valid_spirv() {
    let corpus_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../temp/shader_corpus/New Pokemon Snap [0100F4300BF2C000][v0]");
    if !corpus_dir.exists() {
        return;
    }

    let mut tested_frag = 0usize;
    let mut spirv_valid = 0usize;
    let mut glsl_has_outputs = 0usize;

    let mut entries: Vec<_> = std::fs::read_dir(&corpus_dir)
        .expect("read corpus")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("bin"))
        .collect();
    entries.sort();

    for path in entries.into_iter().take(40) {
        let bytes = std::fs::read(&path).expect("read shader bin");
        if bytes.len() < 0x58 {
            continue;
        }
        let qwords: Vec<u64> = bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes")))
            .collect();
        let raw_stage = ((qwords[0] as u32) >> 10) & 0xF;
        let omap_targets = (qwords[9] & 0xFFFF_FFFF) as u32;
        if raw_stage != 5 || omap_targets == 0 {
            continue;
        }
        tested_frag += 1;

        let mut spv_ctx = translator::create_context(
            0,
            Box::new(SliceGpuAccessor::new(qwords.clone(), vulkan_state())),
            spv_opts(),
        );
        let spv_prog = spv_ctx.translate(false);
        let spv = spv_prog.binary_code.as_deref().expect("SPIR-V");
        let words: Vec<u32> = spv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut idx = 5;
        let mut stores = 0usize;
        while idx < words.len() {
            let wc = (words[idx] >> 16) as usize;
            let op = words[idx] & 0xFFFF;
            if op == 62 {
                stores += 1;
            }
            idx += wc.max(1);
        }
        assert!(
            stores > 0,
            "Retail fragment shader {} emitted 0 OpStore instructions!",
            path.display()
        );
        validate_spirv(spv);
        spirv_valid += 1;

        let mut glsl_ctx = translator::create_context(
            0,
            Box::new(SliceGpuAccessor::new(qwords, GpuGraphicsState::default())),
            glsl_opts(),
        );
        let glsl = glsl_ctx.translate(false).code.expect("GLSL");
        assert!(
            !glsl.contains("/* LOAD */") && !glsl.contains("/* STORE */"),
            "Retail shader {} still has placeholder load/store comments!",
            path.display()
        );
        if glsl.contains("out_attr0") {
            glsl_has_outputs += 1;
        }
        validate_glsl(&glsl, "frag");
    }

    assert!(
        tested_frag > 0,
        "Expected at least one retail fragment shader"
    );
    assert_eq!(spirv_valid, tested_frag);
    assert!(glsl_has_outputs > 0);
}
