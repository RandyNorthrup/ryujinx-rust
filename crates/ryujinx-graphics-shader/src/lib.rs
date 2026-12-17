// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Maxwell GPU shader decompiler and translator (GLSL / SPIR-V output).

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]
// Maxwell shader translation packs/unpacks fixed-width encoded fields and GPU
// register values; the resulting truncating/wrapping/sign casts reproduce the
// hardware bit layout by design, so the cast lints are allowed crate-wide.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
// Maxwell instruction-encoding literals are grouped by hardware bit-field, not
// in even nibble runs.
#![allow(clippy::unusual_byte_groupings)]
// The instruction emitters and decode tables are large 1:1 ports of the C#
// source.
#![allow(clippy::too_many_lines)]

pub mod codegen;
pub mod constants;
pub mod decoders;
pub mod descriptors;
pub mod enums;
pub mod gpu_accessor;
pub mod instructions;
pub mod ir;
pub mod program;
pub mod resource_reservation_counts;
pub mod structured_ir;
pub mod texture_handle;
pub mod translation;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_loads() {
        // Placeholder: verifies the crate compiles and links.
    }

    // -- Enum round-trip tests --

    #[test]
    fn alpha_test_op_values() {
        assert_eq!(enums::AlphaTestOp::Never as u8, 1);
        assert_eq!(enums::AlphaTestOp::Always as u8, 8);
    }

    #[test]
    fn shader_stage_supports_render_scale() {
        use enums::ShaderStage;
        assert!(ShaderStage::Vertex.supports_render_scale());
        assert!(ShaderStage::Fragment.supports_render_scale());
        assert!(ShaderStage::Compute.supports_render_scale());
        assert!(!ShaderStage::Geometry.supports_render_scale());
    }

    #[test]
    fn shader_stage_is_vtg() {
        use enums::ShaderStage;
        assert!(ShaderStage::Vertex.is_vtg());
        assert!(ShaderStage::Geometry.is_vtg());
        assert!(ShaderStage::TessellationControl.is_vtg());
        assert!(ShaderStage::TessellationEvaluation.is_vtg());
        assert!(!ShaderStage::Fragment.is_vtg());
        assert!(!ShaderStage::Compute.is_vtg());
    }

    #[test]
    fn input_topology_vertex_count() {
        use enums::InputTopology;
        assert_eq!(InputTopology::Points.input_vertex_count(), 1);
        assert_eq!(InputTopology::LinesAdjacency.input_vertex_count(), 4);
        assert_eq!(
            InputTopology::LinesAdjacency.input_vertex_count_no_adjacency(),
            2
        );
        assert_eq!(InputTopology::TrianglesAdjacency.input_vertex_count(), 6);
        assert_eq!(
            InputTopology::TrianglesAdjacency.input_vertex_count_no_adjacency(),
            3
        );
    }

    #[test]
    fn sampler_type_dimensions() {
        use enums::SamplerType;
        assert_eq!(SamplerType::TEXTURE_1D.dimensions(), 1);
        assert_eq!(SamplerType::TEXTURE_2D.dimensions(), 2);
        assert_eq!(SamplerType::TEXTURE_3D.dimensions(), 3);
        assert_eq!(SamplerType::TEXTURE_CUBE.dimensions(), 3);
    }

    #[test]
    fn sampler_type_flags() {
        use enums::SamplerType;
        let array_2d = SamplerType::TEXTURE_2D | SamplerType::ARRAY;
        assert!(array_2d.is_array());
        assert!(!array_2d.is_multisample());
        assert!(!array_2d.is_shadow());
        assert_eq!(array_2d.dimensions(), 2);
    }

    // -- Texture handle pack/unpack tests --

    #[test]
    fn texture_handle_pack_unpack_slots() {
        let packed = texture_handle::pack_slots(3, 7);
        let (slot0, slot1) = texture_handle::unpack_slots(packed, 0);
        assert_eq!(slot0, 3);
        assert_eq!(slot1, 7);
    }

    #[test]
    fn texture_handle_unpack_offsets() {
        let packed =
            texture_handle::pack_offsets(10, 20, enums::TextureHandleType::SeparateSamplerId);
        let (off0, off1, handle_type) = texture_handle::unpack_offsets(packed);
        assert_eq!(off0, 10);
        assert_eq!(off1, 20);
        assert_eq!(handle_type, enums::TextureHandleType::SeparateSamplerId);
    }

    // -- IR tests --

    #[test]
    fn instruction_opcode_extraction() {
        let inst = ir::Instruction::ADD | ir::Instruction::FP32;
        assert_eq!(inst.opcode(), ir::Instruction::ADD.bits());
    }

    #[test]
    fn instruction_is_atomic() {
        assert!(ir::Instruction::ATOMIC_ADD.is_atomic());
        assert!(ir::Instruction::ATOMIC_XOR.is_atomic());
        assert!(!ir::Instruction::ADD.is_atomic());
    }

    #[test]
    fn storage_kind_predicates() {
        assert!(ir::StorageKind::Input.is_input_or_output());
        assert!(ir::StorageKind::OutputPerPatch.is_input_or_output());
        assert!(ir::StorageKind::OutputPerPatch.is_output());
        assert!(ir::StorageKind::OutputPerPatch.is_per_patch());
        assert!(!ir::StorageKind::ConstantBuffer.is_input_or_output());
    }

    #[test]
    fn operand_cbuf_round_trip() {
        let op = ir::Operand::from_cbuf(5, 0x100);
        assert_eq!(op.op_type, ir::OperandType::ConstantBuffer);
        assert_eq!(op.cbuf_slot(), 5);
        assert_eq!(op.cbuf_offset(), 0x100);
    }

    #[test]
    fn operand_register_round_trip() {
        let reg = ir::Register::new(42, ir::RegisterType::Gpr);
        let op = ir::Operand::from_register(reg);
        assert_eq!(op.op_type, ir::OperandType::Register);
        let decoded = op.register();
        assert_eq!(decoded.index, 42);
        assert_eq!(decoded.reg_type, ir::RegisterType::Gpr);
    }

    #[test]
    fn operand_constant_as_float() {
        let val: f32 = 1.5;
        let op = ir::Operand::with_value(ir::OperandType::Constant, val.to_bits() as i32);
        let approx = (op.as_float() - 1.5_f32).abs();
        assert!(approx < f32::EPSILON);
    }

    #[test]
    fn operation_turn_into_copy() {
        let mut op = ir::Operation::with_dest(
            ir::Instruction::ADD,
            Some(ir::Operand::local(0)),
            vec![ir::Operand::constant(1), ir::Operand::constant(2)],
        );
        assert_eq!(op.sources_count(), 2);
        op.turn_into_copy(ir::Operand::constant(42));
        assert_eq!(op.inst, ir::Instruction::COPY);
        assert_eq!(op.sources_count(), 1);
        assert_eq!(op.source(0).value, 42);
    }

    #[test]
    fn operation_turn_double_into_float() {
        let mut op =
            ir::Operation::with_dest(ir::Instruction::ADD | ir::Instruction::FP64, None, vec![]);
        op.turn_double_into_float();
        assert_eq!(op.inst, ir::Instruction::ADD | ir::Instruction::FP32);

        let mut op2 = ir::Operation::with_dest(ir::Instruction::CONVERT_FP64_TO_S32, None, vec![]);
        op2.turn_double_into_float();
        assert_eq!(op2.inst, ir::Instruction::CONVERT_FP32_TO_S32);
    }

    // -- Constants tests --

    #[test]
    fn constant_values() {
        assert_eq!(constants::CONSTANT_BUFFER_SIZE, 0x1_0000);
        assert_eq!(constants::MAX_ATTRIBUTES, 16);
    }

    // -- Descriptor tests --

    #[test]
    fn buffer_descriptor_round_trip() {
        let desc = descriptors::BufferDescriptor::new(1, 2, 3);
        assert_eq!(desc.set, 1);
        assert_eq!(desc.binding, 2);
        assert_eq!(desc.slot, 3);
    }

    // -- Program tests --

    #[test]
    fn shader_program_from_glsl() {
        let info = program::ShaderProgramInfo::default();
        let prog = program::ShaderProgram::from_glsl(info, "void main() {}".to_string());
        assert!(prog.code.is_some());
        assert!(prog.binary_code.is_none());
    }

    #[test]
    fn shader_program_from_spirv() {
        let info = program::ShaderProgramInfo::default();
        let prog = program::ShaderProgram::from_spirv(info, vec![0x03, 0x02, 0x23, 0x07]);
        assert!(prog.binary_code.is_some());
        assert!(prog.code.is_none());
    }

    // -- Instruction decoder tests --

    #[test]
    fn inst_conditional_basic_fields() {
        use decoders::inst_decoders::InstConditional;
        use decoders::operand_enums::Ccc;
        // pred=5 at bits [18:16], pred_inv=true at bit 19, ccc=Eq(2) at bits [4:0]
        let opcode: u64 = (5 << 16) | (1 << 19) | 2;
        let inst = InstConditional::new(opcode);
        assert_eq!(inst.pred(), 5);
        assert!(inst.pred_inv());
        assert!(matches!(inst.ccc(), Ccc::Eq));
    }

    #[test]
    fn inst_al2p_decoder_fields() {
        use decoders::inst_decoders::InstAl2p;
        use decoders::operand_enums::AlSize;
        // dest=0x42, src_a=0x10, pred=3, imm11=0x1FF, al_size at bits [48:47]=1 (B64)
        let opcode: u64 = 0x42 | (0x10 << 8) | (3 << 16) | (0x1FF << 20) | (1u64 << 47);
        let inst = InstAl2p::new(opcode);
        assert_eq!(inst.dest(), 0x42);
        assert_eq!(inst.src_a(), 0x10);
        assert_eq!(inst.pred(), 3);
        assert_eq!(inst.imm11(), 0x1FF);
        assert!(!inst.pred_inv());
        assert!(matches!(inst.al_size(), AlSize::B64));
    }

    #[test]
    fn inst_ald_phys_computed_property() {
        use decoders::inst_decoders::InstAld;
        // Phys = !P && Imm11 == 0 && SrcA != 255
        // P is bit 31, Imm11 is bits [30:20], SrcA is bits [15:8]
        // Set src_a=10 (not 255), P=false, Imm11=0 => Phys should be true
        let opcode: u64 = 10 << 8;
        let inst = InstAld::new(opcode);
        assert!(inst.phys());

        // Set P=true => Phys should be false
        let opcode2: u64 = (10 << 8) | (1 << 31);
        let inst2 = InstAld::new(opcode2);
        assert!(!inst2.phys());

        // Set src_a=255 => Phys should be false
        let opcode3: u64 = 0xFF << 8;
        let inst3 = InstAld::new(opcode3);
        assert!(!inst3.phys());

        // Set Imm11 != 0 => Phys should be false
        let opcode4: u64 = (10 << 8) | (1 << 20);
        let inst4 = InstAld::new(opcode4);
        assert!(!inst4.phys());
    }

    #[test]
    fn inst_decoder_bool_extraction() {
        use decoders::inst_decoders::InstAl2p;
        // aio is bit 32 (0x100000000)
        let opcode: u64 = 1u64 << 32;
        let inst = InstAl2p::new(opcode);
        assert!(inst.aio());
        assert!(!InstAl2p::new(0).aio());
    }

    #[test]
    fn inst_decoder_enum_transmute() {
        use decoders::inst_decoders::InstAld;
        use decoders::operand_enums::AlSize;
        // al_size at bits [48:47]
        for (val, expected) in [
            (0, AlSize::B32),
            (1, AlSize::B64),
            (2, AlSize::B96),
            (3, AlSize::B128),
        ] {
            let opcode: u64 = (val as u64) << 47;
            let inst = InstAld::new(opcode);
            assert_eq!(inst.al_size() as u8, expected as u8);
        }
    }

    // -- Translation module tests --

    #[test]
    fn emitter_context_add_basic_operation() {
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        let a = emitter_context::const_val(42);
        let b = emitter_context::const_val(10);
        let result = ctx.i_add(a, b);

        assert_eq!(ctx.operations_count(), 1);
        assert_eq!(result.op_type, ir::OperandType::LocalVariable);
    }

    #[test]
    fn emitter_context_mark_label_and_branch() {
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        let lbl = emitter_context::label();
        ctx.mark_label(lbl);

        let cond = emitter_context::const_val(-1);
        ctx.branch_if_true(lbl, cond);

        // mark_label emits MARK_LABEL, branch_if_true emits BRANCH_IF_TRUE
        assert_eq!(ctx.operations_count(), 2);
    }

    #[test]
    fn emitter_context_fp_operations() {
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        let a = emitter_context::const_f(1.5);
        let b = emitter_context::const_f(2.5);

        let sum = ctx.fp_add(a, b, ir::Instruction::FP32);
        let neg = ctx.fp_negate(sum, ir::Instruction::FP32);
        let _sat = ctx.fp_saturate(neg, ir::Instruction::FP32);

        // fp_add + fp_negate + fp_saturate(clamp)
        assert_eq!(ctx.operations_count(), 3);
    }

    #[test]
    fn emitter_context_get_operations_consumes() {
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        ctx.i_add(emitter_context::const_val(1), emitter_context::const_val(2));
        ctx.barrier();
        ctx.memory_barrier();

        let ops = ctx.get_operations();
        assert_eq!(ops.len(), 3);
        assert_eq!(ops[0].inst(), Some(ir::Instruction::ADD));
        assert_eq!(ops[1].inst(), Some(ir::Instruction::BARRIER));
        assert_eq!(ops[2].inst(), Some(ir::Instruction::MEMORY_BARRIER));
    }

    #[test]
    #[allow(clippy::float_cmp, clippy::approx_constant)] // exact test literal
    fn emitter_context_operand_helpers() {
        use translation::emitter_context;

        let c = emitter_context::const_val(99);
        assert_eq!(c.op_type, ir::OperandType::Constant);
        assert_eq!(c.value, 99);

        let f = emitter_context::const_f(3.14);
        assert_eq!(f.op_type, ir::OperandType::Constant);
        assert_eq!(f.as_float(), 3.14_f32);

        let cb = emitter_context::cbuf(2, 0x40);
        assert_eq!(cb.op_type, ir::OperandType::ConstantBuffer);
        assert_eq!(cb.cbuf_slot(), 2);
        assert_eq!(cb.cbuf_offset(), 0x40);

        let u = emitter_context::undef();
        assert_eq!(u.op_type, ir::OperandType::Undefined);

        // RZ (register 255 GPR) should fold to Const(0)
        let rz = emitter_context::register(255, ir::RegisterType::Gpr);
        assert_eq!(rz.op_type, ir::OperandType::Constant);
        assert_eq!(rz.value, 0);

        // PT (predicate 7) should fold to Const(IR_TRUE)
        let pt = emitter_context::register(7, ir::RegisterType::Predicate);
        assert_eq!(pt.op_type, ir::OperandType::Constant);
        assert_eq!(pt.value, emitter_context::IR_TRUE);
    }

    #[test]
    fn feature_flags_bitflags() {
        use translation::feature_flags::FeatureFlags;

        let flags = FeatureFlags::FRAG_COORD_XY | FeatureFlags::BINDLESS;
        assert!(flags.contains(FeatureFlags::FRAG_COORD_XY));
        assert!(flags.contains(FeatureFlags::BINDLESS));
        assert!(!flags.contains(FeatureFlags::INSTANCE_ID));
        assert_eq!(FeatureFlags::empty().bits(), 0);
    }

    #[test]
    fn aggregate_type_element_and_size() {
        use translation::aggregate_type::AggregateType;

        let vec4f = AggregateType::FP32 | AggregateType::VECTOR4;
        assert_eq!(vec4f.size_in_bytes(), 16);
        assert_eq!(vec4f.element_type(), AggregateType::FP32);

        let scalar_s32 = AggregateType::S32;
        assert_eq!(scalar_s32.size_in_bytes(), 4);
    }

    #[test]
    fn translation_options_construction() {
        use translation::target::{TargetApi, TargetLanguage, TranslationFlags};
        use translation::translation_options::TranslationOptions;

        let opts = TranslationOptions {
            target_language: TargetLanguage::Spirv,
            target_api: TargetApi::Vulkan,
            flags: TranslationFlags::NONE,
        };
        assert_eq!(opts.target_language, TargetLanguage::Spirv);
        assert_eq!(opts.target_api, TargetApi::Vulkan);
    }

    // -- InstEmitHelper tests --

    #[test]
    fn inst_emit_helper_flag_registers() {
        use instructions::inst_emit_helper::{get_cf, get_nf, get_vf, get_zf};

        let zf = get_zf();
        let nf = get_nf();
        let cf = get_cf();
        let vf = get_vf();

        assert_eq!(zf.op_type, ir::OperandType::Register);
        assert_eq!(zf.register().index, 0);
        assert_eq!(zf.register().reg_type, ir::RegisterType::Flag);

        assert_eq!(nf.register().index, 1);
        assert_eq!(cf.register().index, 2);
        assert_eq!(vf.register().index, 3);
    }

    #[test]
    fn inst_emit_helper_get_dest() {
        use instructions::inst_emit_helper::{get_dest, get_dest2};

        let d = get_dest(10);
        assert_eq!(d.op_type, ir::OperandType::Register);
        assert_eq!(d.register().index, 10);
        assert_eq!(d.register().reg_type, ir::RegisterType::Gpr);

        // dest2 uses rd | 1 for the paired register
        let d2 = get_dest2(10);
        assert_eq!(d2.register().index, 11);
    }

    #[test]
    fn inst_emit_helper_src_reg_scalar() {
        use instructions::inst_emit_helper::get_src_reg;
        use translation::emitter_context::EmitterContext;

        let mut ctx = EmitterContext::new();
        let src = get_src_reg(&mut ctx, 5, false);
        assert_eq!(src.op_type, ir::OperandType::Register);
        assert_eq!(src.register().index, 5);
        // No operations emitted for scalar
        assert_eq!(ctx.operations_count(), 0);
    }

    #[test]
    fn inst_emit_helper_src_reg_fp64() {
        use instructions::inst_emit_helper::get_src_reg;
        use translation::emitter_context::EmitterContext;

        let mut ctx = EmitterContext::new();
        let _src = get_src_reg(&mut ctx, 4, true);
        // FP64 emits a PackDouble2x32 operation
        assert_eq!(ctx.operations_count(), 1);
    }

    #[test]
    fn inst_emit_helper_src_cbuf() {
        use instructions::inst_emit_helper::get_src_cbuf;
        use translation::emitter_context::EmitterContext;

        let mut ctx = EmitterContext::new();
        let src = get_src_cbuf(&mut ctx, 2, 0x40, false);
        assert_eq!(src.op_type, ir::OperandType::ConstantBuffer);
        assert_eq!(src.cbuf_slot(), 2);
        assert_eq!(src.cbuf_offset(), 0x40);
    }

    #[test]
    fn inst_emit_helper_src_imm() {
        use instructions::inst_emit_helper::get_src_imm;
        use translation::emitter_context::EmitterContext;

        let mut ctx = EmitterContext::new();
        let src = get_src_imm(&mut ctx, 42, false);
        assert_eq!(src.op_type, ir::OperandType::Constant);
        assert_eq!(src.value, 42);
    }

    #[test]
    fn inst_emit_helper_immediate_conversions() {
        use instructions::inst_emit_helper::{
            imm16_to_sint, imm20_to_float, imm20_to_sint, imm24_to_sint,
        };

        // 20-bit signed: positive
        assert_eq!(imm20_to_sint(0x7FFFF), 0x7FFFF);
        // 20-bit signed: negative (bit 19 set means sign-extend)
        assert_eq!(imm20_to_sint(0x80000), -524_288);

        // 16-bit signed
        assert_eq!(imm16_to_sint(0x7FFF), 0x7FFF);
        assert_eq!(imm16_to_sint(0x8000), -32_768);

        // 24-bit signed
        assert_eq!(imm24_to_sint(0x007F_FFFF), 0x007F_FFFF);

        // imm20 to float: bit 19 is sign, bits [18:0] are significand
        let f = imm20_to_float(0); // all zeros => 0.0 bits
        assert_eq!(f, 0);
    }

    #[test]
    fn inst_emit_helper_sign_zero_extend() {
        use instructions::inst_emit_helper::{sign_extend_to_32, zero_extend_to_32};
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();

        let val = emitter_context::const_val(0xFF);
        let _zext = zero_extend_to_32(&mut ctx, val, 8);
        // Should emit a bitwise_and (mask 0xFF)
        assert!(ctx.operations_count() > 0);

        let val2 = emitter_context::const_val(0x80);
        let _sext = sign_extend_to_32(&mut ctx, val2, 8);
        // Should emit bitfield_extract operations
        assert!(ctx.operations_count() > 1);
    }

    // -- InstEmitAluHelper tests --

    #[test]
    fn inst_emit_alu_helper_int_range() {
        use decoders::operand_enums::{IDstFmt, ISrcDstFmt};
        use instructions::inst_emit_alu_helper::{
            get_int_max_dst, get_int_max_src_dst, get_int_min_dst, get_int_min_src_dst,
        };

        assert_eq!(get_int_min_dst(IDstFmt::U16), 0);
        assert_eq!(get_int_max_dst(IDstFmt::U16), 65535);
        assert_eq!(get_int_min_dst(IDstFmt::S32), i64::from(i32::MIN));
        assert_eq!(get_int_max_dst(IDstFmt::S32), i64::from(i32::MAX));

        assert_eq!(get_int_min_src_dst(ISrcDstFmt::U8), 0);
        assert_eq!(get_int_max_src_dst(ISrcDstFmt::U8), 255);
        assert_eq!(get_int_min_src_dst(ISrcDstFmt::S8), -128);
        assert_eq!(get_int_max_src_dst(ISrcDstFmt::S8), 127);
    }

    #[test]
    fn inst_emit_alu_helper_pred_logical_op() {
        use decoders::operand_enums::BoolOp;
        use instructions::inst_emit_alu_helper::get_pred_logical_op;
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        let a = emitter_context::const_val(-1);
        let b = emitter_context::const_val(-1);

        let _result = get_pred_logical_op(&mut ctx, BoolOp::And, a, b);
        assert_eq!(ctx.operations_count(), 1); // BitwiseAnd

        let _result = get_pred_logical_op(&mut ctx, BoolOp::Or, a, b);
        assert_eq!(ctx.operations_count(), 2);

        let _result = get_pred_logical_op(&mut ctx, BoolOp::Xor, a, b);
        assert_eq!(ctx.operations_count(), 3);
    }

    #[test]
    fn inst_emit_alu_helper_set_zn_flags() {
        use instructions::inst_emit_alu_helper::set_zn_flags;
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        let val = emitter_context::const_val(0);

        // set_cc=false should be a no-op
        set_zn_flags(&mut ctx, val, false, false);
        assert_eq!(ctx.operations_count(), 0);

        // set_cc=true should emit compare + copy operations
        set_zn_flags(&mut ctx, val, true, false);
        assert!(ctx.operations_count() >= 2); // at least ZF compare+copy
    }

    // -- Lop3Expression tests --

    #[test]
    fn lop3_truth_table_and() {
        use instructions::lop3_expression::get_from_truth_table;
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        let a = emitter_context::const_val(-1);
        let b = emitter_context::const_val(-1);
        let c = emitter_context::const_val(-1);

        // 0xC0 is And2(a, b)
        let result = get_from_truth_table(&mut ctx, a, b, c, 0xC0);
        assert!(result.is_some());
    }

    #[test]
    fn lop3_truth_table_or() {
        use instructions::lop3_expression::get_from_truth_table;
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        let a = emitter_context::const_val(-1);
        let b = emitter_context::const_val(-1);
        let c = emitter_context::const_val(-1);

        // 0xFC is Or2(a, b)
        let result = get_from_truth_table(&mut ctx, a, b, c, 0xFC);
        assert!(result.is_some());
    }

    #[test]
    fn lop3_truth_table_xor3() {
        use instructions::lop3_expression::get_from_truth_table;
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        let a = emitter_context::const_val(-1);
        let b = emitter_context::const_val(-1);
        let c = emitter_context::const_val(-1);

        // 0x96 is Xor3(a, b, c)
        let result = get_from_truth_table(&mut ctx, a, b, c, 0x96);
        assert!(result.is_some());
    }

    #[test]
    fn lop3_truth_table_identity() {
        use instructions::lop3_expression::get_from_truth_table;
        use translation::emitter_context::{self, EmitterContext};

        let mut ctx = EmitterContext::new();
        let a = emitter_context::const_val(42);
        let b = emitter_context::const_val(10);
        let c = emitter_context::const_val(7);

        // 0xF0 is identity (returns a)
        let result = get_from_truth_table(&mut ctx, a, b, c, 0xF0);
        assert!(result.is_some());
        let op = result.unwrap();
        assert_eq!(op.value, 42);
    }

    // -- ShaderDefinitions tests --

    #[test]
    fn shader_definitions_compute() {
        use translation::shader_definitions::ShaderDefinitions;

        let defs = ShaderDefinitions::compute(enums::ShaderStage::Compute, 256, 1, 1);
        assert_eq!(defs.stage, enums::ShaderStage::Compute);
        assert_eq!(defs.compute_local_size_x, 256);
        assert_eq!(defs.compute_local_size_y, 1);
        assert_eq!(defs.compute_local_size_z, 1);
    }

    #[test]
    fn shader_definitions_graphics() {
        use translation::shader_definitions::ShaderDefinitions;

        let gs = program::GpuGraphicsState::default();
        let defs = ShaderDefinitions::graphics(
            enums::ShaderStage::Geometry,
            gs,
            false,
            1,
            enums::OutputTopology::TriangleStrip,
            256,
        );
        assert_eq!(defs.stage, enums::ShaderStage::Geometry);
        assert_eq!(defs.max_output_vertices, 256);
        assert!(!defs.gp_passthrough);
    }

    #[test]
    fn shader_definitions_per_location() {
        use translation::shader_definitions::ShaderDefinitions;

        let gs = program::GpuGraphicsState::default();
        let defs = ShaderDefinitions::graphics(
            enums::ShaderStage::Vertex,
            gs,
            false,
            0,
            enums::OutputTopology::PointList,
            0,
        );
        // With ia_indexing=false, UserDefined inputs should be per-location
        assert!(defs.has_per_location_input_or_output(ir::IoVariable::UserDefined, false));
        // FragmentOutputColor is always per-location
        assert!(defs.has_per_location_input_or_output(ir::IoVariable::FragmentOutputColor, false));
        // Other variables are not per-location
        assert!(!defs.has_per_location_input_or_output(ir::IoVariable::Position, false));
    }

    // -- GpuAccessor tests --

    #[test]
    fn null_gpu_accessor_defaults() {
        use gpu_accessor::{GpuAccessor, NullGpuAccessor};

        let accessor = NullGpuAccessor;
        assert!(accessor.query_host_supports_shader_ballot());
        assert_eq!(accessor.query_host_storage_buffer_offset_alignment(), 16);
        assert!(accessor.query_host_supports_texture_shadow_lod());
        assert_eq!(accessor.get_code(0, 0).len(), 0);
    }

    // -- AttributeMap tests --

    #[test]
    fn attribute_map_output_position() {
        use instructions::attribute_map::get_io_variable_for_output;

        let result = get_io_variable_for_output(enums::ShaderStage::Vertex, 0x070, |_, _| false);
        assert!(result.is_some());
        let (io_var, loc) = result.unwrap();
        assert_eq!(io_var, ir::IoVariable::Position);
        assert_eq!(loc, 0);
    }

    #[test]
    fn attribute_map_user_defined() {
        use instructions::attribute_map::get_io_variable_for_output;

        let result =
            get_io_variable_for_output(enums::ShaderStage::Vertex, 0x080, |_io, _is_out| true);
        assert!(result.is_some());
        let (io_var, loc) = result.unwrap();
        assert_eq!(io_var, ir::IoVariable::UserDefined);
        assert_eq!(loc, 0);

        // Second user-defined slot at offset 0x090 (16 bytes later)
        let result2 =
            get_io_variable_for_output(enums::ShaderStage::Vertex, 0x090, |_io, _is_out| true);
        assert!(result2.is_some());
        let (_, loc2) = result2.unwrap();
        assert_eq!(loc2, 1);
    }

    #[test]
    fn attribute_map_has_primitive_vertex() {
        use instructions::attribute_map::has_primitive_vertex;

        assert!(!has_primitive_vertex(enums::ShaderStage::Vertex, false));
        assert!(has_primitive_vertex(enums::ShaderStage::Geometry, false));
        assert!(has_primitive_vertex(
            enums::ShaderStage::TessellationControl,
            false
        ));
        // Outputs never have primitive vertex
        assert!(!has_primitive_vertex(enums::ShaderStage::Geometry, true));
    }

    #[test]
    fn attribute_map_has_invocation_id() {
        use instructions::attribute_map::has_invocation_id;

        assert!(has_invocation_id(
            enums::ShaderStage::TessellationControl,
            true
        ));
        assert!(!has_invocation_id(enums::ShaderStage::Vertex, true));
        assert!(!has_invocation_id(
            enums::ShaderStage::TessellationControl,
            false
        ));
    }
}
