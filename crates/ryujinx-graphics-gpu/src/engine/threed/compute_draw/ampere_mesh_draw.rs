// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Runtime execution of compute-emulated Ampere (`NVC797`) Task + Mesh draws.
//!
//! Uses persistent device buffers bound to the reserved `VtgAsCompute` slots:
//! - `CB 1` (`VertexInfoBuffer`): draw parameters (`first_task`, `task_count`,
//!   `max_out_verts`, `payload_stride_words`, `max_mesh_wgs_cap`), the words at
//!   which the tables of `SB 1` and `SB 2` start, and `max_out_indices`.
//! - `SB 0`: emitted vertex records (`u32[]`) read by the passthrough VS, followed by
//!   the index buffer.
//! - `SB 1`: `VkDrawIndexedIndirectCommand` (20 B) + vertex cursor (4 B) + overflow
//!   count (4 B), and `task_work_table` (`[task_wg, local_mesh_wg]`).
//! - `SB 2`: `VkDispatchIndirectCommand` (16 B), and `task_payload_buf`.
//!
//! `SB 1` and `SB 2` start with [`MAX_BATCH_DRAWS`] headers. Each draw takes the next
//! one, and only when they run out all of them are reset at once, ordered on the GPU
//! timeline. So most draws need no upload, and there are no CPU/GPU synchronization
//! stalls. The bound range of a draw starts at its header, which leaves its tables at
//! the same words whichever header that is.
//!
//! The draws of one call share the guest state. They are run as a batch: each gets a
//! part of the scratch buffers for itself, so that their dispatches need no barriers
//! between them, and all of them are rasterized in the same render pass.
//!
//! Draws that are too large for the scratch buffers or for a dispatch are split into ones
//! with fewer tasks ([`split_draw`]). Without a task shader, all output has its place then.
//! With one, nobody knows on the CPU how much there is, and shaders count the workgroups
//! whose output didn't fit.
//!
//! Indirect draws take their parameters from GPU buffers. A compute prelude
//! ([`build_prelude_spirv`]) with a workgroup for each draw turns the commands into
//! `VertexInfoBuffer`s and the first `VkDispatchIndirectCommand`s, both in a control
//! buffer, so the CPU never waits for the commands. It also resets the headers of these
//! draws, which start at [`INDIRECT_SLOT`]. After it, they run in batches like any
//! others, but as only the GPU knows their sizes, all draws of a batch get equal parts of
//! the scratch buffers.

use core::array;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use ryujinx_graphics_gal::enums::{BufferAccess, IndexType, SystemMemoryType};
use ryujinx_graphics_gal::{
    BufferAssignment, BufferHandle, BufferRange, Capabilities, Pipeline, Program, Renderer,
    ResourceDescriptor, ResourceDescriptorCollection, ResourceLayout, ResourceStages, ResourceType,
    ResourceUsage, ResourceUsageCollection, ShaderInfo, ShaderSource, ShaderStage, TargetApi,
    TargetLanguage,
};
use ryujinx_graphics_shader::constants::VertexInfoBuffer;
use ryujinx_graphics_shader::translation::mesh_emulation::{
    MESH_OVERFLOW_WORD, MESH_VERTEX_CURSOR_WORD, MeshWorkgroupOutput,
};

use crate::memory::BufferManager;
use crate::shader::AmpereMeshProgram;

/// Initial sizes of the scratch buffers, without the headers:
/// - `SB 0` (vertex records and indices): 16 MiB.
/// - `SB 1` (mesh work table): 2 MiB (~262k mesh WGs).
/// - `SB 2` (task payloads): 8 MiB.
const INITIAL_SB_BYTES: [i32; 3] = [16 * 1024 * 1024, 2 * 1024 * 1024, 8 * 1024 * 1024];
/// Initial sizes on GPUs with memory of their own: what a full batch of draws with task
/// shaders needs.
///
/// A scratch buffer that grows in the middle of a game may no longer fit into VRAM, and then
/// ends up in system memory for good. The GPU would write and fetch all vertices through
/// the bus from then on, so it gets its room while VRAM is still free.
const DEDICATED_SB_BYTES: [i32; 3] = [MAX_SB_BYTES[0], 8 * 1024 * 1024, 8 * 1024 * 1024];
/// Maximum sizes of the scratch buffers, without the headers.
const MAX_SB_BYTES: [i32; 3] = [64 * 1024 * 1024, 16 * 1024 * 1024, 32 * 1024 * 1024];

/// Most draws of a batch, and number of headers that they take turns with.
const MAX_BATCH_DRAWS: i32 = 64;
/// First of the [`MAX_INDIRECT_DRAWS`] headers for draws with parameters from GPU buffers.
/// Their prelude resets them.
const INDIRECT_SLOT: i32 = MAX_BATCH_DRAWS;
/// Number of headers in a buffer.
const HEADER_SLOTS: i32 = INDIRECT_SLOT + MAX_INDIRECT_DRAWS;
/// Distance between two headers, and alignment of all parts of the scratch buffers:
/// the largest `minStorageBufferOffsetAlignment` that Vulkan allows.
const SLOT_STRIDE: i32 = 256;
/// Size of all headers of a buffer. Also the distance from the header of a draw to its
/// table.
const HEADER_BYTES: i32 = HEADER_SLOTS * SLOT_STRIDE;
/// Room that `SB 1` and `SB 2` have on top of their tables: the headers, and as the
/// tables move along with the header, the distance to the last one.
const TABLE_RESERVE: i32 = HEADER_BYTES + (HEADER_SLOTS - 1) * SLOT_STRIDE;

/// Clean header of `SB 1`: `VkDrawIndexedIndirectCommand { indexCount, instanceCount,
/// firstIndex, vertexOffset, firstInstance }`, the vertex cursor and the overflow count.
const DRAW_HEADER: [u32; 7] = [0, 1, 0, 0, 0, 0, 0];
/// Clean header of `SB 2`: `VkDispatchIndirectCommand { x, y, z }` and padding.
const DISPATCH_HEADER: [u32; 4] = [0, 1, 1, 0];
/// Size of a `VkDrawIndexedIndirectCommand`.
const DRAW_COMMAND_BYTES: i32 = 20;
/// Size of a header of `SB 1`.
const DRAW_HEADER_BYTES: i32 = DRAW_HEADER.len() as i32 * 4;
/// Size of a header of `SB 2`.
const DISPATCH_HEADER_BYTES: i32 = DISPATCH_HEADER.len() as i32 * 4;
const _: () = assert!(DRAW_COMMAND_BYTES == MESH_VERTEX_CURSOR_WORD * 4);
const _: () = assert!(MESH_OVERFLOW_WORD == MESH_VERTEX_CURSOR_WORD + 1);
const _: () = assert!(DRAW_HEADER_BYTES == (MESH_OVERFLOW_WORD + 1) * 4);

/// Size of an entry of `task_work_table`.
const WORK_ENTRY_BYTES: i32 = 8;
/// Mesh workgroups that a task workgroup is expected to launch at most.
const EXPECTED_MESH_WGS_PER_TASK: u64 = 16;
/// Most workgroups of a dispatch: the `maxComputeWorkGroupCount` that every Vulkan device
/// supports. The backend doesn't tell whether this one supports more.
const MAX_DISPATCH_WORKGROUPS: i32 = 65535;

/// Words of the `VertexInfoBuffer` that mesh draws use: `vertex_counts` and
/// `geometry_counts`.
const VERTEX_INFO_WORDS: usize = 8;
const _: () = assert!(VertexInfoBuffer::VERTEX_COUNTS_OFFSET == 0);
const _: () = assert!(VertexInfoBuffer::GEOMETRY_COUNTS_OFFSET == 16);
/// Size of a `VertexInfoBuffer`.
const VERTEX_INFO_BYTES: i32 = VertexInfoBuffer::REQUIRED_SIZE as i32;
/// Distance between two `VertexInfoBuffer`s, a multiple of the largest
/// `minUniformBufferOffsetAlignment` that Vulkan allows.
const VERTEX_INFO_STRIDE: i32 = (VERTEX_INFO_BYTES as u32).next_multiple_of(256) as i32;

/// Size of an indirect mesh command, `{ u32 task_count, u32 first_task }`.
const COMMAND_BYTES: i32 = 8;
/// Most draws that one indirect call runs on the GPU. Every possible draw costs
/// its dispatches even if the count buffer excludes it, so calls with a higher
/// limit are better off with a readback of the count.
const MAX_INDIRECT_DRAWS: i32 = 32;
/// Most task (or mesh, without a task shader) workgroups of one indirect draw.
const MAX_INDIRECT_TASKS: i32 = MAX_DISPATCH_WORKGROUPS;
/// Least scratch memory of an indirect draw that shares a batch with others.
///
/// Nobody knows on the CPU what it needs. For the outputs this is what direct draws whose
/// task shader decides about that get at least, and the payloads get a share that allows
/// for as many draws. Calls with more draws than that take several batches.
const MIN_INDIRECT_SB_BYTES: [i32; 3] = [
    INITIAL_SB_BYTES[0],
    INITIAL_SB_BYTES[1],
    DEDICATED_SB_BYTES[2] / (DEDICATED_SB_BYTES[0] / INITIAL_SB_BYTES[0]),
];

/// Distance between the parts of two draws in the control buffer. Each part has the
/// `VertexInfoBuffer`, and what is left up to the next one is enough for the dispatch.
const CONTROL_DRAW_STRIDE: i32 = VERTEX_INFO_STRIDE;
/// Offset of the first `VkDispatchIndirectCommand` of a draw in its part of the control
/// buffer.
const CONTROL_DISPATCH_OFFSET: i32 = VERTEX_INFO_BYTES;
/// Size of the first `VkDispatchIndirectCommand` with its padding.
const CONTROL_DISPATCH_BYTES: i32 = 16;
const _: () = assert!(CONTROL_DISPATCH_OFFSET + CONTROL_DISPATCH_BYTES <= CONTROL_DRAW_STRIDE);
/// Offset of the copied draw count in the control buffer, after the parts of all draws.
const CONTROL_COUNT_OFFSET: i32 = MAX_INDIRECT_DRAWS * CONTROL_DRAW_STRIDE;
/// Offset of the copied commands in the control buffer.
const CONTROL_COMMANDS_OFFSET: i32 = CONTROL_COUNT_OFFSET + 16;
/// Most bytes of commands, including the gaps between them, that are copied.
const MAX_CONTROL_COMMAND_BYTES: i32 = 64 * 1024;
/// Size of the control buffer.
const CONTROL_BYTES: i32 = CONTROL_COMMANDS_OFFSET + MAX_CONTROL_COMMAND_BYTES;

/// `uvec4`s with the prelude parameters of one draw.
const PRELUDE_PARAMETER_VECTORS: u32 = 3;
/// Words of the prelude parameters of one draw.
const PRELUDE_PARAMETER_WORDS: usize = PRELUDE_PARAMETER_VECTORS as usize * 4;
/// Size of the prelude parameters of [`MAX_INDIRECT_DRAWS`] draws. The prelude finds those
/// of all draws in the same array.
const PRELUDE_PARAMETER_BYTES: usize = MAX_INDIRECT_DRAWS as usize * PRELUDE_PARAMETER_WORDS * 4;

/// Draws of an indirect call that the GPU can run without a readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IndirectPlan {
    /// Number of draws to record. A count buffer can still exclude some of them.
    draw_count: i32,
    /// Bytes from one command to the next.
    stride: i32,
}

impl IndirectPlan {
    /// Returns `None` if the CPU has to read the commands back. The parameters
    /// are those of [`AmpereMeshDraw::draw_indirect`].
    fn new(
        commands: &BufferRange,
        count: Option<&BufferRange>,
        max_draw_count: i32,
        stride: i32,
    ) -> Option<Self> {
        if commands.handle == BufferHandle::NULL || commands.offset % 4 != 0 {
            return None;
        }
        let max_draw_count = match count {
            Some(count) => {
                if count.handle == BufferHandle::NULL || count.offset % 4 != 0 || count.size < 4 {
                    return None;
                }
                max_draw_count
            }
            None => 1,
        };
        let stride = if stride > 0 { stride } else { COMMAND_BYTES };
        if max_draw_count <= 0 || commands.size < COMMAND_BYTES {
            return Some(Self {
                draw_count: 0,
                stride,
            });
        }

        let draw_count = max_draw_count.min((commands.size - COMMAND_BYTES) / stride + 1);
        if draw_count == 1 {
            return Some(Self { draw_count, stride });
        }
        let plan = Self { draw_count, stride };
        (stride % 4 == 0
            && draw_count <= MAX_INDIRECT_DRAWS
            && plan.command_bytes() <= i64::from(MAX_CONTROL_COMMAND_BYTES))
        .then_some(plan)
    }

    /// Bytes from the start of the first command to the end of the last one.
    fn command_bytes(self) -> i64 {
        i64::from(self.draw_count - 1) * i64::from(self.stride) + i64::from(COMMAND_BYTES)
    }
}

/// Descriptor sets and bindings of the prelude. It only uses the slots that the
/// emulation reserves, so no guest binding is replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PreludeBindings {
    uniform_set: i32,
    storage_set: i32,
    /// Uniform buffer with the parameters of the draws.
    parameters: i32,
    /// Storage buffer with the control buffer.
    control: i32,
    /// Storage buffer with `SB 1`.
    draw_command: i32,
    /// Storage buffer with `SB 2`.
    dispatch_command: i32,
}

impl PreludeBindings {
    const fn new(capabilities: &Capabilities, mesh: &AmpereMeshProgram) -> Self {
        let res = &mesh.mesh_as_compute.reservations;
        Self {
            uniform_set: capabilities.uniform_buffer_set_index,
            storage_set: capabilities.storage_buffer_set_index,
            parameters: res.vertex_info_constant_buffer_binding,
            control: res.vertex_output_storage_buffer_binding,
            draw_command: res.geometry_vertex_output_storage_buffer_binding,
            dispatch_command: res.geometry_index_output_storage_buffer_binding,
        }
    }

    fn resource_layout(&self) -> ResourceLayout {
        let resources = [
            (self.uniform_set, self.parameters, false),
            (self.storage_set, self.control, true),
            (self.storage_set, self.draw_command, true),
            (self.storage_set, self.dispatch_command, true),
        ];
        let mut sets = Vec::new();
        let mut set_usages = Vec::new();
        for set in 0..=self.uniform_set.max(self.storage_set) {
            let mut descriptors = Vec::new();
            let mut usages = Vec::new();
            for &(_, binding, write) in resources.iter().filter(|r| r.0 == set) {
                let resource_type = if write {
                    ResourceType::StorageBuffer
                } else {
                    ResourceType::UniformBuffer
                };
                descriptors.push(ResourceDescriptor {
                    binding,
                    count: 1,
                    resource_type,
                    stages: ResourceStages::COMPUTE,
                });
                usages.push(ResourceUsage {
                    binding,
                    array_length: 1,
                    resource_type,
                    stages: ResourceStages::COMPUTE,
                    write,
                });
            }
            sets.push(ResourceDescriptorCollection { descriptors });
            set_usages.push(ResourceUsageCollection { usages });
        }
        ResourceLayout { sets, set_usages }
    }
}

/// Writes the words of a SPIR-V module.
struct SpirvWriter {
    words: Vec<u32>,
    next_id: u32,
}

impl SpirvWriter {
    const MAGIC: u32 = 0x0723_0203;
    /// SPIR-V 1.3, the version of Vulkan 1.1.
    const VERSION: u32 = 0x0001_0300;

    fn new() -> Self {
        Self {
            // `finish` replaces the ID bound at index 3.
            words: vec![Self::MAGIC, Self::VERSION, 0, 0, 0],
            next_id: 1,
        }
    }

    const fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Writes an instruction with all of its operands.
    fn op(&mut self, opcode: u32, operands: &[u32]) {
        self.words
            .push(((operands.len() as u32 + 1) << 16) | opcode);
        self.words.extend_from_slice(operands);
    }

    /// Writes an instruction with a new result of `result_type`, and returns it.
    fn value(&mut self, opcode: u32, result_type: u32, operands: &[u32]) -> u32 {
        let result = self.id();
        self.op(opcode, &[&[result_type, result], operands].concat());
        result
    }

    /// Declares a new type, and returns it.
    fn declare_type(&mut self, opcode: u32, operands: &[u32]) -> u32 {
        let result = self.id();
        self.op(opcode, &[&[result], operands].concat());
        result
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// SPIR-V opcodes and enumerants that the prelude uses.
mod spv {
    pub const OP_MEMORY_MODEL: u32 = 14;
    pub const OP_ENTRY_POINT: u32 = 15;
    pub const OP_EXECUTION_MODE: u32 = 16;
    pub const OP_CAPABILITY: u32 = 17;
    pub const OP_TYPE_VOID: u32 = 19;
    pub const OP_TYPE_BOOL: u32 = 20;
    pub const OP_TYPE_INT: u32 = 21;
    pub const OP_TYPE_VECTOR: u32 = 23;
    pub const OP_TYPE_ARRAY: u32 = 28;
    pub const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const OP_TYPE_STRUCT: u32 = 30;
    pub const OP_TYPE_POINTER: u32 = 32;
    pub const OP_TYPE_FUNCTION: u32 = 33;
    pub const OP_CONSTANT: u32 = 43;
    pub const OP_FUNCTION: u32 = 54;
    pub const OP_FUNCTION_END: u32 = 56;
    pub const OP_VARIABLE: u32 = 59;
    pub const OP_LOAD: u32 = 61;
    pub const OP_STORE: u32 = 62;
    pub const OP_ACCESS_CHAIN: u32 = 65;
    pub const OP_DECORATE: u32 = 71;
    pub const OP_MEMBER_DECORATE: u32 = 72;
    pub const OP_I_ADD: u32 = 128;
    pub const OP_I_MUL: u32 = 132;
    pub const OP_LOGICAL_OR: u32 = 166;
    pub const OP_LOGICAL_AND: u32 = 167;
    pub const OP_SELECT: u32 = 169;
    pub const OP_I_EQUAL: u32 = 170;
    pub const OP_S_GREATER_THAN: u32 = 173;
    pub const OP_U_LESS_THAN: u32 = 176;
    pub const OP_LABEL: u32 = 248;
    pub const OP_RETURN: u32 = 253;

    pub const CAPABILITY_SHADER: u32 = 1;
    pub const ADDRESSING_LOGICAL: u32 = 0;
    pub const MEMORY_GLSL450: u32 = 1;
    pub const EXECUTION_GL_COMPUTE: u32 = 5;
    pub const MODE_LOCAL_SIZE: u32 = 17;
    pub const FUNCTION_CONTROL_NONE: u32 = 0;
    pub const CLASS_INPUT: u32 = 1;
    pub const CLASS_UNIFORM: u32 = 2;
    pub const CLASS_STORAGE_BUFFER: u32 = 12;
    pub const DECORATION_BLOCK: u32 = 2;
    pub const DECORATION_ARRAY_STRIDE: u32 = 6;
    pub const DECORATION_BUILT_IN: u32 = 11;
    pub const DECORATION_BINDING: u32 = 33;
    pub const DECORATION_DESCRIPTOR_SET: u32 = 34;
    pub const DECORATION_OFFSET: u32 = 35;
    pub const BUILT_IN_WORKGROUP_ID: u32 = 26;
}

/// Builds the compute shader that prepares indirect draws, one with each workgroup. In
/// GLSL:
///
/// ```glsl
/// layout(local_size_x = 1) in;
/// layout(std140) uniform Parameters { uvec4 p[3 * MAX_INDIRECT_DRAWS]; };
/// buffer Control { uint control[]; };
/// buffer DrawCommand { uint draw[]; };
/// buffer DispatchCommand { uint dispatch[]; };
///
/// void main() {
///     uint index = gl_WorkGroupID.x;
///     // a = { command word, has count, max tasks, max output vertices }
///     // b = { payload stride, max mesh workgroups, first words of the tables }
///     // c = { max output indices, unused }
///     uvec4 a = p[index * 3], b = p[index * 3 + 1], c = p[index * 3 + 2];
///     uint info = index * CONTROL_DRAW_STRIDE / 4;
///     uint header = index * SLOT_STRIDE / 4;
///
///     uint task_count = control[a.x];
///     uint first_task = control[a.x + 1];
///     bool in_count = a.y == 0 || int(control[COUNT]) > int(index);
///     bool runs = in_count && int(task_count) > 0;
///     uint tasks = runs ? min(task_count, a.z) : 0;
///     control[info + VERTEX_COUNTS + 0..4] = { first_task, tasks, a.w, b.x };
///     control[info + GEOMETRY_COUNTS + 0..4] = { b.y, b.z, b.w, c.x };
///     control[info + DISPATCH + 0..3] = { tasks, 1, 1 };
///     draw[header] = 0;
///     draw[header + VERTEX_CURSOR] = 0;
///     draw[header + OVERFLOW] = 0;
///     dispatch[header] = 0;
/// }
/// ```
///
/// No two workgroups write the same words. The signed comparisons treat counts above
/// `i32::MAX` as 0, like the CPU path.
#[allow(clippy::too_many_lines)]
fn build_prelude_spirv(bindings: &PreludeBindings) -> Vec<u32> {
    let mut s = SpirvWriter::new();

    let main = s.id();
    let parameter_array = s.id();
    let parameter_struct = s.id();
    let word_array = s.id();
    let word_struct = s.id();
    let workgroup_id = s.id();
    let parameters = s.id();
    let control = s.id();
    let draw_command = s.id();
    let dispatch_command = s.id();

    s.op(spv::OP_CAPABILITY, &[spv::CAPABILITY_SHADER]);
    s.op(
        spv::OP_MEMORY_MODEL,
        &[spv::ADDRESSING_LOGICAL, spv::MEMORY_GLSL450],
    );
    let name = u32::from_le_bytes(*b"main");
    // Before SPIR-V 1.4, the interface only has the inputs and outputs.
    s.op(
        spv::OP_ENTRY_POINT,
        &[spv::EXECUTION_GL_COMPUTE, main, name, 0, workgroup_id],
    );
    s.op(
        spv::OP_EXECUTION_MODE,
        &[main, spv::MODE_LOCAL_SIZE, 1, 1, 1],
    );

    s.op(
        spv::OP_DECORATE,
        &[
            workgroup_id,
            spv::DECORATION_BUILT_IN,
            spv::BUILT_IN_WORKGROUP_ID,
        ],
    );
    for (array, block, stride) in [
        (parameter_array, parameter_struct, 16),
        (word_array, word_struct, 4),
    ] {
        s.op(
            spv::OP_DECORATE,
            &[array, spv::DECORATION_ARRAY_STRIDE, stride],
        );
        s.op(
            spv::OP_MEMBER_DECORATE,
            &[block, 0, spv::DECORATION_OFFSET, 0],
        );
        s.op(spv::OP_DECORATE, &[block, spv::DECORATION_BLOCK]);
    }
    for (variable, set, binding) in [
        (parameters, bindings.uniform_set, bindings.parameters),
        (control, bindings.storage_set, bindings.control),
        (draw_command, bindings.storage_set, bindings.draw_command),
        (
            dispatch_command,
            bindings.storage_set,
            bindings.dispatch_command,
        ),
    ] {
        s.op(
            spv::OP_DECORATE,
            &[variable, spv::DECORATION_DESCRIPTOR_SET, set as u32],
        );
        s.op(
            spv::OP_DECORATE,
            &[variable, spv::DECORATION_BINDING, binding as u32],
        );
    }

    let void = s.declare_type(spv::OP_TYPE_VOID, &[]);
    let main_type = s.declare_type(spv::OP_TYPE_FUNCTION, &[void]);
    let boolean = s.declare_type(spv::OP_TYPE_BOOL, &[]);
    let uint = s.declare_type(spv::OP_TYPE_INT, &[32, 0]);
    let uvec3 = s.declare_type(spv::OP_TYPE_VECTOR, &[uint, 3]);
    let uvec4 = s.declare_type(spv::OP_TYPE_VECTOR, &[uint, 4]);

    let mut constant = |value: u32| s.value(spv::OP_CONSTANT, uint, &[value]);
    let [zero, one, two, three] = [0, 1, 2, 3].map(&mut constant);
    let vectors_per_draw = constant(PRELUDE_PARAMETER_VECTORS);
    let vector_count = constant(PRELUDE_PARAMETER_VECTORS * MAX_INDIRECT_DRAWS as u32);
    let info_words = constant(CONTROL_DRAW_STRIDE as u32 / 4);
    let header_words = constant(SLOT_STRIDE as u32 / 4);
    let mut word_at = |byte_offset: usize| constant(byte_offset as u32 / 4);
    let vertex_count_words =
        [0, 4, 8, 12].map(|i| word_at(VertexInfoBuffer::VERTEX_COUNTS_OFFSET + i));
    let geometry_count_words =
        [0, 4, 8, 12].map(|i| word_at(VertexInfoBuffer::GEOMETRY_COUNTS_OFFSET + i));
    let dispatch_words = [0, 4, 8].map(|i| word_at(CONTROL_DISPATCH_OFFSET as usize + i));
    let count_word = word_at(CONTROL_COUNT_OFFSET as usize);
    let vertex_cursor_word = word_at(MESH_VERTEX_CURSOR_WORD as usize * 4);
    let overflow_word = word_at(MESH_OVERFLOW_WORD as usize * 4);

    s.op(spv::OP_TYPE_ARRAY, &[parameter_array, uvec4, vector_count]);
    s.op(spv::OP_TYPE_STRUCT, &[parameter_struct, parameter_array]);
    s.op(spv::OP_TYPE_RUNTIME_ARRAY, &[word_array, uint]);
    s.op(spv::OP_TYPE_STRUCT, &[word_struct, word_array]);
    let mut pointer_to =
        |class: u32, pointee: u32| s.declare_type(spv::OP_TYPE_POINTER, &[class, pointee]);
    let input_pointer = pointer_to(spv::CLASS_INPUT, uvec3);
    let input_word_pointer = pointer_to(spv::CLASS_INPUT, uint);
    let parameters_pointer = pointer_to(spv::CLASS_UNIFORM, parameter_struct);
    let parameter_pointer = pointer_to(spv::CLASS_UNIFORM, uint);
    let words_pointer = pointer_to(spv::CLASS_STORAGE_BUFFER, word_struct);
    let word_pointer = pointer_to(spv::CLASS_STORAGE_BUFFER, uint);
    s.op(
        spv::OP_VARIABLE,
        &[input_pointer, workgroup_id, spv::CLASS_INPUT],
    );
    s.op(
        spv::OP_VARIABLE,
        &[parameters_pointer, parameters, spv::CLASS_UNIFORM],
    );
    for variable in [control, draw_command, dispatch_command] {
        s.op(
            spv::OP_VARIABLE,
            &[words_pointer, variable, spv::CLASS_STORAGE_BUFFER],
        );
    }

    s.op(
        spv::OP_FUNCTION,
        &[void, main, spv::FUNCTION_CONTROL_NONE, main_type],
    );
    let label = s.id();
    s.op(spv::OP_LABEL, &[label]);

    let index_pointer = s.value(
        spv::OP_ACCESS_CHAIN,
        input_word_pointer,
        &[workgroup_id, zero],
    );
    let draw_index = s.value(spv::OP_LOAD, uint, &[index_pointer]);
    let first_vector = s.value(spv::OP_I_MUL, uint, &[draw_index, vectors_per_draw]);
    let second_vector = s.value(spv::OP_I_ADD, uint, &[first_vector, one]);
    let third_vector = s.value(spv::OP_I_ADD, uint, &[first_vector, two]);
    let info = s.value(spv::OP_I_MUL, uint, &[draw_index, info_words]);
    let header = s.value(spv::OP_I_MUL, uint, &[draw_index, header_words]);

    let mut parameter = |vector: u32, component: u32| {
        let pointer = s.value(
            spv::OP_ACCESS_CHAIN,
            parameter_pointer,
            &[parameters, zero, vector, component],
        );
        s.value(spv::OP_LOAD, uint, &[pointer])
    };
    let [command_word, has_count, max_tasks, max_out_verts] =
        [zero, one, two, three].map(|component| parameter(first_vector, component));
    let [
        payload_stride,
        max_mesh_wgs,
        work_table_word,
        payload_table_word,
    ] = [zero, one, two, three].map(|component| parameter(second_vector, component));
    let max_out_indices = parameter(third_vector, zero);

    let first_task_word = s.value(spv::OP_I_ADD, uint, &[command_word, one]);
    let mut load_control = |word: u32| {
        let pointer = s.value(spv::OP_ACCESS_CHAIN, word_pointer, &[control, zero, word]);
        s.value(spv::OP_LOAD, uint, &[pointer])
    };
    let task_count = load_control(command_word);
    let first_task = load_control(first_task_word);
    let count = load_control(count_word);

    let no_count = s.value(spv::OP_I_EQUAL, boolean, &[has_count, zero]);
    let below_count = s.value(spv::OP_S_GREATER_THAN, boolean, &[count, draw_index]);
    let in_count = s.value(spv::OP_LOGICAL_OR, boolean, &[no_count, below_count]);
    let has_tasks = s.value(spv::OP_S_GREATER_THAN, boolean, &[task_count, zero]);
    let runs = s.value(spv::OP_LOGICAL_AND, boolean, &[in_count, has_tasks]);
    let fits = s.value(spv::OP_U_LESS_THAN, boolean, &[task_count, max_tasks]);
    let clamped = s.value(spv::OP_SELECT, uint, &[fits, task_count, max_tasks]);
    let tasks = s.value(spv::OP_SELECT, uint, &[runs, clamped, zero]);

    // Stores `value` in the part of the draw that starts at `base`.
    let mut store = |buffer: u32, base: u32, word: u32, value: u32| {
        let word = s.value(spv::OP_I_ADD, uint, &[base, word]);
        let pointer = s.value(spv::OP_ACCESS_CHAIN, word_pointer, &[buffer, zero, word]);
        s.op(spv::OP_STORE, &[pointer, value]);
    };
    let vertex_counts = [first_task, tasks, max_out_verts, payload_stride];
    for (word, value) in vertex_count_words.into_iter().zip(vertex_counts) {
        store(control, info, word, value);
    }
    let geometry_counts = [
        max_mesh_wgs,
        work_table_word,
        payload_table_word,
        max_out_indices,
    ];
    for (word, value) in geometry_count_words.into_iter().zip(geometry_counts) {
        store(control, info, word, value);
    }
    for (word, value) in dispatch_words.into_iter().zip([tasks, one, one]) {
        store(control, info, word, value);
    }
    store(draw_command, header, zero, zero);
    store(draw_command, header, vertex_cursor_word, zero);
    store(draw_command, header, overflow_word, zero);
    store(dispatch_command, header, zero, zero);

    s.op(spv::OP_RETURN, &[]);
    s.op(spv::OP_FUNCTION_END, &[]);
    s.finish()
}

/// The prelude of the indirect draws, compiled for one set of bindings.
struct IndirectPrelude {
    bindings: PreludeBindings,
    program: Box<dyn Program>,
}

impl IndirectPrelude {
    fn new<R: Renderer>(renderer: &R, bindings: PreludeBindings) -> Self
    where
        R::Program: 'static,
    {
        let code = build_prelude_spirv(&bindings)
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let source = ShaderSource {
            code: None,
            binary_code: Some(code),
            stage: ShaderStage::Compute,
            language: TargetLanguage::Spirv,
        };
        let info = ShaderInfo {
            fragment_output_map: u32::MAX,
            resource_layout: bindings.resource_layout(),
            pipeline_state: None,
            from_cache: false,
            uses_hmma: false,
        };
        Self {
            bindings,
            program: Box::new(renderer.create_program(&[source], info)),
        }
    }
}

/// Host programs of an Ampere mesh pipeline.
struct MeshHostPrograms<'a, P> {
    task: Option<&'a P>,
    mesh: &'a P,
    passthrough: &'a P,
}

impl<'a, P: 'static> MeshHostPrograms<'a, P> {
    /// Returns `None` if a program belongs to another backend.
    fn new(mesh: &'a AmpereMeshProgram, passthrough: &'a dyn Program) -> Option<Self> {
        let task = match mesh.task_as_compute {
            Some(ref task) => Some(task.host_program.as_any().downcast_ref::<P>()?),
            None => None,
        };
        let mesh = &mesh.mesh_as_compute.host_program;
        Some(Self {
            task,
            mesh: mesh.as_any().downcast_ref::<P>()?,
            passthrough: passthrough.as_any().downcast_ref::<P>()?,
        })
    }
}

/// Part of a scratch buffer. The headers don't count for the offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slice {
    offset: i32,
    size: i32,
}

/// Returns the most vertices and indices that a mesh workgroup writes to `SB 0`.
fn workgroup_output(mesh: &AmpereMeshProgram) -> MeshWorkgroupOutput {
    let [flat, indexed] = [false, true].map(|indexed| {
        MeshWorkgroupOutput::new(
            mesh.max_vertices,
            mesh.max_primitives.max(1),
            mesh.indices_per_prim,
            indexed,
        )
    });
    // The translator decides between the two.
    let vertices = match mesh.mesh_as_compute.info.geometry_max_output_vertices {
        count @ 1.. => count as u32,
        _ => flat.vertices.max(indexed.vertices),
    };
    MeshWorkgroupOutput {
        vertices,
        indices: flat.indices,
    }
}

/// Returns the bytes of `SB 0` that a mesh workgroup with the most output takes.
fn workgroup_bytes(mesh: &AmpereMeshProgram) -> u64 {
    let output = workgroup_output(mesh);
    (u64::from(output.vertices) * record_words(mesh) as u64 + u64::from(output.indices)) * 4
}

/// Returns the distance between two payloads in `SB 2`, in words.
fn payload_stride_words(mesh: &AmpereMeshProgram) -> i32 {
    mesh.payload_stride_words.max(32) as i32
}

/// Returns how many mesh workgroups a draw is expected to launch at most. Only the task
/// shader knows that, if there is one.
fn expected_mesh_wgs(mesh: &AmpereMeshProgram, task_count: i32) -> u64 {
    let tasks = task_count.max(0) as u64;
    if mesh.task_as_compute.is_some() {
        tasks * EXPECTED_MESH_WGS_PER_TASK
    } else {
        tasks
    }
}

/// Returns the scratch memory that a draw with `task_count` tasks needs, at most
/// [`MAX_SB_BYTES`].
fn scratch_needs(mesh: &AmpereMeshProgram, task_count: i32) -> [i32; 3] {
    let mesh_wgs = expected_mesh_wgs(mesh, task_count);
    let output_bytes = mesh_wgs.saturating_mul(workgroup_bytes(mesh));
    let needs = if mesh.task_as_compute.is_some() {
        // A draw in a batch gets no less room for its mesh workgroups than one that runs
        // alone.
        let payload_bytes = payload_stride_words(mesh) as u64 * 4;
        [
            output_bytes.max(INITIAL_SB_BYTES[0] as u64),
            (mesh_wgs * WORK_ENTRY_BYTES as u64).max(INITIAL_SB_BYTES[1] as u64),
            (task_count.max(0) as u64).saturating_mul(payload_bytes),
        ]
    } else {
        [output_bytes, 0, 0]
    };
    array::from_fn(|sb| {
        needs[sb]
            .min(MAX_SB_BYTES[sb] as u64)
            .next_multiple_of(SLOT_STRIDE as u64) as i32
    })
}

/// Returns the most tasks of a draw that fit into a dispatch and, as far as that is known
/// on the CPU, into the largest scratch buffers.
fn max_draw_tasks(mesh: &AmpereMeshProgram) -> i32 {
    let tasks = if mesh.task_as_compute.is_some() {
        MAX_SB_BYTES[2] as u64 / (payload_stride_words(mesh) as u64 * 4)
    } else {
        MAX_SB_BYTES[0] as u64 / workgroup_bytes(mesh)
    };
    tasks.clamp(1, MAX_DISPATCH_WORKGROUPS as u64) as i32
}

/// Splits a draw into ones with up to `max_tasks` of its tasks each, in their order.
fn split_draw(
    first_task: i32,
    task_count: i32,
    max_tasks: i32,
) -> impl Iterator<Item = (i32, i32)> {
    (0..task_count)
        .step_by(max_tasks as usize)
        .map(move |start| {
            (
                first_task.wrapping_add(start),
                max_tasks.min(task_count - start),
            )
        })
}

/// Divides the scratch buffers among draws that need `needs` of them. What is left is
/// shared equally, so a single draw gets everything.
fn divide_scratch(capacities: [i32; 3], needs: &[[i32; 3]]) -> Vec<[Slice; 3]> {
    let draw_count = needs.len().max(1) as i32;
    let spare: [i32; 3] = array::from_fn(|sb| {
        let used: i32 = needs.iter().map(|needs| needs[sb]).sum();
        (capacities[sb] - used) / draw_count / SLOT_STRIDE * SLOT_STRIDE
    });
    let mut offsets = [0; 3];
    needs
        .iter()
        .map(|needs| {
            array::from_fn(|sb| {
                let slice = Slice {
                    offset: offsets[sb],
                    size: needs[sb] + spare[sb],
                };
                offsets[sb] += slice.size;
                slice
            })
        })
        .collect()
}

/// Draws that run together.
#[derive(Default)]
struct MeshBatch {
    /// First task and number of tasks of each draw.
    tasks: Vec<(i32, i32)>,
    /// Scratch memory that each draw needs.
    needs: Vec<[i32; 3]>,
    /// Sum of `needs`.
    total: [i32; 3],
}

impl MeshBatch {
    /// Returns whether the batch can take a draw that needs `needs`. An empty batch
    /// always can.
    fn has_room(&self, needs: [i32; 3]) -> bool {
        self.tasks.len() < MAX_BATCH_DRAWS as usize
            && (0..needs.len()).all(|sb| self.total[sb] + needs[sb] <= MAX_SB_BYTES[sb])
    }

    fn push(&mut self, first_task: i32, task_count: i32, needs: [i32; 3]) {
        self.tasks.push((first_task, task_count));
        self.needs.push(needs);
        for (total, needed) in self.total.iter_mut().zip(needs) {
            *total += needed;
        }
    }
}

/// What fits into the scratch memory of a draw.
#[derive(Debug, Clone, Copy)]
struct ScratchLimits {
    /// Mesh workgroups that fit into `SB 0` even if all of them have the most output.
    full_mesh_wgs: i32,
    /// Most vertices in `SB 0`.
    max_out_verts: i32,
    /// Most indices in `SB 0`.
    max_out_indices: i32,
    payload_stride_words: i32,
    /// Most mesh workgroups that task shaders can launch.
    max_mesh_wgs: i32,
    /// Task workgroups, or mesh workgroups without a task shader.
    max_tasks: i32,
}

impl ScratchLimits {
    fn new(mesh: &AmpereMeshProgram, slices: &[Slice; 3], task_count: i32) -> Self {
        let payload_stride_words = payload_stride_words(mesh);
        // There is room for vertices and indices in the ratio in which a full workgroup
        // has them, as meshlets have several times more indices than vertices.
        let output = workgroup_output(mesh);
        let full_mesh_wgs = (slices[0].size as u64 / workgroup_bytes(mesh)) as i32;
        Self {
            full_mesh_wgs,
            max_out_verts: full_mesh_wgs * output.vertices as i32,
            max_out_indices: full_mesh_wgs * output.indices as i32,
            payload_stride_words,
            max_mesh_wgs: (slices[1].size / WORK_ENTRY_BYTES).min(MAX_DISPATCH_WORKGROUPS),
            max_tasks: if mesh.task_as_compute.is_some() {
                task_count.min(slices[2].size / (payload_stride_words * 4))
            } else {
                task_count
            },
        }
    }

    /// Returns whether a draw that launches `mesh_wgs` mesh workgroups may lose some of
    /// their output.
    fn may_overflow(&self, mesh: &AmpereMeshProgram, mesh_wgs: u64) -> bool {
        let fits = if mesh.task_as_compute.is_some() {
            self.full_mesh_wgs.min(self.max_mesh_wgs)
        } else {
            self.full_mesh_wgs
        };
        mesh_wgs > fits as u64
    }
}

/// Returns the words of a vertex record in `SB 0`.
fn record_words(mesh: &AmpereMeshProgram) -> i32 {
    mesh.record_words.max(1) as i32
}

/// Returns the word at which the table in `slice` of `SB 1` or `SB 2` starts, from the
/// header of the draw on.
const fn table_word(slice: Slice) -> i32 {
    (HEADER_BYTES + slice.offset) / 4
}

/// Returns [`HEADER_BYTES`] of data with a copy of `header` in each slot.
fn header_data(header: &[u32]) -> Box<[u8]> {
    let mut data = vec![0u8; HEADER_BYTES as usize].into_boxed_slice();
    for slot in data.chunks_exact_mut(SLOT_STRIDE as usize) {
        for (dest, word) in slot.chunks_exact_mut(4).zip(header) {
            dest.copy_from_slice(&word.to_le_bytes());
        }
    }
    data
}

/// Returns clean headers of `SB 1` for all slots, which are only put together once.
fn clean_draw_headers() -> &'static [u8] {
    static HEADERS: OnceLock<Box<[u8]>> = OnceLock::new();
    HEADERS.get_or_init(|| header_data(&DRAW_HEADER))
}

/// Returns clean headers of `SB 2` for all slots, which are only put together once.
fn clean_dispatch_headers() -> &'static [u8] {
    static HEADERS: OnceLock<Box<[u8]>> = OnceLock::new();
    HEADERS.get_or_init(|| header_data(&DISPATCH_HEADER))
}

/// Returns how many indirect draws can share scratch buffers of these sizes.
fn indirect_batch_size(capacities: [i32; 3]) -> usize {
    let shares = capacities.iter().zip(MIN_INDIRECT_SB_BYTES);
    let draws = shares.map(|(capacity, min)| capacity / min).min();
    draws.unwrap_or(1).clamp(1, MAX_INDIRECT_DRAWS) as usize
}

/// A draw with its place in the buffers.
struct PlacedDraw {
    /// Index of its headers.
    slot: i32,
    slices: [Slice; 3],
    limits: ScratchLimits,
    /// Its `VertexInfoBuffer`.
    vertex_info: BufferRange,
}

/// One of the scratch buffers that all draws share.
struct ScratchBuffer {
    handle: BufferHandle,
    /// Bytes that can be divided among draws. A power of two, or 0 without a buffer.
    capacity: i32,
    min_capacity: i32,
    /// `min_capacity` on GPUs with memory of their own.
    dedicated_capacity: i32,
    max_capacity: i32,
    /// Bytes on top of the capacity.
    reserved: i32,
}

impl ScratchBuffer {
    const fn new(sb: usize, reserved: i32) -> Self {
        Self {
            handle: BufferHandle::NULL,
            capacity: 0,
            min_capacity: INITIAL_SB_BYTES[sb],
            dedicated_capacity: DEDICATED_SB_BYTES[sb],
            max_capacity: MAX_SB_BYTES[sb],
            reserved,
        }
    }

    /// Makes room for `needed` bytes, or for as many as are allowed. Returns whether
    /// that took a new buffer.
    fn ensure<R: Renderer>(&mut self, renderer: &R, needed: i32) -> bool {
        let needed = needed.clamp(self.min_capacity, self.max_capacity);
        if self.capacity >= needed {
            return false;
        }
        self.dispose(renderer);
        let needed = match renderer.get_capabilities().memory_type {
            // Growing costs nothing but a new buffer.
            SystemMemoryType::UnifiedMemory => needed,
            _ => needed.max(self.dedicated_capacity),
        };
        // The maximum is a power of two as well.
        self.capacity = (needed as u32).next_power_of_two() as i32;
        // Only shaders use it, apart from the headers.
        self.handle =
            renderer.create_buffer(self.capacity + self.reserved, BufferAccess::DEVICE_MEMORY);
        true
    }

    fn dispose<R: Renderer>(&mut self, renderer: &R) {
        if self.handle != BufferHandle::NULL {
            renderer.delete_buffer(self.handle);
            self.handle = BufferHandle::NULL;
        }
        self.capacity = 0;
    }
}

/// The `VertexInfoBuffer`s of the last draws. Objects are usually drawn again in each
/// pass and frame, which then takes no upload.
struct VertexInfoCache {
    buffer: BufferHandle,
    /// First words of each `VertexInfoBuffer`. The others are 0.
    slots: [Option<[i32; VERTEX_INFO_WORDS]>; MAX_BATCH_DRAWS as usize],
    /// Slot to replace next.
    next: usize,
}

/// The slots that a batch uses are the bits of a `u64`.
const _: () = assert!(MAX_BATCH_DRAWS as u32 <= u64::BITS);

impl VertexInfoCache {
    const fn new() -> Self {
        Self {
            buffer: BufferHandle::NULL,
            slots: [None; MAX_BATCH_DRAWS as usize],
            next: 0,
        }
    }

    /// Returns a `VertexInfoBuffer` that starts with `words`.
    ///
    /// `in_use` has a bit for each slot that the current batch refers to. These are not
    /// replaced, as all uploads happen before the batch runs.
    fn get<R: Renderer>(
        &mut self,
        renderer: &R,
        words: [i32; VERTEX_INFO_WORDS],
        in_use: &mut u64,
    ) -> BufferRange {
        if self.buffer == BufferHandle::NULL {
            let size = MAX_BATCH_DRAWS * VERTEX_INFO_STRIDE;
            self.buffer = renderer.create_buffer(size, BufferAccess::DEFAULT);
            renderer.set_buffer_data(self.buffer, 0, &vec![0u8; size as usize]);
        }

        let cached = self.slots.iter().position(|slot| *slot == Some(words));
        let slot = if let Some(slot) = cached {
            slot
        } else {
            // A batch has no more draws than there are slots, so one is free.
            while *in_use & (1u64 << self.next) != 0 {
                self.next = (self.next + 1) % self.slots.len();
            }
            let slot = self.next;
            self.next = (slot + 1) % self.slots.len();
            self.slots[slot] = Some(words);
            let data: Vec<u8> = words.into_iter().flat_map(i32::to_le_bytes).collect();
            renderer.set_buffer_data(self.buffer, slot as i32 * VERTEX_INFO_STRIDE, &data);
            slot
        };
        *in_use |= 1u64 << slot;
        BufferRange::new(
            self.buffer,
            slot as i32 * VERTEX_INFO_STRIDE,
            VERTEX_INFO_BYTES,
        )
    }

    fn dispose<R: Renderer>(&mut self, renderer: &R) {
        if self.buffer != BufferHandle::NULL {
            renderer.delete_buffer(self.buffer);
        }
        *self = Self::new();
    }
}

/// Returns whether `RYUJINX_GTS_TRACE` is set.
fn gts_trace() -> bool {
    static GTS_TRACE: OnceLock<bool> = OnceLock::new();
    *GTS_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GTS_TRACE").is_some())
}

/// Logs the first draws if `RYUJINX_GTS_TRACE` is set.
fn trace_draw(mesh: &AmpereMeshProgram, first_task: i32, tasks: i32, rasterize_enable: bool) {
    if gts_trace() {
        static DRAW_LOG: AtomicU32 = AtomicU32::new(0);
        let n = DRAW_LOG.fetch_add(1, Ordering::Relaxed);
        if n < 24 {
            eprintln!(
                "[ampere-mesh-draw] #{n} first={first_task} cnt={tasks} has_task={} rast={rasterize_enable} rec_w={} max_p={} topo={:?}",
                mesh.task_as_compute.is_some(),
                mesh.record_words,
                mesh.max_primitives,
                mesh.out_topology,
            );
        }
    }
}

/// Logs that a draw with `tasks` tasks may launch more mesh workgroups than there is room
/// for. The same draws come again each frame, so this happens less and less often.
fn warn_tight_scratch(tasks: i32, mesh_wgs: u64, limits: &ScratchLimits) {
    static DRAWS: AtomicU32 = AtomicU32::new(0);
    let n = DRAWS.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    if n.is_power_of_two() {
        tracing::warn!(
            target: "gpu",
            "mesh draw #{n} with little scratch memory: {tasks} tasks may launch {mesh_wgs} mesh workgroups, with room for {} full ones and {} in total (RYUJINX_GTS_TRACE=1 logs lost output)",
            limits.full_mesh_wgs,
            limits.max_mesh_wgs,
        );
    }
}

/// Returns the sum of the overflow counts in `headers` of `SB 1`.
fn overflow_count(headers: &[u8]) -> u64 {
    headers
        .chunks_exact(SLOT_STRIDE as usize)
        .filter_map(|slot| slot[MESH_OVERFLOW_WORD as usize * 4..].first_chunk())
        .map(|word| u64::from(u32::from_le_bytes(*word)))
        .sum()
}

/// Executes Ampere Task + Mesh draws via compute dispatches + indexed indirect draws.
pub struct AmpereMeshDraw {
    /// Scratch buffers by the number of their `SB`.
    sb: [ScratchBuffer; 3],
    /// First header that no draw used since the last reset.
    next_slot: i32,
    vertex_infos: VertexInfoCache,
    /// Built by the first indirect draw.
    prelude: Option<IndirectPrelude>,
    /// `VertexInfoBuffer`s, dispatch arguments, draw count and commands of the
    /// indirect draws.
    control: BufferHandle,
    /// Prelude parameters of each draw of a call.
    prelude_parameters: BufferHandle,
    /// Current content of `prelude_parameters`, as far as it was written.
    prelude_parameter_data: Vec<u8>,
}

impl AmpereMeshDraw {
    /// Creates an unallocated mesh draw executor (allocates zero GPU memory
    /// until the first Ampere mesh draw runs).
    #[must_use]
    pub fn new() -> Self {
        Self {
            sb: [
                ScratchBuffer::new(0, 0),
                ScratchBuffer::new(1, TABLE_RESERVE),
                ScratchBuffer::new(2, TABLE_RESERVE),
            ],
            next_slot: 0,
            vertex_infos: VertexInfoCache::new(),
            prelude: None,
            control: BufferHandle::NULL,
            prelude_parameters: BufferHandle::NULL,
            prelude_parameter_data: Vec::new(),
        }
    }

    /// Creates the scratch buffers, or replaces those that are too small for `needs`.
    fn ensure_scratch<R: Renderer>(&mut self, renderer: &R, needs: [i32; 3]) {
        let mut replaced = false;
        for (buffer, needed) in self.sb.iter_mut().zip(needs) {
            replaced |= buffer.ensure(renderer, needed);
        }
        if replaced {
            self.reset_headers(renderer, HEADER_SLOTS);
        }
    }

    /// Resets the headers of the first `slots` slots, so that draws can use them again.
    ///
    /// Those from [`INDIRECT_SLOT`] on only have to be written once, as the prelude resets
    /// what shaders change about them.
    fn reset_headers<R: Renderer>(&mut self, renderer: &R, slots: i32) {
        let size = (slots * SLOT_STRIDE) as usize;
        renderer.set_buffer_data(self.sb[1].handle, 0, &clean_draw_headers()[..size]);
        renderer.set_buffer_data(self.sb[2].handle, 0, &clean_dispatch_headers()[..size]);
        self.next_slot = 0;
    }

    /// Logs how many workgroups of the draws that used these slots lost output, if
    /// `RYUJINX_GTS_TRACE` is set. Has to be called before the headers are reset.
    ///
    /// This waits for the GPU, so it is not for normal use.
    fn trace_overflows<R: Renderer>(&self, renderer: &R, first_slot: i32, slots: i32) {
        if !gts_trace() {
            return;
        }
        let headers = renderer.get_buffer_data(
            self.sb[1].handle,
            first_slot * SLOT_STRIDE,
            slots * SLOT_STRIDE,
        );
        let workgroups = overflow_count(&headers);
        if workgroups != 0 {
            tracing::warn!(
                target: "gpu",
                "{workgroups} workgroups of the last {slots} mesh draws lost output for lack of scratch memory"
            );
        }
    }

    /// Returns the first of `count` consecutive slots with clean headers.
    fn take_slots<R: Renderer>(&mut self, renderer: &R, count: i32) -> i32 {
        if self.next_slot + count > MAX_BATCH_DRAWS {
            self.trace_overflows(renderer, 0, MAX_BATCH_DRAWS);
            self.reset_headers(renderer, MAX_BATCH_DRAWS);
        }
        let first_slot = self.next_slot;
        self.next_slot += count;
        first_slot
    }

    /// Returns the bytes of each scratch buffer that can be divided among draws.
    fn capacities(&self) -> [i32; 3] {
        array::from_fn(|sb| self.sb[sb].capacity)
    }

    /// Returns the range of `SB 1` or `SB 2` from the header of `draw` to the end of its
    /// table.
    fn table_range(&self, sb: usize, draw: &PlacedDraw) -> BufferRange {
        let slice = draw.slices[sb];
        BufferRange::with_write(
            self.sb[sb].handle,
            draw.slot * SLOT_STRIDE,
            HEADER_BYTES + slice.offset + slice.size,
            true,
        )
    }

    /// Returns the `VkDispatchIndirectCommand` that the task shader of `draw` writes.
    fn mesh_dispatch(&self, draw: &PlacedDraw) -> BufferRange {
        BufferRange::new(
            self.sb[2].handle,
            draw.slot * SLOT_STRIDE,
            DISPATCH_HEADER_BYTES,
        )
    }

    /// Binds the buffers that the task and mesh shaders share.
    fn bind_emulation_buffers<P: Pipeline>(
        &self,
        pipeline: &P,
        mesh: &AmpereMeshProgram,
        draw: &PlacedDraw,
    ) {
        let res = &mesh.mesh_as_compute.reservations;
        pipeline.set_uniform_buffers(&[BufferAssignment::new(
            res.vertex_info_constant_buffer_binding,
            draw.vertex_info,
        )]);
        let output = draw.slices[0];
        pipeline.set_storage_buffers(&[
            BufferAssignment::new(
                res.vertex_output_storage_buffer_binding,
                BufferRange::with_write(self.sb[0].handle, output.offset, output.size, true),
            ),
            BufferAssignment::new(
                res.geometry_vertex_output_storage_buffer_binding,
                self.table_range(1, draw),
            ),
            BufferAssignment::new(
                res.geometry_index_output_storage_buffer_binding,
                self.table_range(2, draw),
            ),
        ]);
    }

    /// Runs `program` for each of the draws with `dispatch`.
    ///
    /// The buffers of a single draw have to be bound already.
    fn dispatch_each<P: Pipeline>(
        &self,
        pipeline: &P,
        mesh: &AmpereMeshProgram,
        draws: &[PlacedDraw],
        program: &P::Program,
        dispatch: impl Fn(&PlacedDraw),
    ) {
        let is_batch = draws.len() > 1;
        if is_batch {
            // The guest has no barriers inside of a draw call, and each draw has its
            // own part of the scratch buffers.
            pipeline.begin_independent_compute_batch();
        }
        pipeline.set_program(program);
        for draw in draws {
            if is_batch {
                self.bind_emulation_buffers(pipeline, mesh, draw);
            }
            dispatch(draw);
        }
        if is_batch {
            pipeline.end_independent_compute_batch();
        }
    }

    /// Rasterizes the primitives that the mesh shader wrote for each of the draws.
    fn draw_outputs<P: Pipeline>(
        &self,
        pipeline: &P,
        mesh: &AmpereMeshProgram,
        draws: &[PlacedDraw],
        passthrough: &P::Program,
    ) {
        let res = &mesh.mesh_as_compute.reservations;
        pipeline.set_program(passthrough);
        pipeline.set_primitive_topology(mesh.out_topology);
        for draw in draws {
            let output = draw.slices[0];
            let limits = &draw.limits;
            pipeline.set_storage_buffers(&[BufferAssignment::new(
                res.vertex_output_storage_buffer_binding,
                BufferRange::new(self.sb[0].handle, output.offset, output.size),
            )]);
            pipeline.set_index_buffer(
                BufferRange::new(
                    self.sb[0].handle,
                    output.offset + limits.max_out_verts * record_words(mesh) * 4,
                    limits.max_out_indices * 4,
                ),
                IndexType::UInt,
            );
            pipeline.draw_indexed_indirect(BufferRange::new(
                self.sb[1].handle,
                draw.slot * SLOT_STRIDE,
                DRAW_COMMAND_BYTES,
            ));
        }
    }

    /// Executes Ampere Task+Mesh (or Mesh-only) draws.
    ///
    /// `draws` has the first task and the number of tasks of each draw. All of them use
    /// the state that is bound now, and none may depend on what another one writes.
    pub fn draw<R: Renderer>(
        &mut self,
        renderer: &R,
        mesh: &AmpereMeshProgram,
        passthrough_program: &dyn Program,
        draws: &[(i32, i32)],
        rasterize_enable: bool,
    ) where
        R::Program: 'static,
    {
        let Some(programs) = MeshHostPrograms::<R::Program>::new(mesh, passthrough_program) else {
            return;
        };

        let mut batch = MeshBatch::default();
        let max_tasks = max_draw_tasks(mesh);
        let draws = draws
            .iter()
            .flat_map(|&(first_task, task_count)| split_draw(first_task, task_count, max_tasks));
        for (first_task, task_count) in draws {
            let needs = scratch_needs(mesh, task_count);
            if !batch.has_room(needs) {
                self.run_batch(renderer, mesh, &programs, &batch, rasterize_enable);
                batch = MeshBatch::default();
            }
            batch.push(first_task, task_count, needs);
        }
        if !batch.tasks.is_empty() {
            self.run_batch(renderer, mesh, &programs, &batch, rasterize_enable);
        }
    }

    /// Runs the draws of a batch: first all task shaders, then all mesh shaders, and
    /// then the rasterization in a single render pass.
    fn run_batch<R: Renderer>(
        &mut self,
        renderer: &R,
        mesh: &AmpereMeshProgram,
        programs: &MeshHostPrograms<'_, R::Program>,
        batch: &MeshBatch,
        rasterize_enable: bool,
    ) {
        self.ensure_scratch(renderer, batch.total);
        let first_slot = self.take_slots(renderer, batch.tasks.len() as i32);
        let slices = divide_scratch(self.capacities(), &batch.needs);

        let mut infos_in_use = 0;
        let mut draws = Vec::with_capacity(batch.tasks.len());
        for (slot, (&(first_task, task_count), slices)) in
            (first_slot..).zip(batch.tasks.iter().zip(slices))
        {
            let limits = ScratchLimits::new(mesh, &slices, task_count);
            let mesh_wgs = expected_mesh_wgs(mesh, task_count);
            if limits.may_overflow(mesh, mesh_wgs) {
                warn_tight_scratch(task_count, mesh_wgs, &limits);
            }
            let vertex_info = [
                first_task,
                limits.max_tasks,
                limits.max_out_verts,
                limits.payload_stride_words,
                limits.max_mesh_wgs,
                table_word(slices[1]),
                table_word(slices[2]),
                limits.max_out_indices,
            ];
            draws.push(PlacedDraw {
                slot,
                slices,
                limits,
                vertex_info: self
                    .vertex_infos
                    .get(renderer, vertex_info, &mut infos_in_use),
            });
            trace_draw(mesh, first_task, limits.max_tasks, rasterize_enable);
        }

        let pipeline = renderer.pipeline();
        self.run_placed(pipeline, mesh, programs, &draws, rasterize_enable, |draw| {
            pipeline.dispatch_compute(draw.limits.max_tasks, 1, 1);
        });
    }

    /// Runs draws that do not share any scratch memory, see [`Self::run_batch`].
    /// `dispatch_first` starts the first shader of a draw.
    fn run_placed<P: Pipeline>(
        &self,
        pipeline: &P,
        mesh: &AmpereMeshProgram,
        programs: &MeshHostPrograms<'_, P::Program>,
        draws: &[PlacedDraw],
        rasterize_enable: bool,
        dispatch_first: impl Fn(&PlacedDraw),
    ) {
        if let [draw] = draws {
            self.bind_emulation_buffers(pipeline, mesh, draw);
        }
        if let Some(task) = programs.task {
            self.dispatch_each(pipeline, mesh, draws, task, dispatch_first);
            // The mesh shaders read what the task shaders wrote, so they are a batch of
            // their own.
            self.dispatch_each(pipeline, mesh, draws, programs.mesh, |draw| {
                pipeline.dispatch_compute_indirect(self.mesh_dispatch(draw));
            });
        } else {
            self.dispatch_each(pipeline, mesh, draws, programs.mesh, dispatch_first);
        }

        if rasterize_enable {
            self.draw_outputs(pipeline, mesh, draws, programs.passthrough);
        }
    }

    /// Executes Ampere Task+Mesh (or Mesh-only) draws with parameters from GPU
    /// buffers, without a readback.
    ///
    /// * `commands` - `{ u32 task_count, u32 first_task }` for each draw.
    /// * `count` - The `u32` number of draws, or `None` for exactly one draw.
    /// * `max_draw_count` - Upper limit of the number of draws. Only used with `count`.
    /// * `stride` - Bytes from one command to the next, or 0 if they are tightly packed.
    ///
    /// Returns `false` without drawing if the draws need a readback. The caller
    /// then has to read the commands and use [`Self::draw`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indirect<R: Renderer>(
        &mut self,
        renderer: &R,
        capabilities: &Capabilities,
        mesh: &AmpereMeshProgram,
        passthrough_program: &dyn Program,
        commands: BufferRange,
        count: Option<BufferRange>,
        max_draw_count: i32,
        stride: i32,
        rasterize_enable: bool,
    ) -> bool
    where
        R::Program: 'static,
    {
        // The prelude only exists as SPIR-V.
        if capabilities.api != TargetApi::Vulkan {
            return false;
        }
        let Some(plan) = IndirectPlan::new(&commands, count.as_ref(), max_draw_count, stride)
        else {
            return false;
        };
        let Some(programs) = MeshHostPrograms::<R::Program>::new(mesh, passthrough_program) else {
            return false;
        };
        if plan.draw_count == 0 {
            return true;
        }

        let bindings = PreludeBindings::new(capabilities, mesh);
        if self
            .prelude
            .as_ref()
            .is_none_or(|prelude| prelude.bindings != bindings)
        {
            self.prelude = Some(IndirectPrelude::new(renderer, bindings));
        }

        // Only the GPU knows the task counts. The largest possible draw is no reason to
        // take more VRAM than the direct draws of a game have to begin with.
        self.ensure_scratch(renderer, DEDICATED_SB_BYTES);
        self.ensure_indirect_buffers(renderer);
        self.trace_overflows(renderer, INDIRECT_SLOT, plan.draw_count);
        let batch_size = indirect_batch_size(self.capacities());
        let draws = self.place_indirect_draws(mesh, plan.draw_count, batch_size);
        self.update_prelude_parameters(renderer, plan, &draws, count.is_some());

        let Some(prelude) = self
            .prelude
            .as_ref()
            .and_then(|prelude| prelude.program.as_any().downcast_ref::<R::Program>())
        else {
            return false;
        };

        let pipeline = renderer.pipeline();
        if let Some(count) = count {
            pipeline.copy_buffer(
                count.handle,
                self.control,
                count.offset,
                CONTROL_COUNT_OFFSET,
                4,
            );
        }
        pipeline.copy_buffer(
            commands.handle,
            self.control,
            commands.offset,
            CONTROL_COMMANDS_OFFSET,
            plan.command_bytes() as i32,
        );

        // All draws have headers of their own, so one dispatch prepares every batch.
        let headers = |sb: usize| {
            BufferRange::with_write(
                self.sb[sb].handle,
                INDIRECT_SLOT * SLOT_STRIDE,
                plan.draw_count * SLOT_STRIDE,
                true,
            )
        };
        pipeline.set_uniform_buffers(&[BufferAssignment::new(
            bindings.parameters,
            BufferRange::new(self.prelude_parameters, 0, PRELUDE_PARAMETER_BYTES as i32),
        )]);
        pipeline.set_storage_buffers(&[
            BufferAssignment::new(
                bindings.control,
                BufferRange::with_write(self.control, 0, CONTROL_BYTES, true),
            ),
            BufferAssignment::new(bindings.draw_command, headers(1)),
            BufferAssignment::new(bindings.dispatch_command, headers(2)),
        ]);
        pipeline.set_program(prelude);
        pipeline.dispatch_compute(plan.draw_count, 1, 1);

        for batch in draws.chunks(batch_size) {
            self.run_placed(pipeline, mesh, &programs, batch, rasterize_enable, |draw| {
                pipeline.dispatch_compute_indirect(BufferRange::new(
                    self.control,
                    draw.vertex_info.offset + CONTROL_DISPATCH_OFFSET,
                    CONTROL_DISPATCH_BYTES,
                ));
            });
        }
        true
    }

    /// Returns `draw_count` indirect draws with their places in the buffers. Every
    /// `batch_size` of them, which have to run together, share the scratch buffers. The
    /// ones after them use the same memory again.
    fn place_indirect_draws(
        &self,
        mesh: &AmpereMeshProgram,
        draw_count: i32,
        batch_size: usize,
    ) -> Vec<PlacedDraw> {
        let mut draws = Vec::with_capacity(draw_count as usize);
        let mut indices = 0..draw_count;
        while !indices.is_empty() {
            // No draw is known to need more than another, so all get the same.
            let needs = vec![[0; 3]; indices.len().min(batch_size)];
            for slices in divide_scratch(self.capacities(), &needs) {
                let Some(index) = indices.next() else { break };
                draws.push(PlacedDraw {
                    slot: INDIRECT_SLOT + index,
                    slices,
                    limits: ScratchLimits::new(mesh, &slices, MAX_INDIRECT_TASKS),
                    vertex_info: BufferRange::new(
                        self.control,
                        index * CONTROL_DRAW_STRIDE,
                        VERTEX_INFO_BYTES,
                    ),
                });
            }
        }
        draws
    }

    /// Creates the buffers that only indirect draws use.
    fn ensure_indirect_buffers<R: Renderer>(&mut self, renderer: &R) {
        if self.control == BufferHandle::NULL {
            // Written once here, and by the GPU from then on. The prelude leaves out the
            // parts of the `VertexInfoBuffer`s that mesh draws do not use.
            self.control = renderer.create_buffer(CONTROL_BYTES, BufferAccess::DEVICE_MEMORY);
            let data = vec![0u8; CONTROL_COMMANDS_OFFSET as usize];
            renderer.set_buffer_data(self.control, 0, &data);
        }
        if self.prelude_parameters == BufferHandle::NULL {
            self.prelude_parameters =
                renderer.create_buffer(PRELUDE_PARAMETER_BYTES as i32, BufferAccess::DEFAULT);
            self.prelude_parameter_data.clear();
        }
    }

    /// Uploads the prelude parameters of `draws`, unless they are there already.
    fn update_prelude_parameters<R: Renderer>(
        &mut self,
        renderer: &R,
        plan: IndirectPlan,
        draws: &[PlacedDraw],
        has_count: bool,
    ) {
        let mut data = [0u8; PRELUDE_PARAMETER_BYTES];
        let blocks = data.chunks_exact_mut(PRELUDE_PARAMETER_WORDS * 4);
        for ((index, draw), block) in (0..).zip(draws).zip(blocks) {
            let words: [i32; PRELUDE_PARAMETER_WORDS] = [
                (CONTROL_COMMANDS_OFFSET + index * plan.stride) / 4,
                i32::from(has_count),
                draw.limits.max_tasks,
                draw.limits.max_out_verts,
                draw.limits.payload_stride_words,
                draw.limits.max_mesh_wgs,
                table_word(draw.slices[1]),
                table_word(draw.slices[2]),
                draw.limits.max_out_indices,
                0,
                0,
                0,
            ];
            for (dest, word) in block.chunks_exact_mut(4).zip(words) {
                dest.copy_from_slice(&word.to_le_bytes());
            }
        }
        let data = &data[..draws.len() * PRELUDE_PARAMETER_WORDS * 4];
        if !self.prelude_parameter_data.starts_with(data) {
            renderer.set_buffer_data(self.prelude_parameters, 0, data);
            self.prelude_parameter_data.clear();
            self.prelude_parameter_data.extend_from_slice(data);
        }
    }

    /// Has `buffer_manager` bind the buffers again that [`Self::draw`] and
    /// [`Self::draw_indirect`] replaced.
    pub fn forget_host_bindings(mesh: &AmpereMeshProgram, buffer_manager: &mut BufferManager) {
        let res = &mesh.mesh_as_compute.reservations;
        buffer_manager.forget_host_bindings_for_mesh(
            res.vertex_info_constant_buffer_binding,
            &[
                res.vertex_output_storage_buffer_binding,
                res.geometry_vertex_output_storage_buffer_binding,
                res.geometry_index_output_storage_buffer_binding,
            ],
        );
    }

    /// Destroys the prelude and all owned GPU buffers.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        self.vertex_infos.dispose(renderer);
        self.prelude = None;
        for buffer in [&mut self.control, &mut self.prelude_parameters] {
            if *buffer != BufferHandle::NULL {
                renderer.delete_buffer(*buffer);
                *buffer = BufferHandle::NULL;
            }
        }
        for buffer in &mut self.sb {
            buffer.dispose(renderer);
        }
    }
}

impl Default for AmpereMeshDraw {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use ryujinx_graphics_gal::enums::{
        CompareOp, CounterType, DepthMode, Face, FrontFace, LogicalOp, Origin, PolygonMode,
        PolygonModeMask, PrimitiveTopology, ProgramLinkStatus,
    };
    use ryujinx_graphics_gal::traits::{BackendRenderer, GraphicsDebugLevel};
    use ryujinx_graphics_gal::types::{
        AdvancedBlendDescriptor, BlendDescriptor, ColorF, DepthTestDescriptor, Extents2DF,
        HardwareInfo, MultisampleDescriptor, Rectangle, SamplerCreateInfo, ScreenCaptureImageInfo,
        StencilTestDescriptor, TextureCreateInfo, VertexAttribDescriptor, VertexBufferDescriptor,
        Viewport,
    };
    use ryujinx_graphics_shader::program::ShaderProgramInfo;
    use ryujinx_graphics_shader::translation::resource_reservations::ResourceReservations;

    use super::*;
    use crate::null_renderer::{
        NullCounterEvent, NullImageArray, NullSampler, NullTexture, NullTextureArray, NullWindow,
    };
    use crate::shader::ShaderAsCompute;

    #[derive(Debug, Clone, PartialEq)]
    enum Call {
        CreateProgram(Vec<u8>),
        CreateBuffer(BufferHandle, i32),
        DeleteBuffer(BufferHandle),
        SetBufferData(BufferHandle, i32, Vec<u8>),
        CopyBuffer {
            src: BufferHandle,
            dst: BufferHandle,
            src_offset: i32,
            dst_offset: i32,
            size: i32,
        },
        SetUniformBuffers(Vec<BufferAssignment>),
        SetStorageBuffers(Vec<BufferAssignment>),
        SetProgram(&'static str),
        Dispatch(i32, i32, i32),
        DispatchIndirect(BufferRange),
        SetTopology(PrimitiveTopology),
        SetIndexBuffer(BufferRange, IndexType),
        DrawIndexedIndirect(BufferRange),
        BeginBatch,
        EndBatch,
    }

    struct NamedProgram(&'static str);

    impl Program for NamedProgram {
        fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
            ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            Vec::new()
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    #[derive(Default)]
    struct RecordingPipeline {
        calls: Mutex<Vec<Call>>,
    }

    impl RecordingPipeline {
        fn push(&self, call: Call) {
            self.calls.lock().unwrap().push(call);
        }
    }

    /// Renderer that hands out unique buffer handles and records the calls that
    /// mesh draws make.
    #[derive(Default)]
    struct RecordingRenderer {
        pipeline: RecordingPipeline,
        buffer_count: AtomicU64,
        memory_type: SystemMemoryType,
        /// How each buffer was created, in order.
        accesses: Mutex<Vec<(BufferHandle, BufferAccess)>>,
    }

    impl RecordingRenderer {
        fn with_memory_type(memory_type: SystemMemoryType) -> Self {
            Self {
                memory_type,
                ..Self::default()
            }
        }

        fn access(&self, buffer: BufferHandle) -> BufferAccess {
            let accesses = self.accesses.lock().unwrap();
            let created = accesses.iter().find(|(handle, _)| *handle == buffer);
            created.expect("created by this renderer").1
        }

        fn take(&self) -> Vec<Call> {
            std::mem::take(&mut *self.pipeline.calls.lock().unwrap())
        }
    }

    impl BackendRenderer for RecordingRenderer {
        type Pipeline = RecordingPipeline;
        type Window = NullWindow;
        type Texture = NullTexture;
        type Program = NamedProgram;
        type Sampler = NullSampler;
        type CounterEvent = NullCounterEvent;
        type ImageArray = NullImageArray;
        type TextureArray = NullTextureArray;
        type InterruptAction = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;

        fn prefer_threading(&self) -> bool {
            false
        }
        fn pipeline(&self) -> &Self::Pipeline {
            &self.pipeline
        }
        fn window(&self) -> &Self::Window {
            &NullWindow
        }
        fn program_count(&self) -> u32 {
            0
        }
        fn initialize(&mut self, _log_level: GraphicsDebugLevel) {}
        fn background_context_action(
            &self,
            action: Box<dyn FnOnce() + Send>,
            _always_background: bool,
        ) {
            action();
        }
        fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle {
            let handle = BufferHandle::from_raw(
                self.buffer_count.fetch_add(1, Ordering::Relaxed) + FIRST_OWN_BUFFER,
            );
            self.pipeline.push(Call::CreateBuffer(handle, size));
            self.accesses.lock().unwrap().push((handle, access));
            handle
        }
        fn create_buffer_from_host(&self, _pointer: *const u8, _size: i32) -> BufferHandle {
            BufferHandle::NULL
        }
        fn create_buffer_sparse(&self, _storage_buffers: &[BufferRange]) -> BufferHandle {
            BufferHandle::NULL
        }
        fn create_image_array(&self, _size: i32, _is_buffer: bool) -> NullImageArray {
            NullImageArray
        }
        fn create_program(&self, shaders: &[ShaderSource], _info: ShaderInfo) -> NamedProgram {
            let code = shaders[0].binary_code.clone().unwrap();
            self.pipeline.push(Call::CreateProgram(code));
            NamedProgram("prelude")
        }
        fn create_sampler(&self, _info: SamplerCreateInfo) -> NullSampler {
            NullSampler
        }
        fn create_texture(&self, _info: TextureCreateInfo) -> NullTexture {
            NullTexture
        }
        fn create_texture_array(&self, _size: i32, _is_buffer: bool) -> NullTextureArray {
            NullTextureArray
        }
        fn prepare_host_mapping(&self, _address: usize, _size: u64) -> bool {
            false
        }
        fn create_sync(&self, _id: u64, _strict: bool) {}
        fn delete_buffer(&self, buffer: BufferHandle) {
            self.pipeline.push(Call::DeleteBuffer(buffer));
        }
        fn get_buffer_data(&self, _buffer: BufferHandle, _offset: i32, _size: i32) -> Vec<u8> {
            panic!("mesh draws must not read buffers back");
        }
        fn get_capabilities(&self) -> Capabilities {
            Capabilities {
                memory_type: self.memory_type,
                ..capabilities()
            }
        }
        fn get_current_sync(&self) -> u64 {
            0
        }
        fn get_hardware_info(&self) -> HardwareInfo {
            HardwareInfo {
                gpu_vendor: String::new(),
                gpu_model: String::new(),
                gpu_driver: String::new(),
            }
        }
        fn load_program_binary(
            &self,
            _program_binary: &[u8],
            _has_fragment_shader: bool,
            _info: ShaderInfo,
        ) -> NamedProgram {
            NamedProgram("binary")
        }
        fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            self.pipeline
                .push(Call::SetBufferData(buffer, offset, data.to_vec()));
        }
        fn update_counters(&self) {}
        fn pre_frame(&self) {}
        fn report_counter(
            &self,
            _counter_type: CounterType,
            _divisor: f32,
            _host_reserved: bool,
        ) -> NullCounterEvent {
            NullCounterEvent
        }
        fn reset_counter(&self, _counter_type: CounterType) {}
        fn wait_sync(&self, _id: u64) {}
        fn set_interrupt_action(&self, _action: Box<Self::InterruptAction>) {}
        fn screenshot(&self) -> Option<ScreenCaptureImageInfo> {
            None
        }
    }

    /// Pipeline methods that mesh draws must not call.
    macro_rules! unused_methods {
        ($(fn $name:ident($($arg:ty),*) $(-> $ret:ty)?;)*) => {
            $(unused_methods!(@method $name [$($arg),*] $(-> $ret)?);)*
        };
        (@method $name:ident [] $(-> $ret:ty)?) => {
            fn $name(&self) $(-> $ret)? { unused(stringify!($name)) }
        };
        (@method $name:ident [$a:ty] $(-> $ret:ty)?) => {
            fn $name(&self, _: $a) $(-> $ret)? { unused(stringify!($name)) }
        };
        (@method $name:ident [$a:ty, $b:ty] $(-> $ret:ty)?) => {
            fn $name(&self, _: $a, _: $b) $(-> $ret)? { unused(stringify!($name)) }
        };
        (@method $name:ident [$a:ty, $b:ty, $c:ty] $(-> $ret:ty)?) => {
            fn $name(&self, _: $a, _: $b, _: $c) $(-> $ret)? { unused(stringify!($name)) }
        };
        (@method $name:ident [$a:ty, $b:ty, $c:ty, $d:ty] $(-> $ret:ty)?) => {
            fn $name(&self, _: $a, _: $b, _: $c, _: $d) $(-> $ret)? { unused(stringify!($name)) }
        };
        (@method $name:ident [$a:ty, $b:ty, $c:ty, $d:ty, $e:ty]) => {
            fn $name(&self, _: $a, _: $b, _: $c, _: $d, _: $e) { unused(stringify!($name)) }
        };
        (@method $name:ident [$a:ty, $b:ty, $c:ty, $d:ty, $e:ty, $f:ty]) => {
            fn $name(&self, _: $a, _: $b, _: $c, _: $d, _: $e, _: $f) { unused(stringify!($name)) }
        };
    }

    fn unused<T>(name: &str) -> T {
        panic!("unexpected call of {name}")
    }

    impl Pipeline for RecordingPipeline {
        type Texture = NullTexture;
        type Sampler = NullSampler;
        type Program = NamedProgram;
        type CounterEvent = NullCounterEvent;
        type ImageArray = NullImageArray;
        type TextureArray = NullTextureArray;

        fn begin_independent_compute_batch(&self) {
            self.push(Call::BeginBatch);
        }
        fn end_independent_compute_batch(&self) {
            self.push(Call::EndBatch);
        }
        fn copy_buffer(
            &self,
            src: BufferHandle,
            dst: BufferHandle,
            src_offset: i32,
            dst_offset: i32,
            size: i32,
        ) {
            self.push(Call::CopyBuffer {
                src,
                dst,
                src_offset,
                dst_offset,
                size,
            });
        }
        fn dispatch_compute(&self, groups_x: i32, groups_y: i32, groups_z: i32) {
            self.push(Call::Dispatch(groups_x, groups_y, groups_z));
        }
        fn dispatch_compute_indirect(&self, indirect_buffer: BufferRange) {
            self.push(Call::DispatchIndirect(indirect_buffer));
        }
        fn draw_indexed_indirect(&self, indirect_buffer: BufferRange) {
            self.push(Call::DrawIndexedIndirect(indirect_buffer));
        }
        fn set_index_buffer(&self, buffer: BufferRange, index_type: IndexType) {
            self.push(Call::SetIndexBuffer(buffer, index_type));
        }
        fn set_primitive_topology(&self, topology: PrimitiveTopology) {
            self.push(Call::SetTopology(topology));
        }
        fn set_program(&self, program: &NamedProgram) {
            self.push(Call::SetProgram(program.0));
        }
        fn set_storage_buffers(&self, buffers: &[BufferAssignment]) {
            self.push(Call::SetStorageBuffers(buffers.to_vec()));
        }
        fn set_uniform_buffers(&self, buffers: &[BufferAssignment]) {
            self.push(Call::SetUniformBuffers(buffers.to_vec()));
        }

        unused_methods! {
            fn barrier();
            fn begin_transform_feedback(PrimitiveTopology);
            fn clear_buffer(BufferHandle, i32, i32, u32);
            fn clear_render_target_color(i32, i32, i32, u32, ColorF);
            fn clear_render_target_depth_stencil(i32, i32, f32, bool, i32, i32);
            fn command_buffer_barrier();
            fn draw(i32, i32, i32, i32);
            fn draw_indexed(i32, i32, i32, i32, i32);
            fn draw_indexed_indirect_count(BufferRange, BufferRange, i32, i32);
            fn draw_indirect(BufferRange);
            fn draw_indirect_count(BufferRange, BufferRange, i32, i32);
            fn draw_texture(&NullTexture, &NullSampler, Extents2DF, Extents2DF);
            fn end_transform_feedback();
            fn set_alpha_test(bool, f32, CompareOp);
            fn set_blend_state_advanced(AdvancedBlendDescriptor);
            fn set_blend_state(i32, BlendDescriptor);
            fn set_depth_bias(PolygonModeMask, f32, f32, f32);
            fn set_depth_clamp(bool);
            fn set_depth_mode(DepthMode);
            fn set_depth_test(DepthTestDescriptor);
            fn set_face_culling(bool, Face);
            fn set_front_face(FrontFace);
            fn set_image(ShaderStage, i32, &NullTexture);
            fn set_image_array(ShaderStage, i32, &NullImageArray);
            fn set_image_array_separate(ShaderStage, i32, &NullImageArray);
            fn set_line_parameters(f32, bool);
            fn set_logic_op_state(bool, LogicalOp);
            fn set_multisample_state(MultisampleDescriptor);
            fn set_patch_parameters(i32, &[f32], &[f32]);
            fn set_point_parameters(f32, bool, bool, Origin);
            fn set_polygon_mode(PolygonMode, PolygonMode);
            fn set_primitive_restart(bool, i32);
            fn set_rasterizer_discard(bool);
            fn set_render_target_color_masks(&[u32]);
            fn set_render_targets(&[Option<&NullTexture>], Option<&NullTexture>);
            fn set_scissors(&[Rectangle<i32>]);
            fn set_stencil_test(StencilTestDescriptor);
            fn set_texture_and_sampler(ShaderStage, i32, &NullTexture, Option<&NullSampler>);
            fn set_texture_array(ShaderStage, i32, &NullTextureArray);
            fn set_texture_array_separate(ShaderStage, i32, &NullTextureArray);
            fn set_transform_feedback_buffers(&[BufferRange]);
            fn set_user_clip_distance(i32, bool);
            fn set_vertex_attribs(&[VertexAttribDescriptor]);
            fn set_vertex_buffers(&[VertexBufferDescriptor]);
            fn set_viewports(&[Viewport]);
            fn texture_barrier();
            fn texture_barrier_tiled();
            fn try_host_conditional_rendering_value(&NullCounterEvent, u64, bool) -> bool;
            fn try_host_conditional_rendering_event(&NullCounterEvent, &NullCounterEvent, bool)
                -> bool;
            fn end_host_conditional_rendering();
        }
    }

    /// Handle of the first buffer that a [`RecordingRenderer`] creates.
    const FIRST_OWN_BUFFER: u64 = 100;
    const COMMANDS: BufferHandle = BufferHandle::from_raw(1);
    const COUNT: BufferHandle = BufferHandle::from_raw(2);

    fn capabilities() -> Capabilities {
        Capabilities {
            api: TargetApi::Vulkan,
            uniform_buffer_set_index: 0,
            storage_buffer_set_index: 1,
            ..Capabilities::default()
        }
    }

    /// Bytes of `SB 0` for a mesh workgroup of [`mesh_program`] with the most output:
    /// 64 vertices of 8 words, and the indices of 126 triangles.
    const FULL_WORKGROUP_BYTES: i32 = 64 * 32 + 378 * 4;

    fn mesh_program(has_task: bool) -> AmpereMeshProgram {
        let stage = |name, geometry_max_output_vertices| {
            ShaderAsCompute::new(
                Arc::new(NamedProgram(name)),
                ShaderProgramInfo {
                    geometry_max_output_vertices,
                    ..ShaderProgramInfo::default()
                },
                ResourceReservations::new(false, true),
            )
        };
        AmpereMeshProgram {
            task_as_compute: has_task.then(|| stage("task", 0)),
            mesh_as_compute: stage("mesh", 64),
            out_topology: PrimitiveTopology::Triangles,
            max_vertices: 64,
            max_primitives: 126,
            indices_per_prim: 3,
            record_words: 8,
            payload_stride_words: 64,
            clip_distances_written: 0,
            uses_rt_layer: false,
        }
    }

    fn prelude_bindings() -> PreludeBindings {
        PreludeBindings::new(&capabilities(), &mesh_program(true))
    }

    fn draw_indirect(
        mesh_draw: &mut AmpereMeshDraw,
        renderer: &RecordingRenderer,
        mesh: &AmpereMeshProgram,
        commands: BufferRange,
        count: Option<BufferRange>,
    ) -> bool {
        mesh_draw.draw_indirect(
            renderer,
            &capabilities(),
            mesh,
            &NamedProgram("passthrough"),
            commands,
            count,
            4,
            12,
            true,
        )
    }

    /// Runs `draws`, and returns the calls that takes.
    fn draw(
        mesh_draw: &mut AmpereMeshDraw,
        renderer: &RecordingRenderer,
        mesh: &AmpereMeshProgram,
        draws: &[(i32, i32)],
    ) -> Vec<Call> {
        mesh_draw.draw(renderer, mesh, &NamedProgram("passthrough"), draws, true);
        renderer.take()
    }

    /// Returns the `VertexInfoBuffer`s that `calls` upload, by their offset.
    fn uploaded_infos(calls: &[Call], mesh_draw: &AmpereMeshDraw) -> HashMap<i32, Vec<i32>> {
        // The first upload clears the buffer.
        uploads(calls, mesh_draw.vertex_infos.buffer)[1..]
            .iter()
            .map(|&(offset, data)| (offset, to_words(data)))
            .collect()
    }

    /// Returns the offset and data of each upload to `buffer`.
    fn uploads(calls: &[Call], buffer: BufferHandle) -> Vec<(i32, &[u8])> {
        calls
            .iter()
            .filter_map(|call| match call {
                Call::SetBufferData(handle, offset, data) if *handle == buffer => {
                    Some((*offset, &data[..]))
                }
                _ => None,
            })
            .collect()
    }

    /// Returns the slots of the headers that the draws in `calls` use.
    fn drawn_slots(calls: &[Call]) -> Vec<i32> {
        calls
            .iter()
            .filter_map(|call| match call {
                Call::DrawIndexedIndirect(range) => Some(range.offset / SLOT_STRIDE),
                _ => None,
            })
            .collect()
    }

    /// Returns the order in which `calls` run shaders.
    fn steps(calls: &[Call]) -> Vec<&str> {
        calls
            .iter()
            .filter_map(|call| match call {
                Call::BeginBatch => Some("begin"),
                Call::EndBatch => Some("end"),
                Call::SetProgram(name) => Some(*name),
                Call::Dispatch(..) => Some("dispatch"),
                Call::DispatchIndirect(_) => Some("dispatch indirect"),
                Call::DrawIndexedIndirect(_) => Some("draw"),
                _ => None,
            })
            .collect()
    }

    fn count(calls: &[Call], wanted: &Call) -> usize {
        calls.iter().filter(|call| *call == wanted).count()
    }

    /// What the shaders of the draws in some calls access, in the order of the calls.
    #[derive(Default)]
    struct UsedMemory {
        /// First task and task count.
        tasks: Vec<(i32, i32)>,
        /// Start and end of what may be written to each scratch buffer, apart from the
        /// headers.
        written: [Vec<(i32, i32)>; 3],
        /// Start and end of the indices.
        indices: Vec<(i32, i32)>,
        /// Most vertices and indices.
        outputs: Vec<(i32, i32)>,
    }

    /// Returns what `calls` access, which are for draws with a task shader if `has_task`.
    /// `infos` has the start of the `VertexInfoBuffer` at each offset.
    fn used_memory(
        calls: &[Call],
        has_task: bool,
        infos: &HashMap<i32, Vec<i32>>,
        sb: &[ScratchBuffer; 3],
    ) -> UsedMemory {
        let mut memory = UsedMemory::default();
        let mut info: &[i32] = &[];
        for call in calls {
            match call {
                Call::SetUniformBuffers(buffers) => {
                    info = &infos[&buffers[0].range.offset];
                }
                Call::SetStorageBuffers(buffers)
                    if buffers.len() == 3 && buffers[0].range.handle == sb[0].handle =>
                {
                    memory.tasks.push((info[0], info[1]));
                    let tables = [0, info[5] * 4, info[6] * 4];
                    memory.outputs.push((info[2], info[7]));
                    let output_bytes = info[2] * 32 + info[7] * 4;
                    let mut used = [output_bytes, info[4] * 8, info[1] * info[3] * 4];
                    if !has_task {
                        // Nothing writes the tables then.
                        used[1..].fill(0);
                    }
                    for (sb, assignment) in buffers.iter().enumerate() {
                        let range = assignment.range;
                        assert!(range.write);
                        let start = range.offset + tables[sb];
                        let end = range.offset + range.size;
                        assert!(start + used[sb] <= end);
                        memory.written[sb].push((start, end));
                    }
                }
                Call::SetIndexBuffer(range, IndexType::UInt) => {
                    memory
                        .indices
                        .push((range.offset, range.offset + range.size));
                }
                _ => {}
            }
        }
        memory
    }

    /// Checks that draws which run together do not share any memory: `written` has the
    /// ranges of [`UsedMemory`] of a batch.
    fn assert_disjoint(written: [&[(i32, i32)]; 3], sb: &[ScratchBuffer; 3]) {
        for (ranges, buffer) in written.into_iter().zip(sb) {
            let headers = if buffer.reserved == 0 {
                0
            } else {
                HEADER_BYTES
            };
            assert!(headers <= ranges[0].0);
            for pair in ranges.windows(2) {
                assert!(pair[0].1 <= pair[1].0, "{ranges:?}");
            }
            assert!(ranges[ranges.len() - 1].1 <= buffer.capacity + buffer.reserved);
        }
    }

    fn assign(
        binding: i32,
        handle: BufferHandle,
        offset: i32,
        size: i32,
        write: bool,
    ) -> BufferAssignment {
        BufferAssignment::new(
            binding,
            BufferRange::with_write(handle, offset, size, write),
        )
    }

    fn to_words(data: &[u8]) -> Vec<i32> {
        data.chunks_exact(4)
            .map(|word| i32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }

    /// Splits a SPIR-V module into its instructions, `(opcode, operands)`.
    fn instructions(words: &[u32]) -> Vec<(u32, &[u32])> {
        let mut result = Vec::new();
        let mut rest = &words[5..];
        while let Some(&first) = rest.first() {
            let word_count = (first >> 16) as usize;
            assert!(word_count >= 1 && word_count <= rest.len());
            result.push((first & 0xFFFF, &rest[1..word_count]));
            rest = &rest[word_count..];
        }
        result
    }

    /// Returns the descriptor set and binding of each decorated variable.
    fn resource_bindings(words: &[u32]) -> HashMap<u32, (u32, u32)> {
        let mut result: HashMap<u32, (u32, u32)> = HashMap::new();
        for (opcode, operands) in instructions(words) {
            match (opcode, operands) {
                (spv::OP_DECORATE, &[id, spv::DECORATION_DESCRIPTOR_SET, set]) => {
                    result.entry(id).or_default().0 = set;
                }
                (spv::OP_DECORATE, &[id, spv::DECORATION_BINDING, binding]) => {
                    result.entry(id).or_default().1 = binding;
                }
                _ => {}
            }
        }
        result
    }

    /// Interprets the workgroup `index` of the prelude. `buffers` has the words of the
    /// buffer at each descriptor set and binding.
    fn run_prelude(words: &[u32], index: u32, buffers: &mut HashMap<(u32, u32), Vec<u32>>) {
        let mut bindings = resource_bindings(words);
        // The only input is the ID of the workgroup, which gets a buffer of its own here.
        const WORKGROUP_ID: (u32, u32) = (u32::MAX, 0);
        buffers.insert(WORKGROUP_ID, vec![index, 0, 0]);
        for (opcode, operands) in instructions(words) {
            if opcode == spv::OP_DECORATE && operands[1] == spv::DECORATION_BUILT_IN {
                assert_eq!(operands[2], spv::BUILT_IN_WORKGROUP_ID);
                bindings.insert(operands[0], WORKGROUP_ID);
            }
        }
        let mut values: HashMap<u32, u32> = HashMap::new();
        let mut pointers: HashMap<u32, ((u32, u32), usize)> = HashMap::new();
        for (opcode, operands) in instructions(words) {
            let arg = |index: usize| values[&operands[index]];
            let value = match opcode {
                spv::OP_CONSTANT => operands[2],
                spv::OP_ACCESS_CHAIN => {
                    let buffer = bindings[&operands[2]];
                    // Skip the index of the only member of a block.
                    let first_index = if buffer == WORKGROUP_ID { 3 } else { 4 };
                    let word = operands[first_index..]
                        .iter()
                        .fold(0, |word, index| word * 4 + values[index]);
                    pointers.insert(operands[1], (buffer, word as usize));
                    continue;
                }
                spv::OP_LOAD => {
                    let (buffer, word) = pointers[&operands[2]];
                    buffers[&buffer][word]
                }
                spv::OP_STORE => {
                    let (buffer, word) = pointers[&operands[0]];
                    buffers.get_mut(&buffer).unwrap()[word] = arg(1);
                    continue;
                }
                spv::OP_I_ADD => arg(2).wrapping_add(arg(3)),
                spv::OP_I_MUL => arg(2).wrapping_mul(arg(3)),
                spv::OP_LOGICAL_OR => arg(2) | arg(3),
                spv::OP_LOGICAL_AND => arg(2) & arg(3),
                spv::OP_SELECT => {
                    if arg(2) != 0 {
                        arg(3)
                    } else {
                        arg(4)
                    }
                }
                spv::OP_I_EQUAL => u32::from(arg(2) == arg(3)),
                spv::OP_S_GREATER_THAN => u32::from(arg(2) as i32 > arg(3) as i32),
                spv::OP_U_LESS_THAN => u32::from(arg(2) < arg(3)),
                _ => continue,
            };
            values.insert(operands[1], value);
        }
        buffers.remove(&WORKGROUP_ID);
    }

    #[test]
    fn prelude_is_a_well_formed_spirv_module() {
        let words = build_prelude_spirv(&prelude_bindings());
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1], 0x0001_0300);
        assert_eq!(words[4], 0);
        let bound = words[3];

        let instructions = instructions(&words);
        let find = |opcode: u32| -> Vec<&[u32]> {
            instructions
                .iter()
                .filter(|instruction| instruction.0 == opcode)
                .map(|instruction| instruction.1)
                .collect()
        };

        let entry_points = find(spv::OP_ENTRY_POINT);
        let [&[model, main, name, terminator, input]] = entry_points[..] else {
            panic!("unexpected entry points: {entry_points:?}");
        };
        assert_eq!(model, spv::EXECUTION_GL_COMPUTE);
        assert_eq!(name.to_le_bytes(), *b"main");
        assert_eq!(terminator, 0);
        assert_eq!(
            find(spv::OP_EXECUTION_MODE),
            [&[main, spv::MODE_LOCAL_SIZE, 1, 1, 1]]
        );
        // The interface has all inputs.
        let inputs: Vec<u32> = find(spv::OP_VARIABLE)
            .into_iter()
            .filter(|operands| operands[2] == spv::CLASS_INPUT)
            .map(|operands| operands[1])
            .collect();
        assert_eq!(inputs, [input]);
        assert!(
            find(spv::OP_DECORATE)
                .contains(&&[input, spv::DECORATION_BUILT_IN, spv::BUILT_IN_WORKGROUP_ID][..])
        );
        // The array of parameters is as large as what is bound.
        let [&[_, _, length]] = find(spv::OP_TYPE_ARRAY)[..] else {
            panic!("only the parameters have a size");
        };
        let constants = find(spv::OP_CONSTANT);
        let length = constants.iter().find(|constant| constant[1] == length);
        assert_eq!(length.unwrap()[2] as usize * 16, PRELUDE_PARAMETER_BYTES);
        assert_eq!(find(spv::OP_FUNCTION).len(), 1);
        assert_eq!(find(spv::OP_FUNCTION)[0][1], main);
        assert_eq!(instructions[0].0, spv::OP_CAPABILITY);
        assert_eq!(instructions.last().unwrap().0, spv::OP_FUNCTION_END);

        // Every ID is below the bound and has exactly one definition.
        let mut defined = HashSet::new();
        for &(opcode, operands) in &instructions {
            let result = match opcode {
                spv::OP_TYPE_VOID..=spv::OP_TYPE_FUNCTION | spv::OP_LABEL => operands[0],
                spv::OP_CONSTANT
                | spv::OP_FUNCTION
                | spv::OP_VARIABLE
                | spv::OP_LOAD
                | spv::OP_ACCESS_CHAIN
                | spv::OP_I_ADD..=spv::OP_U_LESS_THAN => operands[1],
                _ => continue,
            };
            assert!((1..bound).contains(&result));
            assert!(defined.insert(result), "{result} is defined twice");
        }
        assert_eq!(defined.len() as u32, bound - 1);
    }

    #[test]
    fn prelude_only_uses_the_reserved_bindings() {
        let bindings = prelude_bindings();
        let words = build_prelude_spirv(&bindings);
        let used: HashSet<_> = resource_bindings(&words).into_values().collect();
        assert_eq!(used, HashSet::from([(0, 1), (1, 0), (1, 1), (1, 2)]));

        let layout = bindings.resource_layout();
        let declared: HashSet<_> = (0u32..)
            .zip(&layout.sets)
            .flat_map(|(set, descriptors)| {
                descriptors
                    .descriptors
                    .iter()
                    .map(move |descriptor| (set, descriptor.binding as u32))
            })
            .collect();
        assert_eq!(declared, used);
        assert_eq!(layout.sets.len(), layout.set_usages.len());
    }

    #[test]
    fn prelude_computes_the_dispatch_of_a_command() {
        const MAX_TASKS: u32 = 1000;
        const FIRST_TASK: u32 = 7;
        const UNWRITTEN: u32 = 0xCDCD_CDCD;
        let words = build_prelude_spirv(&prelude_bindings());
        let count_word = CONTROL_COUNT_OFFSET as usize / 4;
        let command_word = CONTROL_COMMANDS_OFFSET as usize / 4 + 3;
        let used_headers = [vec![9, 1, 0, 0, 0, 7, 3], vec![9, 1, 1, 0]];

        // Returns the number of tasks for the draw with index `draw`.
        let tasks = |task_count: u32, draw: u32, count: Option<u32>| {
            let mut control = vec![UNWRITTEN; CONTROL_BYTES as usize / 4];
            control[count_word] = count.unwrap_or(0);
            control[command_word] = task_count;
            control[command_word + 1] = FIRST_TASK;
            let old_control = control.clone();
            let mut parameters = vec![UNWRITTEN; PRELUDE_PARAMETER_BYTES / 4];
            let draw_index = draw as usize;
            parameters[draw_index * PRELUDE_PARAMETER_WORDS..][..PRELUDE_PARAMETER_WORDS]
                .copy_from_slice(&[
                    command_word as u32,
                    u32::from(count.is_some()),
                    MAX_TASKS,
                    111,
                    222,
                    333,
                    444,
                    555,
                    666,
                    0,
                    0,
                    0,
                ]);
            let [draws, dispatches] = used_headers.clone().map(|header| {
                let mut slot = vec![UNWRITTEN; SLOT_STRIDE as usize / 4];
                slot[..header.len()].copy_from_slice(&header);
                slot.repeat(MAX_INDIRECT_DRAWS as usize)
            });
            let mut buffers = HashMap::from([
                ((0, 1), parameters),
                ((1, 0), control),
                ((1, 1), draws.clone()),
                ((1, 2), dispatches.clone()),
            ]);
            run_prelude(&words, draw, &mut buffers);

            // Only the headers of this draw are reset.
            for (binding, old, clean) in [
                (1, draws, &DRAW_HEADER[..]),
                (2, dispatches, &DISPATCH_HEADER[..]),
            ] {
                let mut expected = old;
                expected[draw_index * SLOT_STRIDE as usize / 4..][..clean.len()]
                    .copy_from_slice(clean);
                assert_eq!(buffers[&(1, binding)], expected);
            }
            // And only its part of the control buffer changes.
            let control = &buffers[&(1, 0)];
            let start = draw_index * CONTROL_DRAW_STRIDE as usize / 4;
            let dispatch_start = start + CONTROL_DISPATCH_OFFSET as usize / 4;
            let dispatch = &control[dispatch_start..][..3];
            let mut expected = old_control;
            expected[start..][..8].copy_from_slice(&[
                FIRST_TASK,
                dispatch[0],
                111,
                222,
                333,
                444,
                555,
                666,
            ]);
            expected[dispatch_start..][..3].copy_from_slice(&[dispatch[0], 1, 1]);
            assert_eq!(*control, expected);
            dispatch[0]
        };

        assert_eq!(tasks(5, 0, None), 5);
        assert_eq!(tasks(MAX_TASKS, 0, None), MAX_TASKS);
        assert_eq!(tasks(MAX_TASKS + 1, 0, None), MAX_TASKS);
        assert_eq!(tasks(i32::MAX as u32, 0, None), MAX_TASKS);
        assert_eq!(tasks(0, 0, None), 0);
        assert_eq!(tasks(0x8000_0000, 0, None), 0);

        assert_eq!(tasks(5, 0, Some(1)), 5);
        assert_eq!(tasks(5, 1, Some(1)), 0);
        assert_eq!(tasks(5, 1, Some(2)), 5);
        assert_eq!(tasks(5, 0, Some(0)), 0);
        assert_eq!(tasks(5, 0, Some(0x8000_0000)), 0);
        assert_eq!(tasks(5, 31, Some(31)), 0);
        assert_eq!(tasks(5, 31, Some(32)), 5);
    }

    #[test]
    fn indirect_plan_falls_back_if_the_gpu_cannot_run_the_draws() {
        let plan = |commands: BufferRange, count: Option<BufferRange>, max: i32, stride: i32| {
            IndirectPlan::new(&commands, count.as_ref(), max, stride)
                .map(|plan| (plan.draw_count, plan.stride))
        };
        let commands = |offset, size| BufferRange::new(COMMANDS, offset, size);
        let count = Some(BufferRange::new(COUNT, 0, 4));

        // The limit and the stride only matter with a count.
        assert_eq!(plan(commands(4, 8), None, 0, 0), Some((1, 8)));
        assert_eq!(plan(commands(4, 64), None, 9, 6), Some((1, 6)));
        assert_eq!(plan(commands(0, 4), None, 1, 0), Some((0, 8)));

        assert_eq!(plan(commands(0, 64), count, 4, 0), Some((4, 8)));
        assert_eq!(plan(commands(0, 64), count, 4, 16), Some((4, 16)));
        assert_eq!(plan(commands(0, 64), count, 0, 16), Some((0, 16)));
        // The last command has to fit completely.
        assert_eq!(plan(commands(0, 40), count, 4, 16), Some((3, 16)));
        assert_eq!(plan(commands(0, 39), count, 4, 16), Some((2, 16)));

        // Missing buffers and bad alignment.
        assert_eq!(plan(BufferRange::EMPTY, None, 1, 0), None);
        assert_eq!(plan(commands(2, 64), None, 1, 0), None);
        assert_eq!(plan(commands(0, 64), Some(BufferRange::EMPTY), 4, 8), None);
        let misaligned = Some(BufferRange::new(COUNT, 2, 4));
        assert_eq!(plan(commands(0, 64), misaligned, 4, 8), None);
        let truncated = Some(BufferRange::new(COUNT, 0, 2));
        assert_eq!(plan(commands(0, 64), truncated, 4, 8), None);
        assert_eq!(plan(commands(0, 64), count, 4, 10), None);

        // Too many draws, or too much data.
        let large = commands(0, i32::MAX);
        assert_eq!(plan(large, count, 32, 8), Some((32, 8)));
        assert_eq!(plan(large, count, 33, 8), None);
        assert_eq!(plan(large, count, 2, 65528), Some((2, 65528)));
        assert_eq!(plan(large, count, 2, 65532), None);
        assert_eq!(plan(large, count, 32, 1 << 26), None);
    }

    #[test]
    fn indirect_draw_dispatches_without_a_readback() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let commands = BufferRange::new(COMMANDS, 64, 8);
        let mesh = mesh_program(true);
        assert!(draw_indirect(
            &mut mesh_draw,
            &renderer,
            &mesh,
            commands,
            None
        ));

        let calls = renderer.take();
        let code: Vec<u8> = build_prelude_spirv(&prelude_bindings())
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(calls[0], Call::CreateProgram(code));

        let [sb0, sb1, sb2] = [0, 1, 2].map(|sb| mesh_draw.sb[sb].handle);
        let [size0, size1, size2] = mesh_draw.capacities();
        let control = mesh_draw.control;
        let start = calls
            .iter()
            .position(|call| matches!(call, Call::CopyBuffer { .. }))
            .unwrap();
        let header = INDIRECT_SLOT * SLOT_STRIDE;
        let full_wgs = size0 / FULL_WORKGROUP_BYTES;
        let [max_out_verts, max_out_indices] = [64, 378].map(|count| full_wgs * count);
        assert_eq!(
            calls[start..],
            [
                Call::CopyBuffer {
                    src: COMMANDS,
                    dst: control,
                    src_offset: 64,
                    dst_offset: CONTROL_COMMANDS_OFFSET,
                    size: 8,
                },
                Call::SetUniformBuffers(vec![assign(
                    1,
                    mesh_draw.prelude_parameters,
                    0,
                    PRELUDE_PARAMETER_BYTES as i32,
                    false
                )]),
                Call::SetStorageBuffers(vec![
                    assign(0, control, 0, CONTROL_BYTES, true),
                    assign(1, sb1, header, SLOT_STRIDE, true),
                    assign(2, sb2, header, SLOT_STRIDE, true),
                ]),
                Call::SetProgram("prelude"),
                Call::Dispatch(1, 1, 1),
                Call::SetUniformBuffers(vec![assign(1, control, 0, VERTEX_INFO_BYTES, false)]),
                Call::SetStorageBuffers(vec![
                    assign(0, sb0, 0, size0, true),
                    assign(1, sb1, header, HEADER_BYTES + size1, true),
                    assign(2, sb2, header, HEADER_BYTES + size2, true),
                ]),
                Call::SetProgram("task"),
                Call::DispatchIndirect(BufferRange::new(control, CONTROL_DISPATCH_OFFSET, 16)),
                Call::SetProgram("mesh"),
                Call::DispatchIndirect(BufferRange::new(sb2, header, 16)),
                Call::SetProgram("passthrough"),
                Call::SetTopology(PrimitiveTopology::Triangles),
                Call::SetStorageBuffers(vec![assign(0, sb0, 0, size0, false)]),
                Call::SetIndexBuffer(
                    BufferRange::new(sb0, max_out_verts * 32, max_out_indices * 4),
                    IndexType::UInt
                ),
                Call::DrawIndexedIndirect(BufferRange::new(sb1, header, 20)),
            ]
        );

        // On its own, it gets all of the scratch memory.
        assert_eq!([size0, size1, size2], DEDICATED_SB_BYTES);
        let parameters = uploads(&calls, mesh_draw.prelude_parameters);
        assert_eq!(parameters.len(), 1);
        assert_eq!(
            to_words(parameters[0].1),
            [
                CONTROL_COMMANDS_OFFSET / 4,
                0,
                size2 / (64 * 4),
                max_out_verts,
                64,
                MAX_DISPATCH_WORKGROUPS,
                HEADER_BYTES / 4,
                HEADER_BYTES / 4,
                max_out_indices,
                0,
                0,
                0,
            ]
        );

        // The second draw reuses the program, the buffers and the parameters.
        assert!(draw_indirect(
            &mut mesh_draw,
            &renderer,
            &mesh,
            commands,
            None
        ));
        assert_eq!(renderer.take(), calls[start..]);
    }

    /// Runs up to `max_draw_count` indirect draws, and returns the calls that takes.
    fn draw_indirect_count(
        mesh_draw: &mut AmpereMeshDraw,
        renderer: &RecordingRenderer,
        mesh: &AmpereMeshProgram,
        max_draw_count: i32,
    ) -> Vec<Call> {
        const STRIDE: i32 = 12;
        assert!(mesh_draw.draw_indirect(
            renderer,
            &capabilities(),
            mesh,
            &NamedProgram("passthrough"),
            BufferRange::new(COMMANDS, 0, max_draw_count * STRIDE),
            Some(BufferRange::new(COUNT, 8, 4)),
            max_draw_count,
            STRIDE,
            true,
        ));
        renderer.take()
    }

    #[test]
    fn indirect_draws_share_one_prelude_and_render_pass() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        // Room for 3 of the 4 possible commands with a stride of 12 bytes.
        let commands = BufferRange::new(COMMANDS, 0, 32);
        let draw_count = Some(BufferRange::new(COUNT, 8, 4));
        assert!(draw_indirect(
            &mut mesh_draw,
            &renderer,
            &mesh_program(true),
            commands,
            draw_count
        ));

        let calls = renderer.take();
        let copies: Vec<_> = calls
            .iter()
            .filter(|call| matches!(call, Call::CopyBuffer { .. }))
            .cloned()
            .collect();
        let copy = |src, src_offset, dst_offset, size| Call::CopyBuffer {
            src,
            dst: mesh_draw.control,
            src_offset,
            dst_offset,
            size,
        };
        assert_eq!(
            copies,
            [
                copy(COUNT, 8, CONTROL_COUNT_OFFSET, 4),
                copy(COMMANDS, 0, CONTROL_COMMANDS_OFFSET, 32),
            ]
        );

        let parameters = uploads(&calls, mesh_draw.prelude_parameters);
        assert_eq!(parameters.len(), 1);
        let parameters = to_words(parameters[0].1);
        assert_eq!(parameters.len(), 3 * PRELUDE_PARAMETER_WORDS);
        for (draw, words) in (0..3).zip(parameters.chunks(PRELUDE_PARAMETER_WORDS)) {
            let command_word = (CONTROL_COMMANDS_OFFSET + draw * 12) / 4;
            assert_eq!(words[..2], [command_word, 1]);
        }

        assert_eq!(
            steps(&calls),
            [
                "prelude",
                "dispatch",
                "begin",
                "task",
                "dispatch indirect",
                "dispatch indirect",
                "dispatch indirect",
                "end",
                "begin",
                "mesh",
                "dispatch indirect",
                "dispatch indirect",
                "dispatch indirect",
                "end",
                "passthrough",
                "draw",
                "draw",
                "draw",
            ]
        );
        assert_eq!(count(&calls, &Call::Dispatch(3, 1, 1)), 1);
        let dispatches: Vec<_> = calls
            .iter()
            .filter_map(|call| match call {
                Call::DispatchIndirect(range) => Some(*range),
                _ => None,
            })
            .collect();
        let control = mesh_draw.control;
        let first_dispatch = |draw: i32| {
            BufferRange::new(
                control,
                draw * CONTROL_DRAW_STRIDE + CONTROL_DISPATCH_OFFSET,
                16,
            )
        };
        let mesh_dispatch = |draw: i32| {
            BufferRange::new(
                mesh_draw.sb[2].handle,
                (INDIRECT_SLOT + draw) * SLOT_STRIDE,
                16,
            )
        };
        assert_eq!(dispatches[..3], [0, 1, 2].map(first_dispatch));
        assert_eq!(dispatches[3..], [0, 1, 2].map(mesh_dispatch));
        assert_eq!(drawn_slots(&calls), [0, 1, 2].map(|n| INDIRECT_SLOT + n));

        // Without a task shader, the mesh shader takes the first dispatch.
        let calls = draw_indirect_count(&mut mesh_draw, &renderer, &mesh_program(false), 2);
        assert_eq!(
            steps(&calls),
            [
                "prelude",
                "dispatch",
                "begin",
                "mesh",
                "dispatch indirect",
                "dispatch indirect",
                "end",
                "passthrough",
                "draw",
                "draw",
            ]
        );
        for draw in 0..2 {
            assert_eq!(
                count(&calls, &Call::DispatchIndirect(first_dispatch(draw))),
                1
            );
        }
    }

    #[test]
    fn indirect_draws_write_disjoint_memory() {
        let code = build_prelude_spirv(&prelude_bindings());
        for (has_task, draw_count) in [(true, 1), (true, 4), (true, 5), (true, 32), (false, 7)] {
            let renderer = RecordingRenderer::default();
            let mut mesh_draw = AmpereMeshDraw::new();
            let mesh = mesh_program(has_task);
            let calls = draw_indirect_count(&mut mesh_draw, &renderer, &mesh, draw_count);

            // Run the prelude on what was uploaded, with as many tasks as possible.
            let first_task = |draw: i32| 1000 * draw;
            let mut control = vec![0; CONTROL_BYTES as usize / 4];
            control[CONTROL_COUNT_OFFSET as usize / 4] = draw_count as u32;
            for draw in 0..draw_count {
                let word = (CONTROL_COMMANDS_OFFSET + draw * 12) as usize / 4;
                control[word] = i32::MAX as u32;
                control[word + 1] = first_task(draw) as u32;
            }
            let mut parameters: Vec<u32> =
                to_words(uploads(&calls, mesh_draw.prelude_parameters)[0].1)
                    .into_iter()
                    .map(|word| word as u32)
                    .collect();
            parameters.resize(PRELUDE_PARAMETER_BYTES / 4, 0);
            let headers = vec![0; (draw_count * SLOT_STRIDE / 4) as usize];
            let mut buffers = HashMap::from([
                ((0, 1), parameters),
                ((1, 0), control),
                ((1, 1), headers.clone()),
                ((1, 2), headers),
            ]);
            assert_eq!(count(&calls, &Call::Dispatch(draw_count, 1, 1)), 1);
            for index in 0..draw_count as u32 {
                run_prelude(&code, index, &mut buffers);
            }
            let control = &buffers[&(1, 0)];
            let infos = (0..draw_count)
                .map(|draw| {
                    let offset = draw * CONTROL_DRAW_STRIDE;
                    let info = &control[offset as usize / 4..][..8];
                    (offset, info.iter().map(|&word| word as i32).collect())
                })
                .collect();

            // Everything up to the direct dispatch is the prelude.
            let end_of_prelude = calls
                .iter()
                .position(|call| matches!(call, Call::Dispatch(..)))
                .unwrap();
            let memory = used_memory(&calls[end_of_prelude..], has_task, &infos, &mesh_draw.sb);
            let shader_count = 1 + usize::from(has_task);
            assert_eq!(memory.indices.len(), draw_count as usize);

            let mut start = 0;
            let batches: Vec<i32> = (0..draw_count).collect();
            for batch in batches.chunks(4) {
                // Buffers of a single draw are bound once for both shaders.
                let binds = if batch.len() == 1 { 1 } else { shader_count };
                for n in 0..binds {
                    let range = start + n * batch.len()..start + (n + 1) * batch.len();
                    let written = [0, 1, 2].map(|sb| &memory.written[sb][range.clone()]);
                    assert_disjoint(written, &mesh_draw.sb);
                    for (&draw, &(first, tasks)) in batch.iter().zip(&memory.tasks[range]) {
                        assert_eq!(first, first_task(draw));
                        assert!((1..=MAX_INDIRECT_TASKS).contains(&tasks));
                    }
                    let outputs = written[0].iter();
                    for (&draw, output) in batch.iter().zip(outputs) {
                        let indices = memory.indices[draw as usize];
                        assert!(output.0 < indices.0 && indices.0 < indices.1);
                        assert!(indices.1 <= output.1);
                    }
                    // None gets less than what is always there for one with task shaders.
                    for (sb, ranges) in written.into_iter().enumerate() {
                        let least = MIN_INDIRECT_SB_BYTES[sb];
                        assert!(ranges.iter().all(|range| range.1 - range.0 >= least));
                    }
                }
                start += binds * batch.len();
            }
            assert_eq!(memory.tasks.len(), start);
        }
    }

    #[test]
    fn many_indirect_draws_take_turns_with_the_scratch_memory() {
        assert_eq!(indirect_batch_size(DEDICATED_SB_BYTES), 4);
        assert_eq!(indirect_batch_size(MAX_SB_BYTES), 4);
        assert_eq!(indirect_batch_size([0; 3]), 1);

        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(true);
        let passthrough = Call::SetProgram("passthrough");
        for (draw_count, batches) in [(4, 1), (8, 2), (32, 8)] {
            let calls = draw_indirect_count(&mut mesh_draw, &renderer, &mesh, draw_count);
            assert_eq!(count(&calls, &Call::SetProgram("prelude")), 1);
            assert_eq!(count(&calls, &Call::Dispatch(draw_count, 1, 1)), 1);
            assert_eq!(count(&calls, &Call::BeginBatch), 2 * batches);
            assert_eq!(count(&calls, &Call::EndBatch), 2 * batches);
            assert_eq!(count(&calls, &passthrough), batches);
            let slots: Vec<i32> = (INDIRECT_SLOT..INDIRECT_SLOT + draw_count).collect();
            assert_eq!(drawn_slots(&calls), slots);
        }

        // One that is left over needs no batch, and gets all of the memory.
        let calls = draw_indirect_count(&mut mesh_draw, &renderer, &mesh, 5);
        assert_eq!(count(&calls, &Call::BeginBatch), 2);
        assert_eq!(count(&calls, &passthrough), 2);
        let parameters = to_words(uploads(&calls, mesh_draw.prelude_parameters)[0].1);
        let max_out_verts: Vec<i32> = parameters
            .chunks(PRELUDE_PARAMETER_WORDS)
            .map(|words| words[3])
            .collect();
        let [size, ..] = DEDICATED_SB_BYTES;
        assert_eq!(
            max_out_verts[..4],
            [size / 4 / FULL_WORKGROUP_BYTES * 64; 4]
        );
        assert_eq!(max_out_verts[4], size / FULL_WORKGROUP_BYTES * 64);

        // The same draws need no more uploads.
        let calls = draw_indirect_count(&mut mesh_draw, &renderer, &mesh, 5);
        assert!(
            !calls
                .iter()
                .any(|call| matches!(call, Call::SetBufferData(..)))
        );
    }

    #[test]
    fn indirect_draws_take_no_more_vram_than_direct_ones() {
        const MIB: i32 = 1024 * 1024;
        assert_eq!(DEDICATED_SB_BYTES.iter().sum::<i32>(), 80 * MIB);
        for memory_type in [
            SystemMemoryType::BackendManaged,
            SystemMemoryType::DedicatedMemory,
            SystemMemoryType::DedicatedMemorySlowStorage,
            SystemMemoryType::UnifiedMemory,
        ] {
            for has_task in [false, true] {
                let renderer = RecordingRenderer::with_memory_type(memory_type);
                let mut mesh_draw = AmpereMeshDraw::new();
                let mesh = mesh_program(has_task);
                for draw_count in [1, 4, 32] {
                    draw_indirect_count(&mut mesh_draw, &renderer, &mesh, draw_count);
                    assert_eq!(mesh_draw.capacities(), DEDICATED_SB_BYTES);
                }
            }
        }

        // Those of direct draws are not replaced.
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(true);
        draw(&mut mesh_draw, &renderer, &mesh, &[(0, 1)]);
        let buffers = [0, 1, 2].map(|sb| mesh_draw.sb[sb].handle);
        draw_indirect_count(&mut mesh_draw, &renderer, &mesh, 32);
        assert_eq!([0, 1, 2].map(|sb| mesh_draw.sb[sb].handle), buffers);
    }

    #[test]
    fn indirect_draw_leaves_unsupported_draws_to_the_caller() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(true);
        assert!(!draw_indirect(
            &mut mesh_draw,
            &renderer,
            &mesh,
            BufferRange::EMPTY,
            None
        ));

        let commands = BufferRange::new(COMMANDS, 0, 8);
        for (api, passthrough) in [
            (
                TargetApi::OpenGl,
                &NamedProgram("passthrough") as &dyn Program,
            ),
            (TargetApi::Vulkan, &crate::null_renderer::NullProgram),
        ] {
            let capabilities = Capabilities {
                api,
                ..capabilities()
            };
            assert!(!mesh_draw.draw_indirect(
                &renderer,
                &capabilities,
                &mesh,
                passthrough,
                commands,
                None,
                1,
                0,
                true,
            ));
        }
        assert_eq!(renderer.take(), []);
    }

    #[test]
    fn single_draws_only_upload_headers_when_they_run_out() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(true);
        let draw_headers = clean_draw_headers();
        let dispatch_headers = clean_dispatch_headers();
        for slot in [0, MAX_BATCH_DRAWS - 1, INDIRECT_SLOT, HEADER_SLOTS - 1] {
            let start = (slot * SLOT_STRIDE) as usize;
            assert_eq!(
                to_words(&draw_headers[start..][..28]),
                [0, 1, 0, 0, 0, 0, 0]
            );
            assert_eq!(to_words(&dispatch_headers[start..][..16]), [0, 1, 1, 0]);
        }

        let assert_resets = |calls: &[Call], sb: &[ScratchBuffer; 3], slots: i32| {
            let size = (slots * SLOT_STRIDE) as usize;
            assert_eq!(uploads(calls, sb[1].handle), [(0, &draw_headers[..size])]);
            assert_eq!(
                uploads(calls, sb[2].handle),
                [(0, &dispatch_headers[..size])]
            );
            assert_eq!(drawn_slots(calls), [0]);
        };
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &[(5, 2)]);
        assert_resets(&calls, &mesh_draw.sb, HEADER_SLOTS);

        for slot in 1..MAX_BATCH_DRAWS {
            let calls = draw(&mut mesh_draw, &renderer, &mesh, &[(5, 2)]);
            assert!(
                !calls
                    .iter()
                    .any(|call| matches!(call, Call::SetBufferData(..)))
            );
            assert_eq!(drawn_slots(&calls), [slot]);
        }

        // Those of indirect draws are left alone from then on.
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &[(5, 2)]);
        assert_resets(&calls, &mesh_draw.sb, MAX_BATCH_DRAWS);
    }

    #[test]
    fn clean_headers_are_only_put_together_once() {
        for (headers, again, header) in [
            (clean_draw_headers(), clean_draw_headers(), &DRAW_HEADER[..]),
            (
                clean_dispatch_headers(),
                clean_dispatch_headers(),
                &DISPATCH_HEADER[..],
            ),
        ] {
            assert!(std::ptr::eq(headers, again));
            assert_eq!(headers.len(), HEADER_BYTES as usize);
            assert_eq!(headers.len(), 96 * 256);
            for slot in headers.chunks(SLOT_STRIDE as usize) {
                let words: Vec<u32> = to_words(slot).into_iter().map(|w| w as u32).collect();
                assert_eq!(words[..header.len()], *header);
                assert!(words[header.len()..].iter().all(|&word| word == 0));
            }
        }
    }

    #[test]
    fn single_draw_gets_all_scratch_memory() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(true);
        let first_calls = draw(&mut mesh_draw, &renderer, &mesh, &[(5, 2)]);
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &[(5, 2)]);

        let [sb0, sb1, sb2] = [0, 1, 2].map(|sb| mesh_draw.sb[sb].handle);
        let [size0, size1, size2] = mesh_draw.capacities();
        assert_eq!([size0, size1, size2], DEDICATED_SB_BYTES);
        let infos = mesh_draw.vertex_infos.buffer;
        let full_wgs = size0 / FULL_WORKGROUP_BYTES;
        let [max_out_verts, max_out_indices] = [64, 378].map(|count| full_wgs * count);

        let info_uploads = uploads(&first_calls, infos);
        assert_eq!(info_uploads.len(), 2);
        assert_eq!(info_uploads[1].0, 0);
        assert_eq!(
            to_words(info_uploads[1].1),
            [
                5,
                2,
                max_out_verts,
                64,
                MAX_DISPATCH_WORKGROUPS,
                HEADER_BYTES / 4,
                HEADER_BYTES / 4,
                max_out_indices,
            ]
        );

        // The second draw uses the second headers.
        assert_eq!(
            calls,
            [
                Call::SetUniformBuffers(vec![assign(1, infos, 0, VERTEX_INFO_BYTES, false)]),
                Call::SetStorageBuffers(vec![
                    assign(0, sb0, 0, size0, true),
                    assign(1, sb1, SLOT_STRIDE, HEADER_BYTES + size1, true),
                    assign(2, sb2, SLOT_STRIDE, HEADER_BYTES + size2, true),
                ]),
                Call::SetProgram("task"),
                Call::Dispatch(2, 1, 1),
                Call::SetProgram("mesh"),
                Call::DispatchIndirect(BufferRange::new(sb2, SLOT_STRIDE, 16)),
                Call::SetProgram("passthrough"),
                Call::SetTopology(PrimitiveTopology::Triangles),
                Call::SetStorageBuffers(vec![assign(0, sb0, 0, size0, false)]),
                Call::SetIndexBuffer(
                    BufferRange::new(sb0, max_out_verts * 32, max_out_indices * 4),
                    IndexType::UInt
                ),
                Call::DrawIndexedIndirect(BufferRange::new(sb1, SLOT_STRIDE, 20)),
            ]
        );
    }

    #[test]
    fn batched_draws_write_disjoint_memory() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let draws = [(0, 4), (4, 2), (6, 3)];
        let calls = draw(&mut mesh_draw, &renderer, &mesh_program(true), &draws);

        // The task and mesh shaders are batches of their own.
        assert_eq!(
            steps(&calls),
            [
                "begin",
                "task",
                "dispatch",
                "dispatch",
                "dispatch",
                "end",
                "begin",
                "mesh",
                "dispatch indirect",
                "dispatch indirect",
                "dispatch indirect",
                "end",
                "passthrough",
                "draw",
                "draw",
                "draw",
            ]
        );
        assert_eq!(drawn_slots(&calls), [0, 1, 2]);

        let infos = uploaded_infos(&calls, &mesh_draw);
        assert_eq!(infos.len(), 3);

        let memory = used_memory(&calls, true, &infos, &mesh_draw.sb);
        // Both shaders of a draw have the same buffers.
        assert_eq!(memory.tasks, [draws, draws].concat());
        for ranges in &memory.written {
            assert_eq!(ranges.len(), 6);
            assert_eq!(ranges[..3], ranges[3..]);
        }
        assert_disjoint([0, 1, 2].map(|sb| &memory.written[sb][..3]), &mesh_draw.sb);
        // The indices follow the vertices of the same draw.
        assert_eq!(memory.indices.len(), 3);
        for (indices, output) in memory.indices.iter().zip(&memory.written[0]) {
            assert!(output.0 < indices.0 && indices.0 < indices.1 && indices.1 <= output.1);
        }
    }

    #[test]
    fn full_batches_run_in_one_render_pass() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(false);
        let draws: Vec<(i32, i32)> = (0..MAX_BATCH_DRAWS).map(|n| (n, 1 + n % 3)).collect();
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &draws);
        assert_eq!(count(&calls, &Call::BeginBatch), 1);
        assert_eq!(count(&calls, &Call::EndBatch), 1);
        assert_eq!(count(&calls, &Call::SetProgram("mesh")), 1);
        assert_eq!(count(&calls, &Call::SetProgram("passthrough")), 1);
        assert_eq!(
            drawn_slots(&calls),
            (0..MAX_BATCH_DRAWS).collect::<Vec<_>>()
        );

        let infos = uploaded_infos(&calls, &mesh_draw);
        assert_eq!(infos.len(), 64);
        let memory = used_memory(&calls, false, &infos, &mesh_draw.sb);
        assert_eq!(memory.tasks, draws);
        assert_disjoint([0, 1, 2].map(|sb| &memory.written[sb][..]), &mesh_draw.sb);
    }

    #[test]
    fn batches_are_split_where_they_run_out_of_room() {
        let passthrough = Call::SetProgram("passthrough");
        let renderer = RecordingRenderer::default();

        // Small draws run out of headers.
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(false);
        let draws: Vec<(i32, i32)> = (0..72).map(|first_task| (first_task, 1)).collect();
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &draws);
        assert_eq!(count(&calls, &Call::BeginBatch), 2);
        assert_eq!(count(&calls, &Call::EndBatch), 2);
        assert_eq!(count(&calls, &Call::Dispatch(1, 1, 1)), 72);
        assert_eq!(count(&calls, &passthrough), 2);
        assert_eq!(uploads(&calls, mesh_draw.sb[1].handle).len(), 2);
        let slots: Vec<i32> = (0..64).chain(0..8).collect();
        assert_eq!(drawn_slots(&calls), slots);

        // A draw that is left over needs no batch.
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &draws[..65]);
        assert_eq!(count(&calls, &Call::BeginBatch), 1);
        assert_eq!(count(&calls, &passthrough), 2);

        // The output of task shaders takes more room than there is for more than 4.
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(true);
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &draws[..6]);
        assert_eq!(count(&calls, &Call::BeginBatch), 4);
        assert_eq!(count(&calls, &passthrough), 2);
        assert_eq!(drawn_slots(&calls), [0, 1, 2, 3, 4, 5]);

        // Empty draws are left out.
        let mut mesh_draw = AmpereMeshDraw::new();
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &[(0, 0), (3, -1)]);
        assert_eq!(calls, []);
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &[(0, 0), (3, 1), (4, 0)]);
        assert_eq!(count(&calls, &Call::BeginBatch), 0);
        assert_eq!(drawn_slots(&calls), [0]);
    }

    #[test]
    fn buffers_that_only_the_gpu_uses_are_requested_in_vram() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(true);
        let commands = BufferRange::new(COMMANDS, 0, 8);
        draw(&mut mesh_draw, &renderer, &mesh, &[(0, 1)]);
        assert!(draw_indirect(
            &mut mesh_draw,
            &renderer,
            &mesh,
            commands,
            None
        ));

        for sb in &mesh_draw.sb {
            assert_eq!(renderer.access(sb.handle), BufferAccess::DEVICE_MEMORY);
        }
        assert_eq!(
            renderer.access(mesh_draw.control),
            BufferAccess::DEVICE_MEMORY
        );
        // The CPU updates these between draws.
        for buffer in [mesh_draw.vertex_infos.buffer, mesh_draw.prelude_parameters] {
            assert_eq!(renderer.access(buffer), BufferAccess::DEFAULT);
        }
    }

    #[test]
    fn dedicated_vram_is_taken_once_for_full_batches() {
        for memory_type in [
            SystemMemoryType::BackendManaged,
            SystemMemoryType::DedicatedMemory,
            SystemMemoryType::DedicatedMemorySlowStorage,
        ] {
            let renderer = RecordingRenderer::with_memory_type(memory_type);
            let mut mesh_draw = AmpereMeshDraw::new();
            // The first draw of a game may be small.
            draw(&mut mesh_draw, &renderer, &mesh_program(false), &[(0, 1)]);
            assert_eq!(mesh_draw.capacities(), DEDICATED_SB_BYTES);
            let buffers = [0, 1, 2].map(|sb| mesh_draw.sb[sb].handle);

            // As many as fit into a batch, and more than the largest buffer has room for.
            let mesh = mesh_program(true);
            draw(&mut mesh_draw, &renderer, &mesh, &[(0, 1); 4]);
            draw(
                &mut mesh_draw,
                &renderer,
                &mesh_program(false),
                &[(0, 20_000)],
            );
            assert_eq!([0, 1, 2].map(|sb| mesh_draw.sb[sb].handle), buffers);
        }
    }

    #[test]
    fn unified_memory_is_taken_as_needed() {
        let renderer = RecordingRenderer::with_memory_type(SystemMemoryType::UnifiedMemory);
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(true);
        draw(&mut mesh_draw, &renderer, &mesh, &[(0, 1)]);
        assert_eq!(mesh_draw.capacities(), INITIAL_SB_BYTES);

        draw(&mut mesh_draw, &renderer, &mesh, &[(0, 1); 2]);
        let [sb0, sb1, sb2] = INITIAL_SB_BYTES;
        assert_eq!(mesh_draw.capacities(), [2 * sb0, 2 * sb1, sb2]);
    }

    #[test]
    fn larger_scratch_buffers_start_with_clean_headers() {
        let renderer = RecordingRenderer::with_memory_type(SystemMemoryType::UnifiedMemory);
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(false);
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &[(0, 1)]);
        assert_eq!(drawn_slots(&calls), [0]);
        let small = mesh_draw.sb[0].handle;

        // As many as the largest buffer has room for.
        let tasks = max_draw_tasks(&mesh);
        let calls = draw(&mut mesh_draw, &renderer, &mesh, &[(0, tasks)]);
        let large = mesh_draw.sb[0].handle;
        assert!(calls.contains(&Call::DeleteBuffer(small)));
        assert!(calls.contains(&Call::CreateBuffer(large, MAX_SB_BYTES[0])));
        assert!(calls.contains(&Call::Dispatch(tasks, 1, 1)));
        assert_eq!(uploads(&calls, mesh_draw.sb[1].handle).len(), 1);
        assert_eq!(drawn_slots(&calls), [0]);
    }

    #[test]
    fn vertex_infos_are_reused_and_not_replaced_within_a_batch() {
        let renderer = RecordingRenderer::default();
        let mut cache = VertexInfoCache::new();
        let info = |first_task: i32| [first_task, 1, 2, 3, 4, 5, 6, 0];

        let mut in_use = 0;
        for n in 0..MAX_BATCH_DRAWS {
            let range = cache.get(&renderer, info(n), &mut in_use);
            assert_eq!(
                range,
                BufferRange::new(cache.buffer, n * VERTEX_INFO_STRIDE, VERTEX_INFO_BYTES)
            );
        }
        assert_eq!(in_use, u64::MAX);
        let calls = renderer.take();
        // The first upload clears the buffer.
        assert_eq!(uploads(&calls, cache.buffer).len(), 65);

        // The next batch finds the first one again.
        let mut in_use = 0;
        let range = cache.get(&renderer, info(0), &mut in_use);
        assert_eq!(range.offset, 0);
        assert_eq!(renderer.take(), []);

        // It is the oldest one, but in use.
        let range = cache.get(&renderer, info(100), &mut in_use);
        assert_eq!(range.offset, VERTEX_INFO_STRIDE);
        let calls = renderer.take();
        assert_eq!(calls.len(), 1);
        assert_eq!(to_words(uploads(&calls, cache.buffer)[0].1), info(100));

        // The one that was replaced needs a new place.
        let range = cache.get(&renderer, info(1), &mut in_use);
        assert_eq!(range.offset, 2 * VERTEX_INFO_STRIDE);
        assert_eq!(renderer.take().len(), 1);
    }

    #[test]
    fn scratch_memory_is_divided_by_need() {
        let slice = |offset, size| Slice { offset, size };
        let capacities = [1024, 512, 512];
        assert_eq!(
            divide_scratch(capacities, &[[256, 0, 0]]),
            [[slice(0, 1024), slice(0, 512), slice(0, 512)]]
        );
        // The rest is only shared if everyone gets an aligned part.
        assert_eq!(
            divide_scratch(capacities, &[[256, 0, 256], [512, 0, 0]]),
            [
                [slice(0, 256), slice(0, 256), slice(0, 256)],
                [slice(256, 512), slice(256, 256), slice(256, 0)],
            ]
        );
    }

    #[test]
    fn scratch_needs_cover_the_largest_output() {
        let aligned = |bytes: i32| (bytes as u32).next_multiple_of(256) as i32;
        let mut mesh = mesh_program(false);
        let bytes = aligned(3 * FULL_WORKGROUP_BYTES);
        assert_eq!(scratch_needs(&mesh, 3), [bytes, 0, 0]);
        assert_eq!(scratch_needs(&mesh, i32::MAX), [MAX_SB_BYTES[0], 0, 0]);

        // 126 triangles with 3 vertices of their own, of 8 words and an index each. Without
        // a number from the translator, it may be that many.
        for vertices in [378, 0] {
            mesh.mesh_as_compute.info.geometry_max_output_vertices = vertices;
            assert_eq!(scratch_needs(&mesh, 3), [aligned(3 * 378 * 36), 0, 0]);
        }

        // Vertices that no primitive uses take room as well.
        let points = AmpereMeshProgram {
            max_vertices: 256,
            max_primitives: 1,
            indices_per_prim: 1,
            record_words: 1,
            ..mesh
        };
        assert_eq!(scratch_needs(&points, 1), [aligned(256 * 4 + 4), 0, 0]);

        // Task shaders may launch any number of mesh workgroups.
        let mesh = mesh_program(true);
        assert_eq!(
            scratch_needs(&mesh, 3),
            [INITIAL_SB_BYTES[0], INITIAL_SB_BYTES[1], 3 * 64 * 4]
        );
        assert_eq!(scratch_needs(&mesh, i32::MAX), MAX_SB_BYTES);
    }

    #[test]
    fn thousands_of_full_meshlets_fit_into_the_largest_buffer() {
        for (record_words, max_meshlets) in [(8, 18_850), (16, 11_966), (32, 6_915)] {
            let mesh = AmpereMeshProgram {
                record_words,
                ..mesh_program(false)
            };
            assert_eq!(max_draw_tasks(&mesh), max_meshlets);

            for meshlets in [2_500, max_meshlets] {
                let [needed, ..] = scratch_needs(&mesh, meshlets);
                assert!(needed <= MAX_SB_BYTES[0]);
                let slices = [needed, 0, 0].map(|size| Slice { offset: 0, size });
                let limits = ScratchLimits::new(&mesh, &slices, meshlets);
                assert_eq!(limits.max_tasks, meshlets);
                assert!(limits.max_out_verts >= meshlets * 64);
                assert!(limits.max_out_indices >= meshlets * 126 * 3);
                let record_bytes = limits.max_out_verts * record_words as i32 * 4;
                assert!(record_bytes + limits.max_out_indices * 4 <= needed);
                assert!(!limits.may_overflow(&mesh, meshlets as u64));
            }
        }
    }

    #[test]
    fn split_draws_cover_all_tasks_once() {
        let split = |first, count, max| split_draw(first, count, max).collect::<Vec<_>>();
        assert_eq!(split(5, 10, 10), [(5, 10)]);
        assert_eq!(split(5, 11, 10), [(5, 10), (15, 1)]);
        assert_eq!(split(5, 30, 10), [(5, 10), (15, 10), (25, 10)]);
        assert_eq!(split(0, 2, 1), [(0, 1), (1, 1)]);
        assert_eq!(split(5, 0, 10), []);
        assert_eq!(split(5, -1, 10), []);

        // Tasks are numbered with a `u32`.
        assert_eq!(split(i32::MAX, 11, 10), [(i32::MAX, 10), (i32::MIN + 9, 1)]);
        let (count, tasks) = split_draw(0, i32::MAX, MAX_DISPATCH_WORKGROUPS)
            .fold((0, 0i64), |(count, tasks), draw| {
                (count + 1, tasks + i64::from(draw.1))
            });
        assert_eq!((count, tasks), (32_769, i64::from(i32::MAX)));
    }

    #[test]
    fn oversized_direct_draws_run_without_losing_meshlets() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(false);
        let calls = draw(
            &mut mesh_draw,
            &renderer,
            &mesh,
            &[(7, 40_000), (90_000, 1)],
        );

        let infos = uploaded_infos(&calls, &mesh_draw);
        let memory = used_memory(&calls, false, &infos, &mesh_draw.sb);
        // What is left of the first draw shares a batch with the second one.
        let tasks = [(7, 18_850), (18_857, 18_850), (37_707, 2_300), (90_000, 1)];
        assert_eq!(memory.tasks, tasks);
        for ((_, count), (max_verts, max_indices)) in tasks.into_iter().zip(&memory.outputs) {
            assert!(calls.contains(&Call::Dispatch(count, 1, 1)));
            // The slices of all meshlets fit.
            assert!(count * 64 <= *max_verts);
            assert!(count * 378 <= *max_indices);
        }
        // Each one is drawn before the next one takes its memory.
        assert_eq!(
            steps(&calls),
            [
                "mesh",
                "dispatch",
                "passthrough",
                "draw",
                "mesh",
                "dispatch",
                "passthrough",
                "draw",
                "begin",
                "mesh",
                "dispatch",
                "dispatch",
                "end",
                "passthrough",
                "draw",
                "draw",
            ]
        );
        assert_eq!(drawn_slots(&calls), [0, 1, 2, 3]);
    }

    #[test]
    fn dispatches_do_not_exceed_the_workgroup_limit() {
        // Neither of them runs out of memory before.
        let small_meshlets = AmpereMeshProgram {
            max_primitives: 2,
            record_words: 1,
            ..mesh_program(false)
        };
        for mesh in [mesh_program(true), small_meshlets] {
            assert_eq!(max_draw_tasks(&mesh), MAX_DISPATCH_WORKGROUPS);
            let renderer = RecordingRenderer::default();
            let mut mesh_draw = AmpereMeshDraw::new();
            let calls = draw(&mut mesh_draw, &renderer, &mesh, &[(3, 70_000)]);

            let dispatches: Vec<&Call> = calls
                .iter()
                .filter(|call| matches!(call, Call::Dispatch(..)))
                .collect();
            let expected = [Call::Dispatch(65_535, 1, 1), Call::Dispatch(4_465, 1, 1)];
            assert_eq!(dispatches, expected.iter().collect::<Vec<_>>());
            let infos = uploaded_infos(&calls, &mesh_draw);
            let mut ranges: Vec<(i32, i32)> = infos.values().map(|i| (i[0], i[1])).collect();
            ranges.sort_unstable();
            assert_eq!(ranges, [(3, 65_535), (65_538, 4_465)]);
            // Task shaders can't exceed it either.
            assert!(infos.values().all(|info| info[4] <= 65_535));
        }

        // Large payloads run out of memory before.
        let mesh = AmpereMeshProgram {
            payload_stride_words: 4096,
            ..mesh_program(true)
        };
        assert_eq!(max_draw_tasks(&mesh), 2048);
        let limits = |tasks| {
            let slices = MAX_SB_BYTES.map(|size| Slice { offset: 0, size });
            ScratchLimits::new(&mesh, &slices, tasks)
        };
        assert_eq!(limits(2048).max_tasks, 2048);
        assert_eq!(limits(2049).max_tasks, 2048);
    }

    #[test]
    fn draws_that_may_lose_output_are_noticed() {
        let slices = MAX_SB_BYTES.map(|size| Slice { offset: 0, size });
        let may_overflow = |mesh: &AmpereMeshProgram, tasks| {
            let limits = ScratchLimits::new(mesh, &slices, tasks);
            limits.may_overflow(mesh, expected_mesh_wgs(mesh, tasks))
        };
        // Each task is expected to launch up to 16 of the 18,850 mesh workgroups that fit.
        let mesh = mesh_program(true);
        assert!(!may_overflow(&mesh, 1_178));
        assert!(may_overflow(&mesh, 1_179));
        // Small ones run out of work entries instead.
        let small_meshlets = AmpereMeshProgram {
            max_primitives: 2,
            record_words: 1,
            ..mesh_program(true)
        };
        assert!(!may_overflow(&small_meshlets, 4_095));
        assert!(may_overflow(&small_meshlets, 4_096));
        // Direct draws without a task shader are split before.
        let mesh = mesh_program(false);
        assert!(!may_overflow(&mesh, max_draw_tasks(&mesh)));
        assert!(may_overflow(&mesh, max_draw_tasks(&mesh) + 1));
    }

    #[test]
    fn overflow_counts_of_all_headers_are_added() {
        let mut headers = clean_draw_headers().to_vec();
        assert_eq!(overflow_count(&headers), 0);
        for (slot, count) in [(0, 3u32), (1, u32::MAX), (HEADER_SLOTS - 1, 5)] {
            let start = (slot * SLOT_STRIDE + MESH_OVERFLOW_WORD * 4) as usize;
            headers[start..][..4].copy_from_slice(&count.to_le_bytes());
        }
        assert_eq!(overflow_count(&headers), u64::from(u32::MAX) + 8);
        assert_eq!(overflow_count(&headers[..SLOT_STRIDE as usize]), 3);
        assert_eq!(overflow_count(&[]), 0);
    }

    #[test]
    fn dispose_deletes_all_buffers() {
        let renderer = RecordingRenderer::default();
        let mut mesh_draw = AmpereMeshDraw::new();
        let mesh = mesh_program(true);
        let commands = BufferRange::new(COMMANDS, 0, 8);
        assert!(draw_indirect(
            &mut mesh_draw,
            &renderer,
            &mesh,
            commands,
            None
        ));
        mesh_draw.draw(
            &renderer,
            &mesh,
            &NamedProgram("passthrough"),
            &[(0, 1)],
            true,
        );
        mesh_draw.dispose(&renderer);
        assert!(mesh_draw.prelude.is_none());

        let mut created = HashSet::new();
        let mut deleted = HashSet::new();
        for call in renderer.take() {
            match call {
                Call::CreateBuffer(handle, _) => assert!(created.insert(handle)),
                Call::DeleteBuffer(handle) => assert!(deleted.insert(handle)),
                _ => {}
            }
        }
        assert_eq!(created.len(), 6);
        assert_eq!(created, deleted);

        // A draw after that starts over.
        assert!(draw_indirect(
            &mut mesh_draw,
            &renderer,
            &mesh,
            commands,
            None
        ));
        let calls = renderer.take();
        assert!(matches!(calls[0], Call::CreateProgram(_)));
        assert!(calls.iter().any(
            |call| matches!(call, Call::SetBufferData(handle, ..) if *handle == mesh_draw.prelude_parameters)
        ));
    }
}
