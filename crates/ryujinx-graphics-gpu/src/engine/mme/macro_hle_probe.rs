// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Recognizes draw and bind macros by what they do instead of by their hash.
//!
//! The code of the NVN macros changes between SDK versions, with different registers
//! or instruction order, while their purpose and parameters stay. To find out whether
//! an unknown macro is a variant of one that there is an implementation for, it is run
//! in a sandbox with a few sets of arguments, for each of which the draws have to be
//! exactly those that the implementation would perform. Anything else a macro does
//! rules it out, so a macro that is not understood keeps being executed as it is.

use std::collections::VecDeque;

use ryujinx_graphics_device::IDeviceState;

use super::macro_hle::{AmpereHleSink, bind_uniform_buffer_core};
use super::mme2_interpreter::execute_mme2_limited;
use super::{
    FifoWord, IMacroEE, MacroHleFunctionName, MacroInterpreter, Mme2SharedState, Mme2Target,
};

/// Number of instructions after which a macro is not one of those looked for.
const MAX_PROBE_STEPS: u32 = 1_000;
/// Number of code words that are looked at.
const MAX_PROBE_WORDS: usize = 3 * 128;

/// Registers of the 3D engine that draw macros write (byte offsets).
mod regs {
    pub const FIRST_ARRAY: i32 = 0xD74;
    pub const COUNT_ARRAY: i32 = 0xD78;
    pub const BASE_VERTEX: i32 = 0x1434;
    pub const BASE_INSTANCE: i32 = 0x1438;
    pub const DRAW_END: i32 = 0x1614;
    pub const DRAW_BEGIN: i32 = 0x1618;
    pub const FIRST_INDEX: i32 = 0x17DC;
    pub const COUNT_INDEX: i32 = 0x17E0;
    pub const UBO_OFFSET: i32 = 0x238C;
    pub const UBO_DATA: i32 = 0x2390;
    pub const UBO_DATA_LAST: i32 = 0x23CC;
    /// `MMEv1` macros combine the instance count with this, which is zero if nothing
    /// is to be drawn.
    pub const INSTANCE_MASK: i32 = 0xD1B * 4;
}

/// Bit of `DRAW_BEGIN` that increments the instance index.
const NEXT_INSTANCE: i32 = 1 << 26;

/// Constant buffer offset of the draw parameters: base vertex, base instance and draw
/// index. Shaders get them from the host instead.
const UBO_DRAW_PARAMETERS: i32 = 0x640;

/// Draw of a single instance.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Draw {
    begin: i32,
    indexed: bool,
    first: i32,
    count: i32,
    /// Values the macro wrote, if it did.
    base_vertex: Option<i32>,
    base_instance: Option<i32>,
    /// Draw parameters the macro wrote to the constant buffer.
    parameters: [Option<i32>; 3],
}

/// 3D engine that only keeps track of draws.
struct Sandbox {
    /// Values of all registers that were not written, except for the instance mask.
    background: i32,
    instance_mask: i32,
    written: Vec<(i32, i32)>,
    begin: Option<i32>,
    /// Whether the draw in progress is indexed, once its count is known.
    indexed: Option<bool>,
    draws: Vec<Draw>,
    parameters: [Option<i32>; 3],
    /// Whether nothing else was written.
    only_draws: bool,
}

impl Sandbox {
    const fn new(background: i32, instance_mask: i32) -> Self {
        Self {
            background,
            instance_mask,
            written: Vec::new(),
            begin: None,
            indexed: None,
            draws: Vec::new(),
            parameters: [None; 3],
            only_draws: true,
        }
    }

    /// The value last written to a register.
    fn last(&self, offset: i32) -> Option<i32> {
        let last = self.written.iter().rev().find(|write| write.0 == offset);
        last.map(|write| write.1)
    }

    fn end_draw(&mut self) {
        let (Some(begin), Some(indexed)) = (self.begin.take(), self.indexed.take()) else {
            self.only_draws = false;
            return;
        };
        let (first, count) = if indexed {
            (regs::FIRST_INDEX, regs::COUNT_INDEX)
        } else {
            (regs::FIRST_ARRAY, regs::COUNT_ARRAY)
        };
        let draw = Draw {
            begin,
            indexed,
            first: self.read(first),
            count: self.read(count),
            base_vertex: self.last(regs::BASE_VERTEX),
            base_instance: self.last(regs::BASE_INSTANCE),
            parameters: self.parameters,
        };
        self.draws.push(draw);
    }
}

impl IDeviceState for Sandbox {
    fn read(&self, offset: i32) -> i32 {
        self.last(offset)
            .unwrap_or(if offset == regs::INSTANCE_MASK {
                self.instance_mask
            } else {
                self.background
            })
    }

    fn write(&mut self, offset: i32, data: i32) {
        if !self.only_draws {
            return;
        }
        match offset {
            regs::DRAW_BEGIN => {
                self.only_draws &= self.begin.is_none();
                self.begin = Some(data);
                self.indexed = None;
            }
            regs::DRAW_END => self.end_draw(),
            regs::COUNT_ARRAY | regs::COUNT_INDEX => {
                self.only_draws &= self.begin.is_some() && self.indexed.is_none();
                self.indexed = Some(offset == regs::COUNT_INDEX);
            }
            regs::FIRST_ARRAY
            | regs::FIRST_INDEX
            | regs::BASE_VERTEX
            | regs::BASE_INSTANCE
            | regs::UBO_OFFSET => {}
            regs::UBO_DATA..=regs::UBO_DATA_LAST => {
                let destination = self.last(regs::UBO_OFFSET).unwrap_or(0);
                let index = usize::try_from((destination - UBO_DRAW_PARAMETERS) / 4);
                match index.ok().and_then(|index| self.parameters.get_mut(index)) {
                    Some(parameter) if destination >= UBO_DRAW_PARAMETERS => {
                        *parameter = Some(data);
                    }
                    _ => self.only_draws = false,
                }
                self.written
                    .push((regs::UBO_OFFSET, destination.wrapping_add(4)));
            }
            _ => self.only_draws = false,
        }
        self.written.push((offset, data));
    }
}

impl Mme2Target for Sandbox {}

/// Parameters of one draw, in the order of the indirect draw structures.
#[derive(Debug, Clone, Copy)]
struct Entry {
    count: i32,
    instances: i32,
    first: i32,
    base_vertex: i32,
    base_instance: i32,
}

impl Entry {
    /// Entry whose fields are all different, and different for each `seed`.
    const fn new(seed: i32, instances: i32) -> Self {
        Self {
            count: 0x33 + seed * 0x105,
            instances,
            first: 0x1204 + seed * 0x31,
            base_vertex: 0x2_4001 + seed * 0x47,
            base_instance: 0x509 + seed * 0x13,
        }
    }

    fn arguments(&self, kind: Kind) -> Vec<i32> {
        match kind {
            Kind::Arrays => vec![self.count, self.instances, self.first, self.base_instance],
            Kind::Elements => vec![
                self.count,
                self.instances,
                self.first,
                self.base_vertex,
                self.base_instance,
            ],
            Kind::Mesh => vec![self.count, self.first],
        }
    }

    /// Whether `draws` are what this entry is about.
    fn matches(&self, kind: Kind, topology: i32, draw_indices: &[i32], draws: &[Draw]) -> bool {
        let instances = if kind == Kind::Mesh {
            1
        } else {
            self.instances
        };
        draws.len() == instances as usize
            && draws.iter().enumerate().all(|(instance, draw)| {
                let begin = topology | if instance == 0 { 0 } else { NEXT_INSTANCE };
                let (base_vertex, base_instance, index_offset) = match kind {
                    Kind::Arrays => (None, Some(self.base_instance), self.first),
                    Kind::Elements => (
                        Some(self.base_vertex),
                        Some(self.base_instance),
                        self.base_vertex,
                    ),
                    Kind::Mesh => (None, None, self.first),
                };
                let [vertex_parameter, instance_parameter, index_parameter] = draw.parameters;
                draw.begin == begin
                    && draw.indexed == (kind == Kind::Elements)
                    && draw.first == self.first
                    && draw.count == self.count
                    && draw.base_vertex == base_vertex
                    && draw.base_instance == base_instance
                    && vertex_parameter.is_none_or(|value| value == index_offset)
                    && instance_parameter.is_none_or(|value| Some(value) == base_instance)
                    && index_parameter.is_none_or(|value| draw_indices.contains(&value))
            })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Arrays,
    Elements,
    /// `MMEv2` only.
    Mesh,
}

/// Code of a macro of either generation.
#[derive(Clone, Copy)]
struct Subject<'a> {
    code: &'a [i32],
    is_mme2: bool,
}

impl Subject<'_> {
    /// Runs the macro. `None` if it does not end or does something apart from writing
    /// registers.
    fn run<S: Mme2Target>(&self, mut state: S, arguments: &[i32]) -> Option<S> {
        let (&arg0, rest) = arguments.split_first()?;
        // No macro depends on where its arguments are.
        let mut fifo: VecDeque<FifoWord> = rest
            .iter()
            .map(|&argument| FifoWord::new(u64::MAX, argument))
            .collect();
        if !self.is_mme2 {
            let mut interpreter = MacroInterpreter::new();
            *interpreter.fifo_mut() = fifo;
            return interpreter
                .execute_limited(self.code, &mut state, arg0, MAX_PROBE_STEPS)
                .then_some(state);
        }

        const MARKER: u32 = 0x5EED_0000;
        let mut shared = Mme2SharedState::new();
        for (word, index) in shared.dram.iter_mut().zip(0..) {
            *word = MARKER + index;
        }
        let ended = execute_mme2_limited(
            self.code,
            0,
            arg0,
            &mut fifo,
            &mut shared,
            &mut state,
            None,
            None,
            MAX_PROBE_STEPS,
        );
        let is_untouched = shared
            .dram
            .iter()
            .zip(0..)
            .all(|(&word, index)| word == MARKER + index)
            && (shared.dram_addr, shared.mem_addr_hi, shared.mem_addr_lo) == (0, 0, 0)
            && shared.dma_read_fifo_count == 0;
        (ended && is_untouched).then_some(state)
    }

    /// Runs the macro and returns the draws, unless it does something else as well.
    fn draws(&self, background: i32, instance_mask: i32, arguments: &[i32]) -> Option<Sandbox> {
        self.run(Sandbox::new(background, instance_mask), arguments)
            .filter(|state| state.only_draws && state.begin.is_none())
    }

    /// Whether this draws a single entry, following the topology unless it is a mesh.
    fn is_draw(&self, kind: Kind) -> bool {
        [(4, 1), (5, 3), (14, 2), (0, 0), (1, 1)]
            .into_iter()
            .zip(0..)
            .all(|((topology, instances), seed)| {
                let entry = Entry::new(seed, instances);
                let mut arguments = entry.arguments(kind);
                let topology = if kind == Kind::Mesh {
                    0
                } else {
                    arguments.insert(0, topology);
                    topology
                };
                let matches = |instance_mask, entry: &Entry| {
                    self.draws(seed * 0x111, instance_mask, &arguments)
                        .is_some_and(|state| {
                            entry.matches(kind, topology, &[0], &state.draws)
                                && (state.draws.is_empty() || resets_bases(&state))
                        })
                };
                let nothing = Entry {
                    instances: 0,
                    ..entry
                };
                matches(-1, &entry) && (self.is_mme2 || matches(0, &nothing))
            })
    }

    /// Whether this draws non-indexed vertices, given the topology, the first vertex and
    /// the count.
    fn is_draw_arrays(&self) -> bool {
        [4, 0, 6].into_iter().zip(0..).all(|(topology, seed)| {
            let entry = Entry::new(seed, 1);
            self.draws(seed * 0x111, 0, &[topology, entry.first, entry.count])
                .is_some_and(|state| {
                    let [draw] = &state.draws[..] else {
                        return false;
                    };
                    let expected = Draw {
                        begin: topology,
                        indexed: false,
                        first: entry.first,
                        count: entry.count,
                        base_vertex: None,
                        base_instance: None,
                        parameters: [None; 3],
                    };
                    *draw == expected
                })
        })
    }

    /// Whether this draws several entries, limited by a draw count. The arguments are
    /// the first draw, the maximum draw count, the topology unless it is a mesh, the
    /// number of words between entries, the draw count, and the entries from the first
    /// draw on.
    fn is_multi_draw(&self, kind: Kind) -> bool {
        // (first draw, maximum draw count, words between, draw count)
        [
            (0, 1, 0, 1),
            (0, 3, 0, 3),
            (0, 3, 2, 2),
            (0, 4, 1, 9),
            (0, 2, 0, 0),
            (2, 5, 0, 4),
            (2, 5, 3, 7),
            (3, 5, 0, 2),
        ]
        .into_iter()
        .zip(0..)
        .all(
            |((first, max, padding, count), seed): ((i32, i32, i32, i32), i32)| {
                let topology = if kind == Kind::Mesh {
                    0
                } else {
                    4 + (seed & 1)
                };
                let entries: Vec<Entry> = (0..max - first)
                    .map(|index| Entry::new(seed * 8 + index, (seed + index + 1) % 3))
                    .collect();
                let mut arguments = vec![first, max];
                if kind != Kind::Mesh {
                    arguments.push(topology);
                }
                arguments.extend([padding, count]);
                for entry in &entries {
                    arguments.extend(entry.arguments(kind));
                    arguments.extend((0..padding).map(|word| 0x7700 + word));
                }

                let Some(state) = self.draws(seed * 0x111, -1, &arguments) else {
                    return false;
                };
                let mut draws = &state.draws[..];
                let drawn = (count.min(max) - first).max(0);
                entries.iter().zip(0..drawn).all(|(entry, index)| {
                    let instances = if kind == Kind::Mesh {
                        1
                    } else {
                        entry.instances
                    };
                    let Some((of_entry, rest)) = draws.split_at_checked(instances as usize) else {
                        return false;
                    };
                    draws = rest;
                    // The host starts to count at zero for each call.
                    entry.matches(kind, topology, &[index, first + index], of_entry)
                }) && draws.is_empty()
                    && (drawn == 0 || resets_bases(&state))
            },
        )
    }

    /// Whether this does what `bind_uniform_buffer_core` does.
    fn is_uniform_buffer_bind(&self) -> bool {
        (0..5).all(|stage| {
            let arguments = [
                stage,
                (stage * 5) % 14,
                0x1234_5600 + stage * 0x100,
                0x0040_00AB + stage * 0x1_1001,
            ];
            let [stage, slot, low, high] = arguments;
            let mut expected = Writes(Vec::new());
            bind_uniform_buffer_core(stage, slot, low, high, &mut expected);
            self.run(Writes(Vec::new()), &arguments)
                .is_some_and(|state| state.0 == expected.0)
        })
    }
}

/// Whether the base vertex and instance are zero afterwards, if they were written, which
/// is how implementations leave them.
fn resets_bases(state: &Sandbox) -> bool {
    [regs::BASE_VERTEX, regs::BASE_INSTANCE]
        .iter()
        .all(|&offset| matches!(state.last(offset), None | Some(0)))
}

/// Register writes of a macro.
struct Writes(Vec<(i32, i32)>);

impl IDeviceState for Writes {
    fn read(&self, _offset: i32) -> i32 {
        0
    }
    fn write(&mut self, offset: i32, data: i32) {
        self.0.push((offset, data));
    }
}

impl Mme2Target for Writes {}

impl AmpereHleSink for Writes {
    fn set_ub(&mut self, size: i32, addr_high: u32, addr_low: u32) {
        self.write(0x2380, size);
        self.write(0x2384, addr_high as i32);
        self.write(0x2388, addr_low as i32);
    }
    fn write_reg(&mut self, offset: i32, value: i32) {
        self.write(offset, value);
    }
}

/// Finds the implementation of the `MMEv1` macro that `code` starts with.
pub(super) fn probe_mme1(code: &[i32]) -> Option<MacroHleFunctionName> {
    let subject = Subject {
        code: &code[..code.len().min(MAX_PROBE_WORDS)],
        is_mme2: false,
    };
    if subject.is_draw(Kind::Arrays) {
        Some(MacroHleFunctionName::DrawArraysIndirect)
    } else if subject.is_draw(Kind::Elements) {
        Some(MacroHleFunctionName::DrawElementsIndirect)
    } else if subject.is_multi_draw(Kind::Arrays) {
        Some(MacroHleFunctionName::MultiDrawArraysIndirectCount)
    } else if subject.is_multi_draw(Kind::Elements) {
        Some(MacroHleFunctionName::MultiDrawElementsIndirectCount)
    } else if subject.is_draw_arrays() {
        Some(MacroHleFunctionName::DrawArrays)
    } else if subject.is_uniform_buffer_bind() {
        Some(MacroHleFunctionName::BindUniformBuffer)
    } else {
        None
    }
}

/// Finds the implementation of the `MMEv2` macro that `code` starts with.
pub(super) fn probe_mme2(code: &[i32]) -> Option<MacroHleFunctionName> {
    let subject = Subject {
        code: &code[..code.len().min(MAX_PROBE_WORDS)],
        is_mme2: true,
    };
    if subject.is_draw(Kind::Arrays) {
        Some(MacroHleFunctionName::AmpereDrawArraysIndirect)
    } else if subject.is_draw(Kind::Elements) {
        Some(MacroHleFunctionName::DrawElementsIndirect)
    } else if subject.is_draw(Kind::Mesh) {
        Some(MacroHleFunctionName::AmpereDrawMeshTasksIndirect)
    } else if subject.is_multi_draw(Kind::Elements) {
        Some(MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount)
    } else if subject.is_multi_draw(Kind::Mesh) {
        Some(MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount)
    } else if subject.is_draw_arrays() {
        Some(MacroHleFunctionName::AmpereDrawArrays)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::macro_compiled::tests::{
        NOP, R0, Random, bitfield_op, branch, exit, imm_op, method, random_macro, reg_op,
        sample_macros,
    };
    use super::super::macro_jit::tests::{encode, idle_inst};
    use super::super::mme2_interpreter::{Mme2Inst, alu_op, out_op, reg};
    use super::*;

    /// Sets the method address, or sends a register.
    const fn set_method(byte_off: i32) -> i32 {
        imm_op(1, 2, R0, R0, method(byte_off, 0))
    }
    const fn send(reg: u32) -> i32 {
        imm_op(1, 4, R0, reg, 0)
    }
    const fn fetch(reg: u32) -> i32 {
        imm_op(1, 0, reg, R0, 0)
    }
    const fn fetch_and_send(byte_off: i32) -> i32 {
        imm_op(1, 6, R0, R0, method(byte_off, 0))
    }
    /// `reg |= 1 << 26`, given that `R7` is one.
    const fn select_next_instance(reg: u32) -> i32 {
        bitfield_op(2, 1, reg, reg, 7, 0, 2, 26)
    }

    /// Branches to `target`, for the end of `code`.
    fn branch_to(code: &[i32], on_not_zero: bool, reg: u32, target: usize) -> i32 {
        branch(on_not_zero, false, reg, target as i32 - code.len() as i32)
    }

    /// `MMEv1` macro for one draw, whose parameters are the topology and `Entry`.
    fn draw_macro(indexed: bool) -> Vec<i32> {
        let (first, count) = if indexed {
            (regs::FIRST_INDEX, regs::COUNT_INDEX)
        } else {
            (regs::FIRST_ARRAY, regs::COUNT_ARRAY)
        };
        let mut code = vec![fetch(2), fetch(3), fetch_and_send(first)];
        if indexed {
            code.push(fetch_and_send(regs::BASE_VERTEX));
        }
        code.extend([
            fetch_and_send(regs::BASE_INSTANCE),
            imm_op(5, 1, 6, R0, regs::INSTANCE_MASK / 4),
            reg_op(10, 1, 3, 3, 6),
            imm_op(1, 1, 7, R0, 1),
        ]);
        let skip = code.len();
        code.extend([0, NOP]);
        let instance = code.len();
        code.extend([
            set_method(regs::DRAW_BEGIN),
            send(1),
            set_method(count),
            send(2),
            set_method(regs::DRAW_END),
            send(R0),
            imm_op(1, 1, 3, 3, -1),
        ]);
        code.push(branch_to(&code, true, 3, instance));
        code.push(select_next_instance(1));
        code[skip] = branch_to(&code[..skip], false, 3, code.len());
        if indexed {
            code.extend([set_method(regs::BASE_VERTEX), send(R0)]);
        }
        code.extend([set_method(regs::BASE_INSTANCE), exit(send(R0)), NOP, NOP]);
        code
    }

    /// `MMEv1` macro for non-indexed draws as counted by a buffer.
    fn multi_draw_macro() -> Vec<i32> {
        let (sub, sbb, and, and_not) = (2, 3, 10, 11);
        let mut code = vec![
            // R1 = first draw, R4 = maximum, R2 = topology, R3 = padding, R5 = count
            fetch(4),
            fetch(2),
            fetch(3),
            fetch(5),
            // R4 = min(R4, R5)
            reg_op(sub, 1, 6, 5, 4),
            reg_op(sbb, 1, 7, R0, R0),
            reg_op(and, 1, 6, 6, 7),
            reg_op(0, 1, 4, 4, 6),
            // R1 = max(R4 - R1, 0)
            reg_op(sub, 1, 1, 4, 1),
            reg_op(sbb, 1, 7, R0, R0),
            reg_op(and_not, 1, 1, 1, 7),
            imm_op(1, 1, 7, R0, 1),
        ];
        let skip = code.len();
        code.extend([0, NOP]);

        let entry = code.len();
        code.extend([
            fetch(4),
            fetch(5),
            fetch_and_send(regs::FIRST_ARRAY),
            fetch_and_send(regs::BASE_INSTANCE),
        ]);
        let no_instances = code.len();
        code.extend([0, imm_op(1, 1, 6, 2, 0)]);
        let instance = code.len();
        code.extend([
            set_method(regs::DRAW_BEGIN),
            send(6),
            set_method(regs::COUNT_ARRAY),
            send(4),
            set_method(regs::DRAW_END),
            send(R0),
            imm_op(1, 1, 5, 5, -1),
        ]);
        code.push(branch_to(&code, true, 5, instance));
        code.push(select_next_instance(6));
        code[no_instances] = branch_to(&code[..no_instances], false, 5, code.len());

        let no_padding = code.len();
        code.extend([0, imm_op(1, 1, 5, 3, 0)]);
        let padding = code.len();
        code.push(imm_op(1, 1, 5, 5, -1));
        code.push(branch_to(&code, true, 5, padding));
        code.push(fetch(6));
        code[no_padding] = branch_to(&code[..no_padding], false, 3, code.len());

        code.push(imm_op(1, 1, 1, 1, -1));
        code.push(branch_to(&code, true, 1, entry));
        code.push(NOP);
        code[skip] = branch_to(&code[..skip], false, 1, code.len());
        code.extend([set_method(regs::BASE_INSTANCE), exit(send(R0)), NOP, NOP]);
        code
    }

    #[test]
    fn mme1_draws_are_recognized() {
        for (code, name) in [
            (draw_macro(false), MacroHleFunctionName::DrawArraysIndirect),
            (draw_macro(true), MacroHleFunctionName::DrawElementsIndirect),
            (
                multi_draw_macro(),
                MacroHleFunctionName::MultiDrawArraysIndirectCount,
            ),
            (
                vec![
                    set_method(regs::DRAW_BEGIN),
                    send(1),
                    fetch_and_send(regs::FIRST_ARRAY),
                    fetch_and_send(regs::COUNT_ARRAY),
                    set_method(regs::DRAW_END),
                    exit(send(R0)),
                    NOP,
                ],
                MacroHleFunctionName::DrawArrays,
            ),
            (
                vec![
                    fetch(2),
                    fetch(3),
                    fetch(4),
                    imm_op(1, 2, R0, R0, method(0x2380, 1)),
                    bitfield_op(4, 4, R0, R0, 4, 12, 20, 0),
                    bitfield_op(4, 4, R0, R0, 4, 0, 8, 0),
                    send(3),
                    bitfield_op(3, 1, 1, R0, 1, 0, 3, 3),
                    imm_op(1, 2, R0, 1, method(0x2410, 0)),
                    imm_op(1, 1, 2, 2, 3),
                    bitfield_op(3, 1, 2, R0, 2, 0, 5, 4),
                    exit(imm_op(1, 4, R0, 2, 1)),
                    NOP,
                ],
                MacroHleFunctionName::BindUniformBuffer,
            ),
        ] {
            assert_eq!(probe_mme1(&code), Some(name));
        }
    }

    #[test]
    fn macros_that_differ_are_not_recognized() {
        let replace = |from: i32, to: i32| {
            let mut code = draw_macro(true);
            let index = code.iter().position(|&word| word == from).unwrap();
            code[index] = to;
            code
        };
        assert!(probe_mme1(&replace(NOP, NOP)).is_some());

        for (what, code) in [
            (
                "another instance bit",
                replace(
                    select_next_instance(1),
                    bitfield_op(2, 1, 1, 1, 7, 0, 2, 27),
                ),
            ),
            ("no instance bit", replace(select_next_instance(1), NOP)),
            (
                "ignores the instance mask",
                replace(reg_op(10, 1, 3, 3, 6), NOP),
            ),
            (
                "keeps the base instance",
                replace(exit(send(R0)), exit(send(2))),
            ),
            (
                "one argument less",
                replace(fetch_and_send(regs::BASE_VERTEX), NOP),
            ),
            (
                "sets something else",
                replace(send(R0), imm_op(1, 7, R0, R0, method(0x3400, 1))),
            ),
            (
                "count and instances are swapped",
                replace(fetch(2), reg_op(0, 0, 3, R0, R0)),
            ),
        ] {
            assert_eq!(probe_mme1(&code), None, "{what}");
        }

        for (name, code) in sample_macros() {
            let is_bind = name == "bind uniform buffer";
            assert!(is_bind || probe_mme1(&code).is_none(), "{name}");
        }
        let mut random = Random(0xBAD_CAFE);
        for _ in 0..2_000 {
            assert_eq!(probe_mme1(&random_macro(&mut random)), None);
        }
        assert_eq!(probe_mme1(&[]), None);
        assert_eq!(probe_mme1(&[0; 0x1000]), None);
    }

    fn inst(set: impl FnOnce(&mut Mme2Inst)) -> Mme2Inst {
        let mut inst = idle_inst();
        set(&mut inst);
        inst
    }

    fn alu(inst: &mut Mme2Inst, lane: usize, op: u8, dst: u8, src: [u8; 2]) {
        (inst.alu[lane].op, inst.alu[lane].dst, inst.alu[lane].src) = (op, dst, src);
    }

    /// Writes what `emit` selects to a register.
    fn out(inst: &mut Mme2Inst, lane: usize, byte_off: i32, emit: u8) {
        inst.imm[lane] = (byte_off / 4) as u16;
        inst.out[lane].mthd = out_op::IMM0 + lane as u8;
        inst.out[lane].emit = emit;
    }

    /// `MMEv2` macro for indexed or mesh draws as counted by a buffer.
    fn multi_draw_vliw(indexed: bool) -> Vec<i32> {
        const ZERO: u8 = reg::ZERO;
        let [first_draw, max, topology, padding, draws] = [0, 1, 2, 3, 4];
        let [count, instances, begin, tmp] = [5, 6, 7, 8];
        let load = |lanes: &[u8]| {
            inst(|i| {
                for (lane, &dst) in lanes.iter().enumerate() {
                    alu(i, lane, alu_op::ADD, dst, [reg::LOAD0 + lane as u8, ZERO]);
                }
            })
        };

        let mut code = vec![load(&[first_draw, max])];
        if indexed {
            code.push(load(&[topology]));
        }
        code.extend([
            load(&[padding, draws]),
            // max = min(draws, max)
            inst(|i| alu(i, 0, alu_op::SLTU, tmp, [draws, max])),
            inst(|i| {
                alu(i, 0, alu_op::ADD, max, [draws, ZERO]);
                // The first lane only runs if this is not zero.
                (i.pred_mode, i.pred) = (7, tmp);
            }),
            // draws = max(max - first_draw, 0)
            inst(|i| {
                alu(i, 0, alu_op::SLTU, tmp, [first_draw, max]);
                alu(i, 1, alu_op::SUB, draws, [max, first_draw]);
            }),
            inst(|i| alu(i, 0, alu_op::AND, draws, [draws, tmp])),
        ]);
        let skip = code.len();
        code.push(idle_inst());

        let entry = code.len();
        if indexed {
            code.extend([
                load(&[count, instances]),
                inst(|i| {
                    out(i, 0, regs::FIRST_INDEX, out_op::LOAD0);
                    out(i, 1, regs::BASE_VERTEX, out_op::LOAD1);
                }),
                inst(|i| {
                    out(i, 0, regs::BASE_INSTANCE, out_op::LOAD0);
                    alu(i, 1, alu_op::ADD, begin, [topology, ZERO]);
                }),
                inst(|i| {
                    alu(i, 0, alu_op::LOOP, ZERO, [instances, ZERO]);
                    i.imm[0] = 4;
                }),
                inst(|i| {
                    alu(i, 0, alu_op::ADD, ZERO, [begin, ZERO]);
                    alu(i, 1, alu_op::ADD, ZERO, [count, ZERO]);
                    out(i, 0, regs::DRAW_BEGIN, out_op::ALU0);
                    out(i, 1, regs::COUNT_INDEX, out_op::ALU1);
                }),
                inst(|i| out(i, 0, regs::DRAW_END, out_op::ALU0)),
                inst(|i| {
                    alu(i, 0, alu_op::MERGE, begin, [begin, reg::IMMPAIR]);
                    i.imm = [0x6840, 1];
                }),
            ]);
        } else {
            code.extend([
                inst(|i| out(i, 0, regs::DRAW_BEGIN, out_op::ALU0)),
                inst(|i| {
                    out(i, 0, regs::FIRST_ARRAY, out_op::LOAD1);
                    out(i, 1, regs::COUNT_ARRAY, out_op::LOAD0);
                }),
                inst(|i| out(i, 0, regs::DRAW_END, out_op::ALU0)),
            ]);
        }
        code.extend([
            inst(|i| {
                alu(i, 0, alu_op::LOOP, ZERO, [padding, ZERO]);
                i.imm[0] = 2;
            }),
            load(&[tmp]),
            inst(|i| {
                alu(i, 0, alu_op::SUB, draws, [draws, reg::IMM]);
                i.imm[0] = 1;
            }),
        ]);
        let distance = entry as i16 - code.len() as i16;
        code.push(inst(|i| {
            // Unless it is equal.
            alu(i, 0, alu_op::BEQ, ZERO, [draws, ZERO]);
            i.imm[0] = distance as u16 & 0x1FFF;
        }));

        code[skip] = inst(|i| {
            alu(i, 0, alu_op::BEQ, ZERO, [draws, ZERO]);
            i.imm[0] = 0x8000 | (code.len() - skip) as u16;
        });
        code.push(inst(|i| {
            i.end_next = true;
            if indexed {
                out(i, 0, regs::BASE_VERTEX, out_op::ALU0);
                out(i, 1, regs::BASE_INSTANCE, out_op::ALU1);
            }
        }));
        code.push(idle_inst());
        encode(&code)
    }

    #[test]
    fn mme2_multi_draws_are_recognized() {
        let elements = multi_draw_vliw(true);
        assert_eq!(
            probe_mme2(&elements),
            Some(MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount)
        );
        assert_eq!(
            probe_mme2(&multi_draw_vliw(false)),
            Some(MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount)
        );
        assert_eq!(probe_mme2(&[]), None);
        assert_eq!(probe_mme2(&[0; 0x1000]), None);
        assert_eq!(probe_mme1(&elements), None);
    }
}
