// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Decoded shader program and function representations.

use std::collections::{HashMap, HashSet};

use super::block::Block;
use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::feature_flags::FeatureFlags;

/// The type of a decoded shader function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum FunctionType {
    /// Normal user function.
    #[default]
    User,
    /// Function has been marked unused (all callers removed).
    Unused,
    /// Compiler-generated fragment shader interlock begin.
    BuiltInFsiBegin,
    /// Compiler-generated fragment shader interlock end.
    BuiltInFsiEnd,
}

/// A decoded shader function.
pub struct DecodedFunction {
    callers: HashSet<u64>,
    /// The function type.
    pub function_type: FunctionType,
    /// Numeric id assigned during compilation.
    pub id: i32,
    /// Entry address.
    pub address: u64,
    /// Basic blocks comprising this function (set once).
    pub blocks: Option<Vec<Block>>,
}

impl DecodedFunction {
    /// Creates a new decoded function at the given address.
    #[must_use]
    pub fn new(address: u64) -> Self {
        Self {
            callers: HashSet::new(),
            function_type: FunctionType::User,
            id: -1,
            address,
            blocks: None,
        }
    }

    /// Whether this function was compiler-generated (not user code).
    #[must_use]
    pub fn is_compiler_generated(&self) -> bool {
        self.function_type != FunctionType::User
    }

    /// Sets the basic blocks for this function.
    ///
    /// # Panics
    ///
    /// Panics if blocks have already been set.
    pub fn set_blocks(&mut self, blocks: Vec<Block>) {
        assert!(self.blocks.is_none(), "Blocks have already been set.");
        self.blocks = Some(blocks);
    }

    /// Registers a caller function by address.
    pub fn add_caller(&mut self, caller_address: u64) {
        self.callers.insert(caller_address);
    }

    /// Removes a caller. If no callers remain, marks the function unused.
    pub fn remove_caller(&mut self, caller_address: u64) {
        if self.callers.remove(&caller_address) && self.callers.is_empty() {
            self.function_type = FunctionType::Unused;
        }
    }
}

/// A fully decoded shader program (main function + subroutines).
pub struct DecodedProgram {
    /// Entry address of the main function. The function itself lives in
    /// `functions` alongside the subroutines, mirroring the C# decoder's
    /// dictionary (which the main function is part of) -- so id assignment in
    /// `emit_shader` enumerates the main function too.
    main_function_address: u64,
    /// All functions keyed by entry address, **including** the main function.
    functions: HashMap<u64, DecodedFunction>,
    /// Functions with assigned numeric ids (ordered by assignment).
    functions_with_id: Vec<u64>,
    /// Attribute usage information collected during decoding.
    pub attribute_usage: AttributeUsage,
    /// Feature flags discovered during decoding.
    pub used_features: FeatureFlags,
    /// Bitmask of clip distances written.
    pub clip_distances_written: u8,
    /// Size (in bytes) of constant buffer 1 data read.
    pub cb1_data_size: i32,
}

impl DecodedProgram {
    /// Creates a new decoded program. `functions` must contain the main
    /// function at `main_function_address`.
    #[must_use]
    pub const fn new(
        main_function_address: u64,
        functions: HashMap<u64, DecodedFunction>,
        attribute_usage: AttributeUsage,
        used_features: FeatureFlags,
        clip_distances_written: u8,
        cb1_data_size: i32,
    ) -> Self {
        Self {
            main_function_address,
            functions,
            functions_with_id: Vec::new(),
            attribute_usage,
            used_features,
            clip_distances_written,
            cb1_data_size,
        }
    }

    /// Entry address of the main function.
    #[must_use]
    pub const fn main_function_address(&self) -> u64 {
        self.main_function_address
    }

    /// The main entry-point function.
    ///
    /// # Panics
    ///
    /// Panics if the main function is missing from the program (the decoder
    /// always inserts it).
    #[must_use]
    pub fn main_function(&self) -> &DecodedFunction {
        self.functions
            .get(&self.main_function_address)
            .expect("main function present in the decoded program")
    }

    /// Number of functions that have been assigned an id.
    #[must_use]
    pub fn functions_with_id_count(&self) -> usize {
        self.functions_with_id.len()
    }

    /// Look up a function by its entry address.
    #[must_use]
    pub fn get_function_by_address(&self, address: u64) -> Option<&DecodedFunction> {
        self.functions.get(&address)
    }

    /// Look up a function by its entry address (mutable).
    pub fn get_function_by_address_mut(&mut self, address: u64) -> Option<&mut DecodedFunction> {
        self.functions.get_mut(&address)
    }

    /// Look up a function by its numeric id.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    #[must_use]
    pub fn get_function_by_id(&self, id: usize) -> &DecodedFunction {
        let addr = self.functions_with_id[id];
        self.functions
            .get(&addr)
            .expect("function id refers to missing address")
    }

    /// Assigns a numeric id to a function and records it.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn add_function_and_set_id(&mut self, address: u64) {
        let id = self.functions_with_id.len() as i32;
        if let Some(func) = self.functions.get_mut(&address) {
            func.id = id;
        }
        self.functions_with_id.push(address);
    }

    /// Iterates over all functions.
    pub fn functions(&self) -> impl Iterator<Item = &DecodedFunction> {
        self.functions.values()
    }

    /// Mutable iterator over all functions.
    pub fn functions_mut(&mut self) -> impl Iterator<Item = &mut DecodedFunction> {
        self.functions.values_mut()
    }
}
