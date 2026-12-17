// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Result of a single SPIR-V operation, pairing a type with a value ID.

use crate::translation::aggregate_type::AggregateType;
use spv_generator::Word;

/// The result of generating a single SPIR-V instruction.
#[derive(Debug, Clone, Copy)]
pub struct OperationResult {
    /// Aggregate type of the result.
    pub result_type: AggregateType,
    /// SPIR-V result ID (`None` for void operations).
    pub value: Option<Word>,
}

impl OperationResult {
    /// An invalid / void result.
    pub const INVALID: Self = Self {
        result_type: AggregateType::VOID,
        value: None,
    };

    /// Creates a new operation result.
    #[must_use]
    #[allow(dead_code)]
    pub const fn new(result_type: AggregateType, value: Word) -> Self {
        Self {
            result_type,
            value: Some(value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_has_no_value() {
        assert!(OperationResult::INVALID.value.is_none());
    }

    #[test]
    fn new_stores_type_and_value() {
        let r = OperationResult::new(AggregateType::FP32, 42);
        assert_eq!(r.result_type, AggregateType::FP32);
        assert_eq!(r.value, Some(42));
    }
}
