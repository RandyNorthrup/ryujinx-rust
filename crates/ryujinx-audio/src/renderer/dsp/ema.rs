// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! An exponential moving average, the smoothing primitive used by the dynamics
//! effects (limiter/compressor). Mirrors C#
//! `Renderer/Dsp/Effect/ExponentialMovingAverage`.

use super::math::madd;

/// A single-pole exponential moving average: each update moves the running mean
/// a fraction `alpha` of the way toward the new value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExponentialMovingAverage {
    mean: f32,
}

impl ExponentialMovingAverage {
    /// Creates an average seeded with `mean`.
    #[must_use]
    pub const fn new(mean: f32) -> Self {
        Self { mean }
    }

    /// The current running mean.
    #[must_use]
    pub const fn read(self) -> f32 {
        self.mean
    }

    /// Folds `value` into the average with smoothing `alpha` (1.0 = no
    /// smoothing, instantly tracks the value), returning the new mean. Mirrors
    /// C# `ExponentialMovingAverage.Update`.
    pub fn update(&mut self, value: f32, alpha: f32) -> f32 {
        self.mean = madd(alpha, value - self.mean, self.mean);
        self.mean
    }
}

#[cfg(test)]
mod tests {
    use super::ExponentialMovingAverage;

    #[test]
    fn alpha_one_tracks_instantly() {
        let mut ema = ExponentialMovingAverage::new(0.0);
        assert!((ema.update(5.0, 1.0) - 5.0).abs() < 1e-6);
        assert!((ema.read() - 5.0).abs() < 1e-6);
    }

    #[test]
    fn smaller_alpha_converges_gradually() {
        let mut ema = ExponentialMovingAverage::new(0.0);
        // Halfway each step toward 1.0: 0.5, 0.75, 0.875, ...
        assert!((ema.update(1.0, 0.5) - 0.5).abs() < 1e-6);
        assert!((ema.update(1.0, 0.5) - 0.75).abs() < 1e-6);
        assert!((ema.update(1.0, 0.5) - 0.875).abs() < 1e-6);
    }
}
