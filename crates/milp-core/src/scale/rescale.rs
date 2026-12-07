//! Lossless inverse and forward rescaling maps between scaled integer coordinates and
//! [`raw::RawModel`].

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};

use milp_exact::{integer, number};

use crate::model::level;
use crate::scale::exact as scale_exact;
use crate::{domain, raw, scale};

/// Per-objective exact affine and sense rescaling metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectiveRescale {
    sense: raw::RawSense,
    sigma: number::Rational,
    constant: number::Rational,
}

impl ObjectiveRescale {
    /// Creates an objective rescaling descriptor.
    pub fn new(
        sense: raw::RawSense,
        sigma: number::Rational,
        constant: number::Rational,
    ) -> ObjectiveRescale {
        ObjectiveRescale {
            sense,
            sigma,
            constant,
        }
    }

    /// Returns the original optimization sense.
    pub const fn sense(&self) -> raw::RawSense {
        self.sense
    }

    /// Returns the positive rational scale factor applied to objective coefficients.
    pub const fn sigma(&self) -> &number::Rational {
        &self.sigma
    }

    /// Returns the constant offset in original sense and units.
    pub const fn constant(&self) -> &number::Rational {
        &self.constant
    }

    /// Maps a scaled minimized objective value (excluding constant) back to original units and sense.
    pub fn unscale(&self, scaled_value: &number::Rational) -> number::Rational {
        let ratio = scaled_value
            .checked_div(&self.sigma)
            .unwrap_or_else(number::Rational::zero);
        let oriented = match self.sense {
            raw::RawSense::Minimize => ratio,
            raw::RawSense::Maximize => ratio.negated(),
        };

        oriented + &self.constant
    }

    /// Maps an original objective value (including constant and sense) into scaled minimized space.
    pub fn scale(&self, original_value: &number::Rational) -> number::Rational {
        let without_const = original_value - &self.constant;
        let oriented = match self.sense {
            raw::RawSense::Minimize => without_const,
            raw::RawSense::Maximize => without_const.negated(),
        };

        oriented * &self.sigma
    }

    /// Computes the exact hold tolerance slack in unscaled original units for `rule` at
    /// `original_value` without integer flooring.
    ///
    /// Fails with [`scale::ScaleError::InvalidHoldRule`] if `rule` has a zero denominator or a
    /// negative absolute amount.
    pub fn rule_tolerance(
        rule: level::Rule,
        original_value: &number::Rational,
    ) -> Result<number::Rational, scale::ScaleError> {
        match rule {
            level::Rule::Exact => Ok(number::Rational::zero()),
            level::Rule::Absolute { amount } if amount >= 0 => Ok(number::Rational::from(amount)),
            level::Rule::AbsoluteRatio {
                numerator,
                denominator,
            } if numerator >= 0 && denominator > 0 => number::Rational::new(numerator, denominator)
                .map_err(|_| scale::ScaleError::InvalidHoldRule),
            level::Rule::Tolerance {
                numerator,
                denominator,
            } if denominator > 0 => {
                if numerator == 0 || original_value.is_zero() {
                    return Ok(number::Rational::zero());
                }
                let ratio = number::Rational::new(i128::from(numerator), i128::from(denominator))
                    .map_err(|_| scale::ScaleError::InvalidHoldRule)?;
                let abs_val = if original_value.is_negative() {
                    original_value.negated()
                } else {
                    original_value.clone()
                };

                Ok(abs_val * ratio)
            }
            _ => Err(scale::ScaleError::InvalidHoldRule),
        }
    }

    /// Applies `rule` in unscaled original objective space (`unscale` -> add tolerance for
    /// `Minimize` / subtract tolerance for `Maximize` -> `scale`) and returns the resulting
    /// upper limit in minimized internal coordinates.
    ///
    /// Fails with [`scale::ScaleError::ZeroObjectiveScale`] if `sigma <= 0` or
    /// [`scale::ScaleError::InvalidHoldRule`] if `rule` is invalid.
    pub fn hold_limit(
        &self,
        rule: level::Rule,
        scaled_value: &number::Rational,
    ) -> Result<number::Rational, scale::ScaleError> {
        if !self.sigma.is_positive() {
            return Err(scale::ScaleError::ZeroObjectiveScale);
        }
        let original = self.unscale(scaled_value);
        let tol = ObjectiveRescale::rule_tolerance(rule, &original)?;
        let original_limit = match self.sense {
            raw::RawSense::Minimize => original + tol,
            raw::RawSense::Maximize => original - tol,
        };

        Ok(self.scale(&original_limit))
    }
}

/// Lossless inverse mapping from scaled integer coordinates back to original [`raw::RawModel`]
/// units and optimization senses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rescale {
    column_scales: Vec<number::Rational>,
    objectives: Vec<ObjectiveRescale>,
}

impl Rescale {
    /// Constructs a [`Rescale`] map from per-column positive scales and per-objective descriptors.
    pub fn new(column_scales: Vec<number::Rational>, objectives: Vec<ObjectiveRescale>) -> Rescale {
        Rescale {
            column_scales,
            objectives,
        }
    }

    /// Returns the number of original columns covered by this rescale map.
    pub const fn num_original_columns(&self) -> usize {
        self.column_scales.len()
    }

    /// Returns the positive scaling factor `s_c` for each original column (`x_scaled = s_c * x_raw`).
    pub fn column_scales(&self) -> &[number::Rational] {
        &self.column_scales
    }

    /// Returns per-objective rescaling descriptors in priority order.
    pub fn objectives(&self) -> &[ObjectiveRescale] {
        &self.objectives
    }

    /// Returns `true` when all column scales are `1`, all objective scales are `1`, all constants
    /// are `0`, and all original senses are [`raw::RawSense::Minimize`].
    pub fn is_identity(&self) -> bool {
        self.is_unscaled_coefficients()
            && self
                .objectives
                .iter()
                .all(|obj| obj.sense == raw::RawSense::Minimize)
    }

    /// Returns `true` when all column scales are `1`, all objective scales are `1`, and all
    /// constants are `0` (regardless of original [`raw::RawSense`]).
    pub fn is_unscaled_coefficients(&self) -> bool {
        let one = number::Rational::one();
        self.column_scales.iter().all(|s| *s == one)
            && self
                .objectives
                .iter()
                .all(|obj| obj.sigma == one && obj.constant.is_zero())
    }

    /// Maps a scaled primal solution vector back into original [`raw::RawModel`] coordinates,
    /// ignoring any trailing synthetic columns.
    pub fn unscale_primal(
        &self,
        scaled: &[number::Rational],
    ) -> Result<Vec<number::Rational>, scale::ScaleError> {
        if scaled.len() < self.column_scales.len() {
            return Err(scale::ScaleError::ColumnCountMismatch {
                expected: self.column_scales.len(),
                actual: scaled.len(),
            });
        }

        self.column_scales
            .iter()
            .zip(scaled.iter())
            .enumerate()
            .map(|(col, (s, value))| {
                if s.as_ratio_i128() == Some((1, 1)) {
                    return Ok(value.clone());
                }
                value
                    .checked_div(s)
                    .ok_or(scale::ScaleError::ZeroScale { column: col })
            })
            .collect()
    }

    /// Maps an original-space primal vector into scaled original-column coordinates.
    pub fn scale_primal(
        &self,
        original: &[number::Rational],
    ) -> Result<Vec<number::Rational>, scale::ScaleError> {
        if original.len() != self.column_scales.len() {
            return Err(scale::ScaleError::ColumnCountMismatch {
                expected: self.column_scales.len(),
                actual: original.len(),
            });
        }

        Ok(self
            .column_scales
            .iter()
            .zip(original.iter())
            .map(|(s, value)| value * s)
            .collect())
    }

    /// Maps a scaled recession ray back into original [`raw::RawModel`] coordinates, dropping
    /// trailing synthetic columns.
    pub fn unscale_ray(
        &self,
        scaled_ray: &[number::Rational],
    ) -> Result<Vec<number::Rational>, scale::ScaleError> {
        self.unscale_primal(scaled_ray)
    }

    /// Maps a scaled recession ray into original [`raw::RawModel`] coordinates, clearing rational
    /// denominators by LCM and dividing by GCD into a coprime `i128` integer ray.
    pub fn unscale_integral_ray(
        &self,
        scaled_ray: &[number::Rational],
    ) -> Result<Vec<i128>, scale::ScaleError> {
        let unscaled = self.unscale_ray(scaled_ray)?;
        let mut lcm_den = BigInt::one();
        let mut rationals = Vec::with_capacity(unscaled.len());

        for val in unscaled {
            let big = val.to_big_rational();
            if !big.is_zero() {
                lcm_den = scale_exact::lcm_big(&lcm_den, big.denom());
            }
            rationals.push(big);
        }

        let mut scaled_nums = Vec::with_capacity(rationals.len());
        let mut g = BigInt::zero();
        for big in rationals {
            if big.is_zero() {
                scaled_nums.push(BigInt::zero());
                continue;
            }
            let factor = &lcm_den / big.denom();
            let num = big.numer() * factor;
            g = if g.is_zero() {
                num.abs()
            } else {
                integer::gcd_bigint(&g, &num)
            };
            scaled_nums.push(num);
        }

        if g.is_zero() {
            return Ok(vec![0; scaled_nums.len()]);
        }

        let mut out = Vec::with_capacity(scaled_nums.len());
        for (idx, num) in scaled_nums.into_iter().enumerate() {
            let reduced = num / &g;
            let entry = reduced
                .to_i128()
                .ok_or_else(|| scale::ScaleError::Unrepresentable {
                    what: "ray entry",
                    name: format!("col_{idx}"),
                    value: reduced.to_string(),
                })?;
            out.push(entry);
        }

        Ok(out)
    }

    /// Maps a scaled column bound pair `(lower, upper)` back to original variable units.
    pub fn unscale_column_bounds(
        &self,
        column: usize,
        lower: domain::Endpoint,
        upper: domain::Endpoint,
    ) -> Result<(Option<number::Rational>, Option<number::Rational>), scale::ScaleError> {
        let Some(s) = self.column_scales.get(column) else {
            return Err(scale::ScaleError::ColumnCountMismatch {
                expected: self.column_scales.len(),
                actual: column.saturating_add(1),
            });
        };
        let map_side =
            |endpoint: domain::Endpoint| -> Result<Option<number::Rational>, scale::ScaleError> {
                match endpoint {
                    domain::Endpoint::Free => Ok(None),
                    domain::Endpoint::Finite(bound) => number::Rational::from(bound)
                        .checked_div(s)
                        .map(Some)
                        .ok_or(scale::ScaleError::ZeroScale { column }),
                }
            };

        Ok((map_side(lower)?, map_side(upper)?))
    }

    /// Maps a scaled objective value at `objective_index` back to original units and sense.
    pub fn unscale_objective(
        &self,
        objective_index: usize,
        scaled_value: &number::Rational,
    ) -> Result<number::Rational, scale::ScaleError> {
        let Some(obj) = self.objectives.get(objective_index) else {
            return Err(scale::ScaleError::ObjectiveIndexOutOfRange {
                index: objective_index,
                count: self.objectives.len(),
            });
        };

        Ok(obj.unscale(scaled_value))
    }

    /// Maps an original objective value at `objective_index` into scaled minimized space.
    pub fn scale_objective(
        &self,
        objective_index: usize,
        original_value: &number::Rational,
    ) -> Result<number::Rational, scale::ScaleError> {
        let Some(obj) = self.objectives.get(objective_index) else {
            return Err(scale::ScaleError::ObjectiveIndexOutOfRange {
                index: objective_index,
                count: self.objectives.len(),
            });
        };

        Ok(obj.scale(original_value))
    }

    /// Maps a scaled minimized dual lower bound at `objective_index` back to the original sense
    /// (lower bound for `Minimize`, upper bound for `Maximize`).
    pub fn unscale_bound(
        &self,
        objective_index: usize,
        scaled_lower_bound: &number::Rational,
    ) -> Result<number::Rational, scale::ScaleError> {
        self.unscale_objective(objective_index, scaled_lower_bound)
    }

    /// Applies `rule` in unscaled original objective space at `objective_index` and returns the
    /// resulting upper limit in minimized internal coordinates.
    pub fn hold_limit(
        &self,
        objective_index: usize,
        rule: level::Rule,
        scaled_value: &number::Rational,
    ) -> Result<number::Rational, scale::ScaleError> {
        let Some(obj) = self.objectives.get(objective_index) else {
            return Err(scale::ScaleError::ObjectiveIndexOutOfRange {
                index: objective_index,
                count: self.objectives.len(),
            });
        };

        obj.hold_limit(rule, scaled_value)
    }
}
