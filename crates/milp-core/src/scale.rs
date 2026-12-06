//! Exact rational scaling, free-side steering, large-RHS constant splitting, and lossless
//! rescaling over [`raw::RawModel`].
//!
//! Converts an unscaled base-10 [`raw::RawModel`] into fixed-width integer solver coordinates
//! (`|bound| <= 2^53`, `|coefficient| <= 2^46`) without floating-point rounding in exact mode:
//! - Clears column bound denominators on continuous variables via exact least common multiples,
//!   while rounding integer variable bounds strictly inward (detecting trivial infeasibility).
//! - Clears constraint and objective denominators via exact row/objective LCMs, reducing coprime
//!   rows and coupled continuous column/row factors over `[10, 2, 5, 3, 7]`.
//! - Steers unbounded column sides at `±2^53` ([`domain::BOUND_LIMIT`]), splits over-limit row
//!   sides with a fixed `2^28` constant column (`__const_split`), and normalizes open-activity
//!   inequalities into equalities via zero-cost slack/surplus columns.
//! - Provides a lossless [`Rescale`] inverse mapping solved primals, objective values, dual bounds,
//!   column bounds, and recession rays back into the original [`raw::RawModel`] coordinates and
//!   optimization senses.
//!
//! # References
//!
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use milp_exact::{decimal, number};

use crate::{domain, raw};

const CONST_SPLIT_MAG: i64 = 1_i64 << 28;
const SNAPPED_DROP_ORDER: i64 = -10;

/// How [`CompatPolicy`] treats MPS-style `LO 0` paired with a negative `UP` bound.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ZeroLowerNegUpper {
    /// Keep `[0, upper]` verbatim (trivially infeasible when `upper < 0`).
    Strict,
    /// Rewrite `(Some(0), Some(neg))` to `(None, Some(neg))` to match legacy benchmark conventions.
    FreeLower,
}

/// Compatibility rules applied under [`ScalePolicy::Compat`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompatPolicy {
    /// Treatment of `lower == 0` paired with `upper < 0`.
    pub zero_lower_neg_upper: ZeroLowerNegUpper,
}

impl CompatPolicy {
    /// Standard benchmark compatibility policy (`LO 0 + neg UP => free lower`).
    pub const fn standard() -> CompatPolicy {
        CompatPolicy {
            zero_lower_neg_upper: ZeroLowerNegUpper::FreeLower,
        }
    }
}

impl Default for CompatPolicy {
    fn default() -> CompatPolicy {
        CompatPolicy::standard()
    }
}

/// Checked positive significant-digit count (`1..=18`) for [`ScalePolicy::Snap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SnapDigits(u32);

impl SnapDigits {
    /// Minimum permitted digit count (`1`).
    pub const MIN: u32 = 1;
    /// Maximum permitted digit count (`18`).
    pub const MAX: u32 = 18;
    /// Default significant-digit count (`9`).
    pub const DEFAULT: SnapDigits = SnapDigits(9);

    /// Constructs a checked [`SnapDigits`] within `1..=18`.
    pub const fn new(digits: u32) -> Result<SnapDigits, ScaleError> {
        if digits < SnapDigits::MIN || digits > SnapDigits::MAX {
            return Err(ScaleError::InvalidSnapDigits { digits });
        }

        Ok(SnapDigits(digits))
    }

    /// Returns the raw significant-digit count.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for SnapDigits {
    fn default() -> SnapDigits {
        SnapDigits::DEFAULT
    }
}

/// Scaling mode applied by [`ExactScaler`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScalePolicy {
    /// Pure lossless exact scaling with strict bound preservation (default).
    #[default]
    Exact,
    /// Lossless exact scaling with opt-in benchmark compatibility adjustments.
    Compat(CompatPolicy),
    /// Opt-in row-relative decimal snapping prior to exact scaling.
    Snap,
}

/// Pure exact rational scaler over [`raw::RawModel`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExactScaler {
    policy: ScalePolicy,
    snap_digits: SnapDigits,
}

impl ExactScaler {
    /// Creates an [`ExactScaler`] configured with `policy`.
    pub const fn new(policy: ScalePolicy) -> ExactScaler {
        ExactScaler {
            policy,
            snap_digits: SnapDigits::DEFAULT,
        }
    }

    /// Creates a lossless [`ScalePolicy::Exact`] scaler.
    pub const fn exact() -> ExactScaler {
        ExactScaler::new(ScalePolicy::Exact)
    }

    /// Sets the significant-digit count used when `policy` is [`ScalePolicy::Snap`].
    #[must_use]
    pub const fn with_snap_digits(mut self, digits: SnapDigits) -> ExactScaler {
        self.snap_digits = digits;
        self
    }

    /// Returns the configured [`ScalePolicy`].
    pub const fn policy(&self) -> ScalePolicy {
        self.policy
    }

    /// Scales `model` into fixed-width integer coordinates and a lossless [`Rescale`] map.
    ///
    /// Checks `abort` periodically when provided, returning [`ScaleError::Aborted`] if set.
    pub fn scale(
        &self,
        model: &raw::RawModel,
        abort: Option<&AtomicBool>,
    ) -> Result<ScaledSpec, ScaleError> {
        check_abort(abort)?;
        model.validate()?;

        let snapped_owner;
        let working = match self.policy {
            ScalePolicy::Snap => {
                snapped_owner = snap_raw_model(model, self.snap_digits)?;
                &snapped_owner
            }
            ScalePolicy::Exact | ScalePolicy::Compat(_) => model,
        };

        let compat = match self.policy {
            ScalePolicy::Compat(policy) => policy,
            ScalePolicy::Exact | ScalePolicy::Snap => CompatPolicy {
                zero_lower_neg_upper: ZeroLowerNegUpper::Strict,
            },
        };

        let mut columns_state = scale_columns(working, compat, abort)?;
        let mut matrix_state = build_integer_matrix(working, &columns_state, abort)?;

        reduce_rows_and_objectives(&mut matrix_state, false);
        if matrix_exceeds_coeff_limit(&matrix_state) {
            run_coupled_column_scaling(&mut columns_state, &mut matrix_state, abort)?;
        }

        finalize_spec(working, columns_state, matrix_state)
    }
}

/// Semantic origin of a column in [`ScaledSpec`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColumnRole {
    /// Direct image of original column `index` in [`raw::RawModel`].
    Original(usize),
    /// Fixed constant column (`2^28`) introduced to split an over-limit row side.
    ConstSplit,
    /// Zero-cost continuous slack column (`>= 0`) normalizing an upper-bounded row to equality.
    Slack {
        /// Row index that introduced this slack column.
        row: usize,
    },
    /// Zero-cost continuous surplus column (`>= 0`) normalizing a lower-bounded row to equality.
    Surplus {
        /// Row index that introduced this surplus column.
        row: usize,
    },
}

/// One column in a [`ScaledSpec`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledColumn {
    /// Column name.
    pub name: String,
    /// Continuous or integer domain.
    pub kind: raw::RawVarKind,
    /// Finite steered box in `[-BOUND_LIMIT, BOUND_LIMIT]`.
    pub bounds: domain::Bounds,
    /// True lower bound finiteness (`Endpoint::Free` when unbounded below).
    pub lower_side: domain::Endpoint,
    /// True upper bound finiteness (`Endpoint::Free` when unbounded above).
    pub upper_side: domain::Endpoint,
    /// Provenance of this column.
    pub role: ColumnRole,
}

/// One linear constraint row in a [`ScaledSpec`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledRow {
    /// Row name.
    pub name: String,
    /// Non-zero `(column_index, coefficient)` terms.
    pub terms: Vec<(usize, domain::Coefficient)>,
    /// Exact integer activity range.
    pub range: domain::Range,
}

/// One minimized linear objective in a [`ScaledSpec`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledObjective {
    /// Objective name.
    pub name: String,
    /// Optimization direction in the original [`raw::RawModel`].
    pub original_sense: raw::RawSense,
    /// Non-zero `(column_index, cost)` terms in minimized orientation.
    pub terms: Vec<(usize, domain::Coefficient)>,
}

/// Pure scaled integer MILP specification decoupled from any LP engine crate.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledSpec {
    /// Model name.
    pub name: String,
    /// Scaled and steered columns (original columns followed by any synthetic columns).
    pub columns: Vec<ScaledColumn>,
    /// Scaled and normalized constraint rows.
    pub rows: Vec<ScaledRow>,
    /// Scaled objectives in priority order (all minimized).
    pub objectives: Vec<ScaledObjective>,
    /// Lossless inverse map back to the original [`raw::RawModel`] coordinates.
    pub rescale: Rescale,
}

impl ScaledSpec {
    /// Extracts the dense vector of steered [`domain::Bounds`] for all columns.
    pub fn bounds(&self) -> Vec<domain::Bounds> {
        self.columns.iter().map(|col| col.bounds).collect()
    }

    /// Extracts the dense vector of [`domain::Range`] values for all rows.
    pub fn ranges(&self) -> Vec<domain::Range> {
        self.rows.iter().map(|row| row.range).collect()
    }

    /// Returns the number of original columns before any synthetic split/slack columns.
    pub const fn num_original_columns(&self) -> usize {
        self.rescale.num_original_columns()
    }
}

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
    ) -> Result<Vec<number::Rational>, ScaleError> {
        if scaled.len() < self.column_scales.len() {
            return Err(ScaleError::ColumnCountMismatch {
                expected: self.column_scales.len(),
                actual: scaled.len(),
            });
        }

        self.column_scales
            .iter()
            .zip(scaled.iter())
            .enumerate()
            .map(|(col, (scale, value))| {
                if scale.as_ratio_i128() == Some((1, 1)) {
                    return Ok(value.clone());
                }
                value
                    .checked_div(scale)
                    .ok_or(ScaleError::ZeroScale { column: col })
            })
            .collect()
    }

    /// Maps an original-space primal vector into scaled original-column coordinates.
    pub fn scale_primal(
        &self,
        original: &[number::Rational],
    ) -> Result<Vec<number::Rational>, ScaleError> {
        if original.len() != self.column_scales.len() {
            return Err(ScaleError::ColumnCountMismatch {
                expected: self.column_scales.len(),
                actual: original.len(),
            });
        }

        Ok(self
            .column_scales
            .iter()
            .zip(original.iter())
            .map(|(scale, value)| value * scale)
            .collect())
    }

    /// Maps a scaled recession ray back into original [`raw::RawModel`] coordinates, dropping
    /// trailing synthetic columns.
    pub fn unscale_ray(
        &self,
        scaled_ray: &[number::Rational],
    ) -> Result<Vec<number::Rational>, ScaleError> {
        self.unscale_primal(scaled_ray)
    }

    /// Maps a scaled recession ray into original [`raw::RawModel`] coordinates, clearing rational
    /// denominators by LCM and dividing by GCD into a coprime `i128` integer ray.
    pub fn unscale_integral_ray(
        &self,
        scaled_ray: &[number::Rational],
    ) -> Result<Vec<i128>, ScaleError> {
        let unscaled = self.unscale_ray(scaled_ray)?;
        let mut lcm_den = BigInt::one();
        let mut rationals = Vec::with_capacity(unscaled.len());

        for val in unscaled {
            let big = val.to_big_rational();
            if !big.is_zero() {
                lcm_den = lcm_big(&lcm_den, big.denom());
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
                gcd_big(&g, &num)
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
                .ok_or_else(|| ScaleError::Unrepresentable {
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
    ) -> Result<(Option<number::Rational>, Option<number::Rational>), ScaleError> {
        let Some(scale) = self.column_scales.get(column) else {
            return Err(ScaleError::ColumnCountMismatch {
                expected: self.column_scales.len(),
                actual: column.saturating_add(1),
            });
        };
        let map_side =
            |endpoint: domain::Endpoint| -> Result<Option<number::Rational>, ScaleError> {
                match endpoint {
                    domain::Endpoint::Free => Ok(None),
                    domain::Endpoint::Finite(bound) => number::Rational::from(bound)
                        .checked_div(scale)
                        .map(Some)
                        .ok_or(ScaleError::ZeroScale { column }),
                }
            };

        Ok((map_side(lower)?, map_side(upper)?))
    }

    /// Maps a scaled objective value at `objective_index` back to original units and sense.
    pub fn unscale_objective(
        &self,
        objective_index: usize,
        scaled_value: &number::Rational,
    ) -> Result<number::Rational, ScaleError> {
        let Some(obj) = self.objectives.get(objective_index) else {
            return Err(ScaleError::ObjectiveIndexOutOfRange {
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
    ) -> Result<number::Rational, ScaleError> {
        let Some(obj) = self.objectives.get(objective_index) else {
            return Err(ScaleError::ObjectiveIndexOutOfRange {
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
    ) -> Result<number::Rational, ScaleError> {
        self.unscale_objective(objective_index, scaled_lower_bound)
    }
}

/// Errors returned by [`ExactScaler`] or [`Rescale`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ScaleError {
    /// Input [`raw::RawModel`] failed structural validation.
    #[error(transparent)]
    InvalidModel(#[from] raw::RawError),
    /// Caller-provided abort flag was triggered during scaling.
    #[error("scaling aborted")]
    Aborted,
    /// Column became empty after applying compatibility rules and inward integer rounding.
    #[error("column {column} is trivially infeasible (empty bounds)")]
    TriviallyInfeasible {
        /// Name of the empty column.
        column: String,
    },
    /// Decimal snapping significant-digit count lay outside `1..=18`.
    #[error("snap digits {digits} outside supported range 1..=18")]
    InvalidSnapDigits {
        /// Requested digit count.
        digits: u32,
    },
    /// Decimal shift or exponent adjustment overflowed supported precision.
    #[error("decimal shift overflow during scaling")]
    ShiftOverflow,
    /// A scaled coefficient, bound, or row side exceeded fixed-width solver limits.
    #[error("unrepresentable {what} on {name}: {value}")]
    Unrepresentable {
        /// Category of the overflowing element.
        what: &'static str,
        /// Column or row name.
        name: String,
        /// Exact value string.
        value: String,
    },
    /// Domain bound or coefficient construction failed.
    #[error(transparent)]
    Domain(#[from] domain::DomainError),
    /// Vector length did not match the number of original columns.
    #[error("expected at least {expected} columns, got {actual}")]
    ColumnCountMismatch {
        /// Required column count.
        expected: usize,
        /// Provided slice length.
        actual: usize,
    },
    /// Objective index lay outside `0..count`.
    #[error("objective index {index} out of range (count = {count})")]
    ObjectiveIndexOutOfRange {
        /// Requested objective index.
        index: usize,
        /// Available objective count.
        count: usize,
    },
    /// Internal zero column scale encountered during unscaling.
    #[error("column {column} had zero scale")]
    ZeroScale {
        /// Column index.
        column: usize,
    },
}

#[derive(Clone)]
struct ColumnScalingState {
    scales: Vec<BigInt>,
    lower: Vec<Option<BigInt>>,
    upper: Vec<Option<BigInt>>,
    kinds: Vec<raw::RawVarKind>,
    names: Vec<String>,
}

#[derive(Clone)]
enum RowShape {
    Equal(BigInt),
    AtLeast(BigInt),
    AtMost(BigInt),
    Between { lower: BigInt, upper: BigInt },
}

struct MatrixScalingState {
    row_terms: Vec<Vec<(usize, BigInt)>>,
    row_shapes: Vec<RowShape>,
    row_force_gcd: Vec<bool>,
    obj_terms: Vec<Vec<(usize, BigInt)>>,
    obj_mul: Vec<BigInt>,
    obj_div: Vec<BigInt>,
    obj_force_gcd: Vec<bool>,
    col_rows: Vec<Vec<usize>>,
    col_objs: Vec<Vec<usize>>,
}

fn check_abort(abort: Option<&AtomicBool>) -> Result<(), ScaleError> {
    if abort.is_some_and(|flag| flag.load(AtomicOrdering::Acquire)) {
        return Err(ScaleError::Aborted);
    }

    Ok(())
}

fn gcd_big(a: &BigInt, b: &BigInt) -> BigInt {
    let mut x = a.abs();
    let mut y = b.abs();
    while !y.is_zero() {
        let rem = x % &y;
        x = y;
        y = rem;
    }

    x
}

fn lcm_big(a: &BigInt, b: &BigInt) -> BigInt {
    if a.is_zero() || b.is_zero() {
        return BigInt::zero();
    }
    let g = gcd_big(a, b);
    (a / &g).abs() * b.abs()
}

fn div_mod_floor_big(a: &BigInt, b: &BigInt) -> (BigInt, BigInt) {
    let q = a / b;
    let r = a % b;
    if !r.is_zero() && (r.is_negative() != b.is_negative()) {
        (q - BigInt::one(), r + b)
    } else {
        (q, r)
    }
}

fn round_div_big(side: &BigInt, divisor: i64) -> BigInt {
    let div_big = BigInt::from(divisor);
    let half = BigInt::from(divisor / 2);
    if side.is_negative() {
        -(((-side) + &half) / &div_big)
    } else {
        (side + &half) / &div_big
    }
}

fn scale_columns(
    model: &raw::RawModel,
    compat: CompatPolicy,
    abort: Option<&AtomicBool>,
) -> Result<ColumnScalingState, ScaleError> {
    let num_cols = model.columns.len();
    let mut scales = Vec::with_capacity(num_cols);
    let mut lower = Vec::with_capacity(num_cols);
    let mut upper = Vec::with_capacity(num_cols);
    let mut kinds = Vec::with_capacity(num_cols);
    let mut names = Vec::with_capacity(num_cols);

    for (idx, col) in model.columns.iter().enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }

        let mut lo_dec = col.bounds.lower().cloned();
        let hi_dec = col.bounds.upper().cloned();
        if compat.zero_lower_neg_upper == ZeroLowerNegUpper::FreeLower
            && lo_dec.as_ref().is_some_and(decimal::Decimal::is_zero)
            && hi_dec.as_ref().is_some_and(decimal::Decimal::is_negative)
        {
            lo_dec = None;
        }

        let lo_rat = lo_dec.as_ref().map(number::Rational::from_decimal);
        let hi_rat = hi_dec.as_ref().map(number::Rational::from_decimal);

        let (col_scale, scaled_lo, scaled_hi) = match col.kind {
            raw::RawVarKind::Integer => {
                let lo = lo_rat.as_ref().map(number::Rational::ceil_bigint);
                let hi = hi_rat.as_ref().map(number::Rational::floor_bigint);
                (BigInt::one(), lo, hi)
            }
            raw::RawVarKind::Continuous => {
                let mut scale = BigInt::one();
                for side in [&lo_rat, &hi_rat].into_iter().flatten() {
                    let big = side.to_big_rational();
                    if !big.denom().is_one() {
                        scale = lcm_big(&scale, big.denom());
                    }
                }
                let scale_rat = BigRational::from_integer(scale.clone());
                let lo = lo_rat.map(|r| (r.into_big_rational() * &scale_rat).to_integer());
                let hi = hi_rat.map(|r| (r.into_big_rational() * &scale_rat).to_integer());
                (scale, lo, hi)
            }
        };

        if let (Some(lo), Some(hi)) = (&scaled_lo, &scaled_hi)
            && lo > hi
        {
            return Err(ScaleError::TriviallyInfeasible {
                column: col.name.clone(),
            });
        }

        scales.push(col_scale);
        lower.push(scaled_lo);
        upper.push(scaled_hi);
        kinds.push(col.kind);
        names.push(col.name.clone());
    }

    Ok(ColumnScalingState {
        scales,
        lower,
        upper,
        kinds,
        names,
    })
}

fn build_integer_matrix(
    model: &raw::RawModel,
    cols: &ColumnScalingState,
    abort: Option<&AtomicBool>,
) -> Result<MatrixScalingState, ScaleError> {
    let num_cols = model.columns.len();
    let num_rows = model.rows.len();
    let num_objs = model.objectives.len();

    let mut row_terms = Vec::with_capacity(num_rows);
    let mut row_shapes = Vec::with_capacity(num_rows);
    let mut row_force_gcd = Vec::with_capacity(num_rows);
    let mut col_rows = vec![Vec::new(); num_cols];

    for (r_idx, row) in model.rows.iter().enumerate() {
        if r_idx & 0x7F == 0 {
            check_abort(abort)?;
        }
        let mut lcm = BigInt::one();
        let mut rat_terms = Vec::with_capacity(row.terms.len());
        for (c, dec) in &row.terms {
            if dec.is_zero() {
                continue;
            }
            let Some(col_scale) = cols.scales.get(*c) else {
                continue;
            };
            let rat = number::Rational::from_decimal(dec).into_big_rational() / col_scale;
            if !rat.denom().is_one() {
                lcm = lcm_big(&lcm, rat.denom());
            }
            rat_terms.push((*c, rat));
        }
        let lo_rat = row
            .lower
            .as_ref()
            .map(|d| number::Rational::from_decimal(d).into_big_rational());
        let hi_rat = row
            .upper
            .as_ref()
            .map(|d| number::Rational::from_decimal(d).into_big_rational());
        for side in [&lo_rat, &hi_rat].into_iter().flatten() {
            if !side.denom().is_one() {
                lcm = lcm_big(&lcm, side.denom());
            }
        }

        let force_gcd = !lcm.is_one();
        let lcm_rat = BigRational::from_integer(lcm);
        let mut int_terms = Vec::with_capacity(rat_terms.len());
        for (c, rat) in rat_terms {
            let val = (rat * &lcm_rat).to_integer();
            if !val.is_zero() {
                int_terms.push((c, val));
                if let Some(list) = col_rows.get_mut(c) {
                    list.push(r_idx);
                }
            }
        }

        let lo_int = lo_rat.map(|r| (r * &lcm_rat).to_integer());
        let hi_int = hi_rat.map(|r| (r * &lcm_rat).to_integer());
        let shape = match (lo_int, hi_int) {
            (Some(lo), Some(hi)) if lo == hi => RowShape::Equal(lo),
            (Some(lo), Some(hi)) => RowShape::Between {
                lower: lo,
                upper: hi,
            },
            (Some(lo), None) => RowShape::AtLeast(lo),
            (None, Some(hi)) => RowShape::AtMost(hi),
            (None, None) => {
                return Err(ScaleError::InvalidModel(raw::RawError::InfiniteRow {
                    row: row.name.clone(),
                }));
            }
        };

        row_terms.push(int_terms);
        row_shapes.push(shape);
        row_force_gcd.push(force_gcd);
    }

    let mut obj_terms = Vec::with_capacity(num_objs);
    let mut obj_mul = Vec::with_capacity(num_objs);
    let mut obj_div = Vec::with_capacity(num_objs);
    let mut obj_force_gcd = Vec::with_capacity(num_objs);
    let mut col_objs = vec![Vec::new(); num_cols];

    for (o_idx, obj) in model.objectives.iter().enumerate() {
        check_abort(abort)?;
        let mut lcm = BigInt::one();
        let mut rat_terms = Vec::with_capacity(obj.terms.len());
        for (c, dec) in &obj.terms {
            if dec.is_zero() {
                continue;
            }
            let Some(col_scale) = cols.scales.get(*c) else {
                continue;
            };
            let mut rat = number::Rational::from_decimal(dec).into_big_rational() / col_scale;
            if obj.sense == raw::RawSense::Maximize {
                rat = -rat;
            }
            if !rat.denom().is_one() {
                lcm = lcm_big(&lcm, rat.denom());
            }
            rat_terms.push((*c, rat));
        }

        let force_gcd = !lcm.is_one();
        let lcm_rat = BigRational::from_integer(lcm.clone());
        let mut int_terms = Vec::with_capacity(rat_terms.len());
        for (c, rat) in rat_terms {
            let val = (rat * &lcm_rat).to_integer();
            if !val.is_zero() {
                int_terms.push((c, val));
                if let Some(list) = col_objs.get_mut(c) {
                    list.push(o_idx);
                }
            }
        }

        obj_terms.push(int_terms);
        obj_mul.push(lcm);
        obj_div.push(BigInt::one());
        obj_force_gcd.push(force_gcd);
    }

    Ok(MatrixScalingState {
        row_terms,
        row_shapes,
        row_force_gcd,
        obj_terms,
        obj_mul,
        obj_div,
        obj_force_gcd,
        col_rows,
        col_objs,
    })
}

fn reduce_rows_and_objectives(matrix: &mut MatrixScalingState, reduce_all: bool) {
    let coeff_big = BigInt::from(domain::COEFFICIENT_LIMIT);
    let one = BigInt::one();

    for ((terms, shape), force) in matrix
        .row_terms
        .iter_mut()
        .zip(&mut matrix.row_shapes)
        .zip(&matrix.row_force_gcd)
    {
        let mut g = BigInt::zero();
        let mut max_abs = BigInt::zero();
        for (_, v) in terms.iter() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av.clone();
            }
            if g != one {
                g = gcd_big(&g, &av);
            }
        }
        if !reduce_all && !*force && max_abs <= coeff_big {
            continue;
        }
        if g <= one {
            continue;
        }
        match shape {
            RowShape::Equal(v) | RowShape::AtLeast(v) | RowShape::AtMost(v) => {
                g = gcd_big(&g, v);
            }
            RowShape::Between { lower, upper } => {
                g = gcd_big(&g, lower);
                g = gcd_big(&g, upper);
            }
        }
        if g <= one {
            continue;
        }
        for (_, v) in terms.iter_mut() {
            *v /= &g;
        }
        match shape {
            RowShape::Equal(v) | RowShape::AtLeast(v) | RowShape::AtMost(v) => *v /= &g,
            RowShape::Between { lower, upper } => {
                *lower /= &g;
                *upper /= &g;
            }
        }
    }

    for (((terms, div), _mul), force) in matrix
        .obj_terms
        .iter_mut()
        .zip(&mut matrix.obj_div)
        .zip(&matrix.obj_mul)
        .zip(&matrix.obj_force_gcd)
    {
        let mut g = BigInt::zero();
        let mut max_abs = BigInt::zero();
        for (_, v) in terms.iter() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av.clone();
            }
            if g != one {
                g = gcd_big(&g, &av);
            }
        }
        if !reduce_all && !*force && max_abs <= coeff_big {
            continue;
        }
        if g <= one {
            continue;
        }
        for (_, v) in terms.iter_mut() {
            *v /= &g;
        }
        *div *= &g;
    }
}

fn matrix_exceeds_coeff_limit(matrix: &MatrixScalingState) -> bool {
    let coeff_big = BigInt::from(domain::COEFFICIENT_LIMIT);
    matrix
        .row_terms
        .iter()
        .chain(&matrix.obj_terms)
        .flat_map(|terms| terms.iter())
        .any(|(_, v)| v.abs() > coeff_big)
}

fn run_coupled_column_scaling(
    cols: &mut ColumnScalingState,
    matrix: &mut MatrixScalingState,
    abort: Option<&AtomicBool>,
) -> Result<(), ScaleError> {
    let num_cols = cols.scales.len();
    let coeff_big = BigInt::from(domain::COEFFICIENT_LIMIT);
    let bound_big = BigInt::from(domain::BOUND_LIMIT);

    // Pass 1: column GCD reduction on continuous columns exceeding COEFFICIENT_LIMIT.
    let mut col_gcds = vec![BigInt::zero(); num_cols];
    let mut col_max = vec![BigInt::zero(); num_cols];
    for terms in matrix.row_terms.iter().chain(&matrix.obj_terms) {
        for (c, val) in terms {
            let abs_v = val.abs();
            if let Some(g) = col_gcds.get_mut(*c) {
                *g = gcd_big(g, &abs_v);
            }
            if let Some(m) = col_max.get_mut(*c)
                && abs_v > *m
            {
                *m = abs_v;
            }
        }
    }

    let mut col_divs = vec![BigInt::one(); num_cols];
    for (c, (g, max_abs)) in col_gcds.iter().zip(&col_max).enumerate() {
        let is_cont = cols.kinds.get(c).is_some_and(|k| k.is_continuous());
        if !is_cont || *max_abs <= coeff_big || *g <= BigInt::one() {
            continue;
        }
        let need = (max_abs + &coeff_big - BigInt::one()) / &coeff_big;
        let max_b = col_max_bound(cols, c);
        let max_s = if max_b.is_zero() {
            g.clone()
        } else {
            &bound_big / &max_b
        };
        let mut cur = BigInt::one();
        let mut rem = g.clone();
        for factor in [10_u32, 2, 5, 3, 7] {
            let bf = BigInt::from(factor);
            while cur < need && (&rem % &bf).is_zero() && (&cur * &bf) <= max_s {
                cur *= &bf;
                rem /= &bf;
            }
        }
        let div = if cur >= need {
            cur
        } else if *g <= max_s {
            g.clone()
        } else {
            cur
        };
        if div > BigInt::one() {
            if let Some(slot) = col_divs.get_mut(c) {
                *slot = div.clone();
            }
            apply_col_scale(cols, c, &div);
        }
    }
    for terms in matrix.row_terms.iter_mut().chain(&mut matrix.obj_terms) {
        for (c, val) in terms {
            if let Some(d) = col_divs.get(*c)
                && *d > BigInt::one()
            {
                *val /= d;
            }
        }
    }

    // Pass 2: exact row and objective GCD reduction.
    reduce_rows_and_objectives(matrix, true);

    // Pass 3: coupled (row-multiply, col-divide) relaxation over [10, 2, 5].
    for _ in 0..32 {
        check_abort(abort)?;
        let mut offending_cols = BTreeSet::new();
        for terms in matrix.row_terms.iter().chain(&matrix.obj_terms) {
            for (c, val) in terms {
                if val.abs() > coeff_big && cols.kinds.get(*c).is_some_and(|k| k.is_continuous()) {
                    offending_cols.insert(*c);
                }
            }
        }
        if offending_cols.is_empty() {
            break;
        }

        let mut progress = false;
        for c in offending_cols {
            for base in [10_u32, 2, 5] {
                let d = BigInt::from(base);
                loop {
                    let max_abs_c = max_col_entry(matrix, c);
                    if max_abs_c <= coeff_big {
                        break;
                    }
                    let max_b = col_max_bound(cols, c);
                    if !max_b.is_zero() && (&max_b * &d) > bound_big {
                        break;
                    }
                    if let Some((row_plan, obj_plan)) =
                        plan_coupled_step(matrix, c, &d, &coeff_big, &bound_big)
                    {
                        apply_coupled_step(cols, matrix, c, &d, &row_plan, &obj_plan);
                        progress = true;
                    } else {
                        break;
                    }
                }
            }
        }

        if !progress {
            break;
        }
        reduce_rows_and_objectives(matrix, true);
    }

    Ok(())
}

fn col_max_bound(cols: &ColumnScalingState, c: usize) -> BigInt {
    cols.lower
        .get(c)
        .and_then(Option::as_ref)
        .map(BigInt::abs)
        .into_iter()
        .chain(cols.upper.get(c).and_then(Option::as_ref).map(BigInt::abs))
        .max()
        .unwrap_or_else(BigInt::zero)
}

fn apply_col_scale(cols: &mut ColumnScalingState, c: usize, factor: &BigInt) {
    if let Some(scale) = cols.scales.get_mut(c) {
        *scale *= factor;
    }
    if let Some(Some(lo)) = cols.lower.get_mut(c) {
        *lo *= factor;
    }
    if let Some(Some(hi)) = cols.upper.get_mut(c) {
        *hi *= factor;
    }
}

fn max_col_entry(matrix: &MatrixScalingState, c: usize) -> BigInt {
    let row_max = matrix
        .col_rows
        .get(c)
        .into_iter()
        .flatten()
        .filter_map(|&r| {
            matrix
                .row_terms
                .get(r)?
                .iter()
                .find(|(col, _)| *col == c)
                .map(|(_, v)| v.abs())
        });
    let obj_max = matrix
        .col_objs
        .get(c)
        .into_iter()
        .flatten()
        .filter_map(|&o| {
            matrix
                .obj_terms
                .get(o)?
                .iter()
                .find(|(col, _)| *col == c)
                .map(|(_, v)| v.abs())
        });

    row_max.chain(obj_max).max().unwrap_or_else(BigInt::zero)
}

fn plan_coupled_step(
    matrix: &MatrixScalingState,
    c: usize,
    d: &BigInt,
    coeff_big: &BigInt,
    bound_big: &BigInt,
) -> Option<(Vec<(usize, BigInt)>, Vec<(usize, BigInt)>)> {
    let mut row_plan = Vec::new();
    for &r in matrix.col_rows.get(c)? {
        let terms = matrix.row_terms.get(r)?;
        let Some((_, v_c)) = terms.iter().find(|(col, _)| *col == c) else {
            continue;
        };
        let g = gcd_big(d, &v_c.abs());
        if g == *d {
            continue;
        }
        let r_mul = d / &g;
        let coeff_ok = terms.iter().all(|(col, v)| {
            if *col == c {
                (v.abs() * &r_mul) / d <= *coeff_big
            } else {
                v.abs() * &r_mul <= *coeff_big
            }
        });
        if !coeff_ok {
            return None;
        }
        let side_ok = match matrix.row_shapes.get(r)? {
            RowShape::Equal(v) | RowShape::AtLeast(v) | RowShape::AtMost(v) => {
                (v.abs() * &r_mul) <= *bound_big
            }
            RowShape::Between { lower, upper } => {
                (lower.abs() * &r_mul) <= *bound_big && (upper.abs() * &r_mul) <= *bound_big
            }
        };
        if !side_ok {
            return None;
        }
        row_plan.push((r, r_mul));
    }

    let mut obj_plan = Vec::new();
    for &o in matrix.col_objs.get(c)? {
        let terms = matrix.obj_terms.get(o)?;
        let Some((_, v_c)) = terms.iter().find(|(col, _)| *col == c) else {
            continue;
        };
        let g = gcd_big(d, &v_c.abs());
        if g == *d {
            continue;
        }
        let o_mul = d / &g;
        let coeff_ok = terms.iter().all(|(col, v)| {
            if *col == c {
                (v.abs() * &o_mul) / d <= *coeff_big
            } else {
                v.abs() * &o_mul <= *coeff_big
            }
        });
        if !coeff_ok {
            return None;
        }
        obj_plan.push((o, o_mul));
    }

    Some((row_plan, obj_plan))
}

fn apply_coupled_step(
    cols: &mut ColumnScalingState,
    matrix: &mut MatrixScalingState,
    c: usize,
    d: &BigInt,
    row_plan: &[(usize, BigInt)],
    obj_plan: &[(usize, BigInt)],
) {
    for (r, r_mul) in row_plan {
        if let Some(terms) = matrix.row_terms.get_mut(*r) {
            for (_, v) in terms {
                *v *= r_mul;
            }
        }
        if let Some(shape) = matrix.row_shapes.get_mut(*r) {
            match shape {
                RowShape::Equal(v) | RowShape::AtLeast(v) | RowShape::AtMost(v) => *v *= r_mul,
                RowShape::Between { lower, upper } => {
                    *lower *= r_mul;
                    *upper *= r_mul;
                }
            }
        }
    }
    for (o, o_mul) in obj_plan {
        if let Some(terms) = matrix.obj_terms.get_mut(*o) {
            for (_, v) in terms {
                *v *= o_mul;
            }
        }
        if let Some(mul) = matrix.obj_mul.get_mut(*o) {
            *mul *= o_mul;
        }
    }
    if let Some(rows_of_c) = matrix.col_rows.get(c) {
        for &r in rows_of_c {
            if let Some(terms) = matrix.row_terms.get_mut(r)
                && let Some((_, v)) = terms.iter_mut().find(|(col, _)| *col == c)
            {
                *v /= d;
            }
        }
    }
    if let Some(objs_of_c) = matrix.col_objs.get(c) {
        for &o in objs_of_c {
            if let Some(terms) = matrix.obj_terms.get_mut(o)
                && let Some((_, v)) = terms.iter_mut().find(|(col, _)| *col == c)
            {
                *v /= d;
            }
        }
    }
    apply_col_scale(cols, c, d);
}

fn big_within_i64(value: &BigInt, limit: i64) -> Option<i64> {
    value
        .to_i64()
        .filter(|v| v.unsigned_abs() <= limit.unsigned_abs())
}

fn finalize_spec(
    model: &raw::RawModel,
    cols: ColumnScalingState,
    matrix: MatrixScalingState,
) -> Result<ScaledSpec, ScaleError> {
    let mut columns = Vec::with_capacity(cols.names.len());
    for idx in 0..cols.names.len() {
        let name = cols.names.get(idx).cloned().unwrap_or_default();
        let kind = cols
            .kinds
            .get(idx)
            .copied()
            .unwrap_or(raw::RawVarKind::Continuous);
        let lo_big = cols.lower.get(idx).and_then(Option::as_ref);
        let hi_big = cols.upper.get(idx).and_then(Option::as_ref);
        let lower_side = match lo_big {
            None => domain::Endpoint::Free,
            Some(v) => {
                let bound = big_within_i64(v, domain::BOUND_LIMIT).ok_or_else(|| {
                    ScaleError::Unrepresentable {
                        what: "column bound",
                        name: name.clone(),
                        value: v.to_string(),
                    }
                })?;
                domain::Endpoint::Finite(bound)
            }
        };
        let upper_side = match hi_big {
            None => domain::Endpoint::Free,
            Some(v) => {
                let bound = big_within_i64(v, domain::BOUND_LIMIT).ok_or_else(|| {
                    ScaleError::Unrepresentable {
                        what: "column bound",
                        name: name.clone(),
                        value: v.to_string(),
                    }
                })?;
                domain::Endpoint::Finite(bound)
            }
        };
        let bounds = domain::Bounds::steered(lower_side, upper_side)?;
        columns.push(ScaledColumn {
            name,
            kind,
            bounds,
            lower_side,
            upper_side,
            role: ColumnRole::Original(idx),
        });
    }

    let mut scaled_row_terms: Vec<Vec<(usize, i64)>> = Vec::with_capacity(matrix.row_terms.len());
    for (r_idx, terms) in matrix.row_terms.iter().enumerate() {
        let row_name = model.rows.get(r_idx).map_or("", |r| r.name.as_str());
        let mut converted = Vec::with_capacity(terms.len());
        for (c, v) in terms {
            if v.is_zero() {
                continue;
            }
            let val = big_within_i64(v, domain::COEFFICIENT_LIMIT).ok_or_else(|| {
                ScaleError::Unrepresentable {
                    what: "coefficient",
                    name: row_name.to_owned(),
                    value: v.to_string(),
                }
            })?;
            converted.push((*c, val));
        }
        scaled_row_terms.push(converted);
    }

    let mut objectives = Vec::with_capacity(matrix.obj_terms.len());
    for (o_idx, terms) in matrix.obj_terms.iter().enumerate() {
        let raw_obj = model.objectives.get(o_idx);
        let obj_name = raw_obj.map_or_else(String::new, |o| o.name.clone());
        let sense = raw_obj.map_or(raw::RawSense::Minimize, |o| o.sense);
        let mut converted = Vec::with_capacity(terms.len());
        for (c, v) in terms {
            if v.is_zero() {
                continue;
            }
            let val = big_within_i64(v, domain::COEFFICIENT_LIMIT).ok_or_else(|| {
                ScaleError::Unrepresentable {
                    what: "cost",
                    name: obj_name.clone(),
                    value: v.to_string(),
                }
            })?;
            converted.push((*c, domain::Coefficient::new(val)?));
        }
        objectives.push(ScaledObjective {
            name: obj_name,
            original_sense: sense,
            terms: converted,
        });
    }

    let mut const_col: Option<usize> = None;
    let mut rows = Vec::with_capacity(scaled_row_terms.len());
    for (r_idx, (mut terms, shape)) in scaled_row_terms
        .into_iter()
        .zip(matrix.row_shapes)
        .enumerate()
    {
        let row_name = model
            .rows
            .get(r_idx)
            .map_or_else(String::new, |r| r.name.clone());
        let activity = compute_row_activity(&columns, &terms);
        let range = if row_needs_normalization(&shape, activity) {
            normalize_row(
                r_idx,
                &row_name,
                shape,
                &mut terms,
                &mut columns,
                &mut const_col,
            )?
        } else {
            shape_to_range(&row_name, shape)?
        };

        let checked_terms = terms
            .into_iter()
            .filter(|(_, v)| *v != 0)
            .map(|(c, v)| Ok((c, domain::Coefficient::new(v)?)))
            .collect::<Result<Vec<_>, ScaleError>>()?;

        rows.push(ScaledRow {
            name: row_name,
            terms: checked_terms,
            range,
        });
    }

    let column_scales = cols
        .scales
        .into_iter()
        .map(|s| number::Rational::from_big(BigRational::from_integer(s)))
        .collect();
    let obj_rescales = matrix
        .obj_mul
        .into_iter()
        .zip(matrix.obj_div)
        .zip(&model.objectives)
        .map(|((mul, div), raw_obj)| {
            let sigma = number::Rational::from_big(BigRational::new(mul, div));
            let constant = number::Rational::from_decimal(&raw_obj.constant);
            ObjectiveRescale::new(raw_obj.sense, sigma, constant)
        })
        .collect();

    Ok(ScaledSpec {
        name: model.name.clone(),
        columns,
        rows,
        objectives,
        rescale: Rescale::new(column_scales, obj_rescales),
    })
}

#[derive(Clone, Copy)]
struct RowActivity {
    lower: i128,
    upper: i128,
    steers_lower: bool,
    steers_upper: bool,
}

fn compute_row_activity(columns: &[ScaledColumn], terms: &[(usize, i64)]) -> Option<RowActivity> {
    let mut lower = 0_i128;
    let mut upper = 0_i128;
    let mut steers_lower = false;
    let mut steers_upper = false;
    for &(col, value) in terms {
        let column = columns.get(col)?;
        let at_lo = i128::from(value).checked_mul(i128::from(column.bounds.lower()))?;
        let at_hi = i128::from(value).checked_mul(i128::from(column.bounds.upper()))?;
        lower = lower.checked_add(at_lo.min(at_hi))?;
        upper = upper.checked_add(at_lo.max(at_hi))?;
        let (to_lo, to_hi) = if value < 0 {
            (column.upper_side.is_free(), column.lower_side.is_free())
        } else {
            (column.lower_side.is_free(), column.upper_side.is_free())
        };
        steers_lower |= to_lo;
        steers_upper |= to_hi;
    }

    Some(RowActivity {
        lower,
        upper,
        steers_lower,
        steers_upper,
    })
}

fn row_needs_normalization(shape: &RowShape, activity: Option<RowActivity>) -> bool {
    let Some(act) = activity else {
        return true;
    };
    let limit = i128::from(domain::BOUND_LIMIT);
    let to_steered_i64 = |v: &BigInt| -> Option<i64> { big_within_i64(v, domain::BOUND_LIMIT) };
    let (own_lo, own_hi) = match shape {
        RowShape::Equal(v) => {
            let Some(v) = to_steered_i64(v) else {
                return true;
            };
            (Some(v), Some(v))
        }
        RowShape::AtLeast(v) => {
            let Some(v) = to_steered_i64(v) else {
                return true;
            };
            (Some(v), None)
        }
        RowShape::AtMost(v) => {
            let Some(v) = to_steered_i64(v) else {
                return true;
            };
            (None, Some(v))
        }
        RowShape::Between { lower, upper } => {
            let (Some(lo), Some(hi)) = (to_steered_i64(lower), to_steered_i64(upper)) else {
                return true;
            };
            (Some(lo), Some(hi))
        }
    };

    let req_lo = own_lo.map_or(act.lower, i128::from);
    let req_hi = own_hi.map_or(act.upper, i128::from);
    let mut lower = req_lo.max(act.lower);
    let mut upper = req_hi.min(act.upper);
    if lower > upper && req_lo > act.upper && act.steers_upper {
        upper = lower;
    } else if lower > upper && req_hi < act.lower && act.steers_lower {
        lower = upper;
    }
    if lower > upper {
        return false;
    }

    let st_lo = act.steers_lower && own_lo.is_none_or(|own| i128::from(own) < act.lower);
    let st_hi = act.steers_upper && own_hi.is_none_or(|own| i128::from(own) > act.upper);
    let sat_lo = if st_lo {
        lower.clamp(-limit, limit)
    } else {
        lower
    };
    let sat_hi = if st_hi {
        upper.clamp(-limit, limit)
    } else {
        upper
    };

    sat_lo.abs() > limit || sat_hi.abs() > limit
}

fn ensure_const_col(
    columns: &mut Vec<ScaledColumn>,
    const_col: &mut Option<usize>,
) -> Result<usize, ScaleError> {
    if let Some(idx) = *const_col {
        return Ok(idx);
    }
    let idx = columns.len();
    columns.push(ScaledColumn {
        name: format!("__const_split_{idx}"),
        kind: raw::RawVarKind::Continuous,
        bounds: domain::Bounds::fixed(CONST_SPLIT_MAG)?,
        lower_side: domain::Endpoint::Finite(CONST_SPLIT_MAG),
        upper_side: domain::Endpoint::Finite(CONST_SPLIT_MAG),
        role: ColumnRole::ConstSplit,
    });
    *const_col = Some(idx);

    Ok(idx)
}

fn alloc_slack_col(
    columns: &mut Vec<ScaledColumn>,
    prefix: &str,
    row_idx: usize,
    role: ColumnRole,
) -> Result<usize, ScaleError> {
    let idx = columns.len();
    let lower_side = domain::Endpoint::Finite(0);
    let upper_side = domain::Endpoint::Free;
    columns.push(ScaledColumn {
        name: format!("{prefix}_{row_idx}"),
        kind: raw::RawVarKind::Continuous,
        bounds: domain::Bounds::steered(lower_side, upper_side)?,
        lower_side,
        upper_side,
        role,
    });

    Ok(idx)
}

fn split_side(row_name: &str, side: &BigInt) -> Result<(i64, i64), ScaleError> {
    let split_big = BigInt::from(CONST_SPLIT_MAG);
    let q = round_div_big(side, CONST_SPLIT_MAG);
    let q_i64 = big_within_i64(&q, domain::COEFFICIENT_LIMIT).ok_or_else(|| {
        ScaleError::Unrepresentable {
            what: "row side",
            name: row_name.to_owned(),
            value: side.to_string(),
        }
    })?;
    let rem = side - &q * &split_big;
    let rem_i64 =
        big_within_i64(&rem, domain::BOUND_LIMIT).ok_or_else(|| ScaleError::Unrepresentable {
            what: "row side",
            name: row_name.to_owned(),
            value: side.to_string(),
        })?;

    Ok((q_i64, rem_i64))
}

fn row_slack_scale(terms: &[(usize, i64)]) -> i64 {
    let mut min_mag: Option<u32> = None;
    for &(_, value) in terms {
        let abs = value.unsigned_abs();
        if abs == 0 {
            continue;
        }
        let mag = 63 - abs.leading_zeros();
        min_mag = Some(min_mag.map_or(mag, |m| m.min(mag)));
    }
    let shift = min_mag.unwrap_or(0).min(30);

    1_i64 << shift
}

fn normalize_row(
    r_idx: usize,
    row_name: &str,
    shape: RowShape,
    terms: &mut Vec<(usize, i64)>,
    columns: &mut Vec<ScaledColumn>,
    const_col: &mut Option<usize>,
) -> Result<domain::Range, ScaleError> {
    let bound_big = BigInt::from(domain::BOUND_LIMIT);
    let two_bound_big = &bound_big * 2;
    let split_big = BigInt::from(CONST_SPLIT_MAG);

    match shape {
        RowShape::Equal(side) => {
            let (q, rem) = split_side(row_name, &side)?;
            if q != 0 {
                let u_col = ensure_const_col(columns, const_col)?;
                terms.push((u_col, -q));
            }
            Ok(domain::Range::Equal(rem))
        }
        RowShape::Between { lower, upper } => {
            let span = &upper - &lower;
            if span > two_bound_big {
                return Err(ScaleError::Unrepresentable {
                    what: "row range",
                    name: row_name.to_owned(),
                    value: span.to_string(),
                });
            }
            let mid = (&lower + &upper) >> 1;
            let q = round_div_big(&mid, CONST_SPLIT_MAG);
            let q_i64 = big_within_i64(&q, domain::COEFFICIENT_LIMIT).ok_or_else(|| {
                ScaleError::Unrepresentable {
                    what: "row side",
                    name: row_name.to_owned(),
                    value: mid.to_string(),
                }
            })?;
            let shift = &q * &split_big;
            let new_lo = &lower - &shift;
            let new_hi = &upper - &shift;
            let lo_i64 = big_within_i64(&new_lo, domain::BOUND_LIMIT).ok_or_else(|| {
                ScaleError::Unrepresentable {
                    what: "row side",
                    name: row_name.to_owned(),
                    value: lower.to_string(),
                }
            })?;
            let hi_i64 = big_within_i64(&new_hi, domain::BOUND_LIMIT).ok_or_else(|| {
                ScaleError::Unrepresentable {
                    what: "row side",
                    name: row_name.to_owned(),
                    value: upper.to_string(),
                }
            })?;
            if q_i64 != 0 {
                let u_col = ensure_const_col(columns, const_col)?;
                terms.push((u_col, -q_i64));
            }

            Ok(domain::Range::between(lo_i64, hi_i64)?)
        }
        RowShape::AtMost(hi) => {
            let split = hi.abs() > bound_big;
            let rem = if split {
                let (q, rem) = split_side(row_name, &hi)?;
                if q != 0 {
                    let u_col = ensure_const_col(columns, const_col)?;
                    terms.push((u_col, -q));
                }
                rem
            } else {
                big_within_i64(&hi, domain::BOUND_LIMIT).ok_or_else(|| {
                    ScaleError::Unrepresentable {
                        what: "row side",
                        name: row_name.to_owned(),
                        value: hi.to_string(),
                    }
                })?
            };
            let slack_coeff = if split { 1 } else { row_slack_scale(terms) };
            let s_col =
                alloc_slack_col(columns, "__slack", r_idx, ColumnRole::Slack { row: r_idx })?;
            terms.push((s_col, slack_coeff));

            Ok(domain::Range::Equal(rem))
        }
        RowShape::AtLeast(lo) => {
            let split = lo.abs() > bound_big;
            let rem = if split {
                let (q, rem) = split_side(row_name, &lo)?;
                if q != 0 {
                    let u_col = ensure_const_col(columns, const_col)?;
                    terms.push((u_col, -q));
                }
                rem
            } else {
                big_within_i64(&lo, domain::BOUND_LIMIT).ok_or_else(|| {
                    ScaleError::Unrepresentable {
                        what: "row side",
                        name: row_name.to_owned(),
                        value: lo.to_string(),
                    }
                })?
            };
            let slack_coeff = if split { 1 } else { row_slack_scale(terms) };
            let s_col = alloc_slack_col(
                columns,
                "__surplus",
                r_idx,
                ColumnRole::Surplus { row: r_idx },
            )?;
            terms.push((s_col, -slack_coeff));

            Ok(domain::Range::Equal(rem))
        }
    }
}

fn shape_to_range(row_name: &str, shape: RowShape) -> Result<domain::Range, ScaleError> {
    let check = |v: &BigInt| {
        v.to_i64().ok_or_else(|| ScaleError::Unrepresentable {
            what: "row side",
            name: row_name.to_owned(),
            value: v.to_string(),
        })
    };

    match shape {
        RowShape::Equal(v) => Ok(domain::Range::Equal(check(&v)?)),
        RowShape::AtLeast(v) => Ok(domain::Range::AtLeast(check(&v)?)),
        RowShape::AtMost(v) => Ok(domain::Range::AtMost(check(&v)?)),
        RowShape::Between { lower, upper } => {
            Ok(domain::Range::between(check(&lower)?, check(&upper)?)?)
        }
    }
}

fn decimal_order(value: &decimal::Decimal) -> Option<i64> {
    if value.is_zero() {
        return None;
    }
    let digits = i64::try_from(value.mantissa().abs().to_string().len()).ok()?;

    Some(
        digits
            .saturating_sub(1)
            .saturating_add(i64::from(value.exponent())),
    )
}

fn round_on_quantum(
    value: &decimal::Decimal,
    quantum_exp: i64,
) -> Result<decimal::Decimal, ScaleError> {
    let places = quantum_exp.saturating_sub(i64::from(value.exponent()));
    if places <= 0 {
        return Ok(value.clone());
    }
    let length = value.mantissa().abs().to_string().len();
    let Some(places) = u32::try_from(places)
        .ok()
        .filter(|&p| usize::try_from(p).is_ok_and(|p| p <= length))
    else {
        return Ok(decimal::Decimal::integer(0));
    };
    let divisor = BigInt::from(10).pow(places);
    let (quotient, remainder) = div_mod_floor_big(&value.mantissa(), &divisor);
    let twice: BigInt = remainder * 2;
    let is_odd = !(&quotient % BigInt::from(2)).is_zero();
    let up = match twice.cmp(&divisor) {
        Ordering::Greater => true,
        Ordering::Equal => is_odd,
        Ordering::Less => false,
    };
    let multiple = if up { quotient + 1 } else { quotient };
    if multiple.is_zero() {
        return Ok(decimal::Decimal::integer(0));
    }

    decimal::Decimal::from_str(&format!("{multiple}e{quantum_exp}"))
        .map_err(|_| ScaleError::ShiftOverflow)
}

fn snap_own(value: &decimal::Decimal, digits: SnapDigits) -> Result<decimal::Decimal, ScaleError> {
    let Some(order) = decimal_order(value) else {
        return Ok(value.clone());
    };
    if order <= SNAPPED_DROP_ORDER {
        return Ok(decimal::Decimal::integer(0));
    }
    let length = value.mantissa().abs().to_string().len();
    let short = u32::try_from(length).is_ok_and(|len| len <= digits.get());
    if value.exponent() >= 0 || short {
        return Ok(value.clone());
    }
    let quantum = order
        .saturating_sub(i64::from(digits.get()))
        .saturating_add(1);

    round_on_quantum(value, quantum)
}

fn snap_with_quantum(
    value: &decimal::Decimal,
    quantum: Option<i64>,
    digits: SnapDigits,
) -> Result<decimal::Decimal, ScaleError> {
    let Some(q) = quantum else {
        return snap_own(value, digits);
    };
    let rounded = round_on_quantum(value, q)?;
    if rounded == *value {
        return snap_own(value, digits);
    }

    match decimal_order(&rounded) {
        Some(order) if order <= SNAPPED_DROP_ORDER => Ok(decimal::Decimal::integer(0)),
        _ => Ok(rounded),
    }
}

fn snap_raw_model(model: &raw::RawModel, digits: SnapDigits) -> Result<raw::RawModel, ScaleError> {
    let columns = model
        .columns
        .iter()
        .map(|col| {
            let lo = col
                .bounds
                .lower()
                .map(|v| snap_own(v, digits))
                .transpose()?;
            let hi = col
                .bounds
                .upper()
                .map(|v| snap_own(v, digits))
                .transpose()?;
            Ok(raw::RawColumn::new(
                col.name.clone(),
                col.kind,
                raw::RawBounds::new(lo, hi),
            ))
        })
        .collect::<Result<Vec<_>, ScaleError>>()?;

    let rows = model
        .rows
        .iter()
        .map(|row| {
            let max_order = row.terms.iter().filter_map(|(_, v)| decimal_order(v)).max();
            let quantum = max_order.map(|order| {
                order
                    .saturating_sub(i64::from(digits.get()))
                    .saturating_add(1)
            });
            let terms = row
                .terms
                .iter()
                .map(|(c, v)| Ok((*c, snap_with_quantum(v, quantum, digits)?)))
                .collect::<Result<Vec<_>, ScaleError>>()?
                .into_iter()
                .filter(|(_, v)| !v.is_zero())
                .collect();
            let lo = row
                .lower
                .as_ref()
                .map(|v| snap_with_quantum(v, quantum, digits))
                .transpose()?;
            let hi = row
                .upper
                .as_ref()
                .map(|v| snap_with_quantum(v, quantum, digits))
                .transpose()?;
            Ok(raw::RawRow::new(row.name.clone(), terms, lo, hi)?)
        })
        .collect::<Result<Vec<_>, ScaleError>>()?;

    let objectives = model
        .objectives
        .iter()
        .map(|obj| {
            let max_order = obj.terms.iter().filter_map(|(_, v)| decimal_order(v)).max();
            let quantum = max_order.map(|order| {
                order
                    .saturating_sub(i64::from(digits.get()))
                    .saturating_add(1)
            });
            let terms = obj
                .terms
                .iter()
                .map(|(c, v)| Ok((*c, snap_with_quantum(v, quantum, digits)?)))
                .collect::<Result<Vec<_>, ScaleError>>()?
                .into_iter()
                .filter(|(_, v)| !v.is_zero())
                .collect();
            let constant = snap_own(&obj.constant, digits)?;
            Ok(raw::RawObjective::new(
                obj.name.clone(),
                obj.sense,
                terms,
                constant,
            ))
        })
        .collect::<Result<Vec<_>, ScaleError>>()?;

    Ok(raw::RawModel::new(
        model.name.clone(),
        columns,
        rows,
        objectives,
    )?)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use proptest::prelude::*;

    use milp_exact::{decimal, number};

    use crate::{domain, raw, scale};

    fn dec(s: &str) -> decimal::Decimal {
        s.parse().unwrap()
    }

    #[test]
    fn fractional_rows_maximize_sense_and_column_scaling_round_trip() {
        let cols = vec![
            raw::RawColumn::new(
                "x",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec("0.25")), Some(dec("2.5"))),
            ),
            raw::RawColumn::new("y", raw::RawVarKind::Integer, raw::RawBounds::binary()),
        ];
        let rows = vec![raw::RawRow::at_most(
            "r0",
            vec![(0, dec("0.5")), (1, dec("1.5"))],
            dec("2.25"),
        )];
        let objs = vec![raw::RawObjective::new(
            "obj",
            raw::RawSense::Maximize,
            vec![(0, dec("3.5")), (1, dec("7"))],
            dec("1.25"),
        )];
        let model = raw::RawModel::new("frac_max", cols, rows, objs).unwrap();
        let spec = scale::ExactScaler::exact().scale(&model, None).unwrap();

        // Column 0 had bounds [0.25, 2.5] -> LCM denom = 4 -> x' = 4 * x in [1, 10].
        assert_eq!(spec.columns.first().unwrap().bounds.lower(), 1);
        assert_eq!(spec.columns.first().unwrap().bounds.upper(), 10);
        assert_eq!(
            spec.rescale.column_scales().first().unwrap(),
            &number::Rational::from(4)
        );

        // Verify original point x = 1.5, y = 1 round-trips through Rescale.
        let orig_x = vec![
            number::Rational::new(3, 2).unwrap(),
            number::Rational::one(),
        ];
        let scaled_x = spec.rescale.scale_primal(&orig_x).unwrap();
        assert_eq!(
            scaled_x,
            vec![number::Rational::from(6), number::Rational::one()]
        );
        assert_eq!(spec.rescale.unscale_primal(&scaled_x).unwrap(), orig_x);

        // Objective value at x = 1.5, y = 1: 3.5*1.5 + 7*1 + 1.25 = 5.25 + 7 + 1.25 = 13.5 = 27/2.
        let scaled_obj_val = spec
            .objectives
            .first()
            .unwrap()
            .terms
            .iter()
            .map(|(c, coeff)| scaled_x.get(*c).unwrap() * number::Rational::from(coeff.get()))
            .fold(number::Rational::zero(), |acc, t| acc + t);
        let recovered = spec.rescale.unscale_objective(0, &scaled_obj_val).unwrap();
        assert_eq!(recovered, number::Rational::new(27, 2).unwrap());
        assert_eq!(
            spec.rescale.scale_objective(0, &recovered).unwrap(),
            scaled_obj_val
        );
        assert_eq!(
            spec.rescale.unscale_bound(0, &scaled_obj_val).unwrap(),
            recovered
        );
    }

    #[test]
    fn inward_integer_rounding_and_trivial_infeasibility() {
        let cols_feasible = vec![raw::RawColumn::new(
            "z",
            raw::RawVarKind::Integer,
            raw::RawBounds::new(Some(dec("1.2")), Some(dec("3.8"))),
        )];
        let model_ok =
            raw::RawModel::new("round_ok", cols_feasible, Vec::new(), Vec::new()).unwrap();
        let spec_ok = scale::ExactScaler::exact().scale(&model_ok, None).unwrap();
        assert_eq!(spec_ok.columns.first().unwrap().bounds.lower(), 2);
        assert_eq!(spec_ok.columns.first().unwrap().bounds.upper(), 3);

        let cols_empty = vec![raw::RawColumn::new(
            "z",
            raw::RawVarKind::Integer,
            raw::RawBounds::new(Some(dec("1.2")), Some(dec("1.8"))),
        )];
        let model_empty =
            raw::RawModel::new("round_empty", cols_empty, Vec::new(), Vec::new()).unwrap();
        assert!(matches!(
            scale::ExactScaler::exact().scale(&model_empty, None),
            Err(scale::ScaleError::TriviallyInfeasible { ref column }) if column == "z"
        ));
    }

    #[test]
    fn free_side_steering_at_2_pow_53_and_const_split_at_2_pow_28() {
        // Free column x with RHS > 2^53: 10^8*x1 + 10^7*x2 >= 2*10^16 + 10^7.
        let cols = vec![
            raw::RawColumn::new("x1", raw::RawVarKind::Continuous, raw::RawBounds::free()),
            raw::RawColumn::new(
                "x2",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec("0")), Some(dec("300000000"))),
            ),
        ];
        let rows = vec![raw::RawRow::at_least(
            "big_rhs",
            vec![(0, dec("100000000")), (1, dec("10000000"))],
            dec("20000000010000000"),
        )];
        let model = raw::RawModel::new(
            "big",
            cols,
            rows,
            vec![raw::RawObjective::minimize("obj", vec![(0, dec("1"))])],
        )
        .unwrap();
        let spec = scale::ExactScaler::exact().scale(&model, None).unwrap();

        // Free x1 steered at +-2^53.
        let c0 = spec.columns.first().unwrap();
        assert_eq!(c0.bounds.lower(), -domain::BOUND_LIMIT);
        assert_eq!(c0.bounds.upper(), domain::BOUND_LIMIT);
        assert_eq!(c0.lower_side, domain::Endpoint::Free);
        assert_eq!(c0.upper_side, domain::Endpoint::Free);
        assert_eq!(
            spec.rescale
                .unscale_column_bounds(0, c0.lower_side, c0.upper_side)
                .unwrap(),
            (None, None)
        );

        // Expect __const_split (fixed at 2^28) and __surplus_0 (0-cost slack).
        assert!(spec.columns.iter().any(|c| {
            c.role == scale::ColumnRole::ConstSplit && c.bounds.lower() == (1_i64 << 28)
        }));
        assert!(
            spec.columns
                .iter()
                .any(|c| matches!(c.role, scale::ColumnRole::Surplus { row: 0 }))
        );
        let r0 = spec.rows.first().unwrap();
        assert!(matches!(r0.range, domain::Range::Equal(_)));

        // Recession ray mapping drops synthetic columns and scales original columns.
        let ray = spec
            .rescale
            .unscale_ray(&[
                number::Rational::from(2),
                number::Rational::zero(),
                number::Rational::zero(),
                number::Rational::from(5),
            ])
            .unwrap();
        assert_eq!(
            ray,
            vec![number::Rational::from(2), number::Rational::zero()]
        );

        let integral_ray = spec
            .rescale
            .unscale_integral_ray(&[
                number::Rational::new(1, 3).unwrap(),
                number::Rational::new(1, 2).unwrap(),
                number::Rational::zero(),
                number::Rational::from(5),
            ])
            .unwrap();
        assert_eq!(integral_ray, vec![2, 3]);
    }

    #[test]
    fn coupled_three_pass_gcd_and_10_2_5_reduces_huge_ratios() {
        // Row R1: 10000*x1 + 1e-10*x2 = 10000.0000000002 pushes raw scaled coeff to 1e14 > 2^46.
        let cols = vec![
            raw::RawColumn::new("x1", raw::RawVarKind::Continuous, raw::RawBounds::free()),
            raw::RawColumn::new(
                "x2",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec("2")), Some(dec("4"))),
            ),
        ];
        let rows = vec![
            raw::RawRow::equal(
                "r1",
                vec![(0, dec("10000")), (1, dec("0.0000000001"))],
                dec("10000.0000000002"),
            ),
            raw::RawRow::at_most("r2", vec![(0, dec("20000")), (1, dec("6"))], dec("20012")),
        ];
        let objs = vec![raw::RawObjective::minimize(
            "obj",
            vec![(0, dec("10000")), (1, dec("3"))],
        )];
        let model = raw::RawModel::new("coupled", cols, rows, objs).unwrap();
        let spec = scale::ExactScaler::exact().scale(&model, None).unwrap();

        // All scaled coefficients fit inside COEFFICIENT_LIMIT and bounds inside BOUND_LIMIT.
        for row in &spec.rows {
            for (_, coeff) in &row.terms {
                assert!(coeff.get().abs() <= domain::COEFFICIENT_LIMIT);
            }
        }
        // Verify solution x1 = 1, x2 = 2 satisfies scaled rows via Rescale::scale_primal.
        let scaled_pt = spec
            .rescale
            .scale_primal(&[number::Rational::one(), number::Rational::from(2)])
            .unwrap();
        let r1 = spec.rows.first().unwrap();
        let act: number::Rational = r1
            .terms
            .iter()
            .map(|(c, coeff)| scaled_pt.get(*c).unwrap() * number::Rational::from(coeff.get()))
            .fold(number::Rational::zero(), |a, b| a + b);
        let (Some(lo), Some(hi)) = r1.range.bounds() else {
            panic!("expected equal row");
        };
        assert_eq!(act, number::Rational::from(lo));
        assert_eq!(lo, hi);
    }

    #[test]
    fn compat_handles_lo_zero_plus_negative_up_while_exact_refuses() {
        let cols = vec![raw::RawColumn::new(
            "x",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0")), Some(dec("-5"))),
        )];
        let model = raw::RawModel::new("quirk", cols, Vec::new(), Vec::new()).unwrap();

        assert!(matches!(
            scale::ExactScaler::exact().scale(&model, None),
            Err(scale::ScaleError::TriviallyInfeasible { ref column }) if column == "x"
        ));

        let compat_spec =
            scale::ExactScaler::new(scale::ScalePolicy::Compat(scale::CompatPolicy::standard()))
                .scale(&model, None)
                .unwrap();
        let c0 = compat_spec.columns.first().unwrap();
        assert_eq!(c0.lower_side, domain::Endpoint::Free);
        assert_eq!(c0.upper_side, domain::Endpoint::Finite(-5));
        assert_eq!(c0.bounds.lower(), -domain::BOUND_LIMIT);
        assert_eq!(c0.bounds.upper(), -5);
    }

    #[test]
    fn snap_policy_and_abort_flag_work() {
        let cols = vec![raw::RawColumn::new(
            "x",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0")), Some(dec("10"))),
        )];
        let rows = vec![raw::RawRow::at_most(
            "r",
            vec![(0, dec("1.000000000001"))],
            dec("5"),
        )];
        let model = raw::RawModel::new("snap", cols, rows, Vec::new()).unwrap();

        let snapped = scale::ExactScaler::new(scale::ScalePolicy::Snap)
            .with_snap_digits(scale::SnapDigits::new(6).unwrap())
            .scale(&model, None)
            .unwrap();
        assert_eq!(
            snapped.rows.first().unwrap().terms.first().unwrap().1.get(),
            1
        );

        let abort = AtomicBool::new(true);
        assert!(matches!(
            scale::ExactScaler::exact().scale(&model, Some(&abort)),
            Err(scale::ScaleError::Aborted)
        ));
        abort.store(false, Ordering::Release);
        assert!(
            scale::ExactScaler::exact()
                .scale(&model, Some(&abort))
                .is_ok()
        );
    }

    proptest! {
        #[test]
        fn proptest_exact_rescale_round_trip_preserves_primal_and_objective(
            a0 in -500_i64..=500,
            a1 in -500_i64..=500,
            denom in 1_u32..=4,
            sense_max in any::<bool>(),
            c0 in -200_i64..=200,
            c1 in -200_i64..=200,
            x0_num in 0_i64..=20,
            x1_num in 0_i64..=10,
        ) {
            prop_assume!(a0 != 0 || a1 != 0);
            let scale_pow = 10_i64.pow(denom);
            let dec_frac = |v: i64| decimal::Decimal::integer(v).shifted(-i32::try_from(denom).unwrap()).unwrap();
            let lo0 = dec_frac(0);
            let hi0 = dec_frac(20 * scale_pow + 3);
            let cols = vec![
                raw::RawColumn::new("x0", raw::RawVarKind::Continuous, raw::RawBounds::new(Some(lo0), Some(hi0))),
                raw::RawColumn::new("x1", raw::RawVarKind::Integer, raw::RawBounds::new(Some(decimal::Decimal::integer(0)), Some(decimal::Decimal::integer(10)))),
            ];
            let rhs_num = a0 * x0_num + a1 * x1_num * scale_pow;
            let rows = vec![raw::RawRow::equal(
                "eq",
                vec![(0, dec_frac(a0)), (1, dec_frac(a1))],
                decimal::Decimal::integer(rhs_num).shifted(-i32::try_from(denom * 2).unwrap()).unwrap(),
            )];
            let sense = if sense_max { raw::RawSense::Maximize } else { raw::RawSense::Minimize };
            let objs = vec![raw::RawObjective::new(
                "obj",
                sense,
                vec![(0, dec_frac(c0)), (1, dec_frac(c1))],
                dec_frac(17),
            )];
            let model = raw::RawModel::new("prop", cols, rows, objs).unwrap();
            let spec = scale::ExactScaler::exact().scale(&model, None).unwrap();

            let x0 = number::Rational::new(i128::from(x0_num), i128::from(scale_pow)).unwrap();
            let x1 = number::Rational::from(x1_num);
            let orig = vec![x0.clone(), x1.clone()];
            let scaled = spec.rescale.scale_primal(&orig).unwrap();
            prop_assert_eq!(spec.rescale.unscale_primal(&scaled).unwrap(), orig);

            let scaled_obj: number::Rational = spec
                .objectives
                .first()
                .unwrap()
                .terms
                .iter()
                .map(|(col, coeff)| scaled.get(*col).unwrap() * number::Rational::from(coeff.get()))
                .fold(number::Rational::zero(), |acc, t| acc + t);
            let unscaled_obj = spec.rescale.unscale_objective(0, &scaled_obj).unwrap();
            let direct_obj = number::Rational::from_decimal(&dec_frac(c0)) * &x0
                + number::Rational::from_decimal(&dec_frac(c1)) * &x1
                + number::Rational::from_decimal(&dec_frac(17));
            prop_assert_eq!(unscaled_obj, direct_obj);
        }
    }
}
