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

mod equilibrate;
mod equilibrate_rows;
mod exact;
mod rescale;

use std::sync::atomic::AtomicBool;

use thiserror::Error;

use crate::{domain, raw};

pub use rescale::{ObjectiveRescale, Rescale};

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
        exact::check_abort(abort)?;
        model.validate()?;

        let snapped_owner;
        let working = match self.policy {
            ScalePolicy::Snap => {
                snapped_owner = exact::snap_raw_model(model, self.snap_digits)?;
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

        let mut columns_state = exact::scale_columns(working, compat, abort)?;
        let mut matrix_state = exact::build_integer_matrix(working, &columns_state, abort)?;

        exact::reduce_rows_and_objectives(&mut matrix_state, exact::GcdPolicy::OnOverflow);
        if equilibrate::matrix_exceeds_coeff_limit(&matrix_state) {
            equilibrate::run_coupled_column_scaling(&mut columns_state, &mut matrix_state, abort)?;
        }

        equilibrate_rows::finalize_spec(working, columns_state, matrix_state)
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
    /// Hold rule had invalid parameters (zero denominator or negative absolute slack).
    #[error("invalid hold rule parameters")]
    InvalidHoldRule,
    /// Objective rescaling factor was non-positive.
    #[error("objective rescaling factor must be positive")]
    ZeroObjectiveScale,
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use proptest::prelude::*;

    use milp_exact::{decimal, number};

    use crate::model::level;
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
    fn objective_rescale_hold_limit_computes_exact_tolerance_in_original_z_space() {
        let tol_rule = level::Rule::Tolerance {
            numerator: 1,
            denominator: 10,
        };
        let abs_rule = level::Rule::Absolute { amount: 2 };

        // Minimize with sigma = 100, constant = 5:
        // original z = 15 => scaled y = (15 - 5) * 100 = 1000.
        // tol(15, 1/10) = 3/2 => z_limit = 33/2 => y_limit = (33/2 - 5) * 100 = 1150.
        let min_scaled = scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            number::Rational::from(100),
            number::Rational::from(5),
        );
        let min_unit = scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            number::Rational::one(),
            number::Rational::from(5),
        );
        let y_min = min_scaled.scale(&number::Rational::from(15));
        let y_min_unit = min_unit.scale(&number::Rational::from(15));
        assert_eq!(y_min, number::Rational::from(1000));
        assert_eq!(
            min_scaled.hold_limit(tol_rule, &y_min).unwrap(),
            number::Rational::from(1150)
        );
        assert_eq!(
            min_scaled.unscale(&min_scaled.hold_limit(tol_rule, &y_min).unwrap()),
            min_unit.unscale(&min_unit.hold_limit(tol_rule, &y_min_unit).unwrap())
        );
        assert_eq!(
            min_scaled.unscale(&min_scaled.hold_limit(abs_rule, &y_min).unwrap()),
            number::Rational::from(17)
        );

        // Maximize with sigma = 100, constant = 5:
        // original z = 15 => scaled y = -(15 - 5) * 100 = -1000.
        // tol(15, 1/10) = 3/2 => z_limit = 27/2 => y_limit = -(27/2 - 5) * 100 = -850.
        let max_scaled = scale::ObjectiveRescale::new(
            raw::RawSense::Maximize,
            number::Rational::from(100),
            number::Rational::from(5),
        );
        let max_unit = scale::ObjectiveRescale::new(
            raw::RawSense::Maximize,
            number::Rational::one(),
            number::Rational::from(5),
        );
        let y_max = max_scaled.scale(&number::Rational::from(15));
        let y_max_unit = max_unit.scale(&number::Rational::from(15));
        assert_eq!(y_max, number::Rational::from(-1000));
        assert_eq!(
            max_scaled.hold_limit(tol_rule, &y_max).unwrap(),
            number::Rational::from(-850)
        );
        assert_eq!(
            max_scaled.unscale(&max_scaled.hold_limit(tol_rule, &y_max).unwrap()),
            max_unit.unscale(&max_unit.hold_limit(tol_rule, &y_max_unit).unwrap())
        );
        assert_eq!(
            max_scaled.unscale(&max_scaled.hold_limit(abs_rule, &y_max).unwrap()),
            number::Rational::from(13)
        );

        // Rescale convenience wrapper and non-monotone Tolerance (> 1) still compute exact limits.
        let rescale = scale::Rescale::new(vec![number::Rational::one()], vec![max_scaled]);
        let gt_one = level::Rule::Tolerance {
            numerator: 3,
            denominator: 2,
        };
        assert_eq!(
            rescale
                .unscale_objective(0, &rescale.hold_limit(0, gt_one, &y_max).unwrap())
                .unwrap(),
            number::Rational::new(-15, 2).unwrap()
        );
    }

    #[test]
    fn objective_rescale_absolute_ratio_handles_minimize_and_maximize() {
        let quarter = level::Rule::AbsoluteRatio {
            numerator: 1,
            denominator: 4,
        };
        let neg_rule = level::Rule::AbsoluteRatio {
            numerator: -1,
            denominator: 4,
        };
        let zero_den = level::Rule::AbsoluteRatio {
            numerator: 1,
            denominator: 0,
        };

        assert_eq!(
            scale::ObjectiveRescale::rule_tolerance(quarter, &number::Rational::from(-7)).unwrap(),
            number::Rational::new(1, 4).unwrap()
        );
        assert!(matches!(
            scale::ObjectiveRescale::rule_tolerance(neg_rule, &number::Rational::from(1)),
            Err(scale::ScaleError::InvalidHoldRule)
        ));
        assert!(matches!(
            scale::ObjectiveRescale::rule_tolerance(zero_den, &number::Rational::from(1)),
            Err(scale::ScaleError::InvalidHoldRule)
        ));

        // Minimize: sigma = 4, constant = 1/2, original z = 3/2 => scaled y = (3/2 - 1/2)*4 = 4.
        // Hold tolerance 1/4 => original limit = 7/4 => scaled y_limit = (7/4 - 1/2)*4 = 5.
        let min_scaled = scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            number::Rational::from(4),
            number::Rational::new(1, 2).unwrap(),
        );
        let y_min = min_scaled.scale(&number::Rational::new(3, 2).unwrap());
        assert_eq!(y_min, number::Rational::from(4));
        let y_min_limit = min_scaled.hold_limit(quarter, &y_min).unwrap();
        assert_eq!(y_min_limit, number::Rational::from(5));
        assert_eq!(
            min_scaled.unscale(&y_min_limit),
            number::Rational::new(7, 4).unwrap()
        );

        // Maximize: sigma = 4, constant = 1/2, original z = 3/2 => scaled y = -(3/2 - 1/2)*4 = -4.
        // Hold tolerance 1/4 => original limit = 5/4 => scaled y_limit = -(5/4 - 1/2)*4 = -3.
        let max_scaled = scale::ObjectiveRescale::new(
            raw::RawSense::Maximize,
            number::Rational::from(4),
            number::Rational::new(1, 2).unwrap(),
        );
        let y_max = max_scaled.scale(&number::Rational::new(3, 2).unwrap());
        assert_eq!(y_max, number::Rational::from(-4));
        let y_max_limit = max_scaled.hold_limit(quarter, &y_max).unwrap();
        assert_eq!(y_max_limit, number::Rational::from(-3));
        assert_eq!(
            max_scaled.unscale(&y_max_limit),
            number::Rational::new(5, 4).unwrap()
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
