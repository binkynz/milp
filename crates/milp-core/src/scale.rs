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
#[cfg(test)]
mod tests;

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
                snapped_owner = exact::snap::snap_raw_model(model, self.snap_digits, abort)?;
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

        exact::reduce_rows_and_objectives(&mut matrix_state, exact::GcdPolicy::OnOverflow, abort)?;
        if equilibrate::matrix_exceeds_coeff_limit(&matrix_state) {
            equilibrate::refute_integer_floor(working, &columns_state, &matrix_state)?;
            exact::ensure_column_incidence(&mut matrix_state, columns_state.entries.len())?;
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
    /// Hold rule had invalid parameters.
    #[error("invalid hold rule parameters")]
    InvalidHoldRule,
    /// Objective rescaling factor was non-positive.
    #[error("objective rescaling factor must be positive")]
    ZeroObjectiveScale,
}
