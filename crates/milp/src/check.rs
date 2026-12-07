//! Independent exact rational feasibility and objective verification.
//!
//! Verifies candidate solutions and rational point slices directly against a [`model::Model`]
#![cfg_attr(
    feature = "mps",
    doc = "(or an unscaled [`crate::mps::LoadedMps`]) in exact rational arithmetic with zero floating-point"
)]
#![cfg_attr(
    not(feature = "mps"),
    doc = "(or an unscaled `LoadedMps` when feature `mps` is enabled) in exact rational arithmetic with zero floating-point"
)]
//! tolerance, catching sub-tolerance violations and evaluating multi-level lexicographic
//! objectives.
//!
//! # References
//!
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

use std::fmt;

use thiserror::Error;

use milp_core::{check as core_check, scale};
use milp_exact::number;

#[cfg(feature = "mps")]
use crate::mps;
use crate::{exact, model, solve};

/// Whether integer-variable integrality is enforced during verification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CheckMode {
    /// Enforce both linear constraints/bounds and integer-variable integrality.
    #[default]
    Integral,
    /// Enforce linear constraints and bounds only (LP relaxation).
    Relaxed,
}

impl CheckMode {
    const fn to_core(self) -> core_check::CheckMode {
        match self {
            Self::Integral => core_check::CheckMode::Integral,
            Self::Relaxed => core_check::CheckMode::Relaxed,
        }
    }
}

/// Details of a variable bound violation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnMismatch {
    /// Zero-based variable index.
    pub column: usize,
    /// Variable name.
    pub name: String,
    /// Candidate value.
    pub value: exact::Rational,
    /// Violated bound value.
    pub bound: exact::Rational,
}

impl fmt::Display for ColumnMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "column {} ({}) value {} vs bound {}",
            self.column, self.name, self.value, self.bound
        )
    }
}

/// Details of an integrality violation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntegralityMismatch {
    /// Zero-based variable index.
    pub column: usize,
    /// Variable name.
    pub name: String,
    /// Fractional candidate value.
    pub value: exact::Rational,
}

impl fmt::Display for IntegralityMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "column {} ({}) value {} is not integral",
            self.column, self.name, self.value
        )
    }
}

/// Details of a linear row activity violation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowMismatch {
    /// Zero-based constraint row index.
    pub row: usize,
    /// Row name.
    pub name: String,
    /// Exact row activity.
    pub activity: exact::Rational,
    /// Violated row limit.
    pub bound: exact::Rational,
}

impl fmt::Display for RowMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "row {} ({}) activity {} vs limit {}",
            self.row, self.name, self.activity, self.bound
        )
    }
}

/// Exact feasibility violation detected by [`check_model`] or [`check_point`],
#[cfg_attr(feature = "mps", doc = "or [`check_mps`].")]
#[cfg_attr(not(feature = "mps"), doc = "or `check_mps` (feature `mps`).")]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum Violation {
    /// Point slice length did not match the model's variable count.
    #[error("point length {actual} does not match variable count {expected}")]
    LengthMismatch {
        /// Expected number of variables.
        expected: usize,
        /// Provided slice length.
        actual: usize,
    },
    /// Variable value fell strictly below its lower bound.
    #[error("lower bound violated: {0}")]
    ColumnLower(Box<ColumnMismatch>),
    /// Variable value lay strictly above its upper bound.
    #[error("upper bound violated: {0}")]
    ColumnUpper(Box<ColumnMismatch>),
    /// Integer variable took a non-integral value under [`CheckMode::Integral`].
    #[error("integrality violated: {0}")]
    Integrality(Box<IntegralityMismatch>),
    /// Linear row activity fell strictly below its lower limit.
    #[error("row lower limit violated: {0}")]
    RowLower(Box<RowMismatch>),
    /// Linear row activity lay strictly above its upper limit.
    #[error("row upper limit violated: {0}")]
    RowUpper(Box<RowMismatch>),
    /// Model constraint or objective referenced an out-of-range variable index.
    #[error("expression references column {column} out of range (num_columns = {num_columns})")]
    UnknownColumn {
        /// Out-of-range column index.
        column: usize,
        /// Model variable count.
        num_columns: usize,
    },
    /// Lexicographic level referenced an unknown objective index.
    #[error("level {level} references unknown objective {objective}")]
    UnknownObjective {
        /// Level index.
        level: usize,
        /// Missing objective index.
        objective: usize,
    },
    /// Unscaled MPS check was requested on a trivially infeasible model with no lowered model.
    #[error("loaded MPS model was proven trivially infeasible at load time")]
    TriviallyInfeasible,
    /// Unclassified core verification failure.
    #[error("{0}")]
    Other(String),
}

impl Violation {
    fn from_core(err: core_check::Violation) -> Self {
        match err {
            core_check::Violation::LengthMismatch { expected, actual } => {
                Self::LengthMismatch { expected, actual }
            }
            core_check::Violation::ColumnLower(m) => Self::ColumnLower(Box::new(ColumnMismatch {
                column: m.column,
                name: m.name,
                value: exact::Rational::from_number(m.value),
                bound: exact::Rational::from_number(m.bound),
            })),
            core_check::Violation::ColumnUpper(m) => Self::ColumnUpper(Box::new(ColumnMismatch {
                column: m.column,
                name: m.name,
                value: exact::Rational::from_number(m.value),
                bound: exact::Rational::from_number(m.bound),
            })),
            core_check::Violation::Integrality(m) => {
                Self::Integrality(Box::new(IntegralityMismatch {
                    column: m.column,
                    name: m.name,
                    value: exact::Rational::from_number(m.value),
                }))
            }
            core_check::Violation::RowLower(m) => Self::RowLower(Box::new(RowMismatch {
                row: m.row,
                name: m.name,
                activity: exact::Rational::from_number(m.activity),
                bound: exact::Rational::from_number(m.bound),
            })),
            core_check::Violation::RowUpper(m) => Self::RowUpper(Box::new(RowMismatch {
                row: m.row,
                name: m.name,
                activity: exact::Rational::from_number(m.activity),
                bound: exact::Rational::from_number(m.bound),
            })),
            core_check::Violation::UnknownColumn {
                column,
                num_columns,
            } => Self::UnknownColumn {
                column,
                num_columns,
            },
            core_check::Violation::UnknownObjective { level, objective } => {
                Self::UnknownObjective { level, objective }
            }
            other => Self::Other(other.to_string()),
        }
    }
}

/// Independently verifies `solution` in exact rational arithmetic against `model`.
///
/// On success, returns the exact objective value of each lexicographic level in priority order,
/// oriented in `model`'s original [`model::Sense`].
pub fn check_model(
    model: &model::Model,
    solution: &solve::Solution,
    mode: CheckMode,
) -> Result<Vec<exact::Rational>, Violation> {
    check_point(model, solution.as_slice(), mode)
}

/// Independently verifies a dense rational `point` vector in exact arithmetic against `model`.
///
/// On success, returns the exact objective value of each lexicographic level in priority order,
/// oriented in `model`'s original [`model::Sense`].
pub fn check_point(
    model: &model::Model,
    point: &[exact::Rational],
    mode: CheckMode,
) -> Result<Vec<exact::Rational>, Violation> {
    let raw_point: Vec<number::Rational> = point.iter().map(exact::Rational::to_number).collect();
    let scaled_point = match model.rescale() {
        Some(rescale) => rescale.scale_primal(&raw_point).map_err(|err| match err {
            scale::ScaleError::ColumnCountMismatch { expected, actual } => {
                Violation::LengthMismatch { expected, actual }
            }
            other => Violation::Other(other.to_string()),
        })?,
        None => raw_point,
    };
    let min_values = core_check::check_problem(model.base_problem(), &scaled_point, mode.to_core())
        .map_err(|err| unscale_violation(err, model))?;

    Ok(min_values
        .into_iter()
        .enumerate()
        .map(|(idx, val)| {
            if let Some(rescale) = model.rescale()
                && let Ok(unscaled) = rescale.unscale_objective(idx, &val)
            {
                return exact::Rational::from_number(unscaled);
            }
            let rat = exact::Rational::from_number(val);
            match model
                .senses()
                .get(idx)
                .copied()
                .unwrap_or(model::Sense::Minimize)
            {
                model::Sense::Minimize => rat,
                model::Sense::Maximize => rat.negated(),
            }
        })
        .collect())
}

fn unscale_violation(err: core_check::Violation, model: &model::Model) -> Violation {
    let unscale_col = |col_idx: usize, val: number::Rational| -> number::Rational {
        if let Some(scale) = model
            .rescale()
            .and_then(|rs| rs.column_scales().get(col_idx))
            && scale.as_ratio_i128() != Some((1, 1))
        {
            return val.checked_div(scale).unwrap_or(val);
        }

        val
    };
    let unscale_row = |row_idx: usize, val: number::Rational| -> number::Rational {
        if row_idx < model.num_rows()
            && let Some(scale) = model.row_scales().and_then(|rs| rs.get(row_idx))
            && scale.as_ratio_i128() != Some((1, 1))
        {
            return val.checked_div(scale).unwrap_or(val);
        }

        val
    };

    match err {
        core_check::Violation::ColumnLower(mut m) => {
            m.value = unscale_col(m.column, m.value);
            m.bound = unscale_col(m.column, m.bound);
            Violation::from_core(core_check::Violation::ColumnLower(m))
        }
        core_check::Violation::ColumnUpper(mut m) => {
            m.value = unscale_col(m.column, m.value);
            m.bound = unscale_col(m.column, m.bound);
            Violation::from_core(core_check::Violation::ColumnUpper(m))
        }
        core_check::Violation::RowLower(mut m) => {
            m.activity = unscale_row(m.row, m.activity);
            m.bound = unscale_row(m.row, m.bound);
            Violation::from_core(core_check::Violation::RowLower(m))
        }
        core_check::Violation::RowUpper(mut m) => {
            m.activity = unscale_row(m.row, m.activity);
            m.bound = unscale_row(m.row, m.bound);
            Violation::from_core(core_check::Violation::RowUpper(m))
        }
        other => Violation::from_core(other),
    }
}

/// Independently verifies `solution` in exact rational arithmetic against the original unscaled
/// MPS formulation inside `loaded`.
///
/// On success, returns the exact unscaled objective values in the MPS file's original sense and
/// units (including constant offset).
#[cfg(feature = "mps")]
#[cfg_attr(docsrs, doc(cfg(feature = "mps")))]
pub fn check_mps(
    loaded: &mps::LoadedMps,
    solution: &solve::Solution,
    mode: CheckMode,
) -> Result<Vec<exact::Rational>, Violation> {
    check_mps_point(loaded, solution.as_slice(), mode)
}

/// Independently verifies a dense rational `point` vector (in canonical MPS variable order) in
/// exact rational arithmetic against the original unscaled MPS formulation inside `loaded`.
///
/// On success, returns the exact unscaled objective values in the MPS file's original sense and
/// units (including constant offset).
#[cfg(feature = "mps")]
#[cfg_attr(docsrs, doc(cfg(feature = "mps")))]
pub fn check_mps_point(
    loaded: &mps::LoadedMps,
    point: &[exact::Rational],
    mode: CheckMode,
) -> Result<Vec<exact::Rational>, Violation> {
    let raw_point: Vec<number::Rational> = point.iter().map(exact::Rational::to_number).collect();
    let vals = core_check::check_raw(loaded.raw_model(), &raw_point, mode.to_core())
        .map_err(Violation::from_core)?;

    Ok(vals.into_iter().map(exact::Rational::from_number).collect())
}
