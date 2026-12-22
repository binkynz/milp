//! Exact reduced-cost magnitude storage and safe reduced-cost extraction helpers.

use std::cmp::Ordering;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::column;
use milp_core::util;
use milp_exact::{number, value};
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{model as simplex_model, solve};

use crate::policy;

/// Reduced-cost magnitude noise floor shared by reduced-cost extraction and fixing.
pub const REDUCED_COST_ZERO_TOL: f64 = 1e-5;
const GAP_SAFETY_UPPER_FRACTION: f64 = 1.0 + 1e-6;
const GAP_SAFETY_ABS_EPS: f64 = 1e-9;
const RC_SAFETY_LOWER_FRACTION: f64 = 1.0 - 1e-6;

/// Exact positive reduced-cost magnitude stored inline as a 384-bit [`value::Value`]
/// without heap allocation whenever representable.
#[derive(Clone, Debug, Eq)]
pub enum ReducedCostMagnitude {
    /// Inline 384-bit exact positive rational magnitude (`> 0`).
    Value(value::Value),
    /// Heap-backed fallback when negating `Wide::MIN` overflows 384 bits.
    Big(Box<number::Rational>),
}

impl PartialEq for ReducedCostMagnitude {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Value(lhs), Self::Value(rhs)) => lhs == rhs,
            (Self::Big(lhs), Self::Big(rhs)) => lhs == rhs,
            _ => self.to_rational() == other.to_rational(),
        }
    }
}

impl ReducedCostMagnitude {
    /// Wraps an already-positive 384-bit [`value::Value`] without allocating.
    #[must_use]
    pub fn from_positive_value(val: value::Value) -> Self {
        Self::Value(val)
    }

    /// Wraps a negative 384-bit [`value::Value`] by exact negation, falling back to
    /// [`Self::Big`] only if negating `Wide::MIN` overflows 384 bits.
    #[must_use]
    pub fn from_negative_value(val: value::Value) -> Self {
        match val.negated() {
            Some(neg) => Self::Value(neg),
            None => Self::Big(Box::new(number::Rational::from_big(
                -number::Rational::from_value(val).into_big_rational(),
            ))),
        }
    }

    /// Wraps an exact positive [`number::Rational`].
    #[must_use]
    pub fn from_rational(val: number::Rational) -> Self {
        Self::Big(Box::new(val))
    }

    /// Returns a floating-point approximation for steering/filtering checks.
    #[must_use]
    pub fn approximate(&self) -> f64 {
        match self {
            Self::Value(v) => v.approximate(),
            Self::Big(r) => r.to_f64_lossy(),
        }
    }

    /// Converts this magnitude into a canonical [`number::Rational`].
    #[must_use]
    pub fn to_rational(&self) -> number::Rational {
        match self {
            Self::Value(v) => number::Rational::from_value(*v),
            Self::Big(r) => (**r).clone(),
        }
    }

    /// Converts this magnitude into an owned [`num_rational::BigRational`].
    #[must_use]
    pub fn to_big_rational(&self) -> num_rational::BigRational {
        match self {
            Self::Value(v) => number::Rational::from_value(*v).into_big_rational(),
            Self::Big(r) => r.to_big_rational(),
        }
    }
}

/// Conservatively widens `incumbent_cutoff - lp_lower_bound` into an `f64` gap upper bound.
///
/// Returns `None` when the relaxation lower bound strictly exceeds `incumbent_cutoff`.
#[must_use]
pub fn compute_safe_gap_f64(
    lp_lower_bound: &number::Rational,
    incumbent_cutoff: &number::Rational,
) -> Option<f64> {
    if incumbent_cutoff < lp_lower_bound {
        return None;
    }
    let gap_rat = incumbent_cutoff.clone() - lp_lower_bound.clone();
    let gap_f64 = gap_rat.to_f64_lossy();
    if !gap_f64.is_finite() || gap_f64 < 0.0 {
        return None;
    }
    // Widen the gap conservatively so finite `f64` rounding never under-estimates `floor(gap / |rc|)`.
    Some(gap_f64 * GAP_SAFETY_UPPER_FRACTION + GAP_SAFETY_ABS_EPS)
}

/// Computes a conservative upper bound `floor(gap / safe_rc)` on allowed integer distance from an anchor.
#[must_use]
pub fn compute_safe_integer_delta(gap: f64, magnitude_rc: f64) -> i64 {
    if !gap.is_finite() || !magnitude_rc.is_finite() || magnitude_rc <= REDUCED_COST_ZERO_TOL {
        return i64::MAX / 2;
    }
    let safe_rc = magnitude_rc * RC_SAFETY_LOWER_FRACTION;
    if !safe_rc.is_finite() || safe_rc <= 0.0 {
        return i64::MAX / 2;
    }
    let ratio = gap / safe_rc;
    if !ratio.is_finite() || ratio >= 1e15 {
        return i64::MAX / 2;
    }
    util::f64_to_i64_clamped(ratio.floor().max(0.0))
}

/// Exact anchored reduced cost extracted from an optimal simplex solve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawReducedCost {
    /// Canonical MIP column slot.
    pub column: column::Id,
    /// Nonbasic anchored domain side (`Lower` when `rc > 0`, `Upper` when `rc < 0`).
    pub anchor_side: domain::Side,
    /// Active simplex session lower bound at optimum.
    pub session_lower: i64,
    /// Active simplex session upper bound at optimum.
    pub session_upper: i64,
    /// Exact positive reduced-cost magnitude `|rc|`.
    pub abs_rc: ReducedCostMagnitude,
}

/// Exact safe LP lower bound paired with nonzero nonbasic reduced costs from one dual proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawReducedCostBundle {
    /// Exact safe dual lower bound produced by the same dual proof object as `entries`.
    pub lp_bound: value::Value,
    /// Nonzero anchored nonbasic reduced costs.
    pub entries: Vec<RawReducedCost>,
}

/// Extracts exact safe lower bounds paired with nonbasic reduced costs for integer columns,
/// charging one [`clock::CounterFamily::Scan`] unit per mapped column scanned to `clock` once a
/// direct safe bound exists (reduced-cost fixing steers the search), returning `Ok(None)` under
/// [`policy::BoundEvalMode::SteeringOnly`] or whenever exact reduced-cost certification cannot
/// certify without free-column correction.
pub fn extract_safe_reduced_costs(
    view: &solve::solution::View<'_>,
    col_map: &[simplex_model::column::Id],
    col_integrality: &[column::Integrality],
    eval_mode: policy::BoundEvalMode,
    clock: &mut clock::DetClock,
) -> Result<Option<RawReducedCostBundle>, super::VerifyError> {
    extract_safe_reduced_costs_filtered(view, col_map, col_integrality, eval_mode, None, clock)
}

/// Variant of [`extract_safe_reduced_costs`] that, when `raw_cutoff` is provided (`strict_rc_cutoff - offset`),
/// skips already-dominated relaxations without charging `Scan` and filters out fixed columns,
/// below-tolerance reduced costs, and columns whose conservative integer delta cannot tighten
/// active simplex bounds before any heap/rational conversion.
pub fn extract_safe_reduced_costs_filtered(
    view: &solve::solution::View<'_>,
    col_map: &[simplex_model::column::Id],
    col_integrality: &[column::Integrality],
    eval_mode: policy::BoundEvalMode,
    raw_cutoff: Option<&number::Rational>,
    clock: &mut clock::DetClock,
) -> Result<Option<RawReducedCostBundle>, super::VerifyError> {
    if eval_mode == policy::BoundEvalMode::SteeringOnly {
        return Ok(None);
    }

    (|| -> Result<Option<RawReducedCostBundle>, super::VerifyError> {
        let Some(lp_bound) = view
            .safe_direct()
            .map_err(|_| super::VerifyError::SimplexInvariant)?
        else {
            return Ok(None);
        };
        let safe_gap = match raw_cutoff {
            Some(cutoff) => {
                let lp_lb = number::Rational::from_value(lp_bound.value());
                let Some(gap) = compute_safe_gap_f64(&lp_lb, cutoff) else {
                    return Ok(None);
                };
                Some(gap)
            }
            None => None,
        };
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(col_map.len().max(1)).unwrap_or(u64::MAX),
        );
        let mut entries = Vec::new();
        for (slot, &sid) in col_map.iter().enumerate() {
            if col_integrality.get(slot).copied() != Some(column::Integrality::Integer) {
                continue;
            }
            let expected_side = match view.status(sid) {
                Some(simplex_snapshot::Status::Lower) => domain::Side::Lower,
                Some(simplex_snapshot::Status::Upper) => domain::Side::Upper,
                None | Some(simplex_snapshot::Status::Basic) => continue,
            };
            let Some(cb) = view.column_bounds(sid) else {
                continue;
            };
            let (lo, hi) = (cb.lower(), cb.upper());
            if safe_gap.is_some() && lo >= hi {
                continue;
            }
            let Some(rc) = view
                .safe_reduced_cost(sid)
                .map_err(|_| super::VerifyError::SimplexInvariant)?
            else {
                continue;
            };
            let rc_val = rc.value();
            let abs_rc = match (expected_side, rc_val.sign()) {
                (domain::Side::Lower, Ordering::Greater) => {
                    ReducedCostMagnitude::from_positive_value(rc_val)
                }
                (domain::Side::Upper, Ordering::Less) => {
                    ReducedCostMagnitude::from_negative_value(rc_val)
                }
                _ => continue,
            };
            if let Some(gap) = safe_gap {
                let mag_rc = abs_rc.approximate();
                if !mag_rc.is_finite() || mag_rc <= REDUCED_COST_ZERO_TOL {
                    continue;
                }
                let delta = compute_safe_integer_delta(gap, mag_rc);
                let can_tighten = match expected_side {
                    domain::Side::Lower => {
                        lo.checked_add(delta).is_some_and(|nh| nh < hi && nh >= lo)
                    }
                    domain::Side::Upper => {
                        hi.checked_sub(delta).is_some_and(|nl| nl > lo && nl <= hi)
                    }
                };
                if !can_tighten {
                    continue;
                }
            }
            let Ok(slot_u32) = u32::try_from(slot) else {
                continue;
            };
            entries.push(RawReducedCost {
                column: column::Id::new(slot_u32),
                anchor_side: expected_side,
                session_lower: lo,
                session_upper: hi,
                abs_rc,
            });
        }
        if entries.is_empty() {
            Ok(None)
        } else {
            Ok(Some(RawReducedCostBundle {
                lp_bound: lp_bound.value(),
                entries,
            }))
        }
    })()
}
