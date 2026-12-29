//! Lazy deterministic cost and bound perturbation overlays.
//!
//! Unperturbed solves hold [`PerturbShifts::None`] with zero heap allocations. Perturbations are
//! drawn deterministically from [`milp_core::rng::DeterministicRng`] and scaled by `dual_tol` /
//! `primal_tol` with a bounded geometric schedule and a `10×` cumulative cap.

use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;
use milp_core::util::{f64_max, u64_to_f64};

use super::pricing::{effective_primal_tol, endpoint_value};
use super::schedule::ShiftState;
use crate::engine::lp::{ScaledLp, ScaledRange};
use crate::engine::types::{Col, Error, ModelError};

/// Base multiplier applied to tolerance when sampling deterministic perturbations.
const DEFAULT_BASE_MULT: f64 = 10.0;
/// Maximum multiplier applied to tolerance across escalation rounds.
const DEFAULT_MAX_MULT: f64 = 1e3;

/// Pure integer splitmix64 mixing mapped deterministically into `[0.5, 1.5]`.
#[inline]
fn deterministic_col_scale(seed: u64, col_idx: u32, round: u32) -> f64 {
    let mut x = seed
        .wrapping_add(u64::from(col_idx).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(u64::from(round).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let frac = u64_to_f64(x >> 40) / f64::from(1_u32 << 24);
    0.5 + frac
}

/// Mutually exclusive lazy shift storage allocating dense O(1) arrays only once perturbed.
#[derive(Clone, Debug)]
enum PerturbShifts {
    None,
    Costs(IndexVec<Col, f64>),
    Bounds(IndexVec<Col, ScaledRange>),
}

/// Lazy deterministic perturbation overlay supporting either cost shifts (dual) or bound shifts
/// (primal) without allocating on clean solves.
#[derive(Clone, Debug)]
pub(super) struct PerturbOverlay {
    seed: u64,
    round: u32,
    factor: f64,
    shifts: PerturbShifts,
    active_count: usize,
}

impl PerturbOverlay {
    /// Creates an empty overlay seeded deterministically with `seed`.
    #[must_use]
    pub(super) const fn new(seed: u64) -> Self {
        Self {
            seed,
            round: 0,
            factor: DEFAULT_BASE_MULT,
            shifts: PerturbShifts::None,
            active_count: 0,
        }
    }

    /// Returns `true` when at least one cost or bound shift is currently active.
    #[must_use]
    pub(super) const fn is_shifted(&self) -> bool {
        self.active_count > 0
    }

    /// Current perturbation state as a closed enum.
    #[must_use]
    pub(super) const fn shift_state(&self) -> ShiftState {
        if self.active_count > 0 {
            ShiftState::Shifted
        } else {
            ShiftState::Unshifted
        }
    }

    /// Removes all active cost and bound shifts, releasing lazy shift storage.
    pub(super) fn clear(&mut self) {
        self.shifts = PerturbShifts::None;
        self.active_count = 0;
    }

    /// Active cost shift magnitude for `col`, checking bounds when cost shifts are allocated.
    pub(super) fn cost_shift_checked(&self, col: Col) -> Result<f64, Error> {
        match &self.shifts {
            PerturbShifts::Costs(shifts) => {
                shifts.get(col).copied().ok_or(Error::DimensionMismatch)
            }
            PerturbShifts::None | PerturbShifts::Bounds(_) => Ok(0.0),
        }
    }

    /// Adds `delta` to the recorded cost shift for `col`, allocating dense storage on first use.
    pub(super) fn add_cost_shift(
        &mut self,
        col_count: usize,
        col: Col,
        delta: f64,
    ) -> Result<(), Error> {
        if delta == 0.0 {
            return Ok(());
        }
        let shifts = match &mut self.shifts {
            PerturbShifts::None => {
                self.shifts = PerturbShifts::Costs(IndexVec::try_constant(col_count, 0.0)?);
                match &mut self.shifts {
                    PerturbShifts::Costs(vec) => vec,
                    PerturbShifts::None | PerturbShifts::Bounds(_) => {
                        return Err(Error::DimensionMismatch);
                    }
                }
            }
            PerturbShifts::Costs(vec) => vec,
            PerturbShifts::Bounds(_) => {
                return Err(Error::InvalidModel(ModelError::MixedPerturbationKinds));
            }
        };
        let slot = shifts.get_mut(col).ok_or(Error::DimensionMismatch)?;
        let was_nonzero = *slot != 0.0;
        let next = *slot + delta;
        let is_nonzero = next != 0.0;
        if was_nonzero && !is_nonzero {
            self.active_count = self.active_count.saturating_sub(1);
        } else if !was_nonzero && is_nonzero {
            self.active_count = self.active_count.saturating_add(1);
        }
        *slot = next;
        if self.active_count == 0 {
            self.shifts = PerturbShifts::None;
        }
        Ok(())
    }

    /// Iterates over all `(col, shift)` pairs with active cost shifts.
    pub(super) fn iter_cost_shifts(&self) -> impl Iterator<Item = (Col, f64)> + '_ {
        let slice = match &self.shifts {
            PerturbShifts::Costs(vec) => Some(vec),
            PerturbShifts::None | PerturbShifts::Bounds(_) => None,
        };
        slice
            .into_iter()
            .flat_map(IndexVec::iter)
            .filter_map(|(col, &shift)| (shift != 0.0).then_some((col, shift)))
    }

    /// Deterministic index/hash-keyed magnitude `factor * h(seed, col, round) * base_tol`.
    #[must_use]
    pub(super) fn col_magnitude(&self, col: Col, base_tol: f64) -> f64 {
        self.factor * deterministic_col_scale(self.seed, col.get(), self.round) * base_tol
    }

    /// Escalates the active perturbation factor upward by `ratio`, capped at `DEFAULT_MAX_MULT`,
    /// and advances the deterministic round seed so subsequent shifts stay distinct.
    pub(super) fn escalate(&mut self, ratio: f64) {
        let next = self.factor * ratio;
        self.factor = if next.is_finite() && next.total_cmp(&DEFAULT_MAX_MULT).is_lt() {
            f64_max(next, DEFAULT_BASE_MULT)
        } else {
            DEFAULT_MAX_MULT
        };
        self.round = self.round.saturating_add(1);
    }

    /// Effective scaled bound range of `col`, falling back to `lp` when unshifted.
    pub(super) fn effective_bounds(&self, lp: &ScaledLp, col: Col) -> Result<ScaledRange, Error> {
        match &self.shifts {
            PerturbShifts::Bounds(ranges) => {
                ranges.get(col).copied().ok_or(Error::DimensionMismatch)
            }
            PerturbShifts::None | PerturbShifts::Costs(_) => {
                lp.col_bounds(col).ok_or(Error::DimensionMismatch)
            }
        }
    }

    /// Effective endpoint (`lower` or `upper`, `±inf` if unbounded) of `col`.
    pub(super) fn effective_endpoint(
        &self,
        lp: &ScaledLp,
        col: Col,
        side: BoundSide,
    ) -> Result<f64, Error> {
        Ok(endpoint_value(self.effective_bounds(lp, col)?, side))
    }

    /// Widens the finite endpoints of `col` outward by `(below, above)` lazily.
    pub(super) fn widen_bound(
        &mut self,
        lp: &ScaledLp,
        col: Col,
        below: f64,
        above: f64,
    ) -> Result<(), Error> {
        let base = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        if !base.is_lower_finite() && !base.is_upper_finite() {
            return Ok(());
        }
        let ranges = match &mut self.shifts {
            PerturbShifts::None => {
                self.shifts = PerturbShifts::Bounds(lp.bounds().clone());
                match &mut self.shifts {
                    PerturbShifts::Bounds(vec) => vec,
                    PerturbShifts::None | PerturbShifts::Costs(_) => {
                        return Err(Error::DimensionMismatch);
                    }
                }
            }
            PerturbShifts::Bounds(vec) => vec,
            PerturbShifts::Costs(_) => {
                return Err(Error::InvalidModel(ModelError::MixedPerturbationKinds));
            }
        };
        let slot = ranges.get_mut(col).ok_or(Error::DimensionMismatch)?;
        let cur = *slot;
        let lo = if base.is_lower_finite() {
            cur.lower() - f64_max(below, 0.0)
        } else {
            f64::NEG_INFINITY
        };
        let hi = if base.is_upper_finite() {
            cur.upper() + f64_max(above, 0.0)
        } else {
            f64::INFINITY
        };
        let next = ScaledRange::new(lo, hi)?;
        if next != cur {
            if cur == base {
                self.active_count = self.active_count.saturating_add(1);
            }
            *slot = next;
        }
        Ok(())
    }

    /// Returns the Phase-I violation cost sign (`-1.0`, `0.0`, or `+1.0`) for `col` at value `x`,
    /// scaling `base_tol` by `|bound|` at each finite endpoint.
    pub(super) fn violation_sign(
        &self,
        lp: &ScaledLp,
        col: Col,
        x: f64,
        base_tol: f64,
    ) -> Result<f64, Error> {
        let range = self.effective_bounds(lp, col)?;
        if range.is_lower_finite() {
            let lo = range.lower();
            let tol = effective_primal_tol(base_tol, lo);
            if (lo - x).total_cmp(&tol).is_gt() {
                return Ok(-1.0);
            }
        }
        if range.is_upper_finite() {
            let hi = range.upper();
            let tol = effective_primal_tol(base_tol, hi);
            if (x - hi).total_cmp(&tol).is_gt() {
                return Ok(1.0);
            }
        }
        Ok(0.0)
    }

    /// Maximum cumulative cost shift allowed relative to `cost_norm_inf`.
    #[must_use]
    pub(super) fn max_cost_shift_cap(cost_norm_inf: f64) -> f64 {
        1e-2 * f64_max(1.0, cost_norm_inf)
    }
}
