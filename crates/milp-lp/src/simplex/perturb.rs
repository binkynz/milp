//! Lazy deterministic cost and bound perturbation overlays encoded as typed mutually exclusive
//! states, making mixed cost/bound perturbation unrepresentable at compile time.

use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;
use milp_core::util::{f64_max, u64_to_f64};

use super::pricing::Tolerances;
use crate::error::Error;
use crate::lp::{Col, ScaledLp, ScaledRange};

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

/// Deterministic escalation schedule shared by cost and bound perturbation overlays.
#[derive(Clone, Copy, Debug)]
struct PerturbSchedule {
    seed: u64,
    round: u32,
    factor: f64,
}

impl PerturbSchedule {
    const fn new(seed: u64) -> Self {
        Self {
            seed,
            round: 0,
            factor: DEFAULT_BASE_MULT,
        }
    }

    #[must_use]
    fn col_magnitude(self, col: Col, base_tol: f64) -> f64 {
        self.factor * deterministic_col_scale(self.seed, col.get(), self.round) * base_tol
    }

    fn escalate(&mut self, ratio: f64) {
        let next = self.factor * ratio;
        self.factor = if next.is_finite() && next.total_cmp(&DEFAULT_MAX_MULT).is_lt() {
            f64_max(next, DEFAULT_BASE_MULT)
        } else {
            DEFAULT_MAX_MULT
        };
        self.round = self.round.saturating_add(1);
    }
}

/// Dense lazy cost-shift vector allocated only when at least one cost shift is active.
#[derive(Clone, Debug)]
pub(super) struct CostShifts {
    shifts: IndexVec<Col, f64>,
    active_count: usize,
}

/// Dense lazy bound-shift vector allocated only when at least one bound is widened.
#[derive(Clone, Debug)]
pub(super) struct BoundShifts {
    ranges: IndexVec<Col, ScaledRange>,
    active_count: usize,
}

/// Mutually exclusive active perturbation state (zero heap allocation when `None`).
#[derive(Clone, Debug)]
pub(super) enum PerturbState {
    /// No shifts active.
    None,
    /// Dual simplex objective cost shifts active.
    Cost(CostShifts),
    /// Primal simplex widened bound ranges active.
    Bound(BoundShifts),
}

impl PerturbState {
    const fn is_shifted(&self) -> bool {
        match self {
            Self::None => false,
            Self::Cost(c) => c.active_count > 0,
            Self::Bound(b) => b.active_count > 0,
        }
    }
}

/// Dual-only lazy deterministic cost perturbation overlay (cannot hold bound shifts).
#[derive(Clone, Debug)]
pub(super) struct CostPerturb {
    schedule: PerturbSchedule,
    state: PerturbState,
}

impl CostPerturb {
    /// Creates an empty cost-perturbation overlay seeded deterministically with `seed`.
    #[must_use]
    pub(super) const fn new(seed: u64) -> Self {
        Self {
            schedule: PerturbSchedule::new(seed),
            state: PerturbState::None,
        }
    }

    /// Returns `true` when at least one cost shift is currently active.
    #[must_use]
    pub(super) const fn is_shifted(&self) -> bool {
        self.state.is_shifted()
    }

    /// Removes all active cost shifts, releasing lazy shift storage.
    pub(super) fn clear(&mut self) {
        self.state = PerturbState::None;
    }

    /// Active cost shift magnitude for `col`, checking bounds when cost shifts are allocated.
    pub(super) fn cost_shift_checked(&self, col: Col) -> Result<f64, Error> {
        match &self.state {
            PerturbState::Cost(cost) => cost
                .shifts
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch),
            PerturbState::None | PerturbState::Bound(_) => Ok(0.0),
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
        if !matches!(self.state, PerturbState::Cost(_)) {
            self.state = PerturbState::Cost(CostShifts {
                shifts: IndexVec::try_constant(col_count, 0.0)?,
                active_count: 0,
            });
        }
        let PerturbState::Cost(cost) = &mut self.state else {
            return Err(Error::DimensionMismatch);
        };
        let slot = cost.shifts.get_mut(col).ok_or(Error::DimensionMismatch)?;
        let was_nonzero = *slot != 0.0;
        let next = *slot + delta;
        let is_nonzero = next != 0.0;
        if was_nonzero && !is_nonzero {
            cost.active_count = cost.active_count.saturating_sub(1);
        } else if !was_nonzero && is_nonzero {
            cost.active_count = cost.active_count.saturating_add(1);
        }
        *slot = next;
        if cost.active_count == 0 {
            self.state = PerturbState::None;
        }
        Ok(())
    }

    /// Iterates over all `(col, shift)` pairs with active cost shifts.
    pub(super) fn iter_cost_shifts(&self) -> impl Iterator<Item = (Col, f64)> + '_ {
        let slice = match &self.state {
            PerturbState::Cost(cost) => Some(&cost.shifts),
            PerturbState::None | PerturbState::Bound(_) => None,
        };
        slice
            .into_iter()
            .flat_map(IndexVec::iter)
            .filter_map(|(col, &shift)| (shift != 0.0).then_some((col, shift)))
    }

    /// Deterministic index/hash-keyed magnitude `factor * h(seed, col, round) * base_tol`.
    #[must_use]
    pub(super) fn col_magnitude(&self, col: Col, base_tol: f64) -> f64 {
        self.schedule.col_magnitude(col, base_tol)
    }

    /// Escalates the active perturbation factor upward by `ratio`, capped at `DEFAULT_MAX_MULT`.
    pub(super) fn escalate(&mut self, ratio: f64) {
        self.schedule.escalate(ratio);
    }

    /// Maximum cumulative cost shift allowed relative to `cost_norm_inf`.
    #[must_use]
    pub(super) fn max_cost_shift_cap(cost_norm_inf: f64) -> f64 {
        1e-2 * f64_max(1.0, cost_norm_inf)
    }
}

/// Primal-only lazy deterministic bound perturbation overlay (cannot hold cost shifts).
#[derive(Clone, Debug)]
pub(super) struct BoundPerturb {
    schedule: PerturbSchedule,
    state: PerturbState,
}

impl BoundPerturb {
    /// Creates an empty bound-perturbation overlay seeded deterministically with `seed`.
    #[must_use]
    pub(super) const fn new(seed: u64) -> Self {
        Self {
            schedule: PerturbSchedule::new(seed),
            state: PerturbState::None,
        }
    }

    /// Returns `true` when at least one bound shift is currently active.
    #[must_use]
    pub(super) const fn is_shifted(&self) -> bool {
        self.state.is_shifted()
    }

    /// Removes all active bound shifts, releasing lazy shift storage.
    pub(super) fn clear(&mut self) {
        self.state = PerturbState::None;
    }

    /// Deterministic index/hash-keyed magnitude `factor * h(seed, col, round) * base_tol`.
    #[must_use]
    pub(super) fn col_magnitude(&self, col: Col, base_tol: f64) -> f64 {
        self.schedule.col_magnitude(col, base_tol)
    }

    /// Escalates the active perturbation factor upward by `ratio`, capped at `DEFAULT_MAX_MULT`.
    pub(super) fn escalate(&mut self, ratio: f64) {
        self.schedule.escalate(ratio);
    }

    /// Effective scaled bound range of `col`, falling back to `lp` when unshifted.
    pub(super) fn effective_bounds(&self, lp: &ScaledLp, col: Col) -> Result<ScaledRange, Error> {
        match &self.state {
            PerturbState::Bound(bound) => bound
                .ranges
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch),
            PerturbState::None | PerturbState::Cost(_) => {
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
        Ok(self.effective_bounds(lp, col)?.endpoint(side))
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
        if !matches!(self.state, PerturbState::Bound(_)) {
            self.state = PerturbState::Bound(BoundShifts {
                ranges: lp.bounds().clone(),
                active_count: 0,
            });
        }
        let PerturbState::Bound(bound) = &mut self.state else {
            return Err(Error::DimensionMismatch);
        };
        let slot = bound.ranges.get_mut(col).ok_or(Error::DimensionMismatch)?;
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
                bound.active_count = bound.active_count.saturating_add(1);
            }
            *slot = next;
        }
        Ok(())
    }

    /// Returns the Phase-I violation sign for `col` at value `x`, scaling `base_tol` by `|bound|`.
    pub(super) fn violation_sign(
        &self,
        lp: &ScaledLp,
        col: Col,
        x: f64,
        base_tol: f64,
    ) -> Result<super::ViolationSign, Error> {
        let range = self.effective_bounds(lp, col)?;
        if range.is_lower_finite() {
            let lo = range.lower();
            let tol = Tolerances::primal_at(base_tol, lo);
            if (lo - x).total_cmp(&tol).is_gt() {
                return Ok(super::ViolationSign::Below);
            }
        }
        if range.is_upper_finite() {
            let hi = range.upper();
            let tol = Tolerances::primal_at(base_tol, hi);
            if (x - hi).total_cmp(&tol).is_gt() {
                return Ok(super::ViolationSign::Above);
            }
        }
        Ok(super::ViolationSign::Zero)
    }
}
