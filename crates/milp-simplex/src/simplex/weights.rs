//! Generic edge-weight engine unifying dual (`K = Position`) and primal (`K = Col`) Dantzig,
//! Devex, and steepest-edge pricing with overflow-only steepest-edge resets.

use milp_core::index::{BitSet, IndexVec, Key};
use milp_core::sparse::Scattered;
use milp_core::units::{Peak, PositiveFiniteF64};
use milp_core::util::f64_max;

use super::weights_init::DseSwitch;
use crate::types::{Col, Error, LpRow, Position, PricingMode, Stage};

/// Devex peak growth ratio triggering a reference-framework reset.
pub(super) const DEVEX_GROWTH_LIMIT: f64 = 1e6;

/// Maximum Devex updates before refreshing the reference framework.
pub(super) const DEFAULT_DEVEX_RESET_PERIOD: u32 = 500;

/// Clamps finite weight `value` below by positive `floor` (non-finite values map to `floor`).
#[must_use]
pub(super) fn clamp_weight(value: f64, floor: f64) -> f64 {
    if value.is_finite() {
        f64_max(value, floor)
    } else {
        floor
    }
}

/// Signal returned by an edge-weight recurrence step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum WeightOutcome {
    /// All updated weights remained finite and within growth limits.
    Ok,
    /// Overflow, non-finite intermediate, or Devex framework limit requires a reset.
    ResetRequired,
}

/// Algebraic storage for pricing edge weights keyed by `K`.
#[derive(Clone, Debug)]
pub enum WeightState<K: Key> {
    /// Unit weights (Dantzig pricing).
    Dantzig,
    /// Approximate Devex weights with column-indexed reference framework.
    Devex {
        /// Current approximate squared edge weights.
        weights: IndexVec<K, f64>,
        /// Reference framework membership tracked in extended column space.
        framework: BitSet<Col>,
        /// Updates accumulated since the latest framework reset.
        updates: u32,
    },
    /// Steepest-edge squared norm weights.
    SteepestEdge {
        /// Exact squared edge norms (updated incrementally after each pivot).
        weights: IndexVec<K, f64>,
    },
}

/// Persistent edge-weight engine reused across warm-start simplex calls.
#[derive(Clone, Debug)]
pub struct EdgeWeightEngine<K: Key> {
    pub(super) state: WeightState<K>,
    pub(super) floor: f64,
    pub(super) initialized: bool,
    pub(super) col_cap: u32,
    pub(super) dse_switch: DseSwitch,
}

/// Pivot parameters supplied to [`EdgeWeightEngine`] update kernels.
#[derive(Clone, Copy, Debug)]
pub(super) struct WeightPivot<K: Key> {
    pub(super) leaving: K,
    pub(super) entering: Col,
    pub(super) pivot_alpha: f64,
    pub(super) ref_norm_sq: f64,
}

impl<K: Key> EdgeWeightEngine<K> {
    /// Creates unit-initialized weights for `mode`, vector length `len`, and `col_count`.
    /// # Errors
    /// Returns [`Error::Capacity`] if `len` exceeds `u32::MAX`.
    pub fn new(
        mode: PricingMode,
        len: usize,
        col_count: u32,
        floor: PositiveFiniteF64,
    ) -> Result<Self, Error> {
        let state = match mode {
            PricingMode::Dantzig => WeightState::Dantzig,
            PricingMode::Devex => {
                let mut framework = BitSet::new(col_count);
                framework.fill_all();
                WeightState::Devex {
                    weights: IndexVec::try_constant(len, 1.0)?,
                    framework,
                    updates: 0,
                }
            }
            PricingMode::SteepestEdge => WeightState::SteepestEdge {
                weights: IndexVec::try_constant(len, 1.0)?,
            },
        };
        Ok(Self {
            state,
            floor: floor.get(),
            initialized: false,
            col_cap: col_count,
            dse_switch: DseSwitch::default(),
        })
    }

    /// Marks weights uninitialized so the next simplex call recomputes them for a fresh basis.
    pub(crate) const fn invalidate(&mut self) {
        self.initialized = false;
        self.dse_switch.reset();
    }

    /// Returns `true` when dual steepest-edge has switched into approx mode for this window.
    #[must_use]
    pub(super) const fn is_approx_dse(&self) -> bool {
        self.dse_switch.is_approx()
    }

    /// Records `DetClock` work deltas for one dual iteration's 3-window DSE <-> approx switch.
    pub(super) fn record_dse_work(&mut self, tau_work: u64, btran_work: u64, iter_work: u64) {
        if matches!(self.state, WeightState::SteepestEdge { .. }) {
            self.dse_switch.record_iter(tau_work, btran_work, iter_work);
        }
    }

    /// Returns `true` when weights have never been initialized or dimensions changed.
    #[must_use]
    pub(crate) fn needs_init(&self, len: usize, col_count: u32) -> bool {
        match &self.state {
            WeightState::Dantzig => false,
            WeightState::Devex { weights, .. } => {
                !self.initialized || weights.len() != len || self.col_cap != col_count
            }
            WeightState::SteepestEdge { weights } => !self.initialized || weights.len() != len,
        }
    }

    /// Active pricing rule corresponding to the stored state variant.
    #[must_use]
    pub const fn mode(&self) -> PricingMode {
        match self.state {
            WeightState::Dantzig => PricingMode::Dantzig,
            WeightState::Devex { .. } => PricingMode::Devex,
            WeightState::SteepestEdge { .. } => PricingMode::SteepestEdge,
        }
    }

    /// Borrowed algebraic weight state.
    #[must_use]
    pub const fn state(&self) -> &WeightState<K> {
        &self.state
    }

    /// Configured positive weight floor.
    #[must_use]
    pub const fn floor(&self) -> f64 {
        self.floor
    }

    /// Returns the stored weight for `key` (`Some(1.0)` for Dantzig, `None` if out of bounds).
    #[must_use]
    pub fn weight(&self, key: K) -> Option<f64> {
        match &self.state {
            WeightState::Dantzig => Some(1.0),
            WeightState::Devex { weights, .. } | WeightState::SteepestEdge { weights } => {
                weights.get(key).copied()
            }
        }
    }

    /// Returns the stored weight for `key`, propagating dimension mismatches.
    pub(super) fn weight_checked(&self, key: K) -> Result<f64, Error> {
        self.weight(key).ok_or(Error::DimensionMismatch)
    }

    /// Adds entering column `entering` to the Devex reference framework when active.
    pub(super) fn note_devex_entering(&mut self, entering: Col) {
        if let WeightState::Devex { framework, .. } = &mut self.state {
            let _ = framework.insert(entering);
        }
    }

    /// Returns `1.0` if `col` belongs to the Devex framework, else `0.0`.
    pub(super) fn devex_indicator(&self, col: Col) -> f64 {
        match &self.state {
            WeightState::Devex { framework, .. } if framework.contains(col) => 1.0,
            WeightState::Dantzig | WeightState::Devex { .. } | WeightState::SteepestEdge { .. } => {
                0.0
            }
        }
    }

    fn update_steepest_on<S: Key>(
        &mut self,
        pivot: WeightPivot<K>,
        support: &Scattered<S, f64>,
        map_key: impl Fn(S) -> K,
        min_off_diag: impl Fn(S, f64) -> f64,
        mut dot_for: impl FnMut(S) -> Result<f64, Error>,
    ) -> Result<WeightOutcome, Error> {
        let WeightState::SteepestEdge { weights } = &mut self.state else {
            return Ok(WeightOutcome::Ok);
        };
        let WeightPivot {
            leaving,
            pivot_alpha: alpha_p,
            ref_norm_sq: pivot_norm_sq,
            ..
        } = pivot;
        if !alpha_p.is_finite() || alpha_p == 0.0 {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        if !pivot_norm_sq.is_finite() || pivot_norm_sq.total_cmp(&0.0).is_le() {
            return Ok(WeightOutcome::ResetRequired);
        }
        let inv_alpha = 1.0 / alpha_p;
        let next_leaving = pivot_norm_sq * inv_alpha * inv_alpha;
        if !inv_alpha.is_finite() || !next_leaving.is_finite() {
            return Ok(WeightOutcome::ResetRequired);
        }
        let mut outcome = WeightOutcome::Ok;
        for &s_key in support.touched() {
            let k = map_key(s_key);
            if k == leaving {
                continue;
            }
            let alpha_i = support.get(s_key).ok_or(Error::DimensionMismatch)?;
            if alpha_i == 0.0 {
                continue;
            }
            let ratio = alpha_i * inv_alpha;
            let dot = dot_for(s_key)?;
            if !ratio.is_finite() || !dot.is_finite() {
                outcome = WeightOutcome::ResetRequired;
                continue;
            }
            let prev = weights.get(k).copied().ok_or(Error::DimensionMismatch)?;
            let next = prev - 2.0 * ratio * dot + ratio * ratio * pivot_norm_sq;
            if !next.is_finite() {
                outcome = WeightOutcome::ResetRequired;
                continue;
            }
            let lb = f64_max(self.floor, min_off_diag(s_key, ratio));
            *weights.get_mut(k).ok_or(Error::DimensionMismatch)? = clamp_weight(next, lb);
        }
        *weights.get_mut(leaving).ok_or(Error::DimensionMismatch)? =
            clamp_weight(next_leaving, self.floor);
        Ok(outcome)
    }

    fn update_devex_on<S: Key>(
        &mut self,
        leaving: K,
        alpha_p: f64,
        ref_norm_sq: f64,
        support: &Scattered<S, f64>,
        map_key: impl Fn(S) -> K,
    ) -> Result<WeightOutcome, Error> {
        let WeightState::Devex {
            weights, updates, ..
        } = &mut self.state
        else {
            return Ok(WeightOutcome::Ok);
        };
        if !alpha_p.is_finite() || alpha_p == 0.0 {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        if !ref_norm_sq.is_finite() || ref_norm_sq.total_cmp(&0.0).is_le() {
            return Ok(WeightOutcome::ResetRequired);
        }
        let inv_alpha = 1.0 / alpha_p;
        let next_leaving = ref_norm_sq * inv_alpha * inv_alpha;
        if !inv_alpha.is_finite() || !next_leaving.is_finite() {
            return Ok(WeightOutcome::ResetRequired);
        }
        let mut largest = Peak::ZERO;
        let mut overflowed = false;
        for &s_key in support.touched() {
            let k = map_key(s_key);
            if k == leaving {
                continue;
            }
            let alpha_i = support.get(s_key).ok_or(Error::DimensionMismatch)?;
            if alpha_i == 0.0 {
                continue;
            }
            let ratio = alpha_i * inv_alpha;
            let estimate = ratio * ratio * ref_norm_sq;
            if !estimate.is_finite() {
                overflowed = true;
                continue;
            }
            let slot = weights.get_mut(k).ok_or(Error::DimensionMismatch)?;
            if estimate.total_cmp(slot).is_gt() {
                *slot = estimate;
            }
            largest.raise(*slot);
        }
        let leaving_val = clamp_weight(next_leaving, self.floor);
        *weights.get_mut(leaving).ok_or(Error::DimensionMismatch)? = leaving_val;
        largest.raise(leaving_val);
        *updates = updates.saturating_add(1);
        Ok(
            if overflowed
                || largest.get().total_cmp(&DEVEX_GROWTH_LIMIT).is_gt()
                || *updates >= DEFAULT_DEVEX_RESET_PERIOD
            {
                WeightOutcome::ResetRequired
            } else {
                WeightOutcome::Ok
            },
        )
    }
}

impl EdgeWeightEngine<Position> {
    /// Updates dual weights after a pivot at `pivot.leaving` using `alpha` and `tau = B^{-1} rho`
    /// (or exact `||rho||^2` Devex-style off-diagonal update when in approx DSE mode).
    pub(super) fn update_dual(
        &mut self,
        pivot: WeightPivot<Position>,
        alpha: &Scattered<Position, f64>,
        rho: &Scattered<LpRow, f64>,
        tau: &Scattered<Position, f64>,
    ) -> Result<WeightOutcome, Error> {
        let is_approx = self.dse_switch.is_approx();
        match &self.state {
            WeightState::Dantzig => Ok(WeightOutcome::Ok),
            WeightState::SteepestEdge { .. } => {
                let mut pivot_norm_sq = 0.0_f64;
                for &row in rho.touched() {
                    let val = rho.get(row).ok_or(Error::DimensionMismatch)?;
                    pivot_norm_sq += val * val;
                }
                if is_approx {
                    return self.update_approx_dse(
                        pivot.leaving,
                        pivot.pivot_alpha,
                        pivot_norm_sq,
                        alpha,
                    );
                }
                let floor = self.floor;
                self.update_steepest_on(
                    WeightPivot {
                        ref_norm_sq: pivot_norm_sq,
                        ..pivot
                    },
                    alpha,
                    |p| p,
                    |_, _| floor,
                    |p| tau.get(p).ok_or(Error::DimensionMismatch),
                )
            }
            WeightState::Devex { .. } => {
                let ref_norm_sq = self.devex_indicator(pivot.entering) + 1.0;
                self.update_devex_on(pivot.leaving, pivot.pivot_alpha, ref_norm_sq, alpha, |p| p)
            }
        }
    }

    fn update_approx_dse(
        &mut self,
        leaving: Position,
        alpha_p: f64,
        pivot_norm_sq: f64,
        alpha: &Scattered<Position, f64>,
    ) -> Result<WeightOutcome, Error> {
        let WeightState::SteepestEdge { weights } = &mut self.state else {
            return Ok(WeightOutcome::Ok);
        };
        if !alpha_p.is_finite() || alpha_p == 0.0 {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        if !pivot_norm_sq.is_finite() || pivot_norm_sq.total_cmp(&0.0).is_le() {
            return Ok(WeightOutcome::ResetRequired);
        }
        let inv_alpha = 1.0 / alpha_p;
        let next_leaving = pivot_norm_sq * inv_alpha * inv_alpha;
        if !inv_alpha.is_finite() || !next_leaving.is_finite() {
            return Ok(WeightOutcome::ResetRequired);
        }
        let mut outcome = WeightOutcome::Ok;
        let mut largest = Peak::ZERO;
        for &pos in alpha.touched() {
            if pos == leaving {
                continue;
            }
            let alpha_i = alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            if alpha_i == 0.0 {
                continue;
            }
            let ratio = alpha_i * inv_alpha;
            let estimate = ratio * ratio * pivot_norm_sq;
            if !estimate.is_finite() {
                outcome = WeightOutcome::ResetRequired;
                continue;
            }
            let slot = weights.get_mut(pos).ok_or(Error::DimensionMismatch)?;
            if estimate.total_cmp(slot).is_gt() {
                let next = clamp_weight(estimate, self.floor);
                *slot = next;
                largest.raise(next);
            }
        }
        let next_w = clamp_weight(next_leaving, self.floor);
        *weights.get_mut(leaving).ok_or(Error::DimensionMismatch)? = next_w;
        largest.raise(next_w);
        if self
            .dse_switch
            .note_approx_update(DEFAULT_DEVEX_RESET_PERIOD)
            || largest.get().total_cmp(&DEVEX_GROWTH_LIMIT).is_gt()
        {
            self.dse_switch.clear_approx_updates();
            outcome = WeightOutcome::ResetRequired;
        }
        Ok(outcome)
    }
}

impl EdgeWeightEngine<Col> {
    /// Updates primal column weights along the priced pivot row `row_vals`.
    pub(super) fn update_primal(
        &mut self,
        pivot: WeightPivot<Col>,
        row_vals: &Scattered<Col, f64>,
        edge_dots: &Scattered<Col, f64>,
    ) -> Result<WeightOutcome, Error> {
        match &self.state {
            WeightState::Dantzig => Ok(WeightOutcome::Ok),
            WeightState::SteepestEdge { .. } => self.update_steepest_on(
                pivot,
                row_vals,
                |c| c,
                |_, ratio| 1.0 + ratio * ratio,
                |c| edge_dots.get(c).ok_or(Error::DimensionMismatch),
            ),
            WeightState::Devex { .. } => {
                let d_norm = f64_max(pivot.ref_norm_sq, self.devex_indicator(pivot.entering));
                self.update_devex_on(pivot.leaving, pivot.pivot_alpha, d_norm, row_vals, |c| c)
            }
        }
    }
}
