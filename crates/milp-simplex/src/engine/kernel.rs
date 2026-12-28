//! Shared simplex kernel primitives used by dual, primal, crossover, and sifting.
//!
//! Centralizes column extraction, transposed pivot-row pricing (`rho^T [A, -I]`),
//! dual step application, loop anti-cycling state, perturbation streams, lazy bound
//! perturbation overlays, two-pass Harris selection, and edge-weight recurrence math.

use std::collections::BTreeMap;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::BoundSide;
use milp_core::index::{IndexVec, Key};
use milp_core::rng::DeterministicRng;
use milp_core::sparse::Scattered;
use milp_core::units::Peak;
use milp_core::util::{f64_max, usize_to_u64};

use crate::counter::RunControl;
use crate::engine::bound::{ScaledLp, WorkingView};
use crate::engine::scale::Scaling;
pub(crate) use crate::engine::state::extract_col_scaled;
#[cfg(test)]
pub(crate) use crate::engine::state::extract_col_sparse;
use crate::engine::state::{EvalEnv, Iterate, ScaledCosts};
use crate::error::{Error, Stage};
use crate::policy::{Numerics, PricingMode};
use crate::slot::{Col, LpRow, logical_col, structural_col};

/// Default maximum Devex updates executed before resetting the reference framework.
pub(crate) const DEFAULT_DEVEX_RESET_PERIOD: u32 = 500;

/// Shared immutable context passed into dual, primal, crossover, and sifting engines.
#[derive(Clone, Copy)]
pub(crate) struct SolveEnv<'a> {
    pub(crate) view: WorkingView<'a>,
    pub(crate) scaling: &'a Scaling,
    pub(crate) lp: &'a ScaledLp,
    pub(crate) numerics: &'a Numerics,
    pub(crate) pricing: PricingMode,
    pub(crate) costs: &'a ScaledCosts,
}

impl<'a> SolveEnv<'a> {
    /// Creates a new solve environment from borrowed problem view, scaling, pre-scaled LP,
    /// policy knobs, and costs.
    #[must_use]
    pub(crate) const fn new(
        view: WorkingView<'a>,
        scaling: &'a Scaling,
        lp: &'a ScaledLp,
        numerics: &'a Numerics,
        pricing: PricingMode,
        costs: &'a ScaledCosts,
    ) -> Self {
        Self {
            view,
            scaling,
            lp,
            numerics,
            pricing,
            costs,
        }
    }

    /// Projects this environment to the state-layer [`EvalEnv`].
    #[must_use]
    pub(crate) const fn eval(self) -> EvalEnv<'a> {
        EvalEnv::new(self.view, self.scaling, self.lp, self.numerics)
    }
}

/// Computes `out = rho^T [A, -I]` over columns admitted by `include`, charging scan ops.
///
/// Replaces all duplicate row-transpose pricing loops across dual, primal, crossover,
/// and edge-weight updates.
pub(crate) fn price_row_transpose(
    lp: &ScaledLp,
    rho: &Scattered<LpRow>,
    out: &mut Scattered<Col>,
    include: impl Fn(Col) -> bool,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    out.clear();
    let var_count = lp.var_count();
    let mut visited = rho.touched_count();
    for &row in rho.touched() {
        let multiplier = rho.get(row).ok_or(Error::DimensionMismatch)?;
        let (cols, vals) = lp.row_entries(row).ok_or(Error::DimensionMismatch)?;
        visited = visited.saturating_add(cols.len());
        for (&lp_col, &entry) in cols.iter().zip(vals) {
            let col = structural_col(lp_col);
            if !include(col) {
                continue;
            }
            out.accumulate(col, multiplier * entry, |acc, delta| acc + delta)?;
        }
        let logical = logical_col(var_count, row)?;
        if include(logical) {
            out.set(logical, -multiplier)?;
        }
    }
    let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(visited)));
    Ok(())
}

/// Applies `dual[row] += step * rho[row]` and `reduced_costs[col] -= step * row_vals[col]`.
pub(crate) fn apply_dual_step(
    iterate: &mut Iterate,
    rho: &Scattered<LpRow>,
    row_vals: &Scattered<Col>,
    step: f64,
) -> Result<(), Error> {
    if step == 0.0 {
        return Ok(());
    }
    for &row in rho.touched() {
        let delta = rho.get(row).ok_or(Error::DimensionMismatch)?;
        *iterate.dual.get_mut(row).ok_or(Error::DimensionMismatch)? += step * delta;
    }
    for &col in row_vals.touched() {
        let delta = row_vals.get(col).ok_or(Error::DimensionMismatch)?;
        *iterate
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? -= step * delta;
    }
    Ok(())
}

/// Thresholds governing stall escalation, clean-ups, and numerical retries.
#[derive(Clone, Copy, Debug)]
struct LoopLimits {
    /// Consecutive degenerate pivots tolerated before perturbing.
    stall_perturb: u64,
    /// Consecutive degenerate pivots tolerated before switching to Bland's rule.
    stall_bland: u64,
    max_perturbations: u32,
    max_clean_ups: u32,
    max_singular_retries: u32,
    max_logical_resets: u32,
}

/// Active anti-cycling pivot selection rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PricingRule {
    Weighted,
    Bland,
}

/// Whether working bounds or costs are currently shifted from exact values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OverlayMode {
    Clean,
    Shifted,
}

/// Consumed recovery attempt counts within one simplex loop.
#[derive(Clone, Copy, Debug, Default)]
struct RecoveryCounters {
    perturbations: u32,
    clean_ups: u32,
    singular_retries: u32,
    logical_resets: u32,
}

/// Shared anti-cycling, clean-up, and numerical-retry counters for simplex loops.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SimplexLoop {
    limits: LoopLimits,
    pricing: PricingRule,
    overlay: OverlayMode,
    recovery: RecoveryCounters,
    pivots_since_recompute: u64,
    stall_count: u64,
}

impl SimplexLoop {
    /// Creates a loop controller with dual-simplex thresholds.
    #[must_use]
    pub(crate) const fn dual() -> SimplexLoop {
        SimplexLoop {
            limits: LoopLimits {
                stall_perturb: 30,
                stall_bland: 500,
                max_perturbations: 6,
                max_clean_ups: 50,
                max_singular_retries: 5,
                max_logical_resets: 2,
            },
            pricing: PricingRule::Weighted,
            overlay: OverlayMode::Clean,
            recovery: RecoveryCounters {
                perturbations: 0,
                clean_ups: 0,
                singular_retries: 0,
                logical_resets: 0,
            },
            pivots_since_recompute: 0,
            stall_count: 0,
        }
    }

    /// Creates a loop controller with primal-simplex thresholds.
    #[must_use]
    pub(crate) const fn primal() -> SimplexLoop {
        SimplexLoop {
            limits: LoopLimits {
                stall_perturb: 30,
                stall_bland: 150,
                max_perturbations: 3,
                max_clean_ups: 64,
                max_singular_retries: 3,
                max_logical_resets: 3,
            },
            pricing: PricingRule::Weighted,
            overlay: OverlayMode::Clean,
            recovery: RecoveryCounters {
                perturbations: 0,
                clean_ups: 0,
                singular_retries: 0,
                logical_resets: 0,
            },
            pivots_since_recompute: 0,
            stall_count: 0,
        }
    }

    /// Records an accepted pivot with objective gain `gain` and threshold `min_gain`.
    pub(crate) fn record_pivot(&mut self, gain: f64, min_gain: f64) {
        self.pivots_since_recompute = self.pivots_since_recompute.saturating_add(1);
        self.recovery.singular_retries = 0;
        if gain.total_cmp(&min_gain).is_gt() {
            self.stall_count = 0;
            self.pricing = PricingRule::Weighted;
            return;
        }
        self.stall_count = self.stall_count.saturating_add(1);
        if self.stall_count >= self.limits.stall_bland {
            self.pricing = PricingRule::Bland;
        }
    }

    /// Returns `true`, consuming one allowance, when perturbation should fire.
    pub(crate) const fn take_perturbation(&mut self) -> bool {
        let due = self.stall_count >= self.limits.stall_perturb
            && self.recovery.perturbations < self.limits.max_perturbations;
        if due {
            self.recovery.perturbations = self.recovery.perturbations.saturating_add(1);
            self.stall_count = 0;
        }
        due
    }

    /// Returns `true` when degenerate pivots exceed `5_000 + 50 * col_count`.
    #[must_use]
    pub(crate) fn is_exhausted(&self, col_count: usize) -> bool {
        let per_col = usize_to_u64(col_count).saturating_mul(50);
        self.stall_count > 5_000_u64.saturating_add(per_col)
    }

    /// Counts one terminal clean-up or phase round, returning `false` once exhausted.
    pub(crate) const fn begin_clean_up(&mut self) -> bool {
        self.recovery.clean_ups = self.recovery.clean_ups.saturating_add(1);
        self.recovery.clean_ups <= self.limits.max_clean_ups
    }

    /// Counts one failed pivot recovery attempt, returning `false` once exhausted.
    pub(crate) const fn begin_retry(&mut self) -> bool {
        self.recovery.singular_retries = self.recovery.singular_retries.saturating_add(1);
        self.recovery.singular_retries <= self.limits.max_singular_retries
    }

    /// Counts one fallback reset to the logical basis, returning `false` once exhausted.
    pub(crate) const fn begin_logical_reset(&mut self) -> bool {
        self.recovery.logical_resets = self.recovery.logical_resets.saturating_add(1);
        self.recovery.logical_resets <= self.limits.max_logical_resets
    }

    pub(crate) const fn is_bland(&self) -> bool {
        matches!(self.pricing, PricingRule::Bland)
    }

    #[cfg(test)]
    pub(crate) const fn force_bland(&mut self) {
        self.pricing = PricingRule::Bland;
    }

    pub(crate) const fn is_shifted(&self) -> bool {
        matches!(self.overlay, OverlayMode::Shifted)
    }

    pub(crate) const fn set_shifted(&mut self, shifted: bool) {
        self.overlay = if shifted {
            OverlayMode::Shifted
        } else {
            OverlayMode::Clean
        };
    }

    pub(crate) const fn pivots_since_recompute(&self) -> u64 {
        self.pivots_since_recompute
    }

    pub(crate) const fn reset_recompute(&mut self) {
        self.pivots_since_recompute = 0;
    }

    pub(crate) const fn reset_stall(&mut self) {
        self.stall_count = 0;
        self.pricing = PricingRule::Weighted;
    }
}

/// Deterministic perturbation stream shared by primal bound and dual cost perturbations.
#[derive(Debug)]
pub(crate) struct PerturbState {
    rng: DeterministicRng,
    factor: f64,
    base_factor: f64,
    max_factor: f64,
}

impl PerturbState {
    /// Creates a perturbation generator seeded deterministically with `seed`.
    #[must_use]
    pub(crate) const fn new(seed: u64, factor: f64) -> PerturbState {
        PerturbState {
            rng: DeterministicRng::new(seed),
            factor,
            base_factor: factor,
            max_factor: factor,
        }
    }

    /// Creates a scale-adaptive geometric perturbation generator ranging over `[base, max]`.
    #[must_use]
    pub(crate) const fn adaptive(seed: u64, base_factor: f64, max_factor: f64) -> PerturbState {
        PerturbState {
            rng: DeterministicRng::new(seed),
            factor: base_factor,
            base_factor,
            max_factor,
        }
    }

    /// Samples a deterministic perturbation magnitude `factor * (1 + u) * base_tol`.
    pub(crate) fn next_magnitude(&mut self, base_tol: f64) -> f64 {
        self.factor * (1.0 + self.rng.next_f64()) * base_tol
    }

    /// Escalates `factor` geometrically by `ratio`, capped at `max_factor`.
    pub(crate) fn escalate(&mut self, ratio: f64) {
        let next = self.factor * ratio;
        self.factor = if next.is_finite() && next.total_cmp(&self.max_factor).is_lt() {
            next
        } else {
            self.max_factor
        };
    }

    /// Backs off `factor` geometrically by `divisor`, floored at `base_factor`.
    pub(crate) fn backoff(&mut self, divisor: f64) {
        let next = self.factor / divisor;
        self.factor = if next.is_finite() && next.total_cmp(&self.base_factor).is_gt() {
            next
        } else {
            self.base_factor
        };
    }
}

/// Active modification state of [`WorkingOverlay`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WorkingOverlayMode {
    #[default]
    Clean,
    Shifted,
    Perturbed,
}

/// Lazy overlay for scaled floating-point bound perturbations and shifts.
///
/// Unmodified columns incur zero memory allocation and read directly from [`ScaledLp`].
#[derive(Clone, Debug, Default)]
pub(crate) struct WorkingOverlay {
    overrides: BTreeMap<Col, (f64, f64)>,
    mode: WorkingOverlayMode,
}

impl WorkingOverlay {
    /// Creates an empty unmodified overlay.
    #[must_use]
    pub(crate) fn new() -> WorkingOverlay {
        WorkingOverlay::default()
    }

    /// Drops all perturbations and shifts.
    pub(crate) fn clear(&mut self) {
        self.overrides.clear();
        self.mode = WorkingOverlayMode::Clean;
    }

    /// Returns `true` while a perturbation round is active.
    #[must_use]
    pub(crate) const fn is_perturbed(&self) -> bool {
        matches!(self.mode, WorkingOverlayMode::Perturbed)
    }

    /// Returns `true` when any bound differs from the exact working model.
    #[must_use]
    pub(crate) const fn is_modified(&self) -> bool {
        !matches!(self.mode, WorkingOverlayMode::Clean)
    }

    /// Returns the active scaled `(lower, upper)` bounds of `col` (`±inf` for unbounded).
    pub(crate) fn bounds(&self, lp: &ScaledLp, col: Col) -> Result<(f64, f64), Error> {
        if let Some(&pair) = self.overrides.get(&col) {
            return Ok(pair);
        }
        let range = lp.range(col).ok_or(Error::DimensionMismatch)?;
        Ok((range.lower, range.upper))
    }

    /// Returns the active scaled bound on `side` of `col`.
    pub(crate) fn endpoint(&self, lp: &ScaledLp, col: Col, side: BoundSide) -> Result<f64, Error> {
        let (lo, hi) = self.bounds(lp, col)?;
        Ok(match side {
            BoundSide::Lower => lo,
            BoundSide::Upper => hi,
        })
    }

    /// Returns `-1.0` when `x` lies below the lower bound by more than `tol`, `1.0` when
    /// above the upper bound, and `0.0` otherwise.
    pub(crate) fn violation_sign(
        &self,
        lp: &ScaledLp,
        col: Col,
        x: f64,
        tol: f64,
    ) -> Result<f64, Error> {
        let (lo, hi) = self.bounds(lp, col)?;
        Ok(if (lo - x).total_cmp(&tol).is_gt() {
            -1.0
        } else if (x - hi).total_cmp(&tol).is_gt() {
            1.0
        } else {
            0.0
        })
    }

    /// Returns `true` when `x` is finite and strictly inside the bounds of `col`.
    pub(crate) fn is_interior(&self, lp: &ScaledLp, col: Col, x: f64) -> Result<bool, Error> {
        let (lo, hi) = self.bounds(lp, col)?;
        Ok(x.is_finite() && lo.total_cmp(&x).is_lt() && x.total_cmp(&hi).is_lt())
    }

    /// Relaxes finite bounds of `col`, each relative to `max(|bound|, 1.0)`.
    pub(crate) fn widen(
        &mut self,
        lp: &ScaledLp,
        col: Col,
        below: f64,
        above: f64,
    ) -> Result<(), Error> {
        let (mut lo, mut hi) = self.bounds(lp, col)?;
        if lo.is_finite() {
            lo -= below * f64_max(lo.abs(), 1.0);
        }
        if hi.is_finite() {
            hi += above * f64_max(hi.abs(), 1.0);
        }
        let _ = self.overrides.insert(col, (lo, hi));
        self.mode = WorkingOverlayMode::Perturbed;
        Ok(())
    }

    /// Moves the bound of `col` on `side` to `value`.
    pub(crate) fn shift(
        &mut self,
        lp: &ScaledLp,
        col: Col,
        side: BoundSide,
        value: f64,
    ) -> Result<(), Error> {
        let (mut lo, mut hi) = self.bounds(lp, col)?;
        match side {
            BoundSide::Lower => lo = value,
            BoundSide::Upper => hi = value,
        }
        let _ = self.overrides.insert(col, (lo, hi));
        if matches!(self.mode, WorkingOverlayMode::Clean) {
            self.mode = WorkingOverlayMode::Shifted;
        }
        Ok(())
    }
}

/// Candidate item for the shared two-pass Harris selector.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HarrisCandidate<T> {
    pub(crate) payload: T,
    pub(crate) exact_ratio: f64,
    pub(crate) relaxed_ratio: f64,
    pub(crate) pivot_mag: f64,
    pub(crate) tie_key: Col,
}

/// Two-pass Harris pivot selector picking the largest pivot magnitude within the
/// tightest relaxed ratio limit (`min relaxed_ratio`).
pub(crate) fn select_harris<T: Copy>(
    candidates: &[HarrisCandidate<T>],
    min_exact: f64,
    limit: f64,
) -> Option<T> {
    candidates
        .iter()
        .filter(|cand| {
            cand.exact_ratio.total_cmp(&limit).is_le()
                && cand.relaxed_ratio.total_cmp(&min_exact).is_ge()
        })
        .max_by(|a, b| {
            a.pivot_mag
                .total_cmp(&b.pivot_mag)
                .then_with(|| b.tie_key.cmp(&a.tie_key))
                .then_with(|| a.exact_ratio.total_cmp(&b.exact_ratio))
        })
        .map(|cand| cand.payload)
}

/// Outcome returned by self-healing edge-weight updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WeightUpdate {
    /// Edge weights updated cleanly and remain reliable.
    Ok,
    /// Overflow, cancellation, or drift occurred; caller must rebuild weights.
    ResetRequired,
}

/// Pivot parameters shared by steepest-edge and Devex weight updates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PivotWeightStep<K> {
    pub(crate) leaving: K,
    pub(crate) alpha_p: f64,
    pub(crate) ref_norm_sq: f64,
}

/// Shared edge-weight table keyed by any sealed [`Key`] (used by dual `Position` and
/// primal `Col` weight tables).
#[derive(Clone, Debug)]
pub(crate) struct EdgeWeights<K: Key> {
    values: IndexVec<K, f64>,
    floor: f64,
}

impl<K: Key> EdgeWeights<K> {
    /// Allocates unit weights of length `len` with strict positive floor `floor`.
    #[must_use]
    pub(crate) fn unit(len: usize, floor: f64) -> EdgeWeights<K> {
        EdgeWeights {
            values: IndexVec::constant(len, 1.0),
            floor,
        }
    }

    /// Resets all entries to `1.0` for length `len`.
    pub(crate) fn reset(&mut self, len: usize) {
        self.values.fill(len, 1.0);
    }

    /// Returns the clamped edge weight for `key`.
    #[must_use]
    pub(crate) fn get(&self, key: K) -> f64 {
        let raw = self.values.get(key).copied().unwrap_or(1.0);
        self.clamp_val(raw)
    }

    /// Clamps an edge weight to at least `self.floor`, falling back to `self.floor` when
    /// non-finite.
    #[inline]
    #[must_use]
    pub(crate) fn clamp_val(&self, value: f64) -> f64 {
        if value.is_finite() && value.total_cmp(&self.floor).is_gt() {
            value
        } else {
            self.floor
        }
    }

    /// Returns the checked raw edge weight for `key`.
    pub(crate) fn get_checked(&self, key: K) -> Result<f64, Error> {
        self.values
            .get(key)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }

    /// Stores `value` clamped below by `self.floor` when `key` is within bounds.
    pub(crate) fn set_if_present(&mut self, key: K, value: f64) {
        let clamped = self.clamp_val(value);
        if let Some(slot) = self.values.get_mut(key) {
            *slot = clamped;
        }
    }

    /// Stores `value` clamped below by `self.floor`.
    pub(crate) fn set(&mut self, key: K, value: f64) -> Result<(), Error> {
        let clamped = self.clamp_val(value);
        let slot = self.values.get_mut(key).ok_or(Error::DimensionMismatch)?;
        *slot = clamped;
        Ok(())
    }

    /// Stores `next` only when finite, returning whether it was stored.
    pub(crate) fn set_finite(&mut self, key: K, next: f64) -> Result<bool, Error> {
        let slot = self.values.get_mut(key).ok_or(Error::DimensionMismatch)?;
        let ok = next.is_finite();
        if ok {
            *slot = next;
        }
        Ok(ok)
    }

    /// Returns the strict positive floor.
    #[must_use]
    pub(crate) const fn floor(&self) -> f64 {
        self.floor
    }

    /// Applies the exact steepest-edge update over `support`, returning
    /// [`WeightUpdate::ResetRequired`] on overflow, non-finite intermediates, or negative
    /// cancellation instead of silently clamping bad values to `self.floor`.
    pub(crate) fn update_steepest_on<S: Key>(
        &mut self,
        step: PivotWeightStep<K>,
        min_off_diag: impl Fn(S, f64) -> f64,
        support: &Scattered<S>,
        map_key: impl Fn(S) -> K,
        mut dot_for: impl FnMut(S) -> Result<f64, Error>,
    ) -> Result<WeightUpdate, Error> {
        let PivotWeightStep {
            leaving,
            alpha_p,
            ref_norm_sq: pivot_norm_sq,
        } = step;
        if !alpha_p.is_finite() || alpha_p.total_cmp(&0.0).is_eq() {
            return Err(Error::NumericalFailure {
                stage: Stage::SteepestEdgePivot,
            });
        }
        if !pivot_norm_sq.is_finite() || pivot_norm_sq.total_cmp(&0.0).is_le() {
            return Ok(WeightUpdate::ResetRequired);
        }
        let inv_alpha = 1.0 / alpha_p;
        if !inv_alpha.is_finite() {
            return Ok(WeightUpdate::ResetRequired);
        }
        let next_leaving = pivot_norm_sq * inv_alpha * inv_alpha;
        if !next_leaving.is_finite() || next_leaving.total_cmp(&0.0).is_le() {
            return Ok(WeightUpdate::ResetRequired);
        }
        let mut status = WeightUpdate::Ok;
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
                status = WeightUpdate::ResetRequired;
                continue;
            }
            let prev = self.get_checked(k)?;
            let next = prev - 2.0 * ratio * dot + ratio * ratio * pivot_norm_sq;
            if !next.is_finite() {
                status = WeightUpdate::ResetRequired;
                continue;
            }
            let lb = f64_max(self.floor, min_off_diag(s_key, ratio));
            let _ = self.set_finite(k, f64_max(next, lb))?;
        }
        self.set(leaving, next_leaving)?;
        Ok(status)
    }

    /// Applies a Devex recurrence over `support`, returning [`WeightUpdate::ResetRequired`]
    /// on overflow, non-finite inputs, or peak growth past `growth_limit`.
    pub(crate) fn update_devex_on<S: Key>(
        &mut self,
        step: PivotWeightStep<K>,
        growth_limit: f64,
        support: &Scattered<S>,
        map_key: impl Fn(S) -> K,
    ) -> Result<WeightUpdate, Error> {
        let PivotWeightStep {
            leaving,
            alpha_p,
            ref_norm_sq,
        } = step;
        if !alpha_p.is_finite() || alpha_p.total_cmp(&0.0).is_eq() {
            return Err(Error::NumericalFailure {
                stage: Stage::DevexPivot,
            });
        }
        if !ref_norm_sq.is_finite() || ref_norm_sq.total_cmp(&0.0).is_le() {
            return Ok(WeightUpdate::ResetRequired);
        }
        let inv_alpha = 1.0 / alpha_p;
        if !inv_alpha.is_finite() {
            return Ok(WeightUpdate::ResetRequired);
        }
        let next_leaving = ref_norm_sq * inv_alpha * inv_alpha;
        if !next_leaving.is_finite() || next_leaving.total_cmp(&0.0).is_le() {
            return Ok(WeightUpdate::ResetRequired);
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
            let cur = self.get_checked(k)?;
            if estimate.total_cmp(&cur).is_gt() {
                let _ = self.set_finite(k, estimate)?;
                largest.raise(estimate);
            } else {
                largest.raise(cur);
            }
        }
        self.set(leaving, next_leaving)?;
        largest.raise(f64_max(next_leaving, self.floor));
        Ok(
            if overflowed || largest.get().total_cmp(&growth_limit).is_gt() {
                WeightUpdate::ResetRequired
            } else {
                WeightUpdate::Ok
            },
        )
    }
}
