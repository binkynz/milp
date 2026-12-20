//! Primal simplex edge-weight tables and adaptive Steepest Edge / Devex crossover control.
//!
//! Maintains Forrest-Goldfarb Primal Steepest Edge weights (`gamma_j = 1 + ||B^{-1} a_j||^2`),
//! Harris Devex approximate reference weights, and deterministic [`crossover::Crossover`]
//! switching with stall/degradation recall backoff.
//!
//! # References
//!
//! - Donald Goldfarb, John K. Reid (1977). A practicable steepest-edge simplex algorithm. Mathematical Programming 12(1):361-371.
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1):341-374.
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.

use crate::basis;
use crate::crossover;
use crate::index::{self, Key as _};
use crate::primal::ratio;
use crate::sparse::bitmap;
use crate::state::{self, partition};
use crate::{policy, scale, session, slot};

/// Dimensionless Harris Devex weight discrepancy threshold triggering framework rectification.
const DEVEX_RECTIFY_RATIO: f64 = 16.0;

/// Dimensionless PSE drift ratio (`gamma_exact` vs `gamma_stored`) triggering conservative reset.
const PSE_DRIFT_RESET_RATIO: f64 = 64.0;

/// Maximum candidate pivots accumulated before forcing an interval Crossover evaluation.
const INTERVAL_BOUNDARY_CAP: u32 = 64;

/// Deterministic column batch size for chunked initial weight seeding.
const SEED_WEIGHTS_BATCH: u32 = 512;

/// Consecutive stalled Devex intervals before recalling Steepest Edge to check progress.
const DEVEX_STALL_LIMIT: u32 = 3;

/// Consecutive degraded Devex intervals before recalling Steepest Edge.
const DEVEX_DEGRADE_LIMIT: u32 = 2;

/// Minimum allowed primal edge weight floor.
pub(crate) const WEIGHT_FLOOR: f64 = 1.0;

/// Active primal column-selection edge weight arm controlled by [`crossover::Crossover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PricingArm {
    /// Exact Forrest-Goldfarb steepest edge using secondary `B^{-T} alpha` BTRAN.
    SteepestEdge,
    /// Approximate Harris Devex reference framework skipping the secondary BTRAN.
    Devex,
}

impl crossover::Arm for PricingArm {
    const ALL: &'static [PricingArm] = &[PricingArm::SteepestEdge, PricingArm::Devex];

    fn slot(self) -> usize {
        match self {
            PricingArm::SteepestEdge => 0,
            PricingArm::Devex => 1,
        }
    }
}

/// Whether the preceding simplex step happened at a basis refactorization boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepBoundary {
    /// Normal single pivot without intervening refactorization.
    InPlace,
    /// Basis was freshly refactored at this step.
    Refactored,
}

/// Whether edge weights are synchronized with the current basis factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightReset {
    Clean,
    Pending,
}

/// Whether Devex remains eligible under adaptive [`PricingArm`] crossover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DevexEligibility {
    Allowed,
    Barred,
}

/// Whether a pending Devex stall/degrade recall awaits verification from Steepest Edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecallCheck {
    Idle,
    AwaitingSteepestProof,
}

/// Baseline non-degenerate progress rate accumulated while running Steepest Edge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ProgressBaseline {
    work: u64,
    non_degenerate: u64,
    pivots: u64,
}

impl ProgressBaseline {
    fn record(&mut self, work: u64, non_degenerate: u32, pivots: u32) {
        if self.pivots >= 128 {
            self.decay();
        }
        self.work = self.work.saturating_add(work);
        self.non_degenerate = self
            .non_degenerate
            .saturating_add(u64::from(non_degenerate));
        self.pivots = self.pivots.saturating_add(u64::from(pivots));
    }

    fn decay(&mut self) {
        self.work /= 2;
        self.non_degenerate /= 2;
        self.pivots /= 2;
    }
}

/// Work and sparsity counters gathered over one refactorisation / step interval.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct IntervalStats {
    pivots: u32,
    non_degenerate: u32,
    work: u64,
    tau_work: u64,
    tau_nnz: u64,
    rest_nnz: u64,
    alpha_nnz: u64,
}

/// Primal edge-weight table, Devex reference bitmap, and adaptive crossover controller.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EdgeWeights {
    mode: policy::PrimalPricing,
    crossover: crossover::Crossover<PricingArm>,
    interval: IntervalStats,
    pse_baseline: ProgressBaseline,
    tau_heavy_streak: u32,
    devex_stall_streak: u32,
    devex_degrade_streak: u32,
    stall_recalls: u8,
    recall_backoff: u8,
    recall_check: RecallCheck,
    devex_eligibility: DevexEligibility,
    weights: index::Vec<slot::Var, f64>,
    ref_set: bitmap::Bitmap,
    pending_reset: WeightReset,
    scratch_v: Vec<(slot::Var, f64)>,
    update_ops: u64,
    devex_resets: u64,
}

impl EdgeWeights {
    const CROSSOVER_SPEC: crossover::Spec = crossover::Spec {
        probe_steps: 1,
        hold_steps: 8,
        max_hold_steps: 512,
        ewma_shift: 1,
        margin_num: 85,
        margin_den: 100,
    };

    pub(crate) fn new(vars: u32, mode: policy::PrimalPricing) -> EdgeWeights {
        let initial = match mode {
            policy::PrimalPricing::Auto | policy::PrimalPricing::SteepestEdge => {
                PricingArm::SteepestEdge
            }
            policy::PrimalPricing::Devex => PricingArm::Devex,
        };
        let mut weights = index::Vec::new();
        weights.fill(vars, WEIGHT_FLOOR);
        let mut ref_set = bitmap::Bitmap::new(vars);
        for slot in 0..vars {
            ref_set.insert(slot);
        }

        EdgeWeights {
            mode,
            crossover: crossover::Crossover::new(EdgeWeights::CROSSOVER_SPEC, initial),
            interval: IntervalStats::default(),
            pse_baseline: ProgressBaseline::default(),
            tau_heavy_streak: 0,
            devex_stall_streak: 0,
            devex_degrade_streak: 0,
            stall_recalls: 0,
            recall_backoff: 0,
            recall_check: RecallCheck::Idle,
            devex_eligibility: DevexEligibility::Allowed,
            weights,
            ref_set,
            pending_reset: WeightReset::Clean,
            scratch_v: Vec::new(),
            update_ops: 0,
            devex_resets: 0,
        }
    }

    pub(crate) fn footprint(&self) -> u64 {
        (self.weights.len() + self.scratch_v.len()) as u64
    }

    pub(crate) fn values(&self) -> &[f64] {
        self.weights.values()
    }

    pub(crate) fn arm(&self) -> PricingArm {
        match self.mode {
            policy::PrimalPricing::SteepestEdge => PricingArm::SteepestEdge,
            policy::PrimalPricing::Devex => PricingArm::Devex,
            policy::PrimalPricing::Auto => match self.devex_eligibility {
                DevexEligibility::Barred => PricingArm::SteepestEdge,
                DevexEligibility::Allowed => self.crossover.active(),
            },
        }
    }

    pub(crate) fn grow(&mut self, vars: u32) {
        let prev = self.weights.count();
        while self.weights.count() < vars {
            self.weights.push(WEIGHT_FLOOR);
        }
        self.ref_set.resize(vars);
        for slot in prev..vars {
            self.ref_set.insert(slot);
        }
    }

    pub(crate) fn mark_weights_for_reset(&mut self) {
        self.pending_reset = WeightReset::Pending;
    }

    pub(crate) fn has_pending_reset(&self) -> bool {
        self.pending_reset == WeightReset::Pending
    }

    pub(crate) fn take_work_ops(&mut self) -> (u64, u64) {
        (
            std::mem::take(&mut self.update_ops),
            std::mem::take(&mut self.devex_resets),
        )
    }

    /// Seeds column edge weights from scaling column norms (Steepest Edge) or unit Devex weights,
    /// returning column scan operations consumed.
    pub(crate) fn admit_column(&mut self, var: slot::Var, norm_sq: f64) {
        let needed = u32::try_from(var.slot().saturating_add(1)).unwrap_or(u32::MAX);
        self.grow(needed);
        let weight = match self.arm() {
            PricingArm::Devex => {
                if let Ok(bit) = u32::try_from(var.slot()) {
                    self.ref_set.insert(bit);
                }
                WEIGHT_FLOOR
            }
            PricingArm::SteepestEdge => {
                if norm_sq.is_finite() {
                    (1.0 + norm_sq).max(WEIGHT_FLOOR)
                } else {
                    WEIGHT_FLOOR
                }
            }
        };
        if let Some(dst) = self.weights.get_mut(var) {
            *dst = weight;
        }
    }

    pub(crate) fn seed_weights_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::ColumnScope<'_>,
    ) -> Result<u64, session::InvariantError> {
        let mut scan_ops = 0_u64;
        let mut next_idx = 0_u32;
        loop {
            let (ops, done) =
                self.seed_weights_chunk_scoped(scaling, state, scope, &mut next_idx)?;
            scan_ops = scan_ops.saturating_add(ops);
            if done {
                return Ok(scan_ops);
            }
        }
    }

    /// Seeds initial edge weights for one deterministic chunk starting at `*next_idx`, returning
    /// `(scan_ops, finished)`.
    pub(crate) fn seed_weights_chunk_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::ColumnScope<'_>,
        next_idx: &mut u32,
    ) -> Result<(u64, bool), session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_weights::seed_weights",
        };
        let vars = state.partition().vars();
        let structurals_u32 = scaling.structurals();
        let structurals = structurals_u32 as usize;
        if *next_idx == 0 {
            self.grow(vars);
            self.pending_reset = WeightReset::Clean;
            if self.arm() == PricingArm::Devex {
                self.ref_set.clear();
            }
        }

        let cand_len = scope.candidate_len(vars, structurals_u32);
        let end = next_idx.saturating_add(SEED_WEIGHTS_BATCH).min(cand_len);
        let mut scan_ops = 0_u64;
        let mut touched = 0_u64;

        match self.arm() {
            PricingArm::Devex => {
                let sides = state.partition().side_slice();
                for pos in *next_idx..end {
                    let Some(var) = scope.candidate_var(pos, structurals_u32) else {
                        continue;
                    };
                    let slot = var.slot();
                    if slot < structurals && !scope.allows(var, structurals_u32) {
                        continue;
                    }
                    if sides.get(slot).copied().unwrap_or(0) != 0
                        && let Ok(bit) = u32::try_from(slot)
                    {
                        self.ref_set.insert(bit);
                    }
                    if let Some(dst) = self.weights.get_mut(var) {
                        *dst = WEIGHT_FLOOR;
                    }
                    scan_ops = scan_ops.saturating_add(1);
                    touched = touched.saturating_add(1);
                }
                if end >= cand_len {
                    self.devex_resets = self.devex_resets.saturating_add(1);
                }
            }
            PricingArm::SteepestEdge => {
                let by_col = scaling.by_column();
                for pos in *next_idx..end {
                    let Some(var) = scope.candidate_var(pos, structurals_u32) else {
                        continue;
                    };
                    let slot = var.slot();
                    if slot < structurals && !scope.allows(var, structurals_u32) {
                        continue;
                    }
                    let w = if slot < structurals {
                        let col = u32::try_from(slot).map_err(|_| missing)?;
                        let (_, vals) = by_col.line_slices(col).ok_or(missing)?;
                        let norm_sq: f64 = vals.iter().map(|&v| v * v).sum();
                        scan_ops = scan_ops.saturating_add(vals.len() as u64 + 1);
                        if norm_sq.is_finite() {
                            (1.0 + norm_sq).max(WEIGHT_FLOOR)
                        } else {
                            WEIGHT_FLOOR
                        }
                    } else {
                        scan_ops = scan_ops.saturating_add(1);
                        2.0
                    };
                    if let Some(dst) = self.weights.get_mut(var) {
                        *dst = w;
                    }
                    touched = touched.saturating_add(1);
                }
            }
        }
        self.update_ops = self.update_ops.saturating_add(touched);
        *next_idx = end;
        Ok((scan_ops, end >= cand_len))
    }

    /// Updates PSE or Devex column weights immediately BEFORE LU eta update while `basis`
    /// still holds `B_old` (`workspace.column()` = `alpha`, `workspace.row()` = `v_N`), confining
    /// updates and resets to `scope` and returning scan operations performed.
    pub(crate) fn update_after_pivot_scoped(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &state::State,
        entering: slot::Var,
        leaving: (slot::Position, slot::Var, f64),
        scope: partition::ColumnScope<'_>,
    ) -> Result<u64, session::InvariantError> {
        let (pos, leaving_var, alpha_p) = leaving;
        let arm = self.arm();
        let update_before = self.update_ops;
        let mut step_scans = 0_u64;

        if self.pending_reset == WeightReset::Pending {
            self.pending_reset = WeightReset::Clean;
            match arm {
                PricingArm::SteepestEdge => {
                    step_scans =
                        step_scans.saturating_add(self.seed_weights_scoped(scaling, state, scope)?);
                }
                PricingArm::Devex => {
                    step_scans = step_scans.saturating_add(self.rectify_devex_scoped(state, scope));
                }
            }
        }

        let alpha_nnz = basis.workspace().column().count() as u64;
        let row_nnz = basis.workspace().row().count() as u64;
        let (tau_work, tau_nnz, update_scans) = match arm {
            PricingArm::SteepestEdge => {
                let (tau_ops, scans) = self.update_pse(
                    basis,
                    scaling,
                    state,
                    entering,
                    (pos, leaving_var, alpha_p),
                    scope,
                )?;
                let nnz = basis.workspace().row().count() as u64;
                (tau_ops, nnz, scans)
            }
            PricingArm::Devex => {
                let scans =
                    self.update_devex(basis, state, entering, (leaving_var, alpha_p), scope)?;
                (0, 0, scans)
            }
        };
        step_scans = step_scans.saturating_add(update_scans);

        if let Some(w) = self.weights.get_mut(entering) {
            *w = WEIGHT_FLOOR;
        }

        let work_delta = step_scans
            .saturating_add(self.update_ops.saturating_sub(update_before))
            .saturating_add(tau_work)
            .saturating_add(alpha_nnz)
            .max(1);
        self.interval.pivots = self.interval.pivots.saturating_add(1);
        self.interval.work = self.interval.work.saturating_add(work_delta);
        self.interval.tau_work = self.interval.tau_work.saturating_add(tau_work);
        self.interval.tau_nnz = self.interval.tau_nnz.saturating_add(tau_nnz);
        self.interval.rest_nnz = self.interval.rest_nnz.saturating_add(row_nnz);
        self.interval.alpha_nnz = self.interval.alpha_nnz.saturating_add(alpha_nnz);
        Ok(step_scans)
    }

    /// Evaluates adaptive [`crossover::Crossover`] switching between Steepest Edge and Devex across
    /// interval boundaries, returning scan operations performed if weights reseeded or rectified.
    #[cfg(test)]
    pub(crate) fn observe_crossover_step(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        step_class: ratio::StepClass,
        boundary: StepBoundary,
    ) -> Result<u64, session::InvariantError> {
        self.observe_crossover_step_scoped(
            scaling,
            state,
            step_class,
            boundary,
            partition::ColumnScope::All,
        )
    }

    pub(crate) fn observe_crossover_step_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        step_class: ratio::StepClass,
        boundary: StepBoundary,
        scope: partition::ColumnScope<'_>,
    ) -> Result<u64, session::InvariantError> {
        if step_class == ratio::StepClass::Positive {
            self.interval.non_degenerate = self.interval.non_degenerate.saturating_add(1);
        }
        let is_refactored = boundary == StepBoundary::Refactored;
        if self.mode != policy::PrimalPricing::Auto
            || self.devex_eligibility == DevexEligibility::Barred
        {
            if is_refactored {
                self.interval = IntervalStats::default();
            }
            return Ok(0);
        }
        let close = if is_refactored {
            self.interval.pivots >= 32
        } else {
            self.interval.pivots >= INTERVAL_BOUNDARY_CAP
        };
        if !close {
            return Ok(0);
        }

        let interval = std::mem::take(&mut self.interval);
        let rows = scaling.rows();
        let row_budget = u64::from(interval.pivots).saturating_mul(u64::from(rows));
        let dense_qualifies = interval.tau_nnz > interval.rest_nnz
            && interval.tau_work.saturating_mul(2) >= interval.work
            && interval.alpha_nnz.saturating_mul(4) >= row_budget
            && interval
                .tau_nnz
                .saturating_add(interval.alpha_nnz)
                .saturating_mul(2)
                >= row_budget
            && interval.tau_work >= row_budget;
        let edge_dominated = interval.tau_work > 0
            && interval.tau_work.saturating_mul(4) >= interval.work.saturating_mul(3)
            && interval.tau_nnz > interval.rest_nnz
            && interval.tau_work >= row_budget;
        let tau_heavy = interval.pivots >= 32 && (dense_qualifies || edge_dominated);

        let executed = self.arm();
        if executed == PricingArm::SteepestEdge {
            self.pse_baseline
                .record(interval.work, interval.non_degenerate, interval.pivots);
            if self.recall_check == RecallCheck::AwaitingSteepestProof {
                self.recall_check = RecallCheck::Idle;
                if interval.non_degenerate > 0 && !tau_heavy {
                    self.stall_recalls = self.stall_recalls.saturating_add(1);
                    if u32::from(self.stall_recalls) >= DEVEX_DEGRADE_LIMIT {
                        self.devex_eligibility = DevexEligibility::Barred;
                        self.crossover.reseed(PricingArm::SteepestEdge);
                        self.tau_heavy_streak = 0;
                        return Ok(0);
                    }
                } else {
                    self.recall_backoff = self.recall_backoff.saturating_add(1).min(5);
                    if tau_heavy || interval.non_degenerate == 0 {
                        let obs = crossover::Observation {
                            work: interval.work,
                            steps: interval.pivots.max(1),
                        };
                        let _ = self.crossover.observe_arm(executed, obs);
                        self.crossover.recall_with_backoff(PricingArm::Devex);
                        let scans = self.rectify_devex_scoped(state, scope);
                        self.tau_heavy_streak = 0;
                        self.devex_stall_streak = 0;
                        self.devex_degrade_streak = 0;
                        return Ok(scans);
                    }
                }
            }
            self.tau_heavy_streak = if tau_heavy {
                self.tau_heavy_streak.saturating_add(1)
            } else {
                0
            };
            self.devex_stall_streak = 0;
            self.devex_degrade_streak = 0;
        } else {
            self.tau_heavy_streak = 0;
            self.devex_stall_streak = if interval.non_degenerate == 0 {
                self.devex_stall_streak.saturating_add(1)
            } else {
                0
            };
            let degraded =
                self.pse_baseline.pivots >= 32 && self.pse_baseline.non_degenerate > 0 && {
                    let d_work = u128::from(interval.work);
                    let d_nondeg = u128::from(interval.non_degenerate);
                    let d_piv = u128::from(interval.pivots);
                    let s_piv = u128::from(self.pse_baseline.pivots);
                    let s_nondeg = u128::from(self.pse_baseline.non_degenerate);
                    let s_work = u128::from(self.pse_baseline.work);
                    d_nondeg.saturating_mul(s_piv).saturating_mul(2)
                        < s_nondeg.saturating_mul(d_piv)
                        && d_work.saturating_mul(s_nondeg)
                            > s_work.saturating_mul(d_nondeg.max(1)).saturating_mul(2)
                };
            self.devex_degrade_streak = if degraded {
                self.devex_degrade_streak.saturating_add(1)
            } else {
                0
            };

            let stall_limit = DEVEX_STALL_LIMIT << self.recall_backoff;
            let degrade_limit = DEVEX_DEGRADE_LIMIT << self.recall_backoff;
            if self.devex_stall_streak >= stall_limit || self.devex_degrade_streak >= degrade_limit
            {
                self.devex_stall_streak = 0;
                self.devex_degrade_streak = 0;
                self.recall_check = RecallCheck::AwaitingSteepestProof;
                self.crossover.recall_with_backoff(PricingArm::SteepestEdge);
                self.pse_baseline.decay();
                return self.seed_weights_scoped(scaling, state, scope);
            }
        }

        let obs = crossover::Observation {
            work: interval.work,
            steps: interval.pivots.max(1),
        };
        let next = self.crossover.observe_arm(executed, obs);
        match (executed, next) {
            (PricingArm::SteepestEdge, PricingArm::Devex) => {
                if matches!(
                    self.crossover.phase(),
                    crossover::Phase::Probe {
                        candidate: PricingArm::Devex,
                        ..
                    }
                ) && (self.tau_heavy_streak < 3 || !tau_heavy)
                {
                    self.crossover.defer_probe();
                    return Ok(0);
                }
                Ok(self.rectify_devex_scoped(state, scope))
            }
            (PricingArm::Devex, PricingArm::SteepestEdge) => {
                self.seed_weights_scoped(scaling, state, scope)
            }
            _ => Ok(0),
        }
    }

    fn update_pse(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &state::State,
        entering: slot::Var,
        (_, leaving_var, alpha_p): (slot::Position, slot::Var, f64),
        scope: partition::ColumnScope<'_>,
    ) -> Result<(u64, u64), session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_weights::update_pse",
        };
        let (gamma_e_exact, col_scans) = {
            let col = basis.workspace().column();
            let norm_sq: f64 = col.entries().map(|(_, a)| a * a).sum();
            ((1.0 + norm_sq).max(WEIGHT_FLOOR), col.count() as u64)
        };
        let gamma_e_stored = self.weights.get(entering).copied().unwrap_or(WEIGHT_FLOOR);
        if !gamma_e_exact.is_finite()
            || !gamma_e_stored.is_finite()
            || (gamma_e_exact / gamma_e_stored > PSE_DRIFT_RESET_RATIO && gamma_e_stored > 2.0)
        {
            self.pending_reset = WeightReset::Pending;
        }

        basis
            .workspace()
            .row()
            .copy_entries_into(&mut self.scratch_v)?;
        let priced_before = basis.workspace().priced_total();
        basis.btran_tau_for_pse()?;
        let tau_count = basis.workspace().column().count() as u64;
        basis.price_tau_for_pse_scoped(scaling, state, scope)?;
        let priced_ops = basis
            .workspace()
            .priced_total()
            .saturating_sub(priced_before)
            .saturating_add(tau_count);

        let inv_p = 1.0 / alpha_p;
        let inv_p_sq = inv_p * inv_p;
        if let Some(dst) = self.weights.get_mut(leaving_var) {
            let next = (gamma_e_exact * inv_p_sq)
                .max(1.0 + inv_p_sq)
                .max(WEIGHT_FLOOR);
            *dst = if next.is_finite() { next } else { WEIGHT_FLOOR };
        }

        let u_row = basis.workspace().row();
        for &(var, v_j) in &self.scratch_v {
            if var == entering || var == leaving_var {
                continue;
            }
            let r_j = v_j * inv_p;
            let t_j = u_row.value(var).unwrap_or(0.0);
            let slot_w = self.weights.get_mut(var).ok_or(missing)?;
            let updated = (*slot_w - 2.0 * r_j * t_j + r_j * r_j * gamma_e_exact)
                .max(1.0 + r_j * r_j)
                .max(WEIGHT_FLOOR);
            *slot_w = if updated.is_finite() {
                updated
            } else {
                WEIGHT_FLOOR
            };
        }
        self.update_ops = self
            .update_ops
            .saturating_add(self.scratch_v.len() as u64 + 1);
        Ok((priced_ops, col_scans))
    }

    fn update_devex(
        &mut self,
        basis: &basis::Basis,
        state: &state::State,
        entering: slot::Var,
        (leaving_var, alpha_p): (slot::Var, f64),
        scope: partition::ColumnScope<'_>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_weights::update_devex",
        };
        let partition = state.partition();
        let col = basis.workspace().column();
        let mut s_ref = if self
            .ref_set
            .contains(u32::try_from(entering.slot()).unwrap_or(u32::MAX))
        {
            1.0
        } else {
            0.0
        };
        for (pos, alpha) in col.entries() {
            let basic = partition.basic_at(pos)?;
            if self
                .ref_set
                .contains(u32::try_from(basic.slot()).unwrap_or(u32::MAX))
            {
                s_ref += alpha * alpha;
            }
        }
        let col_scans = col.count() as u64;

        let w_e = self.weights.get(entering).copied().unwrap_or(WEIGHT_FLOOR);
        if !s_ref.is_finite()
            || !w_e.is_finite()
            || s_ref <= 0.0
            || s_ref > DEVEX_RECTIFY_RATIO * w_e
            || w_e > DEVEX_RECTIFY_RATIO * s_ref
        {
            return Ok(col_scans.saturating_add(self.rectify_devex_scoped(state, scope)));
        }

        let inv_p = 1.0 / alpha_p;
        if let Some(dst) = self.weights.get_mut(leaving_var) {
            let next = (s_ref * inv_p * inv_p).max(WEIGHT_FLOOR);
            *dst = if next.is_finite() { next } else { WEIGHT_FLOOR };
        }

        let row = basis.workspace().row();
        for (var, v_j) in row.entries() {
            if var == entering || var == leaving_var {
                continue;
            }
            let r_j = v_j * inv_p;
            let bound = (r_j * r_j * s_ref).max(WEIGHT_FLOOR);
            let dst = self.weights.get_mut(var).ok_or(missing)?;
            if bound.is_finite() && bound > *dst {
                *dst = bound;
            }
        }
        self.update_ops = self.update_ops.saturating_add(row.count() as u64 + 1);
        Ok(col_scans)
    }

    pub(crate) fn rectify_devex_scoped(
        &mut self,
        state: &state::State,
        scope: partition::ColumnScope<'_>,
    ) -> u64 {
        self.ref_set.clear();
        let sides = state.partition().side_slice();
        let vars = state.partition().vars();
        let structurals = state.partition().structurals();
        let touched = match scope {
            partition::ColumnScope::WorkingSet {
                structurals: active_struct,
                ..
            } => {
                for &var in active_struct {
                    let slot = var.slot();
                    if sides.get(slot).copied().unwrap_or(0) != 0
                        && let Ok(bit) = u32::try_from(slot)
                    {
                        self.ref_set.insert(bit);
                    }
                    if let Some(w) = self.weights.get_mut(var) {
                        *w = WEIGHT_FLOOR;
                    }
                }
                for slot in structurals..vars {
                    let var = slot::Var::from_slot(slot);
                    if sides.get(slot as usize).copied().unwrap_or(0) != 0 {
                        self.ref_set.insert(slot);
                    }
                    if let Some(w) = self.weights.get_mut(var) {
                        *w = WEIGHT_FLOOR;
                    }
                }
                u64::try_from(active_struct.len())
                    .unwrap_or(u64::MAX)
                    .saturating_add(u64::from(vars.saturating_sub(structurals)))
            }
            partition::ColumnScope::All | partition::ColumnScope::Mask(_) => {
                for (slot, &side) in sides.iter().take(vars as usize).enumerate() {
                    if side != 0 {
                        self.ref_set.insert(u32::try_from(slot).unwrap_or(u32::MAX));
                    }
                }
                self.weights.values_mut().fill(WEIGHT_FLOOR);
                u64::from(vars)
            }
        };
        self.update_ops = self.update_ops.saturating_add(touched);
        self.devex_resets = self.devex_resets.saturating_add(1);
        touched
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::index::Key as _;
    use crate::model::{builder, fixture, row};
    use crate::primal::{acceptance, pricing, ratio, weights};
    use crate::state::partition;
    use crate::{basis, counter, policy, scale, slot, state};

    #[test]
    fn devex_weights_update_monotonically_and_rectify_on_drift() {
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 10)).unwrap();
        let x1 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x0, 2), (x1, 3)]), row::Range::AtMost(10))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, -1), (x1, -2)])).unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut cnt = counter::Counters::default();
        let vars = st.partition().vars();
        let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::Devex);
        let mut adapter = acceptance::PricingAdapter::new(&mut pr, vars);
        assert!(
            bs.refactor(&mut st, &scaling, &mut cnt, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );

        let flips: Vec<slot::Var> = [x0, x1]
            .into_iter()
            .map(slot::Var::from)
            .filter(|&v| st.partition().status(v).ok() == Some(partition::Status::Upper))
            .collect();
        if !flips.is_empty() {
            bs.ftran_flip(&scaling, &st, &flips).unwrap();
            let _ = st.placement().flip(&flips, bs.workspace().flip()).unwrap();
        }
        bs.recompute_primals(&scaling, &mut st).unwrap();
        let _ = bs.recompute_duals(&mut st, &scaling).unwrap();
        pr.seed_weights_scoped(&scaling, &st, partition::ColumnScope::All)
            .unwrap();
        assert_eq!(pr.take_work_ops().devex_resets, 1);

        let pos0 = slot::Position::from_slot(0);
        let x0_var: slot::Var = x0.into();
        let leaving = st.partition().basic_at(pos0).unwrap();
        bs.ftran_column(&scaling, x0_var).unwrap();
        let alpha_p = bs.workspace().column().value(pos0).unwrap();
        bs.btran_unit(pos0).unwrap();
        bs.price_indexed_scoped(&scaling, &st, partition::ColumnScope::All)
            .unwrap();
        st.placement()
            .pivot(
                pos0,
                x0_var,
                bs.workspace().column(),
                partition::Status::Lower,
            )
            .unwrap();
        let theta_d = st.price().reduced(x0_var).unwrap() / alpha_p;
        {
            let ws = bs.workspace();
            st.step_duals_primal(theta_d, ws.rho(), ws.row(), (x0_var, leaving))
                .unwrap();
        }
        pr.update_after_pivot_scoped(
            &mut bs,
            &scaling,
            &st,
            x0_var,
            (pos0, leaving, alpha_p),
            partition::ColumnScope::All,
        )
        .unwrap();
        let w_leaving = *pr.weights_ref().weights.get(leaving).unwrap();
        assert!(w_leaving >= 1.0 && w_leaving.is_finite());

        let x1_var: slot::Var = x1.into();
        if let Some(w) = pr.weights_mut().weights.get_mut(x1_var) {
            *w = 1e6;
        }
        let _ = bs.primal_exchange(pos0, x0_var).unwrap();
        let pos0_var = st.partition().basic_at(pos0).unwrap();
        bs.ftran_column(&scaling, x1_var).unwrap();
        let alpha_1 = bs.workspace().column().value(pos0).unwrap();
        bs.btran_unit(pos0).unwrap();
        bs.price_indexed_scoped(&scaling, &st, partition::ColumnScope::All)
            .unwrap();
        st.placement()
            .pivot(
                pos0,
                x1_var,
                bs.workspace().column(),
                partition::Status::Lower,
            )
            .unwrap();
        pr.update_after_pivot_scoped(
            &mut bs,
            &scaling,
            &st,
            x1_var,
            (pos0, pos0_var, alpha_1),
            partition::ColumnScope::All,
        )
        .unwrap();
        assert_eq!(pr.take_work_ops().devex_resets, 1);
        assert_eq!(*pr.weights_ref().weights.get(x1_var).unwrap(), 1.0);
    }

    #[test]
    fn crossover_recall_check_backs_off_and_returns_to_devex_on_steepest_stall() {
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 10)).unwrap();
        let x1 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtMost(10))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, -1), (x1, -1)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let st = state::State::slack(&model, &scaling);
        let vars = st.partition().vars();

        let mut ew = weights::EdgeWeights::new(vars, policy::PrimalPricing::Auto);
        assert_eq!(ew.arm(), weights::PricingArm::SteepestEdge);

        let heavy = weights::IntervalStats {
            pivots: 64,
            non_degenerate: 32,
            work: 1_000_000,
            tau_work: 900_000,
            tau_nnz: 1_000,
            rest_nnz: 100,
            alpha_nnz: 100,
        };
        for _ in 0..16 {
            ew.interval = heavy;
            ew.observe_crossover_step(
                &scaling,
                &st,
                ratio::StepClass::Positive,
                weights::StepBoundary::InPlace,
            )
            .unwrap();
            if ew.arm() == weights::PricingArm::Devex {
                break;
            }
        }
        assert_eq!(ew.arm(), weights::PricingArm::Devex);

        ew.interval = weights::IntervalStats {
            pivots: 64,
            non_degenerate: 32,
            work: 10_000,
            ..weights::IntervalStats::default()
        };
        ew.observe_crossover_step(
            &scaling,
            &st,
            ratio::StepClass::Positive,
            weights::StepBoundary::InPlace,
        )
        .unwrap();
        assert_eq!(ew.arm(), weights::PricingArm::Devex);

        for _ in 0..weights::DEVEX_STALL_LIMIT {
            ew.interval = weights::IntervalStats {
                pivots: 64,
                non_degenerate: 0,
                work: 10_000,
                ..weights::IntervalStats::default()
            };
            ew.observe_crossover_step(
                &scaling,
                &st,
                ratio::StepClass::Degenerate,
                weights::StepBoundary::InPlace,
            )
            .unwrap();
        }
        assert_eq!(ew.arm(), weights::PricingArm::SteepestEdge);
        assert_eq!(ew.recall_check, weights::RecallCheck::AwaitingSteepestProof);

        ew.interval = weights::IntervalStats {
            pivots: 64,
            non_degenerate: 0,
            work: 500_000,
            tau_work: 400_000,
            tau_nnz: 500,
            rest_nnz: 100,
            alpha_nnz: 50,
        };
        ew.observe_crossover_step(
            &scaling,
            &st,
            ratio::StepClass::Degenerate,
            weights::StepBoundary::InPlace,
        )
        .unwrap();
        assert_eq!(ew.arm(), weights::PricingArm::Devex);
        assert_eq!(ew.devex_eligibility, weights::DevexEligibility::Allowed);
        assert_eq!(ew.recall_backoff, 1);
    }
}
