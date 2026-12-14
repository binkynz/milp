//! Primal edge-weight maintenance and deterministic segmented partial pricing (`CHUZC`).
//!
//! Supports exact Goldfarb-Reid / Forrest-Goldfarb Primal Steepest Edge (`gamma_j = 1 + ||B^{-1} a_j||^2`),
//! Harris Primal Devex approximate reference weights, adaptive `Crossover<PricingArm>` switching,
//! canonical `(score.total_cmp, var.slot())` tie breaking, Bland strict smallest-index selection,
//! and optional column active-set masking (`ColumnFilter`).
//!
//! # References
//!
//! - Donald Goldfarb, John K. Reid (1977). A practicable steepest-edge simplex algorithm. Mathematical Programming 12(1):361-371.
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1):341-374.
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.

use milp_core::clock;

use crate::basis::{self, verification};
use crate::index::{self, Key as _};
use crate::primal::ratio;
use crate::session::basis::crossover;
use crate::sparse::bitmap;
use crate::state::{self, partition};
use crate::{policy, scale, session, slot};

/// Bounded shortlist cache size kept warm across cyclic partial pricing slices.
const SHORTLIST_CAP: usize = 32;

/// Maximum shortlist pivots served between consecutive cyclic partial-pricing slice refreshes.
const SHORTLIST_AGE_CAP: u32 = 8;

/// Minimum cyclic pricing slice length (smoothly switches to full single-pass below `256` vars).
const MIN_SLICE_LEN: u32 = 256;

/// Target number of segments (`n / 16`) per cyclic step on large models.
const SLICE_DIVISOR: u32 = 16;

/// Dimensionless Harris Devex weight discrepancy threshold triggering framework rectification.
const DEVEX_RECTIFY_RATIO: f64 = 16.0;

/// Dimensionless PSE drift ratio (`gamma_exact` vs `gamma_stored`) triggering conservative reset.
const PSE_DRIFT_RESET_RATIO: f64 = 64.0;

/// Minimum allowed primal edge weight floor.
const WEIGHT_FLOOR: f64 = 1.0;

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

/// Optional column subset restriction applied during primal pricing (supporting outer column sifting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ColumnFilter<'a> {
    /// Price every eligible nonbasic structural column and row logical variable.
    #[default]
    All,
    /// Price only variables allowed by `mask` (`slot >= structurals` logicals stay eligible when `mask`
    /// has length equal to structural column count).
    Active(&'a [bool]),
}

impl<'a> ColumnFilter<'a> {
    #[inline]
    pub(crate) fn from_slice(mask: Option<&'a [bool]>) -> ColumnFilter<'a> {
        match mask {
            Some(slice) => ColumnFilter::Active(slice),
            None => ColumnFilter::All,
        }
    }

    #[inline]
    pub(crate) fn allows(self, var: slot::Var, structurals: u32) -> bool {
        match self {
            ColumnFilter::All => true,
            ColumnFilter::Active(mask) => {
                let slot = var.slot();
                match mask.get(slot).copied() {
                    Some(allowed) => allowed,
                    None => slot >= structurals as usize,
                }
            }
        }
    }
}

/// Selected entering nonbasic variable with directional sign.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entering {
    pub(crate) var: slot::Var,
    pub(crate) side: partition::Status,
    pub(crate) sign: ratio::MovementSign,
    pub(crate) reduced: f64,
}

/// Outcome of one segmented pricing slice or sweep.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PickOutcome {
    /// Selected an improving entering variable.
    Found(Entering),
    /// Completed a full cyclic revolution without finding any improving candidate.
    Optimal,
    /// Deterministic clock budget expired mid-sweep (exact `(cursor, sweep_remaining)` saved).
    Budget,
}

/// Environment passed into [`Pricing::pick_entering`].
pub(crate) struct PickEnv<'a> {
    pub(crate) state: &'a state::State,
    pub(crate) structurals: u32,
    pub(crate) dual_tol: f64,
    pub(crate) polish: ratio::PolishMode,
    pub(crate) retry_guard: Option<verification::RetryDualGuard<'a>>,
}

/// Maximum candidate pivots accumulated before forcing an interval Crossover evaluation.
const INTERVAL_BOUNDARY_CAP: u32 = 64;

/// Consecutive stalled Devex intervals before recalling Steepest Edge to check progress.
const DEVEX_STALL_LIMIT: u32 = 3;

/// Whether a pending Devex stall/degrade recall awaits verification from Steepest Edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecallCheck {
    Idle,
    AwaitingSteepestProof,
}

/// Consecutive degraded Devex intervals before recalling Steepest Edge.
const DEVEX_DEGRADE_LIMIT: u32 = 2;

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

/// Primal edge-weight table, Devex reference bitmap, shortlist cache, and deterministic cyclic cursor.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Pricing {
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
    devex_barred: bool,
    weights: index::Vec<slot::Var, f64>,
    ref_set: bitmap::Bitmap,
    shortlist: Vec<slot::Var>,
    tabu_cols: Vec<slot::Var>,
    shortlist_age: u32,
    cursor: u32,
    sweep_remaining: u32,
    pending_reset: bool,
    scratch_v: Vec<(slot::Var, f64)>,
    scan_ops: u64,
    update_ops: u64,
    devex_resets: u64,
}

impl Pricing {
    const CROSSOVER_SPEC: crossover::Spec = crossover::Spec {
        probe_steps: 1,
        hold_steps: 8,
        max_hold_steps: 512,
        ewma_shift: 1,
        margin_num: 85,
        margin_den: 100,
    };

    pub(crate) fn new(vars: u32, mode: policy::PrimalPricing) -> Pricing {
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

        Pricing {
            mode,
            crossover: crossover::Crossover::new(Pricing::CROSSOVER_SPEC, initial),
            interval: IntervalStats::default(),
            pse_baseline: ProgressBaseline::default(),
            tau_heavy_streak: 0,
            devex_stall_streak: 0,
            devex_degrade_streak: 0,
            stall_recalls: 0,
            recall_backoff: 0,
            recall_check: RecallCheck::Idle,
            devex_barred: false,
            weights,
            ref_set,
            shortlist: Vec::with_capacity(SHORTLIST_CAP),
            tabu_cols: Vec::new(),
            shortlist_age: 0,
            cursor: 0,
            sweep_remaining: vars,
            pending_reset: false,
            scratch_v: Vec::new(),
            scan_ops: 0,
            update_ops: 0,
            devex_resets: 0,
        }
    }

    pub(crate) fn footprint(&self) -> u64 {
        (self.weights.len() + self.shortlist.len() + self.scratch_v.len()) as u64
    }

    pub(crate) fn arm(&self) -> PricingArm {
        match self.mode {
            policy::PrimalPricing::SteepestEdge => PricingArm::SteepestEdge,
            policy::PrimalPricing::Devex => PricingArm::Devex,
            policy::PrimalPricing::Auto => {
                if self.devex_barred {
                    PricingArm::SteepestEdge
                } else {
                    self.crossover.active()
                }
            }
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
        self.reset_sweep(vars);
        self.shortlist.clear();
    }

    pub(crate) fn invalidate_shortlist(&mut self, vars: u32) {
        self.shortlist.clear();
        self.shortlist_age = 0;
        self.reset_sweep(vars);
    }

    pub(crate) fn mark_tabu_col(&mut self, var: slot::Var) {
        if !self.tabu_cols.contains(&var) {
            self.tabu_cols.push(var);
        }
    }

    pub(crate) fn clear_tabu_cols(&mut self) {
        self.tabu_cols.clear();
    }

    pub(crate) fn has_tabu_cols(&self) -> bool {
        !self.tabu_cols.is_empty()
    }
    pub(crate) fn reset_sweep(&mut self, vars: u32) {
        self.sweep_remaining = vars;
        if vars > 0 {
            self.cursor %= vars;
        } else {
            self.cursor = 0;
        }
    }

    pub(crate) fn mark_weights_for_reset(&mut self) {
        self.pending_reset = true;
    }

    pub(crate) fn take_work_ops(&mut self) -> (u64, u64, u64) {
        (
            std::mem::take(&mut self.scan_ops),
            std::mem::take(&mut self.update_ops),
            std::mem::take(&mut self.devex_resets),
        )
    }

    /// Seeds initial column edge weights from scaling column norms (for slack/cold starts) or
    /// unit Devex reference weights when Devex is active.
    pub(crate) fn seed_weights(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        let vars = state.partition().vars();
        self.grow(vars);
        self.shortlist.clear();
        self.shortlist_age = 0;
        self.tabu_cols.clear();
        self.reset_sweep(vars);
        self.pending_reset = false;

        let arm = self.arm();
        match arm {
            PricingArm::Devex => {
                self.rectify_devex(state);
            }
            PricingArm::SteepestEdge => {
                let by_col = scaling.by_column();
                let structurals = scaling.structurals() as usize;
                for slot in 0..vars {
                    let var = slot::Var::from_slot(slot);
                    let w = if (slot as usize) < structurals {
                        let (_, vals) =
                            by_col.line_slices(slot).ok_or(session::InvariantError {
                                at: "primal_pricing::seed_weights",
                            })?;
                        let norm_sq: f64 = vals.iter().map(|&v| v * v).sum();
                        self.scan_ops = self.scan_ops.saturating_add(vals.len() as u64 + 1);
                        if norm_sq.is_finite() {
                            (1.0 + norm_sq).max(WEIGHT_FLOOR)
                        } else {
                            WEIGHT_FLOOR
                        }
                    } else {
                        2.0
                    };
                    if let Some(dst) = self.weights.get_mut(var) {
                        *dst = w;
                    }
                }
                self.update_ops = self.update_ops.saturating_add(u64::from(vars));
            }
        }
        Ok(())
    }

    /// Selects an improving entering nonbasic candidate using deterministic segmented cyclic
    /// pricing + shortlist cache under [`PolishMode::Standard`], or smallest-index rule under
    /// [`PolishMode::BlandStrict`].
    pub(crate) fn pick_entering(
        &mut self,
        env: PickEnv<'_>,
        filter: ColumnFilter<'_>,
        clock: &mut clock::DetClock,
        mut poll_budget: impl FnMut(&mut clock::DetClock) -> bool,
    ) -> Result<PickOutcome, session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_pricing::pick_entering",
        };
        let total_vars = env.state.partition().vars();
        if total_vars == 0 {
            return Ok(PickOutcome::Optimal);
        }

        if env.polish == ratio::PolishMode::BlandStrict {
            return self.pick_bland(env, filter);
        }

        let domain = env.state.domain();
        let table = ScoreTable {
            state: env.state,
            sides: env.state.partition().side_slice(),
            reduced: env.state.price().reduced_slice(),
            weights: self.weights.values(),
            primals: env.state.primal().values(),
            domain,
            fixed: domain.fixed_bitmap(),
            retry_guard: env.retry_guard,
        };
        if table.sides.len() < total_vars as usize
            || table.reduced.len() < total_vars as usize
            || table.weights.len() < total_vars as usize
            || table.primals.len() < total_vars as usize
        {
            return Err(missing);
        }

        let mut best: Option<(Entering, f64)> = None;
        let mut refreshed = [slot::Var::from_slot(0); SHORTLIST_CAP];
        let mut refreshed_scores = [0.0_f64; SHORTLIST_CAP];
        let mut refreshed_len = 0_usize;

        for &var in &self.shortlist {
            self.scan_ops = self.scan_ops.saturating_add(1);
            if !filter.allows(var, env.structurals) || self.tabu_cols.contains(&var) {
                continue;
            }
            if let Some((cand, score)) = score_candidate(var, &table, env.dual_tol)? {
                update_best(&mut best, cand, score);
                insert_ranked(
                    &mut refreshed,
                    &mut refreshed_scores,
                    &mut refreshed_len,
                    var,
                    score,
                );
            }
        }

        if self.shortlist_age < SHORTLIST_AGE_CAP
            && let Some((winner, _)) = best
        {
            self.shortlist_age = self.shortlist_age.saturating_add(1);
            self.sync_shortlist(&refreshed, refreshed_len);
            return Ok(PickOutcome::Found(winner));
        }
        self.shortlist_age = 0;

        let slice_len = ((total_vars.saturating_add(SLICE_DIVISOR - 1)) / SLICE_DIVISOR)
            .max(MIN_SLICE_LEN)
            .min(total_vars);

        while self.sweep_remaining > 0 {
            let chunk = self.sweep_remaining.min(slice_len);
            for _ in 0..chunk {
                let slot = self.cursor;
                self.cursor = if slot + 1 >= total_vars { 0 } else { slot + 1 };
                self.sweep_remaining = self.sweep_remaining.saturating_sub(1);
                self.scan_ops = self.scan_ops.saturating_add(1);

                let var = slot::Var::from_slot(slot);
                if !filter.allows(var, env.structurals) || self.tabu_cols.contains(&var) {
                    continue;
                }
                if let Some((cand, score)) = score_candidate(var, &table, env.dual_tol)? {
                    update_best(&mut best, cand, score);
                    insert_ranked(
                        &mut refreshed,
                        &mut refreshed_scores,
                        &mut refreshed_len,
                        var,
                        score,
                    );
                }
            }

            if let Some((winner, _)) = best {
                self.sync_shortlist(&refreshed, refreshed_len);
                return Ok(PickOutcome::Found(winner));
            }
            if poll_budget(clock) {
                self.sync_shortlist(&refreshed, refreshed_len);
                return Ok(PickOutcome::Budget);
            }
        }

        self.sync_shortlist(&refreshed, refreshed_len);
        match best {
            Some((winner, _)) => Ok(PickOutcome::Found(winner)),
            None => Ok(PickOutcome::Optimal),
        }
    }

    fn pick_bland(
        &mut self,
        env: PickEnv<'_>,
        filter: ColumnFilter<'_>,
    ) -> Result<PickOutcome, session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_pricing::pick_bland",
        };
        let total_vars = env.state.partition().vars();
        let domain = env.state.domain();
        let table = ScoreTable {
            state: env.state,
            sides: env.state.partition().side_slice(),
            reduced: env.state.price().reduced_slice(),
            weights: self.weights.values(),
            primals: env.state.primal().values(),
            domain,
            fixed: domain.fixed_bitmap(),
            retry_guard: env.retry_guard,
        };
        if table.sides.len() < total_vars as usize
            || table.reduced.len() < total_vars as usize
            || table.primals.len() < total_vars as usize
        {
            return Err(missing);
        }

        for slot in 0..total_vars {
            self.scan_ops = self.scan_ops.saturating_add(1);
            let var = slot::Var::from_slot(slot);
            if !filter.allows(var, env.structurals) || self.tabu_cols.contains(&var) {
                continue;
            }
            if let Some((cand, _)) = score_candidate(var, &table, env.dual_tol)? {
                return Ok(PickOutcome::Found(cand));
            }
        }
        Ok(PickOutcome::Optimal)
    }

    /// Updates PSE or Devex column weights immediately BEFORE LU eta update while `basis`
    /// still holds `B_old` (`workspace.column()` = `alpha`, `workspace.row()` = `v_N`).
    pub(crate) fn update_after_pivot(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &state::State,
        entering: slot::Var,
        leaving: (slot::Position, slot::Var, f64),
    ) -> Result<(), session::InvariantError> {
        let (pos, leaving_var, alpha_p) = leaving;
        let arm = self.arm();
        let pivot_work_before = self.scan_ops.saturating_add(self.update_ops);

        if self.pending_reset {
            self.pending_reset = false;
            match arm {
                PricingArm::SteepestEdge => self.seed_weights(scaling, state)?,
                PricingArm::Devex => self.rectify_devex(state),
            }
        }

        let alpha_nnz = basis.workspace().column().count() as u64;
        let row_nnz = basis.workspace().row().count() as u64;
        let (tau_work, tau_nnz) = match arm {
            PricingArm::SteepestEdge => {
                let tau_ops =
                    self.update_pse(basis, scaling, state, entering, (pos, leaving_var, alpha_p))?;
                let nnz = basis.workspace().row().count() as u64;
                (tau_ops, nnz)
            }
            PricingArm::Devex => {
                self.update_devex(basis, state, entering, (leaving_var, alpha_p))?;
                (0, 0)
            }
        };

        // Seed improved candidates from updated `workspace.row()` (`supp(v_N)`).
        if let Some(w) = self.weights.get_mut(entering) {
            *w = WEIGHT_FLOOR;
        }
        self.reset_sweep(state.partition().vars());

        let work_delta = self
            .scan_ops
            .saturating_add(self.update_ops)
            .saturating_sub(pivot_work_before)
            .saturating_add(tau_work)
            .saturating_add(alpha_nnz)
            .max(1);
        self.interval.pivots = self.interval.pivots.saturating_add(1);
        self.interval.work = self.interval.work.saturating_add(work_delta);
        self.interval.tau_work = self.interval.tau_work.saturating_add(tau_work);
        self.interval.tau_nnz = self.interval.tau_nnz.saturating_add(tau_nnz);
        self.interval.rest_nnz = self.interval.rest_nnz.saturating_add(row_nnz);
        self.interval.alpha_nnz = self.interval.alpha_nnz.saturating_add(alpha_nnz);
        Ok(())
    }

    /// Evaluates adaptive [`Crossover`] switching between Steepest Edge and Devex across interval
    /// boundaries, recalling Steepest Edge if Devex stalls or collapses non-degenerate progress.
    pub(crate) fn observe_crossover_step(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        step_class: ratio::StepClass,
        refactored: bool,
    ) -> Result<(), session::InvariantError> {
        if step_class == ratio::StepClass::Positive {
            self.interval.non_degenerate = self.interval.non_degenerate.saturating_add(1);
        }
        if self.mode != policy::PrimalPricing::Auto || self.devex_barred {
            if refactored {
                self.interval = IntervalStats::default();
            }
            return Ok(());
        }
        let close = if refactored {
            self.interval.pivots >= 32
        } else {
            self.interval.pivots >= INTERVAL_BOUNDARY_CAP
        };
        if !close {
            return Ok(());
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
                        self.devex_barred = true;
                        self.crossover.reseed(PricingArm::SteepestEdge);
                        self.tau_heavy_streak = 0;
                        return Ok(());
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
                        self.rectify_devex(state);
                        self.tau_heavy_streak = 0;
                        self.devex_stall_streak = 0;
                        self.devex_degrade_streak = 0;
                        return Ok(());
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
                self.seed_weights(scaling, state)?;
                return Ok(());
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
                    return Ok(());
                }
                self.rectify_devex(state);
            }
            (PricingArm::Devex, PricingArm::SteepestEdge) => {
                self.seed_weights(scaling, state)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn update_pse(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &state::State,
        entering: slot::Var,
        (_, leaving_var, alpha_p): (slot::Position, slot::Var, f64),
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_pricing::update_pse",
        };
        let gamma_e_exact = {
            let col = basis.workspace().column();
            let norm_sq: f64 = col.entries().map(|(_, a)| a * a).sum();
            self.scan_ops = self.scan_ops.saturating_add(col.count() as u64);
            (1.0 + norm_sq).max(WEIGHT_FLOOR)
        };
        let gamma_e_stored = self.weights.get(entering).copied().unwrap_or(WEIGHT_FLOOR);
        if !gamma_e_exact.is_finite()
            || !gamma_e_stored.is_finite()
            || (gamma_e_exact / gamma_e_stored > PSE_DRIFT_RESET_RATIO && gamma_e_stored > 2.0)
        {
            self.pending_reset = true;
        }

        basis
            .workspace()
            .row()
            .copy_entries_into(&mut self.scratch_v)?;
        let priced_before = basis.workspace().priced_total();
        basis.btran_tau_for_pse()?;
        let tau_count = basis.workspace().column().count() as u64;
        basis.price_tau_for_pse(scaling, state)?;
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
        Ok(priced_ops)
    }

    fn update_devex(
        &mut self,
        basis: &basis::Basis,
        state: &state::State,
        entering: slot::Var,
        (leaving_var, alpha_p): (slot::Var, f64),
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_pricing::update_devex",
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
        self.scan_ops = self.scan_ops.saturating_add(col.count() as u64);

        let w_e = self.weights.get(entering).copied().unwrap_or(WEIGHT_FLOOR);
        if !s_ref.is_finite()
            || !w_e.is_finite()
            || s_ref <= 0.0
            || s_ref > DEVEX_RECTIFY_RATIO * w_e
            || w_e > DEVEX_RECTIFY_RATIO * s_ref
        {
            self.rectify_devex(state);
            return Ok(());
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
        Ok(())
    }

    fn rectify_devex(&mut self, state: &state::State) {
        self.ref_set.clear();
        let sides = state.partition().side_slice();
        let vars = state.partition().vars();
        for (slot, &side) in sides.iter().take(vars as usize).enumerate() {
            if side != 0 {
                self.ref_set.insert(u32::try_from(slot).unwrap_or(u32::MAX));
            }
        }
        self.weights.values_mut().fill(WEIGHT_FLOOR);
        self.scan_ops = self.scan_ops.saturating_add(u64::from(vars));
        self.update_ops = self.update_ops.saturating_add(u64::from(vars));
        self.devex_resets = self.devex_resets.saturating_add(1);
    }

    fn sync_shortlist(&mut self, items: &[slot::Var; SHORTLIST_CAP], len: usize) {
        self.shortlist.clear();
        for &v in items.iter().take(len) {
            self.shortlist.push(v);
        }
    }
}

struct ScoreTable<'a> {
    state: &'a state::State,
    sides: &'a [i8],
    reduced: &'a [f64],
    weights: &'a [f64],
    primals: &'a [f64],
    domain: &'a state::domain::Domain,
    fixed: (&'a bitmap::Bitmap, u32),
    retry_guard: Option<verification::RetryDualGuard<'a>>,
}

fn score_candidate(
    var: slot::Var,
    table: &ScoreTable<'_>,
    dual_tol: f64,
) -> Result<Option<(Entering, f64)>, session::InvariantError> {
    let missing = session::InvariantError {
        at: "primal_pricing::score_candidate",
    };
    let slot = var.slot();
    let side_tag = *table.sides.get(slot).ok_or(missing)?;
    if side_tag == 0 {
        return Ok(None);
    }
    let (fixed, fixed_count) = table.fixed;
    if fixed_count > 0 && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)) {
        return Ok(None);
    }
    let d = *table.reduced.get(slot).ok_or(missing)?;
    if !d.is_finite() {
        return Err(missing);
    }
    let x = *table.primals.get(slot).ok_or(missing)?;
    let (status, sign, viol) = if table.domain.is_free_interior(var, x) {
        if d < 0.0 {
            (partition::Status::Lower, ratio::MovementSign::Increase, -d)
        } else if d > 0.0 {
            (partition::Status::Upper, ratio::MovementSign::Decrease, d)
        } else {
            return Ok(None);
        }
    } else {
        let (status, sign) = if side_tag > 0 {
            (partition::Status::Lower, ratio::MovementSign::Increase)
        } else {
            (partition::Status::Upper, ratio::MovementSign::Decrease)
        };
        (status, sign, -f64::from(side_tag) * d)
    };
    if viol <= dual_tol {
        let Some(guard) = table.retry_guard else {
            return Ok(None);
        };
        let col_tol = guard.effective_tolerance(var, dual_tol);
        if viol <= col_tol || !guard.is_acting(table.state, var, viol)? {
            return Ok(None);
        }
    }
    let weight = table
        .weights
        .get(slot)
        .copied()
        .unwrap_or(WEIGHT_FLOOR)
        .max(WEIGHT_FLOOR);
    let score = (viol * viol) / weight;
    Ok(Some((
        Entering {
            var,
            side: status,
            sign,
            reduced: d,
        },
        score,
    )))
}

fn update_best(best: &mut Option<(Entering, f64)>, cand: Entering, score: f64) {
    let replace = match best {
        None => true,
        Some((prev, prev_score)) => score
            .total_cmp(prev_score)
            .then_with(|| prev.var.cmp(&cand.var))
            .is_gt(),
    };
    if replace {
        *best = Some((cand, score));
    }
}

fn insert_ranked(
    items: &mut [slot::Var; SHORTLIST_CAP],
    scores: &mut [f64; SHORTLIST_CAP],
    len: &mut usize,
    var: slot::Var,
    score: f64,
) {
    if items.iter().take(*len).any(|&v| v == var) {
        return;
    }
    if *len < SHORTLIST_CAP {
        if let (Some(dst_v), Some(dst_s)) = (items.get_mut(*len), scores.get_mut(*len)) {
            *dst_v = var;
            *dst_s = score;
            *len += 1;
        }
    } else if let Some((worst_idx, _)) =
        scores
            .iter()
            .take(*len)
            .enumerate()
            .min_by(|(ia, a), (ib, b)| {
                a.total_cmp(b).then_with(|| {
                    let va = items.get(*ib).copied().unwrap_or(var);
                    let vb = items.get(*ia).copied().unwrap_or(var);
                    va.cmp(&vb)
                })
            })
    {
        let worst_s = scores.get(worst_idx).copied().unwrap_or(0.0);
        let worst_v = items.get(worst_idx).copied().unwrap_or(var);
        if score
            .total_cmp(&worst_s)
            .then_with(|| worst_v.cmp(&var))
            .is_gt()
            && let (Some(dst_v), Some(dst_s)) =
                (items.get_mut(worst_idx), scores.get_mut(worst_idx))
        {
            *dst_v = var;
            *dst_s = score;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;

    use crate::index::Key as _;
    use crate::model::{builder, fixture, row};
    use crate::primal::{acceptance, pricing, ratio};
    use crate::state::partition;
    use crate::{basis, counter, policy, scale, slot, state};

    #[test]
    fn pse_updates_match_direct_recomputation_and_active_mask_excludes_columns() {
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 10)).unwrap();
        let x1 = b.column(fixture::bounds(0, 10)).unwrap();
        let x2 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(
            fixture::terms([(x0, 1), (x1, 2), (x2, 3)]),
            row::Range::AtMost(10),
        )
        .unwrap();
        b.row(
            fixture::terms([(x0, 2), (x1, 1), (x2, 4)]),
            row::Range::AtMost(10),
        )
        .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x0, -3), (x1, -10), (x2, -20)]))
            .unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut cnt = counter::Counters::default();
        let vars = st.partition().vars();
        let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::SteepestEdge);
        let mut adapter = acceptance::PricingAdapter::new(&mut pr, vars);
        assert!(
            bs.refactor(&mut st, &scaling, &mut cnt, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );
        // Flip x0..x2 back to Lower = 0 cleanly to start primal-feasible with d_j < 0.
        let flips: Vec<slot::Var> = [x0, x1, x2]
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

        pr.seed_weights(&scaling, &st).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        // Mask out x2 so only x0 or x1 can be chosen.
        let mask = [true, true, false];
        let pick = pr
            .pick_entering(
                pricing::PickEnv {
                    state: &st,
                    structurals: scaling.structurals(),
                    dual_tol: 1e-7,
                    polish: ratio::PolishMode::Standard,
                    retry_guard: None,
                },
                pricing::ColumnFilter::Active(&mask),
                &mut clk,
                |_| false,
            )
            .unwrap();
        let pricing::PickOutcome::Found(entering) = pick else {
            panic!("expected Found candidate, got {pick:?}");
        };
        assert_ne!(entering.var, slot::Var::from(x2));

        // Pivot entering into row 0 (leaving s0 at slot 0).
        let pos0 = slot::Position::from_slot(0);
        let leaving = st.partition().basic_at(pos0).unwrap();
        bs.ftran_column(&scaling, entering.var).unwrap();
        let alpha_p = bs.workspace().column().value(pos0).unwrap();
        bs.btran_unit(pos0).unwrap();
        bs.price_indexed(&scaling, &st).unwrap();
        st.placement()
            .pivot(
                pos0,
                entering.var,
                bs.workspace().column(),
                partition::Status::Upper,
            )
            .unwrap();
        let theta_d = entering.reduced / alpha_p;
        {
            let ws = bs.workspace();
            st.step_duals_primal(theta_d, ws.rho(), ws.row(), (entering.var, leaving))
                .unwrap();
        }
        pr.update_after_pivot(
            &mut bs,
            &scaling,
            &st,
            entering.var,
            (pos0, leaving, alpha_p),
        )
        .unwrap();
        let _ = bs.primal_exchange(pos0, entering.var).unwrap();

        // Compare updated PSE weights on nonbasic vars against direct 1 + ||B^{-1} a_j||^2.
        for slot in 0..vars {
            let var = slot::Var::from_slot(slot);
            if st.partition().status(var).unwrap() == partition::Status::Basic(pos0)
                || st.partition().status(var).unwrap()
                    == partition::Status::Basic(slot::Position::from_slot(1))
            {
                continue;
            }
            bs.ftran_column(&scaling, var).unwrap();
            let norm_sq: f64 = bs.workspace().column().entries().map(|(_, a)| a * a).sum();
            let expected = (1.0 + norm_sq).max(1.0);
            let stored = *pr.weights.get(var).unwrap();
            assert!(
                (stored - expected).abs() <= 1e-9 * expected,
                "weight mismatch on {var:?}: stored={stored}, expected={expected}"
            );
        }
    }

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
        let mut devex = pricing::Pricing::new(vars, policy::PrimalPricing::Devex);
        let mut adapter = acceptance::PricingAdapter::new(&mut devex, vars);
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
        devex.seed_weights(&scaling, &st).unwrap();
        let (_, _, resets_before) = devex.take_work_ops();
        assert_eq!(resets_before, 1);

        let pos0 = slot::Position::from_slot(0);
        let x0_var: slot::Var = x0.into();
        let leaving = st.partition().basic_at(pos0).unwrap();
        bs.ftran_column(&scaling, x0_var).unwrap();
        let alpha_p = bs.workspace().column().value(pos0).unwrap();
        bs.btran_unit(pos0).unwrap();
        bs.price_indexed(&scaling, &st).unwrap();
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
        devex
            .update_after_pivot(&mut bs, &scaling, &st, x0_var, (pos0, leaving, alpha_p))
            .unwrap();
        // Devex leaving weight must be bounded >= 1.0 and stored strictly finite.
        let w_leaving = *devex.weights.get(leaving).unwrap();
        assert!(w_leaving >= 1.0 && w_leaving.is_finite());

        // Induce extreme drift on remaining nonbasic weight to trigger automatic rectification.
        let x1_var: slot::Var = x1.into();
        if let Some(w) = devex.weights.get_mut(x1_var) {
            *w = 1e6;
        }
        let _ = bs.primal_exchange(pos0, x0_var).unwrap();
        let pos0_var = st.partition().basic_at(pos0).unwrap();
        bs.ftran_column(&scaling, x1_var).unwrap();
        let alpha_1 = bs.workspace().column().value(pos0).unwrap();
        bs.btran_unit(pos0).unwrap();
        bs.price_indexed(&scaling, &st).unwrap();
        st.placement()
            .pivot(
                pos0,
                x1_var,
                bs.workspace().column(),
                partition::Status::Lower,
            )
            .unwrap();
        devex
            .update_after_pivot(&mut bs, &scaling, &st, x1_var, (pos0, pos0_var, alpha_1))
            .unwrap();
        let (_, _, resets_after) = devex.take_work_ops();
        assert_eq!(resets_after, 1);
        assert_eq!(*devex.weights.get(x1_var).unwrap(), 1.0);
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

        let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::Auto);
        assert_eq!(pr.arm(), pricing::PricingArm::SteepestEdge);

        let heavy = pricing::IntervalStats {
            pivots: 64,
            non_degenerate: 32,
            work: 1_000_000,
            tau_work: 900_000,
            tau_nnz: 1_000,
            rest_nnz: 100,
            alpha_nnz: 100,
        };
        for _ in 0..16 {
            pr.interval = heavy;
            pr.observe_crossover_step(&scaling, &st, ratio::StepClass::Positive, false)
                .unwrap();
            if pr.arm() == pricing::PricingArm::Devex {
                break;
            }
        }
        assert_eq!(pr.arm(), pricing::PricingArm::Devex);

        // Win Devex probe cleanly.
        pr.interval = pricing::IntervalStats {
            pivots: 64,
            non_degenerate: 32,
            work: 10_000,
            ..pricing::IntervalStats::default()
        };
        pr.observe_crossover_step(&scaling, &st, ratio::StepClass::Positive, false)
            .unwrap();
        assert_eq!(pr.arm(), pricing::PricingArm::Devex);

        // Stall Devex for DEVEX_STALL_LIMIT intervals to trigger SteepestEdge recall.
        for _ in 0..pricing::DEVEX_STALL_LIMIT {
            pr.interval = pricing::IntervalStats {
                pivots: 64,
                non_degenerate: 0,
                work: 10_000,
                ..pricing::IntervalStats::default()
            };
            pr.observe_crossover_step(&scaling, &st, ratio::StepClass::Degenerate, false)
                .unwrap();
        }
        assert_eq!(pr.arm(), pricing::PricingArm::SteepestEdge);
        assert_eq!(pr.recall_check, pricing::RecallCheck::AwaitingSteepestProof);

        // SteepestEdge also stalling returns immediately to Devex with doubled recall backoff.
        pr.interval = pricing::IntervalStats {
            pivots: 64,
            non_degenerate: 0,
            work: 500_000,
            tau_work: 400_000,
            tau_nnz: 500,
            rest_nnz: 100,
            alpha_nnz: 50,
        };
        pr.observe_crossover_step(&scaling, &st, ratio::StepClass::Degenerate, false)
            .unwrap();
        assert_eq!(pr.arm(), pricing::PricingArm::Devex);
        assert!(!pr.devex_barred);
        assert_eq!(pr.recall_backoff, 1);
    }
}
