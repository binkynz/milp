//! Pseudocost, hybrid, reliability, and strong-branching scheduler with shallow-depth parallel
//! probe batching.
//!
//! Computes branching candidates respecting indicator constraints and priority classes, scores
//! them via product pseudocosts blended with conflict (VSIDS), closure, and inference signals,
//! probes unreliable candidates via reversible [`milp_lp::node::NodeLp`] child solves, and
//! breaks all floating-point ties canonically (`f64::total_cmp` then column index).
//!
//! # References
//!
//! - Tobias Achterberg, Thorsten Koch, Alexander Martin (2005). Branching rules revisited.
//!   Operations Research Letters 33(1):42-54.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::{basis, node as lp_node};

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{probe, pseudocost, trail};

const FLOORING_MAGNITUDE_CAP: f64 = 9.0e15;
const MIN_NODE_PROBE_MULT: u32 = 2;
const MAX_NODE_PROBE_MULT: u32 = 8;
const FIXED_HIGH_SHARE_FACTOR: u64 = 4;
const MID_LOOKAHEAD_MIN_DEPTH: u32 = 3;
const MID_LOOKAHEAD_MAX_DEPTH: u32 = 5;
const MIN_SHALLOW_LOOKAHEAD: u32 = 2;
const MID_DEPTH_LOOKAHEAD: u32 = 2;
const DEEP_DEPTH_LOOKAHEAD: u32 = 1;
const TARGET_LP_DIVISOR: u64 = 4;
const PPM_CUBE_SCALE: u128 = 1_000_000_000_000;
const RELIABLE_DISCOUNT_NUM: u64 = 3;
const RELIABLE_DISCOUNT_DEN: u64 = 4;
const PROBE_CAP_MULTIPLIER: u32 = 2;
const FALLBACK_PROBE_BATCH_CAP: usize = 8;
const MAX_STREAK_WORK_SHIFT: u32 = 8;

/// Candidate integer variable split `x <= below` vs `x >= below + 1`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BranchCandidate {
    /// Target column identifier.
    pub column: column::Id,
    /// Upper bound of the down child (`x <= below`); up child gets `x >= below + 1`.
    pub below: i64,
    /// Current LP relaxation value (steering only).
    pub lp_value: f64,
    /// Distance `lp_value - floor(lp_value)` (`Down` branch distance).
    pub dist_down: f64,
    /// Distance `ceil(lp_value) - lp_value` (`Up` branch distance).
    pub dist_up: f64,
}

impl BranchCandidate {
    /// Creates a [`BranchCandidate`] from active integer bounds `[lower, upper]` and `lp_value`.
    #[must_use]
    pub fn from_lp(column: column::Id, bounds: domain::Bounds, lp_value: f64) -> Option<Self> {
        if bounds.is_fixed() || !lp_value.is_finite() {
            return None;
        }
        let upper_minus_one = bounds.upper().checked_sub(1)?;
        if bounds.lower() > upper_minus_one {
            return None;
        }
        let floored = lp_value.floor();
        let below = if !floored.is_finite() || floored.abs() >= FLOORING_MAGNITUDE_CAP {
            bounds.lower()
        } else {
            floored
                .to_i64()
                .unwrap_or(bounds.lower())
                .clamp(bounds.lower(), upper_minus_one)
        };
        let dist_down = (lp_value - below.to_f64().unwrap_or(0.0)).max(pseudocost::SCORE_FLOOR);
        let dist_up = (below.saturating_add(1).to_f64().unwrap_or(0.0) - lp_value)
            .max(pseudocost::SCORE_FLOOR);

        Some(Self {
            column,
            below,
            lp_value,
            dist_down,
            dist_up,
        })
    }
}

/// Bound fixing discovered during strong branching when one child is closed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoundFix {
    /// Target column identifier.
    pub column: column::Id,
    /// Side tightened (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Exact integer bound value.
    pub value: i64,
}

impl BoundFix {
    /// Creates a [`BoundFix`].
    #[must_use]
    pub const fn new(column: column::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
        }
    }
}

/// Terminal branching decision returned by [`BranchScheduler`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum BranchChoice {
    /// Both child probes proved closed (infeasible or cutoff): prune the node.
    Prune,
    /// One or more variables had a child close: apply fixings and re-solve node.
    Fix(Vec<BoundFix>),
    /// Split on `candidate`, optionally carrying exact dual lower bounds observed for the two
    /// children during strong branching.
    Branch {
        /// Winning branching variable and split point.
        candidate: BranchCandidate,
        /// Optional exact dual lower bound observed for `x <= below`.
        down_bound: Option<number::Rational>,
        /// Optional exact dual lower bound observed for `x >= below + 1`.
        up_bound: Option<number::Rational>,
    },
}

/// Adaptive strong-branching effort parameters computed for one node depth.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BranchBudget {
    /// Effective lookahead consecutive-fail limit.
    pub lookahead: u32,
    /// Maximum candidates probed at this node.
    pub max_probes: u32,
    /// Simplex pivot limit per child probe.
    pub probe_pivots: u32,
    /// Deterministic per-node probe work ceiling (`0` defers to `cfg.probing.budget.work`).
    pub work_cap: u64,
}

impl BranchBudget {
    /// Creates a [`BranchBudget`] with `work_cap = 0` (deferring work cap to configuration).
    #[must_use]
    pub const fn new(lookahead: u32, max_probes: u32, probe_pivots: u32) -> Self {
        Self {
            lookahead,
            max_probes,
            probe_pivots,
            work_cap: 0,
        }
    }

    /// Sets the deterministic per-node strong-branching probe work cap.
    #[must_use]
    pub const fn with_work_cap(mut self, work_cap: u64) -> Self {
        self.work_cap = work_cap;
        self
    }

    /// Returns a zeroed [`BranchBudget`] that disables strong-branching lookahead probes.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            lookahead: 0,
            max_probes: 0,
            probe_pivots: 0,
            work_cap: 0,
        }
    }
}

/// Inputs used by [`BranchScheduler::budget_for_node`] to compute strong-branching limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BranchBudgetContext {
    /// Decision depth of the node (`0` at the root).
    pub depth: u32,
    /// Fraction (in PPM) of fractional integer variables with reliable pseudocosts.
    pub reliable_ppm: u64,
    /// Cumulative strong-branching deterministic work spent so far.
    pub sb_ticks: u64,
    /// Cumulative LP relaxation deterministic work spent so far.
    pub effective_lp_ticks: u64,
    /// Deterministic processed node count at this decision point.
    pub nodes_processed: u64,
    /// Consecutive strong-branching rounds with zero dual objective gain.
    pub zero_gain_streak: u32,
    /// Whether cross-node zero-gain cooldown is active at `nodes_processed`.
    pub in_cooldown: bool,
}

impl BranchBudgetContext {
    /// Creates a budget context without cross-node zero-gain backoff history.
    #[must_use]
    pub const fn new(
        depth: u32,
        reliable_ppm: u64,
        sb_ticks: u64,
        effective_lp_ticks: u64,
    ) -> Self {
        Self {
            depth,
            reliable_ppm,
            sb_ticks,
            effective_lp_ticks,
            nodes_processed: 0,
            zero_gain_streak: 0,
            in_cooldown: false,
        }
    }

    /// Attaches cross-node strong-branching backoff state at `nodes_processed`.
    #[must_use]
    pub const fn with_pseudocost_backoff(
        mut self,
        pseudocosts: &pseudocost::PseudocostTable,
        nodes_processed: u64,
    ) -> Self {
        self.nodes_processed = nodes_processed;
        self.zero_gain_streak = pseudocosts.sb_zero_gain_streak();
        self.in_cooldown = pseudocosts.is_sb_in_cooldown(nodes_processed);
        self
    }
}

/// Context passed to [`BranchScheduler::probe_candidate`] and [`BranchScheduler::select_branch`].
#[non_exhaustive]
pub struct BranchRequest<'a> {
    /// Active branching configuration.
    pub cfg: &'a config::BranchConfig,
    /// Optional saved parent LP basis snapshot for child warm-starting.
    pub parent_basis: Option<&'a basis::BasisSnapshot>,
    /// Floating-point parent LP objective (steering only).
    pub parent_obj: f64,
    /// Optional integer objective cutoff for child probes.
    pub cutoff: Option<i64>,
    /// Active lexicographic level identifier.
    pub active_level: level::Id,
    /// Current search-tree lineage for validity filtering.
    pub lineage: &'a space_node::Lineage,
    /// Depth-adjusted probe budget limits.
    pub budget: BranchBudget,
    /// Optional maximum literal count for Farkas-derived conflict clauses during probing.
    pub max_learned_clause_len: Option<usize>,
    /// Optional parent-node domain trail used to compute distinct-decision-level LBD on probe closures.
    pub trail: Option<&'a trail::DomainTrail>,
    /// Decision depth of the parent node (`probe_depth = node_depth + 1`).
    pub node_depth: u32,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
    /// Deterministic processed node count passed to zero-gain backoff updates.
    pub nodes_processed: u64,
}

impl<'a> BranchRequest<'a> {
    /// Creates a [`BranchRequest`] for a node solve.
    #[must_use]
    pub const fn new(
        cfg: &'a config::BranchConfig,
        parent_obj: f64,
        active_level: level::Id,
        lineage: &'a space_node::Lineage,
        budget: BranchBudget,
    ) -> Self {
        Self {
            cfg,
            parent_basis: None,
            parent_obj,
            cutoff: None,
            active_level,
            lineage,
            budget,
            max_learned_clause_len: None,
            trail: None,
            node_depth: 0,
            cancel: None,
            nodes_processed: 0,
        }
    }

    /// Attaches parent warm-start basis snapshot.
    #[must_use]
    pub const fn with_parent_basis(mut self, basis: Option<&'a basis::BasisSnapshot>) -> Self {
        self.parent_basis = basis;
        self
    }

    /// Attaches an optional integer LP cutoff and cancellation token.
    #[must_use]
    pub const fn with_cutoff_and_cancel(
        mut self,
        cutoff: Option<i64>,
        cancel: Option<&'a AtomicBool>,
    ) -> Self {
        self.cutoff = cutoff;
        self.cancel = cancel;
        self
    }

    /// Sets the optional maximum literal count for Farkas-derived conflict clauses during probing.
    #[must_use]
    pub const fn with_max_learned_clause_len(mut self, max_len: Option<usize>) -> Self {
        self.max_learned_clause_len = max_len;
        self
    }

    /// Records the deterministic processed-node count for cross-node backoff bookkeeping.
    #[must_use]
    pub const fn with_nodes_processed(mut self, nodes_processed: u64) -> Self {
        self.nodes_processed = nodes_processed;
        self
    }

    /// Attaches parent-node [`trail::DomainTrail`] and `node_depth` for accurate LBD computation.
    #[must_use]
    pub const fn with_trail(
        mut self,
        trail: Option<&'a trail::DomainTrail>,
        node_depth: u32,
    ) -> Self {
        self.trail = trail;
        self.node_depth = node_depth;
        self
    }
}

/// Deterministic hybrid reliability / strong-branching scheduler.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BranchScheduler;

impl BranchScheduler {
    /// Creates a [`BranchScheduler`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Computes the strong-branching probe budget without cross-node backoff history.
    #[must_use]
    pub fn budget_for_depth(
        &self,
        cfg: &config::BranchConfig,
        depth: u32,
        reliable_ppm: u64,
        sb_ticks: u64,
        effective_lp_ticks: u64,
    ) -> BranchBudget {
        self.budget_for_node(
            cfg,
            BranchBudgetContext::new(depth, reliable_ppm, sb_ticks, effective_lp_ticks),
        )
    }

    /// Computes lookahead, candidate, pivot, and work-unit strong-branching limits for a node.
    #[must_use]
    pub fn budget_for_node(
        &self,
        cfg: &config::BranchConfig,
        ctx: BranchBudgetContext,
    ) -> BranchBudget {
        let base_lookahead = cfg.lookahead.cap.get();
        if base_lookahead == 0 || cfg.probing.pivots.base.get() == 0 {
            return BranchBudget::disabled();
        }

        if cfg.probing.backoff.enabled.is_on() && ctx.depth > 0 && ctx.in_cooldown {
            return BranchBudget::disabled();
        }

        let probe_mult = if ctx.depth <= 1 {
            cfg.probing.budget.shallow_probe_mult.get()
        } else {
            cfg.probing
                .budget
                .base_node_probes
                .get()
                .clamp(MIN_NODE_PROBE_MULT, MAX_NODE_PROBE_MULT)
        };
        if probe_mult == 0 {
            return BranchBudget::disabled();
        }

        if cfg.lookahead.schedule == types::LookaheadSchedule::Fixed {
            let mut max_probes = base_lookahead.saturating_mul(probe_mult);
            if cfg.probing.budget.node_probe_cap == types::NodeProbeCapMode::DepthScaled
                && ctx.depth >= 1
            {
                let grain = cfg.probing.budget.base_node_probes.get().max(1);
                let high_share = ctx.sb_ticks.saturating_mul(FIXED_HIGH_SHARE_FACTOR)
                    > ctx.effective_lp_ticks.max(1);
                let cap = if high_share {
                    grain
                } else {
                    grain.saturating_mul(PROBE_CAP_MULTIPLIER)
                };
                max_probes = max_probes.min(cap);
            }
            let (probe_pivots, work_cap) = compute_probe_limits(cfg, metrics::PPM_SCALE, ctx);

            return BranchBudget {
                lookahead: base_lookahead,
                max_probes,
                probe_pivots,
                work_cap,
            };
        }

        let share_factor = u64::from(cfg.probing.budget.share_abort_factor.get());
        if ctx.depth >= cfg.lookahead.share_abort_min_depth.get()
            && share_factor > 0
            && ctx.sb_ticks.saturating_mul(share_factor) > ctx.effective_lp_ticks
        {
            return BranchBudget::disabled();
        }

        let scheduled_lookahead = match ctx.depth {
            0 => base_lookahead,
            1 | 2 => (base_lookahead / 2)
                .max(MIN_SHALLOW_LOOKAHEAD)
                .min(base_lookahead),
            MID_LOOKAHEAD_MIN_DEPTH..=MID_LOOKAHEAD_MAX_DEPTH => {
                MID_DEPTH_LOOKAHEAD.min(base_lookahead)
            }
            _ => DEEP_DEPTH_LOOKAHEAD.min(base_lookahead),
        };

        let half = u64::from(cfg.lookahead.depth_half_life.get().max(1));
        let depth_ppm =
            metrics::PPM_SCALE.saturating_mul(half) / half.saturating_add(u64::from(ctx.depth));
        let target_lp = (ctx.effective_lp_ticks / TARGET_LP_DIVISOR).max(1);
        let actual_sb_ppm = ctx.sb_ticks.saturating_mul(metrics::PPM_SCALE) / target_lp;
        let min_scale = u64::from(cfg.probing.min_sb_scale_ppm.get());
        let share_ppm = if actual_sb_ppm <= metrics::PPM_SCALE {
            metrics::PPM_SCALE
        } else {
            (metrics::PPM_SCALE.saturating_mul(metrics::PPM_SCALE) / actual_sb_ppm).max(min_scale)
        };
        let rel_factor_ppm = metrics::PPM_SCALE.saturating_sub(
            ctx.reliable_ppm.saturating_mul(RELIABLE_DISCOUNT_NUM) / RELIABLE_DISCOUNT_DEN,
        );
        let combined_ppm =
            ((u128::from(depth_ppm) * u128::from(share_ppm) * u128::from(rel_factor_ppm))
                / PPM_CUBE_SCALE)
                .clamp(u128::from(min_scale), u128::from(metrics::PPM_SCALE));
        let combined_u64 = u64::try_from(combined_ppm).unwrap_or(metrics::PPM_SCALE);

        let eff_lookahead = probe::scale_nonzero(scheduled_lookahead, combined_u64);
        let base_max_probes = eff_lookahead.saturating_mul(probe_mult);
        let mut max_probes = probe::scale_nonzero(base_max_probes, combined_u64);
        if cfg.probing.budget.node_probe_cap == types::NodeProbeCapMode::DepthScaled
            && ctx.depth >= 1
        {
            let grain = cfg.probing.budget.base_node_probes.get().max(1);
            let cap = if actual_sb_ppm > metrics::PPM_SCALE {
                grain
            } else {
                grain.saturating_mul(PROBE_CAP_MULTIPLIER)
            };
            max_probes = max_probes.min(cap);
        }
        let (probe_pivots, work_cap) = compute_probe_limits(cfg, share_ppm, ctx);

        BranchBudget {
            lookahead: eff_lookahead,
            max_probes,
            probe_pivots,
            work_cap,
        }
    }

    /// Collects fractional integer candidates from `iterate` and `trail`, honoring indicator
    /// violations and [`problem::MipProblem::priorities`].
    #[must_use]
    pub fn collect_candidates(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &trail::DomainTrail,
    ) -> Vec<BranchCandidate> {
        let ranked = problem.priorities().ranked();
        if ranked.is_empty() {
            if let Some(ind_cand) = self.find_violated_indicator(problem, iterate, trail) {
                return vec![ind_cand];
            }
            return self.unclassed_fractional(problem, iterate, trail);
        }

        let ind_cutoff = problem.priorities().indicators();
        for &class in ranked {
            if ind_cutoff.is_some_and(|ic| class >= ic) {
                break;
            }
            let cands = self.class_fractional(problem, iterate, trail, class);
            if !cands.is_empty() {
                return cands;
            }
        }
        if let Some(ind_cand) = self.find_violated_indicator(problem, iterate, trail) {
            return vec![ind_cand];
        }
        for &class in ranked {
            if ind_cutoff.is_some_and(|ic| class < ic) {
                continue;
            }
            let cands = self.class_fractional(problem, iterate, trail, class);
            if !cands.is_empty() {
                return cands;
            }
        }

        self.unclassed_fractional(problem, iterate, trail)
    }

    /// Orders candidates descending by hybrid pseudocost score with deterministic canonical
    /// tie-breaking (`f64::total_cmp` then ascending `column::Id`).
    #[must_use]
    pub fn order_candidates(
        &self,
        candidates: &[BranchCandidate],
        pseudocosts: &pseudocost::PseudocostTable,
        mode: types::HybridBranchMode,
    ) -> Vec<(BranchCandidate, f64)> {
        let mut scored: Vec<(BranchCandidate, f64)> = candidates
            .iter()
            .copied()
            .map(|cand| {
                let ed = pseudocosts.estimate(
                    cand.column,
                    pseudocost::BranchDirection::Down,
                    cand.dist_down,
                );
                let eu = pseudocosts.estimate(
                    cand.column,
                    pseudocost::BranchDirection::Up,
                    cand.dist_up,
                );
                let s = pseudocosts.hybrid_score(
                    cand.column,
                    ed,
                    eu,
                    cand.dist_down,
                    cand.dist_up,
                    mode,
                );
                (cand, s)
            })
            .collect();

        scored
            .sort_by(|(ca, sa), (cb, sb)| sb.total_cmp(sa).then_with(|| ca.column.cmp(&cb.column)));

        scored
    }

    /// Returns a batch of unreliable candidates for shallow-depth (`depth < parallel_sb_depth`)
    /// parallel strong-branching execution across workers.
    #[must_use]
    pub fn prepare_probe_batch(
        &self,
        cfg: &config::BranchConfig,
        ordered: &[(BranchCandidate, f64)],
        pseudocosts: &pseudocost::PseudocostTable,
        depth: u32,
        budget: BranchBudget,
    ) -> Vec<BranchCandidate> {
        if depth >= cfg.lookahead.parallel_sb_depth.get()
            || ordered.len() <= 1
            || budget.lookahead == 0
        {
            return Vec::new();
        }
        let cap = usize::try_from(budget.lookahead.min(budget.max_probes))
            .unwrap_or(FALLBACK_PROBE_BATCH_CAP);

        ordered
            .iter()
            .map(|(cand, _)| *cand)
            .filter(|cand| !pseudocosts.is_reliable(cand.column, cfg.reliability.get()))
            .take(cap)
            .collect()
    }

    /// Probes a single `candidate`'s `(Down, Up)` children on `lp` using `mark` / `undo` and
    /// restoring `req.parent_basis`.
    pub fn probe_candidate(
        &self,
        lp: &mut lp_node::NodeLp,
        candidate: BranchCandidate,
        req: &BranchRequest<'_>,
        clock: &mut clock::WorkClock,
    ) -> probe::ProbeBatchResult {
        if let Some(snap) = req.parent_basis {
            let _ = lp.load_basis_or_adapt(snap);
        }
        let mut session = probe::ProbeSession::capture(lp);

        self.probe_candidate_warm(lp, &mut session, candidate, req, clock)
    }
}

fn compute_probe_limits(
    cfg: &config::BranchConfig,
    share_ppm: u64,
    ctx: BranchBudgetContext,
) -> (u32, u64) {
    let min_pivots = cfg.probing.pivots.min.get();
    let max_pivots = cfg.probing.pivots.max.get().max(min_pivots);
    let base_pivots = cfg.probing.pivots.base.get().clamp(min_pivots, max_pivots);
    let base_work = cfg.probing.budget.work.get();
    let min_work = cfg.probing.budget.min_work.get().min(base_work);
    let scaled_work = u64::try_from(
        (u128::from(base_work) * u128::from(share_ppm)) / u128::from(metrics::PPM_SCALE),
    )
    .unwrap_or(base_work);
    let mut work_cap = scaled_work.clamp(min_work, base_work);
    let mut probe_pivots = base_pivots;

    if cfg.probing.backoff.enabled.is_on() && ctx.zero_gain_streak > 0 {
        let shift = ctx.zero_gain_streak.min(MAX_STREAK_WORK_SHIFT);
        let backoff_work = (base_work >> shift).clamp(min_work, base_work);
        work_cap = work_cap.min(backoff_work);
        let backoff_pivots = (base_pivots >> shift).clamp(min_pivots, max_pivots);
        probe_pivots = probe_pivots.min(backoff_pivots);
    }

    (probe_pivots, work_cap)
}
