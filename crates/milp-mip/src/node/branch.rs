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

use milp_core::model::{column, level, priority, problem};
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, solver};

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{self, learn, probe, pseudocost, trail};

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
        let below = if !floored.is_finite() || floored.abs() >= 9.0e15 {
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
}

impl BranchBudget {
    /// Creates a [`BranchBudget`].
    #[must_use]
    pub const fn new(lookahead: u32, max_probes: u32, probe_pivots: u32) -> Self {
        Self {
            lookahead,
            max_probes,
            probe_pivots,
        }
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
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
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
            cancel: None,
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

    /// Computes effective lookahead, probe limit, and per-probe pivot budget for `depth`.
    #[must_use]
    pub fn budget_for_depth(
        &self,
        cfg: &config::BranchConfig,
        depth: u32,
        reliable_ppm: u64,
        sb_ticks: u64,
        effective_lp_ticks: u64,
    ) -> BranchBudget {
        let base_lookahead = cfg.lookahead.cap.get();
        if base_lookahead == 0 || cfg.probing.pivots.base.get() == 0 {
            return BranchBudget {
                lookahead: 0,
                max_probes: 0,
                probe_pivots: 0,
            };
        }

        let probe_pivots = cfg
            .probing
            .pivots
            .base
            .get()
            .clamp(cfg.probing.pivots.min.get(), cfg.probing.pivots.max.get());

        if cfg.lookahead.schedule == types::LookaheadSchedule::Fixed {
            let probe_mult = if depth <= 1 {
                16_u32
            } else {
                cfg.probing.budget.base_node_probes.get().clamp(2, 8)
            };
            let mut max_probes = base_lookahead.saturating_mul(probe_mult);
            if cfg.probing.budget.node_probe_cap == types::NodeProbeCapMode::DepthScaled
                && depth >= 1
            {
                let grain = cfg.probing.budget.base_node_probes.get().max(1);
                let high_share = sb_ticks.saturating_mul(4) > effective_lp_ticks.max(1);
                let cap = if high_share {
                    grain
                } else {
                    grain.saturating_mul(2)
                };
                max_probes = max_probes.min(cap);
            }

            return BranchBudget {
                lookahead: base_lookahead,
                max_probes,
                probe_pivots,
            };
        }

        if depth >= 2 && sb_ticks.saturating_mul(3) > effective_lp_ticks {
            return BranchBudget {
                lookahead: 0,
                max_probes: 0,
                probe_pivots: 0,
            };
        }

        let scheduled_lookahead = match depth {
            0 => base_lookahead,
            1 | 2 => (base_lookahead / 2).max(2).min(base_lookahead),
            3..=5 => 2_u32.min(base_lookahead),
            _ => 1_u32.min(base_lookahead),
        };

        let half = u64::from(cfg.lookahead.depth_half_life.get().max(1));
        let depth_ppm =
            metrics::PPM_SCALE.saturating_mul(half) / half.saturating_add(u64::from(depth));
        let target_lp = (effective_lp_ticks / 4).max(1);
        let actual_sb_ppm = sb_ticks.saturating_mul(metrics::PPM_SCALE) / target_lp;
        let min_scale = u64::from(cfg.probing.min_sb_scale_ppm.get());
        let share_ppm = if actual_sb_ppm <= metrics::PPM_SCALE {
            metrics::PPM_SCALE
        } else {
            (metrics::PPM_SCALE.saturating_mul(metrics::PPM_SCALE) / actual_sb_ppm).max(min_scale)
        };
        let rel_factor_ppm = metrics::PPM_SCALE.saturating_sub(reliable_ppm.saturating_mul(3) / 4);
        let combined_ppm =
            ((u128::from(depth_ppm) * u128::from(share_ppm) * u128::from(rel_factor_ppm))
                / 1_000_000_000_000_u128)
                .clamp(u128::from(min_scale), u128::from(metrics::PPM_SCALE));
        let combined_u64 = u64::try_from(combined_ppm).unwrap_or(metrics::PPM_SCALE);

        let lookahead_ppm = if depth <= 1 {
            (combined_u64.saturating_mul(3) + metrics::PPM_SCALE) / 4
        } else {
            combined_u64
        };
        let eff_lookahead = probe::scale_nonzero(scheduled_lookahead, lookahead_ppm);
        let probe_mult = if depth <= 1 {
            16_u32
        } else {
            cfg.probing.budget.base_node_probes.get().clamp(2, 8)
        };
        let base_max_probes = eff_lookahead.saturating_mul(probe_mult);
        let mut max_probes = probe::scale_nonzero(base_max_probes, combined_u64);
        if cfg.probing.budget.node_probe_cap == types::NodeProbeCapMode::DepthScaled && depth >= 1 {
            let grain = cfg.probing.budget.base_node_probes.get().max(1);
            let cap = if actual_sb_ppm > metrics::PPM_SCALE {
                grain
            } else {
                grain.saturating_mul(2)
            };
            max_probes = max_probes.min(cap);
        }

        BranchBudget {
            lookahead: eff_lookahead,
            max_probes,
            probe_pivots,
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
        let cap = usize::try_from(budget.lookahead.min(budget.max_probes)).unwrap_or(8);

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
            let _ = lp.load_basis(snap);
        }
        let mut session = probe::ProbeSession::capture(lp);

        self.probe_candidate_warm(lp, &mut session, candidate, req, clock)
    }

    pub(crate) fn probe_candidate_warm(
        &self,
        lp: &mut lp_node::NodeLp,
        session: &mut probe::ProbeSession,
        candidate: BranchCandidate,
        req: &BranchRequest<'_>,
        clock: &mut clock::WorkClock,
    ) -> probe::ProbeBatchResult {
        let down = self.probe_side_with_reload(
            lp,
            session,
            candidate,
            pseudocost::BranchDirection::Down,
            req,
            clock,
        );
        let up = self.probe_side_with_reload(
            lp,
            session,
            candidate,
            pseudocost::BranchDirection::Up,
            req,
            clock,
        );

        probe::ProbeBatchResult {
            candidate,
            down,
            up,
        }
    }

    /// Applies precomputed `(Down, Up)` strong-branching probe results in canonical order,
    /// updating `pseudocosts` and selecting the winning [`BranchChoice`].
    pub fn reduce_probe_results(
        &self,
        ordered: &[(BranchCandidate, f64)],
        results: &[probe::ProbeBatchResult],
        parent_obj: f64,
        pseudocosts: &mut pseudocost::PseudocostTable,
    ) -> Option<BranchChoice> {
        self.reduce_probe_results_with_witness(ordered, results, parent_obj, pseudocosts)
            .0
    }

    /// Applies precomputed `(Down, Up)` strong-branching probe results and also returns the
    /// witnessing [`BranchCandidate`] whenever [`BranchChoice::Prune`] is selected.
    pub(crate) fn reduce_probe_results_with_witness(
        &self,
        ordered: &[(BranchCandidate, f64)],
        results: &[probe::ProbeBatchResult],
        parent_obj: f64,
        pseudocosts: &mut pseudocost::PseudocostTable,
    ) -> (Option<BranchChoice>, Option<BranchCandidate>) {
        probe::reduce_with_sink(
            ordered,
            results,
            parent_obj,
            probe::ProbeSink::Table(pseudocosts),
        )
    }

    /// Runs sequential reliability + strong-branching selection without cloning `pseudocosts`,
    /// recording all probe/closure/conflict observations into `delta`.
    pub(crate) fn select_branch_into_delta(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[BranchCandidate],
        req: &BranchRequest<'_>,
        pseudocosts: &pseudocost::PseudocostTable,
        delta: &mut pseudocost::PseudocostDelta,
        clock: &mut clock::WorkClock,
    ) -> (Option<BranchChoice>, Option<BranchCandidate>, u64) {
        let ordered = self.order_candidates(candidates, pseudocosts, req.cfg.hybrid);
        if ordered.is_empty() {
            return (None, None, 0);
        }
        let (results, probes_done) = self.run_probe_loop(lp, &ordered, req, pseudocosts, clock);
        let (choice, witness) = probe::reduce_with_sink(
            &ordered,
            &results,
            req.parent_obj,
            probe::ProbeSink::Delta {
                base: pseudocosts,
                delta,
            },
        );

        (choice, witness, probes_done)
    }

    /// Runs sequential reliability + strong-branching selection on `lp` bounded by `req.budget`
    /// and `req.cfg.probe_budget`, returning the winning [`BranchChoice`].
    pub fn select_branch(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[BranchCandidate],
        req: &BranchRequest<'_>,
        pseudocosts: &mut pseudocost::PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> Option<BranchChoice> {
        self.select_branch_counted(lp, candidates, req, pseudocosts, clock)
            .0
    }

    /// Runs sequential reliability + strong-branching selection and returns `(choice, probes_done)`.
    pub(crate) fn select_branch_counted(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[BranchCandidate],
        req: &BranchRequest<'_>,
        pseudocosts: &mut pseudocost::PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> (Option<BranchChoice>, u64) {
        let (choice, _, probes) =
            self.select_branch_counted_with_witness(lp, candidates, req, pseudocosts, clock);

        (choice, probes)
    }

    /// Runs sequential reliability + strong-branching selection, returning `(choice, pruned_cand, probes_done)`.
    pub(crate) fn select_branch_counted_with_witness(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[BranchCandidate],
        req: &BranchRequest<'_>,
        pseudocosts: &mut pseudocost::PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> (Option<BranchChoice>, Option<BranchCandidate>, u64) {
        let ordered = self.order_candidates(candidates, pseudocosts, req.cfg.hybrid);
        if ordered.is_empty() {
            return (None, None, 0);
        }
        let (results, probes_done) = self.run_probe_loop(lp, &ordered, req, pseudocosts, clock);
        let (choice, witness) =
            self.reduce_probe_results_with_witness(&ordered, &results, req.parent_obj, pseudocosts);

        (choice, witness, probes_done)
    }

    fn run_probe_loop(
        &self,
        lp: &mut lp_node::NodeLp,
        ordered: &[(BranchCandidate, f64)],
        req: &BranchRequest<'_>,
        pseudocosts: &pseudocost::PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> (Vec<probe::ProbeBatchResult>, u64) {
        if ordered.len() <= 1 || req.budget.lookahead == 0 || req.budget.max_probes == 0 {
            return (Vec::new(), 0);
        }

        if let Some(snap) = req.parent_basis {
            let _ = lp.load_basis(snap);
        }
        let mut session = probe::ProbeSession::capture(lp);
        let mut frame = clock.push_frame(req.cfg.probing.budget.work.get());
        let mut results: Vec<probe::ProbeBatchResult> = Vec::new();
        let mut fails = 0_u32;
        let mut probes_done = 0_u32;
        let mut best_score = -1.0_f64;

        for &(cand, _) in ordered {
            if frame.is_expired()
                || fails >= req.budget.lookahead
                || probes_done >= req.budget.max_probes
                || req
                    .cancel
                    .is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire))
            {
                break;
            }
            if pseudocosts.is_reliable(cand.column, req.cfg.reliability.get()) {
                continue;
            }
            let res = self.probe_candidate_warm(lp, &mut session, cand, req, frame.clock_mut());
            probes_done = probes_done.saturating_add(1);

            let both_closed = res.down.is_closed() && res.up.is_closed();
            let one_closed = res.down.is_closed() || res.up.is_closed();
            if both_closed {
                results.push(res);
                break;
            }
            if !one_closed {
                let gd = match &res.down {
                    probe::SideProbeOutcome::Solved { objective, .. } => {
                        (*objective - req.parent_obj).max(0.0)
                    }
                    _ => pseudocosts.estimate(
                        cand.column,
                        pseudocost::BranchDirection::Down,
                        cand.dist_down,
                    ),
                };
                let gu = match &res.up {
                    probe::SideProbeOutcome::Solved { objective, .. } => {
                        (*objective - req.parent_obj).max(0.0)
                    }
                    _ => pseudocosts.estimate(
                        cand.column,
                        pseudocost::BranchDirection::Up,
                        cand.dist_up,
                    ),
                };
                let sc = pseudocost::PseudocostTable::product_score(gd, gu);
                if sc > best_score {
                    best_score = sc;
                    fails = 0;
                } else {
                    fails = fails.saturating_add(1);
                }
            }
            results.push(res);
        }
        let _elapsed = frame.finish();

        (results, u64::from(probes_done))
    }

    fn probe_side_with_reload(
        &self,
        lp: &mut lp_node::NodeLp,
        session: &mut probe::ProbeSession,
        candidate: BranchCandidate,
        dir: pseudocost::BranchDirection,
        req_ctx: &BranchRequest<'_>,
        clock: &mut clock::WorkClock,
    ) -> probe::SideProbeOutcome {
        let (side, bound) = match dir {
            pseudocost::BranchDirection::Down => (domain::Side::Upper, candidate.below),
            pseudocost::BranchDirection::Up => match candidate.below.checked_add(1) {
                Some(v) => (domain::Side::Lower, v),
                None => {
                    return probe::SideProbeOutcome::Unfinished { exact_bound: None };
                }
            },
        };

        // Resume at parent trail mark before branching so LU and steepest-edge weights match parent.
        if session.resume == probe::ProbeResume::NeedsResume {
            let resumed = session.hold.as_ref().is_some_and(|h| lp.resume(h).is_ok());
            if !resumed {
                if let Some(snap) = req_ctx.parent_basis {
                    lp.forget_loaded_basis();
                    session.hold = lp.load_basis(snap).ok().map(|()| lp.hold());
                } else {
                    session.hold = None;
                }
            }
            session.resume = probe::ProbeResume::Clean;
        }

        let mark = lp.mark();
        match lp.tighten(candidate.column, side, bound) {
            Ok(solver::Tightened::Empty) => {
                let _ = lp.undo(mark);
                return probe::SideProbeOutcome::Closed {
                    learned_columns: Vec::new(),
                };
            }
            Err(_) => {
                let _ = lp.undo(mark);
                return probe::SideProbeOutcome::Unfinished { exact_bound: None };
            }
            Ok(_) => {}
        }

        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = solver::PivotLimit::new(req_ctx.budget.probe_pivots);
        req.cutoff = req_ctx.cutoff;
        req.bound_policy = lp_node::BoundEvaluationPolicy::OnDemand;

        let problem_arc = std::sync::Arc::clone(lp.problem());
        let outcome = match lp.solve_with_cancel(req, clock, req_ctx.cancel) {
            Ok(out) => match out {
                lp_node::NodeOutcome::Optimal {
                    objective_approx,
                    safe_bound,
                    ..
                } => probe::SideProbeOutcome::Solved {
                    objective: objective_approx,
                    exact_bound: safe_bound,
                },
                lp_node::NodeOutcome::Infeasible { farkas } => {
                    let learned_columns = learn::ConflictAnalyzer::analyze_farkas(
                        &farkas,
                        &problem_arc,
                        req_ctx.active_level,
                        req_ctx.lineage,
                        128,
                    )
                    .map_or_else(Vec::new, |(_, cols)| cols);
                    probe::SideProbeOutcome::Closed { learned_columns }
                }
                lp_node::NodeOutcome::Cutoff { .. } => probe::SideProbeOutcome::Closed {
                    learned_columns: Vec::new(),
                },
                lp_node::NodeOutcome::Unsolved { safe_bound, .. } => {
                    probe::SideProbeOutcome::Unfinished {
                        exact_bound: safe_bound,
                    }
                }
                _ => probe::SideProbeOutcome::Unfinished { exact_bound: None },
            },
            Err(_) => probe::SideProbeOutcome::Unfinished { exact_bound: None },
        };

        let _ = lp.undo(mark);
        session.resume = probe::ProbeResume::NeedsResume;

        outcome
    }

    fn find_violated_indicator(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &trail::DomainTrail,
    ) -> Option<BranchCandidate> {
        for ind in problem.indicators().records() {
            let lit = ind.literal();
            let Some(bounds) = trail.bounds(lit) else {
                continue;
            };
            if bounds.is_fixed() {
                continue;
            }
            let lit_val = iterate.col_value(lit).unwrap_or(0.0);
            let forced_val = iterate.col_value(ind.forced()).unwrap_or(0.0);
            if lit_val >= 1.0 - node::INTEGRALITY_EPS && forced_val > node::INTEGRALITY_EPS {
                return BranchCandidate::from_lp(lit, bounds, lit_val);
            }
        }

        None
    }

    fn class_fractional(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &trail::DomainTrail,
        class: priority::Class,
    ) -> Vec<BranchCandidate> {
        let mut out = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            if problem.priorities().class(col_id) != Some(class) {
                continue;
            }
            if let Some(cand) = fractional_candidate_for(col_id, iterate, trail) {
                out.push(cand);
            }
        }

        out
    }

    fn unclassed_fractional(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &trail::DomainTrail,
    ) -> Vec<BranchCandidate> {
        let mut out = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            if let Some(cand) = fractional_candidate_for(col_id, iterate, trail) {
                out.push(cand);
            }
        }

        out
    }
}

fn fractional_candidate_for(
    col_id: column::Id,
    iterate: &lp_node::view::NodeIterate<'_>,
    trail: &trail::DomainTrail,
) -> Option<BranchCandidate> {
    let bounds = trail.bounds(col_id)?;
    if bounds.is_fixed() {
        return None;
    }
    let val = iterate.col_value(col_id)?;
    let dev = (val - val.round()).abs();
    if dev <= node::INTEGRALITY_EPS {
        return None;
    }

    BranchCandidate::from_lp(col_id, bounds, val)
}
