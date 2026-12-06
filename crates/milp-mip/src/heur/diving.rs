//! Five-strategy LP-guided diving with multi-armed bandit selection, [`RootSprint`], and
//! two-stage projection [`FeasibilityPump`].
//!
//! All diving, root-sprint, and feasibility-pump loops meter work through
//! [`milp_core::clock::ClockFrame`], respect [`std::sync::atomic::AtomicBool`] cancellation, and
//! build projection LPs exclusively through [`milp_lp::solver::LpBuilder`].
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Matteo Fischetti, Fred Glover, Andrea Lodi (2005). The feasibility pump. Mathematical
//!   Programming 104(1):91-104.
//! - Matteo Fischetti, Domenico Salvagnin (2009). Feasibility pump 2.0. Mathematical Programming
//!   Computation 1(2-3):201-222.
//! - Peter Auer, Nicolò Cesa-Bianchi, Yoav Freund, Robert E. Schapire (2002). The nonstochastic
//!   multiarmed bandit problem. SIAM Journal on Computing 32(1):48-77.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, domain, raw};
use milp_lp::{basis, node as lp_node, propagation, solver, structure};

use crate::config;
use crate::config::types;
use crate::heur::{lp_free, manager};
use crate::search::branch;
use crate::{candidate, telemetry};

const INTEGRALITY_EPS: f64 = 1e-6;
const RAY_EPS: f64 = 1e-6;
const BANDIT_SCALE: u64 = 1_000_000;
const BANDIT_EXPLORE_NUM: u64 = 250_000_000_000;
const GUIDED_INCUMBENT_BONUS: u64 = 150_000;
const EFFICIENCY_BONUS: u64 = 50_000;
const PUMP_REACHED_EPS: f64 = 1e-6;
const PUMP_ROUND_BACKTRACKS: usize = 10;

/// The five LP-guided variable-selection and rounding-direction diving strategies.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiveStrategy {
    /// Dive on the integer variable closest to integrality.
    Fractional,
    /// Dive toward fewer structural locks (tie-broken by objective cost).
    Coefficient,
    /// Normalize fractionality by column degree `min_frac / (degree + 1)`.
    VectorLength,
    /// Ray linesearch from root LP point toward current iterate.
    Linesearch,
    /// Follow incumbent values when present, or cheapest pseudocost direction otherwise.
    Guided,
}

impl DiveStrategy {
    /// Total number of diving strategies.
    pub const COUNT: usize = 5;

    /// All five strategies in canonical rotation order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Fractional,
        Self::Coefficient,
        Self::VectorLength,
        Self::Linesearch,
        Self::Guided,
    ];

    /// Dense zero-based index (`0..5`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Fractional => 0,
            Self::Coefficient => 1,
            Self::VectorLength => 2,
            Self::Linesearch => 3,
            Self::Guided => 4,
        }
    }
}

/// Per-strategy bandit statistics for [`DiveBanditLedger`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiveArmStats {
    /// Total dive invocations.
    pub calls: u64,
    /// Incumbents or feasible candidates found.
    pub found: u64,
    /// Cumulative raw work units spent.
    pub total_work: u64,
}

/// Deterministic UCB-style multi-armed bandit selector over [`DiveStrategy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiveBanditLedger {
    arms: [DiveArmStats; DiveStrategy::COUNT],
}

impl DiveBanditLedger {
    /// Creates an empty [`DiveBanditLedger`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            arms: [DiveArmStats {
                calls: 0,
                found: 0,
                total_work: 0,
            }; DiveStrategy::COUNT],
        }
    }

    /// Selects the next [`DiveStrategy`] deterministically using empirical success rate,
    /// exploration bonus, work efficiency, and `Guided` incumbent bonus.
    #[must_use]
    pub fn select(
        &self,
        has_root_point: bool,
        nodes_processed: u64,
        has_incumbent: bool,
    ) -> DiveStrategy {
        let eligible = |s: DiveStrategy| -> bool {
            !(s == DiveStrategy::Linesearch && (!has_root_point || nodes_processed == 0))
        };

        for s in DiveStrategy::ALL {
            if eligible(s) && self.arms.get(s.index()).is_some_and(|a| a.calls == 0) {
                return s;
            }
        }

        let total_calls: u64 = self.arms.iter().map(|a| a.calls).sum();
        let total_work: u64 = self.arms.iter().map(|a| a.total_work).sum();
        let avg_work = total_work.checked_div(total_calls.max(1)).unwrap_or(0);
        let log2_p1 = u64::from(64_u32.saturating_sub(total_calls.leading_zeros())).max(1);

        let mut best = (DiveStrategy::Fractional, 0_u64, 0_u64);
        let mut init = false;
        for s in DiveStrategy::ALL {
            if !eligible(s) {
                continue;
            }
            let Some(arm) = self.arms.get(s.index()) else {
                continue;
            };
            let calls = arm.calls.max(1);
            let rate = arm.found.saturating_mul(BANDIT_SCALE) / calls;
            let explore = (log2_p1.saturating_mul(BANDIT_EXPLORE_NUM) / calls).isqrt();
            let mean_work = arm.total_work / calls;
            let eff = if avg_work > 0 && mean_work <= avg_work {
                EFFICIENCY_BONUS.saturating_mul(avg_work - mean_work) / avg_work
            } else {
                0
            };
            let bonus = if has_incumbent && s == DiveStrategy::Guided {
                GUIDED_INCUMBENT_BONUS
            } else {
                0
            };
            let score = rate
                .saturating_add(explore)
                .saturating_add(eff)
                .saturating_add(bonus);
            let replace = !init
                || score > best.1
                || (score == best.1
                    && (arm.calls < best.2 || (arm.calls == best.2 && s.index() < best.0.index())));
            if replace {
                best = (s, score, arm.calls);
                init = true;
            }
        }

        best.0
    }

    /// Records the outcome and elapsed deterministic work for `strategy`.
    pub fn record(&mut self, strategy: DiveStrategy, elapsed_raw: u64, succeeded: bool) {
        if let Some(arm) = self.arms.get_mut(strategy.index()) {
            arm.calls = arm.calls.saturating_add(1);
            arm.total_work = arm.total_work.saturating_add(elapsed_raw);
            if succeeded {
                arm.found = arm.found.saturating_add(1);
            }
        }
    }

    /// Returns statistics for `strategy`.
    #[must_use]
    pub fn stats(&self, strategy: DiveStrategy) -> DiveArmStats {
        self.arms.get(strategy.index()).copied().unwrap_or_default()
    }
}

/// Request bundle for [`DivingDriver::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct DiveRequest<'a> {
    /// Active working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Selected diving strategy.
    pub strategy: DiveStrategy,
    /// Active column bounds at dive start.
    pub bounds: &'a [domain::Bounds],
    /// Optional root LP primal values for `Linesearch`.
    pub root_point: Option<&'a [f64]>,
    /// Optional incumbent integer values for `Guided`.
    pub incumbent_values: Option<&'a [i64]>,
    /// Optional pseudocost table for `Guided`.
    pub pseudocosts: Option<&'a branch::PseudocostTable>,
    /// Diving configuration parameters.
    pub config: &'a config::DiveConfig,
    /// Optional integer LP cutoff.
    pub cutoff: Option<i64>,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> DiveRequest<'a> {
    /// Creates a [`DiveRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        strategy: DiveStrategy,
        bounds: &'a [domain::Bounds],
        config: &'a config::DiveConfig,
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            strategy,
            bounds,
            root_point: None,
            incumbent_values: None,
            pseudocosts: None,
            config,
            cutoff: None,
            cancel: None,
        }
    }

    /// Attaches optional root LP values, incumbent values, and pseudocosts.
    #[must_use]
    pub const fn with_guidance(
        mut self,
        root_point: Option<&'a [f64]>,
        incumbent_values: Option<&'a [i64]>,
        pseudocosts: Option<&'a branch::PseudocostTable>,
    ) -> Self {
        self.root_point = root_point;
        self.incumbent_values = incumbent_values;
        self.pseudocosts = pseudocosts;
        self
    }

    /// Attaches an optional cutoff and cancellation token.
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

/// Outcome of an LP-guided dive, root sprint, or feasibility pump invocation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiveOutcome {
    /// Produced an integral candidate ready for [`candidate::CandidateEvaluator`].
    Candidate(candidate::CandidatePoint),
    /// Exhausted frame or backtracks without finding a feasible integral assignment.
    NoPoint,
    /// Halted promptly on cooperative cancellation.
    Cancelled,
}

/// Five-strategy LP-guided diving driver with reversible backtracking and propagation tail
/// completion.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DivingDriver;

impl DivingDriver {
    /// Creates a [`DivingDriver`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Executes an LP-guided dive from `lp`'s current iterate, restoring `lp` via `mark` / `undo`
    /// and `parent_basis` before returning.
    pub fn run(
        &self,
        req: &DiveRequest<'_>,
        lp: &mut lp_node::NodeLp,
        parent_basis: Option<&basis::BasisSnapshot>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> DiveOutcome {
        let lp_mark = lp.mark();
        if lp.iterate().is_none() {
            if let Some(snap) = parent_basis {
                let _ = lp.load_basis(snap);
            }
            let mut warm_req = lp_node::NodeSolveRequest::default();
            warm_req.pivot_limit =
                solver::PivotLimit::new(req.config.pivots.get().saturating_mul(16).max(2_048));
            warm_req.cutoff = req.cutoff;
            warm_req.bound_policy = lp_node::BoundEvaluationPolicy::OnDemand;
            if !matches!(
                lp.solve_with_cancel(warm_req, frame.clock_mut(), req.cancel),
                Ok(lp_node::NodeOutcome::Optimal { .. })
            ) {
                let _ = lp.undo(lp_mark);
                if let Some(snap) = parent_basis {
                    let _ = lp.load_basis(snap);
                }
                return DiveOutcome::NoPoint;
            }
        }
        let outcome = self.run_inner(req, lp, frame);
        let _ = lp.undo(lp_mark);
        if let Some(snap) = parent_basis {
            let _ = lp.load_basis(snap);
        }

        outcome
    }

    fn run_inner(
        &self,
        req: &DiveRequest<'_>,
        lp: &mut lp_node::NodeLp,
        frame: &mut clock::ClockFrame<'_>,
    ) -> DiveOutcome {
        let mut active_boxes = active_bounds_vec(req.problem, req.bounds);
        let costs = level_costs(req.problem, req.active_level);
        let degrees = column_degrees(req.problem);

        let no_inc_boost = req.incumbent_values.is_none() && req.config.rapid.is_on();
        let max_backtracks = if no_inc_boost { 8_usize } else { 4_usize };
        let mut backtracks = 0_usize;
        let mut batch_cap = if req.problem.columns().len() > 20_000 {
            8_usize
        } else {
            16_usize
        };
        let mut prop =
            propagation::activity::ActivityPropagator::with_bounds(req.problem, &active_boxes);

        loop {
            if frame.is_expired() || is_cancelled(req.cancel) {
                if let Some(pt) = tail_complete(req.problem, &active_boxes, lp, frame) {
                    return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt));
                }
                return if is_cancelled(req.cancel) {
                    DiveOutcome::Cancelled
                } else {
                    DiveOutcome::NoPoint
                };
            }

            let Some(iter) = lp.iterate() else {
                return DiveOutcome::NoPoint;
            };
            let primals = iter.col_values();
            let picks = pick_dive_candidates(req, &active_boxes, &primals, &costs, &degrees);

            if picks.is_empty() {
                let int_vals: Vec<i64> = req
                    .problem
                    .columns()
                    .iter()
                    .map(|(id, col)| {
                        if col.integrality() == column::Integrality::Integer {
                            let v = primals.get(id.slot()).copied().unwrap_or(0.0);
                            let b = active_boxes
                                .get(id.slot())
                                .copied()
                                .unwrap_or(domain::Bounds::ZERO);
                            v.round().to_i64().unwrap_or(0).clamp(b.lower(), b.upper())
                        } else {
                            0
                        }
                    })
                    .collect();
                return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                    point::Point::new(int_vals),
                ));
            }

            let mut step_advanced = false;
            loop {
                if frame.is_expired() || is_cancelled(req.cancel) {
                    break;
                }
                let step_mark = lp.mark();
                let prop_mark = prop.mark();
                let saved_boxes = active_boxes.clone();
                let batch_size =
                    if req.incumbent_values.is_none() && picks.len() > 16 && batch_cap > 1 {
                        (picks.len() / 8).clamp(1, batch_cap)
                    } else {
                        1
                    };

                let mut tighten_ok = true;
                for &(col, dir, below) in picks.iter().take(batch_size) {
                    let (side, val) = match dir {
                        branch::BranchDirection::Down => (domain::Side::Upper, below),
                        branch::BranchDirection::Up => match below.checked_add(1) {
                            Some(v) => (domain::Side::Lower, v),
                            None => {
                                tighten_ok = false;
                                break;
                            }
                        },
                    };
                    if !tighten_box(&mut active_boxes, col, side, val)
                        || matches!(
                            lp.tighten(col, side, val),
                            Err(_) | Ok(solver::Tightened::Empty)
                        )
                        || prop.tighten(col, side, val)
                            == propagation::activity::PropagationVerdict::Empty
                    {
                        tighten_ok = false;
                        break;
                    }
                }

                if tighten_ok {
                    if prop.propagate(4_096, frame.clock_mut())
                        == propagation::activity::PropagationVerdict::Empty
                    {
                        tighten_ok = false;
                    } else {
                        sync_prop_into_lp(req.problem, &prop, &mut active_boxes, lp);
                    }
                }

                if tighten_ok {
                    let mut lp_req = lp_node::NodeSolveRequest::default();
                    lp_req.pivot_limit = solver::PivotLimit::new(req.config.pivots.get().max(512));
                    lp_req.cutoff = req.cutoff;
                    lp_req.bound_policy = lp_node::BoundEvaluationPolicy::OnDemand;

                    match lp.solve_with_cancel(lp_req, frame.clock_mut(), req.cancel) {
                        Ok(lp_node::NodeOutcome::Optimal { .. }) => {
                            step_advanced = true;
                            break;
                        }
                        Ok(lp_node::NodeOutcome::Unsolved { .. }) => {
                            if let Some(pt) = tail_complete(req.problem, &active_boxes, lp, frame) {
                                return DiveOutcome::Candidate(
                                    candidate::CandidatePoint::ReducedIntegral(pt),
                                );
                            }
                        }
                        _ => {}
                    }
                }

                // Dead end: undo and shrink batch first before spending alternate-side backtracks.
                let _ = lp.undo(step_mark);
                prop.undo(prop_mark);
                active_boxes = saved_boxes;
                if batch_size > 1 {
                    batch_cap = (batch_cap / 2).max(1);
                    continue;
                }
                break;
            }
            if step_advanced {
                continue;
            }
            if frame.is_expired() || is_cancelled(req.cancel) {
                continue;
            }
            if backtracks >= max_backtracks {
                if let Some(pt) = tail_complete(req.problem, &active_boxes, lp, frame) {
                    return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt));
                }
                return DiveOutcome::NoPoint;
            }
            backtracks = backtracks.saturating_add(1);

            if let Some(&(col, dir, below)) = picks.first() {
                let (alt_side, alt_val) = match dir {
                    branch::BranchDirection::Down => match below.checked_add(1) {
                        Some(v) => (domain::Side::Lower, v),
                        None => return DiveOutcome::NoPoint,
                    },
                    branch::BranchDirection::Up => (domain::Side::Upper, below),
                };
                if !tighten_box(&mut active_boxes, col, alt_side, alt_val)
                    || matches!(
                        lp.tighten(col, alt_side, alt_val),
                        Err(_) | Ok(solver::Tightened::Empty)
                    )
                    || prop.tighten(col, alt_side, alt_val)
                        == propagation::activity::PropagationVerdict::Empty
                {
                    return DiveOutcome::NoPoint;
                }
                let mut lp_req = lp_node::NodeSolveRequest::default();
                lp_req.pivot_limit = solver::PivotLimit::new(req.config.pivots.get().max(512));
                lp_req.cutoff = req.cutoff;
                let alt_res = lp.solve_with_cancel(lp_req, frame.clock_mut(), req.cancel);
                if !matches!(alt_res, Ok(lp_node::NodeOutcome::Optimal { .. })) {
                    if let Some(pt) = tail_complete(req.problem, &active_boxes, lp, frame) {
                        return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                            pt,
                        ));
                    }
                    return DiveOutcome::NoPoint;
                }
            } else {
                return DiveOutcome::NoPoint;
            }
        }
    }
}

/// Request bundle for [`RootSprint::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct RootSprintRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Solver configuration.
    pub config: &'a config::EngineConfig,
    /// Current telemetry snapshot.
    pub telemetry: &'a telemetry::SearchTelemetry,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> RootSprintRequest<'a> {
    /// Creates a [`RootSprintRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        config: &'a config::EngineConfig,
        telemetry: &'a telemetry::SearchTelemetry,
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            config,
            telemetry,
            cancel: None,
        }
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Root-sprint orchestrator cycling constructive, LP-guided diving, and jump passes using the
/// real [`manager::HeuristicManager`] budget.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootSprint;

impl RootSprint {
    /// Creates a [`RootSprint`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Executes up to 4 sprint cycles metered through `heur_mgr` and `clock`.
    pub fn run(
        &self,
        req: &RootSprintRequest<'_>,
        lp: &mut lp_node::NodeLp,
        heur_mgr: &mut manager::HeuristicManager,
        clock: &mut clock::WorkClock,
        rng: &mut clock::DeterministicRng,
    ) -> DiveOutcome {
        let problem = req.problem;
        let structure_store = req.structure;
        let active_level = req.active_level;
        let cfg = req.config;
        let telemetry_snap = req.telemetry;
        let cancel = req.cancel;
        if cfg.dive.root_sprint.is_off() {
            return DiveOutcome::NoPoint;
        }
        let budget = cfg
            .dive
            .root_sprint_factor
            .saturating_mul(cfg.dive.root_sprint_base.max(telemetry_snap.node_lp_raw()))
            .min(2_097_152);
        let stage_cap = (budget / 3).max(16_384);
        let bounds = active_bounds_vec(problem, &[]);
        let parent_basis = lp.save_basis(basis::WeightRetention::Keep);
        let relaxed = lp
            .iterate()
            .map_or_else(|| vec![0.0; problem.columns().len()], |it| it.col_values());

        let mut total_elapsed = 0_u64;
        for cycle in 0..4_u32 {
            if total_elapsed >= budget || is_cancelled(cancel) {
                break;
            }
            let room = budget.saturating_sub(total_elapsed).min(stage_cap);
            let before_cycle = total_elapsed;

            if cycle == 0 && cfg.dive.rapid.is_on() {
                let (used, _, res) = heur_mgr.execute_metered(
                    manager::HeuristicId::ShiftPropagate,
                    clock,
                    room,
                    telemetry_snap.node_lp_raw(),
                    |frame| {
                        let sreq = lp_free::ShiftRequest::new(
                            problem,
                            structure_store,
                            active_level,
                            &bounds,
                            &relaxed,
                            cfg.dive.rapid_starts,
                        )
                        .with_cancel(cancel);
                        match lp_free::ShiftPropagate::new().run(&sreq, frame) {
                            lp_free::LpFreeOutcome::Candidate(c) => (
                                manager::HeuristicOutcome::ProducedCandidate,
                                DiveOutcome::Candidate(c),
                            ),
                            lp_free::LpFreeOutcome::Cancelled => (
                                manager::HeuristicOutcome::NoProgress,
                                DiveOutcome::Cancelled,
                            ),
                            lp_free::LpFreeOutcome::NoPoint => {
                                (manager::HeuristicOutcome::NoProgress, DiveOutcome::NoPoint)
                            }
                        }
                    },
                );
                total_elapsed = total_elapsed.saturating_add(used);
                if !matches!(res, DiveOutcome::NoPoint) {
                    return res;
                }
            }

            let strategy = match cycle % 4 {
                0 => DiveStrategy::Coefficient,
                1 => DiveStrategy::Fractional,
                2 => DiveStrategy::VectorLength,
                _ => DiveStrategy::Guided,
            };
            let rem = budget.saturating_sub(total_elapsed).min(stage_cap);
            if rem > 0 {
                let (used, _, res) = heur_mgr.execute_metered(
                    manager::HeuristicId::Diving,
                    clock,
                    rem,
                    telemetry_snap.node_lp_raw(),
                    |frame| {
                        let dreq = DiveRequest::new(
                            problem,
                            structure_store,
                            active_level,
                            strategy,
                            &bounds,
                            &cfg.dive,
                        )
                        .with_guidance(Some(&relaxed), None, None)
                        .with_cutoff_and_cancel(None, cancel);
                        let out = DivingDriver::new().run(&dreq, lp, Some(&parent_basis), frame);
                        let h_out = match &out {
                            DiveOutcome::Candidate(_) => {
                                manager::HeuristicOutcome::ProducedCandidate
                            }
                            _ => manager::HeuristicOutcome::NoProgress,
                        };
                        (h_out, out)
                    },
                );
                total_elapsed = total_elapsed.saturating_add(used);
                if !matches!(res, DiveOutcome::NoPoint) {
                    return res;
                }
            }

            let rem = budget.saturating_sub(total_elapsed).min(stage_cap);
            if rem > 0 && cfg.dive.lp_jump.is_on() {
                let seed: Vec<i64> = bounds
                    .iter()
                    .enumerate()
                    .map(|(i, b)| {
                        let v = relaxed.get(i).copied().unwrap_or(0.0);
                        if v.is_finite() {
                            v.round().to_i64().unwrap_or(0).clamp(b.lower(), b.upper())
                        } else {
                            0_i64.clamp(b.lower(), b.upper())
                        }
                    })
                    .collect();
                let (used, _, res) = heur_mgr.execute_metered(
                    manager::HeuristicId::FeasibilityJump,
                    clock,
                    rem,
                    telemetry_snap.node_lp_raw(),
                    |frame| {
                        let jreq = lp_free::JumpRequest::new(
                            problem,
                            active_level,
                            &bounds,
                            &seed,
                            lp_free::JumpConfig::default(),
                        )
                        .with_cancel(cancel);
                        match lp_free::FeasibilityJump::new().run(&jreq, rng, frame) {
                            lp_free::LpFreeOutcome::Candidate(c) => (
                                manager::HeuristicOutcome::ProducedCandidate,
                                DiveOutcome::Candidate(c),
                            ),
                            lp_free::LpFreeOutcome::Cancelled => (
                                manager::HeuristicOutcome::NoProgress,
                                DiveOutcome::Cancelled,
                            ),
                            lp_free::LpFreeOutcome::NoPoint => {
                                (manager::HeuristicOutcome::NoProgress, DiveOutcome::NoPoint)
                            }
                        }
                    },
                );
                total_elapsed = total_elapsed.saturating_add(used);
                if !matches!(res, DiveOutcome::NoPoint) {
                    return res;
                }
            }

            if total_elapsed == before_cycle {
                break;
            }
        }

        DiveOutcome::NoPoint
    }
}

/// Request bundle for [`FeasibilityPump::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct PumpRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Optional initial LP relaxation point.
    pub seed_relaxed: Option<&'a [f64]>,
    /// Pump configuration parameters.
    pub config: &'a config::DiveConfig,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> PumpRequest<'a> {
    /// Creates a [`PumpRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        config: &'a config::DiveConfig,
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            seed_relaxed: None,
            config,
            cancel: None,
        }
    }

    /// Attaches an optional LP relaxation seed point.
    #[must_use]
    pub const fn with_seed(mut self, seed_relaxed: Option<&'a [f64]>) -> Self {
        self.seed_relaxed = seed_relaxed;
        self
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Two-stage projection-LP feasibility pump (`Binaries` -> `Integers`) using
/// [`milp_lp::solver::LpBuilder`] and [`clock::ClockFrame`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeasibilityPump;

impl FeasibilityPump {
    /// Creates a [`FeasibilityPump`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs the two-stage feasibility pump described by `req`, bounded by `frame`.
    pub fn run(
        &self,
        req: &PumpRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> DiveOutcome {
        let problem = req.problem;
        let structure_store = req.structure;
        let active_level = req.active_level;
        let seed_relaxed = req.seed_relaxed;
        let cfg = req.config;
        let cancel = req.cancel;
        if cfg.pump_mode == types::PumpMode::Off {
            return DiveOutcome::NoPoint;
        }
        let boxes = active_bounds_vec(problem, &[]);
        let binary_cols: Vec<column::Id> = problem
            .columns()
            .iter()
            .filter(|(id, c)| {
                c.integrality() == column::Integrality::Integer
                    && boxes
                        .get(id.slot())
                        .is_some_and(|b| b.lower() >= 0 && b.upper() <= 1 && !b.is_fixed())
            })
            .map(|(id, _)| id)
            .collect();
        let general_int_cols: Vec<column::Id> = problem
            .columns()
            .iter()
            .filter(|(id, c)| {
                c.integrality() == column::Integrality::Integer
                    && boxes
                        .get(id.slot())
                        .is_some_and(|b| !b.is_fixed() && (b.lower() < 0 || b.upper() > 1))
            })
            .map(|(id, _)| id)
            .collect();

        if binary_cols.is_empty() && general_int_cols.is_empty() {
            return DiveOutcome::NoPoint;
        }

        let costs = level_costs(problem, active_level);
        let mut base_pump_lp = build_base_pump_lp(problem, &boxes, &costs);

        let has_continuous = problem
            .columns()
            .iter()
            .any(|(_, c)| c.integrality() != column::Integrality::Integer);

        let mut lp_vals = match seed_relaxed {
            Some(s) if s.len() == problem.columns().len() => s.to_vec(),
            _ => match base_pump_lp.as_mut().and_then(|base| {
                base.lp
                    .solve_steered_primals(5_000, frame.clock_mut(), cancel)
                    .ok()
                    .flatten()
            }) {
                Some(v) => v,
                None => {
                    match solve_initial_relaxation(problem, active_level, &boxes, frame, cancel) {
                        Some(v) => v,
                        None => return DiveOutcome::NoPoint,
                    }
                }
            },
        };

        let locks_list: Vec<(u32, u32)> = problem
            .columns()
            .iter()
            .map(|(id, _)| {
                let lc = structure_store.locks.counts(id, active_level, None);
                (lc.down, lc.up)
            })
            .collect();

        let mut tried: BTreeSet<Vec<i64>> = BTreeSet::new();
        let mut best_near: Option<(usize, Vec<i64>)> = None;
        let stages: &[(bool, u32, u32)] =
            match (binary_cols.is_empty(), general_int_cols.is_empty()) {
                (false, false) => &[
                    (true, cfg.pump_binary_rounds, 70),
                    (false, cfg.pump_integer_rounds, 200),
                ],
                (false, true) => &[(true, cfg.pump_binary_rounds, 70)],
                (true, false) => &[(false, cfg.pump_integer_rounds, 200)],
                (true, true) => return DiveOutcome::NoPoint,
            };

        for &(binary_only, max_rounds, stall_cap) in stages {
            let active_cols = if binary_only {
                &binary_cols
            } else {
                &general_int_cols
            };
            let mut history: Vec<Vec<i64>> = Vec::new();
            let mut stall_rounds = 0_u32;
            let mut best_dist: Option<f64> = None;
            let mut blend_share = if cfg.pump_mode == types::PumpMode::Objective {
                500_000_u64
            } else {
                0_u64
            };

            for _round in 0..max_rounds {
                if frame.is_expired() || is_cancelled(cancel) {
                    break;
                }
                let mut rounded = round_nearest_direct(problem, &boxes, &lp_vals);
                frame.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(active_cols.len()).unwrap_or(1).max(1),
                );
                let all_active_near = active_cols.iter().all(|c| {
                    let lv = lp_vals.get(c.slot()).copied().unwrap_or(0.0);
                    let tv = rounded
                        .get(c.slot())
                        .copied()
                        .unwrap_or(0)
                        .to_f64()
                        .unwrap_or(0.0);
                    (lv - tv).abs() <= 1e-4
                });
                let viols = count_row_feasibility_violations(problem, &rounded);
                if (viols == 0
                    || (has_continuous
                        && all_active_near
                        && (!binary_only || general_int_cols.is_empty())))
                    && tried.insert(rounded.clone())
                {
                    let cont_ok = !has_continuous
                        || complete_continuous_feasible(
                            &mut base_pump_lp,
                            problem,
                            &costs,
                            &rounded,
                            frame,
                            cancel,
                        );
                    if cont_ok {
                        return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                            point::Point::new(rounded),
                        ));
                    }
                }
                if viols > 0 && viols <= 256 {
                    let replace = best_near.as_ref().is_none_or(|(bv, _)| viols < *bv);
                    if replace {
                        best_near = Some((viols, rounded.clone()));
                    }
                }

                // Cycle detection & random perturbation over active columns.
                let key: Vec<i64> = active_cols
                    .iter()
                    .map(|c| rounded.get(c.slot()).copied().unwrap_or(0))
                    .collect();
                if history.last() == Some(&key) {
                    let lo_f = cfg.pump_flips.0.min(cfg.pump_flips.1);
                    let hi_f = cfg.pump_flips.0.max(cfg.pump_flips.1);
                    let span = u64::from(hi_f.saturating_sub(lo_f)).saturating_add(1);
                    let flips =
                        usize::try_from(u64::from(lo_f) + rng.next_bounded(span)).unwrap_or(10);
                    let mut ranked: Vec<(f64, column::Id)> = active_cols
                        .iter()
                        .copied()
                        .map(|c| {
                            let lp_v = lp_vals.get(c.slot()).copied().unwrap_or(0.0);
                            let t_v = rounded
                                .get(c.slot())
                                .copied()
                                .unwrap_or(0)
                                .to_f64()
                                .unwrap_or(0.0);
                            ((lp_v - t_v).abs(), c)
                        })
                        .collect();
                    ranked.sort_by(|(da, ca), (db, cb)| db.total_cmp(da).then_with(|| ca.cmp(cb)));
                    for &(_, col) in ranked.iter().take(flips) {
                        flip_target(col, &boxes, &lp_vals, &mut rounded);
                    }
                } else if history.contains(&key) {
                    for &col in active_cols {
                        let lp_v = lp_vals.get(col.slot()).copied().unwrap_or(0.0);
                        let t_v = rounded
                            .get(col.slot())
                            .copied()
                            .unwrap_or(0)
                            .to_f64()
                            .unwrap_or(0.0);
                        let noise = rng.next_bounded(1_001).to_f64().unwrap_or(0.0) / 1_000.0 - 0.3;
                        if (lp_v - t_v).abs() + noise.max(0.0) > 0.5 {
                            flip_target(col, &boxes, &lp_vals, &mut rounded);
                        }
                    }
                }
                history.push(
                    active_cols
                        .iter()
                        .map(|c| rounded.get(c.slot()).copied().unwrap_or(0))
                        .collect(),
                );
                if history.len() > 3 {
                    history.remove(0);
                }

                // Solve projection LP toward `rounded`, reusing warm persistent `base_pump_lp`
                // whenever all active projection targets sit at column bounds.
                let proj = ProjectionSpec {
                    problem,
                    boxes: &boxes,
                    target: &rounded,
                    locks: &locks_list,
                    costs: &costs,
                    blend_share_ppm: blend_share,
                    binary_only,
                };
                let Some(next_lp) = solve_projection_lp(&mut base_pump_lp, &proj, frame, cancel)
                else {
                    break;
                };
                lp_vals = next_lp;
                if blend_share >= 10_000 {
                    blend_share = blend_share.saturating_mul(7) / 10;
                }

                let dist: f64 = active_cols
                    .iter()
                    .map(|c| {
                        let lv = lp_vals.get(c.slot()).copied().unwrap_or(0.0);
                        let tv = rounded
                            .get(c.slot())
                            .copied()
                            .unwrap_or(0)
                            .to_f64()
                            .unwrap_or(0.0);
                        (lv - tv).abs()
                    })
                    .sum();
                if dist <= PUMP_REACHED_EPS {
                    let final_pt = round_nearest_direct(problem, &boxes, &lp_vals);
                    if (count_row_feasibility_violations(problem, &final_pt) == 0
                        || (has_continuous && (!binary_only || general_int_cols.is_empty())))
                        && tried.insert(final_pt.clone())
                    {
                        let cont_ok = !has_continuous
                            || complete_continuous_feasible(
                                &mut base_pump_lp,
                                problem,
                                &costs,
                                &final_pt,
                                frame,
                                cancel,
                            );
                        if cont_ok {
                            return DiveOutcome::Candidate(
                                candidate::CandidatePoint::ReducedIntegral(point::Point::new(
                                    final_pt,
                                )),
                            );
                        }
                    }
                    if stall_rounds >= stall_cap {
                        break;
                    }
                }
                if best_dist.is_none_or(|b| dist < b * 0.9) {
                    best_dist = Some(dist);
                    stall_rounds = 0;
                } else {
                    stall_rounds = stall_rounds.saturating_add(1);
                    if stall_rounds >= stall_cap {
                        break;
                    }
                }
            }
        }

        if is_cancelled(cancel) {
            return DiveOutcome::Cancelled;
        }
        if let Some((_, near_vals)) = best_near {
            let jreq = lp_free::JumpRequest::new(
                problem,
                active_level,
                &boxes,
                &near_vals,
                lp_free::JumpConfig::default(),
            )
            .with_cancel(cancel);
            let mut jump_frame = frame.clock_mut().push_frame(131_072);
            let jump_out = lp_free::FeasibilityJump::new().run(&jreq, rng, &mut jump_frame);
            let _ = jump_frame.finish();
            if let lp_free::LpFreeOutcome::Candidate(cand) = jump_out {
                return DiveOutcome::Candidate(cand);
            }
        }

        DiveOutcome::NoPoint
    }
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(AtomicOrdering::Acquire))
}

fn active_bounds_vec(
    problem: &problem::MipProblem,
    bounds: &[domain::Bounds],
) -> Vec<domain::Bounds> {
    if bounds.len() == problem.columns().len() {
        return bounds.to_vec();
    }
    problem
        .columns()
        .iter()
        .map(|(_, col)| {
            let lo = match col.lower() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            let hi = match col.upper() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            domain::Bounds::steered(lo, hi).unwrap_or(domain::Bounds::ZERO)
        })
        .collect()
}

fn level_costs(problem: &problem::MipProblem, active_level: level::Id) -> Vec<i64> {
    let mut costs = vec![0_i64; problem.columns().len()];
    if let Some(lvl) = problem.objectives().level(active_level)
        && let Some(obj) = problem.objectives().objective(lvl.objective())
    {
        for &(col, coeff) in obj.terms() {
            if let Some(slot) = costs.get_mut(col.slot()) {
                *slot = coeff;
            }
        }
    }

    costs
}

fn column_degrees(problem: &problem::MipProblem) -> Vec<u32> {
    let mut degrees = vec![0_u32; problem.columns().len()];
    for (_, r_def) in problem.rows().iter() {
        for &(col, coeff) in r_def.terms() {
            if coeff != 0
                && let Some(slot) = degrees.get_mut(col.slot())
            {
                *slot = slot.saturating_add(1);
            }
        }
    }

    degrees
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn pick_dive_candidates(
    req: &DiveRequest<'_>,
    boxes: &[domain::Bounds],
    primals: &[f64],
    costs: &[i64],
    degrees: &[u32],
) -> Vec<(column::Id, branch::BranchDirection, i64)> {
    let mut scored: Vec<(f64, u32, f64, column::Id, branch::BranchDirection, i64)> = Vec::new();
    for (col_id, col_def) in req.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(b) = boxes.get(col_id.slot()).copied() else {
            continue;
        };
        if b.is_fixed() {
            continue;
        }
        let v = primals.get(col_id.slot()).copied().unwrap_or(0.0);
        if !v.is_finite() || (v - v.round()).abs() <= INTEGRALITY_EPS {
            continue;
        }
        let Some(cand) = branch::BranchCandidate::from_lp(col_id, b, v) else {
            continue;
        };
        let d_down = cand.dist_down;
        let d_up = cand.dist_up;
        let closer_dir = if d_down <= d_up {
            branch::BranchDirection::Down
        } else {
            branch::BranchDirection::Up
        };
        let min_frac = d_down.min(d_up);

        let (dir, primary, sec_u32, tert) = match req.strategy {
            DiveStrategy::Fractional => (closer_dir, normalize_zero(min_frac), 0, 0.0),
            DiveStrategy::Coefficient => {
                let lc = req.structure.locks.counts(col_id, req.active_level, None);
                let cost = costs
                    .get(col_id.slot())
                    .copied()
                    .unwrap_or(0)
                    .to_f64()
                    .unwrap_or(0.0);
                let dir = if lc.down < lc.up {
                    branch::BranchDirection::Down
                } else if lc.up < lc.down {
                    branch::BranchDirection::Up
                } else if cost > 0.0 {
                    branch::BranchDirection::Down
                } else if cost < 0.0 {
                    branch::BranchDirection::Up
                } else {
                    closer_dir
                };
                let locks_used = match dir {
                    branch::BranchDirection::Down => lc.down,
                    branch::BranchDirection::Up => lc.up,
                };
                let worse = match dir {
                    branch::BranchDirection::Down => -cost * d_down,
                    branch::BranchDirection::Up => cost * d_up,
                };
                (
                    dir,
                    normalize_zero(worse),
                    locks_used,
                    normalize_zero(min_frac),
                )
            }
            DiveStrategy::VectorLength => {
                let deg = f64::from(degrees.get(col_id.slot()).copied().unwrap_or(0));
                let score = min_frac / (deg + 1.0);
                (
                    closer_dir,
                    normalize_zero(score),
                    0,
                    normalize_zero(min_frac),
                )
            }
            DiveStrategy::Linesearch => {
                if let Some(root_p) = req.root_point
                    && let Some(&r_val) = root_p.get(col_id.slot())
                {
                    let diff = v - r_val;
                    if diff.abs() > RAY_EPS {
                        if diff > 0.0 {
                            (
                                branch::BranchDirection::Up,
                                normalize_zero(d_up / diff),
                                0,
                                0.0,
                            )
                        } else {
                            (
                                branch::BranchDirection::Down,
                                normalize_zero(d_down / (-diff)),
                                0,
                                0.0,
                            )
                        }
                    } else {
                        continue;
                    }
                } else {
                    (closer_dir, normalize_zero(min_frac), 0, 0.0)
                }
            }
            DiveStrategy::Guided => {
                if let Some(inc) = req.incumbent_values
                    && let Some(&target) = inc.get(col_id.slot())
                {
                    let dir = if target <= cand.below {
                        branch::BranchDirection::Down
                    } else {
                        branch::BranchDirection::Up
                    };
                    let gap = (v - target.to_f64().unwrap_or(0.0)).abs();
                    let dist = match dir {
                        branch::BranchDirection::Down => d_down,
                        branch::BranchDirection::Up => d_up,
                    };
                    (dir, normalize_zero(gap), 0, normalize_zero(dist))
                } else if let Some(pc) = req.pseudocosts {
                    let ed = pc.estimate(col_id, branch::BranchDirection::Down, d_down);
                    let eu = pc.estimate(col_id, branch::BranchDirection::Up, d_up);
                    if ed <= eu {
                        (
                            branch::BranchDirection::Down,
                            normalize_zero(ed),
                            0,
                            normalize_zero(min_frac),
                        )
                    } else {
                        (
                            branch::BranchDirection::Up,
                            normalize_zero(eu),
                            0,
                            normalize_zero(min_frac),
                        )
                    }
                } else {
                    (closer_dir, normalize_zero(min_frac), 0, 0.0)
                }
            }
        };

        scored.push((primary, sec_u32, tert, col_id, dir, cand.below));
    }

    if scored.is_empty() && req.strategy != DiveStrategy::Fractional {
        let fallback_req = DiveRequest {
            strategy: DiveStrategy::Fractional,
            ..*req
        };
        return pick_dive_candidates(&fallback_req, boxes, primals, costs, degrees);
    }

    scored.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.0.total_cmp(&b.0))
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    scored
        .into_iter()
        .map(|(_, _, _, col, dir, below)| (col, dir, below))
        .collect()
}

fn tighten_box(
    boxes: &mut [domain::Bounds],
    col: column::Id,
    side: domain::Side,
    value: i64,
) -> bool {
    let Some(cur) = boxes.get_mut(col.slot()) else {
        return false;
    };
    let (lo, hi) = match side {
        domain::Side::Lower => (cur.lower().max(value), cur.upper()),
        domain::Side::Upper => (cur.lower(), cur.upper().min(value)),
    };
    if lo > hi {
        return false;
    }
    if let Ok(next) = domain::Bounds::new(lo, hi) {
        *cur = next;
        true
    } else {
        false
    }
}

fn sync_prop_into_lp(
    problem: &problem::MipProblem,
    prop: &propagation::activity::ActivityPropagator<'_>,
    boxes: &mut [domain::Bounds],
    lp: &mut lp_node::NodeLp,
) {
    for (col_id, _) in problem.columns().iter() {
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            continue;
        };
        let Some(cur) = boxes.get(col_id.slot()).copied() else {
            continue;
        };
        if let domain::Endpoint::Finite(lo) = lo_ep
            && lo > cur.lower()
            && tighten_box(boxes, col_id, domain::Side::Lower, lo)
        {
            let _ = lp.tighten(col_id, domain::Side::Lower, lo);
        }
        if let domain::Endpoint::Finite(hi) = hi_ep
            && hi < cur.upper()
            && tighten_box(boxes, col_id, domain::Side::Upper, hi)
        {
            let _ = lp.tighten(col_id, domain::Side::Upper, hi);
        }
    }
}

fn tail_complete(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    lp: &lp_node::NodeLp,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<point::Point> {
    let lp_vals = lp.iterate().map(|it| it.col_values()).unwrap_or_default();
    let vals = round_with_propagation(problem, boxes, &lp_vals, frame);
    if count_pure_int_violations(problem, &vals) == 0 {
        Some(point::Point::new(vals))
    } else {
        None
    }
}

fn round_nearest_direct(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    lp_vals: &[f64],
) -> Vec<i64> {
    problem
        .columns()
        .iter()
        .map(|(col, col_def)| {
            let Some(b) = boxes.get(col.slot()).copied() else {
                return 0;
            };
            if col_def.integrality() != column::Integrality::Integer || b.is_fixed() {
                return 0_i64.clamp(b.lower(), b.upper());
            }
            let v = lp_vals.get(col.slot()).copied().unwrap_or(0.0);
            if v.is_finite() {
                v.round().to_i64().unwrap_or(0).clamp(b.lower(), b.upper())
            } else {
                0_i64.clamp(b.lower(), b.upper())
            }
        })
        .collect()
}

fn round_with_propagation(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    lp_vals: &[f64],
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<i64> {
    let mut prop = propagation::activity::ActivityPropagator::with_bounds(problem, boxes);
    let mut order: Vec<(bool, f64, column::Id)> = problem
        .columns()
        .iter()
        .filter(|(_, c)| c.integrality() == column::Integrality::Integer)
        .map(|(id, _)| {
            let b = boxes
                .get(id.slot())
                .copied()
                .unwrap_or(domain::Bounds::ZERO);
            let is_bin = b.lower() >= 0 && b.upper() <= 1;
            let v = lp_vals.get(id.slot()).copied().unwrap_or(0.0);
            let frac = if v.is_finite() {
                (v - v.round()).abs()
            } else {
                0.5
            };
            (!is_bin, frac, id)
        })
        .collect();
    order.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut chosen_vals: Vec<i64> = boxes.iter().map(|b| b.lower()).collect();
    let mut backtracks = 0_usize;

    for (_, _, col) in order {
        let Some((lo_ep, hi_ep)) = prop.bounds(col) else {
            continue;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        let v = lp_vals.get(col.slot()).copied().unwrap_or(0.0);
        let nearest = if v.is_finite() {
            v.round().to_i64().unwrap_or(0).clamp(lo, hi)
        } else {
            0_i64.clamp(lo, hi)
        };
        if lo == hi || frame.is_expired() {
            if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                *slot = nearest;
            }
            continue;
        }

        let mark = prop.mark();
        let ok = prop.tighten(col, domain::Side::Lower, nearest)
            != propagation::activity::PropagationVerdict::Empty
            && prop.tighten(col, domain::Side::Upper, nearest)
                != propagation::activity::PropagationVerdict::Empty
            && prop.propagate(2_048, frame.clock_mut())
                != propagation::activity::PropagationVerdict::Empty;
        if ok {
            if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                *slot = nearest;
            }
        } else {
            prop.undo(mark);
            if backtracks < PUMP_ROUND_BACKTRACKS {
                backtracks = backtracks.saturating_add(1);
                let alt = if nearest < hi {
                    nearest + 1
                } else {
                    nearest - 1
                }
                .clamp(lo, hi);
                let mark2 = prop.mark();
                let ok2 = prop.tighten(col, domain::Side::Lower, alt)
                    != propagation::activity::PropagationVerdict::Empty
                    && prop.tighten(col, domain::Side::Upper, alt)
                        != propagation::activity::PropagationVerdict::Empty
                    && prop.propagate(2_048, frame.clock_mut())
                        != propagation::activity::PropagationVerdict::Empty;
                if ok2 {
                    if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                        *slot = alt;
                    }
                    continue;
                }
                prop.undo(mark2);
            }
            if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                *slot = nearest;
            }
        }
    }

    chosen_vals
}

fn flip_target(col: column::Id, boxes: &[domain::Bounds], lp_vals: &[f64], rounded: &mut [i64]) {
    let Some(b) = boxes.get(col.slot()).copied() else {
        return;
    };
    let Some(cur) = rounded.get_mut(col.slot()) else {
        return;
    };
    if b.lower() >= 0 && b.upper() <= 1 {
        *cur = b.lower().saturating_add(b.upper()).saturating_sub(*cur);
    } else {
        let cur_f = cur.to_f64().unwrap_or(0.0);
        let lp_v = lp_vals.get(col.slot()).copied().unwrap_or(cur_f);
        let dir = if lp_v >= cur_f { 1 } else { -1 };
        let next = cur.saturating_add(dir).clamp(b.lower(), b.upper());
        *cur = if next == *cur {
            cur.saturating_sub(dir).clamp(b.lower(), b.upper())
        } else {
            next
        };
    }
}

fn count_row_feasibility_violations(problem: &problem::MipProblem, values: &[i64]) -> usize {
    problem
        .rows()
        .iter()
        .filter(|(_, r)| {
            let mut act_int = 0_i128;
            let mut cont_min: Option<i128> = Some(0);
            let mut cont_max: Option<i128> = Some(0);
            for &(col, coeff) in r.terms() {
                if coeff == 0 {
                    continue;
                }
                let Some(col_def) = problem.columns().get(col) else {
                    continue;
                };
                if col_def.integrality() == column::Integrality::Integer {
                    let v = values.get(col.slot()).copied().unwrap_or(0);
                    act_int =
                        act_int.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
                } else {
                    let (tlo, thi) = lp_free::continuous_term_range(
                        i128::from(coeff),
                        col_def.lower(),
                        col_def.upper(),
                    );
                    cont_min = match (cont_min, tlo) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                    cont_max = match (cont_max, thi) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
            }
            let (lo, hi) = r.bounds();
            let lo_broken = match (lo, cont_max) {
                (Some(l), Some(cm)) => act_int.saturating_add(cm) < i128::from(l),
                _ => false,
            };
            let hi_broken = match (hi, cont_min) {
                (Some(h), Some(cm)) => act_int.saturating_add(cm) > i128::from(h),
                _ => false,
            };
            lo_broken || hi_broken
        })
        .count()
}

fn count_pure_int_violations(problem: &problem::MipProblem, values: &[i64]) -> usize {
    problem
        .rows()
        .iter()
        .filter(|(_, r)| {
            let pure_int = r.terms().iter().all(|(col, _)| {
                problem
                    .columns()
                    .get(*col)
                    .is_some_and(|d| d.integrality() == column::Integrality::Integer)
            });
            if !pure_int {
                return false;
            }
            let mut act = 0_i128;
            for &(col, coeff) in r.terms() {
                let v = values.get(col.slot()).copied().unwrap_or(0);
                act = act.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
            }
            !r.domain_range().contains(act)
        })
        .count()
}

fn solve_initial_relaxation(
    problem: &problem::MipProblem,
    active_level: level::Id,
    boxes: &[domain::Bounds],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<f64>> {
    let mut builder = solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, _) in problem.columns().iter() {
        let b = boxes.get(col_id.slot()).copied()?;
        vars.push(builder.add_bounded(b.lower(), b.upper()).ok()?);
    }
    for (_, r_def) in problem.rows().iter() {
        let terms: Vec<(solver::Var, i64)> = r_def
            .terms()
            .iter()
            .filter_map(|&(c, v)| Some((*vars.get(c.slot())?, v)))
            .collect();
        builder.add_row(terms, r_def.domain_range()).ok()?;
    }
    let costs = level_costs(problem, active_level);
    let obj_terms: Vec<(solver::Var, i64)> = vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = costs.get(i).copied().unwrap_or(0);
            (c != 0).then_some((v, c))
        })
        .collect();
    builder
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .ok()?;
    let mut lp = builder.build().ok()?;
    let out = lp
        .solve_with_cancel(5_000, frame.clock_mut(), cancel)
        .ok()?;
    let primals = out.primals_slice()?;

    Some(
        primals
            .iter()
            .map(|r| {
                let b = r.to_big_rational();
                b.numer().to_f64().unwrap_or(0.0) / b.denom().to_f64().unwrap_or(1.0)
            })
            .collect(),
    )
}

struct ProjectionSpec<'a> {
    problem: &'a problem::MipProblem,
    boxes: &'a [domain::Bounds],
    target: &'a [i64],
    locks: &'a [(u32, u32)],
    costs: &'a [i64],
    blend_share_ppm: u64,
    binary_only: bool,
}

struct BasePumpLp {
    lp: solver::LpSolver,
    vars: Vec<solver::Var>,
}

fn build_base_pump_lp(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    costs: &[i64],
) -> Option<BasePumpLp> {
    let mut builder = solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, _) in problem.columns().iter() {
        let b = boxes.get(col_id.slot()).copied()?;
        vars.push(builder.add_bounded(b.lower(), b.upper()).ok()?);
    }
    for (_, r_def) in problem.rows().iter() {
        let terms: Vec<(solver::Var, i64)> = r_def
            .terms()
            .iter()
            .filter_map(|&(c, v)| Some((*vars.get(c.slot())?, v)))
            .collect();
        builder.add_row(terms, r_def.domain_range()).ok()?;
    }
    let obj_terms: Vec<(solver::Var, i64)> = vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = costs.get(i).copied().unwrap_or(0);
            (c != 0).then_some((v, c))
        })
        .collect();
    builder
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .ok()?;
    let opts = solver::LpOptions::new().with_presolve(solver::PresolveMode::Off);
    let lp = builder.build_with_options(opts).ok()?;

    Some(BasePumpLp { lp, vars })
}

fn complete_continuous_feasible(
    base: &mut Option<BasePumpLp>,
    problem: &problem::MipProblem,
    costs: &[i64],
    rounded: &[i64],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> bool {
    let Some(base_lp) = base.as_mut() else {
        return true;
    };
    let mark = base_lp.lp.mark();
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(&var) = base_lp.vars.get(col_id.slot()) else {
            let _ = base_lp.lp.undo(mark);
            return false;
        };
        let target = rounded.get(col_id.slot()).copied().unwrap_or(0);
        if matches!(
            base_lp.lp.tighten(var, solver::Side::Lower, target),
            Ok(solver::Tightened::Empty) | Err(_)
        ) || matches!(
            base_lp.lp.tighten(var, solver::Side::Upper, target),
            Ok(solver::Tightened::Empty) | Err(_)
        ) {
            let _ = base_lp.lp.undo(mark);
            return false;
        }
    }
    let obj_terms: Vec<(solver::Var, i64)> = base_lp
        .vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = costs.get(i).copied().unwrap_or(0);
            (c != 0).then_some((v, c))
        })
        .collect();
    let ok = base_lp
        .lp
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .is_ok()
        && base_lp
            .lp
            .solve_steered_primals(1_000, frame.clock_mut(), cancel)
            .ok()
            .flatten()
            .is_some();
    let _ = base_lp.lp.undo(mark);

    ok
}

fn solve_projection_lp(
    base: &mut Option<BasePumpLp>,
    spec: &ProjectionSpec<'_>,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<f64>> {
    let problem = spec.problem;
    let boxes = spec.boxes;
    let target = spec.target;
    let locks = spec.locks;
    let costs = spec.costs;
    let blend_share_ppm = spec.blend_share_ppm;
    let binary_only = spec.binary_only;

    // Fast persistent warm-started path whenever no interior split slacks are needed
    // (always holds in binary stage and whenever general-integer targets sit at bounds).
    let needs_interior = !binary_only
        && problem.columns().iter().any(|(col_id, col_def)| {
            if col_def.integrality() != column::Integrality::Integer {
                return false;
            }
            let Some(b) = boxes.get(col_id.slot()).copied() else {
                return false;
            };
            if b.is_fixed() {
                return false;
            }
            let (dl, ul) = locks.get(col_id.slot()).copied().unwrap_or((0, 0));
            if (dl == 0) != (ul == 0) {
                return false;
            }
            let t = target
                .get(col_id.slot())
                .copied()
                .unwrap_or(b.lower())
                .clamp(b.lower(), b.upper());
            t > b.lower() && t < b.upper()
        });

    if !needs_interior && let Some(base_lp) = base.as_mut() {
        let mut obj_terms: Vec<(solver::Var, i64)> = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            let b = boxes.get(col_id.slot()).copied()?;
            if b.is_fixed() {
                continue;
            }
            let is_bin = b.lower() >= 0 && b.upper() <= 1;
            if binary_only && !is_bin {
                continue;
            }
            let (dl, ul) = locks.get(col_id.slot()).copied().unwrap_or((0, 0));
            if (dl == 0) != (ul == 0) {
                continue;
            }
            let t = target
                .get(col_id.slot())
                .copied()
                .unwrap_or(b.lower())
                .clamp(b.lower(), b.upper());
            let var = *base_lp.vars.get(col_id.slot())?;
            let dist_w = if blend_share_ppm > 0 {
                1_000_i64
            } else {
                1_i64
            };
            if t == b.lower() {
                obj_terms.push((var, dist_w));
            } else if t == b.upper() {
                obj_terms.push((var, -dist_w));
            }
        }
        if blend_share_ppm > 0 {
            let obj_scale = i64::try_from(blend_share_ppm / 1_000).unwrap_or(0);
            if obj_scale > 0 {
                for (idx, &v) in base_lp.vars.iter().enumerate() {
                    let c = costs.get(idx).copied().unwrap_or(0);
                    if c != 0
                        && let Some(sc) = c.checked_mul(obj_scale)
                    {
                        obj_terms.push((v, sc));
                    }
                }
            }
        }
        base_lp
            .lp
            .set_objective(raw::RawSense::Minimize, obj_terms)
            .ok()?;

        return base_lp
            .lp
            .solve_steered_primals(2_000, frame.clock_mut(), cancel)
            .ok()?;
    }

    let mut builder = solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, _) in problem.columns().iter() {
        let b = boxes.get(col_id.slot()).copied()?;
        vars.push(builder.add_bounded(b.lower(), b.upper()).ok()?);
    }
    for (_, r_def) in problem.rows().iter() {
        let terms: Vec<(solver::Var, i64)> = r_def
            .terms()
            .iter()
            .filter_map(|&(c, v)| Some((*vars.get(c.slot())?, v)))
            .collect();
        builder.add_row(terms, r_def.domain_range()).ok()?;
    }

    let mut obj_terms: Vec<(solver::Var, i64)> = Vec::new();
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = boxes.get(col_id.slot()).copied()?;
        if b.is_fixed() {
            continue;
        }
        let is_bin = b.lower() >= 0 && b.upper() <= 1;
        if binary_only && !is_bin {
            continue;
        }
        let (dl, ul) = locks.get(col_id.slot()).copied().unwrap_or((0, 0));
        if (dl == 0) != (ul == 0) {
            continue;
        }
        let t = target
            .get(col_id.slot())
            .copied()
            .unwrap_or(b.lower())
            .clamp(b.lower(), b.upper());
        let var = *vars.get(col_id.slot())?;
        let dist_w = if blend_share_ppm > 0 {
            1_000_i64
        } else {
            1_i64
        };
        if t == b.lower() {
            obj_terms.push((var, dist_w));
        } else if t == b.upper() {
            obj_terms.push((var, -dist_w));
        } else if let Some(span) = b.upper().checked_sub(b.lower()) {
            let d_var = builder.add_bounded(0, span).ok()?;
            let _ = builder.add_ge([(d_var, 1), (var, -1)], -t);
            let _ = builder.add_ge([(d_var, 1), (var, 1)], t);
            obj_terms.push((d_var, dist_w));
        }
    }

    if blend_share_ppm > 0 {
        let obj_scale = i64::try_from(blend_share_ppm / 1_000).unwrap_or(0);
        if obj_scale > 0 {
            for (idx, &v) in vars.iter().enumerate() {
                let c = costs.get(idx).copied().unwrap_or(0);
                if c != 0
                    && let Some(sc) = c.checked_mul(obj_scale)
                {
                    obj_terms.push((v, sc));
                }
            }
        }
    }

    builder
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .ok()?;
    let opts = solver::LpOptions::new().with_presolve(solver::PresolveMode::Off);
    let mut lp = builder.build_with_options(opts).ok()?;
    let primals = lp
        .solve_steered_primals(2_000, frame.clock_mut(), cancel)
        .ok()??;

    Some(
        vars.iter()
            .map(|v| primals.get(v.index()).copied().unwrap_or(0.0))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::{basis, node as lp_node, solver, structure};

    use crate::config;
    use crate::heur::{diving, manager};
    use crate::telemetry;

    #[test]
    fn dive_bandit_root_sprint_and_feasibility_pump_work_without_simplex() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 2), (y, 3)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let mut bandit = diving::DiveBanditLedger::new();
        assert_eq!(
            bandit.select(false, 0, false),
            diving::DiveStrategy::Fractional
        );
        bandit.record(diving::DiveStrategy::Fractional, 100, false);
        assert_eq!(
            bandit.select(false, 0, false),
            diving::DiveStrategy::Coefficient
        );

        let mut nlp =
            lp_node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let _ = nlp
            .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        let parent_basis = nlp.save_basis(basis::WeightRetention::Keep);
        let store = structure::Structure::new();
        let cfg = config::EngineConfig::default();

        let mut frame = clk.push_frame(50_000);
        let dreq = diving::DiveRequest::new(
            &problem,
            &store,
            level::Id::new(0),
            diving::DiveStrategy::Coefficient,
            &[],
            &cfg.dive,
        );
        let d_out =
            diving::DivingDriver::new().run(&dreq, &mut nlp, Some(&parent_basis), &mut frame);
        assert!(matches!(d_out, diving::DiveOutcome::Candidate(_)));
        let _ = frame.finish();

        let mut mgr = manager::HeuristicManager::new();
        let tel = telemetry::SearchTelemetry::default();
        let mut rng = clock::DeterministicRng::new(1, 0, 0, clock::WorkerId::MAIN);
        let sreq = diving::RootSprintRequest::new(&problem, &store, level::Id::new(0), &cfg, &tel);
        let s_out = diving::RootSprint::new().run(&sreq, &mut nlp, &mut mgr, &mut clk, &mut rng);
        assert!(matches!(s_out, diving::DiveOutcome::Candidate(_)));

        let mut p_frame = clk.push_frame(100_000);
        let preq = diving::PumpRequest::new(&problem, &store, level::Id::new(0), &cfg.dive)
            .with_seed(Some(&[0.5, 0.5]));
        let p_out = diving::FeasibilityPump::new().run(&preq, &mut rng, &mut p_frame);
        assert!(matches!(p_out, diving::DiveOutcome::Candidate(_)));
    }
}
