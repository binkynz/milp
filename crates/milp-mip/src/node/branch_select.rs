//! Strong-branching probe loop execution and indicator/priority candidate selection for
//! [`crate::node::branch::BranchScheduler`].
//!
//! # References
//!
//! - Tobias Achterberg, Thorsten Koch, Alexander Martin (2005). Branching rules revisited.
//!   Operations Research Letters 33(1):42-54.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use milp_core::clock;
use milp_core::domain;
use milp_core::model::{column, priority, problem};
use milp_lp::node::{self as lp_node, cuts as lp_cuts};
use milp_lp::solver;

use crate::config;
use crate::node::{self, branch, learn, probe, pseudocost, state, trail};

const FARKAS_BRANCH_SUPPORT_CAP: usize = 128;
const PROBE_WORK_CHECK_PIVOTS: u32 = 32;

pub(crate) struct BranchLearningSink<'a> {
    pub pseudocosts: &'a mut pseudocost::PseudocostDelta,
    pub learned_clauses: Option<&'a mut Vec<state::LearnedClauseRecord>>,
}

impl branch::BranchScheduler {
    pub(crate) fn probe_candidate_warm(
        &self,
        lp: &mut lp_node::NodeLp,
        session: &mut probe::ProbeSession,
        candidate: branch::BranchCandidate,
        req: &branch::BranchRequest<'_>,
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
        let up =
            if clock.is_frame_expired() || req.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                probe::SideProbeOutcome::Unfinished { exact_bound: None }
            } else {
                self.probe_side_with_reload(
                    lp,
                    session,
                    candidate,
                    pseudocost::BranchDirection::Up,
                    req,
                    clock,
                )
            };

        probe::ProbeBatchResult {
            candidate,
            down,
            up,
        }
    }

    /// Applies precomputed `(Down, Up)` strong-branching probe results in canonical order,
    /// updating `pseudocosts` and selecting the winning [`branch::BranchChoice`].
    pub fn reduce_probe_results(
        &self,
        ordered: &[(branch::BranchCandidate, f64)],
        results: &[probe::ProbeBatchResult],
        parent_obj: f64,
        pseudocosts: &mut pseudocost::PseudocostTable,
    ) -> Option<branch::BranchChoice> {
        self.reduce_probe_results_with_witness(ordered, results, parent_obj, pseudocosts)
            .0
    }

    /// Applies precomputed `(Down, Up)` strong-branching probe results and also returns the
    /// witnessing [`branch::BranchCandidate`] whenever [`branch::BranchChoice::Prune`] is selected.
    pub(crate) fn reduce_probe_results_with_witness(
        &self,
        ordered: &[(branch::BranchCandidate, f64)],
        results: &[probe::ProbeBatchResult],
        parent_obj: f64,
        pseudocosts: &mut pseudocost::PseudocostTable,
    ) -> (
        Option<branch::BranchChoice>,
        Option<branch::BranchCandidate>,
    ) {
        probe::reduce_with_sink(
            ordered,
            results,
            parent_obj,
            probe::ProbeSink::Table(pseudocosts),
        )
    }

    /// Runs sequential reliability + strong-branching selection over pre-ordered `(candidate, score)`
    /// pairs without cloning `pseudocosts`, recording all probe/closure/conflict observations into
    /// `sink`.
    pub(crate) fn select_branch_ordered_into_delta(
        &self,
        lp: &mut lp_node::NodeLp,
        ordered: &[(branch::BranchCandidate, f64)],
        req: &branch::BranchRequest<'_>,
        pseudocosts: &pseudocost::PseudocostTable,
        sink: BranchLearningSink<'_>,
        clock: &mut clock::WorkClock,
    ) -> (
        Option<branch::BranchChoice>,
        Option<branch::BranchCandidate>,
        u64,
    ) {
        if ordered.is_empty() {
            return (None, None, 0);
        }
        let (results, probes_done) = self.run_probe_loop(lp, ordered, req, pseudocosts, clock);
        if !results.is_empty() && req.cfg.probing.backoff.enabled.is_on() {
            sink.pseudocosts.sb_rounds.push(Self::classify_sb_round(
                &results,
                req.parent_obj,
                &req.cfg.probing.backoff,
            ));
        }
        if let Some(clauses_out) = sink.learned_clauses {
            for res in &results {
                if let probe::SideProbeOutcome::Closed {
                    learned_clause: Some(rec),
                    ..
                } = &res.down
                {
                    clauses_out.push(rec.clone());
                }
                if let probe::SideProbeOutcome::Closed {
                    learned_clause: Some(rec),
                    ..
                } = &res.up
                {
                    clauses_out.push(rec.clone());
                }
            }
        }
        let (choice, witness) = probe::reduce_with_sink(
            ordered,
            &results,
            req.parent_obj,
            probe::ProbeSink::Delta {
                base: pseudocosts,
                delta: sink.pseudocosts,
            },
        );

        (choice, witness, probes_done)
    }

    /// Runs sequential reliability + strong-branching selection without cloning `pseudocosts`,
    /// recording all probe/closure/conflict observations into `delta`.
    #[cfg(test)]
    pub(crate) fn select_branch_into_delta(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[branch::BranchCandidate],
        req: &branch::BranchRequest<'_>,
        pseudocosts: &pseudocost::PseudocostTable,
        delta: &mut pseudocost::PseudocostDelta,
        clock: &mut clock::WorkClock,
    ) -> (
        Option<branch::BranchChoice>,
        Option<branch::BranchCandidate>,
        u64,
    ) {
        let ordered = self.order_candidates(candidates, pseudocosts, req.cfg.hybrid);

        self.select_branch_ordered_into_delta(
            lp,
            &ordered,
            req,
            pseudocosts,
            BranchLearningSink {
                pseudocosts: delta,
                learned_clauses: None,
            },
            clock,
        )
    }

    /// Runs sequential reliability + strong-branching selection on `lp` bounded by `req.budget`
    /// and `req.cfg.probing`, returning the winning [`branch::BranchChoice`].
    pub fn select_branch(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[branch::BranchCandidate],
        req: &branch::BranchRequest<'_>,
        pseudocosts: &mut pseudocost::PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> Option<branch::BranchChoice> {
        self.select_branch_counted(lp, candidates, req, pseudocosts, clock)
            .0
    }

    /// Runs sequential reliability + strong-branching selection and returns `(choice, probes_done)`.
    pub(crate) fn select_branch_counted(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[branch::BranchCandidate],
        req: &branch::BranchRequest<'_>,
        pseudocosts: &mut pseudocost::PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> (Option<branch::BranchChoice>, u64) {
        let (choice, _, probes) =
            self.select_branch_counted_with_witness(lp, candidates, req, pseudocosts, clock);

        (choice, probes)
    }

    /// Runs sequential reliability + strong-branching selection, returning `(choice, pruned_cand, probes_done)`.
    pub(crate) fn select_branch_counted_with_witness(
        &self,
        lp: &mut lp_node::NodeLp,
        candidates: &[branch::BranchCandidate],
        req: &branch::BranchRequest<'_>,
        pseudocosts: &mut pseudocost::PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> (
        Option<branch::BranchChoice>,
        Option<branch::BranchCandidate>,
        u64,
    ) {
        let ordered = self.order_candidates(candidates, pseudocosts, req.cfg.hybrid);
        if ordered.is_empty() {
            return (None, None, 0);
        }
        let (results, probes_done) = self.run_probe_loop(lp, &ordered, req, pseudocosts, clock);
        if !results.is_empty() && req.cfg.probing.backoff.enabled.is_on() {
            let outcome =
                Self::classify_sb_round(&results, req.parent_obj, &req.cfg.probing.backoff);
            pseudocosts.record_sb_round(outcome, req.nodes_processed, &req.cfg.probing.backoff);
        }
        let (choice, witness) =
            self.reduce_probe_results_with_witness(&ordered, &results, req.parent_obj, pseudocosts);

        (choice, witness, probes_done)
    }

    fn run_probe_loop(
        &self,
        lp: &mut lp_node::NodeLp,
        ordered: &[(branch::BranchCandidate, f64)],
        req: &branch::BranchRequest<'_>,
        pseudocosts: &pseudocost::PseudocostTable,
        clock: &mut clock::WorkClock,
    ) -> (Vec<probe::ProbeBatchResult>, u64) {
        if ordered.len() <= 1 || req.budget.lookahead == 0 || req.budget.max_probes == 0 {
            return (Vec::new(), 0);
        }

        if let Some(snap) = req.parent_basis {
            let _ = lp.load_basis_or_adapt(snap);
        }
        let mut session = probe::ProbeSession::capture(lp);
        let configured_work = req.cfg.probing.budget.work.get();
        let soft_work_cap = if req.budget.work_cap > 0 {
            req.budget.work_cap.min(configured_work)
        } else {
            configured_work
        };
        let hard_mult = u64::from(req.cfg.probing.budget.hard_work_mult.get().max(1));
        let hard_work_cap = soft_work_cap.saturating_mul(hard_mult);
        let mut frame = clock.push_frame(hard_work_cap);
        let mut results: Vec<probe::ProbeBatchResult> = Vec::new();
        let mut fails = 0_u32;
        let mut probes_done = 0_u32;
        let mut best_score: Option<f64> = None;
        let abs_eps = req.cfg.lookahead.score_improve_abs_picos.as_f64();
        let rel_eps = f64::from(req.cfg.lookahead.score_improve_rel_ppm.get()) * 1.0e-6;

        for &(cand, _) in ordered {
            if frame.elapsed_raw() >= soft_work_cap
                || frame.is_expired()
                || fails >= req.budget.lookahead
                || probes_done >= req.budget.max_probes
                || req.cancel.is_some_and(|c| c.load(Ordering::Acquire))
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
                let down_solved = matches!(res.down, probe::SideProbeOutcome::Solved { .. });
                let up_solved = matches!(res.up, probe::SideProbeOutcome::Solved { .. });
                if !down_solved && !up_solved {
                    fails = fails.saturating_add(1);
                    results.push(res);
                    continue;
                }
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
                let improved = match best_score {
                    None => true,
                    Some(prev) => {
                        let margin = abs_eps.max(prev.abs() * rel_eps);
                        sc > prev + margin
                    }
                };
                if improved {
                    best_score = Some(sc);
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
        candidate: branch::BranchCandidate,
        dir: pseudocost::BranchDirection,
        req_ctx: &branch::BranchRequest<'_>,
        clock: &mut clock::WorkClock,
    ) -> probe::SideProbeOutcome {
        if clock.is_frame_expired() || req_ctx.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return probe::SideProbeOutcome::Unfinished { exact_bound: None };
        }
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
                    session.hold = lp.load_basis_or_adapt(snap).ok().map(|()| lp.hold());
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
                    learned_clause: None,
                };
            }
            Err(_) => {
                let _ = lp.undo(mark);
                return probe::SideProbeOutcome::Unfinished { exact_bound: None };
            }
            Ok(_) => {}
        }

        let problem_arc = Arc::clone(lp.problem());
        let mut pivots_rem = req_ctx.budget.probe_pivots;
        let lp_result = loop {
            let step_pivots = pivots_rem.min(PROBE_WORK_CHECK_PIVOTS);
            let mut req = lp_node::NodeSolveRequest::default();
            req.pivot_limit = solver::PivotLimit::new(step_pivots);
            req.cutoff = req_ctx.cutoff;
            req.bound_policy = lp_node::BoundEvaluationPolicy::OnDemand;
            let step_res = lp.solve_with_cancel(req, clock, req_ctx.cancel);
            pivots_rem = pivots_rem.saturating_sub(step_pivots);
            let continue_chunking = matches!(
                &step_res,
                Ok(lp_node::NodeOutcome::Unsolved {
                    cause: lp_node::NodeUnsolvedCause::Budget,
                    ..
                })
            ) && pivots_rem > 0
                && !clock.is_frame_expired()
                && !req_ctx.cancel.is_some_and(|c| c.load(Ordering::Acquire));
            if !continue_chunking {
                break step_res;
            }
        };
        let outcome = match lp_result {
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
                    let has_cut_mult = farkas.multipliers.iter().any(|(origin, mult)| {
                        !mult.is_zero() && matches!(origin, lp_cuts::NodeRowOrigin::Cut(_))
                    });
                    let active_cuts = if has_cut_mult {
                        lp.active_cuts_list()
                    } else {
                        Vec::new()
                    };
                    let (learned_columns, learned_clause) =
                        match learn::ConflictAnalyzer::analyze_farkas_with_cuts(
                            &farkas,
                            &problem_arc,
                            req_ctx.active_level,
                            req_ctx.lineage,
                            FARKAS_BRANCH_SUPPORT_CAP,
                            &active_cuts,
                        ) {
                            Some((row, cols)) => {
                                let clause = req_ctx
                                    .max_learned_clause_len
                                    .filter(|&len| len > 0)
                                    .and_then(|max_len| match req_ctx.trail {
                                        Some(trail) => learn::ConflictAnalyzer::farkas_row_to_clause_with_lp_with_trail(
                                            &row,
                                            &problem_arc,
                                            lp,
                                            trail,
                                            Some(learn::ProbeLiteral::new(
                                                candidate.column,
                                                side,
                                                bound,
                                                req_ctx.node_depth.saturating_add(1),
                                            )),
                                            max_len,
                                        ),
                                        None => learn::ConflictAnalyzer::farkas_row_to_clause_with_lp(
                                            &row,
                                            &problem_arc,
                                            lp,
                                            max_len,
                                        ),
                                    });
                                (cols, clause)
                            }
                            None => (Vec::new(), None),
                        };
                    probe::SideProbeOutcome::Closed {
                        learned_columns,
                        learned_clause,
                    }
                }
                lp_node::NodeOutcome::Cutoff { .. } => probe::SideProbeOutcome::Closed {
                    learned_columns: Vec::new(),
                    learned_clause: None,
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

    pub(super) fn find_violated_indicator(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &trail::DomainTrail,
    ) -> Option<branch::BranchCandidate> {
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
                return branch::BranchCandidate::from_lp(lit, bounds, lit_val);
            }
        }

        None
    }

    pub(super) fn class_fractional(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &trail::DomainTrail,
        class: priority::Class,
    ) -> Vec<branch::BranchCandidate> {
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

    pub(super) fn unclassed_fractional(
        &self,
        problem: &problem::MipProblem,
        iterate: &lp_node::view::NodeIterate<'_>,
        trail: &trail::DomainTrail,
    ) -> Vec<branch::BranchCandidate> {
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
) -> Option<branch::BranchCandidate> {
    let bounds = trail.bounds(col_id)?;
    if bounds.is_fixed() {
        return None;
    }
    let val = iterate.col_value(col_id)?;
    let dev = (val - val.round()).abs();
    if dev <= node::INTEGRALITY_EPS {
        return None;
    }

    branch::BranchCandidate::from_lp(col_id, bounds, val)
}

impl branch::BranchScheduler {
    /// Classifies a non-empty strong-branching probe batch for cross-node zero-gain backoff.
    pub(crate) fn classify_sb_round(
        results: &[probe::ProbeBatchResult],
        parent_obj: f64,
        cfg: &config::StrongBranchBackoffConfig,
    ) -> pseudocost::SbRoundOutcome {
        let abs_floor = cfg.zero_gain_abs_picos.as_f64();
        let rel_floor = f64::from(cfg.zero_gain_rel_ppm.get()) * 1.0e-6;
        let gain_eps = abs_floor.max(parent_obj.abs() * rel_floor);
        let productive = results.iter().any(|res| {
            side_is_productive(&res.down, parent_obj, gain_eps)
                || side_is_productive(&res.up, parent_obj, gain_eps)
        });
        if productive {
            pseudocost::SbRoundOutcome::Productive
        } else {
            pseudocost::SbRoundOutcome::ZeroGain
        }
    }
}

fn side_is_productive(side: &probe::SideProbeOutcome, parent_obj: f64, gain_eps: f64) -> bool {
    match side {
        probe::SideProbeOutcome::Closed { .. } => true,
        probe::SideProbeOutcome::Solved { objective, .. } => (*objective - parent_obj) > gain_eps,
        probe::SideProbeOutcome::Unfinished { .. } => false,
    }
}
