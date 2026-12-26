//! Strong-branching LP probing engine operating strictly through [`milp_model::lp_bridge::session::LpSession`]
//! and [`trail::BranchTrail`] with strict prefix determinism on [`clock::DetClock`].

use milp_core::problem::column;
use milp_core::{clock, domain, invariant};
use milp_exact::number;
use milp_model::kernel::{conflict, metrics};
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_simplex::bound;

use crate::branch::{self, close_reason, learn, pseudocost, state, store, trail};

/// Outcome reported for one probe arm (`col <= floor` or `col >= ceil`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum ProbeArmOutcome {
    /// Relaxation solved to optimality within probe budget.
    Optimal {
        /// Approximate objective value (`f64`, steering only).
        objective_approx: f64,
        /// Exact safe dual bound if requested (`Direct` / `Each`).
        safe_bound: Option<number::Rational>,
        /// Approximate objective gain `(child_obj - parent_obj).max(0)`.
        gain: f64,
    },
    /// Probe arm proved infeasible (via domain conflict or verified LP Farkas proof).
    Infeasible {
        /// Whether verified infeasibility rested exclusively on exact bounds.
        exact_bounds_only: bool,
    },
    /// Exact safe bound exceeded active cutoff along this probe arm.
    Cutoff {
        /// Verified safe lower bound proving cutoff.
        safe_bound: number::Rational,
    },
    /// Probe hit pivot/work budget or numerical trouble before settling.
    Unsolved {
        /// Partial safe bound if available.
        partial_bound: Option<number::Rational>,
    },
}

impl ProbeArmOutcome {
    /// Why the arm holds nothing better than `cutoff`, or `None` when it may.
    fn close_reason(&self, cutoff: Option<i64>) -> Option<close_reason::CloseReason> {
        match self {
            Self::Infeasible { .. } => Some(close_reason::CloseReason::Infeasible),
            Self::Cutoff { .. } => Some(close_reason::CloseReason::Cutoff),
            Self::Optimal {
                safe_bound: Some(bound),
                ..
            } => cutoff
                .is_some_and(|cut| *bound > number::Rational::from(cut))
                .then_some(close_reason::CloseReason::OptimalDominated),
            Self::Optimal { .. } | Self::Unsolved { .. } => None,
        }
    }
}

/// Complete symmetric two-arm strong-branching probe result for one candidate column.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct StrongProbeOutcome {
    /// Probed candidate column.
    pub col: column::Id,
    /// Down-branch upper bound (`floor(lp_value)`).
    pub floor_val: i64,
    /// Up-branch lower bound (`ceil(lp_value)`).
    pub ceil_val: i64,
    /// Down-arm LP probe outcome (`x <= floor_val`).
    pub down: ProbeArmOutcome,
    /// Up-arm LP probe outcome (`x >= ceil_val`).
    pub up: ProbeArmOutcome,
    /// Combined strong-branching score in full `f64` precision.
    pub combined_score: f64,
    /// Combined strong-branching score in parts-per-million.
    pub combined_score_ppm: u64,
    /// Deterministic sub-ticks consumed across both probe arms.
    pub work_sub_ticks: u64,
}

const PROBE_WORK_CHECK_PIVOTS: u32 = 32;

/// Optional worker learning targets passed into strong-branching probe arms so
/// certified Farkas-infeasible arms emit learned conflict clauses and VSIDS bumps.
pub(crate) struct ProbeLearnContext<'a> {
    pub(crate) spec: (
        &'a state::LevelContext,
        &'a store::StoredNode,
        policy::MipPolicy,
    ),
    pub(crate) clauses: &'a mut conflict::ConflictStore,
    pub(crate) metrics: &'a mut metrics::MetricsDelta,
    pub(crate) pseudocosts: &'a mut pseudocost::PendingPseudocostUpdates,
    pub(crate) learned_clauses: &'a mut Vec<learn::LearnedClauseRecord>,
    pub(crate) closes: &'a mut close_reason::CloseTally,
}

/// Parameter bundle passed into [`probe_candidate_with_learning`] for symmetric two-arm probing.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct ProbeRequest<'a> {
    /// Fractional candidate variable to branch/probe on.
    pub candidate: &'a branch::BranchCandidate,
    /// Approximate relaxation objective at the parent node.
    pub parent_obj: f64,
    /// Optional conservative integer LP cutoff.
    pub cutoff: Option<i64>,
    /// Strong-branching probe pivot and evaluation mode policy.
    pub probe_policy: &'a policy::BranchProbePolicy,
    /// Scoring weight policy used to combine down and up probe gains.
    pub scoring_policy: &'a policy::BranchScoringPolicy,
    /// Optional cooperative atomic cancellation flag.
    pub cancel: Option<&'a clock::CancelToken>,
    /// Optional per-arm deterministic sub-tick ceiling derived from the remaining node budget.
    pub arm_work_cap_sub_ticks: Option<u64>,
    /// Optional hot-start hold captured at the parent LP optimum before probing.
    pub lp_hold: Option<session::LpHold>,
}

pub(crate) fn probe_candidate_with_learning(
    lp: &mut session::LpSession,
    trail: &mut trail::BranchTrail,
    req: ProbeRequest<'_>,
    mut learn_ctx: Option<&mut ProbeLearnContext<'_>>,
    pseudocosts: Option<(&branch::PseudocostTable, &pseudocost::SteeringTable)>,
    clock: &mut clock::DetClock,
) -> Result<StrongProbeOutcome, branch::BranchError> {
    let cand = req.candidate;
    let lo = cand.current_bounds.lower();
    let hi = cand.current_bounds.upper();
    if lo >= hi {
        return Err(branch::BranchError::InvalidDomainBound {
            col: cand.col,
            lower: lo,
            upper: hi,
        });
    }

    let (floor_val, ceil_val) =
        milp_model::kernel::pseudocost::split_bounds_around_lp(cand.lp_value, lo, hi);
    let hold = req.lp_hold.unwrap_or_else(|| lp.hold());
    let before_sub = clock.spent_sub_ticks();

    let down = probe_single_arm(
        lp,
        trail,
        &hold,
        branch::DomainBoundChange::new(cand.col, domain::Side::Upper, floor_val),
        &req,
        learn_ctx.as_deref_mut(),
        clock,
    )?;

    let up = probe_single_arm(
        lp,
        trail,
        &hold,
        branch::DomainBoundChange::new(cand.col, domain::Side::Lower, ceil_val),
        &req,
        learn_ctx,
        clock,
    )?;

    let work_sub_ticks = clock.spent_sub_ticks().saturating_sub(before_sub);
    let d_gain = arm_gain(
        &down,
        cand,
        req.parent_obj,
        branch::BranchDirection::Down,
        pseudocosts,
    );
    let u_gain = arm_gain(
        &up,
        cand,
        req.parent_obj,
        branch::BranchDirection::Up,
        pseudocosts,
    );
    let combined_score = pseudocost::score_from_gains(
        cand,
        d_gain,
        u_gain,
        pseudocosts.map(|(_, st)| st),
        req.scoring_policy,
    );
    let combined_score_ppm = pseudocost::scoring::float_to_clamped_ppm(combined_score);

    Ok(StrongProbeOutcome {
        col: cand.col,
        floor_val,
        ceil_val,
        down,
        up,
        combined_score,
        combined_score_ppm,
        work_sub_ticks,
    })
}

fn probe_single_arm(
    lp: &mut session::LpSession,
    trail: &mut trail::BranchTrail,
    hold: &session::LpHold,
    target: branch::DomainBoundChange,
    req: &ProbeRequest<'_>,
    mut learn_ctx: Option<&mut ProbeLearnContext<'_>>,
    clock: &mut clock::DetClock,
) -> Result<ProbeArmOutcome, branch::BranchError> {
    lp.resume(hold).map_err(branch::BranchError::Session)?;
    let lp_mark = lp.mark();

    let outcome = {
        let mut trail_scope = trail::BranchTrailScope::new(trail);
        run_arm_inner(
            lp,
            &mut trail_scope,
            target,
            req,
            learn_ctx.as_deref_mut(),
            clock,
        )
    };
    if let Some(ctx) = learn_ctx
        && let Ok(arm) = &outcome
        && let Some(reason) = arm.close_reason(req.cutoff)
    {
        ctx.closes.record(reason);
    }

    if let Err(err) = lp.undo(lp_mark) {
        return Err(branch::BranchError::Session(err));
    }

    outcome
}

fn run_arm_inner(
    lp: &mut session::LpSession,
    trail: &mut trail::BranchTrail,
    target: branch::DomainBoundChange,
    probe_req: &ProbeRequest<'_>,
    learn_ctx: Option<&mut ProbeLearnContext<'_>>,
    clock: &mut clock::DetClock,
) -> Result<ProbeArmOutcome, branch::BranchError> {
    let parent_obj = probe_req.parent_obj;
    let exact_side_free = trail.origin_of(target.col, target.side) == trail::BoxOrigin::Exact;
    if !enter_arm(lp, trail, target)? {
        return Ok(ProbeArmOutcome::Infeasible {
            exact_bounds_only: exact_side_free,
        });
    }

    if clock::CancelToken::any_cancelled(probe_req.cancel)
        || clock.is_frame_expired()
        || probe_req.arm_work_cap_sub_ticks == Some(0)
    {
        return Ok(ProbeArmOutcome::Unsolved {
            partial_bound: None,
        });
    }

    Ok(match solve_arm(lp, probe_req, clock)? {
        session::LpOutcome::Optimal {
            objective_approx,
            safe_bound,
            ..
        } => {
            let safe_rat = safe_bound.map(|sb| number::Rational::from_value(sb.value()));
            let gain = if objective_approx.is_finite() && parent_obj.is_finite() {
                (objective_approx - parent_obj).max(0.0)
            } else {
                0.0
            };
            ProbeArmOutcome::Optimal {
                objective_approx,
                safe_bound: safe_rat,
                gain,
            }
        }
        session::LpOutcome::Infeasible { verified, .. } => {
            if verified
                && let Some(ray) = lp.last_farkas_ray()
                && let Some(lctx) = learn_ctx
            {
                learn::ConflictAnalyzer::record_farkas_infeasible(
                    lctx.spec,
                    Some(ray),
                    trail,
                    lctx.clauses,
                    learn::ConflictRecordingTargets {
                        metrics: lctx.metrics,
                        pseudocosts: lctx.pseudocosts,
                        learned_clauses: lctx.learned_clauses,
                    },
                    clock,
                );
            }
            ProbeArmOutcome::Infeasible {
                exact_bounds_only: verified && exact_side_free,
            }
        }
        session::LpOutcome::Cutoff { safe_bound } => ProbeArmOutcome::Cutoff {
            safe_bound: number::Rational::from_value(safe_bound.value()),
        },
        session::LpOutcome::Unsolved { bound, .. } => ProbeArmOutcome::Unsolved {
            partial_bound: bound.map(|sb| number::Rational::from_value(sb.value())),
        },
    })
}

/// Applies the arm's bound to the trail and LP, returning `false` when it empties the domain.
fn enter_arm(
    lp: &mut session::LpSession,
    trail: &mut trail::BranchTrail,
    target: branch::DomainBoundChange,
) -> Result<bool, branch::BranchError> {
    let branch::DomainBoundChange { col, side, bound } = target;
    let lit = milp_model::kernel::trail::Literal::new(col, side, bound);
    let tr_out = trail
        .push_decision(lit, trail::BoxOrigin::Exact)
        .map_err(|_| branch::BranchError::InvalidDomainBound {
            col,
            lower: bound,
            upper: bound,
        })?;
    if tr_out == milp_model::kernel::trail::TightenOutcome::Conflict {
        return Ok(false);
    }

    // Check LP session interval before mutating bounds so empty domains are detected directly.
    if let Some(lp_bounds) = lp.column_bounds(col) {
        let crosses = match side {
            domain::Side::Lower => bound > lp_bounds.upper(),
            domain::Side::Upper => bound < lp_bounds.lower(),
        };
        if crosses {
            return Ok(false);
        }
    }

    match lp
        .tighten_column(col, side, bound)
        .map_err(branch::BranchError::Session)?
    {
        bound::Tightened::Applied | bound::Tightened::Unchanged => Ok(true),
        bound::Tightened::Empty => Err(branch::BranchError::Invariant(invariant::Error::new(
            &"branch::probe::run_arm_inner::lp_box_desync",
        ))),
    }
}

/// Solves the arm's relaxation in small pivot chunks, rechecking its work limits between them.
fn solve_arm(
    lp: &mut session::LpSession,
    probe_req: &ProbeRequest<'_>,
    clock: &mut clock::DetClock,
) -> Result<session::LpOutcome, branch::BranchError> {
    let probe_policy = probe_req.probe_policy;
    let cancel = probe_req.cancel;
    let lp_pol = lp.policy();
    let arm_start_sub = clock.spent_sub_ticks();
    let mut pivots_rem = probe_policy
        .base_pivots
        .get()
        .min(probe_policy.max_pivots.get())
        .max(1);
    loop {
        let step_count = pivots_rem.clamp(1, PROBE_WORK_CHECK_PIVOTS);
        let step_pivots = policy::PositiveCount::const_new(step_count);
        let req = session::LpRequest::from_policy(&lp_pol)
            .with_bound_mode(probe_policy.bound_mode)
            .with_cutoff(probe_req.cutoff)
            .with_capture_primal(policy::Switch::Off)
            .with_budget(step_pivots, lp_pol.node_work_cap);
        let step_res = lp
            .solve(req, cancel, clock)
            .map_err(branch::BranchError::Session)?;
        pivots_rem = pivots_rem.saturating_sub(step_count);
        let arm_spent = clock.spent_sub_ticks().saturating_sub(arm_start_sub);
        let within_arm_cap = probe_req
            .arm_work_cap_sub_ticks
            .is_none_or(|cap| arm_spent < cap);
        let continue_chunking = step_res.is_budget_pause()
            && pivots_rem > 0
            && within_arm_cap
            && !clock.is_frame_expired()
            && !clock::CancelToken::any_cancelled(cancel);
        if !continue_chunking {
            return Ok(step_res);
        }
    }
}

fn arm_gain(
    arm: &ProbeArmOutcome,
    cand: &branch::BranchCandidate,
    parent_obj: f64,
    dir: branch::BranchDirection,
    pseudocosts: Option<(&branch::PseudocostTable, &pseudocost::SteeringTable)>,
) -> f64 {
    let step = pseudocost::fractional_step(cand.lp_value, dir);
    match arm {
        ProbeArmOutcome::Optimal {
            objective_approx, ..
        } => {
            if objective_approx.is_finite() && parent_obj.is_finite() {
                (*objective_approx - parent_obj).max(0.0)
            } else {
                0.0
            }
        }
        ProbeArmOutcome::Infeasible { .. } | ProbeArmOutcome::Cutoff { .. } => 1_000.0 * step,
        ProbeArmOutcome::Unsolved { partial_bound } => {
            let est = match pseudocosts {
                Some((table, steering)) => {
                    pseudocost::estimate(table, Some(steering), cand.col, dir, step)
                }
                None => step,
            };
            let lb_gain = partial_bound
                .as_ref()
                .map(number::Rational::to_f64_lossy)
                .filter(|v| v.is_finite() && parent_obj.is_finite())
                .map(|v| v - parent_obj)
                .filter(|d| d.is_finite() && *d > 0.0)
                .unwrap_or(0.0);
            est.max(lb_gain)
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, metadata, objective};
    use milp_model::lp_bridge::{basis, session};
    use milp_model::policy;

    use crate::branch::{self, probe};

    #[test]
    fn strong_branching_probe_restores_lp_and_trail_and_detects_infeasible_arm() {
        // min x0 + 2 x1 s.t. 2 x0 + x1 >= 2, x0, x1 in {0, 1}.
        // LP relaxation: x0 = 1, x1 = 0 (or if we have x0 + x1 >= 1 and 2 x0 <= 1 -> x0 = 0.5).
        // Let's use 2 x0 + 2 x1 >= 3, x0 in [0,1], x1 in [0,1], min x0 + 2 x1:
        // LP optimum: x0 = 1, x1 = 0.5 (x1 is fractional!).
        // Probing x1 <= 0 forces 2 x0 >= 3 -> impossible for x0 <= 1 -> Down arm INFEASIBLE!
        // Probing x1 >= 1 allows x0 = 0.5 -> Up arm OPTIMAL!
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let parent = lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap();
        let parent_obj = match parent {
            session::LpOutcome::Optimal {
                objective_approx, ..
            } => objective_approx,
            other => panic!("expected optimal root LP, got {other:?}"),
        };

        let mut tr = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
        let cand = branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let probe_pol = policy::BranchProbePolicy::default();
        let score_pol = policy::BranchScoringPolicy::default();
        let out = probe::probe_candidate_with_learning(
            &mut lp,
            &mut tr,
            probe::ProbeRequest {
                candidate: &cand,
                parent_obj,
                cutoff: None,
                probe_policy: &probe_pol,
                scoring_policy: &score_pol,
                cancel: None,
                arm_work_cap_sub_ticks: None,
                lp_hold: None,
            },
            None,
            None,
            &mut clk,
        )
        .unwrap();

        let is_fathomed = |arm: &probe::ProbeArmOutcome| {
            matches!(
                arm,
                probe::ProbeArmOutcome::Infeasible { .. } | probe::ProbeArmOutcome::Cutoff { .. }
            )
        };
        assert!(is_fathomed(&out.down));
        assert!(!is_fathomed(&out.up));
        assert_eq!(out.ceil_val, 1);
        if let probe::ProbeArmOutcome::Optimal { safe_bound, .. } = &out.up {
            assert!(
                safe_bound.is_some(),
                "default Direct probe mode must return exact safe_bound on optimal arm"
            );
        } else {
            panic!("expected Optimal up arm, got {:?}", out.up);
        }
        // Trail and LP session bounds must remain cleanly unwound to [0, 1].
        assert_eq!(tr.bounds(x1), Some(domain::Bounds::new(0, 1).unwrap()));
        assert_eq!(
            lp.column_bounds(x1),
            Some(domain::Bounds::new(0, 1).unwrap())
        );
        let _ = column::Integrality::Integer;
    }

    #[test]
    fn probe_with_hold_resumes_parent_basis_and_solves_parent_in_zero_pivots() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        // x0 + x1 + x2 >= 2, min x0 + 2*x1 + 3*x2, with 2*x1 + x2 >= 1 -> x1 fractional (0.5).
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x1, 2), (x2, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let parent = lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap();
        let parent_obj = match parent {
            session::LpOutcome::Optimal {
                objective_approx, ..
            } => objective_approx,
            other => panic!("expected optimal parent LP, got {other:?}"),
        };

        let parent_basis = lp.capture_basis(basis::CaptureWeights::Include);
        let hold = lp.hold();

        let mut tr = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
        let cand = branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let probe_pol = policy::BranchProbePolicy::default();
        let score_pol = policy::BranchScoringPolicy::default();
        let _ = probe::probe_candidate_with_learning(
            &mut lp,
            &mut tr,
            probe::ProbeRequest {
                candidate: &cand,
                parent_obj,
                cutoff: None,
                probe_policy: &probe_pol,
                scoring_policy: &score_pol,
                cancel: None,
                arm_work_cap_sub_ticks: None,
                lp_hold: Some(hold),
            },
            None,
            None,
            &mut clk,
        )
        .unwrap();

        lp.resume(&hold).unwrap();
        assert_eq!(
            lp.capture_basis(basis::CaptureWeights::Include),
            parent_basis
        );
        let pivots_before = lp.counters().pivots;
        let resolved = lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap();
        assert!(matches!(resolved, session::LpOutcome::Optimal { .. }));
        assert_eq!(lp.counters().pivots, pivots_before);
    }

    #[test]
    fn probe_infeasible_arm_learns_farkas_clause_and_vsids_bumps_and_rolls_back() {
        use std::sync::Arc;

        use milp_core::space::node as space_node;
        use milp_model::kernel::{conflict, metrics};

        use crate::branch::{close_reason, learn, pseudocost, state, store};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob.clone()).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mip = policy::MipPolicy::default();

        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let parent = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .unwrap();
        let parent_obj = match parent {
            session::LpOutcome::Optimal {
                objective_approx, ..
            } => objective_approx,
            other => panic!("expected optimal root LP, got {other:?}"),
        };

        let mut tr = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
        let cand = branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let node = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut m_delta = metrics::MetricsDelta::default();
        let mut ps_updates = pseudocost::PendingPseudocostUpdates::new();
        let mut learned = Vec::new();
        let mut closes = close_reason::CloseTally::default();
        let mut learn_ctx = probe::ProbeLearnContext {
            spec: (&ctx, &node, mip),
            clauses: &mut clauses,
            metrics: &mut m_delta,
            pseudocosts: &mut ps_updates,
            learned_clauses: &mut learned,
            closes: &mut closes,
        };

        let out = probe::probe_candidate_with_learning(
            &mut lp,
            &mut tr,
            probe::ProbeRequest {
                candidate: &cand,
                parent_obj,
                cutoff: None,
                probe_policy: &mip.branch.probe,
                scoring_policy: &mip.branch.scoring,
                cancel: None,
                arm_work_cap_sub_ticks: None,
                lp_hold: None,
            },
            Some(&mut learn_ctx),
            None,
            &mut clk,
        )
        .unwrap();

        assert!(matches!(
            out.down,
            probe::ProbeArmOutcome::Infeasible { .. } | probe::ProbeArmOutcome::Cutoff { .. }
        ));
        assert_eq!(tr.bounds(x1), Some(domain::Bounds::new(0, 1).unwrap()));
        assert_eq!(
            lp.column_bounds(x1),
            Some(domain::Bounds::new(0, 1).unwrap())
        );
        assert!(m_delta.clauses_learned >= 1);
        assert!(!learned.is_empty());
        assert!(ps_updates.conflict_bumps.iter().any(|(c, _)| *c == x1));
        assert!(ps_updates.conflict_bumps.iter().any(|(c, _)| *c == x0));
        let _ = learn::LearnSummary::default();
    }

    #[test]
    fn unsolved_probe_arm_falls_back_to_pseudocost_estimate() {
        use milp_exact::number;

        use crate::branch::pseudocost;

        let col = column::Id::new(0);
        let cand = branch::BranchCandidate {
            col,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        let mut table = branch::PseudocostTable::new();
        table.record_observation(col, branch::BranchDirection::Down, 4_000_000, 0);
        let steering = pseudocost::SteeringTable::new();

        let unsolved = probe::ProbeArmOutcome::Unsolved {
            partial_bound: None,
        };
        let est = super::arm_gain(
            &unsolved,
            &cand,
            10.0,
            branch::BranchDirection::Down,
            Some((&table, &steering)),
        );
        // 4.0 unit gain * 0.5 step = 2.0 (instead of hardcoded 0.001).
        assert!((est - 2.0).abs() < 1e-12);

        // Partial bound (15.0 - 10.0 = 5.0) strictly above estimate (2.0) lifts gain cleanly.
        let with_pb = probe::ProbeArmOutcome::Unsolved {
            partial_bound: Some(number::Rational::from(15_i64)),
        };
        let est_pb = super::arm_gain(
            &with_pb,
            &cand,
            10.0,
            branch::BranchDirection::Down,
            Some((&table, &steering)),
        );
        assert!((est_pb - 5.0).abs() < 1e-12);
    }
}
