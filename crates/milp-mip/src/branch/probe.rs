//! Strong-branching LP probing engine operating strictly through [`crate::lp_bridge::session::LpSession`]
//! and [`trail::BranchTrail`] with strict prefix determinism on [`clock::DetClock`].

use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::column;
use milp_exact::number;

use crate::branch::{self, pseudocost, trail};
use crate::lp_bridge::session;
use crate::policy;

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
    /// Returns `true` when this arm proved node/arm infeasibility or cutoff fathom.
    #[must_use]
    pub const fn is_fathomed(&self) -> bool {
        matches!(self, Self::Infeasible { .. } | Self::Cutoff { .. })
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
    /// Combined strong-branching score in parts-per-million.
    pub combined_score_ppm: u64,
    /// Deterministic sub-ticks consumed across both probe arms.
    pub work_sub_ticks: u64,
}

impl StrongProbeOutcome {
    /// Returns `true` if both branching arms proved infeasible/cutoff, closing the parent node.
    #[must_use]
    pub const fn both_fathomed(&self) -> bool {
        self.down.is_fathomed() && self.up.is_fathomed()
    }

    /// If exactly one arm is fathomed, returns the surviving forced `(side, bound)` tightening.
    #[must_use]
    pub const fn single_forced_fixing(&self) -> Option<(domain::Side, i64)> {
        match (self.down.is_fathomed(), self.up.is_fathomed()) {
            (true, false) => Some((domain::Side::Lower, self.ceil_val)),
            (false, true) => Some((domain::Side::Upper, self.floor_val)),
            _ => None,
        }
    }
}

const DEFAULT_ARM_WORK_PER_PIVOT_WU: u64 = 64;
const DEFAULT_MIN_ARM_WORK_CAP_WU: u64 = 2_048;
const MIN_ARM_WORK_CAP_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(512);

/// Parameter bundle passed into [`probe_candidate`] for symmetric two-arm probing.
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
    pub cancel: Option<&'a AtomicBool>,
    /// Optional per-arm deterministic sub-tick ceiling derived from the remaining node budget.
    pub arm_work_cap_sub_ticks: Option<u64>,
}

impl<'a> ProbeRequest<'a> {
    /// Attaches an optional per-arm deterministic work ceiling in sub-ticks.
    #[must_use]
    pub const fn with_arm_work_cap_sub_ticks(mut self, cap_sub_ticks: Option<u64>) -> Self {
        self.arm_work_cap_sub_ticks = cap_sub_ticks;
        self
    }
}

/// Executes a symmetric two-arm strong-branching probe using `lp` and `trail`,
/// rewinding both reversible trails cleanly before returning.
pub fn probe_candidate(
    lp: &mut session::LpSession,
    trail: &mut trail::BranchTrail,
    req: ProbeRequest<'_>,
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

    let (floor_val, ceil_val) = split_bounds_around_lp(cand.lp_value, lo, hi);
    let before_sub = clock.spent_sub_ticks();

    let down = probe_single_arm(
        lp,
        trail,
        cand.col,
        domain::Side::Upper,
        floor_val,
        &req,
        clock,
    )?;

    let down_spent = clock.spent_sub_ticks().saturating_sub(before_sub);
    let up_req = req.with_arm_work_cap_sub_ticks(req.arm_work_cap_sub_ticks.map(|cap| {
        cap.saturating_sub(down_spent)
            .max(MIN_ARM_WORK_CAP_SUB_TICKS)
    }));
    let up = probe_single_arm(
        lp,
        trail,
        cand.col,
        domain::Side::Lower,
        ceil_val,
        &up_req,
        clock,
    )?;

    let work_sub_ticks = clock.spent_sub_ticks().saturating_sub(before_sub);
    let d_gain = arm_gain(
        &down,
        cand.lp_value,
        req.parent_obj,
        branch::BranchDirection::Down,
    );
    let u_gain = arm_gain(
        &up,
        cand.lp_value,
        req.parent_obj,
        branch::BranchDirection::Up,
    );
    let combined_score_ppm = combine_arm_scores_ppm(d_gain, u_gain, cand, req.scoring_policy);

    Ok(StrongProbeOutcome {
        col: cand.col,
        floor_val,
        ceil_val,
        down,
        up,
        combined_score_ppm,
        work_sub_ticks,
    })
}

fn probe_single_arm(
    lp: &mut session::LpSession,
    trail: &mut trail::BranchTrail,
    col: column::Id,
    side: domain::Side,
    bound: i64,
    req: &ProbeRequest<'_>,
    clock: &mut clock::DetClock,
) -> Result<ProbeArmOutcome, branch::BranchError> {
    let tr_mark = trail.mark();
    let lp_mark = lp.mark();

    let outcome = run_arm_inner(lp, trail, col, side, bound, req, clock);

    trail.rollback_to(tr_mark);
    if let Err(err) = lp.undo(lp_mark) {
        return Err(branch::BranchError::Session(err));
    }

    outcome
}

fn run_arm_inner(
    lp: &mut session::LpSession,
    trail: &mut trail::BranchTrail,
    col: column::Id,
    side: domain::Side,
    bound: i64,
    probe_req: &ProbeRequest<'_>,
    clock: &mut clock::DetClock,
) -> Result<ProbeArmOutcome, branch::BranchError> {
    let parent_obj = probe_req.parent_obj;
    let cutoff = probe_req.cutoff;
    let probe_policy = probe_req.probe_policy;
    let cancel = probe_req.cancel;
    let exact_side_free = trail.origin_of(col, side) == trail::BoxOrigin::Exact;
    let lit = crate::kernel::trail::Literal::new(col, side, bound);
    let tr_out = trail
        .push_decision(lit, trail::BoxOrigin::Exact)
        .map_err(|_| branch::BranchError::InvalidDomainBound {
            col,
            lower: bound,
            upper: bound,
        })?;
    if tr_out == crate::kernel::trail::TightenOutcome::Conflict {
        return Ok(ProbeArmOutcome::Infeasible {
            exact_bounds_only: exact_side_free,
        });
    }

    // Check LP session interval before mutating bounds so empty domains are detected directly.
    if let Some(lp_bounds) = lp.column_bounds(col) {
        let crosses = match side {
            domain::Side::Lower => bound > lp_bounds.upper(),
            domain::Side::Upper => bound < lp_bounds.lower(),
        };
        if crosses {
            return Ok(ProbeArmOutcome::Infeasible {
                exact_bounds_only: exact_side_free,
            });
        }
    }

    let _ = lp
        .tighten_column(col, side, bound)
        .map_err(branch::BranchError::Session)?;

    let lp_pol = lp.policy();
    let probe_pivots = probe_policy.base_pivots;
    let default_arm_cap = clock::DetClock::work_units_to_sub_ticks(
        u64::from(probe_policy.max_pivots.get())
            .saturating_mul(DEFAULT_ARM_WORK_PER_PIVOT_WU)
            .max(DEFAULT_MIN_ARM_WORK_CAP_WU),
    );
    let capped_arm_sub = match probe_req.arm_work_cap_sub_ticks {
        Some(cap) => default_arm_cap.min(cap.max(MIN_ARM_WORK_CAP_SUB_TICKS)),
        None => default_arm_cap,
    };
    let work_cap = policy::DetBudget::from_sub_ticks(capped_arm_sub);
    let req = session::LpRequest::from_policy(&lp_pol)
        .with_bound_mode(probe_policy.bound_mode)
        .with_cutoff(cutoff)
        .with_budget(probe_pivots, work_cap);

    let res = lp
        .solve(req, cancel, clock)
        .map_err(branch::BranchError::Session)?;

    Ok(match res {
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
        session::LpOutcome::Infeasible { verified, .. } => ProbeArmOutcome::Infeasible {
            exact_bounds_only: verified && exact_side_free,
        },
        session::LpOutcome::Cutoff { safe_bound } => ProbeArmOutcome::Cutoff {
            safe_bound: number::Rational::from_value(safe_bound.value()),
        },
        session::LpOutcome::Unsolved { bound, .. } => ProbeArmOutcome::Unsolved {
            partial_bound: bound.map(|sb| number::Rational::from_value(sb.value())),
        },
    })
}

/// Computes integer branching split `(floor_val, ceil_val)` satisfying `lo <= floor_val < ceil_val <= hi`.
#[must_use]
pub fn split_bounds_around_lp(lp_value: f64, lo: i64, hi: i64) -> (i64, i64) {
    if !lp_value.is_finite() {
        let mid = lo + (hi - lo) / 2;
        return (mid, mid.saturating_add(1).min(hi));
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped within finite integer column interval lo..hi"
    )]
    let raw_floor = lp_value
        .floor()
        .clamp(lo as f64, (hi.saturating_sub(1)) as f64) as i64;
    let floor_val = raw_floor.clamp(lo, hi.saturating_sub(1));
    let ceil_val = floor_val.saturating_add(1).clamp(lo, hi);

    (floor_val, ceil_val)
}

fn arm_gain(
    arm: &ProbeArmOutcome,
    lp_val: f64,
    parent_obj: f64,
    dir: branch::BranchDirection,
) -> u64 {
    match arm {
        ProbeArmOutcome::Optimal {
            objective_approx, ..
        } => pseudocost::compute_unit_gain_ppm(lp_val, parent_obj, *objective_approx, dir),
        ProbeArmOutcome::Infeasible { .. } | ProbeArmOutcome::Cutoff { .. } => 1_000_000_000,
        ProbeArmOutcome::Unsolved { .. } => 1_000,
    }
}

fn combine_arm_scores_ppm(
    down_unit_ppm: u64,
    up_unit_ppm: u64,
    cand: &branch::BranchCandidate,
    scoring: &policy::BranchScoringPolicy,
) -> u64 {
    let synthetic = branch::PseudocostEntry {
        down_ema_ppm: down_unit_ppm,
        up_ema_ppm: up_unit_ppm,
        down_obs: 1,
        up_obs: 1,
        total_probe_work_sub_ticks: 0,
    };

    pseudocost::score_candidate_ppm(cand, Some(&synthetic), scoring).0
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, metadata, objective};

    use crate::branch::{self, probe, trail};
    use crate::lp_bridge::session;
    use crate::policy;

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

        let mut tr = trail::BranchTrail::from_problem(&prob).unwrap();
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
        let out = probe::probe_candidate(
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
            },
            &mut clk,
        )
        .unwrap();

        assert!(out.down.is_fathomed());
        assert_eq!(out.single_forced_fixing(), Some((domain::Side::Lower, 1)));
        // Trail and LP session bounds must remain cleanly unwound to [0, 1].
        assert_eq!(tr.bounds(x1), Some(domain::Bounds::new(0, 1).unwrap()));
        assert_eq!(
            lp.column_bounds(x1),
            Some(domain::Bounds::new(0, 1).unwrap())
        );
        let _ = column::Integrality::Integer;
    }
}
