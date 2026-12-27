//! Gap scaling, Stage-4 budget ceilings, and incumbent/bound merge helpers.

use milp_core::{clock, domain, problem, util};
use milp_exact::number;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{metrics, regime};
use milp_model::policy;

use super::schedule;
use crate::branch::{self, state, trail};
use crate::par_root::budgets as par_budgets;
use crate::{self as search, commit, epoch};

pub(super) fn rel_gap_ratio(
    lb: Option<&number::Rational>,
    inc: Option<&search::IncumbentRecord>,
) -> Option<f64> {
    let inc_rec = inc?;
    let lb_val = lb?;
    let ub_f = inc_rec.point.objective.to_f64_lossy();
    let lb_f = lb_val.to_f64_lossy();
    if !ub_f.is_finite() || !lb_f.is_finite() {
        return None;
    }
    let scale = ub_f.abs().max(lb_f.abs()).max(1.0);

    Some((ub_f - lb_f) / scale)
}

pub(super) fn root_heur_regime(
    lb: Option<&number::Rational>,
    inc: Option<&search::IncumbentRecord>,
    m: &metrics::Metrics,
    sched: &scheduler::HeurScheduler,
) -> regime::SearchRegime {
    regime::SearchRegime::from_bounds_and_metrics(
        inc.map(|r| &r.point.objective),
        inc.map(|r| r.found_work_sub_ticks),
        lb,
        m,
        sched.global_consecutive_misses(),
        regime::RegimeConfig::default(),
    )
}

pub(super) fn smooth_gap_scale_from_ratio(rel_gap: Option<f64>) -> f64 {
    match rel_gap {
        None => 1.0,
        Some(g) => {
            if g <= 0.01 {
                (g.max(0.0) / 0.05).clamp(0.0, 0.20)
            } else {
                let clamped = g.clamp(0.01, 0.25);
                0.20 + 0.80 * ((clamped - 0.01) / 0.24)
            }
        }
    }
}

pub(super) fn effective_root_stage_cap_sub(mip_policy: &policy::MipPolicy) -> Option<u64> {
    par_budgets::stage_cap(mip_policy.search.budgets.root_stage_cap)
}

/// Measured root LP work on this model: this epoch's root LP solves (cold plus cut-loop
/// re-solves), never below one cold root solve, which a restart or resume does not repeat.
pub(super) fn root_lp_reference_sub(
    metrics: &metrics::Metrics,
    km: &milp_model::kernel::model::Model,
    prior_root_lp_sub: u64,
) -> u64 {
    let epoch_root_lp =
        prior_root_lp_sub.saturating_add(metrics.phase_sub_ticks(metrics::Phase::RootLp));

    metrics
        .lp_cost()
        .effective_resolve_sub_ticks(km.total_nnz())
        .map_or(epoch_root_lp, |cold| cold.max(epoch_root_lp))
}

/// Search share of one rounding call: its setup plus a propagation sweep per polarity mode.
pub(super) fn rounding_price_sub(
    km: &milp_model::kernel::model::Model,
    weights: clock::FamilyWeights,
) -> u64 {
    epoch::TreeRuleCosts::for_model(km, weights)
        .sweep_call_sub_ticks(util::sat_u64(heur::ROUNDING_MODES))
}

/// Pre-cut rounding share: one priced rounding call; its completion is granted separately.
pub(super) fn pre_cut_heur_cap_sub(
    km: &milp_model::kernel::model::Model,
    weights: clock::FamilyWeights,
    root_stage_cap_sub: Option<u64>,
) -> u64 {
    let price = rounding_price_sub(km, weights);

    par_budgets::capped(price, root_stage_cap_sub).max(1)
}

/// Budget of the closing lock-fixing pass of a root without an incumbent: all that its pre-LP stage
/// asks for on this model, or nothing when that is more than a quarter of the measured root LP
/// work `w_ref`.
///
/// Before the root LP the pass gets half of that stage, and the constructive group grants it one
/// priced sweep, so a large model can run out just short of a point.
pub(super) fn deep_lock_fixing_share(
    gate: &policy::BeforeLpGatePolicy,
    km: &milp_model::kernel::model::Model,
    w_ref: u64,
) -> u64 {
    let nnz = util::sat_u64(km.total_nnz());
    let integers = util::sat_u64(km.num_integer_cols());
    let share = gate.fix_propagate.sub_ticks(nnz, integers);

    if share > w_ref / 4 { 0 } else { share }
}

pub(super) struct Stage4Budgets {
    pub(super) base_phase_cap: u64,
    pub(super) min_stage_floor: u64,
    pub(super) w_ref: u64,
}

/// Stage-4 anchors from the measured root LP work `w_ref`: four root LPs of primal work, and
/// a half root LP floor. Only the root stage cap bounds them.
pub(super) fn compute_stage4_budgets(
    root_lp_sub: u64,
    remaining_root_cap: Option<u64>,
) -> Stage4Budgets {
    let w_ref = par_budgets::capped(root_lp_sub, remaining_root_cap).max(1);

    Stage4Budgets {
        base_phase_cap: par_budgets::capped(w_ref.saturating_mul(4), remaining_root_cap),
        min_stage_floor: w_ref / 2,
        w_ref,
    }
}

impl Stage4Budgets {
    /// Anchors of the roles behind the lead sub-MIP once an incumbent exists: two and a
    /// half root LPs.
    ///
    /// Shares keep the full anchor, so this ends the phase sooner instead of shrinking every role.
    const fn trailing(&self) -> Self {
        Self {
            base_phase_cap: self.base_phase_cap / 8 * 5,
            min_stage_floor: self.min_stage_floor,
            w_ref: self.w_ref,
        }
    }
}

/// Phase cap that limits a role of `kind`: the full [`effective_stage4_phase_cap`] while no
/// incumbent is known and for the lead sub-MIP, else the smaller trailing-role cap.
pub(super) fn stage4_role_phase_cap(
    kind: schedule::Stage4PassKind,
    budgets: &Stage4Budgets,
    gap_scale: f64,
    has_incumbent: bool,
    root_heur_spent: u64,
    remaining_root_cap: Option<u64>,
) -> u64 {
    let cap_of = |b: &Stage4Budgets| {
        effective_stage4_phase_cap(
            b,
            gap_scale,
            has_incumbent,
            root_heur_spent,
            remaining_root_cap,
        )
    };
    if has_incumbent && kind != schedule::Stage4PassKind::LnsRens {
        cap_of(&budgets.trailing())
    } else {
        cap_of(budgets)
    }
}

/// Computes the effective Stage-4 root-heuristic phase cap.
///
/// While an incumbent exists, prior pre-LP heuristic spend counts against the scaled 4-LP ceiling
/// so already-incumbent models avoid redundant root work. While no incumbent is known, pre-LP
/// spend is not subtracted so compact pre-LP passes cannot zero out Stage-4 on models with small
/// root LPs, subject only to the remaining root-stage cap.
pub(super) fn effective_stage4_phase_cap(
    budgets: &Stage4Budgets,
    gap_scale: f64,
    has_incumbent: bool,
    root_heur_spent: u64,
    remaining_root_cap: Option<u64>,
) -> u64 {
    let scaled_min_floor =
        ((budgets.min_stage_floor as f64) * (gap_scale / 0.20).min(1.0)).round() as u64;
    let raw_phase_cap =
        (((budgets.base_phase_cap as f64) * gap_scale).round() as u64).max(scaled_min_floor);
    let unclipped_phase_cap = if has_incumbent {
        raw_phase_cap.saturating_sub(root_heur_spent)
    } else {
        raw_phase_cap.saturating_sub(root_heur_spent / 2)
    };
    par_budgets::capped(unclipped_phase_cap, remaining_root_cap)
}

/// Root skeleton-completion headroom ceiling derived from [`policy::LpBridgePolicy`]
/// (independent of `heur.submip` so disabling sub-MIPs never disables LP completions).
pub(super) const fn root_completion_cap_sub(lp_bridge: &policy::LpBridgePolicy) -> u64 {
    let half = lp_bridge.node_work_cap.sub_ticks() / 2;
    if half == 0 { 1 } else { half }
}

/// Stage-4 completion headroom cap: half the phase budget, capped at the LP-bridge completion ceiling.
pub(super) const fn stage4_completion_cap_sub(phase_cap: u64, lp_comp_cap: u64) -> u64 {
    let half = phase_cap / 2;
    if half < lp_comp_cap {
        half
    } else {
        lp_comp_cap
    }
}

/// Per-role completion headroom for concurrent Stage-4 roles, split evenly across completion-using
/// roles so the parallel batch cannot exceed `rem_stage4_comp` regardless of worker count.
pub(super) fn parallel_stage4_per_role_comp(
    roles: &[schedule::Stage4WorkerRole],
    sibling_cap: u64,
    rem_stage4_comp: u64,
    has_continuous: bool,
    unbounded_root: bool,
) -> u64 {
    if !unbounded_root || !has_continuous {
        return 0;
    }
    let comp_roles = roles
        .iter()
        .filter(|r| r.uses_completion_headroom())
        .count();
    let Ok(comp_roles_u64) = u64::try_from(comp_roles) else {
        return 0;
    };
    if comp_roles_u64 == 0 {
        return 0;
    }
    sibling_cap.min(rem_stage4_comp / comp_roles_u64)
}

pub(super) fn apply_before_lp_fixings_to_trail(
    root_trail: &mut trail::BranchTrail,
    before_lp_fixings: &[(problem::column::Id, domain::Side, i64)],
) -> Result<bool, branch::BranchError> {
    for &(column, side, value) in before_lp_fixings {
        let lit = milp_model::kernel::trail::Literal {
            column,
            side,
            value,
        };
        match root_trail.push_decision(lit, trail::BoxOrigin::Exact) {
            Ok(milp_model::kernel::trail::TightenOutcome::Conflict) => return Ok(false),
            Ok(
                milp_model::kernel::trail::TightenOutcome::Tightened
                | milp_model::kernel::trail::TightenOutcome::Unchanged,
            ) => {}
            Err(_) => {
                return Err(branch::BranchError::InvalidDomainBound {
                    col: column,
                    lower: value,
                    upper: value,
                });
            }
        }
    }

    Ok(true)
}

pub(super) fn resume_point_lb(point: &super::types::RootResumePoint) -> Option<number::Rational> {
    match point {
        super::types::RootResumePoint::ParRoot { root_lb, .. }
        | super::types::RootResumePoint::RootCuts { root_lb, .. }
        | super::types::RootResumePoint::Stage4 { root_lb, .. } => root_lb.clone(),
    }
}

pub(super) fn merge_best_bound(
    a: Option<number::Rational>,
    b: Option<number::Rational>,
) -> Option<number::Rational> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x),
        (Some(x), Some(y)) => Some(if y > x { y } else { x }),
    }
}

pub(super) fn merge_best_incumbent_for_ctx(
    ctx: &state::LevelContext,
    a: Option<search::IncumbentRecord>,
    b: Option<search::IncumbentRecord>,
) -> Option<search::IncumbentRecord> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x),
        (Some(x), Some(y)) => {
            if is_better_incumbent(ctx, &y, Some(&x)) {
                Some(y.succeeding(Some(&x)))
            } else {
                Some(x.succeeding(Some(&y)))
            }
        }
    }
}

pub(super) fn is_better_incumbent(
    ctx: &state::LevelContext,
    cand: &search::IncumbentRecord,
    current: Option<&search::IncumbentRecord>,
) -> bool {
    current.is_none_or(|old| {
        cand.point.objective < old.point.objective
            || (ctx.objective.position == problem::objective::Position::Earlier
                && cand.point.objective == old.point.objective
                && cand.rank_objectives < old.rank_objectives)
    })
}

/// With an incumbent the concurrent batch dispatches only when the phase still affords one
/// useful call of the LNS role.
pub(super) fn should_dispatch_parallel_stage4(
    has_incumbent: bool,
    rem_after_p0: u64,
    lns_need_sub: u64,
) -> bool {
    !has_incumbent || rem_after_p0 >= lns_need_sub
}

pub(super) fn record_verified_incumbent(
    pool: &mut Vec<search::IncumbentRecord>,
    inc: search::IncumbentRecord,
) {
    let _ = commit::records::push_distinct_incumbent_entry(
        pool,
        inc,
        |existing, item| existing.point.values == item.point.values,
        |a, b| a.point.objective.cmp(&b.point.objective),
    );
}
