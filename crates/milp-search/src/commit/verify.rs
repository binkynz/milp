//! Start-point verification, optimality witness construction, and root reduced-cost fixings.

use milp_core::{check, clock, problem, proof, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::cert_policy;
use milp_model::policy;

use super::CoordinatorState;
use crate::branch::{candidate, reduced_costs, state};
use crate::{self as search, node_tasks};

/// Carried incumbent and caller warm starts offered to [`verify_carried_or_warm_incumbent`].
pub(crate) struct StartOffers<'a> {
    /// Incumbent carried from an earlier pass, restart, or level, if any.
    pub(crate) carried: Option<search::IncumbentRecord>,
    /// Caller-supplied warm-start points in original column order.
    pub(crate) warm_starts: &'a [Vec<number::Rational>],
    /// Attribution stamp for warm starts verified now (telemetry only).
    pub(crate) discovery: search::Discovery,
}

/// Verifies carried incumbents and warm starts strictly against original problem and holds.
///
/// A re-verified carried point keeps the attribution of the record it was carried from.
pub(crate) fn verify_carried_or_warm_incumbent(
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    offers: StartOffers<'_>,
    exact_held: &[number::Rational],
    cancel: Option<&clock::CancelToken>,
    clk: &mut clock::DetClock,
) -> Option<search::IncumbentRecord> {
    let mut best: Option<search::IncumbentRecord> = None;
    let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
    let mut offer_rat = |pts: &[number::Rational],
                         src_tag: space::lazy::Source,
                         prior: Option<&search::IncumbentRecord>| {
        if pts.len() != ctx.problems.original_problem.columns().len() {
            return;
        }
        let req = candidate::EvalRequest {
            ctx,
            lp_policy: &mip_policy.lp_bridge,
            incumbent_bound: best.as_ref().map(|b| &b.point.objective),
            incumbent_rank: None,
            held_limits: exact_held,
            cutoff_rule: node_tasks::cutoff_rule_for_ctx(ctx),
            source: src_tag,
        };
        let res = candidate::CandidateEvaluator::evaluate(
            req,
            candidate::CandidatePoint::OriginalRational(pts.to_vec()),
            cancel_flag,
            clk,
        );
        if let Some(inc_state) = res.incumbent
            && let Some(rec) = node_tasks::incumbent_from_eval_candidate(
                ctx,
                &inc_state.candidate,
                heur::CandidateSource::PreLpTrivial,
                None,
                0,
                0,
                offers.discovery,
            )
            && best.as_ref().is_none_or(|b| {
                rec.point.objective < b.point.objective
                    || (ctx.objective.position == problem::objective::Position::Earlier
                        && rec.point.objective == b.point.objective
                        && rec.rank_objectives < b.rank_objectives)
            })
        {
            let rec = match prior {
                Some(p) => rec.with_attribution_of(p),
                None => rec,
            };
            search::adopt_incumbent(&mut best, rec);
        }
    };

    if let Some(prev) = offers.carried.as_ref() {
        offer_rat(&prev.point.values, space::lazy::Source::Start, Some(prev));
    }
    for ws in offers.warm_starts {
        offer_rat(ws, space::lazy::Source::Start, None);
    }

    best
}

/// Constructs an exact [`proof::Optimality`] witness for a verified integral incumbent.
pub(crate) fn build_opt_witness(
    orig_prob: &problem::Problem,
    inc: &search::IncumbentRecord,
    active_level: problem::objective::LevelId,
) -> Option<proof::Optimality> {
    let lvls =
        check::check_problem(orig_prob, &inc.point.values, check::CheckMode::Integral).ok()?;
    let mut pt_vals = Vec::with_capacity(orig_prob.columns().len());
    for q in &inc.point.values {
        let i = q.as_i128().and_then(|v| i64::try_from(v).ok())?;
        pt_vals.push(i);
    }
    let rank_vals: Vec<problem::value::Value> = lvls
        .iter()
        .filter_map(|v| v.as_i128().and_then(|n| problem::value::Value::ratio(n, 1)))
        .collect();
    if rank_vals.len() != lvls.len() {
        return None;
    }

    Some(proof::Optimality::new(
        space::Point::new(pt_vals),
        space::Rank::new(rank_vals, Vec::new()),
        active_level,
    ))
}

/// Deduces exact global reduced-cost fixings from saved root reduced costs whenever the incumbent
/// improves, merging any strictly tighter bounds into [`CoordinatorState::global_fixings`].
pub(crate) fn apply_incumbent_reduced_cost_fixings(
    coord: &mut CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    root_reduced_costs: Option<&reduced_costs::SafeReducedCostTable>,
) -> usize {
    if cert_policy::CertificationPolicy::from_policy(mip_policy.cert).emit_vipr_certificate {
        return 0;
    }
    let (Some(inc), Some(rc_table)) = (&coord.primal_dual.incumbent, root_reduced_costs) else {
        return 0;
    };
    let validity = rc_table.validity();
    let Some(cutoff_val) = validity.join(ctx.objective.cutoff_validity()) else {
        return 0;
    };
    if cutoff_val.region() != space::validity::Region::Global
        || !cutoff_val.reach().holds_at(ctx.objective.active_level)
    {
        return 0;
    }

    let raw_fixings = rc_table.exact_optimal_face_fixings(&inc.point.objective);
    if raw_fixings.is_empty() {
        return 0;
    }

    let incoming: Vec<reduced_costs::GlobalFixing> = raw_fixings
        .into_iter()
        .map(|(col, side, val)| reduced_costs::GlobalFixing::new(col, side, val, cutoff_val))
        .collect();

    let merged = coord.fixings.table.merge_fixings(&incoming);
    coord.fixings.rev = coord.fixings.rev.saturating_add(1);

    merged
}
