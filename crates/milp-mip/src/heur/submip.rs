//! Bounded auxiliary sub-MIP solver over [`crate::kernel`] propagation and
//! [`crate::lp_bridge`].
//!
//! Lowers arbitrary LNS sub-problems (variable fixings, extra linear Hamming or
//! objective cutoff rows, and optional Hamming proximity objectives) directly into
//! compact child [`model::Model`] instances, executing a deterministic LP-backed
//! branch-and-bound loop metered strictly by [`clock::DetClock`] and validating
//! every candidate against the full original model before returning.
//!
//! Follows Danna, Rothberg, and Le Pape (2005), *Exploring Relaxation Induced
//! Neighborhoods to Improve MIP Solutions*, Mathematical Programming 102(1):71-90.

use std::sync::Arc;

use milp_core::{clock, domain, problem};
use milp_exact::number;

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::lp_bridge::session;
use crate::{heur, policy};

/// Additional linear constraint inserted into an auxiliary sub-MIP.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubMipExtraRow {
    /// Original-column sparse terms `(col, coeff)`.
    pub terms: Vec<(problem::column::Id, i64)>,
    /// Exact shifted right-hand activity range.
    pub range: domain::Range,
}

/// Complete specification of an LNS or polishing auxiliary sub-MIP.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SubMipSpec {
    /// Integer columns pinned to exact integer values inside the child sub-MIP.
    pub fixed_integers: Vec<(problem::column::Id, i64)>,
    /// Additional Hamming, distance, or objective-cutoff rows in original column IDs.
    pub extra_rows: Vec<SubMipExtraRow>,
    /// Optional replacement objective terms (used by `Proximity` Hamming search).
    pub override_objective: Option<Vec<(problem::column::Id, i64)>>,
    /// Optional exact strict-improvement cutoff evaluated on the original objective.
    pub cutoff_objective_upper: Option<number::Rational>,
    /// Heuristic source tag applied to verified candidates.
    pub source: heur::CandidateSource,
    /// Ledger slot credited with sub-MIP work and outcomes.
    pub slot: policy::HeuristicSlot,
}

struct ProjectedSubModel {
    sub_km: model::Model,
    fixed_dense: Vec<Option<i64>>,
    new_to_old: Vec<usize>,
}

struct SubNode {
    trail_state: trail::Trail,
    depth: u32,
}

fn shift_linear_terms_and_range(
    terms: impl Iterator<Item = (usize, i64)>,
    range: domain::Range,
    fixed_dense: &[Option<i64>],
    old_to_new: &[Option<problem::column::Id>],
) -> Option<(Vec<(problem::column::Id, i64)>, domain::Range)> {
    let mut fixed_contrib: i128 = 0;
    let mut mapped = Vec::new();

    for (old_slot, coeff) in terms {
        if let Some(fixed_val) = fixed_dense.get(old_slot).copied().flatten() {
            fixed_contrib =
                fixed_contrib.checked_add(i128::from(coeff).checked_mul(i128::from(fixed_val))?)?;
        } else if let Some(new_col) = old_to_new.get(old_slot).copied().flatten() {
            mapped.push((new_col, coeff));
        }
    }

    let (r_lo, r_hi) = range.bounds();
    let shifted_lo = match r_lo {
        Some(l) => Some(i64::try_from(i128::from(l).checked_sub(fixed_contrib)?).ok()?),
        None => None,
    };
    let shifted_hi = match r_hi {
        Some(h) => Some(i64::try_from(i128::from(h).checked_sub(fixed_contrib)?).ok()?),
        None => None,
    };

    let shifted_range = match (shifted_lo, shifted_hi) {
        (Some(l), Some(h)) if l == h => domain::Range::Equal(l),
        (Some(l), Some(h)) => domain::Range::between(l, h).ok()?,
        (Some(l), None) => domain::Range::AtLeast(l),
        (None, Some(h)) => domain::Range::AtMost(h),
        (None, None) => return None,
    };

    Some((mapped, shifted_range))
}

fn is_linear_row_implied_redundant(
    km: &model::Model,
    new_to_old: &[usize],
    mapped: &[(problem::column::Id, i64)],
    shifted: domain::Range,
) -> bool {
    let mut act_lo: Option<i128> = Some(0);
    let mut act_hi: Option<i128> = Some(0);

    for &(new_col, coeff) in mapped {
        if coeff == 0 {
            continue;
        }
        let Some(&old_slot) = new_to_old.get(new_col.slot()) else {
            return false;
        };
        let Some(spec) = km.columns().get(old_slot) else {
            return false;
        };

        let c = i128::from(coeff);
        let (min_bound, max_bound) = if coeff > 0 {
            (spec.lower.finite(), spec.upper.finite())
        } else {
            (spec.upper.finite(), spec.lower.finite())
        };

        act_lo = act_lo.and_then(|acc| {
            let b = i128::from(min_bound?);
            c.checked_mul(b)?.checked_add(acc)
        });
        act_hi = act_hi.and_then(|acc| {
            let b = i128::from(max_bound?);
            c.checked_mul(b)?.checked_add(acc)
        });

        if act_lo.is_none() && act_hi.is_none() {
            return false;
        }
    }

    let (r_lo, r_hi) = shifted.bounds();
    let lo_ok = r_lo.is_none_or(|lo| act_lo.is_some_and(|a| a >= i128::from(lo)));
    let hi_ok = r_hi.is_none_or(|hi| act_hi.is_some_and(|a| a <= i128::from(hi)));
    lo_ok && hi_ok
}

fn build_sub_model(
    km: &model::Model,
    spec: &SubMipSpec,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<ProjectedSubModel>, heur::HeurError> {
    let ncols = km.num_cols();
    let mut fixed_dense = vec![None; ncols];

    for &(col, val) in &spec.fixed_integers {
        let Some(col_spec) = km.columns().get(col.slot()) else {
            continue;
        };
        if !verify::in_endpoint_box_i64(col_spec.lower, col_spec.upper, val) {
            return Ok(None);
        }
        if let Some(slot_ref) = fixed_dense.get_mut(col.slot()) {
            *slot_ref = Some(val);
        }
    }

    let mut b = problem::builder::Builder::new();
    let mut old_to_new: Vec<Option<problem::column::Id>> = vec![None; ncols];
    let mut new_to_old: Vec<usize> = Vec::new();
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
    );

    for (c, col_spec) in km.columns().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        if fixed_dense.get(c).copied().flatten().is_some() {
            continue;
        }
        let lo_side = match col_spec.lower.finite() {
            Some(v) => problem::column::Side::Finite(v),
            None => problem::column::Side::Free,
        };
        let hi_side = match col_spec.upper.finite() {
            Some(v) => problem::column::Side::Finite(v),
            None => problem::column::Side::Free,
        };
        let Ok(col_def) = problem::column::Column::sided(lo_side, hi_side, col_spec.integrality)
        else {
            return Ok(None);
        };
        let Ok(new_id) = b.add_column(col_def) else {
            return Ok(None);
        };
        if let Some(slot_ref) = old_to_new.get_mut(c) {
            *slot_ref = Some(new_id);
        }
        new_to_old.push(c);
    }

    if new_to_old.is_empty() {
        return Ok(None);
    }

    let mut tag_counter: u32 = 0;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let raw_terms = km.linear_terms(r);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(raw_terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let Some((mapped, shifted)) = shift_linear_terms_and_range(
            raw_terms.iter().map(|t| (t.column.slot(), t.coeff)),
            row.range,
            &fixed_dense,
            &old_to_new,
        ) else {
            return Ok(None);
        };
        if mapped.is_empty() {
            if !shifted.contains(0) {
                return Ok(None);
            }
            continue;
        }
        if is_linear_row_implied_redundant(km, &new_to_old, &mapped, shifted) {
            continue;
        }
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag_counter));
        tag_counter = tag_counter.saturating_add(1);
        if b.add_linear_domain(mapped, shifted, origin).is_err() {
            return Ok(None);
        }
    }

    for extra in &spec.extra_rows {
        if frame.is_expired() {
            return Ok(None);
        }
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(extra.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let Some((mapped, shifted)) = shift_linear_terms_and_range(
            extra.terms.iter().map(|&(c, w)| (c.slot(), w)),
            extra.range,
            &fixed_dense,
            &old_to_new,
        ) else {
            return Ok(None);
        };
        if mapped.is_empty() {
            if !shifted.contains(0) {
                return Ok(None);
            }
            continue;
        }
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag_counter));
        tag_counter = tag_counter.saturating_add(1);
        if b.add_linear_domain(mapped, shifted, origin).is_err() {
            return Ok(None);
        }
    }

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.indicators().len().div_ceil(16).max(1)).unwrap_or(1),
    );
    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let payload = km.indicator_terms(ind_slot);
        let Some((mapped, shifted)) = shift_linear_terms_and_range(
            payload.iter().map(|t| (t.column.slot(), t.coeff)),
            ind.range,
            &fixed_dense,
            &old_to_new,
        ) else {
            return Ok(None);
        };
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag_counter));
        tag_counter = tag_counter.saturating_add(1);

        if let Some(fixed_lit) = fixed_dense.get(ind.literal.slot()).copied().flatten() {
            let active = ind.active_on.matches_i64(fixed_lit);
            if active && ind.mode.includes_if() {
                if mapped.is_empty() {
                    if !shifted.contains(0) {
                        return Ok(None);
                    }
                } else if b.add_linear_domain(mapped, shifted, origin).is_err() {
                    return Ok(None);
                }
            }
        } else if let Some(new_lit) = old_to_new.get(ind.literal.slot()).copied().flatten()
            && !mapped.is_empty()
            && b.add_indicator_domain(new_lit, ind.active_on, ind.mode, mapped, shifted, origin)
                .is_err()
        {
            return Ok(None);
        }
    }

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.cardinalities().len().div_ceil(16).max(1)).unwrap_or(1),
    );
    for (card_slot, card) in km.cardinalities().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let members = km.cardinality_columns(card_slot);
        let mut fixed_ones: u32 = 0;
        let mut open_cols = Vec::new();
        for col_id in members {
            if let Some(fv) = fixed_dense.get(col_id.slot()).copied().flatten() {
                if fv > 0 {
                    fixed_ones = fixed_ones.saturating_add(1);
                }
            } else if let Some(nc) = old_to_new.get(col_id.slot()).copied().flatten() {
                open_cols.push(nc);
            }
        }
        if open_cols.is_empty() {
            let rhs = card.rhs;
            let holds = match card.sense {
                problem::constraint::CardinalitySense::AtMost => fixed_ones <= rhs,
                problem::constraint::CardinalitySense::AtLeast => fixed_ones >= rhs,
                problem::constraint::CardinalitySense::Equal => fixed_ones == rhs,
            };
            if !holds {
                return Ok(None);
            }
            continue;
        }
        let Some(rem_rhs) = card.rhs.checked_sub(fixed_ones) else {
            if matches!(
                card.sense,
                problem::constraint::CardinalitySense::AtMost
                    | problem::constraint::CardinalitySense::Equal
            ) {
                return Ok(None);
            }
            continue;
        };
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag_counter));
        tag_counter = tag_counter.saturating_add(1);
        if b.add_cardinality(open_cols, card.sense, rem_rhs, origin)
            .is_err()
        {
            return Ok(None);
        }
    }

    let obj_terms: Vec<(problem::column::Id, i64)> = if let Some(ref ovr) = spec.override_objective
    {
        ovr.iter()
            .filter_map(|&(col, coeff)| {
                old_to_new
                    .get(col.slot())
                    .copied()
                    .flatten()
                    .map(|nc| (nc, coeff))
            })
            .collect()
    } else if !km.levels().is_empty() {
        km.level_terms(0)
            .iter()
            .filter_map(|t| {
                old_to_new
                    .get(t.column.slot())
                    .copied()
                    .flatten()
                    .map(|nc| (nc, t.coeff))
            })
            .collect()
    } else {
        Vec::new()
    };

    if b.add_level(
        problem::objective::Sense::Minimize,
        obj_terms,
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .is_err()
    {
        return Ok(None);
    }

    let Ok(prob) = b.build() else {
        return Ok(None);
    };
    let sub_km = model::Model::from_problem(&prob)?;

    Ok(Some(ProjectedSubModel {
        sub_km,
        fixed_dense,
        new_to_old,
    }))
}

/// Runs a bounded LP-backed branch-and-bound auxiliary sub-MIP on `km` matching
/// `spec`, honoring `submip_policy` limits and [`clock::DetClock`], and
/// verifies every candidate strictly against the full original `km`.
pub fn run_submip(
    km: &model::Model,
    spec: &SubMipSpec,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }
    let submip_pol = &heur_policy.submip;
    if submip_pol.enabled == policy::Switch::Off {
        return Ok(None);
    }

    let mut frame = clock.push_frame(submip_pol.submip_work_cap.as_cap());

    let built = build_sub_model(km, spec, &mut frame)?;
    let Some(proj) = built else {
        let _ = frame.finish();
        return Ok(None);
    };

    if frame.is_expired() {
        let _ = frame.finish();
        return Ok(None);
    }

    let sub_st = structure::Structure::extract_from_model(&proj.sub_km, frame.clock_mut());
    if frame.is_expired() {
        let _ = frame.finish();
        return Ok(None);
    }

    let sub_km_arc = Arc::new(proj.sub_km.clone());
    let mut prop = propagation::Propagation::new(Arc::clone(&sub_km_arc));
    let mut lp = session::LpSession::from_kernel_model(&proj.sub_km, *lp_policy)?;
    let level_id = proj
        .sub_km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let sub_ncols = proj.sub_km.num_cols();
    let sub_nrows = proj.sub_km.linear_rows().len();
    let sub_pivots = lp_policy.max_node_pivots.get().min(
        u32::try_from(sub_ncols.max(sub_nrows))
            .unwrap_or(u32::MAX)
            .saturating_mul(2)
            .max(256),
    );
    let lp_req = session::LpRequest::from_policy(lp_policy)
        .with_bound_mode(policy::BoundEvalMode::SteeringOnly)
        .with_budget(
            policy::PositiveCount::new(sub_pivots, "submip_pivots")
                .unwrap_or(lp_policy.max_node_pivots),
            lp_policy.node_work_cap,
        );

    let sub_obj = verify::objective_coeffs_f64(&proj.sub_km);
    let sub_obj_i64 = verify::objective_coeffs_i64(&proj.sub_km);
    let mut root_trail = trail::Trail::from_model(&proj.sub_km);
    if !matches!(
        prop.propagate(&mut root_trail, &sub_st, level_id, None, frame.clock_mut()),
        propagation::PropagateOutcome::Consistent { .. }
    ) {
        let _ = frame.finish();
        return Ok(None);
    }

    let mut stack = vec![SubNode {
        trail_state: root_trail,
        depth: 0,
    }];
    let node_limit = usize::try_from(submip_pol.submip_node_limit.get()).unwrap_or(500);
    let mut best_cand: Option<heur::PrimalCandidate> = None;

    for _ in 0..node_limit {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let Some(mut node) = stack.pop() else {
            break;
        };
        frame.record(clock::CounterFamily::Node, 1);

        let lp_mark = lp.mark();
        let mut synced = 0_usize;
        if verify::sync_trail_into_lp(&node.trail_state, &mut synced, &mut lp).is_err() {
            let _ = lp.undo(lp_mark);
            continue;
        }

        let lp_out = lp.solve(
            lp_req,
            cancel.map(clock::CancelToken::as_atomic),
            frame.clock_mut(),
        );
        let primal = match lp_out {
            Ok(session::LpOutcome::Optimal { primal, .. }) => primal,
            _ => {
                let _ = lp.undo(lp_mark);
                continue;
            }
        };

        // Try fast rounded / interval-repaired candidate at this node.
        let leaf_ctx = LeafRecoveryContext {
            orig_km: km,
            proj: &proj,
            spec,
            sub_trail: &node.trail_state,
            sub_primal: &primal,
            sub_obj_i64: &sub_obj_i64,
            lp_policy,
            cancel,
        };
        if let Some(cand) = try_node_leaf_candidate(&leaf_ctx, &mut frame)?
            && best_cand
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective)
        {
            best_cand = Some(cand);
        }

        // Choose branching fractional integer variable cleanly.
        let branch_ctx = BranchPickContext {
            sub_km: &proj.sub_km,
            sub_st: &sub_st,
            sub_trail: &node.trail_state,
            primal: &primal,
            sub_obj: &sub_obj,
            strong_branching: submip_pol.submip_strong_branching,
            lp_req,
            cancel,
        };
        let branch_col = pick_submip_branch(&branch_ctx, &mut lp, &mut frame);

        let _ = lp.undo(lp_mark);

        let Some((col_idx, x_val)) = branch_col else {
            continue;
        };
        let Some(col_spec) = proj.sub_km.columns().get(col_idx) else {
            continue;
        };
        let fl = verify::round_f64_in_box(col_spec.lower, col_spec.upper, x_val.floor());
        let ce = fl.saturating_add(1);
        let push_order = if x_val - (fl as f64) < 0.5 {
            [(domain::Side::Lower, ce), (domain::Side::Upper, fl)]
        } else {
            [(domain::Side::Upper, fl), (domain::Side::Lower, ce)]
        };

        if node.depth >= 64 {
            continue;
        }
        for (side, bound_v) in push_order {
            if !verify::in_endpoint_box_i64(col_spec.lower, col_spec.upper, bound_v) {
                continue;
            }
            let mut child_trail = node.trail_state.clone();
            let lit = trail::Literal {
                column: col_spec.id,
                side,
                value: bound_v,
            };
            if child_trail.push_decision(lit) != Ok(trail::TightenOutcome::Conflict)
                && matches!(
                    prop.propagate(&mut child_trail, &sub_st, level_id, None, frame.clock_mut()),
                    propagation::PropagateOutcome::Consistent { .. }
                )
            {
                stack.push(SubNode {
                    trail_state: child_trail,
                    depth: node.depth + 1,
                });
            }
        }
        let _ = &mut node;
    }

    let _ = frame.finish();

    Ok(best_cand)
}

struct LeafRecoveryContext<'a> {
    orig_km: &'a model::Model,
    proj: &'a ProjectedSubModel,
    spec: &'a SubMipSpec,
    sub_trail: &'a trail::Trail,
    sub_primal: &'a [f64],
    sub_obj_i64: &'a [i64],
    lp_policy: &'a policy::LpBridgePolicy,
    cancel: Option<&'a clock::CancelToken>,
}

fn try_node_leaf_candidate(
    ctx: &LeafRecoveryContext<'_>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let mut sub_vals: Vec<i64> = ctx
        .proj
        .sub_km
        .columns()
        .iter()
        .enumerate()
        .map(|(sc, cs)| {
            let cbox = ctx.sub_trail.box_of(cs.id).unwrap_or(trail::ColBox {
                lower: cs.lower,
                upper: cs.upper,
                integrality: cs.integrality,
            });
            let rx = ctx.sub_primal.get(sc).copied().unwrap_or(0.0);
            verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
        })
        .collect();

    if let Some(mut inc) = row_eval::IncrementalRows::from_model(&ctx.proj.sub_km, &sub_vals, frame)
        && !inc.is_all_satisfied()
    {
        let _ = interval_sweep::sweep_in_place(
            &ctx.proj.sub_km,
            ctx.sub_trail.boxes(),
            &mut sub_vals,
            &mut inc,
            ctx.sub_obj_i64,
            1,
            frame,
        );
    }

    let mut orig_vals = vec![0_i64; ctx.orig_km.num_cols()];
    for (old_c, slot_ref) in orig_vals.iter_mut().enumerate() {
        if let Some(fv) = ctx.proj.fixed_dense.get(old_c).copied().flatten() {
            *slot_ref = fv;
        }
    }
    for (sub_c, &old_c) in ctx.proj.new_to_old.iter().enumerate() {
        if let Some(slot_ref) = orig_vals.get_mut(old_c) {
            *slot_ref = sub_vals.get(sub_c).copied().unwrap_or(0);
        }
    }

    let Some(cand) = verify::complete_and_verify_i64(
        ctx.orig_km,
        &orig_vals,
        ctx.lp_policy,
        ctx.spec.source,
        ctx.spec.slot,
        ctx.cancel,
        frame.clock_mut(),
    )?
    else {
        return Ok(None);
    };

    if let Some(ref cutoff) = ctx.spec.cutoff_objective_upper
        && cand.objective > *cutoff
    {
        return Ok(None);
    }

    Ok(Some(cand))
}

struct BranchPickContext<'a> {
    sub_km: &'a model::Model,
    sub_st: &'a structure::Structure,
    sub_trail: &'a trail::Trail,
    primal: &'a [f64],
    sub_obj: &'a [f64],
    strong_branching: policy::Switch,
    lp_req: session::LpRequest,
    cancel: Option<&'a clock::CancelToken>,
}

fn pick_submip_branch(
    ctx: &BranchPickContext<'_>,
    lp: &mut session::LpSession,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<(usize, f64)> {
    let mut ranked: Vec<(f64, usize, f64)> = Vec::new();
    for (c, spec) in ctx.sub_km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = ctx.sub_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo >= hi {
            continue;
        }
        let x = ctx.primal.get(c).copied().unwrap_or(0.0);
        let frac = (x - x.round()).abs();
        if frac <= 1e-6 {
            continue;
        }
        let locks = ctx.sub_st.locks.get(spec.id);
        let obj_c = ctx.sub_obj.get(c).copied().unwrap_or(0.0).abs() + 1.0;
        let lock_score = f64::from(locks.up.min(locks.down)) + 1.0;
        let priority = -(0.5 - (0.5 - frac).abs()) * obj_c / lock_score;
        ranked.push((priority, c, x));
    }

    if ranked.is_empty() {
        return None;
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    if ctx.strong_branching == policy::Switch::Off || ranked.len() == 1 || frame.is_expired() {
        return ranked.first().map(|&(_, c, x)| (c, x));
    }

    // Optional bounded strong-branching probe over top 2 fractional candidates.
    let mut best_sb: Option<(f64, usize, f64)> = None;
    let probe_req = ctx
        .lp_req
        .with_budget(policy::PositiveCount::const_new(16), ctx.lp_req.work);

    for &(_, c, x) in ranked.iter().take(2) {
        if frame.is_expired() {
            break;
        }
        let Some(col_spec) = ctx.sub_km.columns().get(c) else {
            continue;
        };
        let fl = verify::round_f64_in_box(col_spec.lower, col_spec.upper, x.floor());
        let ce = fl.saturating_add(1);
        let mut prod_score = 1.0_f64;

        for (side, val) in [(domain::Side::Upper, fl), (domain::Side::Lower, ce)] {
            if !verify::in_endpoint_box_i64(col_spec.lower, col_spec.upper, val) {
                continue;
            }
            let mark = lp.mark();
            if lp.tighten_column(col_spec.id, side, val).is_ok()
                && let Ok(session::LpOutcome::Optimal {
                    objective_approx, ..
                }) = lp.solve(
                    probe_req,
                    ctx.cancel.map(clock::CancelToken::as_atomic),
                    frame.clock_mut(),
                )
            {
                prod_score *= objective_approx.abs().max(1e-3);
            }
            let _ = lp.undo(mark);
        }

        if best_sb.is_none_or(|(bs, _, _)| prod_score.total_cmp(&bs).is_gt()) {
            best_sb = Some((prod_score, c, x));
        }
    }

    best_sb
        .map(|(_, c, x)| (c, x))
        .or_else(|| ranked.first().map(|&(_, c, x)| (c, x)))
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_exact::number;

    use crate::kernel::model;
    use crate::{heur, policy};

    #[test]
    fn submip_solves_projected_binary_problem_with_extra_hamming_row() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 10_i64), (x1, 1_i64), (x2, 2_i64), (x3, 9_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();

        let spec = super::SubMipSpec {
            fixed_integers: vec![(x0, 0)],
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: Some(number::Rational::from(5_i64)),
            source: heur::CandidateSource::Rins,
            slot: heur::ledger::RuleFamily::Rins.slot(),
        };
        let res = super::run_submip(&km, &spec, &heur_pol, &lp_pol, None, &mut clk)
            .expect("ok")
            .expect("candidate");
        assert!(res.objective <= number::Rational::from(5_i64));
    }

    #[test]
    fn linear_row_implied_redundancy_detects_always_satisfied_rows() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let new_to_old = [0_usize, 1_usize];
        let sub0 = problem::column::Id::new(0);
        let sub1 = problem::column::Id::new(1);

        assert!(super::is_linear_row_implied_redundant(
            &km,
            &new_to_old,
            &[(sub0, 1), (sub1, 1)],
            domain::Range::AtMost(2),
        ));
        assert!(!super::is_linear_row_implied_redundant(
            &km,
            &new_to_old,
            &[(sub0, 1), (sub1, 1)],
            domain::Range::AtMost(1),
        ));
    }
}
