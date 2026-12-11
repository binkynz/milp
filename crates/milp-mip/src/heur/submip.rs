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

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;
use milp_simplex::model as simplex_model;
use milp_simplex::session::basis as simplex_basis;

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::lp_bridge::{basis, direct, session};
use crate::presolve::{self, postsolve, record as presolve_record};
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
    /// Optional domain bound tightenings applied to unfixed integer columns inside the child sub-MIP.
    pub tightened_bounds: Vec<(problem::column::Id, domain::Side, i64)>,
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

#[derive(Clone, Copy)]
pub(crate) struct WarmBasisHint<'a> {
    pub(crate) basis: &'a basis::BasisState,
    pub(crate) parent_lowered: Option<&'a direct::LoweredModel>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SubMipOutcome {
    pub(crate) candidate: Option<heur::PrimalCandidate>,
    pub(crate) lp_solves: u64,
    pub(crate) presolve_infeasible: bool,
}

struct ProjectedSubModel {
    sub_prob: problem::Problem,
    sub_km: model::Model,
    fixed_dense: Vec<Option<i64>>,
    new_to_old: Vec<usize>,
}

struct SubNode {
    trail_state: trail::Trail,
    depth: u32,
    lower_bound: f64,
    estimate: f64,
    seq: u64,
}

struct BestEstNode(SubNode);

impl PartialEq for BestEstNode {
    fn eq(&self, other: &Self) -> bool {
        self.0.seq == other.0.seq
    }
}

impl Eq for BestEstNode {}

impl PartialOrd for BestEstNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BestEstNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .estimate
            .total_cmp(&self.0.estimate)
            .then_with(|| other.0.lower_bound.total_cmp(&self.0.lower_bound))
            .then_with(|| other.0.seq.cmp(&self.0.seq))
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowActivityStatus {
    Infeasible,
    Redundant,
    Active,
}

fn linear_row_activity_bounds(
    lower_dense: &[domain::Endpoint],
    upper_dense: &[domain::Endpoint],
    new_to_old: &[usize],
    mapped: &[(problem::column::Id, i64)],
) -> Option<(Option<i128>, Option<i128>)> {
    let mut act_lo: Option<i128> = Some(0);
    let mut act_hi: Option<i128> = Some(0);

    for &(new_col, coeff) in mapped {
        if coeff == 0 {
            continue;
        }
        let &old_slot = new_to_old.get(new_col.slot())?;
        let &lo_ep = lower_dense.get(old_slot)?;
        let &hi_ep = upper_dense.get(old_slot)?;

        let c = i128::from(coeff);
        let (min_bound, max_bound) = if coeff > 0 {
            (lo_ep.finite(), hi_ep.finite())
        } else {
            (hi_ep.finite(), lo_ep.finite())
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
            return Some((None, None));
        }
    }

    Some((act_lo, act_hi))
}

fn classify_linear_row(
    lower_dense: &[domain::Endpoint],
    upper_dense: &[domain::Endpoint],
    new_to_old: &[usize],
    mapped: &[(problem::column::Id, i64)],
    shifted: domain::Range,
) -> RowActivityStatus {
    let Some((act_lo, act_hi)) =
        linear_row_activity_bounds(lower_dense, upper_dense, new_to_old, mapped)
    else {
        return RowActivityStatus::Active;
    };

    let (r_lo, r_hi) = shifted.bounds();
    let too_high = r_hi.is_some_and(|hi| act_lo.is_some_and(|a| a > i128::from(hi)));
    let too_low = r_lo.is_some_and(|lo| act_hi.is_some_and(|a| a < i128::from(lo)));
    if too_high || too_low {
        return RowActivityStatus::Infeasible;
    }

    let lo_ok = r_lo.is_none_or(|lo| act_lo.is_some_and(|a| a >= i128::from(lo)));
    let hi_ok = r_hi.is_none_or(|hi| act_hi.is_some_and(|a| a <= i128::from(hi)));
    if lo_ok && hi_ok {
        RowActivityStatus::Redundant
    } else {
        RowActivityStatus::Active
    }
}

fn build_sub_model(
    km: &model::Model,
    spec: &SubMipSpec,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<ProjectedSubModel>, heur::HeurError> {
    let ncols = km.num_cols();
    let mut fixed_dense = vec![None; ncols];
    let mut lower_dense: Vec<domain::Endpoint> = km.columns().iter().map(|c| c.lower).collect();
    let mut upper_dense: Vec<domain::Endpoint> = km.columns().iter().map(|c| c.upper).collect();

    for &(col, side, val) in &spec.tightened_bounds {
        let slot = col.slot();
        match side {
            domain::Side::Lower => {
                if let Some(lo_ref) = lower_dense.get_mut(slot)
                    && lo_ref.finite().is_none_or(|cur| val > cur)
                {
                    *lo_ref = domain::Endpoint::Finite(val);
                }
            }
            domain::Side::Upper => {
                if let Some(hi_ref) = upper_dense.get_mut(slot)
                    && hi_ref.finite().is_none_or(|cur| val < cur)
                {
                    *hi_ref = domain::Endpoint::Finite(val);
                }
            }
        }
    }

    for (c, (lo_ep, hi_ep)) in lower_dense.iter().zip(upper_dense.iter()).enumerate() {
        if let (Some(lo), Some(hi)) = (lo_ep.finite(), hi_ep.finite()) {
            if lo > hi {
                return Ok(None);
            }
            if lo == hi
                && let Some(slot_ref) = fixed_dense.get_mut(c)
                && slot_ref.is_none()
            {
                *slot_ref = Some(lo);
            }
        }
    }

    for &(col, val) in &spec.fixed_integers {
        let slot = col.slot();
        let Some(col_spec) = km.columns().get(slot) else {
            continue;
        };
        let eff_lo = lower_dense.get(slot).copied().unwrap_or(col_spec.lower);
        let eff_hi = upper_dense.get(slot).copied().unwrap_or(col_spec.upper);
        if !verify::in_endpoint_box_i64(eff_lo, eff_hi, val) {
            return Ok(None);
        }
        if let Some(slot_ref) = fixed_dense.get_mut(slot) {
            if let Some(prev) = *slot_ref
                && prev != val
            {
                return Ok(None);
            }
            *slot_ref = Some(val);
        }
        if let Some(lo_ref) = lower_dense.get_mut(slot) {
            *lo_ref = domain::Endpoint::Finite(val);
        }
        if let Some(hi_ref) = upper_dense.get_mut(slot) {
            *hi_ref = domain::Endpoint::Finite(val);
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
        let eff_lo = lower_dense.get(c).copied().unwrap_or(col_spec.lower);
        let eff_hi = upper_dense.get(c).copied().unwrap_or(col_spec.upper);
        let lo_side = match eff_lo.finite() {
            Some(v) => problem::column::Side::Finite(v),
            None => problem::column::Side::Free,
        };
        let hi_side = match eff_hi.finite() {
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
        match classify_linear_row(&lower_dense, &upper_dense, &new_to_old, &mapped, shifted) {
            RowActivityStatus::Infeasible => return Ok(None),
            RowActivityStatus::Redundant => continue,
            RowActivityStatus::Active => {}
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
        match classify_linear_row(&lower_dense, &upper_dense, &new_to_old, &mapped, shifted) {
            RowActivityStatus::Infeasible => return Ok(None),
            RowActivityStatus::Redundant => continue,
            RowActivityStatus::Active => {}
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
                } else {
                    match classify_linear_row(
                        &lower_dense,
                        &upper_dense,
                        &new_to_old,
                        &mapped,
                        shifted,
                    ) {
                        RowActivityStatus::Infeasible => return Ok(None),
                        RowActivityStatus::Redundant => continue,
                        RowActivityStatus::Active => {}
                    }
                    if b.add_linear_domain(mapped, shifted, origin).is_err() {
                        return Ok(None);
                    }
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
        if matches!(
            card.sense,
            problem::constraint::CardinalitySense::AtLeast
                | problem::constraint::CardinalitySense::Equal
        ) && open_cols.len() < usize::try_from(rem_rhs).unwrap_or(usize::MAX)
        {
            return Ok(None);
        }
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
        sub_prob: prob,
        sub_km,
        fixed_dense,
        new_to_old,
    }))
}

fn open_sub_lp_session(
    presolved_km: &model::Model,
    lp_policy: policy::LpBridgePolicy,
) -> Result<Option<session::LpSession>, heur::HeurError> {
    match session::LpSession::from_kernel_model(presolved_km, lp_policy) {
        Ok(lp) => Ok(Some(lp)),
        Err(session::SessionError::Direct {
            error:
                direct::DirectError::Builder {
                    error:
                        simplex_model::builder::Error::UnreachableRange { .. }
                        | simplex_model::builder::Error::RowNotRepresentable { .. }
                        | simplex_model::builder::Error::ObjectiveNotRepresentable { .. }
                        | simplex_model::builder::Error::TooMany { .. },
                }
                | direct::DirectError::Domain {
                    error:
                        domain::DomainError::InvertedBounds { .. }
                        | domain::DomainError::EmptyRange { .. }
                        | domain::DomainError::BoundOutOfRange { .. },
                },
        }) => Ok(None),
        Err(err) => Err(heur::HeurError::from(err)),
    }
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
    let out = run_submip_detailed(km, spec, None, heur_policy, lp_policy, cancel, clock)?;

    Ok(out.candidate)
}

pub(crate) fn run_submip_detailed(
    km: &model::Model,
    spec: &SubMipSpec,
    warm_basis: Option<WarmBasisHint<'_>>,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<SubMipOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(SubMipOutcome::default());
    }
    let submip_pol = &heur_policy.submip;
    if submip_pol.enabled == policy::Switch::Off {
        return Ok(SubMipOutcome::default());
    }

    let total_cap = submip_pol.submip_work_cap.as_cap();
    let mut frame = clock.push_frame(total_cap);

    let built = build_sub_model(km, spec, &mut frame)?;
    let Some(proj) = built else {
        let expired = frame.is_expired();
        let _ = frame.finish();
        return Ok(SubMipOutcome {
            presolve_infeasible: !expired,
            ..SubMipOutcome::default()
        });
    };

    if frame.is_expired() {
        let _ = frame.finish();
        return Ok(SubMipOutcome::default());
    }

    let presolve_cap = (submip_pol.submip_work_cap.sub_ticks() / 4).clamp(16_384, 262_144);
    let sub_presolve_pol = policy::PresolvePolicy {
        enabled: policy::Switch::On,
        rounds: policy::PositiveCount::const_new(2),
        effort_factor: policy::PositiveCount::const_new(4),
        strengthen: policy::Switch::Off,
        structure: policy::Switch::Off,
        trivial_block_solve: policy::Switch::On,
        ..policy::PresolvePolicy::default()
    };
    let presolve_res = {
        let mut pframe = frame.clock_mut().push_frame_sub_ticks(presolve_cap);
        let res = presolve::Presolve::run(
            &proj.sub_prob,
            sub_presolve_pol,
            space::Acceptance::Every,
            None,
            cancel,
            pframe.clock_mut(),
        );
        let _ = pframe.finish();
        res
    };

    let (presolved_km, sub_postsolve, sub_st) = match presolve_res {
        Ok(presolve_record::Outcome::Infeasible { .. }) => {
            let _ = frame.finish();
            return Ok(SubMipOutcome {
                presolve_infeasible: true,
                ..SubMipOutcome::default()
            });
        }
        Ok(presolve_record::Outcome::Reduced(r)) => {
            let pkm = model::Model::from_problem(&r.problem)?;
            (pkm, r.postsolve, r.structure)
        }
        Ok(presolve_record::Outcome::Stopped(s)) => {
            if s.partial.problem.columns().len() <= proj.sub_km.num_cols() {
                let pkm = model::Model::from_problem(&s.partial.problem)?;
                (pkm, s.partial.postsolve, s.partial.structure)
            } else {
                let st = structure::Structure::extract_from_model(&proj.sub_km, frame.clock_mut());
                (proj.sub_km.clone(), postsolve::Postsolve::identity(), st)
            }
        }
        Ok(presolve_record::Outcome::Unchanged {
            postsolve: ps,
            structure: st,
            ..
        }) => (proj.sub_km.clone(), *ps, *st),
        Err(presolve_record::PresolveError::Invariant(inv)) => {
            let _ = frame.finish();
            return Err(heur::HeurError::Invariant(inv));
        }
        Err(_) => {
            let st = structure::Structure::extract_from_model(&proj.sub_km, frame.clock_mut());
            (proj.sub_km.clone(), postsolve::Postsolve::identity(), st)
        }
    };

    if frame.is_expired() {
        let _ = frame.finish();
        return Ok(SubMipOutcome::default());
    }

    if presolved_km.num_cols() == 0 {
        let empty_rows_ok = presolved_km
            .linear_rows()
            .iter()
            .all(|row| row.range.contains(0));
        let empty_cards_ok = presolved_km
            .cardinalities()
            .iter()
            .all(|card| match card.sense {
                problem::constraint::CardinalitySense::AtMost => true,
                problem::constraint::CardinalitySense::AtLeast
                | problem::constraint::CardinalitySense::Equal => card.rhs == 0,
            });
        if !empty_rows_ok || !empty_cards_ok {
            let _ = frame.finish();
            return Ok(SubMipOutcome {
                presolve_infeasible: true,
                ..SubMipOutcome::default()
            });
        }
        let cand = try_recover_presolve_solved_candidate(
            km,
            &proj,
            &sub_postsolve,
            spec,
            lp_policy,
            cancel,
            &mut frame,
        )?;
        let _ = frame.finish();
        return Ok(SubMipOutcome {
            candidate: cand,
            lp_solves: 0,
            presolve_infeasible: false,
        });
    }

    let level_id = presolved_km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let sub_km_arc = Arc::new(presolved_km.clone());
    let mut prop = propagation::Propagation::new(Arc::clone(&sub_km_arc));
    let mut root_trail = trail::Trail::from_model(&presolved_km);
    match prop.propagate(&mut root_trail, &sub_st, level_id, None, frame.clock_mut()) {
        propagation::PropagateOutcome::Consistent { .. } => {}
        propagation::PropagateOutcome::Conflict { .. } => {
            let _ = frame.finish();
            return Ok(SubMipOutcome {
                presolve_infeasible: true,
                ..SubMipOutcome::default()
            });
        }
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            let _ = frame.finish();
            return Ok(SubMipOutcome::default());
        }
    }

    let Some(mut lp) = open_sub_lp_session(&presolved_km, *lp_policy)? else {
        let _ = frame.finish();
        return Ok(SubMipOutcome {
            presolve_infeasible: true,
            ..SubMipOutcome::default()
        });
    };
    if let Some(warm) = warm_basis {
        adapt_warm_basis_onto_sub_lp(&presolved_km, &proj, &sub_postsolve, warm, &mut lp);
    }

    let sub_ncols = presolved_km.num_cols();
    let sub_nrows = presolved_km.linear_rows().len();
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

    let sub_obj = verify::objective_coeffs_f64(&presolved_km);
    let sub_obj_i64 = verify::objective_coeffs_i64(&presolved_km);

    let mut next_seq = 1_u64;
    let mut plunge_node = Some(SubNode {
        trail_state: root_trail,
        depth: 0,
        lower_bound: f64::NEG_INFINITY,
        estimate: f64::NEG_INFINITY,
        seq: 0,
    });
    let mut open_heap: BinaryHeap<BestEstNode> = BinaryHeap::new();
    let node_limit = usize::try_from(submip_pol.submip_node_limit.get()).unwrap_or(500);
    let mut best_cand: Option<heur::PrimalCandidate> = None;
    let mut lp_solves = 0_u64;

    for _ in 0..node_limit {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let Some(node) = plunge_node.take().or_else(|| open_heap.pop().map(|n| n.0)) else {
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
        let (objective_approx, primal) = match lp_out {
            Ok(session::LpOutcome::Optimal {
                objective_approx,
                primal,
                ..
            }) => {
                lp_solves = lp_solves.saturating_add(1);
                (objective_approx, primal)
            }
            Ok(session::LpOutcome::Infeasible { .. } | session::LpOutcome::Cutoff { .. }) => {
                lp_solves = lp_solves.saturating_add(1);
                let _ = lp.undo(lp_mark);
                continue;
            }
            _ => {
                let _ = lp.undo(lp_mark);
                continue;
            }
        };

        // Try fast rounded / interval-repaired candidate at this node.
        let leaf_ctx = LeafRecoveryContext {
            orig_km: km,
            proj: &proj,
            presolved_km: &presolved_km,
            sub_postsolve: &sub_postsolve,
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
            sub_km: &presolved_km,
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
        let Some(col_spec) = presolved_km.columns().get(col_idx) else {
            continue;
        };
        let fl = verify::round_f64_in_box(col_spec.lower, col_spec.upper, x_val.floor());
        let ce = fl.saturating_add(1);
        let down_frac = (x_val - (fl as f64)).clamp(0.0, 1.0);
        let up_frac = ((ce as f64) - x_val).clamp(0.0, 1.0);
        let col_cost = sub_obj.get(col_idx).copied().unwrap_or(0.0).abs().max(1e-3);
        let branch_arms = if down_frac <= up_frac {
            [
                (true, domain::Side::Upper, fl, down_frac),
                (false, domain::Side::Lower, ce, up_frac),
            ]
        } else {
            [
                (true, domain::Side::Lower, ce, up_frac),
                (false, domain::Side::Upper, fl, down_frac),
            ]
        };

        if node.depth >= 64 {
            continue;
        }
        let lb_clean = if objective_approx.is_finite() {
            objective_approx
        } else {
            0.0
        };
        let allow_plunge = !node.depth.is_multiple_of(16) || node.depth == 0;
        for (is_pref, side, bound_v, br_frac) in branch_arms {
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
                let est = lb_clean + br_frac * col_cost;
                let child = SubNode {
                    trail_state: child_trail,
                    depth: node.depth.saturating_add(1),
                    lower_bound: lb_clean,
                    estimate: if est.is_finite() { est } else { lb_clean },
                    seq: next_seq,
                };
                next_seq = next_seq.saturating_add(1);
                if is_pref && allow_plunge && plunge_node.is_none() {
                    plunge_node = Some(child);
                } else {
                    open_heap.push(BestEstNode(child));
                }
            }
        }
    }

    let _ = frame.finish();

    Ok(SubMipOutcome {
        candidate: best_cand,
        lp_solves,
        presolve_infeasible: false,
    })
}

fn adapt_warm_basis_onto_sub_lp(
    presolved_km: &model::Model,
    proj: &ProjectedSubModel,
    sub_postsolve: &postsolve::Postsolve,
    warm: WarmBasisHint<'_>,
    lp: &mut session::LpSession,
) {
    let sub_lowered = lp.lowered();
    let smodel = &sub_lowered.simplex_model;
    let Ok(ncols) = usize::try_from(smodel.columns()) else {
        return;
    };
    let Ok(nrows) = usize::try_from(smodel.rows()) else {
        return;
    };
    if ncols == 0 || nrows == 0 {
        return;
    }

    let total = ncols.saturating_add(nrows);
    let mut statuses = vec![simplex_basis::Status::Basic; total];
    let mut default_col = vec![simplex_basis::Status::Lower; ncols];
    let mut fixed_col = vec![false; ncols];

    for (sc, col_spec) in presolved_km.columns().iter().enumerate() {
        let Some(&sid) = sub_lowered.col_map.get(sc) else {
            continue;
        };
        let lp_slot = usize::try_from(sid.get()).unwrap_or(usize::MAX);
        if lp_slot >= ncols {
            continue;
        }
        if let Some(f) = fixed_col.get_mut(lp_slot) {
            *f = matches!((col_spec.lower.finite(), col_spec.upper.finite()), (Some(l), Some(h)) if l == h);
        }
        let def_st = if col_spec.lower.finite().is_some() || col_spec.upper.finite().is_none() {
            simplex_basis::Status::Lower
        } else {
            simplex_basis::Status::Upper
        };
        if let Some(d) = default_col.get_mut(lp_slot) {
            *d = def_st;
        }

        let mapped_status = sub_postsolve
            .unmerged_original_column(col_spec.id)
            .and_then(|proj_col| proj.new_to_old.get(proj_col.slot()).copied())
            .and_then(|orig_slot| u32::try_from(orig_slot).ok())
            .and_then(|orig_u32| {
                let orig_id = problem::column::Id::new(orig_u32);
                if let Some(pl) = warm.parent_lowered {
                    warm.basis
                        .column_basis_status(pl, orig_id)
                        .map(|bs| match bs {
                            basis::BasisStatus::Basic => simplex_basis::Status::Basic,
                            basis::BasisStatus::Lower => simplex_basis::Status::Lower,
                            basis::BasisStatus::Upper => simplex_basis::Status::Upper,
                        })
                } else {
                    warm.basis.snapshot.column_status_at(orig_u32)
                }
            })
            .unwrap_or(def_st);

        if let Some(entry) = statuses.get_mut(lp_slot) {
            *entry = mapped_status;
        }
    }

    let basic_count = statuses
        .iter()
        .filter(|&&st| st == simplex_basis::Status::Basic)
        .count();

    if basic_count > nrows {
        let mut excess = basic_count.saturating_sub(nrows);
        for slot in 0..ncols {
            if excess == 0 {
                break;
            }
            if fixed_col.get(slot).copied().unwrap_or(false)
                && let Some(entry) = statuses.get_mut(slot)
                && *entry == simplex_basis::Status::Basic
            {
                *entry = default_col
                    .get(slot)
                    .copied()
                    .unwrap_or(simplex_basis::Status::Lower);
                excess = excess.saturating_sub(1);
            }
        }
        for slot in 0..ncols {
            if excess == 0 {
                break;
            }
            if let Some(entry) = statuses.get_mut(slot)
                && *entry == simplex_basis::Status::Basic
            {
                *entry = default_col
                    .get(slot)
                    .copied()
                    .unwrap_or(simplex_basis::Status::Lower);
                excess = excess.saturating_sub(1);
            }
        }
        for r_slot in 0..nrows {
            if excess == 0 {
                break;
            }
            if let Some(entry) = statuses.get_mut(ncols.saturating_add(r_slot))
                && *entry == simplex_basis::Status::Basic
            {
                *entry = simplex_basis::Status::Lower;
                excess = excess.saturating_sub(1);
            }
        }
    } else if basic_count < nrows {
        let mut deficit = nrows.saturating_sub(basic_count);
        for entry in statuses.iter_mut().skip(ncols) {
            if deficit == 0 {
                break;
            }
            if *entry != simplex_basis::Status::Basic {
                *entry = simplex_basis::Status::Basic;
                deficit = deficit.saturating_sub(1);
            }
        }
        for entry in statuses.iter_mut().take(ncols) {
            if deficit == 0 {
                break;
            }
            if *entry != simplex_basis::Status::Basic {
                *entry = simplex_basis::Status::Basic;
                deficit = deficit.saturating_sub(1);
            }
        }
        let _ = basic_count;
    }

    if let Ok(snap) = simplex_basis::Snapshot::from_statuses(smodel, &statuses) {
        let adapted = basis::BasisState::from_snapshot_only(snap);
        let _ = lp.load_basis(&adapted);
    }
}

fn uncrush_presolved_sub_vals(
    proj: &ProjectedSubModel,
    presolved_km: &model::Model,
    sub_postsolve: &postsolve::Postsolve,
    sub_vals: &[i64],
    sub_primal: &[f64],
) -> Option<Vec<i64>> {
    if let Ok(pt) = sub_postsolve.try_uncrush(&space::Point::new(sub_vals.to_vec())) {
        return Some(pt.values().to_vec());
    }

    let sub_rats: Vec<number::Rational> = presolved_km
        .columns()
        .iter()
        .enumerate()
        .map(|(sc, cs)| {
            if cs.integrality == problem::column::Integrality::Integer {
                number::Rational::from(sub_vals.get(sc).copied().unwrap_or(0))
            } else {
                let rx = sub_primal.get(sc).copied().unwrap_or(0.0);
                number::Rational::from(verify::round_f64_in_box(cs.lower, cs.upper, rx))
            }
        })
        .collect();
    let proj_rats = sub_postsolve.uncrush_rational(&sub_rats).ok()?;
    let proj_vals = proj
        .sub_km
        .columns()
        .iter()
        .enumerate()
        .map(|(pc, cs)| {
            let r = proj_rats.get(pc);
            if let Some(iv) = r
                .and_then(|rv| rv.as_i128())
                .and_then(|v| i64::try_from(v).ok())
            {
                verify::clamp_i64_to_box(cs.lower, cs.upper, iv)
            } else {
                let f = r.and_then(verify::rational_to_f64).unwrap_or(0.0);
                verify::round_f64_in_box(cs.lower, cs.upper, f)
            }
        })
        .collect();

    Some(proj_vals)
}

fn map_proj_to_orig_and_verify(
    orig_km: &model::Model,
    proj: &ProjectedSubModel,
    proj_vals: &[i64],
    spec: &SubMipSpec,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let mut orig_vals = vec![0_i64; orig_km.num_cols()];
    for (old_c, slot_ref) in orig_vals.iter_mut().enumerate() {
        if let Some(fv) = proj.fixed_dense.get(old_c).copied().flatten() {
            *slot_ref = fv;
        }
    }
    for (sub_c, &old_c) in proj.new_to_old.iter().enumerate() {
        if let Some(slot_ref) = orig_vals.get_mut(old_c) {
            *slot_ref = proj_vals.get(sub_c).copied().unwrap_or(0);
        }
    }

    let Some(cand) = verify::complete_and_verify_i64(
        orig_km,
        &orig_vals,
        lp_policy,
        spec.source,
        spec.slot,
        cancel,
        frame.clock_mut(),
    )?
    else {
        return Ok(None);
    };

    if let Some(ref cutoff) = spec.cutoff_objective_upper
        && cand.objective > *cutoff
    {
        return Ok(None);
    }

    Ok(Some(cand))
}

fn try_recover_presolve_solved_candidate(
    orig_km: &model::Model,
    proj: &ProjectedSubModel,
    sub_postsolve: &postsolve::Postsolve,
    spec: &SubMipSpec,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let Ok(pt) = sub_postsolve.try_uncrush(&space::Point::new(Vec::new())) else {
        return Ok(None);
    };

    map_proj_to_orig_and_verify(orig_km, proj, pt.values(), spec, lp_policy, cancel, frame)
}

struct LeafRecoveryContext<'a> {
    orig_km: &'a model::Model,
    proj: &'a ProjectedSubModel,
    presolved_km: &'a model::Model,
    sub_postsolve: &'a postsolve::Postsolve,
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
        .presolved_km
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

    if let Some(mut inc) = row_eval::IncrementalRows::from_model(ctx.presolved_km, &sub_vals, frame)
        && !inc.is_all_satisfied()
    {
        let _ = interval_sweep::sweep_in_place(
            ctx.presolved_km,
            ctx.sub_trail.boxes(),
            &mut sub_vals,
            &mut inc,
            ctx.sub_obj_i64,
            1,
            frame,
        );
    }

    let Some(proj_vals) = uncrush_presolved_sub_vals(
        ctx.proj,
        ctx.presolved_km,
        ctx.sub_postsolve,
        &sub_vals,
        ctx.sub_primal,
    ) else {
        return Ok(None);
    };

    map_proj_to_orig_and_verify(
        ctx.orig_km,
        ctx.proj,
        &proj_vals,
        ctx.spec,
        ctx.lp_policy,
        ctx.cancel,
        frame,
    )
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
            tightened_bounds: Vec::new(),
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
        let lower_dense = [
            milp_core::domain::Endpoint::Finite(0),
            milp_core::domain::Endpoint::Finite(0),
        ];
        let upper_dense = [
            milp_core::domain::Endpoint::Finite(1),
            milp_core::domain::Endpoint::Finite(1),
        ];
        let new_to_old = [0_usize, 1_usize];
        let sub0 = problem::column::Id::new(0);
        let sub1 = problem::column::Id::new(1);

        assert_eq!(
            super::classify_linear_row(
                &lower_dense,
                &upper_dense,
                &new_to_old,
                &[(sub0, 1), (sub1, 1)],
                domain::Range::AtMost(2),
            ),
            super::RowActivityStatus::Redundant,
        );
        assert_eq!(
            super::classify_linear_row(
                &lower_dense,
                &upper_dense,
                &new_to_old,
                &[(sub0, 1), (sub1, 1)],
                domain::Range::AtMost(1),
            ),
            super::RowActivityStatus::Active,
        );

        let tightened_upper = [
            milp_core::domain::Endpoint::Finite(0),
            milp_core::domain::Endpoint::Finite(1),
        ];
        assert_eq!(
            super::classify_linear_row(
                &lower_dense,
                &tightened_upper,
                &new_to_old,
                &[(sub0, 1), (sub1, 1)],
                domain::Range::AtMost(1),
            ),
            super::RowActivityStatus::Redundant,
        );

        let open_lower = [
            milp_core::domain::Endpoint::Finite(9),
            milp_core::domain::Endpoint::Finite(0),
        ];
        let open_upper = [
            milp_core::domain::Endpoint::Free,
            milp_core::domain::Endpoint::Finite(1),
        ];
        assert_eq!(
            super::classify_linear_row(
                &open_lower,
                &open_upper,
                &new_to_old,
                &[(sub0, 10), (sub1, 1)],
                domain::Range::Equal(0),
            ),
            super::RowActivityStatus::Infeasible,
        );
        let _ = km;
    }

    #[test]
    fn submip_presolves_indicator_and_solves_with_best_estimate() {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let y = b.add_continuous(0_i64, 20_i64).expect("y");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_indicator(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(y, 1_i64)],
            problem::scalar::LinearRange::ge(4_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("ind");
        b.add_linear(
            [(y, 1_i64), (z, -4_i64), (x0, -2_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("link");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 5_i64), (x0, 3_i64), (x1, 1_i64), (y, 1_i64)],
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
            fixed_integers: vec![(z, 0)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rens,
            slot: heur::ledger::RuleFamily::Rens.slot(),
        };
        let out = super::run_submip_detailed(&km, &spec, None, &heur_pol, &lp_pol, None, &mut clk)
            .expect("ok");
        let cand = out.candidate.expect("candidate");
        assert_eq!(cand.objective, number::Rational::from(1_i64));
    }

    #[test]
    fn submip_returns_none_when_fixed_and_tightened_bounds_leave_row_infeasible() {
        let mut b = problem::builder::Builder::new();
        let x0 = b
            .add_column(
                problem::column::Column::bounded(
                    0_i64,
                    10_i64,
                    problem::column::Integrality::Integer,
                )
                .expect("x0 col"),
            )
            .expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_binary().expect("z");

        b.add_linear(
            [(x0, 10_i64), (x1, 1_i64), (z, -100_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (z, 10_i64)],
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

        // Fixing z = 0 and tightening x0 >= 9 leaves 10*x0 + x1 == 0 with activity [90, 101].
        let spec = super::SubMipSpec {
            fixed_integers: vec![(z, 0)],
            tightened_bounds: vec![(x0, domain::Side::Lower, 9)],
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rins,
            slot: heur::ledger::RuleFamily::Rins.slot(),
        };

        let mut frame = clk.push_frame(heur_pol.submip.submip_work_cap.as_cap());
        let built = super::build_sub_model(&km, &spec, &mut frame).expect("build ok");
        let _ = frame.finish();
        assert!(built.is_none());

        let cand = super::run_submip(&km, &spec, &heur_pol, &lp_pol, None, &mut clk)
            .expect("infeasible submip should return Ok(None)");
        assert!(cand.is_none());
    }

    #[test]
    fn open_sub_lp_session_returns_none_on_unreachable_row_activity_range() {
        let mut b = problem::builder::Builder::new();
        let x0 = b
            .add_column(
                problem::column::Column::bounded(
                    0_i64,
                    10_i64,
                    problem::column::Integrality::Integer,
                )
                .expect("x0 col"),
            )
            .expect("x0");
        let x1 = b.add_binary().expect("x1");

        b.add_linear(
            [(x0, 10_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let base_prob = b.build().expect("base prob");
        // Emulate a presolve-emitted Problem whose tightened column bounds leave
        // 10*x0 + x1 == 0 with activity range [90, 101].
        let prob = problem::Problem::new(
            problem::column::Columns::new(vec![
                problem::column::Column::bounded(
                    9_i64,
                    10_i64,
                    problem::column::Integrality::Integer,
                )
                .expect("tightened x0"),
                problem::column::Column::binary().expect("x1 binary"),
            ]),
            base_prob.constraints().clone(),
            base_prob.objectives().clone(),
            base_prob.tie().clone(),
            base_prob.priorities().clone(),
            base_prob.annotations().clone(),
        );
        let km = model::Model::from_problem(&prob).expect("km");
        let lp_pol = policy::LpBridgePolicy::default();

        let opened = super::open_sub_lp_session(&km, lp_pol).expect("builder error handled");
        assert!(opened.is_none());
    }

    #[test]
    fn submip_returns_none_when_coupled_presolve_or_propagation_detects_infeasibility() {
        let mut b = problem::builder::Builder::new();
        let x0 = b
            .add_column(
                problem::column::Column::bounded(
                    0_i64,
                    10_i64,
                    problem::column::Integrality::Integer,
                )
                .expect("x0 col"),
            )
            .expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_binary().expect("z");
        let w = b.add_binary().expect("w");

        b.add_linear(
            [(x0, 10_i64), (x1, 1_i64), (z, -100_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq0");
        b.add_linear(
            [(x0, 1_i64), (w, -9_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("link");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (z, 10_i64), (w, 1_i64)],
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

        // Each row is individually feasible in build_sub_model, but z = 0 and w = 1 force x0 >= 9
        // and 10*x0 + x1 == 0 -> [90, 101] cannot meet Equal(0).
        let spec = super::SubMipSpec {
            fixed_integers: vec![(z, 0), (w, 1)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rins,
            slot: heur::ledger::RuleFamily::Rins.slot(),
        };

        let cand = super::run_submip(&km, &spec, &heur_pol, &lp_pol, None, &mut clk)
            .expect("coupled infeasible submip should return Ok(None)");
        assert!(cand.is_none());
    }
}
