//! Sub-MIP column/row projection, activity classification, and cutoff tightening.

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_model::kernel::model;

use super::{ProjectedSubModel, SubMipSpec};
use crate::{self as heur, verify};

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
pub(super) enum RowActivityStatus {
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

pub(super) fn classify_linear_row(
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

fn side_to_endpoint(side: problem::column::Side) -> domain::Endpoint {
    match side {
        problem::column::Side::Finite(v) => domain::Endpoint::Finite(v),
        problem::column::Side::Free => domain::Endpoint::Free,
    }
}

pub(super) fn compute_cutoff_bound_i64(
    orig_km: &model::Model,
    fixed_dense: &[Option<i64>],
    spec: &SubMipSpec,
) -> Option<i64> {
    if spec.override_objective.is_some() {
        return None;
    }
    let cutoff_upper = spec.cutoff_objective_upper.as_ref()?;
    let orig_lvl = orig_km.levels().get(spec.active_slot)?;
    let orig_terms = orig_km.level_terms(spec.active_slot);
    let strict_int = orig_lvl.position == problem::objective::Position::Last
        && orig_terms.iter().all(|t| {
            orig_km
                .columns()
                .get(t.column.slot())
                .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
        });
    let mut fixed_c: i128 = 0;
    for term in orig_terms {
        if let Some(fv) = fixed_dense.get(term.column.slot()).copied().flatten() {
            fixed_c = fixed_c.checked_add(i128::from(term.coeff).checked_mul(i128::from(fv))?)?;
        }
    }
    let total_offset = orig_lvl.offset.checked_add(fixed_c)?;
    let shifted = cutoff_upper.clone() - number::Rational::from(total_offset);
    let ceil_i128 = if let Some(whole) = shifted.as_i128() {
        whole
    } else {
        i128::try_from(&shifted.ceil_bigint()).ok()?
    };
    let bound_i128 = if strict_int {
        ceil_i128.checked_sub(1)?
    } else {
        ceil_i128
    };

    i64::try_from(bound_i128).ok()
}

pub(super) fn build_sub_model(
    km: &model::Model,
    spec: &SubMipSpec,
    extra_cols: &[problem::column::Column],
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<ProjectedSubModel>, heur::HeurError> {
    let base_cols = km.num_cols();
    let total_cols = base_cols.saturating_add(extra_cols.len());
    let mut fixed_dense = vec![None; base_cols];
    let mut lower_dense: Vec<domain::Endpoint> = km
        .columns()
        .iter()
        .map(|c| c.lower)
        .chain(extra_cols.iter().map(|c| side_to_endpoint(c.lower())))
        .collect();
    let mut upper_dense: Vec<domain::Endpoint> = km
        .columns()
        .iter()
        .map(|c| c.upper)
        .chain(extra_cols.iter().map(|c| side_to_endpoint(c.upper())))
        .collect();

    // Dense setup: the fixed table, lower/upper collects, crossing and fixed-value sweep,
    // old-to-new map, plus tightened bounds and fixed integers.
    let dense_setup_ops = base_cols
        .saturating_add(total_cols.saturating_mul(4))
        .saturating_add(spec.tightened_bounds.len())
        .saturating_add(spec.fixed_integers.len());
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(dense_setup_ops.max(1)).unwrap_or(u64::MAX),
    );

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
    let mut old_to_new: Vec<Option<problem::column::Id>> = vec![None; total_cols];
    let mut new_to_old: Vec<usize> = Vec::new();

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

    for (ei, &extra_col) in extra_cols.iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let old_slot = base_cols.saturating_add(ei);
        let Ok(new_id) = b.add_column(extra_col) else {
            return Ok(None);
        };
        if let Some(slot_ref) = old_to_new.get_mut(old_slot) {
            *slot_ref = Some(new_id);
        }
        new_to_old.push(old_slot);
    }

    if new_to_old.is_empty() {
        return Ok(None);
    }
    frame.record(
        clock::CounterFamily::Setup,
        u64::try_from(new_to_old.len()).unwrap_or(u64::MAX),
    );

    let mut tag_counter: u32 = 0;
    let mut emitted_terms = 0_usize;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let raw_terms = km.linear_terms(r);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(raw_terms.len().max(1)).unwrap_or(u64::MAX),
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
        emitted_terms = emitted_terms.saturating_add(mapped.len());
        if b.add_linear_domain(mapped, shifted, origin).is_err() {
            return Ok(None);
        }
        frame.record(clock::CounterFamily::Setup, 1);
    }

    for extra in &spec.extra_rows {
        if frame.is_expired() {
            return Ok(None);
        }
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(extra.terms.len().max(1)).unwrap_or(u64::MAX),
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
        emitted_terms = emitted_terms.saturating_add(mapped.len());
        if b.add_linear_domain(mapped, shifted, origin).is_err() {
            return Ok(None);
        }
        frame.record(clock::CounterFamily::Setup, 1);
    }

    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let payload = km.indicator_terms(ind_slot);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(payload.len().saturating_add(1)).unwrap_or(u64::MAX),
        );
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
                    emitted_terms = emitted_terms.saturating_add(mapped.len());
                    if b.add_linear_domain(mapped, shifted, origin).is_err() {
                        return Ok(None);
                    }
                    frame.record(clock::CounterFamily::Setup, 1);
                }
            }
        } else if let Some(new_lit) = old_to_new.get(ind.literal.slot()).copied().flatten()
            && !mapped.is_empty()
        {
            emitted_terms = emitted_terms.saturating_add(mapped.len().saturating_add(1));
            if b.add_indicator_domain(new_lit, ind.active_on, ind.mode, mapped, shifted, origin)
                .is_err()
            {
                return Ok(None);
            }
            frame.record(clock::CounterFamily::Setup, 1);
        }
    }

    for (card_slot, card) in km.cardinalities().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let members = km.cardinality_columns(card_slot);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(members.len().max(1)).unwrap_or(u64::MAX),
        );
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
        emitted_terms = emitted_terms.saturating_add(open_cols.len());
        if b.add_cardinality(open_cols, card.sense, rem_rhs, origin)
            .is_err()
        {
            return Ok(None);
        }
        frame.record(clock::CounterFamily::Setup, 1);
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
    } else if spec.active_slot < km.levels().len() {
        km.level_terms(spec.active_slot)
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

    if spec.override_objective.is_none()
        && let Some(ref cutoff_upper) = spec.cutoff_objective_upper
        && let Some(orig_lvl) = km.levels().get(spec.active_slot)
    {
        if obj_terms.is_empty() {
            let mut fixed_c: i128 = 0;
            let mut overflow = false;
            for term in km.level_terms(spec.active_slot) {
                if let Some(fv) = fixed_dense.get(term.column.slot()).copied().flatten() {
                    match i128::from(term.coeff)
                        .checked_mul(i128::from(fv))
                        .and_then(|p| fixed_c.checked_add(p))
                    {
                        Some(sum) => fixed_c = sum,
                        None => {
                            overflow = true;
                            break;
                        }
                    }
                }
            }
            if !overflow && let Some(total_const) = orig_lvl.offset.checked_add(fixed_c) {
                let const_r = number::Rational::from(total_const);
                let ok = if orig_lvl.position == problem::objective::Position::Last {
                    const_r < *cutoff_upper
                } else {
                    const_r <= *cutoff_upper
                };
                if !ok {
                    return Ok(None);
                }
            }
        } else if let Some(bound_i64) = compute_cutoff_bound_i64(km, &fixed_dense, spec) {
            let cutoff_range = domain::Range::AtMost(bound_i64);
            match classify_linear_row(
                &lower_dense,
                &upper_dense,
                &new_to_old,
                &obj_terms,
                cutoff_range,
            ) {
                RowActivityStatus::Infeasible => return Ok(None),
                RowActivityStatus::Redundant => {}
                RowActivityStatus::Active => {
                    let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        tag_counter,
                    ));
                    emitted_terms = emitted_terms.saturating_add(obj_terms.len());
                    if b.add_linear_domain(obj_terms.clone(), cutoff_range, origin)
                        .is_err()
                    {
                        return Ok(None);
                    }
                    frame.record(clock::CounterFamily::Setup, 1);
                }
            }
        }
    }

    let Ok(obj_id) = b.objective(obj_terms) else {
        return Ok(None);
    };
    if b.level(problem::objective::Level::new(
        obj_id,
        0_i128,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    ))
    .is_err()
    {
        return Ok(None);
    }

    let Ok(prob) = b.build() else {
        return Ok(None);
    };
    let obj_source_terms = spec
        .override_objective
        .as_ref()
        .map_or_else(|| km.level_terms(spec.active_slot).len(), Vec::len);
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            obj_source_terms
                .saturating_add(emitted_terms)
                .saturating_add(new_to_old.len().saturating_mul(2))
                .max(1),
        )
        .unwrap_or(u64::MAX),
    );

    Ok(Some(ProjectedSubModel {
        sub_prob: prob,
        fixed_dense,
        new_to_old,
    }))
}
