//! Replay verification of implied-integrality, variable substitution, and column fixing steps.

use milp_core::domain;
use milp_core::model::{column, row};

use crate::record;
use crate::replay::{contradiction, probe};
use crate::working::{row as working_row, strengthen, substitute};

pub(super) fn step(state: &mut contradiction::ReplayState, rec: record::Record) -> bool {
    match rec {
        record::Record::ImpliedInteger { column, row } => {
            if state.kinds.get(column.slot()) != Some(&column::Integrality::Continuous) {
                return false;
            }
            let Some(listed) = state.rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                return false;
            }
            let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
                return false;
            };
            if lo != hi {
                return false;
            }
            let mut candidate: Option<i64> = None;
            for &(col_slot, a) in listed.terms() {
                if a == 0 {
                    continue;
                }
                let Ok(ci) = usize::try_from(col_slot) else {
                    return false;
                };
                let (Some(&b), Some(&o), Some(&k)) = (
                    state.boxes.get(ci),
                    state.opens.get(ci),
                    state.kinds.get(ci),
                ) else {
                    return false;
                };
                if o.both_bounded() && b.is_fixed() {
                    continue;
                }
                if k == column::Integrality::Continuous {
                    if col_slot != column.get() || candidate.is_some() {
                        return false;
                    }
                    candidate = Some(a);
                }
            }
            let Some(a_cont) = candidate else {
                return false;
            };
            let a_abs = i128::from(a_cont).abs();
            let exact_div = a_abs > 0
                && lo % a_abs == 0
                && listed.terms().iter().all(|&(col_slot, a)| {
                    if col_slot == column.get() || a == 0 {
                        return true;
                    }
                    let Ok(ci) = usize::try_from(col_slot) else {
                        return false;
                    };
                    let fixed_int = state
                        .boxes
                        .get(ci)
                        .zip(state.opens.get(ci))
                        .is_some_and(|(b, o)| o.both_bounded() && b.is_fixed());
                    if fixed_int {
                        i128::from(a).saturating_mul(i128::from(
                            state
                                .boxes
                                .get(ci)
                                .copied()
                                .map_or(0, domain::Bounds::lower),
                        )) % a_abs
                            == 0
                    } else {
                        i128::from(a) % a_abs == 0
                    }
                });
            if !exact_div {
                return false;
            }
            if let Some(k) = state.kinds.get_mut(column.slot()) {
                *k = column::Integrality::Integer;
                state.cliques.mark_column(column.slot(), &state.by_column);
                return true;
            }
            false
        }
        record::Record::Substituted { column, row } => replay_equality_substitution(
            state,
            EqualitySpec {
                column,
                row,
                expected_denom: 1,
            },
        ),
        record::Record::ScaledSubstituted { column, row, denom } => {
            if denom <= 1
                || state.kinds.get(column.slot()).copied() != Some(column::Integrality::Continuous)
            {
                return false;
            }

            replay_equality_substitution(
                state,
                EqualitySpec {
                    column,
                    row,
                    expected_denom: denom,
                },
            )
        }
        record::Record::SlackFolded { column, row, denom } => replay_slack_folded(
            state,
            EqualitySpec {
                column,
                row,
                expected_denom: denom,
            },
        ),
        record::Record::BoundSubstituted { column, row } => {
            let Some(def) = state.rows.get(row.slot()) else {
                return false;
            };
            if def.liveness() != working_row::Liveness::Live
                || def.guard() != working_row::Guard::Open
            {
                return false;
            }
            if let Some(inc) = state.by_column.get(column.slot()) {
                for &(r_slot, coeff) in inc {
                    if coeff != 0
                        && r_slot != row.get()
                        && usize::try_from(r_slot)
                            .ok()
                            .and_then(|ri| state.rows.get(ri))
                            .is_some_and(|other| other.liveness() == working_row::Liveness::Live)
                    {
                        return false;
                    }
                }
            }
            let (Some(&bounds), Some(&open)) = (
                state.boxes.get(column.slot()),
                state.opens.get(column.slot()),
            ) else {
                return false;
            };
            let (Some(lo), Some(hi)) = (def.lower(), def.upper()) else {
                return false;
            };
            if lo != hi {
                return false;
            }
            let Some(a_k) = def
                .terms()
                .iter()
                .find(|&&(slot, _)| slot == column.get())
                .map(|&(_, a)| i128::from(a))
            else {
                return false;
            };
            if a_k == 0 {
                return false;
            }
            let Some(_) = substitute::SubMath::extract_equality_formula(
                def.terms(),
                Some(lo),
                Some(hi),
                column.get(),
                &state.kinds,
                substitute::Limits::Enforced,
            ) else {
                return false;
            };
            let lo_term = (!open.is_lower_open())
                .then(|| a_k.checked_mul(i128::from(bounds.lower())))
                .flatten();
            let hi_term = (!open.is_upper_open())
                .then(|| a_k.checked_mul(i128::from(bounds.upper())))
                .flatten();
            let (new_lo, new_hi) = if a_k > 0 {
                (
                    hi_term.and_then(|t| lo.checked_sub(t)),
                    lo_term.and_then(|t| lo.checked_sub(t)),
                )
            } else {
                (
                    lo_term.and_then(|t| lo.checked_sub(t)),
                    hi_term.and_then(|t| lo.checked_sub(t)),
                )
            };
            if (!open.is_upper_open() && a_k > 0 && new_lo.is_none())
                || (!open.is_lower_open() && a_k > 0 && new_hi.is_none())
                || (!open.is_lower_open() && a_k < 0 && new_lo.is_none())
                || (!open.is_upper_open() && a_k < 0 && new_hi.is_none())
            {
                return false;
            }
            if new_lo.is_some_and(|v| !strengthen::side_fits(v))
                || new_hi.is_some_and(|v| !strengthen::side_fits(v))
            {
                return false;
            }
            let old_terms = def.terms().to_vec();
            state.cliques.mark_row(row.get());
            if new_lo.is_none() && new_hi.is_none() {
                if let Some(def_mut) = state.rows.get_mut(row.slot()) {
                    def_mut.remove();
                }
                contradiction::remove_row_from_incidence(
                    &mut state.by_column,
                    row.get(),
                    &old_terms,
                );
            } else {
                let remaining: Vec<(u32, i64)> = old_terms
                    .iter()
                    .copied()
                    .filter(|&(slot, a)| slot != column.get() && a != 0)
                    .collect();
                contradiction::rewrite_row_incidence(
                    &mut state.by_column,
                    row.get(),
                    &old_terms,
                    &remaining,
                );
                if let Some(def_mut) = state.rows.get_mut(row.slot()) {
                    def_mut.rewrite_sides(remaining, new_lo, new_hi);
                }
            }
            true
        }
        record::Record::ProbedSubstituted {
            column,
            target,
            relation,
        } => {
            if !probe::verify_probed_substituted(
                &state.rows,
                &state.by_column,
                working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds),
                &mut state.cliques,
                (column, target, relation),
            ) {
                return false;
            }
            let (Some(&cb), Some(&rb)) = (
                state.boxes.get(column.slot()),
                state.boxes.get(target.slot()),
            ) else {
                return false;
            };
            let (rhs, coeff) = match relation {
                record::Relation::Direct => {
                    let Some(r) = i128::from(cb.lower()).checked_sub(i128::from(rb.lower())) else {
                        return false;
                    };
                    (r, 1_i64)
                }
                record::Relation::Complemented => {
                    let Some(r) = i128::from(cb.lower()).checked_add(i128::from(rb.upper())) else {
                        return false;
                    };
                    (r, -1_i64)
                }
            };
            let formula = substitute::Formula {
                column: column.get(),
                denom: 1,
                rhs,
                terms: vec![(target.get(), coeff)],
            };
            let mut row_updates = Vec::new();
            let mut seen_rows: Vec<usize> = state
                .by_column
                .get(column.slot())
                .map(|inc| {
                    inc.iter()
                        .filter_map(|&(r_slot, c)| {
                            (c != 0).then(|| usize::try_from(r_slot).ok()).flatten()
                        })
                        .collect()
                })
                .unwrap_or_default();
            seen_rows.sort_unstable();
            seen_rows.dedup();
            for r_idx in seen_rows {
                let Some(r) = state.rows.get(r_idx) else {
                    continue;
                };
                if r.liveness() != working_row::Liveness::Live {
                    continue;
                }
                if r.guard() == working_row::Guard::Protected {
                    return false;
                }
                let Some(rw) = substitute::SubMath::substitute_into_row(
                    r.terms(),
                    r.lower(),
                    r.upper(),
                    &state.boxes,
                    &state.opens,
                    &formula,
                    substitute::Limits::Enforced,
                ) else {
                    return false;
                };
                row_updates.push((r_idx, rw));
            }
            state.cliques.mark_column(column.slot(), &state.by_column);
            for (r_idx, rw) in row_updates {
                let r_slot = u32::try_from(r_idx).unwrap_or(u32::MAX);
                if let Some(r_mut) = state.rows.get_mut(r_idx) {
                    let old_terms = r_mut.terms().to_vec();
                    contradiction::rewrite_row_incidence(
                        &mut state.by_column,
                        r_slot,
                        &old_terms,
                        &rw.terms,
                    );
                    r_mut.rewrite_sides(rw.terms, rw.lower, rw.upper);
                }
            }
            true
        }
        record::Record::Fixed {
            column,
            value,
            fixing,
        } => {
            if !domain::Bounds::admits(i128::from(value)) {
                return false;
            }
            let (Some(&b), Some(&o)) = (
                state.boxes.get(column.slot()),
                state.opens.get(column.slot()),
            ) else {
                return false;
            };
            let in_bounds = (o.is_lower_open() || value >= b.lower())
                && (o.is_upper_open() || value <= b.upper());
            if !in_bounds {
                return false;
            }
            let ok = match fixing {
                record::Fixing::Probed => probe::verify_probed_fix(
                    &state.rows,
                    &state.by_column,
                    &state.boxes,
                    &state.opens,
                    &state.kinds,
                    &mut state.cliques,
                    (column, value),
                ),
                record::Fixing::Forced => {
                    o.both_bounded() && b.lower() == value && b.upper() == value
                }
                record::Fixing::Chosen => state.by_column.get(column.slot()).is_none_or(|inc| {
                    inc.iter().all(|&(r, a)| {
                        a == 0
                            || usize::try_from(r)
                                .ok()
                                .and_then(|ri| state.rows.get(ri))
                                .is_none_or(|listed| {
                                    listed.liveness() != working_row::Liveness::Live
                                })
                    })
                }),
                record::Fixing::Dual => contradiction::verify_dual_fix(
                    &state.rows,
                    &state.by_column,
                    &state.boxes,
                    &state.opens,
                    &state.kinds,
                    column,
                    value,
                ),
                record::Fixing::Dominated => {
                    contradiction::verify_dominated_fix(state, column, value)
                }
            };
            if !ok {
                return false;
            }
            let Ok(fixed) = domain::Bounds::fixed(value) else {
                return false;
            };
            if let Some(slot) = state.boxes.get_mut(column.slot()) {
                *slot = fixed;
            }
            if let Some(slot) = state.opens.get_mut(column.slot()) {
                *slot = working_row::Open::new(
                    working_row::SideFreedom::Bounded,
                    working_row::SideFreedom::Bounded,
                );
            }
            state.cliques.mark_column(column.slot(), &state.by_column);
            true
        }
        record::Record::Merged { .. } | record::Record::Joined { .. } => true,
        _ => false,
    }
}

struct EqualitySpec {
    column: column::Id,
    row: row::Id,
    expected_denom: i64,
}

fn replay_equality_substitution(
    state: &mut contradiction::ReplayState,
    spec: EqualitySpec,
) -> bool {
    let Some(def) = state.rows.get(spec.row.slot()) else {
        return false;
    };
    if def.liveness() != working_row::Liveness::Live || def.guard() != working_row::Guard::Open {
        return false;
    }
    let Some(formula) = substitute::SubMath::extract_equality_formula(
        def.terms(),
        def.lower(),
        def.upper(),
        spec.column.get(),
        &state.kinds,
        substitute::Limits::Enforced,
    ) else {
        return false;
    };
    if formula.denom != spec.expected_denom {
        return false;
    }
    let (Some(&bounds), Some(&open)) = (
        state.boxes.get(spec.column.slot()),
        state.opens.get(spec.column.slot()),
    ) else {
        return false;
    };
    let mut incident_indices: Vec<usize> = state
        .by_column
        .get(spec.column.slot())
        .map(|inc| {
            inc.iter()
                .filter_map(|&(r_slot, coeff)| {
                    (coeff != 0 && r_slot != spec.row.get())
                        .then(|| usize::try_from(r_slot).ok())
                        .flatten()
                })
                .collect()
        })
        .unwrap_or_default();
    incident_indices.sort_unstable();
    incident_indices.dedup();
    for &r_idx in &incident_indices {
        let Some(r) = state.rows.get(r_idx) else {
            return false;
        };
        if r.liveness() == working_row::Liveness::Live && r.guard() != working_row::Guard::Open {
            return false;
        }
    }
    let witnesses: Option<&working_row::Row> = None;
    if !substitute::SubMath::is_implied_free_with_witness(
        &formula,
        bounds,
        open,
        &state.boxes,
        &state.opens,
        witnesses,
    ) {
        return false;
    }
    let mut row_updates = Vec::with_capacity(incident_indices.len());
    for r_idx in incident_indices {
        let Some(r) = state.rows.get(r_idx) else {
            return false;
        };
        if r.liveness() != working_row::Liveness::Live {
            continue;
        }
        let Some(rw) = substitute::SubMath::substitute_into_row(
            r.terms(),
            r.lower(),
            r.upper(),
            &state.boxes,
            &state.opens,
            &formula,
            substitute::Limits::Enforced,
        ) else {
            return false;
        };
        row_updates.push((r_idx, rw));
    }
    state.cliques.mark_row(spec.row.get());
    state
        .cliques
        .mark_column(spec.column.slot(), &state.by_column);
    for (r_idx, rw) in row_updates {
        let r_slot = u32::try_from(r_idx).unwrap_or(u32::MAX);
        if let Some(r_mut) = state.rows.get_mut(r_idx) {
            let old_terms = r_mut.terms().to_vec();
            contradiction::rewrite_row_incidence(
                &mut state.by_column,
                r_slot,
                &old_terms,
                &rw.terms,
            );
            r_mut.rewrite_sides(rw.terms, rw.lower, rw.upper);
        }
    }
    if let Some(def_mut) = state.rows.get_mut(spec.row.slot()) {
        let old_def_terms = def_mut.terms().to_vec();
        def_mut.remove();
        contradiction::remove_row_from_incidence(
            &mut state.by_column,
            spec.row.get(),
            &old_def_terms,
        );
    }

    true
}

fn replay_slack_folded(state: &mut contradiction::ReplayState, spec: EqualitySpec) -> bool {
    if spec.expected_denom < 1
        || state.kinds.get(spec.column.slot()).copied() != Some(column::Integrality::Continuous)
    {
        return false;
    }
    verify_and_apply_fold(state, spec)
}

fn verify_and_apply_fold(state: &mut contradiction::ReplayState, spec: EqualitySpec) -> bool {
    let Some(def) = state.rows.get(spec.row.slot()) else {
        return false;
    };
    if def.liveness() != working_row::Liveness::Live
        || def.guard() != working_row::Guard::Open
        || def.terms().len() < 2
    {
        return false;
    }
    let def_coeff = def
        .terms()
        .iter()
        .find(|&&(c, a)| c == spec.column.get() && a != 0)
        .map_or(0, |&(_, a)| a);
    let Some((rhs, dir)) = substitute::SubMath::fold_direction(def_coeff, def.lower(), def.upper())
    else {
        return false;
    };
    let Some(formula) = substitute::SubMath::extract_equality_formula(
        def.terms(),
        Some(rhs),
        Some(rhs),
        spec.column.get(),
        &state.kinds,
        substitute::Limits::Enforced,
    ) else {
        return false;
    };
    if formula.denom != spec.expected_denom {
        return false;
    }
    let (Some(&bounds), Some(&open)) = (
        state.boxes.get(spec.column.slot()),
        state.opens.get(spec.column.slot()),
    ) else {
        return false;
    };

    let mut inc_rows: Vec<usize> = state
        .by_column
        .get(spec.column.slot())
        .map(|inc| {
            inc.iter()
                .filter_map(|&(r_slot, c)| {
                    (c != 0 && r_slot != spec.row.get())
                        .then(|| usize::try_from(r_slot).ok())
                        .flatten()
                })
                .collect()
        })
        .unwrap_or_default();
    inc_rows.sort_unstable();
    inc_rows.dedup();
    let mut other_row: Option<(usize, i64)> = None;
    for r_idx in inc_rows {
        let Some(r) = state.rows.get(r_idx) else {
            continue;
        };
        if r.liveness() != working_row::Liveness::Live {
            continue;
        }
        let coeff = r
            .terms()
            .iter()
            .find(|&&(c, a)| c == spec.column.get() && a != 0)
            .map_or(0, |&(_, a)| a);
        if coeff == 0 {
            continue;
        }
        if r.guard() != working_row::Guard::Open || other_row.is_some() {
            return false;
        }
        if substitute::SubMath::row_blocks_fold(r, coeff, dir) {
            return false;
        }
        other_row = Some((r_idx, coeff));
    }
    let other_ref = other_row.and_then(|(idx, _)| state.rows.get(idx));
    if !substitute::SubMath::is_implied_free_with_witness(
        &formula,
        bounds,
        open,
        &state.boxes,
        &state.opens,
        other_ref,
    ) {
        return false;
    }

    let other_update = if let Some((other_idx, _)) = other_row {
        let Some(other_r) = state.rows.get(other_idx) else {
            return false;
        };
        let Some(rw) = substitute::SubMath::substitute_into_row(
            other_r.terms(),
            other_r.lower(),
            other_r.upper(),
            &state.boxes,
            &state.opens,
            &formula,
            substitute::Limits::Enforced,
        ) else {
            return false;
        };
        Some((other_idx, rw))
    } else {
        None
    };

    state.cliques.mark_row(spec.row.get());
    state
        .cliques
        .mark_column(spec.column.slot(), &state.by_column);
    if let Some((other_idx, rw)) = other_update
        && let Some(other_mut) = state.rows.get_mut(other_idx)
    {
        let r_slot = u32::try_from(other_idx).unwrap_or(u32::MAX);
        let old_terms = other_mut.terms().to_vec();
        contradiction::rewrite_row_incidence(&mut state.by_column, r_slot, &old_terms, &rw.terms);
        other_mut.rewrite_sides(rw.terms, rw.lower, rw.upper);
    }
    if let Some(def_mut) = state.rows.get_mut(spec.row.slot()) {
        let old_def_terms = def_mut.terms().to_vec();
        def_mut.remove();
        contradiction::remove_row_from_incidence(
            &mut state.by_column,
            spec.row.get(),
            &old_def_terms,
        );
    }

    true
}
