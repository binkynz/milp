//! Replay verification of implied-integrality, variable substitution, and column fixing steps.

use milp_core::domain;
use milp_core::model::{column, row};

use crate::record;
use crate::replay::{contradiction, probe};
use crate::working::{row as working_row, strengthen, substitute};

pub(super) fn step(
    rows: &mut [working_row::Row],
    by_column: &mut Vec<Vec<(u32, i64)>>,
    boxes: &mut [domain::Bounds],
    opens: &mut [working_row::Open],
    kinds: &mut [column::Integrality],
    rec: record::Record,
) -> bool {
    match rec {
        record::Record::ImpliedInteger { column, row } => {
            if kinds.get(column.slot()) != Some(&column::Integrality::Continuous) {
                return false;
            }
            let Some(listed) = rows.get(row.slot()) else {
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
                let (Some(&b), Some(&o), Some(&k)) = (boxes.get(ci), opens.get(ci), kinds.get(ci))
                else {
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
                    let fixed_int = boxes
                        .get(ci)
                        .zip(opens.get(ci))
                        .is_some_and(|(b, o)| o.both_bounded() && b.is_fixed());
                    if fixed_int {
                        i128::from(a).saturating_mul(i128::from(
                            boxes.get(ci).copied().map_or(0, domain::Bounds::lower),
                        )) % a_abs
                            == 0
                    } else {
                        i128::from(a) % a_abs == 0
                    }
                });
            if !exact_div {
                return false;
            }
            if let Some(k) = kinds.get_mut(column.slot()) {
                *k = column::Integrality::Integer;
                return true;
            }
            false
        }
        record::Record::Substituted { column, row } => replay_equality_substitution(
            rows,
            by_column,
            boxes,
            opens,
            kinds,
            EqualitySpec {
                column,
                row,
                expected_denom: 1,
            },
        ),
        record::Record::ScaledSubstituted { column, row, denom } => {
            if denom <= 1
                || kinds.get(column.slot()).copied() != Some(column::Integrality::Continuous)
            {
                return false;
            }

            replay_equality_substitution(
                rows,
                by_column,
                boxes,
                opens,
                kinds,
                EqualitySpec {
                    column,
                    row,
                    expected_denom: denom,
                },
            )
        }
        record::Record::SlackFolded { column, row, denom } => replay_slack_folded(
            rows,
            by_column,
            boxes,
            opens,
            kinds,
            EqualitySpec {
                column,
                row,
                expected_denom: denom,
            },
        ),
        record::Record::BoundSubstituted { column, row } => {
            let Some(def) = rows.get(row.slot()) else {
                return false;
            };
            if def.liveness() != working_row::Liveness::Live
                || def.guard() != working_row::Guard::Open
            {
                return false;
            }
            for (r_idx, other) in rows.iter().enumerate() {
                if r_idx == row.slot() || other.liveness() != working_row::Liveness::Live {
                    continue;
                }
                if other
                    .terms()
                    .iter()
                    .any(|&(c, a)| c == column.get() && a != 0)
                {
                    return false;
                }
            }
            let (Some(&bounds), Some(&open)) = (boxes.get(column.slot()), opens.get(column.slot()))
            else {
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
                kinds,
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
            if new_lo.is_none() && new_hi.is_none() {
                if let Some(def_mut) = rows.get_mut(row.slot()) {
                    def_mut.remove();
                }
            } else {
                let remaining: Vec<(u32, i64)> = def
                    .terms()
                    .iter()
                    .copied()
                    .filter(|&(slot, a)| slot != column.get() && a != 0)
                    .collect();
                if let Some(def_mut) = rows.get_mut(row.slot()) {
                    def_mut.rewrite_sides(remaining, new_lo, new_hi);
                }
            }
            *by_column = contradiction::build_incidence(rows, boxes.len());
            true
        }
        record::Record::ProbedSubstituted {
            column,
            target,
            relation,
        } => {
            if !probe::verify_probed_substituted(
                rows,
                by_column,
                working_row::ColumnView::new(boxes, opens, kinds),
                (column, target, relation),
            ) {
                return false;
            }
            let (Some(&cb), Some(&rb)) = (boxes.get(column.slot()), boxes.get(target.slot()))
            else {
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
            for (r_idx, r) in rows.iter().enumerate() {
                if r.liveness() != working_row::Liveness::Live {
                    continue;
                }
                if !r.terms().iter().any(|&(c, a)| c == column.get() && a != 0) {
                    continue;
                }
                if r.guard() == working_row::Guard::Protected {
                    return false;
                }
                let Some(rw) = substitute::SubMath::substitute_into_row(
                    r.terms(),
                    r.lower(),
                    r.upper(),
                    boxes,
                    opens,
                    &formula,
                    substitute::Limits::Enforced,
                ) else {
                    return false;
                };
                row_updates.push((r_idx, rw));
            }
            for (r_idx, rw) in row_updates {
                if let Some(r_mut) = rows.get_mut(r_idx) {
                    r_mut.rewrite_sides(rw.terms, rw.lower, rw.upper);
                }
            }
            *by_column = contradiction::build_incidence(rows, boxes.len());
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
            let (Some(&b), Some(&o)) = (boxes.get(column.slot()), opens.get(column.slot())) else {
                return false;
            };
            let in_bounds = (o.is_lower_open() || value >= b.lower())
                && (o.is_upper_open() || value <= b.upper());
            if !in_bounds {
                return false;
            }
            let ok = match fixing {
                record::Fixing::Probed => {
                    probe::verify_probed_fix(rows, by_column, boxes, opens, kinds, column, value)
                }
                record::Fixing::Forced => {
                    o.both_bounded() && b.lower() == value && b.upper() == value
                }
                record::Fixing::Chosen => by_column.get(column.slot()).is_none_or(|inc| {
                    inc.iter().all(|&(r, a)| {
                        a == 0
                            || usize::try_from(r)
                                .ok()
                                .and_then(|ri| rows.get(ri))
                                .is_none_or(|listed| {
                                    listed.liveness() != working_row::Liveness::Live
                                })
                    })
                }),
                record::Fixing::Dual => contradiction::verify_dual_fix(
                    rows, by_column, boxes, opens, kinds, column, value,
                ),
                record::Fixing::Dominated => false,
            };
            if !ok {
                return false;
            }
            let Ok(fixed) = domain::Bounds::fixed(value) else {
                return false;
            };
            if let Some(slot) = boxes.get_mut(column.slot()) {
                *slot = fixed;
            }
            if let Some(slot) = opens.get_mut(column.slot()) {
                *slot = working_row::Open::new(
                    working_row::SideFreedom::Bounded,
                    working_row::SideFreedom::Bounded,
                );
            }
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
    rows: &mut [working_row::Row],
    by_column: &mut Vec<Vec<(u32, i64)>>,
    boxes: &[domain::Bounds],
    opens: &[working_row::Open],
    kinds: &[column::Integrality],
    spec: EqualitySpec,
) -> bool {
    let Some(def) = rows.get(spec.row.slot()) else {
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
        kinds,
        substitute::Limits::Enforced,
    ) else {
        return false;
    };
    if formula.denom != spec.expected_denom {
        return false;
    }
    let (Some(&bounds), Some(&open)) =
        (boxes.get(spec.column.slot()), opens.get(spec.column.slot()))
    else {
        return false;
    };
    let mut incident_indices = Vec::new();
    for (r_idx, r) in rows.iter().enumerate() {
        if r.liveness() != working_row::Liveness::Live || r_idx == spec.row.slot() {
            continue;
        }
        if !r
            .terms()
            .iter()
            .any(|&(c, a)| c == spec.column.get() && a != 0)
        {
            continue;
        }
        if r.guard() != working_row::Guard::Open {
            return false;
        }
        incident_indices.push(r_idx);
    }
    let witnesses: Option<&working_row::Row> = None;
    if !substitute::SubMath::is_implied_free_with_witness(
        &formula, bounds, open, boxes, opens, witnesses,
    ) {
        return false;
    }
    let mut row_updates = Vec::with_capacity(incident_indices.len());
    for r_idx in incident_indices {
        let Some(r) = rows.get(r_idx) else {
            return false;
        };
        let Some(rw) = substitute::SubMath::substitute_into_row(
            r.terms(),
            r.lower(),
            r.upper(),
            boxes,
            opens,
            &formula,
            substitute::Limits::Enforced,
        ) else {
            return false;
        };
        row_updates.push((r_idx, rw));
    }
    for (r_idx, rw) in row_updates {
        if let Some(r_mut) = rows.get_mut(r_idx) {
            r_mut.rewrite_sides(rw.terms, rw.lower, rw.upper);
        }
    }
    if let Some(def_mut) = rows.get_mut(spec.row.slot()) {
        def_mut.remove();
    }
    *by_column = contradiction::build_incidence(rows, boxes.len());

    true
}

struct FoldReplayContext<'a> {
    column: column::Id,
    row: row::Id,
    denom: i64,
    boxes: &'a [domain::Bounds],
    opens: &'a [working_row::Open],
    kinds: &'a [column::Integrality],
}

fn replay_slack_folded(
    rows: &mut [working_row::Row],
    by_column: &mut Vec<Vec<(u32, i64)>>,
    boxes: &[domain::Bounds],
    opens: &[working_row::Open],
    kinds: &[column::Integrality],
    spec: EqualitySpec,
) -> bool {
    if spec.expected_denom < 1
        || kinds.get(spec.column.slot()).copied() != Some(column::Integrality::Continuous)
    {
        return false;
    }
    let ctx = FoldReplayContext {
        column: spec.column,
        row: spec.row,
        denom: spec.expected_denom,
        boxes,
        opens,
        kinds,
    };
    verify_and_apply_fold(rows, by_column, &ctx)
}

fn verify_and_apply_fold(
    rows: &mut [working_row::Row],
    by_column: &mut Vec<Vec<(u32, i64)>>,
    ctx: &FoldReplayContext<'_>,
) -> bool {
    let Some(def) = rows.get(ctx.row.slot()) else {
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
        .find(|&&(c, a)| c == ctx.column.get() && a != 0)
        .map_or(0, |&(_, a)| a);
    let Some((rhs, dir)) = substitute::SubMath::fold_direction(def_coeff, def.lower(), def.upper())
    else {
        return false;
    };
    let Some(formula) = substitute::SubMath::extract_equality_formula(
        def.terms(),
        Some(rhs),
        Some(rhs),
        ctx.column.get(),
        ctx.kinds,
        substitute::Limits::Enforced,
    ) else {
        return false;
    };
    if formula.denom != ctx.denom {
        return false;
    }
    let (Some(&bounds), Some(&open)) = (
        ctx.boxes.get(ctx.column.slot()),
        ctx.opens.get(ctx.column.slot()),
    ) else {
        return false;
    };

    let mut other_row: Option<(usize, i64)> = None;
    for (r_idx, r) in rows.iter().enumerate() {
        if r.liveness() != working_row::Liveness::Live || r_idx == ctx.row.slot() {
            continue;
        }
        let coeff = r
            .terms()
            .iter()
            .find(|&&(c, a)| c == ctx.column.get() && a != 0)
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
    let other_ref = other_row.and_then(|(idx, _)| rows.get(idx));
    if !substitute::SubMath::is_implied_free_with_witness(
        &formula, bounds, open, ctx.boxes, ctx.opens, other_ref,
    ) {
        return false;
    }

    if let Some((other_idx, _)) = other_row {
        let Some(other_r) = rows.get(other_idx) else {
            return false;
        };
        let Some(rw) = substitute::SubMath::substitute_into_row(
            other_r.terms(),
            other_r.lower(),
            other_r.upper(),
            ctx.boxes,
            ctx.opens,
            &formula,
            substitute::Limits::Enforced,
        ) else {
            return false;
        };
        if let Some(other_mut) = rows.get_mut(other_idx) {
            other_mut.rewrite_sides(rw.terms, rw.lower, rw.upper);
        }
    }
    if let Some(def_mut) = rows.get_mut(ctx.row.slot()) {
        def_mut.remove();
    }
    *by_column = contradiction::build_incidence(rows, ctx.boxes.len());

    true
}
