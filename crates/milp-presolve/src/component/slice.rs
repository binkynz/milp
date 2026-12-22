//! Fixed-variable folding, row redundancy checks, and subproblem slice projection.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem};

use crate::{emit_structure, math, working};

pub(super) enum AnalyzeOutcome {
    Ok,
    Infeasible,
    Overflow,
}

pub(super) fn fixed_box_value(
    boxes: &[domain::Bounds],
    opens: &[math::Open],
    slot: u32,
) -> Option<i64> {
    let idx = slot as usize;
    let b = boxes.get(idx)?;
    let open = opens.get(idx)?;
    (!open.lower_open && !open.upper_open && b.is_fixed()).then_some(b.lower())
}

pub(super) struct FoldedTerms {
    pub(super) kept: Vec<(u32, i64)>,
    pub(super) adj_lo: Option<i128>,
    pub(super) adj_hi: Option<i128>,
}

pub(super) enum FoldTerms {
    Ok(FoldedTerms),
    Overflow,
}

pub(super) fn fold_fixed_terms(
    terms: &[(u32, i64)],
    lower: Option<i128>,
    upper: Option<i128>,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
) -> FoldTerms {
    let mut fixed_sum = 0_i128;
    let mut kept = Vec::with_capacity(terms.len());
    for &(slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let idx = slot as usize;
        let Some(b) = boxes.get(idx) else {
            return FoldTerms::Overflow;
        };
        let Some(open) = opens.get(idx) else {
            return FoldTerms::Overflow;
        };
        if !open.lower_open && !open.upper_open && b.is_fixed() {
            let Some(prod) = i128::from(coeff).checked_mul(i128::from(b.lower())) else {
                return FoldTerms::Overflow;
            };
            let Some(next) = fixed_sum.checked_add(prod) else {
                return FoldTerms::Overflow;
            };
            fixed_sum = next;
        } else {
            kept.push((slot, coeff));
        }
    }

    let adj_lo = match lower {
        Some(l) => match l.checked_sub(fixed_sum) {
            Some(v) => Some(v),
            None => return FoldTerms::Overflow,
        },
        None => None,
    };
    let adj_hi = match upper {
        Some(u) => match u.checked_sub(fixed_sum) {
            Some(v) => Some(v),
            None => return FoldTerms::Overflow,
        },
        None => None,
    };

    FoldTerms::Ok(FoldedTerms {
        kept,
        adj_lo,
        adj_hi,
    })
}

pub(super) fn analyze_row(
    row: &mut working::WorkingRow,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
    clock: &mut clock::DetClock,
) -> AnalyzeOutcome {
    if !row.live {
        return AnalyzeOutcome::Ok;
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(row.terms.len()).unwrap_or(u64::MAX),
    );
    let fold = match fold_fixed_terms(&row.terms, row.lower, row.upper, boxes, opens) {
        FoldTerms::Ok(f) => f,
        FoldTerms::Overflow => return AnalyzeOutcome::Overflow,
    };

    if fold.kept.is_empty() {
        let feasible = fold.adj_lo.is_none_or(|l| 0 >= l) && fold.adj_hi.is_none_or(|u| 0 <= u);
        row.live = false;
        return if feasible {
            AnalyzeOutcome::Ok
        } else {
            AnalyzeOutcome::Infeasible
        };
    }

    let Some(span) = math::Span::over(&fold.kept, boxes, opens) else {
        return AnalyzeOutcome::Overflow;
    };
    if span.open_least == 0 && fold.adj_hi.is_some_and(|u| span.least > u) {
        return AnalyzeOutcome::Infeasible;
    }
    if span.open_most == 0 && fold.adj_lo.is_some_and(|l| span.most < l) {
        return AnalyzeOutcome::Infeasible;
    }

    let lower_redundant = fold
        .adj_lo
        .is_none_or(|l| span.open_least == 0 && span.least >= l);
    let upper_redundant = fold
        .adj_hi
        .is_none_or(|u| span.open_most == 0 && span.most <= u);
    if lower_redundant && upper_redundant {
        row.live = false;
        return AnalyzeOutcome::Ok;
    }

    row.terms = fold.kept;
    row.lower = fold.adj_lo;
    row.upper = fold.adj_hi;

    AnalyzeOutcome::Ok
}

pub(super) fn build_problem_slice(
    parent: &problem::Problem,
    ws: &working::Working,
    comp: &super::Component,
    comp_idx: usize,
    total_slices: usize,
    parent_fixed_offsets: &[i128],
) -> Option<super::ProblemSlice> {
    let min_col = comp.cols.first().copied().unwrap_or(0);
    let n_parent_cols = parent.columns().len();
    let mut parent_to_slice = vec![None; n_parent_cols];
    let mut orig_cols = Vec::with_capacity(comp.cols.len());
    let mut slice_cols = Vec::with_capacity(comp.cols.len());
    let mut kept_orig_slots = Vec::with_capacity(comp.cols.len());

    for (s_idx, &orig_u32) in comp.cols.iter().enumerate() {
        let s_u32 = u32::try_from(s_idx).ok()?;
        let slice_col_id = problem::column::Id::new(s_u32);
        let orig_col_id = problem::column::Id::new(orig_u32);
        let col = parent.columns().get(orig_col_id)?;
        *parent_to_slice.get_mut(orig_u32 as usize)? = Some(slice_col_id);
        orig_cols.push(orig_col_id);
        kept_orig_slots.push(orig_u32 as usize);
        slice_cols.push(*col);
    }

    let mut constraints = Vec::new();
    let mut active_rows = Vec::new();
    let mut orig_cid_to_slice = BTreeMap::new();

    for &r_idx in &comp.rows {
        let row = ws.form.rows.get(r_idx)?;
        if !row.live {
            continue;
        }
        if row.lower.is_none() && row.upper.is_none() {
            continue;
        }
        let range = range_from_opt_i128(row.lower, row.upper)?;
        let mut terms = Vec::with_capacity(row.terms.len());
        for &(orig_u32, coeff) in &row.terms {
            if coeff == 0 {
                continue;
            }
            let slice_col = parent_to_slice.get(orig_u32 as usize).copied().flatten()?;
            terms.push((slice_col, coeff));
        }
        let new_cid = problem::constraint::Id::new(u32::try_from(constraints.len()).ok()?);
        if let Some(orig_cid) = row.orig_id {
            active_rows.push(orig_cid.slot());
            orig_cid_to_slice.insert(orig_cid.slot(), new_cid);
        }
        constraints.push(problem::constraint::Constraint::linear(
            problem::constraint::LinearConstraint::new(terms, range),
            row.origin,
        ));
    }

    for &i_idx in &comp.indicators {
        let ind = ws.form.indicators.get(i_idx)?;
        if !ind.live {
            continue;
        }
        if ind.lower.is_none() && ind.upper.is_none() {
            if ind.mode.includes_only_if() {
                return None;
            }
            continue;
        }
        let range = range_from_opt_i128(ind.lower, ind.upper)?;
        let lit = parent_to_slice
            .get(ind.literal as usize)
            .copied()
            .flatten()?;
        let mut terms = Vec::with_capacity(ind.terms.len());
        for &(orig_u32, coeff) in &ind.terms {
            if coeff == 0 {
                continue;
            }
            let slice_col = parent_to_slice.get(orig_u32 as usize).copied().flatten()?;
            terms.push((slice_col, coeff));
        }
        let new_cid = problem::constraint::Id::new(u32::try_from(constraints.len()).ok()?);
        if let Some(orig_cid) = ind.orig_id {
            active_rows.push(orig_cid.slot());
            orig_cid_to_slice.insert(orig_cid.slot(), new_cid);
        }
        constraints.push(problem::constraint::Constraint::indicator(
            problem::constraint::IndicatorConstraint::with_mode(
                lit,
                ind.active_on,
                ind.mode,
                terms,
                range,
            ),
            ind.origin,
        ));
    }

    for &k_idx in &comp.cardinalities {
        let card = ws.form.cardinalities.get(k_idx)?;
        if !card.live {
            continue;
        }
        let mut cols = Vec::with_capacity(card.columns.len());
        for &orig_u32 in &card.columns {
            let slice_col = parent_to_slice.get(orig_u32 as usize).copied().flatten()?;
            cols.push(slice_col);
        }
        let new_cid = problem::constraint::Id::new(u32::try_from(constraints.len()).ok()?);
        if let Some(orig_cid) = card.orig_id {
            active_rows.push(orig_cid.slot());
            orig_cid_to_slice.insert(orig_cid.slot(), new_cid);
        }
        constraints.push(problem::constraint::Constraint::cardinality(
            problem::constraint::CardinalityConstraint::new(cols, card.sense, card.rhs),
            card.origin,
        ));
    }

    let mut slice_objs = Vec::with_capacity(parent.objectives().objectives().len());
    for obj in parent.objectives().objectives() {
        let terms: Vec<_> = obj
            .terms()
            .iter()
            .filter_map(|&(orig_c, coeff)| {
                let slice_c = parent_to_slice.get(orig_c.slot()).copied().flatten()?;
                Some((slice_c, coeff))
            })
            .collect();
        slice_objs.push(problem::objective::Objective::new(terms));
    }

    let mut slice_levels = Vec::with_capacity(parent.objectives().levels().count());
    let mut slice_offsets = Vec::with_capacity(parent.objectives().levels().count());
    for (slot, (_, lvl)) in parent.objectives().levels().enumerate() {
        let offset = if comp_idx == 0 {
            parent_fixed_offsets.get(slot).copied().unwrap_or(0)
        } else {
            0
        };
        slice_offsets.push(offset);
        let mapped_row = lvl
            .row()
            .and_then(|cid| orig_cid_to_slice.get(&cid.slot()).copied());
        let grid = if total_slices == 1 { lvl.grid() } else { None };
        slice_levels.push(problem::objective::Level::new(
            lvl.objective(),
            offset,
            grid,
            lvl.rule(),
            mapped_row,
            lvl.position(),
        ));
    }

    let col_map = emit_structure::ColumnMap {
        orig_to_red: &parent_to_slice,
        kept_orig_slots: &kept_orig_slots,
    };
    let con_map = emit_structure::ConstraintMap {
        count: constraints.len(),
        orig_to_red: &orig_cid_to_slice,
    };
    let tie = emit_structure::remap_tie(parent.tie(), col_map);
    let priorities = emit_structure::remap_priorities(parent.priorities(), col_map);
    let annotations = emit_structure::remap_annotations(parent.annotations(), col_map, con_map);
    let keys = emit_structure::remap_keys(parent.keys(), col_map, con_map);

    let base = problem::Problem::new(
        problem::column::Columns::new(slice_cols),
        problem::constraint::Constraints::new(constraints),
        problem::objective::Objectives::new(slice_objs, slice_levels),
        tie,
        priorities,
        annotations,
    );
    let prob = base.keyed(keys).ok()?;

    Some(super::ProblemSlice {
        problem: prob,
        orig_cols,
        active_rows,
        fixed_obj_offsets: slice_offsets,
        min_col,
    })
}

fn range_from_opt_i128(lower: Option<i128>, upper: Option<i128>) -> Option<domain::Range> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if !math::side_fits(lo) || !math::side_fits(hi) {
                return None;
            }
            let l64 = i64::try_from(lo).ok()?;
            let u64v = i64::try_from(hi).ok()?;
            if l64 == u64v {
                Some(domain::Range::Equal(l64))
            } else {
                domain::Range::between(l64, u64v).ok()
            }
        }
        (Some(lo), None) => {
            if !math::side_fits(lo) {
                return None;
            }
            Some(domain::Range::AtLeast(i64::try_from(lo).ok()?))
        }
        (None, Some(hi)) => {
            if !math::side_fits(hi) {
                return None;
            }
            Some(domain::Range::AtMost(i64::try_from(hi).ok()?))
        }
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn range_from_opt_i128_rejects_unbounded_pair() {
        assert_eq!(super::range_from_opt_i128(None, None), None);
    }
}
