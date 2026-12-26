//! Fixed-variable folding, row redundancy checks, and subproblem slice projection.

use std::collections::BTreeMap;

use milp_core::{clock, domain, index, problem};

use crate::{emit_structure, math, working};

/// Why folding ended the decomposition before any slice was built.
pub(super) enum Halt {
    /// Some fixed assignment violates a constraint.
    Infeasible,
    /// An exact sum overflowed or a constraint form is not projectable.
    Bypassed,
}

fn fixed_box_value(boxes: &[domain::Bounds], opens: &[math::Open], slot: u32) -> Option<i64> {
    let idx = slot as usize;
    let b = boxes.get(idx)?;
    let open = opens.get(idx)?;
    (!open.lower_open && !open.upper_open && b.is_fixed()).then_some(b.lower())
}

struct FoldedTerms {
    kept: Vec<(u32, i64)>,
    adj_lo: Option<i128>,
    adj_hi: Option<i128>,
}

impl FoldedTerms {
    /// Whether the adjusted sides admit an empty body.
    fn admits_zero(&self) -> bool {
        self.adj_lo.is_none_or(|l| 0 >= l) && self.adj_hi.is_none_or(|u| 0 <= u)
    }
}

/// Moves fixed columns of `terms` into its sides; `None` on overflow.
fn fold_fixed_terms(
    terms: &[(u32, i64)],
    lower: Option<i128>,
    upper: Option<i128>,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
) -> Option<FoldedTerms> {
    let mut fixed_sum = 0_i128;
    let mut kept = Vec::with_capacity(terms.len());
    for &(slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let idx = slot as usize;
        let (b, open) = (boxes.get(idx)?, opens.get(idx)?);
        if !open.lower_open && !open.upper_open && b.is_fixed() {
            let prod = i128::from(coeff).checked_mul(i128::from(b.lower()))?;
            fixed_sum = fixed_sum.checked_add(prod)?;
        } else {
            kept.push((slot, coeff));
        }
    }
    let shift = |side: Option<i128>| match side {
        Some(value) => value.checked_sub(fixed_sum).map(Some),
        None => Some(None),
    };
    Some(FoldedTerms {
        kept,
        adj_lo: shift(lower)?,
        adj_hi: shift(upper)?,
    })
}

/// Folds fixed columns out of a live row, retiring it once its sides are redundant.
pub(super) fn analyze_row(
    row: &mut working::WorkingRow,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
    clock: &mut clock::DetClock,
) -> Result<(), Halt> {
    if !row.live {
        return Ok(());
    }
    clock.record_scan(row.terms.len());
    let fold =
        fold_fixed_terms(&row.terms, row.lower, row.upper, boxes, opens).ok_or(Halt::Bypassed)?;

    if fold.kept.is_empty() {
        row.live = false;
        return if fold.admits_zero() {
            Ok(())
        } else {
            Err(Halt::Infeasible)
        };
    }

    let span = math::Span::over(&fold.kept, boxes, opens).ok_or(Halt::Bypassed)?;
    if (span.open_least == 0 && fold.adj_hi.is_some_and(|u| span.least > u))
        || (span.open_most == 0 && fold.adj_lo.is_some_and(|l| span.most < l))
    {
        return Err(Halt::Infeasible);
    }

    let lower_redundant = fold
        .adj_lo
        .is_none_or(|l| span.open_least == 0 && span.least >= l);
    let upper_redundant = fold
        .adj_hi
        .is_none_or(|u| span.open_most == 0 && span.most <= u);
    row.live = !(lower_redundant && upper_redundant);
    if row.live {
        row.terms = fold.kept;
        row.lower = fold.adj_lo;
        row.upper = fold.adj_hi;
    }
    Ok(())
}

/// Folds fixed columns out of a live indicator, retiring it once its literal or body is decided.
/// Returns the row that a triggered `If` indicator turns into.
pub(super) fn fold_indicator(
    ind: &mut working::WorkingIndicator,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
    clock: &mut clock::DetClock,
) -> Result<Option<working::WorkingRow>, Halt> {
    if !ind.live {
        return Ok(None);
    }
    let fold =
        fold_fixed_terms(&ind.terms, ind.lower, ind.upper, boxes, opens).ok_or(Halt::Bypassed)?;
    let Some(lit_val) = fixed_box_value(boxes, opens, ind.literal) else {
        replace_body(ind, fold);
        return Ok(None);
    };
    let triggered = ind.active_on.matches_i64(lit_val);
    match ind.mode {
        problem::constraint::IndicatorMode::If => {
            ind.live = false;
            if !triggered {
                return Ok(None);
            }
            let mut promoted = working::WorkingRow {
                terms: fold.kept,
                lower: fold.adj_lo,
                upper: fold.adj_hi,
                live: true,
                guard: working::Guard::Open,
                origin: ind.origin,
                orig_id: ind.orig_id,
                shadow_of_indicator: None,
            };
            analyze_row(&mut promoted, boxes, opens, clock)?;
            return Ok(promoted.live.then_some(promoted));
        }
        problem::constraint::IndicatorMode::OnlyIf if triggered => ind.live = false,
        problem::constraint::IndicatorMode::OnlyIf | problem::constraint::IndicatorMode::Iff => {
            if !fold.kept.is_empty() {
                replace_body(ind, fold);
            } else if fold.admits_zero() == triggered {
                ind.live = false;
            } else {
                return Err(Halt::Infeasible);
            }
        }
        _ => return Err(Halt::Bypassed),
    }
    Ok(None)
}

fn replace_body(ind: &mut working::WorkingIndicator, fold: FoldedTerms) {
    ind.terms = fold.kept;
    ind.lower = fold.adj_lo;
    ind.upper = fold.adj_hi;
}

/// Folds fixed members out of a live cardinality, retiring it once it always holds.
pub(super) fn fold_cardinality(
    card: &mut working::WorkingCardinality,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
) -> Result<(), Halt> {
    if !card.live {
        return Ok(());
    }
    let mut fixed_ones = 0_i64;
    let mut kept_cols = Vec::with_capacity(card.columns.len());
    for &col in &card.columns {
        match fixed_box_value(boxes, opens, col) {
            None => kept_cols.push(col),
            Some(0) => {}
            Some(1) => fixed_ones = fixed_ones.saturating_add(1),
            Some(_) => return Err(Halt::Infeasible),
        }
    }
    let rhs = i64::from(card.rhs) - fixed_ones;
    let len = i64::try_from(kept_cols.len()).unwrap_or(i64::MAX);
    let (infeasible, redundant) = match card.sense {
        problem::constraint::CardinalitySense::AtMost => (rhs < 0, rhs >= len),
        problem::constraint::CardinalitySense::AtLeast => (rhs > len, rhs <= 0),
        problem::constraint::CardinalitySense::Equal => (rhs < 0 || rhs > len, len == 0),
    };
    if infeasible {
        return Err(Halt::Infeasible);
    }
    if redundant {
        card.live = false;
        return Ok(());
    }
    card.rhs = u32::try_from(rhs).map_err(|_| Halt::Bypassed)?;
    card.columns = kept_cols;
    Ok(())
}

/// Constraints of one slice, renumbered onto its own columns.
struct SliceRows {
    /// Slice column of each parent column.
    parent_to_slice: Vec<Option<problem::column::Id>>,
    constraints: Vec<problem::constraint::Constraint>,
    /// Parent slots of the kept original constraints.
    active_rows: Vec<usize>,
    /// Slice constraint of each kept parent slot.
    orig_cid_to_slice: BTreeMap<usize, problem::constraint::Id>,
}

impl SliceRows {
    fn column(&self, parent: u32) -> Option<problem::column::Id> {
        self.parent_to_slice.get(parent as usize).copied().flatten()
    }

    fn terms(&self, terms: &[(u32, i64)]) -> Option<Vec<(problem::column::Id, i64)>> {
        let nonzero = terms.iter().filter(|&&(_, coeff)| coeff != 0);
        nonzero
            .map(|&(parent, coeff)| Some((self.column(parent)?, coeff)))
            .collect()
    }

    fn push(
        &mut self,
        orig_id: Option<problem::constraint::Id>,
        constraint: problem::constraint::Constraint,
    ) -> Option<()> {
        let id = problem::constraint::Id::new(u32::try_from(self.constraints.len()).ok()?);
        if let Some(orig) = orig_id {
            self.active_rows.push(orig.slot());
            self.orig_cid_to_slice.insert(orig.slot(), id);
        }
        self.constraints.push(constraint);
        Some(())
    }

    fn push_row(&mut self, row: &working::WorkingRow) -> Option<()> {
        if !row.live || (row.lower.is_none() && row.upper.is_none()) {
            return Some(());
        }
        let range = range_from_opt_i128(row.lower, row.upper)?;
        let linear = problem::constraint::LinearConstraint::new(self.terms(&row.terms)?, range);
        self.push(
            row.orig_id,
            problem::constraint::Constraint::linear(linear, row.origin),
        )
    }

    fn push_indicator(&mut self, ind: &working::WorkingIndicator) -> Option<()> {
        if !ind.live {
            return Some(());
        }
        if ind.lower.is_none() && ind.upper.is_none() {
            return (!ind.mode.includes_only_if()).then_some(());
        }
        let range = range_from_opt_i128(ind.lower, ind.upper)?;
        let indicator = problem::constraint::IndicatorConstraint::with_mode(
            self.column(ind.literal)?,
            ind.active_on,
            ind.mode,
            self.terms(&ind.terms)?,
            range,
        );
        self.push(
            ind.orig_id,
            problem::constraint::Constraint::indicator(indicator, ind.origin),
        )
    }

    fn push_cardinality(&mut self, card: &working::WorkingCardinality) -> Option<()> {
        if !card.live {
            return Some(());
        }
        let cols = card.columns.iter().map(|&col| self.column(col));
        let cardinality = problem::constraint::CardinalityConstraint::new(
            cols.collect::<Option<Vec<_>>>()?,
            card.sense,
            card.rhs,
        );
        self.push(
            card.orig_id,
            problem::constraint::Constraint::cardinality(cardinality, card.origin),
        )
    }

    /// Projects the parent objectives and levels, giving each level its entry of `offsets`.
    fn objectives(
        &self,
        parent: &problem::Problem,
        offsets: &[i128],
        total_slices: usize,
    ) -> problem::objective::Objectives {
        let parent = parent.objectives();
        let project = |obj: &problem::objective::Objective| {
            let terms = obj.terms().iter().filter_map(|&(col, coeff)| {
                let col = self.parent_to_slice.get(col.slot()).copied().flatten()?;
                Some((col, coeff))
            });
            problem::objective::Objective::new(terms.collect::<Vec<_>>())
        };
        let levels = parent.levels().zip(offsets).map(|((_, lvl), &offset)| {
            let mapped_row = lvl
                .row()
                .and_then(|cid| self.orig_cid_to_slice.get(&cid.slot()).copied());
            let grid = if total_slices == 1 { lvl.grid() } else { None };
            problem::objective::Level::new(
                lvl.objective(),
                offset,
                grid,
                lvl.rule(),
                mapped_row,
                lvl.position(),
            )
        });
        problem::objective::Objectives::new(
            parent.objectives().iter().map(project).collect::<Vec<_>>(),
            levels.collect::<Vec<_>>(),
        )
    }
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
    let mut parent_to_slice = vec![None; parent.columns().len()];
    let mut orig_cols = index::Vec::with_capacity(comp.cols.len());
    let mut slice_cols = Vec::with_capacity(comp.cols.len());
    let mut kept_orig_slots = Vec::with_capacity(comp.cols.len());

    for (s_idx, &orig_u32) in comp.cols.iter().enumerate() {
        let s_u32 = u32::try_from(s_idx).ok()?;
        let slice_col_id = problem::column::Id::new(s_u32);
        let orig_col_id = problem::column::Id::new(orig_u32);
        let col = parent.columns().get(orig_col_id)?;
        *parent_to_slice.get_mut(orig_u32 as usize)? = Some(slice_col_id);
        orig_cols.push(orig_col_id.into());
        kept_orig_slots.push(orig_u32 as usize);
        slice_cols.push(*col);
    }

    let mut rows = SliceRows {
        parent_to_slice,
        constraints: Vec::new(),
        active_rows: Vec::new(),
        orig_cid_to_slice: BTreeMap::new(),
    };
    for &r_idx in &comp.rows {
        rows.push_row(ws.form.rows.get(r_idx)?)?;
    }
    for &i_idx in &comp.indicators {
        rows.push_indicator(ws.form.indicators.get(i_idx)?)?;
    }
    for &k_idx in &comp.cardinalities {
        rows.push_cardinality(ws.form.cardinalities.get(k_idx)?)?;
    }

    let mut fixed_obj_offsets = vec![0; parent.objectives().levels().count()];
    if comp_idx == 0 {
        for (offset, &fixed) in fixed_obj_offsets.iter_mut().zip(parent_fixed_offsets) {
            *offset = fixed;
        }
    }
    let objectives = rows.objectives(parent, &fixed_obj_offsets, total_slices);

    let col_map = emit_structure::ColumnMap {
        orig_to_red: &rows.parent_to_slice,
        kept_orig_slots: &kept_orig_slots,
    };
    let con_map = emit_structure::ConstraintMap {
        count: rows.constraints.len(),
        orig_to_red: &rows.orig_cid_to_slice,
    };
    let tie = emit_structure::remap_tie(parent.tie(), col_map);
    let priorities = emit_structure::remap_priorities(parent.priorities(), col_map);
    let annotations = emit_structure::remap_annotations(parent.annotations(), col_map, con_map);
    let keys = emit_structure::remap_keys(parent.keys(), col_map, con_map);

    let base = problem::Problem::new(
        problem::column::Columns::new(slice_cols),
        problem::constraint::Constraints::new(rows.constraints),
        objectives,
        tie,
        priorities,
        annotations,
    );
    let prob = base.keyed(keys).ok()?;

    Some(super::ProblemSlice {
        problem: prob,
        orig_cols,
        active_rows: rows.active_rows,
        fixed_obj_offsets,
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
