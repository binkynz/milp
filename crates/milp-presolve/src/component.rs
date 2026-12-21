//! `O(N + M + nnz)` bipartite incidence-BFS connected-component decomposition.
//!
//! Partitions active unfixed columns, live linear constraints, live native
//! indicators, and live native cardinalities into independent coupled blocks
//! deterministically without touching or merging via already-fixed columns.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem};

use super::{emit, math, trivial, working};

/// Fixed column assignment discovered before partitioning active connected components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedColumn {
    /// Column identifier in the decomposed parent problem.
    pub column: problem::column::Id,
    /// Exact integer value assigned to `column`.
    pub value: i64,
}

/// One independent subproblem slice extracted by [`decompose_problem`].
#[derive(Clone, Debug)]
pub struct ProblemSlice {
    /// Standalone projected formulation aligned on parent objective level indices.
    pub problem: problem::Problem,
    /// Maps each slice column index to its parent [`problem::column::Id`].
    pub orig_cols: Vec<problem::column::Id>,
    /// Active non-redundant parent constraint slots included in `problem`.
    pub active_rows: Vec<usize>,
    /// Per-level constant objective shifts placed on this slice (`fixed_obj_offsets` on slice 0).
    pub fixed_obj_offsets: Vec<i128>,
    /// Lowest parent column slot present in this slice (canonical tie-break order).
    pub min_col: u32,
}

/// Complete `O(N + M + nnz)` connected-component projection outcome over a [`problem::Problem`].
#[derive(Clone, Debug)]
pub enum ProblemDecomposition {
    /// Folding fixed columns into rows, indicators, or cardinalities proved infeasibility.
    Infeasible,
    /// Every column is fixed and every constraint is satisfied identically.
    AllFixed {
        /// Fixed parent column values.
        fixed: Vec<FixedColumn>,
        /// Constant parent objective values across all level slots.
        fixed_obj_offsets: Vec<i128>,
    },
    /// Active unfixed columns split into independent slices plus fixed columns.
    Components {
        /// Disjoint active subproblem slices ordered by [`ProblemSlice::min_col`].
        slices: Vec<ProblemSlice>,
        /// Fixed parent column assignments decoupled from every slice.
        fixed: Vec<FixedColumn>,
        /// Constant parent objective offsets folded from `fixed` columns (applied once).
        fixed_obj_offsets: Vec<i128>,
    },
    /// Structural condition (lazy callbacks or `i128`/`i64` projection overflow) prevented splitting.
    Bypassed,
}

/// One disconnected connected component of unfixed variables and live constraints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Component {
    /// Sorted participating original column slots.
    pub cols: Vec<u32>,
    /// Sorted live `WorkingRow` indices in this block.
    pub rows: Vec<usize>,
    /// Sorted live `WorkingIndicator` indices in this block.
    pub indicators: Vec<usize>,
    /// Sorted live `WorkingCardinality` indices in this block.
    pub cardinalities: Vec<usize>,
}

/// Complete connected-component decomposition of a [`working::Working`] matrix.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decomposition {
    /// Independent connected blocks sorted by their minimum column slot.
    pub components: Vec<Component>,
}

#[derive(Clone, Copy)]
enum BfsNode {
    Col(usize),
    Row(usize),
    Ind(usize),
    Card(usize),
}

/// Decomposes live unfixed columns and active constraints into disjoint connected blocks
/// in exact `O(N + M + nnz)` time and space.
#[must_use]
pub fn decompose(ws: &working::Working, clock: &mut clock::DetClock) -> Decomposition {
    let n_cols = ws.cols.boxes.len();
    let n_rows = ws.form.rows.len();
    let n_inds = ws.form.indicators.len();
    let n_cards = ws.form.cardinalities.len();

    let mut vis_col = vec![false; n_cols];
    let mut vis_row = vec![false; n_rows];
    let mut vis_ind = vec![false; n_inds];
    let mut vis_card = vec![false; n_cards];

    let mut queue = Vec::new();
    let mut components = Vec::new();

    for start_col in 0..n_cols {
        if vis_col.get(start_col).copied().unwrap_or(true)
            || ws.cols.eliminated.get(start_col).copied().unwrap_or(true)
        {
            continue;
        }
        let Ok(_) = u32::try_from(start_col) else {
            break;
        };
        if ws
            .fixed_value(u32::try_from(start_col).unwrap_or(u32::MAX))
            .is_some()
        {
            if let Some(f) = vis_col.get_mut(start_col) {
                *f = true;
            }
            continue;
        }

        if let Some(f) = vis_col.get_mut(start_col) {
            *f = true;
        }
        queue.clear();
        queue.push(BfsNode::Col(start_col));

        let mut cols = Vec::new();
        let mut rows = Vec::new();
        let mut indicators = Vec::new();
        let mut cardinalities = Vec::new();
        let mut head = 0_usize;

        while let Some(&node) = queue.get(head) {
            head = head.saturating_add(1);
            match node {
                BfsNode::Col(c_idx) => {
                    if let Ok(c_u32) = u32::try_from(c_idx) {
                        cols.push(c_u32);
                    }
                    if let Some(inc) = ws.inc.row_inc.get(c_idx) {
                        for &r_idx in inc {
                            if !vis_row.get(r_idx).copied().unwrap_or(true)
                                && ws.form.rows.get(r_idx).is_some_and(|r| r.live)
                            {
                                if let Some(f) = vis_row.get_mut(r_idx) {
                                    *f = true;
                                }
                                queue.push(BfsNode::Row(r_idx));
                            }
                        }
                    }
                    if let Some(inc) = ws.inc.ind_lit_inc.get(c_idx) {
                        for &i_idx in inc {
                            if !vis_ind.get(i_idx).copied().unwrap_or(true)
                                && ws.form.indicators.get(i_idx).is_some_and(|i| i.live)
                            {
                                if let Some(f) = vis_ind.get_mut(i_idx) {
                                    *f = true;
                                }
                                queue.push(BfsNode::Ind(i_idx));
                            }
                        }
                    }
                    if let Some(inc) = ws.inc.ind_pay_inc.get(c_idx) {
                        for &i_idx in inc {
                            if !vis_ind.get(i_idx).copied().unwrap_or(true)
                                && ws.form.indicators.get(i_idx).is_some_and(|i| i.live)
                            {
                                if let Some(f) = vis_ind.get_mut(i_idx) {
                                    *f = true;
                                }
                                queue.push(BfsNode::Ind(i_idx));
                            }
                        }
                    }
                    if let Some(inc) = ws.inc.card_inc.get(c_idx) {
                        for &k_idx in inc {
                            if !vis_card.get(k_idx).copied().unwrap_or(true)
                                && ws.form.cardinalities.get(k_idx).is_some_and(|k| k.live)
                            {
                                if let Some(f) = vis_card.get_mut(k_idx) {
                                    *f = true;
                                }
                                queue.push(BfsNode::Card(k_idx));
                            }
                        }
                    }
                }
                BfsNode::Row(r_idx) => {
                    rows.push(r_idx);
                    if let Some(row) = ws.form.rows.get(r_idx) {
                        clock.record(
                            clock::CounterFamily::Detection,
                            u64::try_from(row.terms.len()).unwrap_or(u64::MAX),
                        );
                        for &(s, _) in &row.terms {
                            enqueue_col(ws, s as usize, &mut vis_col, &mut queue);
                        }
                    }
                }
                BfsNode::Ind(i_idx) => {
                    indicators.push(i_idx);
                    if let Some(ind) = ws.form.indicators.get(i_idx) {
                        clock.record(
                            clock::CounterFamily::Detection,
                            u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
                        );
                        enqueue_col(ws, ind.literal as usize, &mut vis_col, &mut queue);
                        for &(s, _) in &ind.terms {
                            enqueue_col(ws, s as usize, &mut vis_col, &mut queue);
                        }
                    }
                }
                BfsNode::Card(k_idx) => {
                    cardinalities.push(k_idx);
                    if let Some(card) = ws.form.cardinalities.get(k_idx) {
                        clock.record(
                            clock::CounterFamily::Detection,
                            u64::try_from(card.columns.len()).unwrap_or(u64::MAX),
                        );
                        for &s in &card.columns {
                            enqueue_col(ws, s as usize, &mut vis_col, &mut queue);
                        }
                    }
                }
            }
        }

        cols.sort_unstable();
        rows.sort_unstable();
        indicators.sort_unstable();
        cardinalities.sort_unstable();
        components.push(Component {
            cols,
            rows,
            indicators,
            cardinalities,
        });
    }

    Decomposition { components }
}

fn enqueue_col(
    ws: &working::Working,
    c_idx: usize,
    vis_col: &mut [bool],
    queue: &mut Vec<BfsNode>,
) {
    if vis_col.get(c_idx).copied().unwrap_or(true)
        || ws.cols.eliminated.get(c_idx).copied().unwrap_or(true)
    {
        return;
    }
    if let Ok(c_u32) = u32::try_from(c_idx)
        && ws.fixed_value(c_u32).is_some()
    {
        if let Some(f) = vis_col.get_mut(c_idx) {
            *f = true;
        }
        return;
    }
    if let Some(f) = vis_col.get_mut(c_idx) {
        *f = true;
    }
    queue.push(BfsNode::Col(c_idx));
}

/// Folds fixed variables out of constraints, retires satisfied or box-redundant constraints,
/// runs [`decompose`], and projects each disconnected block into an independent [`ProblemSlice`].
#[must_use]
pub fn decompose_problem(
    problem: &problem::Problem,
    clock: &mut clock::DetClock,
) -> ProblemDecomposition {
    decompose_with_policy(problem, false, clock)
}

/// Folds fixed variables and partitions disconnected components for coordinator-level solving,
/// coalescing trivial single-constraint components so presolve solves them together cleanly while
/// preserving all non-trivial macro components without arbitrary block count cliffs.
#[must_use]
pub fn decompose_macro_problem(
    problem: &problem::Problem,
    clock: &mut clock::DetClock,
) -> ProblemDecomposition {
    decompose_with_policy(problem, true, clock)
}

fn decompose_with_policy(
    problem: &problem::Problem,
    coalesce_trivial: bool,
    clock: &mut clock::DetClock,
) -> ProblemDecomposition {
    if !problem.families().is_empty() || problem.objectives().levels().count() == 0 {
        return ProblemDecomposition::Bypassed;
    }

    let Ok(mut ws) = working::Working::from_problem(problem, None, clock) else {
        return ProblemDecomposition::Bypassed;
    };

    let mut fixed = Vec::new();
    for (slot, b) in ws.cols.boxes.iter().enumerate() {
        let Some(open) = ws.cols.opens.get(slot) else {
            return ProblemDecomposition::Bypassed;
        };
        if !open.lower_open && !open.upper_open && b.lower() > b.upper() {
            return ProblemDecomposition::Infeasible;
        }
        let Ok(c_u32) = u32::try_from(slot) else {
            return ProblemDecomposition::Bypassed;
        };
        if let Some(val) = ws.fixed_value(c_u32) {
            fixed.push(FixedColumn {
                column: problem::column::Id::new(c_u32),
                value: val,
            });
        }
    }

    let mut fixed_obj_offsets = Vec::new();
    for (_, lvl) in problem.objectives().levels() {
        let mut total = lvl.offset();
        if let Some(obj) = problem.objectives().objective(lvl.objective()) {
            for &(col_id, coeff) in obj.terms() {
                if coeff == 0 {
                    continue;
                }
                let Ok(col_u32) = u32::try_from(col_id.slot()) else {
                    return ProblemDecomposition::Bypassed;
                };
                if let Some(val) = ws.fixed_value(col_u32) {
                    let Some(prod) = i128::from(coeff).checked_mul(i128::from(val)) else {
                        return ProblemDecomposition::Bypassed;
                    };
                    let Some(next) = total.checked_add(prod) else {
                        return ProblemDecomposition::Bypassed;
                    };
                    total = next;
                }
            }
        }
        fixed_obj_offsets.push(total);
    }

    for r_idx in 0..ws.form.rows.len() {
        let Some(row) = ws.form.rows.get_mut(r_idx) else {
            continue;
        };
        match analyze_row(row, &ws.cols.boxes, &ws.cols.opens, clock) {
            AnalyzeOutcome::Ok => {}
            AnalyzeOutcome::Infeasible => return ProblemDecomposition::Infeasible,
            AnalyzeOutcome::Overflow => return ProblemDecomposition::Bypassed,
        }
    }

    let mut promoted_rows = Vec::new();
    let boxes = &ws.cols.boxes;
    let opens = &ws.cols.opens;
    for ind in &mut ws.form.indicators {
        if !ind.live {
            continue;
        }
        let fold = match fold_fixed_terms(&ind.terms, ind.lower, ind.upper, boxes, opens) {
            FoldTerms::Ok(f) => f,
            FoldTerms::Overflow => return ProblemDecomposition::Bypassed,
        };
        if let Some(lit_val) = fixed_box_value(boxes, opens, ind.literal) {
            let triggered = ind.active_on.matches_i64(lit_val);
            match ind.mode {
                problem::constraint::IndicatorMode::If => {
                    ind.live = false;
                    if triggered {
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
                        match analyze_row(&mut promoted, boxes, opens, clock) {
                            AnalyzeOutcome::Ok => {
                                if promoted.live {
                                    promoted_rows.push(promoted);
                                }
                            }
                            AnalyzeOutcome::Infeasible => return ProblemDecomposition::Infeasible,
                            AnalyzeOutcome::Overflow => return ProblemDecomposition::Bypassed,
                        }
                    }
                }
                problem::constraint::IndicatorMode::OnlyIf => {
                    if triggered {
                        ind.live = false;
                    } else if fold.kept.is_empty() {
                        let inside = fold.adj_lo.is_none_or(|l| 0 >= l)
                            && fold.adj_hi.is_none_or(|u| 0 <= u);
                        if inside {
                            return ProblemDecomposition::Infeasible;
                        }
                        ind.live = false;
                    } else {
                        ind.terms = fold.kept;
                        ind.lower = fold.adj_lo;
                        ind.upper = fold.adj_hi;
                    }
                }
                problem::constraint::IndicatorMode::Iff => {
                    if fold.kept.is_empty() {
                        let inside = fold.adj_lo.is_none_or(|l| 0 >= l)
                            && fold.adj_hi.is_none_or(|u| 0 <= u);
                        if inside != triggered {
                            return ProblemDecomposition::Infeasible;
                        }
                        ind.live = false;
                    } else {
                        ind.terms = fold.kept;
                        ind.lower = fold.adj_lo;
                        ind.upper = fold.adj_hi;
                    }
                }
                _ => return ProblemDecomposition::Bypassed,
            }
        } else {
            ind.terms = fold.kept;
            ind.lower = fold.adj_lo;
            ind.upper = fold.adj_hi;
        }
    }
    for row in promoted_rows {
        let r_idx = ws.form.rows.len();
        for &(slot, _) in &row.terms {
            if let Some(list) = ws.inc.row_inc.get_mut(slot as usize) {
                list.push(r_idx);
            }
        }
        ws.form.rows.push(row);
    }

    let boxes = &ws.cols.boxes;
    let opens = &ws.cols.opens;
    for card in &mut ws.form.cardinalities {
        if !card.live {
            continue;
        }
        let mut fixed_ones = 0_i64;
        let mut kept_cols = Vec::with_capacity(card.columns.len());
        for &c_u32 in &card.columns {
            if let Some(v) = fixed_box_value(boxes, opens, c_u32) {
                if v == 1 {
                    fixed_ones = fixed_ones.saturating_add(1);
                } else if v != 0 {
                    return ProblemDecomposition::Infeasible;
                }
            } else {
                kept_cols.push(c_u32);
            }
        }
        let adj_rhs = i64::from(card.rhs) - fixed_ones;
        let rem_len = i64::try_from(kept_cols.len()).unwrap_or(i64::MAX);
        match card.sense {
            problem::constraint::CardinalitySense::AtMost => {
                if adj_rhs < 0 {
                    return ProblemDecomposition::Infeasible;
                }
                if adj_rhs >= rem_len {
                    card.live = false;
                    continue;
                }
            }
            problem::constraint::CardinalitySense::AtLeast => {
                if adj_rhs > rem_len {
                    return ProblemDecomposition::Infeasible;
                }
                if adj_rhs <= 0 {
                    card.live = false;
                    continue;
                }
            }
            problem::constraint::CardinalitySense::Equal => {
                if adj_rhs < 0 || adj_rhs > rem_len {
                    return ProblemDecomposition::Infeasible;
                }
                if rem_len == 0 {
                    card.live = false;
                    continue;
                }
            }
        }
        let Ok(rhs_u32) = u32::try_from(adj_rhs) else {
            return ProblemDecomposition::Bypassed;
        };
        card.columns = kept_cols;
        card.rhs = rhs_u32;
    }

    let decomp = decompose(&ws, clock);
    if decomp.components.is_empty() {
        return ProblemDecomposition::AllFixed {
            fixed,
            fixed_obj_offsets,
        };
    }

    let components = if coalesce_trivial {
        coalesce_trivial_components(decomp.components)
    } else {
        decomp.components
    };
    let num_slices = components.len();
    let mut slices = Vec::with_capacity(num_slices);
    for (comp_idx, comp) in components.iter().enumerate() {
        let Some(slice) =
            build_problem_slice(problem, &ws, comp, comp_idx, num_slices, &fixed_obj_offsets)
        else {
            return ProblemDecomposition::Bypassed;
        };
        slices.push(slice);
    }

    ProblemDecomposition::Components {
        slices,
        fixed,
        fixed_obj_offsets,
    }
}

fn merge_component_list(list: Vec<Component>) -> Option<Component> {
    let mut cols = Vec::new();
    let mut rows = Vec::new();
    let mut indicators = Vec::new();
    let mut cardinalities = Vec::new();
    for comp in list {
        cols.extend(comp.cols);
        rows.extend(comp.rows);
        indicators.extend(comp.indicators);
        cardinalities.extend(comp.cardinalities);
    }
    if cols.is_empty() && rows.is_empty() && indicators.is_empty() && cardinalities.is_empty() {
        return None;
    }
    cols.sort_unstable();
    cols.dedup();
    rows.sort_unstable();
    rows.dedup();
    indicators.sort_unstable();
    indicators.dedup();
    cardinalities.sort_unstable();
    cardinalities.dedup();
    Some(Component {
        cols,
        rows,
        indicators,
        cardinalities,
    })
}

fn coalesce_trivial_components(components: Vec<Component>) -> Vec<Component> {
    let mut unconstrained = Vec::new();
    let mut macro_comps = Vec::new();
    let mut tiny_comps = Vec::new();

    for comp in components {
        let num_cons = comp.rows.len() + comp.indicators.len() + comp.cardinalities.len();
        if num_cons == 0 {
            unconstrained.push(comp);
        } else if num_cons >= 2 || comp.cols.len() > trivial::TINY_BLOCK_MAX_COLS {
            macro_comps.push(comp);
        } else {
            tiny_comps.push(comp);
        }
    }

    let mut result = unconstrained;
    if macro_comps.len() >= 2 {
        result.extend(macro_comps);
        if tiny_comps.len() <= 1 {
            result.extend(tiny_comps);
        } else if let Some(merged_tiny) = merge_component_list(tiny_comps) {
            result.push(merged_tiny);
        }
    } else {
        let mut combined = Vec::with_capacity(macro_comps.len() + tiny_comps.len());
        combined.extend(macro_comps);
        combined.extend(tiny_comps);
        if let Some(merged) = merge_component_list(combined) {
            result.push(merged);
        }
    }

    result.sort_by_key(|c| c.cols.first().copied().unwrap_or(u32::MAX));
    result
}

enum AnalyzeOutcome {
    Ok,
    Infeasible,
    Overflow,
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

enum FoldTerms {
    Ok(FoldedTerms),
    Overflow,
}

fn fold_fixed_terms(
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

fn analyze_row(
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

fn build_problem_slice(
    parent: &problem::Problem,
    ws: &working::Working,
    comp: &Component,
    comp_idx: usize,
    total_slices: usize,
    parent_fixed_offsets: &[i128],
) -> Option<ProblemSlice> {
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

    let tie = emit::remap_tie(parent.tie(), &parent_to_slice);
    let priorities = emit::remap_priorities(parent.priorities(), &kept_orig_slots);
    let annotations = emit::remap_annotations(
        parent.annotations(),
        &kept_orig_slots,
        constraints.len(),
        &orig_cid_to_slice,
    );
    let keys = emit::remap_keys(
        parent.keys(),
        &kept_orig_slots,
        constraints.len(),
        &orig_cid_to_slice,
    );

    let base = problem::Problem::new(
        problem::column::Columns::new(slice_cols),
        problem::constraint::Constraints::new(constraints),
        problem::objective::Objectives::new(slice_objs, slice_levels),
        tie,
        priorities,
        annotations,
    );
    let prob = base.keyed(keys).ok()?;

    Some(ProblemSlice {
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
        (None, None) => Some(domain::Range::AtLeast(0)),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, objective};
    use milp_core::{clock, domain};

    #[test]
    fn fixed_linking_column_splits_disjoint_slices_and_elides_box_redundant_row() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let fixed_link = mb.add_integer(1, 1).unwrap();
        let _ = mb
            .add_linear_domain(
                vec![(x0, 1), (fixed_link, 1)],
                domain::Range::AtMost(2),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(0),
                ),
            )
            .unwrap();
        let _ = mb
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (fixed_link, -1)],
                domain::Range::AtMost(10),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(0),
                ),
            )
            .unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1), (x1, 2), (fixed_link, 5)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let decomp = super::decompose_problem(&prob, &mut clk);
        let super::ProblemDecomposition::Components {
            slices,
            fixed,
            fixed_obj_offsets,
        } = decomp
        else {
            panic!("expected disconnected components");
        };
        assert_eq!(fixed.len(), 1);
        assert_eq!(fixed_obj_offsets, vec![5]);
        assert_eq!(slices.len(), 2);
        let first = slices.first().expect("first component");
        let second = slices.get(1).expect("second component");
        assert_eq!(first.orig_cols, vec![x0]);
        assert_eq!(second.orig_cols, vec![x1]);
        assert!(first.problem.constraints().is_empty());
    }

    #[test]
    fn decompose_macro_problem_preserves_arbitrary_macro_count_and_coalesces_tiny_tail() {
        let mut mb = builder::Builder::new();
        let mut obj_terms = Vec::new();
        // Build 36 independent 5-variable single-row macro blocks (> 32 without cliff).
        for blk in 0..36_u32 {
            let mut row_terms = Vec::new();
            for j in 0..5 {
                let c = mb.add_binary().unwrap();
                row_terms.push((c, 1_i64));
                obj_terms.push((c, i64::from(j + 1)));
            }
            mb.add_linear_domain(
                row_terms,
                domain::Range::AtLeast(2),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(blk),
                ),
            )
            .unwrap();
        }
        // Plus 4 tiny 2-variable 1-row blocks coalesced into a single tiny-tail slice.
        for tail in 0..4_u32 {
            let a = mb.add_binary().unwrap();
            let b = mb.add_binary().unwrap();
            mb.add_linear_domain(
                vec![(a, 1), (b, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(
                    milp_core::problem::constraint::Tag::new(100 + tail),
                ),
            )
            .unwrap();
            obj_terms.push((a, 1));
            obj_terms.push((b, 2));
        }
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                obj_terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let super::ProblemDecomposition::Components { slices, .. } =
            super::decompose_macro_problem(&prob, &mut clk)
        else {
            panic!("expected decomposed macro slices");
        };
        assert_eq!(slices.len(), 37);
    }
}
