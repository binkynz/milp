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

mod slice;

use milp_core::space::coord;
use milp_core::{clock, index, problem, util};

use super::{trivial, working};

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
    /// Parent column of each slice column.
    pub orig_cols: index::Vec<coord::BlockCol, coord::OrigCol>,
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

/// Complete connected-component decomposition of a working matrix.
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

/// Breadth-first search over the bipartite incidence graph of live constraints and unfixed columns.
struct Explorer<'a> {
    ws: &'a working::Working,
    seen_cols: Vec<bool>,
    seen_rows: Vec<bool>,
    seen_inds: Vec<bool>,
    seen_cards: Vec<bool>,
    queue: Vec<BfsNode>,
}

/// Marks `idx` as seen and returns whether it was in range and unseen.
fn claim(seen: &mut [bool], idx: usize) -> bool {
    match seen.get_mut(idx) {
        Some(flag) if !*flag => {
            *flag = true;
            true
        }
        _ => false,
    }
}

impl<'a> Explorer<'a> {
    fn new(ws: &'a working::Working) -> Self {
        Self {
            ws,
            seen_cols: vec![false; ws.cols.boxes.len()],
            seen_rows: vec![false; ws.form.rows.len()],
            seen_inds: vec![false; ws.form.indicators.len()],
            seen_cards: vec![false; ws.form.cardinalities.len()],
            queue: Vec::new(),
        }
    }

    /// Queues an unseen, uneliminated, unfixed column.
    fn enqueue_col(&mut self, c_idx: usize) {
        if self.ws.cols.eliminated.get(c_idx).copied().unwrap_or(true)
            || !claim(&mut self.seen_cols, c_idx)
        {
            return;
        }
        let fixed = u32::try_from(c_idx).is_ok_and(|c| self.ws.fixed_value(c).is_some());
        if !fixed {
            self.queue.push(BfsNode::Col(c_idx));
        }
    }

    /// Queues every unseen live constraint containing column `c_idx`.
    fn enqueue_constraints(&mut self, c_idx: usize) {
        let ws = self.ws;
        for &r_idx in ws.inc.row_inc.get(c_idx).into_iter().flatten() {
            if ws.form.rows.get(r_idx).is_some_and(|r| r.live) && claim(&mut self.seen_rows, r_idx)
            {
                self.queue.push(BfsNode::Row(r_idx));
            }
        }
        let literals = ws.inc.ind_lit_inc.get(c_idx).into_iter().flatten();
        let payloads = ws.inc.ind_pay_inc.get(c_idx).into_iter().flatten();
        for &i_idx in literals.chain(payloads) {
            if ws.form.indicators.get(i_idx).is_some_and(|i| i.live)
                && claim(&mut self.seen_inds, i_idx)
            {
                self.queue.push(BfsNode::Ind(i_idx));
            }
        }
        for &k_idx in ws.inc.card_inc.get(c_idx).into_iter().flatten() {
            if ws.form.cardinalities.get(k_idx).is_some_and(|k| k.live)
                && claim(&mut self.seen_cards, k_idx)
            {
                self.queue.push(BfsNode::Card(k_idx));
            }
        }
    }

    /// Drains the queue and returns the sorted block it reaches.
    fn drain(&mut self, clock: &mut clock::DetClock) -> Component {
        let ws = self.ws;
        let mut cols = Vec::new();
        let mut rows = Vec::new();
        let mut indicators = Vec::new();
        let mut cardinalities = Vec::new();
        let mut head = 0_usize;

        while let Some(&node) = self.queue.get(head) {
            head = head.saturating_add(1);
            match node {
                BfsNode::Col(c_idx) => {
                    if let Ok(c_u32) = u32::try_from(c_idx) {
                        cols.push(c_u32);
                    }
                    self.enqueue_constraints(c_idx);
                }
                BfsNode::Row(r_idx) => {
                    rows.push(r_idx);
                    if let Some(row) = ws.form.rows.get(r_idx) {
                        clock.record(
                            clock::CounterFamily::Detection,
                            util::sat_u64(row.terms.len()),
                        );
                        for &(s, _) in &row.terms {
                            self.enqueue_col(s as usize);
                        }
                    }
                }
                BfsNode::Ind(i_idx) => {
                    indicators.push(i_idx);
                    if let Some(ind) = ws.form.indicators.get(i_idx) {
                        clock.record(
                            clock::CounterFamily::Detection,
                            util::sat_u64(ind.terms.len().saturating_add(1)),
                        );
                        self.enqueue_col(ind.literal as usize);
                        for &(s, _) in &ind.terms {
                            self.enqueue_col(s as usize);
                        }
                    }
                }
                BfsNode::Card(k_idx) => {
                    cardinalities.push(k_idx);
                    if let Some(card) = ws.form.cardinalities.get(k_idx) {
                        clock.record(
                            clock::CounterFamily::Detection,
                            util::sat_u64(card.columns.len()),
                        );
                        for &s in &card.columns {
                            self.enqueue_col(s as usize);
                        }
                    }
                }
            }
        }
        self.queue.clear();
        cols.sort_unstable();
        rows.sort_unstable();
        indicators.sort_unstable();
        cardinalities.sort_unstable();
        Component {
            cols,
            rows,
            indicators,
            cardinalities,
        }
    }
}

/// Decomposes live unfixed columns and active constraints into disjoint connected blocks
/// in exact `O(N + M + nnz)` time and space.
#[must_use]
pub fn decompose(ws: &working::Working, clock: &mut clock::DetClock) -> Decomposition {
    let mut explorer = Explorer::new(ws);
    let mut components = Vec::new();
    for start_col in 0..ws.cols.boxes.len() {
        explorer.enqueue_col(start_col);
        if !explorer.queue.is_empty() {
            components.push(explorer.drain(clock));
        }
    }
    Decomposition { components }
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
    match partition(problem, coalesce_trivial, clock) {
        Ok(decomposition) => decomposition,
        Err(slice::Halt::Infeasible) => ProblemDecomposition::Infeasible,
        Err(slice::Halt::Bypassed) => ProblemDecomposition::Bypassed,
    }
}

fn partition(
    problem: &problem::Problem,
    coalesce_trivial: bool,
    clock: &mut clock::DetClock,
) -> Result<ProblemDecomposition, slice::Halt> {
    if !problem.families().is_empty() || problem.objectives().levels().count() == 0 {
        return Err(slice::Halt::Bypassed);
    }
    let Ok(mut ws) = working::Working::from_problem(problem, None, clock) else {
        return Err(slice::Halt::Bypassed);
    };
    let fixed = fixed_columns(&ws)?;
    let fixed_obj_offsets = fixed_objective_offsets(problem, &ws).ok_or(slice::Halt::Bypassed)?;

    let (boxes, opens) = (&ws.cols.boxes, &ws.cols.opens);
    for row in &mut ws.form.rows {
        slice::analyze_row(row, boxes, opens, clock)?;
    }
    let mut promoted_rows = Vec::new();
    for ind in &mut ws.form.indicators {
        promoted_rows.extend(slice::fold_indicator(ind, boxes, opens, clock)?);
    }
    for card in &mut ws.form.cardinalities {
        slice::fold_cardinality(card, boxes, opens)?;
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

    let decomp = decompose(&ws, clock);
    if decomp.components.is_empty() {
        return Ok(ProblemDecomposition::AllFixed {
            fixed,
            fixed_obj_offsets,
        });
    }

    let components = if coalesce_trivial {
        coalesce_trivial_components(decomp.components)
    } else {
        decomp.components
    };
    let num_slices = components.len();
    let mut slices = Vec::with_capacity(num_slices);
    for (comp_idx, comp) in components.iter().enumerate() {
        let slice = slice::build_problem_slice(
            problem,
            &ws,
            comp,
            comp_idx,
            num_slices,
            &fixed_obj_offsets,
        )
        .ok_or(slice::Halt::Bypassed)?;
        slices.push(slice);
    }

    Ok(ProblemDecomposition::Components {
        slices,
        fixed,
        fixed_obj_offsets,
    })
}

/// Collects every fixed column, halting on an empty box.
fn fixed_columns(ws: &working::Working) -> Result<Vec<FixedColumn>, slice::Halt> {
    let mut fixed = Vec::new();
    for (slot, b) in ws.cols.boxes.iter().enumerate() {
        let Some(open) = ws.cols.opens.get(slot) else {
            return Err(slice::Halt::Bypassed);
        };
        if !open.lower_open && !open.upper_open && b.lower() > b.upper() {
            return Err(slice::Halt::Infeasible);
        }
        let Ok(c_u32) = u32::try_from(slot) else {
            return Err(slice::Halt::Bypassed);
        };
        if let Some(val) = ws.fixed_value(c_u32) {
            fixed.push(FixedColumn {
                column: problem::column::Id::new(c_u32),
                value: val,
            });
        }
    }
    Ok(fixed)
}

/// Folds fixed columns into each objective level's constant offset; `None` on overflow.
fn fixed_objective_offsets(problem: &problem::Problem, ws: &working::Working) -> Option<Vec<i128>> {
    let mut fixed_obj_offsets = Vec::new();
    for (_, lvl) in problem.objectives().levels() {
        let mut total = lvl.offset();
        if let Some(obj) = problem.objectives().objective(lvl.objective()) {
            for &(col_id, coeff) in obj.terms() {
                if coeff == 0 {
                    continue;
                }
                let col = u32::try_from(col_id.slot()).ok()?;
                if let Some(val) = ws.fixed_value(col) {
                    total = total.checked_add(i128::from(coeff).checked_mul(i128::from(val))?)?;
                }
            }
        }
        fixed_obj_offsets.push(total);
    }
    Some(fixed_obj_offsets)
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
        assert_eq!(first.orig_cols.values(), [x0.into()]);
        assert_eq!(second.orig_cols.values(), [x1.into()]);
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
