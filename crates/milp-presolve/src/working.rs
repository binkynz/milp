//! Working exact presolve state decomposed into matrix, columns, guards, and journal.

pub(crate) mod canonical;
pub(crate) mod objective;
pub(crate) mod probe;
pub(crate) mod rewrite;
pub(crate) mod row;
pub(crate) mod strengthen;
pub(crate) mod substitute;

use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::model::{column, problem};
use milp_core::space::hold;

use crate::outcome;
use crate::postsolve::map;
use crate::protected;
use crate::record;

/// Sparse row matrix, column adjacency lists, objectives, and substitution history.
#[derive(Clone, Debug)]
pub(crate) struct Matrix {
    pub(crate) rows: Vec<row::Row>,
    pub(crate) by_column: Vec<Vec<(u32, i64)>>,
    pub(crate) objectives: Vec<objective::Objective>,
    pub(crate) substitutions: Vec<map::Substitution>,
}

/// Column domain state, integrality, cost flags, and constraint locks.
#[derive(Clone, Debug)]
pub(crate) struct Columns {
    pub(crate) boxes: Vec<domain::Bounds>,
    pub(crate) opens: Vec<row::Open>,
    pub(crate) kinds: Vec<column::Integrality>,
    pub(crate) costs: Vec<objective::Cost>,
    pub(crate) substituted: Vec<Option<usize>>,
    pub(crate) implied_integral: Vec<bool>,
    pub(crate) locks: Vec<row::Locks>,
}

/// Model-derived protection guards and objective-level metadata.
#[derive(Clone, Debug)]
pub(crate) struct Guards {
    pub(crate) protected: protected::Protected,
    pub(crate) objective_levels: Vec<Vec<usize>>,
    pub(crate) level_offsets: Vec<i128>,
    pub(crate) steered: Vec<bool>,
}

/// Deterministic reduction journal, parallel merge runs, work counter, and contradiction state.
#[derive(Clone, Debug)]
pub(crate) struct Journal {
    pub(crate) records: Vec<record::Record>,
    pub(crate) runs: Vec<(u32, Vec<(column::Id, i64, Option<(u32, i64)>)>)>,
    pub(crate) merged_into: Vec<Option<(u32, i64)>>,
    pub(crate) joined_rows: Vec<Option<u32>>,
    pub(crate) fixed_reasons: Vec<Option<record::Fixing>>,
    pub(crate) rewritten: Vec<u32>,
    pub(crate) dirty_rows: BTreeSet<u32>,
    pub(crate) work: u64,
    pub(crate) contradiction: Option<outcome::Contradiction>,
}

/// Mutable exact integer presolve state decomposed into four orthogonal sub-structs.
#[derive(Clone, Debug)]
pub(crate) struct Working {
    pub(crate) matrix: Matrix,
    pub(crate) columns: Columns,
    pub(crate) guards: Guards,
    pub(crate) journal: Journal,
}

impl Working {
    pub(crate) fn from_problem(
        problem: &problem::MipProblem,
        lowering: &impl hold::HoldLowering,
    ) -> Self {
        let protected_map = protected::Protected::of(problem, lowering);
        let num_cols = problem.columns().len();
        let num_rows = problem.rows().len();

        let mut boxes = Vec::with_capacity(num_cols);
        let mut opens = Vec::with_capacity(num_cols);
        let mut kinds = Vec::with_capacity(num_cols);
        let mut steered = Vec::with_capacity(num_cols);
        for (_, listed) in problem.columns().iter() {
            boxes.push(listed.domain_bounds());
            let open = row::Open::from_column(listed);
            steered.push(open.is_lower_open() || open.is_upper_open());
            opens.push(open);
            kinds.push(listed.integrality());
        }

        let mut rows = Vec::with_capacity(num_rows);
        let mut by_column = vec![Vec::new(); num_cols];
        for (row_id, listed) in problem.rows().iter() {
            let guard = match protected_map.row(row_id.slot()) {
                protected::Guard::Open => row::Guard::Open,
                protected::Guard::Kept | protected::Guard::Aside | protected::Guard::Ranked => {
                    row::Guard::Protected
                }
            };
            let w_row = row::Row::from_model(listed, guard);
            for &(col_slot, coeff) in w_row.terms() {
                if let Ok(idx) = usize::try_from(col_slot)
                    && let Some(bucket) = by_column.get_mut(idx)
                {
                    bucket.push((row_id.get(), coeff));
                }
            }
            rows.push(w_row);
        }

        let (obj_guards, objective_levels, level_offsets) = objective::objective_metadata(problem);
        let objectives: Vec<objective::Objective> = problem
            .objectives()
            .objectives()
            .iter()
            .enumerate()
            .map(|(idx, listed)| {
                let guard = obj_guards
                    .get(idx)
                    .copied()
                    .unwrap_or(objective::ObjectiveGuard::Pinned);
                objective::Objective::from_model(listed, guard)
            })
            .collect();
        let costs = objective::column_costs(num_cols, &objectives);

        let dirty_rows: BTreeSet<u32> = (0..rows.len())
            .filter_map(|idx| u32::try_from(idx).ok())
            .collect();

        let mut working = Self {
            matrix: Matrix {
                rows,
                by_column,
                objectives,
                substitutions: Vec::new(),
            },
            columns: Columns {
                boxes,
                opens,
                kinds,
                costs,
                substituted: vec![None; num_cols],
                implied_integral: vec![false; num_cols],
                locks: vec![row::Locks::default(); num_cols],
            },
            guards: Guards {
                protected: protected_map,
                objective_levels,
                level_offsets,
                steered,
            },
            journal: Journal {
                records: Vec::new(),
                runs: Vec::new(),
                merged_into: vec![None; num_cols],
                joined_rows: vec![None; num_rows],
                fixed_reasons: vec![None; num_cols],
                rewritten: Vec::new(),
                dirty_rows,
                work: 0,
                contradiction: None,
            },
        };
        working.recompute_locks();

        working
    }

    pub(crate) fn charge(&mut self, work: u64) {
        self.journal.work = self.journal.work.saturating_add(work);
    }

    pub(crate) fn is_substituted(&self, col_slot: u32) -> bool {
        usize::try_from(col_slot)
            .ok()
            .and_then(|idx| self.columns.substituted.get(idx))
            .is_some_and(Option::is_some)
    }

    pub(crate) fn is_merged(&self, col_slot: u32) -> bool {
        usize::try_from(col_slot)
            .ok()
            .and_then(|idx| self.journal.merged_into.get(idx))
            .is_some_and(Option::is_some)
    }

    pub(crate) fn is_merged_head(&self, col_slot: u32) -> bool {
        self.journal.runs.iter().any(|&(h, _)| h == col_slot)
    }

    pub(crate) fn is_eliminated(&self, col_slot: u32) -> bool {
        self.is_substituted(col_slot) || self.is_merged(col_slot)
    }

    pub(crate) fn live_column_degree(&self, col_slot: u32) -> usize {
        let Ok(idx) = usize::try_from(col_slot) else {
            return 0;
        };
        let Some(inc) = self.matrix.by_column.get(idx) else {
            return 0;
        };
        inc.iter()
            .filter(|&&(row_slot, coeff)| {
                coeff != 0
                    && usize::try_from(row_slot)
                        .ok()
                        .and_then(|r| self.matrix.rows.get(r))
                        .is_some_and(|listed| listed.liveness() == row::Liveness::Live)
            })
            .count()
    }

    pub(crate) fn column_view(&self) -> row::ColumnView<'_> {
        row::ColumnView::new(
            &self.columns.boxes,
            &self.columns.opens,
            &self.columns.kinds,
        )
    }

    pub(crate) fn recompute_locks(&mut self) {
        self.columns.locks.fill(row::Locks::default());
        for listed in &self.matrix.rows {
            if listed.liveness() != row::Liveness::Live {
                continue;
            }
            let has_lo = listed.lower().is_some();
            let has_hi = listed.upper().is_some();
            for &(col_slot, coeff) in listed.terms() {
                if let Ok(idx) = usize::try_from(col_slot)
                    && let Some(lock) = self.columns.locks.get_mut(idx)
                {
                    lock.add_term(coeff, has_lo, has_hi);
                }
            }
        }
        self.charge(u64::try_from(self.columns.locks.len()).unwrap_or(u64::MAX));
    }

    pub(crate) fn record_contradiction(&mut self, contradiction: outcome::Contradiction) {
        if self.journal.contradiction.is_none() {
            self.journal.contradiction = Some(contradiction);
        }
    }

    pub(crate) fn mark_column_dirty(&mut self, col_slot: u32) {
        if let Ok(idx) = usize::try_from(col_slot)
            && let Some(inc) = self.matrix.by_column.get(idx)
        {
            for &(row_slot, _) in inc {
                self.journal.dirty_rows.insert(row_slot);
            }
        }
    }
}
