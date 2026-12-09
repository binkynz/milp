//! Working exact presolve state decomposed into matrix, columns, guards, and journal.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.

pub(crate) mod canonical;
pub(crate) mod objective;
pub(crate) mod probe;
pub(crate) mod rewrite;
pub(crate) mod row;
pub(crate) mod strengthen;
pub(crate) mod substitute;

use milp_core::domain;
use milp_core::model::{column, problem};
use milp_core::space::hold;

use crate::outcome;
use crate::postsolve::map;
use crate::protected;
use crate::record;

/// Live/removed working entry for an indicator constraint `literal == 1 => forced <= 0` backed
/// by linear constraint `row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WorkingIndicator {
    pub(crate) literal: u32,
    pub(crate) forced: u32,
    pub(crate) row: u32,
    pub(crate) liveness: row::Liveness,
}

/// Sparse row matrix, column adjacency lists, objectives, indicators, and substitution history.
#[derive(Clone, Debug)]
pub(crate) struct Matrix {
    pub(crate) rows: Vec<row::Row>,
    pub(crate) by_column: Vec<Vec<(u32, i64)>>,
    pub(crate) objectives: Vec<objective::Objective>,
    pub(crate) indicators: Vec<WorkingIndicator>,
    indicator_col_counts: Vec<u32>,
    pub(crate) substitutions: Vec<map::Substitution>,
}

/// Whether a column was upgraded to integer by defining-equality implied-integrality analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImpliedStatus {
    Original,
    Implied,
}

/// Whether a column began with at least one unbounded side subject to free-side steering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SteeringStatus {
    Bounded,
    Steered,
}

/// Canonical parallel column merge group tracked inside [`MergeLog`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MergeRun {
    pub(crate) head: u32,
    pub(crate) members: Vec<map::RunMember>,
}

/// Cold per-column substitution index, implied-integrality flag, and constraint lock state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ColumnMeta {
    pub(crate) substituted: Option<usize>,
    pub(crate) implied_integral: ImpliedStatus,
    pub(crate) locks: row::Locks,
}

impl Default for ColumnMeta {
    fn default() -> Self {
        Self {
            substituted: None,
            implied_integral: ImpliedStatus::Original,
            locks: row::Locks::default(),
        }
    }
}

/// Column domain state, integrality, objective cost flags, and cold column metadata.
#[derive(Clone, Debug)]
pub(crate) struct Columns {
    pub(crate) boxes: Vec<domain::Bounds>,
    pub(crate) opens: Vec<row::Open>,
    pub(crate) kinds: Vec<column::Integrality>,
    pub(crate) costs: Vec<objective::LexCostProfile>,
    pub(crate) meta: Vec<ColumnMeta>,
}

/// Read-only view over live presolve rows and column bounds passed to screening passes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Primal<'a> {
    pub(crate) working: &'a Working,
}

impl<'a> Primal<'a> {
    pub(crate) const fn new(working: &'a Working) -> Self {
        Self { working }
    }

    pub(crate) fn rows(&self) -> &[row::Row] {
        &self.working.matrix.rows
    }

    pub(crate) fn boxes(&self) -> &[domain::Bounds] {
        &self.working.columns.boxes
    }

    pub(crate) fn opens(&self) -> &[row::Open] {
        &self.working.columns.opens
    }
}

/// Model-derived protection guards and objective-level metadata.
#[derive(Clone, Debug)]
pub(crate) struct Guards {
    pub(crate) protected: protected::Protected,
    pub(crate) objective_levels: Vec<Vec<usize>>,
    pub(crate) level_offsets: Vec<i128>,
    pub(crate) level_order: Vec<objective::LevelOrder>,
    pub(crate) steered: Vec<SteeringStatus>,
}

/// Recorded postsolve log entries, accumulated deterministic work, and any contradiction.
#[derive(Clone, Debug)]
pub(crate) struct RecordLog {
    pub(crate) records: Vec<record::Record>,
    pub(crate) work: u64,
    pub(crate) contradiction: Option<outcome::Contradiction>,
}

/// Parallel column/row merge tracking and column fixing attributions.
#[derive(Clone, Debug)]
pub(crate) struct MergeLog {
    pub(crate) runs: Vec<MergeRun>,
    head_flags: Vec<bool>,
    pub(crate) merged_into: Vec<Option<(u32, i64)>>,
    pub(crate) joined_rows: Vec<Option<u32>>,
    pub(crate) fixed_reasons: Vec<Option<record::Fixing>>,
}

impl MergeLog {
    pub(crate) fn push_run(&mut self, run: MergeRun) {
        if let Ok(idx) = usize::try_from(run.head)
            && let Some(flag) = self.head_flags.get_mut(idx)
        {
            *flag = true;
        }
        self.runs.push(run);
    }

    pub(crate) fn remove_run_by_head(&mut self, head_slot: u32) -> Option<Vec<map::RunMember>> {
        let pos = self.runs.iter().position(|r| r.head == head_slot)?;
        if let Ok(idx) = usize::try_from(head_slot)
            && let Some(flag) = self.head_flags.get_mut(idx)
        {
            *flag = false;
        }

        Some(self.runs.remove(pos).members)
    }

    pub(crate) fn append_members_unsorted(
        &mut self,
        head_slot: u32,
        added_members: &[map::RunMember],
    ) -> bool {
        let Some(run) = self.runs.iter_mut().find(|r| r.head == head_slot) else {
            return false;
        };
        run.members.extend_from_slice(added_members);

        true
    }

    pub(crate) fn sort_run_members(&mut self, head_slot: u32) {
        if let Some(run) = self.runs.iter_mut().find(|r| r.head == head_slot) {
            run.members
                .sort_by_key(|m| (m.tie.map(|(coord, _)| coord), m.column));
        }
    }
}

/// Whether binary-variable domains or binary-row structure changed since the last clique or
/// implication graph extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BinaryDirty {
    Clean,
    Dirty,
}

/// Pending dirty rows, dirty columns, and rewritten row queue for incremental fixpoint cleanups.
#[derive(Clone, Debug)]
pub(crate) struct DirtyQueue {
    pub(crate) rewritten: Vec<u32>,
    row_bits: Vec<u64>,
    row_queue: Vec<u32>,
    col_bits: Vec<u64>,
    col_queue: Vec<u32>,
    fixed_obj_queue: Vec<u32>,
    pub(crate) binary_dirty: BinaryDirty,
}

impl DirtyQueue {
    pub(crate) fn new(num_rows: usize, num_cols: usize) -> Self {
        let row_words = num_rows.div_ceil(64);
        let col_words = num_cols.div_ceil(64);
        let mut queue = Self {
            rewritten: Vec::new(),
            row_bits: vec![0; row_words],
            row_queue: Vec::with_capacity(num_rows),
            col_bits: vec![0; col_words],
            col_queue: Vec::with_capacity(num_cols),
            fixed_obj_queue: Vec::new(),
            binary_dirty: BinaryDirty::Dirty,
        };
        for idx in 0..num_rows {
            if let Ok(slot) = u32::try_from(idx) {
                queue.push_row(slot);
            }
        }
        for idx in 0..num_cols {
            if let Ok(slot) = u32::try_from(idx) {
                queue.push_col(slot);
            }
        }

        queue
    }

    pub(crate) fn push_row(&mut self, row_slot: u32) {
        let Ok(idx) = usize::try_from(row_slot) else {
            return;
        };
        let word = idx / 64;
        let mask = 1_u64 << (idx % 64);
        if word >= self.row_bits.len() {
            self.row_bits.resize(word.saturating_add(1), 0);
        }
        if let Some(w) = self.row_bits.get_mut(word)
            && (*w & mask) == 0
        {
            *w |= mask;
            self.row_queue.push(row_slot);
        }
    }

    pub(crate) fn push_col(&mut self, col_slot: u32) {
        let Ok(idx) = usize::try_from(col_slot) else {
            return;
        };
        let word = idx / 64;
        let mask = 1_u64 << (idx % 64);
        if word >= self.col_bits.len() {
            self.col_bits.resize(word.saturating_add(1), 0);
        }
        if let Some(w) = self.col_bits.get_mut(word)
            && (*w & mask) == 0
        {
            *w |= mask;
            self.col_queue.push(col_slot);
        }
    }

    pub(crate) fn push_rewritten(&mut self, row_slot: u32) {
        self.rewritten.push(row_slot);
        self.push_row(row_slot);
    }

    pub(crate) fn push_fixed_for_obj(&mut self, col_slot: u32) {
        self.fixed_obj_queue.push(col_slot);
    }

    pub(crate) fn fixed_for_obj(&self) -> &[u32] {
        &self.fixed_obj_queue
    }

    pub(crate) fn is_rows_empty(&self) -> bool {
        self.row_queue.is_empty()
    }

    pub(crate) fn take_rows_sorted(&mut self) -> Vec<u32> {
        let mut rows = std::mem::take(&mut self.row_queue);
        for &r in &rows {
            if let Ok(idx) = usize::try_from(r)
                && let Some(w) = self.row_bits.get_mut(idx / 64)
            {
                *w &= !(1_u64 << (idx % 64));
            }
        }
        rows.sort_unstable();

        rows
    }

    pub(crate) fn take_cols_sorted(&mut self) -> Vec<u32> {
        let mut cols = std::mem::take(&mut self.col_queue);
        for &c in &cols {
            if let Ok(idx) = usize::try_from(c)
                && let Some(w) = self.col_bits.get_mut(idx / 64)
            {
                *w &= !(1_u64 << (idx % 64));
            }
        }
        cols.sort_unstable();

        cols
    }
}

/// Deterministic reduction journal decomposed into log, merge attributions, and dirty queue.
#[derive(Clone, Debug)]
pub(crate) struct Journal {
    pub(crate) log: RecordLog,
    pub(crate) merges: MergeLog,
    pub(crate) dirty: DirtyQueue,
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
        Self::from_problem_with_kept(problem, lowering, &[])
    }

    pub(crate) fn from_problem_with_kept(
        problem: &problem::MipProblem,
        lowering: &impl hold::HoldLowering,
        kept_columns: &[column::Id],
    ) -> Self {
        let protected_map =
            protected::Protected::with_kept_columns(problem, lowering, kept_columns);
        let num_cols = problem.columns().len();
        let num_rows = problem.rows().len();

        let mut boxes = Vec::with_capacity(num_cols);
        let mut opens = Vec::with_capacity(num_cols);
        let mut kinds = Vec::with_capacity(num_cols);
        let mut steered = Vec::with_capacity(num_cols);
        for (_, listed) in problem.columns().iter() {
            boxes.push(listed.domain_bounds());
            let open = row::Open::from_column(listed);
            steered.push(if open.is_lower_open() || open.is_upper_open() {
                SteeringStatus::Steered
            } else {
                SteeringStatus::Bounded
            });
            opens.push(open);
            kinds.push(listed.integrality());
        }

        let mut rows = Vec::with_capacity(num_rows);
        let mut by_column = vec![Vec::new(); num_cols];
        for (row_id, listed) in problem.rows().iter() {
            let guard = match protected_map.row(row_id.slot()) {
                protected::Guard::Open => row::Guard::Open,
                protected::Guard::Kept | protected::Guard::Ranked => row::Guard::Protected,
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
        let indicators = build_indicators_from_problem(problem);
        let mut indicator_col_counts = vec![0_u32; num_cols];
        for &ind in &indicators {
            add_indicator_counts(&mut indicator_col_counts, ind);
        }

        let meta = objective::objective_metadata(problem);
        let objectives: Vec<objective::Objective> = problem
            .objectives()
            .objectives()
            .iter()
            .enumerate()
            .map(|(idx, listed)| {
                let guard = meta
                    .guards
                    .get(idx)
                    .copied()
                    .unwrap_or(objective::ObjectiveGuard::Pinned);
                objective::Objective::from_model(listed, guard)
            })
            .collect();
        let costs = objective::column_costs(num_cols, &objectives);

        let mut dirty = DirtyQueue::new(rows.len(), num_cols);
        for (idx, ((&b, &o), &cost)) in boxes.iter().zip(&opens).zip(&costs).enumerate() {
            if !cost.is_zero()
                && o.both_bounded()
                && b.is_fixed()
                && let Ok(slot) = u32::try_from(idx)
            {
                dirty.push_fixed_for_obj(slot);
            }
        }

        let mut working = Self {
            matrix: Matrix {
                rows,
                by_column,
                objectives,
                indicators,
                indicator_col_counts,
                substitutions: Vec::new(),
            },
            columns: Columns {
                boxes,
                opens,
                kinds,
                costs,
                meta: vec![ColumnMeta::default(); num_cols],
            },
            guards: Guards {
                protected: protected_map,
                objective_levels: meta.objective_levels,
                level_offsets: meta.level_offsets,
                level_order: meta.level_order,
                steered,
            },
            journal: Journal {
                log: RecordLog {
                    records: Vec::new(),
                    work: 0,
                    contradiction: None,
                },
                merges: MergeLog {
                    runs: Vec::new(),
                    head_flags: vec![false; num_cols],
                    merged_into: vec![None; num_cols],
                    joined_rows: vec![None; num_rows],
                    fixed_reasons: vec![None; num_cols],
                },
                dirty,
            },
        };
        working.recompute_locks();

        working
    }

    pub(crate) fn charge(&mut self, work: u64) {
        self.journal.log.work = self.journal.log.work.saturating_add(work);
    }

    pub(crate) fn is_substituted(&self, col_slot: u32) -> bool {
        usize::try_from(col_slot)
            .ok()
            .and_then(|idx| self.columns.meta.get(idx))
            .is_some_and(|meta| meta.substituted.is_some())
    }

    pub(crate) fn is_merged(&self, col_slot: u32) -> bool {
        usize::try_from(col_slot)
            .ok()
            .and_then(|idx| self.journal.merges.merged_into.get(idx))
            .is_some_and(Option::is_some)
    }

    pub(crate) fn is_merged_head(&self, col_slot: u32) -> bool {
        usize::try_from(col_slot)
            .ok()
            .and_then(|idx| self.journal.merges.head_flags.get(idx))
            .copied()
            .unwrap_or(false)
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
        for meta in &mut self.columns.meta {
            meta.locks = row::Locks::default();
        }
        for listed in &self.matrix.rows {
            if listed.liveness() != row::Liveness::Live {
                continue;
            }
            let has_lo = row::SideBound::from_present(listed.lower().is_some());
            let has_hi = row::SideBound::from_present(listed.upper().is_some());
            for &(col_slot, coeff) in listed.terms() {
                if let Ok(idx) = usize::try_from(col_slot)
                    && let Some(meta) = self.columns.meta.get_mut(idx)
                {
                    meta.locks.add_term(coeff, has_lo, has_hi);
                }
            }
        }
        // Maintain conservative locks for every live indicator: the trigger binary gets both up and
        // down locks while it can bind, and the payload column keeps an upward fallback lock if
        // its linear term is absent.
        for ind in &self.matrix.indicators {
            if ind.liveness != row::Liveness::Live {
                continue;
            }
            if let Ok(idx) = usize::try_from(ind.literal)
                && let Some(meta) = self.columns.meta.get_mut(idx)
            {
                meta.locks
                    .add_term(1, row::SideBound::Present, row::SideBound::Present);
            }
            let r_row = usize::try_from(ind.row)
                .ok()
                .and_then(|idx| self.matrix.rows.get(idx))
                .filter(|listed| listed.liveness() == row::Liveness::Live);
            let row_has_forced = r_row.is_some_and(|listed| {
                listed
                    .terms()
                    .iter()
                    .any(|&(c, a)| c == ind.forced && a != 0)
            });
            if !row_has_forced
                && let Ok(idx) = usize::try_from(ind.forced)
                && let Some(meta) = self.columns.meta.get_mut(idx)
            {
                meta.locks
                    .add_term(1, row::SideBound::Absent, row::SideBound::Present);
            }
        }
        self.charge(u64::try_from(self.columns.meta.len()).unwrap_or(u64::MAX));
    }

    pub(crate) fn has_live_indicator_column(&self, col_slot: u32) -> bool {
        usize::try_from(col_slot)
            .ok()
            .and_then(|idx| self.matrix.indicator_col_counts.get(idx))
            .copied()
            .unwrap_or(0)
            > 0
    }

    pub(crate) fn retire_indicators_for_row(&mut self, row_slot: u32) {
        retire_indicators_for_row_with_counts(
            &mut self.matrix.indicators,
            &mut self.matrix.indicator_col_counts,
            row_slot,
        );
    }

    pub(crate) fn retire_indicators_for_column(&mut self, col_slot: u32) {
        retire_indicators_for_column_with_counts(
            &mut self.matrix.indicators,
            &mut self.matrix.indicator_col_counts,
            col_slot,
        );
    }

    pub(crate) fn sync_indicators_for_row(&mut self, row_slot: u32) {
        sync_indicators_for_row_with_counts(
            &mut self.matrix.indicators,
            &mut self.matrix.indicator_col_counts,
            &self.matrix.rows,
            row_slot,
        );
    }

    pub(crate) fn record_contradiction(&mut self, contradiction: outcome::Contradiction) {
        if self.journal.log.contradiction.is_none() {
            self.journal.log.contradiction = Some(contradiction);
        }
    }

    pub(crate) fn mark_column_dirty(&mut self, col_slot: u32) {
        self.journal.dirty.push_col(col_slot);
        if let Ok(idx) = usize::try_from(col_slot) {
            if self
                .columns
                .kinds
                .get(idx)
                .is_some_and(|&k| k == column::Integrality::Integer)
            {
                self.journal.dirty.binary_dirty = BinaryDirty::Dirty;
            }
            if let Some(inc) = self.matrix.by_column.get(idx) {
                for &(row_slot, _) in inc {
                    self.journal.dirty.push_row(row_slot);
                }
            }
        }
    }

    pub(crate) fn row_has_binary_term(&self, row_slot: u32) -> bool {
        let Ok(r_idx) = usize::try_from(row_slot) else {
            return false;
        };
        let Some(listed) = self.matrix.rows.get(r_idx) else {
            return false;
        };
        listed.terms().iter().any(|&(col_slot, a)| {
            a != 0
                && usize::try_from(col_slot).ok().is_some_and(|ci| {
                    strengthen::RowMath::is_unit_span_integer(
                        ci,
                        &self.columns.boxes,
                        &self.columns.opens,
                        &self.columns.kinds,
                    )
                })
        })
    }
}

pub(crate) fn build_indicators_from_problem(
    problem: &problem::MipProblem,
) -> Vec<WorkingIndicator> {
    problem
        .indicators()
        .records()
        .iter()
        .map(|ind| WorkingIndicator {
            literal: ind.literal().get(),
            forced: ind.forced().get(),
            row: ind.row().get(),
            liveness: row::Liveness::Live,
        })
        .collect()
}

fn add_indicator_counts(counts: &mut [u32], ind: WorkingIndicator) {
    if ind.liveness != row::Liveness::Live {
        return;
    }
    if let Ok(lit_idx) = usize::try_from(ind.literal)
        && let Some(c) = counts.get_mut(lit_idx)
    {
        *c = c.saturating_add(1);
    }
    if let Ok(forced_idx) = usize::try_from(ind.forced)
        && let Some(c) = counts.get_mut(forced_idx)
    {
        *c = c.saturating_add(1);
    }
}

fn sub_indicator_counts(counts: &mut [u32], ind: WorkingIndicator) {
    if let Ok(lit_idx) = usize::try_from(ind.literal)
        && let Some(c) = counts.get_mut(lit_idx)
    {
        *c = c.saturating_sub(1);
    }
    if let Ok(forced_idx) = usize::try_from(ind.forced)
        && let Some(c) = counts.get_mut(forced_idx)
    {
        *c = c.saturating_sub(1);
    }
}

fn retire_indicators_for_row_with_counts(
    indicators: &mut [WorkingIndicator],
    counts: &mut [u32],
    row_slot: u32,
) {
    for ind in indicators {
        if ind.row == row_slot && ind.liveness == row::Liveness::Live {
            ind.liveness = row::Liveness::Removed;
            sub_indicator_counts(counts, *ind);
        }
    }
}

fn retire_indicators_for_column_with_counts(
    indicators: &mut [WorkingIndicator],
    counts: &mut [u32],
    col_slot: u32,
) {
    for ind in indicators {
        if ind.liveness == row::Liveness::Live
            && (ind.literal == col_slot || ind.forced == col_slot)
        {
            ind.liveness = row::Liveness::Removed;
            sub_indicator_counts(counts, *ind);
        }
    }
}

fn sync_indicators_for_row_with_counts(
    indicators: &mut [WorkingIndicator],
    counts: &mut [u32],
    rows: &[row::Row],
    row_slot: u32,
) {
    if indicators.is_empty() {
        return;
    }
    let Ok(r_idx) = usize::try_from(row_slot) else {
        return;
    };
    let Some(listed) = rows.get(r_idx) else {
        return;
    };
    let is_live_row = listed.liveness() == row::Liveness::Live;
    let is_at_most = listed.lower().is_none() && listed.upper().is_some();
    for ind in indicators {
        if ind.row != row_slot || ind.liveness != row::Liveness::Live {
            continue;
        }
        let has_both = listed
            .terms()
            .iter()
            .any(|&(c, a)| c == ind.literal && a != 0)
            && listed
                .terms()
                .iter()
                .any(|&(c, a)| c == ind.forced && a != 0);
        if !is_live_row || !is_at_most || !has_both {
            ind.liveness = row::Liveness::Removed;
            sub_indicator_counts(counts, *ind);
        }
    }
}

pub(crate) fn retire_indicators_for_row_in(indicators: &mut [WorkingIndicator], row_slot: u32) {
    for ind in indicators {
        if ind.row == row_slot {
            ind.liveness = row::Liveness::Removed;
        }
    }
}

pub(crate) fn retire_indicators_for_column_in(indicators: &mut [WorkingIndicator], col_slot: u32) {
    for ind in indicators {
        if ind.literal == col_slot || ind.forced == col_slot {
            ind.liveness = row::Liveness::Removed;
        }
    }
}

pub(crate) fn sync_indicators_for_row_in(
    indicators: &mut [WorkingIndicator],
    rows: &[row::Row],
    row_slot: u32,
) {
    if indicators.is_empty() {
        return;
    }
    let Ok(r_idx) = usize::try_from(row_slot) else {
        return;
    };
    let Some(listed) = rows.get(r_idx) else {
        return;
    };
    let is_live_row = listed.liveness() == row::Liveness::Live;
    let is_at_most = listed.lower().is_none() && listed.upper().is_some();
    for ind in indicators {
        if ind.row != row_slot || ind.liveness != row::Liveness::Live {
            continue;
        }
        let has_both = listed
            .terms()
            .iter()
            .any(|&(c, a)| c == ind.literal && a != 0)
            && listed
                .terms()
                .iter()
                .any(|&(c, a)| c == ind.forced && a != 0);
        if !is_live_row || !is_at_most || !has_both {
            ind.liveness = row::Liveness::Removed;
        }
    }
}
