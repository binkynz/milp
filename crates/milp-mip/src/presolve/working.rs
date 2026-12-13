//! Mutable exact `i128` working formulation for in-place presolve reductions.
//!
//! Stores columns, linear rows, native indicators, native cardinalities, objective
//! terms, bidirectional column/row incidence lists, exact global lock counts,
//! non-reduction protection masks, substitution formulas, and reduction logs.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, domain, problem, space};

use super::{math, record};
use crate::kernel;

/// Column/constraint reduction protection level derived from holds, lazy families, and levels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Guard {
    /// Column or row may be eliminated, substituted, tightened, or merged freely.
    #[default]
    Open,
    /// Value/slack preservation required: bounds may tighten, but elimination/merging is blocked.
    Protected,
}

/// Controls whether affine column substitution rejects protected or indicator-shadow rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpenGuardPolicy {
    /// Abort without mutating `Working` if any incident live row is protected or an indicator shadow.
    EnforceOpen,
    /// Rewrite all live incident rows regardless of protection or indicator-shadow status.
    IgnoreGuards,
}

/// Exact affine elimination formula `denom * column = rhs + sum c_j x_j` (`denom >= 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Formula {
    /// Eliminated original column slot.
    pub column: u32,
    /// Positive integer denominator (`1` for integer pivots, `1..=64` for continuous).
    pub denom: i64,
    /// Constant numerator term.
    pub rhs: i128,
    /// Surviving `(orig_col_slot, coeff)` formula terms.
    pub terms: Vec<(u32, i64)>,
}

/// Mutable working linear constraint stored in exact `i128` side format.
#[derive(Clone, Debug)]
pub struct WorkingRow {
    /// Non-zero `(col_slot, coeff)` terms sorted by `col_slot`.
    pub terms: Vec<(u32, i64)>,
    /// Optional lower limit (`a^T x >= lower`).
    pub lower: Option<i128>,
    /// Optional upper limit (`a^T x <= upper`).
    pub upper: Option<i128>,
    /// Active liveness flag.
    pub live: bool,
    /// Reduction protection flag.
    pub guard: Guard,
    /// Origin preserved for model emission.
    pub origin: problem::constraint::Origin,
    /// Original constraint ID (`None` for presolve-synthesized shadow/promoted rows).
    pub orig_id: Option<problem::constraint::Id>,
    /// Back-link to owning working indicator index if materialized as an LP Big-M shadow row.
    pub shadow_of_indicator: Option<usize>,
}

/// Mutable working native indicator constraint (`literal == active_on [=>|<=>|<=] row`).
#[derive(Clone, Debug)]
pub struct WorkingIndicator {
    /// Trigger binary column slot.
    pub literal: u32,
    /// Polarity activating the implied constraint.
    pub active_on: problem::constraint::ActiveOn,
    /// Logical implication direction (`If`, `OnlyIf`, `Iff`).
    pub mode: problem::constraint::IndicatorMode,
    /// Non-zero `(col_slot, coeff)` payload terms sorted by `col_slot`.
    pub terms: Vec<(u32, i64)>,
    /// Optional active payload lower bound.
    pub lower: Option<i128>,
    /// Optional active payload upper bound.
    pub upper: Option<i128>,
    /// Active liveness flag.
    pub live: bool,
    /// Origin preserved for model emission.
    pub origin: problem::constraint::Origin,
    /// Original constraint identifier if present in input problem.
    pub orig_id: Option<problem::constraint::Id>,
    /// Linked LP Big-M shadow row slot if materialized inside `rows`.
    pub shadow_row: Option<usize>,
}

/// Mutable working native cardinality constraint (`sum_{c in columns} x_c [<=|>=|==] rhs`).
#[derive(Clone, Debug)]
pub struct WorkingCardinality {
    /// Sorted unique participating binary column slots.
    pub columns: Vec<u32>,
    /// Cardinality sense (`AtMost`, `AtLeast`, `Equal`).
    pub sense: problem::constraint::CardinalitySense,
    /// Exact integer right-hand side after folding fixed-1 columns.
    pub rhs: u32,
    /// Active liveness flag.
    pub live: bool,
    /// Origin preserved for model emission.
    pub origin: problem::constraint::Origin,
    /// Original constraint identifier.
    pub orig_id: Option<problem::constraint::Id>,
}

/// Mutable sparse linear objective form matching original `ObjectiveId`.
#[derive(Clone, Debug, Default)]
pub struct WorkingObjective {
    /// Non-zero `(col_slot, coeff)` terms.
    pub terms: BTreeMap<u32, i128>,
    /// Additive exact constant accumulated when fixed or substituted columns are folded.
    pub constant: i128,
}

/// Result of tightening or fixing a column bound in [`Working`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundUpdate {
    /// Existing bounds were already at least as tight.
    Unchanged,
    /// Lower and/or upper bound narrowed cleanly.
    Updated,
    /// Tightening caused `lower > upper` or an integer/value violation.
    Infeasible,
}

/// Parallel box run merge descriptor `orig_merged -> rep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelMerge {
    /// Original column absorbed.
    pub absorbed: u32,
    /// Representative column holding run sum.
    pub rep: u32,
    /// Absorbed column's lower bound at merge time.
    pub absorbed_lower: i64,
    /// Absorbed column's upper bound at merge time.
    pub absorbed_upper: i64,
    /// Representative column's lower bound immediately prior to absorbing this column.
    pub rep_lower: i64,
}

/// Chronological variable-elimination step replayed in reverse order during postsolve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Transform {
    /// Affine elimination formula `denom * column = rhs + sum c_j x_j`.
    Substitute(Formula),
    /// Parallel column run merge splitting `absorbed` (`[absorbed_lower, absorbed_upper]`) out of `rep`.
    Merge(ParallelMerge),
}

/// Complete mutable presolve workspace over a canonical [`problem::Problem`].
pub struct Working {
    /// Reference column count of original problem.
    pub num_orig_cols: usize,
    /// Reference constraint count of original problem.
    pub num_orig_constraints: usize,
    /// Active column domain bounds.
    pub boxes: Vec<domain::Bounds>,
    /// Active column open-infinity descriptors.
    pub opens: Vec<math::Open>,
    /// Column integrality kinds.
    pub kinds: Vec<problem::column::Integrality>,
    /// True once a column has been fixed, substituted, merged, or dominated.
    pub eliminated: Vec<bool>,
    /// Column protection guards (e.g. non-eliminable holds/lazy/tie columns).
    pub col_guards: Vec<Guard>,
    /// Recomputed global constraint+objective lock counts across ALL active forms.
    pub locks: Vec<kernel::structure::LockCounts>,
    /// Column-to-linear-row incidence index (`Vec<usize>` row indices per column).
    pub row_inc: Vec<Vec<usize>>,
    /// Column-to-indicator-trigger incidence (`Vec<usize>` indicator indices).
    pub ind_lit_inc: Vec<Vec<usize>>,
    /// Column-to-indicator-payload incidence (`Vec<usize>` indicator indices).
    pub ind_pay_inc: Vec<Vec<usize>>,
    /// Column-to-cardinality incidence (`Vec<usize>` cardinality indices).
    pub card_inc: Vec<Vec<usize>>,
    /// Working linear constraints.
    pub rows: Vec<WorkingRow>,
    /// Working native indicator constraints.
    pub indicators: Vec<WorkingIndicator>,
    /// Working native cardinality constraints.
    pub cardinalities: Vec<WorkingCardinality>,
    /// Working objectives preserving exact multi-level objective shifts.
    pub objectives: Vec<WorkingObjective>,
    /// Columns appearing in pinned objective level rows or tie orders.
    pub level_cols: Vec<bool>,
    /// Exact elimination formulas pushed in elimination order (replayed LIFO).
    pub substitutions: Vec<Formula>,
    /// Parallel column merges in original slot coordinates.
    pub merges: Vec<ParallelMerge>,
    /// Combined chronological variable-elimination transforms (substitutions and merges).
    pub transforms: Vec<Transform>,
    /// Column fixing reason for eliminated fixed columns.
    pub col_fixings: Vec<Option<record::Fixing>>,
    /// Dominated fixed value assignment records `(col_slot, value)`.
    pub dominated: Vec<(u32, i64)>,
    /// Original constraint slot -> owning working row / ind / card mapping.
    pub orig_row_map: Vec<Option<usize>>,
    /// Chronological reduction log.
    pub records: Vec<record::Record>,
    /// Recorded exact contradiction if primal infeasibility occurred.
    pub contradiction: Option<record::Contradiction>,
    /// Accumulated summary counters.
    pub counts: record::Counts,
    /// Probe observations collected during switch/binary probing.
    pub probe_observations: Vec<record::ProbeObservation>,
    /// Dirty linear row indices awaiting activity/clean rescan.
    pub dirty_rows: Vec<usize>,
    /// Dirty linear row membership flags.
    pub row_in_queue: Vec<bool>,
    /// Dirty column indices whose bounds narrowed cleanly.
    pub dirty_cols: Vec<usize>,
    /// Dirty column membership flags.
    pub col_in_queue: Vec<bool>,
    /// True when binary bounds or structure changed since the previous clique rebuild.
    pub binary_dirty: bool,
    /// Incrementally maintained total live nonzeros across linear, indicator, and cardinality rows.
    pub live_nnz: usize,
    /// Rows that lost a side (or were retired) as implied by cliques of other rows.
    pub clique_weakened_rows: BTreeSet<usize>,
    /// Rows whose cliques justified such a reduction, so they must keep their sides.
    pub clique_backing_rows: BTreeSet<usize>,
}

impl Working {
    /// Initializes [`Working`] from `problem` and optional `hold_lowering` guard support.
    pub fn from_problem(
        problem: &problem::Problem,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        clock: &mut clock::DetClock,
    ) -> Result<Self, record::PresolveError> {
        let num_cols = problem.columns().len();
        let num_cons = problem.constraints().len();
        let mut boxes = Vec::with_capacity(num_cols);
        let mut opens = Vec::with_capacity(num_cols);
        let mut kinds = Vec::with_capacity(num_cols);
        let mut col_fixings = vec![None; num_cols];

        for (cid, col) in problem.columns().iter() {
            let slot = cid.slot();
            // Never clamp free column endpoints to steering bounds during presolve:
            // keep open infinities explicit via `Open` so activity spans and emitted
            // columns never lose unbounded rays or true solution domains.
            let is_free_lo = matches!(col.lower(), problem::column::Side::Free);
            let is_free_hi = matches!(col.upper(), problem::column::Side::Free);
            let b = col.bounds();
            boxes.push(b);
            opens.push(math::Open {
                lower_open: is_free_lo,
                upper_open: is_free_hi,
            });
            kinds.push(col.integrality());
            if !is_free_lo
                && !is_free_hi
                && b.is_fixed()
                && let Some(slot_f) = col_fixings.get_mut(slot)
            {
                *slot_f = Some(record::Fixing::FixedInitially);
            }
        }

        let mut col_guards = vec![Guard::Open; num_cols];
        let mut protected_cons = vec![false; num_cons];

        for fam in problem.families().iter() {
            for &c in fam.support().iter().chain(fam.owned().iter()) {
                if let Some(g) = col_guards.get_mut(c.slot()) {
                    *g = Guard::Protected;
                }
            }
        }
        if let Some(hold) = hold_lowering {
            let level_ids: Vec<_> = problem.objectives().levels().map(|(id, _)| id).collect();
            let iter_ids = if level_ids.is_empty() {
                vec![problem::objective::LevelId::new(0)]
            } else {
                level_ids
            };
            for level_id in iter_ids {
                let (cols, cons) = hold.support(level_id);
                for c in cols {
                    if let Some(g) = col_guards.get_mut(c.slot()) {
                        *g = Guard::Protected;
                    }
                }
                for con in cons {
                    if let Some(flag) = protected_cons.get_mut(con.slot()) {
                        *flag = true;
                    }
                }
            }
        }

        let mut level_cols = vec![false; num_cols];
        for (_, lvl) in problem.objectives().levels() {
            if let Some(con_id) = lvl.row()
                && let Some(flag) = protected_cons.get_mut(con_id.slot())
            {
                *flag = true;
            }
        }
        for entry in problem.tie().entries() {
            if let Some(flag) = level_cols.get_mut(entry.column().slot()) {
                *flag = true;
            }
        }

        let mut rows = Vec::new();
        let mut indicators = Vec::new();
        let mut cardinalities = Vec::new();
        let mut orig_row_map = vec![None; num_cons];
        let mut row_inc = vec![Vec::new(); num_cols];
        let mut ind_lit_inc = vec![Vec::new(); num_cols];
        let mut ind_pay_inc = vec![Vec::new(); num_cols];
        let mut card_inc = vec![Vec::new(); num_cols];
        let mut terms_seen = 0_usize;

        for (cid, con) in problem.constraints().iter() {
            let c_slot = cid.slot();
            let guard = if protected_cons.get(c_slot).copied().unwrap_or(false) {
                Guard::Protected
            } else {
                Guard::Open
            };
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(row) => {
                    terms_seen = terms_seen.saturating_add(row.terms().len());
                    let terms = canonicalize_terms(row.terms())?;
                    let (lo, hi) = row.range().bounds();
                    let r_idx = rows.len();
                    for &(slot, _) in &terms {
                        if let Some(list) = row_inc.get_mut(slot as usize) {
                            list.push(r_idx);
                        }
                    }
                    if let Some(m) = orig_row_map.get_mut(c_slot) {
                        *m = Some(r_idx);
                    }
                    rows.push(WorkingRow {
                        terms,
                        lower: lo.map(i128::from),
                        upper: hi.map(i128::from),
                        live: true,
                        guard,
                        origin: con.origin(),
                        orig_id: Some(cid),
                        shadow_of_indicator: None,
                    });
                }
                problem::constraint::ConstraintKind::Indicator(ind) => {
                    terms_seen = terms_seen.saturating_add(ind.terms().len().saturating_add(1));
                    let terms = canonicalize_terms(ind.terms())?;
                    let (lo, hi) = ind.range().bounds();
                    let lit_slot = u32::try_from(ind.literal().slot())
                        .map_err(|_| record::PresolveError::ArithmeticOverflow)?;
                    let i_idx = indicators.len();
                    if let Some(list) = ind_lit_inc.get_mut(lit_slot as usize) {
                        list.push(i_idx);
                    }
                    for &(slot, _) in &terms {
                        if let Some(list) = ind_pay_inc.get_mut(slot as usize) {
                            list.push(i_idx);
                        }
                    }
                    indicators.push(WorkingIndicator {
                        literal: lit_slot,
                        active_on: ind.active_on(),
                        mode: ind.mode(),
                        terms,
                        lower: lo.map(i128::from),
                        upper: hi.map(i128::from),
                        live: true,
                        origin: con.origin(),
                        orig_id: Some(cid),
                        shadow_row: None,
                    });
                }
                problem::constraint::ConstraintKind::Cardinality(card) => {
                    terms_seen = terms_seen.saturating_add(card.columns().len());
                    let mut cols: Vec<u32> = card
                        .columns()
                        .iter()
                        .filter_map(|c| u32::try_from(c.slot()).ok())
                        .collect();
                    cols.sort_unstable();
                    cols.dedup();
                    let k_idx = cardinalities.len();
                    for &slot in &cols {
                        if let Some(list) = card_inc.get_mut(slot as usize) {
                            list.push(k_idx);
                        }
                    }
                    cardinalities.push(WorkingCardinality {
                        columns: cols,
                        sense: card.sense(),
                        rhs: card.rhs(),
                        live: true,
                        origin: con.origin(),
                        orig_id: Some(cid),
                    });
                }
                _ => {}
            }
        }

        let mut objectives = Vec::with_capacity(problem.objectives().objectives().len());
        for obj in problem.objectives().objectives() {
            terms_seen = terms_seen.saturating_add(obj.terms().len());
            let mut terms = BTreeMap::new();
            for &(col, coeff) in obj.terms() {
                if coeff == 0 {
                    continue;
                }
                let Ok(slot) = u32::try_from(col.slot()) else {
                    return Err(record::PresolveError::ArithmeticOverflow);
                };
                let e = terms.entry(slot).or_insert(0_i128);
                *e = (*e)
                    .checked_add(i128::from(coeff))
                    .ok_or(record::PresolveError::ArithmeticOverflow)?;
            }
            terms.retain(|_, v| *v != 0);
            objectives.push(WorkingObjective { terms, constant: 0 });
        }

        let dirty_rows: Vec<usize> = (0..rows.len()).collect();
        let row_in_queue = vec![true; rows.len()];
        let dirty_cols: Vec<usize> = (0..num_cols).collect();
        let col_in_queue = vec![true; num_cols];

        // One op per column, per constraint, and per source term (linear, indicator,
        // cardinality, and objective) swept while building the working tables.
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(
                num_cols
                    .saturating_add(num_cons)
                    .saturating_add(terms_seen)
                    .max(1),
            )
            .unwrap_or(u64::MAX),
        );

        let mut live_nnz = 0_usize;
        for r in &rows {
            if r.live {
                live_nnz = live_nnz.saturating_add(r.terms.len());
            }
        }
        for i in &indicators {
            if i.live {
                live_nnz = live_nnz.saturating_add(i.terms.len().saturating_add(1));
            }
        }
        for c in &cardinalities {
            if c.live {
                live_nnz = live_nnz.saturating_add(c.columns.len());
            }
        }

        let mut ws = Self {
            num_orig_cols: num_cols,
            num_orig_constraints: num_cons,
            boxes,
            opens,
            kinds,
            eliminated: vec![false; num_cols],
            col_guards,
            locks: vec![kernel::structure::LockCounts::default(); num_cols],
            row_inc,
            ind_lit_inc,
            ind_pay_inc,
            card_inc,
            rows,
            indicators,
            cardinalities,
            objectives,
            level_cols,
            substitutions: Vec::new(),
            merges: Vec::new(),
            transforms: Vec::new(),
            col_fixings,
            dominated: Vec::new(),
            orig_row_map,
            records: Vec::new(),
            contradiction: None,
            counts: record::Counts::default(),
            probe_observations: Vec::new(),
            dirty_rows,
            row_in_queue,
            dirty_cols,
            col_in_queue,
            binary_dirty: true,
            live_nnz,
            clique_weakened_rows: BTreeSet::new(),
            clique_backing_rows: BTreeSet::new(),
        };
        ws.recompute_locks(problem, clock);

        Ok(ws)
    }

    /// Returns whether column `slot` is binary (`Integer`, bounded `[0, 1]`).
    #[must_use]
    pub fn is_binary(&self, slot: u32) -> bool {
        let idx = slot as usize;
        let (Some(&b), Some(&o), Some(&k)) = (
            self.boxes.get(idx),
            self.opens.get(idx),
            self.kinds.get(idx),
        ) else {
            return false;
        };

        matches!(k, problem::column::Integrality::Integer)
            && o.both_bounded()
            && b.lower() == 0
            && b.upper() == 1
    }

    /// Returns fixed integer value if column `slot` is currently finitely fixed.
    #[must_use]
    pub fn fixed_value(&self, slot: u32) -> Option<i64> {
        let idx = slot as usize;
        let (Some(&b), Some(&o)) = (self.boxes.get(idx), self.opens.get(idx)) else {
            return None;
        };
        if o.both_bounded() && b.is_fixed() {
            Some(b.lower())
        } else {
            None
        }
    }

    /// Returns total live linear + indicator + cardinality non-zeros in `O(1)`.
    #[must_use]
    pub const fn total_live_nnz(&self) -> usize {
        self.live_nnz
    }

    /// Recomputes live nonzeros from scratch (used by consistency assertions and tests).
    #[must_use]
    pub fn compute_live_nnz(&self) -> usize {
        let lin: usize = self
            .rows
            .iter()
            .filter(|r| r.live)
            .map(|r| r.terms.len())
            .sum();
        let ind: usize = self
            .indicators
            .iter()
            .filter(|i| i.live)
            .map(|i| i.terms.len().saturating_add(1))
            .sum();
        let card: usize = self
            .cardinalities
            .iter()
            .filter(|c| c.live)
            .map(|c| c.columns.len())
            .sum();

        lin.saturating_add(ind).saturating_add(card)
    }

    /// Counts uneliminated unfixed binary columns.
    #[must_use]
    pub fn count_unfixed_binaries(&self) -> usize {
        (0..self.boxes.len())
            .filter(|&idx| {
                !self.eliminated.get(idx).copied().unwrap_or(true)
                    && u32::try_from(idx).is_ok_and(|s| self.is_binary(s))
            })
            .count()
    }

    /// Enqueues row `r_idx` onto dirty queue if live and absent.
    pub fn mark_row_dirty(&mut self, r_idx: usize) {
        if r_idx >= self.row_in_queue.len() {
            self.row_in_queue.resize(r_idx.saturating_add(1), false);
        }
        if self.rows.get(r_idx).is_some_and(|r| r.live)
            && !self.row_in_queue.get(r_idx).copied().unwrap_or(true)
        {
            if let Some(f) = self.row_in_queue.get_mut(r_idx) {
                *f = true;
            }
            self.dirty_rows.push(r_idx);
        }
    }

    /// Enqueues all linear rows touching column `slot`.
    pub fn mark_col_rows_dirty(&mut self, slot: u32) {
        let idx = slot as usize;
        if idx >= self.col_in_queue.len() {
            self.col_in_queue.resize(idx.saturating_add(1), false);
        }
        if !self.col_in_queue.get(idx).copied().unwrap_or(true) {
            if let Some(f) = self.col_in_queue.get_mut(idx) {
                *f = true;
            }
            self.dirty_cols.push(idx);
        }
        let inc_rows = self.row_inc.get(idx).cloned().unwrap_or_default();
        for r_idx in inc_rows {
            self.mark_row_dirty(r_idx);
        }
    }

    /// Tightens one bound side (`Lower` or `Upper`) of column `slot` cleanly.
    pub fn tighten_bound(
        &mut self,
        slot: u32,
        side: domain::Side,
        val: i64,
        fixing: record::Fixing,
        witness: Option<problem::constraint::Id>,
    ) -> BoundUpdate {
        let idx = slot as usize;
        let (Some(&cur), Some(&open)) = (self.boxes.get(idx), self.opens.get(idx)) else {
            return BoundUpdate::Unchanged;
        };

        let next_lo = match side {
            domain::Side::Lower => {
                if !open.lower_open && val <= cur.lower() {
                    return BoundUpdate::Unchanged;
                }
                val
            }
            domain::Side::Upper => cur.lower(),
        };
        let next_hi = match side {
            domain::Side::Upper => {
                if !open.upper_open && val >= cur.upper() {
                    return BoundUpdate::Unchanged;
                }
                val
            }
            domain::Side::Lower => cur.upper(),
        };

        let next_lo_open = open.lower_open && !matches!(side, domain::Side::Lower);
        let next_hi_open = open.upper_open && !matches!(side, domain::Side::Upper);

        if !next_lo_open && !next_hi_open && next_lo > next_hi {
            self.record_contradiction(record::Contradiction::Column {
                column: problem::column::Id::new(slot),
                row: witness,
            });
            return BoundUpdate::Infeasible;
        }

        let Ok(new_bounds) = domain::Bounds::new(next_lo, next_hi) else {
            self.record_contradiction(record::Contradiction::Column {
                column: problem::column::Id::new(slot),
                row: witness,
            });
            return BoundUpdate::Infeasible;
        };

        if let Some(b) = self.boxes.get_mut(idx) {
            *b = new_bounds;
        }
        if let Some(o) = self.opens.get_mut(idx) {
            o.lower_open = next_lo_open;
            o.upper_open = next_hi_open;
        }

        self.counts.bounds_tightened = self.counts.bounds_tightened.saturating_add(1);
        if self
            .kinds
            .get(idx)
            .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
            && ((cur.lower() == 0 && cur.upper() == 1)
                || (!next_lo_open && !next_hi_open && next_lo >= 0 && next_hi <= 1))
        {
            self.binary_dirty = true;
        }
        if !next_lo_open && !next_hi_open && new_bounds.is_fixed() {
            if let Some(f) = self.col_fixings.get_mut(idx) {
                *f = Some(fixing);
            }
            self.records.push(record::Record::ColumnFixed {
                column: problem::column::Id::new(slot),
                value: new_bounds.lower(),
                fixing,
                witness,
            });
        } else {
            self.records.push(record::Record::BoundTightened {
                column: problem::column::Id::new(slot),
                lower: next_lo,
                upper: next_hi,
                fixing,
            });
        }
        self.mark_col_rows_dirty(slot);

        BoundUpdate::Updated
    }

    /// Fixes column `slot` cleanly to `value`.
    pub fn fix_column(
        &mut self,
        slot: u32,
        value: i64,
        fixing: record::Fixing,
        witness: Option<problem::constraint::Id>,
    ) -> BoundUpdate {
        let mut status = BoundUpdate::Unchanged;
        match self.tighten_bound(slot, domain::Side::Lower, value, fixing, witness) {
            BoundUpdate::Infeasible => return BoundUpdate::Infeasible,
            BoundUpdate::Updated => status = BoundUpdate::Updated,
            BoundUpdate::Unchanged => {}
        }
        match self.tighten_bound(slot, domain::Side::Upper, value, fixing, witness) {
            BoundUpdate::Infeasible => return BoundUpdate::Infeasible,
            BoundUpdate::Updated => status = BoundUpdate::Updated,
            BoundUpdate::Unchanged => {}
        }

        status
    }

    /// Appends a synthesized or promoted linear row and registers all column incidences.
    pub fn push_linear_row(&mut self, row: WorkingRow) -> usize {
        let r_idx = self.rows.len();
        if row.live {
            self.live_nnz = self.live_nnz.saturating_add(row.terms.len());
        }
        for &(slot, _) in &row.terms {
            if let Some(list) = self.row_inc.get_mut(slot as usize)
                && list.last().copied() != Some(r_idx)
            {
                list.push(r_idx);
            }
        }
        self.rows.push(row);
        self.mark_row_dirty(r_idx);

        r_idx
    }

    /// Updates row `r_idx` terms in place while keeping `row_inc` sorted and `live_nnz` exact.
    fn update_row_terms_and_inc(&mut self, r_idx: usize, new_terms: Vec<(u32, i64)>) {
        let Some((was_live, old_terms)) = self
            .rows
            .get_mut(r_idx)
            .map(|r| (r.live, std::mem::replace(&mut r.terms, new_terms)))
        else {
            return;
        };
        let new_len = self.rows.get(r_idx).map_or(0, |r| r.terms.len());
        if was_live {
            self.live_nnz = self
                .live_nnz
                .saturating_sub(old_terms.len())
                .saturating_add(new_len);
        }

        // Prune stale `r_idx` from dropped columns and insert into newly added columns in sorted order.
        let mut oi = 0_usize;
        let mut ni = 0_usize;
        let new_slice = self
            .rows
            .get(r_idx)
            .map(|r| r.terms.as_slice())
            .unwrap_or(&[]);
        while oi < old_terms.len() || ni < new_slice.len() {
            match (old_terms.get(oi), new_slice.get(ni)) {
                (Some(&(os, _)), Some(&(ns, _))) => match os.cmp(&ns) {
                    std::cmp::Ordering::Less => {
                        if let Some(list) = self.row_inc.get_mut(os as usize)
                            && let Ok(pos) = list.binary_search(&r_idx)
                        {
                            list.remove(pos);
                        }
                        oi = oi.saturating_add(1);
                    }
                    std::cmp::Ordering::Greater => {
                        if let Some(list) = self.row_inc.get_mut(ns as usize)
                            && let Err(pos) = list.binary_search(&r_idx)
                        {
                            list.insert(pos, r_idx);
                        }
                        ni = ni.saturating_add(1);
                    }
                    std::cmp::Ordering::Equal => {
                        oi = oi.saturating_add(1);
                        ni = ni.saturating_add(1);
                    }
                },
                (Some(&(os, _)), None) => {
                    if let Some(list) = self.row_inc.get_mut(os as usize)
                        && let Ok(pos) = list.binary_search(&r_idx)
                    {
                        list.remove(pos);
                    }
                    oi = oi.saturating_add(1);
                }
                (None, Some(&(ns, _))) => {
                    if let Some(list) = self.row_inc.get_mut(ns as usize)
                        && let Err(pos) = list.binary_search(&r_idx)
                    {
                        list.insert(pos, r_idx);
                    }
                    ni = ni.saturating_add(1);
                }
                (None, None) => break,
            }
        }
    }

    /// Replaces linear row terms in place while updating sorted incidence links and `live_nnz`.
    pub fn replace_row_terms(&mut self, r_idx: usize, new_terms: Vec<(u32, i64)>) {
        self.update_row_terms_and_inc(r_idx, new_terms);
        self.mark_row_dirty(r_idx);
    }

    /// Retires linear row `r_idx` cleanly and updates `live_nnz`.
    pub fn retire_row(&mut self, r_idx: usize) -> bool {
        let Some(row) = self.rows.get_mut(r_idx) else {
            return false;
        };
        if !row.live {
            return false;
        }
        row.live = false;
        self.live_nnz = self.live_nnz.saturating_sub(row.terms.len());
        true
    }

    /// Revives a retired linear row `r_idx` cleanly and restores `live_nnz`.
    pub fn revive_row(&mut self, r_idx: usize) -> bool {
        let Some(row) = self.rows.get_mut(r_idx) else {
            return false;
        };
        if row.live {
            return false;
        }
        row.live = true;
        self.live_nnz = self.live_nnz.saturating_add(row.terms.len());
        true
    }

    /// Removes `col_slot` from all live linear rows on its incidence list.
    pub fn remove_column_from_rows(&mut self, col_slot: u32) {
        let inc = self
            .row_inc
            .get(col_slot as usize)
            .cloned()
            .unwrap_or_default();
        for r_idx in inc {
            if let Some(next_terms) = self.rows.get(r_idx).filter(|r| r.live).map(|row| {
                row.terms
                    .iter()
                    .copied()
                    .filter(|&(s, _)| s != col_slot)
                    .collect::<Vec<_>>()
            }) {
                self.replace_row_terms(r_idx, next_terms);
            }
        }
    }

    /// Substitutes `target_col = at_zero + delta * rep_col` across all live incident linear rows.
    ///
    /// Under [`OpenGuardPolicy::EnforceOpen`], protected or indicator-shadow rows abort cleanly
    /// without mutating `self`.
    pub fn substitute_affine_column_in_rows(
        &mut self,
        target_col: u32,
        rep_col: u32,
        at_zero: i64,
        delta: i64,
        guard_policy: OpenGuardPolicy,
        clock: &mut clock::DetClock,
    ) -> bool {
        let Ok(t_idx) = usize::try_from(target_col) else {
            return false;
        };
        let inc_rows = self.row_inc.get(t_idx).cloned().unwrap_or_default();
        let mut pending_rewrites = Vec::new();
        for r_idx in inc_rows {
            let Some(row) = self.rows.get(r_idx) else {
                continue;
            };
            if !row.live {
                continue;
            }
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            if matches!(guard_policy, OpenGuardPolicy::EnforceOpen)
                && (row.guard == Guard::Protected || row.shadow_of_indicator.is_some())
            {
                return false;
            }
            let Some(&(_, a_piv)) = row.terms.iter().find(|&&(s, _)| s == target_col) else {
                continue;
            };
            let a_piv_i = i128::from(a_piv);
            let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
            for &(s, c) in &row.terms {
                if s != target_col {
                    acc.insert(s, i128::from(c));
                }
            }
            if delta != 0 {
                let Some(rep_add) = i128::from(delta).checked_mul(a_piv_i) else {
                    return false;
                };
                let entry = acc.entry(rep_col).or_insert(0);
                let Some(next_rep_coeff) = entry.checked_add(rep_add) else {
                    return false;
                };
                *entry = next_rep_coeff;
            }
            let mut new_terms = Vec::with_capacity(acc.len());
            for (s, val) in acc {
                if val == 0 {
                    continue;
                }
                let Ok(c64) = i64::try_from(val) else {
                    return false;
                };
                if !domain::Coefficient::admits(i128::from(c64)) {
                    return false;
                }
                new_terms.push((s, c64));
            }
            let Some(shift) = i128::from(at_zero).checked_mul(a_piv_i) else {
                return false;
            };
            let new_lo = match row.lower {
                Some(l) => {
                    let Some(nl) = l.checked_sub(shift) else {
                        return false;
                    };
                    if !math::side_fits(nl) {
                        return false;
                    }
                    Some(nl)
                }
                None => None,
            };
            let new_hi = match row.upper {
                Some(u) => {
                    let Some(nu) = u.checked_sub(shift) else {
                        return false;
                    };
                    if !math::side_fits(nu) {
                        return false;
                    }
                    Some(nu)
                }
                None => None,
            };
            pending_rewrites.push((r_idx, new_terms, new_lo, new_hi));
        }

        for (r_idx, new_terms, new_lo, new_hi) in pending_rewrites {
            if let Some(row_mut) = self.rows.get_mut(r_idx) {
                row_mut.lower = new_lo;
                row_mut.upper = new_hi;
            }
            self.replace_row_terms(r_idx, new_terms);
        }

        true
    }

    /// Retires native indicator `i_idx` cleanly and updates `live_nnz`.
    pub fn retire_indicator(&mut self, i_idx: usize) -> bool {
        let Some(ind) = self.indicators.get_mut(i_idx) else {
            return false;
        };
        if !ind.live {
            return false;
        }
        ind.live = false;
        self.live_nnz = self
            .live_nnz
            .saturating_sub(ind.terms.len().saturating_add(1));
        true
    }

    /// Replaces native indicator `i_idx` payload terms while updating `live_nnz`.
    pub fn replace_indicator_terms(&mut self, i_idx: usize, new_terms: Vec<(u32, i64)>) {
        let Some(ind) = self.indicators.get_mut(i_idx) else {
            return;
        };
        let old_len = ind.terms.len();
        let new_len = new_terms.len();
        ind.terms = new_terms;
        if ind.live {
            self.live_nnz = self
                .live_nnz
                .saturating_sub(old_len)
                .saturating_add(new_len);
        }
    }

    /// Retires native cardinality `k_idx` cleanly and updates `live_nnz`.
    pub fn retire_cardinality(&mut self, k_idx: usize) -> bool {
        let Some(card) = self.cardinalities.get_mut(k_idx) else {
            return false;
        };
        if !card.live {
            return false;
        }
        card.live = false;
        self.live_nnz = self.live_nnz.saturating_sub(card.columns.len());
        true
    }

    /// Replaces native cardinality `k_idx` columns while updating `live_nnz`.
    pub fn replace_cardinality_columns(&mut self, k_idx: usize, new_cols: Vec<u32>) {
        let Some(card) = self.cardinalities.get_mut(k_idx) else {
            return;
        };
        let old_len = card.columns.len();
        let new_len = new_cols.len();
        card.columns = new_cols;
        if card.live {
            self.live_nnz = self
                .live_nnz
                .saturating_sub(old_len)
                .saturating_add(new_len);
        }
    }

    /// Records the first primal contradiction if none is recorded yet.
    pub fn record_contradiction(&mut self, c: record::Contradiction) {
        if self.contradiction.is_none() {
            self.contradiction = Some(c);
        }
    }

    /// Returns current global `(down, up)` lock counts for column `slot`.
    #[must_use]
    pub fn lock_counts(&self, slot: u32) -> kernel::structure::LockCounts {
        self.locks.get(slot as usize).copied().unwrap_or_default()
    }

    /// Recomputes global constraint + objective + lazy lock counts across ALL active
    /// constraints (`rows`, `indicators`, `cardinalities`) simultaneously!
    pub fn recompute_locks(&mut self, problem: &problem::Problem, clock: &mut clock::DetClock) {
        let n = self.boxes.len();
        // Every live term below adds one or two lock increments; price them with the
        // per-row and per-column sweeps at the presolve `len / 4` term rate.
        let live_terms = self
            .rows
            .iter()
            .filter(|row| row.live)
            .map(|row| row.terms.len())
            .chain(
                self.indicators
                    .iter()
                    .filter(|ind| ind.live)
                    .map(|ind| ind.terms.len().saturating_add(1)),
            )
            .chain(
                self.cardinalities
                    .iter()
                    .filter(|card| card.live)
                    .map(|card| card.columns.len()),
            )
            .fold(0_usize, usize::saturating_add);
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(
                self.rows
                    .len()
                    .saturating_add(self.indicators.len())
                    .saturating_add(self.cardinalities.len())
                    .saturating_add(n)
                    .saturating_add(live_terms)
                    .div_ceil(4)
                    .max(1),
            )
            .unwrap_or(1),
        );
        let mut down = vec![0_u32; n];
        let mut up = vec![0_u32; n];

        for row in &self.rows {
            if !row.live {
                continue;
            }
            for &(slot, a) in &row.terms {
                let idx = slot as usize;
                if row.upper.is_some() {
                    if a > 0 {
                        if let Some(u) = up.get_mut(idx) {
                            *u = u.saturating_add(1);
                        }
                    } else if a < 0
                        && let Some(d) = down.get_mut(idx)
                    {
                        *d = d.saturating_add(1);
                    }
                }
                if row.lower.is_some() {
                    if a > 0 {
                        if let Some(d) = down.get_mut(idx) {
                            *d = d.saturating_add(1);
                        }
                    } else if a < 0
                        && let Some(u) = up.get_mut(idx)
                    {
                        *u = u.saturating_add(1);
                    }
                }
            }
        }

        // Native indicators lock BOTH their trigger literal AND their payload variables!
        for ind in &self.indicators {
            if !ind.live {
                continue;
            }
            let lit = ind.literal as usize;
            if ind.mode.includes_if() {
                match ind.active_on {
                    problem::constraint::ActiveOn::One => {
                        if let Some(u) = up.get_mut(lit) {
                            *u = u.saturating_add(1);
                        }
                    }
                    problem::constraint::ActiveOn::Zero => {
                        if let Some(d) = down.get_mut(lit) {
                            *d = d.saturating_add(1);
                        }
                    }
                }
                for &(slot, a) in &ind.terms {
                    let idx = slot as usize;
                    if ind.upper.is_some() {
                        if a > 0 {
                            if let Some(u) = up.get_mut(idx) {
                                *u = u.saturating_add(1);
                            }
                        } else if a < 0
                            && let Some(d) = down.get_mut(idx)
                        {
                            *d = d.saturating_add(1);
                        }
                    }
                    if ind.lower.is_some() {
                        if a > 0 {
                            if let Some(d) = down.get_mut(idx) {
                                *d = d.saturating_add(1);
                            }
                        } else if a < 0
                            && let Some(u) = up.get_mut(idx)
                        {
                            *u = u.saturating_add(1);
                        }
                    }
                }
            }
            if ind.mode.includes_only_if() {
                // Converse: violating active_on forbids payload -> reverses literal & payload locks!
                match ind.active_on {
                    problem::constraint::ActiveOn::One => {
                        if let Some(d) = down.get_mut(lit) {
                            *d = d.saturating_add(1);
                        }
                    }
                    problem::constraint::ActiveOn::Zero => {
                        if let Some(u) = up.get_mut(lit) {
                            *u = u.saturating_add(1);
                        }
                    }
                }
                for &(slot, a) in &ind.terms {
                    let idx = slot as usize;
                    if ind.upper.is_some() {
                        if a > 0 {
                            if let Some(d) = down.get_mut(idx) {
                                *d = d.saturating_add(1);
                            }
                        } else if a < 0
                            && let Some(u) = up.get_mut(idx)
                        {
                            *u = u.saturating_add(1);
                        }
                    }
                    if ind.lower.is_some() {
                        if a > 0 {
                            if let Some(u) = up.get_mut(idx) {
                                *u = u.saturating_add(1);
                            }
                        } else if a < 0
                            && let Some(d) = down.get_mut(idx)
                        {
                            *d = d.saturating_add(1);
                        }
                    }
                }
            }
        }

        for card in &self.cardinalities {
            if !card.live {
                continue;
            }
            for &slot in &card.columns {
                let idx = slot as usize;
                match card.sense {
                    problem::constraint::CardinalitySense::AtMost => {
                        if let Some(u) = up.get_mut(idx) {
                            *u = u.saturating_add(1);
                        }
                    }
                    problem::constraint::CardinalitySense::AtLeast => {
                        if let Some(d) = down.get_mut(idx) {
                            *d = d.saturating_add(1);
                        }
                    }
                    problem::constraint::CardinalitySense::Equal => {
                        if let Some(u) = up.get_mut(idx) {
                            *u = u.saturating_add(1);
                        }
                        if let Some(d) = down.get_mut(idx) {
                            *d = d.saturating_add(1);
                        }
                    }
                }
            }
        }

        for fam in problem.families().iter() {
            for &col in fam.support().iter().chain(fam.owned().iter()) {
                let (l_down, l_up) = fam
                    .locks(col)
                    .map_or((1_u32, 1_u32), |l| (l.down(), l.up()));
                let idx = col.slot();
                if let Some(d) = down.get_mut(idx) {
                    *d = d.saturating_add(l_down);
                }
                if let Some(u) = up.get_mut(idx) {
                    *u = u.saturating_add(l_up);
                }
            }
        }

        self.locks = down
            .into_iter()
            .zip(up)
            .map(|(d, u)| kernel::structure::LockCounts { down: d, up: u })
            .collect();
    }

    /// Computes exact `(sign_profile, all_zero)` across objectives for column `slot`.
    #[must_use]
    pub fn column_cost_sign(&self, slot: u32) -> (bool, bool, bool) {
        let mut all_zero = true;
        let mut all_nonneg = true;
        let mut all_nonpos = true;
        for obj in &self.objectives {
            let c = obj.terms.get(&slot).copied().unwrap_or(0);
            if c != 0 {
                all_zero = false;
                if c < 0 {
                    all_nonneg = false;
                }
                if c > 0 {
                    all_nonpos = false;
                }
            }
        }

        (all_zero, all_nonneg, all_nonpos)
    }

    /// Rebuilds dirty incidence clean terms `(slot, coeff)` dropping zeros & duplicates.
    pub fn fold_linear_row_in_place(&mut self, r_idx: usize) -> Option<BoundUpdate> {
        let row = self.rows.get(r_idx)?;
        if !row.live {
            return None;
        }
        let mut fixed_sum = 0_i128;
        let mut kept = Vec::with_capacity(row.terms.len());
        let mut changed = false;

        for &(slot, coeff) in &row.terms {
            if coeff == 0 {
                changed = true;
                continue;
            }
            if let Some(val) = self.fixed_value(slot) {
                fixed_sum =
                    fixed_sum.checked_add(i128::from(coeff).checked_mul(i128::from(val))?)?;
                changed = true;
            } else {
                kept.push((slot, coeff));
            }
        }

        if !changed {
            return Some(BoundUpdate::Unchanged);
        }
        let row = self.rows.get_mut(r_idx)?;
        let next_lo = match row.lower {
            Some(lo) => {
                let nl = lo.checked_sub(fixed_sum)?;
                if !math::side_fits(nl) {
                    return None;
                }
                Some(nl)
            }
            None => None,
        };
        let next_hi = match row.upper {
            Some(hi) => {
                let nh = hi.checked_sub(fixed_sum)?;
                if !math::side_fits(nh) {
                    return None;
                }
                Some(nh)
            }
            None => None,
        };
        row.lower = next_lo;
        row.upper = next_hi;
        self.update_row_terms_and_inc(r_idx, kept);

        Some(BoundUpdate::Updated)
    }
}

/// Combines duplicate columns in `terms` in exact `i128`, drops zeros, and sorts by slot.
pub fn canonicalize_terms(
    terms: &[(problem::column::Id, i64)],
) -> Result<Vec<(u32, i64)>, record::PresolveError> {
    // Linear pass for the common already-canonical input (strictly increasing slots):
    // with no repeated slot there is nothing to merge, so dropping zero coefficients and
    // checking each coefficient yields exactly the ordered-merge result below.
    // A coefficient rejection is deferred until the input is known to be sorted, since a
    // repeated slot further on could cancel it in the merge path.
    let mut out = Vec::with_capacity(terms.len());
    let mut prev_slot: Option<u32> = None;
    let mut strictly_sorted = true;
    let mut rejected = false;
    for &(col, coeff) in terms {
        let Ok(slot) = u32::try_from(col.slot()) else {
            strictly_sorted = false;
            break;
        };
        if prev_slot.is_some_and(|prev| slot <= prev) {
            strictly_sorted = false;
            break;
        }
        prev_slot = Some(slot);
        if coeff == 0 {
            continue;
        }
        if !domain::Coefficient::admits(i128::from(coeff)) {
            rejected = true;
        }
        out.push((slot, coeff));
    }
    if strictly_sorted {
        if rejected {
            return Err(record::PresolveError::ArithmeticOverflow);
        }
        return Ok(out);
    }

    let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Ok(slot) = u32::try_from(col.slot()) else {
            return Err(record::PresolveError::ArithmeticOverflow);
        };
        let e = acc.entry(slot).or_insert(0_i128);
        *e = (*e)
            .checked_add(i128::from(coeff))
            .ok_or(record::PresolveError::ArithmeticOverflow)?;
    }

    out.clear();
    for (slot, val) in acc {
        if val == 0 {
            continue;
        }
        let exact = i64::try_from(val).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
        if !domain::Coefficient::admits(i128::from(exact)) {
            return Err(record::PresolveError::ArithmeticOverflow);
        }
        out.push((slot, exact));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use milp_core::problem;

    use super::super::working;

    fn id(slot: u32) -> problem::column::Id {
        problem::column::Id::new(slot)
    }

    #[test]
    fn canonicalize_sorted_fast_path_matches_merge_path() {
        // Sorted input takes the linear pass; the same multiset shuffled takes the merge.
        for len in [1_u32, 2, 3, 17, 64] {
            let sorted: Vec<_> = (0..len)
                .map(|s| (id(s * 2), i64::from(s % 5) - 2))
                .collect();
            let mut shuffled = sorted.clone();
            shuffled.reverse();
            let fast = working::canonicalize_terms(&sorted);
            let merged = working::canonicalize_terms(&shuffled);
            assert_eq!(fast, merged);
            let out = fast.unwrap_or_default();
            assert!(out.iter().all(|&(_, c)| c != 0));
            assert!(out.windows(2).all(|w| matches!(w, [a, b] if a.0 < b.0)));
        }
        // Duplicates fall back to the merge and cancel exactly.
        let dup = [(id(3), 4_i64), (id(1), 2), (id(3), -4)];
        assert_eq!(working::canonicalize_terms(&dup), Ok(vec![(1, 2)]));
    }
}
