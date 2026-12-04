//! Two-watched-literal clause propagation.
//!
//! # References
//!
//! - Lintao Zhang, Conor F. Madigan, Matthew H. Moskewicz, Sharad Malik (2001). Efficient conflict driven learning in a Boolean satisfiability solver. In Proc. ICCAD 2001, IEEE, pp. 279-285.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

pub(crate) mod literal {
    //! Bound-literal conflict clauses for MIP.
    //!
    //! # References
    //!
    //! - Lintao Zhang, Conor F. Madigan, Matthew H. Moskewicz, Sharad Malik (2001). Efficient conflict driven learning in a Boolean satisfiability solver. In Proc. ICCAD 2001, IEEE, pp. 279-285.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    use milp_core::lp::{change, column, trail};
    use milp_simplex::{bound, column as engine_column};

    // One exact bound literal on an integer column: `x_c >= value` (`Lower`) or `x_c <= value`
    // (`Upper`). Every literal's exact negation on integer columns shifts by one.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct Literal {
        column: column::Id,
        side: bound::Side,
        value: i64,
    }

    impl Literal {
        pub(crate) const fn new(column: column::Id, side: bound::Side, value: i64) -> Literal {
            Literal {
                column,
                side,
                value,
            }
        }

        pub(crate) const fn column(self) -> column::Id {
            self.column
        }

        pub(crate) const fn side(self) -> bound::Side {
            self.side
        }

        pub(crate) const fn value(self) -> i64 {
            self.value
        }

        // Exact integer negation: `x >= v` negates to `x <= v - 1`, and `x <= v` to `x >= v + 1`.
        // Returns `None` if shifting by one overflows `i64`.
        pub(crate) fn negated(self) -> Option<Literal> {
            match self.side {
                bound::Side::Lower => self
                    .value
                    .checked_sub(1)
                    .map(|value| Literal::new(self.column, bound::Side::Upper, value)),
                bound::Side::Upper => self
                    .value
                    .checked_add(1)
                    .map(|value| Literal::new(self.column, bound::Side::Lower, value)),
            }
        }

        // Evaluates this literal against `bounds = (lower, upper)` with `steering`: a steered free
        // side is treated as unbounded and never satisfies or falsifies a finite bound literal.
        pub(crate) fn evaluate(
            self,
            bounds: (i64, i64),
            steering: engine_column::Steering,
        ) -> State {
            match self.side {
                bound::Side::Lower => {
                    if !steering.lower && bounds.0 >= self.value {
                        State::Satisfied
                    } else if !steering.upper && bounds.1 < self.value {
                        State::Falsified
                    } else {
                        State::Open
                    }
                }
                bound::Side::Upper => {
                    if !steering.upper && bounds.1 <= self.value {
                        State::Satisfied
                    } else if !steering.lower && bounds.0 > self.value {
                        State::Falsified
                    } else {
                        State::Open
                    }
                }
            }
        }

        pub(crate) fn to_change(self) -> change::Change {
            change::Change::new(self.column, self.side, self.value)
        }
    }

    impl Ord for Literal {
        fn cmp(&self, other: &Self) -> Ordering {
            (self.column, side_rank(self.side), self.value).cmp(&(
                other.column,
                side_rank(other.side),
                other.value,
            ))
        }
    }

    impl PartialOrd for Literal {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    // Truth value of a bound literal over a column box, respecting steered free sides.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum State {
        Satisfied,
        Falsified,
        Open,
    }

    // Where a learned bound clause holds within the running level's tree.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Scope {
        // Holds at every feasible point of the problem under the level's held limits.
        Global,
        // Holds at every feasible point of the running level within its cutoff.
        Level,
    }

    impl Scope {
        pub(crate) const fn join(self, other: Scope) -> Scope {
            match (self, other) {
                (Scope::Global, Scope::Global) => Scope::Global,
                _ => Scope::Level,
            }
        }
    }

    // Normalizes a disjunction: merges same-(column, side) literals by keeping the weaker (more
    // general) bound (`min` for `Lower`, `max` for `Upper`), sorts canonically, and returns `None`
    // if the disjunction is a tautology over integers (`x >= lo v x <= hi` with `lo <= hi + 1`).
    pub(crate) fn normalize_disjunction(literals: Vec<Literal>) -> Option<Vec<Literal>> {
        let mut merged: BTreeMap<SideKey, i64> = BTreeMap::new();
        for lit in literals {
            merged
                .entry(SideKey::new(lit.column(), lit.side()))
                .and_modify(|existing| match lit.side() {
                    bound::Side::Lower => *existing = (*existing).min(lit.value()),
                    bound::Side::Upper => *existing = (*existing).max(lit.value()),
                })
                .or_insert(lit.value());
        }

        // Check for tautological pairs on the same column.
        let mut result = Vec::with_capacity(merged.len());
        for (&key, &value) in &merged {
            if key.side == bound::Side::Lower
                && let Some(&upper) = merged.get(&SideKey::new(key.column, bound::Side::Upper))
                && i128::from(value) <= i128::from(upper) + 1
            {
                return None;
            }
            result.push(Literal::new(key.column, key.side, value));
        }

        Some(result)
    }

    pub(crate) fn eval_on_trail(trail: &trail::Trail, lit: Literal) -> Option<State> {
        let cur = trail.current(lit.column())?;
        let steered: trail::Steered = trail.steered(lit.column());
        let steering = steered.steering(cur);

        Some(lit.evaluate(cur, steering))
    }

    // Ensures a unit bound literal can be applied to `NodeLp::tighten` without violating the engine's
    // magnitude limit or crossing a steered free opposite side.
    pub(crate) fn safe_to_tighten(trail: &trail::Trail, lit: Literal) -> bool {
        let limit = i128::from(engine_column::Bounds::LIMIT);
        if i128::from(lit.value()).abs() > limit {
            return false;
        }
        let Some(cur) = trail.current(lit.column()) else {
            return false;
        };
        if !trail.free() {
            return match lit.side() {
                bound::Side::Lower => lit.value() > cur.0,
                bound::Side::Upper => lit.value() < cur.1,
            };
        }

        let steering = trail.steered(lit.column()).steering(cur);
        match lit.side() {
            bound::Side::Lower => {
                if steering.upper && lit.value() > cur.1 {
                    return false;
                }
                lit.value() > cur.0
            }
            bound::Side::Upper => {
                if steering.lower && lit.value() < cur.0 {
                    return false;
                }
                lit.value() < cur.1
            }
        }
    }

    // Ordered `(column, side)` map key since `milp_simplex::bound::Side` does not derive `Ord`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct SideKey {
        pub(crate) column: column::Id,
        pub(crate) side: bound::Side,
    }

    impl SideKey {
        pub(crate) const fn new(column: column::Id, side: bound::Side) -> SideKey {
            SideKey { column, side }
        }
    }

    impl Ord for SideKey {
        fn cmp(&self, other: &Self) -> Ordering {
            (self.column, side_rank(self.side)).cmp(&(other.column, side_rank(other.side)))
        }
    }

    impl PartialOrd for SideKey {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    const fn side_rank(side: bound::Side) -> u8 {
        match side {
            bound::Side::Lower => 0,
            bound::Side::Upper => 1,
        }
    }
}
pub(crate) mod propagate {
    //! Two-watched-literal clause propagation.
    //!
    //! # References
    //!
    //! - Lintao Zhang, Conor F. Madigan, Matthew H. Moskewicz, Sharad Malik (2001). Efficient conflict driven learning in a Boolean satisfiability solver. In Proc. ICCAD 2001, IEEE, pp. 279-285.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::collections::VecDeque;

    use milp_core::invariant;
    use milp_core::lp::{self, change, column, trail};

    use crate::conflict::clause::literal;

    // Outcome of running watched-literal propagation to fixpoint at a node.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Propagation {
        Tightened {
            changes: Vec<change::Change>,
            touched: u64,
        },
        Conflict {
            clause_id: trail::ClauseRef,
            touched: u64,
        },
    }

    impl super::ClauseStore {
        // Runs unit and two-watched-literal propagation to fixpoint over `lp`'s current trail,
        // stopping once `touched` reaches `sweep_cap`. Every unit tightening is applied to `lp` with
        // `Reason::Clause(clause_id)` at `depth`.
        pub(crate) fn propagate(
            &mut self,
            lp: &mut lp::NodeLp,
            depth: u32,
            sweep_cap: u64,
        ) -> Result<Propagation, invariant::Error> {
            if self.is_empty() || sweep_cap == 0 {
                return Ok(Propagation::Tightened {
                    changes: Vec::new(),
                    touched: 0,
                });
            }

            let mut queue: VecDeque<column::Id> = VecDeque::new();
            let result = self.propagate_inner(lp, depth, sweep_cap, &mut queue);
            while let Some(col) = queue.pop_front() {
                if let Some(entry) = self.index.columns.get_mut(col.slot()) {
                    entry.queued = false;
                }
            }
            debug_assert!(
                self.index.columns.iter().all(|entry| !entry.queued),
                "reusable queued flags must all be cleared on every exit"
            );

            result
        }

        fn propagate_inner(
            &mut self,
            lp: &mut lp::NodeLp,
            depth: u32,
            sweep_cap: u64,
            queue: &mut VecDeque<column::Id>,
        ) -> Result<Propagation, invariant::Error> {
            let mut touched = 0_u64;
            let mut changes = Vec::new();

            // 1. Unit clauses always apply at every node of the level.
            let unit_count = self.table.units.len();
            for idx in 0..unit_count {
                if touched >= sweep_cap {
                    break;
                }
                let Some(&slot) = self.table.units.get(idx) else {
                    continue;
                };
                let Some((clause_id, lit)) = self
                    .table
                    .slots
                    .get(slot as usize)
                    .and_then(Option::as_ref)
                    .and_then(|clause| clause.literals.first().copied().map(|l| (clause.id, l)))
                else {
                    continue;
                };
                touched = touched.saturating_add(1);
                let Some(state) = literal::eval_on_trail(lp.trail(), lit) else {
                    continue;
                };
                match state {
                    literal::State::Satisfied => {}
                    literal::State::Falsified => {
                        self.stats.conflicts = self.stats.conflicts.saturating_add(1);
                        #[cfg(any(test, feature = "testing"))]
                        super::Recorder::record_conflict();
                        return Ok(Propagation::Conflict { clause_id, touched });
                    }
                    literal::State::Open => {
                        if !literal::safe_to_tighten(lp.trail(), lit) {
                            continue;
                        }
                        let change = lit.to_change();
                        match lp.tighten(&[change], trail::Reason::Clause(clause_id), depth)? {
                            lp::Arrival::Empty => {
                                self.stats.conflicts = self.stats.conflicts.saturating_add(1);
                                #[cfg(any(test, feature = "testing"))]
                                super::Recorder::record_conflict();
                                return Ok(Propagation::Conflict { clause_id, touched });
                            }
                            lp::Arrival::Ready => {
                                self.stats.propagations = self.stats.propagations.saturating_add(1);
                                #[cfg(any(test, feature = "testing"))]
                                super::Recorder::record_propagation();
                                changes.push(change);
                                self.enqueue_column(lit.column(), queue);
                            }
                        }
                    }
                }
            }

            // 2. Seed queue with every watched column narrowed past the base on the current trail.
            // Because no literal in any stored clause is falsified by `trail.base()`, any clause that
            // is unit or conflicting here must watch at least one column appearing on the trail.
            if self.table.active_non_unit > 0 {
                let entries = lp.trail().entries();
                for entry in entries {
                    if touched >= sweep_cap {
                        break;
                    }
                    touched = touched.saturating_add(1);
                    self.enqueue_column(entry.change().column(), queue);
                }
            }

            // 3. Two-watched-literal fixpoint loop.
            while let Some(col) = queue.pop_front() {
                let col_slot = col.slot();
                if let Some(entry) = self.index.columns.get_mut(col_slot) {
                    entry.queued = false;
                }
                if touched >= sweep_cap {
                    break;
                }
                let Some(entry) = self.index.columns.get_mut(col_slot) else {
                    continue;
                };
                if entry.clauses.is_empty() {
                    continue;
                }
                let list = std::mem::take(&mut entry.clauses);
                let mut kept: Vec<u32> = Vec::with_capacity(list.len());
                let mut conflict: Option<trail::ClauseRef> = None;
                let mut requeue_col = false;

                for (pos, &slot) in list.iter().enumerate() {
                    if touched >= sweep_cap {
                        if let Some(tail) = list.get(pos..) {
                            kept.extend_from_slice(tail);
                        }
                        break;
                    }
                    let verdict = match self.visit_watched(slot, col, lp, depth, &mut touched) {
                        Ok(verdict) => verdict,
                        Err(err) => {
                            if let Some(tail) = list.get(pos..) {
                                kept.extend_from_slice(tail);
                            }
                            if let Some(entry) = self.index.columns.get_mut(col_slot) {
                                kept.append(&mut entry.clauses);
                                entry.clauses = kept;
                            }
                            return Err(err);
                        }
                    };
                    match verdict {
                        WatchVerdict::Keep => kept.push(slot),
                        WatchVerdict::Moved {
                            stay_on_old,
                            new_cols,
                        } => {
                            if stay_on_old {
                                kept.push(slot);
                            }
                            for new_col in new_cols {
                                self.add_watch(new_col, slot, &mut touched);
                            }
                        }
                        WatchVerdict::Propagated {
                            stay_on_old,
                            new_cols,
                            change,
                        } => {
                            if stay_on_old {
                                kept.push(slot);
                            }
                            for new_col in new_cols {
                                self.add_watch(new_col, slot, &mut touched);
                            }
                            self.stats.propagations = self.stats.propagations.saturating_add(1);
                            #[cfg(any(test, feature = "testing"))]
                            super::Recorder::record_propagation();
                            changes.push(change);
                            if change.column() == col {
                                requeue_col = true;
                            } else {
                                self.enqueue_column(change.column(), queue);
                            }
                        }
                        WatchVerdict::Conflict {
                            stay_on_old,
                            new_cols,
                            clause_id,
                        } => {
                            if stay_on_old {
                                kept.push(slot);
                            }
                            for new_col in new_cols {
                                self.add_watch(new_col, slot, &mut touched);
                            }
                            if let Some(tail) = list.get(pos.saturating_add(1)..) {
                                kept.extend_from_slice(tail);
                            }
                            conflict = Some(clause_id);
                            break;
                        }
                    }
                }

                if let Some(entry) = self.index.columns.get_mut(col_slot) {
                    kept.append(&mut entry.clauses);
                    entry.clauses = kept;
                }

                if let Some(clause_id) = conflict {
                    self.stats.conflicts = self.stats.conflicts.saturating_add(1);
                    #[cfg(any(test, feature = "testing"))]
                    super::Recorder::record_conflict();
                    return Ok(Propagation::Conflict { clause_id, touched });
                }
                if requeue_col {
                    self.enqueue_column(col, queue);
                }
            }

            Ok(Propagation::Tightened { changes, touched })
        }

        fn visit_watched(
            &mut self,
            slot: u32,
            watched_col: column::Id,
            lp: &mut lp::NodeLp,
            depth: u32,
            touched: &mut u64,
        ) -> Result<WatchVerdict, invariant::Error> {
            let Some(Some(clause)) = self.table.slots.get_mut(slot as usize) else {
                return Ok(WatchVerdict::Moved {
                    stay_on_old: false,
                    new_cols: Vec::new(),
                });
            };
            let (mut w0, mut w1) = clause.watch;
            let (Some(&l0), Some(&l1)) = (clause.literals.get(w0), clause.literals.get(w1)) else {
                return Ok(WatchVerdict::Keep);
            };
            let orig_c0 = l0.column();
            let orig_c1 = l1.column();
            let mut s0 = literal::eval_on_trail(lp.trail(), l0).unwrap_or(literal::State::Open);
            let mut s1 = literal::eval_on_trail(lp.trail(), l1).unwrap_or(literal::State::Open);
            *touched = touched.saturating_add(2);

            if s0 == literal::State::Satisfied || s1 == literal::State::Satisfied {
                return Ok(WatchVerdict::Keep);
            }

            // Try to replace any falsified watched literal with a non-falsified unwatched literal.
            let mut moved = false;
            let len = clause.literals.len();
            if s0 == literal::State::Falsified {
                for idx in 0..len {
                    if idx == w0 || idx == w1 {
                        continue;
                    }
                    *touched = touched.saturating_add(1);
                    if let Some(&cand) = clause.literals.get(idx) {
                        let st = literal::eval_on_trail(lp.trail(), cand)
                            .unwrap_or(literal::State::Open);
                        if st != literal::State::Falsified {
                            w0 = idx;
                            s0 = st;
                            moved = true;
                            break;
                        }
                    }
                }
            }
            if s1 == literal::State::Falsified && s0 != literal::State::Satisfied {
                for idx in 0..len {
                    if idx == w0 || idx == w1 {
                        continue;
                    }
                    *touched = touched.saturating_add(1);
                    if let Some(&cand) = clause.literals.get(idx) {
                        let st = literal::eval_on_trail(lp.trail(), cand)
                            .unwrap_or(literal::State::Open);
                        if st != literal::State::Falsified {
                            w1 = idx;
                            s1 = st;
                            moved = true;
                            break;
                        }
                    }
                }
            }

            clause.watch = (w0, w1);
            let new_c0 = clause
                .literals
                .get(w0)
                .copied()
                .map(literal::Literal::column)
                .unwrap_or(orig_c0);
            let new_c1 = clause
                .literals
                .get(w1)
                .copied()
                .map(literal::Literal::column)
                .unwrap_or(orig_c1);

            // Compute exact watchlist updates preserving the invariant: `slot` is in `watches[c]`
            // iff `c == new_c0 || c == new_c1`.
            let stay_on_old = new_c0 == watched_col || new_c1 == watched_col;
            let mut new_cols = Vec::new();
            if moved {
                if new_c0 != orig_c0 && new_c0 != orig_c1 && new_c0 != watched_col {
                    new_cols.push(new_c0);
                }
                if new_c1 != orig_c0
                    && new_c1 != orig_c1
                    && new_c1 != watched_col
                    && new_c1 != new_c0
                {
                    new_cols.push(new_c1);
                }
            }
            // If the OTHER original column (not `watched_col`) is no longer watched by this clause,
            // remove `slot` from its watchlist immediately.
            let remove_other = |c: column::Id| c != watched_col && c != new_c0 && c != new_c1;
            let drop_c0 = remove_other(orig_c0);
            let drop_c1 = orig_c1 != orig_c0 && remove_other(orig_c1);
            let clause_id = clause.id;
            let unit_lit = match (s0, s1) {
                (literal::State::Falsified, literal::State::Open) => {
                    clause.literals.get(w1).copied()
                }
                (literal::State::Open, literal::State::Falsified) => {
                    clause.literals.get(w0).copied()
                }
                _ => None,
            };
            let is_conflict = s0 == literal::State::Falsified && s1 == literal::State::Falsified;
            if is_conflict || unit_lit.is_some() {
                clause.activity = clause
                    .activity
                    .saturating_add(super::ClauseStore::WATCH_BUMP);
            }

            if drop_c0 {
                self.remove_watch(orig_c0, slot, touched);
            }
            if drop_c1 {
                self.remove_watch(orig_c1, slot, touched);
            }

            if is_conflict {
                return Ok(WatchVerdict::Conflict {
                    stay_on_old,
                    new_cols,
                    clause_id,
                });
            }
            if let Some(lit) = unit_lit
                && literal::safe_to_tighten(lp.trail(), lit)
            {
                let change = lit.to_change();
                return match lp.tighten(&[change], trail::Reason::Clause(clause_id), depth)? {
                    lp::Arrival::Empty => Ok(WatchVerdict::Conflict {
                        stay_on_old,
                        new_cols,
                        clause_id,
                    }),
                    lp::Arrival::Ready => Ok(WatchVerdict::Propagated {
                        stay_on_old,
                        new_cols,
                        change,
                    }),
                };
            }

            match moved {
                true => Ok(WatchVerdict::Moved {
                    stay_on_old,
                    new_cols,
                }),
                false => Ok(WatchVerdict::Keep),
            }
        }

        fn enqueue_column(&mut self, col: column::Id, queue: &mut VecDeque<column::Id>) {
            let slot = col.slot();
            if let Some(entry) = self.index.columns.get_mut(slot)
                && !entry.clauses.is_empty()
                && !entry.queued
            {
                entry.queued = true;
                queue.push_back(col);
            }
        }
    }

    enum WatchVerdict {
        Keep,
        Moved {
            stay_on_old: bool,
            new_cols: Vec<column::Id>,
        },
        Propagated {
            stay_on_old: bool,
            new_cols: Vec<column::Id>,
            change: change::Change,
        },
        Conflict {
            stay_on_old: bool,
            new_cols: Vec<column::Id>,
            clause_id: trail::ClauseRef,
        },
    }
}

#[cfg(any(test, feature = "testing"))]
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::lp::{column, trail};

// Per-level bounded two-watched-literal bound-clause store. Column-indexed watchlists keep every
// active non-unit clause registered on exactly the distinct columns of its two watched literals.
#[derive(Clone, Debug)]
pub(crate) struct ClauseStore {
    limits: ClauseLimits,
    table: ClauseTable,
    index: ClauseIndex,
    stats: Stats,
}

#[derive(Clone, Debug, Default)]
pub(super) struct WatchColumn {
    pub(super) clauses: Vec<u32>,
    pub(super) queued: bool,
}

impl Default for ClauseStore {
    fn default() -> ClauseStore {
        ClauseStore::new(
            ClauseStore::DEFAULT_MAX_CLAUSES,
            ClauseStore::DEFAULT_MAX_WIDTH,
        )
    }
}

impl ClauseStore {
    pub(crate) const DEFAULT_MAX_CLAUSES: usize = 4_096;
    pub(crate) const DEFAULT_MAX_WIDTH: usize = 64;
    pub(crate) const INITIAL_ACTIVITY: u64 = 1_024;
    pub(crate) const WATCH_BUMP: u64 = 256;
    pub(crate) const RESOLVED_BUMP: u64 = 1_024;
    const DECAY_PERIOD: u32 = 64;

    pub(crate) fn new(max_clauses: usize, max_width: usize) -> ClauseStore {
        ClauseStore {
            limits: ClauseLimits {
                max_clauses,
                max_width,
            },
            table: ClauseTable::default(),
            index: ClauseIndex::default(),
            stats: Stats::default(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.table.units.is_empty() && self.table.active_non_unit == 0
    }

    pub(crate) fn max_width(&self) -> usize {
        self.limits.max_width
    }

    pub(crate) fn needs_eviction(&self, literal_count: usize) -> bool {
        literal_count > 1 && self.table.active_non_unit >= self.limits.max_clauses
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> Stats {
        self.stats
    }

    pub(crate) fn get(&self, id: trail::ClauseRef) -> Option<&Clause> {
        let &slot = self.index.by_id.get(&id)?;
        self.table.slots.get(slot as usize).and_then(Option::as_ref)
    }

    #[cfg(test)]
    pub(crate) fn units(&self) -> Vec<literal::Literal> {
        self.table
            .units
            .iter()
            .filter_map(|&slot| {
                self.table
                    .slots
                    .get(slot as usize)
                    .and_then(Option::as_ref)
                    .and_then(|clause| clause.literals.first().copied())
            })
            .collect()
    }

    // Normalizes `literals` into a canonical non-tautological disjunction and inserts it if
    // non-empty and within `max_width`. Returns `(clause_id, touched)` where `clause_id` is
    // `Some` on duplicate or insertion, or `None` if discarded or capacity could not be freed
    // without evicting a live trail reason.
    #[cfg(test)]
    pub(crate) fn insert(
        &mut self,
        literals: Vec<literal::Literal>,
        scope: literal::Scope,
        live: &BTreeSet<trail::ClauseRef>,
    ) -> (Option<trail::ClauseRef>, u64) {
        let lbd = u16::try_from(literals.len()).unwrap_or(u16::MAX).max(1);
        self.insert_with_lbd(literals, scope, lbd, live)
    }

    pub(crate) fn insert_with_lbd(
        &mut self,
        literals: Vec<literal::Literal>,
        scope: literal::Scope,
        lbd: u16,
        live: &BTreeSet<trail::ClauseRef>,
    ) -> (Option<trail::ClauseRef>, u64) {
        let mut touched = literals.len() as u64;
        if self.limits.max_clauses == 0 {
            return (None, touched);
        }
        let Some(normalized) = literal::normalize_disjunction(literals) else {
            return (None, touched);
        };
        if normalized.is_empty() || normalized.len() > self.limits.max_width {
            return (None, touched);
        }
        if let Some(&existing_id) = self.index.by_literals.get(&normalized) {
            if let Some(&slot) = self.index.by_id.get(&existing_id)
                && let Some(Some(clause)) = self.table.slots.get_mut(slot as usize)
            {
                clause.activity = clause.activity.saturating_add(Self::RESOLVED_BUMP);
                clause.lbd = clause.lbd.min(lbd.max(1));
                if scope == literal::Scope::Global {
                    clause.scope = literal::Scope::Global;
                }
            }
            return (Some(existing_id), touched);
        }

        let is_unit = normalized.len() == 1;
        if is_unit && self.table.units.len() >= self.limits.max_clauses {
            return (None, touched);
        }
        if !is_unit
            && self.table.active_non_unit >= self.limits.max_clauses
            && !self.prune_to_half(live, &mut touched)
        {
            return (None, touched);
        }

        let raw_id = self.table.next_id;
        let Some(next) = self.table.next_id.checked_add(1) else {
            return (None, touched);
        };
        self.table.next_id = next;
        let id = trail::ClauseRef::new(raw_id);
        let age = self.table.sequence;
        self.table.sequence = self.table.sequence.saturating_add(1);
        let watch = if is_unit { (0, 0) } else { (0, 1) };

        #[cfg(any(test, feature = "testing"))]
        Recorder::record_learned(&normalized, scope);

        let clause = Clause {
            id,
            literals: normalized.clone(),
            watch,
            activity: Self::INITIAL_ACTIVITY,
            age,
            lbd: lbd.max(1),
            scope,
        };
        let slot = match self.table.free_slots.pop() {
            Some(free) => {
                if let Some(entry) = self.table.slots.get_mut(free as usize) {
                    *entry = Some(clause);
                }
                free
            }
            None => {
                let Ok(idx) = u32::try_from(self.table.slots.len()) else {
                    return (None, touched);
                };
                self.table.slots.push(Some(clause));
                idx
            }
        };

        self.index.by_id.insert(id, slot);
        self.index.by_literals.insert(normalized, id);
        if is_unit {
            self.table.units.push(slot);
        } else {
            self.table.active_non_unit = self.table.active_non_unit.saturating_add(1);
            if let Some(Some(stored)) = self.table.slots.get(slot as usize)
                && let (Some(l0), Some(l1)) = (
                    stored.literals.get(stored.watch.0),
                    stored.literals.get(stored.watch.1),
                )
            {
                let c0 = l0.column();
                let c1 = l1.column();
                self.add_watch(c0, slot, &mut touched);
                if c1 != c0 {
                    self.add_watch(c1, slot, &mut touched);
                }
            }
        }
        self.stats.learned = self.stats.learned.saturating_add(1);
        self.table.learned_since_decay = self.table.learned_since_decay.saturating_add(1);
        if self.table.learned_since_decay >= Self::DECAY_PERIOD {
            self.table.learned_since_decay = 0;
            self.decay_activities();
        }

        (Some(id), touched)
    }

    // Bumps activity on a clause that participated in conflict resolution.
    #[cfg(test)]
    pub(crate) fn bump(&mut self, id: trail::ClauseRef) {
        self.bump_resolved(id);
    }

    // Bumps activity on a clause that participated in 1-UIP conflict resolution.
    pub(crate) fn bump_resolved(&mut self, id: trail::ClauseRef) {
        if let Some(&slot) = self.index.by_id.get(&id)
            && let Some(Some(clause)) = self.table.slots.get_mut(slot as usize)
        {
            clause.activity = clause.activity.saturating_add(Self::RESOLVED_BUMP);
        }
    }

    // Periodically halves stored clause activities to favor recently active conflict clauses.
    pub(crate) fn decay_activities(&mut self) {
        for clause in self.table.slots.iter_mut().flatten() {
            clause.activity >>= 1;
        }
    }

    pub(super) fn add_watch(&mut self, col: column::Id, slot: u32, touched: &mut u64) {
        let idx = col.slot();
        if self.index.columns.len() <= idx {
            let new_len = idx.saturating_add(1);
            self.index
                .columns
                .resize_with(new_len, WatchColumn::default);
        }
        if let Some(entry) = self.index.columns.get_mut(idx) {
            *touched = touched.saturating_add(entry.clauses.len() as u64);
            if !entry.clauses.contains(&slot) {
                entry.clauses.push(slot);
            }
        }
    }

    pub(super) fn remove_watch(&mut self, col: column::Id, slot: u32, touched: &mut u64) {
        if let Some(entry) = self.index.columns.get_mut(col.slot()) {
            *touched = touched.saturating_add(entry.clauses.len() as u64);
            entry.clauses.retain(|&clause_slot| clause_slot != slot);
        }
    }

    // Bulk-prunes stored non-unit clauses down toward half capacity in O(1) amortized per
    // insertion, keeping binary/ternary (`len <= 3`) and low-LBD (`lbd <= 2`) clauses pinned up
    // to `max_clauses / 2` and never evicting live trail reasons.
    fn prune_to_half(&mut self, live: &BTreeSet<trail::ClauseRef>, touched: &mut u64) -> bool {
        *touched = touched.saturating_add(self.table.slots.len() as u64);
        let pin_cap = self.limits.max_clauses / 2;
        let target = (self.limits.max_clauses / 2).min(self.limits.max_clauses.saturating_sub(1));

        let mut pinned_live = 0_usize;
        let mut pinned: Vec<(
            (u16, usize, Reverse<u64>, Reverse<u64>, trail::ClauseRef),
            usize,
        )> = Vec::new();
        let mut removable: Vec<((Reverse<u16>, u64, u64, trail::ClauseRef), usize)> = Vec::new();

        for (slot_idx, entry) in self.table.slots.iter().enumerate() {
            let Some(clause) = entry.as_ref() else {
                continue;
            };
            if clause.literals.len() <= 1 {
                continue;
            }
            let is_pinned_tier = clause.is_short() || clause.lbd <= 2;
            if live.contains(&clause.id) {
                if is_pinned_tier {
                    pinned_live = pinned_live.saturating_add(1);
                }
                continue;
            }
            if is_pinned_tier {
                pinned.push((
                    (
                        clause.lbd,
                        clause.literals.len(),
                        Reverse(clause.activity),
                        Reverse(clause.age),
                        clause.id,
                    ),
                    slot_idx,
                ));
            } else {
                removable.push((
                    (Reverse(clause.lbd), clause.activity, clause.age, clause.id),
                    slot_idx,
                ));
            }
        }

        // Sort removable worst-first (largest LBD, lowest activity, oldest age, smallest id).
        removable.sort_by_key(|(left, _)| *left);
        // Sort pinned best-first so only excess beyond `pin_cap` is eligible for eviction (worst-first).
        pinned.sort_by_key(|(left, _)| *left);
        let keep_pinned = pin_cap.saturating_sub(pinned_live);
        let overflow_pinned: Vec<usize> = pinned
            .into_iter()
            .skip(keep_pinned)
            .rev()
            .map(|(_, slot_idx)| slot_idx)
            .collect();

        let mut evicted_any = false;
        let mut victims = removable
            .into_iter()
            .map(|(_, slot_idx)| slot_idx)
            .chain(overflow_pinned);
        while self.table.active_non_unit > target {
            let Some(slot_idx) = victims.next() else {
                break;
            };
            if self.evict_slot(slot_idx, touched) {
                evicted_any = true;
            }
        }

        evicted_any && self.table.active_non_unit < self.limits.max_clauses
    }

    fn evict_slot(&mut self, slot_idx: usize, touched: &mut u64) -> bool {
        let Some(removed) = self.table.slots.get_mut(slot_idx).and_then(Option::take) else {
            return false;
        };
        let Ok(slot_u32) = u32::try_from(slot_idx) else {
            return false;
        };
        let c0 = removed
            .literals
            .get(removed.watch.0)
            .copied()
            .map(literal::Literal::column);
        let c1 = removed
            .literals
            .get(removed.watch.1)
            .copied()
            .map(literal::Literal::column);
        if let Some(col0) = c0 {
            self.remove_watch(col0, slot_u32, touched);
        }
        if let Some(col1) = c1
            && c0 != Some(col1)
        {
            self.remove_watch(col1, slot_u32, touched);
        }
        self.index.by_id.remove(&removed.id);
        self.index.by_literals.remove(&removed.literals);
        self.table.free_slots.push(slot_u32);
        self.table.active_non_unit = self.table.active_non_unit.saturating_sub(1);
        self.stats.evictions = self.stats.evictions.saturating_add(1);

        true
    }
}

// One learned disjunction `l_0 v l_1 v ... v l_(k-1)` of exact integer bound literals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Clause {
    pub(super) id: trail::ClauseRef,
    pub(super) literals: Vec<literal::Literal>,
    pub(super) watch: (usize, usize),
    pub(super) activity: u64,
    age: u64,
    lbd: u16,
    scope: literal::Scope,
}

impl Clause {
    pub(crate) fn literals(&self) -> &[literal::Literal] {
        &self.literals
    }

    pub(crate) fn is_short(&self) -> bool {
        self.literals.len() <= 3
    }

    #[cfg(test)]
    pub(crate) fn lbd(&self) -> u16 {
        self.lbd
    }

    #[cfg(test)]
    pub(crate) fn watch(&self) -> (usize, usize) {
        self.watch
    }

    pub(crate) fn scope(&self) -> literal::Scope {
        self.scope
    }
}

// Deterministic observability counters for one level's clause store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) learned: u64,
    pub(crate) propagations: u64,
    pub(crate) conflicts: u64,
    pub(crate) evictions: u64,
}

#[cfg(any(test, feature = "testing"))]
#[derive(Clone, Debug, Default)]
pub(crate) struct Recorded {
    pub(crate) clauses: Vec<(Vec<literal::Literal>, literal::Scope)>,
    pub(crate) propagations: u64,
    pub(crate) conflicts: u64,
}

#[cfg(any(test, feature = "testing"))]
thread_local! {
    static RECORD: RefCell<Option<Recorded>> = const { RefCell::new(None) };
}

#[cfg(any(test, feature = "testing"))]
pub(crate) struct Recorder;

#[cfg(any(test, feature = "testing"))]
impl Recorder {
    #[cfg(test)]
    pub(crate) fn start() {
        RECORD.with(|cell| {
            *cell.borrow_mut() = Some(Recorded::default());
        });
    }

    #[cfg(test)]
    pub(crate) fn take() -> Recorded {
        RECORD.with(|cell| cell.borrow_mut().take().unwrap_or_default())
    }

    pub(super) fn record_learned(literals: &[literal::Literal], scope: literal::Scope) {
        RECORD.with(|cell| {
            if let Some(rec) = cell.borrow_mut().as_mut() {
                rec.clauses.push((literals.to_vec(), scope));
            }
        });
    }

    pub(super) fn record_propagation() {
        RECORD.with(|cell| {
            if let Some(rec) = cell.borrow_mut().as_mut() {
                rec.propagations = rec.propagations.saturating_add(1);
            }
        });
    }

    pub(super) fn record_conflict() {
        RECORD.with(|cell| {
            if let Some(rec) = cell.borrow_mut().as_mut() {
                rec.conflicts = rec.conflicts.saturating_add(1);
            }
        });
    }
}

#[derive(Clone, Copy, Debug)]
struct ClauseLimits {
    max_clauses: usize,
    max_width: usize,
}

#[derive(Clone, Debug, Default)]
struct ClauseTable {
    next_id: u32,
    sequence: u64,
    active_non_unit: usize,
    learned_since_decay: u32,
    slots: Vec<Option<Clause>>,
    free_slots: Vec<u32>,
    units: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
struct ClauseIndex {
    columns: Vec<WatchColumn>,
    by_id: BTreeMap<trail::ClauseRef, u32>,
    by_literals: BTreeMap<Vec<literal::Literal>, trail::ClauseRef>,
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use milp_core::lp::{self, change, column, formulation, trail};
    use milp_core::model::column as core_column;
    use milp_core::model::row as core_row;
    use milp_core::model::{builder, level};
    use milp_simplex::{bound, column as engine_column, row};

    use crate::conflict::clause;
    use crate::conflict::clause::{literal, propagate};

    fn integer_lp(specs: &[(i64, i64)]) -> (lp::NodeLp, Vec<column::Id>) {
        let mut built = builder::Builder::new();
        let mut model_cols = Vec::with_capacity(specs.len());
        for &(lo, hi) in specs {
            model_cols.push(
                built
                    .column(
                        engine_column::Bounds::new(lo, hi).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap(),
            );
        }
        let terms: Vec<(core_column::Id, i64)> = model_cols.iter().map(|&c| (c, 1)).collect();
        let sum_hi: i64 = specs.iter().map(|&(_, hi)| hi).sum();
        built
            .row(
                terms.clone(),
                row::Range::AtMost(sum_hi),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        let obj = built.objective(terms).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let form = formulation::Formulation::new(Arc::new(built.build())).unwrap();
        let cols: Vec<column::Id> = model_cols
            .iter()
            .map(|&c| form.column(c).unwrap())
            .collect();
        (lp::NodeLp::new(form), cols)
    }

    fn binary_lp(n: usize) -> (lp::NodeLp, Vec<column::Id>) {
        integer_lp(&vec![(0, 1); n])
    }

    fn at(cols: &[column::Id], idx: usize) -> column::Id {
        *cols.get(idx).unwrap()
    }

    #[test]
    fn literal_negation_and_extremes() {
        let (_, cols) = binary_lp(1);
        let c = at(&cols, 0);
        assert_eq!(
            literal::Literal::new(c, bound::Side::Lower, 5).negated(),
            Some(literal::Literal::new(c, bound::Side::Upper, 4))
        );
        assert_eq!(
            literal::Literal::new(c, bound::Side::Upper, 4).negated(),
            Some(literal::Literal::new(c, bound::Side::Lower, 5))
        );
        assert_eq!(
            literal::Literal::new(c, bound::Side::Lower, i64::MIN).negated(),
            None
        );
        assert_eq!(
            literal::Literal::new(c, bound::Side::Upper, i64::MAX).negated(),
            None
        );
    }

    #[test]
    fn literal_evaluation_respects_steered_free_sides() {
        let (_, cols) = binary_lp(1);
        let c = at(&cols, 0);
        let no_steer = engine_column::Steering::NONE;
        let free_lo = engine_column::Steering {
            lower: true,
            upper: false,
        };
        let free_hi = engine_column::Steering {
            lower: false,
            upper: true,
        };

        let ge5 = literal::Literal::new(c, bound::Side::Lower, 5);
        assert_eq!(ge5.evaluate((5, 10), no_steer), literal::State::Satisfied);
        assert_eq!(ge5.evaluate((0, 4), no_steer), literal::State::Falsified);
        assert_eq!(ge5.evaluate((0, 5), no_steer), literal::State::Open);
        // Free lower never satisfies `>= 5`; finite upper 4 still falsifies `>= 5`.
        assert_eq!(ge5.evaluate((5, 10), free_lo), literal::State::Open);
        assert_eq!(ge5.evaluate((-100, 4), free_lo), literal::State::Falsified);
        // Free upper never falsifies `>= 5`.
        assert_eq!(ge5.evaluate((0, 4), free_hi), literal::State::Open);

        let le5 = literal::Literal::new(c, bound::Side::Upper, 5);
        assert_eq!(le5.evaluate((0, 5), no_steer), literal::State::Satisfied);
        assert_eq!(le5.evaluate((6, 10), no_steer), literal::State::Falsified);
        assert_eq!(le5.evaluate((5, 10), no_steer), literal::State::Open);
        // Free upper never satisfies `<= 5`; finite lower 6 still falsifies `<= 5`.
        assert_eq!(le5.evaluate((0, 5), free_hi), literal::State::Open);
        assert_eq!(le5.evaluate((6, 100), free_hi), literal::State::Falsified);
        // Free lower never falsifies `<= 5`.
        assert_eq!(le5.evaluate((6, 10), free_lo), literal::State::Open);
    }

    #[test]
    fn normalize_merges_and_rejects_tautology() {
        let (_, cols) = binary_lp(2);
        let (c0, c1) = (at(&cols, 0), at(&cols, 1));
        let norm = literal::normalize_disjunction(vec![
            literal::Literal::new(c0, bound::Side::Lower, 5),
            literal::Literal::new(c0, bound::Side::Lower, 2),
            literal::Literal::new(c1, bound::Side::Upper, 3),
            literal::Literal::new(c1, bound::Side::Upper, 6),
        ])
        .unwrap();
        assert_eq!(
            norm,
            vec![
                literal::Literal::new(c0, bound::Side::Lower, 2),
                literal::Literal::new(c1, bound::Side::Upper, 6),
            ]
        );
        // x >= 1 v x <= 0 is a tautology over integers.
        assert_eq!(
            literal::normalize_disjunction(vec![
                literal::Literal::new(c0, bound::Side::Lower, 1),
                literal::Literal::new(c0, bound::Side::Upper, 0),
            ]),
            None
        );
        // x >= 2 v x <= 0 is NOT a tautology (x = 1 falsifies both).
        assert!(
            literal::normalize_disjunction(vec![
                literal::Literal::new(c0, bound::Side::Lower, 2),
                literal::Literal::new(c0, bound::Side::Upper, 0),
            ])
            .is_some()
        );
    }

    #[test]
    fn watched_literals_move_propagate_chain_and_detect_conflict() {
        let (mut node_lp, cols) = binary_lp(4);
        let (x0, x1, x2, x3) = (at(&cols, 0), at(&cols, 1), at(&cols, 2), at(&cols, 3));
        let mut store = clause::ClauseStore::new(16, 16);
        let empty_live = BTreeSet::new();

        // Clause 0: x0 <= 0 v x1 <= 0 v x2 >= 1
        let (c0, t0) = store.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x1, bound::Side::Upper, 0),
                literal::Literal::new(x2, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &empty_live,
        );
        let c0 = c0.unwrap();
        assert!(t0 >= 3);
        // Clause 1: x2 <= 0 v x3 >= 1
        let (c1, _) = store.insert(
            vec![
                literal::Literal::new(x2, bound::Side::Upper, 0),
                literal::Literal::new(x3, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &empty_live,
        );
        let c1 = c1.unwrap();

        // Set x0 = 1: Clause 0 should move its watch from x0 to x2, no propagation yet.
        node_lp
            .tighten(
                &[change::Change::new(x0, bound::Side::Lower, 1)],
                trail::Reason::Branch,
                1,
            )
            .unwrap();
        let prop = store.propagate(&mut node_lp, 1, 1_000).unwrap();
        assert!(
            matches!(prop, propagate::Propagation::Tightened { changes, .. } if changes.is_empty())
        );
        let clause0 = store.get(c0).unwrap();
        assert_eq!(clause0.watch(), (2, 1));

        // Now set x1 = 1: Clause 0 unit-propagates x2 >= 1, which chains Clause 1 -> x3 >= 1!
        node_lp
            .tighten(
                &[change::Change::new(x1, bound::Side::Lower, 1)],
                trail::Reason::Branch,
                2,
            )
            .unwrap();
        let prop = store.propagate(&mut node_lp, 2, 1_000).unwrap();
        match prop {
            propagate::Propagation::Tightened { changes, touched } => {
                assert!(touched > 0);
                assert_eq!(changes.len(), 2);
                assert_eq!(node_lp.trail().current(x2), Some((1, 1)));
                assert_eq!(node_lp.trail().current(x3), Some((1, 1)));
            }
            propagate::Propagation::Conflict { .. } => panic!("unexpected conflict"),
        }
        assert_eq!(store.stats().propagations, 2);
        // Verify trail reasons recorded Clause(c0) and Clause(c1).
        let trail_reasons: Vec<trail::Reason> = node_lp
            .trail()
            .entries()
            .iter()
            .map(trail::Entry::reason)
            .collect();
        assert!(trail_reasons.contains(&trail::Reason::Clause(c0)));
        assert!(trail_reasons.contains(&trail::Reason::Clause(c1)));

        // Add conflicting clause: x0 <= 0 v x3 <= 0 -> immediate Conflict!
        let (c2, _) = store.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x3, bound::Side::Upper, 0),
            ],
            literal::Scope::Global,
            &empty_live,
        );
        let c2 = c2.unwrap();
        let prop = store.propagate(&mut node_lp, 2, 1_000).unwrap();
        assert!(matches!(
            prop,
            propagate::Propagation::Conflict { clause_id, .. } if clause_id == c2
        ));
        assert_eq!(store.stats().conflicts, 1);
    }

    #[test]
    fn watch_swap_to_higher_index_column_propagates_in_same_call() {
        // Clause 0 watches (x0, x1) initially; x3 is higher-index and not yet in `watches`.
        // Clause 1 watches (x0, x2) and unit-propagates x3 <= 0 when x0 = 1 and x2 = 1.
        // Clause 0: x0 <= 0 v x1 >= 1 v x3 >= 1 -> when x0 = 1, watch moves to x3!
        // Clause 1: x0 <= 0 v x3 <= 0 -> unit-propagates x3 <= 0 in the same `propagate()` call!
        // Clause 0 (now watching x3) MUST be revisited and unit-propagate x1 >= 1!
        let (mut node_lp, cols) = binary_lp(4);
        let (x0, x1, x2, x3) = (at(&cols, 0), at(&cols, 1), at(&cols, 2), at(&cols, 3));
        let mut store = clause::ClauseStore::new(16, 16);
        let empty_live = BTreeSet::new();

        // Clause 0 watches x0 (idx 0) and x1 (idx 1); x3 (idx 3) is initially unwatched.
        store.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x1, bound::Side::Lower, 1),
                literal::Literal::new(x3, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &empty_live,
        );
        // Clause 1 watches x0 (idx 0) and x2 (idx 2); x3 is NOT in watches yet, only x0, x1, x2!
        store.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x2, bound::Side::Upper, 0),
                literal::Literal::new(x3, bound::Side::Upper, 0),
            ],
            literal::Scope::Global,
            &empty_live,
        );

        node_lp
            .tighten(
                &[
                    change::Change::new(x0, bound::Side::Lower, 1),
                    change::Change::new(x2, bound::Side::Lower, 1),
                ],
                trail::Reason::Branch,
                1,
            )
            .unwrap();

        let prop = store.propagate(&mut node_lp, 1, 1_000).unwrap();
        match prop {
            propagate::Propagation::Tightened { changes, .. } => {
                assert_eq!(changes.len(), 2);
                assert_eq!(node_lp.trail().current(x3), Some((0, 0)));
                assert_eq!(node_lp.trail().current(x1), Some((1, 1)));
            }
            propagate::Propagation::Conflict { .. } => panic!("unexpected conflict"),
        }
    }

    #[test]
    fn same_column_unit_propagation_revisits_earlier_clauses_on_same_column() {
        // x in [0, 10], y in [0, 1].
        // Clause 0 (earlier in x's watchlist): x <= 4 v y >= 1
        // Clause 1 (later in x's watchlist):   x <= 2 v x >= 5
        // Branch x >= 3:
        //   Clause 0 sees x in [3, 10]: x <= 4 is Open -> Keep.
        //   Clause 1 sees x in [3, 10]: x <= 2 is Falsified -> unit-propagates x >= 5!
        //   Re-enqueuing x MUST revisit Clause 0 and unit-propagate y >= 1!
        let (mut node_lp, cols) = integer_lp(&[(0, 10), (0, 1)]);
        let (x, y) = (at(&cols, 0), at(&cols, 1));
        let mut store = clause::ClauseStore::new(16, 16);
        let empty_live = BTreeSet::new();

        store.insert(
            vec![
                literal::Literal::new(x, bound::Side::Upper, 4),
                literal::Literal::new(y, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &empty_live,
        );
        store.insert(
            vec![
                literal::Literal::new(x, bound::Side::Upper, 2),
                literal::Literal::new(x, bound::Side::Lower, 5),
            ],
            literal::Scope::Global,
            &empty_live,
        );

        node_lp
            .tighten(
                &[change::Change::new(x, bound::Side::Lower, 3)],
                trail::Reason::Branch,
                1,
            )
            .unwrap();

        let prop = store.propagate(&mut node_lp, 1, 1_000).unwrap();
        match prop {
            propagate::Propagation::Tightened { changes, .. } => {
                assert_eq!(changes.len(), 2);
                assert_eq!(node_lp.trail().current(x), Some((5, 10)));
                assert_eq!(node_lp.trail().current(y), Some((1, 1)));
            }
            propagate::Propagation::Conflict { .. } => panic!("unexpected conflict"),
        }
    }

    #[test]
    fn deterministic_eviction_respects_live_and_activity() {
        let (_, cols) = binary_lp(4);
        let (x0, x1, x2, x3) = (at(&cols, 0), at(&cols, 1), at(&cols, 2), at(&cols, 3));
        let mut store = clause::ClauseStore::new(2, 16);
        let empty_live = BTreeSet::new();
        let (id0, _) = store.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Lower, 1),
                literal::Literal::new(x1, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &empty_live,
        );
        let id0 = id0.unwrap();
        let (id1, _) = store.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x2, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &empty_live,
        );
        let id1 = id1.unwrap();
        // Bump id0 so id1 has lower activity and is evicted first.
        store.bump(id0);
        assert!(store.needs_eviction(2));
        let (id2, evict_touched) = store.insert(
            vec![
                literal::Literal::new(x1, bound::Side::Upper, 0),
                literal::Literal::new(x2, bound::Side::Upper, 0),
            ],
            literal::Scope::Global,
            &empty_live,
        );
        let id2 = id2.unwrap();
        assert!(evict_touched > 2, "eviction must meter slot/watch scans");
        assert!(store.get(id0).is_some());
        assert!(store.get(id1).is_none());
        assert!(store.get(id2).is_some());
        assert_eq!(store.stats().evictions, 1);

        // If all active clauses are live, insertion returns None instead of evicting.
        let all_live = BTreeSet::from([id0, id2]);
        let (id3, refused_touched) = store.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Lower, 1),
                literal::Literal::new(x3, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &all_live,
        );
        assert_eq!(id3, None);
        assert!(refused_touched > 2);
    }

    #[test]
    fn prune_preserves_binary_and_low_lbd_clauses_and_matches_prefix_determinism() {
        let (_, cols) = binary_lp(10);
        let empty_live = BTreeSet::new();
        let make_store = |count: usize| {
            let mut store = clause::ClauseStore::new(6, 16);
            // Insert 2 binary clauses (short, LBD 2) + 1 low-LBD 4-literal clause (LBD 2).
            let (b0, _) = store.insert_with_lbd(
                vec![
                    literal::Literal::new(at(&cols, 0), bound::Side::Lower, 1),
                    literal::Literal::new(at(&cols, 1), bound::Side::Lower, 1),
                ],
                literal::Scope::Global,
                2,
                &empty_live,
            );
            let (b1, _) = store.insert_with_lbd(
                vec![
                    literal::Literal::new(at(&cols, 2), bound::Side::Lower, 1),
                    literal::Literal::new(at(&cols, 3), bound::Side::Lower, 1),
                ],
                literal::Scope::Global,
                2,
                &empty_live,
            );
            let (glue, _) = store.insert_with_lbd(
                vec![
                    literal::Literal::new(at(&cols, 0), bound::Side::Upper, 0),
                    literal::Literal::new(at(&cols, 1), bound::Side::Upper, 0),
                    literal::Literal::new(at(&cols, 2), bound::Side::Upper, 0),
                    literal::Literal::new(at(&cols, 4), bound::Side::Lower, 1),
                ],
                literal::Scope::Global,
                2,
                &empty_live,
            );
            let mut ids = vec![b0.unwrap(), b1.unwrap(), glue.unwrap()];
            // Fill remaining slots with high-LBD removable 4-literal clauses.
            for idx in 0..count {
                let c_base = (idx % 5) + 1;
                let (id, _) = store.insert_with_lbd(
                    vec![
                        literal::Literal::new(at(&cols, c_base), bound::Side::Lower, 1),
                        literal::Literal::new(at(&cols, c_base + 1), bound::Side::Lower, 1),
                        literal::Literal::new(at(&cols, c_base + 2), bound::Side::Lower, 1),
                        literal::Literal::new(at(&cols, (idx % 2) + 8), bound::Side::Upper, 0),
                    ],
                    literal::Scope::Global,
                    4,
                    &empty_live,
                );
                if let Some(id) = id {
                    ids.push(id);
                }
            }
            (store, ids)
        };

        let (prefix_store, prefix_ids) = make_store(3);
        let (full_store, full_ids) = make_store(6);

        // Prefix equivalence up to common step 3 (same clauses before prune triggered at 6).
        assert_eq!(
            full_ids.get(..prefix_ids.len()),
            Some(prefix_ids.as_slice())
        );
        for id in &prefix_ids {
            assert!(prefix_store.get(*id).is_some());
        }

        // After pruning at capacity 6, binary & LBD <= 2 clauses survive while removable clauses are evicted.
        let c0 = *full_ids.first().unwrap();
        let c1 = *full_ids.get(1).unwrap();
        let c2 = *full_ids.get(2).unwrap();
        assert!(full_store.get(c0).is_some());
        assert!(full_store.get(c1).is_some());
        assert_eq!(full_store.get(c1).unwrap().lbd(), 2);
        assert!(full_store.get(c2).is_some());
        assert!(prefix_store.units().is_empty());
        assert!(full_store.stats().evictions >= 3);
    }
}
