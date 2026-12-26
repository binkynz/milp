//! Single owner of the pool cuts applied to the root LP: their LP rows, generation-stamped pool
//! references, and slack streaks.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, row_origin};
use milp_cuts::control::round;
use milp_cuts::pool;
use milp_model::lp_bridge::{basis, session};

#[cfg(test)]
mod tests;

/// One applied root cut: its LP row, pool entry, and consecutive slack rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AppliedRow {
    pub(super) row_id: basis::DynamicRowId,
    pub(super) stamped: row_origin::StampedPoolRef,
    pub(super) slack_streak: u32,
}

impl AppliedRow {
    /// Pool entry this row was built from, or `None` once it was evicted or its slot reused.
    pub(super) fn entry(self, cut_pool: &pool::CutPool) -> Option<&pool::PoolEntry> {
        cut_pool
            .entry(self.stamped.row_ref)
            .filter(|entry| entry.generation() == self.stamped.generation)
    }

    /// Returns `true` when the pool entry is gone or the row stayed slack for `lp_age` rounds.
    pub(super) fn is_stale(self, cut_pool: &pool::CutPool, lp_age: u32) -> bool {
        self.entry(cut_pool).is_none() || self.slack_streak >= lp_age
    }
}

/// Outcome of [`RootCutLedger::deactivate_and_sync`].
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Deactivation {
    /// Number of rows dropped from the LP.
    pub(super) dropped: usize,
    /// Whether the LP compacted its dynamic rows, invalidating row ids and tightened boxes: the
    /// caller must re-apply bounds and run [`RootCutLedger::resync_after_compaction`].
    pub(super) compacted: bool,
}

/// Applied root cuts in LP row order.
#[derive(Clone, Debug, Default)]
pub(crate) struct RootCutLedger {
    rows: Vec<AppliedRow>,
}

impl RootCutLedger {
    /// Number of applied cuts.
    pub(super) const fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` when no pool cut is applied.
    pub(super) const fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Records that `stamped` entered the LP as `row_id`, preserving its original generation.
    ///
    /// If the pool evicted that entry and reused its slot before binding, `stamped` fails the
    /// generation check and the row is treated as stale rather than binding to the replacement cut.
    pub(super) fn track(
        &mut self,
        row_id: basis::DynamicRowId,
        stamped: row_origin::StampedPoolRef,
    ) {
        self.rows.push(AppliedRow {
            row_id,
            stamped,
            slack_streak: 0,
        });
    }

    /// Clones the live pool entry behind each applied row, in canonical row order.
    pub(super) fn live_entries(
        &self,
        cut_pool: &pool::CutPool,
    ) -> Vec<(basis::DynamicRowId, pool::PoolEntry)> {
        let mut pairs: Vec<_> = self
            .rows
            .iter()
            .filter_map(|row| Some((row.row_id, row.entry(cut_pool)?.clone())))
            .collect();
        pairs.sort_by_key(|&(row_id, _)| row_id);

        pairs
    }

    /// Pool references of all live applied rows.
    pub(super) fn live_refs(&self, cut_pool: &pool::CutPool) -> BTreeSet<row_origin::RowRef> {
        self.rows
            .iter()
            .filter(|row| row.entry(cut_pool).is_some())
            .map(|row| row.stamped.row_ref)
            .collect()
    }

    /// Resets the pool age of every live row that was tight at the last LP optimum.
    pub(super) fn refresh_tight(&self, cut_pool: &mut pool::CutPool) {
        self.refresh_where(cut_pool, |row, _| row.slack_streak == 0);
    }

    /// Resets the pool age of live rows about to reach `pool_age`, so the pool never evicts an
    /// entry the LP still holds.
    pub(super) fn protect_from_eviction(&self, cut_pool: &mut pool::CutPool, pool_age: u32) {
        self.refresh_where(cut_pool, |_, entry| {
            !entry.is_sticky() && entry.age() >= pool_age
        });
    }

    fn refresh_where(
        &self,
        cut_pool: &mut pool::CutPool,
        mut due: impl FnMut(&AppliedRow, &pool::PoolEntry) -> bool,
    ) {
        for row in &self.rows {
            if row.entry(cut_pool).is_some_and(|entry| due(row, entry)) {
                cut_pool.mark_active(row.stamped.row_ref);
            }
        }
    }

    /// Basis status of each applied row at the current LP iterate, charging the scan.
    pub(super) fn basis_statuses(
        &self,
        lp: &session::LpSession,
        det_clock: &mut clock::DetClock,
    ) -> BTreeMap<basis::DynamicRowId, basis::BasisStatus> {
        let statuses: BTreeMap<_, _> = lp.dynamic_row_statuses().into_iter().collect();
        det_clock.record_scan(self.len().saturating_add(statuses.len()));

        statuses
    }

    /// Extends the slack streak of rows slack at `primal` and resets it (with the pool age) for
    /// tight ones.
    pub(super) fn update_slack_streaks(
        &mut self,
        lp: &session::LpSession,
        cut_pool: &mut pool::CutPool,
        primal: &[f64],
        det_clock: &mut clock::DetClock,
    ) {
        if self.is_empty() {
            return;
        }
        let statuses = self.basis_statuses(lp, det_clock);
        let mut scanned_terms = 0_usize;
        for row in &mut self.rows {
            let Some(entry) = row.entry(cut_pool) else {
                continue;
            };
            scanned_terms = scanned_terms.saturating_add(entry.cut().terms().len());
            let status = statuses.get(&row.row_id).copied();
            if round::is_active_cut_slack(entry.cut(), primal, status) {
                row.slack_streak = row.slack_streak.saturating_add(1);
            } else {
                row.slack_streak = 0;
                cut_pool.mark_active(row.stamped.row_ref);
            }
        }
        det_clock.record_scan(scanned_terms);
    }

    /// Drops every row matching `should_drop` from the LP, parks its pool entry as dormant, and
    /// forgets it. If the LP rejects the change, ledger and pool stay untouched.
    pub(super) fn deactivate_and_sync(
        &mut self,
        lp: &mut session::LpSession,
        cut_pool: &mut pool::CutPool,
        mut should_drop: impl FnMut(&AppliedRow, &pool::CutPool) -> bool,
    ) -> Result<Deactivation, session::SessionError> {
        let (dropped, kept): (Vec<AppliedRow>, Vec<AppliedRow>) = self
            .rows
            .iter()
            .copied()
            .partition(|row| should_drop(row, cut_pool));
        if dropped.is_empty() {
            return Ok(Deactivation::default());
        }

        let ids: Vec<basis::DynamicRowId> = dropped.iter().map(|row| row.row_id).collect();
        let outcome = lp.deactivate_dynamic_cuts(&ids)?;
        self.rows = kept;
        let surviving = self.live_refs(cut_pool);
        for row in &dropped {
            // A reused slot belongs to another cut, whose residency must not change, and a
            // surviving duplicate row still keeps its pool entry active in the LP.
            if row.entry(cut_pool).is_some() && !surviving.contains(&row.stamped.row_ref) {
                cut_pool.mark_dormant(row.stamped.row_ref);
            }
        }

        Ok(Deactivation {
            dropped: dropped.len(),
            compacted: outcome.is_compacted(),
        })
    }

    /// Rebinds applied cuts to the renumbered LP rows after a compaction, matching each cut by its
    /// stamped pool reference and forgetting cuts without a surviving row.
    pub(super) fn resync_after_compaction(
        &mut self,
        lp: &session::LpSession,
        cut_pool: &pool::CutPool,
        det_clock: &mut clock::DetClock,
    ) {
        let active_rows = lp.active_dynamic_cut_rows();
        det_clock.record_scan(active_rows.len().saturating_add(self.len()));

        let mut unbound: BTreeMap<row_origin::StampedPoolRef, Vec<basis::DynamicRowId>> =
            BTreeMap::new();
        for active in &active_rows {
            if let Some(stamped) = active.stamped {
                unbound.entry(stamped).or_default().push(active.row_id);
            }
        }
        self.rows.retain_mut(|row| {
            if row.entry(cut_pool).is_none() {
                return false;
            }
            let Some(row_ids) = unbound.get_mut(&row.stamped).filter(|ids| !ids.is_empty()) else {
                return false;
            };
            // Duplicate rows of one cut share its reference: keep the same row where it survived.
            let at = row_ids.iter().position(|&id| id == row.row_id);
            row.row_id = row_ids.remove(at.unwrap_or(0));

            true
        });
        self.rows.sort_by_key(|row| row.row_id);
    }
}
