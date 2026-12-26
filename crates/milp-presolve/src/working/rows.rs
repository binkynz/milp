//! In-place linear row, indicator, cardinality, and global lock maintenance on [`working::Working`].
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

mod locks;
mod terms;

use std::collections::BTreeMap;

use milp_core::{clock, domain};
use milp_model::kernel;

pub use self::terms::canonicalize_terms;
use super as working;
use super::super::{math, record};

pub(super) fn insert_row_inc(row_inc: &mut [Vec<usize>], slot: u32, r_idx: usize) {
    if let Some(list) = row_inc.get_mut(slot as usize) {
        if list.last().is_none_or(|&last| last < r_idx) {
            list.push(r_idx);
        } else if let Err(pos) = list.binary_search(&r_idx) {
            list.insert(pos, r_idx);
        }
    }
}

fn push_admitted_term(out: &mut Vec<(u32, i64)>, slot: u32, val: i128) -> bool {
    if val == 0 {
        return true;
    }
    let Ok(c64) = i64::try_from(val) else {
        return false;
    };
    if !domain::Coefficient::admits(i128::from(c64)) {
        return false;
    }
    out.push((slot, c64));
    true
}

fn is_strictly_sorted_by_slot(terms: &[(u32, i64)]) -> bool {
    terms.windows(2).all(|w| match (w.first(), w.get(1)) {
        (Some(&(a, _)), Some(&(b, _))) => a < b,
        _ => true,
    })
}

fn merge_affine_terms(
    terms: &[(u32, i64)],
    target_col: u32,
    rep_col: u32,
    rep_add: Option<i128>,
) -> Option<Vec<(u32, i64)>> {
    let strictly_sorted = is_strictly_sorted_by_slot(terms);
    if !strictly_sorted {
        let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
        for &(s, c) in terms {
            if s != target_col {
                acc.insert(s, i128::from(c));
            }
        }
        if let Some(add) = rep_add {
            let entry = acc.entry(rep_col).or_insert(0);
            *entry = entry.checked_add(add)?;
        }
        let mut new_terms = Vec::with_capacity(acc.len());
        for (s, val) in acc {
            if !push_admitted_term(&mut new_terms, s, val) {
                return None;
            }
        }
        return Some(new_terms);
    }

    let mut new_terms =
        Vec::with_capacity(terms.len().saturating_add(usize::from(rep_add.is_some())));
    let mut rep_pending = rep_add;
    for &(s, c) in terms {
        if s == target_col {
            continue;
        }
        let mut val = i128::from(c);
        if let Some(add) = rep_pending {
            if rep_col < s {
                if !push_admitted_term(&mut new_terms, rep_col, add) {
                    return None;
                }
                rep_pending = None;
            } else if rep_col == s {
                val = val.checked_add(add)?;
                rep_pending = None;
            }
        }
        if !push_admitted_term(&mut new_terms, s, val) {
            return None;
        }
    }
    if let Some(add) = rep_pending
        && !push_admitted_term(&mut new_terms, rep_col, add)
    {
        return None;
    }

    Some(new_terms)
}

impl working::Working {
    /// Appends a synthesized or promoted linear row and registers all column and row maps.
    pub fn push_linear_row(&mut self, row: working::WorkingRow) -> usize {
        let r_idx = self.form.rows.len();
        if row.live {
            self.form.live_nnz = self.form.live_nnz.saturating_add(row.terms.len());
        }
        for &(slot, _) in &row.terms {
            insert_row_inc(&mut self.inc.row_inc, slot, r_idx);
        }
        if let Some(id) = row.orig_id {
            if let Some(slot) = self.form.orig_row_map.get_mut(id.slot()) {
                *slot = Some(r_idx);
            }
        } else if row.shadow_of_indicator.is_none()
            && let Ok(syn_id) = u32::try_from(self.form.synthetic_row_map.len())
        {
            self.form.synthetic_row_map.push(r_idx);
            self.form.row_to_synthetic.insert(r_idx, syn_id);
        }
        self.form.rows.push(row);
        self.mark_row_dirty(r_idx);

        r_idx
    }

    /// Replaces linear row terms in place while preserving sorted incidence links and exact `live_nnz`.
    pub fn replace_row_terms(&mut self, r_idx: usize, new_terms: Vec<(u32, i64)>) {
        let Some((was_live, old_terms, new_len)) = self.form.rows.get_mut(r_idx).map(|r| {
            let new_len = new_terms.len();
            let old_terms = std::mem::replace(&mut r.terms, new_terms);
            (r.live, old_terms, new_len)
        }) else {
            return;
        };
        let old_len = old_terms.len();
        if was_live {
            self.form.live_nnz = self
                .form
                .live_nnz
                .saturating_sub(old_len)
                .saturating_add(new_len);
        }
        if let Some(terms) = self.form.rows.get(r_idx).map(|r| r.terms.as_slice()) {
            if is_strictly_sorted_by_slot(&old_terms) && is_strictly_sorted_by_slot(terms) {
                // Fast path: skip `row_inc` binary searches for slots already present in `old_terms`.
                let mut oi = 0_usize;
                for &(slot, _) in terms {
                    while let Some(&(old_slot, _)) = old_terms.get(oi) {
                        if old_slot < slot {
                            oi += 1;
                        } else {
                            break;
                        }
                    }
                    if old_terms.get(oi).is_some_and(|&(o, _)| o == slot) {
                        oi += 1;
                        continue;
                    }
                    insert_row_inc(&mut self.inc.row_inc, slot, r_idx);
                }
            } else {
                // Unsorted or duplicate terms: still keep `row_inc` sorted and deduplicated while
                // leaving `r.terms` stored verbatim.
                for &(slot, _) in terms {
                    insert_row_inc(&mut self.inc.row_inc, slot, r_idx);
                }
            }
        }
        self.mark_row_dirty(r_idx);
    }

    fn set_row_live(&mut self, r_idx: usize, live: bool) -> bool {
        if self.form.rows.get(r_idx).is_none_or(|r| r.live == live) {
            return false;
        }
        let Some(row) = self.form.rows.get_mut(r_idx) else {
            return false;
        };
        row.live = live;
        let (shadow_of, nnz) = (row.shadow_of_indicator, row.terms.len());
        self.form.live_nnz = if live {
            self.form.live_nnz.saturating_add(nnz)
        } else {
            self.form.live_nnz.saturating_sub(nnz)
        };
        if let Some(i_idx) = shadow_of
            && let Some(ind) = self.form.indicators.get(i_idx)
        {
            let relinked = if live {
                (ind.live && ind.shadow_row.is_none()).then_some(Some(r_idx))
            } else {
                (ind.shadow_row == Some(r_idx)).then_some(None)
            };
            if let Some(shadow_row) = relinked
                && let Some(ind) = self.form.indicators.get_mut(i_idx)
            {
                ind.shadow_row = shadow_row;
            }
        }
        true
    }

    /// Retires linear row `r_idx`, updates `live_nnz`, and clears any shadow back-link.
    pub fn retire_row(&mut self, r_idx: usize) -> bool {
        self.set_row_live(r_idx, false)
    }

    /// Retires linear row `r_idx`, increments `rows_removed`, and logs the removal.
    pub(crate) fn retire_row_logged(&mut self, r_idx: usize) -> bool {
        if self.retire_row(r_idx) {
            self.log.counts.rows_removed = self.log.counts.rows_removed.saturating_add(1);
            self.log_row_removed(r_idx);
            true
        } else {
            false
        }
    }

    /// Clears `side` of live row `r_idx`; `false` when the row is dead or has no such side.
    pub(crate) fn drop_row_side(&mut self, r_idx: usize, side: domain::Side) -> bool {
        if !self.form.rows.get(r_idx).is_some_and(|row| row.live) {
            return false;
        }
        let Some(sides) = self.form.row_sides_mut(r_idx) else {
            return false;
        };
        let bound = match side {
            domain::Side::Lower => sides.lower,
            domain::Side::Upper => sides.upper,
        };
        if bound.take().is_none() {
            return false;
        }
        self.mark_row_dirty(r_idx);
        true
    }

    /// Revives linear row `r_idx`, restores `live_nnz`, and re-links any live shadow indicator.
    pub fn revive_row(&mut self, r_idx: usize) -> bool {
        self.set_row_live(r_idx, true)
    }

    /// Removes `col_slot` from all linear rows on its incidence list while keeping `live_nnz` exact.
    pub fn remove_column_from_rows(&mut self, col_slot: u32) {
        let Some(inc_rows) = self
            .inc
            .row_inc
            .get_mut(col_slot as usize)
            .map(std::mem::take)
        else {
            return;
        };
        for &r_idx in &inc_rows {
            let changed = if let Some(row_mut) = self.form.rows.get_mut(r_idx) {
                let old_len = row_mut.terms.len();
                row_mut.terms.retain(|&(s, _)| s != col_slot);
                let new_len = row_mut.terms.len();
                if new_len != old_len && row_mut.live {
                    self.form.live_nnz = self
                        .form
                        .live_nnz
                        .saturating_sub(old_len)
                        .saturating_add(new_len);
                }
                new_len != old_len
            } else {
                false
            };
            if changed {
                self.mark_row_dirty(r_idx);
            }
        }
        if let Some(slot_inc) = self.inc.row_inc.get_mut(col_slot as usize) {
            *slot_inc = inc_rows;
        }
    }

    /// Removes all columns in `col_slots` from their incident linear rows in one pass per row.
    pub(crate) fn remove_columns_from_rows(&mut self, col_slots: &[u32]) {
        if col_slots.is_empty() {
            return;
        }
        if let [only] = col_slots {
            self.remove_column_from_rows(*only);
            return;
        }
        let n_cols = self.cols.boxes.len();
        let mut removed = vec![false; n_cols];
        let mut seen_row = vec![false; self.form.rows.len()];
        let mut touched_rows = Vec::new();
        for &col_slot in col_slots {
            let c_idx = col_slot as usize;
            if let Some(flag) = removed.get_mut(c_idx) {
                *flag = true;
            }
            if let Some(inc_rows) = self.inc.row_inc.get(c_idx) {
                for &r_idx in inc_rows {
                    if let Some(seen) = seen_row.get_mut(r_idx)
                        && !*seen
                    {
                        *seen = true;
                        touched_rows.push(r_idx);
                    }
                }
            }
        }
        for r_idx in touched_rows {
            let changed = if let Some(row_mut) = self.form.rows.get_mut(r_idx) {
                let old_len = row_mut.terms.len();
                row_mut
                    .terms
                    .retain(|&(s, _)| !removed.get(s as usize).copied().unwrap_or(false));
                let new_len = row_mut.terms.len();
                if new_len != old_len && row_mut.live {
                    self.form.live_nnz = self
                        .form
                        .live_nnz
                        .saturating_sub(old_len)
                        .saturating_add(new_len);
                }
                new_len != old_len
            } else {
                false
            };
            if changed {
                self.mark_row_dirty(r_idx);
            }
        }
    }

    /// Substitutes `target_col = at_zero + delta * rep_col` across all live incident linear rows.
    ///
    /// Under [`working::OpenGuardPolicy::EnforceOpen`], protected or indicator-shadow rows abort cleanly
    /// without mutating `self`.
    pub fn substitute_affine_column_in_rows(
        &mut self,
        target_col: u32,
        rep_col: u32,
        at_zero: i64,
        delta: i64,
        guard_policy: working::OpenGuardPolicy,
        clock: &mut clock::DetClock,
    ) -> bool {
        let Ok(t_idx) = usize::try_from(target_col) else {
            return false;
        };
        let Some(inc_rows) = self.inc.row_inc.get(t_idx) else {
            return true;
        };
        let mut pending_rewrites = Vec::new();
        for &r_idx in inc_rows {
            let Some(row) = self.form.rows.get(r_idx) else {
                continue;
            };
            if !row.live {
                continue;
            }
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let Some(&(_, a_piv)) = row.terms.iter().find(|&&(s, _)| s == target_col) else {
                continue;
            };
            if matches!(guard_policy, working::OpenGuardPolicy::EnforceOpen)
                && (row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some())
            {
                return false;
            }
            let a_piv_i = i128::from(a_piv);
            let rep_add = if delta != 0 {
                let Some(v) = i128::from(delta).checked_mul(a_piv_i) else {
                    return false;
                };
                Some(v)
            } else {
                None
            };
            let Some(new_terms) = merge_affine_terms(&row.terms, target_col, rep_col, rep_add)
            else {
                return false;
            };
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
            if let Some(row_mut) = self.form.rows.get_mut(r_idx) {
                row_mut.lower = new_lo;
                row_mut.upper = new_hi;
            }
            self.replace_row_terms(r_idx, new_terms);
        }

        true
    }

    /// Validates objective shifts, substitutes `target_col = at_zero + delta * rep_col`
    /// across live incident linear rows, and updates all working objectives atomically.
    pub(crate) fn substitute_affine_column_with_objectives(
        &mut self,
        target_col: u32,
        rep_col: u32,
        at_zero: i64,
        delta: i64,
        guard_policy: working::OpenGuardPolicy,
        clock: &mut clock::DetClock,
    ) -> bool {
        let mut pending_obj_updates = Vec::new();
        for (o_idx, obj) in self.form.objectives.iter().enumerate() {
            let c_piv = obj.coeff(target_col);
            if c_piv != 0 {
                let Some(const_delta) = i128::from(at_zero).checked_mul(c_piv) else {
                    return false;
                };
                if obj.constant.checked_add(const_delta).is_none() {
                    return false;
                }
                let Some(probe_add) = i128::from(delta).checked_mul(c_piv) else {
                    return false;
                };
                let cur_probe = obj.coeff(rep_col);
                let Some(next_val) = cur_probe.checked_add(probe_add) else {
                    return false;
                };
                if next_val != 0 && !domain::Coefficient::admits(next_val) {
                    return false;
                }
                pending_obj_updates.push((o_idx, probe_add, const_delta));
            }
        }

        if !self.substitute_affine_column_in_rows(
            target_col,
            rep_col,
            at_zero,
            delta,
            guard_policy,
            clock,
        ) {
            return false;
        }

        for (o_idx, probe_add, const_delta) in pending_obj_updates {
            if let Some(obj) = self.form.objectives.get_mut(o_idx) {
                let _ = obj.terms.remove(&target_col);
                if let Some(next_const) = obj.constant.checked_add(const_delta) {
                    obj.constant = next_const;
                }
                let entry = obj.terms.entry(rep_col).or_insert(0);
                if let Some(next_val) = entry.checked_add(probe_add) {
                    *entry = next_val;
                }
                if *entry == 0 {
                    let _ = obj.terms.remove(&rep_col);
                }
            }
        }

        true
    }

    /// Retires native indicator `i_idx` cleanly and updates `live_nnz`.
    pub fn retire_indicator(&mut self, i_idx: usize) -> bool {
        if !self.form.indicators.get(i_idx).is_some_and(|i| i.live) {
            return false;
        }
        let Some(ind) = self.form.indicators.get_mut(i_idx) else {
            return false;
        };
        ind.live = false;
        self.form.live_nnz = self
            .form
            .live_nnz
            .saturating_sub(ind.terms.len().saturating_add(1));
        true
    }

    /// Replaces native indicator `i_idx` payload terms while updating `live_nnz`.
    pub fn replace_indicator_terms(&mut self, i_idx: usize, new_terms: Vec<(u32, i64)>) {
        let Some(ind) = self.form.indicators.get_mut(i_idx) else {
            return;
        };
        let old_len = ind.terms.len();
        let new_len = new_terms.len();
        ind.terms = new_terms;
        if ind.live {
            self.form.live_nnz = self
                .form
                .live_nnz
                .saturating_sub(old_len)
                .saturating_add(new_len);
        }
    }

    /// Retires native cardinality `k_idx` cleanly and updates `live_nnz`.
    pub fn retire_cardinality(&mut self, k_idx: usize) -> bool {
        if !self.form.cardinalities.get(k_idx).is_some_and(|c| c.live) {
            return false;
        }
        let Some(card) = self.form.cardinalities.get_mut(k_idx) else {
            return false;
        };
        card.live = false;
        self.form.live_nnz = self.form.live_nnz.saturating_sub(card.columns.len());
        true
    }

    /// Replaces native cardinality `k_idx` columns while updating `live_nnz`.
    pub fn replace_cardinality_columns(&mut self, k_idx: usize, new_cols: Vec<u32>) {
        let Some(card) = self.form.cardinalities.get_mut(k_idx) else {
            return;
        };
        let old_len = card.columns.len();
        let new_len = new_cols.len();
        card.columns = new_cols;
        if card.live {
            self.form.live_nnz = self
                .form
                .live_nnz
                .saturating_sub(old_len)
                .saturating_add(new_len);
        }
    }

    /// Records the first primal contradiction if none is recorded yet.
    pub fn record_contradiction(&mut self, c: record::Contradiction) {
        if self.log.contradiction.is_none() {
            self.log.contradiction = Some(c);
        }
    }

    /// Returns current global `(down, up)` lock counts for column `slot`.
    #[must_use]
    pub fn lock_counts(&self, slot: u32) -> kernel::structure::LockCounts {
        self.cols
            .locks
            .get(slot as usize)
            .copied()
            .unwrap_or_default()
    }

    /// Computes exact `(sign_profile, all_zero)` across objectives for column `slot`.
    #[must_use]
    pub fn column_cost_sign(&self, slot: u32) -> (bool, bool, bool) {
        let mut all_zero = true;
        let mut all_nonneg = true;
        let mut all_nonpos = true;
        for obj in &self.form.objectives {
            let c = obj.coeff(slot);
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
    pub fn fold_linear_row_in_place(&mut self, r_idx: usize) -> Option<working::BoundUpdate> {
        self.fold_row(r_idx).map(|(update, _)| update)
    }

    /// Folds live row `r_idx` and logs `RowFolded` when a fixed column left it, so that replay
    /// sees the same terms and sides at every later record.
    pub(crate) fn fold_linear_row_logged(&mut self, r_idx: usize) -> Option<working::BoundUpdate> {
        let (update, folded_fixed) = self.fold_row(r_idx)?;
        let shadow = self
            .form
            .rows
            .get(r_idx)
            .is_some_and(|row| row.shadow_of_indicator.is_some());
        if folded_fixed
            && !shadow
            && let Some(row) = self.row_ref(r_idx)
        {
            self.log.push_bookkeeping(record::Record::RowFolded { row });
        }
        Some(update)
    }

    /// Folds live row `r_idx`; the flag tells whether a fixed column left it.
    fn fold_row(&mut self, r_idx: usize) -> Option<(working::BoundUpdate, bool)> {
        let row = self.form.rows.get(r_idx)?;
        if !row.live {
            return None;
        }
        let mut fixed_sum = 0_i128;
        let mut kept = Vec::with_capacity(row.terms.len());
        let mut changed = false;
        let mut folded_fixed = false;

        for &(slot, coeff) in &row.terms {
            if coeff == 0 {
                changed = true;
                continue;
            }
            if let Some(val) = self.fixed_value(slot) {
                fixed_sum =
                    fixed_sum.checked_add(i128::from(coeff).checked_mul(i128::from(val))?)?;
                changed = true;
                folded_fixed = true;
            } else {
                kept.push((slot, coeff));
            }
        }

        if !changed {
            return Some((working::BoundUpdate::Unchanged, false));
        }
        let row = self.form.rows.get_mut(r_idx)?;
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
        let old_len = row.terms.len();
        let new_len = kept.len();
        let was_live = row.live;
        row.terms = kept;
        row.lower = next_lo;
        row.upper = next_hi;
        if was_live {
            self.form.live_nnz = self
                .form
                .live_nnz
                .saturating_sub(old_len)
                .saturating_add(new_len);
        }

        Some((working::BoundUpdate::Updated, folded_fixed))
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};
    use milp_model::kernel::structure;

    use crate::{emit, record, replay, working};

    #[test]
    fn replace_row_terms_keeps_row_inc_sorted() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 5).expect("x0");
        let x1 = b.add_integer(0, 5).expect("x1");
        let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        b.add_linear_domain(vec![(x0, 1)], domain::Range::AtMost(5), origin(0))
            .expect("r0");
        b.add_linear_domain(vec![(x1, 1)], domain::Range::AtMost(5), origin(1))
            .expect("r1");
        b.add_linear_domain(vec![(x1, 2)], domain::Range::AtMost(6), origin(2))
            .expect("r2");
        b.objective(vec![(x0, 1), (x1, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        assert_eq!(ws.inc.row_inc.get(x1.slot()).cloned(), Some(vec![1, 2]));

        // Replacing row 0 to include x1 must insert 0 in sorted position ahead of [1, 2].
        ws.replace_row_terms(0, vec![(0, 1), (1, 1)]);
        assert_eq!(ws.inc.row_inc.get(x1.slot()).cloned(), Some(vec![0, 1, 2]));

        // Replacing row 0 again with x1 must not duplicate 0.
        ws.replace_row_terms(0, vec![(0, 1), (1, 2)]);
        assert_eq!(ws.inc.row_inc.get(x1.slot()).cloned(), Some(vec![0, 1, 2]));
    }

    #[test]
    fn replace_row_terms_unsorted_fallback_keeps_row_inc_sorted_and_deduped() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 5).expect("x0");
        let x1 = b.add_integer(0, 5).expect("x1");
        let x2 = b.add_integer(0, 5).expect("x2");
        let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        b.add_linear_domain(vec![(x0, 1)], domain::Range::AtMost(5), origin(0))
            .expect("r0");
        b.add_linear_domain(vec![(x1, 1)], domain::Range::AtMost(5), origin(1))
            .expect("r1");
        b.add_linear_domain(vec![(x2, 1)], domain::Range::AtMost(5), origin(2))
            .expect("r2");
        b.objective(vec![(x0, 1), (x1, 1), (x2, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

        // Unsorted replacement terms force the fallback path; `row_inc` stays sorted and
        // deduplicated while `row.terms` itself is stored verbatim.
        let unsorted = vec![(2, 1), (0, 1), (1, 3)];
        ws.replace_row_terms(0, unsorted.clone());
        assert_eq!(
            ws.form.rows.first().map(|r| r.terms.as_slice()),
            Some(unsorted.as_slice())
        );
        assert_eq!(ws.inc.row_inc.get(x0.slot()).cloned(), Some(vec![0]));
        assert_eq!(ws.inc.row_inc.get(x1.slot()).cloned(), Some(vec![0, 1]));
        assert_eq!(ws.inc.row_inc.get(x2.slot()).cloned(), Some(vec![0, 2]));

        // Duplicate slot in `new_terms` also triggers the fallback path without duplicating `row_inc`
        // while keeping `row.terms` verbatim.
        let duped = vec![(1, 1), (1, 2), (2, 1)];
        ws.replace_row_terms(0, duped.clone());
        assert_eq!(
            ws.form.rows.first().map(|r| r.terms.as_slice()),
            Some(duped.as_slice())
        );
        assert_eq!(ws.inc.row_inc.get(x1.slot()).cloned(), Some(vec![0, 1]));
        assert_eq!(ws.inc.row_inc.get(x2.slot()).cloned(), Some(vec![0, 2]));
    }

    #[test]
    fn remove_columns_from_rows_batches_updates_and_preserves_live_nnz() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 5).expect("x0");
        let x1 = b.add_integer(0, 5).expect("x1");
        let x2 = b.add_integer(0, 5).expect("x2");
        let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        b.add_linear_domain(
            vec![(x0, 1), (x1, 2), (x2, 3)],
            domain::Range::AtMost(10),
            origin(0),
        )
        .expect("r0");
        b.add_linear_domain(vec![(x1, 1), (x2, 4)], domain::Range::AtMost(8), origin(1))
            .expect("r1");
        b.objective(vec![(x0, 1), (x1, 1), (x2, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        assert_eq!(ws.form.live_nnz, 5);
        ws.remove_columns_from_rows(&[
            u32::try_from(x0.slot()).expect("x0"),
            u32::try_from(x2.slot()).expect("x2"),
        ]);
        assert_eq!(ws.form.live_nnz, 2);
        assert_eq!(
            ws.form.rows.first().map(|r| r.terms.as_slice()),
            Some([(1_u32, 2_i64)].as_slice())
        );
        assert_eq!(
            ws.form.rows.get(1).map(|r| r.terms.as_slice()),
            Some([(1_u32, 1_i64)].as_slice())
        );
    }

    #[test]
    fn remove_columns_from_rows_covers_dirty_order_stale_inc_restore_and_retired_row() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 5).expect("x0");
        let x1 = b.add_integer(0, 5).expect("x1");
        let x2 = b.add_integer(0, 5).expect("x2");
        let x3 = b.add_integer(0, 5).expect("x3");
        let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        // r0: x0 + x3; r1: x1 + x3; r2: x0 + x2; r3: x3 (unrelated); r4: x0 + x1 + x3 (retired); r5: x1 + x3.
        b.add_linear_domain(vec![(x0, 1), (x3, 1)], domain::Range::AtMost(10), origin(0))
            .expect("r0");
        b.add_linear_domain(vec![(x1, 1), (x3, 1)], domain::Range::AtMost(10), origin(1))
            .expect("r1");
        b.add_linear_domain(vec![(x0, 1), (x2, 1)], domain::Range::AtMost(10), origin(2))
            .expect("r2");
        b.add_linear_domain(vec![(x3, 1)], domain::Range::AtMost(10), origin(3))
            .expect("r3");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x3, 1)],
            domain::Range::AtMost(10),
            origin(4),
        )
        .expect("r4");
        b.add_linear_domain(vec![(x1, 1), (x3, 1)], domain::Range::AtMost(10), origin(5))
            .expect("r5");
        b.objective(vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)])
            .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let s0 = u32::try_from(x0.slot()).expect("s0");
        let s1 = u32::try_from(x1.slot()).expect("s1");
        let s2 = u32::try_from(x2.slot()).expect("s2");
        let s3 = u32::try_from(x3.slot()).expect("s3");

        assert!(ws.retire_row(4));
        let expected_live_nnz_after_retire = ws
            .form
            .rows
            .iter()
            .filter(|r| r.live)
            .map(|r| r.terms.len())
            .sum::<usize>();
        assert_eq!(ws.form.live_nnz, expected_live_nnz_after_retire);

        // Single-element batch delegates to remove_column_from_rows, skips stale row 3, and restores row_inc.
        if let Some(inc) = ws.inc.row_inc.get_mut(x2.slot()) {
            inc.push(3);
            inc.push(4);
        }
        let expected_inc_x2 = ws.inc.row_inc.get(x2.slot()).cloned().expect("inc x2");
        ws.dirty.dirty_rows.clear();
        ws.dirty.row_in_queue.fill(false);
        ws.remove_columns_from_rows(&[s2]);
        assert_eq!(ws.inc.row_inc.get(x2.slot()), Some(&expected_inc_x2));
        assert_eq!(ws.dirty.dirty_rows, vec![2]);
        assert_eq!(
            ws.form.rows.get(2).map(|r| r.terms.as_slice()),
            Some([(s0, 1_i64)].as_slice())
        );

        // Multi-element batch with stale incidence on x0 pointing to r1 (only contains x1) and r3 (unrelated).
        // Because x0 is visited before x1, r1 is pushed to dirty_rows before x1's remaining row r5;
        // stale unrelated row r3 and retired row r4 are excluded from dirty_rows, while r4's terms still drop x0/x1.
        if let Some(inc) = ws.inc.row_inc.get_mut(x0.slot()) {
            *inc = vec![0, 1, 2, 3, 4];
        }
        let expected_inc_x0 = ws.inc.row_inc.get(x0.slot()).cloned().expect("inc x0");
        let expected_inc_x1 = ws.inc.row_inc.get(x1.slot()).cloned().expect("inc x1");
        ws.dirty.dirty_rows.clear();
        ws.dirty.row_in_queue.fill(false);
        ws.remove_columns_from_rows(&[s0, s1]);
        assert_eq!(ws.dirty.dirty_rows, vec![0, 1, 2, 5]);
        assert_eq!(ws.inc.row_inc.get(x0.slot()), Some(&expected_inc_x0));
        assert_eq!(ws.inc.row_inc.get(x1.slot()), Some(&expected_inc_x1));
        assert_eq!(
            ws.form.rows.get(4).map(|r| r.terms.as_slice()),
            Some([(s3, 1_i64)].as_slice())
        );
        let expected_live_nnz = ws
            .form
            .rows
            .iter()
            .filter(|r| r.live)
            .map(|r| r.terms.len())
            .sum::<usize>();
        assert_eq!(ws.form.live_nnz, expected_live_nnz);

        // Fresh fixture with reversed batch [s1, s0]: x1's rows [1, 4, 5] are visited before x0's
        // remaining rows [0, 2, 3], proving dirty_rows follows first-visit order [1, 5, 0, 2]
        // rather than ascending row index.
        let mut ws_rev = working::Working::from_problem(&prob, None, &mut clk).expect("ws_rev");
        assert!(ws_rev.retire_row(4));
        if let Some(inc) = ws_rev.inc.row_inc.get_mut(x0.slot()) {
            *inc = vec![0, 1, 2, 3, 4];
        }
        ws_rev.dirty.dirty_rows.clear();
        ws_rev.dirty.row_in_queue.fill(false);
        ws_rev.remove_columns_from_rows(&[s1, s0]);
        assert_eq!(ws_rev.dirty.dirty_rows, vec![1, 5, 0, 2]);
    }

    #[test]
    fn substitute_affine_column_with_objectives_declines_above_coeff_limit_and_i64_max() {
        let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let half_limit = 1_i64 << 45;

        // Case 1: Probing substitution would yield `3 * 2^45` in `(2^46, i64::MAX]`.
        let mut b1 = problem::builder::Builder::new();
        let z1 = b1.add_binary().expect("z1");
        let x1 = b1.add_integer(0, 4).expect("x1");
        b1.add_indicator(
            z1,
            problem::constraint::ActiveOn::Zero,
            problem::constraint::IndicatorMode::If,
            vec![(x1, 1)],
            problem::scalar::LinearRange::eq(0),
            origin(10),
        )
        .expect("ind0");
        b1.add_indicator(
            z1,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x1, 1)],
            problem::scalar::LinearRange::eq(2),
            origin(11),
        )
        .expect("ind1");
        b1.add_linear_domain(
            vec![(x1, 1), (z1, 1)],
            domain::Range::AtMost(10),
            origin(12),
        )
        .expect("lin");
        b1.objective(vec![(x1, half_limit), (z1, half_limit)])
            .expect("obj1");
        let prob1 = b1.build().expect("prob1");

        let mut clk1 =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut ws1 = working::Working::from_problem(&prob1, None, &mut clk1).expect("ws1");
        let z1_slot = u32::try_from(z1.slot()).expect("z1 slot");
        let x1_slot = u32::try_from(x1.slot()).expect("x1 slot");
        assert!(!ws1.substitute_affine_column_with_objectives(
            x1_slot,
            z1_slot,
            0,
            2,
            working::OpenGuardPolicy::EnforceOpen,
            &mut clk1,
        ));
        assert_eq!(
            ws1.form
                .objectives
                .first()
                .and_then(|o| o.terms.get(&z1_slot).copied()),
            Some(i128::from(half_limit))
        );

        let mut imps1 = structure::ImplicationTable::new();
        let _ = crate::tests::run_probing(
            &mut ws1,
            &mut imps1,
            space::Acceptance::Every,
            None,
            &mut clk1,
        )
        .expect("probing1");
        assert!(
            !ws1.log
                .records
                .iter()
                .any(|r| matches!(r, record::Record::ProbingAggregated { .. })),
            "probing aggregation must decline when objective coeff exceeds 2^46"
        );
        let _red1 = emit::emit_reduced(&ws1, &prob1, None, &mut clk1).expect("emit_reduced 1");
        let mut rclk1 =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        replay::verify_replay(&prob1, &ws1.log.records, None, &mut rclk1).expect("replay 1");

        // Case 2: Probing substitution would yield `2^46 * 2^45 = 2^91 > i64::MAX`.
        let mut b2 = problem::builder::Builder::new();
        let z2 = b2.add_binary().expect("z2");
        let x2 = b2.add_integer(0, half_limit).expect("x2");
        b2.add_indicator(
            z2,
            problem::constraint::ActiveOn::Zero,
            problem::constraint::IndicatorMode::If,
            vec![(x2, 1)],
            problem::scalar::LinearRange::eq(0),
            origin(20),
        )
        .expect("ind20");
        b2.add_indicator(
            z2,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x2, 1)],
            problem::scalar::LinearRange::eq(half_limit),
            origin(21),
        )
        .expect("ind21");
        b2.add_linear_domain(
            vec![(x2, 1), (z2, 1)],
            domain::Range::AtMost(domain::BOUND_LIMIT),
            origin(22),
        )
        .expect("lin2");
        b2.objective(vec![(x2, domain::COEFFICIENT_LIMIT)])
            .expect("obj2");
        let prob2 = b2.build().expect("prob2");

        let mut clk2 =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk2).expect("ws2");
        let z2_slot = u32::try_from(z2.slot()).expect("z2 slot");
        let x2_slot = u32::try_from(x2.slot()).expect("x2 slot");
        assert!(!ws2.substitute_affine_column_with_objectives(
            x2_slot,
            z2_slot,
            0,
            half_limit,
            working::OpenGuardPolicy::EnforceOpen,
            &mut clk2,
        ));
        let mut imps2 = structure::ImplicationTable::new();
        let _ = crate::tests::run_probing(
            &mut ws2,
            &mut imps2,
            space::Acceptance::Every,
            None,
            &mut clk2,
        )
        .expect("probing2");
        assert!(
            !ws2.log
                .records
                .iter()
                .any(|r| matches!(r, record::Record::ProbingAggregated { .. })),
            "probing aggregation must decline when objective coeff exceeds i64::MAX"
        );
        let _red2 = emit::emit_reduced(&ws2, &prob2, None, &mut clk2).expect("emit_reduced 2");
        let mut rclk2 =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        replay::verify_replay(&prob2, &ws2.log.records, None, &mut rclk2).expect("replay 2");
    }

    #[test]
    fn substitute_affine_column_skips_stale_protected_row_inc() {
        let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 5).expect("x0");
        let x1 = b.add_integer(0, 5).expect("x1");
        let x2 = b.add_integer(0, 5).expect("x2");
        b.add_linear_domain(vec![(x0, 1), (x2, 1)], domain::Range::AtMost(5), origin(0))
            .expect("r0");
        b.add_linear_domain(vec![(x1, 1)], domain::Range::AtMost(4), origin(1))
            .expect("r1_protected");
        b.objective(vec![(x0, 1), (x1, 1), (x2, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        if let Some(row1) = ws.form.rows.get_mut(1) {
            row1.guard = working::Guard::Protected;
        }
        // Inject stale reference to protected row 1 into x0's incidence list.
        if let Some(inc) = ws.inc.row_inc.get_mut(x0.slot()) {
            inc.push(1);
        }
        assert!(ws.substitute_affine_column_in_rows(
            u32::try_from(x0.slot()).expect("x0"),
            u32::try_from(x2.slot()).expect("x2"),
            0,
            1,
            working::OpenGuardPolicy::EnforceOpen,
            &mut clk,
        ));
    }
}
