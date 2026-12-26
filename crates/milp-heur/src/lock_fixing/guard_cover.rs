//! Guard-to-hub clique coverage tracker for lock-based fixing heuristics.

use milp_core::{clock, util};
use milp_model::kernel::{model, structure, trail};

use crate::{adapter_budget, verify};

pub(super) struct GuardCoverTracker {
    pub(super) hub_enable_val: Vec<Option<i64>>,
    pub(super) hub_rows: Vec<Vec<usize>>,
    pub(super) hub_cols: Vec<usize>,
    pub(super) row_covered: Vec<usize>,
    pub(super) hub_active: Vec<bool>,
    pub(super) uncovered_rows: usize,
    pub(super) undo_log: Vec<(usize, usize)>,
    pub(super) hub_undo: Vec<(usize, usize)>,
    pub(super) base_entries_len: usize,
    pub(super) synced_entries: usize,
}

/// Linear rows of every column.
fn linear_degrees(km: &model::Model, clock: &mut clock::DetClock) -> Vec<usize> {
    let mut degs = vec![0_usize; km.num_cols()];
    let mut scan = adapter_budget::BatchedScan::new(16);
    for (c, (spec, deg)) in km.columns().iter().zip(&mut degs).enumerate() {
        if (c & 63) == 0 && clock.is_frame_expired() {
            break;
        }
        scan.add(1, clock);
        *deg = km.col_linear_entries(spec.id).len();
    }
    scan.flush(clock);

    degs
}

/// Picks for each guard column the hub of highest degree that one of its values requires.
struct GuardPicker {
    degs: Vec<usize>,
    /// Guard value, hub, and the hub value it requires.
    guard_of: Vec<Option<(i64, usize, i64)>>,
    best_hub_deg: Vec<usize>,
}

impl GuardPicker {
    fn new(degs: Vec<usize>) -> Self {
        Self {
            guard_of: vec![None; degs.len()],
            best_hub_deg: vec![0; degs.len()],
            degs,
        }
    }

    fn deg(&self, col: usize) -> usize {
        self.degs.get(col).copied().unwrap_or(0)
    }

    /// Offers `u_col = u_en` as the hub that `x_col = x_en` requires.
    fn register(&mut self, x_col: usize, x_en: i64, u_col: usize, u_en: i64) {
        let u_deg = self.deg(u_col);
        if u_deg > self.best_hub_deg.get(x_col).copied().unwrap_or(0)
            && let Some(bd) = self.best_hub_deg.get_mut(x_col)
            && let Some(slot) = self.guard_of.get_mut(x_col)
        {
            *bd = u_deg;
            *slot = Some((x_en, u_col, u_en));
        }
    }

    /// Reads two-member cliques; the column of higher degree is the hub.
    fn add_cliques(
        &mut self,
        st: &structure::Structure,
        scan: &mut adapter_budget::BatchedScan,
        clock: &mut clock::DetClock,
    ) {
        let pol_val = |pol: structure::BinaryPolarity| match pol {
            structure::BinaryPolarity::Zero => 0_i64,
            structure::BinaryPolarity::One => 1_i64,
        };
        for (idx, clq) in st.cliques.records().iter().enumerate() {
            if (idx & 63) == 0 && clock.is_frame_expired() {
                break;
            }
            scan.add(1, clock);
            if clq.members.len() != 2 {
                continue;
            }
            let (Some(m0), Some(m1)) = (clq.members.first(), clq.members.get(1)) else {
                continue;
            };
            let c0 = m0.column.slot();
            let c1 = m1.column.slot();
            let (d0, d1) = (self.deg(c0), self.deg(c1));
            if d1 > d0 {
                self.register(c0, pol_val(m0.polarity), c1, pol_val(m1.polarity.negated()));
            } else if d0 > d1 {
                self.register(c1, pol_val(m1.polarity), c0, pol_val(m0.polarity.negated()));
            }
        }
    }

    /// Reads implications between binaries towards a column of higher degree.
    fn add_implications(
        &mut self,
        km: &model::Model,
        st: &structure::Structure,
        scan: &mut adapter_budget::BatchedScan,
        clock: &mut clock::DetClock,
    ) {
        let cols = km.columns();
        for (idx, edge) in st.implications.edges().iter().enumerate() {
            if (idx & 63) == 0 && clock.is_frame_expired() {
                break;
            }
            scan.add(1, clock);
            let x_col = edge.trigger.column.slot();
            let u_col = edge.implied.column.slot();
            if x_col == u_col
                || !cols.get(x_col).is_some_and(|s| s.binary)
                || !cols.get(u_col).is_some_and(|s| s.binary)
            {
                continue;
            }
            if self.deg(u_col) <= self.deg(x_col) {
                continue;
            }
            if let (Some(x_en), Some(u_en)) = (
                verify::binary_literal_value(edge.trigger),
                verify::binary_literal_value(edge.implied),
            ) {
                self.register(x_col, x_en, u_col, u_en);
            }
        }
    }
}

/// Covering rows that each hub's guards could satisfy, by tracked row index.
struct HubRows {
    enable_val: Vec<Option<i64>>,
    rows: Vec<Vec<usize>>,
    num_tracked: usize,
}

impl HubRows {
    fn collect(
        km: &model::Model,
        guard_of: &[Option<(i64, usize, i64)>],
        clock: &mut clock::DetClock,
    ) -> Self {
        let ncols = km.num_cols();
        let mut hubs = Self {
            enable_val: vec![None; ncols],
            rows: vec![Vec::new(); ncols],
            num_tracked: 0,
        };
        let mut row_to_tracked: Vec<Option<usize>> = vec![None; km.num_linear()];
        let mut scan = adapter_budget::BatchedScan::new(8);
        for (x_col, guard_opt) in guard_of.iter().enumerate() {
            if clock.is_frame_expired() {
                break;
            }
            let Some((x_en, u_col, u_en)) = *guard_opt else {
                continue;
            };
            let Some(x_spec) = km.columns().get(x_col) else {
                continue;
            };
            let entries = km.col_linear_entries(x_spec.id);
            for entry in entries {
                let pushes_up = (entry.coeff > 0 && x_en == 1) || (entry.coeff < 0 && x_en == 0);
                if !pushes_up {
                    continue;
                }
                let Some(row) = km.linear_rows().get(entry.row_slot) else {
                    continue;
                };
                let (lo_r, _) = row.range.bounds();
                if !lo_r.is_some_and(|l| l > 0) {
                    continue;
                }
                let existing = hubs.enable_val.get(u_col).copied().flatten();
                if existing.is_some_and(|v| v != u_en) {
                    continue;
                }
                if existing.is_none()
                    && let Some(slot) = hubs.enable_val.get_mut(u_col)
                {
                    *slot = Some(u_en);
                }
                let Some(tracked) = row_to_tracked.get_mut(entry.row_slot) else {
                    continue;
                };
                let tr = *tracked.get_or_insert_with(|| {
                    let id = hubs.num_tracked;
                    hubs.num_tracked = hubs.num_tracked.saturating_add(1);
                    id
                });
                if let Some(list) = hubs.rows.get_mut(u_col) {
                    list.push(tr);
                }
            }
            scan.add(entries.len().max(1), clock);
        }
        scan.flush(clock);

        hubs
    }

    /// Drops hubs with fewer than two rows, and every hub left once the frame expires. Returns the
    /// columns that remain hubs.
    fn prune(&mut self, clock: &mut clock::DetClock) -> Vec<usize> {
        let mut hub_cols = Vec::new();
        let mut scan = adapter_budget::BatchedScan::new(8);
        for (u, (list, enable_val)) in self.rows.iter_mut().zip(&mut self.enable_val).enumerate() {
            if clock.is_frame_expired() {
                list.clear();
                *enable_val = None;
                continue;
            }
            let list_len = list.len();
            let mut ops = 1_usize;
            if list_len > 1 {
                let lg = usize::try_from(usize::BITS.saturating_sub(list_len.leading_zeros()))
                    .unwrap_or(1)
                    .max(1);
                ops = list_len.saturating_mul(lg);
                list.sort_unstable();
                list.dedup();
            }
            if list.len() < 2 {
                list.clear();
                *enable_val = None;
            } else {
                hub_cols.push(u);
                ops = ops.saturating_add(list.len());
            }
            scan.add(ops, clock);
        }
        scan.flush(clock);

        hub_cols
    }
}

impl GuardCoverTracker {
    pub(super) fn build(
        km: &model::Model,
        st: &structure::Structure,
        clock: &mut clock::DetClock,
    ) -> Self {
        let mut picker = GuardPicker::new(linear_degrees(km, clock));
        let mut scan = adapter_budget::BatchedScan::new(8);
        picker.add_cliques(st, &mut scan, clock);
        picker.add_implications(km, st, &mut scan, clock);
        scan.flush(clock);
        let mut hubs = HubRows::collect(km, &picker.guard_of, clock);
        let hub_cols = hubs.prune(clock);

        Self {
            hub_enable_val: hubs.enable_val,
            hub_rows: hubs.rows,
            hub_cols,
            row_covered: vec![0; hubs.num_tracked],
            hub_active: vec![false; km.num_cols()],
            uncovered_rows: hubs.num_tracked,
            undo_log: Vec::new(),
            hub_undo: Vec::new(),
            base_entries_len: 0,
            synced_entries: 0,
        }
    }

    pub(super) fn is_hub(&self, col: usize) -> bool {
        self.hub_enable_val.get(col).copied().flatten().is_some()
    }

    /// Resets coverage to `base_trail` and returns the elements touched: both dense
    /// tables cleared, one per hub column inspected, and one per hub row re-covered.
    pub(super) fn reset_and_sync(&mut self, base_trail: &trail::Trail) -> u64 {
        let mut touched = self
            .row_covered
            .len()
            .saturating_add(self.hub_active.len())
            .saturating_add(self.hub_cols.len());
        self.row_covered.fill(0);
        self.hub_active.fill(false);
        self.uncovered_rows = self.row_covered.len();
        self.undo_log.clear();
        self.hub_undo.clear();
        self.base_entries_len = base_trail.entries().len();
        self.synced_entries = self.base_entries_len;

        for &u in &self.hub_cols {
            let Some(ev) = self.hub_enable_val.get(u).copied().flatten() else {
                continue;
            };
            let fixed_en = base_trail
                .boxes()
                .get(u)
                .copied()
                .and_then(trail::ColBox::fixed_value)
                == Some(ev);
            if fixed_en {
                if let Some(ha) = self.hub_active.get_mut(u) {
                    *ha = true;
                }
                if let Some(rows) = self.hub_rows.get(u) {
                    touched = touched.saturating_add(rows.len());
                    for &tr in rows {
                        if let Some(cnt) = self.row_covered.get_mut(tr) {
                            if *cnt == 0 {
                                self.uncovered_rows = self.uncovered_rows.saturating_sub(1);
                            }
                            *cnt = cnt.saturating_add(1);
                        }
                    }
                }
            }
        }

        util::sat_u64(touched)
    }

    pub(super) fn on_rollback(&mut self, new_len: usize) {
        self.synced_entries = self.synced_entries.min(new_len);
    }

    pub(super) fn sync_from_trail(
        &mut self,
        cur_trail: &trail::Trail,
        clock: &mut clock::DetClock,
    ) {
        if self.hub_cols.is_empty() {
            return;
        }
        let entries = cur_trail.entries();
        let mut ops = 1_usize;
        let unwind_to = entries.len().min(self.synced_entries);
        if self
            .undo_log
            .last()
            .is_some_and(|&(e_idx, _)| e_idx >= unwind_to)
            || self
                .hub_undo
                .last()
                .is_some_and(|&(e_idx, _)| e_idx >= unwind_to)
        {
            let target = unwind_to.max(self.base_entries_len);
            while let Some(&(e_idx, tr)) = self.undo_log.last() {
                if e_idx < target {
                    break;
                }
                self.undo_log.pop();
                ops = ops.saturating_add(1);
                if let Some(cnt) = self.row_covered.get_mut(tr) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.uncovered_rows = self.uncovered_rows.saturating_add(1);
                    }
                }
            }
            while let Some(&(e_idx, u)) = self.hub_undo.last() {
                if e_idx < target {
                    break;
                }
                self.hub_undo.pop();
                ops = ops.saturating_add(1);
                if let Some(ha) = self.hub_active.get_mut(u) {
                    *ha = false;
                }
            }
            self.synced_entries = target;
        }

        for (offset, entry) in entries
            .get(self.synced_entries..)
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            let e_idx = self.synced_entries.saturating_add(offset);
            ops = ops.saturating_add(1);
            let u = entry.column.slot();
            let Some(ev) = self.hub_enable_val.get(u).copied().flatten() else {
                continue;
            };
            if self.hub_active.get(u).copied().unwrap_or(false) {
                continue;
            }
            let is_enabled =
                cur_trail.box_of(entry.column).and_then(|b| b.fixed_value()) == Some(ev);
            if is_enabled {
                if let Some(ha) = self.hub_active.get_mut(u) {
                    *ha = true;
                }
                self.hub_undo.push((e_idx, u));
                if let Some(rows) = self.hub_rows.get(u) {
                    ops = ops.saturating_add(rows.len());
                    for &tr in rows {
                        if let Some(cnt) = self.row_covered.get_mut(tr) {
                            if *cnt == 0 {
                                self.uncovered_rows = self.uncovered_rows.saturating_sub(1);
                            }
                            *cnt = cnt.saturating_add(1);
                            self.undo_log.push((e_idx, tr));
                        }
                    }
                }
            }
        }
        self.synced_entries = entries.len();
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
        );
    }

    pub(super) fn pick_best_guard(
        &self,
        pos_of_col: &[Option<usize>],
        min_pos: usize,
        cur_trail: &trail::Trail,
        km: &model::Model,
        clock: &mut clock::DetClock,
    ) -> Option<(usize, i64)> {
        if self.uncovered_rows == 0 || self.hub_cols.is_empty() {
            return None;
        }
        let mut best: Option<(usize, usize, i64)> = None;
        let mut ops = 0_usize;

        for &u in &self.hub_cols {
            let Some(u_pos) = pos_of_col.get(u).copied().flatten() else {
                continue;
            };
            if u_pos < min_pos {
                continue;
            }
            let Some(ev) = self.hub_enable_val.get(u).copied().flatten() else {
                continue;
            };
            let Some(spec) = km.columns().get(u) else {
                continue;
            };
            let Some(cbox) = cur_trail.box_of(spec.id) else {
                continue;
            };
            let (lo, hi) = verify::box_bounds_i64(&cbox);
            if lo >= hi || !verify::in_endpoint_box_i64(cbox.lower, cbox.upper, ev) {
                continue;
            }
            let rows = self.hub_rows.get(u).map_or(&[][..], Vec::as_slice);
            ops = ops.saturating_add(rows.len());
            let cov = rows
                .iter()
                .filter(|&&tr| self.row_covered.get(tr).copied().unwrap_or(1) == 0)
                .count();
            if cov > 0
                && best.is_none_or(|(best_cov, best_pos, _)| {
                    cov > best_cov || (cov == best_cov && u_pos < best_pos)
                })
            {
                best = Some((cov, u_pos, ev));
            }
        }
        clock.record(
            clock::CounterFamily::Polish,
            u64::try_from(ops.div_ceil(16).max(1)).unwrap_or(1),
        );

        best.map(|(_, pos, ev)| (pos, ev))
    }
}
