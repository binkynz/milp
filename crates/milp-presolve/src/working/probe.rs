//! Bounded propagation engine and scratch buffers for binary variable probing.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};

use crate::implied;
use crate::scheduler;
use crate::working::{rewrite, row as working_row};

/// Result of propagating one fixed trial branch `(column = value)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BranchOutcome {
    Infeasible {
        witness_row: Option<row::Id>,
    },
    Feasible {
        changes: Vec<(u32, domain::Bounds, working_row::Open)>,
        propagated_rows: u64,
    },
    Interrupted,
}

/// Reusable domain scratchpad buffers shared across repeated probe branch checks.
pub(crate) struct ProbeScratch {
    boxes: Vec<domain::Bounds>,
    opens: Vec<working_row::Open>,
    changed_mark: Vec<u8>,
    changed_list: Vec<u32>,
    dirty_mark: Vec<u8>,
    dirty_heap: BinaryHeap<Reverse<u32>>,
}

impl ProbeScratch {
    pub(crate) fn from_base(
        base_boxes: &[domain::Bounds],
        base_opens: &[working_row::Open],
    ) -> Self {
        Self {
            boxes: base_boxes.to_vec(),
            opens: base_opens.to_vec(),
            changed_mark: vec![0; base_boxes.len()],
            changed_list: Vec::new(),
            dirty_mark: Vec::new(),
            dirty_heap: BinaryHeap::new(),
        }
    }

    fn mark_changed(&mut self, slot: u32) {
        let Ok(idx) = usize::try_from(slot) else {
            return;
        };
        if let Some(flag) = self.changed_mark.get_mut(idx)
            && *flag == 0
        {
            *flag = 1;
            self.changed_list.push(slot);
        }
    }

    fn push_dirty_row(&mut self, row_slot: u32) {
        let Ok(idx) = usize::try_from(row_slot) else {
            return;
        };
        if idx >= self.dirty_mark.len() {
            self.dirty_mark.resize(idx.saturating_add(1), 0);
        }
        if let Some(flag) = self.dirty_mark.get_mut(idx)
            && *flag == 0
        {
            *flag = 1;
            self.dirty_heap.push(Reverse(row_slot));
        }
    }

    fn pop_dirty_row(&mut self) -> Option<u32> {
        let Reverse(row_slot) = self.dirty_heap.pop()?;
        if let Ok(idx) = usize::try_from(row_slot)
            && let Some(flag) = self.dirty_mark.get_mut(idx)
        {
            *flag = 0;
        }
        Some(row_slot)
    }

    fn reset_dirty(&mut self) {
        while let Some(Reverse(r)) = self.dirty_heap.pop() {
            if let Ok(idx) = usize::try_from(r)
                && let Some(flag) = self.dirty_mark.get_mut(idx)
            {
                *flag = 0;
            }
        }
    }

    pub(crate) fn sync_column(
        &mut self,
        col_slot: u32,
        base_boxes: &[domain::Bounds],
        base_opens: &[working_row::Open],
    ) {
        let Ok(idx) = usize::try_from(col_slot) else {
            return;
        };
        if let (Some(dst), Some(&src)) = (self.boxes.get_mut(idx), base_boxes.get(idx)) {
            *dst = src;
        }
        if let (Some(dst), Some(&src)) = (self.opens.get_mut(idx), base_opens.get(idx)) {
            *dst = src;
        }
        if let Some(flag) = self.changed_mark.get_mut(idx) {
            *flag = 0;
        }
    }
}

/// Lightweight domain propagation scratchpad for probing without mutating the matrix.
pub(crate) struct ProbeEngine<'a> {
    rows: &'a [working_row::Row],
    by_column: &'a [Vec<(u32, i64)>],
    base_boxes: &'a [domain::Bounds],
    base_opens: &'a [working_row::Open],
    kinds: &'a [column::Integrality],
}

impl<'a> ProbeEngine<'a> {
    pub(crate) const fn new(
        rows: &'a [working_row::Row],
        by_column: &'a [Vec<(u32, i64)>],
        base_boxes: &'a [domain::Bounds],
        base_opens: &'a [working_row::Open],
        kinds: &'a [column::Integrality],
    ) -> Self {
        Self {
            rows,
            by_column,
            base_boxes,
            base_opens,
            kinds,
        }
    }

    pub(crate) fn probe_branch(
        &self,
        target: u32,
        value: i64,
        step_cap: u64,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> BranchOutcome {
        let mut scratch = ProbeScratch::from_base(self.base_boxes, self.base_opens);

        self.probe_branch_with_scratch(&mut scratch, target, value, step_cap, scheduler, cancel)
    }

    pub(crate) fn probe_branch_with_scratch(
        &self,
        scratch: &mut ProbeScratch,
        target: u32,
        value: i64,
        step_cap: u64,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> BranchOutcome {
        let Ok(target_idx) = usize::try_from(target) else {
            return BranchOutcome::Feasible {
                changes: Vec::new(),
                propagated_rows: 0,
            };
        };
        let Some(&orig_target_bounds) = self.base_boxes.get(target_idx) else {
            return BranchOutcome::Feasible {
                changes: Vec::new(),
                propagated_rows: 0,
            };
        };
        if !orig_target_bounds.contains(value) {
            return BranchOutcome::Infeasible { witness_row: None };
        }
        let Ok(fixed_bounds) = domain::Bounds::fixed(value) else {
            return BranchOutcome::Infeasible { witness_row: None };
        };

        scratch.changed_list.clear();
        scratch.dirty_heap.clear();
        if let Some(b) = scratch.boxes.get_mut(target_idx) {
            *b = fixed_bounds;
        }
        if let Some(o) = scratch.opens.get_mut(target_idx) {
            o.close(domain::Side::Lower);
            o.close(domain::Side::Upper);
        }
        scratch.mark_changed(target);
        if let Some(inc) = self.by_column.get(target_idx) {
            for &(row_slot, _) in inc {
                scratch.push_dirty_row(row_slot);
            }
        }

        let mut steps = 0_u64;
        let mut early_outcome: Option<BranchOutcome> = None;
        while let Some(row_slot) = scratch.pop_dirty_row() {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                early_outcome = Some(BranchOutcome::Interrupted);
                break;
            }
            if steps >= step_cap {
                break;
            }
            steps = steps.saturating_add(1);
            let Ok(row_idx) = usize::try_from(row_slot) else {
                continue;
            };
            let Some(listed) = self.rows.get(row_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() == working_row::Guard::Protected
                || listed.terms().len() > 1_024
            {
                continue;
            }
            let row_work = u64::try_from(listed.terms().len() / 8 + 1).unwrap_or(1);
            if !scheduler.record_work(row_work).is_running() {
                early_outcome = Some(BranchOutcome::Interrupted);
                break;
            }
            let Some(mut span) =
                working_row::Span::over(listed.terms(), &scratch.boxes, &scratch.opens)
            else {
                continue;
            };
            let (open_least, open_most) = span.open();
            if let Some(lo) = listed.lower()
                && open_most == 0
                && span.most() < lo
            {
                early_outcome = Some(BranchOutcome::Infeasible {
                    witness_row: Some(row::Id::new(row_slot)),
                });
                break;
            }
            if let Some(hi) = listed.upper()
                && open_least == 0
                && span.least() > hi
            {
                early_outcome = Some(BranchOutcome::Infeasible {
                    witness_row: Some(row::Id::new(row_slot)),
                });
                break;
            }
            for &(col_slot, coeff) in listed.terms() {
                if coeff == 0 {
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                let (Some(&col_bounds), Some(&col_open), Some(&col_kind)) = (
                    scratch.boxes.get(col_idx),
                    scratch.opens.get(col_idx),
                    self.kinds.get(col_idx),
                ) else {
                    continue;
                };
                let sides = implied::Implied::of(
                    &span,
                    (listed.lower(), listed.upper()),
                    coeff,
                    (col_bounds, col_open),
                    col_kind,
                );
                let mut cur_bounds = col_bounds;
                let mut cur_open = col_open;
                let mut updated = false;
                for implied_side in sides.into_iter().flatten() {
                    let (side, val) = implied_side;
                    let v = match rewrite::check_side_bound(cur_bounds, cur_open, side, val) {
                        rewrite::CheckedBound::Infeasible => {
                            early_outcome = Some(BranchOutcome::Infeasible {
                                witness_row: Some(row::Id::new(row_slot)),
                            });
                            break;
                        }
                        rewrite::CheckedBound::Skip => continue,
                        rewrite::CheckedBound::Apply(v) => v,
                    };
                    if let Some((next_b, next_o)) =
                        rewrite::narrow_box(cur_bounds, cur_open, side, v)
                    {
                        cur_bounds = next_b;
                        cur_open = next_o;
                        updated = true;
                    }
                }
                if early_outcome.is_some() {
                    break;
                }
                if updated {
                    let new_bounds = cur_bounds;
                    let new_open = cur_open;
                    if let Some(b) = scratch.boxes.get_mut(col_idx) {
                        *b = new_bounds;
                    }
                    if let Some(o) = scratch.opens.get_mut(col_idx) {
                        *o = new_open;
                    }
                    scratch.mark_changed(col_slot);
                    if span
                        .update_term(coeff, col_bounds, col_open, new_bounds, new_open)
                        .is_none()
                        && let Some(recomputed) =
                            working_row::Span::over(listed.terms(), &scratch.boxes, &scratch.opens)
                    {
                        span = recomputed;
                    }
                    if let Some(inc) = self.by_column.get(col_idx) {
                        for &(r, _) in inc {
                            if r != row_slot {
                                scratch.push_dirty_row(r);
                            }
                        }
                    }
                }
            }
            if early_outcome.is_some() {
                break;
            }
        }

        let outcome = match early_outcome {
            Some(early) => early,
            None => {
                scratch.changed_list.sort_unstable();
                let changes = scratch
                    .changed_list
                    .iter()
                    .copied()
                    .filter_map(|slot| {
                        let idx = usize::try_from(slot).ok()?;
                        let new_b = *scratch.boxes.get(idx)?;
                        let new_o = *scratch.opens.get(idx)?;
                        let orig_b = *self.base_boxes.get(idx)?;
                        let orig_o = *self.base_opens.get(idx)?;
                        (new_b != orig_b || new_o != orig_o || slot == target)
                            .then_some((slot, new_b, new_o))
                    })
                    .collect();

                BranchOutcome::Feasible {
                    changes,
                    propagated_rows: steps,
                }
            }
        };

        scratch.reset_dirty();
        for i in 0..scratch.changed_list.len() {
            if let Some(&slot) = scratch.changed_list.get(i) {
                scratch.sync_column(slot, self.base_boxes, self.base_opens);
            }
        }
        scratch.changed_list.clear();

        outcome
    }
}

/// Computes the combined feasible `(bounds, open)` across two feasible probe branches for each
/// column touched by both branches, relative to `base_boxes` / `base_opens`.
pub(crate) fn common_branch_tightenings(
    probe_col: u32,
    b0: &[(u32, domain::Bounds, working_row::Open)],
    b1: &[(u32, domain::Bounds, working_row::Open)],
    base_boxes: &[domain::Bounds],
    base_opens: &[working_row::Open],
) -> Vec<(u32, domain::Bounds, working_row::Open)> {
    // Fast two-pointer intersect on sorted branch deltas; falls back to linear lookup only if unordered.
    let b0_sorted = b0.windows(2).all(|w| matches!(w, [a, b] if a.0 < b.0));
    let b1_sorted = b1.windows(2).all(|w| matches!(w, [a, b] if a.0 < b.0));
    let mut map0: BTreeMap<u32, (domain::Bounds, working_row::Open)> = if b0_sorted && b1_sorted {
        BTreeMap::new()
    } else {
        b0.iter()
            .map(|&(slot, bounds, open)| (slot, (bounds, open)))
            .collect()
    };
    let mut out = Vec::new();
    let mut i0 = 0_usize;
    for &(slot, bounds1, open1) in b1 {
        if slot == probe_col {
            continue;
        }
        let Some((bounds0, open0)) = (if b0_sorted && b1_sorted {
            while let Some(&(s0, _, _)) = b0.get(i0) {
                if s0 >= slot {
                    break;
                }
                i0 += 1;
            }
            b0.get(i0)
                .filter(|&&(s0, _, _)| s0 == slot)
                .map(|&(_, b, o)| (b, o))
        } else {
            map0.remove(&slot)
        }) else {
            continue;
        };
        let Ok(idx) = usize::try_from(slot) else {
            continue;
        };
        let Some(&orig_b) = base_boxes.get(idx) else {
            continue;
        };
        let Some(&orig_o) = base_opens.get(idx) else {
            continue;
        };
        let both_lo_closed = !open0.is_lower_open() && !open1.is_lower_open();
        let both_hi_closed = !open0.is_upper_open() && !open1.is_upper_open();
        let mut next_lo = orig_b.lower();
        let mut next_hi = orig_b.upper();
        let mut next_lo_open = orig_o.is_lower_open();
        let mut next_hi_open = orig_o.is_upper_open();
        if both_lo_closed {
            let union_lo = bounds0.lower().min(bounds1.lower());
            if next_lo_open || union_lo > next_lo {
                next_lo = if next_lo_open {
                    union_lo
                } else {
                    next_lo.max(union_lo)
                };
                next_lo_open = false;
            }
        }
        if both_hi_closed {
            let union_hi = bounds0.upper().max(bounds1.upper());
            if next_hi_open || union_hi < next_hi {
                next_hi = if next_hi_open {
                    union_hi
                } else {
                    next_hi.min(union_hi)
                };
                next_hi_open = false;
            }
        }
        if next_hi_open && next_lo > next_hi {
            next_hi = domain::Bounds::LIMIT;
        }
        if next_lo_open && next_lo > next_hi {
            next_lo = -domain::Bounds::LIMIT;
        }
        let next_open = working_row::Open::new(
            working_row::SideFreedom::from_open(next_lo_open),
            working_row::SideFreedom::from_open(next_hi_open),
        );
        if let Ok(tightened) = domain::Bounds::new(next_lo, next_hi)
            && (tightened != orig_b || next_open != orig_o)
        {
            out.push((slot, tightened, next_open));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{column, row};

    use crate::scheduler;
    use crate::working::{probe, row as working_row};

    #[test]
    fn probe_branch_keeps_free_column_with_wide_derived_bound_feasible() {
        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);

        // b in [0, 1], z fixed at 2^53, x in [0, +inf) (`Free` upper).
        // Row: x - z - b >= 1 => when b = 0, x >= 2^53 + 1 (> Bounds::LIMIT).
        // Because x is Free above, b = 0 is FEASIBLE, not Infeasible!
        let boxes = vec![
            domain::Bounds::new(0, 1).unwrap(),
            domain::Bounds::fixed(domain::Bounds::LIMIT).unwrap(),
            domain::Bounds::new(0, domain::Bounds::LIMIT).unwrap(),
        ];
        let opens = vec![
            working_row::Open::new(
                working_row::SideFreedom::Bounded,
                working_row::SideFreedom::Bounded,
            ),
            working_row::Open::new(
                working_row::SideFreedom::Bounded,
                working_row::SideFreedom::Bounded,
            ),
            working_row::Open::new(
                working_row::SideFreedom::Bounded,
                working_row::SideFreedom::Free,
            ),
        ];
        let kinds = vec![
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Continuous,
        ];
        let rows = vec![working_row::Row::from_model(
            &row::Row::from_domain(
                vec![
                    (column::Id::new(0), -1),
                    (column::Id::new(1), -1),
                    (column::Id::new(2), 1),
                ],
                domain::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(0)),
            ),
            working_row::Guard::Open,
        )];
        let by_column = vec![vec![(0, -1)], vec![(0, -1)], vec![(0, 1)]];
        let engine = probe::ProbeEngine::new(&rows, &by_column, &boxes, &opens, &kinds);

        let outcome = engine.probe_branch(0, 0, 128, &mut sched, None);
        assert!(
            matches!(outcome, probe::BranchOutcome::Feasible { .. }),
            "wide bound on Free-upper column must remain feasible, got {outcome:?}"
        );
    }

    #[test]
    fn probe_branch_catches_non_i64_contradiction_against_finite_bound() {
        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);

        // b in [0, 1], z in [0, 2^45], y in [0, 10].
        // Row 0: z + 2^45 * b >= 2^45 => b = 0 forces z = 2^45.
        // Row 1: -2^45 * z + y >= 0 => with z = 2^45, y >= 2^90 (> i64::MAX), contradicting y <= 10.
        let coeff = 1_i64 << 45;
        let boxes = vec![
            domain::Bounds::new(0, 1).unwrap(),
            domain::Bounds::new(0, coeff).unwrap(),
            domain::Bounds::new(0, 10).unwrap(),
        ];
        let bounded = working_row::Open::new(
            working_row::SideFreedom::Bounded,
            working_row::SideFreedom::Bounded,
        );
        let opens = vec![bounded, bounded, bounded];
        let kinds = vec![
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Integer,
        ];
        let rows = vec![
            working_row::Row::from_model(
                &row::Row::from_domain(
                    vec![(column::Id::new(0), coeff), (column::Id::new(1), 1)],
                    domain::Range::AtLeast(coeff),
                    row::Origin::Model(row::Tag::new(0)),
                ),
                working_row::Guard::Open,
            ),
            working_row::Row::from_model(
                &row::Row::from_domain(
                    vec![(column::Id::new(1), -coeff), (column::Id::new(2), 1)],
                    domain::Range::AtLeast(0),
                    row::Origin::Model(row::Tag::new(0)),
                ),
                working_row::Guard::Open,
            ),
        ];
        let by_column = vec![vec![(0, coeff)], vec![(0, 1), (1, -coeff)], vec![(1, 1)]];
        let engine = probe::ProbeEngine::new(&rows, &by_column, &boxes, &opens, &kinds);

        let outcome = engine.probe_branch(0, 0, 128, &mut sched, None);
        assert!(
            matches!(outcome, probe::BranchOutcome::Infeasible { .. }),
            "exact i128 contradiction exceeding i64::MAX must be detected, got {outcome:?}"
        );
    }
}
