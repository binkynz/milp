//! Sparse `O(deg)` branch propagation over arbitrary linear, indicator, and cardinality rows.
//!
//! Replaces small-row (`terms <= 8`) approximations with incremental `O(deg)` watched/residual
//! `min_act`/`max_act` branch propagation across linear constraints of arbitrary length,
//! native indicators (`ActiveOn::{Zero, One}`), native cardinalities (`AtMost`, `AtLeast`,
//! `Equal`), and implication edges (used by both [`super::probing`] and [`super::cover`]).
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

mod propagate;
pub(crate) mod stamp;

use milp_core::{clock, domain, problem, util};

use super::{disjunctive_eval, math, working};

/// Tentative bound tightening derived inside one branch propagation run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BranchChange {
    /// Column slot tightened.
    pub col: u32,
    /// Tightened lower bound.
    pub lower: i64,
    /// Tightened upper bound.
    pub upper: i64,
}

/// Result of propagating one tentative binary literal branch `col = val`.
#[derive(Clone, Debug)]
pub enum BranchOutcome {
    /// Propagation finished without conflict under current bounds.
    Feasible {
        /// All columns tightened relative to global working boxes during this branch.
        changes: Vec<BranchChange>,
    },
    /// Constraint/cardinality/indicator conflict proved `col = val` infeasible.
    Infeasible {
        /// Optional witness constraint triggering the conflict.
        witness: Option<problem::constraint::Id>,
    },
    /// Active deterministic budget frame or cancellation token interrupted propagation.
    Interrupted,
}

/// Scratch state for incremental row-span refreshes and local implication collection.
struct RowRefreshState {
    touched_rows: Vec<usize>,
    refresh_row_stamp: Vec<u32>,
    cur_refresh_stamp: u32,
    implied_buf: Vec<(u32, domain::Side, i64)>,
}

/// Reusable sparse incremental workspace supporting O(deg) branch propagation.
pub struct SparseBranchEngine {
    num_cols: usize,
    base_row_spans: Vec<Option<math::Span>>,
    /// Term-step bound per base row; may overestimate after global bounds shrink.
    base_max_steps: Vec<i128>,
    /// Stamp-isolated column bound overrides and queue for zero-allocation rollback.
    cols: stamp::StampedColBounds,
    /// Incremental row residual spans under the current branch.
    rows: stamp::StampedRowSpans,
    /// Row-refresh deduplication and local implied-bound scratch buffers.
    refresh: RowRefreshState,
    /// Global working bounds snapshot synchronized with `base_row_spans`.
    base_bounds: stamp::ColBoundSnapshot,
}

impl SparseBranchEngine {
    /// Precomputes base `O(nnz)` spans and allocates stamped O(deg) scratch buffers.
    pub fn new(ws: &working::Working, clock: &mut clock::DetClock) -> Self {
        let num_cols = ws.cols.boxes.len();
        let num_rows = ws.form.rows.len();
        let mut base_row_spans = Vec::with_capacity(num_rows);
        let mut base_max_steps = Vec::with_capacity(num_rows);
        let mut scan_ops = util::sat_u64(num_cols);
        for row in &ws.form.rows {
            if row.live {
                scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                base_row_spans.push(math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens));
                base_max_steps.push(disjunctive_eval::base_max_step(ws, &row.terms));
            } else {
                base_row_spans.push(None);
                base_max_steps.push(i128::MAX);
            }
        }
        clock.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));

        let flushed = stamp::ColBoundSnapshot::from_working(ws);
        let base_bounds = flushed.clone();

        Self {
            num_cols,
            base_row_spans,
            base_max_steps,
            cols: stamp::StampedColBounds::new(num_cols, flushed),
            rows: stamp::StampedRowSpans::new(num_rows),
            refresh: RowRefreshState {
                touched_rows: Vec::new(),
                refresh_row_stamp: vec![0; num_rows],
                cur_refresh_stamp: 0,
                implied_buf: Vec::new(),
            },
            base_bounds,
        }
    }

    fn ensure_col_capacity(&mut self, ws: &working::Working) {
        let new_cols = ws.cols.boxes.len();
        if new_cols <= self.num_cols {
            return;
        }
        self.cols.extend_from_working(ws, self.num_cols);
        self.base_bounds.extend_from_working(ws, self.num_cols);
        self.num_cols = new_cols;
    }

    fn ensure_row_capacity(&mut self, num_rows: usize) {
        self.rows.ensure_capacity(num_rows);
        if self.refresh.refresh_row_stamp.len() < num_rows {
            self.refresh.refresh_row_stamp.resize(num_rows, 0);
        }
    }

    /// Refreshes global baseline snapshots after `ws` domains or rows change permanently.
    pub fn refresh_base(&mut self, ws: &working::Working, clock: &mut clock::DetClock) {
        self.ensure_col_capacity(ws);
        self.base_row_spans.clear();
        self.base_max_steps.clear();
        let mut scan_ops = 0_u64;
        for row in &ws.form.rows {
            if row.live {
                scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                self.base_row_spans.push(math::Span::over(
                    &row.terms,
                    &ws.cols.boxes,
                    &ws.cols.opens,
                ));
                self.base_max_steps
                    .push(disjunctive_eval::base_max_step(ws, &row.terms));
            } else {
                self.base_row_spans.push(None);
                self.base_max_steps.push(i128::MAX);
            }
        }
        self.base_bounds.sync_from_working(ws);
        clock.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
        self.ensure_row_capacity(ws.form.rows.len());
    }

    /// Incrementally updates cached base row spans for columns whose global bounds changed
    /// (plus any newly appended rows) in `O(sum deg(c))` work units instead of `O(nnz)`.
    pub fn refresh_changed_cols(
        &mut self,
        ws: &working::Working,
        changed_cols: &[u32],
        clock: &mut clock::DetClock,
    ) {
        self.refresh_incremental(ws, changed_cols, &[], clock);
    }

    /// Incrementally updates cached base row spans for bound-changed columns, columns whose
    /// affine substitution rewrote incident linear rows, and any newly appended rows.
    pub fn refresh_incremental(
        &mut self,
        ws: &working::Working,
        changed_cols: &[u32],
        rewritten_cols: &[u32],
        clock: &mut clock::DetClock,
    ) {
        self.ensure_col_capacity(ws);
        let prev_rows = self.base_row_spans.len();
        let cur_rows = ws.form.rows.len();
        self.ensure_row_capacity(cur_rows);

        if self.refresh.cur_refresh_stamp >= u32::MAX - 2 {
            self.refresh.refresh_row_stamp.fill(0);
            self.refresh.cur_refresh_stamp = 0;
        }
        self.refresh.cur_refresh_stamp = self.refresh.cur_refresh_stamp.saturating_add(1);
        let cur_refresh = self.refresh.cur_refresh_stamp;

        let mut scan_ops = 0_u64;

        // 1. Compute base spans for any newly appended rows (e.g., binary equivalences).
        if cur_rows > prev_rows {
            for (offset, row) in ws
                .form
                .rows
                .get(prev_rows..cur_rows)
                .unwrap_or(&[])
                .iter()
                .enumerate()
            {
                let r_idx = prev_rows.saturating_add(offset);
                if let Some(st) = self.refresh.refresh_row_stamp.get_mut(r_idx) {
                    *st = cur_refresh;
                }
                if row.live {
                    scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                    self.base_row_spans.push(math::Span::over(
                        &row.terms,
                        &ws.cols.boxes,
                        &ws.cols.opens,
                    ));
                    self.base_max_steps
                        .push(disjunctive_eval::base_max_step(ws, &row.terms));
                } else {
                    self.base_row_spans.push(None);
                    self.base_max_steps.push(i128::MAX);
                }
            }
        }

        // 2. Recompute base spans once per unique row rewritten by affine column substitution.
        for &agg_slot in rewritten_cols {
            let Some(inc_rows) = ws.inc.row_inc.get(agg_slot as usize) else {
                continue;
            };
            for &r_idx in inc_rows {
                if self.refresh.refresh_row_stamp.get(r_idx).copied() == Some(cur_refresh) {
                    continue;
                }
                if let Some(st) = self.refresh.refresh_row_stamp.get_mut(r_idx) {
                    *st = cur_refresh;
                }
                let Some(row) = ws.form.rows.get(r_idx) else {
                    continue;
                };
                let next_span = if row.live {
                    scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                    math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens)
                } else {
                    None
                };
                if let Some(slot_span) = self.base_row_spans.get_mut(r_idx) {
                    *slot_span = next_span;
                }
                if let Some(step) = self.base_max_steps.get_mut(r_idx) {
                    *step = disjunctive_eval::base_max_step(ws, &row.terms);
                }
            }
        }

        // 3. Apply O(deg(c)) coefficient deltas across incident rows for bound-changed columns.
        for &c_slot in changed_cols {
            let c_idx = c_slot as usize;
            let (Some(&b), Some(&o)) = (ws.cols.boxes.get(c_idx), ws.cols.opens.get(c_idx)) else {
                continue;
            };
            let new_box = stamp::TentativeBound {
                lo: b.lower(),
                hi: b.upper(),
                lo_open: o.lower_open,
                hi_open: o.upper_open,
            };
            let Some(old_box) = self.base_bounds.get(c_idx) else {
                continue;
            };
            if old_box == new_box {
                continue;
            }
            self.base_bounds.set(c_idx, new_box);

            if let Some(inc_rows) = ws.inc.row_inc.get(c_idx) {
                for &r_idx in inc_rows {
                    if self.refresh.refresh_row_stamp.get(r_idx).copied() == Some(cur_refresh) {
                        continue;
                    }
                    let Some(row) = ws.form.rows.get(r_idx) else {
                        continue;
                    };
                    if !row.live {
                        if let Some(slot_span) = self.base_row_spans.get_mut(r_idx) {
                            *slot_span = None;
                        }
                        continue;
                    }
                    scan_ops = scan_ops.saturating_add(1);
                    let Some(coeff) = row
                        .terms
                        .binary_search_by_key(&c_slot, |&(s, _)| s)
                        .ok()
                        .and_then(|pos| row.terms.get(pos))
                        .map(|&(_, a)| a)
                    else {
                        continue;
                    };
                    if let Some(slot_span) = self.base_row_spans.get_mut(r_idx)
                        && let Some(span) = slot_span.as_mut()
                        && disjunctive_eval::apply_coeff_delta(
                            span,
                            coeff,
                            old_box.as_tuple(),
                            new_box.as_tuple(),
                        ) == disjunctive_eval::DeltaOutcome::Overflow
                    {
                        scan_ops = scan_ops.saturating_add(util::sat_u64(row.terms.len()));
                        *slot_span = math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens);
                        if let Some(st) = self.refresh.refresh_row_stamp.get_mut(r_idx) {
                            *st = cur_refresh;
                        }
                    }
                }
            }
        }

        if scan_ops > 0 || cur_rows > prev_rows {
            clock.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
        }
    }

    fn begin_branch(&mut self) {
        self.cols.begin_branch();
        self.rows.begin_branch();
        self.refresh.touched_rows.clear();
    }

    fn ensure_row_span(&mut self, r_idx: usize) -> Option<math::Span> {
        if self.rows.is_overflowed(r_idx) {
            return None;
        }
        if let Some(span) = self.rows.get_stamped(r_idx) {
            return Some(span);
        }
        let base = (*self.base_row_spans.get(r_idx)?)?;
        let max_step = self.base_max_steps.get(r_idx).copied();
        self.rows.store(r_idx, base, max_step.unwrap_or(i128::MAX));
        self.refresh.touched_rows.push(r_idx);

        Some(base)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::kernel;

    use crate::{record, working};

    fn build_mixed_dense_sparse_problem(n_rows: usize, n_cols: usize) -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let mut cols = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let cid = if c % 5 == 0 {
                b.add_binary().expect("bin")
            } else if c % 5 == 1 {
                b.add_integer(-10, 20).expect("int")
            } else if c % 5 == 2 {
                // Free lower, finite upper (tests open_least / open_most transitions).
                b.sided(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Finite(50),
                        problem::column::Integrality::Continuous,
                    )
                    .expect("col"),
                )
                .expect("free_lo")
            } else if c % 5 == 3 {
                // Finite lower, free upper.
                b.sided(
                    problem::column::Column::sided(
                        problem::column::Side::Finite(-20),
                        problem::column::Side::Free,
                        problem::column::Integrality::Continuous,
                    )
                    .expect("col"),
                )
                .expect("free_hi")
            } else {
                b.add_continuous(0, 100).expect("cont")
            };
            cols.push(cid);
        }
        // Row 0..n_rows-1: sparse 3-term rows touching distinct regions.
        for r in 0..n_rows.saturating_sub(1) {
            let c0 = cols.get(r % n_cols).copied().expect("c0");
            let c1 = cols.get((r * 3 + 1) % n_cols).copied().expect("c1");
            let c2 = cols.get((r * 7 + 2) % n_cols).copied().expect("c2");
            let mut terms = vec![(c0, 2_i64), (c1, -3_i64), (c2, 5_i64)];
            terms.sort_by_key(|&(id, _)| id.slot());
            terms.dedup_by(|a, b| {
                if a.0 == b.0 {
                    b.1 = b.1.saturating_add(a.1);
                    true
                } else {
                    false
                }
            });
            b.add_linear(
                terms,
                problem::scalar::LinearRange::between(-500_i64, 500_i64).expect("range"),
                problem::constraint::Origin::Model(tag),
            )
            .expect("sparse_row");
        }
        // Final dense row touching every column.
        let dense_terms: Vec<_> = cols
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, if i % 2 == 0 { 1_i64 } else { -2_i64 }))
            .collect();
        b.add_linear(
            dense_terms,
            problem::scalar::LinearRange::le(10_000_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("dense_row");

        b.add_level(
            problem::objective::Sense::Minimize,
            [(cols.first().copied().expect("c0"), 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        b.build().expect("prob")
    }

    #[test]
    fn refresh_changed_cols_matches_refresh_base_across_dense_and_sparse_scaling() {
        for &(n_rows, n_cols) in &[(16_usize, 12_usize), (64, 40), (200, 80)] {
            let prob = build_mixed_dense_sparse_problem(n_rows, n_cols);
            let mut clk_inc =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut clk_full =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws = working::Working::from_problem(&prob, None, &mut clk_inc).expect("ws");
            let imp = kernel::structure::ImplicationTable::new();

            let mut eng_inc = super::SparseBranchEngine::new(&ws, &mut clk_inc);
            let mut eng_full = super::SparseBranchEngine::new(&ws, &mut clk_full);

            // Tighten bounded binary, integer, and open-ended columns.
            let mut changed = Vec::new();
            for c in [0_u32, 1, 2, 3, 5] {
                if c < u32::try_from(n_cols).unwrap_or(0) {
                    let side = if c % 2 == 0 {
                        domain::Side::Lower
                    } else {
                        domain::Side::Upper
                    };
                    let val = if c % 5 == 0 { 1 } else { 4 };
                    if ws.tighten_bound(c, side, val, record::Fixing::Probed, None)
                        == working::BoundUpdate::Updated
                    {
                        changed.push(c);
                    }
                }
            }
            // Also append a synthetic binary equivalence row to test new-row extension.
            if n_cols >= 11 {
                ws.push_linear_row(working::WorkingRow {
                    terms: vec![(5, -1), (10, 1)],
                    lower: Some(0),
                    upper: Some(0),
                    live: true,
                    guard: working::Guard::Open,
                    origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                    orig_id: None,
                    shadow_of_indicator: None,
                });
            }

            let inc_before = clk_inc.spent_sub_ticks();
            eng_inc.refresh_changed_cols(&ws, &changed, &mut clk_inc);
            let inc_spent = clk_inc.spent_sub_ticks().saturating_sub(inc_before);

            let full_before = clk_full.spent_sub_ticks();
            eng_full.refresh_base(&ws, &mut clk_full);
            let full_spent = clk_full.spent_sub_ticks().saturating_sub(full_before);

            assert_eq!(
                eng_inc.base_row_spans, eng_full.base_row_spans,
                "incremental base spans must match full refresh_base for ({n_rows}x{n_cols})"
            );
            assert!(
                inc_spent <= full_spent,
                "incremental refresh ({inc_spent}) should not exceed full refresh ({full_spent}) for ({n_rows}x{n_cols})"
            );

            // Probe parity on remaining unfixed binary columns.
            for probe_col in (0..u32::try_from(n_cols).unwrap_or(0)).step_by(5) {
                if !ws.is_binary(probe_col) {
                    continue;
                }
                for val in [0_i64, 1_i64] {
                    let out_inc =
                        eng_inc.probe_branch(&ws, &imp, probe_col, val, None, &mut clk_inc);
                    let out_full =
                        eng_full.probe_branch(&ws, &imp, probe_col, val, None, &mut clk_full);
                    assert_eq!(
                        format!("{out_inc:?}"),
                        format!("{out_full:?}"),
                        "probe outcome mismatch on col {probe_col}={val} ({n_rows}x{n_cols})"
                    );
                }
            }
        }
    }

    #[test]
    fn refresh_changed_cols_charges_degree_proportional_scan_work() {
        // One low-degree column among 500 disjoint rows: incremental refresh must stay O(deg),
        // not O(nnz).
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let y = b.add_binary().expect("y");
        let x = b.add_integer(0, 10).expect("x");
        b.add_linear(
            [(y, 1_i64), (x, 1_i64)],
            problem::scalar::LinearRange::le(10_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("low_deg");
        let mut obj = vec![(y, 1_i64)];
        for _ in 0..500 {
            let a = b.add_integer(0, 10).expect("a");
            let c = b.add_integer(0, 10).expect("c");
            let d = b.add_integer(0, 10).expect("d");
            let e = b.add_integer(0, 10).expect("e");
            b.add_linear(
                [(a, 1_i64), (c, 2_i64), (d, 3_i64), (e, 4_i64)],
                problem::scalar::LinearRange::le(50_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("bg");
            obj.push((a, 1_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut eng_inc = super::SparseBranchEngine::new(&ws, &mut clk);
        let mut eng_full = super::SparseBranchEngine::new(&ws, &mut clk);

        let y_slot = u32::try_from(y.slot()).expect("y_slot");
        assert_eq!(
            ws.fix_column(y_slot, 1, record::Fixing::Probed, None),
            working::BoundUpdate::Updated
        );

        let inc_before = clk.spent_sub_ticks();
        eng_inc.refresh_changed_cols(&ws, &[y_slot], &mut clk);
        let inc_wu = clock::DetClock::sub_ticks_to_work_units(
            clk.spent_sub_ticks().saturating_sub(inc_before),
        );

        let full_before = clk.spent_sub_ticks();
        eng_full.refresh_base(&ws, &mut clk);
        let full_wu = clock::DetClock::sub_ticks_to_work_units(
            clk.spent_sub_ticks().saturating_sub(full_before),
        );

        assert_eq!(eng_inc.base_row_spans, eng_full.base_row_spans);
        assert!(
            inc_wu <= 2 && full_wu >= 100,
            "expected O(deg) inc_wu ({inc_wu}) << O(nnz) full_wu ({full_wu})"
        );
    }

    #[test]
    fn refresh_incremental_matches_refresh_base_with_affine_substitution() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let y = b.add_binary().expect("y");
        let x = b.add_integer(0, 10).expect("x");
        let z = b.add_integer(0, 10).expect("z");
        b.add_linear(
            [(y, 1_i64), (x, 2_i64), (z, 1_i64)],
            problem::scalar::LinearRange::le(18_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r0");
        b.add_linear(
            [(x, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::ge(-4_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(y, 1_i64), (x, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut eng_inc = super::SparseBranchEngine::new(&ws, &mut clk);
        let mut eng_full = super::SparseBranchEngine::new(&ws, &mut clk);

        let y_slot = u32::try_from(y.slot()).expect("y_slot");
        let x_slot = u32::try_from(x.slot()).expect("x_slot");
        let z_slot = u32::try_from(z.slot()).expect("z_slot");

        assert_eq!(
            ws.tighten_bound(z_slot, domain::Side::Upper, 6, record::Fixing::Probed, None),
            working::BoundUpdate::Updated
        );
        assert_eq!(
            ws.tighten_bound(x_slot, domain::Side::Lower, 2, record::Fixing::Probed, None),
            working::BoundUpdate::Updated
        );
        assert_eq!(
            ws.tighten_bound(x_slot, domain::Side::Upper, 5, record::Fixing::Probed, None),
            working::BoundUpdate::Updated
        );
        assert!(ws.substitute_affine_column_with_objectives(
            x_slot,
            y_slot,
            2,
            3,
            working::OpenGuardPolicy::EnforceOpen,
            &mut clk,
        ));

        eng_inc.refresh_incremental(&ws, &[z_slot, x_slot], &[x_slot], &mut clk);
        eng_full.refresh_base(&ws, &mut clk);

        assert_eq!(eng_inc.base_row_spans, eng_full.base_row_spans);
    }

    #[test]
    fn refresh_incremental_stamps_row_on_overflow_to_prevent_double_apply() {
        const COEFF: i64 = 9_000_000_000_000_000_000;
        const B: i64 = domain::BOUND_LIMIT;
        const N_FIXED: usize = 2_098;
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        // Column order ensures term order (x0, x2, z_0..z_2097, x1).
        let x0 = b
            .sided(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(0),
                    problem::column::Integrality::Continuous,
                )
                .expect("x0"),
            )
            .expect("add x0");
        let x2 = b
            .sided(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(-B),
                    problem::column::Integrality::Continuous,
                )
                .expect("x2"),
            )
            .expect("add x2");
        let mut terms = Vec::with_capacity(N_FIXED + 3);
        terms.push((x0, 1_i64));
        terms.push((x2, 1_i64));
        for _ in 0..N_FIXED {
            let z = b.add_continuous(B, B).expect("z");
            terms.push((z, 1_i64));
        }
        let x1 = b.add_continuous(0, B).expect("x1");
        terms.push((x1, 1_i64));
        b.add_linear(
            terms,
            problem::scalar::LinearRange::le(i64::MAX),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Simulate aggregated row coefficients within i64 whose sum nears i128::MAX.
        if let Some(row) = ws.form.rows.get_mut(0) {
            for (slot, coeff) in &mut row.terms {
                if *slot != 0 {
                    *coeff = COEFF;
                }
            }
        }
        let mut eng_inc = super::SparseBranchEngine::new(&ws, &mut clk);
        let mut eng_full = super::SparseBranchEngine::new(&ws, &mut clk);

        let init_span = eng_inc
            .base_row_spans
            .first()
            .copied()
            .flatten()
            .expect("initial span");
        assert_eq!(init_span.open_least, 2);

        let x1_slot = u32::try_from(x1.slot()).expect("x1_slot");
        let x2_slot = u32::try_from(x2.slot()).expect("x2_slot");
        assert_eq!(
            ws.tighten_bound(
                x1_slot,
                domain::Side::Lower,
                B,
                record::Fixing::Probed,
                None
            ),
            working::BoundUpdate::Updated
        );
        assert_eq!(
            ws.tighten_bound(
                x2_slot,
                domain::Side::Lower,
                -B,
                record::Fixing::Probed,
                None
            ),
            working::BoundUpdate::Updated
        );

        // x1 overflows i128::MAX and falls back to Span::over using post-batch bounds;
        // x2 must NOT re-apply its delta onto that recomputed span.
        eng_inc.refresh_incremental(&ws, &[x1_slot, x2_slot], &[], &mut clk);
        eng_full.refresh_base(&ws, &mut clk);

        assert_eq!(eng_inc.base_row_spans, eng_full.base_row_spans);
        let post_span = eng_inc
            .base_row_spans
            .first()
            .copied()
            .flatten()
            .expect("post span");
        assert_eq!(post_span.open_least, 1);
    }
}
