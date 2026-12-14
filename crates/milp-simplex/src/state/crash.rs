//! Lower-triangular structural crash basis.
//!
//! Deterministic column-singleton front peeling followed by a sparse Bixby column pass over
//! untouched rows (`[front, unplaced, bixby]` permuted upper triangularity), preferring
//! free/one-sided columns and equality/bounded rows under numerical pivot and dual-estimate guards.
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - Robert E. Bixby (1992). Implementing the simplex method: the initial basis. ORSA Journal on Computing 4(3):267-284.

use std::collections::BTreeSet;

use crate::index::Key as _;
use crate::model::{self, objective};
use crate::{policy, scale, slot};

// Pivot acceptance thresholds on the scaled matrix, ensuring the triangular diagonal stays
// bounded away from zero and avoiding huge multipliers during initial LU factorisation.
const ABS_PIVOT_MIN: f64 = 1e-7;
const COL_PIVOT_REL: f64 = 1e-2;
const ROW_PIVOT_REL: f64 = 1e-3;

// Deterministic floating-point total order key wrapper for sorting candidate columns.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ScaledCost(u64);

impl ScaledCost {
    fn of(cost: f64) -> ScaledCost {
        let abs = if cost.is_finite() { cost.abs() } else { 0.0 };
        ScaledCost(abs.to_bits())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowBoundKind {
    Equality,
    Boxed,
    AtMost,
    AtLeast,
    Free,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColSteeringKind {
    Free,
    LowerOwned,
    UpperOwned,
    Boxed,
}

struct Profile<'a> {
    scaling: &'a scale::Scaling,
    row_tiers: Vec<Option<u8>>,
    row_kind: Vec<RowBoundKind>,
    row_max: Vec<f64>,
    row_len: Vec<usize>,
    col_tiers: Vec<Option<u8>>,
    col_steering: Vec<ColSteeringKind>,
    col_max: Vec<f64>,
    col_cost: Vec<ScaledCost>,
    signed_cost: Vec<f64>,
}

struct Work {
    placed: Vec<Option<slot::Var>>,
    row_removed: Vec<bool>,
    col_used: Vec<bool>,
    col_deg: Vec<usize>,
    y_est: Vec<f64>,
    d_est: Vec<f64>,
    boxed_at_upper: Vec<bool>,
    dual_scan_budget: usize,
}

/// Builds a deterministic permuted upper-triangular structural crash basis assignment.
///
/// Each entry `placed[row]` is `Some(var)` when structural column `var` replaces row `row`'s
/// logical variable, or `None` when the row retains its logical. Under the block order
/// `[front, unplaced, bixby]` (where `front` peels column singletons and `bixby` greedily places
/// sparse columns onto rows untouched by earlier `bixby` columns), every entry strictly below the
/// diagonal of the selected basis matrix is identically zero and every diagonal entry satisfies
/// the numerical pivot thresholds.
pub(crate) fn crash(model: &model::Model, scaling: &scale::Scaling) -> Vec<Option<slot::Var>> {
    let row_count = model.rows();
    let col_count = model.columns();
    if row_count == 0 || col_count == 0 {
        return vec![None; row_count as usize];
    }

    let (profile, mut work) = Profile::build(model, scaling, row_count, col_count);
    profile.peel_front(col_count, &mut work);
    profile.bixby_pass(col_count, &mut work);

    work.placed
}

impl<'a> Profile<'a> {
    fn build(
        model: &model::Model,
        scaling: &'a scale::Scaling,
        row_count: u32,
        col_count: u32,
    ) -> (Profile<'a>, Work) {
        let rows = row_count as usize;
        let cols = col_count as usize;
        let mut row_tiers = Vec::with_capacity(rows);
        let mut row_kind = Vec::with_capacity(rows);
        let mut row_max = Vec::with_capacity(rows);
        let mut row_len = Vec::with_capacity(rows);
        let mut total_nnz = 0_usize;

        for slot in 0..row_count {
            let (tier, kind) = model.ranges().get(slot::Row::from_slot(slot)).map_or(
                (None, RowBoundKind::Free),
                |c| {
                    let steering = c.steering();
                    if steering.lower.is_steering() && steering.upper.is_steering() {
                        // Keep logicals basic in doubly-free rows.
                        (None, RowBoundKind::Free)
                    } else if !steering.any() && c.lower() == c.upper() {
                        (Some(0), RowBoundKind::Equality)
                    } else if !steering.any() {
                        (Some(1), RowBoundKind::Boxed)
                    } else if steering.lower.is_steering() {
                        (Some(2), RowBoundKind::AtMost)
                    } else {
                        (Some(2), RowBoundKind::AtLeast)
                    }
                },
            );
            row_tiers.push(tier);
            row_kind.push(kind);

            let max_abs = scaling
                .by_row()
                .line(slot)
                .map(|iter| iter.fold(0.0_f64, |acc, (_, v)| acc.max(v.abs())))
                .unwrap_or(0.0);
            row_max.push(max_abs);
            let len = scaling.by_row().length(slot).unwrap_or(0);
            total_nnz = total_nnz.saturating_add(len);
            row_len.push(len);
        }

        let mut col_tiers = Vec::with_capacity(cols);
        let mut col_steering = Vec::with_capacity(cols);
        let mut col_max = Vec::with_capacity(cols);
        let mut col_deg = Vec::with_capacity(cols);
        let mut raw_cost = vec![0.0_f64; cols];

        if let Some(entries) = model.objective(objective::Id::new(0)) {
            for &(var, cost) in entries {
                if let Some(slot) = raw_cost.get_mut(var.slot()) {
                    *slot = (cost as f64) * scaling.column_factor(var);
                }
            }
        }

        for slot in 0..col_count {
            let var = slot::Var::from_slot(slot);
            let (tier, steer_kind) =
                match (model.boxes().get(var), model.column_steering().get(var)) {
                    (Some(bounds), Some(steering)) => {
                        let kind = if steering.lower.is_steering() && steering.upper.is_steering() {
                            ColSteeringKind::Free
                        } else if steering.lower.is_steering() {
                            ColSteeringKind::UpperOwned
                        } else if steering.upper.is_steering() {
                            ColSteeringKind::LowerOwned
                        } else {
                            ColSteeringKind::Boxed
                        };
                        if bounds.lower() == bounds.upper() {
                            // Fixed columns always belong nonbasic, even when flagged as steering.
                            (None, kind)
                        } else if steering.lower.is_steering() && steering.upper.is_steering() {
                            (Some(0), kind)
                        } else if steering.lower.is_steering() ^ steering.upper.is_steering() {
                            (Some(1), kind)
                        } else {
                            (Some(2), kind)
                        }
                    }
                    _ => (None, ColSteeringKind::Boxed),
                };
            col_tiers.push(tier);
            col_steering.push(steer_kind);

            let max_abs = scaling
                .by_column()
                .line(slot)
                .map(|iter| iter.fold(0.0_f64, |acc, (_, v)| acc.max(v.abs())))
                .unwrap_or(0.0);
            col_max.push(max_abs);
            col_deg.push(scaling.by_column().length(slot).unwrap_or(0));
        }

        let col_cost = raw_cost.iter().copied().map(ScaledCost::of).collect();
        let boxed_at_upper = raw_cost.iter().map(|&c| c < 0.0).collect();
        let d_est = raw_cost.clone();
        let profile = Profile {
            scaling,
            row_tiers,
            row_kind,
            row_max,
            row_len,
            col_tiers,
            col_steering,
            col_max,
            col_cost,
            signed_cost: raw_cost,
        };
        let work = Work {
            placed: vec![None; rows],
            row_removed: vec![false; rows],
            col_used: vec![false; cols],
            col_deg,
            y_est: vec![0.0; rows],
            d_est,
            boxed_at_upper,
            // Bound total dual-induction lookahead across dense candidates strictly to O(nnz).
            dual_scan_budget: total_nnz.saturating_mul(4),
        };

        (profile, work)
    }

    fn admissible(&self, row: usize, col: usize, val: f64) -> bool {
        let c_max = self.col_max.get(col).copied().unwrap_or(0.0);
        let r_max = self.row_max.get(row).copied().unwrap_or(0.0);
        let abs = val.abs();

        abs >= ABS_PIVOT_MIN && abs >= COL_PIVOT_REL * c_max && abs >= ROW_PIVOT_REL * r_max
    }

    fn is_row_dual_bad(&self, row: usize, cand_y: f64) -> bool {
        let tol = policy::DUAL_FEASIBILITY;
        match self
            .row_kind
            .get(row)
            .copied()
            .unwrap_or(RowBoundKind::Free)
        {
            RowBoundKind::AtMost => cand_y > tol,
            RowBoundKind::AtLeast => cand_y < -tol,
            RowBoundKind::Equality | RowBoundKind::Boxed | RowBoundKind::Free => false,
        }
    }

    fn row_induces_bad_duals(
        &self,
        r_u32: u32,
        skip_col: usize,
        cand_y: f64,
        work: &mut Work,
    ) -> bool {
        if cand_y == 0.0 {
            return false;
        }
        let r_len = self.row_len.get(r_u32 as usize).copied().unwrap_or(0);
        if work.dual_scan_budget < r_len {
            // Fail closed on expensive nonzero boxed placements once linear scan budget is spent.
            work.dual_scan_budget = 0;
            return true;
        }
        let Some(row_entries) = self.scaling.by_row().line(r_u32) else {
            return false;
        };
        let tol = policy::DUAL_FEASIBILITY;
        for (var, entry) in row_entries {
            work.dual_scan_budget = work.dual_scan_budget.saturating_sub(1);
            let k = var.slot();
            if k == skip_col || work.col_used.get(k) != Some(&false) {
                continue;
            }
            if self.col_tiers.get(k).copied().flatten().is_none() {
                continue;
            }
            let cur_d = work.d_est.get(k).copied().unwrap_or(0.0);
            let new_d = cur_d - entry * cand_y;
            let steering = self
                .col_steering
                .get(k)
                .copied()
                .unwrap_or(ColSteeringKind::Boxed);
            let bad = match steering {
                ColSteeringKind::Free => new_d.abs() > cur_d.abs() + tol,
                ColSteeringKind::LowerOwned => cur_d >= -tol && new_d < -tol,
                ColSteeringKind::UpperOwned => cur_d <= tol && new_d > tol,
                ColSteeringKind::Boxed => {
                    let at_upper = work.boxed_at_upper.get(k).copied().unwrap_or(false);
                    if at_upper {
                        (cur_d <= tol && new_d > tol) || (cur_d > tol && new_d < -tol)
                    } else {
                        (cur_d >= -tol && new_d < -tol) || (cur_d < -tol && new_d > tol)
                    }
                }
            };
            if bad {
                return true;
            }
        }
        false
    }

    fn commit_placement(&self, r: usize, c: usize, val: f64, work: &mut Work) {
        let c_u32 = u32::try_from(c).unwrap_or(u32::MAX);
        let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
        if let Some(slot) = work.placed.get_mut(r) {
            *slot = Some(slot::Var::from_slot(c_u32));
        }
        if let Some(flag) = work.col_used.get_mut(c) {
            *flag = true;
        }
        let d_c = work.d_est.get(c).copied().unwrap_or(0.0);
        let y_r = if val != 0.0 { d_c / val } else { 0.0 };
        if let Some(y_slot) = work.y_est.get_mut(r) {
            *y_slot = y_r;
        }
        if y_r != 0.0
            && let Some(row_entries) = self.scaling.by_row().line(r_u32)
        {
            for (var, entry) in row_entries {
                if let Some(d_slot) = work.d_est.get_mut(var.slot()) {
                    *d_slot -= entry * y_r;
                }
            }
        }
    }

    fn peel_front(&self, col_count: u32, work: &mut Work) {
        let mut queue: BTreeSet<(u8, bool, bool, u8, u32)> = BTreeSet::new();

        for c in 0..col_count {
            self.enqueue_if_singleton(c, work, &mut queue);
        }

        while let Some((_, _, _, _, c_u32)) = queue.pop_first() {
            let c = c_u32 as usize;
            if work.col_used.get(c).copied() != Some(false)
                || work.col_deg.get(c).copied() != Some(1)
            {
                continue;
            }
            let Some((row, val)) = self.scaling.by_column().line(c_u32).and_then(|mut iter| {
                iter.find(|(r, _)| work.row_removed.get(r.slot()) == Some(&false))
            }) else {
                continue;
            };
            let r_u32 = row.slot() as u32;
            let r = row.slot();
            let Some(r_tier) = self.row_tiers.get(r).copied().flatten() else {
                continue;
            };
            if !self.admissible(r, c, val) {
                continue;
            }
            let c_tier = self.col_tiers.get(c).copied().flatten();
            let d_c = work.d_est.get(c).copied().unwrap_or(0.0);
            if c_tier == Some(2) && d_c.abs() > 0.0 {
                if r_tier == 2 {
                    continue;
                }
                if self.row_induces_bad_duals(r_u32, c, d_c / val, work) {
                    continue;
                }
            }

            self.commit_placement(r, c, val, work);
            if let Some(flag) = work.row_removed.get_mut(r) {
                *flag = true;
            }

            if let Some(row_entries) = self.scaling.by_row().line(r_u32) {
                for (var, _) in row_entries {
                    let nc = var.slot();
                    if work.col_used.get(nc) == Some(&false) {
                        if let Some(deg) = work.col_deg.get_mut(nc) {
                            *deg = deg.saturating_sub(1);
                        }
                        self.enqueue_if_singleton(var.slot() as u32, work, &mut queue);
                    }
                }
            }
        }
    }

    fn enqueue_if_singleton(
        &self,
        c_u32: u32,
        work: &Work,
        queue: &mut BTreeSet<(u8, bool, bool, u8, u32)>,
    ) {
        let c = c_u32 as usize;
        if work.col_used.get(c) != Some(&false) || work.col_deg.get(c) != Some(&1) {
            return;
        }
        let Some(c_tier) = self.col_tiers.get(c).copied().flatten() else {
            return;
        };
        let Some((row, val)) = self.scaling.by_column().line(c_u32).and_then(|mut iter| {
            iter.find(|(r, _)| work.row_removed.get(r.slot()) == Some(&false))
        }) else {
            return;
        };
        let r = row.slot();
        let Some(r_tier) = self.row_tiers.get(r).copied().flatten() else {
            return;
        };
        if self.admissible(r, c, val) {
            let signed = self.signed_cost.get(c).copied().unwrap_or(0.0);
            let is_nonzero_boxed = c_tier == 2 && signed != 0.0;
            let row_dual_bad = if r_tier == 2 && val != 0.0 {
                let cand_y = work.d_est.get(c).copied().unwrap_or(0.0) / val;
                cand_y != 0.0 && self.is_row_dual_bad(r, cand_y)
            } else {
                false
            };
            queue.insert((c_tier, is_nonzero_boxed, row_dual_bad, r_tier, c_u32));
        }
    }

    fn bixby_pass(&self, col_count: u32, work: &mut Work) {
        let mut row_touched = work.row_removed.clone();
        let mut candidates: Vec<(u8, usize, ScaledCost, u32)> = Vec::new();

        for c_u32 in 0..col_count {
            let c = c_u32 as usize;
            if work.col_used.get(c) != Some(&false) {
                continue;
            }
            let Some(tier) = self.col_tiers.get(c).copied().flatten() else {
                continue;
            };
            let len = self.scaling.by_column().length(c_u32).unwrap_or(0);
            if len == 0 {
                continue;
            }
            let cost = self.col_cost.get(c).copied().unwrap_or(ScaledCost(0));
            candidates.push((tier, len, cost, c_u32));
        }
        candidates.sort_unstable();

        for (tier, _, _, c_u32) in candidates {
            let c = c_u32 as usize;
            let Some(iter) = self.scaling.by_column().line(c_u32) else {
                continue;
            };
            let d_c = work.d_est.get(c).copied().unwrap_or(0.0);
            let is_nonzero_boxed = tier == 2 && d_c.abs() > 0.0;

            let mut best: Option<(bool, u8, usize, u32, f64)> = None;
            for (row, val) in iter {
                let r = row.slot();
                if row_touched.get(r) != Some(&false) {
                    continue;
                }
                let Some(r_tier) = self.row_tiers.get(r).copied().flatten() else {
                    continue;
                };
                if is_nonzero_boxed && r_tier == 2 {
                    continue;
                }
                if !self.admissible(r, c, val) {
                    continue;
                }
                let cand_y = d_c / val;
                let row_dual_bad = r_tier == 2 && cand_y != 0.0 && self.is_row_dual_bad(r, cand_y);
                let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
                let len = self.row_len.get(r).copied().unwrap_or(0);
                let better_than_best = match best {
                    None => true,
                    Some((best_bad, best_tier, best_len, best_r, _)) => {
                        (row_dual_bad, r_tier, len, r_u32) < (best_bad, best_tier, best_len, best_r)
                    }
                };
                if !better_than_best {
                    continue;
                }
                if is_nonzero_boxed && self.row_induces_bad_duals(r_u32, c, cand_y, work) {
                    continue;
                }
                best = Some((row_dual_bad, r_tier, len, r_u32, val));
            }

            if let Some((_, _, _, r_u32, val)) = best {
                self.commit_placement(r_u32 as usize, c, val, work);
                if let Some(hit_rows) = self.scaling.by_column().line(c_u32) {
                    for (row, _) in hit_rows {
                        if let Some(flag) = row_touched.get_mut(row.slot()) {
                            *flag = true;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::index::Key as _;
    use crate::model::{builder, column, fixture, row};
    use crate::{policy, session};
    use crate::{scale, slot, solve, state};

    #[test]
    fn crash_prefers_free_and_skips_fixed_steered_columns() {
        let mut builder = builder::Builder::new();
        let x0 = builder
            .steered(fixture::bounds(1, 1), column::Steering::BOTH)
            .unwrap();
        let x1 = builder.column(fixture::bounds(0, 5)).unwrap();
        let x2 = builder
            .steered(fixture::bounds(-100, 100), column::Steering::BOTH)
            .unwrap();
        builder
            .row(
                fixture::terms([(x0, 1), (x1, 1), (x2, 1)]),
                row::Range::Equal(4),
            )
            .unwrap();
        builder
            .row(fixture::terms([(x1, 1)]), row::Range::AtMost(3))
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(x0, 1), (x1, 2), (x2, 3)]))
            .unwrap();
        let built = builder.build();
        let scaling = scale::Scaling::new(&built);

        let placed = super::crash(&built, &scaling);
        let placed_vars: Vec<_> = placed.iter().copied().flatten().collect();
        // Fixed steered x0 must never enter; free x2 enters ahead of bounded columns.
        assert!(!placed_vars.contains(&slot::Var::from(x0)));
        assert!(placed_vars.contains(&slot::Var::from(x2)));

        let partition = state::partition::Partition::crash(built.columns(), built.rows(), &placed);
        let mut nonbasic =
            state::domain::nonbasic::Nonbasic::new(scaling.by_row(), built.columns());
        assert!(nonbasic.refill(&partition).is_ok());
        let crashed = state::State::crash(&built, &scaling);
        assert!(
            !state::State::renewed(&built, &scaling, &crashed)
                .unwrap()
                .partition()
                .has_structurals(built.columns())
        );
    }

    #[test]
    fn crash_bixby_pass_and_threshold_rejection_work_without_singletons() {
        let mut builder = builder::Builder::new();
        let x0 = builder.column(fixture::bounds(0, 10)).unwrap();
        let x1 = builder.column(fixture::bounds(0, 10)).unwrap();
        // Zero singletons: 2x2 non-singleton equality system with non-orthogonal columns, plus
        // one column whose smaller coefficient (1 vs 200 -> 0.005 < COL_PIVOT_REL = 0.01) is
        // rejected on row 0 by numerical pivot threshold.
        builder
            .row(fixture::terms([(x0, 1), (x1, 2)]), row::Range::Equal(4))
            .unwrap();
        builder
            .row(fixture::terms([(x0, 200), (x1, 3)]), row::Range::Equal(10))
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(x0, -2), (x1, -3)]))
            .unwrap();
        let built = Arc::new(builder.build());
        let scaling = scale::Scaling::new(&built);

        let placed = super::crash(&built, &scaling);
        assert!(placed.iter().any(Option::is_some));

        let tri_settings = policy::SimplexPolicy {
            crash: policy::Crash::Triangular,
            ..policy::SimplexPolicy::default()
        };
        let mut tri_engine = session::Session::new(Arc::clone(&built), tri_settings);
        // Before solve: unweighed provenance is honest, never exact unit weights, and 0 upkeep.
        assert_eq!(tri_engine.counters().touched.linear.price, 0);
        assert_eq!(
            tri_engine.dual().pricing().weights().provenance(),
            crate::dual::devex::weight::Provenance::Unweighed
        );

        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(100)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let mut off_engine = session::Session::new(built, policy::SimplexPolicy::default());
        let off_out = off_engine.solve(request).unwrap();
        let tri_out = tri_engine.solve(request).unwrap();
        match (off_out, tri_out) {
            (solve::Outcome::Optimal(a), solve::Outcome::Optimal(b)) => {
                let a_safe = a.safe().unwrap().unwrap().value().approximate();
                let b_safe = b.safe().unwrap().unwrap().value().approximate();
                assert!((a_safe - b_safe).abs() < 1e-9, "{a_safe} vs {b_safe}");
                assert!(b_safe <= a_safe + 1e-9);
            }
            other => panic!("expected optimal solutions, got {other:?}"),
        }
        assert_eq!(
            tri_engine.dual().pricing().weights().provenance(),
            crate::dual::devex::weight::Provenance::Exact
        );
        // After solving on small LP, tableau edge weights are weighed exact norms (not stale 1.0).
        let tableau = tri_engine.tableau().unwrap();
        let mut any_non_unit = false;
        for (pos, _) in tableau.header() {
            let weight = tableau.edge_weight(&pos).unwrap();
            assert!(weight > 0.0 && weight.is_finite());
            if (weight - 1.0).abs() > 1e-6 {
                any_non_unit = true;
            }
        }
        assert!(any_non_unit);
    }

    #[test]
    fn crash_triangular_handles_pre_solve_append_row() {
        let mut builder = builder::Builder::new();
        let x0 = builder.column(fixture::bounds(0, 10)).unwrap();
        let x1 = builder.column(fixture::bounds(0, 10)).unwrap();
        builder
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::Equal(6))
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(x0, -1), (x1, -2)]))
            .unwrap();
        let built = Arc::new(builder.build());

        let mut engine = session::Session::new(
            built,
            policy::SimplexPolicy {
                crash: policy::Crash::Triangular,
                ..policy::SimplexPolicy::default()
            },
        );
        engine
            .append_row(fixture::terms([(x0, 1)]), row::Range::AtMost(4))
            .unwrap();
        assert_eq!(
            engine.dual().pricing().weights().provenance(),
            crate::dual::devex::weight::Provenance::Unweighed
        );

        let out = engine
            .solve(solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(100)),
                cutoff: None,
                bound: solve::Bound::Each,
            })
            .unwrap();
        assert!(matches!(out, solve::Outcome::Optimal(_)));
        assert_eq!(
            engine.dual().pricing().weights().provenance(),
            crate::dual::devex::weight::Provenance::Exact
        );
    }

    #[test]
    fn crash_pivot_zero_fallback_preserves_tightened_bounds_and_objective() {
        // Inject an initial Residual fault at pivot 0 on a crashed structural basis and verify
        // Engine::solve falls back to slack cleanly while preserving caller tightenings, active
        // objective, work/diagnostic parity, and resetting proof multipliers.
        let mut builder = builder::Builder::new();
        let x0 = builder.column(fixture::bounds(0, 100)).unwrap();
        let x1 = builder.column(fixture::bounds(0, 100)).unwrap();
        builder
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::Equal(10))
            .unwrap();
        builder
            .row(fixture::terms([(x0, 1), (x1, -1)]), row::Range::AtLeast(2))
            .unwrap();
        let (mut builder, first) = builder
            .objective(fixture::terms([(x0, 1), (x1, 1)]))
            .unwrap();
        let second = builder
            .objective(fixture::terms([(x0, 2), (x1, 3)]))
            .unwrap();
        let built = Arc::new(builder.build());

        let settings = policy::SimplexPolicy {
            crash: policy::Crash::Triangular,
            ..policy::SimplexPolicy::default()
        };
        let mut crashed = session::Session::new(Arc::clone(&built), settings);
        let _ = crashed.tighten(x0, crate::bound::Side::Upper, 50).unwrap();
        let _ = crashed.tighten(x1, crate::bound::Side::Lower, 1).unwrap();
        crashed.activate(second).unwrap();
        assert_ne!(first, second);
        crashed
            .shared_basis_mut()
            .inverse_mut()
            .inject(crate::basis::inverse::Fault {
                check: crate::basis::inverse::FaultCheck::Residual,
                ..crate::basis::inverse::Fault::default()
            });

        let mut baseline = session::Session::new(
            built,
            policy::SimplexPolicy {
                crash: policy::Crash::Off,
                ..policy::SimplexPolicy::default()
            },
        );
        let _ = baseline.tighten(x0, crate::bound::Side::Upper, 50).unwrap();
        let _ = baseline.tighten(x1, crate::bound::Side::Lower, 1).unwrap();
        baseline.activate(second).unwrap();

        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(200)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        match (
            crashed.solve(request).unwrap(),
            baseline.solve(request).unwrap(),
        ) {
            (solve::Outcome::Optimal(a), solve::Outcome::Optimal(b)) => {
                let a_val = a.safe().unwrap().unwrap().value().approximate();
                let b_val = b.safe().unwrap().unwrap().value().approximate();
                assert!((a_val - b_val).abs() < 1e-9, "{a_val} vs {b_val}");
            }
            other => panic!("expected optimal solutions, got {other:?}"),
        }
        assert_eq!(crashed.counters().solves, 2);
        assert_eq!(
            crashed.counters().touched.linear.factor,
            crashed.diagnostics().algebra.factor
        );
        assert_eq!(
            crashed.counters().touched.passes.eliminated,
            crashed.diagnostics().algebra.eliminated
        );
        assert!(crashed.multipliers().is_none());
    }

    #[test]
    fn crash_auto_places_triangular_blocks_without_steering_standins_across_ladder() {
        for k in [1_usize, 2, 3, 4, 8] {
            let mut builder = builder::Builder::new();
            let mut obj_terms = Vec::new();
            let mut xs = Vec::with_capacity(k);
            let mut frees = Vec::with_capacity(k);
            for idx in 0..k {
                let f = builder
                    .steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
                    .unwrap();
                let x = builder
                    .steered(
                        fixture::bounds(1, 1000),
                        column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
                    )
                    .unwrap();
                let y = builder.column(fixture::bounds(0, 10)).unwrap();
                frees.push(f);
                xs.push(x);
                builder
                    .row(fixture::terms([(f, 1), (x, 2)]), row::Range::Equal(8))
                    .unwrap();
                builder
                    .row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(4))
                    .unwrap();
                let w = i64::try_from(idx + 1).unwrap();
                obj_terms.extend([(f, 2), (x, 5 + (w % 3)), (y, 3)]);
            }
            let (builder, _) = builder.objective(fixture::terms(obj_terms)).unwrap();
            let built = Arc::new(builder.build());
            let scaling = scale::Scaling::new(&built);

            let placed = super::crash(&built, &scaling);
            let placed_count = placed.iter().filter(|e| e.is_some()).count();
            assert!(
                placed_count * 4 >= built.rows() as usize,
                "k={k} placed={placed_count} rows={}",
                built.rows()
            );

            let crashed_state = state::State::crash_auto(&built, &scaling);
            // No nonbasic variable/logical should rest on a steering stand-in.
            for (var, status) in crashed_state.partition().statuses() {
                if matches!(status, state::partition::Status::Basic(_)) {
                    continue;
                }
                let val = crashed_state.domain().rest(var, status).unwrap().unwrap();
                assert!(
                    val.abs() < 1e12,
                    "k={k} {var:?} at {status:?} rested on steering stand-in {val}"
                );
            }

            let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
            let mut auto_eng = session::Session::new(
                Arc::clone(&built),
                policy::SimplexPolicy {
                    crash: policy::Crash::Auto,
                    ..policy::SimplexPolicy::default()
                },
            );
            let mut off_eng =
                session::Session::new(Arc::clone(&built), policy::SimplexPolicy::default());
            let solve::Outcome::Optimal(auto_view) = auto_eng.solve(req).unwrap() else {
                panic!("expected auto optimal for k={k}");
            };
            let solve::Outcome::Optimal(off_view) = off_eng.solve(req).unwrap() else {
                panic!("expected off optimal for k={k}");
            };
            assert_eq!(
                auto_view.safe().unwrap().unwrap().value(),
                off_view.safe().unwrap().unwrap().value()
            );
            assert!(
                auto_eng.counters().pivots <= off_eng.counters().pivots,
                "k={k} crash_auto pivots={} > off pivots={}",
                auto_eng.counters().pivots,
                off_eng.counters().pivots
            );
        }
    }

    #[test]
    fn crash_bixby_skips_flip_inducing_boxed_placements_across_ladder() {
        for k in [1_usize, 2, 3, 4, 8] {
            let mut builder = builder::Builder::new();
            let mut obj_terms = Vec::new();
            for idx in 0..k {
                // Wide boxed block: positive-cost variable `c` alongside zero-cost boxed
                // neighbors in an equality row. Placing `c` with `cand_y > 0` would flip
                // zero-cost neighbors to Upper; dual-aware bixby_pass skips it.
                let c = builder.column(fixture::bounds(0, 10)).unwrap();
                let n1 = builder.column(fixture::bounds(0, 10)).unwrap();
                let n2 = builder.column(fixture::bounds(0, 10)).unwrap();
                let n3 = builder.column(fixture::bounds(0, 10)).unwrap();
                builder
                    .row(
                        fixture::terms([(c, 1), (n1, 1), (n2, 1), (n3, 1)]),
                        row::Range::Equal(3),
                    )
                    .unwrap();
                builder
                    .row(fixture::terms([(c, 1), (n1, 2)]), fixture::between(1, 15))
                    .unwrap();
                let w = i64::try_from(idx + 1).unwrap();
                obj_terms.push((c, 5 + w));
            }
            let (builder, _) = builder.objective(fixture::terms(obj_terms)).unwrap();
            let built = builder.build();
            let scaling = scale::Scaling::new(&built);

            let mut state = state::State::crash(&built, &scaling);
            let mut basis = crate::basis::Basis::new(&scaling, policy::SimplexPolicy::default());
            let mut dual = crate::dual::Dual::new(&scaling, policy::SimplexPolicy::default());
            let mut counters = crate::counter::Counters::default();
            let mut clk = milp_core::clock::DetClock::new(
                milp_core::clock::WorkerId::MAIN,
                milp_core::clock::FamilyWeights::default(),
            );
            dual.begin(&mut basis, solve::Pivots::new(100), None);
            dual.start(
                &mut basis,
                &mut state,
                &scaling,
                &mut counters,
                None,
                &mut clk,
            )
            .unwrap();
            let flips = state
                .placement()
                .flip_infeasible(policy::DUAL_FEASIBILITY)
                .unwrap();
            assert!(
                flips <= u32::try_from(k).unwrap(),
                "k={k} initial flips={flips} exceeded K"
            );
        }
    }

    #[test]
    fn crash_from_placed_rests_displaced_at_most_logicals_at_finite_upper_bound() {
        let mut builder = builder::Builder::new();
        let f = builder
            .steered(fixture::bounds(-100, 100), column::Steering::BOTH)
            .unwrap();
        let x = builder.column(fixture::bounds(0, 10)).unwrap();
        builder
            .row(fixture::terms([(f, 1), (x, 1)]), row::Range::AtMost(5))
            .unwrap();
        builder
            .row(fixture::terms([(x, 1)]), row::Range::AtLeast(1))
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(x, 3)])).unwrap();
        let built = builder.build();
        let scaling = scale::Scaling::new(&built);

        let crashed = state::State::crash(&built, &scaling);
        // Row 0 logical (slot 2) is displaced by free column `f` (`c_f = 0`, `AtMost(5)`):
        // it must rest at Status::Upper (5), never Status::Lower (-2^53 steering).
        let logical0 = slot::Var::from_slot(2);
        assert_eq!(
            crashed.partition().status(logical0).unwrap(),
            state::partition::Status::Upper
        );
        assert_eq!(
            crashed
                .domain()
                .rest(logical0, state::partition::Status::Upper)
                .unwrap(),
            Some(5.0)
        );
    }

    #[test]
    fn row_induces_bad_duals_handles_boxed_drift_and_bounded_scan_budget() {
        let mut builder = builder::Builder::new();
        let x0 = builder.column(fixture::bounds(0, 10)).unwrap();
        let x1 = builder.column(fixture::bounds(0, 10)).unwrap();
        builder
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::Equal(5))
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(x0, 1)])).unwrap();
        let built = builder.build();
        let scaling = scale::Scaling::new(&built);

        let (profile, mut work) = super::Profile::build(&built, &scaling, 1, 2);
        // Slight negative drift within dual tolerance on a lower-rested boxed column should still
        // catch a push below -tol (not silently flip sign check to > tol).
        if let Some(d_slot) = work.d_est.get_mut(slot::Var::from(x1).slot()) {
            *d_slot = -0.5 * policy::DUAL_FEASIBILITY;
        }
        assert!(profile.row_induces_bad_duals(0, slot::Var::from(x0).slot(), 1.0, &mut work));

        // Exhausting scan budget fails closed in O(1) without scanning entries.
        work.dual_scan_budget = 0;
        assert!(profile.row_induces_bad_duals(0, slot::Var::from(x0).slot(), 1e-12, &mut work));
        assert_eq!(work.dual_scan_budget, 0);
    }
}
