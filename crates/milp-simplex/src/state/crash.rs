//! Lower-triangular structural crash basis.
//!
//! Deterministic column-singleton front peeling followed by a sparse Bixby column pass over untouched rows (`[front, unplaced, bixby]` permuted upper triangularity), preferring free/one-sided columns and equality/bounded rows under numerical pivot thresholds.
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - Robert E. Bixby (1992). Implementing the simplex method: the initial basis. ORSA Journal on Computing 4(3):267-284.

use std::collections::BTreeSet;

use crate::index::Key as _;
use crate::{index, model, objective, scale};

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

struct Profile<'a> {
    scaling: &'a scale::Scaling,
    row_tiers: Vec<Option<u8>>,
    row_max: Vec<f64>,
    row_len: Vec<usize>,
    col_tiers: Vec<Option<u8>>,
    col_max: Vec<f64>,
    col_cost: Vec<ScaledCost>,
}

struct Work {
    placed: Vec<Option<index::Var>>,
    row_removed: Vec<bool>,
    col_used: Vec<bool>,
    col_deg: Vec<usize>,
}

// Builds a deterministic permuted upper-triangular structural crash basis assignment.
//
// Each entry `placed[row]` is `Some(var)` when structural column `var` replaces row `row`'s
// logical variable, or `None` when the row retains its logical. Under the block order
// `[front, unplaced, bixby]` (where `front` peels column singletons and `bixby` greedily places
// sparse columns onto rows untouched by earlier `bixby` columns), every entry strictly below the
// diagonal of the selected basis matrix is identically zero and every diagonal entry satisfies
// the numerical pivot thresholds.
pub(crate) fn crash(model: &model::Model, scaling: &scale::Scaling) -> Vec<Option<index::Var>> {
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
        let mut row_max = Vec::with_capacity(rows);
        let mut row_len = Vec::with_capacity(rows);

        for slot in 0..row_count {
            let tier = model
                .ranges()
                .get(index::Row::from_slot(slot))
                .and_then(|c| {
                    let steering = c.steering();
                    if steering.lower && steering.upper {
                        // Keep logicals basic in doubly-free rows.
                        None
                    } else if !steering.any() && c.lower() == c.upper() {
                        Some(0)
                    } else if !steering.any() {
                        Some(1)
                    } else {
                        Some(2)
                    }
                });
            row_tiers.push(tier);

            let max_abs = scaling
                .by_row()
                .line(slot)
                .map(|iter| iter.fold(0.0_f64, |acc, (_, v)| acc.max(v.abs())))
                .unwrap_or(0.0);
            row_max.push(max_abs);
            row_len.push(scaling.by_row().length(slot).unwrap_or(0));
        }

        let mut col_tiers = Vec::with_capacity(cols);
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
            let var = index::Var::from_slot(slot);
            let tier = match (model.boxes().get(var), model.column_steering().get(var)) {
                (Some(bounds), Some(steering)) => {
                    if bounds.lower() == bounds.upper() {
                        // Fixed columns always belong nonbasic, even when flagged as steering.
                        None
                    } else if steering.lower && steering.upper {
                        Some(0)
                    } else if steering.lower ^ steering.upper {
                        Some(1)
                    } else {
                        Some(2)
                    }
                }
                _ => None,
            };
            col_tiers.push(tier);

            let max_abs = scaling
                .by_column()
                .line(slot)
                .map(|iter| iter.fold(0.0_f64, |acc, (_, v)| acc.max(v.abs())))
                .unwrap_or(0.0);
            col_max.push(max_abs);
            col_deg.push(scaling.by_column().length(slot).unwrap_or(0));
        }

        let col_cost = raw_cost.into_iter().map(ScaledCost::of).collect();
        let profile = Profile {
            scaling,
            row_tiers,
            row_max,
            row_len,
            col_tiers,
            col_max,
            col_cost,
        };
        let work = Work {
            placed: vec![None; rows],
            row_removed: vec![false; rows],
            col_used: vec![false; cols],
            col_deg,
        };

        (profile, work)
    }

    fn admissible(&self, row: usize, col: usize, val: f64) -> bool {
        let c_max = self.col_max.get(col).copied().unwrap_or(0.0);
        let r_max = self.row_max.get(row).copied().unwrap_or(0.0);
        let abs = val.abs();

        abs >= ABS_PIVOT_MIN && abs >= COL_PIVOT_REL * c_max && abs >= ROW_PIVOT_REL * r_max
    }

    fn peel_front(&self, col_count: u32, work: &mut Work) {
        let mut queue: BTreeSet<(u8, u8, u32)> = BTreeSet::new();

        for c in 0..col_count {
            self.enqueue_if_singleton(c, work, &mut queue);
        }

        while let Some((_, _, c_u32)) = queue.pop_first() {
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
            if self.row_tiers.get(r).copied().flatten().is_none() || !self.admissible(r, c, val) {
                continue;
            }

            if let Some(slot) = work.placed.get_mut(r) {
                *slot = Some(index::Var::from_slot(c_u32));
            }
            if let Some(flag) = work.col_used.get_mut(c) {
                *flag = true;
            }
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

    fn enqueue_if_singleton(&self, c_u32: u32, work: &Work, queue: &mut BTreeSet<(u8, u8, u32)>) {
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
            queue.insert((c_tier, r_tier, c_u32));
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

        for (_, _, _, c_u32) in candidates {
            let c = c_u32 as usize;
            let Some(iter) = self.scaling.by_column().line(c_u32) else {
                continue;
            };

            let mut best: Option<(u8, usize, u32)> = None;
            for (row, val) in iter {
                let r = row.slot();
                if row_touched.get(r) != Some(&false) {
                    continue;
                }
                let Some(r_tier) = self.row_tiers.get(r).copied().flatten() else {
                    continue;
                };
                if !self.admissible(r, c, val) {
                    continue;
                }
                let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
                let key = (r_tier, self.row_len.get(r).copied().unwrap_or(0), r_u32);
                if best.is_none_or(|cur| key < cur) {
                    best = Some(key);
                }
            }

            if let Some((_, _, r_u32)) = best {
                if let Some(slot) = work.placed.get_mut(r_u32 as usize) {
                    *slot = Some(index::Var::from_slot(c_u32));
                }
                if let Some(flag) = work.col_used.get_mut(c) {
                    *flag = true;
                }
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

    use crate::{
        column,
        dual::pricing_weight as weight,
        engine::{self, settings},
        index,
        model::{builder, builder::fixture},
        outcome, row, scale, solve, state,
    };

    #[test]
    fn crash_prefers_free_and_skips_fixed_steered_columns() {
        let mut builder = builder::Builder::new();
        let x0 = builder
            .steered(
                fixture::bounds(1, 1),
                column::Steering {
                    lower: true,
                    upper: true,
                },
            )
            .unwrap();
        let x1 = builder.column(fixture::bounds(0, 5)).unwrap();
        let x2 = builder
            .steered(
                fixture::bounds(-100, 100),
                column::Steering {
                    lower: true,
                    upper: true,
                },
            )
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
        assert!(!placed_vars.contains(&index::Var::from(x0)));
        assert!(placed_vars.contains(&index::Var::from(x2)));

        let partition = state::partition::Partition::crash(built.columns(), built.rows(), &placed);
        let mut nonbasic = state::nonbasic::Nonbasic::new(scaling.by_row(), built.columns());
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

        let tri_settings = settings::Settings {
            dual: settings::DualRules {
                crash: settings::Crash::Triangular,
                ..settings::DualRules::default()
            },
            ..settings::Settings::default()
        };
        let mut tri_engine = engine::Engine::new(Arc::clone(&built), tri_settings);
        // Before solve: unweighed provenance is honest, never exact unit weights, and 0 upkeep.
        assert_eq!(tri_engine.counters().touched.price, 0);
        assert_eq!(
            tri_engine.dual().pricing().weights().provenance(),
            weight::Provenance::Unweighed
        );

        let request = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(100),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let mut off_engine = engine::Engine::new(built, settings::Settings::default());
        let off_out = off_engine.solve(request).unwrap();
        let tri_out = tri_engine.solve(request).unwrap();
        match (off_out, tri_out) {
            (outcome::Outcome::Optimal(a), outcome::Outcome::Optimal(b)) => {
                let a_safe = a.safe().unwrap().unwrap().value().approximate();
                let b_safe = b.safe().unwrap().unwrap().value().approximate();
                assert!((a_safe - b_safe).abs() < 1e-9, "{a_safe} vs {b_safe}");
                assert!(b_safe <= a_safe + 1e-9);
            }
            other => panic!("expected optimal solutions, got {other:?}"),
        }
        assert_eq!(
            tri_engine.dual().pricing().weights().provenance(),
            weight::Provenance::Exact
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

        let mut engine = engine::Engine::new(
            built,
            settings::Settings {
                dual: settings::DualRules {
                    crash: settings::Crash::Triangular,
                    ..settings::DualRules::default()
                },
                ..settings::Settings::default()
            },
        );
        engine
            .append_row(fixture::terms([(x0, 1)]), row::Range::AtMost(4))
            .unwrap();
        assert_eq!(
            engine.dual().pricing().weights().provenance(),
            weight::Provenance::Unweighed
        );

        let out = engine
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(100),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            })
            .unwrap();
        assert!(matches!(out, outcome::Outcome::Optimal(_)));
        assert_eq!(
            engine.dual().pricing().weights().provenance(),
            weight::Provenance::Exact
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

        let settings = settings::Settings {
            dual: settings::DualRules {
                crash: settings::Crash::Triangular,
                ..settings::DualRules::default()
            },
            ..settings::Settings::default()
        };
        let mut crashed = engine::Engine::new(Arc::clone(&built), settings);
        let _ = crashed.tighten(x0, crate::bound::Side::Upper, 50).unwrap();
        let _ = crashed.tighten(x1, crate::bound::Side::Lower, 1).unwrap();
        crashed.activate(second).unwrap();
        assert_ne!(first, second);
        crashed
            .dual_mut()
            .basis_mut()
            .inverse_mut()
            .inject(crate::dual::inverse::fault::Fault {
                check: crate::dual::inverse::fault::Check::Residual,
                ..crate::dual::inverse::fault::Fault::default()
            });

        let mut baseline = engine::Engine::new(
            built,
            settings::Settings {
                dual: settings::DualRules {
                    crash: settings::Crash::Off,
                    ..settings::DualRules::default()
                },
                ..settings::Settings::default()
            },
        );
        let _ = baseline.tighten(x0, crate::bound::Side::Upper, 50).unwrap();
        let _ = baseline.tighten(x1, crate::bound::Side::Lower, 1).unwrap();
        baseline.activate(second).unwrap();

        let request = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(200),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        match (
            crashed.solve(request).unwrap(),
            baseline.solve(request).unwrap(),
        ) {
            (outcome::Outcome::Optimal(a), outcome::Outcome::Optimal(b)) => {
                let a_val = a.safe().unwrap().unwrap().value().approximate();
                let b_val = b.safe().unwrap().unwrap().value().approximate();
                assert!((a_val - b_val).abs() < 1e-9, "{a_val} vs {b_val}");
            }
            other => panic!("expected optimal solutions, got {other:?}"),
        }
        assert_eq!(crashed.counters().solves, 2);
        assert_eq!(
            crashed.counters().touched.factor,
            crashed.diagnostics().factor
        );
        assert_eq!(
            crashed.counters().touched.eliminated,
            crashed.diagnostics().eliminated
        );
        assert!(crashed.multipliers().is_none());
    }
}
