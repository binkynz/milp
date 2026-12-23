//! Tests for compacted session rebuilds, basis repair, and weight preservation.

use std::sync::Arc;

use milp_core::index::Key as _;

use crate::dual::devex_weight as weight;
use crate::model::{
    self, column, row, {builder, fixture, generator},
};
use crate::session::{self, rebuilt, snapshot};
use crate::state::partition;
use crate::{policy, slot, solve};

const INSTANCES: [&str; 4] = [
    "stress-15x25-p10-s1",
    "stress-50x100-p10-s1",
    "share-50x100-p20-s1-reachable",
    "scenario-50x100-distinct",
];

fn request() -> solve::Request {
    solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(1_000)),
        cutoff: None,
        bound: solve::Bound::Each,
    }
}

fn solved(model: Arc<model::Model>, settings: policy::SimplexPolicy) -> session::Session {
    let mut engine = session::Session::new(model, settings);
    let req = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(1_000_000)),
        cutoff: None,
        bound: solve::Bound::Each,
    };
    assert!(matches!(
        engine.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    engine
}

fn stopped(model: Arc<model::Model>, settings: policy::SimplexPolicy) -> session::Session {
    let pivots = solved(Arc::clone(&model), settings).counters().pivots;
    let mut engine = session::Session::new(model, settings);
    let req = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(
            u32::try_from(pivots / 2).unwrap().max(1),
        )),
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let _ = engine.solve(req).unwrap();
    engine
}

fn committed(name: &str) -> Arc<model::Model> {
    let instance = generator::committed()
        .into_iter()
        .find(|instance| instance.name == name)
        .unwrap();
    Arc::new(fixture::model(&instance))
}

fn basic_rows(engine: &session::Session, stride: usize) -> Vec<row::Id> {
    let structurals = engine.model().columns();
    engine
        .state()
        .partition()
        .positions()
        .filter_map(|(_, var)| u32::try_from(var.slot()).ok()?.checked_sub(structurals))
        .map(row::Id::new)
        .step_by(stride)
        .collect()
}

fn nonbasic_rows(engine: &session::Session, stride: usize) -> Vec<row::Id> {
    let basic = basic_rows(engine, 1);
    (0..engine.model().rows())
        .map(row::Id::new)
        .filter(|row| !basic.contains(row))
        .step_by(stride)
        .collect()
}

fn kept_weights(engine: &session::Session, drop: &[row::Id]) -> Vec<f64> {
    let structurals = engine.model().columns();
    let mut kept: Vec<(slot::Var, f64)> = engine
        .state()
        .partition()
        .positions()
        .map(|(_, var)| var)
        .zip(engine.dual().pricing().weights().values().iter().copied())
        .filter(|&(var, _)| {
            u32::try_from(var.slot())
                .ok()
                .and_then(|slot| slot.checked_sub(structurals))
                .is_none_or(|row| !drop.contains(&row::Id::new(row)))
        })
        .collect();
    kept.sort_by_key(|&(var, _)| var);
    kept.into_iter().map(|(_, weight)| weight).collect()
}

fn weights(rebuilt: &mut rebuilt::Rebuilt) -> Vec<f64> {
    rebuilt
        .engine()
        .dual()
        .pricing()
        .weights()
        .values()
        .to_vec()
}

fn provenance(rebuilt: &mut rebuilt::Rebuilt) -> weight::Provenance {
    rebuilt.engine().dual().pricing().weights().provenance()
}

fn statuses(rebuilt: &mut rebuilt::Rebuilt) -> Vec<snapshot::Status> {
    rebuilt
        .engine()
        .state()
        .partition()
        .statuses()
        .map(|(_, status)| snapshot::Status::from(status))
        .collect()
}

fn owed(works: impl IntoIterator<Item = crate::basis::work::Work>) -> crate::basis::work::Debt {
    let mut debt = crate::basis::work::Debt::default();
    for work in works {
        debt.owe(work);
    }
    debt
}

fn objective(engine: &mut session::Session) -> f64 {
    match engine.solve(request()).unwrap() {
        solve::Outcome::Optimal(view) => view.objective().unwrap(),
        other => panic!("{other:?}"),
    }
}

fn solve_pivots(engine: &mut session::Session) -> (f64, u64) {
    match engine.solve(request()).unwrap() {
        solve::Outcome::Optimal(view) => (view.objective().unwrap(), engine.counters().pivots),
        other => panic!("{other:?}"),
    }
}

fn everywhere(_: usize) -> Result<Option<f64>, session::InvariantError> {
    Ok(Some(0.0))
}

// The second column is the first plus a multiple of e_2: once reduced it has only row 2 left, so
// that row is picked though row 0 holds the larger entry before the reduction.
#[test]
fn a_column_is_reduced_by_the_pivots_before_it() {
    let mut elimination = rebuilt::Elimination::new(4);
    let first = elimination
        .pivot([(0, 4.0), (1, 1.0)].into_iter(), 1e-9, everywhere)
        .unwrap();
    assert_eq!(first, Some(0));
    let second = elimination
        .pivot([(0, 8.0), (1, 2.0), (2, 0.5)].into_iter(), 1e-9, everywhere)
        .unwrap();
    assert_eq!(second, Some(2));
}

// A column that the pivots before it reduce to nothing has no pivot, and neither has one whose
// entries are all at most the tolerance or on rows not admitted.
#[test]
fn a_dependent_or_tiny_column_has_no_pivot() {
    let mut elimination = rebuilt::Elimination::new(3);
    assert_eq!(
        elimination
            .pivot([(1, 2.0)].into_iter(), 1e-9, everywhere)
            .unwrap(),
        Some(1)
    );
    assert_eq!(
        elimination
            .pivot([(1, -6.0)].into_iter(), 1e-9, everywhere)
            .unwrap(),
        None
    );
    assert_eq!(
        elimination
            .pivot([(0, 1e-12), (2, -1e-12)].into_iter(), 1e-9, everywhere)
            .unwrap(),
        None
    );
    let only_two = |row: usize| Ok((row == 2).then_some(0.0));
    assert_eq!(
        elimination
            .pivot([(0, 5.0)].into_iter(), 1e-9, only_two)
            .unwrap(),
        None
    );
}

// The largest entry in magnitude is picked, however far its row is from a bound; between equal
// entries the nearer row, and between equal distances the smaller row.
#[test]
fn the_largest_entry_is_picked_ties_to_the_nearest_row() {
    let distances = [3.0, 1.0, 1.0, 0.0];
    let distance = |row: usize| Ok(distances.get(row).copied());
    let pick = |column: [(usize, f64); 4]| {
        rebuilt::Elimination::new(4)
            .pivot(column.into_iter(), 1e-9, distance)
            .unwrap()
    };
    assert_eq!(pick([(0, 10.0), (1, -2.0), (2, 1.5), (3, 9.5)]), Some(0));
    assert_eq!(pick([(0, 2.0), (1, -2.0), (2, 2.0), (3, 0.5)]), Some(1));
    assert_eq!(pick([(0, 2.0), (2, -2.0), (1, 2.0), (3, 2.0)]), Some(3));
}

// Dropping rows whose logicals are basic leaves each kept row of B⁻¹ as it was, so the kept
// weights carry bit for bit and stay exact, at an optimum and halfway to it: they match the exact
// norms that a rebuild without them recomputes, the weighted rebuild owes only its
// refactorisation, and both reach the same optimum.
#[test]
fn a_weighted_rebuild_carries_the_kept_weights_bit_for_bit() {
    for (name, halfway) in INSTANCES
        .iter()
        .flat_map(|&name| [(name, false), (name, true)])
    {
        let settings = policy::SimplexPolicy::default();
        let engine = if halfway {
            stopped(committed(name), settings)
        } else {
            solved(committed(name), settings)
        };
        for stride in [1, 2, 5] {
            let drop = basic_rows(&engine, stride);
            assert!(!drop.is_empty(), "{name}");
            let expected = kept_weights(&engine, &drop);
            let mut kept = engine.rebuild(&drop, snapshot::Weights::Keep).unwrap();
            let mut dropped = engine.rebuild(&drop, snapshot::Weights::Drop).unwrap();
            let rows = kept.engine().model().rows();

            assert_eq!(kept.engine().counters().rebuilds.routine.load, 1, "{name}");
            assert_eq!(weights(&mut kept), expected, "{name} {stride}");
            assert_eq!(provenance(&mut kept), weight::Provenance::Exact, "{name}");
            assert_eq!(
                kept.engine().dual().debt(),
                owed([crate::basis::work::Work::refactor(rows)])
            );
            assert_eq!(
                dropped.engine().dual().debt(),
                owed([
                    crate::basis::work::Work::refactor(rows),
                    crate::basis::work::Work::reweigh(rows)
                ])
            );
            for (position, (ours, exact)) in weights(&mut kept)
                .iter()
                .zip(weights(&mut dropped))
                .enumerate()
            {
                assert!(
                    (ours - exact).abs() <= 1e-9 * exact.abs().max(1.0),
                    "{name} {stride} position {position}: {ours} against {exact}"
                );
            }

            let ours = objective(kept.engine());
            let theirs = objective(dropped.engine());
            assert!(
                (ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()),
                "{name}"
            );
        }
    }
}

// Reference weights, and weights a recall has left due to be weighed afresh, are no norms. On a
// basis of at most the recompute limit's rows none carry, and the load weighs every position
// exactly, as a rebuild without weights does: the two rebuilds hold the same exact weights.
#[test]
fn weights_that_are_no_norms_are_weighed_afresh_on_a_small_basis() {
    let model = committed("stress-15x25-p10-s1");
    let devex = policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Always,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut recalled = solved(Arc::clone(&model), policy::SimplexPolicy::default());
    recalled.body.engines.dual_mut().pricing_mut().recall();
    for engine in [
        Box::new(stopped(Arc::clone(&model), devex)),
        Box::new(recalled),
    ] {
        assert_ne!(
            (
                engine.dual().pricing().weights().provenance(),
                engine.dual().pricing().weights().pending()
            ),
            (weight::Provenance::Exact, weight::Pending::Nothing)
        );
        let drop = basic_rows(&engine, 2);
        let mut kept = engine.rebuild(&drop, snapshot::Weights::Keep).unwrap();
        let mut dropped = engine.rebuild(&drop, snapshot::Weights::Drop).unwrap();
        assert!(
            policy::estimated_dse_init_work(
                kept.engine().state().partition().rows(),
                kept.engine().shared_basis().inverse().factor_nonzeros(),
            ) <= policy::DSE_INIT_WORK_BUDGET
        );
        assert_eq!(kept.engine().counters().rebuilds.routine.load, 1);
        assert_eq!(provenance(&mut kept), weight::Provenance::Exact);
        assert_eq!(weights(&mut kept), weights(&mut dropped));
        assert_eq!(kept.engine().dual().debt(), dropped.engine().dual().debt());
        let ours = objective(kept.engine());
        let theirs = objective(dropped.engine());
        assert!((ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()));
    }
}

// Banded chain whose LU factor exceeds `DSE_INIT_WORK_BUDGET` without carried weights.
fn chain() -> Arc<model::Model> {
    let rows = 2_400_u32;
    let width = 16_usize;
    let mut builder = builder::Builder::new();
    let columns: Vec<column::Id> = (0..rows + width as u32)
        .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    for start in 0..rows as usize {
        builder
            .row(
                fixture::terms(
                    columns
                        .get(start..start + width)
                        .unwrap()
                        .iter()
                        .map(|&column| (column, 1)),
                ),
                row::Range::AtLeast(1),
            )
            .unwrap();
    }
    let (builder, _) = builder
        .objective(fixture::terms(columns.iter().map(|&column| (column, 1))))
        .unwrap();
    Arc::new(builder.build())
}

// Rows dropped from the chain so that factor nonzeros exceed the initial reweigh work budget:
// without carried weights the rebuilt engine prices with the slack basis's, while the weighted
// rebuild keeps the solve's, still exact, and Devex reference weights with their values as
// unweighed ones, which steer CHUZR and are never shown.
#[test]
fn above_the_recompute_limit_only_a_weighted_rebuild_keeps_the_weights() {
    let model = chain();
    let dse = policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Off,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let devex = policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Always,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    for (settings, carried) in [
        (dse, weight::Provenance::Exact),
        (devex, weight::Provenance::Unweighed),
    ] {
        let engine = solved(Arc::clone(&model), settings);
        let drop = basic_rows(&engine, 1);
        assert!(drop.len() > 10);

        let mut kept = engine.rebuild(&drop, snapshot::Weights::Keep).unwrap();
        let mut dropped = engine.rebuild(&drop, snapshot::Weights::Drop).unwrap();
        assert!(
            policy::estimated_dse_init_work(
                kept.engine().state().partition().rows(),
                kept.engine().shared_basis().inverse().factor_nonzeros(),
            ) > policy::DSE_INIT_WORK_BUDGET
        );
        assert_eq!(weights(&mut kept), kept_weights(&engine, &drop));
        if carried == weight::Provenance::Exact {
            assert!(weights(&mut kept).iter().any(|&weight| weight != 1.0));
        }
        assert_eq!(provenance(&mut kept), carried);
        assert!(weights(&mut dropped).iter().all(|&weight| weight == 1.0));
        assert_eq!(provenance(&mut dropped), weight::Provenance::Unweighed);
        let ours = objective(kept.engine());
        let theirs = objective(dropped.engine());
        assert!((ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()));
    }
}

// Given weights load where the statuses place their basics, as unweighed weights, and a count
// other than the rows, or a value outside the floor-to-ceiling range, is refused.
#[test]
fn a_snapshot_with_given_weights_loads_them_as_unweighed() {
    let model = committed("stress-15x25-p10-s1");
    let engine = solved(Arc::clone(&model), policy::SimplexPolicy::default());
    let statuses: Vec<snapshot::Status> = engine
        .state()
        .partition()
        .statuses()
        .map(|(_, status)| snapshot::Status::from(status))
        .collect();
    let given = kept_weights(&engine, &[]);
    let rows = model.rows();

    let snap = snapshot::Snapshot::from_statuses_and_weights(&model, &statuses, &given).unwrap();
    let mut other = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    other.load(&snap).unwrap();
    assert_eq!(other.dual().pricing().weights().values(), given.as_slice());
    assert_eq!(
        other.dual().pricing().weights().provenance(),
        weight::Provenance::Unweighed
    );
    assert_eq!(
        other.dual().debt(),
        owed([crate::basis::work::Work::refactor(rows)])
    );
    assert_eq!(
        snap.weights().unwrap().weights(),
        engine
            .basis(snapshot::Weights::Keep)
            .weights()
            .unwrap()
            .weights()
    );

    let short = given.get(1..).unwrap();
    assert_eq!(
        snapshot::Snapshot::from_statuses_and_weights(&model, &statuses, short),
        Err(snapshot::Error::Weights {
            given: u64::from(rows) - 1,
            rows
        })
    );
    for bad in [
        0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        1e-300,
        policy::DSE_WEIGHT_FLOOR / 2.0,
        f64::MAX,
    ] {
        let mut weights = given.clone();
        *weights.get_mut(3).unwrap() = bad;
        assert_eq!(
            snapshot::Snapshot::from_statuses_and_weights(&model, &statuses, &weights),
            Err(snapshot::Error::Weight { at: 3 })
        );
    }
    assert!(matches!(
        snapshot::Snapshot::from_statuses_and_weights(&model, statuses.get(1..).unwrap(), &given),
        Err(snapshot::Error::Statuses { .. })
    ));
}

// A dropped row whose logical is nonbasic takes one basic out of the basis, alike with and
// without the kept weights: the rest loads without a factor repair, the kept weights are exact
// and match the norms a rebuild without them weighs afresh, and both reach the optimum of an
// engine built on the kept rows from the slack basis, on the four instances at the optimum and
// halfway to it, with every, every second and every fifth nonbasic logical dropped beside every
// third basic one. Taken together the repaired starts take no more pivots than the slack ones.
#[test]
fn a_dropped_nonbasic_logical_takes_one_basic_out_alike_under_both_weights() {
    let (mut repaired, mut slack, mut runs) = (0, 0, Vec::new());
    for (name, halfway) in INSTANCES
        .iter()
        .flat_map(|&name| [(name, false), (name, true)])
    {
        let settings = policy::SimplexPolicy::default();
        let engine = if halfway {
            stopped(committed(name), settings)
        } else {
            solved(committed(name), settings)
        };
        for stride in [1, 2, 5] {
            let nonbasic = nonbasic_rows(&engine, stride);
            assert!(!nonbasic.is_empty(), "{name}");
            let mut drop = nonbasic.clone();
            drop.extend(basic_rows(&engine, 3));
            let mut kept = engine.rebuild(&drop, snapshot::Weights::Keep).unwrap();
            let mut dropped = engine.rebuild(&drop, snapshot::Weights::Drop).unwrap();
            let removed = u32::try_from(nonbasic.len()).unwrap();

            for rebuilt in [&mut kept, &mut dropped] {
                assert_eq!(
                    rebuilt.start(),
                    rebuilt::Start::Repaired { removed },
                    "{name} {stride}"
                );
                let counters = rebuilt.engine().counters();
                assert_eq!(counters.rebuilds.routine.load, 1, "{name} {stride}");
                assert_eq!(counters.rebuilds.numerical.repaired, 0, "{name} {stride}");
                assert!(counters.touched.linear.ftran > 0, "{name} {stride}");
            }
            assert_eq!(statuses(&mut kept), statuses(&mut dropped), "{name}");
            assert_eq!(
                kept.engine().dual().pricing().weights().provenance(),
                weight::Provenance::Exact
            );
            let exact = dropped
                .engine()
                .dual()
                .pricing()
                .weights()
                .values()
                .to_vec();
            let ours = kept.engine().dual().pricing().weights().values().to_vec();
            for (position, (ours, exact)) in ours.iter().zip(&exact).enumerate() {
                assert!(
                    (ours - exact).abs() <= 1e-9 * exact.abs().max(1.0),
                    "{name} {stride} position {position}: {ours} against {exact}"
                );
            }

            let model = Arc::new(kept.engine().model().clone());
            let mut cold = session::Session::new(model, settings);
            let (theirs, cold_pivots) = solve_pivots(&mut cold);
            for rebuilt in [&mut kept, &mut dropped] {
                let (objective, pivots) = solve_pivots(rebuilt.engine());
                assert!(
                    (objective - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()),
                    "{name} {stride}: {objective} against {theirs}"
                );
                repaired += pivots;
                runs.push(format!(
                    "{name} {halfway} {stride}: {pivots} against {cold_pivots}"
                ));
            }
            slack += 2 * cold_pivots;
        }
    }
    assert!(
        !runs.is_empty() && repaired <= slack,
        "{repaired} pivots from the repaired bases, {slack} from the slack basis: {runs:#?}"
    );
}

// Only the positions whose rows of B⁻¹ the repair changed are weighed afresh: a weighted repaired
// rebuild owes its refactorisation and fewer weighings than the rows, where one without weights
// weighs every row.
#[test]
fn a_repaired_rebuild_weighs_only_the_rows_it_changed() {
    for &name in &INSTANCES {
        let engine = solved(committed(name), policy::SimplexPolicy::default());
        let drop = nonbasic_rows(&engine, 5);
        let mut kept = engine.rebuild(&drop, snapshot::Weights::Keep).unwrap();
        let mut dropped = engine.rebuild(&drop, snapshot::Weights::Drop).unwrap();
        let rows = kept.engine().model().rows();
        assert_eq!(
            dropped.engine().dual().debt(),
            owed([
                crate::basis::work::Work::refactor(rows),
                crate::basis::work::Work::reweigh(rows)
            ])
        );
        let debt = kept.engine().dual().debt();
        let weighed = (0..rows).find(|&count| {
            debt == owed([
                crate::basis::work::Work::refactor(rows),
                crate::basis::work::Work::reweigh(count),
            ])
        });
        assert!(weighed.is_some(), "{name}: {debt:?}");
    }
}

#[test]
fn rebuild_preserves_pending_copies() {
    for &name in &INSTANCES {
        let mut engine = solved(committed(name), policy::SimplexPolicy::default());
        let _hold = engine.hold();
        let expected = engine.pending_copies();
        assert!(expected > 0, "{name}");

        for (weights, drop) in [
            (snapshot::Weights::Keep, Vec::new()),
            (snapshot::Weights::Keep, basic_rows(&engine, 2)),
            (snapshot::Weights::Drop, nonbasic_rows(&engine, 5)),
        ] {
            let mut rebuilt = engine.rebuild(&drop, weights).unwrap();
            assert_eq!(rebuilt.engine().pending_copies(), expected, "{name}");
            let mut clk = milp_core::clock::DetClock::new(
                milp_core::clock::WorkerId::MAIN,
                milp_core::clock::FamilyWeights::default(),
            );
            rebuilt.engine().settle_copies(&mut clk);
            assert_eq!(rebuilt.engine().pending_copies(), 0, "{name}");
            assert!(clk.spent_sub_ticks() > 0, "{name}");
        }
    }
}

#[test]
fn basic_columns_matches_optimal_view_basic_statuses_across_width_ladder() {
    for cols in [4_usize, 16, 64] {
        let mut build = builder::Builder::new();
        let vars: Vec<_> = (0..cols)
            .map(|_| build.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        let row0 = fixture::terms(
            vars.iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from(i).unwrap() + 1)),
        );
        let row1 = fixture::terms(
            vars.iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from(cols - i).unwrap_or(1))),
        );
        build.row(row0, row::Range::AtLeast(10)).unwrap();
        build.row(row1, row::Range::AtMost(25)).unwrap();
        let costs = fixture::terms(
            vars.iter()
                .enumerate()
                .map(|(i, &c)| (c, (i64::try_from(i).unwrap() % 5) + 1)),
        );
        let (build, _) = build.objective(costs).unwrap();
        let model = Arc::new(build.build());
        let mut engine = session::Session::new(model, policy::SimplexPolicy::default());
        let req = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(10_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let expected: Vec<u32> = match engine.solve(req).unwrap() {
            solve::Outcome::Optimal(view) => vars
                .iter()
                .copied()
                .filter(|&c| view.status(c) == Some(snapshot::Status::Basic))
                .map(column::Id::get)
                .collect(),
            other => panic!("cols={cols}: unexpected outcome {other:?}"),
        };
        let mut got: Vec<u32> = engine.basic_columns().map(column::Id::get).collect();
        got.sort_unstable();
        assert_eq!(got, expected, "cols={cols}");
    }
}

#[test]
fn clean_loaded_basis_zero_updates_skips_possibly_optimal_rebuild() {
    for k in [1_usize, 2, 4, 8] {
        let n = 16_usize;
        let mut build = builder::Builder::new();
        let cols: Vec<_> = (0..n)
            .map(|_| build.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        let row0 = fixture::terms(cols.iter().take(4).map(|&c| (c, 1)));
        build.row(row0, row::Range::AtLeast(4)).unwrap();
        let row1 = fixture::terms(cols.iter().skip(4).map(|&c| (c, 1)));
        build.row(row1, row::Range::AtMost(20)).unwrap();
        let costs = fixture::terms(
            cols.iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from(i).unwrap() + 1)),
        );
        let (build, _) = build.objective(costs).unwrap();
        let model = Arc::new(build.build());

        let req = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(10_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let mut root = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        assert!(matches!(
            root.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        let snap = root.basis(snapshot::Weights::Keep);

        let mut warm = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        warm.load(&snap).unwrap();
        assert_eq!(warm.shared_basis().inverse().updates(), 0);

        let mut cold = session::Session::new(model, policy::SimplexPolicy::default());
        for step in 0..k {
            let target = *cols.get(4 + step).unwrap();
            let _ = warm.tighten(target, crate::bound::Side::Upper, 5).unwrap();
            let _ = cold.tighten(target, crate::bound::Side::Upper, 5).unwrap();

            let before = warm.counters();
            let warm_bits = match warm.solve(req).unwrap() {
                solve::Outcome::Optimal(view) => {
                    let safe = view.safe().unwrap().unwrap();
                    (
                        safe.value().approximate().to_bits(),
                        format!("{:?}", safe.value()),
                    )
                }
                other => panic!("k={k}, step={step}: unexpected warm outcome {other:?}"),
            };
            let after = warm.counters();
            assert_eq!(
                after.rebuilds.verification.possibly_optimal,
                before.rebuilds.verification.possibly_optimal,
                "k={k}, step={step}: updates()==0 must skip PossiblyOptimal rebuild"
            );
            assert_eq!(after.pivots, before.pivots, "k={k}, step={step}");
            assert_eq!(warm.shared_basis().inverse().updates(), 0);

            let cold_bits = match cold.solve(req).unwrap() {
                solve::Outcome::Optimal(view) => {
                    let safe = view.safe().unwrap().unwrap();
                    (
                        safe.value().approximate().to_bits(),
                        format!("{:?}", safe.value()),
                    )
                }
                other => panic!("k={k}, step={step}: unexpected cold outcome {other:?}"),
            };
            assert_eq!(warm_bits, cold_bits, "k={k}, step={step}");
        }
    }
}

#[test]
fn check_trigger_transitions_across_cut_and_warm_dual_recovery() {
    use crate::basis::maintenance;

    let mut build = builder::Builder::new();
    let cols: Vec<_> = (0..6)
        .map(|_| build.column(fixture::bounds(0, 10)).unwrap())
        .collect();
    let r0 = fixture::terms(cols.iter().take(3).map(|&c| (c, 1)));
    build.row(r0, row::Range::AtLeast(3)).unwrap();
    let r1 = fixture::terms(cols.iter().skip(3).map(|&c| (c, 1)));
    build.row(r1, row::Range::AtMost(12)).unwrap();
    let costs = fixture::terms(
        cols.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i).unwrap() + 1)),
    );
    let (build, _) = build.objective(costs).unwrap();
    let model = Arc::new(build.build());

    let req = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(10_000)),
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let mut root = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    assert!(matches!(
        root.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    let snap = root.basis(snapshot::Weights::Keep);

    let mut warm = session::Session::new(model, policy::SimplexPolicy::default());
    warm.load(&snap).unwrap();
    assert_eq!(
        warm.shared_basis().trust().trigger(),
        maintenance::CheckTrigger::FreshOrLoad
    );

    // Appending a cut transitions CheckTrigger to Cut so post-cut zero-update rebuilds are counted.
    warm.append_row(
        fixture::terms([(*cols.first().unwrap(), 1)]),
        row::Range::AtMost(10),
    )
    .unwrap();
    assert_eq!(
        warm.shared_basis().trust().trigger(),
        maintenance::CheckTrigger::Cut
    );

    let before_cut_solve = warm.counters();
    assert!(matches!(
        warm.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    let after_cut_solve = warm.counters();
    assert!(
        after_cut_solve.rebuilds.verification.possibly_optimal
            > before_cut_solve.rebuilds.verification.possibly_optimal
    );
    assert_eq!(
        warm.shared_basis().trust().trigger(),
        maintenance::CheckTrigger::FreshOrLoad
    );

    // Warm dual trouble updates check trigger to `ResidualOrDrift`, and a clean warm solve
    // restores `FreshOrLoad` standing.
    let target = *cols.first().unwrap();
    let _ = warm.tighten(target, crate::bound::Side::Upper, 1).unwrap();
    warm.shared_basis_mut().distrust_from_trouble();
    assert_eq!(
        warm.shared_basis().trust().trigger(),
        maintenance::CheckTrigger::ResidualOrDrift
    );

    assert!(matches!(
        warm.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert_eq!(
        warm.shared_basis().trust().trigger(),
        maintenance::CheckTrigger::FreshOrLoad
    );
}

#[test]
fn apply_polish_step_covers_all_ladder_rungs_and_refine_primals() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x0, 1), (x1, 2)]), row::Range::AtLeast(4))
        .unwrap();
    b.row(fixture::terms([(x0, 2), (x1, 1)]), row::Range::AtLeast(4))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, 3), (x1, 2)])).unwrap();
    let model = Arc::new(b.build());
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));

    // Exercise `Equilibrated` (`LADDER[2]` switches to `BoxRow` and `finish_polish` restores it),
    // plus `Dual`, `Primal`, `Sifting`, and `Auto` engines.
    for method in [
        policy::Method::Dual,
        policy::Method::Primal,
        policy::Method::Sifting,
        policy::Method::Auto,
    ] {
        let base = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method,
                ..policy::DispatchPolicy::default()
            },
            scaling: policy::ScalingPolicy {
                mode: policy::Scaling::Equilibrated,
                ..policy::ScalingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut sess = session::Session::new(Arc::clone(&model), base);
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));

        let mut clk = milp_core::clock::DetClock::new(
            milp_core::clock::WorkerId::MAIN,
            milp_core::clock::FamilyWeights::default(),
        );
        assert!(sess.refine_primals_with_clock(&mut clk).unwrap());
        let pivots_before = sess.counters().pivots;
        let init_snap = sess.basis(snapshot::Weights::Drop);
        let mut backup = sess.begin_polish();

        for (idx, pass) in policy::Polish::LADDER.into_iter().enumerate() {
            let source = if idx == 0 {
                session::PolishBasisSource::Live
            } else {
                session::PolishBasisSource::RestoreInitial
            };
            sess.apply_polish_step(pass, &mut backup, source).unwrap();
            assert_eq!(sess.counters().pivots, pivots_before);
            if pass.start() == policy::PolishStart::Cold {
                // Cold rebuild must charge non-zero copied setup debt onto DetClock.
                assert!(sess.pending_copies() > 0);
            }
            let mut rung_clk = milp_core::clock::DetClock::new(
                milp_core::clock::WorkerId::MAIN,
                milp_core::clock::FamilyWeights::default(),
            );
            assert!(matches!(
                sess.solve_with_clock(req, None, &mut rung_clk).unwrap(),
                solve::Outcome::Optimal(_)
            ));
            assert!(rung_clk.spent_sub_ticks() > 0);
        }

        let opt_snap = sess.basis(snapshot::Weights::Keep);
        let mut fin_clk = milp_core::clock::DetClock::new(
            milp_core::clock::WorkerId::MAIN,
            milp_core::clock::FamilyWeights::default(),
        );
        sess.finish_polish(backup, Some(&opt_snap), &mut fin_clk)
            .unwrap();
        assert_eq!(sess.policy(), base);
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));

        // Verify failed-rung Warm recovery restores `init_snap` rather than keeping a degraded basis,
        // and `finish_polish(..., None, ...)` restores `base` + `init_snap` on all-rung failure.
        let slack_snap =
            session::Session::new(Arc::clone(&model), base).basis(snapshot::Weights::Drop);
        assert_ne!(init_snap, slack_snap);
        let [r0, r1, r2, _] = policy::Polish::LADDER;
        let mut fail_backup = sess.begin_polish();
        sess.apply_polish_step(r0, &mut fail_backup, session::PolishBasisSource::Live)
            .unwrap();
        sess.load(&slack_snap).unwrap();
        assert_eq!(sess.basis(snapshot::Weights::Drop), slack_snap);
        sess.apply_polish_step(
            r1,
            &mut fail_backup,
            session::PolishBasisSource::RestoreInitial,
        )
        .unwrap();
        assert_eq!(sess.basis(snapshot::Weights::Drop), init_snap);

        // Switch to `BoxRow` via `LADDER[2]`, then finish with `None` (all rungs failed).
        sess.apply_polish_step(
            r2,
            &mut fail_backup,
            session::PolishBasisSource::RestoreInitial,
        )
        .unwrap();
        sess.finish_polish(fail_backup, None, &mut fin_clk).unwrap();
        assert_eq!(sess.policy(), base);
        assert_eq!(sess.basis(snapshot::Weights::Drop), init_snap);
    }
}

#[test]
fn cold_polish_reposition_respects_narrowed_free_bounds_on_column_and_row() {
    let mut b = builder::Builder::new();
    let x_free_col = b
        .steered(
            column::Bounds::steered(
                milp_core::domain::Endpoint::Free,
                milp_core::domain::Endpoint::Free,
            )
            .unwrap(),
            column::Steering::BOTH,
        )
        .unwrap();
    let x_pos = b.column(fixture::bounds(0, 100)).unwrap();
    let r_free = b
        .row(
            fixture::terms([(x_free_col, 1), (x_pos, 1)]),
            row::Range::AtLeast(-50),
        )
        .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x_free_col, -1), (x_pos, 1)]))
        .unwrap();
    let model = Arc::new(b.build());
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));
    let [_, _, _, cold_rung] = policy::Polish::LADDER;

    for method in [policy::Method::Primal, policy::Method::Sifting] {
        let base = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method,
                crash: policy::Crash::Off,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut sess = session::Session::new(Arc::clone(&model), base);
        assert_eq!(
            sess.tighten(x_free_col, crate::bound::Side::Upper, -10)
                .unwrap(),
            crate::bound::Tightened::Applied
        );
        assert_eq!(
            sess.restrict(r_free, crate::bound::Side::Upper, -5)
                .unwrap(),
            crate::bound::Tightened::Applied
        );

        let mut backup = sess.begin_polish();
        sess.apply_polish_step(
            cold_rung,
            &mut backup,
            session::PolishBasisSource::RestoreInitial,
        )
        .unwrap();

        // `x_free_col` was narrowed to `<= -10`, so cold Primal/Sifting repositioning must
        // place it at `Upper` (`-10 * scale`), never on the dummy `-2^53` steering stand-in.
        let col_var = slot::Var::from(x_free_col);
        assert_eq!(
            sess.state().partition().status(col_var).unwrap(),
            partition::Status::Upper
        );
        assert_eq!(
            sess.state().primal().value(col_var).unwrap(),
            sess.state()
                .domain()
                .rest(col_var, partition::Status::Upper)
                .unwrap()
                .unwrap()
        );

        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        let opt_snap = sess.basis(snapshot::Weights::Keep);
        let mut fin_clk = milp_core::clock::DetClock::new(
            milp_core::clock::WorkerId::MAIN,
            milp_core::clock::FamilyWeights::default(),
        );
        sess.finish_polish(backup, Some(&opt_snap), &mut fin_clk)
            .unwrap();
    }
}

#[test]
fn replace_objective_preserves_primal_weights_and_factored_basis() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    let x2 = b.column(fixture::bounds(0, 10)).unwrap();
    let x3 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(
        fixture::terms([(x0, 2), (x1, 1), (x2, 1)]),
        row::Range::AtMost(12),
    )
    .unwrap();
    b.row(
        fixture::terms([(x0, 1), (x1, 3), (x3, 1)]),
        row::Range::AtMost(15),
    )
    .unwrap();
    b.row(
        fixture::terms([(x0, 1), (x1, 1), (x2, 2), (x3, 2)]),
        row::Range::AtLeast(6),
    )
    .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x0, -5), (x1, -4), (x2, -2), (x3, -1)]))
        .unwrap();
    let model = Arc::new(b.build());
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));

    for (method, pricing) in [
        (policy::Method::Primal, policy::PrimalPricing::SteepestEdge),
        (policy::Method::Primal, policy::PrimalPricing::Devex),
        (policy::Method::Primal, policy::PrimalPricing::Auto),
        (policy::Method::Auto, policy::PrimalPricing::SteepestEdge),
    ] {
        let settings = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method,
                warm_method: policy::WarmMethod::Strict,
                crash: policy::Crash::Off,
                ..policy::DispatchPolicy::default()
            },
            pricing: policy::PricingPolicy {
                primal_pricing: pricing,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut sess = session::Session::new(Arc::clone(&model), settings);
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        // For Method::Auto on this cold LP, force Primal to own the warm basis first when Dual ran cold.
        if sess.last_engine() != session::ActiveEngine::Primal {
            sess.set_method(policy::Method::Primal).unwrap();
            let same_obj = fixture::terms([(x0, -5), (x1, -4), (x2, -2), (x3, -1)]);
            sess.replace_objective(same_obj).unwrap();
            assert!(matches!(
                sess.solve(req).unwrap(),
                solve::Outcome::Optimal(_)
            ));
            sess.set_method(method).unwrap();
        }

        let weights_before = sess
            .body
            .engines
            .primal()
            .expect("primal engine active")
            .edge_weights()
            .to_vec();
        let pivots_before = sess.counters().pivots;

        // Pure scalar-multiple objective replacement keeps the same optimal basis and 0 pivots:
        // Primal edge weights and factored basis must be preserved bit-for-bit.
        let scaled_obj = fixture::terms([(x0, -10), (x1, -8), (x2, -4), (x3, -2)]);
        sess.replace_objective(scaled_obj).unwrap();
        assert!(
            sess.body
                .engines
                .primal()
                .expect("primal engine active")
                .preserves_weights_next_begin()
        );
        assert_eq!(
            sess.shared_basis().inverse().status(),
            crate::basis::inverse::Status::Factored
        );
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(sess.counters().pivots, pivots_before);
        assert_eq!(
            sess.body
                .engines
                .primal()
                .expect("primal engine active")
                .edge_weights(),
            weights_before.as_slice()
        );

        // Flipping the objective forces pivots to a different optimal vertex while staying sound.
        let flipped_obj = fixture::terms([(x0, 3), (x1, 2), (x2, -6), (x3, -5)]);
        sess.replace_objective(flipped_obj.clone()).unwrap();
        assert_eq!(
            sess.shared_basis().inverse().status(),
            crate::basis::inverse::Status::Factored
        );
        let warm_val = match sess.solve(req).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value().approximate(),
            other => {
                panic!("warm Primal solve failed for ({method:?}, {pricing:?}): {other:?}")
            }
        };

        let mut cold = session::Session::new(
            Arc::new(sess.model().clone()),
            policy::SimplexPolicy::default(),
        );
        let cold_val = match cold.solve(req).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value().approximate(),
            other => panic!("cold oracle failed: {other:?}"),
        };
        assert!(
            (warm_val - cold_val).abs() <= 1e-8 * (1.0 + cold_val.abs()),
            "mismatch for ({method:?}, {pricing:?}): warm={warm_val}, cold={cold_val}"
        );
    }
}

#[test]
fn replace_objective_after_bound_or_dual_switch_stays_sound() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x0, 1), (x1, 2)]), row::Range::AtLeast(4))
        .unwrap();
    b.row(fixture::terms([(x0, 2), (x1, 1)]), row::Range::AtMost(14))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, 3), (x1, 2)])).unwrap();
    let model = Arc::new(b.build());
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));

    let mut sess = session::Session::new(
        Arc::clone(&model),
        policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Primal,
                crash: policy::Crash::Off,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        },
    );
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    // Bound tightening before replace_objective must still recompute x_B and Phase I/II.
    assert_eq!(
        sess.tighten(x1, crate::bound::Side::Upper, 1).unwrap(),
        crate::bound::Tightened::Applied
    );
    sess.replace_objective(fixture::terms([(x0, 1), (x1, 5)]))
        .unwrap();
    let opt_after_tighten = match sess.solve(req).unwrap() {
        solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value().approximate(),
        other => panic!("post-tighten replace_objective solve failed: {other:?}"),
    };
    assert!(
        (opt_after_tighten - 4.0).abs() <= 1e-8,
        "expected optimal value 4.0 at x0=4,x1=0; got {opt_after_tighten}"
    );

    // Switching to Dual and altering bounds/basis before returning to Primal must reseed weights.
    sess.set_method(policy::Method::Dual).unwrap();
    assert_eq!(
        sess.tighten(x0, crate::bound::Side::Lower, 3).unwrap(),
        crate::bound::Tightened::Applied
    );
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    sess.set_method(policy::Method::Primal).unwrap();
    sess.replace_objective(fixture::terms([(x0, 2), (x1, 3)]))
        .unwrap();
    let opt_after_dual = match sess.solve(req).unwrap() {
        solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value().approximate(),
        other => panic!("post-Dual replace_objective solve failed: {other:?}"),
    };
    assert!(
        (opt_after_dual - 7.5).abs() <= 1e-8,
        "expected optimal value 7.5 at x0=3,x1=0.5; got {opt_after_dual}"
    );
}

#[test]
fn set_perturbation_seed_updates_basis_tolerances_on_dual_session() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 5)).unwrap();
    let (b, _) = b.objective(fixture::terms([(x, 1)])).unwrap();
    let model = Arc::new(b.build());
    let mut policy = policy::SimplexPolicy::default();
    policy.dispatch.method = policy::Method::Dual;
    let initial_seed = policy.perturbation.seed;
    let new_seed = initial_seed.wrapping_add(12345);
    let mut sess = session::Session::new(model, policy);

    assert_eq!(sess.body.basis.tolerances().perturbation.seed, initial_seed);
    sess.set_perturbation_seed(new_seed);
    assert_eq!(sess.body.basis.tolerances().perturbation.seed, new_seed);
    assert_eq!(sess.spec.settings.perturbation.seed, new_seed);
}

#[test]
fn apply_polish_step_warm_same_scaling_invalidates_hot_hold() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x0, 1), (x1, 2)]), row::Range::AtLeast(4))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, 3), (x1, 2)])).unwrap();
    let model = Arc::new(b.build());
    let base = policy::SimplexPolicy::default();
    let mut sess = session::Session::new(model, base);
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    let hold = sess.hold();
    let mut backup = sess.begin_polish();
    let rung = policy::Polish::LADDER[0];
    let polish_policy = rung.apply(base);
    assert_ne!(rung.start(), policy::PolishStart::Cold);
    assert_eq!(polish_policy.scaling.mode, base.scaling.mode);
    assert_ne!(
        polish_policy.numerical.feasibility,
        base.numerical.feasibility
    );
    sess.apply_polish_step(rung, &mut backup, session::PolishBasisSource::Live)
        .unwrap();

    assert_eq!(sess.resume(&hold), Err(session::hold::Error::Stale));
    assert_eq!(sess.policy(), polish_policy);
    assert_eq!(
        sess.body.basis.tolerances().numerical.feasibility,
        polish_policy.numerical.feasibility
    );
}

#[test]
fn finish_polish_target_matches_live_invalidates_hot_hold() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x0, 1), (x1, 2)]), row::Range::AtLeast(4))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, 3), (x1, 2)])).unwrap();
    let model = Arc::new(b.build());
    let base = policy::SimplexPolicy::default();
    let mut sess = session::Session::new(model, base);
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    let mut backup = sess.begin_polish();
    let rung = policy::Polish::LADDER[0];
    let polish_policy = rung.apply(base);
    assert_ne!(rung.start(), policy::PolishStart::Cold);
    assert_eq!(polish_policy.scaling.mode, base.scaling.mode);
    assert_ne!(
        polish_policy.numerical.feasibility,
        base.numerical.feasibility
    );
    sess.apply_polish_step(rung, &mut backup, session::PolishBasisSource::Live)
        .unwrap();
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert_eq!(
        sess.body.basis.inverse().status(),
        crate::basis::inverse::Status::Factored
    );
    assert_eq!(
        sess.body.basis.tolerances().numerical.feasibility,
        polish_policy.numerical.feasibility
    );

    let opt_snap = sess.basis(snapshot::Weights::Keep);
    let hold = sess.hold();
    let mut fin_clk = milp_core::clock::DetClock::new(
        milp_core::clock::WorkerId::MAIN,
        milp_core::clock::FamilyWeights::default(),
    );
    sess.finish_polish(backup, Some(&opt_snap), &mut fin_clk)
        .unwrap();

    assert_eq!(sess.policy(), base);
    assert_eq!(
        sess.body.basis.tolerances().numerical.feasibility,
        base.numerical.feasibility
    );
    assert_eq!(sess.resume(&hold), Err(session::hold::Error::Stale));
    assert_eq!(
        sess.body.basis.tolerances().numerical.feasibility,
        base.numerical.feasibility
    );
}

#[test]
fn finish_polish_fallback_none_rejects_polish_hold_and_preserves_base_tolerances() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x0, 1), (x1, 2)]), row::Range::AtLeast(4))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, 3), (x1, 2)])).unwrap();
    let model = Arc::new(b.build());
    let base = policy::SimplexPolicy::default();
    let mut sess = session::Session::new(model, base);
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    let mut backup = sess.begin_polish();
    let rung = policy::Polish::LADDER[0];
    let polish_policy = rung.apply(base);
    assert_ne!(rung.start(), policy::PolishStart::Cold);
    assert_eq!(polish_policy.scaling.mode, base.scaling.mode);
    assert_ne!(
        polish_policy.numerical.feasibility,
        base.numerical.feasibility
    );
    sess.apply_polish_step(rung, &mut backup, session::PolishBasisSource::Live)
        .unwrap();
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    let hold = sess.hold();
    let mut fin_clk = milp_core::clock::DetClock::new(
        milp_core::clock::WorkerId::MAIN,
        milp_core::clock::FamilyWeights::default(),
    );
    sess.finish_polish(backup, None, &mut fin_clk).unwrap();

    assert_eq!(sess.policy(), base);
    assert_eq!(
        sess.body.basis.tolerances().numerical.feasibility,
        base.numerical.feasibility
    );
    assert_eq!(sess.resume(&hold), Err(session::hold::Error::Stale));
    assert_eq!(
        sess.body.basis.tolerances().numerical.feasibility,
        base.numerical.feasibility
    );
}

#[test]
fn base_hold_survives_warm_same_scaling_polish_round_trip() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x0, 1), (x1, 2)]), row::Range::AtLeast(4))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, 3), (x1, 2)])).unwrap();
    let model = Arc::new(b.build());
    let base = policy::SimplexPolicy::default();
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));
    let rung = policy::Polish::LADDER[0];
    assert_ne!(rung.start(), policy::PolishStart::Cold);
    assert_eq!(rung.apply(base).scaling.mode, base.scaling.mode);

    for use_opt_snap in [true, false] {
        let mut sess = session::Session::new(Arc::clone(&model), base);
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        let hold = sess.hold();
        let mut backup = sess.begin_polish();
        sess.apply_polish_step(rung, &mut backup, session::PolishBasisSource::Live)
            .unwrap();
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        let opt_snap = use_opt_snap.then(|| sess.basis(snapshot::Weights::Keep));
        let mut fin_clk = milp_core::clock::DetClock::new(
            milp_core::clock::WorkerId::MAIN,
            milp_core::clock::FamilyWeights::default(),
        );
        sess.finish_polish(backup, opt_snap.as_ref(), &mut fin_clk)
            .unwrap();

        assert_eq!(sess.resume(&hold), Ok(()));
        assert_eq!(sess.policy(), base);
        assert_eq!(
            sess.body.basis.tolerances().numerical.feasibility,
            base.numerical.feasibility
        );
    }
}

#[test]
fn set_perturbation_seed_invalidates_hot_hold() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 5)).unwrap();
    let (b, _) = b.objective(fixture::terms([(x, 1)])).unwrap();
    let model = Arc::new(b.build());
    let mut policy = policy::SimplexPolicy::default();
    policy.dispatch.method = policy::Method::Dual;
    let initial_seed = policy.perturbation.seed;
    let new_seed = initial_seed.wrapping_add(12345);
    let mut sess = session::Session::new(model, policy);
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    let hold = sess.hold();
    sess.set_perturbation_seed(initial_seed);
    assert!(sess.resume(&hold).is_ok());

    let hold = sess.hold();
    sess.set_perturbation_seed(new_seed);
    assert_eq!(sess.resume(&hold), Err(session::hold::Error::Stale));
    assert_eq!(sess.body.basis.tolerances().perturbation.seed, new_seed);
    assert_eq!(sess.spec.settings.perturbation.seed, new_seed);
}
