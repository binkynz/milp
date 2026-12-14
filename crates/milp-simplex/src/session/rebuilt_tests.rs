//! Tests for compacted session rebuilds, basis repair, and weight preservation.

use std::sync::Arc;

use crate::dual::{devex_weight as weight, iteration};
use crate::index::Key as _;
use crate::model::{
    self, column, row, {builder, fixture, generator},
};
use crate::session::{self, rebuilt, snapshot};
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

fn owed(works: impl IntoIterator<Item = iteration::Work>) -> iteration::Debt {
    let mut debt = iteration::Debt::default();
    for work in works {
        debt.owe(work);
    }
    debt
}

fn objective(engine: &mut session::Session) -> f64 {
    match engine.solve(request()).unwrap() {
        solve::Outcome::Optimal(view) => view.objective(),
        other => panic!("{other:?}"),
    }
}

fn solve_pivots(engine: &mut session::Session) -> (f64, u64) {
    match engine.solve(request()).unwrap() {
        solve::Outcome::Optimal(view) => (view.objective(), engine.counters().pivots),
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
                owed([iteration::Work::refactor(rows)])
            );
            assert_eq!(
                dropped.engine().dual().debt(),
                owed([
                    iteration::Work::refactor(rows),
                    iteration::Work::reweigh(rows)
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
    recalled.engines.dual_mut().pricing_mut().recall();
    for engine in [stopped(Arc::clone(&model), devex), recalled] {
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
    assert_eq!(other.dual().debt(), owed([iteration::Work::refactor(rows)]));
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
                iteration::Work::refactor(rows),
                iteration::Work::reweigh(rows)
            ])
        );
        let debt = kept.engine().dual().debt();
        let weighed = (0..rows).find(|&count| {
            debt == owed([
                iteration::Work::refactor(rows),
                iteration::Work::reweigh(count),
            ])
        });
        assert!(weighed.is_some(), "{name}: {debt:?}");
    }
}
