use std::sync::Arc;

use crate::dual::iteration;
use crate::dual::pricing_weight as weight;
use crate::engine::{self, rebuilt, settings, tests};
use crate::index::Key as _;
use crate::model::{builder, fixture, generator};
use crate::{basis, column, outcome, row, slot, solve, tolerance};

// Unit checks of the weighted rebuild and of given snapshot weights, because only the crate sees the weights and their provenance.

pub(super) const INSTANCES: [&str; 4] = [
    "stress-15x25-p10-s1",
    "stress-50x100-p10-s1",
    "share-50x100-p20-s1-reachable",
    "scenario-50x100-distinct",
];

pub(super) fn solved(
    model: Arc<crate::model::Model>,
    settings: settings::Settings,
) -> engine::Engine {
    let mut engine = engine::Engine::new(model, settings);
    let request = solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(1_000_000),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    };
    assert!(matches!(
        engine.solve(request).unwrap(),
        outcome::Outcome::Optimal(_)
    ));
    engine
}

// Solved to half the pivots its optimum takes, at least one.
pub(super) fn stopped(
    model: Arc<crate::model::Model>,
    settings: settings::Settings,
) -> engine::Engine {
    let pivots = solved(Arc::clone(&model), settings).counters().pivots;
    let mut engine = engine::Engine::new(model, settings);
    let request = solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(u32::try_from(pivots / 2).unwrap().max(1)),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let _ = engine.solve(request).unwrap();
    engine
}

pub(super) fn committed(name: &str) -> Arc<crate::model::Model> {
    let instance = generator::committed()
        .into_iter()
        .find(|instance| instance.name == name)
        .unwrap();
    Arc::new(fixture::model(&instance))
}

// Every `stride`-th row whose logical is basic.
pub(super) fn basic_rows(engine: &engine::Engine, stride: usize) -> Vec<row::Id> {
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

// The weights of the basics that stay, in variable order.
fn kept_weights(engine: &engine::Engine, drop: &[row::Id]) -> Vec<f64> {
    let structurals = engine.model().columns();
    let mut kept: Vec<(slot::Var, f64)> = engine
        .state()
        .partition()
        .positions()
        .map(|(_, var)| var)
        .zip(engine.dual.pricing().weights().values().iter().copied())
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
    rebuilt.engine().dual.pricing().weights().values().to_vec()
}

fn provenance(rebuilt: &mut rebuilt::Rebuilt) -> weight::Provenance {
    rebuilt.engine().dual.pricing().weights().provenance()
}

pub(super) fn owed(works: impl IntoIterator<Item = iteration::Work>) -> iteration::Debt {
    let mut debt = iteration::Debt::default();
    for work in works {
        debt.owe(work);
    }
    debt
}

fn objective(engine: &mut engine::Engine) -> f64 {
    match engine.solve(tests::request(None)).unwrap() {
        outcome::Outcome::Optimal(view) => view.objective(),
        other => panic!("{other:?}"),
    }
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
        let settings = settings::Settings::default();
        let engine = if halfway {
            stopped(committed(name), settings)
        } else {
            solved(committed(name), settings)
        };
        for stride in [1, 2, 5] {
            let drop = basic_rows(&engine, stride);
            assert!(!drop.is_empty(), "{name}");
            let expected = kept_weights(&engine, &drop);
            let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
            let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
            let rows = kept.engine().model().rows();

            assert_eq!(kept.engine().counters().rebuilds.routine.load, 1, "{name}");
            assert_eq!(weights(&mut kept), expected, "{name} {stride}");
            assert_eq!(provenance(&mut kept), weight::Provenance::Exact, "{name}");
            assert_eq!(
                kept.engine().dual.debt(),
                owed([iteration::Work::refactor(rows)])
            );
            assert_eq!(
                dropped.engine().dual.debt(),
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
    let devex = settings::Settings {
        dual: settings::DualRules {
            devex: settings::Devex::Always,
            ..settings::DualRules::default()
        },
        ..settings::Settings::default()
    };
    let mut recalled = solved(Arc::clone(&model), settings::Settings::default());
    recalled.dual.basis_mut().pricing_mut().recall();
    for engine in [stopped(Arc::clone(&model), devex), recalled] {
        assert_ne!(
            (
                engine.dual.pricing().weights().provenance(),
                engine.dual.pricing().weights().pending()
            ),
            (weight::Provenance::Exact, weight::Pending::Nothing)
        );
        let drop = basic_rows(&engine, 2);
        let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
        let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
        assert!(
            kept.engine().dual.inverse().factor_nonzeros() <= tolerance::REWEIGH_FACTOR_NNZ_BUDGET
        );
        assert_eq!(kept.engine().counters().rebuilds.routine.load, 1);
        assert_eq!(provenance(&mut kept), weight::Provenance::Exact);
        assert_eq!(weights(&mut kept), weights(&mut dropped));
        assert_eq!(kept.engine().dual.debt(), dropped.engine().dual.debt());
        let ours = objective(kept.engine());
        let theirs = objective(dropped.engine());
        assert!((ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()));
    }
}

// Banded chain whose LU factor exceeds `REWEIGH_FACTOR_NNZ_BUDGET` without carried weights.
fn chain() -> Arc<crate::model::Model> {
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
    let dse = settings::Settings {
        dual: settings::DualRules {
            devex: settings::Devex::Off,
            ..settings::DualRules::default()
        },
        ..settings::Settings::default()
    };
    let devex = settings::Settings {
        dual: settings::DualRules {
            devex: settings::Devex::Always,
            ..settings::DualRules::default()
        },
        ..settings::Settings::default()
    };
    for (settings, carried) in [
        (dse, weight::Provenance::Exact),
        (devex, weight::Provenance::Unweighed),
    ] {
        let engine = solved(Arc::clone(&model), settings);
        let drop = basic_rows(&engine, 1);
        assert!(drop.len() > 10);

        let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
        let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
        assert!(
            kept.engine().dual.inverse().factor_nonzeros() > tolerance::REWEIGH_FACTOR_NNZ_BUDGET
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
    let engine = solved(Arc::clone(&model), settings::Settings::default());
    let statuses: Vec<basis::Status> = engine
        .state()
        .partition()
        .statuses()
        .map(|(_, status)| basis::Status::from(status))
        .collect();
    let given = kept_weights(&engine, &[]);
    let rows = model.rows();

    let snapshot = basis::Snapshot::from_statuses_and_weights(&model, &statuses, &given).unwrap();
    let mut other = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    other.load(&snapshot).unwrap();
    assert_eq!(other.dual.pricing().weights().values(), given.as_slice());
    assert_eq!(
        other.dual.pricing().weights().provenance(),
        weight::Provenance::Unweighed
    );
    assert_eq!(other.dual.debt(), owed([iteration::Work::refactor(rows)]));
    assert_eq!(
        snapshot.weights().unwrap().weights(),
        engine
            .basis(basis::Weights::Keep)
            .weights()
            .unwrap()
            .weights()
    );

    let short = given.get(1..).unwrap();
    assert_eq!(
        basis::Snapshot::from_statuses_and_weights(&model, &statuses, short),
        Err(basis::Error::Weights {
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
        tolerance::DSE_WEIGHT_FLOOR / 2.0,
        f64::MAX,
    ] {
        let mut weights = given.clone();
        *weights.get_mut(3).unwrap() = bad;
        assert_eq!(
            basis::Snapshot::from_statuses_and_weights(&model, &statuses, &weights),
            Err(basis::Error::Weight { at: 3 })
        );
    }
    assert!(matches!(
        basis::Snapshot::from_statuses_and_weights(&model, statuses.get(1..).unwrap(), &given),
        Err(basis::Error::Statuses { .. })
    ));
}

// Unit checks of the repaired rebuild, because only the crate sees the factor's repairs, the weights and their provenance.

// Every `stride`-th row whose logical is nonbasic.

fn nonbasic_rows(engine: &engine::Engine, stride: usize) -> Vec<row::Id> {
    let basic = basic_rows(engine, 1);
    (0..engine.model().rows())
        .map(row::Id::new)
        .filter(|row| !basic.contains(row))
        .step_by(stride)
        .collect()
}

fn statuses(rebuilt: &mut rebuilt::Rebuilt) -> Vec<basis::Status> {
    rebuilt
        .engine()
        .state()
        .partition()
        .statuses()
        .map(|(_, status)| basis::Status::from(status))
        .collect()
}

fn solve(engine: &mut engine::Engine) -> (f64, u64) {
    match engine.solve(tests::request(None)).unwrap() {
        outcome::Outcome::Optimal(view) => (view.objective(), engine.counters().pivots),
        other => panic!("{other:?}"),
    }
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
        let settings = settings::Settings::default();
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
            let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
            let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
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
                kept.engine().dual.pricing().weights().provenance(),
                weight::Provenance::Exact
            );
            let exact = dropped.engine().dual.pricing().weights().values().to_vec();
            let ours = kept.engine().dual.pricing().weights().values().to_vec();
            for (position, (ours, exact)) in ours.iter().zip(&exact).enumerate() {
                assert!(
                    (ours - exact).abs() <= 1e-9 * exact.abs().max(1.0),
                    "{name} {stride} position {position}: {ours} against {exact}"
                );
            }

            let model = Arc::new(kept.engine().model().clone());
            let mut cold = engine::Engine::new(model, settings);
            let (theirs, cold_pivots) = solve(&mut cold);
            for rebuilt in [&mut kept, &mut dropped] {
                let (objective, pivots) = solve(rebuilt.engine());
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
        let engine = solved(committed(name), settings::Settings::default());
        let drop = nonbasic_rows(&engine, 5);
        let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
        let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
        let rows = kept.engine().model().rows();
        assert_eq!(
            dropped.engine().dual.debt(),
            owed([
                iteration::Work::refactor(rows),
                iteration::Work::reweigh(rows)
            ])
        );
        let debt = kept.engine().dual.debt();
        let weighed = (0..rows).find(|&count| {
            debt == owed([
                iteration::Work::refactor(rows),
                iteration::Work::reweigh(count),
            ])
        });
        assert!(weighed.is_some(), "{name}: {debt:?}");
    }
}
