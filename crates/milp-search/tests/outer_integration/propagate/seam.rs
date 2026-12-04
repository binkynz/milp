use std::sync::Arc;

use milp_core::control::{net, work};
use milp_core::cut::families;
use milp_core::lp::domain as boxed;
use milp_core::lp::structure::store;
use milp_core::lp::{self, boxes, change, formulation, trail};
use milp_core::model::{column, level};
use milp_core::space::shared::Shared as _;
use milp_core::space::{record, validity};
use milp_core::testing::mixed;
use milp_search::state;
use milp_search::tree::propagate;
use milp_search::tree::{constants, settings};
use milp_simplex::{bound, row};

use super::{checker, domain, oracle, propagating};

// Four binaries of which the three heaviest conflict, `3·b0 + 3·b1 + 2·b2 + b3 ≤ 4`, and an
// integer z that b0 opens, `z − 3·b0 ≤ 0`; `second` is b1's box.
pub fn program(second: (i64, i64)) -> mixed::Mixed {
    mixed::Mixed {
        integers: vec![(0, 1), second, (0, 1), (0, 1), (0, 3)],
        continuous: Vec::new(),
        rows: vec![
            (vec![3, 3, 2, 1, 0], row::Range::AtMost(4)),
            (vec![-3, 0, 0, 0, 1], row::Range::AtMost(0)),
        ],
        objectives: vec![vec![1, 1, 1, 1, 1]],
        indicators: Vec::new(),
    }
}

pub fn node_lp(mixed: &mixed::Mixed) -> lp::NodeLp {
    lp::NodeLp::new(formulation::Formulation::new(Arc::new(mixed.problem().unwrap())).unwrap())
}

pub fn shared(mixed: &mixed::Mixed) -> state::MipState<domain::Domain> {
    state::MipState::new(
        domain::Domain::new(oracle::Oracle::new(mixed.clone())),
        level::View::new(level::Id::new(0), level::Position::Last),
        (),
    )
}

fn constants(level: propagate::Mode) -> constants::Constants {
    constants::Constants::new(
        families::Families::of(families::Mode::Off),
        milp_core::cut::gomory::settings::Settings::default(),
        milp_core::cut::settings::Settings::default(),
        settings::Settings {
            propagation: settings::Propagation {
                store: propagating(propagate::Switch::On, propagate::Switch::On, level),
                ..settings::Propagation::default()
            },
            ..settings::Settings::default()
        },
        work::Weights::default(),
        work::Grain::new(work::Units::new(100_000), work::Units::new(10_000)),
        net::SafetyNet::Off,
    )
}

pub fn bound(lp: &lp::NodeLp, slot: u32, side: bound::Side, value: i64) -> change::Change {
    change::Change::new(
        lp.formulation().column(column::Id::new(slot)).unwrap(),
        side,
        value,
    )
}

// The store read at the node the engine stands at, with no row read first.
pub fn read(
    lp: &mut lp::NodeLp,
    shared: &mut state::MipState<domain::Domain>,
    store: &store::Store,
    oracle: &oracle::Oracle,
    level: propagate::Mode,
) -> Option<boxed::Domain> {
    let start = {
        let steering = lp.trail().steering();
        let (formulation, engine) = lp.parts();
        boxed::Domain::read(engine, formulation.map(), steering).unwrap()
    };
    let (left, _) = propagate::Stored::new(lp, shared, store, constants(level).context(oracle))
        .run(start, 1)
        .unwrap();

    left
}

// Every entry a record put on the trail leads back to its row side, which read alone over the
// bounds in force where the entry began gives the entry's bound.
fn replayed(lp: &lp::NodeLp, store: &store::Store) -> u64 {
    let formulation = lp.formulation();
    let mut entries = 0;
    for entry in lp.trail().entries() {
        let Some(expansion) = store.expand(entry.reason()) else {
            continue;
        };
        entries += 1;
        let before = lp.trail().at(entry.start());
        assert_eq!(expansion.rows().len(), 1);
        assert_eq!(
            expansion.rows().first().unwrap().gives(
                formulation.problem(),
                formulation.map(),
                &before,
                entry.change()
            ),
            Some(true),
            "{entry:?} from {expansion:?}"
        );
    }

    entries
}

// At a node that branched b1 up, the clique makes b0 and b2 false with itself as their reason,
// and the next reading takes z to zero through the implication; the trail holds the engine's
// boxes, and each of those entries re-derives from its row. Nothing is shared: the bounds rest
// on a branching. With b2 up as well no point is left, and the node is counted closed by the
// store.
#[test]
fn a_reading_goes_on_the_trail_with_its_record_as_the_reason() {
    let mixed = program((0, 1));
    let oracle = oracle::Oracle::new(mixed.clone());
    let mut lp = node_lp(&mixed);
    let mut shared = shared(&mixed);
    let boxes = boxes::Boxes::read(&lp, &[]).unwrap();
    let store = store::Pass::new(lp.formulation().problem(), &boxes).run();
    assert_eq!((store.cliques().len(), store.implications().len()), (1, 1));
    let root = lp.mark();

    let up = bound(&lp, 1, bound::Side::Lower, 1);
    lp.tighten(&[up], trail::Reason::Branch, 1).unwrap();
    let left = read(
        &mut lp,
        &mut shared,
        &store,
        &oracle,
        propagate::Mode::AllLevels,
    )
    .unwrap();
    let clique = trail::Reason::Clique(trail::CliqueRef::new(0));
    let reasons: Vec<(change::Change, trail::Reason, u32)> = lp
        .trail()
        .entries()
        .iter()
        .map(|entry| (entry.change(), entry.reason(), entry.depth()))
        .collect();
    assert_eq!(
        reasons,
        vec![
            (up, trail::Reason::Branch, 1),
            (bound(&lp, 0, bound::Side::Upper, 0), clique, 1),
            (bound(&lp, 2, bound::Side::Upper, 0), clique, 1),
        ]
    );
    assert!(lp.consistent());
    assert_eq!(left.boxes().first().unwrap().upper(), 0);
    assert_eq!(left.boxes().get(4).unwrap().upper(), 3);
    assert_eq!(replayed(&lp, &store), 2);

    let left = read(
        &mut lp,
        &mut shared,
        &store,
        &oracle,
        propagate::Mode::AllLevels,
    )
    .unwrap();
    let last = lp.trail().entries().last().unwrap();
    assert_eq!(last.change(), bound(&lp, 4, bound::Side::Upper, 0));
    assert_eq!(
        last.reason(),
        trail::Reason::Implication(trail::ImplicationRef::new(0))
    );
    assert_eq!(left.boxes().get(4).unwrap().upper(), 0);
    assert_eq!(replayed(&lp, &store), 3);
    assert!(lp.consistent());
    assert!(shared.fixings().is_empty());
    // One implication record and three clique members at each reading.
    assert_eq!(shared.domain().tally().stored(), 8);

    lp.undo(root).unwrap();
    lp.tighten(
        &[up, bound(&lp, 2, bound::Side::Lower, 1)],
        trail::Reason::Branch,
        1,
    )
    .unwrap();
    assert_eq!(
        read(
            &mut lp,
            &mut shared,
            &store,
            &oracle,
            propagate::Mode::AllLevels
        ),
        None
    );
    assert_eq!(
        shared.domain().closed().get(&record::Site::StoreEmpty),
        Some(&1)
    );
    assert!(shared.fixings().is_empty());
}

// A record of every level read on a bound of every level: with b1 at one in the boxes the level
// begins with, what the clique gives holds for the rest of the solve, and is fixed in the shared
// state once, as a bound of every level that every point of the program keeps.
#[test]
fn a_reading_on_bounds_of_every_level_is_fixed_for_the_rest_of_the_solve() {
    let wide = program((0, 1));
    let wide_lp = node_lp(&wide);
    let boxes = boxes::Boxes::read(&wide_lp, &[]).unwrap();
    let store = store::Pass::new(wide_lp.formulation().problem(), &boxes).run();

    let mixed = program((1, 1));
    let oracle = oracle::Oracle::new(mixed.clone());
    let mut lp = node_lp(&mixed);
    let mut shared = shared(&mixed);
    let root = lp.mark();
    for _ in 0..2 {
        let left = read(
            &mut lp,
            &mut shared,
            &store,
            &oracle,
            propagate::Mode::AllLevels,
        )
        .unwrap();
        assert_eq!(
            (
                left.boxes().first().unwrap().upper(),
                left.boxes().get(2).unwrap().upper()
            ),
            (0, 0)
        );
        lp.undo(root).unwrap();
    }

    let fixings = shared.fixings().fixings().to_vec();
    let changes: Vec<milp_core::space::change::Change> =
        fixings.iter().map(|fixing| fixing.change()).collect();
    assert_eq!(
        changes,
        vec![
            milp_core::space::change::Change::new(column::Id::new(0), bound::Side::Upper, 0),
            milp_core::space::change::Change::new(column::Id::new(2), bound::Side::Upper, 0),
        ]
    );
    let checker = checker::Checker::new(&mixed);
    for fixing in &fixings {
        assert_eq!(fixing.validity().reach(), validity::Reach::AllLevels);
        assert_eq!(fixing.validity(), boxes.validity());
        assert_eq!(checker.outside(fixing.change(), &[]), None);
    }
}

// The same reading on a bound of the level's root: with b1 taken to one where the level's cutoff
// holds, the level's own pass keeps the root's boxes, and what the clique gives is fixed for the
// level alone. Over the boxes of every level alone it is fixed nowhere.
#[test]
fn a_reading_on_the_levels_root_bounds_is_fixed_for_the_level() {
    let mixed = program((0, 1));
    let oracle = oracle::Oracle::new(mixed.clone());
    let mut lp = node_lp(&mixed);
    let mut shared = shared(&mixed);
    let boxes = boxes::Boxes::read(&lp, &[]).unwrap();
    let every = store::Pass::new(lp.formulation().problem(), &boxes).run();
    let first = level::Id::new(0);
    lp.tighten(
        &[bound(&lp, 1, bound::Side::Lower, 1)],
        trail::Reason::Cap(first),
        0,
    )
    .unwrap();
    let opened = lp.mark();

    read(
        &mut lp,
        &mut shared,
        &every,
        &oracle,
        propagate::Mode::AllLevels,
    )
    .unwrap();
    assert!(shared.fixings().is_empty());
    lp.undo(opened).unwrap();

    let at_cutoff = shared.at_cutoff();
    let root = boxes::Boxes::read(&lp, &[at_cutoff]).unwrap();
    let found = store::Pass::new(lp.formulation().problem(), &root).run();
    let store = every.scoped(found, root);
    read(
        &mut lp,
        &mut shared,
        &store,
        &oracle,
        propagate::Mode::Level,
    )
    .unwrap();

    let fixings = shared.fixings().fixings().to_vec();
    assert_eq!(fixings.len(), 2);
    assert!(fixings.iter().all(|fixing| fixing.validity() == at_cutoff
        && fixing.validity().reach() == validity::Reach::Level(first)));
    assert_eq!(replayed(&lp, &store), 2);
}
