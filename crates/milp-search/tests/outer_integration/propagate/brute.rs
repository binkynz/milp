use milp_core::lp::domain as boxed;
use milp_core::lp::structure::store;
use milp_core::lp::{self, boxes, trail};
use milp_core::model::{column, level};
use milp_core::space::shared::Shared as _;
use milp_core::space::{record, validity};
use milp_core::testing::mixed;
use milp_search::tree::propagate;
use milp_simplex::bound;

use super::{checker, oracle, seam};

const SEEDS: u64 = 2000;

// What the store's readings came to over a sweep of programs and nodes.
#[derive(Clone, Copy, Debug, Default)]
struct Read {
    given: u64,
    emptied: u64,
    every: u64,
    level: u64,
}

// Every choice of one integer column at one value of its box, and of two columns at two.
fn holds(mixed: &mixed::Mixed) -> Vec<Vec<(usize, i64)>> {
    let single: Vec<(usize, i64)> = mixed
        .integers
        .iter()
        .enumerate()
        .flat_map(|(slot, (lower, upper))| (*lower..=*upper).map(move |value| (slot, value)))
        .collect();
    let pairs = single.iter().flat_map(|first| {
        single
            .iter()
            .filter(move |second| second.0 > first.0)
            .map(move |second| vec![*first, *second])
    });

    single.iter().map(|one| vec![*one]).chain(pairs).collect()
}

// The program with each column given held at its value by its box.
fn held(mixed: &mixed::Mixed, holds: &[(usize, i64)]) -> mixed::Mixed {
    let mut narrowed = mixed.clone();
    for (slot, value) in holds {
        *narrowed.integers.get_mut(*slot).unwrap() = (*value, *value);
    }

    narrowed
}

// The node LP with each column given taken to its value for the reason given.
fn taken(lp: &mut lp::NodeLp, holds: &[(usize, i64)], reason: trail::Reason, depth: u32) {
    let changes: Vec<milp_core::lp::change::Change> = holds
        .iter()
        .flat_map(|(slot, value)| {
            [
                seam::bound(lp, *slot as u32, bound::Side::Lower, *value),
                seam::bound(lp, *slot as u32, bound::Side::Upper, *value),
            ]
        })
        .collect();
    lp.tighten(&changes, reason, depth).unwrap();
}

// The store read twice at the node the engine stands at, with no row read first, so a bound one
// record gives is there for the next. The boxes left keep every point the checker holds, or none
// are left and the checker holds no point.
fn swept(
    lp: &mut lp::NodeLp,
    shared: &mut milp_search::state::MipState<super::domain::Domain>,
    (store, level): (&store::Store, propagate::Mode),
    (mixed, within): (&mixed::Mixed, &checker::Checker),
    read: &mut Read,
) {
    let oracle = oracle::Oracle::new(mixed.clone());
    let mut left: Option<boxed::Domain> = None;
    for _ in 0..2 {
        left = seam::read(lp, shared, store, &oracle, level);
        if left.is_none() {
            break;
        }
    }
    read.given += shared.domain().tally().given();
    let Some(left) = left else {
        read.emptied += shared
            .domain()
            .closed()
            .get(&record::Site::StoreEmpty)
            .copied()
            .unwrap_or(0);
        assert!(within.is_empty(), "no boxes left of {mixed:?}");
        return;
    };

    let width = mixed.integers.len() + mixed.continuous.len();
    for slot in 0..width {
        let column = column::Id::new(slot as u32);
        let interval = left.of(lp.formulation().column(column).unwrap()).unwrap();
        for (side, value) in [
            (bound::Side::Lower, interval.lower()),
            (bound::Side::Upper, interval.upper()),
        ] {
            assert_eq!(
                within.outside(
                    milp_core::space::change::Change::new(column, side, value),
                    &[]
                ),
                None,
                "column {slot} left at {interval:?}: {mixed:?}"
            );
        }
    }
}

// The fixings the store shared: one of every level holds at every point of `every`, one of the
// level at every point of `level`.
fn shared(
    state: &milp_search::state::MipState<super::domain::Domain>,
    every: &checker::Checker,
    level: &checker::Checker,
    read: &mut Read,
) {
    for fixing in state.fixings().fixings() {
        let within = match fixing.validity().reach() {
            validity::Reach::AllLevels => {
                read.every += 1;
                every
            }
            // None is made yet; one after an earlier hold is checked as a level's would be.
            validity::Reach::Level(_) | validity::Reach::After(_) => {
                read.level += 1;
                level
            }
        };
        assert_eq!(within.outside(fixing.change(), &[]), None, "{fixing:?}");
    }
}

// The store's readings alone against enumeration, on every tiny mixed program at every node that
// holds one or two integer columns at a value: with no row read first, every bound a reading
// leaves keeps every point of the node, and a node the store leaves no boxes has no point. Held
// by a branching, nothing is shared. Held by the boxes the level begins with, every bound given
// is fixed for the rest of the solve and holds at every point of the program, which has none
// when its builder refuses those boxes. Held where the
// level's cutoff holds, with the level's own pass, what is given is fixed for the level and holds
// at every point of its root. Each kind arises.
#[test]
fn every_reading_and_every_bound_shared_holds_at_every_point() {
    let first = level::Id::new(0);
    let mut read = Read::default();
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let whole = checker::Checker::new(&mixed);
        let wide = seam::node_lp(&mixed);
        let base = boxes::Boxes::read(&wide, &[]).unwrap();
        let every = store::Pass::new(wide.formulation().problem(), &base).run();

        for holds in holds(&mixed) {
            let within = whole.holding(&holds);

            let mut lp = seam::node_lp(&mixed);
            let mut state = seam::shared(&mixed);
            taken(&mut lp, &holds, trail::Reason::Branch, 1);
            swept(
                &mut lp,
                &mut state,
                (&every, propagate::Mode::AllLevels),
                (&mixed, &within),
                &mut read,
            );
            assert!(state.fixings().is_empty(), "{holds:?} branched: {mixed:?}");

            // A program its builder refuses has a row its boxes cannot reach, and so no point.
            let narrowed = held(&mixed, &holds);
            match narrowed.problem() {
                None => assert!(within.is_empty(), "{holds:?} refused: {mixed:?}"),
                Some(_) => {
                    let mut lp = seam::node_lp(&narrowed);
                    let mut state = seam::shared(&narrowed);
                    swept(
                        &mut lp,
                        &mut state,
                        (&every, propagate::Mode::AllLevels),
                        (&narrowed, &within),
                        &mut read,
                    );
                    assert!(
                        state
                            .fixings()
                            .fixings()
                            .iter()
                            .all(|fixing| fixing.validity().reach() == validity::Reach::AllLevels),
                        "{holds:?} in the boxes: {mixed:?}"
                    );
                    shared(&state, &within, &within, &mut read);
                }
            }

            let mut lp = seam::node_lp(&mixed);
            let mut state = seam::shared(&mixed);
            taken(&mut lp, &holds, trail::Reason::Cap(first), 0);
            let root = boxes::Boxes::read(&lp, &[state.at_cutoff()]).unwrap();
            let found = store::Pass::new(lp.formulation().problem(), &root).run();
            let store = every.clone().scoped(found, root);
            swept(
                &mut lp,
                &mut state,
                (&store, propagate::Mode::Level),
                (&mixed, &within),
                &mut read,
            );
            shared(&state, &whole, &within, &mut read);
        }
    }

    assert!(
        read.given > 0 && read.emptied > 0 && read.every > 0 && read.level > 0,
        "{read:?}"
    );
}
