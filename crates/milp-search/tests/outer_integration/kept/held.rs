use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::model::{level, value};
use milp_core::space::record;
use milp_core::testing::mixed;
use milp_search::member::{self, crushed, seed};
use milp_search::portfolio::method;
use milp_search::state;

use super::{SEEDS, domain, oracle};

// The construction tried before a level runs again, under a bound every point meets: offered now
// it closes the level, and held back it offers nothing, says it would have closed and leaves the
// rescue to offer the same point, credited to the construction. Its ties ordered by the next
// level change neither, and every point the state takes keeps every row.
#[test]
fn a_closing_point_held_back_is_the_one_offered_now_and_the_rescue_offers_it() {
    let mut closed = 0;
    for seed in 0..SEEDS / 10 {
        let mixed = mixed::Mixed::draw(seed);
        let Some(problem) = mixed.problem().map(Arc::new) else {
            continue;
        };
        let plain = crushed::Crushed::new(
            oracle::Oracle {
                mixed: mixed.clone(),
            },
            Arc::new(milp_core::presolve::postsolve::Postsolve::identity()),
        );
        let first = level::View::new(level::Id::new(0), level::Position::Earlier);
        let left = work::Units::new(u64::MAX / 2);
        let met = Some(proof::Proven::Bound(value::Value::from(i128::MAX)));
        let then = (problem.objectives().levels().count() > 1).then(|| level::Id::new(1));
        for then in [None, then] {
            let run = |offer: member::ProbeOffer| {
                let problem = Arc::clone(&problem);
                let plain = plain.clone();
                let build = Box::new(move || Ok(Some((Arc::clone(&problem), plain.clone(), 0))));
                let mut state = state::MipState::new(
                    domain::Domain {
                        mixed: mixed.clone(),
                        counters: record::Counters::default(),
                    },
                    first,
                    method::Kind::Construction,
                );
                let mut construction = seed::Seed::new(
                    build,
                    work::Weights::default(),
                    work::Units::new(1_000),
                    net::SafetyNet::Off,
                );
                let (spent, tried) = construction
                    .probe(&mut state, left, met, offer, then)
                    .unwrap();
                let before = state.value();
                state.advancing(method::Kind::BranchAndBound);
                let rescued = construction.seed(&mut state, left).unwrap();

                (spent, tried, before, rescued, state)
            };
            let (spent, tried, now, _, offered) = run(member::ProbeOffer::Now);
            let (held_spent, held, before, rescued, kept) = run(member::ProbeOffer::Held);
            assert_eq!(spent, held_spent, "seed {seed}");
            assert_eq!(tried, held, "seed {seed}");
            assert_eq!(
                tried == member::Trial::Closing,
                now.is_some(),
                "seed {seed}"
            );
            assert_eq!(before, None, "seed {seed}: the held trial offered");
            assert_eq!(rescued, work::Units::new(0), "seed {seed}");
            assert_eq!(kept.value(), offered.value(), "seed {seed}");
            if let Some(incumbent) = kept.incumbent() {
                assert!(mixed.meets(incumbent.solution().point()), "seed {seed}");
                assert_eq!(
                    kept.found_by(),
                    Some(method::Kind::Construction),
                    "seed {seed}"
                );
                closed += 1;
            }
        }
    }

    assert!(closed > 0, "only {closed} levels closed");
}

// A closing point held back is released with no work whatever the net: under a net that has
// fired at every read, `release` offers the point the trial would have offered at once, credited
// to the construction, and the rival a fired net leaves unrun releases nothing more once it has;
// a release under a level the trial did not run at offers nothing.
#[test]
fn a_closing_point_held_back_is_released_after_the_net_has_fired() {
    let reads: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
    let fired = net::SafetyNet::Checks(net::Countdown::new(reads, 1));
    assert!(fired.fired());
    let mut released = 0;
    for seed in 0..SEEDS / 10 {
        let mixed = mixed::Mixed::draw(seed);
        let Some(problem) = mixed.problem().map(Arc::new) else {
            continue;
        };
        let plain = crushed::Crushed::new(
            oracle::Oracle {
                mixed: mixed.clone(),
            },
            Arc::new(milp_core::presolve::postsolve::Postsolve::identity()),
        );
        let first = level::View::new(level::Id::new(0), level::Position::Earlier);
        let left = work::Units::new(u64::MAX / 2);
        let met = Some(proof::Proven::Bound(value::Value::from(i128::MAX)));
        let run = |offer: member::ProbeOffer, other: bool| {
            let problem = Arc::clone(&problem);
            let plain = plain.clone();
            let build = Box::new(move || Ok(Some((Arc::clone(&problem), plain.clone(), 0))));
            let mut state = state::MipState::new(
                domain::Domain {
                    mixed: mixed.clone(),
                    counters: record::Counters::default(),
                },
                first,
                method::Kind::Construction,
            );
            let mut construction = seed::Seed::new(
                build,
                work::Weights::default(),
                work::Units::new(1_000),
                fired,
            );
            let (_, tried) = construction
                .probe(&mut state, left, met, offer, None)
                .unwrap();
            let spent = state.spent();
            state.advancing(method::Kind::BranchAndBound);
            if other {
                state.switch(level::View::new(level::Id::new(1), level::Position::Last));
            }
            construction.release(&mut state).unwrap();
            let (rival, rivals) = construction.improve(&mut state, None).unwrap();
            assert_eq!(state.spent(), spent, "seed {seed}: the release did work");
            assert_eq!(rival, work::Units::new(0), "seed {seed}");
            assert!(rivals.is_empty(), "seed {seed}: a fired net ran the rival");

            (tried, state)
        };
        let (tried, now) = run(member::ProbeOffer::Now, false);
        let (held, kept) = run(member::ProbeOffer::Held, false);
        assert_eq!(tried, held, "seed {seed}");
        assert_eq!(kept.value(), now.value(), "seed {seed}");
        if kept.incumbent().is_some() {
            assert_eq!(
                kept.found_by(),
                Some(method::Kind::Construction),
                "seed {seed}"
            );
            released += 1;
        }
        if problem.objectives().levels().count() > 1 {
            let (_, elsewhere) = run(member::ProbeOffer::Held, true);
            assert!(
                elsewhere.incumbent().is_none(),
                "seed {seed}: released under another level"
            );
        }
    }

    assert!(released > 0, "only {released} points released");
}
