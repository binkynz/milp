use std::sync::Arc;

use milp_core::control::{net, work};
use milp_core::model::level;
use milp_core::space::record;
use milp_core::testing::mixed;
use milp_search::member::{coverdrop, crushed, improve, opendrop, polish, seed, share};
use milp_search::portfolio::method;
use milp_search::state;

use super::{SEEDS, domain, oracle};

// Each pass after the members switched off, from the incumbent and from a rival, spends nothing,
// hands back no point and leaves the state's value and work as they were, and the construction's
// rival switched off hands back no point; switched on, the improvement spends work on some of the
// same levels. The drop pass run once more at a value it has run at already spends nothing, and
// so, when its repeat is skipped, does its second run from the value its first run started from,
// which run as always spends work there.
#[test]
fn a_pass_after_the_members_switched_off_spends_nothing_and_offers_nothing() {
    let off = polish::Settings {
        seed: polish::Switch::Off,
        improve: polish::Switch::Off,
        moves: polish::Switch::Off,
        ..polish::Settings::default()
    };
    let weights = work::Weights::default();
    let grain = work::Units::new(1_000);
    let net = net::SafetyNet::Off;
    let dropping = opendrop::Settings {
        switch: opendrop::Switch::On,
        ..opendrop::Settings::default()
    };
    let (mut seeded, mut spending, mut again, mut skipped) = (0, 0, 0, 0);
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
        let build = || {
            let (problem, plain) = (Arc::clone(&problem), plain.clone());
            Box::new(move || Ok(Some((Arc::clone(&problem), plain.clone(), 0))))
        };
        let mut state = state::MipState::new(
            domain::Domain {
                mixed: mixed.clone(),
                counters: record::Counters::default(),
            },
            level::View::new(level::Id::new(0), level::Position::Earlier),
            method::Kind::Construction,
        );
        seed::Seed::new(build(), weights, grain, net)
            .seed(&mut state, work::Units::new(u64::MAX / 2))
            .unwrap();
        let Some(rival) = state.incumbent().map(|held| held.solution().clone()) else {
            continue;
        };
        seeded += 1;
        let (value, spent) = (state.value(), state.spent());
        let mut layout = share::Share::default();
        let none = work::Units::new(0);

        let mut improving = improve::Improve::new(build(), weights, grain, net).ruled(&off);
        assert_eq!(
            improving.polish(&mut state, &mut layout, None).unwrap(),
            none
        );
        let (from, point) = improving
            .polish_from(&mut state, &mut layout, &rival, "rival", None)
            .unwrap();
        assert_eq!((from, point.is_none()), (none, true), "seed {seed}");
        let mut moving = coverdrop::CoverDrop::new(build(), weights, grain, net).ruled(&off);
        assert_eq!(
            moving.polish(&mut state, &mut layout, None, None).unwrap(),
            none
        );
        let (from, point) = moving
            .polish_from(
                &mut state,
                &mut layout,
                coverdrop::RivalMove {
                    rival: &rival,
                    from: "rival",
                    steer: None,
                },
                None,
            )
            .unwrap();
        assert_eq!((from, point.is_none()), (none, true), "seed {seed}");
        let (from, points) = seed::Seed::new(build(), weights, grain, net)
            .ruled(&off)
            .improve(&mut state, None)
            .unwrap();
        assert_eq!((from, points.len()), (none, 0), "seed {seed}");
        assert_eq!(
            (state.value(), state.spent()),
            (value, spent),
            "seed {seed}"
        );

        let on = improve::Improve::new(build(), weights, grain, net)
            .polish(&mut state, &mut layout, None)
            .unwrap();
        spending += usize::from(on > none);
        let mut moved = coverdrop::CoverDrop::new(build(), weights, grain, net).leaves();
        let mut closing = opendrop::OpenDrop::new(build(), dropping, weights, net);
        let before = state.value();
        let first = closing
            .again(
                &mut state,
                &mut layout,
                &mut moved,
                opendrop::Repeat::Run,
                None,
            )
            .unwrap();
        let unmoved = state.value() == before;
        let repeated = closing
            .again(
                &mut state,
                &mut layout,
                &mut moved,
                opendrop::Repeat::Run,
                None,
            )
            .unwrap();
        again += usize::from(first > none);
        if unmoved {
            assert_eq!(
                repeated, none,
                "seed {seed}: a second run at one value spent work"
            );
        }

        let mut ending = opendrop::OpenDrop::new(build(), dropping, weights, net);
        let at = state.value();
        let ran = ending
            .finish(&mut state, &mut layout, &mut moved, None)
            .unwrap();
        if ran > none && state.value() == at {
            let mut running = opendrop::OpenDrop::new(build(), dropping, weights, net);
            let ran_again = running
                .finish(&mut state, &mut layout, &mut moved, None)
                .unwrap();
            assert_eq!(
                ran_again, ran,
                "seed {seed}: the same drop spent other work"
            );
            let rerun = running
                .again(
                    &mut state,
                    &mut layout,
                    &mut moved,
                    opendrop::Repeat::Run,
                    None,
                )
                .unwrap();
            assert!(
                rerun > none,
                "seed {seed}: the drop run as always spent nothing"
            );
            let skip = ending
                .again(
                    &mut state,
                    &mut layout,
                    &mut moved,
                    opendrop::Repeat::Skipped,
                    None,
                )
                .unwrap();
            assert_eq!(skip, none, "seed {seed}: a skipped repeat spent work");
            skipped += 1;
        }
    }

    println!("seeded {seeded} spending {spending} again {again} skipped {skipped}");
    assert!(seeded > 0, "only {seeded} states seeded");
    assert!(spending > 0, "the improvement switched on never spent work");
    assert!(again > 0, "the drop pass run once more never ran");
    assert!(
        skipped > 0,
        "the drop pass never ran from an unchanged value"
    );
}
