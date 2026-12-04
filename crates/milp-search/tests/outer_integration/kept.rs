// The point the shared state keeps with its incumbent, across a reduction: over tiny mixed
// programs that presolve reduces, the construction and the passes after a level's members run
// over the reduced problem, behind the wrapper that maps their points out, and offer into a
// state in the caller's columns; whatever the state then holds is read against enumeration. And
// the points a trial of the construction kept back are credited to the construction when offered,
// and a closing point it held back is the one it would have offered at once.

mod domain;
mod held;
mod off;
mod oracle;

use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, work};
use milp_core::model::{level, problem, value};
use milp_core::presolve::{self, outcome, settings};
use milp_core::space::{self, hold, record};
use milp_core::testing::mixed;
use milp_search::heur::{candidate, evaluator, improvement};
use milp_search::member::{self, coverdrop, crushed, improve, opendrop, seed, share, start};
use milp_search::portfolio::method;
use milp_search::state;

const SEEDS: u64 = 3_000;

// What one reading of the state's incumbent found: whether the start over the reduced problem
// gave a point, and whether the completion moved an integer column.
struct Read {
    inward: bool,
}

// The state's incumbent against enumeration: its kept point is one of the caller's problem's,
// meets every box and row there, and its integer values are its witness, whose value at the
// running level is the state's; mapped into the caller's own problem it completes, under the
// held limits, to a start the passes take that meets every box, row and held limit and that the
// evaluator accepts with the witness's value at the level or, settled, one no worse; and mapped
// into the reduced problem it either is not one of that problem's points or completes to a
// start there that, mapped back out, meets every box and row.
fn read(
    seed: u64,
    state: &state::MipState<domain::Domain>,
    mixed: &mixed::Mixed,
    problem: &Arc<problem::MipProblem>,
    reduced: &Arc<problem::MipProblem>,
    wrapped: &crushed::Crushed<oracle::Oracle>,
) -> Option<Read> {
    let incumbent = state.incumbent()?;
    let level = milp_core::space::shared::Shared::level(state).id();
    let value = state.value().and_then(value::Value::integral).unwrap();
    let kept = incumbent.solution().point();
    let witness = incumbent.witness();
    assert_eq!(kept.values().len(), problem.columns().len(), "seed {seed}");
    assert!(mixed.meets(kept), "seed {seed}: {kept:?} breaks a row");
    assert_eq!(kept.values().get(..witness.len()), Some(witness.as_slice()));
    assert_eq!(mixed.values(witness).get(level.slot()), Some(&value));

    let own = wrapped.inner();
    let hold::Caps { rows, columns } = hold::Limits::of(problem, own, state.held()).unwrap().caps;
    let mut share = share::Share::default();
    let over = share.layout(problem, level, state.held(), &rows, &columns);
    let (completed, ran) = start::Start::point(
        &mut share,
        &over,
        own,
        incumbent.solution(),
        start::PointRequest {
            level,
            limited: &rows,
            witness: Some(value),
            cap: u64::MAX,
        },
    );
    // Asked again, the share gives the completion it kept, which is the one a share that holds
    // nothing runs afresh. A completion capped below its own limit of eight readings of the rows is
    // run, never taken from the share's uncapped one, and the uncapped one stays kept; a cap at or
    // above that limit binds nothing, and the kept one is given.
    let solution = incumbent.solution();
    let (again, kept) = start::Start::point(
        &mut share,
        &over,
        own,
        solution,
        start::PointRequest {
            level,
            limited: &rows,
            witness: Some(value),
            cap: u64::MAX,
        },
    );
    let (fresh, _) = start::Start::point(
        &mut share::Share::default(),
        &over,
        own,
        solution,
        start::PointRequest {
            level,
            limited: &rows,
            witness: Some(value),
            cap: u64::MAX,
        },
    );
    let (capped, under) = start::Start::point(
        &mut share,
        &over,
        own,
        solution,
        start::PointRequest {
            level,
            limited: &rows,
            witness: Some(value),
            cap: 1,
        },
    );
    let (still, kept_still) = start::Start::point(
        &mut share,
        &over,
        own,
        solution,
        start::PointRequest {
            level,
            limited: &rows,
            witness: Some(value),
            cap: u64::MAX,
        },
    );
    assert_eq!(again, completed, "seed {seed}");
    assert_eq!(fresh, completed, "seed {seed}");
    assert_eq!(still, completed, "seed {seed}");
    assert!(capped.touched() <= completed.touched(), "seed {seed}");
    let nonzeros: usize = over
        .problem()
        .rows()
        .iter()
        .map(|(_, row)| row.terms().len())
        .sum();
    let binds = nonzeros > 0;
    assert_eq!(
        (ran, kept, under, kept_still),
        (
            work::Source::Ran,
            work::Source::Kept,
            match binds {
                true => work::Source::Ran,
                false => work::Source::Kept,
            },
            work::Source::Kept
        ),
        "seed {seed}"
    );
    let begun = completed
        .point()
        .unwrap_or_else(|| panic!("seed {seed}: no start, {:?}", completed.ended()));
    assert!(mixed.meets(begun), "seed {seed}: {begun:?} breaks a row");
    assert!(
        improvement::Improvement::new(Arc::clone(&over), level, begun).is_some(),
        "seed {seed}: {begun:?} is no start"
    );
    let solution = evaluator::Evaluator
        .evaluate(
            candidate::Candidate::Complete(begun.clone()),
            problem,
            &space::Identity,
            own,
            None,
            &mut work::Meter::default(),
        )
        .unwrap_or_else(|_| panic!("seed {seed}: {begun:?} is refused"));
    let levels = mixed.values(solution.proof().witness());
    assert!(levels.get(level.slot()) <= Some(&value), "seed {seed}");
    for hold in state.held() {
        assert!(
            levels.get(hold.level().slot()) <= hold.limit().integral().as_ref(),
            "seed {seed}: {begun:?} is above a held limit"
        );
    }

    let hold::Caps { rows, columns } = hold::Limits::of(reduced, wrapped, state.held())
        .unwrap()
        .caps;
    let over = Arc::new(improvement::Layout::new(
        Arc::clone(reduced),
        &rows,
        &columns,
    ));
    let (completed, _) = start::Start::point(
        &mut share::Share::default(),
        &over,
        wrapped,
        incumbent.solution(),
        start::PointRequest {
            level,
            limited: &rows,
            witness: Some(value),
            cap: u64::MAX,
        },
    );
    let inward = completed.point().is_some_and(|inward| {
        assert_eq!(inward.values().len(), reduced.columns().len());
        let outward = space::Space::exact_outward(wrapped, inward.clone()).unwrap();
        assert!(
            mixed.meets(&outward),
            "seed {seed}: {outward:?} breaks a row"
        );
        assert!(
            improvement::Improvement::new(Arc::clone(&over), level, inward).is_some(),
            "seed {seed}: {inward:?} is no start of the reduced problem"
        );

        true
    });

    Some(Read { inward })
}

// Over tiny mixed programs that presolve reduces, level by level with each level held at the
// value it ended at: the construction over the reduced problem seeds the state, then the
// improvement, the open-and-close move and the drop pass run over the reduced problem and the
// same three over the caller's own, and after each the state's incumbent reads as `read` says.
#[test]
fn every_kept_point_is_the_callers_and_completes_to_its_witness_value() {
    let (mut reduced_programs, mut seeded, mut readings, mut inward) = (0, 0, 0, 0);
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let Some(problem) = mixed.problem().map(Arc::new) else {
            continue;
        };
        let own = oracle::Oracle {
            mixed: mixed.clone(),
        };
        let outcome::Outcome::Reduced(shrunk) = presolve::Presolve::new(settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            ..settings::Settings::off()
        })
        .run(&problem, &own) else {
            continue;
        };
        if shrunk.postsolve().is_identity() {
            continue;
        }
        reduced_programs += 1;
        let reduced = Arc::clone(shrunk.problem());
        let wrapped = crushed::Crushed::new(own.clone(), Arc::clone(shrunk.postsolve()));
        let plain = crushed::Crushed::new(
            own.clone(),
            Arc::new(milp_core::presolve::postsolve::Postsolve::identity()),
        );
        let inside = || {
            let (problem, acceptor) = (Arc::clone(&reduced), wrapped.clone());
            Box::new(move || Ok(Some((Arc::clone(&problem), acceptor.clone(), 0))))
        };
        let outside = || {
            let (problem, acceptor) = (Arc::clone(&problem), plain.clone());
            Box::new(move || Ok(Some((Arc::clone(&problem), acceptor.clone(), 0))))
        };
        let weights = work::Weights::default();
        let grain = work::Units::new(1_000);
        let net = net::SafetyNet::Off;
        let dropping = opendrop::Settings {
            switch: opendrop::Switch::On,
            ..opendrop::Settings::default()
        };
        let places = mixed.objectives.len();
        let view = |place: usize| {
            let position = match place + 1 == places {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };

            level::View::new(level::Id::new(place as u32), position)
        };
        let mut state = state::MipState::new(
            domain::Domain {
                mixed: mixed.clone(),
                counters: record::Counters::default(),
            },
            view(0),
            method::Kind::Construction,
        );
        seed::Seed::new(inside(), weights, grain, net)
            .seed(&mut state, work::Units::new(u64::MAX / 2))
            .unwrap();
        if state.incumbent().is_none() {
            continue;
        }
        seeded += 1;
        let mut check = |state: &state::MipState<domain::Domain>| {
            let read = read(seed, state, &mixed, &problem, &reduced, &wrapped).unwrap();
            readings += 1;
            inward += usize::from(read.inward);
        };
        check(&state);
        let (mut within, mut without) = (share::Share::default(), share::Share::default());
        let mut improving = (
            improve::Improve::new(inside(), weights, grain, net),
            improve::Improve::new(outside(), weights, grain, net),
        );
        let mut moving = (
            coverdrop::CoverDrop::new(inside(), weights, grain, net).leaves(),
            coverdrop::CoverDrop::new(outside(), weights, grain, net),
        );
        let mut closing = (
            opendrop::OpenDrop::new(inside(), dropping, weights, net),
            opendrop::OpenDrop::new(outside(), dropping, weights, net),
        );
        for place in 0..places {
            if place > 0 {
                let held = level::Id::new(place as u32 - 1);
                state.hold(hold::Hold::new(held, state.value().unwrap()));
                state.switch(view(place));
            }
            check(&state);
            improving.0.polish(&mut state, &mut within, None).unwrap();
            check(&state);
            moving
                .0
                .polish(&mut state, &mut within, None, None)
                .unwrap();
            check(&state);
            closing
                .0
                .finish(&mut state, &mut within, &mut moving.0, None)
                .unwrap();
            check(&state);
            improving.1.polish(&mut state, &mut without, None).unwrap();
            check(&state);
            moving
                .1
                .polish(&mut state, &mut without, None, None)
                .unwrap();
            check(&state);
            closing
                .1
                .finish(&mut state, &mut without, &mut moving.1, None)
                .unwrap();
            check(&state);
        }
    }

    println!("reduced {reduced_programs} seeded {seeded} readings {readings} inward {inward}");
    assert!(
        reduced_programs > 0,
        "only {reduced_programs} programs reduced"
    );
    assert!(seeded > 0, "only {seeded} states seeded");
    assert!(inward > 0, "only {inward} starts over the reduced problem");
}

// The construction tried before a level runs again, under a bound no point meets, keeps every
// point back; when another member runs after it and finds nothing, the rescue that offers what
// was kept credits the incumbent to the construction, not to the member that ran last.
#[test]
fn a_rescue_from_the_points_the_trial_kept_back_is_the_constructions() {
    let mut rescued = 0;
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
        let build = Box::new(move || Ok(Some((Arc::clone(&problem), plain.clone(), 0))));
        let first = level::View::new(level::Id::new(0), level::Position::Earlier);
        let mut state = state::MipState::new(
            domain::Domain {
                mixed: mixed.clone(),
                counters: record::Counters::default(),
            },
            first,
            method::Kind::Construction,
        );
        let left = work::Units::new(u64::MAX / 2);
        let mut trial = seed::Seed::new(
            build,
            work::Weights::default(),
            work::Units::new(1_000),
            net::SafetyNet::Off,
        );
        trial
            .probe(
                &mut state,
                left,
                Some(proof::Proven::Bound(value::Value::from(i128::MIN))),
                member::ProbeOffer::Now,
                None,
            )
            .unwrap();
        assert!(state.incumbent().is_none(), "seed {seed}: the trial closed");
        state.advancing(method::Kind::BranchAndBound);
        trial.seed(&mut state, left).unwrap();
        if state.incumbent().is_none() {
            continue;
        }
        rescued += 1;
        assert_eq!(
            state.found_by(),
            Some(method::Kind::Construction),
            "seed {seed}"
        );
    }

    assert!(rescued > 0, "only {rescued} levels rescued");
}
