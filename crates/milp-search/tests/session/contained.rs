use milp_core::invariant;
use milp_core::lp::fault;
use milp_core::model::value;
use milp_search::ledger::route;
use milp_search::lex;
use milp_search::node::bound;
use milp_search::tree::settle;
use milp_search::tree::{diving as heuristic, settings};
use milp_simplex::outcome;

use crate::{fixture, formed, hand};

// Whether this build sets a dive's engine error aside unless a test forces it to.
fn ruled() -> bool {
    !cfg!(debug_assertions)
}

// What one rounding dive from the root of the hand-built cycle left: its result, the incumbent,
// the dives counted and the ones set aside, the faults the plan injected, whether the trail's
// boxes are the engine's and the root's, and the proof the next solve ends with.
#[derive(Debug, PartialEq, Eq)]
struct Dived {
    result: Result<(), invariant::Error>,
    value: Option<value::Value>,
    dives: u64,
    faulted: u32,
    fired: u32,
    consistent: bool,
    restored: bool,
    proof: String,
}

impl Dived {
    fn new(plan: fault::Plan, containment: fault::Containment) -> Dived {
        let mut formed = formed::Formed::new(hand::Hand::cycle());
        let (vertex, domain, _) = formed.root();
        let mut tree = formed.tree(bound::Bound::At(value::Value::from(2)));
        let node = tree.take(None).unwrap().into_node();
        let mut shared = formed.state();
        let constants = formed::Formed::constants(settings::Settings::default());

        fault::Fault::set(plan, containment);
        let result = heuristic::Dive::new(
            &mut formed.lp,
            &mut shared,
            None,
            constants.context(&formed.oracle),
        )
        .attempt(&node, &vertex, &mut tree, Some(1), settle::Pass::First)
        .0
        .map(|_| ());
        let fired = fault::Fault::fired();
        fault::Fault::clear();
        let ledger = shared.domain().ledger();
        let consistent = formed.lp.consistent();
        let restored = milp_core::lp::domain::Domain::read(
            formed.lp.engine(),
            formed.lp.formulation().map(),
            formed.lp.trail().steering(),
        ) == Some(domain);
        let proof = match formed::Formed::solve(&mut formed.lp) {
            outcome::Outcome::Optimal(view) => format!("{:?}", view.safe().unwrap()),
            other => format!("{other:?}"),
        };

        Dived {
            result,
            value: shared.value(),
            dives: ledger.counters().dives(),
            faulted: ledger.heuristics().route(route::Route::Dive).faulted(),
            fired,
            consistent,
            restored,
            proof,
        }
    }
}

// An engine error in place of the dive's first solve, with the engine really left where that
// solve ended. Set aside, as a release build does and a test may force in any build, the dive
// ends with no point and is counted as set aside, the trail's boxes are the engine's and the
// root's, and the next solve proves what it proves after a dive that was skipped, the renewed
// engine checked by the engine's own debug checks where the build has them. In a build with debug
// assertions the same error ends the solve as an engine error.
#[test]
fn a_dive_fault_set_aside_leaves_the_node_lp_as_a_skipped_dive_does() {
    let skipped = Dived::new(fault::Plan::Skip { dive: 0 }, fault::Containment::Ruled);
    let ran = Dived::new(fault::Plan::Off, fault::Containment::Ruled);
    let forced = Dived::new(
        fault::Plan::Dive { dive: 0, solve: 0 },
        fault::Containment::Forced,
    );
    let ruled_fault = Dived::new(
        fault::Plan::Dive { dive: 0, solve: 0 },
        fault::Containment::Ruled,
    );

    assert_eq!(ran.value, Some(value::Value::from(2)));
    assert_eq!(
        (skipped.value, skipped.dives, skipped.faulted),
        (None, 0, 0)
    );
    assert!(skipped.result.is_ok() && skipped.consistent && skipped.restored);
    assert_eq!(skipped.proof, ran.proof);
    let expected = Dived {
        result: Ok(()),
        dives: 1,
        faulted: 1,
        fired: 1,
        ..skipped
    };
    assert_eq!(forced, expected);
    if ruled() {
        assert_eq!(ruled_fault, expected);
    } else {
        let error = ruled_fault.result.unwrap_err();
        assert_eq!(error.origin(), invariant::Origin::Engine);
        assert_eq!(error.at(), "search::heuristic::step");
        assert_eq!((ruled_fault.fired, ruled_fault.faulted), (1, 0));
    }
}

// The drawn covering programs the session proves under the calibrated settings.
fn programs() -> Vec<fixture::Program> {
    fixture::Program::drawn(25, 15, &[1, 2], 0)
        .into_iter()
        .flatten()
        .collect()
}

// A session's end under a plan, with the dives set aside and the faults the plan injected.
fn session(
    program: &fixture::Program,
    plan: fault::Plan,
    containment: fault::Containment,
) -> (Result<lex::End, invariant::Error>, u32, u32) {
    let settings = milp_search::settings::Settings::default();

    fault::Fault::set(plan, containment);
    let attempted = fixture::attempted(std::slice::from_ref(program), &settings, fixture::PROVING);
    let fired = fault::Fault::fired();
    fault::Fault::clear();
    let faulted = attempted
        .as_ref()
        .map_or(0, |(_, ran)| ran.iter().map(|ran| ran.faulted).sum());

    (attempted.map(|(end, _)| end), faulted, fired)
}

// Each program's root dive given an engine error in place of its first solve. Set aside, the
// session ends at the values, bounds and statuses of the session with that dive skipped, the
// dive counted as set aside; the work differs, since the dive's pivots and the renewal stay
// charged. In a build with debug assertions, unless forced, the same error ends the session.
#[test]
fn a_dive_fault_set_aside_ends_each_session_as_the_session_with_that_dive_skipped() {
    let mut fired = 0;
    for program in programs() {
        let (skipped, _, _) = session(
            &program,
            fault::Plan::Skip { dive: 0 },
            fault::Containment::Ruled,
        );
        let skipped = skipped.unwrap();
        let faulty = fault::Plan::Dive { dive: 0, solve: 0 };
        let mut arms = vec![fault::Containment::Forced];
        if ruled() {
            arms.push(fault::Containment::Ruled);
        }
        for arm in arms {
            let (contained, faulted, injected) = session(&program, faulty, arm);
            assert_eq!(faulted, injected, "{}", program.name);
            assert_eq!(contained.unwrap(), skipped, "{}", program.name);
            fired += injected;
        }
        if !ruled() {
            let (ended, _, injected) = session(&program, faulty, fault::Containment::Ruled);
            match injected {
                0 => assert!(ended.is_ok(), "{}", program.name),
                _ => {
                    let error = ended.unwrap_err();
                    assert_eq!(
                        error.origin(),
                        invariant::Origin::Engine,
                        "{}",
                        program.name
                    );
                }
            }
        }
    }

    assert!(fired > 0);
}

// An engine error in place of a node LP's solve, the root's first chunk or a later one, is a
// proof path's: it ends the session in every build, containment forced or not.
#[test]
fn a_node_lp_fault_ends_the_session_in_every_build() {
    let mut fired = 0;
    for program in programs().iter().take(4) {
        for solve in [0, 3] {
            for arm in [fault::Containment::Ruled, fault::Containment::Forced] {
                let (ended, _, injected) = session(program, fault::Plan::Node { solve }, arm);
                fired += injected;
                match injected {
                    0 => assert!(ended.is_ok(), "{}", program.name),
                    _ => {
                        let error = ended.unwrap_err();
                        assert_eq!(
                            error.origin(),
                            invariant::Origin::Engine,
                            "{}",
                            program.name
                        );
                        assert_eq!(error.at(), "search::chunk::solve", "{}", program.name);
                    }
                }
            }
        }
    }

    assert!(fired > 0);
}
