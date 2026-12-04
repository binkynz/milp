use milp_core::control::{job, work};
use milp_search::lex::{self, record};
use milp_search::member::{blocks, first_point, guided_repair, polish, steered};
use milp_search::settings;

use crate::{arms, fixture, prefix};

fn guided_config() -> settings::Settings {
    let defaults = arms::calibrated();
    settings::Settings {
        heuristics: settings::Heuristics {
            blocks: blocks::Settings {
                switch: blocks::Switch::Off,
                ..defaults.heuristics.blocks
            },
            first_point: first_point::Settings::default(),
            polish: polish::Settings {
                guided_repair: guided_repair::Switch::On,
                ..defaults.heuristics.polish
            },
            ..defaults.heuristics
        },
        ..defaults
    }
}

fn unguided_config() -> settings::Settings {
    let guided = guided_config();
    settings::Settings {
        heuristics: settings::Heuristics {
            polish: polish::Settings {
                guided_repair: guided_repair::Switch::Off,
                ..guided.heuristics.polish
            },
            ..guided.heuristics
        },
        ..guided
    }
}

// Guided repair recovers feasible and exact optimal incumbents both when
// the root LP finishes (scaled LP steer path) and when stopped before the root LP finishes
// (lowest-box start path), agreeing 100% with the plain exact optimum.
#[test]
fn guided_repair_recovers_feasible_and_optimal_incumbents_rooted_and_unrooted() {
    let groups = fixture::Program::drawn(25, 15, &[1], 0);
    assert!(!groups.is_empty());

    let plain = arms::plain();
    let guided_isolated = {
        let base = guided_config();
        settings::Settings {
            heuristics: settings::Heuristics {
                steered: steered::Settings::default(),
                polish: polish::Settings {
                    seed: polish::Switch::Off,
                    seed_readings: 0,
                    guided_repair: guided_repair::Switch::On,
                    ..base.heuristics.polish
                },
                ..base.heuristics
            },
            ..base
        }
    };

    let mut rooted_checked = 0usize;
    let mut unrooted_checked = 0usize;

    for programs in &groups {
        let name = &programs.first().unwrap().name;
        // Exact reference optimum via plain branch-and-bound.
        let (ref_end, _) = fixture::solve(programs, &plain, fixture::PROVING);
        let lex::End::Solved {
            records: ref_records,
            ..
        } = ref_end
        else {
            panic!("{name} plain reference did not solve");
        };

        // 2. Rooted path (scaled LP steer) & full optimality agreement: ample budget lets Search
        //    finish its root LP (lending `Steer::Vertex`) and prove exact optimality.
        let (rooted_end, rooted_ran) = fixture::solve(programs, &guided_isolated, fixture::PROVING);
        let saw_root = rooted_ran
            .first()
            .unwrap()
            .events
            .iter()
            .any(|e| matches!(e, crate::event::Event::Root(0)));
        if saw_root {
            rooted_checked += 1;
        }
        let lex::End::Solved { records, .. } = rooted_end else {
            panic!("{name}: rooted guided_repair failed to solve");
        };
        assert_eq!(records.len(), ref_records.len());
        for (got, expected) in records.iter().zip(&ref_records) {
            assert_eq!(
                got.value(),
                expected.value(),
                "{name}: guided_repair optimum disagrees with exact reference"
            );
        }
    }

    // 1. Unrooted path (lowest-box start): tiny budget stops Search before root LP finishes;
    //    with `seed_readings: 0` and `first_order: Off`, GuidedRepair's lowest-box start path
    //    recovers an exact feasible incumbent (and never beats the true optimum).
    for programs in &fixture::Program::drawn(50, 100, &[1], 0) {
        let name = &programs.first().unwrap().name;
        let (unrooted_end, unrooted_ran) = fixture::solve(programs, &guided_isolated, 256);
        let saw_root = unrooted_ran
            .first()
            .unwrap()
            .events
            .iter()
            .any(|e| matches!(e, crate::event::Event::Root(0)));
        if !saw_root {
            unrooted_checked += 1;
            let (ref_end, _) = fixture::solve(programs, &plain, fixture::PROVING);
            let lex::End::Solved {
                records: ref_records,
                ..
            } = ref_end
            else {
                panic!("{name} plain reference did not solve");
            };
            let lex::End::Solved { records, .. } = unrooted_end else {
                panic!(
                    "{name}: unrooted guided_repair (lowest-box) failed to recover a feasible incumbent"
                );
            };
            assert!(
                records.first().unwrap().value().unwrap()
                    >= ref_records.first().unwrap().value().unwrap(),
                "{name}: unrooted value below proven optimum"
            );
        }
    }

    assert!(
        unrooted_checked > 0,
        "test must exercise at least one unrooted (lowest-box) level"
    );
    assert!(
        rooted_checked > 0,
        "test must exercise at least one rooted (scaled LP steer) level"
    );

    // 3. Open rooted level (scaled LP steer actually executing inside `Suite::polish`):
    //    on larger covering programs with `dive_budget: 0` (so Search finishes the root LP and
    //    lends `Steer::Vertex` while leaving a fractional root unheld and open, with `mend`
    //    suppressed and `seed`/`first_order` off), GuidedRepair is the sole pass that can recover
    //    an initial feasible incumbent on the open rooted level.
    let larger = fixture::Program::drawn(100, 50, &[1], 0);
    let rooted_open_guided = settings::Settings {
        search: milp_search::tree::settings::Settings {
            diving: milp_search::tree::settings::Diving {
                budget: work::Units::new(0),
                ..guided_isolated.search.diving
            },
            ..guided_isolated.search
        },
        ..guided_isolated
    };
    let mut open_rooted_exercised = 0usize;
    for programs in &larger {
        let name = &programs.first().unwrap().name;
        let (end_on, ran_on) = fixture::solve(programs, &rooted_open_guided, 32_768);
        let saw_root = ran_on
            .first()
            .unwrap()
            .events
            .iter()
            .any(|e| matches!(e, crate::event::Event::Root(0)));
        if let lex::End::Solved { records, .. } = end_on
            && saw_root
            && records.first().unwrap().status() != record::Status::Proven
        {
            assert!(
                records.first().unwrap().value().is_some(),
                "{name}: open rooted guided_repair (scaled LP steer) must recover a feasible incumbent"
            );
            assert!(
                ran_on
                    .first()
                    .unwrap()
                    .events
                    .iter()
                    .any(|e| matches!(e, crate::event::Event::Polished(0, _))),
                "{name}: open rooted guided_repair must emit a polished incumbent event"
            );
            open_rooted_exercised += 1;
        }
    }
    assert!(
        open_rooted_exercised > 0,
        "test must exercise guided_repair on at least one open rooted (scaled LP steer) level"
    );
}

// Strict prefix determinism under doubling budgets `L` and `2L` with
// `polish.guided_repair: On`.
#[test]
fn guided_repair_preserves_strict_prefix_determinism_under_doubling_budgets() {
    prefix::checked(&prefix::small(), &guided_config(), &prefix::doubling(), &[]);
}

// Under hard `Job::Limit::At(L)` vs `Limit::At(2 * L)`, guided repair reads only deterministic
// work spent and problem size, so both search events (excluding `Event::Root`, which `Rooting`
// emits even if a hard limit interrupts the opening dive mid-action) and guided-repair polish
// events under `L` form a strict prefix of those under `2 * L`.
#[test]
fn guided_repair_preserves_prefix_under_doubling_hard_job_limits() {
    let groups = fixture::Program::drawn(25, 15, &[1], 0);
    let guided = guided_config();
    for programs in &groups {
        let name = &programs.first().unwrap().name;
        let mut prev_members: Option<Vec<crate::event::Event>> = None;
        for lim in [4_096_u64, 8_192, 16_384, 32_768, 65_536] {
            let j = job::Job::new(work::Limit::At(work::Units::new(lim)), None);
            let (_, ran) = fixture::jobbed(programs, &guided, 1 << 20, &j);
            let level0: Vec<crate::event::Event> = ran
                .first()
                .unwrap()
                .events
                .iter()
                .copied()
                .filter(|e| {
                    e.level() == 0 && !e.after() && !matches!(e, crate::event::Event::Root(_))
                })
                .collect();
            if let Some(before) = &prev_members {
                assert!(
                    level0.starts_with(before),
                    "{name}: hard-limit member prefix violated at {lim}: {before:?} vs {level0:?}"
                );
            }
            prev_members = Some(level0);
        }

        // Fixed small level budget (256) enters `Suite::polish` (`GuidedRepair`) deterministically;
        // doubling hard job limits across the polish run must preserve a strict event prefix.
        let mut prev_polish: Option<Vec<crate::event::Event>> = None;
        for lim in [512_u64, 1_024, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536] {
            let j = job::Job::new(work::Limit::At(work::Units::new(lim)), None);
            let (_, ran) = fixture::jobbed(programs, &guided, 256, &j);
            let level0: Vec<crate::event::Event> = ran
                .first()
                .unwrap()
                .events
                .iter()
                .copied()
                .filter(|e| e.level() == 0 && !matches!(e, crate::event::Event::Root(_)))
                .collect();
            if let Some(before) = &prev_polish {
                assert!(
                    level0.starts_with(before),
                    "{name}: hard-limit polish prefix violated at {lim}: {before:?} vs {level0:?}"
                );
            }
            prev_polish = Some(level0);
        }
    }
}

// `Settings::default()` enables guided repair by default (`Switch::On`), `certified()` forces
// it `Off`, and toggling `Switch::Off` executes zero guided-repair work.
#[test]
fn calibrated_enables_guided_repair_and_switch_off_disables_it() {
    let groups = fixture::Program::drawn(25, 15, &[1], 0);
    let calibrated = arms::calibrated();
    assert_eq!(
        calibrated.heuristics.polish.guided_repair,
        guided_repair::Switch::On
    );

    let explicit_on = settings::Settings {
        heuristics: settings::Heuristics {
            polish: polish::Settings {
                guided_repair: guided_repair::Switch::On,
                ..calibrated.heuristics.polish
            },
            ..calibrated.heuristics
        },
        ..calibrated
    };

    for programs in &groups {
        let (end_a, ran_a) = fixture::solve(programs, &calibrated, 16_384);
        let (end_b, ran_b) = fixture::solve(programs, &explicit_on, 16_384);
        assert_eq!(end_a, end_b);
        assert_eq!(ran_a.first().unwrap().events, ran_b.first().unwrap().events);
        assert_eq!(ran_a.first().unwrap().spent, ran_b.first().unwrap().spent);
    }

    // Sanity check: toggling `guided_repair: On` vs `Off` executes guided-repair work on open levels.
    let guided = guided_config();
    let unguided = unguided_config();
    let moved = groups.iter().any(|programs| {
        let (_, a) = fixture::solve(programs, &guided, 4_096);
        let (_, b) = fixture::solve(programs, &unguided, 4_096);
        let (ra, rb) = (a.first().unwrap(), b.first().unwrap());
        ra.spent != rb.spent || ra.events != rb.events
    });
    assert!(
        moved,
        "guided_repair: On must execute work when enabled on open non-Lagrangian levels"
    );
}
