use std::sync::Arc;

use milp_core::control::{job, memory, work};
use milp_core::model::value;
use milp_core::testing::{covering, lexicographic};
use milp_search::lex::{self, record};
use milp_search::portfolio;
use milp_search::settings;

use crate::fixture;

// The step between the limits and the byte budgets tried, in units and bytes.
const STEP: u64 = 64;

// Small drawn programs of every mix and aim, the three-level aim among them, whose boxes hold few
// enough points to enumerate, each with its levels' least values by enumeration; and the tiny
// ones, which mostly close at the root.
pub(crate) fn programs() -> Vec<(fixture::Program, Vec<i128>)> {
    let tiny = (0..6_u64)
        .flat_map(|seed| covering::Aim::ALL.map(|aim| (seed, aim)))
        .filter_map(|(seed, aim)| {
            let problem = Arc::new(covering::Covering::tiny(seed, aim).problem()?);
            Some(fixture::Program {
                name: format!("tiny-s{seed}-{}", aim.label()),
                problem,
            })
        });
    let drawn = [(4, 3), (5, 4), (6, 4)]
        .into_iter()
        .flat_map(|(rows, sites)| fixture::Program::drawn(rows, sites, &[1, 2, 3], 0))
        .filter_map(|mut programs| programs.pop());

    tiny.chain(drawn)
        .filter(|program| {
            let points = program
                .problem
                .columns()
                .iter()
                .map(|(_, listed)| {
                    u128::try_from(listed.bounds().upper() - listed.bounds().lower() + 1).unwrap()
                })
                .try_fold(1_u128, u128::checked_mul);
            points.is_some_and(|points| points <= 1 << 18)
        })
        .filter_map(|program| {
            let (finals, _) = lexicographic::Lexicographic::new(&program.problem).finals(&[])?;
            Some((program, finals))
        })
        .collect()
}

// One run of the program alone under the calibrated settings and the job, with the job after it;
// the trees' soft switch off and their records keeping their weights, so a hard budget acts alone.
pub(crate) fn run(program: &fixture::Program, job: job::Job) -> (lex::End, job::Job) {
    let calibrated = settings::Settings::default();
    let settings = settings::Settings {
        search: milp_search::tree::settings::Settings {
            frontier: milp_search::tree::settings::Frontier {
                memory: milp_search::tree::settings::tree_memory::TreeMemory {
                    switch: milp_search::tree::settings::tree_memory::Switch::Off,
                    warm: milp_search::tree::settings::tree_memory::WarmPart::Kept,
                    ..calibrated.search.frontier.memory
                },
                ..calibrated.search.frontier
            },
            ..calibrated.search
        },
        ..calibrated
    };
    let (end, _) = fixture::jobbed(
        std::slice::from_ref(program),
        &settings,
        fixture::PROVING,
        &job,
    );

    (end, job)
}

fn records(end: &lex::End) -> &[record::Record] {
    match end {
        lex::End::Solved { records, .. }
        | lex::End::Infeasible { records }
        | lex::End::Unsolved { records, .. }
        | lex::End::Stopped { records, .. } => records,
    }
}

// What every end must keep, whatever stopped it: a feasible program never reads infeasible; every
// recorded bound is at most the level's least value; the first level's value at least its own;
// a solved end has a record of every level, all proven; and a stopped end has a record of every
// level, the one it stopped at and every later one open and nothing read past it.
fn valid(context: &str, end: &lex::End, finals: &[i128]) {
    let levels = finals.len();
    match end {
        lex::End::Infeasible { .. } => panic!("{context}: a feasible program read infeasible"),
        lex::End::Solved { records, .. } => {
            assert_eq!(records.len(), levels, "{context}");
        }
        lex::End::Unsolved { .. } => {}
        lex::End::Stopped { records, at, ended } => {
            assert_eq!(records.len(), levels, "{context}: {end:?}");
            assert!(
                matches!(ended, portfolio::Ended::Limit | portfolio::Ended::Memory),
                "{context}: {end:?}"
            );
            for (index, listed) in records.iter().enumerate().skip(*at) {
                assert_eq!(listed.status(), record::Status::Open, "{context}: {end:?}");
                if index > *at {
                    assert_eq!(
                        (listed.value(), listed.bound()),
                        (None, None),
                        "{context}: a level ran after the stop: {end:?}"
                    );
                }
            }
        }
    }
    for (listed, least) in records(end).iter().zip(finals) {
        if let Some(bound) = listed.bound() {
            assert!(
                bound <= value::Value::from(*least),
                "{context}: bound past the optimum: {end:?}"
            );
        }
    }
    if let (Some(value), Some(least)) = (
        records(end).first().and_then(record::Record::value),
        finals.first(),
    ) {
        assert!(
            value >= value::Value::from(*least),
            "{context}: value past the optimum: {end:?}"
        );
    }
}

// A limit no check reaches, so the job counts the run's work in the limit's units.
pub(crate) const UNREACHED: work::Limit = work::Limit::At(work::Units::new(u64::MAX));

// The job's limit at every 64 of its units from 0 past the most any check of the run found done:
// every end valid, the same on a second run, stopped by the limit wherever it binds, and the
// unlimited run's wherever the limit is never reached.
#[test]
fn the_limit_at_every_step_ends_a_run_validly_and_repeats() {
    let mut stopped = 0;
    for (program, finals) in programs() {
        let (free, _) = run(&program, job::Job::new(work::Limit::Off, None));
        valid(&program.name, &free, &finals);
        let (unreached, done) = run(&program, job::Job::new(UNREACHED, None));
        assert_eq!(
            unreached, free,
            "{}: a limit never reached moved the run",
            program.name
        );
        let total = done.gap().highest_measured().get();
        for units in (0..=total.saturating_add(STEP)).step_by(64) {
            let context = format!("{} at {units} of {total}", program.name);
            let at = work::Limit::At(work::Units::new(units));
            let (end, job) = run(&program, job::Job::new(at, None));
            valid(&context, &end, &finals);
            let (again, _) = run(&program, job::Job::new(at, None));
            assert_eq!(end, again, "{context}: a second run differs");
            match units > total {
                true => assert_eq!(end, free, "{context}: a limit never reached moved the run"),
                false => {
                    stopped += usize::from(matches!(end, lex::End::Stopped { .. }));
                    assert!(
                        !matches!(end, lex::End::Stopped { .. })
                            || job.gap().highest_measured().get() >= units,
                        "{context}: stopped short of the limit"
                    );
                }
            }
        }
    }
    assert!(stopped > 100, "{stopped}");
}

// The trees' hard byte budget at every 64 bytes from 0 past the run's peak: every end valid, the
// same on a second run, a budget of 0 stopping every run that opens a tree, and the unbounded
// run's wherever the budget is never passed.
#[test]
fn the_hard_byte_budget_at_every_step_ends_a_run_validly_and_repeats() {
    let mut memory_stops = 0;
    for (program, finals) in programs() {
        let (free, done) = run(&program, job::Job::new(work::Limit::Off, None));
        let peak = done.frame().peak().get();
        for bytes in (0..=peak.saturating_add(STEP)).step_by(64) {
            let context = format!("{} at {bytes} bytes of {peak}", program.name);
            let hard = Some(memory::Bytes::new(bytes));
            let (end, _) = run(&program, job::Job::new(work::Limit::Off, hard));
            valid(&context, &end, &finals);
            let (again, _) = run(&program, job::Job::new(work::Limit::Off, hard));
            assert_eq!(end, again, "{context}: a second run differs");
            let memory = matches!(
                end,
                lex::End::Stopped {
                    ended: portfolio::Ended::Memory,
                    ..
                }
            );
            memory_stops += usize::from(memory);
            if bytes == 0 && peak > 0 {
                assert!(
                    memory,
                    "{context}: a budget of nothing did not stop: {end:?}"
                );
            }
            if bytes >= peak {
                assert_eq!(end, free, "{context}: a budget never passed moved the run");
            }
        }
    }
    assert!(memory_stops > 0, "{memory_stops}");
}

// One run of the program alone under the calibrated settings with the trees' soft budget at
// `soft` bytes and the switch one way, and the job.
fn switched(program: &fixture::Program, soft: u64, job: job::Job) -> (lex::End, job::Job) {
    let calibrated = settings::Settings::default();
    let settings = settings::Settings {
        search: milp_search::tree::settings::Settings {
            frontier: milp_search::tree::settings::Frontier {
                memory: milp_search::tree::settings::tree_memory::TreeMemory {
                    soft_bytes: Some(memory::Bytes::new(soft)),
                    switch: milp_search::tree::settings::tree_memory::Switch::OneWay,
                    ..calibrated.search.frontier.memory
                },
                ..calibrated.search.frontier
            },
            ..calibrated.search
        },
        ..calibrated
    };
    let (end, _) = fixture::jobbed(
        std::slice::from_ref(program),
        &settings,
        fixture::PROVING,
        &job,
    );

    (end, job)
}

// The trees' soft budget at every 64 bytes from 0 past the run's peak, the switch one way, and
// the hard budget at every 64 bytes from it past the peak and off: every end valid, the same on a
// second run; and with no hard budget a run that closes both without a budget and with it closes
// with the same statuses and values.
#[test]
fn the_soft_switch_at_every_step_with_every_hard_budget_ends_a_run_validly_and_repeats() {
    let mut switches = 0;
    for (program, finals) in programs() {
        let (free, done) = run(&program, job::Job::new(work::Limit::Off, None));
        let peak = done.frame().peak().get();
        for soft in (0..=peak.saturating_add(STEP)).step_by(64) {
            let hards = (soft..=peak.saturating_add(STEP))
                .step_by(64)
                .map(Some)
                .chain([None]);
            for hard in hards {
                let context = format!("{} at soft {soft}, hard {hard:?} of {peak}", program.name);
                let budget = hard.map(memory::Bytes::new);
                let (end, job) = switched(&program, soft, job::Job::new(work::Limit::Off, budget));
                valid(&context, &end, &finals);
                let (again, _) = switched(&program, soft, job::Job::new(work::Limit::Off, budget));
                assert_eq!(end, again, "{context}: a second run differs");
                switches += usize::from(job.frame().switched().is_some());
                if let (None, lex::End::Solved { .. }, lex::End::Solved { .. }) =
                    (hard, &free, &end)
                {
                    let read = |end: &lex::End| {
                        records(end)
                            .iter()
                            .map(|listed| (listed.status(), listed.value()))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(
                        read(&end),
                        read(&free),
                        "{context}: the switch moved an answer"
                    );
                }
            }
        }
    }
    assert!(switches > 0, "{switches}");
}
