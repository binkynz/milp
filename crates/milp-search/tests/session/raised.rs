use milp_core::control::work;
use milp_core::lp::record;
use milp_core::model::value;
use milp_core::space::validity;
use milp_search::lex::{self, record as lex_record};
use milp_search::settings;

use crate::{arms, check, event, fixture, naive};

// A drawn program with every level's optimum, proven twice under the proving budget: by
// branch-and-bound over the program's own rows with no cut, presolve, drop pass or Lagrangian
// method, and by the calibrated session. The two must agree, so a bound is not held to the value
// of the path that raised it alone; the root chunks checked here are the searched arm's.
struct Proven {
    program: fixture::Program,
    optima: Vec<i128>,
}

impl Proven {
    fn new(program: fixture::Program) -> Proven {
        let plain = Proven::optima(&program, &arms::plain());
        let calibrated = Proven::optima(&program, &arms::calibrated());
        assert_eq!(plain, calibrated, "{}: the two proofs differ", program.name);

        Proven {
            program,
            optima: plain,
        }
    }

    fn optima(program: &fixture::Program, settings: &settings::Settings) -> Vec<i128> {
        let (ended, _) = fixture::solve(std::slice::from_ref(program), settings, fixture::PROVING);
        let lex::End::Solved { records, .. } = ended else {
            panic!("{}: {ended:?}", program.name);
        };

        records
            .iter()
            .map(|record| {
                assert_eq!(
                    record.status(),
                    lex_record::Status::Proven,
                    "{}",
                    program.name
                );
                record.value().and_then(value::Value::integral).unwrap()
            })
            .collect()
    }
}

// Every program of every mix and aim at these sizes of rows and sites, under three seeds.
fn programs(sizes: &[(usize, usize)]) -> Vec<fixture::Program> {
    sizes
        .iter()
        .flat_map(|(rows, sites)| fixture::Program::drawn(*rows, *sites, &[1, 2, 3], 0))
        .flatten()
        .collect()
}

// The least value each level's incumbents took in the run, where it had one.
fn least(events: &[event::Event], level: usize) -> Option<i128> {
    events
        .iter()
        .filter_map(|event| match event {
            event::Event::Incumbent(at, value)
            | event::Event::Seeded(at, value)
            | event::Event::Polished(at, value) => (*at == level).then_some(*value),
            event::Event::Bound(..) | event::Event::Fixing(..) | event::Event::Root(..) => None,
        })
        .min()
}

// The bounds every chunk raised in a session of the program under the settings and budget, and
// what the session's state took in.
fn raised(
    program: &fixture::Program,
    settings: &settings::Settings,
    units: u64,
) -> (
    Vec<Option<record::Raised>>,
    Vec<Option<milp_core::space::validity::Validity>>,
    Vec<event::Event>,
) {
    record::Record::start();
    let (_, mut ran) = fixture::solve(std::slice::from_ref(program), settings, units);
    let raised = record::Record::take();
    let proofs = record::Record::proofs();

    (raised, proofs, ran.remove(0).events)
}

// Every chunk a tiny budget stopped short of the root's optimum raised a bound, and each bound
// recomputes exactly from its multipliers and boxes and, rounded onto the level's grid, is at
// most the level's optimum; every proof a chunk reached leans on rows that hold at every level, as
// the rows of a solve with no level's cutoff in them must. The blocks member is off, so the search
// runs the roots the member would close. Under the calibrated grain a 15 × 25 root fits one chunk,
// so a grain of 64 units cuts them too. Returns a line per program: the bounds checked, and the
// most a budget raised.
fn check(sizes: &[(usize, usize)]) -> String {
    let proven: Vec<Proven> = check::each(&programs(sizes), |program| Proven::new(program.clone()));

    check::parallel(&proven, |proven| {
        let name = &proven.program.name;
        let mut checked = 0;
        let mut most = 0;
        let searched = arms::searched();
        let fine = settings::Settings {
            slice: work::Units::new(64),
            grain: work::Units::new(64),
            ..searched
        };
        let runs = fixture::budgets(1 << 8, 1 << 12)
            .into_iter()
            .flat_map(|units| [(searched, units), (fine, units)]);
        for (settings, units) in runs {
            let (raised, proofs, _) = self::raised(&proven.program, &settings, units);
            most = most.max(raised.len());
            assert!(
                proofs
                    .iter()
                    .all(|proved| proved.is_some_and(|validity| matches!(
                        validity.reach(),
                        validity::Reach::AllLevels | validity::Reach::Level(_)
                    ))),
                "{name} budget {units}: every proof's rows hold at a valid level: {proofs:?}"
            );

            for (at, bound) in raised.iter().enumerate() {
                let Some(bound) = bound else {
                    panic!("{name} budget {units}: chunk {at} raised no bound");
                };
                let level = bound.level().slot();
                let context = format!("{name} budget {units}: level {level}");
                let naive = naive::Naive::new(bound);
                assert!(naive.agrees(), "{context}");
                assert_eq!(
                    bound.validity().reach(),
                    validity::Reach::AllLevels,
                    "{context}"
                );
                assert_eq!(bound.grid(), Some(naive.grid()), "{context}");
                if let (Some(grid), Some(optimum)) = (bound.grid(), proven.optima.get(level)) {
                    assert!(grid <= *optimum, "{context}: {grid} above {optimum}");
                }
                checked += 1;
            }
        }

        format!("{name}: {checked} bounds, at most {most} in a run\n")
    })
}

// The small programs' counts of bounds checked, pinned. With Lagrangian off in the calibrated
// preset, branch-and-bound takes the root chunks directly and more cut-short roots have their
// chunk bounds checked.
const SMALL: &str = "\
few-15x25-s1-A: 5 bounds, at most 2 in a run
few-15x25-s1-B: 3 bounds, at most 2 in a run
many-15x25-s1-A: 5 bounds, at most 5 in a run
many-15x25-s1-B: 0 bounds, at most 0 in a run
spread-15x25-s1-A: 7 bounds, at most 5 in a run
spread-15x25-s1-B: 2 bounds, at most 2 in a run
few-15x25-s2-A: 5 bounds, at most 2 in a run
few-15x25-s2-B: 3 bounds, at most 2 in a run
many-15x25-s2-A: 4 bounds, at most 4 in a run
many-15x25-s2-B: 0 bounds, at most 0 in a run
spread-15x25-s2-A: 6 bounds, at most 5 in a run
spread-15x25-s2-B: 1 bounds, at most 1 in a run
few-15x25-s3-A: 3 bounds, at most 1 in a run
few-15x25-s3-B: 6 bounds, at most 5 in a run
many-15x25-s3-A: 4 bounds, at most 4 in a run
many-15x25-s3-B: 0 bounds, at most 0 in a run
spread-15x25-s3-A: 6 bounds, at most 5 in a run
spread-15x25-s3-B: 0 bounds, at most 0 in a run
few-50x100-s1-A: 8 bounds, at most 3 in a run
few-50x100-s1-B: 0 bounds, at most 0 in a run
many-50x100-s1-A: 10 bounds, at most 2 in a run
many-50x100-s1-B: 0 bounds, at most 0 in a run
spread-50x100-s1-A: 10 bounds, at most 2 in a run
spread-50x100-s1-B: 0 bounds, at most 0 in a run
few-50x100-s2-A: 4 bounds, at most 4 in a run
few-50x100-s2-B: 0 bounds, at most 0 in a run
many-50x100-s2-A: 10 bounds, at most 2 in a run
many-50x100-s2-B: 0 bounds, at most 0 in a run
spread-50x100-s2-A: 10 bounds, at most 2 in a run
spread-50x100-s2-B: 0 bounds, at most 0 in a run
few-50x100-s3-A: 3 bounds, at most 3 in a run
few-50x100-s3-B: 0 bounds, at most 0 in a run
many-50x100-s3-A: 10 bounds, at most 2 in a run
many-50x100-s3-B: 5 bounds, at most 1 in a run
spread-50x100-s3-A: 10 bounds, at most 2 in a run
spread-50x100-s3-B: 0 bounds, at most 0 in a run
";

#[test]
fn chunk_bounds_of_cut_short_small_roots_recompute_and_stay_below_the_optimum() {
    let report = check(&[(15, 25), (50, 100)]);
    let raised: usize = report
        .lines()
        .map(|line| {
            line.split(": ")
                .nth(1)
                .and_then(|rest| rest.split(' ').next())
                .and_then(|count| count.parse::<usize>().ok())
                .unwrap()
        })
        .sum();

    assert_eq!(report, SMALL);
    assert!(raised > 0, "no root was cut short");
}

// Where no level is proven: each level's bound is at most the least value the same run's
// incumbents took at that level, under the holds the run itself kept. A line per program.
fn scale(sizes: &[(usize, usize)]) -> String {
    let programs = programs(sizes);

    // The members' setup alone outlasts small budgets at these sizes, so no root would start;
    // these budgets start past it and stop roots short at both sizes.
    check::parallel(&programs, |program: &fixture::Program| {
        let mut checked = 0;
        let mut count = 0;
        for units in fixture::budgets(1 << 18, 1 << 24) {
            let (raised, _, events) = self::raised(program, &arms::searched(), units);
            count += raised.len();
            for (at, bound) in raised.into_iter().enumerate() {
                let Some(bound) = bound else {
                    panic!(
                        "{} budget {units}: chunk {at} raised no bound",
                        program.name
                    );
                };
                let level = bound.level().slot();
                if let (Some(grid), Some(least)) = (bound.grid(), least(&events, level)) {
                    assert!(
                        grid <= least,
                        "{} budget {units}: level {level}: {grid} above {least}",
                        program.name
                    );
                    checked += 1;
                }
            }
        }

        assert!(count > 0, "{}: no root was cut short", program.name);
        format!("{}: {checked} of {count} bounds\n", program.name)
    })
}

// The 250 × 500 and 500 × 1,000 programs, on the schedule: about five minutes optimised on one
// core (half a minute on twelve).
#[test]
#[ignore = "scheduled: about five minutes optimised on one core"]
fn chunk_bounds_of_cut_short_large_roots_stay_below_the_least_known_point() {
    print!("{}", scale(&[(250, 500), (500, 1_000)]));
}
