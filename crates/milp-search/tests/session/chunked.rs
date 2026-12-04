mod pinned;

use std::fmt::Write as _;
use std::time::Instant;

use milp_core::lp;
use milp_simplex::{counter, outcome, solve};

use crate::{check, fixture, formed};

// The least chunk a caller cutting a solve to a work target asks for.
const CHUNK: u32 = 16;

// What the chunked side is held to: a single call solved beside it, or its pivots measured once.
#[derive(Clone, Copy, Debug)]
enum Single {
    Solved,
    Pinned(u64),
}

struct Root {
    program: fixture::Program,
    single: Single,
}

// A root solved to its optimum: the optimum's bits, the counters, the chunks taken, and the
// exact bound's pass that every unsolved chunk ends with.
struct Solved {
    bits: u64,
    counters: counter::Counters,
    chunks: u64,
    pass: u64,
}

impl Root {
    // The first level's root LP, unreduced, in a fresh engine.
    fn lp(&self) -> lp::NodeLp {
        let mut formed = formed::Formed::new(self.program.problem.as_ref().clone());
        formed.activate();

        formed.lp
    }

    // Chunks of `pivots`, each continuing the last, to the optimum. Passing `limit` pivots or
    // chunks fails the root, so one that never finishes fails instead of running on.
    fn solved(&self, pivots: u32, limit: u64) -> Solved {
        let mut lp = self.lp();
        let engine = lp.parts().1;
        let model = engine.model();
        let pass = u64::from(model.rows()) + u64::from(model.columns()) + model.nonzeros();
        let request = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(pivots),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let mut chunks = 1;

        loop {
            match engine.solve(request).unwrap() {
                outcome::Outcome::Unsolved(outcome::Unsolved {
                    cause: outcome::Cause::Budget,
                    ..
                }) => {
                    let spent = engine.counters().pivots;
                    assert!(
                        spent <= limit && chunks <= limit,
                        "{}: {spent} pivots in {chunks} chunks, past {limit}",
                        self.program.name
                    );
                    chunks += 1;
                }
                outcome::Outcome::Optimal(view) => {
                    let bits = view.objective().to_bits();
                    return Solved {
                        bits,
                        counters: engine.counters(),
                        chunks,
                        pass,
                    };
                }
                other => panic!("{}: {other:?}", self.program.name),
            }
        }
    }

    // The chunked root reaches the single call's optimum within a tenth of its pivots. Against a
    // single call solved beside it, it also matches every counter but the solves and the exact
    // bound's passes its unsolved chunks add.
    fn line(&self) -> String {
        let name = &self.program.name;
        let started = Instant::now();
        let (once, single) = match self.single {
            Single::Solved => {
                let single = self.solved(u32::MAX, u64::MAX);
                (single.counters.pivots, Some(single))
            }
            Single::Pinned(pivots) => (pivots, None),
        };
        let cut = self.solved(CHUNK, once * 11 / 10);
        let unsolved = cut.chunks - 1;
        let mut line = String::new();

        assert!(
            cut.counters.pivots * 10 <= once * 11,
            "{name}: {} against {once}",
            cut.counters.pivots
        );
        if let Some(single) = single {
            let counters = single.counters;

            assert_eq!(cut.bits, single.bits, "{name}");
            assert_eq!(cut.counters.solves, counters.solves + unsolved, "{name}");
            assert_eq!(
                cut.counters.touched.recomputed,
                counters.touched.recomputed + unsolved * cut.pass,
                "{name}"
            );
            assert_eq!(
                counter::Counters {
                    solves: counters.solves,
                    touched: counter::Touched {
                        recomputed: counters.touched.recomputed,
                        bound: counters.touched.bound,
                        ..cut.counters.touched
                    },
                    ..cut.counters
                },
                counters,
                "{name}"
            );
        }
        writeln!(
            line,
            "{name}: pivots {once}, chunked {} in {} chunks, raises {}, cycles {}",
            cut.counters.pivots, cut.chunks, cut.counters.perturbation_raises, cut.counters.cycles
        )
        .unwrap();
        eprint!("{:?} {line}", started.elapsed());
        line
    }
}

// Every drawn program at these sizes of rows and sites, under three seeds, each solved beside
// its chunked side.
fn sized(sizes: &[(usize, usize)]) -> Vec<Root> {
    sizes
        .iter()
        .flat_map(|(rows, sites)| fixture::Program::drawn(*rows, *sites, &[1, 2, 3], 0))
        .flatten()
        .map(|program| Root {
            program,
            single: Single::Solved,
        })
        .collect()
}

fn largest() -> Vec<Root> {
    let roots: Vec<Root> = fixture::Program::drawn(500, 1_000, &[1, 2, 3], 0)
        .into_iter()
        .flatten()
        .filter_map(|program| {
            let &(_, pivots) = pinned::LARGEST
                .iter()
                .find(|(pinned, _)| *pinned == program.name)?;
            Some(Root {
                program,
                single: Single::Pinned(pivots),
            })
        })
        .collect();

    assert_eq!(roots.len(), pinned::LARGEST.len());
    roots
}

// The pivots, chunks, raises and cycles, a line per root, which the tests pin. Roots are handed to
// threads one at a time, since one large root takes longer than many small ones.
fn report(roots: &[Root]) -> String {
    check::parallel(roots, Root::line)
}

#[test]
fn chunked_roots_of_the_small_programs_pivot_as_single_solves() {
    assert_eq!(report(&sized(&[(15, 25), (50, 100)])), pinned::SMALL);
}

// Not in the plain debug build: these roots take minutes without optimisation.
#[test]
fn chunked_roots_of_the_medium_programs_pivot_as_single_solves() {
    assert_eq!(report(&sized(&[(100, 200), (250, 500)])), pinned::MEDIUM);
}

// Only the chunked side runs, against the single calls' measured pivots. Not in the plain debug
// build, as the medium programs.
#[test]
fn chunked_roots_of_the_largest_programs_pivot_as_single_solves() {
    assert_eq!(report(&largest()), pinned::LARGEST_LINES);
}
