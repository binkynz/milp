// The weighted feasibility jump over the same tiny programs, run to its end in calls of a grain:
// every whole point it gives meets every box, row and record, every point lies in the boxes, it
// finds a point on most of the programs that have one, and a run in calls of one unit hands out
// the same point as one in calls of a grain.

use std::cell::Cell;
use std::sync::Arc;

use milp_core::control::work;
use milp_search::heur::first::rows;
use milp_search::heur::{self, candidate, draw, jump};

use super::{first, instance};

fn run(
    instance: &instance::Instance,
    grain: u64,
    seed: u64,
) -> (Option<candidate::Candidate>, work::Units) {
    // The rows of the program with no held limit, and the jump's defaults over them.
    let problem = instance.problem();
    let table = Arc::new(rows::Rows::new(
        &problem,
        &milp_core::space::hold::Caps::default(),
        &[],
    ));
    let nonzeros = table.nonzeros().max(1);
    let mut jumping = jump::Jump::new(
        table,
        heur::Id::new(12),
        (
            jump::Limits {
                sample: 25,
                idle: nonzeros * 128,
                total: nonzeros * 1_024,
                weight_cap: 1 << 20,
            },
            draw::Draw::seeded(&[seed]),
        ),
        (work::Units::new(grain), work::Weights::default()),
    );
    let none = first::Enumerated {
        instance,
        problem: &problem,
        calls: Cell::new(0),
    };
    let mut spent = work::Units::new(0);
    for _ in 0..1_000_000 {
        let (step, meter) = first::advance(&mut jumping, &problem, &none);
        spent = spent.add(meter.spent());
        match step {
            heur::Step::Yield => continue,
            heur::Step::Done(mut candidates) => return (candidates.pop(), spent),
            heur::Step::Failed(_) => return (None, spent),
        }
    }
    panic!("the jump did not end");
}

#[test]
fn every_whole_point_the_jump_gives_meets_the_rows() {
    let (mut feasible, mut found) = (0, 0);
    for seed in 0..super::SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = instance.problem();
        feasible += usize::from(instance.points().iter().any(|point| instance.meets(point)));
        let (candidate, _) = run(&instance, 8_192, seed);
        let point = match &candidate {
            Some(candidate::Candidate::Complete(point)) => {
                assert!(instance.meets(point), "seed {seed}: {point:?}");
                found += 1;
                Some(point)
            }
            Some(candidate::Candidate::Integral(point)) => Some(point),
            Some(candidate::Candidate::Partial(point)) => panic!("seed {seed}: partial {point:?}"),
            None => None,
        };
        if let Some(point) = point {
            let inside =
                problem
                    .columns()
                    .iter()
                    .zip(point.values())
                    .all(|((_, listed), value)| {
                        listed.bounds().lower() <= *value && *value <= listed.bounds().upper()
                    });
            assert!(inside, "seed {seed}: {point:?} leaves a box");
        }
        let (stepped, _) = run(&instance, 1, seed);
        assert_eq!(stepped, candidate, "seed {seed}");
    }

    assert!(found <= feasible);
    assert!(
        found * 10 >= feasible * 9,
        "found {found} of {feasible} instances with a point"
    );
}
