// The neighbourhood's fixing rule over tiny mixed programs, with and without indicator records,
// against every integer assignment of their boxes: the columns it fixes are exactly the integer
// columns of a box wider than one value where the held point and a drawn relaxed point agree, the
// child differs from the program in those boxes alone, the points of the child are the program's
// points that keep every fixing, the held point is one of them, and the floor counts the share
// fixed as it says.

use milp_core::model::{column, ratio};
use milp_core::space::point;
use milp_core::testing::{mixed, rng};
use milp_search::heur::neighbourhood;

const SEEDS: u64 = 3_000;

#[test]
fn the_neighbourhood_fixes_exactly_the_agreeing_columns_and_keeps_the_programs_points() {
    let mut fixing = 0_u32;
    let mut freeing = 0_u32;
    for seed in 0..SEEDS {
        let mixed = match seed % 3 {
            0 => mixed::Mixed::indicated(seed),
            _ => mixed::Mixed::draw(seed),
        };
        let Some(problem) = mixed.problem() else {
            continue;
        };
        let mut rng = rng::Rng::new(seed, 0x86);
        let assignments = mixed.assignments();
        let width = mixed.integers.len() + mixed.continuous.len();
        let pick = rng.range(0, assignments.len() as u64 - 1) as usize;
        let mut values = assignments.get(pick).unwrap().clone();
        values.resize(width, 0);
        let held = point::Point::new(values.clone());
        // Agreeing on about half the columns, off by more than the tolerance elsewhere.
        let reference = point::Relaxed::new(
            values
                .iter()
                .map(|value| match rng.range(0, 1) {
                    0 => *value as f64,
                    _ => *value as f64 + rng.uniform(0.01, 0.99),
                })
                .collect(),
        );
        let near = neighbourhood::Neighbourhood::of(&problem, &held, &reference)
            .unwrap_or_else(|| panic!("seed {seed}: no neighbourhood of a point in the boxes"));

        let mut wide = 0;
        let mut fixed = near.fixed().iter().peekable();
        for (column, listed) in problem.columns().iter() {
            let integer = listed.integrality() == column::Integrality::Integer;
            let open = listed.bounds().lower() < listed.bounds().upper();
            if integer && open {
                wide += 1;
            }
            let value = *values.get(column.slot()).unwrap();
            let agrees = (reference.value(column).unwrap() - value as f64).abs() <= 1e-6;
            match fixed.next_if(|(at, _)| *at == column) {
                Some((_, at)) => {
                    assert!(integer && open && agrees, "seed {seed}: {column:?} fixed");
                    assert_eq!(*at, value, "seed {seed}");
                }
                None => assert!(!(integer && open && agrees), "seed {seed}: {column:?} left"),
            }
        }
        assert!(fixed.next().is_none(), "seed {seed}: fixings out of order");
        assert_eq!(near.integers(), wide, "seed {seed}");
        assert_eq!(near.free(), wide - near.fixed().len(), "seed {seed}");

        let floor = |numerator, denominator| ratio::Ratio::new(numerator, denominator).unwrap();
        for (numerator, denominator) in [(0, 1), (1, 3), (1, 2), (2, 3), (1, 1)] {
            let least = (numerator as usize * wide).div_ceil(denominator as usize);
            assert_eq!(
                near.reaches(floor(numerator, denominator)),
                near.free() > 0 && near.fixed().len() >= least,
                "seed {seed}: floor {numerator}/{denominator}"
            );
        }

        let child = near
            .child(&problem)
            .unwrap_or_else(|| panic!("seed {seed}: no child"));
        assert_eq!(child.rows(), problem.rows(), "seed {seed}");
        assert_eq!(child.objectives(), problem.objectives(), "seed {seed}");
        assert_eq!(child.indicators(), problem.indicators(), "seed {seed}");
        assert_eq!(child.keys(), problem.keys(), "seed {seed}");
        assert_eq!(
            child.columns().len(),
            problem.columns().len(),
            "seed {seed}"
        );
        for ((column, mine), (_, theirs)) in child.columns().iter().zip(problem.columns().iter()) {
            assert_eq!(mine.integrality(), theirs.integrality(), "seed {seed}");
            match near.fixed().iter().find(|(at, _)| *at == column) {
                Some((_, value)) => {
                    assert_eq!(
                        (mine.bounds().lower(), mine.bounds().upper()),
                        (*value, *value),
                        "seed {seed}"
                    );
                }
                None => assert_eq!(mine.bounds(), theirs.bounds(), "seed {seed}"),
            }
        }
        // The child's integer points are the program's that keep every fixing; the held one
        // among them.
        let boxed = |values: &[i64]| {
            child
                .columns()
                .iter()
                .take(mixed.integers.len())
                .all(|(column, listed)| {
                    let value = *values.get(column.slot()).unwrap();
                    listed.bounds().lower() <= value && value <= listed.bounds().upper()
                })
        };
        assert!(
            boxed(&values),
            "seed {seed}: the held point is not the child's"
        );
        for assignment in &assignments {
            let keeps = near
                .fixed()
                .iter()
                .all(|(column, value)| assignment.get(column.slot()) == Some(value));
            assert_eq!(boxed(assignment), keeps, "seed {seed}: {assignment:?}");
        }
        if near.fixed().is_empty() {
            freeing += 1;
        } else {
            fixing += 1;
        }

        // A point off an integer column's box has no neighbourhood.
        let mut off = values.clone();
        *off.first_mut().unwrap() = mixed.integers.first().unwrap().1 + 1;
        let outside = point::Point::new(off);
        assert!(
            neighbourhood::Neighbourhood::of(&problem, &outside, &reference).is_none(),
            "seed {seed}"
        );
        assert!(
            neighbourhood::Neighbourhood::of(&problem, &held, &point::Relaxed::new(Vec::new()))
                .is_none()
                || wide == 0,
            "seed {seed}: a reference with no values gave a neighbourhood"
        );
    }
    assert!(
        fixing > 100 && freeing > 10,
        "{fixing} fixing, {freeing} free"
    );
}
