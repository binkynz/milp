use std::sync::Arc;

use milp_core::lp::hold as lp_hold;
use milp_core::model::level;
use milp_core::presolve::{self, outcome, postsolve, settings};
use milp_core::space::hold;
use milp_core::testing::{enumerator, mixed};
use milp_search::member::crushed;
use milp_simplex::row;

// Over drawn mixed programs that presolve reduces with nothing protected for the holds, at each
// level and at every value an assignment takes there and one below the least: the lowering read
// from the rows, wrapped over the reduction, gives each cap on a kept column at that column's
// reduced id and leaves out each cap on a column the reduction holds at one value; and wherever
// some assignment meets the hold, that value is within the cap left out, so nothing a cap
// states is lost with it. Without the reduction the wrapped effect is the lowering's own, which
// keeps every point of the held problem (`milp-core::lp`'s `hold::implied::tests::brute`).
#[test]
fn a_cap_on_a_column_the_reduction_fixed_is_already_met() {
    let (mut reduced, mut kept, mut dropped, mut unmet) = (0, 0, 0, 0);

    for seed in 0..2_000 {
        let drawn = mixed::Mixed::draw(seed);
        // A level's value is its costs plus a constant, above or below nothing.
        let constants: Vec<i128> = (0..drawn.objectives.len() as u64)
            .map(|level| {
                *[0, 5, -2, -9, 1]
                    .get(((seed + level) % 5) as usize)
                    .unwrap()
            })
            .collect();
        let Some(problem) = drawn.shifted(&constants).map(Arc::new) else {
            continue;
        };
        let lowering = lp_hold::Implied::new(Arc::clone(&problem));
        let outcome::Outcome::Reduced(shrunk) = presolve::Presolve::new(settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            ..settings::Settings::off()
        })
        .run(&problem, &lowering) else {
            continue;
        };
        let Some(all) = enumerator::Enumerator::new(&drawn).completing() else {
            continue;
        };
        reduced += 1;
        let postsolve = Arc::clone(shrunk.postsolve());
        let wrapped = crushed::Crushed::new(
            lp_hold::Implied::new(Arc::clone(&problem)),
            Arc::clone(&postsolve),
        );
        let plain = crushed::Crushed::new(
            lp_hold::Implied::new(Arc::clone(&problem)),
            Arc::new(milp_core::presolve::postsolve::Postsolve::identity()),
        );
        let width = drawn.integers.len() + drawn.continuous.len();
        for place in 0..drawn.objectives.len() {
            let id = level::Id::new(place as u32);
            let mut values: Vec<i128> = all.iter().map(|(_, v)| *v.get(place).unwrap()).collect();
            values.sort();
            values.dedup();
            let below = values.first().map(|least| least - 1);
            let constant = *constants.get(place).unwrap();
            for value in values.iter().copied().chain(below) {
                let own = hold::HoldLowering::hold(&lowering, id, value + constant).unwrap();
                let across = hold::HoldLowering::hold(&wrapped, id, value + constant).unwrap();
                let same = hold::HoldLowering::hold(&plain, id, value + constant).unwrap();
                assert_eq!(same.boxes(), own.boxes());
                let mut terms = drawn.objectives.get(place).cloned().unwrap();
                terms.resize(width, 0);
                let mut rows = drawn.rows.clone();
                rows.push((terms, row::Range::AtMost(i64::try_from(value).unwrap())));
                let within = mixed::Mixed {
                    rows,
                    ..drawn.clone()
                };
                let met = enumerator::Enumerator::new(&within)
                    .completing()
                    .is_some_and(|points| !points.is_empty());
                unmet += usize::from(!met);
                let mut expected = Vec::new();
                for (column, cap) in own.boxes() {
                    match postsolve.status(*column).unwrap() {
                        postsolve::Fate::Kept(kept) => expected.push((kept, *cap)),
                        postsolve::Fate::Fixed { value: fixed, .. } => {
                            dropped += 1;
                            assert!(
                                !met || i128::from(fixed) <= *cap,
                                "{drawn:?} level {place} value {value}: {column:?} at {fixed} \
                                 capped at {cap}"
                            );
                        }
                        postsolve::Fate::Merged { .. } | postsolve::Fate::Substituted(_) => {
                            unreachable!("the column and strengthening passes are off")
                        }
                    }
                }
                kept += expected.len();
                assert_eq!(across.boxes(), expected.as_slice());
            }
        }
    }

    assert!(reduced > 200, "{reduced}");
    assert!(kept > 500, "{kept}");
    assert!(dropped > 200, "{dropped}");
    assert!(unmet > 100, "{unmet}");
}
