use std::sync::Arc;

use milp_core::model::column as core_column;
use milp_core::model::{builder, level, problem, row};
use milp_core::space::point;
use milp_core::testing::mixed;
use milp_search::heur::completion;
use milp_search::heur::improvement;
use milp_simplex::{column, row as engine_row};

use super::filling;
use super::{READING, SEEDS};

// Two binaries each gated by an integer column of its own, `p ≤ u`, over two levels: the count
// of the gating columns, held by a row, then the binaries' count.
fn gated() -> (problem::MipProblem, row::Id) {
    let mut built = builder::Builder::new();
    let columns = [(); 4].map(|()| {
        built
            .column(
                column::Bounds::new(0, 1).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap()
    });
    let [first, second, gate_first, gate_second] = columns;
    for (slot, (binary, gate)) in [(first, gate_first), (second, gate_second)]
        .into_iter()
        .enumerate()
    {
        built
            .row(
                vec![(binary, 1), (gate, -1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(slot as u32)),
            )
            .unwrap();
    }
    let gates = vec![(gate_first, 1), (gate_second, 1)];
    let counted = built.objective(gates.clone()).unwrap();
    let held = built
        .row(
            gates,
            engine_row::Range::AtMost(column::Bounds::LIMIT),
            row::Origin::Level(level::Id::new(0)),
        )
        .unwrap();
    built
        .level(level::Level::new(
            counted,
            0,
            Some(1),
            level::Rule::Exact,
            Some(held),
            level::Position::Earlier,
        ))
        .unwrap();
    let bought = built.objective(vec![(first, 1), (second, 1)]).unwrap();
    built
        .level(level::Level::new(
            bought,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

    (built.build(), held)
}

// A point found where the gating columns had no cost left both up with one binary up, so it
// counts two where its witness counts one. The first level is held at the witness's one and the
// second runs: the point as it stands is above the held row and no start, and the completion
// closes the gating column no row needs, which is one. With both binaries up no column can
// move, and it ends broken with no point. A gating column the hold caps at zero is closed the
// same way, and one its binary needs is not.
#[test]
fn a_point_above_a_held_limit_is_brought_under_it_for_the_next_level() {
    let (problem, held) = gated();
    let problem = Arc::new(problem);
    let second = level::Id::new(1);
    let limited = vec![(held, 1)];
    let layout = Arc::new(improvement::Layout::new(
        Arc::clone(&problem),
        &limited,
        &[],
    ));
    let part = completion::Part::new(&layout);
    let completion = completion::Completion::new(&layout, &part, second, &limited);
    let kept = point::Point::new(vec![1, 0, 1, 1]);
    assert!(improvement::Improvement::new(Arc::clone(&layout), second, &kept).is_none());

    let ran = completion.run(&kept, Some(1), READING);
    assert_eq!(ran.ended(), completion::Ended::Settled);
    assert_eq!(ran.point(), Some(&point::Point::new(vec![1, 0, 1, 0])));
    assert!(ran.touched() > 0);
    assert!(
        improvement::Improvement::new(Arc::clone(&layout), second, ran.point().unwrap()).is_some()
    );

    // Within the limit already, it is handed back as it stands, the held row read.
    let within = point::Point::new(vec![1, 0, 1, 0]);
    let ran = completion.run(&within, Some(1), READING);
    assert_eq!(
        (ran.point(), ran.ended()),
        (Some(&within), completion::Ended::Filled)
    );
    assert_eq!(ran.touched(), 2);
    assert_eq!(
        completion.run(&within, Some(1), 0).ended(),
        completion::Ended::Spent
    );

    let both = completion.run(&point::Point::new(vec![1, 1, 1, 1]), Some(2), READING);
    assert_eq!(
        (both.point(), both.ended()),
        (None, completion::Ended::Broken)
    );

    // The hold as a box: the second gating column capped at zero, then the first.
    let capped =
        |column: u32| {
            let boxes = vec![(core_column::Id::new(column), 0)];
            let layout = Arc::new(improvement::Layout::new(Arc::clone(&problem), &[], &boxes));
            let ran =
                completion::Completion::new(&layout, &completion::Part::new(&layout), second, &[])
                    .run(&kept, Some(1), READING);
            let start = ran.point().and_then(|point| {
                improvement::Improvement::new(Arc::clone(&layout), second, point)
            });

            (ran, start.is_some())
        };
    let (ran, started) = capped(3);
    assert_eq!(ran.ended(), completion::Ended::Settled);
    assert_eq!(ran.point(), Some(&point::Point::new(vec![1, 0, 1, 0])));
    assert!(started);
    let (ran, started) = capped(2);
    assert_eq!(
        (ran.point(), ran.ended()),
        (None, completion::Ended::Broken)
    );
    assert!(!started);
}

// Over tiny mixed programs, at each level after the first, from every assignment of the integer
// columns, with the levels before it held one and two below the assignment's own value there,
// as a witness of a lower value would hold them: a point the completion gives meets every held
// limit, meets every box and row whenever the assignment had a completion that did, is a start
// the passes take exactly when it meets them, and moved an integer column exactly when it
// ended settled; with no point it ended broken, or empty where the assignment has no
// completion; under a smaller reading limit it gives that point or none; and it brings a point
// under its limits on some.
#[test]
fn every_point_given_under_lower_holds_meets_them_and_is_a_start() {
    let (mut mended, mut broken, mut cut) = (0, 0, 0);
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let Some(problem) = mixed.problem().map(Arc::new) else {
            continue;
        };
        for place in 1..mixed.objectives.len() {
            let level = level::Id::new(place as u32);
            for integers in mixed.assignments() {
                let own = mixed.values(&integers);
                for below in [1_i128, 2] {
                    let caps: Vec<i128> = own.iter().take(place).map(|own| own - below).collect();
                    let limited: Vec<(row::Id, i128)> = caps
                        .iter()
                        .enumerate()
                        .filter_map(|(earlier, cap)| {
                            let listed =
                                problem.objectives().level(level::Id::new(earlier as u32))?;

                            Some((listed.row()?, cap - listed.offset()))
                        })
                        .collect();
                    let layout = Arc::new(improvement::Layout::new(
                        Arc::clone(&problem),
                        &limited,
                        &[],
                    ));
                    let part = completion::Part::new(&layout);
                    let completion = completion::Completion::new(&layout, &part, level, &limited);
                    let given = point::Point::new(
                        integers
                            .iter()
                            .copied()
                            .chain(mixed.continuous.iter().map(|_| 0))
                            .collect(),
                    );
                    let ran = completion.run(&given, None, READING);
                    for limit in [0, ran.touched() / 2, ran.touched()] {
                        let short = completion.run(&given, None, limit);
                        match short.point() {
                            Some(short) => assert_eq!(Some(short), ran.point(), "seed {seed}"),
                            None if short.ended() == completion::Ended::Spent => cut += 1,
                            None => assert_eq!(short.ended(), ran.ended(), "seed {seed}"),
                        }
                    }
                    let Some(point) = ran.point() else {
                        assert!(
                            matches!(
                                ran.ended(),
                                completion::Ended::Broken | completion::Ended::Empty
                            ),
                            "seed {seed}: {:?}",
                            ran.ended()
                        );
                        broken += 1;
                        continue;
                    };
                    let moved: Vec<i64> = point
                        .values()
                        .iter()
                        .copied()
                        .take(integers.len())
                        .collect();
                    assert_eq!(
                        ran.ended() == completion::Ended::Settled,
                        moved != integers,
                        "seed {seed}"
                    );
                    assert!(
                        mixed
                            .values(&moved)
                            .iter()
                            .zip(&caps)
                            .all(|(value, cap)| value <= cap),
                        "seed {seed}: {point:?} is above a held limit"
                    );
                    let exists = filling::completions(&mixed, &integers)
                        .iter()
                        .any(|point| mixed.meets(point));
                    assert!(
                        !exists || mixed.meets(point),
                        "seed {seed}: {point:?} breaks a row its assignment met"
                    );
                    assert_eq!(
                        improvement::Improvement::new(Arc::clone(&layout), level, point).is_some(),
                        mixed.meets(point),
                        "seed {seed}: {point:?} under the held limits"
                    );
                    mended += usize::from(mixed.meets(point) && moved != integers);
                }
            }
        }
    }

    assert!(mended > 10_000, "only {mended} points mended");
    assert!(broken > 50_000, "only {broken} left broken");
    assert!(cut > 100_000, "only {cut} runs cut short");
}
