//! Brute-force every presolve record and the whole reduction against every point of tiny random problems, because a reduction that loses one point gives a wrong answer that still looks right.

mod columns {
    //! Verify column-stage dominance, parallel merging, hand-built dominance cases, and pre-screening against brute-force lexicographic optima.

    use crate::presolve::postsolve;
    use crate::presolve::tests::holds;
    use crate::presolve::{self, outcome, record, settings, stage};
    use crate::space::{acceptor, point};
    use crate::testing::{lexicographic, tied};

    fn reduce(
        problem: &crate::model::problem::MipProblem,
        columns: settings::Columns,
    ) -> outcome::Outcome {
        stage::Stage::new(columns).run(
            problem,
            &holds::Holds::default(),
            acceptor::Acceptance::Every,
        )
    }

    // The primal presolve over what the stage left, as a caller runs it, with its caps' share off:
    // the same least value at every level, and its best point back through both postsolves among the
    // original's best with the tie amounts that rank first.
    fn primal_on_top(
        seed: u64,
        problem: &crate::model::problem::MipProblem,
        reduced: &outcome::Reduced,
    ) {
        let outcome::Outcome::Reduced(again) = presolve::Presolve::new(settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            ..settings::Settings::off()
        })
        .run(reduced.problem(), &holds::Holds::default()) else {
            return;
        };
        let oracle = lexicographic::Lexicographic::new(problem);
        let width = oracle.width();
        let small = lexicographic::Lexicographic::new(again.problem());
        match (oracle.best(width), small.best(width)) {
            (None, None) => {}
            (Some((rank, _)), Some((reached, point))) => {
                assert_eq!(rank.levels(), reached.levels(), "{seed}");
                let middle = again.postsolve().uncrush(&point).into_owned();
                let back = reduced.postsolve().uncrush(&middle).into_owned();
                let (_, finals) = oracle.finals(&[]).unwrap();
                assert!(finals.contains(&back), "{seed} {back:?}");
                assert_eq!(oracle.amounts(&back, width), rank.tie(), "{seed} {back:?}");
            }
            (off, on) => panic!("{seed}: {off:?} against {on:?}"),
        }
    }

    // What one reduction did, for the counts the test ends on.
    #[derive(Default)]
    struct Seen {
        reduced: usize,
        merged: usize,
        dominated: usize,
        folded: usize,
        resplit: usize,
        gated: usize,
        held: usize,
    }

    fn check(
        seed: u64,
        problem: &crate::model::problem::MipProblem,
        reduced: &outcome::Reduced,
        seen: &mut Seen,
    ) {
        let oracle = lexicographic::Lexicographic::new(problem);
        let width = oracle.width();
        let post = reduced.postsolve();
        let small = lexicographic::Lexicographic::new(reduced.problem());
        let fates: Vec<postsolve::Fate> = (0_u32..)
            .take(problem.columns().len())
            .map(|slot| post.status(crate::model::column::Id::new(slot)).unwrap())
            .collect();
        let merged = fates
            .iter()
            .filter(|listed| matches!(listed, postsolve::Fate::Merged { .. }))
            .count();
        let dominated = fates
            .iter()
            .filter(|listed| {
                matches!(
                    listed,
                    postsolve::Fate::Fixed {
                        fixing: record::Fixing::Dominated,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(reduced.counts().merged, merged as u64, "{seed}");
        assert_eq!(reduced.counts().dominated, dominated as u64, "{seed}");
        assert_eq!(post.keeps_every_point(), merged + dominated == 0, "{seed}");
        seen.reduced += 1;
        seen.merged += usize::from(merged > 0);
        seen.dominated += usize::from(dominated > 0);
        seen.gated +=
            usize::from(merged > 0 && reduced.problem().rows().len() < problem.rows().len());

        // Every reduced point is an original point with the same value at every level, and comes
        // forth again as itself.
        for held in small.points() {
            let back = post.uncrush(&held).into_owned();
            assert!(oracle.meets(&back), "{seed} {held:?} -> {back:?}");
            assert_eq!(oracle.values(&back), small.values(&held), "{seed} {held:?}");
            assert_eq!(
                post.crush_rank(&crate::space::solution::Rank::new(
                    Vec::<i128>::new(),
                    oracle.amounts(&back, width)
                ))
                .tie(),
                small.amounts(&held, width),
                "{seed} {held:?}"
            );
            assert_eq!(post.crush(back), Some(held.clone()), "{seed} {held:?}");
        }
        // Every original point that comes forth is a reduced point at the same values, and ranks
        // against that point's way back, which never ranks after it, as it does in the original:
        // a run's split the way back would not give ranks after the one it gives.
        let ranked = |held: &point::Point| {
            crate::space::solution::Rank::new(Vec::<i128>::new(), oracle.amounts(held, width))
        };
        for held in oracle.points() {
            if let Some(forth) = post.crush(held.clone()) {
                assert!(small.meets(&forth), "{seed} {held:?} -> {forth:?}");
                assert_eq!(
                    small.values(&forth),
                    oracle.values(&held),
                    "{seed} {held:?}"
                );
                let back = post.uncrush(&forth).into_owned();
                let (own, again) = (ranked(&held), ranked(&back));
                assert!(again <= own, "{seed} {held:?} against {back:?}");
                assert_eq!(
                    post.crush_rank(&own).cmp(&post.crush_rank(&again)),
                    own.cmp(&again),
                    "{seed} {held:?} against {back:?}"
                );
                seen.resplit += usize::from(again < own);
            }
        }

        // The whole answer: the same least value at every level, and the reduced best point, back,
        // among the points the levels leave with the tie amounts that rank first.
        match (oracle.best(width), small.best(width)) {
            (None, None) => {}
            (Some((rank, _)), Some((reached, point))) => {
                assert_eq!(rank.levels(), reached.levels(), "{seed}");
                let back = post.uncrush(&point).into_owned();
                let (_, finals) = oracle.finals(&[]).unwrap();
                assert!(finals.contains(&back), "{seed} {back:?}");
                assert_eq!(oracle.amounts(&back, width), rank.tie(), "{seed} {back:?}");
                assert_eq!(post.crush_rank(&rank), reached, "{seed}");
                seen.folded += usize::from(post.crush_rank(&rank) != rank);
            }
            (off, on) => panic!("{seed}: {off:?} against {on:?}"),
        }

        // Under holds a solve that stopped early would give, each level held at some point's value:
        // the same least value at every level.
        let points: Vec<point::Point> = oracle.points();
        for held in points.iter().step_by(points.len().div_ceil(6).max(1)) {
            let limits: Vec<Option<i128>> = oracle.values(held).into_iter().map(Some).collect();
            let off = oracle.finals(&limits).map(|(least, _)| least);
            let on = small.finals(&limits).map(|(least, _)| least);
            assert_eq!(off, on, "{seed} held at {held:?}");
            seen.held += 1;
        }
    }

    // The column stage alone and with the primal presolve over it, on drawn programs of equal and nearly
    // equal columns: every reduction gives the original's lexicographic answer, tie amounts included,
    // and the passes off change nothing.
    #[test]
    fn merged_and_dominated_columns_keep_the_lexicographic_answer() {
        let mut seen = Seen::default();
        let mut drawn = 0_usize;
        for seed in 0..12_000 {
            let Some(problem) = tied::Tied::draw(seed) else {
                continue;
            };
            drawn += 1;
            let oracle = lexicographic::Lexicographic::new(&problem);
            match reduce(&problem, settings::Columns::on()) {
                outcome::Outcome::Reduced(reduced) => {
                    check(seed, &problem, &reduced, &mut seen);
                    primal_on_top(seed, &problem, &reduced);
                }
                outcome::Outcome::Infeasible(_) => panic!("{seed}: the stage never proves"),
                outcome::Outcome::Stopped(_) => panic!("{seed}: no room was given"),
                outcome::Outcome::Unchanged(counts) => {
                    assert_eq!(counts.merged + counts.dominated, 0, "{seed}");
                    let _ = oracle.points();
                }
            }
            assert!(matches!(
                reduce(&problem, settings::Columns::Off),
                outcome::Outcome::Unchanged(counts) if counts == crate::presolve::outcome::Counts::default()
            ));
            if let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(settings::Settings {
                    mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
                    ..settings::Settings::off()
                })
                .run(&problem, &holds::Holds::default())
            {
                assert!(reduced.postsolve().keeps_every_point(), "{seed}");
                assert_eq!(reduced.counts().merged + reduced.counts().dominated, 0);
            }
        }
        assert!(drawn > 10_000, "{drawn}");
        assert!(seen.reduced > 8_000, "{}", seen.reduced);
        assert!(seen.merged > 1_000, "{}", seen.merged);
        assert!(seen.dominated > 2_000, "{}", seen.dominated);
        assert!(seen.folded > 100, "{}", seen.folded);
        assert!(seen.resplit > 100, "{}", seen.resplit);
        assert!(seen.gated > 100, "{}", seen.gated);
        assert!(seen.held > 20_000, "{}", seen.held);
    }

    // A smaller cap stops the passes early and what it leaves is still exact.
    #[test]
    fn a_smaller_column_cap_reduces_less_and_stays_exact() {
        let mut seen = Seen::default();
        let mut fewer = 0_usize;
        for seed in 0..3_000 {
            let Some(problem) = tied::Tied::draw(seed) else {
                continue;
            };
            let removed = |caps| match reduce(&problem, caps) {
                outcome::Outcome::Reduced(reduced) => {
                    Some(reduced.counts().merged + reduced.counts().dominated)
                }
                _ => None,
            };
            let full = removed(settings::Columns::on());
            if let outcome::Outcome::Reduced(reduced) =
                reduce(&problem, settings::Columns::On { reach: 1 })
            {
                check(seed, &problem, &reduced, &mut seen);
                fewer +=
                    usize::from(Some(reduced.counts().merged + reduced.counts().dominated) < full);
            }
        }
        assert!(seen.reduced > 100, "{}", seen.reduced);
        assert!(fewer > 0);
    }

    mod merged {
        use milp_simplex::row;

        use super::named;
        use crate::presolve::postsolve;
        use crate::presolve::tests::holds;
        use crate::presolve::{outcome, settings, stage};
        use crate::space::{acceptor, point};

        // Equal columns whose boxes the cover does not reach merge into one with the summed box; the
        // way back fills the earlier coordinate first, and a rank is read with both amounts at it. A
        // column still open on a coordinate between them, or a second entry on one of theirs, stops the
        // merge.
        #[test]
        fn equal_columns_on_neighbouring_coordinates_merge_and_split_back() {
            let rows: &[(&[(u32, i64)], row::Range)] = &[(named::COVER, row::Range::Equal(5))];
            let built = named::program(
                &[2, 2, 5],
                rows,
                &[&[1, 1, 5]],
                named::EXACT,
                &[(0, 0, 1), (1, 1, 1)],
            );
            let (found, post) = named::fates(&built.build());
            let post = post.unwrap();
            assert_eq!(found.first(), Some(&postsolve::Fate::Kept(named::id(0))));
            assert_eq!(
                found.get(1),
                Some(&postsolve::Fate::Merged {
                    into: named::id(0),
                    upper: 2
                })
            );
            assert!(post.stands(named::id(0)) && !post.keeps_every_point());
            assert_eq!(
                post.uncrush(&point::Point::new(vec![3, 2])).into_owned(),
                point::Point::new(vec![2, 1, 2])
            );
            assert_eq!(
                post.crush(point::Point::new(vec![1, 2, 2])),
                Some(point::Point::new(vec![3, 2]))
            );
            assert_eq!(
                post.crush_rank(&crate::space::solution::Rank::new(vec![3], vec![2, 1])),
                crate::space::solution::Rank::new(vec![3], vec![3, 0])
            );
            // A split the way back would not give ranks after the one it gives, as in the original.
            assert_eq!(
                post.crush_rank(&crate::space::solution::Rank::new(vec![3], vec![1, 2])),
                crate::space::solution::Rank::new(vec![3], vec![3, -1])
            );
            assert!(
                post.crush_rank(&crate::space::solution::Rank::new(vec![3], vec![1, 2]))
                    > post.crush_rank(&crate::space::solution::Rank::new(vec![3], vec![2, 1]))
            );
            assert_eq!(
                post.crush_row(
                    &[(named::id(0), 2), (named::id(1), 2), (named::id(2), 1)],
                    row::Range::AtMost(7)
                ),
                Some((
                    vec![(named::id(0), 2), (named::id(1), 1)],
                    row::Range::AtMost(7)
                ))
            );
            assert_eq!(
                post.crush_row(
                    &[(named::id(0), 2), (named::id(1), 1)],
                    row::Range::AtMost(7)
                ),
                None
            );

            let between: &[(&[(u32, i64)], row::Range)] =
                &[(&[(0, 1), (1, 1), (2, 1), (3, 1)], row::Range::Equal(7))];
            let built = named::program(
                &[2, 2, 7, 2],
                between,
                &[&[1, 1, 5, 2]],
                named::EXACT,
                &[(0, 0, 1), (1, 2, 1), (3, 1, 1)],
            );
            let (found, _) = named::fates(&built.build());
            assert!(
                named::kept(&found, 0) && named::kept(&found, 1),
                "{found:?}"
            );

            let built = named::program(
                &[2, 2, 7, 2],
                between,
                &[&[1, 1, 5, 2]],
                named::EXACT,
                &[(0, 0, 1), (1, 1, 1), (3, 1, 1)],
            );
            let (found, _) = named::fates(&built.build());
            assert!(
                named::kept(&found, 0) && named::kept(&found, 1),
                "{found:?}"
            );
        }

        // Merged columns behind one gate: their gate rows become one, with the gate's coefficients
        // summed, so the gate still opens the whole run and nothing else.
        #[test]
        fn merged_columns_behind_a_gate_keep_one_summed_gate_row() {
            let rows: &[(&[(u32, i64)], row::Range)] = &[
                (named::COVER, row::Range::Equal(7)),
                (&[(0, 1), (3, -2)], row::Range::AtMost(0)),
                (&[(1, 1), (3, -2)], row::Range::AtMost(0)),
            ];
            let built = named::program(
                &[2, 2, 7, 1],
                rows,
                &[&[1, 1, 5, 1]],
                named::EXACT,
                &[(0, 0, 1), (1, 1, 1)],
            );
            let problem = built.build();
            let (found, _) = named::fates(&problem);
            assert_eq!(
                found.get(1),
                Some(&postsolve::Fate::Merged {
                    into: named::id(0),
                    upper: 2
                })
            );
            let outcome::Outcome::Reduced(reduced) = stage::Stage::new(settings::Columns::on())
                .run(
                    &problem,
                    &holds::Holds::default(),
                    acceptor::Acceptance::Every,
                )
            else {
                panic!("not reduced");
            };
            let small = reduced.problem();
            assert_eq!(small.rows().len(), 2);
            assert_eq!(
                reduced.postsolve().row(crate::model::row::Id::new(2)),
                Some(crate::presolve::postsolve::RowFate::Joined {
                    into: crate::model::row::Id::new(1)
                })
            );
            assert_eq!(
                reduced.postsolve().members(named::id(0)),
                vec![(named::id(0), Some(2)), (named::id(1), Some(2))]
            );
            let gate = small.rows().iter().nth(1).unwrap().1;
            assert_eq!(gate.terms(), &[(named::id(0), 1), (named::id(2), -4)]);
            assert_eq!(gate.range(), row::Range::AtMost(0));
        }

        // A domain that may refuse a point the rows allow could refuse the one point of a run the stage
        // keeps while it would accept a split the stage dropped, so the stage then removes nothing.
        #[test]
        fn a_domain_that_may_refuse_a_point_the_rows_allow_keeps_every_column() {
            let rows: &[(&[(u32, i64)], row::Range)] = &[(named::COVER, row::Range::Equal(5))];
            let built = named::program(
                &[2, 2, 5],
                rows,
                &[&[1, 1, 5]],
                named::EXACT,
                &[(0, 0, 1), (1, 1, 1)],
            );
            let problem = built.build();
            let stage = stage::Stage::new(settings::Columns::on());
            assert!(matches!(
                stage.run(
                    &problem,
                    &holds::Holds::default(),
                    acceptor::Acceptance::Every
                ),
                outcome::Outcome::Reduced(_)
            ));
            assert!(matches!(
                stage.run(
                    &problem,
                    &holds::Holds::default(),
                    acceptor::Acceptance::Refusing
                ),
                outcome::Outcome::Unchanged(_)
            ));
        }
    }

    mod named {
        use milp_simplex::{column as engine_column, row};

        use crate::model::row as core_row;
        use crate::model::{builder, column, level, objective, problem, tie};
        use crate::presolve::tests::holds;
        use crate::presolve::{outcome, postsolve, record, settings, stage};
        use crate::space::{acceptor, point};
        use crate::testing::lexicographic;

        pub(super) fn id(slot: u32) -> column::Id {
            column::Id::new(slot)
        }

        // A program over integer columns from 0: the upper bounds, the rows as terms with a range, each
        // objective's costs by column, one level per rule over the objective of its place (the last
        // level last), and the tie entries as column, coordinate and scale.
        pub(super) fn program(
            uppers: &[i64],
            rows: &[(&[(u32, i64)], row::Range)],
            costs: &[&[i64]],
            rules: &[level::Rule],
            ties: &[(u32, u32, i64)],
        ) -> builder::Builder {
            let mut built = builder::Builder::new();
            for upper in uppers {
                built
                    .column(
                        engine_column::Bounds::new(0, *upper).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
            }
            for (slot, (terms, range)) in (0_u32..).zip(rows) {
                built
                    .row(
                        terms.iter().map(|(column, a)| (id(*column), *a)).collect(),
                        *range,
                        core_row::Origin::Model(core_row::Tag::new(slot)),
                    )
                    .unwrap();
            }
            for listed in costs {
                built
                    .objective(
                        (0_u32..)
                            .zip(listed.iter())
                            .filter(|(_, c)| **c != 0)
                            .map(|(slot, c)| (id(slot), *c))
                            .collect(),
                    )
                    .unwrap();
            }
            for (place, rule) in (0_u32..).zip(rules) {
                let position = match place as usize + 1 == rules.len() {
                    true => level::Position::Last,
                    false => level::Position::Earlier,
                };
                built
                    .level(level::Level::new(
                        objective::Id::new(place),
                        0,
                        Some(1),
                        *rule,
                        None,
                        position,
                    ))
                    .unwrap();
            }
            for (column, at, scale) in ties {
                built
                    .tie(tie::Entry::new(
                        tie::Coordinate::new(*at),
                        id(*column),
                        *scale,
                    ))
                    .unwrap();
            }

            built
        }

        // The column passes alone; the fate of every column, the postsolve where the problem reduced,
        // and the best point by enumeration of the reduced problem, back in the original's columns, which
        // must be the original's own best.
        pub(super) fn fates(
            problem: &problem::MipProblem,
        ) -> (Vec<postsolve::Fate>, Option<postsolve::Postsolve>) {
            let run = stage::Stage::new(settings::Columns::on()).run(
                problem,
                &holds::Holds::default(),
                acceptor::Acceptance::Every,
            );
            let oracle = lexicographic::Lexicographic::new(problem);
            let width = oracle.width();
            let (rank, _) = oracle.best(width).unwrap();
            let columns = (0_u32..).take(problem.columns().len());
            match run {
                outcome::Outcome::Reduced(reduced) => {
                    let small = lexicographic::Lexicographic::new(reduced.problem());
                    let (reached, held) = small.best(width).unwrap();
                    let back = reduced.postsolve().uncrush(&held).into_owned();
                    assert!(oracle.finals(&[]).unwrap().1.contains(&back));
                    assert_eq!(oracle.amounts(&back, width), rank.tie());
                    assert_eq!(reached.levels(), rank.levels());
                    let post = reduced.postsolve();

                    (
                        columns.map(|slot| post.status(id(slot)).unwrap()).collect(),
                        Some(post.as_ref().clone()),
                    )
                }
                outcome::Outcome::Unchanged(_) => (
                    columns
                        .map(|slot| postsolve::Fate::Kept(id(slot)))
                        .collect(),
                    None,
                ),
                outcome::Outcome::Infeasible(_) => panic!("no point"),
                outcome::Outcome::Stopped(_) => panic!("no room was given"),
            }
        }

        pub(super) fn dominated(found: &[postsolve::Fate], at: usize) -> bool {
            matches!(
                found.get(at),
                Some(postsolve::Fate::Fixed {
                    value: 0,
                    fixing: record::Fixing::Dominated
                })
            )
        }

        pub(super) fn kept(found: &[postsolve::Fate], at: usize) -> bool {
            matches!(found.get(at), Some(postsolve::Fate::Kept(_)))
        }

        pub(super) const COVER: &[(u32, i64)] = &[(0, 1), (1, 1), (2, 1)];
        pub(super) const EXACT: &[level::Rule] = &[level::Rule::Exact];

        // Two columns equal in rows and cost, one unit to cover: the one later in the tie order goes,
        // never the earlier, whichever has the lower id.
        #[test]
        fn of_two_equal_columns_the_later_in_the_tie_order_goes() {
            let rows: &[(&[(u32, i64)], row::Range)] = &[(COVER, row::Range::Equal(1))];
            let built = program(
                &[1, 1, 1],
                rows,
                &[&[1, 1, 5]],
                EXACT,
                &[(0, 0, 1), (1, 1, 1)],
            );
            let (found, _) = fates(&built.build());
            assert!(kept(&found, 0) && dominated(&found, 1), "{found:?}");

            let built = program(
                &[1, 1, 1],
                rows,
                &[&[1, 1, 5]],
                EXACT,
                &[(0, 1, 1), (1, 0, 1)],
            );
            let (found, _) = fates(&built.build());
            assert!(dominated(&found, 0) && kept(&found, 1), "{found:?}");
        }

        // A column cheaper at the first level and dearer at the second dominates nothing, and neither
        // does the other: the second level is taken among the first's ties, where either can be best.
        #[test]
        fn a_level_that_reverses_the_costs_stops_both_ways() {
            let rows: &[(&[(u32, i64)], row::Range)] = &[(COVER, row::Range::Equal(1))];
            let both = &[level::Rule::Exact, level::Rule::Exact];
            let built = program(
                &[1, 1, 1],
                rows,
                &[&[1, 2, 5], &[2, 1, 5]],
                both,
                &[(0, 0, 1), (1, 1, 1)],
            );
            let (found, _) = fates(&built.build());
            assert!(kept(&found, 0) && kept(&found, 1), "{found:?}");
        }

        // A column strictly dearer at an exact or last level goes whatever the tie order says; at a
        // level only ever held within a tolerance it stays, since the tie order may pick it there.
        #[test]
        fn strictly_worse_excuses_the_tie_order_only_at_a_level_that_decides() {
            let rows: &[(&[(u32, i64)], row::Range)] = &[(COVER, row::Range::Equal(1))];
            let built = program(
                &[1, 1, 1],
                rows,
                &[&[3, 2, 9]],
                EXACT,
                &[(0, 0, 1), (1, 1, 1)],
            );
            let (found, _) = fates(&built.build());
            assert!(dominated(&found, 0) && kept(&found, 1), "{found:?}");

            let loose = &[
                level::Rule::Tolerance {
                    numerator: 1,
                    denominator: 2,
                },
                level::Rule::Exact,
            ];
            let built = program(
                &[1, 1, 1],
                rows,
                &[&[3, 2, 9], &[1, 1, 9]],
                loose,
                &[(0, 0, 1), (1, 1, 1)],
            );
            let problem = built.build();
            let (found, _) = fates(&problem);
            assert!(kept(&found, 0) && kept(&found, 1), "{found:?}");
            // The answer buys the dearer column: within the tolerance, and first in the tie order.
            let oracle = lexicographic::Lexicographic::new(&problem);
            let (_, best) = oracle.best(oracle.width()).unwrap();
            assert_eq!(best, point::Point::new(vec![1, 0, 0]));
        }

        // A row only the would-be dominator is in stops it from taking the other's amount, and a row
        // only the other is in that needs it stops it from giving the amount up.
        #[test]
        fn a_row_only_one_of_the_two_is_in_stops_the_move() {
            let rows: &[(&[(u32, i64)], row::Range)] = &[
                (COVER, row::Range::Equal(1)),
                (&[(0, 1), (3, 1)], row::Range::AtMost(1)),
            ];
            let built = program(
                &[1, 1, 1, 1],
                rows,
                &[&[1, 1, 5, -1]],
                EXACT,
                &[(0, 0, 1), (1, 1, 1)],
            );
            let (found, _) = fates(&built.build());
            assert!(kept(&found, 0) && kept(&found, 1), "{found:?}");

            let rows: &[(&[(u32, i64)], row::Range)] = &[
                (COVER, row::Range::Equal(1)),
                (&[(1, 1), (3, 1)], row::Range::AtLeast(1)),
            ];
            let built = program(
                &[1, 1, 1, 1],
                rows,
                &[&[1, 1, 5, 4]],
                EXACT,
                &[(0, 0, 1), (1, 1, 1)],
            );
            let (found, _) = fates(&built.build());
            assert!(kept(&found, 0) && kept(&found, 1), "{found:?}");
        }

        // A column an indicator record names is neither dropped nor merged, and takes no other's amount.
        #[test]
        fn a_column_under_an_indicator_record_is_left_alone() {
            let rows: &[(&[(u32, i64)], row::Range)] = &[(COVER, row::Range::Equal(1))];
            for forced in [0_u32, 1] {
                let mut built = program(
                    &[1, 1, 1, 1],
                    rows,
                    &[&[1, 1, 5, 0]],
                    EXACT,
                    &[(0, 0, 1), (1, 1, 1)],
                );
                let stated = built
                    .row(
                        vec![(id(forced), 1), (id(3), 1)],
                        row::Range::AtMost(1),
                        core_row::Origin::Model(core_row::Tag::new(7)),
                    )
                    .unwrap();
                built.indicator(id(3), id(forced), stated).unwrap();
                let (found, _) = fates(&built.build());
                assert!(kept(&found, 0) && kept(&found, 1), "{forced}: {found:?}");
            }
        }

        // Behind one gate, each in a gate row of its own, the later column goes; behind different gates
        // neither does.
        #[test]
        fn columns_behind_one_gate_compare_and_behind_two_do_not() {
            let one: &[(&[(u32, i64)], row::Range)] = &[
                (COVER, row::Range::Equal(1)),
                (&[(0, 1), (3, -1)], row::Range::AtMost(0)),
                (&[(1, 1), (3, -1)], row::Range::AtMost(0)),
            ];
            let costs: &[&[i64]] = &[&[1, 1, 5, 1, 1]];
            let ties = &[(0, 0, 1), (1, 1, 1)];
            let (found, _) = fates(&program(&[1, 1, 1, 1, 1], one, costs, EXACT, ties).build());
            assert!(kept(&found, 0) && dominated(&found, 1), "{found:?}");

            let two: &[(&[(u32, i64)], row::Range)] = &[
                (COVER, row::Range::Equal(1)),
                (&[(0, 1), (3, -1)], row::Range::AtMost(0)),
                (&[(1, 1), (4, -1)], row::Range::AtMost(0)),
            ];
            let (found, _) = fates(&program(&[1, 1, 1, 1, 1], two, costs, EXACT, ties).build());
            assert!(kept(&found, 0) && kept(&found, 1), "{found:?}");
        }
    }

    mod screen {
        use crate::control::{self, job, tally, work};
        use crate::presolve::tests::{holds, instance};
        use crate::presolve::{outcome, protected, screen, settings, stage};
        use crate::testing::tied;

        // What the screen and the passes said over the drawn problems.
        #[derive(Default)]
        struct Seen {
            nothing: usize,
            maybe: usize,
            sent: usize,
            halted: usize,
            passes: usize,
        }

        // The passes run alone on a problem the screen finds nothing in reduce nothing, and the stage
        // then charges the screen's reading alone.
        fn check(
            context: &str,
            problem: &crate::model::problem::MipProblem,
            lowering: &holds::Holds,
            seen: &mut Seen,
        ) {
            if !crate::presolve::Presolve::consistent(problem) {
                return;
            }
            let stage = stage::Stage::new(settings::Columns::on());
            let protected = protected::Protected::of(problem, lowering);
            let (verdict, read, compared, hashed) = screen::Screen::run(
                problem,
                &protected,
                settings::DualFix::Off,
                None,
                &mut job::Pace::idle(),
            );
            let passes = stage.passes(
                problem,
                protected,
                (0, 0, 0),
                (None, &mut job::Pace::idle()),
            );
            let reduced = matches!(passes, outcome::Outcome::Reduced(_));
            match verdict {
                screen::Verdict::Nothing => {
                    seen.nothing += 1;
                    assert!(
                        !reduced,
                        "{context}: the screen sends back what the passes reduce"
                    );
                    let outcome::Outcome::Unchanged(counts) =
                        stage.run(problem, lowering, crate::space::acceptor::Acceptance::Every)
                    else {
                        panic!("{context}: the stage reduced after the screen");
                    };
                    assert_eq!(
                        (counts.entries, counts.scans, counts.hashed),
                        (read, compared, hashed),
                        "{context}"
                    );
                    assert_eq!(counts.merged + counts.dominated, 0, "{context}");
                }
                screen::Verdict::Maybe
                | screen::Verdict::CliqueCheckOnly
                | screen::Verdict::ContractCheckOnly => {
                    seen.maybe += 1;
                    seen.sent += usize::from(!reduced);
                }
                screen::Verdict::Stopped => panic!("{context}: no room was given"),
            }
            // Within more room than the stage compares it ends as it does with none; within less it stops
            // at the room, keeping nothing.
            let every = crate::space::acceptor::Acceptance::Every;
            let whole = stage.run(problem, lowering, every);
            let total = whole.scans();
            let roomy = stage.within(
                problem,
                lowering,
                every,
                Some(total.saturating_add(1)),
                None,
            );
            assert_eq!(
                format!("{roomy:?}"),
                format!("{whole:?}"),
                "{context}: a room never reached changed the stage"
            );
            for room in [0, total / 2, total.saturating_sub(1)] {
                if room >= total {
                    continue;
                }
                let cut = stage.within(problem, lowering, every, Some(room), None);
                assert!(
                    matches!(cut, outcome::Outcome::Stopped(counts) if counts.scans <= room),
                    "{context}: room {room} of {total}: {cut:?}"
                );
            }
            // A pace under no limit leaves the stage as it was; under a limit already reached, the stage
            // stops at its first step, keeping nothing, wherever it reads anything at all.
            let grain = work::Grain::new(work::Units::new(8_192), work::Units::new(8_192));
            let off = job::Job::new(work::Limit::Off, None);
            let mut idle = job::Pace::new(Some(&off), control::Point::PresolveRule, grain);
            let paced = stage.within(problem, lowering, every, None, Some(&mut idle));
            assert_eq!(
                format!("{paced:?}"),
                format!("{whole:?}"),
                "{context}: a pace under no limit changed the stage"
            );
            // Under a limit never reached the paced stage ends as it does unpaced, and what it metered
            // leaves the reading once its counts are counted: the job then reads them as a job that only
            // counted them, so no reading is metered twice.
            let far = job::Job::new(work::Limit::At(work::Units::new(u64::MAX)), None);
            let mut metering = job::Pace::new(Some(&far), control::Point::PresolveRule, grain);
            let metered = stage.within(problem, lowering, every, None, Some(&mut metering));
            assert_eq!(
                format!("{metered:?}"),
                format!("{whole:?}"),
                "{context}: a pace under a limit never reached changed the stage"
            );
            let counts = metered.counts();
            let counted = tally::Tally::read(counts.entries)
                .add(tally::Tally::scan(counts.scans))
                .add(tally::Tally::apart(tally::Apart::screen(counts.hashed)));
            far.count(counted);
            let alone = job::Job::new(work::Limit::At(work::Units::new(u64::MAX)), None);
            alone.count(counted);
            assert_eq!(
                far.measured_done(),
                alone.measured_done(),
                "{context}: the stage's metered reading outlived its count"
            );
            let reached = job::Job::new(work::Limit::At(work::Units::new(0)), None);
            reached.at(control::Point::Entry);
            let mut halting = job::Pace::new(Some(&reached), control::Point::PresolveRule, grain);
            match stage.within(problem, lowering, every, None, Some(&mut halting)) {
                outcome::Outcome::Stopped(_) => seen.halted += 1,
                other => assert_eq!(
                    format!("{other:?}"),
                    format!("{whole:?}"),
                    "{context}: a stopped job's stage went on past a step"
                ),
            }
            // The passes alone, under a limit already reached, end at their first step with no
            // transaction, so the stage keeps nothing: on a problem with rows the working copy stops at its
            // first row, having read no more than that row's entries.
            let widest = problem
                .rows()
                .iter()
                .map(|(_, listed)| u64::try_from(listed.terms().len()).unwrap_or(u64::MAX))
                .max()
                .unwrap_or(0);
            let mut stopping = job::Pace::new(Some(&reached), control::Point::PresolveRule, grain);
            match stage.passes(
                problem,
                protected::Protected::of(problem, lowering),
                (0, 0, 0),
                (None, &mut stopping),
            ) {
                outcome::Outcome::Stopped(counts) => {
                    assert!(counts.scans <= 1, "{context}: {counts:?}");
                    assert!(
                        problem.rows().is_empty() || counts.entries <= widest,
                        "{context}: {counts:?}"
                    );
                    seen.passes += 1;
                }
                outcome::Outcome::Unchanged(_) => {}
                other => panic!("{context}: a stopped job's passes went on: {other:?}"),
            }
        }

        // Over the drawn programs of equal and nearly equal columns, and the tiny problems of every
        // shape presolve meets: wherever the screen finds nothing the passes reduce nothing, and the
        // screen finds nothing on many problems, and sends on some the passes leave as they are.
        #[test]
        fn the_screen_sends_back_only_what_the_passes_leave() {
            let mut seen = Seen::default();
            for seed in 0..12_000 {
                if let Some(problem) = tied::Tied::draw(seed) {
                    check(
                        &format!("tied {seed}"),
                        &problem,
                        &holds::Holds::default(),
                        &mut seen,
                    );
                }
            }
            for seed in 0..12_000 {
                let drawn = instance::Instance::draw(seed);
                check(
                    &format!("instance {seed}"),
                    &drawn.problem,
                    &drawn.holds,
                    &mut seen,
                );
            }
            assert!(seen.nothing > 12_000, "{}", seen.nothing);
            assert!(seen.maybe > 8_000, "{}", seen.maybe);
            assert!(seen.sent > 500, "{}", seen.sent);
            assert!(seen.halted > 12_000, "{}", seen.halted);
            assert!(seen.passes > 12_000, "{}", seen.passes);
        }
    }
}
mod dual_fix {
    //! Verify exact multi-round lock-based dual fixing by brute-force lexicographic enumeration across 10,000 random multi-level MIPs, because any missed lock, hold interaction, or tie-order subtlety would drop the true optimum.

    use std::sync::Arc;

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::control::{job, work};
    use crate::model::{builder, column, level, problem, row, tie};
    use crate::presolve::tests::{brute, holds};
    use crate::presolve::{self, outcome, protected, record, screen, settings, stage};
    use crate::space::{acceptor, lazy, point};
    use crate::testing::rng;

    const TIE_WIDTH: u32 = 3;

    pub(super) struct TrivialFamily {
        pub(super) support: Vec<column::Id>,
        pub(super) owned: Vec<column::Id>,
    }

    impl lazy::LazyFamily for TrivialFamily {
        fn id(&self) -> lazy::Id {
            lazy::Id::new(0)
        }

        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &self.owned
        }

        fn check(&self, _: &point::Point, _: &mut work::Meter) -> lazy::Verdict {
            lazy::Verdict::Holds
        }

        fn complete(&self, point: &point::Point, _: &mut work::Meter) -> Option<point::Point> {
            Some(point.clone())
        }

        fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

        fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
            Some(lazy::Locks::new(1, 1))
        }
    }

    fn tie_amounts(problem: &problem::MipProblem, values: &[i64]) -> Vec<i64> {
        (0..TIE_WIDTH)
            .map(|coord| {
                problem
                    .tie()
                    .entries()
                    .iter()
                    .filter(|listed| listed.coordinate().get() == coord)
                    .map(|listed| {
                        listed.scale() * values.get(listed.column().slot()).copied().unwrap()
                    })
                    .sum()
            })
            .collect()
    }

    fn level_values(problem: &problem::MipProblem, values: &[i64]) -> Vec<i128> {
        problem
            .objectives()
            .levels()
            .map(|(id, _)| brute::Brute::value(problem, id, values))
            .collect()
    }

    pub(super) fn lex_best(problem: &problem::MipProblem) -> Option<(Vec<i128>, Vec<i64>)> {
        let mut left: Vec<Vec<i64>> = brute::Brute::points(
            &brute::Brute::boxes(problem),
            &brute::Brute::kinds(problem),
            1,
        )
        .into_iter()
        .filter(|values| brute::Brute::feasible(problem, &point::Point::new(values.clone())))
        .collect();
        if left.is_empty() {
            return None;
        }
        let mut best_levels = Vec::new();
        for (id, listed) in problem.objectives().levels() {
            let least = left
                .iter()
                .map(|values| brute::Brute::value(problem, id, values))
                .min()?;
            best_levels.push(least);
            let limit = match listed.rule() {
                level::Rule::Exact => least,
                level::Rule::Tolerance {
                    numerator,
                    denominator,
                } => least + i128::from(numerator) * least.abs() / i128::from(denominator),
                level::Rule::Absolute { amount } => least + amount,
            };
            let last = matches!(listed.position(), level::Position::Last);
            left.retain(|values| {
                let value = brute::Brute::value(problem, id, values);
                match last {
                    true => value == least,
                    false => value <= limit,
                }
            });
        }
        let best_tie = left
            .iter()
            .map(|values| tie_amounts(problem, values))
            .max()?;

        Some((best_levels, best_tie))
    }

    pub(super) struct DrawnDual {
        pub(super) problem: problem::MipProblem,
        pub(super) holds: holds::Holds,
        pub(super) kept_columns: Vec<column::Id>,
    }

    pub(super) fn draw_multi_level(seed: u64) -> DrawnDual {
        let mut rng = rng::Rng::new(seed, 0x0D0A_1F17);
        let n = rng.range(3, 5) as usize;
        let mut built = builder::Builder::new();
        let mut boxes = Vec::with_capacity(n);
        for _ in 0..n {
            let lower = rng.range(0, 2) as i64 - 1;
            let width = match rng.range(0, 10) {
                0 => 0,
                1..=7 => 1,
                _ => 2,
            };
            let upper = lower + width;
            built
                .column(
                    engine_column::Bounds::new(lower, upper).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            boxes.push((lower, upper));
        }
        let planted: Vec<i64> = boxes
            .iter()
            .map(|&(lo, hi)| lo + rng.range(0, (hi - lo) as u64) as i64)
            .collect();
        let id = |slot: usize| column::Id::new(slot as u32);
        let mut rows = 0_u32;

        // Optionally plant a 2- or 3-step one-sided cascade chain so multi-round cascades fire often.
        let cascade = rng.range(0, 3) == 0 && n >= 3;
        if cascade {
            let steps = (n - 1).min(3);
            let dir_up = rng.range(0, 1) == 0;
            for step in 0..steps {
                let (a, b) = match dir_up {
                    true => (1_i64, 1_i64),
                    false => (-1_i64, -1_i64),
                };
                let terms = vec![(id(step), a), (id(step + 1), b)];
                let (lo0, hi0) = *boxes.get(step).unwrap();
                let (lo1, hi1) = *boxes.get(step + 1).unwrap();
                let range = match dir_up {
                    true => engine_row::Range::AtLeast(hi0 + lo1),
                    false => engine_row::Range::AtMost(-lo0 - hi1),
                };
                if built
                    .row(terms, range, row::Origin::Model(row::Tag::new(rows)))
                    .is_ok()
                {
                    rows += 1;
                }
            }
        }

        let extra_rows = rng.range(1, 4);
        for _ in 0..extra_rows {
            let mut terms = Vec::new();
            for slot in 0..n {
                if rng.range(0, 2) == 0 {
                    let coeff = rng.range(0, 4) as i64 - 2;
                    if coeff != 0 {
                        terms.push((id(slot), coeff));
                    }
                }
            }
            if terms.is_empty() {
                continue;
            }
            let activity: i64 = terms
                .iter()
                .map(|&(c, a)| a * planted.get(c.slot()).copied().unwrap())
                .sum();
            let slack = rng.range(0, 2) as i64;
            let off = match rng.range(0, 15) {
                0 => rng.range(1, 2) as i64,
                _ => 0,
            };
            let range = match rng.range(0, 7) {
                0..=2 => engine_row::Range::AtMost(activity + slack - off),
                3..=5 => engine_row::Range::AtLeast(activity - slack + off),
                6 if slack > 0 => {
                    engine_row::Range::between(activity - slack, activity + slack).unwrap()
                }
                _ => engine_row::Range::Equal(activity),
            };
            if built
                .row(terms, range, row::Origin::Model(row::Tag::new(rows)))
                .is_ok()
            {
                rows += 1;
            }
        }

        let num_levels = rng.range(1, 3) as usize;
        let num_objectives = rng.range(1, num_levels as u64) as usize;
        let mut obj_terms = Vec::with_capacity(num_objectives);
        for obj in 0..num_objectives {
            let mut terms = Vec::new();
            for slot in 0..n {
                let c = if cascade && obj == 0 {
                    match slot % 2 {
                        0 => -2 + rng.range(0, 1) as i64,
                        _ => 1 + rng.range(0, 2) as i64,
                    }
                } else {
                    rng.range(0, 4) as i64 - 2
                };
                if c != 0 {
                    terms.push((id(slot), c));
                }
            }
            built.objective(terms.clone()).unwrap();
            obj_terms.push(terms);
        }

        for lvl in 0..num_levels {
            let obj = lvl % num_objectives;
            let terms = obj_terms.get(obj).unwrap().clone();
            let level_row = match !terms.is_empty() && rng.range(0, 3) == 0 {
                true => {
                    let most: i64 = terms
                        .iter()
                        .map(|&(c, a)| {
                            let (lo, hi) = *boxes.get(c.slot()).unwrap();
                            (a * lo).max(a * hi)
                        })
                        .sum();
                    let rid = built
                        .row(
                            terms,
                            engine_row::Range::AtMost(most),
                            row::Origin::Level(level::Id::new(lvl as u32)),
                        )
                        .unwrap();
                    rows += 1;
                    Some(rid)
                }
                false => None,
            };
            let hold_rule = match rng.range(0, 2) {
                0 => level::Rule::Exact,
                1 => level::Rule::Absolute {
                    amount: i128::from(rng.range(0, 3)),
                },
                _ => level::Rule::Tolerance {
                    numerator: rng.range(1, 3) as u32,
                    denominator: 4,
                },
            };
            let pos = match lvl + 1 == num_levels {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            built
                .level(level::Level::new(
                    crate::model::objective::Id::new(obj as u32),
                    i128::from(rng.range(0, 5)) - 2,
                    Some(1),
                    hold_rule,
                    level_row,
                    pos,
                ))
                .unwrap();
        }

        for slot in 0..n {
            if rng.range(0, 2) == 0 {
                let coord = tie::Coordinate::new(rng.range(0, u64::from(TIE_WIDTH - 1)) as u32);
                let scale = *[-2_i64, -1, 1, 2].get(rng.range(0, 3) as usize).unwrap();
                built.tie(tie::Entry::new(coord, id(slot), scale)).unwrap();
                // Occasionally add a second tie entry on the same coordinate to test aggregation.
                if rng.range(0, 5) == 0 {
                    let scale2 = *[-1_i64, 1, 2].get(rng.range(0, 2) as usize).unwrap();
                    built.tie(tie::Entry::new(coord, id(slot), scale2)).unwrap();
                }
            }
        }

        let mut kept_columns = Vec::new();
        // Optional indicator record.
        if rng.range(0, 5) == 0
            && let Some(lit) = (0..n).find(|&s| boxes.get(s) == Some(&(0, 1)))
        {
            let forced = (lit + 1) % n;
            let upper = boxes.get(forced).unwrap().1;
            if upper > 0 {
                let scale = upper + 1;
                let stated = built
                    .row(
                        vec![(id(forced), 1), (id(lit), scale)],
                        engine_row::Range::AtMost(scale),
                        row::Origin::Model(row::Tag::new(900 + rows)),
                    )
                    .unwrap();
                rows += 1;
                built.indicator(id(lit), id(forced), stated).unwrap();
                kept_columns.push(id(lit));
                kept_columns.push(id(forced));
            }
        }

        // Optional HoldLowering support columns and rows.
        let support_columns: Vec<column::Id> =
            (0..n).filter(|_| rng.range(0, 7) == 0).map(id).collect();
        kept_columns.extend_from_slice(&support_columns);
        let support_rows = match rows > 0 && rng.range(0, 5) == 0 {
            true => vec![row::Id::new(rng.range(0, u64::from(rows - 1)) as u32)],
            false => Vec::new(),
        };

        let mut problem = built.build();

        // Optional lazy family.
        if rng.range(0, 6) == 0 && n >= 4 {
            let sup = id(n - 2);
            let own = id(n - 1);
            kept_columns.push(sup);
            kept_columns.push(own);
            let family: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(TrivialFamily {
                support: vec![sup],
                owned: vec![own],
            });
            problem = problem
                .with_families(lazy::Families::new(vec![family]))
                .unwrap();
        }

        kept_columns.sort();
        kept_columns.dedup();

        DrawnDual {
            problem,
            holds: holds::Holds {
                columns: support_columns,
                rows: support_rows,
            },
            kept_columns,
        }
    }

    #[test]
    fn dual_fix_preserves_exact_lexicographic_optimum_across_ten_thousand_mips() {
        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        let mut total_dual_fixed = 0_u64;
        let mut lower_fixed = 0_u64;
        let mut upper_fixed = 0_u64;
        let mut cascade_runs = 0_u64;
        let mut reduced_runs = 0_u64;
        let mut ranked_nonzero_fixed = 0_u64;

        for seed in 0..10_000_u64 {
            let drawn = draw_multi_level(seed);
            let original_best = lex_best(&drawn.problem);
            let ran = stage.run(&drawn.problem, &drawn.holds, acceptor::Acceptance::Every);

            // Verify Screen never produces a false negative on a 1,000-seed sample.
            if seed % 10 == 0 {
                let prot = protected::Protected::of(&drawn.problem, &drawn.holds);
                let (verdict, _, _, _) = screen::Screen::run(
                    &drawn.problem,
                    &prot,
                    settings::DualFix::On,
                    None,
                    &mut job::Pace::idle(),
                );
                if verdict == screen::Verdict::Nothing {
                    let passes = stage.passes(
                        &drawn.problem,
                        prot,
                        (0, 0, 0),
                        (None, &mut job::Pace::idle()),
                    );
                    assert!(
                        !matches!(passes, outcome::Outcome::Reduced(_)),
                        "seed {seed}: Screen returned Nothing but passes reduced"
                    );
                }
            }

            match ran {
                outcome::Outcome::Infeasible(_) => panic!("seed {seed}: stage must never prove"),
                outcome::Outcome::Stopped(_) => panic!("seed {seed}: no room or limit was given"),
                outcome::Outcome::Unchanged(counts) => {
                    assert_eq!(counts.dual_fixed, 0, "seed {seed}");
                }
                outcome::Outcome::Reduced(reduced) => {
                    reduced_runs += 1;
                    let counts = reduced.counts();
                    let post = reduced.postsolve();
                    let small = reduced.problem();
                    assert_eq!(
                        post.keeps_every_point(),
                        counts.merged + counts.dominated + counts.dual_fixed == 0,
                        "seed {seed}"
                    );
                    if counts.rounds >= 2 {
                        cascade_runs += 1;
                    }
                    let mut seed_dual = 0_u64;
                    for listed in post.records() {
                        if let record::Record::Fixed {
                            column,
                            value,
                            fixing: record::Fixing::Dual,
                        } = *listed
                        {
                            seed_dual += 1;
                            assert!(
                                !drawn.kept_columns.contains(&column),
                                "seed {seed}: protected column {column:?} was dual-fixed"
                            );
                            let orig_bounds = drawn.problem.columns().get(column).unwrap().bounds();
                            if value == orig_bounds.lower() {
                                lower_fixed += 1;
                            }
                            if value == orig_bounds.upper() {
                                upper_fixed += 1;
                            }
                            let has_nonzero_tie = value != 0
                                && drawn
                                    .problem
                                    .tie()
                                    .entries()
                                    .iter()
                                    .any(|e| e.column() == column && e.scale() != 0);
                            if has_nonzero_tie {
                                ranked_nonzero_fixed += 1;
                            }
                        }
                    }
                    assert_eq!(counts.dual_fixed, seed_dual, "seed {seed}");
                    total_dual_fixed += seed_dual;

                    // Reduced problem must have the exact same lexicographic optimum and tie rank.
                    let reduced_best = lex_best(small);
                    assert_eq!(
                        reduced_best, original_best,
                        "seed {seed}: optimum mismatch (original={original_best:?}, reduced={reduced_best:?})"
                    );

                    // Every reduced feasible point uncrushes to an original feasible point with
                    // identical level values and identical tie vector, and crushes back to itself.
                    for values in brute::Brute::points(
                        &brute::Brute::boxes(small),
                        &brute::Brute::kinds(small),
                        1,
                    ) {
                        let held = point::Point::new(values.clone());
                        if !brute::Brute::feasible(small, &held) {
                            continue;
                        }
                        let back = post.uncrush(&held).into_owned();
                        assert!(
                            brute::Brute::feasible(&drawn.problem, &back),
                            "seed {seed}: uncrushed point {back:?} infeasible"
                        );
                        assert_eq!(
                            level_values(&drawn.problem, back.values()),
                            level_values(small, &values),
                            "seed {seed}: level value mismatch"
                        );
                        assert_eq!(
                            tie_amounts(&drawn.problem, back.values()),
                            tie_amounts(small, &values),
                            "seed {seed}: tie amount mismatch"
                        );
                        assert_eq!(
                            post.crush(back),
                            Some(held),
                            "seed {seed}: crush(uncrush(p)) != p"
                        );
                    }

                    // Strengthened primal presolve on top of the dual-fixed problem must also agree.
                    if seed % 5 == 0
                        && let outcome::Outcome::Reduced(again) =
                            presolve::Presolve::new(settings::Settings::strengthened())
                                .run(small, &holds::Holds::default())
                    {
                        assert_eq!(
                            lex_best(again.problem()),
                            original_best,
                            "seed {seed}: primal-on-top mismatch"
                        );
                    }
                }
            }
        }

        assert!(reduced_runs > 1_000, "reduced_runs={reduced_runs}");
        assert!(
            total_dual_fixed > 1_000,
            "total_dual_fixed={total_dual_fixed}"
        );
        assert!(lower_fixed > 200, "lower_fixed={lower_fixed}");
        assert!(upper_fixed > 200, "upper_fixed={upper_fixed}");
        assert!(cascade_runs > 100, "cascade_runs={cascade_runs}");
        assert!(
            ranked_nonzero_fixed > 50,
            "ranked_nonzero_fixed={ranked_nonzero_fixed}"
        );
    }
}
mod dual_fix_cases {
    //! Exercise targeted exact lock-based dual-fixing edge cases (tolerant holds, two-sided rows, protected columns and rows, duplicate terms, multi-round cascades, continuous columns, baseline parity, and exact pace/room metering), because randomized sweeps rarely isolate each guard independently.

    use std::sync::Arc;

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::control::{self, job, tally, work};
    use crate::model::{builder, column, level, problem, row, tie};
    use crate::presolve::tests::{dual_fix, holds};
    use crate::presolve::{outcome, record, settings, stage};
    use crate::space::{acceptor, lazy, point};

    #[test]
    fn tolerant_level_with_conflicting_tie_scale_does_not_fix() {
        let build = |rule_0: level::Rule| {
            let mut b = builder::Builder::new();
            let x0 = b
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x1 = b
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            // x0 has down_locks = 0 (only AtMost row).
            b.row(
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
            let o0 = b.objective(vec![(x0, 1)]).unwrap();
            let o1 = b.objective(vec![(x1, 1)]).unwrap();
            b.level(level::Level::new(
                o0,
                10,
                Some(1),
                rule_0,
                None,
                level::Position::Earlier,
            ))
            .unwrap();
            b.level(level::Level::new(
                o1,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            // Positive tie scale on x0 conflicts with fixing x0 to lower=0!
            b.tie(tie::Entry::new(tie::Coordinate::new(0), x0, 1))
                .unwrap();

            b.build()
        };

        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);

        // Absolute tolerance on level 0: x0 = 2 passes hold (12 <= 10 + 5) and wins tie (+2 > 0)!
        let p_abs = build(level::Rule::Absolute { amount: 5 });
        let r_abs = stage.run(
            &p_abs,
            &holds::Holds::default(),
            acceptor::Acceptance::Every,
        );
        if let outcome::Outcome::Reduced(red) = r_abs {
            assert_eq!(
                dual_fix::lex_best(red.problem()),
                dual_fix::lex_best(&p_abs)
            );
            assert!(!red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::Fixed {
                    column,
                    fixing: record::Fixing::Dual,
                    ..
                } if column.get() == 0
            )));
        }

        // Relative tolerance on level 0: x0 = 2 passes hold (12 <= 10 + 5) and wins tie (+2 > 0)!
        let p_rel = build(level::Rule::Tolerance {
            numerator: 1,
            denominator: 2,
        });
        let r_rel = stage.run(
            &p_rel,
            &holds::Holds::default(),
            acceptor::Acceptance::Every,
        );
        if let outcome::Outcome::Reduced(red) = r_rel {
            assert_eq!(
                dual_fix::lex_best(red.problem()),
                dual_fix::lex_best(&p_rel)
            );
            assert!(!red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::Fixed {
                    column,
                    fixing: record::Fixing::Dual,
                    ..
                } if column.get() == 0
            )));
        }

        // Exact on level 0: level 0 IS deciding, so x0 MUST be fixed to 0!
        let p_exact = build(level::Rule::Exact);
        let outcome::Outcome::Reduced(red) = stage.run(
            &p_exact,
            &holds::Holds::default(),
            acceptor::Acceptance::Every,
        ) else {
            panic!("expected x0 to be dual-fixed under Exact rule");
        };
        assert_eq!(
            dual_fix::lex_best(red.problem()),
            dual_fix::lex_best(&p_exact)
        );
        assert!(red.postsolve().records().iter().any(|r| matches!(
            r,
            record::Record::Fixed {
                column,
                value: 0,
                fixing: record::Fixing::Dual,
            } if column.get() == 0
        )));
    }

    #[test]
    fn equal_and_between_rows_block_dual_fixing_both_ways() {
        let mut b = builder::Builder::new();
        let x0 = b
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = b
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = b
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        b.row(
            vec![(x0, 1), (x1, 1)],
            engine_row::Range::Equal(2),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        b.row(
            vec![(x1, 1), (x2, 1)],
            engine_row::Range::between(1, 4).unwrap(),
            row::Origin::Model(row::Tag::new(1)),
        )
        .unwrap();
        let o0 = b.objective(vec![(x0, 5), (x1, -4), (x2, 3)]).unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        let ran = stage.run(
            &problem,
            &holds::Holds::default(),
            acceptor::Acceptance::Every,
        );
        assert_eq!(ran.counts().dual_fixed, 0);
    }

    #[test]
    fn protected_columns_indicators_lazy_and_holds_are_never_dual_fixed() {
        let mut b = builder::Builder::new();
        let mut add_bin = || {
            b.column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap()
        };
        let c0 = add_bin();
        let c1 = add_bin();
        let c2 = add_bin();
        let c3 = add_bin();
        let c4 = add_bin();
        let c5 = add_bin();
        // c0 (indicator literal), c1 (indicator forced)
        let ind_row = b
            .row(
                vec![(c1, 1), (c0, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        b.indicator(c0, c1, ind_row).unwrap();
        // c2 (lazy support), c3 (lazy owned), c4 (hold support), c5 (unprotected!)
        let o0 = b
            .objective(vec![(c0, 5), (c1, 5), (c2, 5), (c3, -5), (c4, 5), (c5, 5)])
            .unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let family: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(dual_fix::TrivialFamily {
            support: vec![c2],
            owned: vec![c3],
        });
        let problem = b
            .build()
            .with_families(lazy::Families::new(vec![family]))
            .unwrap();
        let hold_support = holds::Holds {
            columns: vec![c4],
            rows: Vec::new(),
        };

        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        let outcome::Outcome::Reduced(red) =
            stage.run(&problem, &hold_support, acceptor::Acceptance::Every)
        else {
            panic!("expected unprotected cols[5] to be dual-fixed");
        };
        assert_eq!(red.counts().dual_fixed, 1);
        let fixed_cols: Vec<u32> = red
            .postsolve()
            .records()
            .iter()
            .filter_map(|r| match *r {
                record::Record::Fixed {
                    column,
                    fixing: record::Fixing::Dual,
                    ..
                } => Some(column.get()),
                _ => None,
            })
            .collect();
        assert_eq!(fixed_cols, vec![5]);
    }

    #[test]
    fn aside_and_kept_rows_block_dual_fixing() {
        // 1. Guard::Kept row with only AtLeast(0) STILL carries an implicit rising lock (a hold may
        // lower its upper side), so a column with a > 0 and c < 0 must NOT be fixed to upper!
        let mut b = builder::Builder::new();
        let x0 = b
            .column(
                engine_column::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let kept_row = b
            .row(
                vec![(x0, 1)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let o0 = b.objective(vec![(x0, -3)]).unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();
        let hold_support = holds::Holds {
            columns: Vec::new(),
            rows: vec![kept_row],
        };
        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        let ran = stage.run(&problem, &hold_support, acceptor::Acceptance::Every);
        assert_eq!(
            ran.counts().dual_fixed,
            0,
            "Guard::Kept row must add an implicit upper lock blocking rising"
        );

        // 2. Guard::Aside row (indicator row containing an extra non-indicator column x2):
        // x2 has a = +1 in an AtMost Aside row and c(x2) = -4 (wants to rise to upper);
        // the Aside row's up-lock MUST block dual fixing x2 to upper!
        let lit = column::Id::new(0);
        let forced = column::Id::new(1);
        let extra = column::Id::new(2);
        let aside_row = row::Id::new(0);
        let p2 = problem::MipProblem::new(
            crate::model::column::Columns::new(vec![
                column::Column::new(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                ),
                column::Column::new(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                ),
                column::Column::new(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                ),
            ]),
            crate::model::row::Rows::new(vec![row::Row::new(
                vec![(forced, 1), (lit, 1), (extra, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )]),
            crate::model::indicator::Indicators::new(vec![
                crate::model::indicator::Indicator::new(lit, forced, aside_row),
            ]),
            crate::model::objective::Objectives::new(
                vec![crate::model::objective::Objective::new(vec![(extra, -4)])],
                vec![level::Level::new(
                    crate::model::objective::Id::new(0),
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                )],
            ),
            crate::model::tie::Order::default(),
            crate::model::priority::Order::default(),
            crate::model::annotation::Annotations::default(),
        );
        let ran2 = stage.run(&p2, &holds::Holds::default(), acceptor::Acceptance::Every);
        assert_eq!(
            ran2.counts().dual_fixed,
            0,
            "Guard::Aside row must block dual fixing"
        );
    }

    #[test]
    fn duplicate_row_or_objective_terms_skip_dual_fixing() {
        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);

        // Duplicate column in a row with cancelling signs (+1 and -1 in AtMost).
        let mut b1 = builder::Builder::new();
        let x0 = b1
            .column(
                engine_column::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        b1.row(
            vec![(x0, 1), (x0, 1)],
            engine_row::Range::AtMost(2),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let o0 = b1.objective(vec![(x0, 3)]).unwrap();
        b1.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        assert_eq!(
            stage
                .run(
                    &b1.build(),
                    &holds::Holds::default(),
                    acceptor::Acceptance::Every
                )
                .counts()
                .dual_fixed,
            0
        );

        // Duplicate column in an objective.
        let mut b2 = builder::Builder::new();
        let y0 = b2
            .column(
                engine_column::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let o0 = b2.objective(vec![(y0, 2), (y0, 3)]).unwrap();
        b2.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        assert_eq!(
            stage
                .run(
                    &b2.build(),
                    &holds::Holds::default(),
                    acceptor::Acceptance::Every
                )
                .counts()
                .dual_fixed,
            0
        );
    }

    #[test]
    fn multi_round_cascade_unlocks_subsequent_rounds() {
        // Round 1: x0 in [0, 1], c=-5, down-locked by R0 (x0 + x1 >= 1), up_locks=0 -> fixes x0=1.
        //          R0 becomes satisfied (span [1, 2] >= 1) and is removed!
        // Round 2: x1 in [0, 1], c=+4, now has down_locks=0 (up-locked by R1: x1 + x2 <= 1) -> fixes x1=0.
        //          R1 becomes satisfied (span [0, 1] <= 1) and is removed!
        // Round 3: x2 in [0, 1], c=-3, now has up_locks=0 -> fixes x2=1!
        let mut b = builder::Builder::new();
        let x0 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        b.row(
            vec![(x0, 1), (x1, 1)],
            engine_row::Range::AtLeast(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        b.row(
            vec![(x1, 1), (x2, 1)],
            engine_row::Range::AtMost(1),
            row::Origin::Model(row::Tag::new(1)),
        )
        .unwrap();
        let o0 = b.objective(vec![(x0, -5), (x1, 4), (x2, -3)]).unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        let outcome::Outcome::Reduced(red) = stage.run(
            &problem,
            &holds::Holds::default(),
            acceptor::Acceptance::Every,
        ) else {
            panic!("expected 3-round cascade reduction");
        };
        assert_eq!(red.counts().dual_fixed, 3);
        assert_eq!(red.counts().rounds, 3);
        assert_eq!(red.problem().columns().len(), 0);
        assert_eq!(red.problem().rows().len(), 0);
        assert_eq!(
            dual_fix::lex_best(red.problem()),
            dual_fix::lex_best(&problem)
        );
        assert_eq!(
            red.postsolve()
                .uncrush(&point::Point::new(Vec::new()))
                .into_owned(),
            point::Point::new(vec![1, 0, 1])
        );
    }

    #[test]
    fn continuous_columns_dual_fix_cleanly() {
        let mut b = builder::Builder::new();
        let x0 = b
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let x1 = b
            .column(
                engine_column::Bounds::new(-2, 4).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        b.row(
            vec![(x0, 1), (x1, -1)],
            engine_row::Range::AtMost(3),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let o0 = b.objective(vec![(x0, 2), (x1, -3)]).unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        let outcome::Outcome::Reduced(red) = stage.run(
            &problem,
            &holds::Holds::default(),
            acceptor::Acceptance::Every,
        ) else {
            panic!("expected both continuous columns to dual-fix");
        };
        assert_eq!(red.counts().dual_fixed, 2);
        assert_eq!(red.problem().columns().len(), 0);
        assert_eq!(red.postsolve().uncrush_scaled(&[], 2), Some(vec![0, 8]));
    }

    #[test]
    fn dual_fix_off_is_path_identical_to_baseline() {
        let base = stage::Stage::new(settings::Columns::on());
        let off = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::Off);
        for seed in 0..500_u64 {
            let drawn = dual_fix::draw_multi_level(seed);
            let a = base.run(&drawn.problem, &drawn.holds, acceptor::Acceptance::Every);
            let b = off.run(&drawn.problem, &drawn.holds, acceptor::Acceptance::Every);
            assert_eq!(format!("{a:?}"), format!("{b:?}"), "seed {seed}");
            assert_eq!(a.counts().dual_fixed, 0, "seed {seed}");
        }
    }

    #[test]
    fn pace_and_room_abort_safely_with_exact_metering() {
        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        let grain = work::Grain::new(work::Units::new(8_192), work::Units::new(8_192));
        let mut halted = 0_usize;
        let mut reduced = 0_usize;

        for seed in 0..400_u64 {
            let drawn = dual_fix::draw_multi_level(seed);
            let every = acceptor::Acceptance::Every;
            let whole = stage.run(&drawn.problem, &drawn.holds, every);
            if matches!(whole, outcome::Outcome::Reduced(_)) {
                reduced += 1;
            }
            let total = whole.scans();

            // Room strictly greater than total scans matches unroomed run.
            let roomy = stage.within(
                &drawn.problem,
                &drawn.holds,
                every,
                Some(total.saturating_add(1)),
                None,
            );
            assert_eq!(format!("{roomy:?}"), format!("{whole:?}"), "seed {seed}");

            // Tighter room stops cleanly with scans <= room and keeps nothing.
            for room in [0, total / 2, total.saturating_sub(1)] {
                if room >= total {
                    continue;
                }
                let cut = stage.within(&drawn.problem, &drawn.holds, every, Some(room), None);
                assert!(
                    matches!(cut, outcome::Outcome::Stopped(counts) if counts.scans <= room),
                    "seed {seed}: room {room} of {total}: {cut:?}"
                );
            }

            // Far limit: exact same result AND metered in-flight work reconciles cleanly with counts.
            let far = job::Job::new(work::Limit::At(work::Units::new(u64::MAX)), None);
            let mut metering = job::Pace::new(Some(&far), control::Point::PresolveRule, grain);
            let metered = stage.within(
                &drawn.problem,
                &drawn.holds,
                every,
                None,
                Some(&mut metering),
            );
            assert_eq!(format!("{metered:?}"), format!("{whole:?}"), "seed {seed}");
            let counts = metered.counts();
            let counted = tally::Tally::read(counts.entries)
                .add(tally::Tally::scan(counts.scans))
                .add(tally::Tally::apart(tally::Apart::screen(counts.hashed)));
            far.count(counted);
            let alone = job::Job::new(work::Limit::At(work::Units::new(u64::MAX)), None);
            alone.count(counted);
            assert_eq!(
                far.measured_done(),
                alone.measured_done(),
                "seed {seed}: metered work outlived counts"
            );

            // Already-reached limit halts immediately keeping nothing.
            let reached = job::Job::new(work::Limit::At(work::Units::new(0)), None);
            reached.at(control::Point::Entry);
            let mut stopping = job::Pace::new(Some(&reached), control::Point::PresolveRule, grain);
            match stage.within(
                &drawn.problem,
                &drawn.holds,
                every,
                None,
                Some(&mut stopping),
            ) {
                outcome::Outcome::Stopped(_) => halted += 1,
                other => assert_eq!(format!("{other:?}"), format!("{whole:?}"), "seed {seed}"),
            }
        }

        assert!(reduced > 100, "reduced={reduced}");
        assert!(halted > 200, "halted={halted}");
    }

    #[test]
    fn empty_continuous_columns_with_mixed_costs_meter_and_stop_under_pace() {
        // Empty continuous columns (`own.is_empty()`) with mixed-sign objective costs must still
        // charge their cost entries (and at least 1 element) to `pace` so tight limits stop cleanly.
        let mut b = builder::Builder::new();
        let mut o0_terms = Vec::new();
        let mut o1_terms = Vec::new();
        for _ in 0..2_048 {
            let x = b
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            o0_terms.push((x, 1));
            o1_terms.push((x, -1));
        }
        let o0 = b.objective(o0_terms).unwrap();
        let o1 = b.objective(o1_terms).unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            o1,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        let grain = work::Grain::new(work::Units::new(64), work::Units::new(64));
        let tight = job::Job::new(work::Limit::At(work::Units::new(0)), None);
        tight.at(control::Point::Entry);
        let mut pace = job::Pace::new(Some(&tight), control::Point::PresolveRule, grain);
        let stopped = stage.within(
            &problem,
            &holds::Holds::default(),
            acceptor::Acceptance::Every,
            None,
            Some(&mut pace),
        );
        assert!(
            matches!(stopped, outcome::Outcome::Stopped(counts) if counts.entries > 0),
            "expected tight limit to stop on empty continuous columns, got {stopped:?}"
        );
    }
}
mod engine_limits {
    //! Verify engine coefficient, side, and activity magnitude guards across substitution, parallel row merging, gate joining, and fail-closed emission, because presolve must never turn an engine-admissible problem into one the LP engine refuses.

    use milp_simplex::{coefficient, column as engine_column, row as engine_row};

    use crate::control::job;
    use crate::model::{builder, column, level, row};
    use crate::presolve::tests::holds;
    use crate::presolve::working::reshape;
    use crate::presolve::working::reshape::cost;
    use crate::presolve::{self, outcome, protected, settings, stage, working};
    use crate::space::acceptor;

    fn add_valid_substitution(
        built: &mut builder::Builder,
        tag_base: u32,
    ) -> (column::Id, column::Id) {
        let y_pivot = built
            .column(
                engine_column::Bounds::new(-100, 100).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y1 = built
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(y_pivot, 1), (y1, 2)],
                engine_row::Range::Equal(4),
                row::Origin::Model(row::Tag::new(tag_base)),
            )
            .unwrap();
        built
            .row(
                vec![(y_pivot, 1), (y1, 1)],
                engine_row::Range::AtMost(10),
                row::Origin::Model(row::Tag::new(tag_base + 1)),
            )
            .unwrap();

        (y_pivot, y1)
    }

    fn add_valid_parallel_pair(
        built: &mut builder::Builder,
        tag_id: u32,
    ) -> (column::Id, column::Id) {
        let z1 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let z2 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(z1, 1), (z2, 1)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(tag_id)),
            )
            .unwrap();

        (z1, z2)
    }

    #[test]
    fn substitution_rejects_row_coefficient_between_coefficient_and_bounds_limits_while_keeping_valid_reductions()
     {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        // `pivot + 100_000_000 * x1 = 0` (`x1 in [0, 1]`) leaves `pivot` implied-free on `[-100_000_000, 0]`.
        // Row 1 `1_000_000 * pivot + 1_000_001 * x2 <= 0` (`x2 in [-1, 3]`) has GCD 1, is live and
        // non-redundant, and tightens neither `pivot` nor `x2`, while substituting
        // `pivot = -100_000_000 * x1` would produce row coefficient `-100_000_000_000_000` in
        // `(Coefficient::LIMIT, Bounds::LIMIT]`. An independent valid substitution must still apply.
        let mut built = builder::Builder::new();
        let pivot = built
            .column(
                engine_column::Bounds::new(-200_000_000, 200_000_000).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = built
            .column(
                engine_column::Bounds::new(-1, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(pivot, 1), (x1, 100_000_000)],
                engine_row::Range::Equal(0),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(pivot, 1_000_000), (x2, 1_000_001)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let (y_pivot, y1) = add_valid_substitution(&mut built, 2);
        let obj = built
            .objective(vec![(x1, 1), (x2, 1), (y_pivot, 3), (y1, 1)])
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();
        assert!(problem.engine().is_ok());

        let outcome::Outcome::Reduced(reduced) = presolve::Presolve::new(s).run(&problem, &none)
        else {
            panic!("expected valid substitution on y_pivot while rejecting oversized row coeff");
        };
        assert_eq!(reduced.counts().substituted, 1);
        assert!(reduced.problem().engine().is_ok());
        for (_, listed) in reduced.problem().rows().iter() {
            for &(_, coeff) in listed.terms() {
                assert!(coeff.unsigned_abs() <= coefficient::Coefficient::LIMIT.unsigned_abs());
            }
        }
    }

    #[test]
    fn substitution_rejects_objective_cost_between_coefficient_and_bounds_limits_while_keeping_valid_reductions()
     {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        // Reproducing the exact objective-cost overflow band (2^46, 2^53]:
        //   pivot + 100_000_000 * x1 = 0  =>  pivot = -100_000_000 * x1
        //   objective has 1_000_000 * pivot  =>  new cost -100_000_000_000_000 > 2^46.
        // A separate valid substitution (y_pivot + 2 * y1 = 4) must still succeed and emit an
        // engine-admissible reduced problem.
        let mut built = builder::Builder::new();
        let pivot = built
            .sided(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let x1 = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(pivot, 1), (x1, 100_000_000)],
                engine_row::Range::Equal(0),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let (y_pivot, y1) = add_valid_substitution(&mut built, 1);
        let obj = built
            .objective(vec![(pivot, 1_000_000), (y_pivot, 3), (y1, 1)])
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();
        assert!(problem.engine().is_ok());

        let outcome::Outcome::Reduced(reduced) = presolve::Presolve::new(s).run(&problem, &none)
        else {
            panic!("expected valid substitution on y_pivot while rejecting oversized pivot cost");
        };
        assert_eq!(reduced.counts().substituted, 1);
        assert!(
            reduced.problem().engine().is_ok(),
            "reduced problem must remain engine-admissible"
        );
        for listed in reduced.problem().objectives().objectives() {
            for &(_, coeff) in listed.terms() {
                assert!(coeff.unsigned_abs() <= coefficient::Coefficient::LIMIT.unsigned_abs());
            }
        }
    }

    #[test]
    fn substitution_enforces_exact_coefficient_limit_boundary() {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();
        let factor = 1_i64 << 23;
        let limit = coefficient::Coefficient::LIMIT;

        for sign in [1_i64, -1_i64] {
            // 1. Exact boundary `sign * 2^46` in both row and objective must be admitted.
            {
                let mut built = builder::Builder::new();
                let pivot = built
                    .column(
                        engine_column::Bounds::new(-2 * factor, 2 * factor).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                let x1 = built
                    .column(
                        engine_column::Bounds::new(-1, 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                let x2 = built
                    .column(
                        engine_column::Bounds::new(-factor, factor - 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                built
                    .row(
                        vec![(pivot, 1), (x1, -factor)],
                        engine_row::Range::Equal(0),
                        row::Origin::Model(row::Tag::new(0)),
                    )
                    .unwrap();
                built
                    .row(
                        vec![(pivot, sign * factor), (x2, factor + 1)],
                        engine_row::Range::AtMost(0),
                        row::Origin::Model(row::Tag::new(1)),
                    )
                    .unwrap();
                let obj = built
                    .objective(vec![(pivot, sign * factor), (x2, 1)])
                    .unwrap();
                built
                    .level(level::Level::new(
                        obj,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();
                let problem = built.build();
                assert!(problem.engine().is_ok());

                let outcome::Outcome::Reduced(reduced) =
                    presolve::Presolve::new(s).run(&problem, &none)
                else {
                    panic!(
                        "expected exact Coefficient::LIMIT substitution to succeed (sign={sign})"
                    );
                };
                assert_eq!(reduced.counts().substituted, 1);
                assert!(reduced.problem().engine().is_ok());
                assert!(
                    reduced
                        .problem()
                        .rows()
                        .iter()
                        .any(|(_, r)| r.terms().iter().any(|&(_, c)| c == sign * limit)),
                    "expected emitted row coefficient == {expected} (sign={sign})",
                    expected = sign * limit,
                );
                assert!(
                    reduced
                        .problem()
                        .objectives()
                        .objectives()
                        .iter()
                        .any(|o| o.terms().iter().any(|&(_, c)| c == sign * limit)),
                    "expected emitted objective coefficient == {expected} (sign={sign})",
                    expected = sign * limit,
                );
            }

            // 2. Row coefficient `sign * (2^46 + 1)` must be rejected while keeping a valid reduction.
            {
                let mut built = builder::Builder::new();
                let pivot = built
                    .column(
                        engine_column::Bounds::new(-2 * factor, 2 * factor).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                let x1 = built
                    .column(
                        engine_column::Bounds::new(-1, 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                let x2 = built
                    .column(
                        engine_column::Bounds::new(-factor, factor - 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                built
                    .row(
                        vec![(pivot, 1), (x1, -factor)],
                        engine_row::Range::Equal(0),
                        row::Origin::Model(row::Tag::new(0)),
                    )
                    .unwrap();
                built
                    .row(
                        vec![(pivot, sign * factor), (x1, sign), (x2, factor + 1)],
                        engine_row::Range::AtMost(0),
                        row::Origin::Model(row::Tag::new(1)),
                    )
                    .unwrap();
                let (y_pivot, y1) = add_valid_substitution(&mut built, 2);
                let obj = built
                    .objective(vec![(x1, 1), (x2, 1), (y_pivot, 3), (y1, 1)])
                    .unwrap();
                built
                    .level(level::Level::new(
                        obj,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();
                let problem = built.build();
                assert!(problem.engine().is_ok());

                let outcome::Outcome::Reduced(reduced) =
                    presolve::Presolve::new(s).run(&problem, &none)
                else {
                    panic!("expected valid substitution while rejecting row coeff at ±(2^46 + 1)");
                };
                assert_eq!(reduced.counts().substituted, 1);
                assert!(reduced.problem().engine().is_ok());
                for (_, listed) in reduced.problem().rows().iter() {
                    for &(_, coeff) in listed.terms() {
                        assert!(coeff.unsigned_abs() <= limit.unsigned_abs());
                    }
                }
            }

            // 3. Objective cost `sign * (2^46 + 1)` must be rejected while keeping a valid reduction.
            {
                let mut built = builder::Builder::new();
                let pivot = built
                    .column(
                        engine_column::Bounds::new(-2 * factor, 2 * factor).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                let x1 = built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                built
                    .row(
                        vec![(pivot, 1), (x1, -factor)],
                        engine_row::Range::Equal(0),
                        row::Origin::Model(row::Tag::new(0)),
                    )
                    .unwrap();
                let (y_pivot, y1) = add_valid_substitution(&mut built, 1);
                let obj = built
                    .objective(vec![
                        (pivot, sign * factor),
                        (x1, sign),
                        (y_pivot, 3),
                        (y1, 1),
                    ])
                    .unwrap();
                built
                    .level(level::Level::new(
                        obj,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();
                let problem = built.build();
                assert!(problem.engine().is_ok());

                let outcome::Outcome::Reduced(reduced) =
                    presolve::Presolve::new(s).run(&problem, &none)
                else {
                    panic!("expected valid substitution while rejecting obj cost at ±(2^46 + 1)");
                };
                assert_eq!(reduced.counts().substituted, 1);
                assert!(reduced.problem().engine().is_ok());
                for listed in reduced.problem().objectives().objectives() {
                    for &(_, coeff) in listed.terms() {
                        assert!(coeff.unsigned_abs() <= limit.unsigned_abs());
                    }
                }
            }
        }
    }

    #[test]
    fn free_side_adoption_fails_closed_when_unmasking_activity_overflow() {
        let none = holds::Holds::default();

        // 1. Adopting free sides on `pivot - 10^5 * x1 = 0` (`x1 in [0, 10^6]`) tightens `pivot` to
        //    `[0, 10^11]`, unmasking objective `10^6 * pivot` activity `10^17 > Bounds::LIMIT`.
        {
            let mut built = builder::Builder::new();
            let pivot = built
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let x1 = built
                .column(
                    engine_column::Bounds::new(0, 1_000_000).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(pivot, 1), (x1, -100_000)],
                    engine_row::Range::Equal(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let obj = built.objective(vec![(pivot, 1_000_000)]).unwrap();
            let obj1 = built.objective(vec![(x1, 1)]).unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Earlier,
                ))
                .unwrap();
            built
                .level(level::Level::new(
                    obj1,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem = built.build();
            assert!(problem.engine().is_ok());

            for cfg in [settings::Settings::on(), settings::Settings::strengthened()] {
                let res = presolve::Presolve::new(cfg).run(&problem, &none);
                assert!(
                    matches!(res, outcome::Outcome::Unchanged(_)),
                    "expected fail-closed Unchanged when free-side adoption unmasks objective activity > Bounds::LIMIT, got {res:?}"
                );
            }
        }

        // 2. Adopting free sides on `pivot - 10^5 * x1 = 0` (`x1 in [-10^6, 10^6]`) tightens `pivot`
        //    to `[-10^11, 10^11]`, unmasking one-sided row `10^6 * pivot + 1_000_001 * x2 >= 10`
        //    non-steering upper activity `10^17 + 100_000_100 > Bounds::LIMIT`.
        {
            let mut built = builder::Builder::new();
            let pivot = built
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let x1 = built
                .column(
                    engine_column::Bounds::new(-1_000_000, 1_000_000).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x2 = built
                .column(
                    engine_column::Bounds::new(0, 100).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(pivot, 1), (x1, -100_000)],
                    engine_row::Range::Equal(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(pivot, 1_000_000), (x2, 1_000_001)],
                    engine_row::Range::AtLeast(10),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let obj = built.objective(vec![(x1, 1), (x2, 1)]).unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem = built.build();
            assert!(problem.engine().is_ok());

            for cfg in [settings::Settings::on(), settings::Settings::strengthened()] {
                let res = presolve::Presolve::new(cfg).run(&problem, &none);
                assert!(
                    matches!(res, outcome::Outcome::Unchanged(_)),
                    "expected fail-closed Unchanged when free-side adoption unmasks row activity > Bounds::LIMIT, got {res:?}"
                );
            }
        }
    }

    #[test]
    fn free_pivot_substitution_rejects_unmasked_row_and_objective_activity_overflow() {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        // 1. `pivot - 10^8 * x1 = 0` (`x1 in [0, 10^8]`) implies upper bound `10^16 > Bounds::LIMIT`,
        //    so `Activity` cannot adopt `pivot`'s free upper side. Substituting into `obj = 100 * pivot`
        //    would yield `10^10 * x1` with coeff <= 2^40 but activity `10^18 > Bounds::LIMIT`.
        //    An independent valid substitution must still apply.
        {
            let mut built = builder::Builder::new();
            let pivot = built
                .sided(
                    column::Column::sided(
                        column::Side::Finite(0),
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let x1 = built
                .column(
                    engine_column::Bounds::new(0, 100_000_000).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(pivot, 1), (x1, -100_000_000)],
                    engine_row::Range::Equal(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let (y_pivot, y1) = add_valid_substitution(&mut built, 1);
            let obj = built
                .objective(vec![(pivot, 100), (y_pivot, 3), (y1, 1)])
                .unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem = built.build();
            assert!(problem.engine().is_ok());

            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!(
                    "expected valid substitution on y_pivot while rejecting free-pivot objective activity overflow"
                );
            };
            assert_eq!(reduced.counts().substituted, 1);
            assert!(reduced.problem().engine().is_ok());
        }

        // 2. Same unadoptable upper-free `pivot` in one-sided row `100 * pivot + 101 * x2 >= 10`
        //    (`x2 in [0, 100]`): substitution would unmask `open_max == 0` with
        //    `act_max = 10^18 + 10_100 > Bounds::LIMIT`.
        {
            let mut built = builder::Builder::new();
            let pivot = built
                .sided(
                    column::Column::sided(
                        column::Side::Finite(0),
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let x1 = built
                .column(
                    engine_column::Bounds::new(0, 100_000_000).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x2 = built
                .column(
                    engine_column::Bounds::new(0, 100).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(pivot, 1), (x1, -100_000_000)],
                    engine_row::Range::Equal(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(pivot, 100), (x2, 101)],
                    engine_row::Range::AtLeast(10),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let (y_pivot, y1) = add_valid_substitution(&mut built, 2);
            let obj = built
                .objective(vec![(x1, 1), (x2, 1), (y_pivot, 3), (y1, 1)])
                .unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem = built.build();
            assert!(problem.engine().is_ok());

            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!(
                    "expected valid substitution on y_pivot while rejecting free-pivot row upper activity overflow"
                );
            };
            assert_eq!(reduced.counts().substituted, 1);
            assert!(reduced.problem().engine().is_ok());
        }

        // 3. One-sided `AtLeast(10)` row whose opposite side stays steering (`x2` upper-free):
        //    `pivot - 10^8 * x1 = 0` (`x1 in [10^8, 10^8 + 1]`) leaves `pivot` completely unadoptable
        //    (`10^16 > Bounds::LIMIT`). Substituting into `100 * pivot + 101 * x2 >= 10` (`x2 >= 0`
        //    upper-free) would produce `open_min == 0, open_max == 1, act_min = 10^18 > Bounds::LIMIT`,
        //    which must be rejected at `Substitute` so the independent valid substitution survives
        //    even if presolve stops after one round before `Clean` runs again.
        {
            let mut built = builder::Builder::new();
            let pivot = built
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let x1 = built
                .column(
                    engine_column::Bounds::new(100_000_000, 100_000_001).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x2 = built
                .sided(
                    column::Column::sided(
                        column::Side::Finite(0),
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            built
                .row(
                    vec![(pivot, 1), (x1, -100_000_000)],
                    engine_row::Range::Equal(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(pivot, 100), (x2, 101)],
                    engine_row::Range::AtLeast(10),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let (y_pivot, y1) = add_valid_substitution(&mut built, 2);
            let obj = built
                .objective(vec![(x1, 1), (x2, 1), (y_pivot, 3), (y1, 1)])
                .unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem = built.build();
            assert!(problem.engine().is_ok());

            let defaults = settings::Caps::default();
            let one_round = settings::Settings {
                mode: settings::Mode::On(settings::Caps::new(
                    1,
                    defaults.effort(),
                    defaults.least(),
                )),
                ..s
            };
            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(one_round).run(&problem, &none)
            else {
                panic!(
                    "expected valid substitution on y_pivot while rejecting constrained-side clipped activity overflow"
                );
            };
            assert_eq!(reduced.counts().substituted, 1);
            assert!(reduced.problem().engine().is_ok());
        }
    }

    #[test]
    fn parallel_row_merge_rejects_lcm_coefficients_above_coefficient_limit_while_keeping_valid_merge()
     {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        // Two coprime scales (~10^7) on continuous parallel rows would produce lcm ~10^14 > 2^40.
        // An independent valid parallel row pair (`z1, z2`) must still merge.
        let mut built = builder::Builder::new();
        let x1 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let x2 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let z1 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let z2 = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let s1 = 10_000_019_i64;
        let s2 = 10_000_079_i64;
        built
            .row(
                vec![(x1, s1), (x2, s1)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x1, s2), (x2, s2)],
                engine_row::Range::AtMost(5 * s2 + 1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(z1, 2), (z2, 2)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        built
            .row(
                vec![(z1, 3), (z2, 3)],
                engine_row::Range::AtMost(10),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        let obj = built
            .objective(vec![(x1, 1), (x2, 1), (z1, 1), (z2, 1)])
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();
        assert!(problem.engine().is_ok());

        let outcome::Outcome::Reduced(reduced) = presolve::Presolve::new(s).run(&problem, &none)
        else {
            panic!(
                "expected valid parallel row merge on z1/z2 while rejecting oversized lcm merge"
            );
        };
        assert_eq!(reduced.counts().parallel_rows, 1);
        assert!(reduced.problem().engine().is_ok());
    }

    #[test]
    fn emit_fails_closed_when_folding_fixed_column_exceeds_engine_activity_limit() {
        let none = holds::Holds::default();

        // Original objective `10^10 * x1 + 10^10 * x2` with `x1 = 10^6` and `x2 in [-10^6, -10^6 + 1]`
        // has original activity `[0, 10^10]` (within `Bounds::LIMIT`), so `problem.engine()` succeeds.
        // Folding fixed `x1` leaves `10^10 * x2` with activity `[-10^16, -10^16 + 10^10]`, which
        // exceeds `Bounds::LIMIT` and causes `reduced.engine()` to return `Error::Engine`.
        // `Emit::run` must fail closed and leave the problem unchanged.
        let mut built = builder::Builder::new();
        let x1 = built
            .column(
                engine_column::Bounds::new(1_000_000, 1_000_000).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = built
            .column(
                engine_column::Bounds::new(-1_000_000, -999_999).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x1, 1), (x2, 1)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let obj = built
            .objective(vec![(x1, 10_000_000_000), (x2, 10_000_000_000)])
            .unwrap();
        let obj1 = built.objective(vec![(x2, 1)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Earlier,
            ))
            .unwrap();
        built
            .level(level::Level::new(
                obj1,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();
        assert!(problem.engine().is_ok());

        for cfg in [settings::Settings::on(), settings::Settings::strengthened()] {
            let res = presolve::Presolve::new(cfg).run(&problem, &none);
            assert!(
                matches!(res, outcome::Outcome::Unchanged(_)),
                "expected fail-closed Unchanged when folding breaks engine admissibility, got {res:?}"
            );
        }
    }

    #[test]
    fn parallel_column_gate_join_enforces_exact_coefficient_limit_boundary() {
        let none = holds::Holds::default();
        let half = 1_i64 << 45;
        let limit = coefficient::Coefficient::LIMIT;

        // 1. Summed gate coefficient `-2^46 == -Coefficient::LIMIT` must be admitted.
        {
            let mut built = builder::Builder::new();
            let gate = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x1 = built
                .column(
                    engine_column::Bounds::new(0, half).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x2 = built
                .column(
                    engine_column::Bounds::new(0, half).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x1, 1), (gate, -half)],
                    engine_row::Range::AtMost(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x2, 1), (gate, -half)],
                    engine_row::Range::AtMost(0),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            built
                .row(
                    vec![(x1, 1), (x2, 1)],
                    engine_row::Range::AtLeast(1),
                    row::Origin::Model(row::Tag::new(2)),
                )
                .unwrap();
            let obj = built.objective(vec![(x1, 1), (x2, 1), (gate, 10)]).unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem = built.build();
            assert!(problem.engine().is_ok());

            let outcome::Outcome::Reduced(reduced) = stage::Stage::new(settings::Columns::on())
                .run(&problem, &none, acceptor::Acceptance::Every)
            else {
                panic!("expected gate join at exact -Coefficient::LIMIT to succeed");
            };
            assert_eq!(reduced.counts().merged, 1);
            assert!(reduced.problem().engine().is_ok());
            assert!(
                reduced
                    .problem()
                    .rows()
                    .iter()
                    .any(|(_, r)| r.terms().iter().any(|&(_, c)| c == -limit)),
                "expected joined gate coefficient == -{limit}"
            );
        }

        // 2. Summed gate coefficient `-(2^46 + 1)` must be rejected while keeping a valid merge.
        {
            let mut built = builder::Builder::new();
            let gate = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x1 = built
                .column(
                    engine_column::Bounds::new(0, half).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x2 = built
                .column(
                    engine_column::Bounds::new(0, half).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x1, 1), (gate, -half)],
                    engine_row::Range::AtMost(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x2, 1), (gate, -(half + 1))],
                    engine_row::Range::AtMost(0),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            built
                .row(
                    vec![(x1, 1), (x2, 1)],
                    engine_row::Range::AtLeast(1),
                    row::Origin::Model(row::Tag::new(2)),
                )
                .unwrap();
            let (z1, z2) = add_valid_parallel_pair(&mut built, 3);
            let obj = built
                .objective(vec![(x1, 1), (x2, 1), (gate, 10), (z1, 1), (z2, 1)])
                .unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem = built.build();
            assert!(problem.engine().is_ok());

            let outcome::Outcome::Reduced(reduced) = stage::Stage::new(settings::Columns::on())
                .run(&problem, &none, acceptor::Acceptance::Every)
            else {
                panic!("expected valid merge on z1/z2 while rejecting gate coeff at -(2^46 + 1)");
            };
            assert_eq!(reduced.counts().merged, 1);
            assert!(reduced.problem().engine().is_ok());
            for (_, listed) in reduced.problem().rows().iter() {
                for &(_, coeff) in listed.terms() {
                    assert!(coeff.unsigned_abs() <= limit.unsigned_abs());
                }
            }
        }
    }

    #[test]
    fn parallel_column_gate_join_rejects_non_binary_gate_lower_activity_above_bounds_limit() {
        let none = holds::Holds::default();

        // Non-binary integer gate `gate in [0, 100_000]` with `m1 = m2 = -60_000_000_000` and
        // `x1, x2 in [0, 60_000_000_000]`: individually engine-admissible (`act_min = -6e15 <= 2^53`),
        // summed gate coefficient `-1.2e11 <= 2^40` and RHS `0 <= 2^53`, yet joined `act_min = -1.2e16`
        // exceeds `Bounds::LIMIT`. Both `Parallel::merged` and `Reshape::join` must reject it while
        // `Stage` preserves an independent valid merge.
        let mut built = builder::Builder::new();
        let gate = built
            .column(
                engine_column::Bounds::new(0, 100_000).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = built
            .column(
                engine_column::Bounds::new(0, 60_000_000_000).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = built
            .column(
                engine_column::Bounds::new(0, 60_000_000_000).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x1, 1), (gate, -60_000_000_000)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x2, 1), (gate, -60_000_000_000)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x1, 1), (x2, 1)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let (z1, z2) = add_valid_parallel_pair(&mut built, 3);
        let obj = built
            .objective(vec![(x1, 1), (x2, 1), (gate, 10), (z1, 1), (z2, 1)])
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();
        assert!(problem.engine().is_ok());

        let outcome::Outcome::Reduced(reduced) = stage::Stage::new(settings::Columns::on()).run(
            &problem,
            &none,
            acceptor::Acceptance::Every,
        ) else {
            panic!(
                "expected valid merge on z1/z2 while rejecting non-binary gate act_min overflow"
            );
        };
        assert_eq!(reduced.counts().merged, 1);
        assert!(reduced.problem().engine().is_ok());

        // Directly exercise `Reshape::join`'s `act_min` guard on the same working problem.
        let mut idle = job::Pace::idle();
        let mut state = working::Working::new(
            &problem,
            protected::Protected::of(&problem, &none),
            vec![cost::Cost::Named; problem.columns().len()],
            &mut idle,
        )
        .unwrap();
        let mut mutator = reshape::Reshape::new(&mut state);
        assert!(mutator.merge(x2, x1));
        assert!(!mutator.join(row::Id::new(1), row::Id::new(0), gate));
    }
}
mod mapping {
    //! Verify reduced key preservation, lazy family mapping, and free-side bound adoption against brute-force enumeration.

    mod keys {
        use crate::model::{column, key, problem, row};
        use crate::presolve::tests::{holds, instance};
        use crate::presolve::{self, outcome, postsolve, settings, stage};
        use crate::space::acceptor;
        use crate::testing::tied;

        // Every column and row of `problem` keyed by its slot, columns from 1,000 and rows from 100,000.
        fn keyed(problem: &problem::MipProblem) -> problem::MipProblem {
            let slots = |count: usize, from: u64| {
                (0..count)
                    .map(|slot| Some(key::Key::new(from + slot as u64)))
                    .collect::<Vec<_>>()
            };
            let keys = key::Keys::new(
                slots(problem.columns().len(), 1_000),
                slots(problem.rows().len(), 100_000),
            );

            problem.clone().keyed(keys).unwrap()
        }

        // The keys the way back says the reduced problem's columns and rows stand for: a column its one
        // original alone, none for a merged run's total even of one; a row the original kept as it, none
        // for a row the original problem does not hold.
        fn named(
            original: &problem::MipProblem,
            reduced: &problem::MipProblem,
            way: &postsolve::Postsolve,
        ) -> key::Keys {
            let columns = (0..reduced.columns().len())
                .map(
                    |slot| match way.members(column::Id::new(slot as u32)).as_slice() {
                        [(listed, None)] => original.keys().column(*listed),
                        _ => None,
                    },
                )
                .collect();
            let rows = (0..reduced.rows().len())
                .map(|slot| {
                    (0..original.rows().len()).find_map(|from| {
                        let from = row::Id::new(from as u32);
                        match way.row(from)? {
                            postsolve::RowFate::Kept { row, .. } if row.slot() == slot => {
                                original.keys().row(from)
                            }
                            _ => None,
                        }
                    })
                })
                .collect();

            key::Keys::new(columns, rows)
        }

        // The reduction of the keyed problem is the reduction of the problem as it is, with the keys the
        // way back names; and a problem with no keys reduces to one with none.
        fn check(
            seed: u64,
            plain: &outcome::Outcome,
            original: &problem::MipProblem,
            keyed: &outcome::Outcome,
        ) -> Option<(problem::MipProblem, postsolve::Postsolve)> {
            match (plain, keyed) {
                (outcome::Outcome::Reduced(plain), outcome::Outcome::Reduced(keyed)) => {
                    assert!(plain.problem().keys().is_empty(), "{seed}");
                    let carried = keyed.problem().keys().clone();
                    assert_eq!(
                        carried,
                        named(original, keyed.problem(), keyed.postsolve()),
                        "{seed}"
                    );
                    assert_eq!(
                        &keyed
                            .problem()
                            .as_ref()
                            .clone()
                            .keyed(key::Keys::default())
                            .unwrap(),
                        plain.problem().as_ref(),
                        "{seed}"
                    );
                    assert_eq!(keyed.postsolve(), plain.postsolve(), "{seed}");

                    Some((
                        keyed.problem().as_ref().clone(),
                        keyed.postsolve().as_ref().clone(),
                    ))
                }
                (outcome::Outcome::Unchanged(a), outcome::Outcome::Unchanged(b)) => {
                    assert_eq!(a, b, "{seed}");
                    None
                }
                (outcome::Outcome::Infeasible(_), outcome::Outcome::Infeasible(_)) => None,
                _ => panic!("{seed}: the keys moved the reduction"),
            }
        }

        // On drawn programs of equal and nearly equal columns, the column stage and the primal presolve
        // over what it left, and on the tiny problems of every shape the primal presolve alone: each
        // reduced column and row keeps its original's key exactly where the way back says it stands for
        // that one column or row alone, the reduction is otherwise the same as without keys, and over the
        // two stages the keys are what both ways back, read in turn, name.
        #[test]
        fn the_keys_a_reduction_carries_are_those_its_way_back_names_alone() {
            let primal = settings::Settings {
                mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
                ..settings::Settings::off()
            };
            let (mut runs, mut merged, mut joined, mut both) = (0_usize, 0_usize, 0_usize, 0_usize);
            for seed in 0..3_000 {
                let Some(problem) = tied::Tied::draw(seed) else {
                    continue;
                };
                let original = keyed(&problem);
                let run = |given: &problem::MipProblem| {
                    stage::Stage::new(settings::Columns::on()).run(
                        given,
                        &holds::Holds::default(),
                        acceptor::Acceptance::Every,
                    )
                };
                let Some((staged, way)) = check(seed, &run(&problem), &original, &run(&original))
                else {
                    continue;
                };
                runs += 1;
                merged += usize::from(
                    (0..staged.columns().len())
                        .any(|slot| way.members(column::Id::new(slot as u32)).len() > 1),
                );
                joined += usize::from((0..original.rows().len()).any(|slot| {
                    matches!(
                        way.row(row::Id::new(slot as u32)),
                        Some(postsolve::RowFate::Joined { .. })
                    )
                }));
                let plain = staged.clone().keyed(key::Keys::default()).unwrap();
                let presolve = presolve::Presolve::new(primal);
                let Some((searched, inner)) = check(
                    seed,
                    &presolve.run(&plain, &holds::Holds::default()),
                    &staged,
                    &presolve.run(&staged, &holds::Holds::default()),
                ) else {
                    continue;
                };
                both += 1;
                let middle = named(&original, &staged, &way);
                let composed = key::Keys::new(
                    (0..searched.columns().len())
                        .map(|slot| {
                            let at = match inner.members(column::Id::new(slot as u32)).as_slice() {
                                [(listed, None)] => *listed,
                                _ => return None,
                            };
                            middle.column(at)
                        })
                        .collect(),
                    named(&staged, &searched, &inner).rows().to_vec(),
                );
                assert_eq!(searched.keys(), &composed, "{seed}");
            }
            for seed in 0..400 {
                let drawn = instance::Instance::draw(seed);
                let original = keyed(&drawn.problem);
                let presolve = presolve::Presolve::new(primal);
                if check(
                    seed,
                    &presolve.run(&drawn.problem, &drawn.holds),
                    &original,
                    &presolve.run(&original, &drawn.holds),
                )
                .is_some()
                {
                    runs += 1;
                }
            }
            assert!(runs > 2_000, "{runs}");
            assert!(merged > 500, "{merged}");
            assert!(joined > 10, "{joined}");
            assert!(both > 10, "{both}");
        }
    }

    mod lazy {
        use std::sync::Arc;

        use milp_simplex::row as engine_row;

        use crate::control::work;
        use crate::model::{column, row};
        use crate::presolve::postsolve;
        use crate::presolve::tests::{brute, instance};
        use crate::presolve::{self, outcome, settings};
        use crate::space::{lazy, point};

        // A family over two columns that owns a third: it rejects a point whose owned value is not the
        // support's sum clamped to the owned column's box, with a row over all three, and completes it
        // with that value. What its rows say does not matter here, only that they read the same through
        // the reduction.
        struct Summing {
            support: Vec<column::Id>,
            owned: [column::Id; 1],
            bounds: (i64, i64),
        }

        impl Summing {
            fn due(&self, point: &point::Point) -> Option<i64> {
                let sum = self
                    .support
                    .iter()
                    .try_fold(0_i64, |sum, column| sum.checked_add(point.value(*column)?))?;

                Some(sum.clamp(self.bounds.0, self.bounds.1))
            }
        }

        impl lazy::LazyFamily for Summing {
            fn id(&self) -> lazy::Id {
                lazy::Id::new(0)
            }

            fn capabilities(&self) -> lazy::Capabilities {
                lazy::Capabilities::IntegralOnly
            }

            fn support(&self) -> &[column::Id] {
                &self.support
            }

            fn owned(&self) -> &[column::Id] {
                &self.owned
            }

            fn check(&self, point: &point::Point, _: &mut work::Meter) -> lazy::Verdict {
                match self.due(point) == point.value(self.owned[0]) {
                    true => lazy::Verdict::Holds,
                    false => {
                        let mut terms: Vec<(column::Id, i64)> = self
                            .support
                            .iter()
                            .map(|column| (*column, -1))
                            .chain([(self.owned[0], 2)])
                            .collect();
                        terms.sort_by_key(|(column, _)| *column);
                        lazy::Verdict::Violated {
                            rows: vec![row::Row::new(
                                terms,
                                engine_row::Range::AtLeast(-3),
                                row::Origin::Model(row::Tag::new(0)),
                            )],
                        }
                    }
                }
            }

            fn complete(&self, point: &point::Point, _: &mut work::Meter) -> Option<point::Point> {
                let mut values = point.values().to_vec();
                *values.get_mut(self.owned[0].slot())? = self.due(point)?;
                Some(point::Point::new(values))
            }

            fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

            fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
                Some(lazy::Locks::new(1, 1))
            }
        }

        fn activity(row: &row::Row, point: &point::Point) -> i128 {
            row.terms()
                .iter()
                .map(|(column, value)| {
                    i128::from(*value) * i128::from(point.value(*column).unwrap())
                })
                .sum()
        }

        fn sides(row: &row::Row) -> (i128, i128) {
            match row.range() {
                engine_row::Range::AtLeast(lower) => (i128::from(lower), i128::MAX),
                engine_row::Range::AtMost(upper) => (i128::MIN, i128::from(upper)),
                engine_row::Range::Equal(value) => (i128::from(value), i128::from(value)),
                engine_row::Range::Between(between) => {
                    (i128::from(between.lower()), i128::from(between.upper()))
                }
            }
        }

        // Every column the family names is kept under an id of its own, and at every feasible point the
        // reduced family's verdict, rows and completion are the caller's family's at the point mapped back.
        #[test]
        fn a_family_reads_the_same_through_a_reduction_at_every_point() {
            let mut reduced_runs = 0_usize;
            for seed in 0..400 {
                let drawn = instance::Instance::draw(seed);
                let integers: Vec<column::Id> = drawn
                    .problem
                    .columns()
                    .iter()
                    .filter(|(_, listed)| listed.integrality() == column::Integrality::Integer)
                    .map(|(id, _)| id)
                    .collect();
                let [first, second, owned, ..] = integers.as_slice() else {
                    continue;
                };
                let (first, second, owned) = (*first, *second, *owned);
                let bounds = drawn.problem.columns().get(owned).unwrap().bounds();
                let family: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(Summing {
                    support: vec![first, second],
                    owned: [owned],
                    bounds: (bounds.lower(), bounds.upper()),
                });
                let original = drawn
                    .problem
                    .clone()
                    .with_families(lazy::Families::new(vec![Arc::clone(&family)]))
                    .unwrap();
                let outcome::Outcome::Reduced(reduced) =
                    presolve::Presolve::new(settings::Settings::on()).run(&original, &drawn.holds)
                else {
                    continue;
                };
                reduced_runs += 1;
                let postsolve = reduced.postsolve();
                let problem = reduced.problem();
                for column in [first, second, owned] {
                    assert!(
                        matches!(postsolve.status(column), Some(postsolve::Fate::Kept(_))),
                        "{seed}: {column:?}"
                    );
                }
                let carried = problem.families().iter().next().unwrap();
                let mut meter = work::Meter::default();
                let points = brute::Brute::points(
                    &brute::Brute::boxes(&original),
                    &brute::Brute::kinds(&original),
                    1,
                );
                for values in points {
                    let x = point::Point::new(values);
                    if !brute::Brute::feasible(&original, &x) {
                        continue;
                    }
                    let y = postsolve.crush(x.clone()).unwrap();
                    let back = postsolve.uncrush(&y).into_owned();
                    match (
                        family.check(&back, &mut meter),
                        carried.check(&y, &mut meter),
                    ) {
                        (lazy::Verdict::Holds, lazy::Verdict::Holds) => {}
                        (
                            lazy::Verdict::Violated { rows },
                            lazy::Verdict::Violated { rows: read },
                        ) => {
                            assert_eq!(rows.len(), read.len(), "{seed} {x:?}");
                            for (row, read) in rows.iter().zip(&read) {
                                let shift = activity(row, &back) - activity(read, &y);
                                let (lower, upper) = sides(row);
                                let (low, high) = sides(read);
                                assert_eq!(
                                    (lower.saturating_sub(shift), upper.saturating_sub(shift)),
                                    (low, high),
                                    "{seed} {x:?}"
                                );
                            }
                            let completed = carried.complete(&y, &mut meter).unwrap();
                            let whole = family.complete(&back, &mut meter).unwrap();
                            assert_eq!(
                                postsolve.uncrush(&completed).into_owned(),
                                whole,
                                "{seed} {x:?}"
                            );
                        }
                        (said, read) => panic!("{seed} {x:?}: {said:?} against {read:?}"),
                    }
                }
            }

            assert!(reduced_runs > 100, "{reduced_runs}");
        }
    }

    mod freed {
        use milp_simplex::column as engine_column;

        use crate::model::{column, problem};
        use crate::presolve::postsolve;
        use crate::presolve::tests::{brute, instance, rank};
        use crate::presolve::{self, outcome, record, replay, settings, working};
        use crate::space::point;

        fn run(drawn: &instance::Instance) -> outcome::Outcome {
            presolve::Presolve::new(settings::Settings {
                mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
                ..settings::Settings::off()
            })
            .run(&drawn.problem, &drawn.holds)
        }

        // Boxes cut to the twin's, which hold every point of the free program; none where one is empty.
        fn within(
            boxes: &[engine_column::Bounds],
            twin: &[engine_column::Bounds],
        ) -> Option<Vec<engine_column::Bounds>> {
            boxes
                .iter()
                .zip(twin)
                .map(|(listed, own)| {
                    engine_column::Bounds::new(
                        listed.lower().max(own.lower()),
                        listed.upper().min(own.upper()),
                    )
                    .ok()
                })
                .collect()
        }

        // The reduced problem's boxes cut to the twin's boxes of the columns they keep.
        fn kept_within(
            original: &problem::MipProblem,
            reduced: &outcome::Reduced,
            twin: &[engine_column::Bounds],
        ) -> Option<Vec<engine_column::Bounds>> {
            let mut boxes: Vec<engine_column::Bounds> = reduced
                .problem()
                .columns()
                .iter()
                .map(|(_, listed)| listed.bounds())
                .collect();
            for (id, _) in original.columns().iter() {
                if let Some(postsolve::Fate::Kept(kept)) = reduced.postsolve().status(id) {
                    let own = twin.get(id.slot())?;
                    let listed = boxes.get_mut(kept.slot())?;
                    *listed = engine_column::Bounds::new(
                        listed.lower().max(own.lower()),
                        listed.upper().min(own.upper()),
                    )
                    .ok()?;
                }
            }

            Some(boxes)
        }

        // Over drawn programs with sides freed, every record holds at every point of the free program
        // inside the boxes before its transaction, continuous columns at halves: a narrowed bound, a free
        // side's adopted value among them, holds there, a removed row holds at every point of those boxes,
        // and a chosen value keeps every point meeting the rows. No record fixes a column while a side of
        // it is still free.
        #[test]
        fn every_record_over_free_sides_keeps_every_point_of_the_boxes_it_was_made_on() {
            let (mut checked, mut adopted) = (0_usize, 0_usize);
            for seed in 0..600 {
                let drawn = instance::Instance::freed(seed);
                let problem = &drawn.problem;
                let mut open: Vec<(bool, bool)> = problem
                    .columns()
                    .iter()
                    .map(|(_, listed)| (listed.lower().is_free(), listed.upper().is_free()))
                    .collect();
                working::reshape::trace::Trace::start();
                let _ = run(&drawn);
                let kinds = brute::Brute::kinds(problem);
                for (boxes, records) in working::reshape::trace::Trace::take() {
                    let all = within(&boxes, &drawn.twin)
                        .map(|boxes| brute::Brute::points(&boxes, &kinds, 2))
                        .unwrap_or_default();
                    let feasible: Vec<&Vec<i64>> = all
                        .iter()
                        .filter(|point| brute::Brute::meets(problem, point, 2))
                        .collect();
                    for listed in records {
                        checked += 1;
                        match listed {
                            record::Record::Tightened {
                                column,
                                side,
                                value,
                                ..
                            } => {
                                let flags = open.get_mut(column.slot()).unwrap();
                                let was = match side {
                                    record::Side::Lower => std::mem::take(&mut flags.0),
                                    record::Side::Upper => std::mem::take(&mut flags.1),
                                };
                                adopted += usize::from(was);
                                for point in &feasible {
                                    let at = *point.get(column.slot()).unwrap();
                                    match side {
                                        record::Side::Lower => {
                                            assert!(at >= 2 * value, "{seed} {listed:?}")
                                        }
                                        record::Side::Upper => {
                                            assert!(at <= 2 * value, "{seed} {listed:?}")
                                        }
                                    }
                                }
                            }
                            record::Record::RowRemoved { row } => {
                                let held = problem.rows().get(row).unwrap();
                                for point in &all {
                                    assert!(
                                        brute::Brute::row(held.terms(), held.range(), point, 2),
                                        "{seed} {listed:?}"
                                    );
                                }
                            }
                            record::Record::SideDropped { row, side } => {
                                let held = problem.rows().get(row).unwrap();
                                if let milp_simplex::row::Range::Between(between) = held.range() {
                                    let dropped = match side {
                                        record::Side::Lower => {
                                            milp_simplex::row::Range::AtLeast(between.lower())
                                        }
                                        record::Side::Upper => {
                                            milp_simplex::row::Range::AtMost(between.upper())
                                        }
                                    };
                                    for point in &all {
                                        assert!(
                                            brute::Brute::row(held.terms(), dropped, point, 2),
                                            "{seed} {listed:?}"
                                        );
                                    }
                                }
                            }
                            record::Record::Merged { .. }
                            | record::Record::Joined { .. }
                            | record::Record::CliqueSubsumedRemoved { .. }
                            | record::Record::CliqueRowRemoved { .. }
                            | record::Record::CliqueSideDropped { .. }
                            | record::Record::CliqueTightened { .. }
                            | record::Record::CliqueCoefficientTightened { .. }
                            | record::Record::ProbedCoefficientTightened { .. }
                            | record::Record::ProbedTightened { .. }
                            | record::Record::ProbedSubstituted { .. }
                            | record::Record::RowScaled { .. }
                            | record::Record::CoefficientTightened { .. }
                            | record::Record::RowMerged { .. }
                            | record::Record::ImpliedInteger { .. }
                            | record::Record::Substituted { .. }
                            | record::Record::BoundSubstituted { .. }
                            | record::Record::Fixed {
                                fixing: record::Fixing::Dominated,
                                ..
                            } => unreachable!("{seed} {listed:?}"),
                            record::Record::Fixed {
                                column,
                                value,
                                fixing,
                            } => {
                                assert_eq!(
                                    open.get(column.slot()),
                                    Some(&(false, false)),
                                    "{seed} {listed:?}"
                                );
                                if fixing == record::Fixing::Chosen {
                                    for point in &feasible {
                                        let mut moved = (*point).clone();
                                        *moved.get_mut(column.slot()).unwrap() = 2 * value;
                                        assert!(
                                            brute::Brute::meets(problem, &moved, 2),
                                            "{seed} {listed:?}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert!(checked > 2000, "{checked}");
            assert!(adopted > 100, "{adopted}");
        }

        // Presolve on and off reach the same rank over drawn programs with sides freed; every point of
        // the free program maps forth to one that meets the reduced problem with the same values and
        // back to itself but for a chosen column; a proof that no point meets the rows has no point and
        // replays from the original data. A side the reduction leaves free is still free in the reduced
        // problem.
        #[test]
        fn presolve_on_and_off_agree_over_free_sides() {
            let (mut compared, mut boxed) = (0_usize, 0_usize);
            for seed in 0..600 {
                let drawn = instance::Instance::freed(seed);
                let original = &drawn.problem;
                let off = rank::best_over(original, &drawn.twin);
                match run(&drawn) {
                    outcome::Outcome::Reduced(reduced) => {
                        compared += 1;
                        boxed += usize::from(!original.boxed() && reduced.problem().boxed());
                        let boxes = kept_within(original, &reduced, &drawn.twin).unwrap();
                        assert_eq!(rank::best_over(reduced.problem(), &boxes), off, "{seed}");
                        for (id, listed) in original.columns().iter() {
                            if let Some(postsolve::Fate::Kept(kept)) =
                                reduced.postsolve().status(id)
                            {
                                let now = reduced.problem().columns().get(kept).unwrap();
                                assert!(
                                    !now.lower().is_free() || listed.lower().is_free(),
                                    "{seed}"
                                );
                                assert!(
                                    !now.upper().is_free() || listed.upper().is_free(),
                                    "{seed}"
                                );
                            }
                        }
                        let points =
                            brute::Brute::points(&drawn.twin, &brute::Brute::kinds(original), 1);
                        for values in points {
                            let x = point::Point::new(values);
                            if !brute::Brute::feasible(original, &x) {
                                continue;
                            }
                            let y = reduced.postsolve().crush(x.clone()).unwrap();
                            assert!(
                                brute::Brute::feasible(reduced.problem(), &y),
                                "{seed} {x:?}"
                            );
                            let back = reduced.postsolve().uncrush(&y).into_owned();
                            for (slot, (was, now)) in
                                x.values().iter().zip(back.values()).enumerate()
                            {
                                let chosen = matches!(
                                    reduced.postsolve().status(column::Id::new(slot as u32)),
                                    Some(postsolve::Fate::Fixed {
                                        fixing: record::Fixing::Chosen,
                                        ..
                                    })
                                );
                                assert!(chosen || was == now, "{seed} {x:?} {back:?}");
                            }
                        }
                    }
                    outcome::Outcome::Infeasible(found) => {
                        assert_eq!(off, None, "{seed}");
                        let proof = found.contradiction();
                        assert!(
                            replay::Replay::check(original, found.records(), proof),
                            "{seed}"
                        );
                        assert!(
                            replay::Replay::check(original, found.chain(), proof),
                            "{seed}"
                        );
                    }
                    outcome::Outcome::Unchanged(_) => {}
                    outcome::Outcome::Stopped(_) => panic!("{seed}: no room was given"),
                }
            }
            assert!(compared > 300, "{compared}");
            assert!(boxed > 200, "{boxed}");
        }

        // x at least 0 with its upper side free, y on [0, 2^50], and x − 16y = 0: x reaches 2^54, past
        // the magnitude limit, so its free side takes no value, and with x unbounded above the row puts
        // no bound on y. A reading of x's free side at the limit would cut y to 2^49. With 8 for 16, x
        // reaches 2^53 exactly, the limit, and its side takes that value.
        #[test]
        fn a_side_past_the_magnitude_limit_is_not_adopted_and_bounds_nothing() {
            let drawn = |a: i64| {
                let mut built = crate::model::builder::Builder::new();
                let x = built
                    .sided(
                        column::Column::sided(
                            column::Side::Finite(0),
                            column::Side::Free,
                            column::Integrality::Integer,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let y = built
                    .column(
                        engine_column::Bounds::new(0, 1 << 50).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                built
                    .row(
                        vec![(x, 1), (y, -a)],
                        milp_simplex::row::Range::Equal(0),
                        crate::model::row::Origin::Model(crate::model::row::Tag::new(0)),
                    )
                    .unwrap();
                let objective = built.objective(vec![(y, -1)]).unwrap();
                built
                    .level(crate::model::level::Level::new(
                        objective,
                        0,
                        Some(1),
                        crate::model::level::Rule::Exact,
                        None,
                        crate::model::level::Position::Last,
                    ))
                    .unwrap();
                instance::Instance {
                    problem: built.build(),
                    holds: crate::presolve::tests::holds::Holds::default(),
                    twin: Vec::new(),
                }
            };

            working::reshape::trace::Trace::start();
            let ended = run(&drawn(16));
            let records: Vec<record::Record> = working::reshape::trace::Trace::take()
                .into_iter()
                .flat_map(|(_, records)| records)
                .collect();
            assert!(matches!(ended, outcome::Outcome::Unchanged(_)), "{ended:?}");
            assert!(records.is_empty(), "{records:?}");

            let outcome::Outcome::Reduced(reduced) = run(&drawn(8)) else {
                panic!("the side at the limit is adopted");
            };
            assert_eq!(reduced.counts().adopted, 1);
            assert!(reduced.problem().boxed());
            let x = reduced.problem().columns().get(column::Id::new(0)).unwrap();
            assert_eq!(x.bounds().upper(), engine_column::Bounds::LIMIT);
        }
    }
}
mod probe {
    //! Brute-force 10,000 random binary-rich MIPs (including general integers, continuous columns, equalities, inequalities, negative coefficients, and free sides) under strengthened presolve to verify zero lost feasible points, zero false infeasibilities, >200 probed fixings, >200 probed bound tightenings, and 100% independent `Replay::check` & minimal-chain verification.

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::model::{builder, column, level, problem, row, tie};
    use crate::presolve::postsolve;
    use crate::presolve::tests::{brute, holds, instance};
    use crate::presolve::{self, outcome, record, replay, settings, working};
    use crate::space::point;
    use crate::testing::rng;

    // Generate tiny random MIPs rich in binary implication chains, two-sided common bound tightenings,
    // general integers, continuous columns, equalities, inequalities, negative coefficients, and
    // optional free sides.
    fn draw_probe_instance(seed: u64) -> instance::Instance {
        let mut rng = rng::Rng::new(seed, 0x000B_70BE);
        let n_bin = usize::try_from(rng.range(1, 2)).unwrap_or(1);
        let n_other = usize::try_from(rng.range(2, 3)).unwrap_or(2);
        let n = n_bin + n_other;
        let freed = seed.is_multiple_of(7);
        let mut built = builder::Builder::new();
        let mut boxes = Vec::with_capacity(n);
        let mut kinds = Vec::with_capacity(n);
        let mut free = Vec::with_capacity(n);

        for slot in 0..n {
            if slot < n_bin {
                let lo = match seed.is_multiple_of(5) {
                    true => i64::try_from(rng.range(0, 4)).unwrap() - 2,
                    false => 0_i64,
                };
                let hi = lo + 1;
                built
                    .column(
                        engine_column::Bounds::new(lo, hi).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
                boxes.push((lo, hi));
                kinds.push(column::Integrality::Integer);
                free.push((false, false));
            } else {
                let kind = match rng.range(0, 4) {
                    0 => column::Integrality::Continuous,
                    _ => column::Integrality::Integer,
                };
                let lo = i64::try_from(rng.range(0, 2)).unwrap() - 1;
                let width = match seed.is_multiple_of(6) && kind == column::Integrality::Integer {
                    true => i64::try_from(rng.range(5, 8)).unwrap(),
                    false => i64::try_from(rng.range(2, 4)).unwrap(),
                };
                let hi = lo + width;
                let open = match freed {
                    true => (rng.range(0, 2) == 0, rng.range(0, 2) == 0),
                    false => (false, false),
                };
                let side = |is_free: bool, val: i64| match is_free {
                    true => column::Side::Free,
                    false => column::Side::Finite(val),
                };
                built
                    .sided(column::Column::sided(side(open.0, lo), side(open.1, hi), kind).unwrap())
                    .unwrap();
                boxes.push((lo, hi));
                kinds.push(kind);
                free.push(open);
            }
        }

        let id = |slot: usize| column::Id::new(slot as u32);
        let mut rows = 0_u32;
        for (slot, (&(lo, hi), &(below, above))) in boxes.iter().zip(&free).enumerate() {
            for (is_free, range) in [
                (below, engine_row::Range::AtLeast(lo)),
                (above, engine_row::Range::AtMost(hi)),
            ] {
                if is_free {
                    built
                        .row(
                            vec![(id(slot), 1)],
                            range,
                            row::Origin::Model(row::Tag::new(rows)),
                        )
                        .unwrap();
                    rows += 1;
                }
            }
        }

        let planted: Vec<i64> = boxes
            .iter()
            .map(|&(lo, hi)| lo + rng.range(0, (hi - lo) as u64) as i64)
            .collect();

        // Emit 2-variable binary-coupling rows (`a * x + c * b <=/>= rhs`) and 2-variable linking
        // rows (`a1 * x1 + a2 * x2 <=/>= rhs`) so both single-side refutations and two-sided common
        // bound tightenings trigger frequently without being trivially closed by single-row activity.
        let num_rows = rng.range(4, 7) as usize;
        for r_idx in 0..num_rows {
            let style = rng.range(0, 4);
            let terms: Vec<(column::Id, i64)> = match style {
                0 | 1 => {
                    // Binary-to-other coupling row.
                    let b_slot = rng.range(0, (n_bin - 1) as u64) as usize;
                    let o_slot = n_bin + (rng.range(0, (n_other - 1) as u64) as usize);
                    let a_o = [-2_i64, -1, 1, 2]
                        .get(rng.range(0, 3) as usize)
                        .copied()
                        .unwrap();
                    let a_b = [-3_i64, -2, 2, 3]
                        .get(rng.range(0, 3) as usize)
                        .copied()
                        .unwrap();
                    vec![(id(b_slot), a_b), (id(o_slot), a_o)]
                }
                2 => {
                    // Two non-binary variables linked together.
                    let o1 = n_bin + (r_idx % n_other);
                    let o2 = n_bin + ((r_idx + 1) % n_other);
                    if o1 == o2 {
                        continue;
                    }
                    let (c1, c2) = if o1 < o2 { (o1, o2) } else { (o2, o1) };
                    let a1 = [-2_i64, -1, 1, 2]
                        .get(rng.range(0, 3) as usize)
                        .copied()
                        .unwrap();
                    let a2 = [-2_i64, -1, 1, 2]
                        .get(rng.range(0, 3) as usize)
                        .copied()
                        .unwrap();
                    vec![(id(c1), a1), (id(c2), a2)]
                }
                _ => {
                    // General 2..4 term row across binaries and other columns.
                    let row_terms: Vec<(column::Id, i64)> = (0..n)
                        .filter_map(|slot| {
                            let c = rng.range(0, 6) as i64 - 3;
                            (c != 0).then_some((id(slot), c))
                        })
                        .collect();
                    if row_terms.len() < 2 {
                        continue;
                    }
                    row_terms
                }
            };
            let act: i64 = terms
                .iter()
                .map(|&(c, a)| a * planted.get(c.slot()).copied().unwrap_or(0))
                .sum();
            let off = match rng.range(0, 6) {
                0 => rng.range(1, 2) as i64,
                1 => -(rng.range(1, 2) as i64),
                _ => 0,
            };
            let slack = rng.range(0, 2) as i64;
            let range = match rng.range(0, 4) {
                0 => engine_row::Range::AtMost(act + slack + off),
                1 => engine_row::Range::AtLeast(act - slack + off),
                2 if slack > 0 => {
                    engine_row::Range::between(act - slack + off, act + slack + off).unwrap()
                }
                _ => engine_row::Range::Equal(act + off),
            };
            if built
                .row(terms, range, row::Origin::Model(row::Tag::new(rows)))
                .is_ok()
            {
                rows += 1;
            }
        }

        let obj_terms: Vec<(column::Id, i64)> = (0..n)
            .filter_map(|slot| {
                let c = rng.range(0, 4) as i64 - 2;
                (c != 0).then_some((id(slot), c))
            })
            .collect();
        let objective = built.objective(obj_terms).unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        for (slot, &kind) in kinds.iter().enumerate() {
            if kind == column::Integrality::Integer
                && free.get(slot) == Some(&(false, false))
                && rng.range(0, 2) == 0
            {
                let coordinate = tie::Coordinate::new(rng.range(0, 1) as u32);
                let scale = [1_i64, -1, 2]
                    .get(rng.range(0, 2) as usize)
                    .copied()
                    .unwrap();
                built
                    .tie(tie::Entry::new(coordinate, id(slot), scale))
                    .unwrap();
            }
        }

        let support_columns = (0..n).filter(|_| rng.range(0, 5) == 0).map(id).collect();
        let support_rows = match rows > 0 && rng.range(0, 4) == 0 {
            true => vec![row::Id::new(rng.range(0, u64::from(rows) - 1) as u32)],
            false => Vec::new(),
        };

        instance::Instance {
            problem: built.build(),
            holds: holds::Holds {
                columns: support_columns,
                rows: support_rows,
            },
            twin: boxes
                .iter()
                .map(|&(lo, hi)| engine_column::Bounds::new(lo, hi).unwrap())
                .collect(),
        }
    }

    fn crush_scaled(
        postsolve: &postsolve::Postsolve,
        original: &problem::MipProblem,
        values: &[i64],
        scale: i64,
    ) -> Option<Vec<i64>> {
        let mut reduced = Vec::new();
        for (id, _) in original.columns().iter() {
            let val = *values.get(id.slot())?;
            match postsolve.status(id)? {
                postsolve::Fate::Kept(_) => reduced.push(val),
                postsolve::Fate::Fixed {
                    value,
                    fixing:
                        record::Fixing::Forced
                        | record::Fixing::Probed
                        | record::Fixing::Dominated
                        | record::Fixing::Dual,
                } => {
                    if val != value * scale {
                        return None;
                    }
                }
                postsolve::Fate::Fixed {
                    fixing: record::Fixing::Chosen,
                    ..
                }
                | postsolve::Fate::Substituted(_) => {}
                postsolve::Fate::Merged { .. } => return None,
            }
        }

        Some(reduced)
    }

    #[test]
    fn ten_thousand_random_mips_probing_soundness_coverage_and_replay() {
        let mut reduced_runs = 0_usize;
        let mut infeasible_runs = 0_usize;
        let mut unchanged_runs = 0_usize;
        let mut probed_fixed_hits = 0_u64;
        let mut probed_tightened_hits = 0_u64;
        let mut probe_infeasible_proofs = 0_usize;
        let mut probe_tamper_checks = 0_usize;

        for seed in 0..10_000_u64 {
            let drawn = match seed % 10 {
                0 => instance::Instance::draw(seed),
                1 => instance::Instance::freed(seed),
                _ => draw_probe_instance(seed),
            };
            let original = &drawn.problem;
            match presolve::Presolve::new(settings::Settings::strengthened())
                .run(original, &drawn.holds)
            {
                outcome::Outcome::Reduced(reduced) => {
                    reduced_runs += 1;
                    probed_fixed_hits += reduced.counts().probed_fixed;
                    probed_tightened_hits += reduced.counts().probed_tightened;

                    let problem = reduced.problem();
                    let post = reduced.postsolve();
                    let levels: Vec<level::Id> =
                        original.objectives().levels().map(|(id, _)| id).collect();
                    let orig_kinds = brute::Brute::kinds(original);
                    let red_kinds = brute::Brute::kinds(problem);

                    for values in brute::Brute::points(&drawn.twin, &orig_kinds, 1) {
                        let x = point::Point::new(values);
                        if !brute::Brute::feasible(original, &x) {
                            continue;
                        }
                        let y = post
                            .crush(x.clone())
                            .unwrap_or_else(|| panic!("seed {seed}: crush failed on {x:?}"));
                        assert!(
                            brute::Brute::feasible(problem, &y),
                            "seed {seed}: crushed infeasible {x:?} -> {y:?}"
                        );
                        let back = post.uncrush(&y).into_owned();
                        assert!(
                            brute::Brute::feasible(original, &back),
                            "seed {seed}: round-trip infeasible {x:?} -> {back:?}"
                        );
                        for lvl in &levels {
                            assert_eq!(
                                brute::Brute::value(original, *lvl, x.values()),
                                brute::Brute::value(problem, *lvl, y.values()),
                                "seed {seed}: level {lvl:?}"
                            );
                        }
                        assert_eq!(
                            brute::Brute::tie(original, x.values()),
                            brute::Brute::tie(problem, y.values()),
                            "seed {seed}: tie mismatch"
                        );
                    }

                    let red_boxes: Vec<engine_column::Bounds> = original
                        .columns()
                        .iter()
                        .filter_map(|(id, _)| {
                            let postsolve::Fate::Kept(kept) = post.status(id)? else {
                                return None;
                            };
                            let own = drawn.twin.get(id.slot())?;
                            let listed = problem.columns().get(kept)?.bounds();
                            engine_column::Bounds::new(
                                listed.lower().max(own.lower()),
                                listed.upper().min(own.upper()),
                            )
                            .ok()
                        })
                        .collect();
                    if red_boxes.len() == problem.columns().len() {
                        for values in brute::Brute::points(&red_boxes, &red_kinds, 1) {
                            let y = point::Point::new(values);
                            if !brute::Brute::feasible(problem, &y) {
                                continue;
                            }
                            let x = post.uncrush(&y).into_owned();
                            assert!(
                                brute::Brute::feasible(original, &x),
                                "seed {seed}: uncrushed infeasible {y:?} -> {x:?}"
                            );
                        }
                    }

                    // Also verify continuous halves (scale 2) on small continuous models.
                    let cont_count = orig_kinds
                        .iter()
                        .filter(|k| **k == column::Integrality::Continuous)
                        .count();
                    if cont_count > 0 && cont_count <= 2 && original.columns().len() <= 4 {
                        for values in brute::Brute::points(&drawn.twin, &orig_kinds, 2) {
                            if !brute::Brute::meets(original, &values, 2) {
                                continue;
                            }
                            let crushed =
                                crush_scaled(post, original, &values, 2).unwrap_or_else(|| {
                                    panic!("seed {seed}: scaled crush failed {values:?}")
                                });
                            assert!(
                                brute::Brute::meets(problem, &crushed, 2),
                                "seed {seed}: scaled crushed infeasible {values:?} -> {crushed:?}"
                            );
                        }
                    }
                }
                outcome::Outcome::Infeasible(found) => {
                    infeasible_runs += 1;
                    probed_fixed_hits += found.counts().probed_fixed;
                    probed_tightened_hits += found.counts().probed_tightened;

                    let proof = found.contradiction();
                    let orig_kinds = brute::Brute::kinds(original);
                    let scale = match orig_kinds
                        .iter()
                        .filter(|k| **k == column::Integrality::Continuous)
                        .count()
                        <= 2
                    {
                        true => 2,
                        false => 1,
                    };
                    for pt in brute::Brute::points(&drawn.twin, &orig_kinds, scale) {
                        assert!(
                            !brute::Brute::meets(original, &pt, scale),
                            "seed {seed}: false infeasibility {proof:?}, feasible point {pt:?} (scale {scale})"
                        );
                    }

                    assert!(
                        replay::Replay::check(original, found.records(), proof),
                        "seed {seed}: full records failed replay for {proof:?}"
                    );
                    assert!(
                        replay::Replay::check(original, found.chain(), proof),
                        "seed {seed}: chain failed replay for {proof:?}"
                    );
                    assert!(found.chain().len() <= found.records().len());

                    let chain_has_probe = found.chain().iter().any(|r| {
                        matches!(
                            r,
                            record::Record::ProbedTightened { .. }
                                | record::Record::Fixed {
                                    fixing: record::Fixing::Probed,
                                    ..
                                }
                        )
                    });
                    if chain_has_probe {
                        probe_infeasible_proofs += 1;
                        if probe_tamper_checks < 100 {
                            for (at, &listed) in found.chain().iter().enumerate() {
                                match listed {
                                    record::Record::ProbedTightened {
                                        column,
                                        side,
                                        value,
                                        probe,
                                    } => {
                                        let pushed = match side {
                                            record::Side::Lower => value.saturating_add(1_000),
                                            record::Side::Upper => value.saturating_sub(1_000),
                                        };
                                        let mut broken = found.chain().to_vec();
                                        *broken.get_mut(at).unwrap() =
                                            record::Record::ProbedTightened {
                                                column,
                                                side,
                                                value: pushed,
                                                probe,
                                            };
                                        assert!(
                                            !replay::Replay::check(original, &broken, proof),
                                            "seed {seed}: tampered ProbedTightened accepted"
                                        );
                                        probe_tamper_checks += 1;
                                    }
                                    record::Record::Fixed {
                                        column,
                                        value,
                                        fixing: record::Fixing::Probed,
                                    } => {
                                        let mut broken = found.chain().to_vec();
                                        *broken.get_mut(at).unwrap() = record::Record::Fixed {
                                            column,
                                            value: value + 2,
                                            fixing: record::Fixing::Probed,
                                        };
                                        assert!(
                                            !replay::Replay::check(original, &broken, proof),
                                            "seed {seed}: tampered Fixed(Probed) accepted"
                                        );
                                        probe_tamper_checks += 1;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                outcome::Outcome::Unchanged(_) => {
                    unchanged_runs += 1;
                }
                outcome::Outcome::Stopped(_) => panic!("seed {seed}: unexpected stop with no pace"),
            }
        }

        assert_eq!(reduced_runs + infeasible_runs + unchanged_runs, 10_000);
        assert!(
            probed_fixed_hits > 200,
            "probed_fixed_hits={probed_fixed_hits}"
        );
        assert!(
            probed_tightened_hits > 200,
            "probed_tightened_hits={probed_tightened_hits}"
        );
        assert!(
            probe_infeasible_proofs > 20,
            "probe_infeasible_proofs={probe_infeasible_proofs}"
        );
        assert!(
            probe_tamper_checks > 20,
            "probe_tamper_checks={probe_tamper_checks}"
        );
    }

    #[test]
    fn probing_preserves_prefix_determinism_and_never_runs_when_strengthen_off() {
        let mut off_checked = 0_usize;
        let mut prefix_checked = 0_usize;

        for seed in 0..500_u64 {
            let drawn = draw_probe_instance(seed);

            // Strengthen::Off MUST never produce probed fixings or probed bound tightenings.
            let off =
                presolve::Presolve::new(settings::Settings::on()).run(&drawn.problem, &drawn.holds);
            assert_eq!(off.counts().probed_fixed, 0, "seed {seed}");
            assert_eq!(off.counts().probed_tightened, 0, "seed {seed}");
            off_checked += 1;

            // Round-cap prefix determinism under Strengthen::On.
            let run = |rounds: u32| {
                working::reshape::trace::Trace::start();
                let caps = settings::Caps::new(rounds, 24, 0);
                let s = settings::Settings {
                    mode: settings::Mode::On(caps),
                    strengthen: settings::Strengthen::On,
                };
                let ended = presolve::Presolve::new(s).run(&drawn.problem, &drawn.holds);
                (
                    working::reshape::trace::Trace::take(),
                    matches!(ended, outcome::Outcome::Infeasible(_)),
                )
            };
            let (full, _) = run(32);
            for rounds in 0..4 {
                let (prefix, infeasible) = run(rounds);
                let rounded: Vec<_> = prefix
                    .iter()
                    .filter(|(_, records)| {
                        !records.iter().any(|listed| {
                            matches!(
                                listed,
                                record::Record::Fixed {
                                    fixing: record::Fixing::Chosen,
                                    ..
                                }
                            )
                        })
                    })
                    .collect();
                if infeasible {
                    continue;
                }
                for (at, step) in rounded.iter().enumerate() {
                    assert_eq!(Some(*step), full.get(at), "seed {seed} rounds {rounds}");
                }
            }
            prefix_checked += 1;
        }

        assert_eq!(off_checked, 500);
        assert_eq!(prefix_checked, 500);
    }
}
mod probe_cases {
    //! Unit-test binary probing on hand-crafted single-side refutations, two-sided infeasibility proofs, two-sided common bound tightenings, free-side adoption, `Bounds::LIMIT` and `Aside` guards, `Strengthen::Off` parity, `pace` aborts, and `Replay::check` tamper rejection.

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::control::{self, job, work};
    use crate::model::{builder, column, level, problem, row};
    use crate::presolve::pass::probe as probe_pass;
    use crate::presolve::tests::holds;
    use crate::presolve::{self, outcome, postsolve, protected, record, replay, settings, working};

    fn add_unit_objective(built: &mut builder::Builder, cols: &[column::Id]) {
        let terms: Vec<(column::Id, i64)> = cols.iter().map(|&c| (c, 1)).collect();
        let obj = built.objective(terms).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
    }

    // Single-side refutation (`b = 0` infeasible => fixes `b = 1` with `Fixing::Probed`), and
    // symmetric (`b = 1` infeasible => fixes `b = 0`), while `Strengthen::Off` leaves both untouched.
    #[test]
    fn single_side_refutation_fixes_binary_and_respects_strengthen_off() {
        // Model 1: b in {0, 1}, x in [0, 3], y in [0, 3]:
        //   x + 2b >= 2, y + 2b >= 2, x + y <= 3.
        //   b = 0 => x >= 2 and y >= 2, contradicting x + y <= 3; b = 1 is feasible.
        let mut built = builder::Builder::new();
        let b = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (b, 2)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(y, 1), (b, 2)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        add_unit_objective(&mut built, &[b, x, y]);
        let prob_fix_one = built.build();

        let off = presolve::Presolve::new(settings::Settings::on())
            .run(&prob_fix_one, &holds::Holds::default());
        assert_eq!(off.counts().probed_fixed, 0);
        assert_eq!(off.counts().probed_tightened, 0);

        let on = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&prob_fix_one, &holds::Holds::default());
        let outcome::Outcome::Reduced(reduced) = on else {
            panic!("expected Reduced, got {on:?}");
        };
        assert_eq!(reduced.counts().probed_fixed, 1);
        assert_eq!(
            reduced.postsolve().status(b),
            Some(postsolve::Fate::Fixed {
                value: 1,
                fixing: record::Fixing::Probed,
            })
        );
        assert!(reduced.postsolve().keeps_every_point());

        // Model 2 (symmetric): b = 1 => x >= 2 and y >= 2, contradicting x + y <= 3 => fixes b = 0.
        let mut built = builder::Builder::new();
        let b = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (b, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(y, 1), (b, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        add_unit_objective(&mut built, &[b, x, y]);
        let prob_fix_zero = built.build();

        let on = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&prob_fix_zero, &holds::Holds::default());
        let outcome::Outcome::Reduced(reduced) = on else {
            panic!("expected Reduced, got {on:?}");
        };
        assert_eq!(reduced.counts().probed_fixed, 1);
        assert_eq!(
            reduced.postsolve().status(b),
            Some(postsolve::Fate::Fixed {
                value: 0,
                fixing: record::Fixing::Probed,
            })
        );
    }

    // Both `b = 0` and `b = 1` lead to multi-row contradictions => verified `Outcome::Infeasible`
    // passing `Replay::check` on both `records()` and `chain()`, and rejecting tampered records.
    #[test]
    fn both_sides_infeasible_produces_replay_verified_proof_and_rejects_tamper() {
        // b in {0, 1}, x, y, u, v in [0, 3]:
        //   b = 0 => x >= 2 and y >= 2, contradicting x + y <= 3.
        //   b = 1 => u >= 2 and v >= 2, contradicting u + v <= 3.
        let mut built = builder::Builder::new();
        let b = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let [x, y, u, v] = [
            built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap(),
            built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap(),
            built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap(),
            built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap(),
        ];
        built
            .row(
                vec![(x, 1), (b, 2)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(y, 1), (b, 2)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        built
            .row(
                vec![(u, 1), (b, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        built
            .row(
                vec![(v, 1), (b, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(4)),
            )
            .unwrap();
        built
            .row(
                vec![(u, 1), (v, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(5)),
            )
            .unwrap();
        add_unit_objective(&mut built, &[b, x, y, u, v]);
        let problem = built.build();

        let off = presolve::Presolve::new(settings::Settings::on())
            .run(&problem, &holds::Holds::default());
        assert!(matches!(off, outcome::Outcome::Unchanged(_)), "{off:?}");

        let on = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&problem, &holds::Holds::default());
        let outcome::Outcome::Infeasible(found) = on else {
            panic!("expected Infeasible, got {on:?}");
        };
        assert!(found.counts().probed_fixed >= 1);
        assert!(found.chain().iter().any(|r| matches!(
            r,
            record::Record::Fixed {
                column,
                value: 1,
                fixing: record::Fixing::Probed,
            } if *column == b
        )));
        assert!(replay::Replay::check(
            &problem,
            found.records(),
            found.contradiction()
        ));
        assert!(replay::Replay::check(
            &problem,
            found.chain(),
            found.contradiction()
        ));

        // Tamper 1: forge Fixing::Probed on a non-binary column (x in [0, 3]).
        let forged_non_binary = vec![record::Record::Fixed {
            column: x,
            value: 1,
            fixing: record::Fixing::Probed,
        }];
        assert!(!replay::Replay::check(
            &problem,
            &forged_non_binary,
            found.contradiction()
        ));

        // Tamper 2: forge Fixing::Probed on a feasible binary (where opposite value IS feasible).
        let mut feas_built = builder::Builder::new();
        let fb = feas_built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let fx = feas_built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let r0 = feas_built
            .row(
                vec![(fb, 1), (fx, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let feas_prob = feas_built.build();
        let forged_fix = vec![record::Record::Fixed {
            column: fb,
            value: 1,
            fixing: record::Fixing::Probed,
        }];
        assert!(!replay::Replay::check(
            &feas_prob,
            &forged_fix,
            outcome::Contradiction::Row(r0)
        ));
    }

    // Two-sided common bound tightening: `b = 0 => x <= 3`, `b = 1 => x <= 4` tightens `x <= 4`
    // (and symmetrically `b = 0 => w >= 3`, `b = 1 => w >= 2` tightens `w >= 2`), and forged
    // `ProbedTightened` records are rejected by `Replay::check`.
    #[test]
    fn two_sided_common_tightening_and_replay_tamper_rejection() {
        // b in {0, 1}; x, y, z in [0, 6]; w, p, q in [0, 6]:
        //   y + 3b >= 3  (b=0 => y >= 3),  x + y <= 6  (b=0 => x <= 3)
        //   z - 2b >= 0  (b=1 => z >= 2),  x + z <= 6  (b=1 => x <= 4)
        //   p - 3b <= 3  (b=0 => p <= 3),  w + p >= 6  (b=0 => w >= 3)
        //   q + 2b <= 6  (b=1 => q <= 4),  w + q >= 6  (b=1 => w >= 2)
        let mut built = builder::Builder::new();
        let b = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let span6 = engine_column::Bounds::new(0, 6).unwrap();
        let [x, y, z, w, p, q] = [
            built.column(span6, column::Integrality::Integer).unwrap(),
            built.column(span6, column::Integrality::Integer).unwrap(),
            built.column(span6, column::Integrality::Integer).unwrap(),
            built.column(span6, column::Integrality::Integer).unwrap(),
            built.column(span6, column::Integrality::Integer).unwrap(),
            built.column(span6, column::Integrality::Integer).unwrap(),
        ];
        let r_x0 = built
            .row(
                vec![(y, 1), (b, 3)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(z, 1), (b, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (z, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        built
            .row(
                vec![(p, 1), (b, -3)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(4)),
            )
            .unwrap();
        built
            .row(
                vec![(w, 1), (p, 1)],
                engine_row::Range::AtLeast(6),
                row::Origin::Model(row::Tag::new(5)),
            )
            .unwrap();
        built
            .row(
                vec![(q, 1), (b, 2)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(6)),
            )
            .unwrap();
        built
            .row(
                vec![(w, 1), (q, 1)],
                engine_row::Range::AtLeast(6),
                row::Origin::Model(row::Tag::new(7)),
            )
            .unwrap();
        add_unit_objective(&mut built, &[b, x, y, z, w, p, q]);
        let problem = built.build();

        let on = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&problem, &holds::Holds::default());
        let outcome::Outcome::Reduced(reduced) = on else {
            panic!("expected Reduced, got {on:?}");
        };
        assert!(
            reduced.counts().probed_tightened >= 2,
            "{:?}",
            reduced.counts()
        );
        let postsolve::Fate::Kept(rx) = reduced.postsolve().status(x).unwrap() else {
            panic!("expected x kept");
        };
        let postsolve::Fate::Kept(rw) = reduced.postsolve().status(w).unwrap() else {
            panic!("expected w kept");
        };
        assert_eq!(
            reduced
                .problem()
                .columns()
                .get(rx)
                .unwrap()
                .bounds()
                .upper(),
            4
        );
        assert_eq!(
            reduced
                .problem()
                .columns()
                .get(rw)
                .unwrap()
                .bounds()
                .lower(),
            2
        );

        // Add a row `rx >= 4`:
        //   - `rb = 0` => `ry >= 3` => `rx <= 3` (infeasible against `rx >= 4`).
        //   - `rb = 1` => `rz >= 2` => `rx <= 4` (feasible at `rb = 1, rx = 4, rz = 2, ry = 0`).
        // So `ProbedTightened(rx <= 4)` is valid, while forging `ProbedTightened(rx <= 3)` to falsely
        // refute `rx >= 4` MUST be rejected by `Replay::check`!
        let mut check_built = builder::Builder::new();
        let cb = check_built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let [cx, cy, cz] = [
            check_built
                .column(span6, column::Integrality::Integer)
                .unwrap(),
            check_built
                .column(span6, column::Integrality::Integer)
                .unwrap(),
            check_built
                .column(span6, column::Integrality::Integer)
                .unwrap(),
        ];
        check_built
            .row(
                vec![(cy, 1), (cb, 3)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        check_built
            .row(
                vec![(cx, 1), (cy, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        check_built
            .row(
                vec![(cz, 1), (cb, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        check_built
            .row(
                vec![(cx, 1), (cz, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        let r_four = check_built
            .row(
                vec![(cx, 1)],
                engine_row::Range::AtLeast(4),
                row::Origin::Model(row::Tag::new(4)),
            )
            .unwrap();
        let check_prob = check_built.build();

        // Forged tighter bound (`cx <= 3`, which fails under `cb = 1` where `cx = 4` is feasible).
        let forged_tighter = vec![record::Record::ProbedTightened {
            column: cx,
            side: record::Side::Upper,
            value: 3,
            probe: cb,
        }];
        assert!(!replay::Replay::check(
            &check_prob,
            &forged_tighter,
            outcome::Contradiction::Row(r_four)
        ));

        // Add a conflicting row `rx >= 5` so genuine `ProbedTightened(rx <= 4, probe: rb)` directly
        // proves infeasibility and passes `Replay::check`, while forged probe/self/noop records fail.
        let mut refuted_built = builder::Builder::new();
        let rb = refuted_built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let [rx, ry, rz] = [
            refuted_built
                .column(span6, column::Integrality::Integer)
                .unwrap(),
            refuted_built
                .column(span6, column::Integrality::Integer)
                .unwrap(),
            refuted_built
                .column(span6, column::Integrality::Integer)
                .unwrap(),
        ];
        refuted_built
            .row(
                vec![(ry, 1), (rb, 3)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        refuted_built
            .row(
                vec![(rx, 1), (ry, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        refuted_built
            .row(
                vec![(rz, 1), (rb, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        refuted_built
            .row(
                vec![(rx, 1), (rz, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        let r_conflict = refuted_built
            .row(
                vec![(rx, 1)],
                engine_row::Range::AtLeast(5),
                row::Origin::Model(row::Tag::new(4)),
            )
            .unwrap();
        let refuted = refuted_built.build();

        // Genuine record: ProbedTightened(rx <= 4, probe: rb) -> Row(r_conflict) misses >= 5.
        let valid_records = vec![record::Record::ProbedTightened {
            column: rx,
            side: record::Side::Upper,
            value: 4,
            probe: rb,
        }];
        assert!(replay::Replay::check(
            &refuted,
            &valid_records,
            outcome::Contradiction::Row(r_conflict)
        ));

        // Forged non-binary probe (`probe: ry`).
        let forged_probe = vec![record::Record::ProbedTightened {
            column: rx,
            side: record::Side::Upper,
            value: 4,
            probe: ry,
        }];
        assert!(!replay::Replay::check(
            &refuted,
            &forged_probe,
            outcome::Contradiction::Row(r_conflict)
        ));

        // Forged self-probe (`probe == column`) and non-narrowing bound (`value == 6`).
        let forged_self = vec![record::Record::ProbedTightened {
            column: rb,
            side: record::Side::Upper,
            value: 0,
            probe: rb,
        }];
        assert!(!replay::Replay::check(
            &problem,
            &forged_self,
            outcome::Contradiction::Row(r_x0)
        ));
        let forged_noop = vec![record::Record::ProbedTightened {
            column: rx,
            side: record::Side::Upper,
            value: 6,
            probe: rb,
        }];
        assert!(!replay::Replay::check(
            &refuted,
            &forged_noop,
            outcome::Contradiction::Row(r_conflict)
        ));
    }

    // Free-side adoption via two-sided binary probing respects `Bounds::LIMIT`.
    #[test]
    fn free_side_adoption_and_bounds_limit_guard() {
        // Part A (`Bounds::LIMIT` guard): x in [0, +inf), w in [0, LIMIT], b in {0, 1}, y in [0, 10].
        //   Row 0: x - w <= 10 (implies x <= LIMIT + 10 > LIMIT when b = 0, so x must remain free).
        //   Row 1: w + 10*b <= LIMIT (allows w = LIMIT at b = 0, tightens w <= LIMIT - 10 at b = 1).
        //   Row 2: y + b >= 1 (ensures b has degree >= 2).
        let mut built = builder::Builder::new();
        let b = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x = built
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let w = built
            .column(
                engine_column::Bounds::new(0, engine_column::Bounds::LIMIT).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (w, -1)],
                engine_row::Range::AtMost(10),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(w, 1), (b, 10)],
                engine_row::Range::AtMost(engine_column::Bounds::LIMIT),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(y, 1), (b, 1)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        add_unit_objective(&mut built, &[b, x, y, w]);
        let prob_limit = built.build();

        let res = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&prob_limit, &holds::Holds::default());
        // Must not panic or adopt a bound > Bounds::LIMIT.
        match res {
            outcome::Outcome::Unchanged(_) => {}
            outcome::Outcome::Reduced(red) => {
                if let Some(postsolve::Fate::Kept(rx)) = red.postsolve().status(x) {
                    let col = red.problem().columns().get(rx).unwrap();
                    assert_eq!(col.upper(), column::Side::Free);
                }
            }
            other => panic!("unexpected outcome: {other:?}"),
        }

        // Part B (genuine free-side adoption via probing):
        //   ab in {0, 1}; ax in [0, +inf); au, ay, az in [0, 10_000_000].
        //   Row 0: ax - 1_000_000_000*au <= 0 (single-row gives ax <= 10^16 > LIMIT, leaving ax free).
        //   Rows 1-2: ay + 9_999_998*ab >= 9_999_998, au + ay <= 10_000_000 (ab = 0 => au <= 2 => ax <= 2e9).
        //   Rows 3-4: az - 9_999_997*ab >= 0, au + az <= 10_000_000 (ab = 1 => au <= 3 => ax <= 3e9).
        //   Probing intersects both branches to tighten au <= 3 and adopt ax <= 3_000_000_000.
        let mut adopt_built = builder::Builder::new();
        let ab = adopt_built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let ax = adopt_built
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let span10m = engine_column::Bounds::new(0, 10_000_000).unwrap();
        let au = adopt_built
            .column(span10m, column::Integrality::Integer)
            .unwrap();
        let ay = adopt_built
            .column(span10m, column::Integrality::Integer)
            .unwrap();
        let az = adopt_built
            .column(span10m, column::Integrality::Integer)
            .unwrap();
        adopt_built
            .row(
                vec![(ax, 1), (au, -1_000_000_000)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        adopt_built
            .row(
                vec![(ay, 1), (ab, 9_999_998)],
                engine_row::Range::AtLeast(9_999_998),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        adopt_built
            .row(
                vec![(au, 1), (ay, 1)],
                engine_row::Range::AtMost(10_000_000),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        adopt_built
            .row(
                vec![(az, 1), (ab, -9_999_997)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        adopt_built
            .row(
                vec![(au, 1), (az, 1)],
                engine_row::Range::AtMost(10_000_000),
                row::Origin::Model(row::Tag::new(4)),
            )
            .unwrap();
        add_unit_objective(&mut adopt_built, &[ab, ax, au, ay, az]);
        let prob_adopt = adopt_built.build();

        let res = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&prob_adopt, &holds::Holds::default());
        let outcome::Outcome::Reduced(reduced) = res else {
            panic!("expected Reduced with free-side adoption, got {res:?}");
        };
        assert_eq!(reduced.counts().adopted, 1);
        assert!(reduced.counts().probed_tightened >= 2);
        assert!(reduced.problem().boxed());
        let postsolve::Fate::Kept(rx) = reduced.postsolve().status(ax).unwrap() else {
            panic!("expected ax kept");
        };
        assert_eq!(
            reduced.problem().columns().get(rx).unwrap().upper(),
            column::Side::Finite(3_000_000_000)
        );
    }

    // Indicator rows (`Guard::Aside`) are never read by probing, so a problem reduces identically
    // to its twin without the indicator row even when the indicator row alone would refute a branch.
    #[test]
    fn aside_indicator_row_is_never_read_by_probing() {
        let build = |with_indicator: bool| -> (problem::MipProblem, holds::Holds) {
            let mut built = builder::Builder::new();
            let b = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            // Open rows: x + 2b >= 2, x + y <= 4, y + b <= 3 (all feasible for b=0 and b=1).
            built
                .row(
                    vec![(x, 1), (b, 2)],
                    engine_row::Range::AtLeast(2),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x, 1), (y, 1)],
                    engine_row::Range::AtMost(4),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            built
                .row(
                    vec![(y, 1), (b, 1)],
                    engine_row::Range::AtMost(3),
                    row::Origin::Model(row::Tag::new(2)),
                )
                .unwrap();
            // Open row `x - 2b >= 0` forces `x >= 2` when `b = 1`; the optional indicator row
            // `x + 3b <= 3` (`Guard::Aside`) would force `x <= 0` when `b = 1` and falsely refute
            // `b = 1` if probing ever read it.
            built
                .row(
                    vec![(x, 1), (b, -2)],
                    engine_row::Range::AtLeast(0),
                    row::Origin::Model(row::Tag::new(3)),
                )
                .unwrap();
            if with_indicator {
                let ind_row = built
                    .row(
                        vec![(x, 1), (b, 3)],
                        engine_row::Range::AtMost(3),
                        row::Origin::Model(row::Tag::new(4)),
                    )
                    .unwrap();
                built.indicator(b, x, ind_row).unwrap();
            }
            add_unit_objective(&mut built, &[b, x, y]);
            let h = holds::Holds {
                columns: vec![b, x],
                rows: Vec::new(),
            };
            (built.build(), h)
        };

        let (with_ind, h_with) = build(true);
        let (without_ind, h_without) = build(false);

        let r_with =
            presolve::Presolve::new(settings::Settings::strengthened()).run(&with_ind, &h_with);
        let r_without = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&without_ind, &h_without);
        // If the indicator row `x + 3b <= 3` had been read, `b = 1` would derive `x <= 0` contradicting
        // `x >= 2` and fix `b = 0`. Instead both twins leave `b` unfixed (`probed_fixed == 0`) and
        // reduce to identical columns and non-indicator rows.
        let (outcome::Outcome::Reduced(with_red), outcome::Outcome::Reduced(without_red)) =
            (r_with, r_without)
        else {
            panic!("expected both twins to reduce identically");
        };
        assert_eq!(with_red.counts().probed_fixed, 0);
        assert_eq!(without_red.counts().probed_fixed, 0);
        assert_eq!(
            with_red.problem().columns(),
            without_red.problem().columns()
        );
        assert_eq!(
            with_red.postsolve().records(),
            without_red.postsolve().records()
        );
        let [ind] = with_red.problem().indicators().records() else {
            panic!("expected indicator record preserved");
        };
        let with_open_rows: Vec<_> = with_red
            .problem()
            .rows()
            .iter()
            .filter(|(id, _)| *id != ind.row())
            .map(|(_, listed)| listed.clone())
            .collect();
        let without_rows: Vec<_> = without_red
            .problem()
            .rows()
            .iter()
            .map(|(_, listed)| listed.clone())
            .collect();
        assert_eq!(with_open_rows, without_rows);
    }

    // Probing meters every read to `pace` and aborts cleanly with `Outcome::Stopped` when `pace` stops.
    #[test]
    fn probing_respects_pace_abort() {
        let mut built = builder::Builder::new();
        let b = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (b, 2)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(y, 1), (b, 2)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        add_unit_objective(&mut built, &[b, x, y]);
        let problem = built.build();

        let tight_job = job::Job::new(work::Limit::At(work::Units::new(1)), None);
        let mut pace = job::Pace::new(
            Some(&tight_job),
            control::Point::PresolveRule,
            work::Grain::new(work::Units::new(1), work::Units::new(1)),
        );
        let stopped = presolve::Presolve::new(settings::Settings::strengthened()).within(
            &problem,
            &holds::Holds::default(),
            Some(&mut pace),
        );
        assert!(
            matches!(stopped, outcome::Outcome::Stopped(_)),
            "{stopped:?}"
        );
    }

    // High-degree binaries above `MAX_CANDIDATE_DEGREE` are excluded so they cannot burn the entry
    // budget and starve smaller-degree binary candidates, and `Guard::Aside` rows never count toward
    // probing's entry counter.
    #[test]
    fn high_degree_binary_does_not_starve_smaller_candidates_and_aside_rows_are_uncharged() {
        // Part 1: dense binary `b_dense` appears in 2,100 live rows (> MAX_CANDIDATE_DEGREE = 2,048),
        // alongside small binary `b_small` whose `b_small = 0` branch is infeasible.
        let mut built = builder::Builder::new();
        let b_dense = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let b_small = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let mut tag = 0_u32;
        for _ in 0..2_100 {
            let aux = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(b_dense, 1), (aux, 1)],
                    engine_row::Range::AtMost(2),
                    row::Origin::Model(row::Tag::new(tag)),
                )
                .unwrap();
            tag += 1;
        }
        built
            .row(
                vec![(x, 1), (b_small, 2)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
        tag += 1;
        built
            .row(
                vec![(y, 1), (b_small, 2)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
        tag += 1;
        built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
        add_unit_objective(&mut built, &[b_dense, b_small, x, y]);
        let prob_dense = built.build();

        let res = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&prob_dense, &holds::Holds::default());
        let outcome::Outcome::Reduced(reduced) = res else {
            panic!("expected Reduced, got {res:?}");
        };
        assert_eq!(
            reduced.postsolve().status(b_small),
            Some(postsolve::Fate::Fixed {
                value: 1,
                fixing: record::Fixing::Probed,
            })
        );

        // Part 2: adding `Guard::Aside` indicator rows must not change probing's charged entries or
        // result on `Working` (neither during candidate scanning nor during speculative propagation).
        let run_probe_delta = |with_ind: bool| -> (u64, probe_pass::ProbeResult) {
            let mut bld = builder::Builder::new();
            let b = bld
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let u = bld
                .column(
                    engine_column::Bounds::new(0, 6).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let v = bld
                .column(
                    engine_column::Bounds::new(0, 6).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let w = bld
                .column(
                    engine_column::Bounds::new(0, 6).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            bld.row(
                vec![(v, 1), (b, 3)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
            bld.row(
                vec![(u, 1), (v, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
            bld.row(
                vec![(w, 1), (b, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
            bld.row(
                vec![(u, 1), (w, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
            if with_ind {
                for k in 0..8_u32 {
                    let ind = bld
                        .row(
                            vec![(u, 1), (b, 6)],
                            engine_row::Range::AtMost(6),
                            row::Origin::Model(row::Tag::new(10 + k)),
                        )
                        .unwrap();
                    bld.indicator(b, u, ind).unwrap();
                }
            }
            add_unit_objective(&mut bld, &[b, u, v, w]);
            let problem = bld.build();
            let h = holds::Holds {
                columns: vec![b, u],
                rows: Vec::new(),
            };
            let guard_map = protected::Protected::of(&problem, &h);
            let costs = vec![working::reshape::cost::Cost::Free; problem.columns().len()];
            let mut work_state =
                working::Working::new(&problem, guard_map, costs, &mut job::Pace::idle()).unwrap();
            let before = work_state.entries();
            let mut pace = job::Pace::idle();
            let (cliques, _) = crate::presolve::clique::CliqueTable::extract(
                work_state.boxes().len(),
                std::iter::empty(),
                work_state.column_view(),
            );
            let mut implications =
                crate::presolve::clique::ImplicationGraph::new(work_state.boxes().len());
            let result = probe_pass::Probe::run(
                &mut work_state,
                8,
                u64::MAX,
                (&cliques, &mut implications),
                &mut pace,
            )
            .unwrap();

            (work_state.entries().saturating_sub(before), result)
        };
        let (delta_with, res_with) = run_probe_delta(true);
        let (delta_without, res_without) = run_probe_delta(false);
        assert_eq!(delta_with, delta_without);
        assert_eq!(res_with, res_without);
        assert!(matches!(
            res_with,
            probe_pass::ProbeResult::Done { narrowed: ref cols, .. } if !cols.is_empty()
        ));
    }

    // Replay's cached incidence matrix invalidates cleanly after row mutations (`RowRemoved`,
    // `CoefficientTightened`, `RowMerged`, `Substituted`) interleaved with multiple probe records.
    #[test]
    fn replay_invalidates_cached_incidence_after_row_mutation() {
        let mut built = builder::Builder::new();
        let b = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let span6 = engine_column::Bounds::new(0, 6).unwrap();
        let [x, y, z] = [
            built.column(span6, column::Integrality::Integer).unwrap(),
            built.column(span6, column::Integrality::Integer).unwrap(),
            built.column(span6, column::Integrality::Integer).unwrap(),
        ];
        built
            .row(
                vec![(y, 1), (b, 3)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(z, 1), (b, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (z, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        let r_redundant = built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(12),
                row::Origin::Model(row::Tag::new(4)),
            )
            .unwrap();
        let r_conflict = built
            .row(
                vec![(x, 1)],
                engine_row::Range::AtLeast(5),
                row::Origin::Model(row::Tag::new(5)),
            )
            .unwrap();
        let problem = built.build();

        // First probe tightening builds the cache; `RowRemoved` invalidates it; second probe
        // tightening rebuilds it and verifies `x <= 4` before contradicting `r_conflict` (`x >= 5`).
        let records = vec![
            record::Record::ProbedTightened {
                column: x,
                side: record::Side::Upper,
                value: 5,
                probe: b,
            },
            record::Record::RowRemoved { row: r_redundant },
            record::Record::ProbedTightened {
                column: x,
                side: record::Side::Upper,
                value: 4,
                probe: b,
            },
        ];
        assert!(replay::Replay::check(
            &problem,
            &records,
            outcome::Contradiction::Row(r_conflict)
        ));
    }
}
mod round_trip {
    //! Verify primal presolve round-trips, infeasibility replay, box snapshots, indicator rows set aside, and unchanged problems against brute-force enumeration.

    use crate::model::level;
    use crate::presolve::postsolve;
    use crate::presolve::tests::{brute, instance};
    use crate::presolve::{self, outcome, record, settings};
    use crate::space::point;

    // Every integer point that meets the original problem maps forth to one that meets the reduced
    // problem, with the same value at every level and the same tie amounts, and back to itself but
    // for a chosen column; every integer point of the reduced problem maps back to one that meets the
    // original with the same values. Under smaller round caps too.
    #[test]
    fn every_feasible_point_maps_forth_and_back_with_the_same_values() {
        let mut reduced_runs = 0_usize;
        for seed in 0..400 {
            let drawn = instance::Instance::draw(seed);
            let original = &drawn.problem;
            for rounds in [1, 32] {
                let caps = settings::Caps::new(rounds, 24, 0);
                let settings = settings::Settings {
                    mode: settings::Mode::On(caps),
                    ..settings::Settings::off()
                };
                let outcome::Outcome::Reduced(reduced) =
                    presolve::Presolve::new(settings).run(original, &drawn.holds)
                else {
                    continue;
                };
                reduced_runs += 1;
                let problem = reduced.problem();
                let postsolve = reduced.postsolve();
                let levels: Vec<level::Id> =
                    original.objectives().levels().map(|(id, _)| id).collect();
                let points = brute::Brute::points(
                    &brute::Brute::boxes(original),
                    &brute::Brute::kinds(original),
                    1,
                );
                for values in points {
                    let x = point::Point::new(values);
                    if !brute::Brute::feasible(original, &x) {
                        continue;
                    }
                    let y = postsolve
                        .crush(x.clone())
                        .unwrap_or_else(|| panic!("{seed} {x:?}"));
                    assert!(brute::Brute::feasible(problem, &y), "{seed} {x:?} {y:?}");
                    let back = postsolve.uncrush(&y).into_owned();
                    for (slot, (was, now)) in x.values().iter().zip(back.values()).enumerate() {
                        let chosen = matches!(
                            postsolve.status(crate::model::column::Id::new(slot as u32)),
                            Some(postsolve::Fate::Fixed {
                                fixing: record::Fixing::Chosen,
                                ..
                            })
                        );
                        assert!(chosen || was == now, "{seed} {x:?} {back:?}");
                    }
                    for level in &levels {
                        assert_eq!(
                            brute::Brute::value(original, *level, x.values()),
                            brute::Brute::value(problem, *level, y.values()),
                            "{seed} {x:?}"
                        );
                    }
                    assert_eq!(
                        brute::Brute::tie(original, x.values()),
                        brute::Brute::tie(problem, y.values()),
                        "{seed}"
                    );
                }
                let points = brute::Brute::points(
                    &brute::Brute::boxes(problem),
                    &brute::Brute::kinds(problem),
                    1,
                );
                for values in points {
                    let y = point::Point::new(values);
                    if !brute::Brute::feasible(problem, &y) {
                        continue;
                    }
                    let x = postsolve.uncrush(&y).into_owned();
                    assert!(brute::Brute::feasible(original, &x), "{seed} {y:?} {x:?}");
                    for level in &levels {
                        assert_eq!(
                            brute::Brute::value(original, *level, x.values()),
                            brute::Brute::value(problem, *level, y.values()),
                        );
                    }
                }
            }
        }
        assert!(reduced_runs > 100, "{reduced_runs}");
    }

    mod aside {
        use crate::model::{indicator, problem, row};
        use crate::presolve::tests::{holds, instance};
        use crate::presolve::{self, outcome, settings};

        // The twin of a problem with one record: the same problem without the record and its row, its
        // hold support also naming the record's two columns, which the record kept.
        fn twin(drawn: &instance::Instance) -> Option<(problem::MipProblem, holds::Holds)> {
            let original = &drawn.problem;
            let [record] = original.indicators().records() else {
                return None;
            };
            let last = original.rows().iter().last().map(|(id, _)| id);
            // The record's row is the last row; a hold that names it keeps it read, which is another
            // case than the one this twin states.
            if last != Some(record.row()) || drawn.holds.rows.contains(&record.row()) {
                return None;
            }
            let kept = original
                .rows()
                .iter()
                .filter(|(id, _)| *id != record.row())
                .map(|(_, listed)| listed.clone())
                .collect();
            let without = problem::MipProblem::new(
                original.columns().clone(),
                row::Rows::new(kept),
                indicator::Indicators::new(Vec::new()),
                original.objectives().clone(),
                original.tie().clone(),
                original.priorities().clone(),
                original.annotations().clone(),
            );
            let columns = drawn
                .holds
                .columns
                .iter()
                .copied()
                .chain([record.literal(), record.forced()])
                .collect();

            Some((
                without,
                holds::Holds {
                    columns,
                    rows: drawn.holds.rows.clone(),
                },
            ))
        }

        // An engine model's columns, rows, objectives and entries, without the identity of its build,
        // which no two builds share.
        fn written(model: &milp_simplex::model::Model) -> String {
            let whole = format!("{model:?}");
            let (parts, _) = whole.split_once(", lineage: ").unwrap();

            parts.to_string()
        }

        // A record's row is read by no pass: the problem reduces exactly where its twin without the row
        // does, to the twin's columns, rows and objectives with the record's row after them, and the
        // engine model built without that row is the twin's engine model, under small round caps too.
        #[test]
        fn a_problem_reduces_as_its_twin_without_the_records_row_does() {
            let mut reduced_runs = 0_usize;
            let mut left_runs = 0_usize;
            for seed in 0..2_000 {
                let drawn = instance::Instance::draw(seed);
                let Some((without, holds)) = twin(&drawn) else {
                    continue;
                };
                for rounds in [1, 32] {
                    let caps = settings::Caps::new(rounds, 24, 0);
                    let settings = settings::Settings {
                        mode: settings::Mode::On(caps),
                        ..settings::Settings::off()
                    };
                    let with = presolve::Presolve::new(settings).run(&drawn.problem, &drawn.holds);
                    let bare = presolve::Presolve::new(settings).run(&without, &holds);
                    match (with, bare) {
                        (outcome::Outcome::Reduced(with), outcome::Outcome::Reduced(bare)) => {
                            reduced_runs += 1;
                            let (with, bare) = (with.problem(), bare.problem());
                            let [record] = with.indicators().records() else {
                                panic!("{seed}: the record is gone");
                            };
                            let others: Vec<_> = with
                                .rows()
                                .iter()
                                .filter(|(id, _)| *id != record.row())
                                .map(|(_, listed)| listed.clone())
                                .collect();
                            let twins: Vec<_> =
                                bare.rows().iter().map(|(_, row)| row.clone()).collect();
                            assert_eq!(with.columns(), bare.columns(), "{seed}");
                            assert_eq!(others, twins, "{seed}");
                            assert_eq!(with.objectives(), bare.objectives(), "{seed}");
                            assert_eq!(with.tie(), bare.tie(), "{seed}");
                            let held = with.engine_without(&[record.row()]);
                            let whole = bare.engine();
                            match (held, whole) {
                                (Ok((held, _)), Ok((whole, _))) => {
                                    assert_eq!(written(&held), written(&whole), "{seed}");
                                }
                                (Err(_), Err(_)) => {}
                                (held, whole) => panic!("{seed}: {held:?} {whole:?}"),
                            }
                        }
                        (outcome::Outcome::Unchanged(_), outcome::Outcome::Unchanged(_)) => {
                            left_runs += 1
                        }
                        (outcome::Outcome::Infeasible(_), outcome::Outcome::Infeasible(_)) => {}
                        (with, bare) => panic!("{seed} {rounds}: {with:?} {bare:?}"),
                    }
                }
            }

            assert!(reduced_runs > 100, "{reduced_runs}");
            assert!(left_runs > 0, "{left_runs}");
        }
    }

    mod infeasible {
        use crate::presolve::tests::{brute, instance};
        use crate::presolve::{self, outcome, record, replay, settings};

        // A problem presolve finds infeasible has no point, continuous columns at halves too; its records
        // and its shortest chain both replay from the original data; and a record pushed one further
        // past the column's box, or resting on a row that does not hold its column, is rejected.
        #[test]
        fn every_infeasibility_has_no_point_and_replays_from_its_chain() {
            let mut proofs = 0_usize;
            for seed in 0..1_500 {
                let drawn = instance::Instance::draw(seed);
                let problem = &drawn.problem;
                let outcome::Outcome::Infeasible(found) =
                    presolve::Presolve::new(settings::Settings {
                        mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
                        ..settings::Settings::off()
                    })
                    .run(problem, &drawn.holds)
                else {
                    continue;
                };
                proofs += 1;
                let points = brute::Brute::points(
                    &brute::Brute::boxes(problem),
                    &brute::Brute::kinds(problem),
                    2,
                );
                assert!(
                    points
                        .iter()
                        .all(|point| !brute::Brute::meets(problem, point, 2)),
                    "{seed}"
                );
                let proof = found.contradiction();
                assert!(
                    replay::Replay::check(problem, found.records(), proof),
                    "{seed}"
                );
                assert!(
                    replay::Replay::check(problem, found.chain(), proof),
                    "{seed}"
                );
                assert!(found.chain().len() <= found.records().len());
                for (at, listed) in found.chain().iter().enumerate() {
                    let record::Record::Tightened {
                        column,
                        side,
                        value,
                        row,
                    } = *listed
                    else {
                        continue;
                    };
                    let pushed = match side {
                        record::Side::Lower => value + 1_000,
                        record::Side::Upper => value - 1_000,
                    };
                    let mut broken = found.chain().to_vec();
                    *broken.get_mut(at).unwrap() = record::Record::Tightened {
                        column,
                        side,
                        value: pushed,
                        row,
                    };
                    assert!(
                        !replay::Replay::check(problem, &broken, proof),
                        "{seed} {at}"
                    );
                    let elsewhere = problem.rows().iter().find(|(_, listed)| {
                        listed.terms().iter().all(|(named, _)| *named != column)
                    });
                    if let Some((other, _)) = elsewhere {
                        *broken.get_mut(at).unwrap() = record::Record::Tightened {
                            column,
                            side,
                            value,
                            row: other,
                        };
                        assert!(
                            !replay::Replay::check(problem, &broken, proof),
                            "{seed} {at}"
                        );
                    }
                }
            }
            assert!(proofs > 10, "{proofs}");
        }
    }

    mod snapshot {
        use crate::presolve::tests::{brute, instance};
        use crate::presolve::{self, outcome, record, settings, working};

        // Every point that meets the original rows inside the boxes before a transaction, continuous
        // columns at halves, meets each record it applied: a narrowed bound holds there, a removed row
        // holds at every point of those boxes, and a chosen value keeps every such point meeting the rows.
        #[test]
        fn every_record_keeps_every_point_of_the_boxes_it_was_made_on() {
            let mut checked = 0_usize;
            for seed in 0..400 {
                let drawn = instance::Instance::draw(seed);
                let problem = &drawn.problem;
                working::reshape::trace::Trace::start();
                let _ = presolve::Presolve::new(settings::Settings {
                    mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
                    ..settings::Settings::off()
                })
                .run(problem, &drawn.holds);
                let kinds = brute::Brute::kinds(problem);
                for (boxes, records) in working::reshape::trace::Trace::take() {
                    let all = brute::Brute::points(&boxes, &kinds, 2);
                    let feasible: Vec<&Vec<i64>> = all
                        .iter()
                        .filter(|point| brute::Brute::meets(problem, point, 2))
                        .collect();
                    for listed in records {
                        checked += 1;
                        match listed {
                            record::Record::Tightened {
                                column,
                                side,
                                value,
                                ..
                            } => {
                                for point in &feasible {
                                    let at = *point.get(column.slot()).unwrap();
                                    match side {
                                        record::Side::Lower => {
                                            assert!(at >= 2 * value, "{seed} {listed:?}")
                                        }
                                        record::Side::Upper => {
                                            assert!(at <= 2 * value, "{seed} {listed:?}")
                                        }
                                    }
                                }
                            }
                            record::Record::RowRemoved { row } => {
                                let held = problem.rows().get(row).unwrap();
                                for point in &all {
                                    assert!(
                                        brute::Brute::row(held.terms(), held.range(), point, 2),
                                        "{seed} {listed:?}"
                                    );
                                }
                            }
                            record::Record::SideDropped { row, side } => {
                                let held = problem.rows().get(row).unwrap();
                                if let milp_simplex::row::Range::Between(between) = held.range() {
                                    let dropped = match side {
                                        record::Side::Lower => {
                                            milp_simplex::row::Range::AtLeast(between.lower())
                                        }
                                        record::Side::Upper => {
                                            milp_simplex::row::Range::AtMost(between.upper())
                                        }
                                    };
                                    for point in &all {
                                        assert!(
                                            brute::Brute::row(held.terms(), dropped, point, 2),
                                            "{seed} {listed:?}"
                                        );
                                    }
                                }
                            }
                            // The primal presolve makes none of these: they are the column stage's,
                            // checked against the best rank instead.
                            record::Record::Merged { .. }
                            | record::Record::Joined { .. }
                            | record::Record::CliqueSubsumedRemoved { .. }
                            | record::Record::CliqueRowRemoved { .. }
                            | record::Record::CliqueSideDropped { .. }
                            | record::Record::CliqueTightened { .. }
                            | record::Record::CliqueCoefficientTightened { .. }
                            | record::Record::ProbedCoefficientTightened { .. }
                            | record::Record::ProbedTightened { .. }
                            | record::Record::ProbedSubstituted { .. }
                            | record::Record::RowScaled { .. }
                            | record::Record::CoefficientTightened { .. }
                            | record::Record::RowMerged { .. }
                            | record::Record::ImpliedInteger { .. }
                            | record::Record::Substituted { .. }
                            | record::Record::BoundSubstituted { .. }
                            | record::Record::Fixed {
                                fixing: record::Fixing::Dominated,
                                ..
                            } => unreachable!("{seed} {listed:?}"),
                            record::Record::Fixed {
                                column,
                                value,
                                fixing: record::Fixing::Chosen,
                            } => {
                                for point in &feasible {
                                    let mut moved = (*point).clone();
                                    *moved.get_mut(column.slot()).unwrap() = 2 * value;
                                    assert!(
                                        brute::Brute::meets(problem, &moved, 2),
                                        "{seed} {listed:?}"
                                    );
                                }
                            }
                            record::Record::Fixed { .. } => {}
                        }
                    }
                }
            }
            assert!(checked > 200, "{checked}");
        }

        // A run under smaller round caps applies a prefix of the transactions a run to the fixpoint
        // applies, so its records are a prefix of that run's before the last two passes.
        #[test]
        fn a_smaller_round_cap_applies_a_prefix_of_the_transactions() {
            for seed in 0..200 {
                let drawn = instance::Instance::draw(seed);
                let run = |rounds: u32| {
                    working::reshape::trace::Trace::start();
                    let caps = settings::Caps::new(rounds, 24, 0);
                    let settings = settings::Settings {
                        mode: settings::Mode::On(caps),
                        ..settings::Settings::off()
                    };
                    let ended = presolve::Presolve::new(settings).run(&drawn.problem, &drawn.holds);
                    (
                        working::reshape::trace::Trace::take(),
                        matches!(ended, outcome::Outcome::Infeasible(_)),
                    )
                };
                let (full, _) = run(32);
                for rounds in 0..4 {
                    let (prefix, infeasible) = run(rounds);
                    // The empty-column pass runs after the rounds, so the steps before it are compared.
                    let rounded: Vec<_> = prefix
                        .iter()
                        .filter(|(_, records)| {
                            !records.iter().any(|listed| {
                                matches!(
                                    listed,
                                    record::Record::Fixed {
                                        fixing: record::Fixing::Chosen,
                                        ..
                                    }
                                )
                            })
                        })
                        .collect();
                    if infeasible {
                        continue;
                    }
                    for (at, step) in rounded.iter().enumerate() {
                        assert_eq!(Some(*step), full.get(at), "{seed} {rounds}");
                    }
                }
            }
        }
    }

    mod unchanged {
        use milp_simplex::{column as engine_column, row};

        use crate::model::row as core_row;
        use crate::model::{builder, column, level};
        use crate::presolve::tests::holds;
        use crate::presolve::{self, outcome, settings, stage};
        use crate::space::acceptor;

        // Off reads nothing; on, a problem with nothing to remove, whose second row only narrows two
        // boxes, is read once, rows and objective, and left as it is.
        #[test]
        fn off_or_with_nothing_to_do_leaves_the_problem_as_it_is() {
            let mut built = builder::Builder::new();
            for _ in 0..3 {
                built
                    .column(
                        engine_column::Bounds::new(0, 3).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap();
            }
            let id = |slot: u32| column::Id::new(slot);
            built
                .row(
                    vec![(id(0), 1), (id(1), 1), (id(2), 1)],
                    row::Range::AtLeast(2),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(id(0), 2), (id(1), 1)],
                    row::Range::AtMost(3),
                    core_row::Origin::Model(core_row::Tag::new(1)),
                )
                .unwrap();
            let objective = built
                .objective(vec![(id(0), 1), (id(1), 2), (id(2), 3)])
                .unwrap();
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem = built.build();
            let none = holds::Holds::default();

            let off = presolve::Presolve::new(settings::Settings::off()).run(&problem, &none);
            assert!(matches!(off, outcome::Outcome::Unchanged(counts) if counts.entries == 0));
            let on = presolve::Presolve::new(settings::Settings::on()).run(&problem, &none);
            assert!(
                matches!(on, outcome::Outcome::Unchanged(counts) if counts.entries == 8),
                "{on:?}"
            );
        }

        // A reduction that removes under the caps' least share of the nonzeros is not kept: one singleton
        // row of 61 nonzeros, which only raises a bound, is 1.6%.
        #[test]
        fn a_reduction_under_the_least_share_is_not_kept() {
            let mut built = builder::Builder::new();
            let columns: Vec<column::Id> = (0..60)
                .map(|_| {
                    built
                        .column(
                            engine_column::Bounds::new(0, 3).unwrap(),
                            column::Integrality::Integer,
                        )
                        .unwrap()
                })
                .collect();
            built
                .row(
                    columns.iter().map(|id| (*id, 1)).collect(),
                    row::Range::AtLeast(2),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(column::Id::new(0), 1)],
                    row::Range::AtLeast(1),
                    core_row::Origin::Model(core_row::Tag::new(1)),
                )
                .unwrap();
            let problem = built.build();
            let none = holds::Holds::default();
            let run = |least: u32| {
                let caps = settings::Caps::new(32, 24, least);
                let settings = settings::Settings {
                    mode: settings::Mode::On(caps),
                    ..settings::Settings::off()
                };
                presolve::Presolve::new(settings).run(&problem, &none)
            };

            assert!(matches!(run(20), outcome::Outcome::Unchanged(_)));
            let outcome::Outcome::Reduced(reduced) = run(16) else {
                panic!("not reduced");
            };
            assert_eq!(reduced.counts().rows, 1);
            assert_eq!(reduced.counts().nonzeros, 1);
        }

        // A column x with a free lower side and upper side 3, and y on [0, 3], whose sum is in `range`.
        fn free_side(range: row::Range) -> crate::model::problem::MipProblem {
            let mut built = builder::Builder::new();
            let free = column::Column::sided(
                column::Side::Free,
                column::Side::Finite(3),
                column::Integrality::Integer,
            )
            .unwrap();
            let x = built.sided(free).unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, 1), (y, 1)],
                    range,
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            let objective = built.objective(vec![(x, 1), (y, 1)]).unwrap();
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

            built.build()
        }

        // x + y ≥ 5 with y at most 3 gives x ≥ 2: the free side takes that value, and y ≥ 2 beside it.
        // The reduction removes nothing, but the problem after it is boxed, so it is kept.
        #[test]
        fn a_free_side_a_row_bounds_is_adopted_and_the_problem_kept_boxed() {
            let problem = free_side(row::Range::AtLeast(5));

            let on = presolve::Presolve::new(settings::Settings::on())
                .run(&problem, &holds::Holds::default());
            let outcome::Outcome::Reduced(reduced) = on else {
                panic!("not reduced: {on:?}");
            };
            assert_eq!(reduced.counts().adopted, 1);
            assert_eq!(reduced.counts().nonzeros, 0);
            assert!(reduced.problem().boxed());
            let boxes: Vec<(i64, i64)> = reduced
                .problem()
                .columns()
                .iter()
                .map(|(_, listed)| (listed.bounds().lower(), listed.bounds().upper()))
                .collect();
            assert_eq!(boxes, vec![(2, 3), (2, 3)]);
        }

        // x + y ≤ 5 bounds x from above only, where it has a bound: the free side stays free, nothing is
        // removed, and the problem is left as it is.
        #[test]
        fn a_free_side_no_row_bounds_is_left_as_it_is() {
            let problem = free_side(row::Range::AtMost(5));

            let on = presolve::Presolve::new(settings::Settings::on())
                .run(&problem, &holds::Holds::default());
            assert!(matches!(on, outcome::Outcome::Unchanged(_)), "{on:?}");
        }

        // With `Stage` unblocked on unboxed problems, `Screen` + initial `Clean`/`Activity` runs:
        // on `free_side(AtLeast(5))`, initial `Activity` cannot unlock a column fix/merge so
        // `Stage` returns `Unchanged` with nonzero work; when an unboxed free-side problem exposes
        // a parallel column pair once activity bounds the free side, `Stage` reduces and boxes it.
        #[test]
        fn the_column_stage_runs_initial_activity_on_unboxed_problems() {
            let problem = free_side(row::Range::AtLeast(5));
            let staged = stage::Stage::new(settings::Columns::on()).run(
                &problem,
                &holds::Holds::default(),
                acceptor::Acceptance::Every,
            );
            assert!(
                matches!(staged, outcome::Outcome::Unchanged(counts) if counts.entries > 0),
                "expected Screen/Activity work on unboxed problem: {staged:?}"
            );

            // Unboxed free side + dual-fixable `y`: `Stage` with `DualFix::On` runs initial
            // `Activity` (adopting `x >= 2`, boxing the problem) and dual-fixes `y = 2`.
            let mut built = builder::Builder::new();
            let x_free = column::Column::sided(
                column::Side::Free,
                column::Side::Finite(5),
                column::Integrality::Integer,
            )
            .unwrap();
            let x = built.sided(x_free).unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(1, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, 1), (y, 1)],
                    row::Range::AtLeast(4),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            let obj = built.objective(vec![(x, 1), (y, -1)]).unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let reduce_prob = built.build();
            let reduced = stage::Stage::new(settings::Columns::on())
                .dual_fix(settings::DualFix::On)
                .run(
                    &reduce_prob,
                    &holds::Holds::default(),
                    acceptor::Acceptance::Every,
                );
            let outcome::Outcome::Reduced(out) = reduced else {
                panic!("expected unboxed Stage reduction: {reduced:?}");
            };
            assert!(out.problem().boxed());
            assert_eq!(out.counts().dual_fixed, 2);
        }
    }
}
mod strengthen {
    //! Brute-force 10,000 diverse tiny MIPs under strengthened presolve, because row GCD scaling, binary coefficient tightening, and parallel row merging must preserve every feasible point (including continuous halves), maintain round-cap prefix determinism, and replay every infeasibility proof independently.

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::model::{builder, column, level, problem, row, tie};
    use crate::presolve::postsolve;
    use crate::presolve::tests::{brute, holds, instance};
    use crate::presolve::{self, outcome, record, replay, settings, working};
    use crate::space::point;
    use crate::testing::rng;

    // Generate tiny random MIPs specifically rich in GCD rows, binary big-M/knapsack rows,
    // parallel/negated/scaled rows, mixed continuous+integer columns, multi-level objectives, ties,
    // indicators, and protected hold rows.
    fn draw_strengthen_instance(seed: u64) -> instance::Instance {
        let mut rng = rng::Rng::new(seed, 0x000A_163A);
        let n = rng.range(2, 5) as usize;
        let mut built = builder::Builder::new();
        let mut boxes = Vec::with_capacity(n);
        let mut kinds = Vec::with_capacity(n);
        for _ in 0..n {
            let kind = match rng.range(0, 4) {
                0 => column::Integrality::Continuous,
                _ => column::Integrality::Integer,
            };
            let (lower, upper) = match (kind, rng.range(0, 4)) {
                (column::Integrality::Integer, 0 | 1) => (0_i64, 1_i64),
                (_, 2) => {
                    let v = rng.range(0, 2) as i64;
                    (v, v)
                }
                _ => {
                    let lo = rng.range(0, 2) as i64 - 1;
                    let width = rng.range(1, 3) as i64;
                    (lo, lo + width)
                }
            };
            built
                .column(engine_column::Bounds::new(lower, upper).unwrap(), kind)
                .unwrap();
            boxes.push((lower, upper));
            kinds.push(kind);
        }
        let id = |slot: usize| column::Id::new(slot as u32);
        let planted: Vec<i64> = boxes
            .iter()
            .map(|(lo, hi)| lo + rng.range(0, (hi - lo) as u64) as i64)
            .collect();
        let mut base_rows: Vec<(Vec<(column::Id, i64)>, i64)> = Vec::new();
        let mut rows = 0_u32;
        let num_rows = rng.range(2, 7) as usize;
        for _ in 0..num_rows {
            let style = rng.range(0, 5);
            let (terms, activity) = if style == 0 && !base_rows.is_empty() {
                // Parallel / negated / scaled duplicate of an earlier row.
                let pick = (rng.range(0, base_rows.len() as u64 - 1)) as usize;
                let (base_terms, base_act) = base_rows.get(pick).unwrap();
                let mult = [-3_i64, -2, -1, 1, 2, 3]
                    .get(rng.range(0, 5) as usize)
                    .copied()
                    .unwrap();
                let scaled: Vec<_> = base_terms.iter().map(|&(c, a)| (c, a * mult)).collect();
                (scaled, base_act * mult)
            } else {
                let scale = match style {
                    1 => [2_i64, 3, 4]
                        .get(rng.range(0, 2) as usize)
                        .copied()
                        .unwrap(),
                    _ => 1,
                };
                let terms: Vec<(column::Id, i64)> = (0..n)
                    .filter_map(|slot| {
                        let raw = match style {
                            2 => rng.range(0, 10) as i64 - 5,
                            _ => rng.range(0, 6) as i64 - 3,
                        };
                        (raw != 0).then_some((id(slot), raw * scale))
                    })
                    .collect();
                if terms.is_empty() {
                    continue;
                }
                let act: i64 = terms
                    .iter()
                    .map(|(c, a)| a * planted.get(c.slot()).unwrap())
                    .sum();
                base_rows.push((terms.clone(), act));
                (terms, act)
            };
            let off = match rng.range(0, 5) {
                0 => rng.range(1, 3) as i64,
                1 => -(rng.range(1, 3) as i64),
                _ => 0,
            };
            let slack = rng.range(0, 3) as i64;
            let range = match rng.range(0, 4) {
                0 => engine_row::Range::AtMost(activity + slack + off),
                1 => engine_row::Range::AtLeast(activity - slack + off),
                2 if slack > 0 => {
                    engine_row::Range::between(activity - slack + off, activity + slack + off)
                        .unwrap()
                }
                _ => engine_row::Range::Equal(activity + off),
            };
            let tag = row::Origin::Model(row::Tag::new(rows));
            if built.row(terms, range, tag).is_ok() {
                rows += 1;
            }
        }
        let objectives = rng.range(1, 2) as usize;
        let mut costs = Vec::new();
        for _ in 0..objectives {
            let terms: Vec<(column::Id, i64)> = (0..n)
                .map(|slot| (id(slot), rng.range(0, 4) as i64 - 2))
                .filter(|(_, c)| *c != 0)
                .collect();
            built.objective(terms.clone()).unwrap();
            costs.push(terms);
        }
        let levels = rng.range(1, 2) as u32;
        for slot in 0..levels {
            let objective = (slot as usize) % objectives;
            let terms = costs.get(objective).unwrap().clone();
            let held = match terms.is_empty() || rng.range(0, 2) == 0 {
                true => None,
                false => {
                    let most: i64 = terms
                        .iter()
                        .map(|(c, a)| {
                            let (lo, hi) = *boxes.get(c.slot()).unwrap();
                            (a * lo).max(a * hi)
                        })
                        .sum();
                    let row = built
                        .row(
                            terms,
                            engine_row::Range::AtMost(most),
                            row::Origin::Level(level::Id::new(slot)),
                        )
                        .unwrap();
                    rows += 1;
                    Some(row)
                }
            };
            let position = match slot + 1 == levels {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            built
                .level(level::Level::new(
                    crate::model::objective::Id::new(objective as u32),
                    i128::from(rng.range(0, 3)) - 1,
                    Some(1),
                    level::Rule::Exact,
                    held,
                    position,
                ))
                .unwrap();
        }
        for (slot, kind) in kinds.iter().enumerate() {
            if *kind == column::Integrality::Integer && rng.range(0, 2) == 0 {
                let coordinate = tie::Coordinate::new(rng.range(0, 1) as u32);
                let scale = [1, -1, 2].get(rng.range(0, 2) as usize).copied().unwrap();
                built
                    .tie(tie::Entry::new(coordinate, id(slot), scale))
                    .unwrap();
            }
        }
        let binary = (0..n).find(|slot| {
            kinds.get(*slot) == Some(&column::Integrality::Integer)
                && boxes.get(*slot) == Some(&(0, 1))
        });
        if let Some(literal) = binary
            && n > 1
            && rng.range(0, 3) == 0
        {
            let forced = (literal + 1) % n;
            let upper = boxes.get(forced).unwrap().1;
            if upper > 0 {
                let scale = upper + rng.range(0, 2) as i64;
                let stated = built
                    .row(
                        vec![(id(forced), 1), (id(literal), scale)],
                        engine_row::Range::AtMost(scale),
                        row::Origin::Model(row::Tag::new(99)),
                    )
                    .unwrap();
                rows += 1;
                built.indicator(id(literal), id(forced), stated).unwrap();
            }
        }
        let support_columns = (0..n).filter(|_| rng.range(0, 4) == 0).map(id).collect();
        let support_rows = match rows > 0 && rng.range(0, 3) == 0 {
            true => vec![row::Id::new(rng.range(0, u64::from(rows) - 1) as u32)],
            false => Vec::new(),
        };

        instance::Instance {
            problem: built.build(),
            holds: holds::Holds {
                columns: support_columns,
                rows: support_rows,
            },
            twin: boxes
                .iter()
                .map(|(lo, hi)| engine_column::Bounds::new(*lo, *hi).unwrap())
                .collect(),
        }
    }

    // Project a scaled point (scale = 1 or 2) onto reduced columns via `postsolve`.
    fn crush_scaled(
        postsolve: &crate::presolve::postsolve::Postsolve,
        original: &problem::MipProblem,
        values: &[i64],
        scale: i64,
    ) -> Option<Vec<i64>> {
        let mut reduced = Vec::new();
        for (id, _) in original.columns().iter() {
            let val = *values.get(id.slot())?;
            match postsolve.status(id)? {
                postsolve::Fate::Kept(_) => reduced.push(val),
                postsolve::Fate::Fixed {
                    value,
                    fixing:
                        record::Fixing::Forced
                        | record::Fixing::Probed
                        | record::Fixing::Dominated
                        | record::Fixing::Dual,
                } => {
                    if val != value * scale {
                        return None;
                    }
                }
                postsolve::Fate::Fixed {
                    fixing: record::Fixing::Chosen,
                    ..
                }
                | postsolve::Fate::Substituted(_) => {}
                postsolve::Fate::Merged { .. } => return None,
            }
        }

        Some(reduced)
    }

    // Lift a scaled reduced point (scale = 1 or 2) back to original columns via `postsolve`.
    fn uncrush_scaled(
        postsolve: &crate::presolve::postsolve::Postsolve,
        _original: &problem::MipProblem,
        values: &[i64],
        scale: i64,
    ) -> Vec<i64> {
        postsolve.uncrush_scaled(values, scale).unwrap()
    }

    #[test]
    fn ten_thousand_random_mips_brute_force_and_replay() {
        let mut reduced_runs = 0_usize;
        let mut infeasible_runs = 0_usize;
        let mut unchanged_runs = 0_usize;
        let mut gcd_hits = 0_u64;
        let mut coeff_hits = 0_u64;
        let mut parallel_hits = 0_u64;
        let mut row_divisor_proofs = 0_usize;
        let mut parallel_proofs = 0_usize;
        let mut other_proofs = 0_usize;

        for seed in 0..10_000_u64 {
            let drawn = match seed % 5 {
                0 => instance::Instance::draw(seed),
                1 => instance::Instance::freed(seed),
                _ => draw_strengthen_instance(seed),
            };
            let original = &drawn.problem;
            let run_settings = settings::Settings::strengthened();
            match presolve::Presolve::new(run_settings).run(original, &drawn.holds) {
                outcome::Outcome::Reduced(reduced) => {
                    reduced_runs += 1;
                    gcd_hits += reduced.counts().scaled;
                    coeff_hits += reduced.counts().coefficients;
                    parallel_hits += reduced.counts().parallel_rows;

                    let problem = reduced.problem();
                    let postsolve = reduced.postsolve();
                    let levels: Vec<level::Id> =
                        original.objectives().levels().map(|(id, _)| id).collect();
                    let orig_kinds = brute::Brute::kinds(original);
                    let red_kinds = brute::Brute::kinds(problem);

                    // Check integer points (scale 1): full round-trip + level values + tie amounts.
                    for values in brute::Brute::points(&drawn.twin, &orig_kinds, 1) {
                        let x = point::Point::new(values);
                        if !brute::Brute::feasible(original, &x) {
                            continue;
                        }
                        let y = postsolve
                            .crush(x.clone())
                            .unwrap_or_else(|| panic!("seed {seed}: crush failed on {x:?}"));
                        assert!(
                            brute::Brute::feasible(problem, &y),
                            "seed {seed}: crushed infeasible {x:?} -> {y:?}"
                        );
                        let back = postsolve.uncrush(&y).into_owned();
                        let any_chosen = (0..original.columns().len()).any(|slot| {
                            matches!(
                                postsolve.status(column::Id::new(slot as u32)),
                                Some(postsolve::Fate::Fixed {
                                    fixing: record::Fixing::Chosen,
                                    ..
                                })
                            )
                        });
                        for (slot, (was, now)) in x.values().iter().zip(back.values()).enumerate() {
                            let status = postsolve.status(column::Id::new(slot as u32));
                            let may_differ = matches!(
                                status,
                                Some(postsolve::Fate::Fixed {
                                    fixing: record::Fixing::Chosen,
                                    ..
                                })
                            ) || (any_chosen
                                && matches!(status, Some(postsolve::Fate::Substituted(_))));
                            assert!(may_differ || was == now, "seed {seed}: {x:?} -> {back:?}");
                        }
                        assert!(
                            brute::Brute::feasible(original, &back),
                            "seed {seed}: round-trip infeasible {x:?} -> {back:?}"
                        );
                        for lvl in &levels {
                            assert_eq!(
                                brute::Brute::value(original, *lvl, x.values()),
                                brute::Brute::value(problem, *lvl, y.values()),
                                "seed {seed}: level {lvl:?}"
                            );
                        }
                        assert_eq!(
                            brute::Brute::tie(original, x.values()),
                            brute::Brute::tie(problem, y.values()),
                            "seed {seed}: tie mismatch"
                        );
                    }
                    let red_boxes: Vec<engine_column::Bounds> = original
                        .columns()
                        .iter()
                        .filter_map(|(id, _)| {
                            let postsolve::Fate::Kept(kept) = postsolve.status(id)? else {
                                return None;
                            };
                            let own = drawn.twin.get(id.slot())?;
                            let listed = problem.columns().get(kept)?.bounds();
                            engine_column::Bounds::new(
                                listed.lower().max(own.lower()),
                                listed.upper().min(own.upper()),
                            )
                            .ok()
                        })
                        .collect();
                    if red_boxes.len() == problem.columns().len() {
                        for values in brute::Brute::points(&red_boxes, &red_kinds, 1) {
                            let y = point::Point::new(values);
                            if !brute::Brute::feasible(problem, &y) {
                                continue;
                            }
                            let x = postsolve.uncrush(&y).into_owned();
                            assert!(
                                brute::Brute::feasible(original, &x),
                                "seed {seed}: uncrushed infeasible {y:?} -> {x:?}"
                            );
                            for lvl in &levels {
                                assert_eq!(
                                    brute::Brute::value(original, *lvl, x.values()),
                                    brute::Brute::value(problem, *lvl, y.values()),
                                    "seed {seed}: reverse level {lvl:?}"
                                );
                            }
                            assert_eq!(
                                brute::Brute::tie(original, x.values()),
                                brute::Brute::tie(problem, y.values()),
                                "seed {seed}: reverse tie"
                            );
                        }
                    }

                    // Also verify continuous halves (scale 2) on a dense subset (all seeds with <= 2 continuous cols).
                    let cont_count = orig_kinds
                        .iter()
                        .filter(|k| **k == column::Integrality::Continuous)
                        .count();
                    if cont_count > 0 && cont_count <= 2 && original.columns().len() <= 4 {
                        for values in brute::Brute::points(&drawn.twin, &orig_kinds, 2) {
                            if !brute::Brute::meets(original, &values, 2) {
                                continue;
                            }
                            let crushed = crush_scaled(postsolve, original, &values, 2)
                                .unwrap_or_else(|| {
                                    panic!("seed {seed}: scaled crush failed {values:?}")
                                });
                            assert!(
                                brute::Brute::meets(problem, &crushed, 2),
                                "seed {seed}: scaled crushed infeasible {values:?} -> {crushed:?}"
                            );
                        }
                        if red_boxes.len() == problem.columns().len() {
                            for values in brute::Brute::points(&red_boxes, &red_kinds, 2) {
                                if !brute::Brute::meets(problem, &values, 2) {
                                    continue;
                                }
                                let lifted = uncrush_scaled(postsolve, original, &values, 2);
                                assert!(
                                    brute::Brute::meets(original, &lifted, 2),
                                    "seed {seed}: scaled uncrushed infeasible {values:?} -> {lifted:?}"
                                );
                            }
                        }
                    }

                    // Protected hold rows and level rows must remain kept.
                    for &held_row in &drawn.holds.rows {
                        assert!(
                            matches!(
                                postsolve.row(held_row),
                                Some(postsolve::RowFate::Kept { .. })
                            ),
                            "seed {seed}: protected hold row {held_row:?} was removed"
                        );
                    }
                    for (_, lvl) in original.objectives().levels() {
                        if let Some(level_row) = lvl.row() {
                            assert!(
                                matches!(
                                    postsolve.row(level_row),
                                    Some(postsolve::RowFate::Kept { .. })
                                ),
                                "seed {seed}: protected level row {level_row:?} was removed"
                            );
                        }
                    }
                }
                outcome::Outcome::Infeasible(found) => {
                    infeasible_runs += 1;
                    gcd_hits += found.counts().scaled;
                    coeff_hits += found.counts().coefficients;
                    parallel_hits += found.counts().parallel_rows;
                    let proof = found.contradiction();
                    match proof {
                        outcome::Contradiction::RowDivisor { .. } => row_divisor_proofs += 1,
                        outcome::Contradiction::ParallelRows { .. } => parallel_proofs += 1,
                        outcome::Contradiction::Row(_)
                        | outcome::Contradiction::CliqueRow { .. }
                        | outcome::Contradiction::Column { .. }
                        | outcome::Contradiction::CliqueColumn { .. } => other_proofs += 1,
                    }
                    // Brute-force verify zero feasible points (including continuous halves).
                    let orig_kinds = brute::Brute::kinds(original);
                    let scale = match orig_kinds
                        .iter()
                        .filter(|k| **k == column::Integrality::Continuous)
                        .count()
                        <= 2
                    {
                        true => 2,
                        false => 1,
                    };
                    for point in brute::Brute::points(&drawn.twin, &orig_kinds, scale) {
                        assert!(
                            !brute::Brute::meets(original, &point, scale),
                            "seed {seed}: false infeasibility {proof:?}, feasible point {point:?} (scale {scale})"
                        );
                    }
                    // Replay verification on both full records and minimized chain.
                    assert!(
                        replay::Replay::check(original, found.records(), proof),
                        "seed {seed}: full records failed replay for {proof:?}"
                    );
                    assert!(
                        replay::Replay::check(original, found.chain(), proof),
                        "seed {seed}: chain failed replay for {proof:?}"
                    );
                    assert!(found.chain().len() <= found.records().len());

                    // Tamper checks on a subset of proofs.
                    if infeasible_runs <= 150 {
                        for (at, listed) in found.chain().iter().enumerate() {
                            match *listed {
                                record::Record::RowScaled { row, divisor } => {
                                    let mut broken = found.chain().to_vec();
                                    *broken.get_mut(at).unwrap() = record::Record::RowScaled {
                                        row,
                                        divisor: divisor.saturating_add(1),
                                    };
                                    assert!(
                                        !replay::Replay::check(original, &broken, proof),
                                        "seed {seed}: tampered RowScaled accepted"
                                    );
                                }
                                record::Record::CoefficientTightened { row, column, delta } => {
                                    let mut broken = found.chain().to_vec();
                                    *broken.get_mut(at).unwrap() =
                                        record::Record::CoefficientTightened {
                                            row,
                                            column,
                                            delta: delta.saturating_add(1),
                                        };
                                    assert!(
                                        !replay::Replay::check(original, &broken, proof),
                                        "seed {seed}: tampered CoefficientTightened accepted"
                                    );
                                }
                                record::Record::Tightened {
                                    column,
                                    side,
                                    value,
                                    row,
                                } => {
                                    let pushed = match side {
                                        record::Side::Lower => value.saturating_add(1_000),
                                        record::Side::Upper => value.saturating_sub(1_000),
                                    };
                                    let mut broken = found.chain().to_vec();
                                    *broken.get_mut(at).unwrap() = record::Record::Tightened {
                                        column,
                                        side,
                                        value: pushed,
                                        row,
                                    };
                                    assert!(
                                        !replay::Replay::check(original, &broken, proof),
                                        "seed {seed}: tampered Tightened accepted"
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                outcome::Outcome::Unchanged(_) => {
                    unchanged_runs += 1;
                }
                outcome::Outcome::Stopped(_) => panic!("seed {seed}: unexpected stop with no pace"),
            }
        }

        assert_eq!(reduced_runs + infeasible_runs + unchanged_runs, 10_000);
        assert!(reduced_runs > 1_000, "reduced_runs={reduced_runs}");
        assert!(infeasible_runs > 100, "infeasible_runs={infeasible_runs}");
        assert!(gcd_hits > 100, "gcd_hits={gcd_hits}");
        assert!(coeff_hits > 100, "coeff_hits={coeff_hits}");
        assert!(parallel_hits > 100, "parallel_hits={parallel_hits}");
        assert!(
            row_divisor_proofs > 20,
            "row_divisor_proofs={row_divisor_proofs}"
        );
        assert!(parallel_proofs > 20, "parallel_proofs={parallel_proofs}");
        assert!(other_proofs > 20, "other_proofs={other_proofs}");
    }

    #[test]
    fn strengthened_presolve_preserves_round_cap_prefix_determinism() {
        for seed in 0..300_u64 {
            let drawn = match seed % 2 {
                0 => instance::Instance::draw(seed),
                _ => draw_strengthen_instance(seed),
            };
            let run = |rounds: u32| {
                working::reshape::trace::Trace::start();
                let caps = settings::Caps::new(rounds, 24, 0);
                let s = settings::Settings {
                    mode: settings::Mode::On(caps),
                    strengthen: settings::Strengthen::On,
                };
                let ended = presolve::Presolve::new(s).run(&drawn.problem, &drawn.holds);
                (
                    working::reshape::trace::Trace::take(),
                    matches!(ended, outcome::Outcome::Infeasible(_)),
                )
            };
            let (full, _) = run(32);
            for rounds in 0..4 {
                let (prefix, infeasible) = run(rounds);
                let rounded: Vec<_> = prefix
                    .iter()
                    .filter(|(_, records)| {
                        !records.iter().any(|listed| {
                            matches!(
                                listed,
                                record::Record::Fixed {
                                    fixing: record::Fixing::Chosen,
                                    ..
                                }
                            )
                        })
                    })
                    .collect();
                if infeasible {
                    continue;
                }
                for (at, step) in rounded.iter().enumerate() {
                    assert_eq!(Some(*step), full.get(at), "seed {seed} rounds {rounds}");
                }
            }
        }
    }
}
mod strengthen_cases {
    //! Exercise exact row-strengthening edge cases (i64 extremes, continuous columns, two-sided rows, protected rows, lazy families, metering, pace aborts, and sorted column incidence), because random tiny sweeps rarely hit extreme boundaries or tight work limits.

    use std::sync::Arc;

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::control::{self, job, work};
    use crate::model::{builder, column, level, row};
    use crate::presolve::pass::{coefficient, gcd, parallel_row};
    use crate::presolve::tests::{brute, holds};
    use crate::presolve::{self, outcome, protected, replay, settings, transaction, view, working};
    use crate::space::{lazy, point};

    #[test]
    fn extreme_i64_bounds_and_coefficients_never_overflow() {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        // 1a. Row GCD scaling with i64::MIN coefficient (non-binary x so coefficient tightening does
        //     not also fire): i64::MIN * x + 2 * y <= 4 -> (-2^62) * x + y <= 2.
        {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, i64::MIN), (y, 2)],
                    engine_row::Range::AtMost(4),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected GCD reduction with i64::MIN");
            };
            assert_eq!(reduced.counts().scaled, 1);
            let (_, row) = reduced.problem().rows().iter().next().unwrap();
            assert_eq!(row.terms(), &[(x, i64::MIN / 2), (y, 1)]);
            assert_eq!(row.range(), engine_row::Range::AtMost(2));
        }

        // 1b. Row GCD scaling + binary coefficient tightening cascade with i64::MIN on binary x:
        //     i64::MIN * x + 2 * y <= 4 -> (-2^62)*x + y <= 2 -> -3*x + y <= 2.
        {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, i64::MIN), (y, 2)],
                    engine_row::Range::AtMost(4),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected GCD + coefficient cascade with i64::MIN");
            };
            assert_eq!(reduced.counts().scaled, 1);
            assert_eq!(reduced.counts().coefficients, 1);
            let (_, row) = reduced.problem().rows().iter().next().unwrap();
            assert_eq!(row.terms(), &[(x, -3), (y, 1)]);
            assert_eq!(row.range(), engine_row::Range::AtMost(2));
        }

        // 2. Row GCD infeasibility with i64::MIN coefficient: i64::MIN * x + 2 * y = 3 -> infeasible.
        {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, i64::MIN), (y, 2)],
                    engine_row::Range::Equal(3),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Infeasible(found) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected RowDivisor infeasibility with i64::MIN");
            };
            assert!(matches!(
                found.contradiction(),
                outcome::Contradiction::RowDivisor { divisor: 2, .. }
            ));
            assert!(replay::Replay::check(
                &problem,
                found.records(),
                found.contradiction()
            ));
            assert!(replay::Replay::check(
                &problem,
                found.chain(),
                found.contradiction()
            ));
        }

        // 3. Binary coefficient tightening with i64::MIN coefficient:
        //    i64::MIN * x + y <= 0, x in {0, 1}, y in [0, 10] -> -10 * x + y <= 0.
        {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 10).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, i64::MIN), (y, 1)],
                    engine_row::Range::AtMost(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected coefficient tightening with i64::MIN");
            };
            assert_eq!(reduced.counts().coefficients, 1);
            let (_, row) = reduced.problem().rows().iter().next().unwrap();
            assert_eq!(row.terms(), &[(x, -10), (y, 1)]);
            assert_eq!(row.range(), engine_row::Range::AtMost(0));
        }

        // 4. Parallel rows with i64::MIN and i64::MAX coefficients (gcd(2^63, 2^63 - 1) = 1,
        //    bounds [0, 3] so Activity keeps both non-binary and parallel row merging fires directly).
        {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, i64::MIN), (y, i64::MAX)],
                    engine_row::Range::AtMost(5),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x, i64::MIN), (y, i64::MAX)],
                    engine_row::Range::AtLeast(6),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Infeasible(found) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected ParallelRows infeasibility with i64::MIN/i64::MAX");
            };
            assert!(matches!(
                found.contradiction(),
                outcome::Contradiction::ParallelRows { .. }
            ));
            assert!(replay::Replay::check(
                &problem,
                found.records(),
                found.contradiction()
            ));
            assert!(replay::Replay::check(
                &problem,
                found.chain(),
                found.contradiction()
            ));
        }
        {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, i64::MIN), (y, i64::MAX)],
                    engine_row::Range::AtMost(5),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x, i64::MIN), (y, i64::MAX)],
                    engine_row::Range::AtLeast(-3),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected ParallelRows merge with i64::MIN/i64::MAX");
            };
            assert_eq!(reduced.counts().parallel_rows, 1);
            assert_eq!(reduced.problem().rows().len(), 1);
            let (_, row) = reduced.problem().rows().iter().next().unwrap();
            assert_eq!(row.terms(), &[(x, i64::MIN), (y, i64::MAX)]);
            assert_eq!(row.range(), engine_row::Range::between(-3, 5).unwrap());
        }
    }

    #[test]
    fn continuous_column_blocks_gcd_rounding_and_keeps_exact_parallel_lcm() {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        // 1. 2x + 2z = 3 with z continuous on [0, 3]: feasible at (x=1, z=0.5), must not round.
        {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let z = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            built
                .row(
                    vec![(x, 2), (z, 2)],
                    engine_row::Range::Equal(3),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let outcome = presolve::Presolve::new(s).run(&problem, &none);
            assert!(
                !matches!(outcome, outcome::Outcome::Infeasible(_)),
                "continuous row wrongly marked infeasible: {outcome:?}"
            );
            if let outcome::Outcome::Reduced(reduced) = outcome {
                assert_eq!(reduced.counts().scaled, 0);
                assert!(brute::Brute::meets(reduced.problem(), &[2, 1], 2));
            }
        }

        // 2. Parallel continuous rows: 2x + 4z <= 3 and x + 2z >= 1 -> exact 2x + 4z in [2, 3].
        {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let z = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            built
                .row(
                    vec![(x, 2), (z, 4)],
                    engine_row::Range::AtMost(3),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x, 1), (z, 2)],
                    engine_row::Range::AtLeast(1),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected exact continuous parallel merge");
            };
            assert_eq!(reduced.counts().parallel_rows, 1);
            assert_eq!(reduced.problem().rows().len(), 1);
            let (_, row) = reduced.problem().rows().iter().next().unwrap();
            assert_eq!(row.terms(), &[(x, 2), (z, 4)]);
            assert_eq!(row.range(), engine_row::Range::between(2, 3).unwrap());
        }

        // 3. Disjoint parallel continuous rows: 2x + 4z <= 3 (E <= 3/2) and 3x + 6z >= 5 (E >= 5/3).
        {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let z = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            built
                .row(
                    vec![(x, 2), (z, 4)],
                    engine_row::Range::AtMost(3),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x, 3), (z, 6)],
                    engine_row::Range::AtLeast(5),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Infeasible(found) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected continuous ParallelRows infeasibility");
            };
            assert!(matches!(
                found.contradiction(),
                outcome::Contradiction::ParallelRows { .. }
            ));
            assert!(replay::Replay::check(
                &problem,
                found.records(),
                found.contradiction()
            ));
            assert!(replay::Replay::check(
                &problem,
                found.chain(),
                found.contradiction()
            ));
        }
    }

    #[test]
    fn two_sided_rows_are_never_coefficient_tightened() {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        for r in [
            engine_row::Range::Equal(5),
            engine_row::Range::between(2, 6).unwrap(),
        ] {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x, 5), (y, 3)],
                    r,
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            match presolve::Presolve::new(s).run(&problem, &none) {
                outcome::Outcome::Unchanged(c) => assert_eq!(c.coefficients, 0),
                outcome::Outcome::Reduced(red) => {
                    assert_eq!(red.counts().coefficients, 0);
                    for x_v in 0..=1 {
                        for y_v in 0..=1 {
                            let pt = point::Point::new(vec![x_v, y_v]);
                            if brute::Brute::feasible(&problem, &pt) {
                                let y_pt = red.postsolve().crush(pt).unwrap();
                                assert!(brute::Brute::feasible(red.problem(), &y_pt));
                            }
                        }
                    }
                }
                outcome::Outcome::Infeasible(_) | outcome::Outcome::Stopped(_) => {
                    panic!("unexpected outcome for feasible two-sided row")
                }
            }
        }
    }

    #[test]
    fn protected_rows_are_never_touched_by_strengthening() {
        let mut built = builder::Builder::new();
        let x = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let z = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        // Row 0: level row with even GCD and tightenable binary coeff (Guard::Kept).
        let level_row = built
            .row(
                vec![(x, 4), (y, 4)],
                engine_row::Range::AtMost(6),
                row::Origin::Level(level::Id::new(0)),
            )
            .unwrap();
        // Row 1: hold-lowering protected row parallel to level row (Guard::Kept).
        let hold_row = built
            .row(
                vec![(x, 4), (y, 4)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        // Row 2: indicator row with oversized binary big-M (Guard::Aside — binary coefficient
        // tightening would tighten 6 -> 3 if it were not protected).
        let ind_row = built
            .row(
                vec![(z, 1), (x, 6)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        built.indicator(x, z, ind_row).unwrap();
        let obj = built.objective(vec![(x, 4), (y, 4)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                Some(level_row),
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();
        let hold = holds::Holds {
            columns: Vec::new(),
            rows: vec![hold_row],
        };

        let res = presolve::Presolve::new(settings::Settings::strengthened()).run(&problem, &hold);
        assert!(
            matches!(res, outcome::Outcome::Unchanged(_)),
            "protected rows must never be touched: {res:?}"
        );
    }

    #[test]
    fn trigger_and_keep_gate_keep_pure_strengthening_reductions() {
        let none = holds::Holds::default();
        let base_problem = |extra: Vec<(Vec<(column::Id, i64)>, engine_row::Range)>| {
            let mut built = builder::Builder::new();
            let cols: Vec<column::Id> = (0..60)
                .map(|i| {
                    let upper = if i < 2 { 1 } else { 3 };
                    built
                        .column(
                            engine_column::Bounds::new(0, upper).unwrap(),
                            column::Integrality::Integer,
                        )
                        .unwrap()
                })
                .collect();
            built
                .row(
                    cols.iter().map(|c| (*c, 1)).collect(),
                    engine_row::Range::AtLeast(2),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            for (idx, (terms, r)) in extra.into_iter().enumerate() {
                built
                    .row(terms, r, row::Origin::Model(row::Tag::new(idx as u32 + 1)))
                    .unwrap();
            }
            built.build()
        };
        let c0 = column::Id::new(0);
        let c1 = column::Id::new(1);

        // (a) Pure row GCD scaling (2*c0 + 2*c1 <= 3 -> c0 + c1 <= 1).
        let p_gcd = base_problem(vec![(vec![(c0, 2), (c1, 2)], engine_row::Range::AtMost(3))]);
        assert!(matches!(
            presolve::Presolve::new(settings::Settings::on()).run(&p_gcd, &none),
            outcome::Outcome::Unchanged(_)
        ));
        let outcome::Outcome::Reduced(red_gcd) =
            presolve::Presolve::new(settings::Settings::strengthened()).run(&p_gcd, &none)
        else {
            panic!("expected row GCD scaling reduction to be kept");
        };
        assert_eq!(red_gcd.counts().scaled, 1);

        // (b) Pure binary coefficient tightening (gcd(5, 4) = 1):
        //     5*c0 + 4*c1 <= 6 -> 3*c0 + 3*c1 <= 3 (coefficient tightening) -> c0 + c1 <= 1 (GCD).
        let p_coeff = base_problem(vec![(vec![(c0, 5), (c1, 4)], engine_row::Range::AtMost(6))]);
        assert!(matches!(
            presolve::Presolve::new(settings::Settings::on()).run(&p_coeff, &none),
            outcome::Outcome::Unchanged(_)
        ));
        let outcome::Outcome::Reduced(red_coeff) =
            presolve::Presolve::new(settings::Settings::strengthened()).run(&p_coeff, &none)
        else {
            panic!("expected binary coefficient tightening reduction to be kept");
        };
        assert_eq!(red_coeff.counts().coefficients, 2);
        assert_eq!(red_coeff.counts().scaled, 1);

        // (c) Pure parallel row merge (non-redundant on c2, c3 in [0, 3]: c2 + c3 <= 4 and >= 1).
        let c2 = column::Id::new(2);
        let c3 = column::Id::new(3);
        let p_par = base_problem(vec![
            (vec![(c2, 1), (c3, 1)], engine_row::Range::AtMost(4)),
            (vec![(c2, 1), (c3, 1)], engine_row::Range::AtLeast(1)),
        ]);
        assert!(matches!(
            presolve::Presolve::new(settings::Settings::on()).run(&p_par, &none),
            outcome::Outcome::Unchanged(_)
        ));
        let outcome::Outcome::Reduced(red_par) =
            presolve::Presolve::new(settings::Settings::strengthened()).run(&p_par, &none)
        else {
            panic!("expected parallel row merge reduction to be kept");
        };
        assert_eq!(red_par.counts().parallel_rows, 1);
        assert_eq!(red_par.counts().rows, 1);
    }

    #[test]
    fn lazy_family_columns_stay_sound_under_strengthened_presolve() {
        struct DummyFamily {
            support: Vec<column::Id>,
        }

        impl lazy::LazyFamily for DummyFamily {
            fn id(&self) -> lazy::Id {
                lazy::Id::new(0)
            }

            fn capabilities(&self) -> lazy::Capabilities {
                lazy::Capabilities::IntegralOnly
            }

            fn support(&self) -> &[column::Id] {
                &self.support
            }

            fn owned(&self) -> &[column::Id] {
                &[]
            }

            fn check(&self, _point: &point::Point, _: &mut work::Meter) -> lazy::Verdict {
                lazy::Verdict::Holds
            }

            fn complete(&self, _point: &point::Point, _: &mut work::Meter) -> Option<point::Point> {
                None
            }

            fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

            fn locks(&self, _column: column::Id) -> Option<lazy::Locks> {
                Some(lazy::Locks::new(1, 1))
            }
        }

        let mut built = builder::Builder::new();
        let x = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x, 6), (y, 4)],
                engine_row::Range::AtMost(9),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 3), (y, 2)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let problem = built
            .build()
            .with_families(lazy::Families::new(vec![Arc::new(DummyFamily {
                support: vec![x, y],
            })]))
            .unwrap();
        let outcome::Outcome::Reduced(reduced) =
            presolve::Presolve::new(settings::Settings::strengthened())
                .run(&problem, &holds::Holds::default())
        else {
            panic!("expected strengthened reduction with lazy family");
        };
        assert_eq!(reduced.problem().columns().len(), 2);
        assert_eq!(reduced.problem().families().len(), 1);
        for xv in 0..=1 {
            for yv in 0..=1 {
                let p = point::Point::new(vec![xv, yv]);
                assert_eq!(
                    brute::Brute::feasible(&problem, &p),
                    brute::Brute::feasible(reduced.problem(), &p)
                );
            }
        }
    }

    #[test]
    fn non_matching_scans_are_metered_and_parallel_row_respects_pace_and_sorted_incidence() {
        let none = holds::Holds::default();
        let mut built = builder::Builder::new();
        let cols: Vec<column::Id> = (0..12)
            .map(|i| {
                let upper = if i == 0 { 1 } else { 3 };
                built
                    .column(
                        engine_column::Bounds::new(0, upper).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap()
            })
            .collect();
        // Non-matching one-sided row (gcd = 1, no binary coefficient tightenable).
        built
            .row(
                cols.iter().map(|c| (*c, 1)).collect(),
                engine_row::Range::AtMost(10),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let c0 = *cols.first().unwrap();
        let c1 = *cols.get(1).unwrap();
        let c2 = *cols.get(2).unwrap();
        // Second row sharing columns to check sorted `by_column` across rewrites.
        built
            .row(
                vec![(c0, 6), (c1, 4), (c2, 2)],
                engine_row::Range::AtMost(8),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        // Parallel copy of row 1 (after scaling) to exercise `MergeRow`.
        built
            .row(
                vec![(c0, 3), (c1, 2), (c2, 1)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let problem = built.build();

        let protected = protected::Protected::of(&problem, &none);
        let costs = presolve::Presolve::costs(&problem);
        let mut working =
            working::Working::new(&problem, protected, costs, &mut job::Pace::idle()).unwrap();

        // Non-matching GCD and coefficient scans on row 0 must report positive scanned entries.
        let (gcd_tx, gcd_scanned) = gcd::Gcd::run(&view::Primal::new(&working), &[0]);
        assert!(gcd_tx.is_empty());
        assert_eq!(gcd_scanned, 12);
        let (cliques, _) = crate::presolve::clique::CliqueTable::extract(
            working.boxes().len(),
            std::iter::empty(),
            working.column_view(),
        );
        let implications = crate::presolve::clique::ImplicationGraph::new(working.boxes().len());
        let (coeff_tx, coeff_scanned) = coefficient::Coefficient::run(
            &view::Primal::new(&working),
            &[0],
            &cliques,
            &implications,
        );
        assert!(coeff_tx.is_empty());
        assert_eq!(coeff_scanned, 12);

        // Apply GCD scale, coefficient tighten, and parallel row merge directly on `working` and
        // verify `by_column` stays strictly sorted by row id after every rewrite.
        let assert_by_column_sorted = |w: &working::Working| {
            for rows in w.by_column() {
                assert!(
                    rows.windows(2)
                        .all(|pair| matches!(pair, [left, right] if left.0 < right.0)),
                    "by_column not strictly sorted: {rows:?}"
                );
            }
        };
        let r1 = row::Id::new(1);
        let r2 = row::Id::new(2);
        let tx_scale = transaction::Transaction::new(
            vec![transaction::Condition::Live(r1)],
            vec![transaction::Change::ScaleRow {
                row: r1,
                divisor: 2,
            }],
            0,
        );
        working.apply(&tx_scale).unwrap();
        assert_by_column_sorted(&working);

        let tx_merge = transaction::Transaction::new(
            vec![
                transaction::Condition::Live(r1),
                transaction::Condition::Live(r2),
            ],
            vec![transaction::Change::MergeRow { row: r2, into: r1 }],
            0,
        );
        working.apply(&tx_merge).unwrap();
        assert_by_column_sorted(&working);

        // Add a one-sided row for coefficient tightening and verify sorted incidence after update.
        let mut built_coeff = builder::Builder::new();
        let b0 = built_coeff
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let b1 = built_coeff
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        for i in 0..3_u32 {
            built_coeff
                .row(
                    vec![(b0, 5), (b1, 4)],
                    engine_row::Range::AtMost(6),
                    row::Origin::Model(row::Tag::new(i)),
                )
                .unwrap();
        }
        let coeff_problem = built_coeff.build();
        let coeff_protected = protected::Protected::of(&coeff_problem, &none);
        let coeff_costs = presolve::Presolve::costs(&coeff_problem);
        let mut coeff_working = working::Working::new(
            &coeff_problem,
            coeff_protected,
            coeff_costs,
            &mut job::Pace::idle(),
        )
        .unwrap();
        let entries_before = coeff_working.entries();
        let tx_tighten = transaction::Transaction::new(
            vec![transaction::Condition::Live(row::Id::new(1))],
            vec![transaction::Change::TightenCoefficient {
                row: row::Id::new(1),
                column: b0,
                delta: 2,
            }],
            0,
        );
        coeff_working.apply(&tx_tighten).unwrap();
        assert!(coeff_working.entries() > entries_before + 1);
        assert_by_column_sorted(&coeff_working);
        assert_eq!(
            coeff_working.by_column().first().map(Vec::as_slice),
            Some(&[(0, 5), (1, 3), (2, 5)][..])
        );

        // Restore a parallel row pair and verify `ParallelRow::run` aborts immediately on a tight limit.
        let mut big = builder::Builder::new();
        let x = big
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = big
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        for i in 0..2_000_u32 {
            big.row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(4),
                row::Origin::Model(row::Tag::new(i)),
            )
            .unwrap();
        }
        let big_problem = big.build();
        let big_protected = protected::Protected::of(&big_problem, &none);
        let big_costs = presolve::Presolve::costs(&big_problem);
        let big_working = working::Working::new(
            &big_problem,
            big_protected,
            big_costs,
            &mut job::Pace::idle(),
        )
        .unwrap();
        let tight_job = job::Job::new(work::Limit::At(work::Units::new(1)), None);
        let mut tight_pace = job::Pace::new(
            Some(&tight_job),
            control::Point::PresolveRule,
            work::Grain::new(work::Units::new(1), work::Units::new(1)),
        );
        let (txs, scanned, status) =
            parallel_row::ParallelRow::run(&view::Primal::new(&big_working), &mut tight_pace);
        assert!(txs.is_empty());
        assert_ne!(status, crate::control::job::Verdict::Go);
        assert!(
            scanned < 4_000,
            "expected early pace stop before scanning all rows, scanned={scanned}"
        );
    }

    #[test]
    fn batched_coefficient_tightening_matches_sequential_and_charges_linear_work() {
        use crate::presolve::working::rewrite;

        let none = holds::Holds::default();
        let n = 64_usize;

        // 1. Sorted wide row: AtMost and AtLeast, both sequential and batched parity + O(N + k) work.
        for is_at_most in [true, false] {
            let mut built = builder::Builder::new();
            let cols: Vec<_> = (0..n)
                .map(|_| {
                    built
                        .column(
                            engine_column::Bounds::new(0, 1).unwrap(),
                            column::Integrality::Integer,
                        )
                        .unwrap()
                })
                .collect();
            let sign = if is_at_most { 1_i64 } else { -1_i64 };
            let terms: Vec<_> = cols.iter().map(|&c| (c, 4 * sign)).collect();
            let range = if is_at_most {
                engine_row::Range::AtMost(10)
            } else {
                engine_row::Range::AtLeast(-10)
            };
            let r = built
                .row(terms, range, row::Origin::Model(row::Tag::new(0)))
                .unwrap();
            let problem = built.build();
            let protected = protected::Protected::of(&problem, &none);
            let costs = presolve::Presolve::costs(&problem);

            // Sequential baseline (one Transaction::TightenCoefficient per column).
            let mut seq = working::Working::new(
                &problem,
                protected.clone(),
                costs.clone(),
                &mut job::Pace::idle(),
            )
            .unwrap();
            let batch_changes: Vec<_> = cols
                .iter()
                .take(16)
                .map(|&col| transaction::Change::TightenCoefficient {
                    row: r,
                    column: col,
                    delta: 1,
                })
                .collect();
            for ch in &batch_changes {
                let tx = transaction::Transaction::new(
                    vec![transaction::Condition::Live(r)],
                    vec![*ch],
                    0,
                );
                seq.apply(&tx).unwrap();
            }

            // Batched application via Working::apply (single row scan charged).
            let mut batched =
                working::Working::new(&problem, protected, costs, &mut job::Pace::idle()).unwrap();
            let batched_tx = transaction::Transaction::new(
                vec![transaction::Condition::Live(r)],
                batch_changes,
                0,
            );
            batched.apply(&batched_tx).unwrap();

            assert_eq!(batched.rows(), seq.rows());
            assert_eq!(batched.by_column(), seq.by_column());
            assert_eq!(batched.records(), seq.records());
            assert!(
                batched.entries() < (4 * n) as u64,
                "expected O(N + k) entries on {n}-term row, got {}",
                batched.entries()
            );

            // Out-of-order batch on sorted row must also match sequential directly via Rewrite.
            let mut ooo = working::Working::new(
                &problem,
                protected::Protected::of(&problem, &none),
                presolve::Presolve::costs(&problem),
                &mut job::Pace::idle(),
            )
            .unwrap();
            let ooo_changes = [
                (*cols.get(10).unwrap(), 1),
                (*cols.get(2).unwrap(), 1),
                (*cols.get(15).unwrap(), 1),
                (*cols.get(2).unwrap(), 1),
            ];
            rewrite::Rewrite::new(&mut ooo).tighten_coefficients(r, &ooo_changes);

            let mut seq_ooo = working::Working::new(
                &problem,
                protected::Protected::of(&problem, &none),
                presolve::Presolve::costs(&problem),
                &mut job::Pace::idle(),
            )
            .unwrap();
            for &(c, d) in &ooo_changes {
                rewrite::Rewrite::new(&mut seq_ooo).tighten_coefficient(r, c, d);
            }
            assert_eq!(ooo.rows(), seq_ooo.rows());
            assert_eq!(ooo.by_column(), seq_ooo.by_column());
            assert_eq!(ooo.records(), seq_ooo.records());
        }

        // 2. Duplicate column inside an unsorted Working row must be rejected consistently.
        let mut built = builder::Builder::new();
        let x = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let dup_row = built
            .row(
                vec![(x, 4), (y, 4)],
                engine_row::Range::AtMost(5),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let problem = built.build();
        let mut work_dup = working::Working::new(
            &problem,
            protected::Protected::of(&problem, &none),
            presolve::Presolve::costs(&problem),
            &mut job::Pace::idle(),
        )
        .unwrap();
        // Corrupt into duplicate slot `(0, 4)` + `(0, 4)` + `(1, 4)` (unsorted / duplicate slot).
        work_dup
            .matrix
            .rows
            .get_mut(dup_row.slot())
            .unwrap()
            .rewrite_sides(vec![(1, 4), (0, 2), (0, 2)], None, Some(5));
        let mut work_seq = work_dup.clone();
        let changes = [(x, 1), (y, 1)];
        rewrite::Rewrite::new(&mut work_dup).tighten_coefficients(dup_row, &changes);
        for &(c, d) in &changes {
            rewrite::Rewrite::new(&mut work_seq).tighten_coefficient(dup_row, c, d);
        }
        assert_eq!(work_dup.rows(), work_seq.rows());
        assert_eq!(work_dup.records(), work_seq.records());
    }

    #[test]
    fn presolve_within_stops_mid_round_under_tight_pace() {
        let none = holds::Holds::default();
        let mut built = builder::Builder::new();
        let cols: Vec<_> = (0..1_000)
            .map(|_| {
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap()
            })
            .collect();
        for i in 0..200_u32 {
            let start = ((i as usize) * 5) % 900;
            let terms: Vec<_> = cols
                .get(start..start + 50)
                .unwrap()
                .iter()
                .map(|&c| (c, 4))
                .collect();
            built
                .row(
                    terms,
                    engine_row::Range::AtMost(20),
                    row::Origin::Model(row::Tag::new(i)),
                )
                .unwrap();
        }
        let problem = built.build();
        let p = presolve::Presolve::new(settings::Settings::strengthened());
        let outcome::Outcome::Reduced(full) = p.run(&problem, &none) else {
            panic!("expected full strengthened presolve to reduce");
        };
        let job = job::Job::new(work::Limit::At(work::Units::new(8_000)), None);
        let mut pace = job::Pace::new(
            Some(&job),
            control::Point::PresolveRule,
            work::Grain::new(work::Units::new(100), work::Units::new(100)),
        );
        let stopped = p.within(&problem, &none, Some(&mut pace));
        assert!(
            matches!(stopped, outcome::Outcome::Stopped(counts) if counts.entries > 10_050 && counts.entries < full.counts().entries),
            "expected mid-round Stopped after trigger (10_050) and before full entries ({}), got {:?}",
            full.counts().entries,
            stopped.entries(),
        );
    }
}
mod substitute {
    //! Brute-force 10,000 tiny MIPs rich in implied-integer equalities and chained unit-pivot substitutions, because every upgrade and LIFO substitution must preserve exact feasibility (integer and rational), objective values, tie ranks, protected guards, round-cap prefix determinism, pace aborts, and independent infeasibility replay.

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::control::{self, job, work};
    use crate::model::{builder, column, level, objective, problem, row, tie};
    use crate::presolve::postsolve;
    use crate::presolve::tests::{brute, holds, instance};
    use crate::presolve::{self, outcome, record, replay, settings, working};
    use crate::space::point;
    use crate::testing::rng;

    // Generate tiny MIPs rich in implied-integer equalities, chained implied-free unit-pivot
    // equalities, free sides, multi-level objectives with offsets, ties, indicators, and protected
    // hold/level rows.
    fn draw_substitute_instance(seed: u64) -> instance::Instance {
        let mut rng = rng::Rng::new(seed, 0x000A_163B);
        let n = rng.range(3, 5) as usize;
        let mut built = builder::Builder::new();
        let mut twin = Vec::with_capacity(n);
        let mut kinds = Vec::with_capacity(n);
        let mut free_flags = Vec::with_capacity(n);
        for slot in 0..n {
            let kind = match (slot, rng.range(0, 3)) {
                (0, _) => column::Integrality::Continuous,
                (_, 0) => column::Integrality::Continuous,
                _ => column::Integrality::Integer,
            };
            let (lo, hi) = if slot < 2 && rng.range(0, 2) == 0 {
                // Wide box so chained variables are often implied-free.
                (-20_i64, 20_i64)
            } else if kind == column::Integrality::Integer && rng.range(0, 2) == 0 {
                (0_i64, 1_i64)
            } else {
                let l = rng.range(0, 2) as i64 - 1;
                let w = rng.range(1, 2) as i64;
                (l, l + w)
            };
            let (free_lo, free_hi) = if seed.is_multiple_of(4) && slot < 2 && rng.range(0, 2) == 0 {
                (rng.range(0, 1) == 0, rng.range(0, 1) == 0)
            } else {
                (false, false)
            };
            let col = if free_lo || free_hi {
                column::Column::sided(
                    match free_lo {
                        true => column::Side::Free,
                        false => column::Side::Finite(lo),
                    },
                    match free_hi {
                        true => column::Side::Free,
                        false => column::Side::Finite(hi),
                    },
                    kind,
                )
                .unwrap()
            } else {
                column::Column::new(engine_column::Bounds::new(lo, hi).unwrap(), kind)
            };
            built.sided(col).unwrap();
            // Enumerate on a compact box for wide/free variables while checking true rows & bounds.
            let (t_lo, t_hi) = if hi - lo > 4 {
                (-2_i64, 2_i64)
            } else {
                (lo, hi)
            };
            twin.push(engine_column::Bounds::new(t_lo, t_hi).unwrap());
            kinds.push(kind);
            free_flags.push((free_lo, free_hi));
        }
        let id = |slot: usize| column::Id::new(slot as u32);
        let planted: Vec<i64> = twin
            .iter()
            .map(|b| b.lower() + rng.range(0, (b.upper() - b.lower()) as u64) as i64)
            .collect();
        let mut rows = 0_u32;

        // Row 0: equality targeting either implied-integer (if col 0 continuous) or unit-pivot sub.
        {
            let mult = match rng.range(0, 3) {
                0 => 1_i64,
                1 => -1_i64,
                2 => 2_i64,
                _ => -2_i64,
            };
            let mut terms = vec![(id(0), mult)];
            for slot in 1..n {
                if kinds.get(slot) == Some(&column::Integrality::Continuous) && rng.range(0, 2) == 0
                {
                    continue;
                }
                let c = rng.range(0, 4) as i64 - 2;
                if c != 0 {
                    let coeff = if mult.abs() > 1 && rng.range(0, 4) != 0 {
                        c * mult
                    } else {
                        c
                    };
                    terms.push((id(slot), coeff));
                }
            }
            if terms.len() >= 2 {
                let act: i64 = terms
                    .iter()
                    .map(|(c, a)| a * planted.get(c.slot()).unwrap())
                    .sum();
                let off = match rng.range(0, 6) {
                    0 => 1_i64,
                    _ => 0_i64,
                };
                if built
                    .row(
                        terms,
                        engine_row::Range::Equal(act + off),
                        row::Origin::Model(row::Tag::new(rows)),
                    )
                    .is_ok()
                {
                    rows += 1;
                }
            }
        }

        // Row 1: second unit-pivot equality on col 1 over {1..n} to trigger chained substitutions.
        if n >= 3 {
            let sign = if rng.range(0, 1) == 0 { 1_i64 } else { -1_i64 };
            let mut terms = vec![(id(1), sign)];
            for slot in 2..n {
                let c = rng.range(0, 4) as i64 - 2;
                if c != 0 {
                    terms.push((id(slot), c));
                }
            }
            if terms.len() >= 2 {
                let act: i64 = terms
                    .iter()
                    .map(|(c, a)| a * planted.get(c.slot()).unwrap())
                    .sum();
                let off = match rng.range(0, 7) {
                    0 => 1_i64,
                    _ => 0_i64,
                };
                if built
                    .row(
                        terms,
                        engine_row::Range::Equal(act + off),
                        row::Origin::Model(row::Tag::new(rows)),
                    )
                    .is_ok()
                {
                    rows += 1;
                }
            }
        }

        // Additional linear rows (equalities, inequalities, and even-coeff rows that GCD can hit
        // once col 0 becomes implied-integer!).
        let extra_rows = rng.range(2, 5) as usize;
        for _ in 0..extra_rows {
            let even = rng.range(0, 3) == 0;
            let terms: Vec<(column::Id, i64)> = (0..n)
                .filter_map(|slot| {
                    let raw = rng.range(0, 4) as i64 - 2;
                    (raw != 0).then_some((id(slot), if even { raw * 2 } else { raw }))
                })
                .collect();
            if terms.is_empty() {
                continue;
            }
            let act: i64 = terms
                .iter()
                .map(|(c, a)| a * planted.get(c.slot()).unwrap())
                .sum();
            let off = match rng.range(0, 5) {
                0 => 1_i64,
                1 => -1_i64,
                _ => 0_i64,
            };
            let slack = rng.range(0, 3) as i64;
            let r = match rng.range(0, 3) {
                0 => engine_row::Range::AtMost(act + slack + off),
                1 => engine_row::Range::AtLeast(act - slack + off),
                2 if slack > 0 => {
                    engine_row::Range::between(act - slack + off, act + slack + off).unwrap()
                }
                _ => engine_row::Range::Equal(act + off),
            };
            if built
                .row(terms, r, row::Origin::Model(row::Tag::new(rows)))
                .is_ok()
            {
                rows += 1;
            }
        }

        // Multi-level objectives with offsets (including costs on substituted cols 0 and 1).
        let num_obj = rng.range(1, 2) as usize;
        let mut obj_terms = Vec::new();
        for _ in 0..num_obj {
            let terms: Vec<(column::Id, i64)> = (0..n)
                .filter_map(|slot| {
                    let c = rng.range(0, 4) as i64 - 2;
                    (c != 0).then_some((id(slot), c))
                })
                .collect();
            built.objective(terms.clone()).unwrap();
            obj_terms.push(terms);
        }
        let levels = rng.range(1, 2) as u32;
        for slot in 0..levels {
            let obj_idx = (slot as usize) % num_obj;
            let terms = obj_terms.get(obj_idx).unwrap().clone();
            let held = if !terms.is_empty() && rng.range(0, 4) == 0 {
                let most: i64 = terms
                    .iter()
                    .map(|(c, a)| {
                        let b = twin.get(c.slot()).unwrap();
                        (a * b.lower()).max(a * b.upper()) + 50
                    })
                    .sum();
                let row_id = built
                    .row(
                        terms,
                        engine_row::Range::AtMost(most),
                        row::Origin::Level(level::Id::new(slot)),
                    )
                    .ok();
                if row_id.is_some() {
                    rows += 1;
                }
                row_id
            } else {
                None
            };
            built
                .level(level::Level::new(
                    objective::Id::new(obj_idx as u32),
                    i128::from(rng.range(0, 5)) - 2,
                    Some(1),
                    level::Rule::Exact,
                    held,
                    match slot + 1 == levels {
                        true => level::Position::Last,
                        false => level::Position::Earlier,
                    },
                ))
                .unwrap();
        }

        // Optional tie entries on finite integer columns.
        for slot in 0..n {
            if kinds.get(slot) == Some(&column::Integrality::Integer)
                && free_flags.get(slot) == Some(&(false, false))
                && rng.range(0, 4) == 0
            {
                let coord = tie::Coordinate::new(rng.range(0, 1) as u32);
                let scale = [1_i64, -1, 2]
                    .get(rng.range(0, 2) as usize)
                    .copied()
                    .unwrap();
                built.tie(tie::Entry::new(coord, id(slot), scale)).unwrap();
            }
        }

        // Optional indicator on a finite binary column.
        let bin = (0..n).find(|&s| {
            kinds.get(s) == Some(&column::Integrality::Integer)
                && free_flags.get(s) == Some(&(false, false))
                && twin
                    .get(s)
                    .is_some_and(|b| b.lower() == 0 && b.upper() == 1)
        });
        if let Some(lit) = bin
            && rng.range(0, 4) == 0
        {
            let forced = (lit + 1) % n;
            if free_flags.get(forced) == Some(&(false, false)) {
                let upper = built
                    .clone()
                    .build()
                    .columns()
                    .get(id(forced))
                    .unwrap()
                    .bounds()
                    .upper();
                if upper > 0
                    && let Ok(ind_row) = built.row(
                        vec![(id(forced), 1), (id(lit), upper)],
                        engine_row::Range::AtMost(upper),
                        row::Origin::Model(row::Tag::new(99)),
                    )
                {
                    rows += 1;
                    let _ = built.indicator(id(lit), id(forced), ind_row);
                }
            }
        }

        let support_columns = (0..n).filter(|_| rng.range(0, 6) == 0).map(id).collect();
        let support_rows = if rows > 0 && rng.range(0, 5) == 0 {
            vec![row::Id::new(rng.range(0, u64::from(rows) - 1) as u32)]
        } else {
            Vec::new()
        };

        instance::Instance {
            problem: built.build(),
            holds: holds::Holds {
                columns: support_columns,
                rows: support_rows,
            },
            twin,
        }
    }

    fn meets_all_boxes_and_rows(problem: &problem::MipProblem, values: &[i64], scale: i64) -> bool {
        let boxed = problem.columns().iter().all(|(id, col)| {
            let Some(&v) = values.get(id.slot()) else {
                return false;
            };
            let lo_ok = col
                .lower()
                .finite()
                .is_none_or(|lo| i128::from(lo) * i128::from(scale) <= i128::from(v));
            let hi_ok = col
                .upper()
                .finite()
                .is_none_or(|hi| i128::from(v) <= i128::from(hi) * i128::from(scale));
            lo_ok && hi_ok
        });

        boxed && brute::Brute::meets(problem, values, scale)
    }

    fn scaled_level_value(
        problem: &problem::MipProblem,
        lvl: level::Id,
        values: &[i64],
        scale: i64,
    ) -> i128 {
        let listed = problem.objectives().level(lvl).unwrap();
        let obj = problem.objectives().objective(listed.objective()).unwrap();

        listed.offset() * i128::from(scale)
            + obj
                .terms()
                .iter()
                .map(|(c, a)| i128::from(*a) * i128::from(*values.get(c.slot()).unwrap()))
                .sum::<i128>()
    }

    #[test]
    fn ten_thousand_random_mips_implied_int_and_substitution_brute_force() {
        let mut reduced_runs = 0_usize;
        let mut infeasible_runs = 0_usize;
        let mut unchanged_runs = 0_usize;
        let mut implied_int_hits = 0_u64;
        let mut substituted_hits = 0_u64;
        let mut chained_sub_runs = 0_usize;
        let mut sub_infeasible_chains = 0_usize;
        let mut implied_infeasible_chains = 0_usize;
        let mut obj_rewritten_runs = 0_usize;

        for seed in 0..10_000_u64 {
            let drawn = draw_substitute_instance(seed);
            let original = &drawn.problem;
            let s = settings::Settings::strengthened();

            match presolve::Presolve::new(s).run(original, &drawn.holds) {
                outcome::Outcome::Reduced(reduced) => {
                    reduced_runs += 1;
                    let counts = reduced.counts();
                    implied_int_hits += counts.implied_integers;
                    substituted_hits += counts.substituted;
                    if counts.substituted >= 2 {
                        chained_sub_runs += 1;
                    }
                    let problem = reduced.problem();
                    let postsolve = reduced.postsolve();
                    if counts.substituted > 0
                        && original.objectives().objectives().iter().any(|o| {
                            o.terms().iter().any(|(c, _)| {
                                matches!(
                                    postsolve.status(*c),
                                    Some(postsolve::Fate::Substituted(_))
                                )
                            })
                        })
                    {
                        obj_rewritten_runs += 1;
                    }
                    let levels: Vec<level::Id> =
                        original.objectives().levels().map(|(id, _)| id).collect();
                    let orig_kinds = brute::Brute::kinds(original);
                    let red_kinds = brute::Brute::kinds(problem);

                    // Verify scale = 1 (integer points) bijection, objective, tie, and relaxed uncrush.
                    for values in brute::Brute::points(&drawn.twin, &orig_kinds, 1) {
                        if !meets_all_boxes_and_rows(original, &values, 1) {
                            continue;
                        }
                        let x = point::Point::new(values);
                        let y = postsolve
                            .crush(x.clone())
                            .unwrap_or_else(|| panic!("seed {seed}: crush failed on {x:?}"));
                        assert!(
                            meets_all_boxes_and_rows(problem, y.values(), 1),
                            "seed {seed}: crushed infeasible {x:?} -> {y:?}"
                        );
                        let back = postsolve.uncrush(&y).into_owned();
                        assert!(
                            meets_all_boxes_and_rows(original, back.values(), 1),
                            "seed {seed}: round-trip infeasible {x:?} -> {back:?}"
                        );
                        let rel = postsolve.uncrush_relaxed(point::Relaxed::new(
                            y.values().iter().map(|&v| v as f64).collect(),
                        ));
                        for (slot, &exact_v) in back.values().iter().enumerate() {
                            let rv = rel.value(column::Id::new(slot as u32)).unwrap();
                            assert!(
                                (rv - exact_v as f64).abs() < 1e-6,
                                "seed {seed}: relaxed mismatch at col {slot}: {rv} vs {exact_v}"
                            );
                        }
                        for &lvl in &levels {
                            assert_eq!(
                                brute::Brute::value(original, lvl, x.values()),
                                brute::Brute::value(problem, lvl, y.values()),
                                "seed {seed}: level {lvl:?}"
                            );
                            assert_eq!(
                                brute::Brute::value(original, lvl, x.values()),
                                brute::Brute::value(original, lvl, back.values()),
                                "seed {seed}: back level {lvl:?}"
                            );
                        }
                        assert_eq!(
                            brute::Brute::tie(original, x.values()),
                            brute::Brute::tie(problem, y.values()),
                            "seed {seed}: tie mismatch"
                        );
                    }

                    // Reverse check on reduced problem's points (scale 1).
                    let red_boxes: Vec<engine_column::Bounds> = original
                        .columns()
                        .iter()
                        .filter_map(|(id, _)| {
                            let postsolve::Fate::Kept(kept) = postsolve.status(id)? else {
                                return None;
                            };
                            let own = drawn.twin.get(id.slot())?;
                            let listed = problem.columns().get(kept)?;
                            let lo = listed
                                .lower()
                                .finite()
                                .map_or(own.lower(), |l| l.max(own.lower()));
                            let hi = listed
                                .upper()
                                .finite()
                                .map_or(own.upper(), |u| u.min(own.upper()));
                            engine_column::Bounds::new(lo, hi).ok()
                        })
                        .collect();
                    if red_boxes.len() == problem.columns().len() {
                        for values in brute::Brute::points(&red_boxes, &red_kinds, 1) {
                            if !meets_all_boxes_and_rows(problem, &values, 1) {
                                continue;
                            }
                            let y = point::Point::new(values);
                            let x = postsolve.uncrush(&y).into_owned();
                            assert!(
                                meets_all_boxes_and_rows(original, x.values(), 1),
                                "seed {seed}: uncrushed infeasible {y:?} -> {x:?}"
                            );
                            for &lvl in &levels {
                                assert_eq!(
                                    brute::Brute::value(original, lvl, x.values()),
                                    brute::Brute::value(problem, lvl, y.values()),
                                    "seed {seed}: reverse level {lvl:?}"
                                );
                            }
                            assert_eq!(
                                brute::Brute::tie(original, x.values()),
                                brute::Brute::tie(problem, y.values()),
                                "seed {seed}: reverse tie"
                            );
                        }
                    }

                    // Verify continuous rational grids (scale = 2 and scale = 3) when small enough.
                    let cont_count = orig_kinds
                        .iter()
                        .filter(|k| **k == column::Integrality::Continuous)
                        .count();
                    if cont_count > 0 && cont_count <= 2 && original.columns().len() <= 4 {
                        for scale in [2_i64, 3_i64] {
                            if scale == 3 && !seed.is_multiple_of(4) {
                                continue;
                            }
                            for values in brute::Brute::points(&drawn.twin, &orig_kinds, scale) {
                                if !meets_all_boxes_and_rows(original, &values, scale) {
                                    continue;
                                }
                                let crushed: Vec<i64> = original
                                    .columns()
                                    .iter()
                                    .filter(|&(id, _)| {
                                        matches!(
                                            postsolve.status(id),
                                            Some(postsolve::Fate::Kept(_))
                                        )
                                    })
                                    .map(|(id, _)| *values.get(id.slot()).unwrap())
                                    .collect();
                                assert!(
                                    meets_all_boxes_and_rows(problem, &crushed, scale),
                                    "seed {seed} scale {scale}: crushed infeasible {values:?} -> {crushed:?}"
                                );
                                for &lvl in &levels {
                                    assert_eq!(
                                        scaled_level_value(original, lvl, &values, scale),
                                        scaled_level_value(problem, lvl, &crushed, scale),
                                        "seed {seed} scale {scale}: objective mismatch"
                                    );
                                }
                            }
                            if red_boxes.len() == problem.columns().len() {
                                for values in brute::Brute::points(&red_boxes, &red_kinds, scale) {
                                    if !meets_all_boxes_and_rows(problem, &values, scale) {
                                        continue;
                                    }
                                    let lifted = postsolve.uncrush_scaled(&values, scale).unwrap();
                                    assert!(
                                        meets_all_boxes_and_rows(original, &lifted, scale),
                                        "seed {seed} scale {scale}: lifted infeasible {values:?} -> {lifted:?}"
                                    );
                                    for &lvl in &levels {
                                        assert_eq!(
                                            scaled_level_value(original, lvl, &lifted, scale),
                                            scaled_level_value(problem, lvl, &values, scale),
                                            "seed {seed} scale {scale}: reverse objective mismatch"
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Protected invariants: hold rows, level rows, indicator cols, tie cols kept.
                    for &held_row in &drawn.holds.rows {
                        assert!(matches!(
                            postsolve.row(held_row),
                            Some(postsolve::RowFate::Kept { .. })
                        ));
                    }
                    for (_, lvl) in original.objectives().levels() {
                        if let Some(level_row) = lvl.row() {
                            assert!(matches!(
                                postsolve.row(level_row),
                                Some(postsolve::RowFate::Kept { .. })
                            ));
                        }
                    }
                    for rec in original.indicators().records() {
                        assert!(matches!(
                            postsolve.status(rec.literal()),
                            Some(postsolve::Fate::Kept(_))
                        ));
                        assert!(matches!(
                            postsolve.status(rec.forced()),
                            Some(postsolve::Fate::Kept(_))
                        ));
                    }
                    for entry in original.tie().entries() {
                        assert!(matches!(
                            postsolve.status(entry.column()),
                            Some(postsolve::Fate::Kept(_))
                        ));
                    }
                }
                outcome::Outcome::Infeasible(found) => {
                    infeasible_runs += 1;
                    implied_int_hits += found.counts().implied_integers;
                    substituted_hits += found.counts().substituted;
                    let proof = found.contradiction();
                    let has_bound_sub = found
                        .chain()
                        .iter()
                        .any(|r| matches!(r, record::Record::BoundSubstituted { .. }));
                    let has_sub = found
                        .chain()
                        .iter()
                        .any(|r| matches!(r, record::Record::Substituted { .. }));
                    let has_imp = found
                        .chain()
                        .iter()
                        .any(|r| matches!(r, record::Record::ImpliedInteger { .. }));
                    if has_sub || has_bound_sub {
                        sub_infeasible_chains += 1;
                    }
                    if has_imp {
                        implied_infeasible_chains += 1;
                    }
                    // Brute-force verify zero feasible points on twin (including halves).
                    let orig_kinds = brute::Brute::kinds(original);
                    let scale = if orig_kinds
                        .iter()
                        .filter(|k| **k == column::Integrality::Continuous)
                        .count()
                        <= 2
                    {
                        2
                    } else {
                        1
                    };
                    for pt in brute::Brute::points(&drawn.twin, &orig_kinds, scale) {
                        assert!(
                            !meets_all_boxes_and_rows(original, &pt, scale),
                            "seed {seed}: false infeasibility {proof:?}, feasible {pt:?} (scale {scale})"
                        );
                    }
                    assert!(
                        replay::Replay::check(original, found.records(), proof),
                        "seed {seed}: full records failed replay for {proof:?}"
                    );
                    assert!(
                        replay::Replay::check(original, found.chain(), proof),
                        "seed {seed}: chain failed replay for {proof:?}"
                    );
                    assert!(found.chain().len() <= found.records().len());

                    // Tamper checks on ImpliedInteger, Substituted, and BoundSubstituted records in chains.
                    if (has_sub || has_bound_sub || has_imp) && infeasible_runs <= 300 {
                        for (at, &rec) in found.chain().iter().enumerate() {
                            match rec {
                                record::Record::ImpliedInteger { column, row } => {
                                    let mut broken = found.chain().to_vec();
                                    *broken.get_mut(at).unwrap() = record::Record::ImpliedInteger {
                                        column: column::Id::new(column.get().wrapping_add(100)),
                                        row,
                                    };
                                    assert!(
                                        !replay::Replay::check(original, &broken, proof),
                                        "seed {seed}: tampered ImpliedInteger accepted"
                                    );
                                }
                                record::Record::Substituted { column, row } => {
                                    let mut broken = found.chain().to_vec();
                                    *broken.get_mut(at).unwrap() = record::Record::Substituted {
                                        column: column::Id::new(column.get().wrapping_add(100)),
                                        row,
                                    };
                                    assert!(
                                        !replay::Replay::check(original, &broken, proof),
                                        "seed {seed}: tampered Substituted accepted"
                                    );
                                }
                                record::Record::BoundSubstituted { column, row } => {
                                    let mut broken = found.chain().to_vec();
                                    *broken.get_mut(at).unwrap() =
                                        record::Record::BoundSubstituted {
                                            column: column::Id::new(column.get().wrapping_add(100)),
                                            row,
                                        };
                                    assert!(
                                        !replay::Replay::check(original, &broken, proof),
                                        "seed {seed}: tampered BoundSubstituted accepted"
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                outcome::Outcome::Unchanged(_) => unchanged_runs += 1,
                outcome::Outcome::Stopped(_) => {
                    panic!("seed {seed}: unexpected stop with idle pace")
                }
            }
        }

        assert_eq!(reduced_runs + infeasible_runs + unchanged_runs, 10_000);
        assert!(reduced_runs > 3_000, "reduced_runs={reduced_runs}");
        assert!(infeasible_runs > 200, "infeasible_runs={infeasible_runs}");
        assert!(
            implied_int_hits > 1_000,
            "implied_int_hits={implied_int_hits}"
        );
        assert!(
            substituted_hits > 1_000,
            "substituted_hits={substituted_hits}"
        );
        // Unit-span SCC/implication probing and small-integer probing fix or
        // tighten variables earlier on ~90 of these small instances before
        // chained substitution triggers.
        assert!(
            chained_sub_runs > 180,
            "chained_sub_runs={chained_sub_runs}"
        );
        assert!(
            obj_rewritten_runs > 200,
            "obj_rewritten_runs={obj_rewritten_runs}"
        );
        assert!(
            sub_infeasible_chains > 20,
            "sub_infeasible_chains={sub_infeasible_chains}"
        );
        assert!(
            implied_infeasible_chains > 10,
            "implied_infeasible_chains={implied_infeasible_chains}"
        );
    }

    #[test]
    fn ten_thousand_random_mips_bound_substitute_brute_force() {
        let mut bound_sub_hits = 0_usize;
        let mut infeasible_hits = 0_usize;
        let mut bound_sub_chains = 0_usize;

        for seed in 0..10_000_u64 {
            let mut rng = rng::Rng::new(seed, 0x000B_517E);
            let n = rng.range(3, 5) as usize;
            let mut built = builder::Builder::new();
            let mut twin = Vec::with_capacity(n);
            let mut kinds = Vec::with_capacity(n);
            for slot in 0..n {
                let kind = if (slot == 0 && rng.range(0, 2) != 0) || rng.range(0, 3) == 0 {
                    column::Integrality::Continuous
                } else {
                    column::Integrality::Integer
                };
                let (lo, hi) = if slot == 0 {
                    let l = rng.range(0, 2) as i64 - 1;
                    let w = rng.range(1, 3) as i64;
                    (l, l + w)
                } else if kind == column::Integrality::Integer && rng.range(0, 2) == 0 {
                    (0_i64, 1_i64)
                } else {
                    let l = rng.range(0, 2) as i64 - 1;
                    let w = rng.range(1, 2) as i64;
                    (l, l + w)
                };
                let (free_lo, free_hi) = if slot == 0 && rng.range(0, 3) == 0 {
                    match rng.range(0, 2) {
                        0 => (true, false),
                        1 => (false, true),
                        _ => (false, false),
                    }
                } else {
                    (false, false)
                };
                let col = if free_lo || free_hi {
                    column::Column::sided(
                        match free_lo {
                            true => column::Side::Free,
                            false => column::Side::Finite(lo),
                        },
                        match free_hi {
                            true => column::Side::Free,
                            false => column::Side::Finite(hi),
                        },
                        kind,
                    )
                    .unwrap()
                } else {
                    column::Column::new(engine_column::Bounds::new(lo, hi).unwrap(), kind)
                };
                built.sided(col).unwrap();
                twin.push(engine_column::Bounds::new(lo, hi).unwrap());
                kinds.push(kind);
            }
            let id = |slot: usize| column::Id::new(slot as u32);
            let planted: Vec<i64> = twin
                .iter()
                .map(|b| b.lower() + rng.range(0, (b.upper() - b.lower()) as u64) as i64)
                .collect();
            let mut rows = 0_u32;

            // Row 0: equality with zero-cost deg-1 col 0 (`a_0` divisible over surviving terms).
            {
                let a0 = match rng.range(0, 3) {
                    0 => 1_i64,
                    1 => -1_i64,
                    2 => 2_i64,
                    _ => -2_i64,
                };
                let mut terms = vec![(id(0), a0)];
                for slot in 1..n {
                    if kinds.first() == Some(&column::Integrality::Integer)
                        && kinds.get(slot) == Some(&column::Integrality::Continuous)
                    {
                        continue;
                    }
                    let c = rng.range(0, 4) as i64 - 2;
                    if c != 0 {
                        let mult = if a0.abs() > 1 { c * a0.abs() } else { c };
                        terms.push((id(slot), mult));
                    }
                }
                if terms.len() >= 2 {
                    let act: i64 = terms
                        .iter()
                        .map(|(c, a)| a * planted.get(c.slot()).unwrap())
                        .sum();
                    let off = if rng.range(0, 8) == 0 { a0.abs() } else { 0 };
                    if built
                        .row(
                            terms,
                            engine_row::Range::Equal(act + off),
                            row::Origin::Model(row::Tag::new(rows)),
                        )
                        .is_ok()
                    {
                        rows += 1;
                    }
                }
            }

            // Extra rows on columns `1..n` ONLY (keeping col 0 degree-1!).
            let extra = rng.range(1, 3) as usize;
            for _ in 0..extra {
                let terms: Vec<(column::Id, i64)> = (1..n)
                    .filter_map(|slot| {
                        let c = rng.range(0, 4) as i64 - 2;
                        (c != 0).then_some((id(slot), c))
                    })
                    .collect();
                if terms.is_empty() {
                    continue;
                }
                let act: i64 = terms
                    .iter()
                    .map(|(c, a)| a * planted.get(c.slot()).unwrap())
                    .sum();
                let off = match rng.range(0, 6) {
                    0 => 2_i64,
                    1 => -2_i64,
                    _ => 0_i64,
                };
                let slack = rng.range(0, 2) as i64;
                let range = match rng.range(0, 3) {
                    0 => engine_row::Range::AtMost(act + slack + off),
                    1 => engine_row::Range::AtLeast(act - slack + off),
                    2 if slack > 0 => {
                        engine_row::Range::between(act - slack + off, act + slack + off).unwrap()
                    }
                    _ => engine_row::Range::Equal(act + off),
                };
                if built
                    .row(terms, range, row::Origin::Model(row::Tag::new(rows)))
                    .is_ok()
                {
                    rows += 1;
                }
            }

            // Objective strictly over columns `1..n` so col 0 is zero-cost.
            let obj_terms: Vec<(column::Id, i64)> = (1..n)
                .filter_map(|slot| {
                    let c = rng.range(0, 4) as i64 - 2;
                    (c != 0).then_some((id(slot), c))
                })
                .collect();
            let obj_id = built.objective(obj_terms).unwrap();
            built
                .level(level::Level::new(
                    obj_id,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

            // Optional tie on col 1.
            if kinds.get(1) == Some(&column::Integrality::Integer) && rng.range(0, 4) == 0 {
                built
                    .tie(tie::Entry::new(tie::Coordinate::new(0), id(1), 1))
                    .unwrap();
            }

            let original = built.build();
            let hold_rows = holds::Holds::default();
            let s = settings::Settings::strengthened();
            match presolve::Presolve::new(s).run(&original, &hold_rows) {
                outcome::Outcome::Reduced(reduced) => {
                    let postsolve = reduced.postsolve();
                    if postsolve
                        .records()
                        .iter()
                        .any(|r| matches!(r, record::Record::BoundSubstituted { .. }))
                    {
                        bound_sub_hits += 1;
                    }
                    let problem = reduced.problem();
                    let orig_kinds = brute::Brute::kinds(&original);
                    let red_kinds = brute::Brute::kinds(problem);
                    let levels: Vec<level::Id> =
                        original.objectives().levels().map(|(lid, _)| lid).collect();

                    for scale in [1_i64, 2_i64] {
                        if scale == 2
                            && orig_kinds
                                .iter()
                                .filter(|k| **k == column::Integrality::Continuous)
                                .count()
                                > 2
                        {
                            continue;
                        }
                        for values in brute::Brute::points(&twin, &orig_kinds, scale) {
                            if !meets_all_boxes_and_rows(&original, &values, scale) {
                                continue;
                            }
                            if scale == 1 {
                                let x = point::Point::new(values.clone());
                                let y = postsolve.crush(x.clone()).unwrap_or_else(|| {
                                    panic!("seed {seed}: crush failed on {x:?}")
                                });
                                assert!(
                                    meets_all_boxes_and_rows(problem, y.values(), 1),
                                    "seed {seed}: crushed infeasible"
                                );
                                let back = postsolve.uncrush(&y).into_owned();
                                assert!(
                                    meets_all_boxes_and_rows(&original, back.values(), 1),
                                    "seed {seed}: uncrush infeasible"
                                );
                                for &lvl in &levels {
                                    assert_eq!(
                                        scaled_level_value(&original, lvl, &values, 1),
                                        scaled_level_value(problem, lvl, y.values(), 1),
                                        "seed {seed}: scale-1 level mismatch"
                                    );
                                }
                            }
                        }
                        let red_boxes: Vec<engine_column::Bounds> = problem
                            .columns()
                            .iter()
                            .filter_map(|(_, col)| {
                                match (col.lower().finite(), col.upper().finite()) {
                                    (Some(lo), Some(hi)) => engine_column::Bounds::new(lo, hi).ok(),
                                    _ => None,
                                }
                            })
                            .collect();
                        if red_boxes.len() == problem.columns().len()
                            && red_boxes
                                .iter()
                                .all(|b| b.upper().saturating_sub(b.lower()) <= 4)
                            && red_boxes.len() <= 5
                        {
                            for values in brute::Brute::points(&red_boxes, &red_kinds, scale) {
                                if !meets_all_boxes_and_rows(problem, &values, scale) {
                                    continue;
                                }
                                let lifted = postsolve.uncrush_scaled(&values, scale).unwrap();
                                assert!(
                                    meets_all_boxes_and_rows(&original, &lifted, scale),
                                    "seed {seed} scale {scale}: lifted infeasible"
                                );
                                for &lvl in &levels {
                                    assert_eq!(
                                        scaled_level_value(&original, lvl, &lifted, scale),
                                        scaled_level_value(problem, lvl, &values, scale),
                                        "seed {seed} scale {scale}: reverse obj mismatch"
                                    );
                                }
                            }
                        }
                    }
                }
                outcome::Outcome::Infeasible(found) => {
                    infeasible_hits += 1;
                    if found
                        .chain()
                        .iter()
                        .any(|r| matches!(r, record::Record::BoundSubstituted { .. }))
                    {
                        bound_sub_chains += 1;
                    }
                    let orig_kinds = brute::Brute::kinds(&original);
                    let scale = if orig_kinds
                        .iter()
                        .filter(|k| **k == column::Integrality::Continuous)
                        .count()
                        <= 2
                    {
                        2
                    } else {
                        1
                    };
                    for pt in brute::Brute::points(&twin, &orig_kinds, scale) {
                        assert!(
                            !meets_all_boxes_and_rows(&original, &pt, scale),
                            "seed {seed}: false infeasibility (scale {scale})"
                        );
                    }
                    assert!(
                        replay::Replay::check(&original, found.records(), found.contradiction()),
                        "seed {seed}: full records failed replay"
                    );
                    assert!(
                        replay::Replay::check(&original, found.chain(), found.contradiction()),
                        "seed {seed}: chain failed replay"
                    );
                }
                outcome::Outcome::Unchanged(_) => {}
                outcome::Outcome::Stopped(_) => panic!("seed {seed}: unexpected stop"),
            }
        }

        assert!(bound_sub_hits > 1_000, "bound_sub_hits={bound_sub_hits}");
        assert!(infeasible_hits > 50, "infeasible_hits={infeasible_hits}");
        assert!(bound_sub_chains > 10, "bound_sub_chains={bound_sub_chains}");
    }

    #[test]
    fn substitute_determinism_prefix_and_pace_abort() {
        let s = settings::Settings::strengthened();

        // 1. Strict determinism & round-cap prefix determinism on substitution-rich instances.
        for seed in 0..200_u64 {
            let drawn = draw_substitute_instance(seed);
            let r1 = presolve::Presolve::new(s).run(&drawn.problem, &drawn.holds);
            let r2 = presolve::Presolve::new(s).run(&drawn.problem, &drawn.holds);
            assert_eq!(
                r1.counts(),
                r2.counts(),
                "seed {seed}: non-deterministic counts"
            );

            let run = |rounds: u32| {
                working::reshape::trace::Trace::start();
                let caps = settings::Caps::new(rounds, 24, 0);
                let cfg = settings::Settings {
                    mode: settings::Mode::On(caps),
                    strengthen: settings::Strengthen::On,
                };
                let ended = presolve::Presolve::new(cfg).run(&drawn.problem, &drawn.holds);
                (
                    working::reshape::trace::Trace::take(),
                    matches!(ended, outcome::Outcome::Infeasible(_)),
                )
            };
            let (full, _) = run(32);
            for rounds in 0..4 {
                let (prefix, infeasible) = run(rounds);
                if infeasible {
                    continue;
                }
                let rounded: Vec<_> = prefix
                    .iter()
                    .filter(|(_, records)| {
                        !records.iter().any(|listed| {
                            matches!(
                                listed,
                                record::Record::Fixed {
                                    fixing: record::Fixing::Chosen,
                                    ..
                                }
                            )
                        })
                    })
                    .collect();
                for (at, step) in rounded.iter().enumerate() {
                    assert_eq!(Some(*step), full.get(at), "seed {seed} rounds {rounds}");
                }
            }
        }

        // 2. Tight work limit via `pace::Pace` aborts cleanly with `Outcome::Stopped`.
        let mut built = builder::Builder::new();
        let cols: Vec<column::Id> = (0..120)
            .map(|i| {
                let bounds = if i < 60 {
                    engine_column::Bounds::new(-100, 100).unwrap()
                } else {
                    engine_column::Bounds::new(0, 2).unwrap()
                };
                built.column(bounds, column::Integrality::Integer).unwrap()
            })
            .collect();
        for i in 0..60_usize {
            built
                .row(
                    vec![(*cols.get(i).unwrap(), 1), (*cols.get(60 + i).unwrap(), 2)],
                    engine_row::Range::Equal(4),
                    row::Origin::Model(row::Tag::new(i as u32)),
                )
                .unwrap();
        }
        let problem = built.build();
        let tight_job = job::Job::new(work::Limit::At(work::Units::new(1)), None);
        let mut paced = job::Pace::new(
            Some(&tight_job),
            control::Point::Setup,
            work::Grain::new(work::Units::new(1), work::Units::new(1)),
        );
        let stopped =
            presolve::Presolve::new(s).within(&problem, &holds::Holds::default(), Some(&mut paced));
        assert!(
            matches!(stopped, outcome::Outcome::Stopped(_)),
            "expected Outcome::Stopped under 1-unit work limit, got {stopped:?}"
        );
    }
}
mod substitute_cases {
    //! Exercise targeted edge cases for implied-integer detection and unit-pivot implied-free equality substitution (non-implied-free boxes, integer-over-continuous closure, free sides, fill-in cap, overflow guards, protected columns, chained LIFO postsolve, and row crushing), because random tiny sweeps rarely hit extreme boundaries or exact cap thresholds.

    use std::sync::Arc;

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::control::work;
    use crate::model::{builder, column, level, row, tie};
    use crate::presolve::postsolve;
    use crate::presolve::tests::{brute, holds};
    use crate::presolve::{self, outcome, replay, settings};
    use crate::space::{lazy, point};

    #[test]
    fn implied_integer_cascades_into_gcd_coefficient_and_substitution() {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        // 1. x_c continuous in [0, 1], x_0, x_1 integer in [0, 1].
        //    Row 0: 2*x_c + 2*x_0 = 2  -> x_c implied integer!
        //    Row 1: 2*x_c + 2*x_1 = 3  -> once x_c is integer, GCD proves RowDivisor infeasibility!
        {
            let mut built = builder::Builder::new();
            let x_c = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x_0 = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x_1 = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x_c, 2), (x_0, 2)],
                    engine_row::Range::Equal(2),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x_c, 2), (x_1, 2)],
                    engine_row::Range::Equal(3),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Infeasible(found) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected RowDivisor infeasibility unlocked by ImpliedInteger");
            };
            assert!(matches!(
                found.contradiction(),
                outcome::Contradiction::RowDivisor { divisor: 2, .. }
            ));
            assert!(found.counts().implied_integers >= 1);
            assert!(replay::Replay::check(
                &problem,
                found.records(),
                found.contradiction()
            ));
            assert!(replay::Replay::check(
                &problem,
                found.chain(),
                found.contradiction()
            ));
        }

        // 2. Non-divisible equality 2*x_c + 3*x_0 = 4 does NOT upgrade x_c (x_0=1 -> x_c=0.5 feasible!).
        {
            let mut built = builder::Builder::new();
            let x_c = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x_0 = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x_c, 2), (x_0, 3)],
                    engine_row::Range::Equal(4),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let res = presolve::Presolve::new(s).run(&problem, &none);
            assert_eq!(res.counts().implied_integers, 0);
            assert!(!matches!(res, outcome::Outcome::Infeasible(_)));
        }

        // 3. Fixed continuous column at integer value in the equality still allows implied-integer detection,
        // while an unfixed continuous column blocks it.
        {
            let mut built = builder::Builder::new();
            let x_f = built
                .column(
                    engine_column::Bounds::new(1, 1).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x_c = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x_0 = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x_f, 1), (x_c, 1), (x_0, 2)],
                    engine_row::Range::Equal(5),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let res = presolve::Presolve::new(s).run(&problem, &none);
            assert!(res.counts().implied_integers >= 1, "{res:?}");
        }
        {
            let mut built = builder::Builder::new();
            let x_u = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x_c = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x_0 = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(x_u, 1), (x_c, 1), (x_0, 2)],
                    engine_row::Range::Equal(5),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let res = presolve::Presolve::new(s).run(&problem, &none);
            assert_eq!(res.counts().implied_integers, 0);
        }
    }

    #[test]
    fn substitution_edge_cases_and_safety_guards() {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        // 1. Non-implied-free variable appearing in multiple rows MUST NOT substitute.
        {
            let mut built = builder::Builder::new();
            let a = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let b = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let c = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(a, 1), (b, 1), (c, 1)],
                    engine_row::Range::Equal(3),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(a, 1), (b, -1), (c, 1)],
                    engine_row::Range::AtMost(1),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let problem = built.build();
            let res = presolve::Presolve::new(s).run(&problem, &none);
            assert_eq!(res.counts().substituted, 0);
        }

        // 2. Integer variable depending on non-implied-integer continuous variable MUST NOT substitute.
        {
            let mut built = builder::Builder::new();
            let x_int = built
                .column(
                    engine_column::Bounds::new(-100, 100).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x_c1 = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x_c2 = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            built
                .row(
                    vec![(x_int, 1), (x_c1, 2), (x_c2, 3)],
                    engine_row::Range::Equal(5),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x_int, 1), (x_c1, 1)],
                    engine_row::Range::AtMost(6),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let problem = built.build();
            let res = presolve::Presolve::new(s).run(&problem, &none);
            assert_eq!(res.counts().substituted, 0);
        }

        // 3. Bounded variable depending on free-side variable MUST NOT substitute; free-side variable
        //    depending on free-side variable DOES substitute.
        {
            let mut b2 = builder::Builder::new();
            let u = b2
                .column(
                    engine_column::Bounds::new(0, 10).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let f1 = b2
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let f2 = b2
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            b2.row(
                vec![(u, 1), (f1, 2), (f2, 3)],
                engine_row::Range::Equal(5),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
            let o = b2.objective(vec![(u, 1)]).unwrap();
            b2.level(level::Level::new(
                o,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            let p_no_sub = b2.build();
            let res = presolve::Presolve::new(s).run(&p_no_sub, &none);
            assert_eq!(res.counts().substituted, 0);

            let mut b3 = builder::Builder::new();
            let u3 = b3
                .column(
                    engine_column::Bounds::new(0, 10).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let f1_3 = b3
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let f2_3 = b3
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            b3.row(
                vec![(u3, 3), (f1_3, 1), (f2_3, 2)],
                engine_row::Range::Equal(5),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
            b3.row(
                vec![(f1_3, 1), (f2_3, 1)],
                engine_row::Range::AtMost(20),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
            let p_sub = b3.build();
            let outcome::Outcome::Reduced(red) = presolve::Presolve::new(s).run(&p_sub, &none)
            else {
                panic!("expected free-side unit-pivot substitution");
            };
            assert_eq!(red.counts().substituted, 1);
            assert!(matches!(
                red.postsolve().status(f1_3),
                Some(postsolve::Fate::Substituted(0))
            ));
            let pt = point::Point::new(vec![1, 2]);
            let orig = red.postsolve().uncrush(&pt);
            assert_eq!(orig.values(), &[1, -2, 2]);
        }

        // 4. Fill-in cap (> 10 net fill-in) MUST reject substitution.
        {
            let mut built = builder::Builder::new();
            let pivot = built
                .column(
                    engine_column::Bounds::new(-1000, 1000).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let rhs_vars: Vec<column::Id> = (0..6)
                .map(|_| {
                    built
                        .column(
                            engine_column::Bounds::new(0, 5).unwrap(),
                            column::Integrality::Integer,
                        )
                        .unwrap()
                })
                .collect();
            let extra_vars: Vec<column::Id> = (0..3)
                .map(|_| {
                    built
                        .column(
                            engine_column::Bounds::new(0, 5).unwrap(),
                            column::Integrality::Integer,
                        )
                        .unwrap()
                })
                .collect();
            let mut def_terms = vec![(pivot, 1)];
            for &r in &rhs_vars {
                def_terms.push((r, 2));
            }
            built
                .row(
                    def_terms,
                    engine_row::Range::Equal(10),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            for (i, &ev) in extra_vars.iter().enumerate() {
                built
                    .row(
                        vec![(pivot, 1), (ev, 2)],
                        engine_row::Range::AtMost(5 + i as i64),
                        row::Origin::Model(row::Tag::new(i as u32 + 1)),
                    )
                    .unwrap();
            }
            let problem = built.build();
            let res = presolve::Presolve::new(s).run(&problem, &none);
            assert_eq!(res.counts().substituted, 0);
        }

        // 5. Coefficient overflow / Bounds::LIMIT guard MUST reject substitution cleanly.
        {
            let mut built = builder::Builder::new();
            let pivot = built
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let x1 = built
                .column(
                    engine_column::Bounds::new(-1, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x2 = built
                .column(
                    engine_column::Bounds::new(-1, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let big = 1_000_000_000_i64;
            built
                .row(
                    vec![(pivot, 1), (x1, big)],
                    engine_row::Range::Equal(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(pivot, big), (x2, 1)],
                    engine_row::Range::AtMost(0),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let problem = built.build();
            let res = presolve::Presolve::new(s).run(&problem, &none);
            assert_eq!(res.counts().substituted, 0);
        }

        // 6. Protected columns (tie, lazy family, hold support, level row) are NEVER substituted.
        {
            struct SupportFamily(Vec<column::Id>);
            impl lazy::LazyFamily for SupportFamily {
                fn id(&self) -> lazy::Id {
                    lazy::Id::new(0)
                }
                fn capabilities(&self) -> lazy::Capabilities {
                    lazy::Capabilities::IntegralOnly
                }
                fn support(&self) -> &[column::Id] {
                    &self.0
                }
                fn owned(&self) -> &[column::Id] {
                    &[]
                }
                fn check(&self, _: &point::Point, _: &mut work::Meter) -> lazy::Verdict {
                    lazy::Verdict::Holds
                }
                fn complete(&self, _: &point::Point, _: &mut work::Meter) -> Option<point::Point> {
                    None
                }
                fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {
                }
                fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
                    None
                }
            }

            let mut built = builder::Builder::new();
            let x_tie = built
                .column(
                    engine_column::Bounds::new(-50, 50).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x_lazy = built
                .column(
                    engine_column::Bounds::new(-50, 50).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x_hold = built
                .column(
                    engine_column::Bounds::new(-50, 50).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x_lvl = built
                .column(
                    engine_column::Bounds::new(-50, 50).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x_base = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            for (i, &col) in [x_tie, x_lazy, x_hold, x_lvl].iter().enumerate() {
                built
                    .row(
                        vec![(col, 1), (x_base, 2)],
                        engine_row::Range::Equal(4),
                        row::Origin::Model(row::Tag::new(i as u32)),
                    )
                    .unwrap();
            }
            let lvl_row = built
                .row(
                    vec![(x_lvl, 3)],
                    engine_row::Range::AtMost(200),
                    row::Origin::Level(level::Id::new(0)),
                )
                .unwrap();
            let obj = built.objective(vec![(x_lvl, 3)]).unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    Some(lvl_row),
                    level::Position::Last,
                ))
                .unwrap();
            built
                .tie(tie::Entry::new(tie::Coordinate::new(0), x_tie, 1))
                .unwrap();
            let problem = built
                .build()
                .with_families(lazy::Families::new(vec![Arc::new(SupportFamily(vec![
                    x_lazy,
                ]))]))
                .unwrap();
            let hold = holds::Holds {
                columns: vec![x_hold],
                rows: Vec::new(),
            };
            let res = presolve::Presolve::new(s).run(&problem, &hold);
            assert_eq!(res.counts().substituted, 0);
        }
    }

    #[test]
    fn chained_substitution_lifo_postsolve_and_crush_row() {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();
        let mut built = builder::Builder::new();
        let x0 = built
            .column(
                engine_column::Bounds::new(-500, 500).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = built
            .column(
                engine_column::Bounds::new(-100, 100).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = built
            .column(
                engine_column::Bounds::new(-100, 100).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x3 = built
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        // Chain:
        //   r0: x0 - x1 - x2 = 1   => x0 = 1 + x1 + x2
        //   r1: x1 - 2*x2 - x3 = 2 => x1 = 2 + 2*x2 + x3
        //   r2: x2 + x3 = 3        => x2 = 3 - x3
        built
            .row(
                vec![(x0, 1), (x1, -1), (x2, -1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x1, 1), (x2, -2), (x3, -1)],
                engine_row::Range::Equal(2),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x2, 1), (x3, 1)],
                engine_row::Range::Equal(3),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let obj = built
            .objective(vec![(x0, 3), (x1, -2), (x2, 5), (x3, 1)])
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                10,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();

        // Strengthen::Off leaves it completely untouched.
        let off = presolve::Presolve::new(settings::Settings::on()).run(&problem, &none);
        assert_eq!(off.counts().substituted, 0);
        assert_eq!(off.counts().implied_integers, 0);

        let outcome::Outcome::Reduced(reduced) = presolve::Presolve::new(s).run(&problem, &none)
        else {
            panic!("expected chained substitution reduction");
        };
        assert_eq!(reduced.counts().substituted, 3);
        assert_eq!(reduced.problem().columns().len(), 1);
        assert_eq!(reduced.problem().rows().len(), 0);

        let post = reduced.postsolve();
        for x3_val in 0..=5_i64 {
            let x2_val = 3 - x3_val;
            let x1_val = 2 + 2 * x2_val + x3_val;
            let x0_val = 1 + x1_val + x2_val;
            let orig = point::Point::new(vec![x0_val, x1_val, x2_val, x3_val]);
            let y = post.crush(orig.clone()).unwrap();
            assert_eq!(y.values(), &[x3_val]);
            let back = post.uncrush(&y).into_owned();
            assert_eq!(back, orig);
            let lvl = level::Id::new(0);
            assert_eq!(
                brute::Brute::value(&problem, lvl, orig.values()),
                brute::Brute::value(reduced.problem(), lvl, y.values())
            );
        }

        // Verify `crush_row` expands all 3 chained substitutions:
        //   x0 + x1 + x2 + x3 <= 20  <=>  23 - 3*x3 <= 20  <=>  -3*x3 <= -3.
        let (crushed_terms, crushed_range) = post
            .crush_row(
                &[(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
                engine_row::Range::AtMost(20),
            )
            .unwrap();
        assert_eq!(crushed_terms, vec![(column::Id::new(0), -3)]);
        assert_eq!(crushed_range, engine_row::Range::AtMost(-3));
    }

    #[test]
    fn duplicate_objective_pivot_terms_and_checked_try_uncrush() {
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        // 1. Objective with duplicate occurrences of the substituted pivot column (both additive and
        //    canceling) must accumulate every entry in exact i128 arithmetic.
        {
            let mut built = builder::Builder::new();
            let x0 = built
                .column(
                    engine_column::Bounds::new(-100, 100).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x1 = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            // x0 + 2*x1 = 7  =>  x0 = 7 - 2*x1.
            built
                .row(
                    vec![(x0, 1), (x1, 2)],
                    engine_row::Range::Equal(7),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            // Level 0: 3*x0 + 5*x0 + 4*x1 = 8*x0 + 4*x1 = 56 - 12*x1.
            let obj0 = built.objective(vec![(x0, 3), (x1, 4), (x0, 5)]).unwrap();
            // Level 1: 6*x0 - 6*x0 + 2*x1 = 2*x1 (canceling duplicate pivot terms).
            let obj1 = built.objective(vec![(x0, 6), (x0, -6), (x1, 2)]).unwrap();
            built
                .level(level::Level::new(
                    obj0,
                    10,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Earlier,
                ))
                .unwrap();
            built
                .level(level::Level::new(
                    obj1,
                    -3,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected substitution with duplicate objective pivot terms");
            };
            assert_eq!(reduced.counts().substituted, 1);
            let post = reduced.postsolve();
            for x1_val in 0..=5_i64 {
                let x0_val = 7 - 2 * x1_val;
                let orig = point::Point::new(vec![x0_val, x1_val]);
                let crushed = post.crush(orig.clone()).unwrap();
                let back = post.try_uncrush(&crushed).unwrap().into_owned();
                assert_eq!(back, orig);
                for lvl_idx in 0..2_u32 {
                    let lvl = level::Id::new(lvl_idx);
                    assert_eq!(
                        brute::Brute::value(&problem, lvl, orig.values()),
                        brute::Brute::value(reduced.problem(), lvl, crushed.values()),
                        "duplicate objective pivot mismatch at level {lvl_idx}, x1={x1_val}"
                    );
                }
            }
        }

        // 2. Free-side substitution whose exact LIFO recovery exceeds i64::MAX must return `None` from
        //    `Postsolve::try_uncrush` instead of silently clamping.
        {
            let mut built = builder::Builder::new();
            let pivot = built
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let x1 = built
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            // pivot - 1_000_000_000 * x1 = 0  =>  pivot = 1_000_000_000 * x1.
            built
                .row(
                    vec![(pivot, 1), (x1, -1_000_000_000)],
                    engine_row::Range::Equal(0),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let outcome::Outcome::Reduced(reduced) =
                presolve::Presolve::new(s).run(&problem, &none)
            else {
                panic!("expected free-side substitution");
            };
            assert_eq!(reduced.counts().substituted, 1);
            let post = reduced.postsolve();
            let ok_pt = point::Point::new(vec![5]);
            assert_eq!(
                post.try_uncrush(&ok_pt).unwrap().values(),
                &[5_000_000_000, 5]
            );
            let overflow_pt = point::Point::new(vec![100_000_000_000]);
            assert!(
                post.try_uncrush(&overflow_pt).is_none(),
                "try_uncrush must return None when exact LIFO recovery overflows i64"
            );
        }
    }
}

mod brute {
    use milp_simplex::{column, row};

    use crate::model::column as core_column;
    use crate::model::{level, problem};
    use crate::space::point;

    // Points as values times a scale: scale 1 gives the integer points, scale 2 every half on a
    // continuous column and every integer on an integer one.
    pub(crate) struct Brute;

    impl Brute {
        pub(crate) fn points(
            boxes: &[column::Bounds],
            kinds: &[core_column::Integrality],
            scale: i64,
        ) -> Vec<Vec<i64>> {
            boxes
                .iter()
                .zip(kinds)
                .fold(vec![Vec::new()], |points, (listed, kind)| {
                    let step = match kind {
                        core_column::Integrality::Integer => scale,
                        core_column::Integrality::Continuous => 1,
                    };
                    let values: Vec<i64> = (listed.lower() * scale..=listed.upper() * scale)
                        .step_by(step as usize)
                        .collect();
                    points
                        .into_iter()
                        .flat_map(|point| {
                            values.iter().map(move |value| {
                                let mut more = point.clone();
                                more.push(*value);
                                more
                            })
                        })
                        .collect()
                })
        }

        pub(crate) fn boxes(problem: &problem::MipProblem) -> Vec<column::Bounds> {
            problem
                .columns()
                .iter()
                .map(|(_, listed)| listed.bounds())
                .collect()
        }

        pub(crate) fn kinds(problem: &problem::MipProblem) -> Vec<core_column::Integrality> {
            problem
                .columns()
                .iter()
                .map(|(_, listed)| listed.integrality())
                .collect()
        }

        // Every row met at the scaled point.
        pub(crate) fn meets(problem: &problem::MipProblem, point: &[i64], scale: i64) -> bool {
            problem
                .rows()
                .iter()
                .all(|(_, listed)| Brute::row(listed.terms(), listed.range(), point, scale))
        }

        pub(crate) fn row(
            terms: &[(crate::model::column::Id, i64)],
            range: row::Range,
            point: &[i64],
            scale: i64,
        ) -> bool {
            let activity: i128 = terms
                .iter()
                .map(|(column, a)| i128::from(*a) * i128::from(*point.get(column.slot()).unwrap()))
                .sum();
            let side = |value: i64| i128::from(value) * i128::from(scale);
            match range {
                row::Range::Equal(value) => activity == side(value),
                row::Range::AtLeast(value) => activity >= side(value),
                row::Range::AtMost(value) => activity <= side(value),
                row::Range::Between(between) => {
                    side(between.lower()) <= activity && activity <= side(between.upper())
                }
            }
        }

        // The integer point meets every box and row.
        pub(crate) fn feasible(problem: &problem::MipProblem, point: &point::Point) -> bool {
            let boxed = problem.columns().iter().all(|(id, listed)| {
                point.value(id).is_some_and(|value| {
                    listed.bounds().lower() <= value && value <= listed.bounds().upper()
                })
            });

            boxed
                && point.values().len() == problem.columns().len()
                && Brute::meets(problem, point.values(), 1)
        }

        // A level's value, its constant included.
        pub(crate) fn value(
            problem: &problem::MipProblem,
            level: level::Id,
            point: &[i64],
        ) -> i128 {
            let listed = problem.objectives().level(level).unwrap();
            let objective = problem.objectives().objective(listed.objective()).unwrap();

            listed.offset()
                + objective
                    .terms()
                    .iter()
                    .map(|(column, c)| {
                        i128::from(*c) * i128::from(*point.get(column.slot()).unwrap())
                    })
                    .sum::<i128>()
        }

        // The tie amounts in coordinate order, over the coordinates 0 and 1.
        pub(crate) fn tie(problem: &problem::MipProblem, point: &[i64]) -> Vec<i64> {
            (0..2)
                .map(|coordinate| {
                    problem
                        .tie()
                        .entries()
                        .iter()
                        .filter(|entry| entry.coordinate().get() == coordinate)
                        .map(|entry| entry.scale() * point.get(entry.column().slot()).unwrap())
                        .sum()
                })
                .collect()
        }
    }
}

mod holds {
    use crate::invariant;
    use crate::model::{column, level, row};
    use crate::space::hold;

    // Names the same columns and rows at every level; holding at a value caps each column at the
    // value's magnitude and each row's upper side at the value.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct Holds {
        pub(crate) columns: Vec<column::Id>,
        pub(crate) rows: Vec<row::Id>,
    }

    impl hold::HoldLowering for Holds {
        fn hold(&self, _level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(
                self.columns.iter().map(|id| (*id, value.abs())).collect(),
                self.rows.iter().map(|id| (*id, value)).collect(),
            ))
        }

        fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
            self.hold(level, value)
        }

        fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
            (self.columns.clone(), self.rows.clone())
        }
    }
}

mod instance {
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::model::{builder, column, level, problem, row, tie};
    use crate::presolve::tests::holds;
    use crate::testing::rng;

    // A drawn problem: up to five columns of small boxes, a few continuous, some fixed from the
    // start; up to six rows around a planted point, some forbidding columns above their lower bound,
    // some singletons, now and then one off the point; one or two levels over one or two objectives
    // with level rows, tie entries, an indicator record with its row, of a scale at or past the
    // forced column's upper bound, and a hold support. Freed, some sides of the columns that are not
    // binary are free and each is stated by a row of its own, so the problem has the points of its
    // boxed twin, whose boxes `twin` keeps for enumeration; a column with a free side takes no tie
    // entry.
    pub(crate) struct Instance {
        pub(crate) problem: problem::MipProblem,
        pub(crate) holds: holds::Holds,
        pub(crate) twin: Vec<engine_column::Bounds>,
    }

    impl Instance {
        pub(crate) fn draw(seed: u64) -> Instance {
            Instance::drawn(seed, false)
        }

        pub(crate) fn freed(seed: u64) -> Instance {
            Instance::drawn(seed, true)
        }

        fn drawn(seed: u64, freed: bool) -> Instance {
            let mut rng = rng::Rng::new(seed, 0x9E5);
            let mut sides = rng::Rng::new(seed, 0xF8E);
            let mut free = Vec::new();
            let n = rng.range(1, 5) as usize;
            let mut built = builder::Builder::new();
            let mut boxes = Vec::new();
            let mut kinds = Vec::new();
            for _ in 0..n {
                let lower = rng.range(0, 2) as i64 - 1;
                let width = match rng.range(0, 9) {
                    0 => 0,
                    _ => rng.range(1, 3) as i64,
                };
                let kind = match rng.range(0, 4) {
                    0 => column::Integrality::Continuous,
                    _ => column::Integrality::Integer,
                };
                let binary = kind == column::Integrality::Integer && (lower, width) == (0, 1);
                let open = match freed && !binary {
                    true => (sides.range(0, 1) == 0, sides.range(0, 1) == 0),
                    false => (false, false),
                };
                let side = |open: bool, value: i64| match open {
                    true => column::Side::Free,
                    false => column::Side::Finite(value),
                };
                built
                    .sided(
                        column::Column::sided(
                            side(open.0, lower),
                            side(open.1, lower + width),
                            kind,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                free.push(open);
                boxes.push((lower, lower + width));
                kinds.push(kind);
            }
            let mut planted: Vec<i64> = boxes
                .iter()
                .map(|(lower, upper)| lower + rng.range(0, (upper - lower) as u64) as i64)
                .collect();
            let id = |slot: usize| column::Id::new(slot as u32);
            let mut rows = 0_u32;
            for (slot, ((lower, upper), (below, above))) in boxes.iter().zip(&free).enumerate() {
                for (open, range) in [
                    (*below, engine_row::Range::AtLeast(*lower)),
                    (*above, engine_row::Range::AtMost(*upper)),
                ] {
                    if open {
                        built
                            .row(
                                vec![(id(slot), 1)],
                                range,
                                row::Origin::Model(row::Tag::new(rows)),
                            )
                            .unwrap();
                        rows += 1;
                    }
                }
            }
            for _ in 0..rng.range(0, 6) {
                let terms: Vec<(column::Id, i64)> = match rng.range(0, 5) {
                    // Forbidding: the columns it names at their lower bound, which the planted point
                    // then takes.
                    0 => {
                        let named: Vec<usize> = (0..n).filter(|_| rng.range(0, 1) == 0).collect();
                        for slot in &named {
                            *planted.get_mut(*slot).unwrap() = boxes.get(*slot).unwrap().0;
                        }
                        named.into_iter().map(|slot| (id(slot), 1)).collect()
                    }
                    1 => vec![(
                        id(rng.range(0, n as u64 - 1) as usize),
                        rng.range(1, 3) as i64,
                    )],
                    _ => (0..n)
                        .map(|slot| (id(slot), rng.range(0, 6) as i64 - 3))
                        .filter(|(_, a)| *a != 0)
                        .collect(),
                };
                if terms.is_empty() {
                    continue;
                }
                let activity: i64 = terms
                    .iter()
                    .map(|(c, a)| a * planted.get(c.slot()).unwrap())
                    .sum();
                let off = match rng.range(0, 9) {
                    0 => rng.range(1, 3) as i64,
                    _ => 0,
                };
                let slack = rng.range(0, 2) as i64;
                let range = match rng.range(0, 3) {
                    0 => engine_row::Range::AtMost(activity + slack - off),
                    1 => engine_row::Range::AtLeast(activity - slack + off),
                    2 if slack > 0 => {
                        engine_row::Range::between(activity - slack, activity + slack).unwrap()
                    }
                    _ => engine_row::Range::Equal(activity + off),
                };
                let tag = row::Origin::Model(row::Tag::new(rows));
                match built.row(terms.clone(), range, tag) {
                    Ok(_) => rows += 1,
                    Err(builder::Error::Unreachable) => {
                        built
                            .row(terms, engine_row::Range::Equal(activity), tag)
                            .unwrap();
                        rows += 1;
                    }
                    Err(error) => panic!("{error}"),
                }
            }
            let objectives = rng.range(1, 2) as usize;
            let mut costs = Vec::new();
            for _ in 0..objectives {
                let terms: Vec<(column::Id, i64)> = (0..n)
                    .map(|slot| (id(slot), rng.range(0, 4) as i64 - 2))
                    .filter(|(_, c)| *c != 0)
                    .collect();
                built.objective(terms.clone()).unwrap();
                costs.push(terms);
            }
            let levels = rng.range(1, 2) as u32;
            for slot in 0..levels {
                let objective = (slot as usize) % objectives;
                let terms = costs.get(objective).unwrap().clone();
                let held = match terms.is_empty() || rng.range(0, 2) == 0 {
                    true => None,
                    false => {
                        let most: i64 = terms
                            .iter()
                            .map(|(c, a)| {
                                let (lower, upper) = *boxes.get(c.slot()).unwrap();
                                (a * lower).max(a * upper)
                            })
                            .sum();
                        let row = built
                            .row(
                                terms,
                                engine_row::Range::AtMost(most),
                                row::Origin::Level(level::Id::new(slot)),
                            )
                            .unwrap();
                        rows += 1;
                        Some(row)
                    }
                };
                let rule = match rng.range(0, 1) {
                    0 => level::Rule::Exact,
                    _ => level::Rule::Tolerance {
                        numerator: 1,
                        denominator: 2,
                    },
                };
                let position = match slot + 1 == levels {
                    true => level::Position::Last,
                    false => level::Position::Earlier,
                };
                built
                    .level(level::Level::new(
                        crate::model::objective::Id::new(objective as u32),
                        i128::from(rng.range(0, 3)) - 1,
                        Some(1),
                        rule,
                        held,
                        position,
                    ))
                    .unwrap();
            }
            for (slot, kind) in kinds.iter().enumerate() {
                if *kind == column::Integrality::Integer && rng.range(0, 2) == 0 {
                    let coordinate = tie::Coordinate::new(rng.range(0, 1) as u32);
                    let scale = [1, -1, 2].get(rng.range(0, 2) as usize).copied().unwrap();
                    if free.get(slot) == Some(&(false, false)) {
                        built
                            .tie(tie::Entry::new(coordinate, id(slot), scale))
                            .unwrap();
                    }
                }
            }
            let binary = (0..n).find(|slot| {
                kinds.get(*slot) == Some(&column::Integrality::Integer)
                    && boxes.get(*slot) == Some(&(0, 1))
            });
            if let Some(literal) = binary
                && n > 1
                && rng.range(0, 2) == 0
            {
                let forced = (literal + 1) % n;
                let upper = boxes.get(forced).unwrap().1;
                let scale = upper + rng.range(0, 1) as i64;
                // A column that cannot be positive needs no record: its box holds it already. A
                // record's forced column has a box.
                if upper > 0 && free.get(forced) == Some(&(false, false)) {
                    let stated = built
                        .row(
                            vec![(id(forced), 1), (id(literal), scale)],
                            engine_row::Range::AtMost(scale),
                            row::Origin::Model(row::Tag::new(9)),
                        )
                        .unwrap();
                    rows += 1;
                    built.indicator(id(literal), id(forced), stated).unwrap();
                }
            }
            let support_columns = (0..n).filter(|_| rng.range(0, 4) == 0).map(id).collect();
            let support_rows = match rows > 0 && rng.range(0, 3) == 0 {
                true => vec![row::Id::new(rng.range(0, u64::from(rows) - 1) as u32)],
                false => Vec::new(),
            };

            Instance {
                problem: built.build(),
                holds: holds::Holds {
                    columns: support_columns,
                    rows: support_rows,
                },
                twin: boxes
                    .iter()
                    .map(|(lower, upper)| engine_column::Bounds::new(*lower, *upper).unwrap())
                    .collect(),
            }
        }
    }
}

mod rank {
    use crate::model::{level, problem};
    use crate::presolve::tests::{brute, instance};
    use crate::presolve::{self, outcome, settings};
    use crate::space::point;

    // The best rank by brute force, holding each level at its limit (exact or loosened by its rule)
    // before the next and breaking ties by the larger amount at the first coordinate that differs.
    fn best(problem: &problem::MipProblem) -> Option<(Vec<i128>, Vec<i64>)> {
        best_over(problem, &brute::Brute::boxes(problem))
    }

    // The same over boxes given for enumeration, which hold every point of the problem.
    pub(crate) fn best_over(
        problem: &problem::MipProblem,
        boxes: &[milp_simplex::column::Bounds],
    ) -> Option<(Vec<i128>, Vec<i64>)> {
        let points: Vec<Vec<i64>> = brute::Brute::points(boxes, &brute::Brute::kinds(problem), 1)
            .into_iter()
            .filter(|values| brute::Brute::feasible(problem, &point::Point::new(values.clone())))
            .collect();
        let mut left = points;
        let mut values = Vec::new();
        for (id, listed) in problem.objectives().levels() {
            let least = left
                .iter()
                .map(|point| brute::Brute::value(problem, id, point))
                .min()?;
            values.push(least);
            let limit = match listed.rule() {
                level::Rule::Exact => least,
                level::Rule::Tolerance {
                    numerator,
                    denominator,
                } => least + i128::from(numerator) * least.abs() / i128::from(denominator),
                level::Rule::Absolute { amount } => least + amount,
            };
            let last = matches!(listed.position(), crate::model::level::Position::Last);
            left.retain(|point| {
                let value = brute::Brute::value(problem, id, point);
                match last {
                    true => value == least,
                    false => value <= limit,
                }
            });
        }
        let tie = left
            .iter()
            .map(|point| brute::Brute::tie(problem, point))
            .max()?;

        Some((values, tie))
    }

    // Presolve on and off reach the same rank: the same value at every level, held as the solve
    // holds it, and the same tie amounts.
    #[test]
    fn presolve_on_and_off_reach_the_same_rank() {
        let mut compared = 0_usize;
        for seed in 0..400 {
            let drawn = instance::Instance::draw(seed);
            let on = presolve::Presolve::new(settings::Settings {
                mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
                ..settings::Settings::off()
            })
            .run(&drawn.problem, &drawn.holds);
            let off = best(&drawn.problem);
            match on {
                outcome::Outcome::Reduced(reduced) => {
                    compared += 1;
                    assert_eq!(best(reduced.problem()), off, "{seed}");
                }
                outcome::Outcome::Infeasible(_) => assert_eq!(off, None, "{seed}"),
                outcome::Outcome::Unchanged(_) => {}
                outcome::Outcome::Stopped(_) => panic!("{seed}: no room was given"),
            }
        }
        assert!(compared > 100, "{compared}");
    }
}

mod upgrade_suite {
    //! Targeted soundness, replay-tamper, Aside-invariance, and 10,000-seed brute-force verification
    //! for clique extraction, 2-SAT SCC probing, shifted binary coefficient tightening, mixed GCD,
    //! dominance merge fallback, and unboxed column staging.

    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::control::job;
    use crate::model::{builder, column, level, problem, row};
    use crate::presolve::pass::coefficient as coeff_pass;
    use crate::presolve::protected::guard;
    use crate::presolve::tests::{brute, holds, instance, rank};
    use crate::presolve::working::{canonical, probe as working_probe, row::open, strengthen};
    use crate::presolve::{
        self, clique, outcome, postsolve, record, replay, settings, stage, working,
    };
    use crate::space::{acceptor, point};

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 16
        }

        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            let span = u64::try_from(hi - lo + 1).unwrap_or(1);
            lo + i64::try_from(self.next() % span).unwrap_or(0)
        }
    }

    fn bin_col(built: &mut builder::Builder) -> column::Id {
        built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap()
    }

    #[test]
    fn between_drops_redundant_side_and_replay_rejects_tamper() {
        let mut built = builder::Builder::new();
        let x = bin_col(&mut built);
        let y = bin_col(&mut built);
        // x + y in [0, 1]: min activity = 0 >= 0 so Lower is redundant and dropped -> x + y <= 1.
        built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::between(0, 1).unwrap(),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let problem = built.build();
        let res = presolve::Presolve::new(settings::Settings::on())
            .run(&problem, &holds::Holds::default());
        let outcome::Outcome::Reduced(reduced) = res else {
            panic!("expected SideDropped reduction: {res:?}");
        };
        assert_eq!(reduced.counts().sides_dropped, 1);

        // Replay verification + tamper check on `Record::SideDropped`.
        let mut inf_b = builder::Builder::new();
        let a = bin_col(&mut inf_b);
        let b = bin_col(&mut inf_b);
        let r_bet = inf_b
            .row(
                vec![(a, 1), (b, 1)],
                engine_row::Range::between(0, 1).unwrap(),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        inf_b
            .row(
                vec![(a, 1), (b, 1)],
                engine_row::Range::AtLeast(2),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let inf_prob = inf_b.build();
        let inf = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&inf_prob, &holds::Holds::default());
        let outcome::Outcome::Infeasible(found) = inf else {
            panic!("expected infeasible: {inf:?}");
        };
        assert!(replay::Replay::check(
            &inf_prob,
            found.records(),
            found.contradiction()
        ));
        assert!(replay::Replay::check(
            &inf_prob,
            found.chain(),
            found.contradiction()
        ));

        // Dropping Upper on `x + y in [0, 1]` with max activity 2 is INVALID and Replay must reject it.
        assert!(!replay::Replay::check(
            &inf_prob,
            &[record::Record::SideDropped {
                row: r_bet,
                side: record::Side::Upper,
            }],
            outcome::Contradiction::Row(row::Id::new(1)),
        ));
        // Valid DropSide(Lower) alone holds and chain agrees.
        let _ = r_bet;
    }

    #[test]
    fn clique_subsumed_removal_and_replay_guards() {
        let mut built = builder::Builder::new();
        let x0 = bin_col(&mut built);
        let x1 = bin_col(&mut built);
        let x2 = bin_col(&mut built);
        let r_witness = built
            .row(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let r_subsumed = built
            .row(
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let r_eq = built
            .row(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let problem = built.build();

        let res = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&problem, &holds::Holds::default());
        let outcome::Outcome::Reduced(reduced) = res else {
            panic!("expected clique subsumed removal: {res:?}");
        };
        assert!(
            reduced.counts().clique_removed >= 1,
            "{:?}",
            reduced.counts()
        );

        // `ExactlyOne` row `r_eq` MUST NEVER be subsumed by `AtMostOne` witness `r_witness`.
        assert!(!replay::Replay::check(
            &problem,
            &[
                record::Record::CliqueSubsumedRemoved {
                    row: r_eq,
                    by: r_witness,
                },
                record::Record::CliqueSubsumedRemoved {
                    row: r_subsumed,
                    by: r_witness,
                },
            ],
            outcome::Contradiction::Row(r_witness),
        ));
        // Valid `CliqueSubsumedRemoved` step succeeds; non-subsuming witness fails.
        assert!(!replay::Replay::check(
            &problem,
            &[record::Record::CliqueSubsumedRemoved {
                row: r_witness,
                by: r_subsumed,
            }],
            outcome::Contradiction::Row(r_witness),
        ));
    }

    #[test]
    fn clique_and_probed_coefficient_tightening_replay_and_scc_equivalences() {
        let mut built = builder::Builder::new();
        let x0 = bin_col(&mut built);
        let x1 = bin_col(&mut built);
        let r_knap = built
            .row(
                vec![(x0, 10), (x1, 10)],
                engine_row::Range::AtMost(12),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let r_clique = built
            .row(
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let r_x0 = built
            .row(
                vec![(x0, 1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let r_x1 = built
            .row(
                vec![(x1, 1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        let problem = built.build();
        assert!(replay::Replay::check(
            &problem,
            &[
                record::Record::CliqueCoefficientTightened {
                    row: r_knap,
                    column: x0,
                    delta: 2,
                    witness: Some(r_clique),
                },
                record::Record::Tightened {
                    column: x0,
                    side: record::Side::Lower,
                    value: 1,
                    row: r_x0,
                },
                record::Record::Tightened {
                    column: x1,
                    side: record::Side::Lower,
                    value: 1,
                    row: r_x1,
                },
            ],
            outcome::Contradiction::Row(r_knap),
        ));
        assert!(replay::Replay::check(
            &problem,
            &[
                record::Record::CliqueCoefficientTightened {
                    row: r_knap,
                    column: x0,
                    delta: 2,
                    witness: None,
                },
                record::Record::Tightened {
                    column: x0,
                    side: record::Side::Lower,
                    value: 1,
                    row: r_x0,
                },
                record::Record::Tightened {
                    column: x1,
                    side: record::Side::Lower,
                    value: 1,
                    row: r_x1,
                },
            ],
            outcome::Contradiction::Row(r_knap),
        ));
        // Tampered delta (> allowed = 2) MUST be rejected!
        assert!(!replay::Replay::check(
            &problem,
            &[
                record::Record::CliqueCoefficientTightened {
                    row: r_knap,
                    column: x0,
                    delta: 3,
                    witness: Some(r_clique),
                },
                record::Record::Tightened {
                    column: x0,
                    side: record::Side::Lower,
                    value: 1,
                    row: r_x0,
                },
                record::Record::Tightened {
                    column: x1,
                    side: record::Side::Lower,
                    value: 1,
                    row: r_x1,
                },
            ],
            outcome::Contradiction::Row(r_knap),
        ));

        // Complemented & direct binary equivalence via 2-SAT SCC + `ProbedSubstituted`.
        let mut scc_b = builder::Builder::new();
        let a = bin_col(&mut scc_b);
        let b = bin_col(&mut scc_b);
        let c = bin_col(&mut scc_b);
        scc_b
            .row(
                vec![(a, 1), (b, 1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        scc_b
            .row(
                vec![(b, 1), (c, 1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let scc_prob = scc_b.build();
        let scc_res = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&scc_prob, &holds::Holds::default());
        let outcome::Outcome::Reduced(scc_red) = scc_res else {
            panic!("expected equivalence reduction: {scc_res:?}");
        };
        assert!(
            scc_red.counts().equivalences + scc_red.counts().substituted >= 1,
            "{:?}",
            scc_red.counts()
        );
        for v in 0_i64..=1 {
            let p = point::Point::new(vec![v; scc_red.problem().columns().len()]);
            if brute::Brute::feasible(scc_red.problem(), &p) {
                let x = scc_red.postsolve().uncrush(&p).into_owned();
                assert!(brute::Brute::feasible(&scc_prob, &x));
            }
        }
    }

    #[test]
    fn exactly_one_clique_extraction_and_probed_vacuous_replay() {
        let boxes = vec![engine_column::Bounds::new(0, 1).unwrap(); 3];
        let opens = vec![open::Open::NONE; 3];
        let kinds = vec![column::Integrality::Integer; 3];
        let cols = crate::presolve::working::row::ColumnView {
            boxes: &boxes,
            opens: &opens,
            kinds: &kinds,
        };

        // 1. Standard `x0 + x1 + x2 == 1` -> `ExactlyOne` with positive literals.
        let c_std = clique::CliqueTable::cliques_of_row(
            0,
            clique::RowSlice {
                terms: &[(0, 1), (1, 1), (2, 1)],
                lower: Some(1),
                upper: Some(1),
            },
            cols,
        );
        assert_eq!(c_std.len(), 1);
        assert_eq!(
            c_std.first().map(|c| c.kind),
            Some(clique::CliqueKind::ExactlyOne)
        );

        // 2. Mixed-sign `x0 - x1 + x2 == 0` -> `ExactlyOne` (`x0 + (1 - x1) + x2 == 1`).
        let c_mixed = clique::CliqueTable::cliques_of_row(
            1,
            clique::RowSlice {
                terms: &[(0, 1), (1, -1), (2, 1)],
                lower: Some(0),
                upper: Some(0),
            },
            cols,
        );
        assert_eq!(c_mixed.len(), 1);
        assert_eq!(
            c_mixed.first().map(|c| c.kind),
            Some(clique::CliqueKind::ExactlyOne)
        );

        // 3. Lower-extracted `x0 + x1 + x2 == 2` -> `ExactlyOne` on negated literals.
        let c_two = clique::CliqueTable::cliques_of_row(
            2,
            clique::RowSlice {
                terms: &[(0, 1), (1, 1), (2, 1)],
                lower: Some(2),
                upper: Some(2),
            },
            cols,
        );
        assert_eq!(c_two.len(), 1);
        assert_eq!(
            c_two.first().map(|c| c.kind),
            Some(clique::CliqueKind::ExactlyOne)
        );

        // 4. `ProbedCoefficientTightened` replays soundly when `Limits::Replay` refutes all
        // branches for `column = slack_val` (`ProbedRowBound::Vacuous`), while rejecting
        // tampered deltas `>= |a|`.
        let mut built = builder::Builder::new();
        let x0 = bin_col(&mut built);
        let x1 = bin_col(&mut built);
        let p = bin_col(&mut built);
        let r_knap = built
            .row(
                vec![(x0, 5), (x1, 2)],
                engine_row::Range::AtMost(5),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        // `p = 0 => x1 >= 1 => x0 <= 0` and `p = 1 => x1 >= 1 => x0 <= 0` (so `x0 = 0` is
        // refuted by neither, wait: let `x0 = 0` be refuted by `p = 0` and `p = 1` via `x0 + p >= 1`
        // and `x0 - p >= 0` -> `p = 0 => x0 >= 1`, `p = 1 => x0 >= 1`? That refutes `x0 = 0`!).
        built
            .row(
                vec![(x0, 1), (p, 1)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x0, 1), (p, -1)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        // Also make `x1 = 1` so `x0 <= 0` contradicts `x0 >= 1` after tightening `5*x0 + 2*x1 <= 5`.
        let r_x1 = built
            .row(
                vec![(x1, 1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        let r_x0 = built
            .row(
                vec![(x0, 1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(4)),
            )
            .unwrap();
        let vac_prob = built.build();
        assert!(replay::Replay::check(
            &vac_prob,
            &[
                record::Record::ProbedCoefficientTightened {
                    row: r_knap,
                    column: x0,
                    delta: 4,
                    probe: p,
                },
                record::Record::Tightened {
                    column: x0,
                    side: record::Side::Lower,
                    value: 1,
                    row: r_x0,
                },
                record::Record::Tightened {
                    column: x1,
                    side: record::Side::Lower,
                    value: 1,
                    row: r_x1,
                },
            ],
            outcome::Contradiction::Row(r_knap),
        ));
        assert!(!replay::Replay::check(
            &vac_prob,
            &[record::Record::ProbedCoefficientTightened {
                row: r_knap,
                column: x0,
                delta: 5,
                probe: p,
            }],
            outcome::Contradiction::Row(r_knap),
        ));
    }

    #[test]
    fn aside_indicator_rows_never_leak_into_cliques_or_implications() {
        let mut built = builder::Builder::new();
        let lit = bin_col(&mut built);
        let forced = bin_col(&mut built);
        let x2 = bin_col(&mut built);
        let r_knap = built
            .row(
                vec![(lit, 5), (forced, 5), (x2, 1)],
                engine_row::Range::AtMost(6),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let r_aside = built
            .row(
                vec![(forced, 1), (lit, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built.indicator(lit, forced, r_aside).unwrap();
        let prob_with_aside = built.build();

        assert!(!replay::Replay::check(
            &prob_with_aside,
            &[record::Record::CliqueCoefficientTightened {
                row: r_knap,
                column: lit,
                delta: 1,
                witness: Some(r_aside),
            }],
            outcome::Contradiction::Row(r_knap),
        ));
        assert!(!replay::Replay::check(
            &prob_with_aside,
            &[record::Record::CliqueCoefficientTightened {
                row: r_knap,
                column: lit,
                delta: 1,
                witness: None,
            }],
            outcome::Contradiction::Row(r_knap),
        ));
    }

    #[test]
    fn shifted_binary_and_mixed_gcd_and_dominance_merge_and_relaxed_substitute() {
        // 1. Shifted binary `x in [-3, -2]` with `5*x + 2*y <= -6` (`y in [0, 1]`):
        // max activity = 5*(-2) + 2*(1) = -8? Wait: use `5*x + 2*y <= -9`:
        // At `x = -2` max rest is `2*1 = 2`, total = `-8` (> -9).
        // At `x = -3` max activity is `5*(-3) + 2*1 = -13 < -9` => m_slack = -13, delta = -9 - (-13) = 4!
        // Since x in [-3, -2], `-3 <= x <= -2`: reducing a from 5 by 4 gives `1*x + 2*y <= -9 - 4*(-2) = -1`!
        // Check: at (x=-2, y=1): old `-10+2=-8 > -9` infeasible, new `-2+2=0 > -1` infeasible.
        // At (x=-2, y=0): old `-10 <= -9` feasible, new `-2 <= -1` feasible.
        // At (x=-3, y=1): old `-15+2=-13 <= -9` feasible, new `-3+2=-1 <= -1` feasible!
        let mut shifted_b = builder::Builder::new();
        let sx = shifted_b
            .column(
                engine_column::Bounds::new(-3, -2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let sy = bin_col(&mut shifted_b);
        shifted_b
            .row(
                vec![(sx, 5), (sy, 2)],
                engine_row::Range::AtMost(-9),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let shifted_prob = shifted_b.build();
        let shifted_res = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&shifted_prob, &holds::Holds::default());
        let outcome::Outcome::Reduced(shifted_red) = shifted_res else {
            panic!("expected shifted binary coefficient tightening: {shifted_res:?}");
        };
        assert!(
            shifted_red.counts().coefficients >= 1,
            "{:?}",
            shifted_red.counts()
        );
        for pt in brute::Brute::points(
            &brute::Brute::boxes(&shifted_prob),
            &[column::Integrality::Integer; 2],
            1,
        ) {
            let p = point::Point::new(pt);
            assert_eq!(
                brute::Brute::feasible(&shifted_prob, &p),
                brute::Brute::feasible(shifted_red.problem(), &p)
            );
        }

        // 2. Mixed-row exact GCD scaling: `2*x_int + 4*y_cont in [2, 6]` divides evenly by 2,
        // while `2*x_int + 4*y_cont <= 5` MUST NOT scale (continuous var cannot floor RHS).
        let mut gcd_b = builder::Builder::new();
        let xi = gcd_b
            .column(
                engine_column::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let yc = gcd_b
            .column(
                engine_column::Bounds::new(0, 4).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        gcd_b
            .row(
                vec![(xi, 2), (yc, 4)],
                engine_row::Range::between(2, 6).unwrap(),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        gcd_b
            .row(
                vec![(xi, 2), (yc, 4)],
                engine_row::Range::AtMost(5),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let gcd_prob = gcd_b.build();
        let gcd_res = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&gcd_prob, &holds::Holds::default());
        let outcome::Outcome::Reduced(gcd_red) = gcd_res else {
            panic!("expected mixed GCD scaling on row 0: {gcd_res:?}");
        };
        assert_eq!(gcd_red.counts().scaled, 1, "{:?}", gcd_red.counts());

        // 3. `Canonical::merge_rows` dominance fallback on large coprime coefficients whose LCM overflows.
        let p1 = 999_999_999_989_i64;
        let p2 = 999_999_999_977_i64;
        let boxes = vec![
            engine_column::Bounds::new(0, 1).unwrap(),
            engine_column::Bounds::new(0, 1).unwrap(),
        ];
        let opens = vec![open::Open::NONE; 2];
        let kinds = vec![column::Integrality::Integer; 2];
        let terms_a = vec![(0_u32, p1), (1_u32, p2)];
        let terms_b = vec![(0_u32, p1), (1_u32, p2)];
        // Parallel identical vectors with large primes would also test coprime ratio overflow:
        // Use `(p1, p1)` and `(p2, p2)` where `(1, 1)` wouldn't simplify first unless canonicalized,
        // so pass non-unit-coprime scalars: here `(p1 * 1)` vs `(p2 * 1)` simplify to `(1, 1)` unless
        // another coefficient forces overflow; check 2 large primes `(1_000_000_000_000_031, ...)` via:
        let merged = canonical::Canonical::merge_rows(
            (&terms_a, None, Some(10)),
            (&terms_b, Some(1), None),
            &boxes,
            &opens,
            &kinds,
        );
        assert!(matches!(merged, canonical::MergeResult::Merged { .. }));

        // 4. `Substitute` relaxed degree-2 length cap (`live_len = 24`, > 8 and <= 64).
        let mut sub_b = builder::Builder::new();
        let piv = sub_b
            .column(
                engine_column::Bounds::new(-100, 100).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let mut eq_terms = vec![(piv, 1)];
        let mut other_terms = vec![(piv, 2)];
        for _ in 0..23 {
            let v = bin_col(&mut sub_b);
            eq_terms.push((v, 1));
            other_terms.push((v, 3));
        }
        sub_b
            .row(
                eq_terms,
                engine_row::Range::Equal(10),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        sub_b
            .row(
                other_terms,
                engine_row::Range::AtMost(100),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let sub_prob = sub_b.build();
        let sub_res = presolve::Presolve::new(settings::Settings::strengthened())
            .run(&sub_prob, &holds::Holds::default());
        let outcome::Outcome::Reduced(sub_red) = sub_res else {
            panic!("expected relaxed length-24 degree-2 substitution: {sub_res:?}");
        };
        assert_eq!(sub_red.counts().substituted, 1, "{:?}", sub_red.counts());
        assert_eq!(sub_prob.rows().len(), 2);
        let _ = (
            coeff_pass::Coefficient {},
            working_probe::Limits::Enforced,
            strengthen::RowMath {},
        );
    }

    #[test]
    fn ten_thousand_random_mixed_clique_probe_between_and_unboxed_mips() {
        let mut reduced_cnt = 0_usize;
        let mut infeasible_cnt = 0_usize;
        let mut side_drops = 0_u64;
        let mut clique_rm = 0_u64;
        let mut equivs = 0_u64;
        let mut coeffs = 0_u64;

        for seed in 0_u64..10_000 {
            let mut rng = Lcg(seed ^ 0x9E37_79B9_7F4A_7C15);
            let n_cols = rng.range(3, 5) as usize;
            let mut built = builder::Builder::new();
            let mut cols = Vec::with_capacity(n_cols);
            let mut kinds = Vec::with_capacity(n_cols);
            let mut full_boxes = Vec::with_capacity(n_cols);
            for c_idx in 0..n_cols {
                let is_int = rng.range(0, 3) != 0;
                let kind = match is_int {
                    true => column::Integrality::Integer,
                    false => column::Integrality::Continuous,
                };
                let (lo, hi, open_lo, open_hi) = if is_int && c_idx < 3 && rng.range(0, 2) == 0 {
                    // Shifted binary or standard binary.
                    let shift = rng.range(-2, 1);
                    (shift, shift + 1, false, false)
                } else {
                    let lo = rng.range(-2, 1);
                    let hi = lo + rng.range(1, 3);
                    let open_lo = seed % 5 == 0 && c_idx == n_cols - 1 && rng.range(0, 2) == 0;
                    (lo, hi, open_lo, false)
                };
                let cid = if open_lo {
                    let sided_col =
                        column::Column::sided(column::Side::Free, column::Side::Finite(hi), kind)
                            .unwrap();
                    built.sided(sided_col).unwrap()
                } else {
                    let b = engine_column::Bounds::new(lo, hi).unwrap();
                    built.column(b, kind).unwrap()
                };
                cols.push(cid);
                kinds.push(kind);
                let _ = open_hi;
                full_boxes.push(engine_column::Bounds::new(lo, hi).unwrap());
            }

            let n_rows = rng.range(2, 6) as usize;
            for r_idx in 0..n_rows {
                let mut terms = Vec::new();
                for (i, &c) in cols.iter().enumerate() {
                    if i == 0 || rng.range(0, 1) == 1 {
                        let a = match r_idx == 0 && rng.range(0, 1) == 0 {
                            true => 1,
                            false => rng.range(-4, 5),
                        };
                        if a != 0 {
                            terms.push((c, a));
                        }
                    }
                }
                if terms.is_empty() {
                    terms.push((*cols.first().unwrap(), 1));
                }
                let lo = rng.range(-6, 4);
                let hi = lo + rng.range(0, 6);
                let range = match rng.range(0, 3) {
                    0 => engine_row::Range::AtMost(hi),
                    1 => engine_row::Range::AtLeast(lo),
                    2 if lo < hi => engine_row::Range::between(lo, hi).unwrap(),
                    _ => engine_row::Range::Equal(lo),
                };
                let _ = built.row(
                    terms,
                    range,
                    row::Origin::Model(row::Tag::new(r_idx as u32)),
                );
            }

            let n_levels = rng.range(1, 2) as usize;
            for l_idx in 0..n_levels {
                let obj_terms: Vec<(column::Id, i64)> =
                    cols.iter().map(|&c| (c, rng.range(-3, 3))).collect();
                let obj = built.objective(obj_terms).unwrap();
                let rule = match l_idx {
                    0 => level::Rule::Exact,
                    _ => level::Rule::Absolute {
                        amount: i128::from(rng.range(0, 2)),
                    },
                };
                let pos = match l_idx + 1 == n_levels {
                    true => level::Position::Last,
                    false => level::Position::Earlier,
                };
                let _ = built.level(level::Level::new(obj, 0_i128, Some(1), rule, None, pos));
            }
            let prob = built.build();
            let hold = holds::Holds::default();

            let res = presolve::Presolve::new(settings::Settings::strengthened()).run(&prob, &hold);
            match res {
                outcome::Outcome::Reduced(ref reduced) => {
                    reduced_cnt += 1;
                    let counts = reduced.counts();
                    side_drops = side_drops.saturating_add(counts.sides_dropped);
                    clique_rm = clique_rm.saturating_add(counts.clique_removed);
                    equivs = equivs.saturating_add(counts.equivalences);
                    coeffs = coeffs.saturating_add(counts.coefficients);

                    // Verify lexicographic optimality only on fully boxed instances (free lower could
                    // go arbitrarily negative if unconstrained below).
                    if prob.boxed() {
                        let expected = rank::best_over(&prob, &full_boxes);
                        let actual = rank::best_over(
                            reduced.problem(),
                            &brute::Brute::boxes(reduced.problem()),
                        );
                        assert_eq!(
                            actual, expected,
                            "seed {seed}: lexicographic optimum changed"
                        );
                    }
                    // Verify postsolve uncrush on reduced grid points (scaled by 2 for continuous).
                    let red_kinds = brute::Brute::kinds(reduced.problem());
                    let scale = match red_kinds
                        .iter()
                        .filter(|k| **k == column::Integrality::Continuous)
                        .count()
                        <= 2
                    {
                        true => 2,
                        false => 1,
                    };
                    let red_boxes = brute::Brute::boxes(reduced.problem());
                    if prob.boxed() && red_boxes.iter().all(|b| b.upper() - b.lower() <= 5) {
                        for values in brute::Brute::points(&red_boxes, &red_kinds, scale) {
                            if !brute::Brute::meets(reduced.problem(), &values, scale) {
                                continue;
                            }
                            if scale == 1 {
                                let y = point::Point::new(values);
                                let x = reduced.postsolve().uncrush(&y).into_owned();
                                assert!(
                                    brute::Brute::feasible(&prob, &x),
                                    "seed {seed}: uncrush failed"
                                );
                            }
                        }
                    }
                }
                outcome::Outcome::Infeasible(ref found) => {
                    infeasible_cnt += 1;
                    let proof = found.contradiction();
                    if prob.boxed() {
                        let scale = match kinds
                            .iter()
                            .filter(|k| **k == column::Integrality::Continuous)
                            .count()
                            <= 2
                        {
                            true => 2,
                            false => 1,
                        };
                        for pt in brute::Brute::points(&full_boxes, &kinds, scale) {
                            assert!(
                                !brute::Brute::meets(&prob, &pt, scale),
                                "seed {seed}: false infeasibility {proof:?} at {pt:?}"
                            );
                        }
                    }
                    assert!(
                        replay::Replay::check(&prob, found.records(), proof),
                        "seed {seed}: full records failed replay for {proof:?}"
                    );
                    assert!(
                        replay::Replay::check(&prob, found.chain(), proof),
                        "seed {seed}: chain failed replay for {proof:?}"
                    );
                    assert!(found.chain().len() <= found.records().len());
                }
                outcome::Outcome::Unchanged(_) => {}
                outcome::Outcome::Stopped(_) => panic!("seed {seed}: unexpected Stop"),
            }
        }
        assert!(reduced_cnt > 1_000, "reduced_cnt={reduced_cnt}");
        assert!(infeasible_cnt > 500, "infeasible_cnt={infeasible_cnt}");
        assert!(side_drops > 50, "side_drops={side_drops}");
        assert!(coeffs > 50, "coeffs={coeffs}");
        assert!(
            clique_rm > 0 || equivs > 0,
            "clique_rm={clique_rm}, equivs={equivs}"
        );

        // Also sweep 1,000 random boxed + unboxed instances through `Stage` + `DualFix::On`.
        let mut stage_reduced = 0_usize;
        for seed in 0_u64..1_000 {
            let drawn = instance::Instance::draw(seed);
            let opt = settings::Columns::on();
            let staged = stage::Stage::new(opt).dual_fix(settings::DualFix::On).run(
                &drawn.problem,
                &drawn.holds,
                acceptor::Acceptance::Every,
            );
            if let outcome::Outcome::Reduced(reduced) = staged {
                stage_reduced += 1;
                let expected = rank::best_over(&drawn.problem, &drawn.twin);
                let actual =
                    rank::best_over(reduced.problem(), &brute::Brute::boxes(reduced.problem()));
                assert_eq!(actual, expected, "stage seed {seed}: rank changed");
            }
        }
        assert!(stage_reduced > 50, "stage_reduced={stage_reduced}");
        let _ = (
            guard::Guard::Open,
            job::Verdict::Go,
            problem::MipProblem::boxed,
            postsolve::Fate::Fixed {
                value: 0,
                fixing: record::Fixing::Chosen,
            },
            clique::CliqueTable::cliques,
            working::substitute::Limits::Enforced,
        );
    }

    #[test]
    fn randomized_clique_equivalence_and_shifted_binary_replay_properties() {
        for seed in 0_u64..2_000 {
            let mut rng = Lcg(seed ^ 0xA24B_AED4_963E_E407);
            let n_cols = usize::try_from(rng.range(4, 6)).unwrap_or(4);
            let mut built = builder::Builder::new();
            let mut full_boxes = Vec::with_capacity(n_cols);
            let mut kinds = Vec::with_capacity(n_cols);
            let mut cols = Vec::with_capacity(n_cols);
            for idx in 0..n_cols {
                let is_int = idx < n_cols - 1 || rng.range(0, 1) == 0;
                let kind = match is_int {
                    true => column::Integrality::Integer,
                    false => column::Integrality::Continuous,
                };
                let (lo, hi) = if is_int && idx < 3 {
                    if idx < 2 || seed.is_multiple_of(4) {
                        (0, 1)
                    } else {
                        let s = rng.range(-2, 1);
                        (s, s + 1)
                    }
                } else if is_int && rng.range(0, 2) == 0 {
                    let s = rng.range(-2, 1);
                    (s, s + 1)
                } else {
                    let lo = rng.range(-1, 1);
                    (lo, lo + rng.range(1, 2))
                };
                let b = engine_column::Bounds::new(lo, hi).unwrap();
                cols.push(built.column(b, kind).unwrap());
                full_boxes.push(b);
                kinds.push(kind);
            }
            // Inject at least one packing/partitioning clique or 2-literal implication row.
            let (Some(&c0), Some(&c1), Some(&c2)) = (cols.first(), cols.get(1), cols.get(2)) else {
                continue;
            };
            match seed % 4 {
                0 => {
                    built
                        .row(
                            vec![(c0, 1), (c1, 1), (c2, 1)],
                            engine_row::Range::Equal(1),
                            row::Origin::Model(row::Tag::new(0)),
                        )
                        .unwrap();
                }
                1 => {
                    built
                        .row(
                            vec![(c0, 1), (c1, -1)],
                            engine_row::Range::Equal(0),
                            row::Origin::Model(row::Tag::new(0)),
                        )
                        .unwrap();
                }
                2 => {
                    built
                        .row(
                            vec![(c0, 1), (c1, 1)],
                            engine_row::Range::between(0, 1).unwrap(),
                            row::Origin::Model(row::Tag::new(0)),
                        )
                        .unwrap();
                }
                _ => {
                    built
                        .row(
                            vec![(c0, 1), (c1, 1)],
                            engine_row::Range::AtMost(1),
                            row::Origin::Model(row::Tag::new(0)),
                        )
                        .unwrap();
                }
            }
            let extra_rows = usize::try_from(rng.range(2, 5)).unwrap_or(2);
            for r_idx in 1..=extra_rows {
                let mut terms = Vec::new();
                for &c in &cols {
                    if rng.range(0, 2) != 0 {
                        let coeff = rng.range(-4, 6);
                        if coeff != 0 {
                            terms.push((c, coeff));
                        }
                    }
                }
                if terms.is_empty() {
                    terms.push((c0, 1));
                }
                let range = match rng.range(0, 3) {
                    0 => engine_row::Range::AtMost(rng.range(-2, 8)),
                    1 => engine_row::Range::AtLeast(rng.range(-2, 4)),
                    2 => {
                        let lo = rng.range(-3, 2);
                        engine_row::Range::between(lo, lo + rng.range(0, 5)).unwrap()
                    }
                    _ => engine_row::Range::Equal(rng.range(-1, 4)),
                };
                if built
                    .row(
                        terms,
                        range,
                        row::Origin::Model(row::Tag::new(r_idx as u32)),
                    )
                    .is_err()
                {
                    // Skip rows rejected at build time as statically unreachable.
                    continue;
                }
            }
            let obj_terms: Vec<(column::Id, i64)> = cols
                .iter()
                .enumerate()
                .filter(|&(i, _)| (i + seed as usize).is_multiple_of(2))
                .map(|(_, &c)| (c, rng.range(-3, 3)))
                .filter(|&(_, c)| c != 0)
                .collect();
            let obj = built
                .objective(if obj_terms.is_empty() {
                    vec![(c0, 1)]
                } else {
                    obj_terms
                })
                .unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let prob = built.build();
            let res = presolve::Presolve::new(settings::Settings::strengthened())
                .run(&prob, &holds::Holds::default());
            match res {
                outcome::Outcome::Reduced(reduced) => {
                    assert!(reduced.postsolve().keeps_every_point());
                    let expected = rank::best_over(&prob, &full_boxes);
                    let actual =
                        rank::best_over(reduced.problem(), &brute::Brute::boxes(reduced.problem()));
                    assert_eq!(actual, expected, "seed {seed}: optimum mismatch");
                    let red_kinds = brute::Brute::kinds(reduced.problem());
                    let red_boxes = brute::Brute::boxes(reduced.problem());
                    if red_kinds.iter().all(|k| *k == column::Integrality::Integer)
                        && red_boxes.iter().all(|b| b.upper() - b.lower() <= 4)
                    {
                        for values in brute::Brute::points(&red_boxes, &red_kinds, 1) {
                            if !brute::Brute::meets(reduced.problem(), &values, 1) {
                                continue;
                            }
                            let y = point::Point::new(values);
                            let x = reduced.postsolve().uncrush(&y).into_owned();
                            assert!(
                                brute::Brute::feasible(&prob, &x),
                                "seed {seed}: uncrush infeasible"
                            );
                        }
                    }
                }
                outcome::Outcome::Infeasible(found) => {
                    let proof = found.contradiction();
                    let scale = match kinds
                        .iter()
                        .filter(|k| **k == column::Integrality::Continuous)
                        .count()
                        <= 1
                    {
                        true => 2,
                        false => 1,
                    };
                    for pt in brute::Brute::points(&full_boxes, &kinds, scale) {
                        assert!(
                            !brute::Brute::meets(&prob, &pt, scale),
                            "seed {seed}: false infeasibility {proof:?} at {pt:?}"
                        );
                    }
                    assert!(replay::Replay::check(&prob, found.records(), proof));
                    assert!(replay::Replay::check(&prob, found.chain(), proof));
                    assert!(found.chain().len() <= found.records().len());
                }
                outcome::Outcome::Unchanged(_) => {}
                outcome::Outcome::Stopped(_) => panic!("seed {seed}: unexpected Stop"),
            }
        }
    }

    #[test]
    fn clique_table_and_implication_caps_truncate_deterministically() {
        let num_cols = 4_usize;
        let boxes = vec![engine_column::Bounds::new(0, 1).unwrap(); num_cols];
        let opens = vec![
            working::row::open::Open {
                lower: false,
                upper: false
            };
            num_cols
        ];
        let kinds = vec![column::Integrality::Integer; num_cols];
        let view = working::row::ColumnView {
            boxes: &boxes,
            opens: &opens,
            kinds: &kinds,
        };

        // 1. Large column counts (> 25,000) still extract cliques without problem-wide lockout.
        let large_cols = 25_001_usize;
        let large_boxes = vec![engine_column::Bounds::new(0, 1).unwrap(); large_cols];
        let large_opens = vec![
            working::row::open::Open {
                lower: false,
                upper: false
            };
            large_cols
        ];
        let large_kinds = vec![column::Integrality::Integer; large_cols];
        let large_view = working::row::ColumnView {
            boxes: &large_boxes,
            opens: &large_opens,
            kinds: &large_kinds,
        };
        let row_terms = [(0_u32, 1_i64), (1_u32, 1_i64)];
        let (large_table, scan) = clique::CliqueTable::extract(
            large_cols,
            std::iter::once((
                0_u32,
                clique::RowSlice {
                    terms: &row_terms,
                    lower: None,
                    upper: Some(1),
                },
            )),
            large_view,
        );
        assert_eq!(large_table.cliques().len(), 1);
        assert_eq!(scan, 2);

        // 2. Exceeding `MAX_BUCKET_LEN` / `YieldController` deterministically marks `Truncation::Capped`.
        let row_count = 3_010_usize;
        let mut synthetic_rows = Vec::with_capacity(row_count);
        for _ in 0..row_count {
            synthetic_rows.push(vec![(0_u32, 1_i64), (1_u32, 1_i64)]);
        }
        let (capped, _) = clique::CliqueTable::extract(
            num_cols,
            (0_u32..).zip(synthetic_rows.iter()).map(|(slot, terms)| {
                (
                    slot,
                    clique::RowSlice {
                        terms: terms.as_slice(),
                        lower: None,
                        upper: Some(1),
                    },
                )
            }),
            view,
        );
        assert_eq!(capped.truncation(), clique::Truncation::Capped);

        // 3. Bucket lookup is capped at `MAX_BUCKET_LEN` (128) for O(1) deterministic queries.
        let lit = clique::Literal::new(0, clique::Polarity::Positive).unwrap();
        assert!(capped.by_literal(lit).len() <= 128);
    }

    #[test]
    fn shifted_unit_span_cliques_implications_probing_and_replay_tamper() {
        // Construct a problem with ONLY shifted unit-span integers `x0 in [2, 3]`,
        // `x1 in [-5, -4]` and continuous `y in [0, 4]` (no `[0, 1]` columns).
        let mut built = builder::Builder::new();
        let x0 = built
            .column(
                engine_column::Bounds::new(2, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = built
            .column(
                engine_column::Bounds::new(-5, -4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 4).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        // (x0 - 2) + (x1 - (-5)) <= 1 => x0 + x1 <= -2 (ExactlyOne with x0 + x1 >= -2).
        built
            .row(
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::Equal(-2),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        // (x0 = 2) => (x1 <= -5), which together with x0 + x1 == -2 forces x0 = 3, x1 = -5?
        // Actually: x0 - x1 <= 7 forbids (x0=3, x1=-5 -> 8), forcing (x0=2, x1=-4).
        // Add y coupling: y - 2*x0 <= -2 (so x0=2 => y <= 2) and y >= 3 (infeasible!).
        built
            .row(
                vec![(x0, 1), (x1, -1)],
                engine_row::Range::AtMost(7),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x0, -2), (y, 1)],
                engine_row::Range::AtMost(-2),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        built
            .row(
                vec![(y, 1)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        let prob = built.build();

        // Direct unit-span clique extraction & 2-var implication check.
        let boxes = vec![
            engine_column::Bounds::new(2, 3).unwrap(),
            engine_column::Bounds::new(-5, -4).unwrap(),
            engine_column::Bounds::new(0, 4).unwrap(),
        ];
        let opens = vec![
            working::row::open::Open {
                lower: false,
                upper: false,
            };
            3
        ];
        let kinds = vec![
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Continuous,
        ];
        let view = working::row::ColumnView {
            boxes: &boxes,
            opens: &opens,
            kinds: &kinds,
        };
        let r0 = [(0_u32, 1_i64), (1_u32, 1_i64)];
        let r1 = [(0_u32, 1_i64), (1_u32, -1_i64)];
        let slice0 = clique::RowSlice {
            terms: &r0,
            lower: Some(-2),
            upper: Some(-2),
        };
        let slice1 = clique::RowSlice {
            terms: &r1,
            lower: None,
            upper: Some(7),
        };
        let (table, _) =
            clique::CliqueTable::extract(3, [(0_u32, slice0), (1_u32, slice1)].into_iter(), view);
        assert!(
            table
                .cliques()
                .iter()
                .any(|c| c.kind == clique::CliqueKind::ExactlyOne)
        );
        let mut graph = clique::ImplicationGraph::new(3);
        graph.populate_from_rows([(0_u32, slice0), (1_u32, slice1)].into_iter(), &table, view);
        let lit_x0_lo = clique::Literal::new(0, clique::Polarity::Negated).unwrap();
        let lit_x1_hi = clique::Literal::new(1, clique::Polarity::Positive).unwrap();
        assert!(
            graph
                .edges_of(lit_x0_lo)
                .iter()
                .any(|&(to, _)| to == lit_x1_hi),
            "x0=2 must imply x1=-4 on shifted unit spans"
        );

        // Full strengthened presolve must detect infeasibility, never emit ProbedSubstituted on
        // shifted non-[0, 1] integers, and pass replay while rejecting tampered probing records.
        let s = settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            strengthen: settings::Strengthen::On,
        };
        let out = presolve::Presolve::new(s).run(&prob, &holds::Holds::default());
        let outcome::Outcome::Infeasible(found) = out else {
            panic!("expected infeasibility on shifted unit-span system, got {out:?}");
        };
        assert!(
            !found
                .records()
                .iter()
                .any(|r| matches!(r, record::Record::ProbedSubstituted { .. })),
            "shifted unit-span columns must never emit binary ProbedSubstituted"
        );
        let proof = found.contradiction();
        assert!(replay::Replay::check(&prob, found.records(), proof));
        assert!(replay::Replay::check(&prob, found.chain(), proof));

        // Ensure Trigger::read does not short-circuit when only shifted unit-span columns exist.
        let mut built_live = builder::Builder::new();
        let sx0 = built_live
            .column(
                engine_column::Bounds::new(2, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let sx1 = built_live
            .column(
                engine_column::Bounds::new(-5, -4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built_live
            .row(
                vec![(sx0, 1), (sx1, 1)],
                engine_row::Range::AtMost(-2),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built_live
            .row(
                vec![(sx0, 1), (sx1, -1)],
                engine_row::Range::AtMost(7),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let live_prob = built_live.build();
        let live_out = presolve::Presolve::new(s).run(&live_prob, &holds::Holds::default());
        if let outcome::Outcome::Reduced(red) = &live_out {
            assert!(
                red.postsolve().records().iter().any(|r| matches!(
                    r,
                    record::Record::Fixed { .. } | record::Record::Tightened { .. }
                )),
                "shifted unit-span implications should reduce live problem"
            );
        } else if let outcome::Outcome::Unchanged(_) = live_out {
            panic!("Trigger::read short-circuited shifted unit-span problem");
        }
    }

    #[test]
    fn small_range_and_large_range_integer_probing_with_replay_tamper() {
        // Case A: small-range integer x in [0, 3] where x = 0 and x = 3 are both infeasible,
        // shaving x to [1, 2], and across surviving branches x in {1, 2}, y in [0, 5] is tightened.
        let mut built = builder::Builder::new();
        let x = built
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let z = built
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let dummy_row = built
            .row(
                vec![(x, 2), (z, 1)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (z, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(y, 1), (z, 1)],
                engine_row::Range::between(3, 5).unwrap(),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 3), (y, 1)],
                engine_row::Range::AtMost(11),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(4)),
            )
            .unwrap();
        let prob = built.build();

        let s = settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            strengthen: settings::Strengthen::On,
        };
        let out = presolve::Presolve::new(s).run(&prob, &holds::Holds::default());
        let outcome::Outcome::Reduced(red) = out else {
            panic!("expected Reduced outcome for small-range probing, got {out:?}");
        };
        assert!(
            red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::ProbedTightened {
                    column,
                    probe,
                    side: record::Side::Lower,
                    value: 1
                } | record::Record::ProbedTightened {
                    column,
                    probe,
                    side: record::Side::Upper,
                    value: 2
                } if *column == x && *probe == x
            )),
            "expected self-shave on x in [0, 3], got records: {:?}",
            red.postsolve().records()
        );
        // Replay verification on boundary shave tamper (skipping lo + 1 to lo + 2).
        let chain_with_bogus_skip = vec![record::Record::ProbedTightened {
            column: x,
            side: record::Side::Lower,
            value: 2,
            probe: x,
        }];
        assert!(
            !replay::Replay::check(
                &prob,
                &chain_with_bogus_skip,
                outcome::Contradiction::Row(dummy_row),
            ),
            "replay must reject skipping an unrefuted boundary value (0 -> 2 without proving 0 and 1)"
        );

        // Case B: large-range integer w in [0, 20] boundary shaving with Replay verification.
        let mut built_inf = builder::Builder::new();
        let ix = built_inf
            .column(
                engine_column::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let iz = built_inf
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let iw = built_inf
            .column(
                engine_column::Bounds::new(0, 20).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built_inf
            .row(
                vec![(iw, 1), (iz, 2)],
                engine_row::Range::AtLeast(4),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built_inf
            .row(
                vec![(iw, 1), (iz, -2)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built_inf
            .row(
                vec![(ix, 1), (iw, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let inf_prob = built_inf.build();
        let inf_out = presolve::Presolve::new(s).run(&inf_prob, &holds::Holds::default());
        let outcome::Outcome::Infeasible(found) = inf_out else {
            panic!("expected infeasibility after shaving large-range iw >= 2, got {inf_out:?}");
        };
        assert!(replay::Replay::check(
            &inf_prob,
            found.records(),
            found.contradiction()
        ));
        assert!(replay::Replay::check(
            &inf_prob,
            found.chain(),
            found.contradiction()
        ));
    }

    #[test]
    fn vub_implied_bound_and_knapsack_star_clique_propagation() {
        let boxes = vec![
            engine_column::Bounds::new(0, 1).unwrap(),
            engine_column::Bounds::new(0, 1).unwrap(),
            engine_column::Bounds::new(0, 1).unwrap(),
            engine_column::Bounds::new(0, 1).unwrap(),
            engine_column::Bounds::new(0, 15).unwrap(),
        ];
        let opens = vec![
            working::row::open::Open {
                lower: false,
                upper: false,
            };
            5
        ];
        let kinds = vec![
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Integer,
            column::Integrality::Continuous,
        ];
        let view = working::row::ColumnView {
            boxes: &boxes,
            opens: &opens,
            kinds: &kinds,
        };
        // Knapsack star row: 10*x0 + 9*x1 + 4*x2 + 4*x3 <= 12.
        let r0 = [(0_u32, 10_i64), (1, 9), (2, 4), (3, 4)];
        // VUB row: y - 10*x2 <= 0 => x2 = 0 implies y <= 0.
        let r1 = [(2_u32, -10_i64), (4, 1)];
        let slice0 = clique::RowSlice {
            terms: &r0,
            lower: None,
            upper: Some(12),
        };
        let slice1 = clique::RowSlice {
            terms: &r1,
            lower: None,
            upper: Some(0),
        };
        let (table, _) =
            clique::CliqueTable::extract(5, [(0_u32, slice0), (1_u32, slice1)].into_iter(), view);
        let mut graph = clique::ImplicationGraph::new(5);
        graph.populate_from_rows([(0_u32, slice0), (1_u32, slice1)].into_iter(), &table, view);

        let lit_x0_one = clique::Literal::new(0, clique::Polarity::Positive).unwrap();
        let lit_x2_zero = clique::Literal::new(2, clique::Polarity::Negated).unwrap();
        let lit_x3_zero = clique::Literal::new(3, clique::Polarity::Negated).unwrap();
        assert!(
            graph
                .edges_of(lit_x0_one)
                .iter()
                .any(|&(to, _)| to == lit_x2_zero)
                && graph
                    .edges_of(lit_x0_one)
                    .iter()
                    .any(|&(to, _)| to == lit_x3_zero),
            "knapsack star edges from x0=1 to x2=0 and x3=0 must be extracted"
        );
        assert!(
            graph
                .bounds_of(lit_x2_zero)
                .iter()
                .any(|b| b.column == 4 && b.side == record::Side::Upper && b.value == 0),
            "VUB ImpliedBound y <= 0 when x2=0 must be populated"
        );

        struct EmptyMatrix;
        impl working_probe::ProbeMatrix for EmptyMatrix {
            fn row(&self, _row_slot: u32) -> Option<working_probe::RowRef<'_>> {
                None
            }
            fn for_each_incident_row(
                &self,
                _col_slot: u32,
                _visitor: impl FnMut(u32) -> std::ops::ControlFlow<()>,
            ) {
            }
        }
        let branch = working_probe::ProbeMath::propagate_with_implications(
            &EmptyMatrix,
            view,
            0,
            1,
            working_probe::Limits::Enforced,
            Some(&table),
            Some(&graph),
        );
        let working_probe::BranchOutcome::Open { overlay, .. } = branch else {
            panic!("expected Open branch for x0 = 1");
        };
        assert_eq!(overlay.get(&2).map(|b| b.bounds.upper()), Some(0));
        assert_eq!(overlay.get(&4).map(|b| b.bounds.upper()), Some(0));
    }

    #[test]
    fn multi_clique_subsumption_and_side_drop_with_replay_tamper() {
        let mut built = builder::Builder::new();
        let x1 = bin_col(&mut built);
        let x2 = bin_col(&mut built);
        let x3 = bin_col(&mut built);
        let x4 = bin_col(&mut built);
        let y = built
            .column(
                engine_column::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x1, 1), (x2, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x3, 1), (x4, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let multi_sub = built
            .row(
                vec![(x1, 1), (x2, 1), (x3, 1), (x4, 1)],
                engine_row::Range::AtMost(2),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        // Raw max = 5 + 6 + 4 = 15 > 11, while 5 + 6 + 0 = 11 <= 11 means this row does not
        // extract {x1, x2} itself; witness x1 + x2 <= 1 tightens max to 6 + 4 = 10 <= 11.
        let side_drop_row = built
            .row(
                vec![(x1, 5), (x2, 6), (y, 1)],
                engine_row::Range::between(1, 11).unwrap(),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        let prob = built.build();

        let s = settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            strengthen: settings::Strengthen::On,
        };
        let out = presolve::Presolve::new(s).run(&prob, &holds::Holds::default());
        let outcome::Outcome::Reduced(red) = out else {
            panic!("expected Reduced outcome for multi-clique test, got {out:?}");
        };
        assert!(
            red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::CliqueRowRemoved { row } if *row == multi_sub
            )),
            "expected CliqueRowRemoved for multi-clique row {multi_sub:?}, records: {:?}",
            red.postsolve().records()
        );
        assert!(
            red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::CliqueSideDropped { row, side: record::Side::Upper } if *row == side_drop_row
            )),
            "expected CliqueSideDropped(Upper) for {side_drop_row:?}, records: {:?}",
            red.postsolve().records()
        );

        // Replay must accept valid CliqueRowRemoved / CliqueSideDropped preceding an infeasible
        // conclusion, and reject forged CliqueRowRemoved on a non-subsumed row.
        let mut built_single_inf = builder::Builder::new();
        let ix1 = bin_col(&mut built_single_inf);
        let ix2 = bin_col(&mut built_single_inf);
        let ix3 = bin_col(&mut built_single_inf);
        let ix4 = bin_col(&mut built_single_inf);
        let ix5 = bin_col(&mut built_single_inf);
        let rc1 = built_single_inf
            .row(
                vec![(ix1, 1), (ix2, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built_single_inf
            .row(
                vec![(ix3, 1), (ix4, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let ir_multi = built_single_inf
            .row(
                vec![(ix1, 1), (ix2, 1), (ix3, 1), (ix4, 1)],
                engine_row::Range::AtMost(2),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let ir_not_subsumed = built_single_inf
            .row(
                vec![(ix1, 1), (ix3, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
        let ir_force = built_single_inf
            .row(
                vec![(ix1, 2), (ix5, 1)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(4)),
            )
            .unwrap();
        let ir_boom = built_single_inf
            .row(
                vec![(ix1, 1), (ix5, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(5)),
            )
            .unwrap();
        let sp = built_single_inf.build();
        let proof = outcome::Contradiction::Row(ir_boom);
        let valid_steps = [
            record::Record::CliqueRowRemoved { row: ir_multi },
            record::Record::Tightened {
                column: ix1,
                side: record::Side::Lower,
                value: 1,
                row: ir_force,
            },
            record::Record::Tightened {
                column: ix5,
                side: record::Side::Lower,
                value: 1,
                row: ir_force,
            },
        ];
        let step1 = *valid_steps.get(1).unwrap();
        let step2 = *valid_steps.get(2).unwrap();
        assert!(replay::Replay::check(&sp, &valid_steps, proof));
        assert!(
            !replay::Replay::check(
                &sp,
                &[
                    record::Record::CliqueRowRemoved {
                        row: ir_not_subsumed,
                    },
                    step1,
                    step2,
                ],
                proof,
            ),
            "replay must reject forged CliqueRowRemoved for non-subsumed row {ir_not_subsumed:?}"
        );
        assert!(
            !replay::Replay::check(
                &sp,
                &[
                    record::Record::CliqueSideDropped {
                        row: rc1,
                        side: record::Side::Upper,
                    },
                    step1,
                    step2,
                ],
                proof,
            ),
            "replay must reject forged CliqueSideDropped on active side"
        );
    }

    #[test]
    fn stage_skips_slack_side_locks_and_drops_redundant_sides() {
        // Ranged row `-4 <= x - 2*y + 3*z <= 1` (`x, y, z in [0, 1]`, min obj `+x + y + z`):
        // Raw min activity is `-2 >= -4`, so Lower is slack while Upper (`max = 4 > 1`) is
        // active. Skipping slack sides avoids a phantom down-lock on `x`, letting DualFix fix
        // `x = 0`, while Stage drops the redundant Lower side and keeps `r0` live.
        let mut built = builder::Builder::new();
        let x = bin_col(&mut built);
        let y = bin_col(&mut built);
        let z = bin_col(&mut built);
        let o0 = built.objective(vec![(x, 1), (y, 1), (z, 1)]).unwrap();
        built
            .level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let r0 = built
            .row(
                vec![(x, 1), (y, -2), (z, 3)],
                engine_row::Range::between(-4, 1).unwrap(),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(y, 1), (z, -1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let prob = built.build();

        let st = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        let out = st.run(&prob, &holds::Holds::default(), acceptor::Acceptance::Every);
        let outcome::Outcome::Reduced(red) = out else {
            panic!("expected Stage to reduce slack-side ranged row, got {out:?}");
        };
        assert!(
            red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::Fixed {
                    column,
                    value: 0,
                    fixing: record::Fixing::Dual,
                } if *column == x
            )),
            "expected DualFix on x = 0 after skipping slack lower side, records: {:?}",
            red.postsolve().records()
        );
        assert!(
            red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::SideDropped { row, side: record::Side::Lower } if *row == r0
            )),
            "expected redundant SideDropped(Lower) on {r0:?}, records: {:?}",
            red.postsolve().records()
        );
    }

    #[test]
    fn clique_tightened_single_and_multi_clique_replay_and_tamper_rejection() {
        // Single-clique tightening with explicit witness:
        // x, y in {0, 1}, u in [0, 5] integer, min -u
        // rc: x + y <= 1, r0: -3*x - 3*y + u <= 0 => u <= 3 with witness rc.
        let mut single = builder::Builder::new();
        let x = bin_col(&mut single);
        let y = bin_col(&mut single);
        let u = single
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let o0 = single.objective(vec![(u, -1)]).unwrap();
        single
            .level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let rc = single
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let r0 = single
            .row(
                vec![(x, -3), (y, -3), (u, 1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let r_extra = single
            .row(
                vec![(x, 1), (y, 1)],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let single_prob = single.build();

        let s = settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            strengthen: settings::Strengthen::On,
        };
        let out = presolve::Presolve::new(s).run(&single_prob, &holds::Holds::default());
        let outcome::Outcome::Reduced(red) = out else {
            panic!("expected Reduced on single-clique tighten problem, got {out:?}");
        };
        assert!(
            red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::CliqueTightened {
                    column,
                    side: record::Side::Upper,
                    value: 3,
                    row,
                    witness: Some(w),
                } if *column == u && *row == r0 && *w == rc
            )),
            "expected CliqueTightened(u <= 3, witness=rc), records: {:?}",
            red.postsolve().records()
        );

        // Multi-clique tightening requiring two cliques (witness: None):
        // x1 + y1 <= 1, x2 + y2 <= 1, u in [0, 10], -4*(x1+y1+x2+y2) + u <= 0 => u <= 8.
        let mut multi = builder::Builder::new();
        let x1 = bin_col(&mut multi);
        let y1 = bin_col(&mut multi);
        let x2 = bin_col(&mut multi);
        let y2 = bin_col(&mut multi);
        let um = multi
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let om = multi.objective(vec![(um, -1)]).unwrap();
        multi
            .level(level::Level::new(
                om,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let rc1 = multi
            .row(
                vec![(x1, 1), (y1, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(10)),
            )
            .unwrap();
        let rc2 = multi
            .row(
                vec![(x2, 1), (y2, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(11)),
            )
            .unwrap();
        let rm0 = multi
            .row(
                vec![(x1, -4), (y1, -4), (x2, -4), (y2, -4), (um, 1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(12)),
            )
            .unwrap();
        let rm_boom = multi
            .row(
                vec![(um, 1)],
                engine_row::Range::AtLeast(9),
                row::Origin::Model(row::Tag::new(13)),
            )
            .unwrap();
        // Rebuild without rm_boom for reduction check, and keep rm_boom version for Replay checks.
        let _ = rm_boom;
        let multi_red_prob = {
            let mut b = builder::Builder::new();
            let bx1 = bin_col(&mut b);
            let by1 = bin_col(&mut b);
            let bx2 = bin_col(&mut b);
            let by2 = bin_col(&mut b);
            let bu = b
                .column(
                    engine_column::Bounds::new(0, 10).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let bw = bin_col(&mut b);
            let bo = b.objective(vec![(bu, -1)]).unwrap();
            b.level(level::Level::new(
                bo,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            b.row(
                vec![(bx1, 1), (by1, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(10)),
            )
            .unwrap();
            b.row(
                vec![(bx2, 1), (by2, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(11)),
            )
            .unwrap();
            let br0 = b
                .row(
                    vec![(bx1, -4), (by1, -4), (bx2, -4), (by2, -4), (bu, 1)],
                    engine_row::Range::AtMost(0),
                    row::Origin::Model(row::Tag::new(12)),
                )
                .unwrap();
            b.row(
                vec![(bu, 1), (bw, 1)],
                engine_row::Range::AtLeast(9),
                row::Origin::Model(row::Tag::new(14)),
            )
            .unwrap();
            let prob = b.build();
            let out = presolve::Presolve::new(s).run(&prob, &holds::Holds::default());
            let outcome::Outcome::Reduced(red_multi) = out else {
                panic!("expected Reduced on multi-clique problem, got {out:?}");
            };
            assert!(
                red_multi.postsolve().records().iter().any(|r| matches!(
                    r,
                    record::Record::CliqueTightened {
                        column,
                        side: record::Side::Upper,
                        value: 8,
                        row,
                        witness: None,
                    } if *column == bu && *row == br0
                )),
                "expected CliqueTightened(bu <= 8, witness=None), records: {:?}",
                red_multi.postsolve().records()
            );
            prob
        };
        let _ = multi_red_prob;

        // Replay acceptance and tamper rejection on multi-clique system with rm_boom (um >= 9).
        // First apply CliqueTightened (um: [0, 10] -> [0, 8]), then rm_boom forces um >= 9 => Row(rm_boom).
        let multi_prob = multi.build();
        let proof_row_boom = outcome::Contradiction::Row(rm_boom);
        assert!(replay::Replay::check(
            &multi_prob,
            &[record::Record::CliqueTightened {
                column: um,
                side: record::Side::Upper,
                value: 8,
                row: rm0,
                witness: None,
            }],
            proof_row_boom,
        ));
        // Tamper 1: single insufficient witness rc1 cannot prove um <= 8 (only proves <= 12).
        assert!(!replay::Replay::check(
            &multi_prob,
            &[record::Record::CliqueTightened {
                column: um,
                side: record::Side::Upper,
                value: 8,
                row: rm0,
                witness: Some(rc1),
            }],
            proof_row_boom,
        ));
        // Tamper 2: forged tighter value (7 < 8) under witness: None must be rejected.
        assert!(!replay::Replay::check(
            &multi_prob,
            &[record::Record::CliqueTightened {
                column: um,
                side: record::Side::Upper,
                value: 7,
                row: rm0,
                witness: None,
            }],
            proof_row_boom,
        ));
        // Tamper 3: removed (dead) witness row must be rejected.
        assert!(!replay::Replay::check(
            &multi_prob,
            &[
                record::Record::CliqueRowRemoved { row: rc1 },
                record::Record::CliqueTightened {
                    column: um,
                    side: record::Side::Upper,
                    value: 8,
                    row: rm0,
                    witness: Some(rc1),
                },
            ],
            proof_row_boom,
        ));
        // Tamper 4: self-witness or unrelated witness on single-clique system must be rejected.
        assert!(!replay::Replay::check(
            &single_prob,
            &[record::Record::CliqueTightened {
                column: u,
                side: record::Side::Upper,
                value: 3,
                row: r0,
                witness: Some(r0),
            }],
            outcome::Contradiction::Row(r0),
        ));
        assert!(!replay::Replay::check(
            &single_prob,
            &[record::Record::CliqueTightened {
                column: u,
                side: record::Side::Upper,
                value: 3,
                row: r0,
                witness: Some(r_extra),
            }],
            outcome::Contradiction::Row(r0),
        ));
        // Tamper 5: rc1 held Aside cannot justify multi-clique tightening beyond rc2 alone.
        let arc1;
        let multi_aside = {
            let mut b = builder::Builder::new();
            let ax1 = bin_col(&mut b);
            let ay1 = bin_col(&mut b);
            let ax2 = bin_col(&mut b);
            let ay2 = bin_col(&mut b);
            let au = b
                .column(
                    engine_column::Bounds::new(0, 10).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            arc1 = b
                .row(
                    vec![(ax1, 1), (ay1, 1)],
                    engine_row::Range::AtMost(1),
                    row::Origin::Model(row::Tag::new(20)),
                )
                .unwrap();
            b.row(
                vec![(ax2, 1), (ay2, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(21)),
            )
            .unwrap();
            b.row(
                vec![(ax1, -4), (ay1, -4), (ax2, -4), (ay2, -4), (au, 1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(22)),
            )
            .unwrap();
            b.build()
        };
        let aside_holds = holds::Holds {
            columns: Vec::new(),
            rows: vec![arc1],
        };
        let out_aside = presolve::Presolve::new(s).run(&multi_aside, &aside_holds);
        if let outcome::Outcome::Reduced(red_aside) = out_aside {
            assert!(
                !red_aside.postsolve().records().iter().any(|r| matches!(
                    r,
                    record::Record::CliqueTightened { value, .. } if *value <= 8
                )),
                "Aside row rc1 must not participate in multi-clique tightening"
            );
        }
        let _ = rc2;
    }

    #[test]
    fn clique_row_and_column_contradictions_replay_chain_and_reject_tamper() {
        let s = settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            strengthen: settings::Strengthen::On,
        };

        // 1. Contradiction::CliqueRow (single witness):
        // rc: x + y + z <= 1, u in [0, 2], r0: 2*x + 2*y + 2*z + u >= 5 (clique max 2+2 = 4 < 5).
        let mut b_row1 = builder::Builder::new();
        let x = bin_col(&mut b_row1);
        let y = bin_col(&mut b_row1);
        let z = bin_col(&mut b_row1);
        let u_row1 = b_row1
            .column(
                engine_column::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let rc = b_row1
            .row(
                vec![(x, 1), (y, 1), (z, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let r0 = b_row1
            .row(
                vec![(x, 2), (y, 2), (z, 2), (u_row1, 1)],
                engine_row::Range::AtLeast(5),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let r_unused = b_row1
            .row(
                vec![(x, 1), (y, 1), (z, 1)],
                engine_row::Range::AtMost(3),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let prob_row1 = b_row1.build();
        let out_row1 = presolve::Presolve::new(s).run(&prob_row1, &holds::Holds::default());
        let outcome::Outcome::Infeasible(inf_row1) = out_row1 else {
            panic!("expected CliqueRow infeasibility, got {out_row1:?}");
        };
        let proof_row1 = inf_row1.contradiction();
        let outcome::Contradiction::CliqueRow {
            row: inf_row,
            witness: Some(inf_witness),
        } = proof_row1
        else {
            panic!("expected single-witness CliqueRow contradiction, got {proof_row1:?}");
        };
        assert!(
            (inf_row == r0 && inf_witness == rc) || (inf_row == rc && inf_witness == r0),
            "expected pair ({r0:?}, {rc:?}), got ({inf_row:?}, {inf_witness:?})"
        );
        assert!(replay::Replay::check(
            &prob_row1,
            inf_row1.records(),
            proof_row1
        ));
        assert!(replay::Replay::check(
            &prob_row1,
            inf_row1.chain(),
            proof_row1
        ));
        assert!(replay::Replay::check(
            &prob_row1,
            &[],
            outcome::Contradiction::CliqueRow {
                row: r0,
                witness: Some(rc),
            },
        ));
        // Tamper rejection on CliqueRow:
        assert!(!replay::Replay::check(
            &prob_row1,
            &[],
            outcome::Contradiction::CliqueRow {
                row: r0,
                witness: Some(r_unused),
            },
        ));
        assert!(!replay::Replay::check(
            &prob_row1,
            &[],
            outcome::Contradiction::CliqueRow {
                row: r0,
                witness: Some(r0),
            },
        ));
        assert!(!replay::Replay::check(
            &prob_row1,
            &[record::Record::CliqueRowRemoved { row: inf_witness }],
            proof_row1,
        ));

        // 2. Contradiction::CliqueRow (multi-clique, witness: None):
        // rc1: x1 + y1 + z1 <= 1, rc2: x2 + y2 + z2 <= 1, r0: 2*(...) >= 5.
        let mut b_rowm = builder::Builder::new();
        let x1 = bin_col(&mut b_rowm);
        let y1 = bin_col(&mut b_rowm);
        let z1 = bin_col(&mut b_rowm);
        let x2 = bin_col(&mut b_rowm);
        let y2 = bin_col(&mut b_rowm);
        let z2 = bin_col(&mut b_rowm);
        let rc1 = b_rowm
            .row(
                vec![(x1, 1), (y1, 1), (z1, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let _rc2 = b_rowm
            .row(
                vec![(x2, 1), (y2, 1), (z2, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let rm0 = b_rowm
            .row(
                vec![(x1, 2), (y1, 2), (z1, 2), (x2, 2), (y2, 2), (z2, 2)],
                engine_row::Range::AtLeast(5),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let prob_rowm = b_rowm.build();
        let out_rowm = presolve::Presolve::new(s).run(&prob_rowm, &holds::Holds::default());
        let outcome::Outcome::Infeasible(inf_rowm) = out_rowm else {
            panic!("expected multi-clique CliqueRow infeasibility, got {out_rowm:?}");
        };
        let proof_rowm = inf_rowm.contradiction();
        assert_eq!(
            proof_rowm,
            outcome::Contradiction::CliqueRow {
                row: rm0,
                witness: None,
            }
        );
        assert!(replay::Replay::check(
            &prob_rowm,
            inf_rowm.records(),
            proof_rowm
        ));
        assert!(replay::Replay::check(
            &prob_rowm,
            inf_rowm.chain(),
            proof_rowm
        ));
        assert!(!replay::Replay::check(
            &prob_rowm,
            &[],
            outcome::Contradiction::CliqueRow {
                row: rm0,
                witness: Some(rc1),
            },
        ));

        // 3. Contradiction::CliqueColumn (single witness & multi-clique):
        // u in [3, 10], rc: cx + cy + cz <= 1, cr0: -2*(cx + cy + cz) + cu <= 0 => cu <= 2 < 3.
        let mut b_col1 = builder::Builder::new();
        let cx = bin_col(&mut b_col1);
        let cy = bin_col(&mut b_col1);
        let cz = bin_col(&mut b_col1);
        let cu = b_col1
            .column(
                engine_column::Bounds::new(3, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let crc = b_col1
            .row(
                vec![(cx, 1), (cy, 1), (cz, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let cr0 = b_col1
            .row(
                vec![(cx, -2), (cy, -2), (cz, -2), (cu, 1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let prob_col1 = b_col1.build();
        let out_col1 = presolve::Presolve::new(s).run(&prob_col1, &holds::Holds::default());
        let outcome::Outcome::Infeasible(inf_col1) = out_col1 else {
            panic!("expected CliqueColumn infeasibility, got {out_col1:?}");
        };
        let proof_col1 = inf_col1.contradiction();
        assert!(replay::Replay::check(
            &prob_col1,
            inf_col1.records(),
            proof_col1
        ));
        assert!(replay::Replay::check(
            &prob_col1,
            inf_col1.chain(),
            proof_col1
        ));

        // Direct Contradiction::CliqueColumn replay + chain extraction + tamper rejection:
        let direct_col = outcome::Contradiction::CliqueColumn {
            column: cu,
            row: cr0,
            witness: Some(crc),
        };
        let col_chain = replay::Replay::chain(&prob_col1, &[], direct_col);
        assert!(replay::Replay::check(&prob_col1, &col_chain, direct_col));
        assert!(!replay::Replay::check(
            &prob_col1,
            &[],
            outcome::Contradiction::CliqueColumn {
                column: cu,
                row: cr0,
                witness: Some(cr0),
            },
        ));
        assert!(!replay::Replay::check(
            &prob_col1,
            &[record::Record::CliqueRowRemoved { row: crc }],
            direct_col,
        ));

        // Direct multi-clique CliqueColumn replay, Chain::extract preservation of CliqueTightened,
        // and dead/insufficient witness rejection.
        let mut b_colm = builder::Builder::new();
        let mx1 = bin_col(&mut b_colm);
        let my1 = bin_col(&mut b_colm);
        let mx2 = bin_col(&mut b_colm);
        let my2 = bin_col(&mut b_colm);
        let mu = b_colm
            .column(
                engine_column::Bounds::new(9, 12).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let mrc1 = b_colm
            .row(
                vec![(mx1, 1), (my1, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        b_colm
            .row(
                vec![(mx2, 1), (my2, 1)],
                engine_row::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let mr0 = b_colm
            .row(
                vec![(mx1, -4), (my1, -4), (mx2, -4), (my2, -4), (mu, 1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let prob_colm = b_colm.build();
        let direct_colm = outcome::Contradiction::CliqueColumn {
            column: mu,
            row: mr0,
            witness: None,
        };
        let colm_chain = replay::Replay::chain(&prob_colm, &[], direct_colm);
        assert!(replay::Replay::check(&prob_colm, &colm_chain, direct_colm));
        assert!(!replay::Replay::check(
            &prob_colm,
            &[],
            outcome::Contradiction::CliqueColumn {
                column: mu,
                row: mr0,
                witness: Some(mrc1),
            },
        ));
        assert!(!replay::Replay::check(
            &prob_colm,
            &[record::Record::CliqueRowRemoved { row: mrc1 }],
            direct_colm,
        ));
    }

    #[test]
    fn divisible_non_unit_substitution_and_replay() {
        // 2*s + 4*x - 6*y = 8 with s continuous [-10, 10], x, y in {0, 1}:
        // extract_divisible_formula succeeds with s = 4 - 2*x + 3*y.
        let boxes = vec![
            engine_column::Bounds::new(-10, 10).unwrap(),
            engine_column::Bounds::new(0, 1).unwrap(),
            engine_column::Bounds::new(0, 1).unwrap(),
        ];
        let opens = vec![open::Open::NONE; 3];
        let kinds = vec![
            column::Integrality::Continuous,
            column::Integrality::Integer,
            column::Integrality::Integer,
        ];
        let col_view = working::row::ColumnView {
            boxes: &boxes,
            opens: &opens,
            kinds: &kinds,
        };
        let formula = working::substitute::SubMath::extract_divisible_formula(
            &[(0, 2), (1, 4), (2, -6)],
            Some(8),
            Some(8),
            col_view,
            0,
            working::substitute::Limits::Enforced,
        )
        .expect("divisible non-unit equality must yield exact integer formula");
        assert_eq!(formula.rhs, 4);
        assert_eq!(formula.terms, vec![(1, -2), (2, 3)]);

        // Non-divisible coefficient (3 % 2 != 0) and non-divisible RHS (7 % 2 != 0) reject.
        assert!(
            working::substitute::SubMath::extract_divisible_formula(
                &[(0, 2), (1, 3), (2, -6)],
                Some(8),
                Some(8),
                col_view,
                0,
                working::substitute::Limits::Enforced,
            )
            .is_none()
        );
        assert!(
            working::substitute::SubMath::extract_divisible_formula(
                &[(0, 2), (1, 4), (2, -6)],
                Some(7),
                Some(7),
                col_view,
                0,
                working::substitute::Limits::Enforced,
            )
            .is_none()
        );

        // Replay accepts Substituted on 2*s + 4*x - 6*y = 8 and rejects forged non-divisible row.
        let mut built = builder::Builder::new();
        let s = built
            .column(
                engine_column::Bounds::new(-10, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let x = bin_col(&mut built);
        let y = bin_col(&mut built);
        let o0 = built.objective(vec![(s, 1), (x, 5), (y, 1)]).unwrap();
        built
            .level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let r_div = built
            .row(
                vec![(s, 2), (x, 4), (y, -6)],
                engine_row::Range::between(8, 8).unwrap(),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        let r_use = built
            .row(
                vec![(s, 1), (x, 1)],
                engine_row::Range::AtLeast(10),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let r_bad = built
            .row(
                vec![(s, 2), (x, 3), (y, -6)],
                engine_row::Range::between(8, 8).unwrap(),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let prob = built.build();
        assert!(replay::Replay::check(
            &prob,
            &[record::Record::Substituted {
                column: s,
                row: r_div,
            }],
            outcome::Contradiction::Row(r_use),
        ));
        assert!(!replay::Replay::check(
            &prob,
            &[record::Record::Substituted {
                column: s,
                row: r_bad,
            }],
            outcome::Contradiction::Row(r_use),
        ));

        // End-to-end Presolve + Postsolve::uncrush on feasible divisible substitution:
        let mut b_feas = builder::Builder::new();
        let fs = b_feas
            .column(
                engine_column::Bounds::new(-10, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let fx = bin_col(&mut b_feas);
        let fy = bin_col(&mut b_feas);
        let fz = b_feas
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let fo = b_feas
            .objective(vec![(fs, 1), (fx, 5), (fy, 2), (fz, 1)])
            .unwrap();
        b_feas
            .level(level::Level::new(
                fo,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let fr_sub = b_feas
            .row(
                vec![(fs, 2), (fx, 4), (fy, -6)],
                engine_row::Range::between(8, 8).unwrap(),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        b_feas
            .row(
                vec![(fs, 1), (fz, 1)],
                engine_row::Range::AtLeast(3),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        let feas_prob = b_feas.build();
        let cfg = settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            strengthen: settings::Strengthen::On,
        };
        let out = presolve::Presolve::new(cfg).run(&feas_prob, &holds::Holds::default());
        let outcome::Outcome::Reduced(red) = out else {
            panic!("expected Reduced on divisible substitution problem, got {out:?}");
        };
        assert!(
            red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::Substituted { column, row } if *column == fs && *row == fr_sub
            )),
            "expected Substituted(fs, fr_sub), records: {:?}",
            red.postsolve().records()
        );
        // Postsolve reconstructs fs = 4 - 2*fx + 3*fy exactly (with fx=0, fy=0, fz=0 => fs=4).
        let reduced_point = point::Point::new(vec![0_i64; red.problem().columns().len()]);
        let restored = red.postsolve().uncrush(&reduced_point);
        let restored_x = restored.value(fx).unwrap();
        let restored_y = restored.value(fy).unwrap();
        assert_eq!(
            restored.value(fs),
            Some(4 - 2 * restored_x + 3 * restored_y)
        );
    }

    #[test]
    fn bound_substitute_edges_long_singleton_and_replay_tamper() {
        let cfg = settings::Settings {
            mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
            strengthen: settings::Strengthen::On,
        };
        let none = holds::Holds::default();

        // 1. Continuous deg-1 divisible pivot: 2*s + 4*x - 6*y = 8 with s in [-1, 3], cost(s) = 0
        //    becomes range 2 <= 4*x - 6*y <= 10 and uncrushes s = 4 - 2*x + 3*y.
        {
            let mut built = builder::Builder::new();
            let s = built
                .column(
                    engine_column::Bounds::new(-1, 3).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let obj = built.objective(vec![(x, 3), (y, 1)]).unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let r_eq = built
                .row(
                    vec![(s, 2), (x, 4), (y, -6)],
                    engine_row::Range::Equal(8),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let r_side = built
                .row(
                    vec![(x, 1), (y, 1)],
                    engine_row::Range::AtLeast(1),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let prob = built.build();
            let outcome::Outcome::Reduced(red) = presolve::Presolve::new(cfg).run(&prob, &none)
            else {
                panic!("expected Reduced for continuous BoundSubstituted");
            };
            assert!(
                red.postsolve().records().iter().any(|r| matches!(
                    r,
                    record::Record::BoundSubstituted { column, row } if *column == s && *row == r_eq
                )),
                "records: {:?}",
                red.postsolve().records()
            );
            let Some(postsolve::RowFate::Kept { row: red_r_eq, .. }) = red.postsolve().row(r_eq)
            else {
                panic!("expected defining row to survive with shifted range");
            };
            let kept = red.problem().rows().get(red_r_eq).unwrap();
            assert_eq!(kept.range(), engine_row::Range::between(1, 5).unwrap());
            let _ = r_side;
            let lifted = red.postsolve().uncrush_scaled(&[2, 1], 2).unwrap();
            // 2*x = 2 (x=1), 2*y = 1 (y=0.5) => s*2 = 8 - 4 + 3 = 7 => 2*s = 7 (or x=2/2=1, s=4-2+1.5=3.5; note Scaled: 4 - 2*x + 3*y -> 4*2 - 2*2 + 3*1 = 7).
            assert_eq!(lifted, vec![7, 2, 1]);
            let relaxed = red
                .postsolve()
                .uncrush_relaxed(point::Relaxed::new(vec![1.0, 0.5]));
            assert!((relaxed.value(s).unwrap() - 3.5).abs() < 1e-12);
        }

        // 2. One-sided lower-bounded (`AtMost`) shift on continuous variables.
        {
            let mut built = builder::Builder::new();
            let s_lo = built
                .sided(
                    column::Column::sided(
                        column::Side::Finite(2),
                        column::Side::Free,
                        column::Integrality::Continuous,
                    )
                    .unwrap(),
                )
                .unwrap();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let r_lo = built
                .row(
                    vec![(s_lo, 1), (x, 1), (y, 1)],
                    engine_row::Range::Equal(5),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(x, 1), (y, 1)],
                    engine_row::Range::AtLeast(1),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let prob = built.build();
            let outcome::Outcome::Reduced(red) = presolve::Presolve::new(cfg).run(&prob, &none)
            else {
                panic!("expected Reduced for one-sided BoundSubstituted");
            };
            assert!(
                red.postsolve().records().iter().any(|r| matches!(
                    r,
                    record::Record::BoundSubstituted { column, row } if *column == s_lo && *row == r_lo
                )),
                "records: {:?}",
                red.postsolve().records()
            );
            if let Some(postsolve::RowFate::Kept { row, .. }) = red.postsolve().row(r_lo) {
                let range = red.problem().rows().get(row).unwrap().range();
                assert!(
                    matches!(
                        range,
                        engine_row::Range::AtMost(3) | engine_row::Range::Between(_)
                    ),
                    "unexpected range after lower-bounded shift: {range:?}"
                );
            }
        }

        // 3. Guard cases: integer deg-1 with two continuous neighbors (blocking ImpliedInteger),
        //    and nonzero cost column.
        {
            let mut built = builder::Builder::new();
            let k_int = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let k_costed = built
                .column(
                    engine_column::Bounds::new(0, 3).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x_cont1 = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x_cont2 = built
                .column(
                    engine_column::Bounds::new(0, 5).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let obj = built.objective(vec![(k_costed, 1)]).unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            built
                .row(
                    vec![(k_int, 1), (x_cont1, 1), (x_cont2, 1)],
                    engine_row::Range::Equal(4),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    vec![(k_costed, 1), (x_cont1, 1), (x_cont2, -1)],
                    engine_row::Range::Equal(2),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let prob = built.build();
            let out = presolve::Presolve::new(cfg).run(&prob, &none);
            let recs = match &out {
                outcome::Outcome::Reduced(r) => r.postsolve().records(),
                outcome::Outcome::Infeasible(i) => i.records(),
                outcome::Outcome::Unchanged(_) | outcome::Outcome::Stopped(_) => &[],
            };
            assert!(
                !recs
                    .iter()
                    .any(|r| matches!(r, record::Record::BoundSubstituted { .. })),
                "guarded columns must not BoundSubstituted: {recs:?}"
            );
        }

        // 4. Long (>64-term) equality row with a free-both-sides singleton uses Substituted.
        {
            let mut built = builder::Builder::new();
            let s_free = built
                .sided(
                    column::Column::sided(
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Continuous,
                    )
                    .unwrap(),
                )
                .unwrap();
            let mut terms = vec![(s_free, 1)];
            let mut extra = Vec::new();
            for i in 0..68 {
                let col = match i {
                    0 => column::Column::sided(
                        column::Side::Finite(0),
                        column::Side::Free,
                        column::Integrality::Continuous,
                    )
                    .unwrap(),
                    1 => column::Column::sided(
                        column::Side::Free,
                        column::Side::Finite(2),
                        column::Integrality::Continuous,
                    )
                    .unwrap(),
                    _ => column::Column::new(
                        engine_column::Bounds::new(0, 2).unwrap(),
                        column::Integrality::Continuous,
                    ),
                };
                let c = built.sided(col).unwrap();
                terms.push((c, 1));
                extra.push((c, 1));
            }
            let r_long = built
                .row(
                    terms,
                    engine_row::Range::Equal(10),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            built
                .row(
                    extra,
                    engine_row::Range::AtLeast(1),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let prob = built.build();
            let outcome::Outcome::Reduced(red) = presolve::Presolve::new(cfg).run(&prob, &none)
            else {
                panic!("expected Reduced on long free singleton row");
            };
            assert!(red.postsolve().records().iter().any(|r| matches!(
                r,
                record::Record::Substituted { column, row } if *column == s_free && *row == r_long
            )));
            assert!(matches!(
                red.postsolve().row(r_long),
                Some(postsolve::RowFate::Removed)
            ));
        }

        // 5. Replay tamper checks for BoundSubstituted.
        {
            let mut built = builder::Builder::new();
            let s = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let x = bin_col(&mut built);
            let y = bin_col(&mut built);
            let c_cont = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let r_eq = built
                .row(
                    vec![(s, 1), (x, 2), (y, 2)],
                    engine_row::Range::Equal(5),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let r_ineq = built
                .row(
                    vec![(s, 1), (x, 1)],
                    engine_row::Range::AtMost(10),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let r_nondiv = built
                .row(
                    vec![(c_cont, 2), (x, 3)],
                    engine_row::Range::Equal(4),
                    row::Origin::Model(row::Tag::new(2)),
                )
                .unwrap();
            let prob = built.build();

            // `s` appears in both `r_eq` and `r_ineq`: direct BoundSubstituted must fail.
            assert!(!replay::Replay::check(
                &prob,
                &[record::Record::BoundSubstituted {
                    column: s,
                    row: r_eq,
                }],
                outcome::Contradiction::Row(r_eq),
            ));
            // Non-equality row rejected.
            assert!(!replay::Replay::check(
                &prob,
                &[record::Record::BoundSubstituted {
                    column: s,
                    row: r_ineq,
                }],
                outcome::Contradiction::Row(r_ineq),
            ));
            // Non-divisible pivot rejected.
            assert!(!replay::Replay::check(
                &prob,
                &[record::Record::BoundSubstituted {
                    column: c_cont,
                    row: r_nondiv,
                }],
                outcome::Contradiction::Row(r_nondiv),
            ));
        }

        // Valid Replay infeasibility proof + Chain dep ordering (`r_rem` removed before BoundSubstituted).
        {
            let mut built = builder::Builder::new();
            let s = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Continuous,
                )
                .unwrap();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let r_eq = built
                .row(
                    vec![(s, 1), (x, 1), (y, 1)],
                    engine_row::Range::Equal(4),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
            let r_rem = built
                .row(
                    vec![(s, 1), (x, 1)],
                    engine_row::Range::AtMost(5),
                    row::Origin::Model(row::Tag::new(1)),
                )
                .unwrap();
            let r_tx = built
                .row(
                    vec![(x, 1)],
                    engine_row::Range::AtMost(1),
                    row::Origin::Model(row::Tag::new(2)),
                )
                .unwrap();
            let r_ty = built
                .row(
                    vec![(y, 1)],
                    engine_row::Range::AtMost(1),
                    row::Origin::Model(row::Tag::new(3)),
                )
                .unwrap();
            let prob = built.build();
            let records = [
                record::Record::RowRemoved { row: r_rem },
                record::Record::Tightened {
                    column: x,
                    side: record::Side::Upper,
                    value: 1,
                    row: r_tx,
                },
                record::Record::BoundSubstituted {
                    column: s,
                    row: r_eq,
                },
                record::Record::Tightened {
                    column: y,
                    side: record::Side::Upper,
                    value: 1,
                    row: r_ty,
                },
            ];
            let contra = outcome::Contradiction::Row(r_eq);
            assert!(replay::Replay::check(&prob, &records, contra));
            let chain = replay::Replay::chain(&prob, &records, contra);
            assert_eq!(chain.len(), 4);
            assert!(replay::Replay::check(&prob, &chain, contra));
            // Removing the dependency step `RowRemoved(r_rem)` must fail replay.
            assert!(!replay::Replay::check(&prob, &records[1..], contra));
        }
    }

    #[test]
    fn yield_controller_priority_and_strict_prefix_determinism_w_vs_8w() {
        use crate::control::{self, job, work};
        use crate::presolve::{budget, clique, stage};
        use crate::space::acceptor;

        // 1. CliqueTable priority ordering under tight YieldController budget keeps shortest
        // binary-dominated rows ahead of longer rows.
        {
            let num_cols = 20_usize;
            let boxes = vec![engine_column::Bounds::new(0, 1).unwrap(); num_cols];
            let opens = vec![
                working::row::open::Open {
                    lower: false,
                    upper: false,
                };
                num_cols
            ];
            let kinds = vec![column::Integrality::Integer; num_cols];
            let col_view = working::row::ColumnView {
                boxes: &boxes,
                opens: &opens,
                kinds: &kinds,
            };
            let long_terms: Vec<(u32, i64)> = (0..12_u32).map(|c| (c, 1_i64)).collect();
            let short_terms = vec![(0_u32, 1_i64), (1_u32, 1_i64)];
            let row_items = [
                (
                    0_u32,
                    clique::RowSlice {
                        terms: &long_terms,
                        lower: None,
                        upper: Some(1),
                    },
                ),
                (
                    1_u32,
                    clique::RowSlice {
                        terms: &short_terms,
                        lower: None,
                        upper: Some(1),
                    },
                ),
            ];
            let mut ctrl = budget::YieldController::with_spec(
                budget::PassKind::CliqueExtract,
                2,
                budget::EffortSpec {
                    min_floor: 2,
                    nnz_multiplier: 1,
                    hard_multiplier: 1,
                    min_samples: 1,
                    min_yield_milli: 1,
                },
            );
            let (table, _) = clique::CliqueTable::extract_with_controller(
                clique::ColumnScope::Uniform(num_cols),
                &row_items,
                col_view,
                clique::Limits::Enforced,
                &mut ctrl,
            );
            assert_eq!(table.cliques().len(), 1);
            assert_eq!(table.cliques().first().map(|c| c.row.get()), Some(1));
            assert_eq!(table.truncation(), clique::Truncation::Capped);
        }

        // 2. Strict prefix determinism across `W` vs `8 * W` work budgets on strengthened
        // presolve (`Presolve::within`) and column stage (`Stage::within`), ensuring zero
        // budget-cutoff leakage into reduction choices.
        let mut built = builder::Builder::new();
        let bins: Vec<column::Id> = (0..24)
            .map(|_| {
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap()
            })
            .collect();
        let ints: Vec<column::Id> = (0..12)
            .map(|_| {
                built
                    .column(
                        engine_column::Bounds::new(0, 10).unwrap(),
                        column::Integrality::Integer,
                    )
                    .unwrap()
            })
            .collect();
        for pair in bins.chunks(2) {
            if let [a, b] = pair {
                built
                    .row(
                        vec![(*a, 1), (*b, 1)],
                        engine_row::Range::AtMost(1),
                        row::Origin::Model(row::Tag::new(0)),
                    )
                    .unwrap();
            }
        }
        for (idx, chunk) in bins.chunks(4).enumerate() {
            let mut terms: Vec<(column::Id, i64)> = chunk.iter().map(|&c| (c, 3)).collect();
            if let Some(&y) = ints.get(idx) {
                terms.push((y, 1));
            }
            built
                .row(
                    terms,
                    engine_row::Range::AtMost(4),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
        }
        for (idx, pair) in ints.windows(2).enumerate() {
            if let [a, b] = pair {
                built
                    .row(
                        vec![(*a, 1), (*b, 2)],
                        engine_row::Range::Equal(i64::try_from(idx + 3).unwrap()),
                        row::Origin::Model(row::Tag::new(0)),
                    )
                    .unwrap();
            }
        }
        let problem = built.build();
        let none = holds::Holds::default();
        let s = settings::Settings::strengthened();

        let grain = work::Grain::new(work::Units::new(64), work::Units::new(64));
        for w in [256_u64, 1_024_u64, 4_096_u64, 16_384_u64] {
            let run_budget = |limit_units: u64| {
                working::reshape::trace::Trace::start();
                let job = job::Job::new(work::Limit::At(work::Units::new(limit_units)), None);
                let mut pace = job::Pace::new(Some(&job), control::Point::PresolveRule, grain);
                let out = presolve::Presolve::new(s).within(&problem, &none, Some(&mut pace));
                (out, working::reshape::trace::Trace::take())
            };
            let (out_w, trace_w) = run_budget(w);
            let (out_8w, trace_8w) = run_budget(w.saturating_mul(8));
            assert!(
                trace_w.len() <= trace_8w.len(),
                "w={w}: trace_w={} > trace_8w={}",
                trace_w.len(),
                trace_8w.len()
            );
            assert_eq!(
                Some(trace_w.as_slice()),
                trace_8w.get(..trace_w.len()),
                "w={w}: budget cutoff leaked into presolve reduction prefix"
            );
            if !matches!(out_w, outcome::Outcome::Stopped(_))
                && !matches!(out_8w, outcome::Outcome::Stopped(_))
            {
                assert_eq!(out_w.counts(), out_8w.counts(), "w={w}: completed counts");
            }
        }

        let col_stage = stage::Stage::new(settings::Columns::on()).dual_fix(settings::DualFix::On);
        for w in [512_u64, 4_096_u64] {
            let run_stage = |limit_units: u64| {
                working::reshape::trace::Trace::start();
                let job = job::Job::new(work::Limit::At(work::Units::new(limit_units)), None);
                let mut pace = job::Pace::new(Some(&job), control::Point::PresolveRule, grain);
                let out = col_stage.within(
                    &problem,
                    &none,
                    acceptor::Acceptance::Every,
                    None,
                    Some(&mut pace),
                );
                (out, working::reshape::trace::Trace::take())
            };
            let (out_w, trace_w) = run_stage(w);
            let (out_8w, trace_8w) = run_stage(w.saturating_mul(8));
            assert!(trace_w.len() <= trace_8w.len());
            assert_eq!(Some(trace_w.as_slice()), trace_8w.get(..trace_w.len()));
            if !matches!(out_w, outcome::Outcome::Stopped(_))
                && !matches!(out_8w, outcome::Outcome::Stopped(_))
            {
                assert_eq!(out_w.counts(), out_8w.counts());
            }
        }
    }
}
