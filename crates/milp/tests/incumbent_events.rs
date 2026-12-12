#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Incumbent progress events report only incumbents the outcome can justify: per level they
//! strictly improve in the model sense, are stamped with nondecreasing work, and end at the
//! level's final objective. Covered across a ladder of single- and multi-block models with fixed
//! columns, objective constants, both senses, two lexicographic levels, a fully fixed model, and a
//! model whose decoupled blocks are feasible but whose other block is not.

use milp::{exact, model, options, outcome};

#[derive(Default)]
struct Events(Vec<outcome::ProgressEvent>);

impl outcome::Observer for Events {
    fn on_event(&mut self, event: &outcome::ProgressEvent) {
        self.0.push(event.clone());
    }
}

/// Adds one decoupled knapsack block of `n` binaries and returns its objective expression.
fn add_block(
    m: &mut model::Model,
    n: usize,
    salt: usize,
    sense: model::Sense,
) -> model::LinearExpr {
    let xs: Vec<model::Var> = (0..n).map(|_| m.bin_var().unwrap()).collect();
    let weights: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(3 + (i * 7 + salt) % 11).unwrap()))
        .collect();
    let rhs = i64::try_from(2 * n + salt).unwrap();
    let row = if matches!(sense, model::Sense::Minimize) {
        weights.ge(rhs)
    } else {
        weights.le(rhs)
    };
    m.constrain(row).unwrap();
    xs.iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(5 + (i * 13 + salt) % 17).unwrap()))
        .collect()
}

/// `blocks` decoupled knapsacks plus `fixed` columns pinned to 2 and an objective constant.
fn block_model(
    blocks: usize,
    fixed: usize,
    constant: i64,
    sense: model::Sense,
) -> model::BuiltModel {
    let mut m = model::Model::new();
    let mut obj = model::LinearExpr::constant(exact::Rational::from(constant));
    for b in 0..blocks {
        obj += add_block(&mut m, 5 + 2 * b, b, sense);
    }
    for _ in 0..fixed {
        let pinned = m.int_var(2..=2).unwrap();
        obj += 3 * pinned;
    }
    if matches!(sense, model::Sense::Minimize) {
        m.minimize(obj).unwrap();
    } else {
        m.maximize(obj).unwrap();
    }
    m.build().unwrap()
}

fn improves(sense: model::Sense, new: &exact::Rational, old: &exact::Rational) -> bool {
    if matches!(sense, model::Sense::Minimize) {
        new < old
    } else {
        new > old
    }
}

/// Checks every level's incumbent events against the outcome and returns the event count.
fn assert_justified(
    label: &str,
    built: &model::BuiltModel,
    out: &outcome::Outcome,
    ev: &Events,
) -> usize {
    let mut last_work = 0_u64;
    let mut count = 0_usize;
    for lvl in out.levels() {
        let sense = built.sense(lvl.level).unwrap();
        let mut last: Option<&exact::Rational> = None;
        for e in &ev.0 {
            let outcome::ProgressEvent::IncumbentAccepted {
                level,
                objective,
                work_units,
            } = e
            else {
                continue;
            };
            if *level != lvl.level {
                continue;
            }
            assert!(*work_units >= last_work, "{label}: work stamps decrease");
            last_work = *work_units;
            if let Some(prev) = last {
                assert!(
                    improves(sense, objective, prev),
                    "{label}: {objective} does not improve {prev}"
                );
            }
            last = Some(objective);
            count += 1;
        }
        assert_eq!(
            last,
            lvl.objective.as_ref(),
            "{label}: last incumbent event differs from level outcome {lvl:?}"
        );
    }
    if out.levels().is_empty() || out.objective().is_none() {
        assert!(
            !ev.0
                .iter()
                .any(|e| matches!(e, outcome::ProgressEvent::IncumbentAccepted { .. })),
            "{label}: incumbent event without an outcome incumbent"
        );
    }
    count
}

fn solve(built: &model::BuiltModel) -> (outcome::Outcome, Events) {
    let mut ev = Events::default();
    let out = built
        .solve_with(&options::Options::default(), &[], None, Some(&mut ev))
        .unwrap();
    (out, ev)
}

#[test]
fn incumbent_events_end_at_the_outcome_across_a_block_ladder() {
    for sense in [model::Sense::Minimize, model::Sense::Maximize] {
        for blocks in 1..=3 {
            for (fixed, constant) in [(0, 0), (2, 17)] {
                let label = format!("{sense:?} blocks={blocks} fixed={fixed} c={constant}");
                let built = block_model(blocks, fixed, constant, sense);
                let (out, ev) = solve(&built);
                assert!(out.is_optimal(), "{label}: {out:?}");
                assert!(assert_justified(&label, &built, &out, &ev) > 0, "{label}");
            }
        }
    }
}

#[test]
fn continuous_block_beside_integer_blocks_is_announced() {
    for blocks in 1..=3 {
        let mut m = model::Model::new();
        let mut obj = model::LinearExpr::zero();
        for b in 0..blocks {
            obj += add_block(&mut m, 5 + b, b, model::Sense::Minimize);
        }
        // A decoupled continuous block settles on the pure-LP path of its block search.
        let y = m.real_var(0..=10).unwrap();
        let z = m.real_var(0..=10).unwrap();
        m.constrain((2 * y + z).ge(7)).unwrap();
        m.minimize(obj + 3 * y + 2 * z).unwrap();
        let built = m.build().unwrap();
        let label = format!("lp block beside {blocks}");
        let (out, ev) = solve(&built);
        assert!(out.is_optimal(), "{label}: {out:?}");
        assert!(assert_justified(&label, &built, &out, &ev) > 0, "{label}");
    }
}

#[test]
fn second_level_events_end_at_its_outcome_across_blocks() {
    for blocks in 1..=3 {
        let mut m = model::Model::new();
        let mut primary = model::LinearExpr::constant(exact::Rational::from(4));
        let mut secondary = model::LinearExpr::zero();
        for b in 0..blocks {
            let obj = add_block(&mut m, 5 + b, b, model::Sense::Minimize);
            secondary += obj.clone();
            primary += obj;
        }
        let pinned = m.int_var(1..=1).unwrap();
        m.minimize_held(
            primary + 2 * pinned,
            model::HoldRule::Absolute(
                options::AbsoluteTolerance::new(exact::Rational::from(6)).unwrap(),
            ),
        )
        .unwrap();
        m.add_level(
            model::Sense::Maximize,
            secondary + 5,
            model::HoldRule::Exact,
        )
        .unwrap();
        let built = m.build().unwrap();
        let label = format!("lex blocks={blocks}");
        let (out, ev) = solve(&built);
        assert!(out.is_optimal(), "{label}: {out:?}");
        assert_eq!(out.levels().len(), 2, "{label}");
        assert!(assert_justified(&label, &built, &out, &ev) >= 2, "{label}");
    }
}

#[test]
fn fully_fixed_model_announces_its_objective() {
    let mut m = model::Model::new();
    let a = m.int_var(3..=3).unwrap();
    let b = m.int_var(-2..=-2).unwrap();
    m.constrain((a + b).ge(0)).unwrap();
    m.minimize(4 * a + b + 9).unwrap();
    let built = m.build().unwrap();
    let (out, ev) = solve(&built);
    assert_eq!(out.objective(), Some(&exact::Rational::from(19)));
    assert_eq!(assert_justified("fixed", &built, &out, &ev), 1);
}

#[test]
fn feasible_blocks_beside_an_infeasible_block_announce_nothing() {
    for blocks in 1..=3 {
        let mut m = model::Model::new();
        let mut obj = model::LinearExpr::zero();
        for b in 0..blocks {
            obj += add_block(&mut m, 3 + b, b, model::Sense::Minimize);
        }
        // Three pigeons, two holes: integer infeasible, with more rows than any knapsack block.
        let x: Vec<Vec<model::Var>> = (0..3)
            .map(|_| (0..2).map(|_| m.bin_var().unwrap()).collect())
            .collect();
        for row in &x {
            m.constrain(model::LinearExpr::sum(row.iter().copied()).eq(1))
                .unwrap();
        }
        for hole in 0..2 {
            let col = x.iter().filter_map(|row| row.get(hole).copied());
            m.constrain(model::LinearExpr::sum(col).le(1)).unwrap();
        }
        m.minimize(obj).unwrap();
        let built = m.build().unwrap();
        let label = format!("infeasible blocks={blocks}");
        let (out, ev) = solve(&built);
        assert!(
            matches!(out, outcome::Outcome::Infeasible(_)),
            "{label}: {out:?}"
        );
        assert_eq!(assert_justified(&label, &built, &out, &ev), 0, "{label}");
    }
}
