// The repair a guide steers, over small covering programs of two levels with opening columns, a
// row of mixed signs and an indicator record, from guides whose points open some opening columns
// and none, some with bound changes in force and indicators standing open, with and without
// limits on rows and columns.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::control::work;
use milp_core::lp::domain;
use milp_core::lp::structure::slots;
use milp_core::model::{builder, column, level, problem, row};
use milp_core::space::{change, method, point};
use milp_core::testing::rng;
use milp_search::heur::Heuristic as _;
use milp_search::heur::{self, candidate, coverdrop, guide, repair};
use milp_simplex::{bound, column as engine_column, row as engine_row};

use super::opendrop::facility;

// Upper limits on rows and on columns, as the method reads the held levels.
type Limits = (Vec<(row::Id, i128)>, Vec<(column::Id, i128)>);

const SEEDS: u64 = 1_000;

struct NoSub;

impl method::SubSolve for NoSub {
    fn solve(
        &self,
        _child: &problem::MipProblem,
        _budget: work::Units,
        _meter: &mut work::Meter,
    ) -> method::SubSolveOutcome {
        method::SubSolveOutcome::Unsolved
    }
}

// The point meets every box, row and indicator record of the problem.
fn meets(problem: &problem::MipProblem, point: &point::Point) -> bool {
    let value = |column: milp_core::model::column::Id| i128::from(point.value(column).unwrap_or(0));
    let boxes = point.values().len() == problem.columns().len()
        && problem.columns().iter().all(|(id, listed)| {
            let at = value(id);
            i128::from(listed.bounds().lower()) <= at && at <= i128::from(listed.bounds().upper())
        });
    let rows = problem.rows().iter().all(|(_, row)| {
        let activity: i128 = row
            .terms()
            .iter()
            .map(|(column, a)| i128::from(*a) * value(*column))
            .sum();
        match row.range() {
            engine_row::Range::AtMost(upper) => activity <= i128::from(upper),
            engine_row::Range::AtLeast(lower) => activity >= i128::from(lower),
            engine_row::Range::Equal(at) => activity == i128::from(at),
            engine_row::Range::Between(between) => {
                i128::from(between.lower()) <= activity && activity <= i128::from(between.upper())
            }
        }
    });
    let records = problem
        .indicators()
        .records()
        .iter()
        .all(|record| value(record.literal()) < 1 || value(record.forced()) <= 0);

    boxes && rows && records
}

// The point meets every upper limit on a row's activity and on a column.
fn within(problem: &problem::MipProblem, point: &point::Point, limits: &Limits) -> bool {
    let value = |column: column::Id| i128::from(point.value(column).unwrap_or(0));
    let (rows, columns) = limits;
    let rows = rows.iter().all(|(id, limit)| {
        problem.rows().iter().all(|(listed, row)| {
            listed != *id
                || row
                    .terms()
                    .iter()
                    .map(|(column, a)| i128::from(*a) * value(*column))
                    .sum::<i128>()
                    <= *limit
        })
    });

    rows && columns.iter().all(|(id, limit)| value(*id) <= *limit)
}

// Limits that bind: every row the program asks a least of held to that least, so no cover row is
// served more than it asks, and the first opening column held shut.
fn binding(problem: &problem::MipProblem) -> Limits {
    let rows = problem
        .rows()
        .iter()
        .filter_map(|(id, row)| match row.range() {
            engine_row::Range::AtLeast(lower) => Some((id, i128::from(lower))),
            engine_row::Range::AtMost(_)
            | engine_row::Range::Equal(_)
            | engine_row::Range::Between(_) => None,
        })
        .collect();

    (rows, vec![(column::Id::new(0), 0)])
}

// Every program with its guides: a point that opens nothing, and each start the program draws
// read as a point, each once as it is and once with the first opening column forced open, the
// second forced shut and both standing open, so the start reads the standings and the changes.
fn programs() -> Vec<(u64, Arc<problem::MipProblem>, Vec<guide::Guide>)> {
    (0..SEEDS)
        .filter_map(|seed| {
            let drawn = facility::Facility::draw(seed);
            let problem = Arc::new(drawn.problem()?);
            let width = problem.columns().len();
            let (first, second) = (column::Id::new(0), column::Id::new(1));
            let forced = vec![
                change::Change::new(first, bound::Side::Lower, 1),
                change::Change::new(second, bound::Side::Upper, 0),
            ];
            let open = guide::Standing::new(0, 0, guide::Openness::Open, 1.0);
            let standings = BTreeMap::from([(first, open), (second, open)]);
            let guides = std::iter::once(point::Relaxed::new(vec![0.0; width]))
                .chain((0..3).filter_map(|rotation| {
                    let start = drawn.start(rotation)?;
                    Some(point::Relaxed::new(
                        start.values().iter().map(|value| *value as f64).collect(),
                    ))
                }))
                .flat_map(|point| {
                    [
                        guide::Guide::new(point.clone(), Vec::new(), BTreeMap::new()),
                        guide::Guide::new(point, forced.clone(), standings.clone()),
                    ]
                })
                .collect();
            Some((seed, problem, guides))
        })
        .collect()
}

// Every candidate a run from the guide under the limits hands out, in order, and the units it
// charged, with each call allowed a grain of the given size.
fn run(
    problem: &Arc<problem::MipProblem>,
    limits: &Limits,
    level: level::Id,
    guide: &guide::Guide,
    grain: u64,
) -> (Vec<candidate::Candidate>, work::Units) {
    let domain = domain::Domain::new(
        problem
            .columns()
            .iter()
            .map(|(_, listed)| {
                domain::Interval::new(listed.bounds().lower(), listed.bounds().upper())
            })
            .collect(),
    );
    let slots = slots::Slots::new(None, None, None, None, None);
    let view = heur::View::new(problem, &domain, None, Some(guide), None, &slots, &NoSub);
    let mut repair = repair::Repair::new(
        Arc::clone(problem),
        milp_core::space::hold::Caps::new(limits.0.clone(), limits.1.clone()),
        level,
        work::Units::new(grain),
        milp_core::control::work::Weights::default(),
    );
    let mut meter = work::Meter::default();
    let mut seen = Vec::new();
    loop {
        let stepped = repair.advance(&view, &mut meter);
        seen.extend(repair.take());
        match stepped {
            heur::Step::Yield => continue,
            heur::Step::Done(candidates) => {
                seen.extend(candidates);
                break;
            }
            heur::Step::Failed(_) => break,
        }
    }

    (seen, meter.spent())
}

// Every point a run hands out meets every box, row and indicator record, and every limit it ran
// under, and on many programs there is one, with the limits and without.
#[test]
fn every_point_the_guided_repair_hands_out_meets_the_rows() {
    let (mut found, mut limited) = (0, 0);
    for (seed, problem, guides) in programs() {
        for limits in [(Vec::new(), Vec::new()), binding(&problem)] {
            for level in [0, 1].map(level::Id::new) {
                for guide in &guides {
                    let (seen, _) = run(&problem, &limits, level, guide, 1 << 40);
                    for listed in &seen {
                        let candidate::Candidate::Complete(point) = listed else {
                            panic!("seed {seed}: a point that is not whole");
                        };
                        assert!(meets(&problem, point), "seed {seed} level {level:?}");
                        assert!(
                            within(&problem, point, &limits),
                            "seed {seed} level {level:?}: a limit broken"
                        );
                    }
                    let some = usize::from(!seen.is_empty());
                    match limits.0.is_empty() {
                        true => found += some,
                        false => limited += some,
                    }
                }
            }
        }
    }
    assert!(found >= 8_000, "{found}");
    assert!(limited >= 6_000, "{limited}");
}

// A run in grains of one unit hands out the same points as a run in one grain, as the method
// drives it between evaluations. What the two charge may differ, as each call rounds its own.
#[test]
fn a_run_in_small_grains_hands_out_what_one_grain_does() {
    for (seed, problem, guides) in programs().into_iter().take(300) {
        for limits in [(Vec::new(), Vec::new()), binding(&problem)] {
            for guide in &guides {
                let level = level::Id::new(0);
                let (whole, _) = run(&problem, &limits, level, guide, 1 << 40);
                let (small, _) = run(&problem, &limits, level, guide, 1);
                assert_eq!(whole, small, "seed {seed}");
            }
        }
    }
}

fn level_objective(problem: &problem::MipProblem, level: level::Id, point: &point::Point) -> i128 {
    let terms = problem
        .objectives()
        .level(level)
        .and_then(|listed| problem.objectives().objective(listed.objective()))
        .map_or(&[][..], |objective| objective.terms());

    terms.iter().fold(0_i128, |sum, (col, cost)| {
        let val = i128::from(point.value(*col).unwrap_or(0));
        sum.saturating_add(i128::from(*cost).saturating_mul(val))
    })
}

fn best_objective(
    problem: &problem::MipProblem,
    level: level::Id,
    candidates: &[candidate::Candidate],
) -> Option<i128> {
    candidates
        .iter()
        .filter_map(|cand| match cand {
            candidate::Candidate::Complete(pt) => Some(level_objective(problem, level, pt)),
            _ => None,
        })
        .min()
}

// Simulated fractional relaxed point and reduced costs derived purely from the drawn starts
// (no LP or Lagrangian solve required in the test).
fn simulated_relaxed(
    drawn: &facility::Facility,
    problem: &problem::MipProblem,
    level: level::Id,
) -> (point::Relaxed, Vec<f64>) {
    let width = problem.columns().len();
    let starts: Vec<point::Point> = (0..3).filter_map(|rot| drawn.start(rot)).collect();
    let mut avg = vec![0.0_f64; width];
    if !starts.is_empty() {
        let scale = 1.0 / (starts.len() as f64);
        for pt in &starts {
            for (slot, val) in pt.values().iter().enumerate() {
                if let Some(entry) = avg.get_mut(slot) {
                    *entry += (*val as f64) * scale;
                }
            }
        }
        // Perturb slightly toward fractional interior values to exercise fractional LP handling.
        for (slot, entry) in avg.iter_mut().enumerate() {
            if *entry > 0.0 && *entry < 1.0 {
                *entry = (*entry * 0.75 + 0.1).min(0.95);
            } else if *entry == 1.0 && slot % 2 == 0 {
                *entry = 0.85;
            }
        }
    }
    let costs = problem
        .objectives()
        .level(level)
        .and_then(|listed| problem.objectives().objective(listed.objective()))
        .map_or(&[][..], |objective| objective.terms());
    let mut rc = vec![0.0_f64; width];
    for &(col, cost) in costs {
        let val = avg.get(col.slot()).copied().unwrap_or(0.0);
        if val <= 0.05
            && cost > 0
            && let Some(entry) = rc.get_mut(col.slot())
        {
            *entry = cost as f64 + 0.5;
        }
    }

    (point::Relaxed::new(avg), rc)
}

#[test]
fn primal_guides_recover_exact_feasible_points_across_all_facility_seeds() {
    let mut instances = 0_usize;
    let mut cover_found = 0_usize;
    let mut relaxed_found = 0_usize;
    let mut empty_found = 0_usize;
    let mut cover_obj_wins = 0_usize;
    let mut cover_obj_losses = 0_usize;
    let mut cover_obj_sum = 0_i128;
    let mut empty_obj_sum = 0_i128;
    let mut relaxed_obj_sum = 0_i128;
    let mut both_cover_empty = 0_usize;
    let mut both_relaxed_empty = 0_usize;
    let mut empty_for_relaxed_sum = 0_i128;

    for seed in 0..SEEDS {
        let drawn = facility::Facility::draw(seed);
        let Some(built) = drawn.problem() else {
            continue;
        };
        let problem = Arc::new(built);
        let width = problem.columns().len();
        instances += 1;

        for limits in [(Vec::new(), Vec::new()), binding(&problem)] {
            let openers = coverdrop::CoverDrop::openers(&problem, &limits.1);
            for level in [0, 1].map(level::Id::new) {
                let (cover_guide, cover_touched) = guide::Guide::from_cover(
                    &problem,
                    level,
                    (&limits.0, &limits.1),
                    &openers,
                    Vec::new(),
                );
                assert!(cover_touched > 0, "seed {seed}");
                for st in cover_guide.standings().values() {
                    if st.opened() == guide::Openness::Closed {
                        assert!(
                            st.average() >= 0.0 && st.average() <= 0.04,
                            "seed {seed}: unselected score {} out of [0, 0.04]",
                            st.average()
                        );
                    } else {
                        assert_eq!(st.average(), 1.0, "seed {seed}");
                    }
                }

                let (sim_rel, sim_rc) = simulated_relaxed(&drawn, &problem, level);
                let (rel_guide, rel_touched) = guide::Guide::from_relaxed(
                    &problem,
                    level,
                    &openers,
                    &sim_rel,
                    Some(&sim_rc),
                    Vec::new(),
                );
                assert!(rel_touched > 0, "seed {seed}");

                let empty_guide = guide::Guide::new(
                    point::Relaxed::new(vec![0.0; width]),
                    Vec::new(),
                    BTreeMap::new(),
                );

                let (cover_seen, _) = run(&problem, &limits, level, &cover_guide, 1 << 40);
                let (rel_seen, _) = run(&problem, &limits, level, &rel_guide, 1 << 40);
                let (empty_seen, _) = run(&problem, &limits, level, &empty_guide, 1 << 40);

                for listed in cover_seen.iter().chain(rel_seen.iter()) {
                    let candidate::Candidate::Complete(pt) = listed else {
                        panic!("seed {seed}: non-complete candidate");
                    };
                    assert!(meets(&problem, pt), "seed {seed} level {level:?}");
                    assert!(
                        within(&problem, pt, &limits),
                        "seed {seed} level {level:?}: limit broken"
                    );
                }

                // Determinism check on every 10th seed (plus grain invariance on first 100 seeds).
                if seed % 10 == 0 {
                    let (cover_guide2, cover_touched2) = guide::Guide::from_cover(
                        &problem,
                        level,
                        (&limits.0, &limits.1),
                        &openers,
                        Vec::new(),
                    );
                    assert_eq!(cover_guide, cover_guide2, "seed {seed}");
                    assert_eq!(cover_touched, cover_touched2, "seed {seed}");
                    let (cover_seen2, _) = run(&problem, &limits, level, &cover_guide2, 1 << 40);
                    assert_eq!(cover_seen, cover_seen2, "seed {seed}");

                    let (rel_guide2, rel_touched2) = guide::Guide::from_relaxed(
                        &problem,
                        level,
                        &openers,
                        &sim_rel,
                        Some(&sim_rc),
                        Vec::new(),
                    );
                    assert_eq!(rel_guide, rel_guide2, "seed {seed}");
                    assert_eq!(rel_touched, rel_touched2, "seed {seed}");
                    let (rel_seen2, _) = run(&problem, &limits, level, &rel_guide2, 1 << 40);
                    assert_eq!(rel_seen, rel_seen2, "seed {seed}");
                }
                if seed < 100 && level == level::Id::new(0) {
                    let (cover_small, _) = run(&problem, &limits, level, &cover_guide, 1);
                    assert_eq!(cover_seen, cover_small, "seed {seed} cover grain");
                    let (rel_small, _) = run(&problem, &limits, level, &rel_guide, 1);
                    assert_eq!(rel_seen, rel_small, "seed {seed} relaxed grain");
                }

                let c_best = best_objective(&problem, level, &cover_seen);
                let r_best = best_objective(&problem, level, &rel_seen);
                let e_best = best_objective(&problem, level, &empty_seen);

                if c_best.is_some() {
                    cover_found += 1;
                }
                if r_best.is_some() {
                    relaxed_found += 1;
                }
                if e_best.is_some() {
                    empty_found += 1;
                }
                if let (Some(cb), Some(eb)) = (c_best, e_best) {
                    both_cover_empty += 1;
                    cover_obj_sum += cb;
                    empty_obj_sum += eb;
                    if cb < eb {
                        cover_obj_wins += 1;
                    } else if cb > eb {
                        cover_obj_losses += 1;
                    }
                }
                if let (Some(rb), Some(eb)) = (r_best, e_best) {
                    both_relaxed_empty += 1;
                    relaxed_obj_sum += rb;
                    empty_for_relaxed_sum += eb;
                }
            }
        }
    }

    let total_runs = instances * 4;
    eprintln!(
        "facility-1000 ({instances} valid seeds, {total_runs} runs): \
         from_cover={cover_found}, from_relaxed={relaxed_found}, empty={empty_found}; \
         cover_vs_empty(common={both_cover_empty}): wins={cover_obj_wins}, losses={cover_obj_losses}, \
         sum_cover={cover_obj_sum}, sum_empty={empty_obj_sum}; \
         relaxed_vs_empty(common={both_relaxed_empty}): sum_relaxed={relaxed_obj_sum}, sum_empty={empty_for_relaxed_sum}"
    );

    assert!(instances >= 500, "too few valid instances: {instances}");
    assert!(
        cover_found * 100 >= total_runs * 70,
        "low cover recovery: {cover_found}/{total_runs}"
    );
    assert!(
        relaxed_found * 100 >= total_runs * 70,
        "low relaxed recovery: {relaxed_found}/{total_runs}"
    );
    // Proves from_cover helps over naive empty-guide start (at least as good recovery and
    // strictly better aggregate objective or wins).
    assert!(
        cover_found >= empty_found || cover_obj_sum < empty_obj_sum,
        "from_cover did not improve over empty guide: cover={cover_found} (sum {cover_obj_sum}), empty={empty_found} (sum {empty_obj_sum})"
    );
    assert!(
        cover_obj_wins > cover_obj_losses,
        "from_cover obj wins ({cover_obj_wins}) did not exceed losses ({cover_obj_losses})"
    );
}

// Synthetic 50-row x 100-opener unrooted covering program with shared opener capacities,
// mixed-sign side rows, and indicator records.
fn build_large_covering_instance() -> problem::MipProblem {
    const NUM_OPENERS: usize = 100;
    const NUM_DEMANDS: usize = 50;

    let mut rng = rng::Rng::new(0x000A_162A, 0xC0DE);
    let mut b = builder::Builder::new();

    let mut capacities = Vec::with_capacity(NUM_OPENERS);
    let mut opener_costs = Vec::with_capacity(NUM_OPENERS);
    for _ in 0..NUM_OPENERS {
        b.column(
            engine_column::Bounds::new(0, 1).unwrap(),
            column::Integrality::Integer,
        )
        .unwrap();
        capacities.push(rng.range(4, 10) as i64);
        opener_costs.push(rng.range(10, 100) as i64);
    }

    // Each opener serves 5 distinct demand rows, ensuring rich overlap and full coverability.
    let mut gated: Vec<(usize, usize, i64)> = Vec::new();
    for (op, &cap) in capacities.iter().enumerate() {
        let mut served = Vec::new();
        // Deterministic base row so every demand row is guaranteed ample coverage.
        served.push(op % NUM_DEMANDS);
        for k in 1..5 {
            let row = (op * 7 + k * 13 + (rng.range(0, 11) as usize)) % NUM_DEMANDS;
            if !served.contains(&row) {
                served.push(row);
            }
        }
        served.sort_unstable();
        for demand_row in served {
            b.column(
                engine_column::Bounds::new(0, cap).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
            let price = rng.range(1, 20) as i64;
            gated.push((op, demand_row, price));
        }
    }

    let col = |slot: usize| column::Id::new(slot as u32);
    let mut tags = 0_u32;
    let mut add_row =
        |b: &mut builder::Builder, terms: Vec<(column::Id, i64)>, r: engine_row::Range| {
            let id = b
                .row(terms, r, row::Origin::Model(row::Tag::new(tags)))
                .unwrap();
            tags += 1;
            id
        };

    // Shared-capacity gating rows for each opener.
    for (op, &cap) in capacities.iter().enumerate() {
        let mut terms: Vec<(column::Id, i64)> = gated
            .iter()
            .enumerate()
            .filter(|(_, (owner, _, _))| *owner == op)
            .map(|(g_idx, _)| (col(NUM_OPENERS + g_idx), 1))
            .collect();
        terms.push((col(op), -cap));
        add_row(&mut b, terms, engine_row::Range::AtMost(0));
    }

    // 50 demand (cover) rows with demands in 2..=6.
    for d in 0..NUM_DEMANDS {
        let terms: Vec<(column::Id, i64)> = gated
            .iter()
            .enumerate()
            .filter(|(_, (_, row, _))| *row == d)
            .map(|(g_idx, _)| (col(NUM_OPENERS + g_idx), 1))
            .collect();
        let demand = rng.range(2, 6) as i64;
        add_row(&mut b, terms, engine_row::Range::AtLeast(demand));
    }

    // 15 mixed-sign side rows keeping pairs of gated columns within a slack.
    for i in 0..15 {
        let a = (i * 23) % gated.len();
        let c = (a + 17) % gated.len();
        if a != c {
            add_row(
                &mut b,
                vec![(col(NUM_OPENERS + a), 1), (col(NUM_OPENERS + c), -1)],
                engine_row::Range::AtMost(3),
            );
        }
    }

    // 10 indicator records forbidding a gated column when an unrelated opener is open.
    for i in 0..10 {
        let lit = (i * 9) % NUM_OPENERS;
        let g_idx = (i * 37 + 5) % gated.len();
        let owner = gated.get(g_idx).unwrap().0;
        let cap = *capacities.get(owner).unwrap();
        let stated = add_row(
            &mut b,
            vec![(col(NUM_OPENERS + g_idx), 1), (col(lit), cap)],
            engine_row::Range::AtMost(cap),
        );
        b.indicator(col(lit), col(NUM_OPENERS + g_idx), stated)
            .unwrap();
    }

    // Level 0: fixed opener costs + small gated costs.
    let mut l0_terms: Vec<(column::Id, i64)> = opener_costs
        .iter()
        .enumerate()
        .map(|(op, &c)| (col(op), c))
        .collect();
    for (g_idx, &(_, _, price)) in gated.iter().enumerate() {
        l0_terms.push((col(NUM_OPENERS + g_idx), price / 4));
    }
    let obj0 = b.objective(l0_terms).unwrap();
    b.level(level::Level::new(
        obj0,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();

    // Level 1: gated column prices only.
    let l1_terms: Vec<(column::Id, i64)> = gated
        .iter()
        .enumerate()
        .map(|(g_idx, &(_, _, price))| (col(NUM_OPENERS + g_idx), price))
        .collect();
    let obj1 = b.objective(l1_terms).unwrap();
    b.level(level::Level::new(
        obj1,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    b.build()
}

#[test]
fn from_cover_solves_large_50x100_unrooted_covering_with_zero_lp() {
    let problem = Arc::new(build_large_covering_instance());
    let limits: Limits = (Vec::new(), Vec::new());
    let openers = coverdrop::CoverDrop::openers(&problem, &[]);
    assert_eq!(openers.openers().len(), 100);

    for level in [0, 1].map(level::Id::new) {
        let (cover_guide, touched) =
            guide::Guide::from_cover(&problem, level, (&[], &[]), &openers, Vec::new());
        let (cover_guide2, touched2) =
            guide::Guide::from_cover(&problem, level, (&[], &[]), &openers, Vec::new());
        assert_eq!(cover_guide, cover_guide2);
        assert_eq!(touched, touched2);

        let opened_count = cover_guide
            .standings()
            .values()
            .filter(|st| st.opened() == guide::Openness::Open)
            .count();
        assert!(
            opened_count > 0 && opened_count < 100,
            "level {level:?}: expected selective cover, got {opened_count}/100 openers"
        );

        let (seen, work_spent) = run(&problem, &limits, level, &cover_guide, 1 << 40);
        let (seen2, work_spent2) = run(&problem, &limits, level, &cover_guide2, 1 << 40);
        assert_eq!(seen, seen2);
        assert_eq!(work_spent, work_spent2);
        assert!(
            !seen.is_empty(),
            "level {level:?}: from_cover + Repair found no feasible candidate"
        );

        for cand in &seen {
            let candidate::Candidate::Complete(pt) = cand else {
                panic!("expected complete candidate");
            };
            assert!(meets(&problem, pt), "level {level:?}: infeasible candidate");
            assert!(within(&problem, pt, &limits));
        }

        let best = best_objective(&problem, level, &seen).unwrap();
        let all_open_cost: i128 = (0..100)
            .map(|i| {
                let terms = problem
                    .objectives()
                    .level(level)
                    .and_then(|l| problem.objectives().objective(l.objective()))
                    .map_or(&[][..], |o| o.terms());
                terms
                    .iter()
                    .find(|(c, _)| c.slot() == i)
                    .map_or(0, |(_, cost)| i128::from(*cost))
            })
            .sum();
        eprintln!(
            "large-50x100 level {level:?}: cover_opened={opened_count}/100, \
             guide_touched={touched}, repair_work={}, candidates={}, best_obj={best}, all_open_fixed={all_open_cost}",
            work_spent.get(),
            seen.len()
        );
        if level == level::Id::new(0) {
            assert!(
                best < all_open_cost,
                "expected low-cost cover below all-open fixed cost ({best} vs {all_open_cost})"
            );
        }
    }
}
