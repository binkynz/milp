// The core solve on small integer programs with the shadow on and off: it decides and spends
// exactly as without it; every proof it reads where a node's or a probed child's LP closed gives
// a row that node's boxes miss; and every such row holds where its validity says, as trying
// every point of the boxes finds, on one level and on two whose levels open capped.

mod capping;
mod cutoff;
mod domain;
mod emptied;
mod instance;
mod oracle;
mod ranking;
mod run;
mod stepped;
mod tiered;
mod watch;

use milp_core::cut::families;
use milp_core::model::level;
use milp_core::space::{point, record};
use milp_core::testing::rng;
use milp_search::tree::settings;

const SEEDS: u64 = 400;
const TIERED: u64 = 3_000;

// A row written as the shadow writes it, `slot:coefficient,...|side`.
fn parsed(row: &str) -> (Vec<(usize, i128)>, i128) {
    let (terms, beta) = row.split_once('|').unwrap();
    let terms = terms
        .split(',')
        .filter(|term| !term.is_empty())
        .map(|term| {
            let (slot, g) = term.split_once(':').unwrap();
            (slot.parse().unwrap(), g.parse().unwrap())
        })
        .collect();

    (terms, beta.parse().unwrap())
}

fn meets(row: &(Vec<(usize, i128)>, i128), point: &point::Point) -> bool {
    let activity: i128 = row
        .0
        .iter()
        .map(|(slot, g)| g * i128::from(*point.values().get(*slot).unwrap()))
        .sum();

    activity >= row.1
}

// The shadow reads only: with it on, the events, the answer, the bound, every tally and the
// work are those of the same solve without it.
#[test]
fn the_shadow_changes_no_decision() {
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let off = run::Solved::run(&instance, settings::Shadowing::Off);
        let on = run::Solved::run(&instance, settings::Shadowing::On);

        assert_eq!(on.events, off.events, "seed {seed}: {instance:?}");
        assert_eq!(on.value, off.value, "seed {seed}");
        assert_eq!(on.bound, off.bound, "seed {seed}");
        assert_eq!(on.tally, off.tally, "seed {seed}");
        assert_eq!(on.spent, off.spent, "seed {seed}");
        assert!(off.proved.is_empty() && off.stored == 0, "seed {seed}");
    }
}

// Each LP that closed a node or a child gives one reading. Every row read off its proof is missed
// by that node's boxes; one that holds at every level holds at every point that meets the rows,
// and one made with the cutoff holds at every such point no worse than the best, since the
// cutoff was an incumbent's value at the one level.
#[test]
fn every_learned_row_holds_where_its_validity_says() {
    let (mut proved, mut everywhere, mut cutoff) = (0, 0, 0);
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let best = oracle::Oracle::new(instance.clone()).best();
        let on = run::Solved::run(&instance, settings::Shadowing::On);
        let closed = on
            .events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    record::Event::Pruned(prune) if matches!(
                        prune.site,
                        record::Site::NodeInfeasible
                            | record::Site::NodeCutoff
                            | record::Site::StrongInfeasible
                            | record::Site::StrongCutoff
                    )
                )
            })
            .count();
        assert_eq!(on.proved.len(), closed, "seed {seed}: {:?}", on.proved);
        let feasible: Vec<point::Point> = instance
            .points()
            .into_iter()
            .filter(|point| instance.meets(point))
            .collect();

        for reading in &on.proved {
            assert_ne!(reading.state, "unproved", "seed {seed}: {reading:?}");
            if reading.state != "proved" {
                continue;
            }
            proved += 1;
            assert!(reading.clause >= 0, "seed {seed}: {reading:?}");
            assert!(
                reading.clause as u64 <= reading.support,
                "seed {seed}: {reading:?}"
            );
            let row = parsed(&reading.row);
            assert_eq!(
                row.0.len() as u64,
                reading.support,
                "seed {seed}: {reading:?}"
            );
            let holds = |point: &point::Point| meets(&row, point);
            match reading.class.as_str() {
                "all" => {
                    everywhere += 1;
                    assert!(feasible.iter().all(holds), "seed {seed}: {reading:?}");
                }
                "level" => {
                    cutoff += 1;
                    assert!(
                        feasible
                            .iter()
                            .filter(|point| Some(instance.value(point)) <= best)
                            .all(holds),
                        "seed {seed}: {reading:?}"
                    );
                }
                other => panic!("seed {seed}: class {other} on one global level"),
            }
        }
    }

    assert!(
        proved > 100 && everywhere > 0,
        "{proved} rows read: {everywhere} at every level, {cutoff} with the cutoff"
    );
}

// An LP stopped by a cutoff below its bound gives multipliers that, with the objective at or
// below the cutoff, make a row the boxes miss; and every sampled point anywhere, in or out of the
// boxes, that meets the rows and costs at most the cutoff meets the row, since the boxes play no
// part in it.
#[test]
fn a_cutoff_proof_makes_a_row_every_cheaper_point_meets() {
    let (mut proofs, mut sampled) = (0, 0);
    for seed in 0..SEEDS {
        let drawn = cutoff::Cutoff::draw(seed);
        let Some(bound) = drawn.bound() else {
            continue;
        };
        let cutoff = i64::try_from(bound).unwrap() - 8;
        let Some((terms, beta, margin)) = drawn.proof(cutoff) else {
            continue;
        };
        proofs += 1;
        assert!(
            margin > 0,
            "seed {seed}: {terms:?} >= {beta}, margin {margin}"
        );

        let mut rng = rng::Rng::new(seed, 0x0C07);
        let mut met = 0;
        for _ in 0..20_000 {
            let point: Vec<i64> = (0..cutoff::Cutoff::COLUMNS)
                .map(|_| rng.range(0, 8) as i64 - 3)
                .collect();
            if !drawn.within(&point, cutoff) {
                continue;
            }
            met += 1;
            let activity: i128 = terms
                .iter()
                .map(|(slot, g)| g * i128::from(*point.get(*slot).unwrap()))
                .sum();
            assert!(
                activity >= beta,
                "seed {seed}: {point:?}, {terms:?} >= {beta}"
            );
        }
        sampled += met;
    }

    assert!(
        proofs > 20,
        "{proofs} cutoff proofs, {sampled} points sampled"
    );
}

// Both levels of a two-level instance open under an incumbent, so each runs with its level row
// capped below its start: the first at the worst point's value, the second at the first level's
// best point's value there. Every row read off a closing, or off a line that emptied
// propagation and that the visit's starting boxes violate, holds where its class says, as trying
// every point finds: one that holds at every level at every point that meets the rows and the
// limits held before its level, with no cap; one of the running level at every such point no
// worse there than the best. Some rows of an infeasible closing, and some lines, need the cap and
// are classed with the level. Two-level runs are cheap, and a line that the cap alone empties is
// rare, so they draw more seeds.
#[test]
fn a_row_read_under_a_capped_level_row_holds_where_its_validity_says() {
    let (mut everywhere, mut running, mut proofs, mut lines) = (0, 0, 0, 0);
    for cuts in [families::Mode::Off, families::Mode::On] {
        for seed in 0..TIERED {
            let Some(tiered) = tiered::Tiered::draw(seed) else {
                continue;
            };
            let run = stepped::Stepped::run(&tiered, cuts);
            let Some(held) = run.held else {
                continue;
            };
            let first = level::Id::new(0);
            let met: Vec<point::Point> = tiered
                .points()
                .into_iter()
                .filter(|point| tiered.meets(point))
                .collect();
            let readings = run
                .proved
                .iter()
                .inspect(|reading| assert_ne!(reading.state, "unproved", "seed {seed}"))
                .filter(|reading| reading.state == "proved")
                .map(|reading| {
                    (
                        &reading.site,
                        &reading.class,
                        &reading.position,
                        &reading.row,
                    )
                })
                .chain(
                    run.emptied
                        .iter()
                        .filter(|line| line.violated == 1)
                        .map(|line| (&line.kind, &line.class, &line.position, &line.row)),
                );

            for (site, class, position, row) in readings {
                let (at, kept): (level::Id, Vec<&point::Point>) = match position.as_str() {
                    "earlier" => (first, met.iter().collect()),
                    _ => (
                        level::Id::new(1),
                        met.iter()
                            .filter(|point| tiered.value(first, point) <= held)
                            .collect(),
                    ),
                };
                let best = kept.iter().map(|point| tiered.value(at, point)).min();
                let row = parsed(row);
                let holds = |point: &&point::Point| meets(&row, point);
                let reading = format!("seed {seed}, {cuts:?}: {site} {class} {position} {row:?}");
                match class.as_str() {
                    "all" => {
                        everywhere += 1;
                        assert!(kept.iter().all(holds), "{reading}");
                    }
                    "level" => {
                        running += 1;
                        assert!(
                            kept.iter()
                                .filter(|point| Some(tiered.value(at, point)) <= best)
                                .all(holds),
                            "{reading}"
                        );
                        if !kept.iter().all(holds) {
                            match site.as_str() {
                                "node_infeasible" | "strong_infeasible" => proofs += 1,
                                "line" | "crossed" => lines += 1,
                                _ => {}
                            }
                        }
                    }
                    other => panic!("{reading}: class {other} on a global level"),
                }
            }
        }
    }

    assert!(
        everywhere > 0 && running > 0 && proofs > 0 && lines > 0,
        "{everywhere} rows at every level, {running} at the running level, of them {proofs} proofs \
         and {lines} emptying lines no cutoff made that need the cap"
    );
}
