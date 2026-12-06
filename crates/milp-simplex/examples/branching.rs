//! A small depth-first branch-and-bound over one engine: plunge with `mark` and `tighten`, re-solve
//! warm, prune on the exact bound and on infeasibility, and backtrack with `undo`.
//!
//! Pick items to cover a weight of at least 10 at the least cost; each item is taken or not.

use std::error::Error;
use std::sync::Arc;

use milp_simplex::engine::{self, settings};
use milp_simplex::model::builder;
use milp_simplex::{bound, column, outcome, row, solve, term};

const WEIGHTS: [i64; 5] = [4, 3, 5, 2, 6];
const COSTS: [i64; 5] = [7, 5, 9, 3, 10];
const NEED: i64 = 10;

struct Search {
    engine: engine::Engine,
    items: Vec<column::Id>,
    incumbent: Option<(i64, Vec<i64>)>,
    nodes: u32,
    pruned: u32,
}

impl Search {
    fn request(&self) -> solve::Request {
        // With integer costs, a node whose exact bound exceeds best - 1 holds nothing better.
        solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)))
            .with_cutoff(self.incumbent.as_ref().map(|(best, _)| best - 1))
    }

    fn explore(&mut self) -> Result<(), Box<dyn Error>> {
        self.nodes += 1;
        let request = self.request();
        let values: Vec<f64> = match self.engine.solve(request)? {
            outcome::Outcome::Optimal(view) => {
                let proven = view.safe()?.and_then(|safe| safe.value().ceil());
                let beaten = self.incumbent.as_ref().map(|(best, _)| i128::from(*best));
                if let (Some(proven), Some(best)) = (proven, beaten)
                    && proven >= best
                {
                    self.pruned += 1;
                    return Ok(());
                }
                self.items
                    .iter()
                    .map(|&item| view.value(item).unwrap_or(0.0))
                    .collect()
            }
            outcome::Outcome::Infeasible(_) | outcome::Outcome::Cutoff(_) => {
                self.pruned += 1;
                return Ok(());
            }
            outcome::Outcome::Unsolved(unsolved) => {
                return Err(format!("node left open: {:?}", unsolved.cause).into());
            }
            other => {
                return Err(format!("unexpected node outcome: {other:?}").into());
            }
        };

        let fractional = self
            .items
            .iter()
            .zip(&values)
            .find(|(_, value)| (*value - value.round()).abs() > 1e-6)
            .map(|(&item, _)| item);

        let Some(item) = fractional else {
            let picks: Vec<i64> = values.iter().map(|value| value.round() as i64).collect();
            let cost = picks
                .iter()
                .zip(COSTS)
                .map(|(pick, cost)| pick * cost)
                .sum();
            if self.incumbent.as_ref().is_none_or(|(best, _)| cost < *best) {
                self.incumbent = Some((cost, picks));
            }
            return Ok(());
        };

        for (bound, value) in [(bound::Side::Upper, 0), (bound::Side::Lower, 1)] {
            let mark = self.engine.mark();
            if self.engine.tighten(item, bound, value)? == bound::Tightened::Empty {
                self.pruned += 1;
            } else {
                self.explore()?;
            }
            self.engine.undo(mark)?;
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut builder = builder::Builder::new();
    let taken_or_not = column::Bounds::new(0, 1)?;
    let items = WEIGHTS
        .iter()
        .map(|_| builder.column(taken_or_not))
        .collect::<Result<Vec<_>, _>>()?;
    let weights = items.iter().copied().zip(WEIGHTS);
    builder.row(
        term::Terms::from_values(weights)?,
        row::Range::AtLeast(NEED),
    )?;
    let costs = items.iter().copied().zip(COSTS);
    let (builder, _cost) = builder.objective(term::Terms::from_values(costs)?)?;

    let engine = engine::Engine::new(Arc::new(builder.build()), settings::Settings::default());
    let mut search = Search {
        engine,
        items,
        incumbent: None,
        nodes: 0,
        pruned: 0,
    };
    search.explore()?;

    let (best, picks) = search.incumbent.ok_or("no cover found")?;
    println!("best cost {best}, picks {picks:?}");
    println!("{} nodes, {} pruned", search.nodes, search.pruned);
    let counters = search.engine.counters();
    println!("{} solves, {} pivots", counters.solves, counters.pivots);

    let enumerated = (0u32..1 << WEIGHTS.len())
        .filter_map(|set| {
            let taken = |index: usize| i64::from((set >> index) & 1);
            let weight: i64 = (0..WEIGHTS.len())
                .zip(WEIGHTS)
                .map(|(i, w)| taken(i) * w)
                .sum();
            let cost: i64 = (0..COSTS.len()).zip(COSTS).map(|(i, c)| taken(i) * c).sum();
            (weight >= NEED).then_some(cost)
        })
        .min();
    println!("best cost by enumerating every subset: {enumerated:?}");
    Ok(())
}
