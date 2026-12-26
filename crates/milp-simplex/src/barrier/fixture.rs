//! Linear programs with known optima for the interior-point tests.

use std::sync::Arc;
use std::thread;

use rand::{Rng as _, SeedableRng as _};

use milp_core::{clock, exec, index};

use super::coord::EqIdx;
use super::{board, form, graph, kkt, order, symbolic};
use crate::model::{self, builder, column, objective, row, term};

/// Lower and upper side of a column or row; `None` is open.
pub(crate) type Sides = (Option<i64>, Option<i64>);

// Finite stand-in for an open column side; the barrier must never lean on it.
const STAND_IN: i64 = 1_000_000;

/// A model, its objective, and the optimal value where one is known.
pub(crate) struct Program {
    pub(crate) model: model::Model,
    pub(crate) objective: objective::Id,
    pub(crate) optimum: i64,
}

pub(crate) fn clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
}

/// Orders `graph` to the end.
pub(super) fn order(graph: &graph::Graph, clock: &mut clock::DetClock) -> Vec<EqIdx> {
    let mut ordering = order::Ordering::new(graph, clock).unwrap();
    let progress = ordering.advance(|_| false, clock).unwrap();
    assert_eq!(progress, order::Progress::Done);

    ordering.order().unwrap()
}

/// The first `count` vertices as they are numbered.
pub(super) fn natural(count: u32) -> Vec<EqIdx> {
    EqIdx::all().take(count as usize).collect()
}

/// Analyses `graph` under `order` to the end.
pub(super) fn symbolic(
    graph: &graph::Graph,
    order: &[EqIdx],
    clock: &mut clock::DetClock,
) -> symbolic::Symbolic {
    let profile = symbolic::Profile::count(graph, order, clock).unwrap();

    profile.unwrap().fill(graph, clock).unwrap().unwrap()
}

/// Analyses and allocates the normal equations of `form` over the `kept` columns.
pub(super) fn solver(form: &form::Form, kept: &[bool], clock: &mut clock::DetClock) -> kkt::Solver {
    let mut draft = kkt::Draft::keeping(kept.to_vec());
    let kkt::Drafted::Counted(analysis) = draft.advance(form, u64::MAX, clock).unwrap() else {
        panic!("nothing stops the analysis");
    };

    analysis.solver(form, clock).unwrap().unwrap()
}

/// The values `order` names, in its order.
pub(super) fn picked<K: index::Key>(values: &[f64], order: &[K]) -> Vec<f64> {
    order
        .iter()
        .map(|at| *values.get(at.slot()).unwrap())
        .collect()
}

/// Builds `min cᵀx` over column boxes and row ranges given as sparse lines.
pub(crate) fn program(
    columns: &[Sides],
    rows: &[(Vec<(usize, i64)>, Sides)],
    cost: &[i64],
    optimum: i64,
) -> Program {
    let mut builder = builder::Builder::new();
    let role = |side: Option<i64>| match side {
        Some(_) => column::SideRole::Owned,
        None => column::SideRole::Steering,
    };
    let ids: Vec<column::Id> = columns
        .iter()
        .map(|&(lower, upper)| {
            let bounds =
                column::Bounds::new(lower.unwrap_or(-STAND_IN), upper.unwrap_or(STAND_IN)).unwrap();
            builder
                .steered(bounds, column::Steering::of(role(lower), role(upper)))
                .unwrap()
        })
        .collect();
    let terms = |line: &[(usize, i64)]| {
        term::Terms::from_values(
            line.iter()
                .map(|&(column, value)| (*ids.get(column).unwrap(), value)),
        )
        .unwrap()
    };
    for (line, sides) in rows {
        let range = match *sides {
            (Some(lower), Some(upper)) if lower == upper => row::Range::Equal(lower),
            (Some(lower), Some(upper)) => row::Range::between(lower, upper).unwrap(),
            (Some(lower), None) => row::Range::AtLeast(lower),
            (None, Some(upper)) => row::Range::AtMost(upper),
            (None, None) => panic!("a row needs a side"),
        };
        builder.row(terms(line), range).unwrap();
    }
    let cost: Vec<(usize, i64)> = cost
        .iter()
        .copied()
        .enumerate()
        .filter(|c| c.1 != 0)
        .collect();
    let (builder, objective) = builder.objective(terms(&cost)).unwrap();

    Program {
        model: builder.build(),
        objective,
        optimum,
    }
}

/// Random sparse program built around a complementary primal-dual pair, so its optimum is exact.
///
/// Columns cycle through nonnegative, upper-only, boxed, free and fixed ones, and rows through
/// equalities, both one-sided kinds and two-sided ranges.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Planted {
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    /// Extra columns with an entry in every row.
    pub(crate) dense: usize,
    pub(crate) seed: u64,
}

impl Planted {
    pub(crate) fn program(self) -> Program {
        self.covering(2, |_| None, |rng, _| rng.gen_range(0..self.rows))
    }

    /// The same kind of program with each column inside `width` neighbouring rows, so that its
    /// normal equations hardly fill.
    pub(crate) fn banded(self, width: usize) -> Program {
        self.braided(width, 2)
    }

    /// Like [`Planted::banded`] with up to `further` rows per column besides its own.
    pub(crate) fn braided(self, width: usize, further: usize) -> Program {
        self.covering(
            further,
            |_| None,
            |rng, column| (column + rng.gen_range(0..width)) % self.rows,
        )
    }

    /// Like [`Planted::banded`] with both sides on every column, so that any multipliers with the
    /// signs of the rows prove a bound.
    pub(crate) fn boxed(self, width: usize) -> Program {
        self.covering(
            2,
            |_| Some(20),
            |rng, column| (column + rng.gen_range(0..width)) % self.rows,
        )
    }

    /// Like [`Planted::boxed`], except that every fifteenth column has a lower side alone.
    pub(crate) fn mostly_boxed(self, width: usize) -> Program {
        let reach = |column| (column % 15 != 0).then_some(20);
        self.covering(2, reach, |rng, column| {
            (column + rng.gen_range(0..width)) % self.rows
        })
    }

    // `cover` picks the `further` rows of a column, and `reach` is how far from its
    // planted value an open side of it is closed, if at all.
    fn covering(
        self,
        further: usize,
        reach: impl Fn(usize) -> Option<i64>,
        cover: impl Fn(&mut rand_chacha::ChaCha8Rng, usize) -> usize,
    ) -> Program {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(self.seed);
        let mut lines: Vec<Vec<(usize, i64)>> = vec![Vec::new(); self.rows];
        let mut sides = Vec::new();
        let mut value = Vec::new();
        let mut cost = Vec::new();

        for column in 0..self.columns + self.dense {
            let covered: Vec<usize> = if column < self.columns {
                let mut covered: Vec<usize> = vec![column % self.rows];
                covered.extend((0..further).map(|_| cover(&mut rng, column)));
                covered.sort_unstable();
                covered.dedup();
                covered
            } else {
                (0..self.rows).collect()
            };
            for row in covered {
                let size = rng.gen_range(1..=5);
                lines
                    .get_mut(row)
                    .unwrap()
                    .push((column, if rng.gen_bool(0.5) { size } else { -size }));
            }
            let at = rng.gen_range(-20..=20);
            let lean = rng.gen_range(1..=9);
            let tight = rng.gen_bool(0.5);
            let (side, reduced) = match (column % 5, tight) {
                (0, true) => ((Some(at), None), lean),
                (0, false) => ((Some(at - lean), None), 0),
                (1, true) => ((None, Some(at)), -lean),
                (1, false) => ((None, Some(at + lean)), 0),
                (2, true) => ((Some(at), Some(at + 7)), lean),
                (2, false) => ((Some(at - 3), Some(at)), -lean),
                (3, _) => ((None, None), 0),
                _ => ((Some(at), Some(at)), lean - 5),
            };
            let reach = reach(column);
            sides.push((
                side.0.or(reach.map(|reach| at - reach)),
                side.1.or(reach.map(|reach| at + reach)),
            ));
            value.push(at);
            cost.push(reduced);
        }

        let mut rows = Vec::new();
        for (row, line) in lines.into_iter().enumerate() {
            let activity: i64 = line
                .iter()
                .map(|&(column, entry)| entry * value.get(column).unwrap())
                .sum();
            let lean = rng.gen_range(1..=9);
            let (side, dual) = match (row % 4, rng.gen_bool(0.7)) {
                (0, _) => ((Some(activity), Some(activity)), lean - 5),
                (1, true) => ((Some(activity), None), lean),
                (1, false) => ((Some(activity - lean), None), 0),
                (2, true) => ((None, Some(activity)), -lean),
                (2, false) => ((None, Some(activity + lean)), 0),
                (_, true) => ((Some(activity), Some(activity + 11)), lean),
                (_, false) => ((Some(activity - 11), Some(activity)), -lean),
            };
            for &(column, entry) in &line {
                *cost.get_mut(column).unwrap() += dual * entry;
            }
            rows.push((line, side));
        }
        let optimum = cost.iter().zip(&value).map(|(cost, at)| cost * at).sum();

        program(&sides, &rows, &cost, optimum)
    }
}

/// Balanced transportation program whose unit costs all tie, so every vertex is degenerate.
pub(crate) fn transport(plants: usize, markets: usize, demand: i64) -> Program {
    let supply = |plant: usize| {
        (0..markets)
            .map(|market| (plant * markets + market, 1))
            .collect::<Vec<(usize, i64)>>()
    };
    let mut rows: Vec<(Vec<(usize, i64)>, Sides)> = (0..plants)
        .map(|plant| (supply(plant), (None, Some(markets as i64))))
        .collect();
    rows.extend((0..markets).map(|market| {
        let line = (0..plants)
            .map(|plant| (plant * markets + market, 1))
            .collect();
        (line, (Some(demand), Some(demand)))
    }));
    let count = plants * markets;

    program(
        &vec![(Some(0), None); count],
        &rows,
        &vec![3; count],
        3 * demand * markets as i64,
    )
}

/// A chain of balance rows; `closed` bounds the flow it carries, otherwise the cost falls forever.
pub(crate) fn chain(length: usize, closed: bool) -> Program {
    let mut columns: Vec<Sides> = vec![(Some(0), None); length];
    let mut optimum = 0;
    if closed {
        *columns.last_mut().unwrap() = (Some(0), Some(5));
        optimum = -5;
    }
    let rows: Vec<(Vec<(usize, i64)>, Sides)> = (1..length)
        .map(|at| (vec![(at - 1, 1), (at, -1)], (Some(0), Some(0))))
        .collect();
    let mut cost = vec![0; length];
    *cost.first_mut().unwrap() = -1;

    program(&columns, &rows, &cost, optimum)
}

/// Runs `lead` beside `count` workers that wait at its board, one of them since before it starts.
/// Also counts those that panicked.
pub(crate) fn beside<T>(count: usize, lead: impl FnOnce(&Arc<board::Board>) -> T) -> (T, usize) {
    let board = Arc::new(board::Board::default());
    let hands = board::Hands::Waiting(Arc::clone(&board), exec::WorkerCount::ONE);
    board.open();
    thread::scope(|scope| {
        let helpers: Vec<_> = (0..count).map(|_| scope.spawn(|| board.help())).collect();
        let result = {
            let _closing = board.closing();
            while count > 0 && !hands.any() {
                thread::yield_now();
            }
            lead(&board)
        };
        let panicked = helpers.into_iter().filter_map(|one| one.join().err());

        (result, panicked.count())
    })
}
