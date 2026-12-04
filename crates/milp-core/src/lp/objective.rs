//! Level objectives, exact bound grid rounding, cutoff computation, and integrality checks.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
//! - I. Heller, C. B. Tompkins (1956). An extension of a theorem of Dantzig's. In H. W. Kuhn, A. W. Tucker (eds.), Linear Inequalities and Related Systems, Annals of Mathematics Studies 38, 247-254. Princeton University Press.

use std::cmp;
use std::collections::{BTreeMap, BTreeSet};

use milp_simplex::{bound, exact, objective as engine_objective, row};

use crate::model::{column, ids, level, problem, value};

/// Lowered objective metadata for one lexicographic level in the node LP.
///
/// Associates the level identifier, engine objective handle, constant offset, optional grid step,
/// optional level holding row, level position, and grid certification status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Objective {
    level: level::Id,
    id: engine_objective::Id,
    offset: i128,
    grid: Option<i128>,
    row: Option<row::Id>,
    position: level::Position,
    certified: Certified,
}

impl Objective {
    // The finest grid, 2^-FINEST, a bound off every exact value is floored onto.
    const FINEST: u32 = 126;

    /// Lowers a problem level into a node LP [`Objective`] using `ids`.
    ///
    /// Returns `None` if the level's objective or holding row is missing from `ids`.
    pub fn new(
        level: level::Id,
        listed: &level::Level,
        ids: &ids::EngineIds,
        certified: Certified,
    ) -> Option<Objective> {
        Some(Objective {
            level,
            id: ids.objective(listed.objective())?,
            offset: listed.offset(),
            grid: listed.grid(),
            row: match listed.row() {
                Some(row) => Some(ids.row(row)?),
                None => None,
            },
            position: listed.position(),
            certified,
        })
    }

    /// Returns the lexicographic level identifier.
    pub fn level(&self) -> level::Id {
        self.level
    }

    /// Returns the underlying LP engine objective identifier.
    pub fn id(&self) -> engine_objective::Id {
        self.id
    }

    /// Returns the constant offset added to the engine objective value.
    pub fn offset(&self) -> i128 {
        self.offset
    }

    /// Returns whether this level is earlier or last in the lexicographic hierarchy.
    pub fn position(&self) -> level::Position {
        self.position
    }

    /// Returns the engine row that holds this level's value for subsequent levels, if any.
    pub fn held_row(&self) -> Option<row::Id> {
        self.row
    }

    /// Returns the objective grid step (clamped to at least `1`), if declared.
    pub fn grid(&self) -> Option<i128> {
        self.grid.map(|grid| grid.max(1))
    }

    /// Returns whether the level's grid was certified at formulation build time.
    pub fn certified(&self) -> Certified {
        self.certified
    }

    /// Converts an engine exact dual bound `safe` into a proven [`value::Value`] on this level,
    /// rounding up to the level's grid when declared or flooring onto a valid `2^-k` bound if
    /// the exact fraction overflows `i128`.
    pub fn bound(&self, safe: &bound::Safe) -> Option<value::Value> {
        let exact = safe.value();
        let Some(grid) = self.grid() else {
            return Objective::exactly(&exact)
                .and_then(|bound| bound.checked_add(value::Value::from(self.offset)))
                .or_else(|| {
                    (0..=Objective::FINEST).rev().find_map(|shift| {
                        let floor = exact.negated()?.ceil_scaled(shift)?.checked_neg()?;
                        value::Value::ratio(floor, 1_i128 << shift)?
                            .checked_add(value::Value::from(self.offset))
                    })
                });
        };
        let raised = exact.ceil()?.checked_add(self.offset)?;

        Some(value::Value::from(
            raised.div_euclid(grid) * grid + i128::from(raised.rem_euclid(grid) != 0) * grid,
        ))
    }

    /// Computes an engine primal-cutoff value for an incumbent of `value` at `position`.
    ///
    /// Returns `None` if the cutoff does not fit `i64` or if a gridded level receives a
    /// non-integral value.
    pub fn cutoff(&self, value: value::Value, position: level::Position) -> Option<i64> {
        let Some(grid) = self.grid() else {
            let less = value.checked_sub(value::Value::from(self.offset))?;
            let cutoff = match position {
                level::Position::Earlier => less.ceil(),
                level::Position::Last => less.floor().checked_add(1)?,
            };

            return i64::try_from(cutoff).ok();
        };
        let value = value.integral()?;
        let margin = match position {
            level::Position::Last => 0,
            level::Position::Earlier => grid,
        };

        let adjusted = value.checked_sub(margin)?.checked_sub(self.offset)?;

        i64::try_from(adjusted).ok()
    }

    // The same objective over an engine rebuilt with its rows renumbered; None if its held row
    // went.
    pub(crate) fn renumbered(&self, renumbering: &row::Renumbering) -> Option<Objective> {
        Some(Objective {
            row: match self.row {
                Some(row) => Some(renumbering.get(row)?),
                None => None,
            },
            ..self.clone()
        })
    }

    // The engine's exact value as an exact value, where its numerator and its denominator, the
    // power of two times the odd part, fit `i128`.
    fn exactly(exact: &exact::Value) -> Option<value::Value> {
        let [low, high, rest @ ..] = exact.magnitude();
        let [odd_low, odd_high, odd_rest @ ..] = exact.denominator();
        if rest.iter().chain(&odd_rest).any(|limb| *limb != 0) {
            return None;
        }
        let magnitude = i128::try_from((u128::from(high) << 64) | u128::from(low)).ok()?;
        let numerator = match exact.sign() {
            cmp::Ordering::Less => -magnitude,
            cmp::Ordering::Equal | cmp::Ordering::Greater => magnitude,
        };
        let odd = i128::try_from((u128::from(odd_high) << 64) | u128::from(odd_low)).ok()?;
        let power = 1_i128.checked_shl(u32::from(exact.exponent()))?;
        if power < 1 {
            return None;
        }

        value::Value::ratio(numerator, odd.checked_mul(power)?)
    }
}

/// Whether a level's declared grid was certified to hold at every optimal completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Certified {
    /// Grid certified by [`Check`].
    Yes,
    /// Grid not certified (or absent).
    No,
}

/// Structural grid certification checker over a [`problem::MipProblem`].
///
/// Certifies a level's grid when it divides all costs and the offset and every connected
/// component of costed continuous columns satisfies the Heller-Tompkins total unimodularity
/// condition.
#[derive(Clone, Copy, Debug)]
pub struct Check<'a> {
    problem: &'a problem::MipProblem,
}

impl<'a> Check<'a> {
    /// Creates a grid checker over `problem`.
    pub fn new(problem: &'a problem::MipProblem) -> Check<'a> {
        Check { problem }
    }

    /// Returns whether `level`'s declared grid is certified.
    pub fn certified(&self, level: &level::Level) -> Certified {
        match self.holds(level) {
            Some(true) => Certified::Yes,
            Some(false) | None => Certified::No,
        }
    }

    fn holds(&self, level: &level::Level) -> Option<bool> {
        let Some(grid) = level.grid().map(|grid| grid.max(1)) else {
            return Some(false);
        };
        let terms = self
            .problem
            .objectives()
            .objective(level.objective())?
            .terms();
        if level.offset() % grid != 0 || terms.iter().any(|(_, cost)| i128::from(*cost) % grid != 0)
        {
            return Some(false);
        }
        let continuous = |id: column::Id| {
            self.problem
                .columns()
                .get(id)
                .is_some_and(|listed| listed.integrality() == column::Integrality::Continuous)
        };
        let costed: Vec<column::Id> = terms
            .iter()
            .filter(|(id, cost)| *cost != 0 && continuous(*id))
            .map(|(id, _)| *id)
            .collect();
        if costed.is_empty() {
            return Some(true);
        }
        // Each row's terms on continuous columns, and the rows each continuous column is in.
        let lines: Vec<Vec<(column::Id, i64)>> = self
            .problem
            .rows()
            .iter()
            .map(|(_, listed)| {
                listed
                    .terms()
                    .iter()
                    .copied()
                    .filter(|(id, value)| *value != 0 && continuous(*id))
                    .collect()
            })
            .collect();
        let mut within: BTreeMap<column::Id, Vec<usize>> = BTreeMap::new();
        for (place, line) in lines.iter().enumerate() {
            for (id, _) in line {
                within.entry(*id).or_default().push(place);
            }
        }

        let mut seen: BTreeSet<column::Id> = BTreeSet::new();
        for start in costed {
            if seen.contains(&start) {
                continue;
            }
            let (columns, rows) = Check::component(start, &lines, &within, &mut seen);
            if !Check::unimodular(&columns, &rows, &lines, &within)? {
                return Some(false);
            }
        }

        Some(true)
    }

    // The continuous columns reached from `start` through shared rows, and those rows.
    fn component(
        start: column::Id,
        lines: &[Vec<(column::Id, i64)>],
        within: &BTreeMap<column::Id, Vec<usize>>,
        seen: &mut BTreeSet<column::Id>,
    ) -> (Vec<column::Id>, BTreeSet<usize>) {
        let mut columns = vec![start];
        let mut rows: BTreeSet<usize> = BTreeSet::new();
        seen.insert(start);
        let mut next = 0;
        while let Some(id) = columns.get(next).copied() {
            next += 1;
            for place in within.get(&id).into_iter().flatten() {
                if !rows.insert(*place) {
                    continue;
                }
                for (other, _) in lines.get(*place).into_iter().flatten() {
                    if seen.insert(*other) {
                        columns.push(*other);
                    }
                }
            }
        }

        (columns, rows)
    }

    // Whether a group's matrix has ±1 entries and either split.
    fn unimodular(
        columns: &[column::Id],
        rows: &BTreeSet<usize>,
        lines: &[Vec<(column::Id, i64)>],
        within: &BTreeMap<column::Id, Vec<usize>>,
    ) -> Option<bool> {
        let unit = rows.iter().all(|place| {
            lines
                .get(*place)
                .into_iter()
                .flatten()
                .all(|(_, value)| value.abs() == 1)
        });
        if !unit {
            return Some(false);
        }
        // By columns: each column's entries, as pairs of rows to split.
        let by_columns: Option<Vec<(usize, usize, bool)>> = columns
            .iter()
            .filter_map(|id| {
                let entries: Vec<(usize, i64)> = within
                    .get(id)
                    .into_iter()
                    .flatten()
                    .filter_map(|place| {
                        let value = lines.get(*place)?.iter().find(|(other, _)| other == id)?.1;

                        Some((*place, value))
                    })
                    .collect();
                match entries.as_slice() {
                    [] | [_] => None,
                    [(first, a), (second, b)] => Some(Some((*first, *second, a == b))),
                    _ => Some(None),
                }
            })
            .collect();
        if let Some(pairs) = by_columns
            && Check::split(&pairs)
        {
            return Some(true);
        }
        // By rows: each row's two entries, as pairs of columns to split.
        let slots: BTreeMap<column::Id, usize> = columns
            .iter()
            .enumerate()
            .map(|(slot, id)| (*id, slot))
            .collect();
        let by_rows: Option<Vec<(usize, usize, bool)>> = rows
            .iter()
            .filter_map(|place| match lines.get(*place)?.as_slice() {
                [] | [_] => None,
                [(first, a), (second, b)] => Some(
                    slots
                        .get(first)
                        .zip(slots.get(second))
                        .map(|(first, second)| (*first, *second, a == b)),
                ),
                _ => Some(None),
            })
            .collect();

        Some(by_rows.is_some_and(|pairs| Check::split(&pairs)))
    }

    // Whether the items can be put in two parts so that each pair marked alike lies in different
    // parts and each other pair in one: a two-colouring with parity.
    fn split(pairs: &[(usize, usize, bool)]) -> bool {
        let mut edges: BTreeMap<usize, Vec<(usize, bool)>> = BTreeMap::new();
        for (first, second, apart) in pairs {
            edges.entry(*first).or_default().push((*second, *apart));
            edges.entry(*second).or_default().push((*first, *apart));
        }
        let mut colour: BTreeMap<usize, bool> = BTreeMap::new();
        for start in edges.keys() {
            if colour.contains_key(start) {
                continue;
            }
            colour.insert(*start, false);
            let mut stack = vec![*start];
            while let Some(item) = stack.pop() {
                let own = colour.get(&item).copied().unwrap_or(false);
                for (other, apart) in edges.get(&item).into_iter().flatten() {
                    let wanted = own ^ *apart;
                    match colour.get(other) {
                        Some(found) if *found != wanted => return false,
                        Some(_) => {}
                        None => {
                            colour.insert(*other, wanted);
                            stack.push(*other);
                        }
                    }
                }
            }
        }

        true
    }
}

/// Checks whether a level's declared grid holds purely from integer columns.
///
/// Distinct from [`Check`], which also certifies grids over totally unimodular continuous
/// completions.
#[derive(Clone, Copy, Debug)]
pub struct Integral<'a> {
    problem: &'a problem::MipProblem,
}

impl<'a> Integral<'a> {
    /// Creates a pure-integer objective grid checker over `problem`.
    pub fn new(problem: &'a problem::MipProblem) -> Integral<'a> {
        Integral { problem }
    }

    /// Returns whether `level` declares a positive grid that divides its offset and every nonzero
    /// cost, with every nonzero-cost column integral.
    pub fn holds(&self, level: &level::Level) -> bool {
        let Some(grid) = level.grid().filter(|grid| *grid > 0) else {
            return false;
        };
        let Some(objective) = self.problem.objectives().objective(level.objective()) else {
            return false;
        };
        let integer = |id| {
            self.problem
                .columns()
                .get(id)
                .is_some_and(|listed| listed.integrality() == column::Integrality::Integer)
        };

        level.offset() % grid == 0
            && objective
                .terms()
                .iter()
                .filter(|(_, cost)| *cost != 0)
                .all(|(id, cost)| integer(*id) && i128::from(*cost) % grid == 0)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_simplex::engine::settings;
    use milp_simplex::{column, engine, outcome, row, solve};

    use crate::lp::objective;
    use crate::model::column as core_column;
    use crate::model::row as core_row;
    use crate::model::{builder, level, problem, value};

    // One continuous column y in [0, 10] with 4y >= 5, on a level costing 3y with the constant -1
    // at the position given and with the grid given.
    fn level(grid: Option<i128>, position: level::Position) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        built
            .column(
                column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        built
            .row(
                vec![(core_column::Id::new(0), 4)],
                row::Range::AtLeast(5),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        let objective = built.objective(vec![(core_column::Id::new(0), 3)]).unwrap();
        built
            .level(level::Level::new(
                objective,
                -1,
                grid,
                level::Rule::Exact,
                None,
                position,
            ))
            .unwrap();

        built.build()
    }

    // The level's objective and the engine's safe bound at its LP optimum, 15/4 before the constant.
    fn solved(problem: &problem::MipProblem) -> (objective::Objective, milp_simplex::bound::Safe) {
        let (model, ids) = problem.engine().unwrap();
        let first = level::Id::new(0);
        let listed = problem.objectives().level(first).unwrap();
        let objective =
            objective::Objective::new(first, listed, &ids, objective::Certified::No).unwrap();
        let mut engine = engine::Engine::new(Arc::new(model), settings::Settings::default());
        engine.activate(objective.id()).unwrap();
        let solved = engine
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(1_000),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .unwrap();
        let outcome::Outcome::Optimal(view) = solved else {
            panic!("no optimum: {solved:?}");
        };
        let safe = view.safe().unwrap().unwrap();

        (objective, safe)
    }

    // With no grid the bound is the engine's exact bound plus the constant, 11/4, where a grid of one
    // rounds it up to 3; and the cutoff for an incumbent v is the least integer at least v less the
    // constant at a level before the last and the least integer above it at the last, each at least
    // v less the constant, where a grid cuts a step below it before the last.
    #[test]
    fn a_level_with_no_grid_has_its_exact_bound_and_a_cutoff_at_least_its_value() {
        for position in [level::Position::Earlier, level::Position::Last] {
            let (gridless, safe) = solved(&level(None, position));
            assert_eq!(gridless.bound(&safe), value::Value::ratio(11, 4));
            let (gridded, safe) = solved(&level(Some(1), position));
            assert_eq!(gridded.bound(&safe), Some(value::Value::from(3)));

            let fraction = value::Value::ratio(11, 4).unwrap();
            let whole = value::Value::from(3);
            let (fraction_cut, whole_cut) = match position {
                level::Position::Earlier => (4, 4),
                level::Position::Last => (4, 5),
            };
            assert_eq!(gridless.cutoff(fraction, position), Some(fraction_cut));
            assert_eq!(gridless.cutoff(whole, position), Some(whole_cut));
            let gridded_cut = match position {
                level::Position::Earlier => 3,
                level::Position::Last => 4,
            };
            assert_eq!(gridded.cutoff(whole, position), Some(gridded_cut));
            assert_eq!(gridded.cutoff(fraction, position), None);
        }
    }

    mod check {
        use std::sync::Arc;

        use milp_simplex::engine::settings;
        use milp_simplex::{bound, column, engine, outcome, row, solve};

        use crate::lp::objective;
        use crate::model::column as core_column;
        use crate::model::row as core_row;
        use crate::model::{builder, level, problem};
        use crate::testing::rng;

        // A small mixed program of one level: integer columns, then continuous ones, rows and costs by
        // column slot, and the level's constant and grid.
        struct Group {
            integers: Vec<(i64, i64)>,
            continuous: Vec<(i64, i64)>,
            rows: Vec<(Vec<i64>, row::Range)>,
            costs: Vec<i64>,
            offset: i128,
            grid: i128,
        }

        impl Group {
            // None when the builder refuses a row no point in the boxes can meet.
            fn problem(&self) -> Option<problem::MipProblem> {
                let mut built = builder::Builder::new();
                let columns = self
                    .integers
                    .iter()
                    .map(|boxed| (boxed, core_column::Integrality::Integer))
                    .chain(
                        self.continuous
                            .iter()
                            .map(|boxed| (boxed, core_column::Integrality::Continuous)),
                    );
                let ids: Vec<_> = columns
                    .map(|((lower, upper), integrality)| {
                        built
                            .column(column::Bounds::new(*lower, *upper).unwrap(), integrality)
                            .unwrap()
                    })
                    .collect();
                let terms = |values: &[i64]| {
                    values
                        .iter()
                        .zip(&ids)
                        .filter(|(value, _)| **value != 0)
                        .map(|(value, id)| (*id, *value))
                        .collect::<Vec<_>>()
                };
                for (slot, (values, range)) in self.rows.iter().enumerate() {
                    let listed = terms(values);
                    if listed.is_empty() {
                        continue;
                    }
                    built
                        .row(
                            listed,
                            *range,
                            core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                        )
                        .ok()?;
                }
                let objective = built.objective(terms(&self.costs)).unwrap();
                built
                    .level(level::Level::new(
                        objective,
                        self.offset,
                        Some(self.grid),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .unwrap();

                Some(built.build())
            }

            fn certified(&self) -> objective::Certified {
                let problem = self.problem().unwrap();
                let listed = *problem.objectives().level(level::Id::new(0)).unwrap();

                objective::Check::new(&problem).certified(&listed)
            }

            // The level's value at the exact engine's optimal completion of every integer assignment
            // the continuous columns complete, in floating point, constant included.
            fn completions(&self) -> Vec<f64> {
                let problem = self.problem().unwrap();
                let (model, ids) = problem.engine().unwrap();
                let mut engine =
                    engine::Engine::new(Arc::new(model), settings::Settings::default());
                let listed = problem.objectives().level(level::Id::new(0)).unwrap();
                engine
                    .activate(ids.objective(listed.objective()).unwrap())
                    .unwrap();
                let columns = ids.columns().to_vec();
                let assignments =
                    self.integers
                        .iter()
                        .fold(vec![Vec::new()], |points, (lower, upper)| {
                            points
                                .iter()
                                .flat_map(|point: &Vec<i64>| {
                                    (*lower..=*upper).map(move |value| {
                                        let mut longer = point.clone();
                                        longer.push(value);
                                        longer
                                    })
                                })
                                .collect()
                        });
                let mut values = Vec::new();
                for assignment in assignments {
                    let mark = engine.mark();
                    for (value, column) in assignment.iter().zip(&columns) {
                        for side in [bound::Side::Lower, bound::Side::Upper] {
                            let tightened = engine.tighten(*column, side, *value).unwrap();
                            assert_ne!(tightened, bound::Tightened::Empty);
                        }
                    }
                    let solved = engine
                        .solve(solve::Request {
                            budget: solve::Budget {
                                pivots: solve::Pivots::new(100_000),
                            },
                            cutoff: None,
                            bound: solve::Bound::Asked,
                        })
                        .unwrap();
                    match solved {
                        outcome::Outcome::Optimal(view) => {
                            values.push(view.objective() + self.offset as f64);
                        }
                        outcome::Outcome::Infeasible(_) => {}
                        other => panic!("{other:?}"),
                    }
                    engine.undo(mark).unwrap();
                }

                values
            }

            // Whether every optimal completion's value lies on the grid.
            fn on_grid(&self) -> bool {
                self.completions().iter().all(|value| {
                    let nearest = value.round();
                    (value - nearest).abs() < 1e-6
                        && (nearest as i128).rem_euclid(self.grid.max(1)) == 0
                })
            }
        }

        // An interval matrix over two continuous columns: x1 + x2 − y ≥ 0 and x1 − 2y ≤ 1, costed in
        // multiples of two.
        fn interval(costs: Vec<i64>, offset: i128) -> Group {
            Group {
                integers: vec![(0, 3)],
                continuous: vec![(0, 4), (0, 4)],
                rows: vec![
                    (vec![-1, 1, 1], row::Range::AtLeast(0)),
                    (vec![-2, 1, 0], row::Range::AtMost(1)),
                ],
                costs,
                offset,
                grid: 2,
            }
        }

        #[test]
        fn a_unit_interval_group_is_certified_and_its_completions_lie_on_the_grid() {
            let group = interval(vec![2, 2, -2], 4);

            assert_eq!(group.certified(), objective::Certified::Yes);
            assert!(!group.completions().is_empty());
            assert!(group.on_grid());
        }

        #[test]
        fn a_split_of_the_columns_certifies_a_column_in_three_rows() {
            // x1 sits in three rows, each row with at most two entries: x1 + x2 ≤ y, x1 − x3 ≥ −1, x1 ≥ y − 2.
            let group = Group {
                integers: vec![(0, 3)],
                continuous: vec![(0, 3), (0, 3), (0, 3)],
                rows: vec![
                    (vec![-1, 1, 1, 0], row::Range::AtMost(0)),
                    (vec![0, 1, 0, -1], row::Range::AtLeast(-1)),
                    (vec![-1, 1, 0, 0], row::Range::AtLeast(-2)),
                ],
                costs: vec![0, 1, -1, 1],
                offset: 0,
                grid: 1,
            };

            assert_eq!(group.certified(), objective::Certified::Yes);
            assert!(group.on_grid());
        }

        #[test]
        fn an_odd_cycle_of_like_signed_pairs_is_refused_and_completes_off_the_integers() {
            // x1 + x2 ≤ y, x2 + x3 ≤ y, x1 + x3 ≤ y, maximising x1 + x2 + x3: each takes y / 2.
            let group = Group {
                integers: vec![(0, 3)],
                continuous: vec![(0, 4), (0, 4), (0, 4)],
                rows: vec![
                    (vec![-1, 1, 1, 0], row::Range::AtMost(0)),
                    (vec![-1, 0, 1, 1], row::Range::AtMost(0)),
                    (vec![-1, 1, 0, 1], row::Range::AtMost(0)),
                ],
                costs: vec![0, -1, -1, -1],
                offset: 0,
                grid: 1,
            };

            assert_eq!(group.certified(), objective::Certified::No);
            assert!(!group.on_grid());
        }

        #[test]
        fn a_coefficient_of_two_is_refused_and_completes_off_the_integers() {
            // 2x ≥ y, minimising x: x takes y / 2.
            let group = Group {
                integers: vec![(0, 3)],
                continuous: vec![(0, 4)],
                rows: vec![(vec![-1, 2], row::Range::AtLeast(0))],
                costs: vec![0, 1],
                offset: 0,
                grid: 1,
            };

            assert_eq!(group.certified(), objective::Certified::No);
            assert!(!group.on_grid());
        }

        #[test]
        fn a_constant_or_a_cost_off_the_grid_is_refused() {
            assert_eq!(
                interval(vec![2, 2, -2], 1).certified(),
                objective::Certified::No
            );
            assert_eq!(
                interval(vec![3, 2, -2], 4).certified(),
                objective::Certified::No
            );
            assert!(!interval(vec![2, 2, -2], 1).on_grid());
        }

        #[test]
        fn uncosted_continuous_columns_need_no_unimodular_part() {
            let group = Group {
                integers: vec![(0, 3)],
                continuous: vec![(0, 4)],
                rows: vec![(vec![-1, 2], row::Range::AtLeast(0))],
                costs: vec![2, 0],
                offset: 2,
                grid: 2,
            };

            assert_eq!(group.certified(), objective::Certified::Yes);
            assert!(group.on_grid());
        }

        // Drawn groups with costed continuous columns, entries from −1 to 2 and grids of one to three:
        // every one the check certifies completes on its grid, and both answers occur.
        #[test]
        fn every_certified_group_drawn_completes_on_its_grid() {
            let (mut yes, mut no) = (0, 0);
            for seed in 0..1000 {
                let mut rng = rng::Rng::new(seed, 0x6A1D);
                let grid = rng.range(1, 3) as i64;
                let integers: Vec<(i64, i64)> = (0..rng.range(1, 2)).map(|_| (0, 2)).collect();
                let continuous: Vec<(i64, i64)> = (0..rng.range(2, 4)).map(|_| (0, 3)).collect();
                let rows: Vec<(Vec<i64>, row::Range)> = (0..rng.range(2, 4))
                    .map(|_| {
                        let mut terms: Vec<i64> = integers
                            .iter()
                            .map(|_| rng.range(0, 4) as i64 - 2)
                            .collect();
                        for _ in &continuous {
                            let entry = [-1, 0, 0, 1, 1, 1, 1, 2].get(rng.range(0, 7) as usize);
                            terms.push(entry.copied().unwrap_or(0));
                        }
                        let side = rng.range(0, 4) as i64 - 1;
                        let range = match rng.range(0, 1) {
                            0 => row::Range::AtMost(side),
                            _ => row::Range::AtLeast(side),
                        };
                        (terms, range)
                    })
                    .collect();
                let costs: Vec<i64> = integers
                    .iter()
                    .chain(&continuous)
                    .map(|_| grid * (rng.range(0, 3) as i64 - 1))
                    .collect();
                let offset = i128::from(grid) * i128::from(rng.range(0, 2))
                    + i128::from(rng.range(0, 7) == 0);
                let group = Group {
                    integers,
                    continuous,
                    rows,
                    costs,
                    offset,
                    grid: i128::from(grid),
                };
                if group.problem().is_none() {
                    continue;
                }
                let costed = group
                    .costs
                    .iter()
                    .skip(group.integers.len())
                    .any(|cost| *cost != 0);
                match group.certified() {
                    objective::Certified::Yes => {
                        assert!(group.on_grid(), "seed {seed}");
                        yes += usize::from(costed);
                    }
                    objective::Certified::No => no += 1,
                }
            }

            assert!(
                yes >= 20 && no >= 20,
                "{yes} certified with a costed continuous column, {no} refused"
            );
        }
    }

    mod integral {
        use milp_simplex::{column, row};

        use crate::lp::objective;
        use crate::model::column as core_column;
        use crate::model::row as core_row;
        use crate::model::{builder, level, problem};
        // Columns of the kinds given in [0, 10] under one row x₀ + … ≥ 1, on a level costing `costs`
        // with the constant and grid given.
        fn level(
            kinds: &[core_column::Integrality],
            costs: &[i64],
            (offset, grid): (i128, Option<i128>),
        ) -> problem::MipProblem {
            let mut built = builder::Builder::new();
            for kind in kinds {
                built
                    .column(column::Bounds::new(0, 10).unwrap(), *kind)
                    .unwrap();
            }
            let terms: Vec<(core_column::Id, i64)> = (0_u32..)
                .zip(kinds)
                .map(|(slot, _)| (core_column::Id::new(slot), 1))
                .collect();
            built
                .row(
                    terms,
                    row::Range::AtLeast(1),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            let objective = built
                .objective(
                    (0_u32..)
                        .zip(costs)
                        .map(|(slot, cost)| (core_column::Id::new(slot), *cost))
                        .collect(),
                )
                .unwrap();
            built
                .level(level::Level::new(
                    objective,
                    offset,
                    grid,
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

            built.build()
        }

        fn holds(problem: &problem::MipProblem) -> bool {
            let first = problem
                .objectives()
                .level(crate::model::level::Id::new(0))
                .unwrap();
            objective::Integral::new(problem).holds(first)
        }

        const INTEGER: core_column::Integrality = core_column::Integrality::Integer;
        const CONTINUOUS: core_column::Integrality = core_column::Integrality::Continuous;

        // Every costed column integer and every cost and the constant a multiple of the grid: it holds,
        // and a continuous column with no cost does not matter.
        #[test]
        fn integer_costs_on_the_grid_hold() {
            assert!(holds(&level(&[INTEGER, INTEGER], &[4, 6], (2, Some(2)))));
            assert!(holds(&level(&[INTEGER, CONTINUOUS], &[3, 0], (0, Some(3)))));
        }

        // A costed continuous column, a cost or constant the grid does not divide, or no grid: it does
        // not hold, whatever the rows' structure would certify.
        #[test]
        fn a_costed_continuous_column_or_an_off_grid_cost_does_not_hold() {
            assert!(!holds(&level(
                &[INTEGER, CONTINUOUS],
                &[2, 2],
                (0, Some(2))
            )));
            assert!(!holds(&level(&[INTEGER, INTEGER], &[4, 6], (0, Some(4)))));
            assert!(!holds(&level(&[INTEGER, INTEGER], &[4, 6], (1, Some(2)))));
            assert!(!holds(&level(&[INTEGER], &[4], (0, None))));
        }
    }
}
