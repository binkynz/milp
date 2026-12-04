//! Multi-level exact rational continuous completion and sparse exact basis linear-system solver.
//!
//! Fixes integer variables at a candidate point, reduces all model constraints and active held
//! earlier levels to the continuous subspace, solves the reduced LP via dual simplex, and
//! reconstructs exact primal and dual solutions directly from the optimal basis partition.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions
//!   to linear programming problems. Operations Research Letters 35(6):693-699.
//! - George B. Dantzig (1963). Linear Programming and Extensions. Princeton University Press.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::control::{job, tally};
use milp_core::lp::accounting;
use milp_core::model::{column as core_column, level, problem};
use milp_core::space::{hold, point};
use milp_exact::rational as exact_rational;
use milp_simplex::engine::settings;
use milp_simplex::model::builder;
use milp_simplex::{basis, column, counter, engine, model, outcome, row, solution, solve, term};

use crate::engine::observer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BoundMode {
    Steering,
    Limit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Met(observer::ExactPoint),
    Feasible(observer::ExactPoint),
    Refuted,
    Undecided,
    Stopped,
}

#[derive(Clone, Debug)]
pub(crate) struct Completed {
    verdict: Verdict,
    counters: counter::Counters,
}

impl Completed {
    pub(crate) fn verdict(self) -> Verdict {
        self.verdict
    }

    pub(crate) fn counters(&self) -> counter::Counters {
        self.counters
    }

    fn unsolved(verdict: Verdict) -> Self {
        Self {
            verdict,
            counters: counter::Counters::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Completion<'p> {
    problem: &'p problem::MipProblem,
    costs: &'p [(core_column::Id, i64)],
    held: &'p [hold::Hold],
    bound_mode: BoundMode,
    limit: u64,
}

impl<'p> Completion<'p> {
    const FLOOR: u32 = 16;

    pub(crate) fn new(
        problem: &'p problem::MipProblem,
        level_id: level::Id,
        held: &'p [hold::Hold],
    ) -> Self {
        let costs = problem
            .objectives()
            .level(level_id)
            .and_then(|lvl| problem.objectives().objective(lvl.objective()))
            .map_or(&[][..], |obj| obj.terms());
        Self {
            problem,
            costs,
            held,
            bound_mode: BoundMode::Steering,
            limit: u64::MAX,
        }
    }

    pub(crate) fn complete_paced(&self, point: &point::Point, pace: &mut job::Pace) -> Completed {
        let reduced = match Reduced::read(self.problem, point, self.held, self.bound_mode) {
            Ok(reduced) => reduced,
            Err(verdict) => return Completed::unsolved(verdict),
        };
        let cost_values = reduced.costs(self.costs);
        let priced = cost_values.iter().any(|cost| *cost != 0);
        if !priced && let Some(values) = reduced.met(&reduced.rounded()) {
            return Completed::unsolved(Verdict::Met(values));
        }

        let objective = ObjectiveCosts {
            values: &cost_values,
            priced,
        };
        self.solve_reduced(&reduced, &objective, pace)
    }

    pub(crate) fn tally(before: counter::Counters, after: counter::Counters) -> tally::Tally {
        let engine = accounting::Counted::between(before, after);

        tally::Tally::apart(tally::Apart::completing(
            engine.pivots(),
            engine.touched(),
            tally::Apart::engine(
                engine.factored(),
                engine.updated(),
                engine.eliminated(),
                engine.replaced(),
            ),
        ))
        .add(tally::Tally::corrected(engine.corrected()))
    }

    fn solve_reduced(
        &self,
        reduced: &Reduced,
        objective: &ObjectiveCosts<'_>,
        pace: &mut job::Pace,
    ) -> Completed {
        let Some(lp) = Self::build_lp(reduced, objective) else {
            return Completed::unsolved(Verdict::Undecided);
        };
        let mut engine = engine::Engine::new(Arc::new(lp.model), settings::Settings::default());
        let mut chunks = Chunks::of(lp.columns.len(), lp.rows.len());
        let mut chunk = match pace.active() {
            true => Self::FLOOR,
            false => chunks.cap(),
        };
        let verdict = loop {
            let before = engine.counters();
            let asked = chunks.asked(chunk);
            let request = solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(asked),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            };
            let solved = engine.solve(request);
            let budget = matches!(
                solved,
                Ok(outcome::Outcome::Unsolved(outcome::Unsolved {
                    cause: outcome::Cause::Budget,
                    ..
                }))
            );
            let read = match solved {
                Ok(outcome::Outcome::Infeasible(_)) => Err(Verdict::Refuted),
                Ok(outcome::Outcome::Optimal(view)) => {
                    Self::statuses(&view, &lp.columns, &lp.rows).ok_or(Verdict::Undecided)
                }
                Ok(outcome::Outcome::Cutoff(_) | outcome::Outcome::Unsolved(_)) | Err(_) => {
                    Err(Verdict::Undecided)
                }
            };
            if !pace.active() {
                break read;
            }
            let after = engine.counters();
            let counted = Self::tally(before, after);
            let pivots = accounting::Counted::between(before, after).pivots();
            pace.meter(counted);
            if pace.did() != job::Verdict::Go {
                break Err(Verdict::Stopped);
            }
            if !chunks.took(asked, budget) {
                break read;
            }
            chunk = u32::try_from(pace.per_grain(counted, pivots.max(1)))
                .unwrap_or(u32::MAX)
                .max(Self::FLOOR);
        };
        let verdict = match verdict {
            Ok(statuses) => Self::read_basis(&statuses, reduced, objective, self.limit)
                .unwrap_or(Verdict::Undecided),
            Err(verdict) => verdict,
        };

        Completed {
            verdict,
            counters: engine.counters(),
        }
    }

    fn build_lp(reduced: &Reduced, objective: &ObjectiveCosts<'_>) -> Option<BuiltLp> {
        let mut built = builder::Builder::new();
        let columns = reduced
            .continuous()
            .iter()
            .map(|col| {
                let boxed = column::Bounds::new(col.lower, col.upper).ok()?;
                match col.steering.lower || col.steering.upper {
                    true => built.steered(boxed, col.steering).ok(),
                    false => built.column(boxed).ok(),
                }
            })
            .collect::<Option<Vec<column::Id>>>()?;
        let rows = reduced
            .lines()
            .iter()
            .map(|line| {
                let terms = term::Terms::from_values(
                    line.terms
                        .iter()
                        .map(|&(at, a)| columns.get(at.slot()).map(|id| (*id, a)))
                        .collect::<Option<Vec<_>>>()?,
                )
                .ok()?;
                let side = |s: Option<i128>| s.map(i64::try_from).transpose().ok();
                let range = match (side(line.lower)?, side(line.upper)?) {
                    (Some(lo), Some(hi)) => row::Range::between(lo, hi).ok()?,
                    (Some(lo), None) => row::Range::AtLeast(lo),
                    (None, Some(hi)) => row::Range::AtMost(hi),
                    (None, None) => return None,
                };
                built.row(terms, range).ok()
            })
            .collect::<Option<Vec<row::Id>>>()?;
        let obj = match objective.priced {
            true => term::Terms::from_values(
                columns
                    .iter()
                    .zip(objective.values)
                    .filter(|(_, cost)| **cost != 0)
                    .map(|(id, cost)| (*id, *cost)),
            )
            .ok()?,
            false => term::Terms::default(),
        };
        let (built, _) = built.objective(obj).ok()?;

        Some(BuiltLp {
            model: built.build(),
            columns,
            rows,
        })
    }

    fn statuses(
        view: &solution::View<'_>,
        columns: &[column::Id],
        rows: &[row::Id],
    ) -> Option<BasisStatuses> {
        let cols: Vec<basis::Status> = columns
            .iter()
            .map(|id| view.status(*id))
            .collect::<Option<_>>()?;
        let rws: Vec<basis::Status> = rows
            .iter()
            .map(|id| view.row_status(*id))
            .collect::<Option<_>>()?;

        Some(BasisStatuses {
            columns: cols,
            rows: rws,
        })
    }

    fn read_basis(
        statuses: &BasisStatuses,
        reduced: &Reduced,
        objective: &ObjectiveCosts<'_>,
        limit: u64,
    ) -> Option<Verdict> {
        let values = Self::rebuilt(reduced, statuses, limit)?;
        let met = reduced.met(&values)?;
        let least =
            !objective.priced || DualCheck::new(reduced, objective.values, statuses, limit).holds();

        Some(match least {
            true => Verdict::Met(met),
            false => Verdict::Feasible(met),
        })
    }

    fn rebuilt(
        reduced: &Reduced,
        statuses: &BasisStatuses,
        limit: u64,
    ) -> Option<Vec<BigRational>> {
        let rational = |value: i128| BigRational::from_integer(BigInt::from(value));
        let fixed: Vec<Option<BigRational>> = reduced
            .continuous()
            .iter()
            .zip(&statuses.columns)
            .enumerate()
            .map(|(at, (col, status))| {
                let cont_idx = ContIdx::from_slot(at).ok_or(())?;
                match status {
                    basis::Status::Basic => Ok(None),
                    basis::Status::Lower | basis::Status::Upper if reduced.open(cont_idx) => {
                        Ok(Some(rational(0)))
                    }
                    basis::Status::Lower if col.steering.lower => Err(()),
                    basis::Status::Upper if col.steering.upper => Err(()),
                    basis::Status::Lower => Ok(Some(rational(i128::from(col.lower)))),
                    basis::Status::Upper => Ok(Some(rational(i128::from(col.upper)))),
                }
            })
            .collect::<Result<_, ()>>()
            .ok()?;
        let equations: Vec<Equation<ContIdx>> = reduced
            .lines()
            .iter()
            .zip(&statuses.rows)
            .filter_map(|(line, status)| {
                let side = match status {
                    basis::Status::Basic => return None,
                    basis::Status::Lower => line.lower.map(rational),
                    basis::Status::Upper => line.upper.map(rational),
                };
                let Some(side) = side else {
                    return Some(None);
                };
                let (terms, rhs) = line.terms.iter().fold(
                    (BTreeMap::new(), side),
                    |(mut terms, rhs), &(at, a)| {
                        let a = rational(i128::from(a));
                        match fixed.get(at.slot()).cloned().flatten() {
                            Some(value) => (terms, rhs - a * value),
                            None => {
                                terms.insert(at, a);
                                (terms, rhs)
                            }
                        }
                    },
                );
                Some(Some(Equation { terms, rhs }))
            })
            .collect::<Option<Vec<_>>>()?;
        let solved = solve_rational_system(equations, limit)?;

        fixed
            .into_iter()
            .enumerate()
            .map(|(at, value)| {
                let cont_idx = ContIdx::from_slot(at)?;
                value.or_else(|| solved.get(&cont_idx).cloned())
            })
            .collect()
    }
}

pub(crate) struct Equation<K> {
    pub(crate) terms: BTreeMap<K, BigRational>,
    pub(crate) rhs: BigRational,
}

/// Solves a sparse exact rational linear system via minimum-degree Markowitz Gaussian elimination
/// with an optional word-operation limit.
pub(crate) fn solve_rational_system<K: Copy + Ord>(
    equations: Vec<Equation<K>>,
    limit: u64,
) -> Option<BTreeMap<K, BigRational>> {
    let mut spent = 0_u64;
    let mut rows: Vec<Option<Equation<K>>> = equations.into_iter().map(Some).collect();
    let mut by_len: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut col_rows: BTreeMap<K, BTreeSet<usize>> = BTreeMap::new();
    for (row_id, slot) in rows.iter().enumerate() {
        let Some(eq) = slot else {
            continue;
        };
        by_len.insert((eq.terms.len(), row_id));
        for &col in eq.terms.keys() {
            col_rows.entry(col).or_default().insert(row_id);
        }
    }

    let mut pivots: Vec<Pivot<K>> = Vec::new();
    while let Some(&(len, row_id)) = by_len.first() {
        by_len.remove(&(len, row_id));
        let Some(eq) = rows.get_mut(row_id).and_then(Option::take) else {
            continue;
        };
        for &col in eq.terms.keys() {
            if let Some(set) = col_rows.get_mut(&col) {
                set.remove(&row_id);
            }
        }
        let Some((unknown, coefficient)) = eq.terms.iter().next().map(|(u, a)| (*u, a.clone()))
        else {
            if !eq.rhs.is_zero() {
                return None;
            }
            continue;
        };
        let terms: BTreeMap<K, BigRational> = eq
            .terms
            .into_iter()
            .map(|(other, a)| (other, a / &coefficient))
            .collect();
        let rhs = eq.rhs / &coefficient;
        let dependents: Vec<usize> = col_rows
            .remove(&unknown)
            .map(|set| set.into_iter().collect())
            .unwrap_or_default();
        if limit < u64::MAX && !dependents.is_empty() {
            let size = terms
                .values()
                .chain([&rhs])
                .map(rational_words)
                .fold(0_u64, u64::saturating_add);
            for &dep_id in &dependents {
                if let Some(Some(row)) = rows.get(dep_id)
                    && let Some(factor) = row.terms.get(&unknown)
                {
                    spent = spent.saturating_add(rational_words(factor).saturating_mul(size));
                }
            }
            if spent > limit {
                return None;
            }
        }
        for dep_id in dependents {
            let Some(slot) = rows.get_mut(dep_id) else {
                continue;
            };
            let Some(mut dep_eq) = slot.take() else {
                continue;
            };
            let old_len = dep_eq.terms.len();
            by_len.remove(&(old_len, dep_id));
            let Some(factor) = dep_eq.terms.remove(&unknown) else {
                by_len.insert((old_len, dep_id));
                *slot = Some(dep_eq);
                continue;
            };
            for (other, a) in &terms {
                if *other == unknown {
                    continue;
                }
                let entry =
                    dep_eq.terms.remove(other).unwrap_or_else(BigRational::zero) - &factor * a;
                if !entry.is_zero() {
                    dep_eq.terms.insert(*other, entry);
                    col_rows.entry(*other).or_default().insert(dep_id);
                } else if let Some(set) = col_rows.get_mut(other) {
                    set.remove(&dep_id);
                }
            }
            dep_eq.rhs -= factor * &rhs;
            by_len.insert((dep_eq.terms.len(), dep_id));
            *slot = Some(dep_eq);
        }
        pivots.push(Pivot {
            unknown,
            terms,
            rhs,
        });
    }

    pivots
        .iter()
        .rev()
        .try_fold(BTreeMap::new(), |mut solved, pivot| {
            let value = pivot
                .terms
                .iter()
                .filter(|(other, _)| **other != pivot.unknown)
                .try_fold(pivot.rhs.clone(), |sum, (other, a)| {
                    solved.get(other).map(|known: &BigRational| sum - a * known)
                })?;
            solved.insert(pivot.unknown, value);
            Some(solved)
        })
}

struct BasisStatuses {
    columns: Vec<basis::Status>,
    rows: Vec<basis::Status>,
}

struct BuiltLp {
    model: model::Model,
    columns: Vec<column::Id>,
    rows: Vec<row::Id>,
}

struct ObjectiveCosts<'a> {
    values: &'a [i64],
    priced: bool,
}

struct Chunks {
    left: u32,
}

impl Chunks {
    fn of(columns: usize, rows: usize) -> Self {
        let size = u64::try_from(columns)
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(rows).unwrap_or(u64::MAX));
        let cap = size.saturating_mul(8).clamp(10_000, u64::from(u32::MAX));
        Self {
            left: u32::try_from(cap).unwrap_or(u32::MAX),
        }
    }

    fn cap(&self) -> u32 {
        self.left
    }

    fn asked(&self, chunk: u32) -> u32 {
        chunk.min(self.left)
    }

    fn took(&mut self, asked: u32, budget: bool) -> bool {
        self.left = self.left.saturating_sub(asked);
        budget && self.left > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ContIdx(u32);

impl ContIdx {
    fn from_slot(slot: usize) -> Option<Self> {
        u32::try_from(slot).ok().map(Self)
    }

    const fn slot(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct LineIdx(u32);

impl LineIdx {
    fn from_slot(slot: usize) -> Option<Self> {
        u32::try_from(slot).ok().map(Self)
    }

    const fn slot(self) -> usize {
        self.0 as usize
    }
}

struct Pivot<K> {
    unknown: K,
    terms: BTreeMap<K, BigRational>,
    rhs: BigRational,
}

fn rational_words(value: &BigRational) -> u64 {
    (value.numer().bits() / 64) + (value.denom().bits() / 64) + 2
}

#[derive(Clone, Copy, Debug)]
struct ContinuousColumn {
    id: core_column::Id,
    lower: i64,
    upper: i64,
    steering: column::Steering,
}

#[derive(Clone, Copy, Debug)]
enum ReducedColumn {
    Fixed(i64),
    Continuous { index: ContIdx, seed: i64 },
}

#[derive(Clone, Debug)]
struct Line {
    terms: Vec<(ContIdx, i64)>,
    lower: Option<i128>,
    upper: Option<i128>,
}

impl Line {
    fn meets(&self, continuous: &[BigRational]) -> bool {
        let Some(activity) = self
            .terms
            .iter()
            .try_fold(BigRational::zero(), |sum, &(at, a)| {
                let val = continuous.get(at.slot())?;
                Some(sum + val * BigRational::from_integer(BigInt::from(a)))
            })
        else {
            return false;
        };
        let lower_ok = self
            .lower
            .is_none_or(|lo| BigRational::from_integer(BigInt::from(lo)) <= activity);
        let upper_ok = self
            .upper
            .is_none_or(|hi| activity <= BigRational::from_integer(BigInt::from(hi)));

        lower_ok && upper_ok
    }
}

#[derive(Clone, Copy, Debug)]
struct RowRange {
    lower: Option<i128>,
    upper: Option<i128>,
}

struct RowReduceContext<'a> {
    columns: &'a [ReducedColumn],
    continuous: &'a [ContinuousColumn],
}

#[derive(Clone, Debug)]
struct ExactHoldCheck {
    terms: Vec<(core_column::Id, i64)>,
    offset: i128,
    limit: BigRational,
}

impl ExactHoldCheck {
    fn holds(&self, values: &[BigRational]) -> bool {
        let Some(total) = self.terms.iter().try_fold(
            BigRational::from_integer(BigInt::from(self.offset)),
            |sum, (col, c)| {
                let val = values.get(col.slot())?;
                Some(sum + val * BigRational::from_integer(BigInt::from(*c)))
            },
        ) else {
            return false;
        };

        total <= self.limit
    }
}

#[derive(Clone, Debug)]
struct Reduced {
    columns: Vec<ReducedColumn>,
    continuous: Vec<ContinuousColumn>,
    lines: Vec<Line>,
    exact_holds: Vec<ExactHoldCheck>,
    bound_mode: BoundMode,
}

impl Reduced {
    fn read(
        problem: &problem::MipProblem,
        point: &point::Point,
        held: &[hold::Hold],
        bound_mode: BoundMode,
    ) -> Result<Self, Verdict> {
        let values = point.values();
        if values.len() != problem.columns().len() {
            return Err(Verdict::Undecided);
        }
        let mut columns: Vec<ReducedColumn> = Vec::with_capacity(values.len());
        let mut continuous: Vec<ContinuousColumn> = Vec::new();
        let steered = match problem.boxed() {
            true => Vec::new(),
            false => problem.steering_bounds(),
        };
        for ((col_id, column), &value) in problem.columns().iter().zip(values) {
            let bnd = column.bounds();
            match column.integrality() {
                core_column::Integrality::Integer => {
                    let lower = column.lower().finite().is_none_or(|lo| lo <= value);
                    let upper = column.upper().finite().is_none_or(|hi| value <= hi);
                    if !lower || !upper {
                        return Err(Verdict::Refuted);
                    }
                    columns.push(ReducedColumn::Fixed(value));
                }
                core_column::Integrality::Continuous => {
                    let index = ContIdx::from_slot(continuous.len()).ok_or(Verdict::Undecided)?;
                    columns.push(ReducedColumn::Continuous { index, seed: value });
                    let boxed = match problem.boxed() {
                        true => bnd,
                        false => steered
                            .get(col_id.slot())
                            .copied()
                            .and_then(Result::ok)
                            .ok_or(Verdict::Undecided)?,
                    };
                    let lim = column::Bounds::LIMIT;
                    let lower = match bound_mode {
                        BoundMode::Limit if column.lower().is_free() => -lim,
                        BoundMode::Steering | BoundMode::Limit => boxed.lower(),
                    };
                    let upper = match bound_mode {
                        BoundMode::Limit if column.upper().is_free() => lim,
                        BoundMode::Steering | BoundMode::Limit => boxed.upper(),
                    };
                    let steer = match problem.boxed() {
                        true => column::Steering::default(),
                        false => column::Steering {
                            lower: column.lower().is_free(),
                            upper: column.upper().is_free(),
                        },
                    };
                    continuous.push(ContinuousColumn {
                        id: col_id,
                        lower,
                        upper,
                        steering: steer,
                    });
                }
            }
        }

        let ctx = RowReduceContext {
            columns: &columns,
            continuous: &continuous,
        };
        let mut lines = Vec::new();
        for (_, r) in problem.rows().iter() {
            let range = row_range(r.range());
            push_linear_row(r.terms(), range, &ctx, &mut lines)?;
        }

        let mut exact_holds = Vec::with_capacity(held.len());
        for h in held {
            let Some(listed) = problem.objectives().level(h.level()) else {
                continue;
            };
            let Some(obj) = problem.objectives().objective(listed.objective()) else {
                continue;
            };
            let limit_rat = BigRational::new(
                BigInt::from(h.limit().numerator()),
                BigInt::from(h.limit().denominator()),
            );
            exact_holds.push(ExactHoldCheck {
                terms: obj.terms().to_vec(),
                offset: listed.offset(),
                limit: limit_rat,
            });
            let denom = h.limit().denominator();
            if denom == 1 {
                let Some(rhs) = h.limit().numerator().checked_sub(listed.offset()) else {
                    return Err(Verdict::Undecided);
                };
                push_linear_row(
                    obj.terms(),
                    RowRange {
                        lower: None,
                        upper: Some(rhs),
                    },
                    &ctx,
                    &mut lines,
                )?;
            } else {
                let scaled_terms: Option<Vec<(core_column::Id, i64)>> = obj
                    .terms()
                    .iter()
                    .map(|&(c, a)| {
                        let prod = i128::from(a).checked_mul(denom)?;
                        Some((c, i64::try_from(prod).ok()?))
                    })
                    .collect();
                let scaled_rhs = listed
                    .offset()
                    .checked_mul(denom)
                    .and_then(|off| h.limit().numerator().checked_sub(off));
                if let (Some(st), Some(rhs)) = (scaled_terms, scaled_rhs) {
                    push_linear_row(
                        &st,
                        RowRange {
                            lower: None,
                            upper: Some(rhs),
                        },
                        &ctx,
                        &mut lines,
                    )?;
                } else if let Some(rhs) = h.limit().ceil().checked_sub(listed.offset()) {
                    push_linear_row(
                        obj.terms(),
                        RowRange {
                            lower: None,
                            upper: Some(rhs),
                        },
                        &ctx,
                        &mut lines,
                    )?;
                }
            }
        }

        Ok(Self {
            columns,
            continuous,
            lines,
            exact_holds,
            bound_mode,
        })
    }

    fn continuous(&self) -> &[ContinuousColumn] {
        &self.continuous
    }

    fn lines(&self) -> &[Line] {
        &self.lines
    }

    fn open(&self, at: ContIdx) -> bool {
        let free = self
            .continuous
            .get(at.slot())
            .map_or_else(column::Steering::default, |col| col.steering);
        self.bound_mode == BoundMode::Limit && free.lower && free.upper
    }

    fn costs(&self, terms: &[(core_column::Id, i64)]) -> Vec<i64> {
        let mut costs: Vec<Option<i64>> = vec![None; self.continuous.len()];
        for (col_id, cost) in terms {
            let place = match self.columns.get(col_id.slot()).copied() {
                Some(ReducedColumn::Continuous { index, .. }) => Some(index),
                Some(ReducedColumn::Fixed(_)) | None => None,
            };
            if let Some(slot) = place.and_then(|at| costs.get_mut(at.slot()))
                && slot.is_none()
            {
                *slot = Some(*cost);
            }
        }

        costs.into_iter().map(|c| c.unwrap_or(0)).collect()
    }

    fn met(&self, continuous: &[BigRational]) -> Option<observer::ExactPoint> {
        let boxed = continuous.len() == self.continuous.len()
            && self.continuous.iter().zip(continuous).all(|(col, value)| {
                (col.steering.lower || BigRational::from_integer(BigInt::from(col.lower)) <= *value)
                    && (col.steering.upper
                        || *value <= BigRational::from_integer(BigInt::from(col.upper)))
            });
        if !boxed || !self.lines.iter().all(|line| line.meets(continuous)) {
            return None;
        }
        let full: Vec<BigRational> = self
            .columns
            .iter()
            .map(|col| match *col {
                ReducedColumn::Continuous { index, .. } => continuous.get(index.slot()).cloned(),
                ReducedColumn::Fixed(value) => Some(BigRational::from_integer(BigInt::from(value))),
            })
            .collect::<Option<Vec<_>>>()?;
        if !self.exact_holds.iter().all(|h| h.holds(&full)) {
            return None;
        }

        Some(observer::ExactPoint::new(full))
    }

    fn rounded(&self) -> Vec<BigRational> {
        self.continuous
            .iter()
            .map(|col| {
                let seed = match self.columns.get(col.id.slot()).copied() {
                    Some(ReducedColumn::Continuous { seed, .. }) => seed,
                    Some(ReducedColumn::Fixed(value)) => value,
                    None => 0,
                };
                BigRational::from_integer(BigInt::from(seed))
            })
            .collect()
    }
}

struct DualCheck<'r> {
    reduced: &'r Reduced,
    costs: &'r [i64],
    basis: &'r BasisStatuses,
    limit: u64,
}

impl<'r> DualCheck<'r> {
    fn new(reduced: &'r Reduced, costs: &'r [i64], basis: &'r BasisStatuses, limit: u64) -> Self {
        Self {
            reduced,
            costs,
            basis,
            limit,
        }
    }

    fn holds(&self) -> bool {
        self.duals().is_some_and(|duals| self.signed(&duals))
    }

    fn duals(&self) -> Option<BTreeMap<LineIdx, BigRational>> {
        let lines = self.reduced.lines();
        let nonbasic: Vec<LineIdx> = self
            .basis
            .rows
            .iter()
            .enumerate()
            .filter(|(_, s)| **s != basis::Status::Basic)
            .map(|(at, _)| LineIdx::from_slot(at))
            .collect::<Option<Vec<_>>>()?;
        let mut by_column: BTreeMap<ContIdx, BTreeMap<LineIdx, BigRational>> = BTreeMap::new();
        for &at in &nonbasic {
            let line = lines.get(at.slot())?;
            for &(place, a) in &line.terms {
                if self.basis.columns.get(place.slot()) == Some(&basis::Status::Basic) {
                    by_column
                        .entry(place)
                        .or_default()
                        .insert(at, BigRational::from_integer(BigInt::from(a)));
                }
            }
        }
        let equations: Vec<Equation<LineIdx>> = self
            .basis
            .columns
            .iter()
            .enumerate()
            .filter(|(_, s)| **s == basis::Status::Basic)
            .map(|(col_slot, _)| {
                let col_idx = ContIdx::from_slot(col_slot)?;
                let terms = by_column.remove(&col_idx).unwrap_or_default();
                let cost = self.costs.get(col_slot).copied().unwrap_or(0);
                Some(Equation {
                    terms,
                    rhs: BigRational::from_integer(BigInt::from(cost)),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let solved = solve_rational_system(equations, self.limit)?;

        nonbasic
            .iter()
            .all(|at| solved.contains_key(at))
            .then_some(solved)
    }

    fn signed(&self, duals: &BTreeMap<LineIdx, BigRational>) -> bool {
        let lines = self.reduced.lines();
        let rows_ok = duals.iter().all(|(&at, dual)| {
            let Some(line) = lines.get(at.slot()) else {
                return false;
            };
            line.lower == line.upper
                || match self.basis.rows.get(at.slot()) {
                    Some(basis::Status::Lower) => !dual.is_negative(),
                    Some(basis::Status::Upper) => !dual.is_positive(),
                    Some(basis::Status::Basic) | None => false,
                }
        });
        let common_den = exact_rational::Rational::common_denom(duals.values());
        let mut reduced: Vec<BigInt> = if common_den.is_one() {
            self.costs.iter().map(|&cost| BigInt::from(cost)).collect()
        } else {
            self.costs
                .iter()
                .map(|&cost| BigInt::from(cost) * &common_den)
                .collect()
        };
        for (&at, dual) in duals {
            if dual.is_zero() {
                continue;
            }
            let y_num = exact_rational::Rational::scale_to(dual, &common_den);
            for &(place, a) in lines.get(at.slot()).map_or(&[][..], |l| l.terms.as_slice()) {
                if let Some(cost) = reduced.get_mut(place.slot()) {
                    *cost -= &y_num * i128::from(a);
                }
            }
        }
        let cols_ok = self
            .reduced
            .continuous()
            .iter()
            .zip(&self.basis.columns)
            .zip(&reduced)
            .enumerate()
            .all(|(at, ((col, status), cost))| {
                let Some(cont_idx) = ContIdx::from_slot(at) else {
                    return false;
                };
                col.lower == col.upper
                    || match (self.reduced.open(cont_idx), status) {
                        (true, _) | (false, basis::Status::Basic) => cost.is_zero(),
                        (false, basis::Status::Lower) => !cost.is_negative(),
                        (false, basis::Status::Upper) => !cost.is_positive(),
                    }
            });

        rows_ok && cols_ok && reduced.len() == self.basis.columns.len()
    }
}

fn push_linear_row(
    raw_terms: &[(core_column::Id, i64)],
    range: RowRange,
    ctx: &RowReduceContext<'_>,
    lines: &mut Vec<Line>,
) -> Result<(), Verdict> {
    let mut fixed = 0_i128;
    let mut terms = Vec::new();
    let (mut reach_lower, mut reach_upper) = (Some(0_i128), Some(0_i128));
    for &(col, a) in raw_terms {
        match ctx.columns.get(col.slot()).copied() {
            Some(ReducedColumn::Continuous { index: at, .. }) => {
                let cont = ctx
                    .continuous
                    .get(at.slot())
                    .copied()
                    .ok_or(Verdict::Undecided)?;
                let from = i128::from(a) * i128::from(cont.lower);
                let to = i128::from(a) * i128::from(cont.upper);
                let (low, high) = (from.min(to), from.max(to));
                let (low_free, high_free) = match a > 0 {
                    true => (cont.steering.lower, cont.steering.upper),
                    false => (cont.steering.upper, cont.steering.lower),
                };
                reach_lower = match (reach_lower, low_free) {
                    (Some(reach), false) => Some(reach.checked_add(low).ok_or(Verdict::Undecided)?),
                    _ => None,
                };
                reach_upper = match (reach_upper, high_free) {
                    (Some(reach), false) => {
                        Some(reach.checked_add(high).ok_or(Verdict::Undecided)?)
                    }
                    _ => None,
                };
                terms.push((at, a));
            }
            Some(ReducedColumn::Fixed(v)) => {
                fixed = fixed
                    .checked_add(i128::from(a) * i128::from(v))
                    .ok_or(Verdict::Undecided)?;
            }
            None => return Err(Verdict::Undecided),
        }
    }
    let lower = range
        .lower
        .map(|bound| bound.checked_sub(fixed).ok_or(Verdict::Undecided))
        .transpose()?;
    let upper = range
        .upper
        .map(|bound| bound.checked_sub(fixed).ok_or(Verdict::Undecided))
        .transpose()?;
    if terms.is_empty() {
        let meets = lower.is_none_or(|s| s <= 0) && upper.is_none_or(|s| 0 <= s);
        if !meets {
            return Err(Verdict::Refuted);
        }
        return Ok(());
    }
    let clip = |bound: Option<i128>, reach: Option<i128>, tighter: fn(i128, i128) -> i128| match (
        bound, reach,
    ) {
        (Some(s), Some(r)) => Some(tighter(s, r)),
        (s, None) => s,
        (None, r) => r,
    };
    let lower = clip(lower, reach_lower, i128::max);
    let upper = clip(upper, reach_upper, i128::min);
    if let (Some(lo), Some(hi)) = (lower, upper)
        && lo > hi
    {
        return Err(Verdict::Refuted);
    }
    if lower.is_none() && upper.is_none() {
        return Ok(());
    }
    lines.push(Line {
        terms,
        lower,
        upper,
    });

    Ok(())
}

fn row_range(range: row::Range) -> RowRange {
    match range {
        row::Range::Equal(v) => RowRange {
            lower: Some(i128::from(v)),
            upper: Some(i128::from(v)),
        },
        row::Range::AtLeast(v) => RowRange {
            lower: Some(i128::from(v)),
            upper: None,
        },
        row::Range::AtMost(v) => RowRange {
            lower: None,
            upper: Some(i128::from(v)),
        },
        row::Range::Between(b) => RowRange {
            lower: Some(i128::from(b.lower())),
            upper: Some(i128::from(b.upper())),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::model::{builder, column as core_column, level, row as core_row};
    use milp_core::space::point;
    use milp_simplex::{basis, column, row};

    use super::{
        BasisStatuses, BoundMode, DualCheck, Equation, LineIdx, Reduced, solve_rational_system,
    };

    fn rat(n: i64, d: i64) -> BigRational {
        BigRational::new(BigInt::from(n), BigInt::from(d))
    }

    #[test]
    fn sparse_rational_system_solves_cancels_and_enforces_limit() {
        let equations = vec![
            Equation {
                terms: BTreeMap::from([(0_usize, rat(2, 1)), (1, rat(1, 1))]),
                rhs: rat(5, 1),
            },
            Equation {
                terms: BTreeMap::from([(0, rat(4, 1)), (1, rat(2, 1)), (2, rat(3, 1))]),
                rhs: rat(13, 1),
            },
            Equation {
                terms: BTreeMap::from([(1, rat(1, 1)), (2, rat(-1, 1))]),
                rhs: rat(1, 1),
            },
        ];
        let solved = solve_rational_system(equations, u64::MAX).unwrap();
        assert_eq!(solved.get(&0), Some(&rat(3, 2)));
        assert_eq!(solved.get(&1), Some(&rat(2, 1)));
        assert_eq!(solved.get(&2), Some(&rat(1, 1)));

        let limited_eqs = vec![
            Equation {
                terms: BTreeMap::from([(0_usize, rat(2, 1)), (1, rat(1, 1))]),
                rhs: rat(5, 1),
            },
            Equation {
                terms: BTreeMap::from([(0, rat(4, 1)), (1, rat(2, 1)), (2, rat(3, 1))]),
                rhs: rat(13, 1),
            },
        ];
        assert_eq!(solve_rational_system(limited_eqs, 1), None);
    }

    #[test]
    fn dual_check_signed_verifies_distinct_fractional_duals_and_rejects_bad_signs() {
        let mut built = builder::Builder::new();
        let x0 = built
            .column(
                column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        let x1 = built
            .column(
                column::Bounds::new(0, 10).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        let x2 = built
            .column(
                column::Bounds::new(5, 5).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        let x3 = built
            .sided(
                core_column::Column::sided(
                    core_column::Side::Free,
                    core_column::Side::Free,
                    core_column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        built
            .row(
                vec![(x0, 2), (x1, 1), (x2, 1), (x3, 4)],
                row::Range::AtLeast(10),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x0, 3), (x1, -3), (x3, 3)],
                row::Range::AtLeast(6),
                core_row::Origin::Model(core_row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x1, 1)],
                row::Range::AtMost(8),
                core_row::Origin::Model(core_row::Tag::new(2)),
            )
            .unwrap();
        let objective = built
            .objective(vec![(x0, 4), (x1, -2), (x2, -9), (x3, 4)])
            .unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = built.build();
        let red = Reduced::read(
            &problem,
            &point::Point::new(vec![0, 0, 5, 0]),
            &[],
            BoundMode::Limit,
        )
        .unwrap();
        let statuses = BasisStatuses {
            columns: vec![
                basis::Status::Lower,
                basis::Status::Upper,
                basis::Status::Lower,
                basis::Status::Basic,
            ],
            rows: vec![
                basis::Status::Lower,
                basis::Status::Lower,
                basis::Status::Upper,
            ],
        };
        let duals = BTreeMap::from([
            (LineIdx::from_slot(0).unwrap(), rat(1, 2)),
            (LineIdx::from_slot(1).unwrap(), rat(2, 3)),
            (LineIdx::from_slot(2).unwrap(), rat(0, 1)),
        ]);

        let passing = DualCheck::new(&red, &[4, -2, -9, 4], &statuses, u64::MAX);
        assert!(passing.signed(&duals));

        let failing_cost = DualCheck::new(&red, &[4, -1, -9, 4], &statuses, u64::MAX);
        assert!(!failing_cost.signed(&duals));

        let nonzero_open = DualCheck::new(&red, &[4, -2, -9, 5], &statuses, u64::MAX);
        assert!(!nonzero_open.signed(&duals));

        let square_statuses = BasisStatuses {
            columns: vec![
                basis::Status::Basic,
                basis::Status::Upper,
                basis::Status::Lower,
                basis::Status::Basic,
            ],
            rows: vec![
                basis::Status::Lower,
                basis::Status::Lower,
                basis::Status::Basic,
            ],
        };
        assert!(DualCheck::new(&red, &[3, -2, -9, 4], &square_statuses, u64::MAX).holds());
        assert!(!DualCheck::new(&red, &[3, -1, -9, 4], &square_statuses, u64::MAX).holds());
    }
}
