//! Regularized Newton systems solved through the normal equations with iterative refinement.
//!
//! One call solves `-D x + Aᵀy = f`, `A x = g` for a positive diagonal `D`.
//! The factor sees `D` lifted by a small primal shift and `A D⁻¹ Aᵀ` by a small dual one;
//! refinement against the unshifted system takes both back out, by conjugate gradients on what the
//! first solve leaves. Most solves leave little enough to need none. Columns that would fill the
//! normal equations are eliminated along with the rows instead, see [`weighted`].
//!
//! # References
//!
//! - Michael A. Saunders (1996). Cholesky-based methods for sparse least squares: The benefits of regularization. In Linear and Nonlinear Conjugate Gradient-Related Methods, SIAM, Philadelphia, pp. 92-100.

mod conjugate;

use std::sync::Arc;

use milp_core::clock;
use milp_core::index::Key as _;

use super::coord::{ColIdx, PermIdx};
use super::{board, dense, form, graph, kernel, lanes, numeric, order, pass, symbolic, weighted};
use crate::session;

const SITE: &&str = &"barrier::kkt";

const MAX_REFINEMENTS: u32 = 3;
const CONJUGATE_GOAL: f64 = 1e-6;
const REFINED: f64 = 1e-9;
// What a typical interior-point step takes, refinement included: sweeps, and conjugate-gradient
// steps over all of them.
const SWEEPS: u64 = 8;
const CONJUGATE_STEPS: u64 = 16;

/// Factorization state for the normal equations of one [`form::Form`].
#[derive(Clone, Debug)]
pub(super) struct Solver {
    matrix: Arc<weighted::Weighted>,
    symbolic: Arc<symbolic::Symbolic>,
    factor: numeric::Factor,
    crew: Option<numeric::crew::Crew>,
    diagonal: Vec<f64>,
    weights: Arc<Vec<f64>>,
    // Dual shift of the current factor, kept in the inner system so it stays nonsingular.
    shift: f64,
}

/// Diagonal shifts applied before factoring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Shifts {
    pub(super) primal: f64,
    pub(super) dual: f64,
}

/// Outcome of solving a Newton system under a clock frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Solved<T> {
    Done(T),
    /// The clock frame expired.
    Expired,
}

/// Solution of one Newton system with its [`relative`] residual.
#[derive(Clone, Debug, Default)]
pub(super) struct Solution {
    pub(super) x: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) error: f64,
}

/// Right-hand sides of the columns and of the rows.
pub(super) type System<'a> = (&'a [f64], &'a [f64]);

/// The largest residuals of the columns and of the rows that do no harm, whatever the right-hand
/// sides are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Spare {
    pub(super) columns: f64,
    pub(super) rows: f64,
}

/// A solution with what it leaves of its [`System`].
struct Swept {
    solution: Solution,
    over_x: Vec<f64>,
    over_y: Vec<f64>,
}

/// Ordered and counted normal equations, before anything of the factor's size exists.
#[derive(Clone, Debug)]
pub(super) struct Analysis {
    graph: graph::Graph,
    profile: symbolic::Profile,
    kept: Vec<bool>,
}

/// Normal equations on their way to an [`Analysis`]. What a stage has done stands when it stops,
/// but for the shorter ones before and after the ordering.
#[derive(Clone, Debug, Default)]
pub(super) struct Draft {
    kept: Option<Vec<bool>>,
    graph: Option<graph::Graph>,
    ordering: Option<order::Ordering>,
}

/// How [`Draft::advance`] went.
#[derive(Debug)]
pub(super) enum Drafted {
    Counted(Box<Analysis>),
    /// The clock frame expired.
    Expired,
    /// One step takes more than the caller allows.
    Heavy,
}

impl Draft {
    /// The draft of normal equations over the `kept` columns.
    pub(super) fn keeping(kept: Vec<bool>) -> Draft {
        Draft {
            kept: Some(kept),
            ..Draft::default()
        }
    }

    /// Orders and counts the normal equations, unless one step turns out to take more than `most`
    /// charged operations first.
    pub(super) fn advance(
        &mut self,
        form: &form::Form,
        most: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Drafted, session::InvariantError> {
        let kept = match self.kept.take() {
            Some(kept) => kept,
            None => match graph::split(&form.by_row, &form.by_column, clock)? {
                Some(kept) => kept,
                None => return Ok(Drafted::Expired),
            },
        };
        let graph = match self.graph.take() {
            Some(graph) => graph,
            None => match graph::Graph::normal(&form.by_row, &form.by_column, &kept, clock)? {
                Some(graph) => graph,
                None => {
                    self.kept = Some(kept);
                    return Ok(Drafted::Expired);
                }
            },
        };
        // The factor has no fewer entries than the graph has edges.
        let through = CONJUGATE_STEPS.saturating_mul(substitution(graph.edges(), 0));
        let known = passes(kernel::ops(form.by_column.nonzeros()))
            .saturating_add(kernel::Step::Solve.price(through));
        if known > most {
            self.kept = Some(kept);
            self.graph = Some(graph);
            return Ok(Drafted::Heavy);
        }
        let mut ordering = match self.ordering.take() {
            Some(ordering) => ordering,
            None => order::Ordering::new(&graph, clock)?,
        };
        let heavy = |least| dense::least_price(least).saturating_add(known) > most;
        let progress = ordering.advance(heavy, clock)?;
        let ended = match progress {
            order::Progress::Expired => Drafted::Expired,
            order::Progress::Heavy => Drafted::Heavy,
            order::Progress::Done => {
                match symbolic::Profile::count(&graph, &ordering.order()?, clock)? {
                    Some(profile) => {
                        return Ok(Drafted::Counted(Box::new(Analysis {
                            graph,
                            profile,
                            kept,
                        })));
                    }
                    None => Drafted::Expired,
                }
            }
        };
        self.kept = Some(kept);
        self.graph = Some(graph);
        self.ordering = Some(ordering);
        Ok(ended)
    }
}

impl Analysis {
    /// Multiply-adds of one numeric factorization of the sparse part.
    pub(super) fn operations(&self) -> u64 {
        self.profile.operations()
    }

    /// Charged operations a typical interior-point step is expected to take.
    pub(super) fn step(&self, form: &form::Form) -> u64 {
        let through = substitution(self.profile.entries(), self.profile.panels());

        kernel::Step::Factor
            .price(self.profile.steps())
            .saturating_add(kernel::Step::Solve.price(CONJUGATE_STEPS.saturating_mul(through)))
            .saturating_add(passes(kernel::ops(form.by_column.nonzeros())))
    }

    /// Stores the factor's pattern, or returns `None` once the clock frame expires.
    pub(super) fn solver(
        &self,
        form: &form::Form,
        clock: &mut clock::DetClock,
    ) -> Result<Option<Solver>, session::InvariantError> {
        let Some(symbolic) = self.profile.fill(&self.graph, clock)? else {
            return Ok(None);
        };

        Ok(Some(Solver {
            matrix: Arc::new(weighted::Weighted::new(
                &form.by_column,
                &self.kept,
                &symbolic,
            )?),
            factor: numeric::Factor::new(&symbolic),
            crew: None,
            diagonal: vec![0.0; self.kept.len()],
            weights: Arc::new(vec![0.0; self.kept.len()]),
            shift: 0.0,
            symbolic: Arc::new(symbolic),
        }))
    }
}

/// Charged operations a typical interior-point step spends on passes over `nonzeros` entries.
pub(super) fn passes(nonzeros: u64) -> u64 {
    kernel::Step::Pass.price(nonzeros.saturating_mul(4 * SWEEPS + 2 * CONJUGATE_STEPS))
}

// Steps of going forward and backward through a factor.
fn substitution(entries: usize, panels: usize) -> u64 {
    symbolic::sweep(entries, panels).saturating_mul(2)
}

impl Solver {
    pub(super) fn entries(&self) -> usize {
        self.symbolic.entries()
    }

    pub(super) fn operations(&self) -> u64 {
        self.symbolic.operations()
    }

    /// Multiply-adds of one unrefined solve.
    pub(super) fn solve_operations(&self, form: &form::Form) -> u64 {
        kernel::ops(2 * self.symbolic.entries() + 6 * form.by_column.nonzeros())
    }

    /// Columns left out of the normal equations.
    pub(super) fn separated(&self, form: &form::Form) -> usize {
        self.symbolic.dimension().saturating_sub(form.equations())
    }

    pub(super) fn dependent(&self) -> u32 {
        self.factor.dependent()
    }

    /// Sets who shares the factorizations where that shortens them. Factors and work counts are
    /// the same for any number of them.
    pub(super) fn set_hands(
        &mut self,
        hands: &board::Hands,
    ) -> Result<(), session::InvariantError> {
        self.crew = numeric::crew::Crew::new(&self.symbolic, hands)?;
        Ok(())
    }

    /// Whether sharing the factorizations shortens them.
    pub(super) fn shares(&self) -> bool {
        self.crew.is_some()
    }

    /// Factors the system for `diagonal`.
    pub(super) fn refactor(
        &mut self,
        diagonal: &[f64],
        shifts: Shifts,
        clock: &mut clock::DetClock,
    ) -> Result<numeric::Ended, session::InvariantError> {
        self.diagonal.copy_from_slice(diagonal);
        self.shift = shifts.dual;
        for (weight, own) in Arc::make_mut(&mut self.weights).iter_mut().zip(diagonal) {
            *weight = 1.0 / (own + shifts.primal);
        }
        match &mut self.crew {
            Some(crew) => {
                let shared = numeric::crew::Shared {
                    symbolic: &self.symbolic,
                    matrix: &self.matrix,
                    weights: (&self.weights, shifts.dual),
                };
                crew.refactor(&mut self.factor, shared, clock)
            }
            None => self.factor.refactor(
                &self.symbolic,
                &self.matrix,
                (&self.weights, shifts.dual),
                clock,
            ),
        }
    }

    /// Solves the unshifted `system`, refining while the residual keeps halving and is more than
    /// there is to `spare`, or returns [`Solved::Expired`] if the clock frame expires.
    pub(super) fn solve(
        &self,
        form: &form::Form,
        system: System<'_>,
        spare: Spare,
        clock: &mut clock::DetClock,
    ) -> Result<Solved<Solution>, session::InvariantError> {
        let [solution] = match self.solve_each(form, [system], [spare], clock)? {
            Solved::Done(solutions) => solutions,
            Solved::Expired => return Ok(Solved::Expired),
        };

        Ok(Solved::Done(solution))
    }

    /// Does what [`Solver::solve`] does for several systems, in one pass over the factor and the
    /// matrix as far as all of them need it. Solutions and counts are those of solving them in
    /// turn; returns [`Solved::Expired`] if the clock frame expires.
    pub(super) fn solve_each<const N: usize>(
        &self,
        form: &form::Form,
        systems: [System<'_>; N],
        spare: [Spare; N],
        clock: &mut clock::DetClock,
    ) -> Result<Solved<[Solution; N]>, session::InvariantError> {
        if clock.is_frame_expired() {
            return Ok(Solved::Expired);
        }
        let mut found = match self.sweep(form, (systems, spare), None, clock)? {
            Solved::Done(found) => found,
            Solved::Expired => return Ok(Solved::Expired),
        };
        let mut open = found.each_ref().map(Swept::is_open);
        for _ in 0..MAX_REFINEMENTS {
            if !open.contains(&true) {
                break;
            }
            if clock.is_frame_expired() {
                return Ok(Solved::Expired);
            }
            if open.iter().all(|&open| open) {
                let next = match self.sweep(form, (systems, spare), Some(&found), clock)? {
                    Solved::Done(next) => next,
                    Solved::Expired => return Ok(Solved::Expired),
                };
                for ((own, open), next) in found.iter_mut().zip(&mut open).zip(next) {
                    *open = own.improve(next);
                }
                continue;
            }
            let each = systems.into_iter().zip(spare);
            for ((own, open), (system, spare)) in found.iter_mut().zip(&mut open).zip(each) {
                if *open {
                    if clock.is_frame_expired() {
                        return Ok(Solved::Expired);
                    }
                    let before = Some(std::array::from_ref(&*own));
                    let [next] = match self.sweep(form, ([system], [spare]), before, clock)? {
                        Solved::Done(next) => next,
                        Solved::Expired => return Ok(Solved::Expired),
                    };
                    *open = own.improve(next);
                }
            }
        }
        Ok(Solved::Done(found.map(|swept| swept.solution)))
    }

    // Solves `-W⁻¹ x + Aᵀy = f`, `A x + δy = g` for the lifted weights `W`, or adds to the solution
    // `before` what solving for its residual gives.
    //
    // The columns in the normal equations are eliminated beforehand, `x = W (Aᵀy - f)`; those left
    // out are solved for along with the rows, so that their own equations are held to as well.
    fn sweep<const N: usize>(
        &self,
        form: &form::Form,
        (systems, spare): ([System<'_>; N], [Spare; N]),
        before: Option<&[Swept; N]>,
        clock: &mut clock::DetClock,
    ) -> Result<Solved<[Swept; N]>, session::InvariantError> {
        let (columns, equations) = (form.cost.len(), form.equations());
        let fits = |(f, g): &System<'_>| f.len() == columns && g.len() == equations;
        let own = match before {
            Some(before) => before
                .each_ref()
                .map(|swept| (swept.over_x.as_slice(), swept.over_y.as_slice())),
            None => systems,
        };
        if !systems.iter().chain(&own).all(fits) {
            return Err(session::InvariantError { at: SITE });
        }
        let (inner, settle_passes) = match before {
            Some(_) => {
                let inner = match self.refine(form, own, spare, clock)? {
                    Solved::Done(inner) => inner,
                    Solved::Expired => return Ok(Solved::Expired),
                };
                (inner, 3)
            }
            None => {
                let rows = self.gather(form, own)?;
                for _ in 0..N {
                    kernel::Step::Pass.charge(clock, kernel::ops(form.by_column.nonzeros()));
                }
                let rhs = self.arrange(own, &rows)?;
                (self.precondition(&rhs, clock)?, 2)
            }
        };
        let y = self
            .symbolic
            .position()
            .iter()
            .take(equations)
            .map(|at| kernel::at(&inner, at.slot(), SITE))
            .collect::<Result<Vec<_>, _>>()?;

        let f = own.map(|(f, _)| f);
        let value_of = |column: ColIdx, lifted: lanes::Lanes<N>| match self.matrix.position(column)
        {
            Some(at) => kernel::at(&inner, at.slot(), SITE),
            None => {
                let weight = kernel::at(&self.weights, column.slot(), SITE)?;
                let over = lanes::minus(lifted, lanes::across(&f, column.slot())?);
                Ok(lanes::scaled(over, weight))
            }
        };
        let swept = self.settle(form, (systems, spare), before, y, value_of)?;
        for _ in 0..N {
            kernel::Step::Pass.charge(
                clock,
                kernel::ops(settle_passes * form.by_column.nonzeros()),
            );
        }
        Ok(Solved::Done(swept))
    }

    // `A W f + g` over the columns in the normal equations.
    fn gather<const N: usize>(
        &self,
        form: &form::Form,
        systems: [System<'_>; N],
    ) -> Result<Vec<lanes::Lanes<N>>, session::InvariantError> {
        let f = systems.map(|(f, _)| f);
        let mut rows = pass::product(&form.by_column, form.equations(), |column| {
            if self.matrix.position(column).is_some() {
                return Ok([0.0; N]);
            }
            self.weighted(&f, column)
        })?;
        add(&mut rows, &systems.map(|(_, g)| g))?;
        Ok(rows)
    }

    // The entries of `W f` for `column`.
    fn weighted<const N: usize>(
        &self,
        f: &[&[f64]; N],
        column: ColIdx,
    ) -> Result<lanes::Lanes<N>, session::InvariantError> {
        let weight = kernel::at(&self.weights, column.slot(), SITE)?;

        Ok(lanes::scaled(lanes::across(f, column.slot())?, weight))
    }

    // The right-hand side of the factored system in elimination order: `rows` for the equations,
    // and for the columns left out their own.
    fn arrange<const N: usize>(
        &self,
        systems: [System<'_>; N],
        rows: &[lanes::Lanes<N>],
    ) -> Result<Vec<lanes::Lanes<N>>, session::InvariantError> {
        let f = systems.map(|(f, _)| f);
        PermIdx::all()
            .zip(self.symbolic.order())
            .map(|(at, vertex)| match self.matrix.left_out(at) {
                Some(column) => lanes::across(&f, column.slot()),
                None => kernel::at(rows, vertex.slot(), SITE),
            })
            .collect()
    }

    // Solves for the multipliers of the rows and the columns left out, in elimination order, by
    // conjugate gradients.
    fn refine<const N: usize>(
        &self,
        form: &form::Form,
        systems: [System<'_>; N],
        spare: [Spare; N],
        clock: &mut clock::DetClock,
    ) -> Result<Solved<Vec<lanes::Lanes<N>>>, session::InvariantError> {
        let (rows, whole, gathered) = if self.is_separated(form) {
            let (f, g) = (systems.map(|(f, _)| f), systems.map(|(_, g)| g));
            let is_kept = |column: ColIdx| self.matrix.position(column).is_none();
            let [mut whole, mut rows] = pass::split(
                &form.by_column,
                form.equations(),
                |column| self.weighted(&f, column),
                is_kept,
            )?;
            add(&mut whole, &g)?;
            add(&mut rows, &g)?;
            (rows, Some(whole), 2)
        } else {
            (self.gather(form, systems)?, None, 1)
        };
        for _ in 0..N {
            kernel::Step::Pass.charge(clock, kernel::ops(gathered * form.by_column.nonzeros()));
        }
        let rhs = self.arrange(systems, &rows)?;
        let whole = whole.unwrap_or(rows);
        let goals = self.refine_goals(&rhs, &whole, spare);
        self.conjugate(form, rhs, &goals, clock)
    }

    // Per-equation CG tolerances, clamping rows by `spare.rows` and left-out columns by
    // `spare.columns`.
    fn refine_goals<const N: usize>(
        &self,
        rhs: &[lanes::Lanes<N>],
        whole: &[lanes::Lanes<N>],
        spare: [Spare; N],
    ) -> Vec<lanes::Lanes<N>> {
        let mut lanes = spare.into_iter().enumerate();
        let goal: lanes::Lanes<N> = std::array::from_fn(|_| {
            lanes.next().map_or(0.0, |(at, spare)| {
                let largest = lanes::lane(whole, at)
                    .fold(0.0, |norm, value| kernel::max_norm(value.abs(), norm));
                if largest.is_finite() {
                    (CONJUGATE_GOAL * largest.max(1e-12)).max(spare.rows)
                } else {
                    CONJUGATE_GOAL * largest
                }
            })
        });
        PermIdx::all()
            .zip(rhs)
            .map(|(at, entry)| match self.matrix.left_out(at) {
                Some(_) => lanes::zipped(*entry, spare.map(|s| s.columns), |entry, spare| {
                    let base = CONJUGATE_GOAL * (1.0 + entry.abs());
                    if base.is_finite() {
                        base.max(spare)
                    } else {
                        base
                    }
                }),
                None => goal,
            })
            .collect()
    }

    // The solutions with multipliers `y` and the values `value_of` gives for each column and its
    // entry of `Aᵀy`, on top of those `before`, with what they leave of the unshifted `systems`.
    fn settle<const N: usize>(
        &self,
        form: &form::Form,
        (systems, spare): ([System<'_>; N], [Spare; N]),
        before: Option<&[Swept; N]>,
        y: Vec<lanes::Lanes<N>>,
        value_of: impl Fn(ColIdx, lanes::Lanes<N>) -> Result<lanes::Lanes<N>, session::InvariantError>,
    ) -> Result<[Swept; N], session::InvariantError> {
        let f = systems.map(|(f, _)| f);
        let mut x = systems.map(|(f, _)| Vec::with_capacity(f.len()));
        let mut over_x = systems.map(|(f, _)| Vec::with_capacity(f.len()));
        let mut rows = vec![[0.0; N]; form.equations()];
        let mut push = |column: ColIdx, values: lanes::Lanes<N>, lifted: lanes::Lanes<N>| {
            let own = kernel::at(&self.diagonal, column.slot(), SITE)?;
            let over = lanes::minus(lanes::across(&f, column.slot())?, lifted);
            let over = lanes::plus(over, lanes::scaled(values, own));
            for (((x, value), over_x), over) in x.iter_mut().zip(values).zip(&mut over_x).zip(over)
            {
                x.push(value);
                over_x.push(over);
            }
            Ok(values)
        };
        let y = if let Some(before) = before {
            let own_x = before.each_ref().map(|swept| swept.solution.x.as_slice());
            let own_y = before.each_ref().map(|swept| swept.solution.y.as_slice());
            let mut whole = y.clone();
            add(&mut whole, &own_y)?;
            pass::through(&form.by_column, &y, &mut rows, |column, line, lifted| {
                let own = lanes::across(&own_x, column.slot())?;
                let values = lanes::plus(value_of(column, lifted)?, own);
                push(column, values, line.lift(&whole)?)
            })?;
            whole
        } else {
            pass::through(&form.by_column, &y, &mut rows, |column, _, lifted| {
                push(column, value_of(column, lifted)?, lifted)
            })?;
            y
        };

        let mut lanes = systems.iter().zip(spare).zip(x).zip(over_x).enumerate();
        let mut swept = [const { None }; N];
        for (into, (at, (((&(f, g), spare), x), over_x))) in swept.iter_mut().zip(&mut lanes) {
            let over_y: Vec<f64> = lanes::lane(&rows, at)
                .zip(g)
                .map(|(row, g)| g - row)
                .collect();
            *into = Some(Swept {
                solution: Solution {
                    x,
                    y: lanes::lane(&y, at).collect(),
                    error: relative((&over_x, f), (&over_y, g), spare),
                },
                over_x,
                over_y,
            });
        }
        all(swept)
    }

    // Whether columns are left out of the normal equations.
    fn is_separated(&self, form: &form::Form) -> bool {
        self.symbolic.dimension() > form.equations()
    }
}

impl Swept {
    // Whether refining may bring it closer.
    fn is_open(&self) -> bool {
        self.solution.error > REFINED && self.solution.error.is_finite()
    }

    // Takes the refined `next` if it is closer, and tells if refining it again may pay.
    fn improve(&mut self, next: Swept) -> bool {
        if next.solution.error.is_nan() || next.solution.error >= self.solution.error {
            return false;
        }
        let halved = next.solution.error <= 0.5 * self.solution.error;
        *self = next;
        halved && self.is_open()
    }
}

// Every value of `found`, all of which must be there.
fn all<T, const N: usize>(found: [Option<T>; N]) -> Result<[T; N], session::InvariantError> {
    let found: Vec<T> = found.into_iter().flatten().collect();

    <[T; N]>::try_from(found).map_err(|_| session::InvariantError { at: SITE })
}

// Adds each of `vectors` to its lane.
fn add<const N: usize>(
    entries: &mut [lanes::Lanes<N>],
    vectors: &[&[f64]; N],
) -> Result<(), session::InvariantError> {
    for (at, entry) in entries.iter_mut().enumerate() {
        *entry = lanes::plus(*entry, lanes::across(vectors, at)?);
    }
    Ok(())
}

// Columns near a bound have huge right-hand sides, so their entries are measured one by one and
// apart from the equations, whose accuracy decides whether the iterate stays primal feasible. What
// there is to spare counts as nothing.
fn relative((over_x, f): (&[f64], &[f64]), (over_y, g): (&[f64], &[f64]), spare: Spare) -> f64 {
    let columns = over_x.iter().zip(f).fold(0.0, |worst: f64, (over, f)| {
        let over = over.abs();
        let harm = if over <= spare.columns { 0.0 } else { over };
        kernel::max_norm(worst, harm / (1.0 + f.abs()))
    });
    let rows = kernel::largest(over_y);
    let harm = if rows <= spare.rows { 0.0 } else { rows };

    kernel::max_norm(columns, harm / (1e-6 + kernel::largest(g)))
}

#[cfg(test)]
mod tests {
    use milp_core::exec;

    use crate::barrier::{board, fixture, form, kernel, kkt, numeric, problem};

    const NONE: kkt::Spare = kkt::Spare {
        columns: 0.0,
        rows: 0.0,
    };

    fn planted(rows: usize, dense: usize) -> form::Form {
        posed(fixture::Planted {
            rows,
            columns: 2 * rows,
            dense,
            seed: 11,
        })
    }

    fn posed(planted: fixture::Planted) -> form::Form {
        let program = planted.program();
        let problem = problem::Problem::read(&program.model, program.objective).unwrap();

        form::Form::new(&problem, form::Pose::Primal).unwrap()
    }

    // Diagonals spread over `10^±spread`, as they are near an optimal vertex.
    fn diagonal(form: &form::Form, spread: i32) -> Vec<f64> {
        (0..form.cost.len())
            .map(|column| 10.0_f64.powi((column as i32 * 7) % (2 * spread + 1) - spread))
            .collect()
    }

    // Largest residual of the unshifted system over the right-hand side, computed from scratch.
    fn error(form: &form::Form, diagonal: &[f64], solution: &kkt::Solution, g: &[f64]) -> f64 {
        let lifted = problem::gather(&form.by_column, &solution.y).unwrap();
        let columns = lifted
            .iter()
            .zip(diagonal)
            .zip(&solution.x)
            .zip(&form.cost)
            .fold(0.0, |most: f64, (((lifted, own), x), f)| {
                most.max((lifted - own * x - f).abs())
            });
        let rows = problem::gather(&form.by_row, &solution.x)
            .unwrap()
            .iter()
            .zip(g)
            .fold(0.0, |most: f64, (row, g)| most.max((row - g).abs()));

        columns.max(rows)
    }

    // From the dense columns alone up to every column there is, and with them the slack or free
    // column that gave a row a pivot of its own.
    #[test]
    fn refinement_removes_the_shifts_whichever_columns_are_left_out() -> Result<(), &'static str> {
        for (rows, dense) in [(30, 0), (300, 0), (30, 3), (300, 3)] {
            let form = planted(rows, dense);
            for longest in [rows / 2, 2, 1, 0] {
                let kept: Vec<bool> = (0..form.by_column.count())
                    .map(|column| form.by_column.length(column).unwrap() <= longest)
                    .collect();
                let left_out = kept.iter().filter(|&&keep| !keep).count();
                for spread in [1, 3] {
                    for shift in [0.0, 1e-10, 1e-6] {
                        let mut clock = fixture::clock();
                        let diagonal = diagonal(&form, spread);
                        let shifts = kkt::Shifts {
                            primal: shift,
                            dual: shift,
                        };
                        let mut solver = fixture::solver(&form, &kept, &mut clock);
                        assert_eq!(solver.separated(&form), left_out);
                        assert_eq!(
                            solver.refactor(&diagonal, shifts, &mut clock),
                            Ok(numeric::Ended::Factored)
                        );
                        let kkt::Solved::Done(solution) = solver
                            .solve(&form, (&form.cost, &form.rhs), NONE, &mut clock)
                            .unwrap()
                        else {
                            return Err("unexpected frame expiration");
                        };
                        let error = error(&form, &diagonal, &solution, &form.rhs);

                        assert!(
                            error < 1e-7 * (1.0 + kernel::largest(&solution.x)),
                            "{rows} rows, {left_out} left out, 1e±{spread}, shift {shift}: {error}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_residual_within_the_spare_is_not_refined() -> Result<(), &'static str> {
        for dense in [0, 3] {
            let form = planted(300, dense);
            let mut clock = fixture::clock();
            let diagonal = diagonal(&form, 1);
            let shifts = kkt::Shifts {
                primal: 1e-4,
                dual: 1e-4,
            };
            let kept = vec![true; form.cost.len()];
            let mut solver = fixture::solver(&form, &kept, &mut clock);
            solver.refactor(&diagonal, shifts, &mut clock).unwrap();
            let mut run = |spare| -> Result<(f64, u64), &'static str> {
                let began = clock.spent_sub_ticks();
                let system = (&*form.cost, &*form.rhs);
                let kkt::Solved::Done(solution) =
                    solver.solve(&form, system, spare, &mut clock).unwrap()
                else {
                    return Err("unexpected frame expiration");
                };
                let error = error(&form, &diagonal, &solution, &form.rhs);
                Ok((error, clock.spent_sub_ticks() - began))
            };
            let (strict, dear) = run(NONE)?;
            let (left, _) = run(kkt::Spare {
                columns: f64::MAX,
                rows: f64::MAX,
            })?;
            let (same, cheap) = run(kkt::Spare {
                columns: left,
                rows: left,
            })?;
            let (less, _) = run(kkt::Spare {
                columns: left / 10.0,
                rows: left / 10.0,
            })?;

            assert!(strict < left / 10.0, "{dense} dense: {strict} of {left}");
            assert!(cheap < dear, "{dense} dense: {cheap} of {dear}");
            assert_eq!(same, left, "{dense} dense");
            assert!(less <= left / 10.0, "{dense} dense: {less} of {left}");
        }
        Ok(())
    }

    // The second system is refined more often than the first, and the third not at all.
    #[test]
    fn systems_solved_together_give_and_cost_what_each_does_alone() -> Result<(), &'static str> {
        for dense in [0, 3] {
            let form = planted(300, dense);
            let count = form.by_column.count();
            let kept: Vec<bool> = (0..count)
                .map(|column| dense == 0 || form.by_column.length(column).unwrap() <= 150)
                .collect();
            let shifts = kkt::Shifts {
                primal: 1e-6,
                dual: 1e-6,
            };
            let mut solver = fixture::solver(&form, &kept, &mut fixture::clock());
            solver
                .refactor(&diagonal(&form, 3), shifts, &mut fixture::clock())
                .unwrap();
            let steep: Vec<f64> = (0..count).map(|at| 1e4_f64.powi(at as i32 % 3)).collect();
            let (zero_f, zero_g) = (vec![0.0; form.cost.len()], vec![0.0; form.rhs.len()]);
            let systems = [
                (form.cost.as_slice(), form.rhs.as_slice()),
                (steep.as_slice(), form.rhs.as_slice()),
                (zero_f.as_slice(), zero_g.as_slice()),
            ];
            let bits = |solution: &kkt::Solution| -> Vec<u64> {
                let entries = solution.x.iter().chain(&solution.y);
                entries
                    .chain([&solution.error])
                    .map(|v| v.to_bits())
                    .collect()
            };
            let mut together = fixture::clock();
            let kkt::Solved::Done(found) = solver
                .solve_each(&form, systems, [NONE; 3], &mut together)
                .unwrap()
            else {
                return Err("unexpected frame expiration");
            };
            let mut alone = fixture::clock();
            let mut costs = Vec::new();
            for (found, (f, g)) in found.iter().zip(systems) {
                let began = alone.spent_sub_ticks();
                let kkt::Solved::Done(known) =
                    solver.solve(&form, (f, g), NONE, &mut alone).unwrap()
                else {
                    return Err("unexpected frame expiration");
                };
                costs.push(alone.spent_sub_ticks() - began);
                assert_eq!(bits(found), bits(&known), "{dense} dense");
            }

            assert_eq!(together.spent_sub_ticks(), alone.spent_sub_ticks());
            assert!(
                costs.iter().any(|cost| costs.first() != Some(cost)),
                "{costs:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_system_of_another_shape_is_refused() {
        let form = planted(12, 0);
        let kept = vec![true; form.cost.len()];
        let solver = fixture::solver(&form, &kept, &mut fixture::clock());
        let short = form.cost.get(1..).unwrap();

        assert!(
            solver
                .solve(&form, (short, &form.rhs), NONE, &mut fixture::clock())
                .is_err()
        );
        assert!(
            solver
                .solve(&form, (&form.cost, &[]), NONE, &mut fixture::clock())
                .is_err()
        );
    }

    // Without their slacks, most rows depend on the others, and nothing moves their residuals.
    #[test]
    fn conjugate_gradients_end_once_they_stop_gaining() -> Result<(), &'static str> {
        let form = posed(fixture::Planted {
            rows: 60,
            columns: 20,
            dense: 0,
            seed: 11,
        });
        let count = form.by_column.count();
        let diagonal: Vec<f64> = (0..count)
            .map(|column| match form.by_column.length(column) {
                Some(0 | 1) => 1e40,
                _ => 1.0,
            })
            .collect();
        let shifts = kkt::Shifts {
            primal: 0.0,
            dual: 0.0,
        };
        let kept = vec![true; diagonal.len()];
        let mut solver = fixture::solver(&form, &kept, &mut fixture::clock());
        solver
            .refactor(&diagonal, shifts, &mut fixture::clock())
            .unwrap();
        let rhs: Vec<f64> = (0..60_i32).map(|row| f64::from(row % 7 - 3)).collect();
        let run = |goal: f64| -> Result<(u64, f64), &'static str> {
            let mut clock = fixture::clock();
            let (single, _) = rhs.as_chunks::<1>();
            let kkt::Solved::Done(solution) = solver
                .conjugate(&form, single.to_vec(), &[[goal]; 60], &mut clock)
                .unwrap()
            else {
                return Err("unexpected frame expiration");
            };
            let spent = clock.spent_sub_ticks();
            let image = solver.product(&form, &solution, &mut clock).unwrap();
            let rest: Vec<f64> = rhs.iter().zip(&image).map(|(b, [a])| b - a).collect();

            Ok((spent, kernel::largest(&rest)))
        };
        let (once, first) = run(f64::INFINITY)?;
        let (stalled, last) = run(1e-9)?;

        assert!(solver.dependent() > 0);
        assert!(stalled > once);
        assert!(
            stalled <= 3 * u64::from(kkt::conjugate::PATIENCE) * once,
            "{stalled} vs {once}"
        );
        assert!(last <= first, "{last} vs {first}");
        Ok(())
    }

    #[test]
    fn left_out_column_cg_goals_are_clamped_by_spare_columns() {
        let form = planted(60, 3);
        let kept: Vec<bool> = (0..form.by_column.count())
            .map(|column| form.by_column.length(column).unwrap() <= 30)
            .collect();
        let mut clock = fixture::clock();
        let solver = fixture::solver(&form, &kept, &mut clock);
        assert!(solver.separated(&form) > 0);

        let dim = solver.symbolic.dimension();
        let rhs = vec![[1.0, 2.0]; dim];
        let whole = vec![[1.0, 2.0]; form.equations()];
        let spare = [
            kkt::Spare {
                columns: 1e-2,
                rows: 1e-3,
            },
            kkt::Spare {
                columns: 0.0,
                rows: 0.0,
            },
        ];
        let goals = solver.refine_goals(&rhs, &whole, spare);
        let mut saw_left_out = false;
        let mut saw_row = false;
        for (at, [first, second]) in kkt::PermIdx::all().zip(goals) {
            if solver.matrix.left_out(at).is_some() {
                saw_left_out = true;
                assert_eq!(first, 1e-2);
                assert_eq!(second, kkt::CONJUGATE_GOAL * (1.0 + 2.0));
            } else {
                saw_row = true;
                assert_eq!(first, 1e-3);
                assert_eq!(second, kkt::CONJUGATE_GOAL * 2.0);
            }
        }
        assert!(saw_left_out && saw_row);
    }

    #[test]
    fn excess_guards_zero_goal_and_zero_rhs_solve_terminates_cleanly() -> Result<(), &'static str> {
        assert_eq!(
            kkt::conjugate::excess([0.0].into_iter(), [0.0].into_iter()),
            0.0
        );
        assert_eq!(
            kkt::conjugate::excess([1e-18].into_iter(), [0.0].into_iter()),
            f64::INFINITY
        );
        assert_eq!(
            kkt::conjugate::excess([1.0].into_iter(), [f64::INFINITY].into_iter()),
            0.0
        );
        let form = planted(12, 0);
        let kept = vec![true; form.by_column.count() as usize];
        let diagonal = vec![1.0; form.cost.len()];
        let mut clock = fixture::clock();
        let mut solver = fixture::solver(&form, &kept, &mut clock);
        assert_eq!(
            solver
                .refactor(
                    &diagonal,
                    kkt::Shifts {
                        primal: 1e-10,
                        dual: 1e-10,
                    },
                    &mut clock,
                )
                .unwrap(),
            numeric::Ended::Factored
        );
        let zero_f = vec![0.0; form.cost.len()];
        let zero_g = vec![0.0; form.rhs.len()];
        let kkt::Solved::Done(solution) = solver
            .solve(&form, (&zero_f, &zero_g), NONE, &mut clock)
            .unwrap()
        else {
            return Err("unexpected frame expiration");
        };
        assert_eq!(solution.error, 0.0);
        Ok(())
    }

    #[test]
    fn solve_each_returns_expired_at_entry_for_zero_frame() -> Result<(), &'static str> {
        let form = planted(12, 0);
        let kept = vec![true; form.cost.len()];
        let diagonal = vec![1.0; form.cost.len()];
        let shifts = kkt::Shifts {
            primal: 1e-6,
            dual: 1e-6,
        };
        let mut setup = fixture::clock();
        let mut solver = fixture::solver(&form, &kept, &mut setup);
        assert_eq!(
            solver.refactor(&diagonal, shifts, &mut setup),
            Ok(numeric::Ended::Factored)
        );
        let system = (&*form.cost, &*form.rhs);

        let mut clock = fixture::clock();
        let mut frame = clock.push_stop_frame_sub_ticks(0);
        let ended = solver
            .solve_each(&form, [system], [NONE], frame.clock_mut())
            .unwrap();
        let spent = frame.finish();
        assert!(matches!(ended, kkt::Solved::Expired));
        assert_eq!(spent, 0);
        Ok(())
    }

    #[test]
    fn solve_stops_and_charges_work_when_frame_expires() -> Result<(), &'static str> {
        let form = planted(300, 3);
        let kept = vec![true; form.cost.len()];
        let diagonal = diagonal(&form, 3);
        let shifts = kkt::Shifts {
            primal: 1e-4,
            dual: 1e-4,
        };
        let mut setup = fixture::clock();
        let mut solver = fixture::solver(&form, &kept, &mut setup);
        assert_eq!(
            solver.refactor(&diagonal, shifts, &mut setup),
            Ok(numeric::Ended::Factored)
        );
        let system = (&*form.cost, &*form.rhs);

        let mut unlimited = fixture::clock();
        let kkt::Solved::Done(_) = solver.solve(&form, system, NONE, &mut unlimited).unwrap()
        else {
            return Err("unexpected frame expiration without frame cap");
        };
        let full = unlimited.spent_sub_ticks();

        // A tiny stop frame expires right after the initial sweep, still charging its work.
        let mut tight = fixture::clock();
        let mut frame = tight.push_stop_frame_sub_ticks(1);
        let ended = solver
            .solve(&form, system, NONE, frame.clock_mut())
            .unwrap();
        let spent_tight = frame.finish();
        assert!(matches!(ended, kkt::Solved::Expired));
        assert!(
            spent_tight > 0 && spent_tight < full,
            "{spent_tight} of {full}"
        );

        // A mid-sized stop frame expires inside refinement/CG, charging work before stopping.
        let mut mid = fixture::clock();
        let mut frame = mid.push_stop_frame_sub_ticks(spent_tight.saturating_add(1));
        let ended = solver
            .solve(&form, system, NONE, frame.clock_mut())
            .unwrap();
        let spent_mid = frame.finish();
        assert!(matches!(ended, kkt::Solved::Expired));
        assert!(
            spent_mid > spent_tight && spent_mid < full,
            "{spent_mid} vs {spent_tight}..{full}"
        );
        Ok(())
    }

    // Large enough to outweigh an epoch.
    #[test]
    fn workers_that_pay_share_the_factorization_and_change_nothing() -> Result<(), &'static str> {
        let planted = fixture::Planted {
            rows: 30_000,
            columns: 60_000,
            dense: 0,
            seed: 4,
        };
        let program = planted.banded(12);
        let problem = problem::Problem::read(&program.model, program.objective).unwrap();
        let form = form::Form::new(&problem, form::Pose::Primal).unwrap();
        let kept = vec![true; form.by_column.count() as usize];
        let shifts = kkt::Shifts {
            primal: 1e-10,
            dual: 1e-10,
        };
        let solver = fixture::solver(&form, &kept, &mut fixture::clock());
        type Outcome = (Vec<f64>, Vec<f64>, u64);
        let run = |workers: u16| -> Result<(bool, Outcome), &'static str> {
            let mut solver = solver.clone();
            let mut clock = fixture::clock();
            let execution = exec::Execution::Dedicated(exec::WorkerCount::new(workers).unwrap());
            solver.set_hands(&board::Hands::Epochs(execution)).unwrap();
            for spread in [1, 3] {
                let ended = solver.refactor(&diagonal(&form, spread), shifts, &mut clock);
                assert_eq!(ended, Ok(numeric::Ended::Factored));
            }
            let kkt::Solved::Done(solution) = solver
                .solve(&form, (&form.cost, &form.rhs), NONE, &mut clock)
                .unwrap()
            else {
                return Err("unexpected frame expiration");
            };
            Ok((
                solver.shares(),
                (solution.x, solution.y, clock.spent_sub_ticks()),
            ))
        };
        let (shared, alone) = run(1)?;
        assert!(!shared);
        for workers in [2, 4, 8] {
            let (shared, together) = run(workers)?;
            assert!(shared, "{workers} workers");
            assert!(together == alone, "{workers} workers");
        }
        Ok(())
    }
}
