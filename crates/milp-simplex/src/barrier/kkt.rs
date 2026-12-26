//! Regularized Newton systems solved through the normal equations with iterative refinement.
//!
//! One call solves `-D x + Aᵀy = f`, `A x = g` for a positive diagonal `D`.
//! The factor sees `D` lifted by a small primal shift and `A D⁻¹ Aᵀ` by a small dual one;
//! refinement against the unshifted system takes both back out. Columns that would fill the normal
//! equations are eliminated along with the rows instead, see [`weighted`].
//!
//! # References
//!
//! - Michael A. Saunders (1996). Cholesky-based methods for sparse least squares: The benefits of regularization. In Linear and Nonlinear Conjugate Gradient-Related Methods, SIAM, Philadelphia, pp. 92-100.

use std::sync::Arc;

use milp_core::clock;

use super::{board, dense, form, graph, kernel, numeric, order, problem, symbolic, weighted};
use crate::session;

const SITE: &&str = &"barrier::kkt";

const MAX_REFINEMENTS: u32 = 3;
const MAX_CONJUGATE_STEPS: u32 = 20;
// Conjugate-gradient steps that have to halve the residual for more to follow.
const PATIENCE: u32 = 4;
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

/// Solution of one Newton system with its [`relative`] residual.
#[derive(Clone, Debug, Default)]
pub(super) struct Solution {
    pub(super) x: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) error: f64,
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

// How many times its goal the worst entry of a residual is.
fn excess(rest: &[f64], goals: &[f64]) -> f64 {
    rest.iter().zip(goals).fold(0.0, |most: f64, (over, goal)| {
        let times = if *over == 0.0 {
            0.0
        } else if *goal <= 0.0 {
            f64::INFINITY
        } else {
            over.abs() / goal
        };
        if times.is_nan() {
            f64::INFINITY
        } else {
            most.max(times)
        }
    })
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

    /// Solves the unshifted system for `(f, g)`, refining while the residual keeps halving.
    pub(super) fn solve(
        &self,
        form: &form::Form,
        f: &[f64],
        g: &[f64],
        clock: &mut clock::DetClock,
    ) -> Result<Solution, session::InvariantError> {
        let mut local = Vec::new();
        let mut solution = self.sweep(form, f, g, &mut local, clock)?;
        let (mut over_x, mut over_y) = self.residual(form, f, g, &solution, clock)?;
        solution.error = relative((&over_x, f), (&over_y, g));

        for _ in 0..MAX_REFINEMENTS {
            if solution.error <= REFINED || !solution.error.is_finite() {
                break;
            }
            let step = self.sweep(form, &over_x, &over_y, &mut local, clock)?;
            let mut next = solution.clone();
            for (entry, step) in next.x.iter_mut().zip(&step.x) {
                *entry += step;
            }
            for (entry, step) in next.y.iter_mut().zip(&step.y) {
                *entry += step;
            }
            (over_x, over_y) = self.residual(form, f, g, &next, clock)?;
            next.error = relative((&over_x, f), (&over_y, g));
            if next.error.is_nan() || next.error >= solution.error {
                break;
            }
            let halved = next.error <= 0.5 * solution.error;
            solution = next;
            if !halved {
                break;
            }
        }
        Ok(solution)
    }

    // Solves `-W⁻¹ x + Aᵀy = f`, `A x + δy = g` for the lifted weights `W`. The columns in the
    // normal equations are eliminated beforehand, `x = W (Aᵀy - f)`; those left out are solved for
    // along with the rows, so that their own equations are held to as well.
    fn sweep(
        &self,
        form: &form::Form,
        f: &[f64],
        g: &[f64],
        local: &mut Vec<f64>,
        clock: &mut clock::DetClock,
    ) -> Result<Solution, session::InvariantError> {
        let mut weighted: Vec<f64> = f
            .iter()
            .zip(self.weights.iter())
            .map(|(f, w)| f * w)
            .collect();
        let mut rows = lifted(form, &weighted, g)?;
        let largest_row = kernel::largest(&rows);
        let goal = CONJUGATE_GOAL
            * if largest_row.is_finite() {
                largest_row.max(1e-12)
            } else {
                largest_row
            };
        let dimension = self.symbolic.dimension();
        if dimension > g.len() {
            for column in (0..dimension).filter_map(|at| self.matrix.left_out(at)) {
                *kernel::at_mut(&mut weighted, column, SITE)? = 0.0;
            }
            rows = lifted(form, &weighted, g)?;
        }
        let mut rhs = Vec::with_capacity(dimension);
        let mut goals = Vec::with_capacity(dimension);
        for (at, &vertex) in self.symbolic.order().iter().enumerate() {
            let (entry, goal) = match self.matrix.left_out(at) {
                Some(column) => {
                    let entry = kernel::at(f, column, SITE)?;
                    (entry, CONJUGATE_GOAL * (1.0 + entry.abs()))
                }
                None => (kernel::at(&rows, vertex as usize, SITE)?, goal),
            };
            rhs.push(entry);
            goals.push(goal);
        }

        let inner = self.conjugate(form, rhs, &goals, local, clock)?;
        let y = self
            .symbolic
            .position()
            .iter()
            .take(g.len())
            .map(|&at| kernel::at(&inner, at as usize, SITE))
            .collect::<Result<Vec<f64>, _>>()?;
        let mut x = problem::gather(&form.by_column, &y)?;
        for ((entry, f), weight) in x.iter_mut().zip(f).zip(self.weights.iter()) {
            *entry = weight * (*entry - f);
        }
        for (at, value) in inner.iter().enumerate() {
            if let Some(column) = self.matrix.left_out(at) {
                *kernel::at_mut(&mut x, column, SITE)? = *value;
            }
        }
        let passes = if dimension > g.len() { 3 } else { 2 };
        kernel::Step::Pass.charge(clock, kernel::ops(passes * form.by_column.nonzeros()));
        Ok(Solution { x, y, error: 0.0 })
    }

    // Conjugate gradients on the factored matrix without its lifts, preconditioned by the factor,
    // until every entry of the residual is within its goal or a few steps have not brought the
    // worst one closer. An accurate factor ends this at once; a shifted, dependent or lifted one
    // is corrected here. The matrix is indefinite, but after the first solve the equations of the
    // columns left out hold up to rounding, and on those vectors it acts like the positive
    // definite `A W Aᵀ + δI`.
    fn conjugate(
        &self,
        form: &form::Form,
        mut rest: Vec<f64>,
        goals: &[f64],
        local: &mut Vec<f64>,
        clock: &mut clock::DetClock,
    ) -> Result<Vec<f64>, session::InvariantError> {
        let mut solution = self.precondition(&rest, local, clock)?;
        let image = self.product(form, &solution, clock)?;
        // The best length along the first solve makes up for the lifts of a definite matrix. With
        // columns left out it would undo what the solve has just settled in their equations.
        let mut length = kernel::dot(&rest, &solution) / kernel::dot(&solution, &image);
        let definite = self.symbolic.dimension() == form.equations();
        if !definite || !length.is_finite() || length <= 0.0 {
            length = 1.0;
        }
        for ((entry, over), image) in solution.iter_mut().zip(&mut rest).zip(&image) {
            *entry *= length;
            *over -= length * image;
        }
        let mut best = (excess(&rest, goals), solution.clone());
        let mut mark = best.0;
        let mut step: Vec<f64> = Vec::new();
        let mut along = 0.0;
        for taken in 1..=MAX_CONJUGATE_STEPS {
            if best.0 <= 1.0 {
                break;
            }
            let next = self.precondition(&rest, local, clock)?;
            let ahead = kernel::dot(&rest, &next);
            let turn = ahead / along;
            if !ahead.is_finite() || ahead <= 0.0 || (!step.is_empty() && !turn.is_finite()) {
                break;
            }
            if step.is_empty() {
                step = next;
            } else {
                for (entry, next) in step.iter_mut().zip(&next) {
                    *entry = next + turn * *entry;
                }
            }
            along = ahead;
            let image = self.product(form, &step, clock)?;
            let length = along / kernel::dot(&step, &image);
            if !length.is_finite() || length <= 0.0 {
                break;
            }
            for ((entry, over), (step, image)) in solution
                .iter_mut()
                .zip(&mut rest)
                .zip(step.iter().zip(&image))
            {
                *entry += length * step;
                *over -= length * image;
            }
            let left = excess(&rest, goals);
            if left < best.0 {
                best.0 = left;
                best.1.clone_from(&solution);
            }
            if taken % PATIENCE == 0 {
                if !best.0.is_finite() || best.0 > 0.5 * mark {
                    break;
                }
                mark = best.0;
            }
        }
        Ok(best.1)
    }

    // The factored matrix without its lifts, in elimination order.
    fn product(
        &self,
        form: &form::Form,
        x: &[f64],
        clock: &mut clock::DetClock,
    ) -> Result<Vec<f64>, session::InvariantError> {
        let count = kernel::ops(2 * form.by_column.nonzeros() + 4 * x.len());
        kernel::Step::Pass.charge(clock, count);

        self.matrix.product((&self.weights, self.shift), x)
    }

    // Applies the inverse of the factor, in elimination order.
    fn precondition(
        &self,
        rhs: &[f64],
        local: &mut Vec<f64>,
        clock: &mut clock::DetClock,
    ) -> Result<Vec<f64>, session::InvariantError> {
        let mut inner = rhs.to_vec();
        self.factor.forward(&self.symbolic, &mut inner, local)?;
        self.factor.backward(&self.symbolic, &mut inner, local)?;
        let panels = self.symbolic.panels().len().saturating_sub(1);
        kernel::Step::Solve.charge(
            clock,
            substitution(self.symbolic.entries(), panels).saturating_add(kernel::ops(inner.len())),
        );
        Ok(inner)
    }

    fn residual(
        &self,
        form: &form::Form,
        f: &[f64],
        g: &[f64],
        solution: &Solution,
        clock: &mut clock::DetClock,
    ) -> Result<(Vec<f64>, Vec<f64>), session::InvariantError> {
        let mut over_x = problem::gather(&form.by_column, &solution.y)?;
        for (((entry, f), own), x) in over_x
            .iter_mut()
            .zip(f)
            .zip(&self.diagonal)
            .zip(&solution.x)
        {
            *entry = f - *entry + own * x;
        }
        let mut over_y = problem::gather(&form.by_row, &solution.x)?;
        for (entry, g) in over_y.iter_mut().zip(g) {
            *entry = g - *entry;
        }
        kernel::Step::Pass.charge(clock, kernel::ops(2 * form.by_column.nonzeros()));
        Ok((over_x, over_y))
    }
}

// `A x + g`.
fn lifted(form: &form::Form, x: &[f64], g: &[f64]) -> Result<Vec<f64>, session::InvariantError> {
    let mut rows = problem::gather(&form.by_row, x)?;
    for (entry, g) in rows.iter_mut().zip(g) {
        *entry += g;
    }
    Ok(rows)
}

// Columns near a bound have huge right-hand sides, so their entries are measured one by one and
// apart from the equations, whose accuracy decides whether the iterate stays primal feasible.
fn relative((over_x, f): (&[f64], &[f64]), (over_y, g): (&[f64], &[f64])) -> f64 {
    let columns = over_x.iter().zip(f).fold(0.0, |worst: f64, (over, f)| {
        kernel::max_norm(worst, over.abs() / (1.0 + f.abs()))
    });

    kernel::max_norm(
        columns,
        kernel::largest(over_y) / (1e-6 + kernel::largest(g)),
    )
}

#[cfg(test)]
mod tests {
    use milp_core::exec;

    use crate::barrier::{board, fixture, form, kernel, kkt, numeric, problem};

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
    fn refinement_removes_the_shifts_whichever_columns_are_left_out() {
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
                        let solution = solver
                            .solve(&form, &form.cost, &form.rhs, &mut clock)
                            .unwrap();
                        let error = error(&form, &diagonal, &solution, &form.rhs);

                        assert!(
                            error < 1e-7 * (1.0 + kernel::largest(&solution.x)),
                            "{rows} rows, {left_out} left out, 1e±{spread}, shift {shift}: {error}"
                        );
                    }
                }
            }
        }
    }

    // Without their slacks, most rows depend on the others, and nothing moves their residuals.
    #[test]
    fn conjugate_gradients_end_once_they_stop_gaining() {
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
        let run = |goal: f64| {
            let mut clock = fixture::clock();
            let mut local = Vec::new();
            let solution = solver
                .conjugate(&form, rhs.clone(), &[goal; 60], &mut local, &mut clock)
                .unwrap();
            let spent = clock.spent_sub_ticks();
            let image = solver.product(&form, &solution, &mut clock).unwrap();
            let rest: Vec<f64> = rhs.iter().zip(&image).map(|(b, a)| b - a).collect();

            (spent, kernel::largest(&rest))
        };
        let (once, first) = run(f64::INFINITY);
        let (stalled, last) = run(1e-9);

        assert!(solver.dependent() > 0);
        assert!(stalled > once);
        assert!(
            stalled <= 3 * u64::from(kkt::PATIENCE) * once,
            "{stalled} vs {once}"
        );
        assert!(last <= first, "{last} vs {first}");
    }

    #[test]
    fn excess_guards_zero_goal_and_zero_rhs_solve_terminates_cleanly() {
        assert_eq!(kkt::excess(&[0.0], &[0.0]), 0.0);
        assert_eq!(kkt::excess(&[1e-18], &[0.0]), f64::INFINITY);
        assert_eq!(kkt::excess(&[1.0], &[f64::INFINITY]), 0.0);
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
        let solution = solver.solve(&form, &zero_f, &zero_g, &mut clock).unwrap();
        assert_eq!(solution.error, 0.0);
    }
    // Large enough to outweigh an epoch.
    #[test]
    fn workers_that_pay_share_the_factorization_and_change_nothing() {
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
        let run = |workers: u16| {
            let mut solver = solver.clone();
            let mut clock = fixture::clock();
            let execution = exec::Execution::Dedicated(exec::WorkerCount::new(workers).unwrap());
            solver.set_hands(&board::Hands::Epochs(execution)).unwrap();
            for spread in [1, 3] {
                let ended = solver.refactor(&diagonal(&form, spread), shifts, &mut clock);
                assert_eq!(ended, Ok(numeric::Ended::Factored));
            }
            let solution = solver.solve(&form, &form.cost, &form.rhs, &mut clock);
            let solution = solution.unwrap();
            (
                solver.shares(),
                (solution.x, solution.y, clock.spent_sub_ticks()),
            )
        };
        let (shared, alone) = run(1);
        assert!(!shared);
        for workers in [2, 4, 8] {
            let (shared, together) = run(workers);
            assert!(shared, "{workers} workers");
            assert!(together == alone, "{workers} workers");
        }
    }
}
