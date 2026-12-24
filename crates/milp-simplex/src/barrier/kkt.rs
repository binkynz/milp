//! Regularized Newton systems solved through the normal equations with iterative refinement.
//!
//! One call solves `-D x + Aᵀy = f`, `A x = g` for a positive diagonal `D`.
//! The factor sees `D` lifted by a small primal shift and `A D⁻¹ Aᵀ` by a small dual one;
//! refinement against the unshifted system takes both back out.
//!
//! # References
//!
//! - Michael A. Saunders (1996). Cholesky-based methods for sparse least squares: The benefits of regularization. In Linear and Nonlinear Conjugate Gradient-Related Methods, SIAM, Philadelphia, pp. 92-100.

use milp_core::clock;

use super::{dense, form, graph, kernel, numeric, order, problem, schur, symbolic, weighted};
use crate::session;

const SITE: &&str = &"barrier::kkt";

const MAX_REFINEMENTS: u32 = 3;
const MAX_CONJUGATE_STEPS: u32 = 20;
const CONJUGATE_GOAL: f64 = 1e-6;
const REFINED: f64 = 1e-9;
// What a typical interior-point step takes, refinement included: sweeps, and conjugate-gradient
// steps over all of them.
const SWEEPS: u64 = 8;
const CONJUGATE_STEPS: u64 = 16;

/// Factorization state for the normal equations of one [`form::Form`].
#[derive(Clone, Debug)]
pub(super) struct Solver {
    matrix: weighted::Weighted,
    symbolic: symbolic::Symbolic,
    factor: numeric::Factor,
    border: schur::Border,
    diagonal: Vec<f64>,
    weights: Vec<f64>,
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
    /// Orders and counts the normal equations over the `kept` columns, unless one step turns out to
    /// take more than `most` charged operations first.
    pub(super) fn advance(
        &mut self,
        form: &form::Form,
        kept: &[bool],
        most: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Drafted, session::InvariantError> {
        let graph = match self.graph.take() {
            Some(graph) => graph,
            None => match graph::Graph::normal(&form.by_row, &form.by_column, kept, clock)? {
                Some(graph) => graph,
                None => return Ok(Drafted::Expired),
            },
        };
        // The factor has no fewer entries than the graph has edges.
        let through = CONJUGATE_STEPS.saturating_mul(substitution(graph.edges(), 0));
        let known = passes(kernel::ops(form.by_column.nonzeros()))
            .saturating_add(kernel::Step::Solve.price(through));
        if known > most {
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
                            kept: kept.to_vec(),
                        })));
                    }
                    None => Drafted::Expired,
                }
            }
        };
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
        let width = self.kept.iter().filter(|&&kept| !kept).count();
        let dimension = form.equations();
        let products = (1..=width).fold(0_u64, |total, count| {
            total.saturating_add(schur::products(count, dimension))
        });
        let through = substitution(self.profile.entries(), self.profile.panels());
        let border = kernel::ops(width)
            .saturating_mul(kernel::ops(dimension))
            .saturating_mul(2);
        let solves = (kernel::ops(width).saturating_mul(through) / 2)
            .saturating_add(CONJUGATE_STEPS.saturating_mul(through.saturating_add(border)));

        kernel::Step::Factor
            .price(self.profile.steps().saturating_add(products))
            .saturating_add(kernel::Step::Solve.price(solves))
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
            matrix: weighted::Weighted::new(&form.by_column, &self.kept, &symbolic)?,
            factor: numeric::Factor::new(&symbolic),
            border: schur::Border::new(&self.kept, &symbolic)?,
            diagonal: vec![0.0; self.kept.len()],
            weights: vec![0.0; self.kept.len()],
            shift: 0.0,
            symbolic,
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

fn solve_operations(form: &form::Form, entries: usize, border: usize) -> u64 {
    let border = 2 * border * form.equations();

    kernel::ops(2 * entries + 6 * form.by_column.nonzeros() + border)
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
        solve_operations(form, self.symbolic.entries(), self.border.width())
    }

    pub(super) fn separated(&self) -> usize {
        self.border.width()
    }

    pub(super) fn dependent(&self) -> u32 {
        self.factor.dependent()
    }

    /// Factors the system for `diagonal`.
    pub(super) fn refactor(
        &mut self,
        form: &form::Form,
        diagonal: &[f64],
        shifts: Shifts,
        clock: &mut clock::DetClock,
    ) -> Result<numeric::Ended, session::InvariantError> {
        self.diagonal.copy_from_slice(diagonal);
        self.shift = shifts.dual;
        for (weight, own) in self.weights.iter_mut().zip(diagonal) {
            *weight = 1.0 / (own + shifts.primal);
        }
        let mut lifts = vec![shifts.dual; form.equations()];
        self.border
            .lift(&form.by_column, &self.symbolic, &self.weights, &mut lifts)?;
        let ended =
            self.factor
                .refactor(&self.symbolic, &self.matrix, &self.weights, &lifts, clock)?;
        if ended != numeric::Ended::Factored {
            return Ok(ended);
        }
        self.border.refactor(
            &form.by_column,
            &self.symbolic,
            &self.factor,
            &self.weights,
            clock,
        )
    }

    /// Solves the unshifted system for `(f, g)`, refining while the residual keeps halving.
    pub(super) fn solve(
        &self,
        form: &form::Form,
        f: &[f64],
        g: &[f64],
        clock: &mut clock::DetClock,
    ) -> Result<Solution, session::InvariantError> {
        let mut solution = self.sweep(form, f, g, clock)?;
        let (mut over_x, mut over_y) = self.residual(form, f, g, &solution, clock)?;
        solution.error = relative((&over_x, f), (&over_y, g));

        for _ in 0..MAX_REFINEMENTS {
            if solution.error <= REFINED || !solution.error.is_finite() {
                break;
            }
            let step = self.sweep(form, &over_x, &over_y, clock)?;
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

    // Solves `(A W Aᵀ) y = g + A W f` and recovers `x = W (Aᵀy - f)`.
    fn sweep(
        &self,
        form: &form::Form,
        f: &[f64],
        g: &[f64],
        clock: &mut clock::DetClock,
    ) -> Result<Solution, session::InvariantError> {
        let weighted: Vec<f64> = f.iter().zip(&self.weights).map(|(f, w)| f * w).collect();
        let mut rhs = problem::gather(&form.by_row, &weighted)?;
        for (entry, g) in rhs.iter_mut().zip(g) {
            *entry += g;
        }
        let y = self.conjugate(form, rhs, clock)?;

        let mut x = problem::gather(&form.by_column, &y)?;
        for ((entry, f), weight) in x.iter_mut().zip(f).zip(&self.weights) {
            *entry = weight * (*entry - f);
        }
        kernel::Step::Pass.charge(clock, kernel::ops(2 * form.by_column.nonzeros()));
        Ok(Solution { x, y, error: 0.0 })
    }

    // Conjugate gradients on `A W Aᵀ` preconditioned by the factor. An accurate factor ends this
    // after one step; a shifted, dependent or ill-conditioned bordered one is corrected here.
    fn conjugate(
        &self,
        form: &form::Form,
        mut rest: Vec<f64>,
        clock: &mut clock::DetClock,
    ) -> Result<Vec<f64>, session::InvariantError> {
        let mut y = vec![0.0; rest.len()];
        let goal = CONJUGATE_GOAL * kernel::largest(&rest);
        let mut step = self.precondition(&rest, clock)?;
        let mut along = kernel::dot(&rest, &step);
        for _ in 0..MAX_CONJUGATE_STEPS {
            let mut image = problem::gather(&form.by_column, &step)?;
            for (entry, weight) in image.iter_mut().zip(&self.weights) {
                *entry *= weight;
            }
            let mut image = problem::gather(&form.by_row, &image)?;
            for (entry, step) in image.iter_mut().zip(&step) {
                *entry += self.shift * step;
            }
            kernel::Step::Pass.charge(
                clock,
                kernel::ops(2 * form.by_column.nonzeros() + 4 * y.len()),
            );
            let length = along / kernel::dot(&step, &image);
            if !length.is_finite() || length <= 0.0 {
                break;
            }
            for ((entry, over), (step, image)) in
                y.iter_mut().zip(&mut rest).zip(step.iter().zip(&image))
            {
                *entry += length * step;
                *over -= length * image;
            }
            if kernel::largest(&rest) <= goal {
                break;
            }
            let next = self.precondition(&rest, clock)?;
            let ahead = kernel::dot(&rest, &next);
            let turn = ahead / along;
            if !turn.is_finite() || ahead <= 0.0 {
                break;
            }
            along = ahead;
            for (entry, next) in step.iter_mut().zip(&next) {
                *entry = next + turn * *entry;
            }
        }
        Ok(y)
    }

    // Applies the inverse of the factored matrix.
    fn precondition(
        &self,
        rhs: &[f64],
        clock: &mut clock::DetClock,
    ) -> Result<Vec<f64>, session::InvariantError> {
        let mut inner = self
            .symbolic
            .order()
            .iter()
            .map(|&row| kernel::at(rhs, row as usize, SITE))
            .collect::<Result<Vec<f64>, _>>()?;
        self.factor.forward(&self.symbolic, &mut inner)?;
        if self.border.width() > 0 {
            self.border.correct(&self.factor, &mut inner)?;
        }
        self.factor.backward(&self.symbolic, &mut inner)?;
        let border = kernel::ops(self.border.width())
            .saturating_mul(kernel::ops(inner.len()))
            .saturating_mul(2);
        kernel::Step::Solve.charge(
            clock,
            substitution(
                self.symbolic.entries(),
                self.symbolic.panels().len().saturating_sub(1),
            )
            .saturating_add(kernel::ops(inner.len()))
            .saturating_add(border),
        );
        self.symbolic
            .position()
            .iter()
            .map(|&at| kernel::at(&inner, at as usize, SITE))
            .collect()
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
    use crate::barrier::{fixture, form, kernel, kkt, numeric, problem};

    fn planted(rows: usize, dense: usize) -> form::Form {
        let program = fixture::Planted {
            rows,
            columns: 2 * rows,
            dense,
            seed: 11,
        }
        .program();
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

    #[test]
    fn refinement_removes_the_shifts_with_and_without_a_border() {
        for (rows, dense) in [(30, 0), (300, 0), (30, 3), (300, 3)] {
            let form = planted(rows, dense);
            let dense_line = |column: u32| form.by_column.length(column).unwrap() > rows / 2;
            let kept: Vec<bool> = (0..form.by_column.count())
                .map(|column| !dense_line(column))
                .collect();
            for spread in [1, 3] {
                for shift in [0.0, 1e-10, 1e-6] {
                    let mut clock = fixture::clock();
                    let diagonal = diagonal(&form, spread);
                    let shifts = kkt::Shifts {
                        primal: shift,
                        dual: shift,
                    };
                    let mut solver = fixture::solver(&form, &kept, &mut clock);
                    assert_eq!(solver.separated() > 0, dense > 0);
                    assert_eq!(
                        solver.refactor(&form, &diagonal, shifts, &mut clock),
                        Ok(numeric::Ended::Factored)
                    );
                    let solution = solver
                        .solve(&form, &form.cost, &form.rhs, &mut clock)
                        .unwrap();
                    let error = error(&form, &diagonal, &solution, &form.rhs);

                    assert!(
                        error < 1e-7 * (1.0 + kernel::largest(&solution.x)),
                        "{rows} rows, {dense} dense, 1e±{spread}, shift {shift}: {error}"
                    );
                }
            }
        }
    }
}
