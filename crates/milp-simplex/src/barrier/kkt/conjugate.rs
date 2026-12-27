//! Conjugate gradients on the normal equations, preconditioned by their factor.

use milp_core::clock;

use crate::barrier::{form, kernel, kkt, lanes};
use crate::session;

const SITE: &&str = &"barrier::kkt::conjugate";

const MAX_CONJUGATE_STEPS: u32 = 20;
/// Steps that have to halve the residual for more to follow.
pub(super) const PATIENCE: u32 = 4;

// The factored matrix without its lifts, or the inverse of its factor.
#[derive(Clone, Copy)]
enum Operator {
    Matrix,
    Preconditioner,
}

// A solution on its way, with an entry of its residual still above its goal.
struct Descent {
    // How many times its goal the worst entry was when last checked for a gain.
    mark: f64,
    // The best solution met, by the same measure.
    best: (f64, Vec<f64>),
    solution: Vec<f64>,
    rest: Vec<f64>,
    goals: Vec<f64>,
    // The direction taken last, empty before the first.
    step: Vec<f64>,
    // Inner product of the residual before that step with its preconditioned self.
    along: f64,
}

impl Descent {
    // Turns to the next direction, from the preconditioned residual. Tells if there is one.
    fn turn(&mut self, next: Vec<f64>) -> bool {
        let ahead = kernel::dot(&self.rest, &next);
        let turn = ahead / self.along;
        let first = self.step.is_empty();
        if !ahead.is_finite() || ahead <= 0.0 || (!first && !turn.is_finite()) {
            return false;
        }
        if first {
            self.step = next;
        } else {
            for (entry, next) in self.step.iter_mut().zip(&next) {
                *entry = next + turn * *entry;
            }
        }
        self.along = ahead;
        true
    }

    // Goes along the direction, whose image is given, as step number `taken`. Tells if another
    // may pay.
    fn advance(&mut self, image: &[f64], taken: u32) -> bool {
        let length = self.along / kernel::dot(&self.step, image);
        if !length.is_finite() || length <= 0.0 {
            return false;
        }
        for ((entry, over), (step, image)) in self
            .solution
            .iter_mut()
            .zip(&mut self.rest)
            .zip(self.step.iter().zip(image))
        {
            *entry += length * step;
            *over -= length * image;
        }
        let left = excess(self.rest.iter().copied(), self.goals.iter().copied());
        if left < self.best.0 {
            self.best.0 = left;
            self.best.1.clone_from(&self.solution);
        }
        if taken.is_multiple_of(PATIENCE) {
            if !self.best.0.is_finite() || self.best.0 > 0.5 * self.mark {
                return false;
            }
            self.mark = self.best.0;
        }
        self.best.0 > 1.0
    }
}

impl kkt::Solver {
    // Conjugate gradients on the factored matrix without its lifts, preconditioned by the factor,
    // until every entry of the residual is within its goal or a few steps have not brought the
    // worst one closer. A shifted, dependent or lifted factor is corrected here. The matrix is
    // indefinite, but after the first solve the equations of the columns left out hold up to
    // rounding, and on those vectors it acts like the positive definite `A W Aᵀ + δI`.
    pub(super) fn conjugate<const N: usize>(
        &self,
        form: &form::Form,
        mut rest: Vec<lanes::Lanes<N>>,
        goals: &[lanes::Lanes<N>],
        clock: &mut clock::DetClock,
    ) -> Result<kkt::Solved<Vec<lanes::Lanes<N>>>, session::InvariantError> {
        let mut solution = self.precondition(&rest, clock)?;
        let image = self.product(form, &solution, clock)?;
        // The best length along the first solve makes up for the lifts of a definite matrix. With
        // columns left out it would undo what the solve has just settled in their equations.
        let mut length = [1.0; N];
        if !self.is_separated(form) {
            let ahead = lanes::dots(&rest, &solution);
            length = lanes::zipped(ahead, lanes::dots(&solution, &image), |ahead, along| {
                let length = ahead / along;
                if length.is_finite() && length > 0.0 {
                    length
                } else {
                    1.0
                }
            });
        }
        let product = |left, right| lanes::zipped(left, right, |left, right| left * right);
        for ((entry, over), image) in solution.iter_mut().zip(&mut rest).zip(&image) {
            *entry = product(*entry, length);
            *over = lanes::minus(*over, product(length, *image));
        }

        let descents = std::array::from_fn(|lane| {
            let goals = lanes::lane(goals, lane);
            let left = excess(lanes::lane(&rest, lane), goals.clone());
            // Most solves end here, before anything is copied.
            (left > 1.0).then(|| Descent {
                mark: left,
                best: (left, lanes::lane(&solution, lane).collect()),
                solution: lanes::lane(&solution, lane).collect(),
                rest: lanes::lane(&rest, lane).collect(),
                goals: goals.collect(),
                step: Vec::new(),
                along: 0.0,
            })
        });
        match self.descend(form, descents, &mut solution, clock)? {
            kkt::Solved::Done(()) => Ok(kkt::Solved::Done(solution)),
            kkt::Solved::Expired => Ok(kkt::Solved::Expired),
        }
    }

    // Goes on from the first solutions until no lane gains any more, and puts the best ones met in
    // their lanes of `solution`.
    fn descend<const N: usize>(
        &self,
        form: &form::Form,
        mut descents: [Option<Descent>; N],
        solution: &mut [lanes::Lanes<N>],
        clock: &mut clock::DetClock,
    ) -> Result<kkt::Solved<()>, session::InvariantError> {
        let mut open = descents.each_ref().map(Option::is_some);
        for taken in 1..=MAX_CONJUGATE_STEPS {
            if !open.contains(&true) {
                break;
            }
            if clock.is_frame_expired() {
                return Ok(kkt::Solved::Expired);
            }
            let rest = vectors(&descents, open, |descent| &descent.rest);
            let next = self.apply(form, Operator::Preconditioner, rest, clock)?;
            if clock.is_frame_expired() {
                return Ok(kkt::Solved::Expired);
            }
            for ((descent, open), next) in descents.iter_mut().zip(&mut open).zip(next) {
                if let (Some(descent), Some(next)) = (descent, next) {
                    *open = descent.turn(next);
                }
            }
            let step = vectors(&descents, open, |descent| &descent.step);
            let image = self.apply(form, Operator::Matrix, step, clock)?;
            for ((descent, open), image) in descents.iter_mut().zip(&mut open).zip(image) {
                if let (Some(descent), Some(image)) = (descent, image) {
                    *open = descent.advance(&image, taken);
                }
            }
        }
        for (lane, descent) in descents.into_iter().enumerate() {
            let better = descent.map(|descent| descent.best.1);
            for (entry, better) in solution.iter_mut().zip(better.into_iter().flatten()) {
                *kernel::at_mut(entry, lane, SITE)? = better;
            }
        }
        Ok(kkt::Solved::Done(()))
    }

    // What `operator` makes of every vector there is, in one pass if all are there.
    fn apply<const N: usize>(
        &self,
        form: &form::Form,
        operator: Operator,
        vectors: [Option<&[f64]>; N],
        clock: &mut clock::DetClock,
    ) -> Result<[Option<Vec<f64>>; N], session::InvariantError> {
        if N > 1 && vectors.iter().all(Option::is_some) {
            let whole = vectors.map(Option::unwrap_or_default);
            let length = whole.first().map_or(0, |vector| vector.len());
            let entries = (0..length)
                .map(|at| lanes::across(&whole, at))
                .collect::<Result<Vec<_>, _>>()?;
            let found = match operator {
                Operator::Matrix => self.product(form, &entries, clock)?,
                Operator::Preconditioner => self.precondition(&entries, clock)?,
            };
            return Ok(std::array::from_fn(|at| {
                Some(lanes::lane(&found, at).collect())
            }));
        }
        let mut found = [const { None }; N];
        for (found, vector) in found.iter_mut().zip(vectors) {
            if let Some(vector) = vector {
                let (single, _) = vector.as_chunks::<1>();
                let image = match operator {
                    Operator::Matrix => self.product(form, single, clock)?,
                    Operator::Preconditioner => self.precondition(single, clock)?,
                };
                *found = Some(image.into_flattened());
            }
        }
        Ok(found)
    }

    // The factored matrix without its lifts, in elimination order.
    pub(super) fn product<const N: usize>(
        &self,
        form: &form::Form,
        x: &[lanes::Lanes<N>],
        clock: &mut clock::DetClock,
    ) -> Result<Vec<lanes::Lanes<N>>, session::InvariantError> {
        let count = kernel::ops(2 * form.by_column.nonzeros() + 4 * x.len());
        for _ in 0..N {
            kernel::Step::Pass.charge(clock, count);
        }
        self.matrix.product((&self.weights, self.shift), x)
    }

    // Applies the inverse of the factor, in elimination order.
    pub(super) fn precondition<const N: usize>(
        &self,
        rhs: &[lanes::Lanes<N>],
        clock: &mut clock::DetClock,
    ) -> Result<Vec<lanes::Lanes<N>>, session::InvariantError> {
        let mut inner = rhs.to_vec();
        self.factor.forward(&self.symbolic, &mut inner)?;
        self.factor.backward(&self.symbolic, &mut inner)?;
        let panels = self.symbolic.panels().len().saturating_sub(1);
        let count = kkt::substitution(self.symbolic.entries(), panels)
            .saturating_add(kernel::ops(inner.len()));
        for _ in 0..N {
            kernel::Step::Solve.charge(clock, count);
        }
        Ok(inner)
    }
}

// The vector `of` gives for every descent that is `open`.
fn vectors<const N: usize>(
    descents: &[Option<Descent>; N],
    open: [bool; N],
    of: impl Fn(&Descent) -> &Vec<f64>,
) -> [Option<&[f64]>; N] {
    let mut found = [None; N];
    for ((found, descent), open) in found.iter_mut().zip(descents).zip(open) {
        *found = descent
            .as_ref()
            .filter(|_| open)
            .map(|descent| of(descent).as_slice());
    }
    found
}

/// How many times its goal the worst entry of a residual is.
pub(super) fn excess(rest: impl Iterator<Item = f64>, goals: impl Iterator<Item = f64>) -> f64 {
    rest.zip(goals).fold(0.0, |most: f64, (over, goal)| {
        let times = if over == 0.0 {
            0.0
        } else if goal <= 0.0 {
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
