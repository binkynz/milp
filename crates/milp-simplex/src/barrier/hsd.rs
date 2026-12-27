//! Homogeneous self-dual predictor-corrector over a [`form::Form`].
//!
//! The embedding adds the scalars `tau` and `kappa` to the primal and dual, so one trajectory
//! from a fixed interior start ends in an optimal pair (`tau > 0`) or in a ray proving that one
//! side has no feasible point (`kappa > 0`), with no phase one and no artificial bounds.
//!
//! # References
//!
//! - Sanjay Mehrotra (1992). On the implementation of a primal-dual interior point method. SIAM Journal on Optimization 2(4):575-601.
//! - Yinyu Ye, Michael J. Todd, Shinji Mizuno (1994). An O(√nL)-iteration homogeneous and self-dual linear programming algorithm. Mathematics of Operations Research 19(1):53-67.
//! - Xiaojie Xu, Pi-Fang Hung, Yinyu Ye (1996). A simplified homogeneous and self-dual linear programming algorithm and its implementation. Annals of Operations Research 62(1):151-171.

mod direction;
mod point;
mod products;

use milp_core::clock;

use super::{form, kernel, kkt, numeric, problem};
use crate::session;

// Fraction of the way to the boundary a step may go. The steps end this far short of removing the
// residuals too, so a smaller one costs more of them.
const BOUNDARY: f64 = 0.9999;
// Back off from the boundary while shifted so extreme weights do not cancel pivots.
const LIFTED_BOUNDARY: f64 = 0.995;
// Largest share of the current complementarity a corrector re-centres on.
const MAX_CENTRING: f64 = 0.3;
// Steps this short mean the factor no longer describes the system.
const SHORT_STEP: f64 = 1e-3;
// Below this the point is too close to the boundary, and re-centring goes further than aiming.
const CRAMPED_STEP: f64 = 0.1;
const SETTLED_STEP: f64 = 0.9;
const AHEAD: f64 = 1e-6;
// Centrality corrections aim to lengthen a step by this much and must win a share of it.
const STEP_GAIN: f64 = 0.3;
const LEAST_GAIN: f64 = 0.1;
// Share of its linear residuals a step may leave behind for want of accuracy, until the worst
// relative residual is within this many tolerances. The last steps are taken as accurately as they
// come: a basis is read off where they end.
const HARMLESS: f64 = 1e-3;
const CLOSING: f64 = 1e3;
const MIN_CORRECTIONS: u64 = 1;
const MAX_CORRECTIONS: u64 = 4;
const MAX_LIFTS: u32 = 5;
const LIFT: f64 = 100.0;
const SHIFTS: kkt::Shifts = kkt::Shifts {
    primal: 1e-12,
    dual: 1e-12,
};

// Part of the tolerance worth aiming for once it is met, and the fall in the worst residual that
// makes a further step on the way there worth its factorization.
const SURPLUS: f64 = 1e-2;
const WORTHWHILE: f64 = 0.5;

// Relative primal residual below which an iterate is worth steering by.
const STEERING: f64 = 1e-2;

/// Fall in complementarity that tells a vanishing quantity from a lasting one.
pub(super) const SPAN: f64 = 100.0;

/// Why the trajectory ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum End {
    Optimal,
    Infeasible,
    Unbounded,
    IterationLimit,
    WorkLimit,
    Cancelled,
    Numerical,
}

/// The pair a trajectory ended on.
#[derive(Clone, Debug)]
pub(super) struct Finish {
    pub(super) end: End,
    pub(super) pair: form::Pair,
    /// An iterate met before it, with at least [`SPAN`] times its complementarity unless the
    /// trajectory was shorter than that.
    pub(super) earlier: form::Pair,
}

/// Row multipliers of an iterate that lean on no open side of a row or column, and the bound they
/// promise.
#[derive(Clone, Debug)]
pub(crate) struct Dual {
    pub(crate) multipliers: Vec<f64>,
    pub(crate) bound: f64,
}

/// Stopping rules of a trajectory.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limits<'a> {
    pub(super) iterations: u32,
    pub(super) tolerance: f64,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

// The best pair met so far, by its worst relative residual.
#[derive(Clone, Debug)]
struct Best {
    pair: form::Pair,
    earlier: form::Pair,
    score: f64,
}

// What the iterates met so far are worth to a caller that stops.
#[derive(Clone, Debug)]
struct Met {
    best: Best,
    // Primal of the last iterate within `STEERING`.
    steering: Option<Vec<f64>>,
    // Dual of the iterate with the best bound.
    dual: Option<Dual>,
}

// What the current point says about going on.
enum Verdict {
    Continue,
    Stop(End),
    Ray(End, form::Pair),
}

// Two iterates passed on the way, `SPAN` apart in complementarity, and that of the nearer one.
#[derive(Clone, Debug)]
struct Trail {
    far: form::Pair,
    near: form::Pair,
    product: f64,
}

impl Trail {
    fn pass(
        &mut self,
        form: &form::Form,
        point: &point::Point,
        product: f64,
    ) -> Result<(), session::InvariantError> {
        let product = product / (point.tau * point.tau);
        if product * SPAN <= self.product {
            let pair = form.recover(point.primal(), &point.y, point.tau)?;
            self.far = std::mem::replace(&mut self.near, pair);
            self.product = product;
        } else if product > self.product {
            // The start says nothing of the limit until the trajectory turns towards it.
            self.near = form.recover(point.primal(), &point.y, point.tau)?;
            self.far.clone_from(&self.near);
            self.product = product;
        }
        Ok(())
    }
}

/// How one [`Trajectory::step`] went.
pub(super) enum Progress {
    Moved,
    /// The clock frame ran out; any partly solved step is discarded with its work charged, the
    /// point stands, and the step can be taken again.
    Expired,
    Ended(Finish),
}

/// A trajectory that can stop between steps and go on later.
#[derive(Clone, Debug)]
pub(super) struct Trajectory {
    point: point::Point,
    // Largest residual of the first point.
    start: f64,
    // Residual of the current point once it has been judged.
    judged: Option<point::Residual>,
    shifts: kkt::Shifts,
    lifts: u32,
    met: Met,
    trail: Trail,
    iteration: u32,
}

impl Trajectory {
    pub(super) fn start(form: &form::Form) -> Result<Trajectory, session::InvariantError> {
        let point = point::Point::start(form);
        let start = point.residual(form)?.largest().max(1.0);
        let first = form.recover(point.primal(), &point.y, point.tau)?;

        Ok(Trajectory {
            point,
            start,
            judged: None,
            shifts: SHIFTS,
            lifts: 0,
            met: Met {
                best: Best {
                    pair: first.clone(),
                    earlier: first.clone(),
                    score: f64::INFINITY,
                },
                steering: None,
                dual: None,
            },
            trail: Trail {
                far: first.clone(),
                near: first,
                product: f64::INFINITY,
            },
            iteration: 0,
        })
    }

    pub(super) fn iterations(&self) -> u32 {
        self.iteration
    }

    /// Primal of the last iterate that nearly satisfied the rows, if any has.
    pub(super) fn steering(&self) -> Option<&[f64]> {
        self.met.steering.as_deref()
    }

    /// The multipliers with the best bound met so far.
    pub(super) fn dual(&self) -> Option<&Dual> {
        self.met.dual.as_ref()
    }

    /// The best pair met so far. Once the tolerance is met, whatever stops the trajectory leaves
    /// an optimal one.
    pub(super) fn finish(&self, end: End, tolerance: f64) -> Finish {
        Finish {
            end: if self.met.best.score <= tolerance {
                End::Optimal
            } else {
                end
            },
            pair: self.met.best.pair.clone(),
            earlier: self.met.best.earlier.clone(),
        }
    }

    /// Judges the current point and moves it by one step.
    pub(super) fn step(
        &mut self,
        problem: &problem::Problem,
        form: &form::Form,
        solver: &mut kkt::Solver,
        limits: Limits<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Progress, session::InvariantError> {
        let finish = |own: &Trajectory, end| Progress::Ended(own.finish(end, limits.tolerance));
        let residual = if let Some(residual) = self.judged.take() {
            residual
        } else {
            let residual = self.point.residual(form)?;
            self.trail.pass(form, &self.point, residual.product)?;
            let judged = (&self.trail, &mut self.met);
            match judge(problem, form, &self.point, limits.tolerance, judged, clock)? {
                Verdict::Continue => {}
                Verdict::Stop(end) => return Ok(finish(self, end)),
                Verdict::Ray(end, pair) => {
                    return Ok(Progress::Ended(Finish {
                        end,
                        pair,
                        earlier: self.trail.far.clone(),
                    }));
                }
            }
            kernel::Step::Pass.charge(clock, kernel::ops(9 * form.by_column.nonzeros()));
            residual
        };
        if self.iteration == limits.iterations {
            return Ok(finish(self, End::IterationLimit));
        }
        if clock.is_frame_expired() {
            self.judged = Some(residual);
            return Ok(Progress::Expired);
        }
        if clock::CancelToken::any_cancelled(limits.cancel) {
            self.judged = Some(residual);
            return Ok(finish(self, End::Cancelled));
        }

        let closing_harmless = if self.met.best.score > CLOSING * limits.tolerance {
            HARMLESS
        } else {
            0.0
        };
        // A factor that fails or barely moves the point is retried with heavier shifts.
        loop {
            let (boundary, harmless) = if self.lifts > 0 {
                (LIFTED_BOUNDARY, 0.0)
            } else {
                (BOUNDARY, closing_harmless)
            };
            let before = (&residual, self.start);
            let effort = (self.shifts, harmless, boundary);
            match advance(form, solver, &self.point, before, effort, clock)? {
                Step::Expired => {
                    self.judged = Some(residual);
                    return Ok(Progress::Expired);
                }
                Step::Moved { next, length } if length > SHORT_STEP || self.lifts == MAX_LIFTS => {
                    if length <= SHORT_STEP * SHORT_STEP {
                        return Ok(finish(self, End::Numerical));
                    }
                    self.point = next;
                    self.iteration += 1;
                    if length > SETTLED_STEP && self.lifts > 0 {
                        self.lifts -= 1;
                        self.shifts.primal /= LIFT;
                        self.shifts.dual /= LIFT;
                    }
                    return Ok(Progress::Moved);
                }
                Step::Failed if self.lifts == MAX_LIFTS => {
                    return Ok(finish(self, End::Numerical));
                }
                Step::Failed | Step::Moved { .. } => {
                    self.lifts += 1;
                    self.shifts.primal *= LIFT;
                    self.shifts.dual *= LIFT;
                    if clock.is_frame_expired() {
                        self.judged = Some(residual);
                        return Ok(Progress::Expired);
                    }
                }
            }
        }
    }
}

// Tests the current point against the problem itself, in both roles the embedding allows.
fn judge(
    problem: &problem::Problem,
    form: &form::Form,
    point: &point::Point,
    tolerance: f64,
    (trail, met): (&Trail, &mut Met),
    clock: &mut clock::DetClock,
) -> Result<Verdict, session::InvariantError> {
    let mut pair = form.recover(point.primal(), &point.y, point.tau)?;
    if !pair.x.iter().all(|v| v.is_finite()) || !pair.y.iter().all(|v| v.is_finite()) {
        return Ok(Verdict::Stop(End::Numerical));
    }
    for (entry, side) in pair.x.iter_mut().zip(&problem.columns) {
        *entry = entry.max(side.lower).min(side.upper);
    }
    let quality = problem.assess(&pair.x, &pair.y)?;
    let score = kernel::max_norm(kernel::max_norm(quality.primal, quality.dual), quality.gap);
    if !score.is_finite() {
        return Ok(Verdict::Stop(End::Numerical));
    }
    if quality.primal < STEERING {
        met.steering = Some(pair.x.clone());
    }
    if met
        .dual
        .as_ref()
        .is_none_or(|dual| quality.bound > dual.bound)
    {
        let mut multipliers = pair.y.clone();
        let promised = problem.promise(&mut multipliers, clock)?;
        if let Some(bound) = promised
            && bound.is_finite()
            && met.dual.as_ref().is_none_or(|dual| bound > dual.bound)
        {
            met.dual = Some(Dual { multipliers, bound });
        }
    }
    let before = met.best.score;
    if score < before {
        met.best = Best {
            pair,
            earlier: trail.far.clone(),
            score,
        };
    }
    if met.best.score <= tolerance {
        let done = score <= SURPLUS * tolerance;
        let stuck = before <= tolerance && score > WORTHWHILE * before;
        return Ok(if done || stuck {
            Verdict::Stop(End::Optimal)
        } else {
            Verdict::Continue
        });
    }

    if point.kappa > point.tau {
        let ray = form.recover_ray(point.primal(), &point.y)?;
        let proves = |violation: Option<f64>| violation.is_some_and(|worst| worst <= tolerance);
        if proves(problem.infeasibility(&ray.y)?) {
            return Ok(Verdict::Ray(End::Infeasible, ray));
        }
        if proves(problem.unboundedness(&ray.x)?) {
            return Ok(Verdict::Ray(End::Unbounded, ray));
        }
    }
    Ok(Verdict::Continue)
}

enum Step {
    Moved { next: point::Point, length: f64 },
    Failed,
    Expired,
}

// One predictor and one corrector on a single factorization, solved for until they leave no more
// than the share `harmless` of the residuals.
fn advance(
    form: &form::Form,
    solver: &mut kkt::Solver,
    point: &point::Point,
    (residual, start): (&point::Residual, f64),
    (shifts, harmless, boundary): (kkt::Shifts, f64, f64),
    clock: &mut clock::DetClock,
) -> Result<Step, session::InvariantError> {
    if !residual.product.is_finite() || residual.product < 0.0 {
        return Ok(Step::Failed);
    }
    match solver.refactor(&point.diagonal(), shifts, clock)? {
        numeric::Ended::Factored => {}
        numeric::Ended::Overflow => return Ok(Step::Failed),
        numeric::Ended::Expired => return Ok(Step::Expired),
    }
    let predictor = products::Products::towards(point, 0.0, None);
    let (newton, affine) = match direction::Newton::new(
        form,
        solver,
        point,
        direction::Aim::new(residual, 1.0, &predictor),
        harmless,
        clock,
    )? {
        kkt::Solved::Done(found) => found,
        kkt::Solved::Expired => return Ok(Step::Expired),
    };
    let reach = point.reach(&affine).min(1.0);
    let short = 1.0 - reach;
    let centring = short * short * short.min(MAX_CENTRING);
    // Pairs far ahead of the linear residuals leave no room to remove those, so they wait.
    let ahead = residual.product < AHEAD * residual.largest() / start;
    let aim = if ahead { 1.0 } else { centring } * residual.product;
    let corrector = products::Products::towards(point, aim, Some(&affine));
    let mut combined = match newton.solve(
        direction::Aim::new(residual, 1.0 - centring, &corrector),
        clock,
    )? {
        kkt::Solved::Done(combined) => combined,
        kkt::Solved::Expired => return Ok(Step::Expired),
    };
    let mut length = (boundary * point.reach(&combined)).min(1.0);

    // Extra solves with the same factor pay for themselves while they lengthen the step.
    let rounds = solver.operations() / solver.solve_operations(form).max(1);
    for _ in 0..rounds.clamp(MIN_CORRECTIONS, MAX_CORRECTIONS) {
        if length >= SETTLED_STEP {
            break;
        }
        let hoped = (length + STEP_GAIN).min(1.0);
        let outlying = products::Products::centred(point, &combined, hoped, aim);
        let correction = match newton.solve(direction::Aim::new(residual, 0.0, &outlying), clock)? {
            kkt::Solved::Done(correction) => correction,
            kkt::Solved::Expired => return Ok(Step::Expired),
        };
        let corrected = combined.moved(&correction, 1.0);
        let longer = (boundary * point.reach(&corrected)).min(1.0);
        if longer.is_nan() || longer < length + LEAST_GAIN * STEP_GAIN {
            break;
        }
        (combined, length) = (corrected, longer);
    }
    if length < CRAMPED_STEP {
        let halfway = products::Products::towards(point, 0.5 * residual.product, None);
        let safer = match newton.solve(direction::Aim::new(residual, 0.5, &halfway), clock)? {
            kkt::Solved::Done(safer) => safer,
            kkt::Solved::Expired => return Ok(Step::Expired),
        };
        let longer = (boundary * point.reach(&safer)).min(1.0);
        if 0.5 * longer > length {
            (combined, length) = (safer, longer);
        }
    }
    let next = point.moved(&combined, length);

    Ok(
        if length.is_finite() && next.is_strictly_valid(&form.domains) {
            Step::Moved { next, length }
        } else {
            Step::Failed
        },
    )
}

#[cfg(test)]
mod tests {
    use crate::barrier::hsd::{self, point};
    use crate::barrier::{self, fixture, form, problem};

    // Rows multiplied by the number of the iterate, so that its pair can be told from the others.
    #[test]
    fn the_trail_lags_by_a_span_and_starts_over_when_complementarity_rises() {
        let program = fixture::program(
            &[(Some(0), None), (Some(0), None)],
            &[(vec![(0, 1), (1, 1)], (Some(4), Some(4)))],
            &[1, 1],
            4,
        );
        let problem = problem::Problem::read(&program.model, program.objective).unwrap();
        let form = form::Form::new(&problem, barrier::Pose::Primal).unwrap();
        let iterate = |number: f64| {
            let mut point = point::Point::start(&form);
            point.y.fill(number);
            point
        };
        let pair = |number: f64| {
            let point = iterate(number);
            form.recover(point.primal(), &point.y, point.tau).unwrap()
        };
        assert_ne!(pair(1.0), pair(2.0));
        let mut trail = hsd::Trail {
            far: pair(0.0),
            near: pair(0.0),
            product: f64::INFINITY,
        };
        let mut lagging = |number: f64, product: f64| {
            trail.pass(&form, &iterate(number), product).unwrap();
            trail.far.clone()
        };

        assert_eq!(lagging(1.0, 1.0), pair(0.0));
        assert_eq!(lagging(2.0, 50.0), pair(2.0));
        assert_eq!(lagging(3.0, 5.0), pair(2.0));
        assert_eq!(lagging(4.0, 0.5), pair(2.0));
        assert_eq!(lagging(5.0, 0.004), pair(4.0));
    }
}
