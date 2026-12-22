//! Recession cone construction, LP solve, and exact vertex-to-ray certification.

use std::sync::Arc;

use num_traits::{Signed as _, Zero as _};

use milp_core::{clock, domain, invariant, problem, proof};
use milp_exact::{number, rational};
use milp_model::kernel::model;
use milp_model::lp_bridge::{completion, direct, session};
use milp_model::policy;
use milp_simplex::solve as simplex_solve;

use crate as search;

/// The recession LP of one level, solved to an optimal basis.
pub(super) struct Cone<'a> {
    lp: Box<session::LpSession>,
    km: model::Model,
    costs: Vec<(problem::column::Id, i64)>,
    safe_bound: Option<number::Rational>,
    request: session::LpRequest,
    cancel: Option<&'a clock::CancelToken>,
}

impl<'a> Cone<'a> {
    /// Builds and solves the recession LP under `request`; an error names why it has no optimum.
    pub(super) fn solve(
        problem: &problem::Problem,
        active_level: problem::objective::LevelId,
        base_point: Option<&[number::Rational]>,
        held_levels: proof::HeldLevels<'_>,
        opts: (
            &policy::MipPolicy,
            session::LpRequest,
            Option<&'a clock::CancelToken>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<Result<Box<Self>, clock::StopReason>, search::SearchError> {
        let (mip_policy, request, cancel) = opts;
        let Some(costs) = problem
            .objectives()
            .level(active_level)
            .and_then(|level| problem.objectives().objective(level.objective()))
            .map(|objective| objective.terms().to_vec())
        else {
            return Err(invariant::Error::new(&"recession::cone_missing_objective").into());
        };
        let cone_problem = match cone(
            problem,
            active_level,
            base_point,
            held_levels,
            costs.clone(),
        ) {
            Ok(prob) => prob,
            Err(RecessionBuildError::UnsupportedShape) => {
                return Ok(Err(clock::StopReason::Fault));
            }
            Err(RecessionBuildError::Invariant(_site)) => {
                return Err(invariant::Error::new(&"recession::cone_build").into());
            }
        };
        let km = model::Model::from_problem(&cone_problem)?;
        let lowered = direct::lower_kernel_model(&km)?;
        let mut lp = Box::new(session::LpSession::from_lowered(
            Arc::new(lowered),
            mip_policy.lp_bridge,
        ));
        let safe_bound = match lp.solve(request, cancel, clock)? {
            session::LpOutcome::Optimal { safe_bound, .. } => safe_bound,
            session::LpOutcome::Unsolved {
                cause: simplex_solve::Cause::Cancelled,
                ..
            } => return Ok(Err(clock::StopReason::Cancelled)),
            session::LpOutcome::Unsolved {
                cause: simplex_solve::Cause::Budget,
                ..
            } => return Ok(Err(clock::StopReason::WorkLimit)),
            _ => return Ok(Err(clock::StopReason::Fault)),
        };

        Ok(Ok(Box::new(Self {
            lp,
            km,
            costs,
            safe_bound: safe_bound.map(|bound| number::Rational::from_value(bound.value())),
            request,
            cancel,
        })))
    }

    /// Returns `true` when the LP solve produced a nonnegative safe dual bound.
    pub(super) fn has_nonnegative_safe_bound(&self) -> bool {
        self.safe_bound
            .as_ref()
            .is_some_and(|bound| !bound.is_negative())
    }

    /// Attempts an exact dual polish of the recession LP within the original request budget.
    pub(super) fn exact_dual_polish(
        &mut self,
        clock: &mut clock::DetClock,
    ) -> Option<number::Rational> {
        self.lp
            .exact_dual_polish(&self.km, self.request.work, clock, self.cancel)
    }

    /// Returns the exact optimal vertex as a verified improving ray of `problem`, if it is one.
    pub(super) fn ray(
        &self,
        problem: &problem::Problem,
        active_level: problem::objective::LevelId,
        base_point: Option<&[number::Rational]>,
        held_levels: proof::HeldLevels<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<proof::Ray>, search::SearchError> {
        let completion::CompletionStatus::OptimalExact { values } =
            milp_model::lp_bridge::completion_working::certify_lp_vertex_within(
                &self.lp,
                &self.km,
                self.request.work,
                self.cancel,
                clock,
            )
        else {
            return Ok(None);
        };

        improving_ray(
            problem,
            active_level,
            base_point,
            held_levels,
            &self.costs,
            &values,
        )
    }
}

// The exact vertex `values` of the recession LP as an improving ray of `problem`, if its
// objective is negative and the integral ray it scales to verifies.
fn improving_ray(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    base_point: Option<&[number::Rational]>,
    held_levels: proof::HeldLevels<'_>,
    costs: &[(problem::column::Id, i64)],
    values: &[number::Rational],
) -> Result<Option<proof::Ray>, search::SearchError> {
    let values: Vec<num_rational::BigRational> = values
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();
    let gain = costs
        .iter()
        .fold(num_rational::BigRational::zero(), |acc, &(column, cost)| {
            values.get(column.slot()).map_or(acc.clone(), |value| {
                acc + value * num_bigint::BigInt::from(cost)
            })
        });
    if !gain.is_negative() {
        return Ok(None);
    }
    let Some(scaled) = rational::Rational::scale_to_primitive_i128(&values) else {
        return Ok(None);
    };
    let entries = scaled
        .into_iter()
        .enumerate()
        .filter(|&(_, step)| step != 0)
        .map(|(slot, step)| {
            u32::try_from(slot)
                .map(|idx| (problem::column::Id::new(idx), step))
                .map_err(|_| {
                    search::SearchError::from(invariant::Error::new(&"recession::ray_slot"))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ray = proof::Ray::new(entries);
    let families = problem.families().listed();
    if let Some(pt) = base_point {
        if ray
            .check_at_rationals_with_held_levels(
                problem,
                pt,
                proof::RayCheck {
                    level: active_level,
                    effects: &[],
                    families: &families,
                    held_levels,
                },
            )
            .is_err()
        {
            return Ok(None);
        }
    } else {
        if super::has_unfixed_indicators_or_families(problem) {
            return Ok(None);
        }
        if ray
            .check_with_held_levels(problem, active_level, &[], &families, held_levels)
            .is_err()
        {
            return Ok(None);
        }
    }

    Ok(Some(ray))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecessionBuildError {
    UnsupportedShape,
    Invariant(&'static str),
}

fn map_builder_error(err: problem::builder::Error, site: &'static str) -> RecessionBuildError {
    match err {
        problem::builder::Error::CoefficientOutOfRange
        | problem::builder::Error::BoundOutOfRange
        | problem::builder::Error::Overflow => RecessionBuildError::UnsupportedShape,
        _ => RecessionBuildError::Invariant(site),
    }
}

// The continuous recession cone of `problem`'s linear rows, fixed/anchored indicator payloads,
// lazy family locks, and enforced earlier held-level objectives under `costs`.
fn cone(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    base_point: Option<&[number::Rational]>,
    held_levels: proof::HeldLevels<'_>,
    costs: Vec<(problem::column::Id, i64)>,
) -> Result<problem::Problem, RecessionBuildError> {
    let mut builder = problem::builder::Builder::new();
    for (col_id, column) in problem.columns().iter() {
        let mut lower = column.lower().finite().map_or(-1, |_| 0);
        let mut upper = column.upper().finite().map_or(1, |_| 0);
        for family in problem.families().listed() {
            if !family.support().contains(&col_id) && !family.owned().contains(&col_id) {
                continue;
            }
            match family.locks(col_id) {
                None => {
                    lower = 0;
                    upper = 0;
                }
                Some(locks) => {
                    if locks.down() > 0 {
                        lower = 0;
                    }
                    if locks.up() > 0 {
                        upper = 0;
                    }
                }
            }
        }
        let bounds = domain::Bounds::new(lower, upper)
            .map_err(|_| RecessionBuildError::Invariant("cone::bounds"))?;
        builder
            .column(bounds, problem::column::Integrality::Continuous)
            .map_err(|err| map_builder_error(err, "cone::column"))?;
    }
    for (_, constraint) in problem.constraints().iter() {
        if let Some(linear) = constraint.as_linear() {
            builder
                .add_linear_domain(
                    linear.terms().to_vec(),
                    linear.range().recession(),
                    constraint.origin(),
                )
                .map_err(|err| map_builder_error(err, "cone::linear_row"))?;
        } else if let problem::constraint::ConstraintKind::Indicator(ind) = constraint.kind() {
            if let Some(pt) = base_point {
                let lit_rat = pt
                    .get(ind.literal().slot())
                    .ok_or(RecessionBuildError::Invariant("cone::short_base_point"))?;
                let lit_val = lit_rat
                    .as_i128()
                    .ok_or(RecessionBuildError::UnsupportedShape)?;
                if lit_val == i128::from(ind.active_on().value()) {
                    if ind.mode().includes_if() {
                        builder
                            .add_linear_domain(
                                ind.terms().to_vec(),
                                ind.range().recession(),
                                constraint.origin(),
                            )
                            .map_err(|err| map_builder_error(err, "cone::indicator_if_at"))?;
                    }
                } else if lit_val == i128::from(ind.active_on().other().value()) {
                    if ind.mode().includes_only_if()
                        && let Some(rec_range) = outside_recession_at(ind, pt)?
                    {
                        builder
                            .add_linear_domain(ind.terms().to_vec(), rec_range, constraint.origin())
                            .map_err(|err| map_builder_error(err, "cone::indicator_only_if_at"))?;
                    }
                } else {
                    return Err(RecessionBuildError::UnsupportedShape);
                }
            } else {
                let lit =
                    problem
                        .columns()
                        .get(ind.literal())
                        .ok_or(RecessionBuildError::Invariant(
                            "cone::missing_indicator_lit",
                        ))?;
                if ind.mode().includes_if() && proof::is_fixed_active(lit, ind.active_on()) {
                    builder
                        .add_linear_domain(
                            ind.terms().to_vec(),
                            ind.range().recession(),
                            constraint.origin(),
                        )
                        .map_err(|err| map_builder_error(err, "cone::indicator_if"))?;
                } else if ind.mode().includes_only_if()
                    && proof::is_fixed_inactive(lit, ind.active_on())
                {
                    let rec_range = match ind.range() {
                        domain::Range::AtLeast(_) => domain::Range::AtMost(0),
                        domain::Range::AtMost(_) => domain::Range::AtLeast(0),
                        domain::Range::Equal(_) | domain::Range::Between(_) => {
                            domain::Range::Equal(0)
                        }
                    };
                    builder
                        .add_linear_domain(ind.terms().to_vec(), rec_range, constraint.origin())
                        .map_err(|err| map_builder_error(err, "cone::indicator_only_if"))?;
                }
            }
        }
    }
    for (earlier_id, earlier_lvl) in problem.objectives().levels() {
        if earlier_id >= active_level {
            break;
        }
        if !super::held_levels_includes(held_levels, earlier_id) {
            continue;
        }
        let obj = problem
            .objectives()
            .objective(earlier_lvl.objective())
            .ok_or(RecessionBuildError::Invariant("cone::missing_earlier_obj"))?;
        builder
            .add_linear_domain(
                obj.terms().to_vec(),
                domain::Range::AtMost(0),
                problem::constraint::Origin::Level(earlier_id),
            )
            .map_err(|err| map_builder_error(err, "cone::held_level"))?;
    }
    let objective = builder
        .objective(costs)
        .map_err(|err| map_builder_error(err, "cone::objective"))?;
    builder
        .level(problem::objective::Level::new(
            objective,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .map_err(|err| map_builder_error(err, "cone::level"))?;

    builder
        .build()
        .map_err(|err| map_builder_error(err, "cone::build"))
}

fn outside_recession_at(
    ind: &problem::constraint::IndicatorConstraint,
    pt: &[number::Rational],
) -> Result<Option<domain::Range>, RecessionBuildError> {
    let mut act = number::Rational::zero();
    for &(col, coeff) in ind.terms() {
        let v = pt
            .get(col.slot())
            .ok_or(RecessionBuildError::Invariant("cone::short_base_point"))?;
        if coeff != 0 {
            act += number::Rational::from(i128::from(coeff)) * v;
        }
    }
    let (lo, hi) = ind.range().bounds();
    let in_lo = lo.is_none_or(|l| act >= number::Rational::from(i128::from(l)));
    let in_hi = hi.is_none_or(|u| act <= number::Rational::from(i128::from(u)));
    if in_lo && in_hi {
        return Ok(None);
    }
    Ok(Some(match ind.range() {
        domain::Range::AtLeast(_) => domain::Range::AtMost(0),
        domain::Range::AtMost(_) => domain::Range::AtLeast(0),
        domain::Range::Equal(target) => {
            if act < number::Rational::from(i128::from(target)) {
                domain::Range::AtMost(0)
            } else {
                domain::Range::AtLeast(0)
            }
        }
        domain::Range::Between(_) => {
            if lo.is_some_and(|l| act < number::Rational::from(i128::from(l))) {
                domain::Range::AtMost(0)
            } else {
                domain::Range::AtLeast(0)
            }
        }
    }))
}
