//! Exact improving rays of unbounded relaxations that no single edge of the steered optimum's
//! basis carries.
//!
//! An unboxed side enters the LP as a 2^53 steering stand-in, so an unbounded relaxation ends at
//! an optimum resting on stand-ins its reduced costs push outward. A ray may need several
//! nonbasics to move together, as `x = y = t` does for free `x, y` held by `-3 <= x - y <= 1`, and
//! then no edge out of that basis is one. The recession LP `min c·r` over the linear rows'
//! recession cone, normalized by `-1 <= r_j <= 1` on each side left open, decides it: every side
//! of it is finite, its vertex reconstructs exactly, and a negative objective there is a ray,
//! checked exactly against the whole problem before it is returned. Integral data keep the vertex
//! rational, so scaling it gives an integral ray. A safe or exact dual bound of zero proves the
//! opposite: no improving direction exists, so the relaxation is bounded wherever it is feasible
//! and an optimum the tree closes on stand-ins is a real one. Anything short of either proof
//! leaves the level undecided.
//!
//! Dantzig (1963). Linear Programming and Extensions. Princeton University Press.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::{clock, domain, problem, proof};
use milp_exact::{integer, number, rational};
use milp_simplex::solve as simplex_solve;

use crate::kernel::model;
use crate::lp_bridge::{completion, direct, session};
use crate::policy;

/// What the recession LP of a level's relaxation proves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Recession {
    /// An exact improving ray, verified against the whole problem.
    Ray(proof::Ray),
    /// No improving direction exists: the relaxation is bounded wherever it is feasible.
    Bounded,
    /// Neither was proven before the solve or its certification stopped for `reason`.
    Undecided {
        /// Why the recession LP stopped short of a proof.
        reason: clock::StopReason,
    },
}

/// Solves the recession LP of `problem` at `active_level` and returns an exact improving ray, or
/// `None` when its optimum is zero or the solve or its certification fails.
pub(crate) fn ray(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<proof::Ray> {
    let request = session::LpRequest::from_policy(&mip_policy.lp_bridge);
    let cone = Cone::solve(problem, active_level, mip_policy, request, cancel, clock).ok()?;

    cone.ray(problem, active_level, clock)
}

/// Solves the recession LP of `problem` at `active_level` within the policy node budget and
/// returns what it proves: a ray, boundedness from a nonnegative safe or exact dual bound, or
/// neither.
pub(crate) fn settle(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Recession {
    let request = session::LpRequest::from_policy(&mip_policy.lp_bridge)
        .with_bound_mode(policy::BoundEvalMode::Direct);
    let start = clock.spent_sub_ticks();
    let mut cone = match Cone::solve(problem, active_level, mip_policy, request, cancel, clock) {
        Ok(cone) => cone,
        Err(reason) => return Recession::Undecided { reason },
    };
    if cone
        .safe_bound
        .as_ref()
        .is_some_and(|bound| !bound.is_negative())
    {
        return Recession::Bounded;
    }
    if let Some(ray) = cone.ray(problem, active_level, clock) {
        return Recession::Ray(ray);
    }
    let exact_dual = cone
        .lp
        .exact_dual_polish(&cone.km, request.work, clock, cone.cancel);
    if exact_dual.is_some_and(|bound| !bound.is_negative()) {
        return Recession::Bounded;
    }
    let reason = if clock::CancelToken::any_cancelled(cancel) {
        clock::StopReason::Cancelled
    } else if clock.spent_sub_ticks().saturating_sub(start) >= request.work.sub_ticks() {
        clock::StopReason::WorkLimit
    } else {
        clock::StopReason::Fault
    };

    Recession::Undecided { reason }
}

/// The recession LP of one level, solved to an optimal basis.
struct Cone<'a> {
    lp: session::LpSession,
    km: model::Model,
    costs: Vec<(problem::column::Id, i64)>,
    safe_bound: Option<number::Rational>,
    request: session::LpRequest,
    cancel: Option<&'a AtomicBool>,
}

impl<'a> Cone<'a> {
    // Builds and solves the recession LP under `request`; an error names why it has no optimum.
    fn solve(
        problem: &problem::Problem,
        active_level: problem::objective::LevelId,
        mip_policy: &policy::MipPolicy,
        request: session::LpRequest,
        cancel: Option<&'a clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Self, clock::StopReason> {
        let costs = problem
            .objectives()
            .level(active_level)
            .and_then(|level| problem.objectives().objective(level.objective()))
            .map(|objective| objective.terms().to_vec())
            .ok_or(clock::StopReason::Fault)?;
        let km = cone(problem, costs.clone())
            .and_then(|cone| model::Model::from_problem(&cone).ok())
            .ok_or(clock::StopReason::Fault)?;
        let lowered = direct::lower_kernel_model(&km).map_err(|_| clock::StopReason::Fault)?;
        let mut lp = session::LpSession::from_lowered(Arc::new(lowered), mip_policy.lp_bridge);
        let cancel = cancel.map(clock::CancelToken::as_atomic);
        let safe_bound = match lp.solve(request, cancel, clock) {
            Ok(session::LpOutcome::Optimal { safe_bound, .. }) => safe_bound,
            Ok(session::LpOutcome::Unsolved {
                cause: simplex_solve::Cause::Cancelled,
                ..
            }) => return Err(clock::StopReason::Cancelled),
            Ok(session::LpOutcome::Unsolved {
                cause: simplex_solve::Cause::Budget,
                ..
            }) => return Err(clock::StopReason::WorkLimit),
            Ok(_) | Err(_) => return Err(clock::StopReason::Fault),
        };

        Ok(Self {
            lp,
            km,
            costs,
            safe_bound: safe_bound.map(|bound| number::Rational::from_value(bound.value())),
            request,
            cancel,
        })
    }

    // The exact optimal vertex as a verified improving ray of `problem`, if it is one.
    fn ray(
        &self,
        problem: &problem::Problem,
        active_level: problem::objective::LevelId,
        clock: &mut clock::DetClock,
    ) -> Option<proof::Ray> {
        let completion::CompletionStatus::OptimalExact { values } =
            completion::certify_lp_vertex_within(
                &self.lp,
                &self.km,
                self.request.work,
                self.cancel,
                clock,
            )
        else {
            return None;
        };

        improving_ray(problem, active_level, &self.costs, &values)
    }
}

// The exact vertex `values` of the recession LP as an improving ray of `problem`, if its
// objective is negative and the integral ray it scales to verifies.
fn improving_ray(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    costs: &[(problem::column::Id, i64)],
    values: &[number::Rational],
) -> Option<proof::Ray> {
    let values: Vec<BigRational> = values
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();
    let gain = costs
        .iter()
        .fold(BigRational::zero(), |acc, &(column, cost)| {
            values
                .get(column.slot())
                .map_or(acc.clone(), |value| acc + value * BigInt::from(cost))
        });
    if !gain.is_negative() {
        return None;
    }
    let entries = integral(&values)?
        .into_iter()
        .enumerate()
        .filter(|&(_, step)| step != 0)
        .map(|(slot, step)| Some((problem::column::Id::new(u32::try_from(slot).ok()?), step)))
        .collect::<Option<Vec<_>>>()?;
    let ray = proof::Ray::new(entries);
    ray.check(problem, active_level, &[], &[]).ok()?;

    Some(ray)
}

// The continuous recession cone of `problem`'s linear rows under `costs`: each finite side at
// zero, each open column side at unit distance. Other constraint kinds are left to the final
// exact check.
fn cone(
    problem: &problem::Problem,
    costs: Vec<(problem::column::Id, i64)>,
) -> Option<problem::Problem> {
    let mut builder = problem::builder::Builder::new();
    for (_, column) in problem.columns().iter() {
        let lower = column.lower().finite().map_or(-1, |_| 0);
        let upper = column.upper().finite().map_or(1, |_| 0);
        builder
            .column(
                domain::Bounds::new(lower, upper).ok()?,
                problem::column::Integrality::Continuous,
            )
            .ok()?;
    }
    for (_, constraint) in problem.constraints().iter() {
        if let Some(linear) = constraint.as_linear() {
            builder
                .add_linear_domain(
                    linear.terms().to_vec(),
                    cone_range(linear.range()),
                    constraint.origin(),
                )
                .ok()?;
        }
    }
    let objective = builder.objective(costs).ok()?;
    builder
        .level(problem::objective::Level::new(
            objective,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .ok()?;

    builder.build().ok()
}

fn cone_range(range: domain::Range) -> domain::Range {
    match range {
        domain::Range::Equal(_) | domain::Range::Between(_) => domain::Range::Equal(0),
        domain::Range::AtLeast(_) => domain::Range::AtLeast(0),
        domain::Range::AtMost(_) => domain::Range::AtMost(0),
    }
}

// The smallest integral multiple of `values`; `None` if it is zero or an entry leaves `i128`.
fn integral(values: &[BigRational]) -> Option<Vec<i128>> {
    let common = rational::Rational::common_denom(values.iter());
    let scaled: Vec<BigInt> = values
        .iter()
        .map(|value| rational::Rational::scale_to(value, &common))
        .collect();
    let divisor = scaled.iter().fold(BigInt::zero(), |acc, value| {
        integer::gcd_bigint(&acc, value)
    });
    if divisor.is_zero() {
        return None;
    }
    scaled
        .iter()
        .map(|value| (value / &divisor).to_i128())
        .collect()
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::{clock, domain, exec, problem};

    use crate::policy;
    use crate::search;
    use crate::search::SolveDriver as _;

    #[derive(Clone, Copy, Debug)]
    enum Side {
        Free,
        AtLeast(i64),
        Between(i64, i64),
    }

    // `min Σ costs·x` over columns on `sides` under `rows` (`(terms, range)`).
    fn build(
        sides: &[Side],
        rows: &[(Vec<(usize, i64)>, domain::Range)],
        costs: &[(usize, i64)],
        integrality: column::Integrality,
    ) -> problem::Problem {
        let mut mb = builder::Builder::new();
        let cols: Vec<column::Id> = sides
            .iter()
            .map(|&side| {
                let (lower, upper) = match side {
                    Side::Free => (column::Side::Free, column::Side::Free),
                    Side::AtLeast(lo) => (column::Side::Finite(lo), column::Side::Free),
                    Side::Between(lo, hi) => (column::Side::Finite(lo), column::Side::Finite(hi)),
                };
                mb.add_column(column::Column::sided(lower, upper, integrality).unwrap())
                    .unwrap()
            })
            .collect();
        let terms = |terms: &[(usize, i64)]| -> Vec<(column::Id, i64)> {
            terms
                .iter()
                .map(|&(j, a)| (*cols.get(j).unwrap(), a))
                .collect()
        };
        for (tag, (row, range)) in (0_u32..).zip(rows) {
            mb.add_linear_domain(
                terms(row),
                *range,
                constraint::Origin::Model(constraint::Tag::new(tag)),
            )
            .unwrap();
        }
        let obj = mb.objective(terms(costs)).unwrap();
        mb.level(objective::Level::new(
            obj,
            0_i128,
            None,
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
        mb.build().unwrap()
    }

    // Free `x, y` held by `-3 <= x - y <= 1`: `min -x - 2y` recedes only along `x = y = t`, a ray
    // no single edge of the steered optimum carries; `sign = -1` recedes along `x = y = -t`.
    fn free_pair(sign: i64, integrality: column::Integrality) -> problem::Problem {
        build(
            &[Side::Free, Side::Free],
            &[(
                vec![(0, 1), (1, -1)],
                domain::Range::Between(domain::Between::new(-3, 1).unwrap()),
            )],
            &[(0, -sign), (1, -2 * sign)],
            integrality,
        )
    }

    // A chain `3x_i - 7x_{i+1} + z <= 5` over `links` links with mixed column sides and a boxed
    // `z` in every row, whose ray under `min -Σ (i + 2) x_i - z` runs through every link.
    fn chain(links: usize, integrality: column::Integrality) -> problem::Problem {
        let z = links + 1;
        let mut sides: Vec<Side> = (0..=links)
            .map(|i| match i % 3 {
                _ if i % 2 == 1 => Side::Free,
                2 => Side::AtLeast(-4),
                _ => Side::AtLeast(0),
            })
            .collect();
        sides.push(Side::Between(0, 10));
        let rows: Vec<_> = (0..links)
            .map(|i| (vec![(i, 3), (i + 1, -7), (z, 1)], domain::Range::AtMost(5)))
            .collect();
        let costs: Vec<(usize, i64)> = (0..=links)
            .map(|i| (i, -i64::try_from(i + 2).unwrap()))
            .chain(std::iter::once((z, -1)))
            .collect();
        build(&sides, &rows, &costs, integrality)
    }

    // `min x + y + Σ x_i` over free columns with `3x + y >= 5`, `x + 2y >= 4` and `x_i >= |x|`
    // for `k` extra columns: bounded, though every column side is open.
    fn bounded_free(k: usize, integrality: column::Integrality) -> problem::Problem {
        let sides = vec![Side::Free; k + 2];
        let mut rows = vec![
            (vec![(0, 3), (1, 1)], domain::Range::AtLeast(5)),
            (vec![(0, 1), (1, 2)], domain::Range::AtLeast(4)),
        ];
        for i in 2..k + 2 {
            rows.push((vec![(i, 1), (0, -1)], domain::Range::AtLeast(0)));
            rows.push((vec![(i, 1), (0, 1)], domain::Range::AtLeast(0)));
        }
        let costs: Vec<(usize, i64)> = (0..k + 2).map(|j| (j, 1)).collect();
        build(&sides, &rows, &costs, integrality)
    }

    fn unbounded_ladder() -> Vec<(String, problem::Problem)> {
        let mut ladder = Vec::new();
        for integrality in [
            column::Integrality::Continuous,
            column::Integrality::Integer,
        ] {
            for sign in [1, -1] {
                ladder.push((
                    format!("free pair {integrality:?} {sign}"),
                    free_pair(sign, integrality),
                ));
            }
            for links in [1, 2, 3, 5] {
                ladder.push((
                    format!("chain {links} {integrality:?}"),
                    chain(links, integrality),
                ));
            }
        }
        ladder
    }

    fn level(prob: &problem::Problem) -> problem::objective::LevelId {
        prob.objectives().levels().next().unwrap().0
    }

    // A policy whose recession LP stops on its node work budget before any proof.
    fn starved() -> policy::MipPolicy {
        let mut pol = policy::MipPolicy::default();
        pol.lp_bridge.node_work_cap = policy::DetBudget::from_sub_ticks(1);
        pol
    }

    fn settle(prob: &problem::Problem, pol: &policy::MipPolicy) -> super::Recession {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
        super::settle(prob, level(prob), pol, None, &mut clk)
    }

    fn solve(prob: &problem::Problem, pol: &policy::MipPolicy) -> search::SolveOutcome {
        search::KernelSearchDriver::new()
            .solve(
                search::SearchRequest::new(prob, pol, exec::Execution::Inline),
                &mut search::NullObserver,
            )
            .unwrap()
    }

    #[test]
    fn settle_proves_rays_boundedness_or_names_the_stop() {
        let pol = policy::MipPolicy::default();
        for (label, prob) in unbounded_ladder() {
            let verdict = settle(&prob, &pol);
            let super::Recession::Ray(ray) = verdict else {
                panic!("{label}: {verdict:?}");
            };
            assert!(ray.check(&prob, level(&prob), &[], &[]).is_ok(), "{label}");
            assert_eq!(
                settle(&prob, &starved()),
                super::Recession::Undecided {
                    reason: clock::StopReason::WorkLimit
                },
                "{label}"
            );
        }
        for k in [0, 1, 2, 4, 8] {
            for integrality in [
                column::Integrality::Continuous,
                column::Integrality::Integer,
            ] {
                let prob = bounded_free(k, integrality);
                assert_eq!(
                    settle(&prob, &pol),
                    super::Recession::Bounded,
                    "k={k} {integrality:?}"
                );
            }
        }
    }

    #[test]
    fn unproven_recession_never_lets_the_steered_box_claim_an_optimum() {
        for (label, prob) in unbounded_ladder() {
            let out = solve(&prob, &policy::MipPolicy::default());
            assert_eq!(out.status, search::SolveStatus::Unbounded, "{label}");

            // Starved of work, the recession LP proves nothing; the tree's leaves closed on
            // stand-ins, so the level must not claim the box's corner as an optimum.
            let out = solve(&prob, &starved());
            match out.status {
                search::SolveStatus::Unbounded => {
                    let ray = out.witnesses.infeasibility_ray.as_ref();
                    assert!(
                        ray.is_some_and(|r| r.check(&prob, level(&prob), &[], &[]).is_ok()),
                        "{label}"
                    );
                }
                search::SolveStatus::FeasibleStopped { reason }
                | search::SolveStatus::UnsettledStopped { reason } => {
                    assert!(
                        matches!(
                            reason,
                            clock::StopReason::WorkLimit | clock::StopReason::Fault
                        ),
                        "{label}: {reason:?}"
                    );
                    let dual = out.levels.first().and_then(|l| l.best_dual_bound.as_ref());
                    assert!(dual.is_none(), "{label}: dual {dual:?}");
                }
                status => panic!("{label}: {status:?}"),
            }
        }

        // The integer free pair's tree closes every leaf on the stand-in corner `x = y = ±2^53`.
        for sign in [1, -1] {
            let out = solve(&free_pair(sign, column::Integrality::Integer), &starved());
            assert_eq!(
                out.status,
                search::SolveStatus::FeasibleStopped {
                    reason: clock::StopReason::WorkLimit
                },
                "{sign}"
            );
        }
    }

    #[test]
    fn bounded_unboxed_ladder_stays_optimal() {
        for k in [0, 1, 2, 4, 8] {
            for integrality in [
                column::Integrality::Continuous,
                column::Integrality::Integer,
            ] {
                let prob = bounded_free(k, integrality);
                let out = solve(&prob, &policy::MipPolicy::default());
                assert_eq!(
                    out.status,
                    search::SolveStatus::Optimal,
                    "k={k} {integrality:?}"
                );
            }
        }
    }
}
