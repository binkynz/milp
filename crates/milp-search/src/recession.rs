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

use milp_core::{clock, domain, invariant, problem, proof, raw, scale as core_scale};
use milp_exact::number;
use milp_lp::recession as lp_recession;
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_simplex::solve as simplex_solve;

use crate as search;

mod cone;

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

/// Solves the recession LP of `problem` at `active_level` within `held_levels` and returns an exact
/// improving ray, or `None` when its optimum is zero, `problem` has unfixed indicators or lazy
/// families, or the solve or its certification fails.
pub(crate) fn ray_with_held_levels(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<proof::Ray>, search::SearchError> {
    if has_unfixed_indicators_or_families(problem) {
        return Ok(None);
    }
    if let Some(verdict) = pure_linear_recession_settle(
        problem,
        active_level,
        held_levels,
        mip_policy,
        cancel,
        clock,
    )? {
        return Ok(match verdict {
            Recession::Ray(ray) => Some(ray),
            Recession::Bounded | Recession::Undecided { .. } => None,
        });
    }
    let request = session::LpRequest::from_policy(&mip_policy.lp_bridge);
    let cone = match cone::Cone::solve(
        problem,
        active_level,
        None,
        held_levels,
        (mip_policy, request, cancel),
        clock,
    )? {
        Ok(cone) => cone,
        Err(_) => return Ok(None),
    };

    cone.ray(problem, active_level, None, held_levels, clock)
}

/// Solves the recession LP of `problem` at `active_level` within the policy node budget and
/// returns what it proves: a ray, boundedness from a nonnegative safe or exact dual bound, or
/// neither. Also certifies any candidate ray against `base_point` via
/// [`proof::Ray::check_at_rationals`] (required whenever `problem` has unfixed indicators or lazy
/// families).
pub(crate) fn settle_at_with_held_levels(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    base_point: Option<&[number::Rational]>,
    held_levels: proof::HeldLevels<'_>,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Recession, search::SearchError> {
    if base_point.is_none()
        && let Some(verdict) = pure_linear_recession_settle(
            problem,
            active_level,
            held_levels,
            mip_policy,
            cancel,
            clock,
        )?
    {
        return Ok(verdict);
    }
    let request = session::LpRequest::from_policy(&mip_policy.lp_bridge)
        .with_bound_mode(policy::BoundEvalMode::Direct);
    let start = clock.spent_sub_ticks();
    let mut cone = match cone::Cone::solve(
        problem,
        active_level,
        base_point,
        held_levels,
        (mip_policy, request, cancel),
        clock,
    )? {
        Ok(cone) => cone,
        Err(reason) => return Ok(Recession::Undecided { reason }),
    };
    if cone.has_nonnegative_safe_bound() {
        return Ok(Recession::Bounded);
    }
    if let Some(ray) = cone.ray(problem, active_level, base_point, held_levels, clock)? {
        return Ok(Recession::Ray(ray));
    }
    let exact_dual = cone.exact_dual_polish(clock);
    if exact_dual.is_some_and(|bound| !bound.is_negative()) {
        return Ok(Recession::Bounded);
    }
    let reason = if clock::CancelToken::any_cancelled(cancel) {
        clock::StopReason::Cancelled
    } else if clock.spent_sub_ticks().saturating_sub(start) >= request.work.sub_ticks() {
        clock::StopReason::WorkLimit
    } else {
        clock::StopReason::Fault
    };

    Ok(Recession::Undecided { reason })
}

/// Returns `true` when `problem` has lazy families, any indicator whose literal is not fixed in
/// its column bounds, or any fixed-inactive `OnlyIf`/`Iff` indicator with a non-convex outside
/// complement (`Equal` or `Between`), requiring a concrete base point to certify a recession ray.
pub(crate) fn has_unfixed_indicators_or_families(problem: &problem::Problem) -> bool {
    if !problem.families().is_empty() {
        return true;
    }
    problem.constraints().iter().any(|(_, constraint)| {
        if let problem::constraint::ConstraintKind::Indicator(ind) = constraint.kind()
            && let Some(lit) = problem.columns().get(ind.literal())
        {
            if lit.lower() != lit.upper() {
                return true;
            }
            ind.mode().includes_only_if()
                && proof::is_fixed_inactive(lit, ind.active_on())
                && matches!(
                    ind.range(),
                    domain::Range::Equal(_) | domain::Range::Between(_)
                )
        } else {
            false
        }
    })
}

fn pure_linear_recession_settle(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<Recession>, search::SearchError> {
    if !problem.families().is_empty()
        || !problem
            .constraints()
            .iter()
            .all(|(_, con)| con.as_linear().is_some())
        || problem
            .objectives()
            .levels()
            .any(|(id, _)| id < active_level && held_levels_includes(held_levels, id))
    {
        return Ok(None);
    }
    let Some(obj_terms): Option<Vec<(usize, i64)>> = problem
        .objectives()
        .level(active_level)
        .and_then(|level| problem.objectives().objective(level.objective()))
        .map(|obj| {
            obj.terms()
                .iter()
                .map(|&(col, coeff)| (col.slot(), coeff))
                .collect()
        })
    else {
        return Err(invariant::Error::new(&"recession::pure_missing_objective").into());
    };
    let one = number::Rational::one();
    let prime_bounds: Vec<(Option<i64>, Option<i64>)> = problem
        .columns()
        .iter()
        .map(|(_, col)| (col.lower().finite(), col.upper().finite()))
        .collect();
    let rows: Vec<milp_lp::MirrorRow> = problem
        .constraints()
        .iter()
        .filter_map(|(_, con)| {
            let lin = con.as_linear()?;
            Some(milp_lp::MirrorRow {
                terms: lin
                    .terms()
                    .iter()
                    .map(|&(col, coeff)| (col.slot(), coeff))
                    .collect(),
                range: Some(lin.range()),
                scale: one.clone(),
            })
        })
        .collect();
    let objective = milp_lp::MirrorObjective {
        sense: milp_lp::LpSense::Minimize,
        terms: obj_terms,
        rescale: core_scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            one.clone(),
            number::Rational::zero(),
        ),
    };
    let col_scales = vec![one; prime_bounds.len()];
    let mirror = milp_lp::MirrorView {
        prime_bounds: &prime_bounds,
        rows: &rows,
        objective: &objective,
        col_scales: &col_scales,
        col_ids: &[],
    };
    let verdict = settle_mirror(&mirror, mip_policy, cancel, clock)?;
    checked_verdict(problem, active_level, held_levels, verdict).map(Some)
}

/// Maps the engine's `verdict` onto `problem`, keeping a ray only when it verifies exactly.
fn checked_verdict(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    verdict: lp_recession::RecessionVerdict,
) -> Result<Recession, search::SearchError> {
    Ok(match verdict {
        lp_recession::RecessionVerdict::Ray(lp_ray) => {
            let entries = lp_ray
                .entries()
                .iter()
                .map(|&(var, step)| {
                    u32::try_from(var.index())
                        .map(|idx| (problem::column::Id::new(idx), step))
                        .map_err(|_| {
                            search::SearchError::from(invariant::Error::new(
                                &"recession::lp_ray_slot",
                            ))
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let ray = proof::Ray::new(entries);
            let families = problem.families().listed();
            if ray
                .check_with_held_levels(problem, active_level, &[], &families, held_levels)
                .is_ok()
            {
                Recession::Ray(ray)
            } else {
                Recession::Undecided {
                    reason: clock::StopReason::Fault,
                }
            }
        }
        lp_recession::RecessionVerdict::Bounded => Recession::Bounded,
        lp_recession::RecessionVerdict::Undecided { reason } => {
            let mapped = match reason {
                milp_lp::StopReason::Cancelled => clock::StopReason::Cancelled,
                milp_lp::StopReason::WorkLimit => clock::StopReason::WorkLimit,
                milp_lp::StopReason::Completed | milp_lp::StopReason::Aborted | _ => {
                    clock::StopReason::Fault
                }
            };
            Recession::Undecided { reason: mapped }
        }
    })
}

/// Solves the recession LP of `mirror` within the policy node budget, reporting a refused model as
/// undecided and a broken engine invariant as an error.
fn settle_mirror(
    mirror: &milp_lp::MirrorView<'_>,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<lp_recession::RecessionVerdict, search::SearchError> {
    let budget = simplex_solve::Budget::new(simplex_solve::Pivots::new(
        mip_policy.lp_bridge.max_node_pivots.get(),
    ))
    .with_work(mip_policy.lp_bridge.node_work_cap.as_cap());
    let settled = lp_recession::try_settle(
        mirror,
        mip_policy.lp_bridge.to_simplex_policy(),
        budget,
        cancel,
        clock,
    );

    Ok(search::SearchError::recoverable(settled)?.unwrap_or(
        lp_recession::RecessionVerdict::Undecided {
            reason: milp_lp::StopReason::Aborted,
        },
    ))
}

fn held_levels_includes(
    held_levels: proof::HeldLevels<'_>,
    earlier: problem::objective::LevelId,
) -> bool {
    match held_levels {
        proof::HeldLevels::AllEarlier => true,
        proof::HeldLevels::Only(ids) => ids.iter().any(|id| id.slot() == earlier.slot()),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::{clock, domain, exec, invariant, problem, proof, raw, scale as core_scale};
    use milp_exact::number;
    use milp_model::policy;

    use crate as search;
    use crate::SolveDriver as _;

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
        super::settle_at_with_held_levels(
            prob,
            level(prob),
            None,
            milp_core::proof::HeldLevels::AllEarlier,
            pol,
            None,
            &mut clk,
        )
        .expect("recession settle")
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

    struct UnrelatedNoLocksFamily {
        support: [column::Id; 1],
    }

    impl milp_core::space::lazy::LazyFamily for UnrelatedNoLocksFamily {
        fn id(&self) -> milp_core::space::lazy::Id {
            milp_core::space::lazy::Id::new(0)
        }

        fn capabilities(&self) -> milp_core::space::lazy::Capabilities {
            milp_core::space::lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &[]
        }

        fn check(
            &self,
            _point: &milp_core::space::Point,
            _meter: &mut milp_core::space::lazy::Meter,
        ) -> milp_core::space::lazy::Verdict {
            milp_core::space::lazy::Verdict::Holds
        }

        fn complete(
            &self,
            point: &milp_core::space::Point,
            _meter: &mut milp_core::space::lazy::Meter,
        ) -> Option<milp_core::space::Point> {
            Some(point.clone())
        }

        fn separate(
            &self,
            _point: &milp_core::space::Relaxed,
            _out: &mut Vec<constraint::LinearConstraint>,
            _meter: &mut milp_core::space::lazy::Meter,
        ) {
        }

        fn locks(&self, _column: column::Id) -> Option<milp_core::space::lazy::Locks> {
            None
        }
    }

    #[test]
    fn unrelated_lazy_family_without_locks_does_not_freeze_recession_ray() {
        let mut mb = builder::Builder::new();
        let x = mb
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .expect("col"),
            )
            .expect("x");
        let y = mb.add_binary().expect("y");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, -1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let fam = std::sync::Arc::new(UnrelatedNoLocksFamily { support: [y] });
        let prob = mb
            .build()
            .expect("prob")
            .with_families(milp_core::space::lazy::Families::new(vec![fam]))
            .expect("families");

        let pol = policy::MipPolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
        let base_pt = [number::Rational::from(0_i64), number::Rational::from(0_i64)];
        let verdict = super::settle_at_with_held_levels(
            &prob,
            level(&prob),
            Some(&base_pt),
            proof::HeldLevels::AllEarlier,
            &pol,
            None,
            &mut clk,
        )
        .expect("settle");
        match verdict {
            super::Recession::Ray(ray) => {
                assert_eq!(ray.entries(), &[(x, 1)]);
            }
            other => panic!("expected Ray([(x, 1)]), got {other:?}"),
        }
    }

    // One column scale more than the recession has columns: its ray cannot be mapped back.
    #[test]
    fn an_engine_fault_in_the_recession_solve_is_an_error_not_undecided() {
        let one = number::Rational::from(1_i64);
        let objective = milp_lp::MirrorObjective {
            sense: milp_lp::LpSense::Minimize,
            terms: vec![(0, -1)],
            rescale: core_scale::ObjectiveRescale::new(
                raw::RawSense::Minimize,
                one.clone(),
                number::Rational::from(0_i64),
            ),
        };
        let pol = policy::MipPolicy::default();
        let run = |col_scales: &[number::Rational]| {
            let mirror = milp_lp::MirrorView {
                prime_bounds: &[(Some(0), None)],
                rows: &[],
                objective: &objective,
                col_scales,
                col_ids: &[],
            };
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
            super::settle_mirror(&mirror, &pol, None, &mut clk)
        };
        assert!(matches!(
            run(std::slice::from_ref(&one)),
            Ok(milp_lp::recession::RecessionVerdict::Ray(_))
        ));
        let Err(search::SearchError::Invariant { detail }) = run(&[one.clone(), one]) else {
            panic!("expected the engine fault");
        };
        assert_eq!(detail.origin(), invariant::Origin::Engine);
        assert_eq!(detail.at(), "recession::ray_column_mismatch");
    }
}
