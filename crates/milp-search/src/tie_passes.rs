//! Optimal-face lexicographic tie-breaking passes with exact objective optimization and verification.

use std::collections::BTreeMap;
use std::ops::ControlFlow;

use milp_core::{check, clock, domain, exec, problem, raw, scale, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::policy;

use crate as search;
use crate::{coordinator, holds, holds_apply, levels};

/// Context passed into [`resolve_optimal_face_ties`].
pub(crate) struct TiePassRequest<'a> {
    pub(crate) base_problem: &'a problem::Problem,
    pub(crate) exact_holds: &'a [(problem::objective::LevelId, number::Rational)],
    pub(crate) face_fixings: &'a [(problem::column::Id, domain::Side, i64)],
    pub(crate) current_incumbent: search::IncumbentRecord,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) cumulative_sub_ticks: &'a mut u64,
    pub(crate) cumulative_stats: &'a mut clock::UnweightedStats,
    pub(crate) metrics_acc: &'a mut metrics::Metrics,
    pub(crate) heur_acc: &'a mut heur::scheduler::HeurScheduler,
}

/// Resolves all declared tie coordinates on the settled optimal face of `base_problem` after
/// every lexicographic objective level has settled `Optimal`.
///
/// Each tie coordinate linear form is optimized as a single exact objective rather than split
/// into lexicographic sub-chunks, preserving the true tie-coordinate optimum.
///
/// Returns `(best_incumbent, stop_reason_if_unsettled)`.
pub(crate) fn resolve_optimal_face_ties(
    mut req: TiePassRequest<'_>,
) -> Result<(search::IncumbentRecord, Option<clock::StopReason>), search::SearchError> {
    let lex_pol = &req.mip_policy.search.lex_hold;
    if lex_pol.optimal_face_tie_resolution.is_off() || req.base_problem.tie().entries().is_empty() {
        return Ok((req.current_incumbent, None));
    }

    let mut coord_map: BTreeMap<u32, Vec<(problem::column::Id, i64)>> = BTreeMap::new();
    for entry in req.base_problem.tie().entries() {
        coord_map
            .entry(entry.coordinate().get())
            .or_default()
            .push((entry.column(), entry.scale()));
    }
    if coord_map.is_empty() {
        return Ok((req.current_incumbent, None));
    }

    let mut face = FacePoint {
        rank: compute_rank(req.base_problem, &req.current_incumbent.point.values)?,
        incumbent: req.current_incumbent.clone(),
    };
    let face_holds = face_holds(&req, &face.incumbent);
    let mut face_problem = match hold_optimal_face(&mut req, &face_holds)? {
        ControlFlow::Continue(held) => held,
        ControlFlow::Break(stop) => return Ok((face.incumbent, stop)),
    };

    let num_coords = coord_map.len();
    for (coord_idx, (_coord_slot, raw_terms)) in coord_map.into_iter().enumerate() {
        if clock::CancelToken::any_cancelled(req.cancel) {
            return Ok((face.incumbent, Some(clock::StopReason::Cancelled)));
        }
        if search::execution_limit_reached(req.mip_policy, *req.cumulative_sub_ticks) {
            return Ok((face.incumbent, Some(clock::StopReason::WorkLimit)));
        }
        let terms = combine_tie_terms(&raw_terms)?;
        if terms.is_empty() {
            continue;
        }
        let res = solve_coordinate(&mut req, &face_problem, &terms, &face.incumbent)?;
        if let Some(improved) = res.incumbent {
            face.adopt_if_better(req.base_problem, &face_holds, &improved)?;
        }

        match res.outcome.status {
            search::SolveStatus::Optimal => {}
            search::SolveStatus::FeasibleStopped { reason }
            | search::SolveStatus::UnsettledStopped { reason } => {
                return Ok((face.incumbent, Some(reason)));
            }
            search::SolveStatus::Infeasible
            | search::SolveStatus::Unbounded
            | search::SolveStatus::InfeasibleOrUnbounded => {
                return Err(search::SearchError::Verify {
                    detail: format!(
                        "optimal-face tie pass returned unexpected status {:?}",
                        res.outcome.status
                    ),
                });
            }
        }
        if coord_idx + 1 < num_coords {
            face_problem = fix_tie_chunk_lower_bound(&face_problem, &terms, &face.incumbent)?;
        }
    }

    Ok((face.incumbent, None))
}

/// Best point known on the optimal face, with its rank over all levels and tie coordinates.
struct FacePoint {
    incumbent: search::IncumbentRecord,
    rank: space::Rank,
}

impl FacePoint {
    /// Moves to `improved` when it stays on the face of `base_problem` and ranks strictly better.
    fn adopt_if_better(
        &mut self,
        base_problem: &problem::Problem,
        face_holds: &[(problem::objective::LevelId, number::Rational)],
        improved: &search::IncumbentRecord,
    ) -> Result<(), search::SearchError> {
        let rats = &improved.point.values;
        if check::check_problem(base_problem, rats, check::CheckMode::Integral).is_err()
            || !holds_satisfied_exact(base_problem, rats, face_holds)
        {
            return Ok(());
        }
        let full_rank = compute_rank(base_problem, rats)?;
        if full_rank < self.rank {
            self.rank = full_rank;
            self.incumbent = search::IncumbentRecord::new(
                heur::PrimalCandidate {
                    values: rats.clone(),
                    objective: self.incumbent.point.objective.clone(),
                    source: improved.point.source,
                    rule: improved.point.rule,
                },
                improved.found_at_node,
                improved.found_work_sub_ticks,
                self.incumbent.rank_objectives.clone(),
                improved.found().origin,
                improved.found().discovery,
            )
            .with_attribution_of(improved)
            .succeeding(Some(&self.incumbent));
        }

        Ok(())
    }
}

/// Exact holds of every level, taking the last one from `incumbent` when none is installed.
fn face_holds(
    req: &TiePassRequest<'_>,
    incumbent: &search::IncumbentRecord,
) -> Vec<(problem::objective::LevelId, number::Rational)> {
    let mut face_holds = req.exact_holds.to_vec();
    if let Some((last_lvl, _)) = req.base_problem.objectives().levels().last()
        && !face_holds.iter().any(|(l, _)| *l == last_lvl)
        && let Some(val) = incumbent.rank_objectives.get(last_lvl.slot())
    {
        face_holds.push((last_lvl, val.clone()));
    }

    face_holds
}

/// Restricts the base problem to its optimal face, breaking with the stop reason when the holds
/// cannot be installed.
fn hold_optimal_face(
    req: &mut TiePassRequest<'_>,
    face_holds: &[(problem::objective::LevelId, number::Rational)],
) -> Result<ControlFlow<Option<clock::StopReason>, problem::Problem>, search::SearchError> {
    let mut held_prob_clone = holds::LexWorkingClone::new(req.base_problem.clone(), req.mip_policy);
    let mut tie_clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        req.mip_policy.execution.family_weights(),
    );
    let tie_lvl = req
        .base_problem
        .objectives()
        .levels()
        .last()
        .map_or_else(|| problem::objective::LevelId::new(0), |(id, _)| id);
    let applied = held_prob_clone.tighten_holds_with_fixings(
        face_holds,
        req.face_fixings,
        tie_lvl,
        &req.mip_policy.search.lex_hold,
        &mut tie_clk,
    )?;
    let tie_delta = tie_clk.take_delta();
    *req.cumulative_sub_ticks = req
        .cumulative_sub_ticks
        .saturating_add(tie_delta.sub_ticks());
    req.cumulative_stats.merge(tie_delta.stats());
    req.metrics_acc
        .record_phase(metrics::Phase::RestartLexHandoff, tie_delta.sub_ticks());

    Ok(match applied {
        holds_apply::HoldStatus::Consistent => {
            ControlFlow::Continue(held_prob_clone.current_problem)
        }
        holds_apply::HoldStatus::Infeasible => ControlFlow::Break(None),
        holds_apply::HoldStatus::Unrepresentable => {
            ControlFlow::Break(Some(clock::StopReason::Fault))
        }
    })
}

/// Optimizes the tie coordinate `terms` over `face_problem` from `incumbent`, charging its work
/// to `req`.
fn solve_coordinate(
    req: &mut TiePassRequest<'_>,
    face_problem: &problem::Problem,
    terms: &[(problem::column::Id, i64)],
    incumbent: &search::IncumbentRecord,
) -> Result<coordinator::SingleLevelResult, search::SearchError> {
    let tie_single_problem = build_single_tie_problem(face_problem, terms)?;
    let mut single_clone = holds::LexWorkingClone::new(tie_single_problem, req.mip_policy);
    single_clone.carried_incumbent = Some(incumbent.clone());

    let single_input = coordinator::SingleLevelInput {
        projected_basis: None,
        clone_state: single_clone,
        active_level: problem::objective::LevelId::new(0),
        held_limits: Vec::new(),
        exact_held: Vec::new(),
        warm_start_points: vec![incumbent.point.values.clone()],
        historical_sub_ticks: *req.cumulative_sub_ticks,
        historical_stats: *req.cumulative_stats,
        ablation: req.heur_acc.ablation_overrides().clone(),
    };
    let res = coordinator::solve_single_level(
        single_input,
        req.mip_policy,
        req.execution,
        req.cancel,
        // The coordinate objective is a synthetic tie key, not a user objective level.
        &mut search::NullObserver,
    )?;
    *req.cumulative_sub_ticks = res.telemetry.cumulative_sub_ticks;
    *req.cumulative_stats = res.telemetry.cumulative_stats;
    levels::merge_counters(req.metrics_acc, &res.telemetry.metrics);
    req.heur_acc.merge_delta(&res.heur_delta);

    Ok(res)
}

fn combine_tie_terms(
    terms: &[(problem::column::Id, i64)],
) -> Result<Vec<(problem::column::Id, i64)>, search::SearchError> {
    let mut acc: BTreeMap<problem::column::Id, i128> = BTreeMap::new();
    for &(col, w) in terms {
        let entry = acc.entry(col).or_insert(0);
        *entry = entry
            .checked_add(i128::from(w))
            .ok_or_else(|| search::SearchError::Model {
                detail: "tie coordinate coefficient sum overflows i128".to_owned(),
            })?;
    }
    let mut out = Vec::with_capacity(acc.len());
    for (col, sum) in acc {
        if sum == 0 {
            continue;
        }
        let coeff = i64::try_from(sum).map_err(|_| search::SearchError::Model {
            detail: "combined tie coordinate coefficient exceeds i64".to_owned(),
        })?;
        out.push((col, coeff));
    }

    Ok(out)
}

/// Rebuilds `face_problem` under `objectives` with `extra_rows` appended and no tie order, keeping
/// its keys, families and rescale. `objective_rescales` replaces the face problem's own.
fn rebuild_face_problem(
    face_problem: &problem::Problem,
    objectives: problem::objective::Objectives,
    extra_rows: Vec<problem::constraint::Constraint>,
    objective_rescales: Option<Vec<scale::ObjectiveRescale>>,
) -> Result<problem::Problem, search::SearchError> {
    let cols: Vec<problem::column::Column> =
        face_problem.columns().iter().map(|(_, c)| *c).collect();
    let constraints: Vec<problem::constraint::Constraint> = face_problem
        .constraints()
        .iter()
        .map(|(_, c)| c.clone())
        .chain(extra_rows)
        .collect();

    let base = problem::Problem::new(
        problem::column::Columns::new(cols),
        problem::constraint::Constraints::new(constraints),
        objectives,
        problem::metadata::TieOrder::default(),
        face_problem.priorities().clone(),
        face_problem.annotations().clone(),
    );
    let keyed =
        base.keyed(face_problem.keys().clone())
            .map_err(|err| search::SearchError::Model {
                detail: err.to_string(),
            })?;
    let with_fam = keyed
        .with_families(face_problem.families().clone())
        .map_err(|err| search::SearchError::Model {
            detail: err.to_string(),
        })?;

    Ok(match (face_problem.rescale(), objective_rescales) {
        (Some(rescale), Some(objs)) => {
            with_fam.with_rescale(scale::Rescale::new(rescale.column_scales().to_vec(), objs))
        }
        (Some(rescale), None) => with_fam.with_rescale(rescale.clone()),
        (None, _) => with_fam,
    })
}

fn build_single_tie_problem(
    face_problem: &problem::Problem,
    terms: &[(problem::column::Id, i64)],
) -> Result<problem::Problem, search::SearchError> {
    let mut neg_terms = Vec::with_capacity(terms.len());
    for &(c, w) in terms {
        let neg = w.checked_neg().ok_or_else(|| search::SearchError::Model {
            detail: "tie coordinate coefficient i64::MIN cannot be negated".to_owned(),
        })?;
        neg_terms.push((c, neg));
    }
    let obj = problem::objective::Objective::new(neg_terms);
    let lvl = problem::objective::Level::new(
        problem::objective::ObjectiveId::new(0),
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    );
    let objs = problem::objective::Objectives::new(vec![obj], vec![lvl]);

    // Keep column scaling aligned with the face problem while leaving the synthetic minimized tie
    // objective unflipped and unshifted.
    let unscaled = scale::ObjectiveRescale::new(
        raw::RawSense::Minimize,
        number::Rational::one(),
        number::Rational::zero(),
    );
    rebuild_face_problem(face_problem, objs, Vec::new(), Some(vec![unscaled]))
}

fn fix_tie_chunk_lower_bound(
    face_problem: &problem::Problem,
    terms: &[(problem::column::Id, i64)],
    incumbent: &search::IncumbentRecord,
) -> Result<problem::Problem, search::SearchError> {
    let mut sum: i128 = 0;
    for &(col, w) in terms {
        let rat =
            incumbent
                .point
                .values
                .get(col.slot())
                .ok_or_else(|| search::SearchError::Model {
                    detail: "incumbent missing tie coordinate column value".to_owned(),
                })?;
        let x = rat.as_i128().ok_or_else(|| search::SearchError::Model {
            detail: "tie coordinate term requires an exact integer value within i128".to_owned(),
        })?;
        let prod = i128::from(w)
            .checked_mul(x)
            .ok_or_else(|| search::SearchError::Model {
                detail: "tie coordinate weighted term overflows i128".to_owned(),
            })?;
        sum = sum
            .checked_add(prod)
            .ok_or_else(|| search::SearchError::Model {
                detail: "tie coordinate lower-bound sum overflows i128".to_owned(),
            })?;
    }
    let rhs_i64 = i64::try_from(sum).map_err(|_| search::SearchError::Model {
        detail: "tie coordinate lower-bound sum exceeds i64".to_owned(),
    })?;
    let lin =
        problem::constraint::LinearConstraint::new(terms.to_vec(), domain::Range::AtLeast(rhs_i64));
    let bound_row = problem::constraint::Constraint::linear(
        lin,
        problem::constraint::Origin::Level(problem::objective::LevelId::new(0)),
    );

    rebuild_face_problem(
        face_problem,
        face_problem.objectives().clone(),
        vec![bound_row],
        None,
    )
}

fn holds_satisfied_exact(
    prob: &problem::Problem,
    point: &[number::Rational],
    holds: &[(problem::objective::LevelId, number::Rational)],
) -> bool {
    for &(lvl_id, ref lim) in holds {
        let Some(lvl) = prob.objectives().level(lvl_id) else {
            return false;
        };
        let Some(obj) = prob.objectives().objective(lvl.objective()) else {
            return false;
        };
        let mut val = number::Rational::from(lvl.offset());
        for &(col, coeff) in obj.terms() {
            if let Some(x) = point.get(col.slot()) {
                val += number::Rational::from(coeff) * x;
            }
        }
        if val > *lim {
            return false;
        }
    }
    true
}

fn compute_rank(
    prob: &problem::Problem,
    point: &[number::Rational],
) -> Result<space::Rank, search::SearchError> {
    let mut lvl_vals = Vec::with_capacity(prob.objectives().levels().count());
    for (_lvl_id, lvl) in prob.objectives().levels() {
        let Some(obj) = prob.objectives().objective(lvl.objective()) else {
            return Err(search::SearchError::Model {
                detail: "missing objective in tie evaluation".to_owned(),
            });
        };
        let mut val = number::Rational::from(lvl.offset());
        for &(col, coeff) in obj.terms() {
            if let Some(x) = point.get(col.slot()) {
                val += number::Rational::from(coeff) * x;
            }
        }
        lvl_vals.push(holds::rational_to_core_value(&val)?);
    }

    let max_coord = prob
        .tie()
        .entries()
        .iter()
        .map(|e| e.coordinate().get())
        .max()
        .map_or(0, |m| m as usize + 1);
    let mut tie_vals_i128 = vec![0_i128; max_coord];
    for entry in prob.tie().entries() {
        let slot = tie_vals_i128
            .get_mut(entry.coordinate().get() as usize)
            .ok_or_else(|| search::SearchError::Model {
                detail: "tie coordinate slot out of bounds".to_owned(),
            })?;
        let rat = point
            .get(entry.column().slot())
            .ok_or_else(|| search::SearchError::Model {
                detail: "point missing tie coordinate column value".to_owned(),
            })?;
        let x = rat.as_i128().ok_or_else(|| search::SearchError::Model {
            detail: "tie coordinate term requires an exact integer value within i128".to_owned(),
        })?;
        let prod =
            i128::from(entry.scale())
                .checked_mul(x)
                .ok_or_else(|| search::SearchError::Model {
                    detail: "tie coordinate weighted term overflows i128".to_owned(),
                })?;
        *slot = slot
            .checked_add(prod)
            .ok_or_else(|| search::SearchError::Model {
                detail: "tie coordinate sum overflows i128".to_owned(),
            })?;
    }
    let mut tie_vals = Vec::with_capacity(tie_vals_i128.len());
    for sum in tie_vals_i128 {
        tie_vals.push(i64::try_from(sum).map_err(|_| search::SearchError::Model {
            detail: "tie coordinate sum exceeds i64".to_owned(),
        })?);
    }

    Ok(space::Rank::new(lvl_vals, tie_vals))
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, exec, problem};
    use milp_exact::number;
    use milp_heur as heur;
    use milp_model::kernel::metrics;
    use milp_model::policy;

    #[test]
    fn full_tie_coordinate_finds_global_tie_winner_without_lex_splitting() {
        // Minimize 0 subject to x0 + x1 <= 1, x0 + x2 <= 1 (all binary).
        // Tie coordinate 0: 4*x0 + 3*x1 + 3*x2 (maximized).
        // Lex splitting at shift=2 (max_chunk_coeff=4) would optimize 4*x0 first, pick (1,0,0) = 4,
        // and miss the true optimum (0,1,1) = 6.
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_linear_domain(
            vec![(x0, 1), (x2, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("c1");
        b.add_level(
            problem::objective::Sense::Minimize,
            Vec::<(problem::column::Id, i64)>::new(),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            x0,
            4,
        ))
        .expect("t0");
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            x1,
            3,
        ))
        .expect("t1");
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            x2,
            3,
        ))
        .expect("t2");
        let prob = b.build().expect("prob");

        let mut mip = policy::MipPolicy::default();
        mip.search.lex_hold.optimal_face_tie_resolution = policy::Switch::On;
        mip.search.lex_hold.superincreasing_chunk_shift = policy::ShiftCap::const_clamped(2);
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("w1"));
        let start = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![
                    number::Rational::from(1_i64),
                    number::Rational::zero(),
                    number::Rational::zero(),
                ],
                objective: number::Rational::zero(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::zero()],
        );
        let mut cum_ticks = 100_u64;
        let mut cum_stats = clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]);
        let mut metrics_acc = metrics::Metrics::new();
        let mut heur_acc = heur::scheduler::HeurScheduler::from_heur_policy(&mip.heur);

        let (winner, stop) = super::resolve_optimal_face_ties(super::TiePassRequest {
            base_problem: &prob,
            exact_holds: &[],
            face_fixings: &[],
            current_incumbent: start,
            mip_policy: &mip,
            execution: &execution,
            cancel: None,
            cumulative_sub_ticks: &mut cum_ticks,
            cumulative_stats: &mut cum_stats,
            metrics_acc: &mut metrics_acc,
            heur_acc: &mut heur_acc,
        })
        .expect("tie pass");
        assert_eq!(stop, None);
        assert_eq!(
            winner.point.values,
            vec![
                number::Rational::zero(),
                number::Rational::from(1_i64),
                number::Rational::from(1_i64),
            ]
        );
        assert!(cum_ticks > 100);
        // found_work_sub_ticks must not double-count historical cumulative sub-ticks.
        assert!(winner.found_work_sub_ticks <= cum_ticks);
    }

    #[test]
    fn tie_helpers_reject_i64_min_and_fractional_values_explicitly() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            x0,
            1,
        ))
        .expect("t0");
        let prob = b.build().expect("prob");

        assert!(super::build_single_tie_problem(&prob, &[(x0, i64::MIN)]).is_err());

        let frac_inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::new(1, 2).expect("1/2")],
                objective: number::Rational::new(1, 2).expect("1/2"),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::new(1, 2).expect("1/2")],
        );
        assert!(super::fix_tie_chunk_lower_bound(&prob, &[(x0, 1)], &frac_inc).is_err());
        assert!(super::compute_rank(&prob, &frac_inc.point.values).is_err());
    }

    #[test]
    fn tie_helpers_preserve_rescale_metadata() {
        use milp_core::{raw, scale};

        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let base = b.build().expect("prob");
        let rescaled = base.with_rescale(scale::Rescale::new(
            vec![number::Rational::new(1, 2).expect("1/2")],
            vec![scale::ObjectiveRescale::new(
                raw::RawSense::Maximize,
                number::Rational::from(2_i64),
                number::Rational::from(5_i64),
            )],
        ));

        let single = super::build_single_tie_problem(&rescaled, &[(x0, 3)]).expect("single");
        let r_single = single.rescale().expect("rescale preserved on single");
        assert_eq!(
            r_single.column_scales(),
            &[number::Rational::new(1, 2).expect("1/2")]
        );
        assert_eq!(r_single.objectives().len(), 1);
        let obj0 = r_single.objectives().first().expect("obj0");
        assert_eq!(obj0.sense(), raw::RawSense::Minimize);
        assert_eq!(obj0.sigma(), &number::Rational::one());
        assert_eq!(obj0.constant(), &number::Rational::zero());

        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64)],
                objective: number::Rational::from(1_i64),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(1_i64)],
        );
        let bounded = super::fix_tie_chunk_lower_bound(&rescaled, &[(x0, 3)], &inc).expect("bound");
        assert_eq!(bounded.rescale(), rescaled.rescale());
    }

    #[test]
    fn multi_coordinate_tie_pass_interrupted_preserves_improvement_and_face_fixings() {
        // Two independent tie coordinates plus a face-fixed column `z` held at 0.
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let z = b.add_binary().expect("z");
        let y0 = b.add_binary().expect("y0");
        b.add_linear_domain(
            vec![(x0, 1), (z, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_level(
            problem::objective::Sense::Minimize,
            Vec::<(problem::column::Id, i64)>::new(),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            x0,
            2,
        ))
        .expect("t0");
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(0),
            z,
            5,
        ))
        .expect("t1");
        b.tie(problem::metadata::TieEntry::new(
            problem::metadata::TieCoordinate::new(1),
            y0,
            1,
        ))
        .expect("t2");
        let prob = b.build().expect("prob");

        let mut base_mip = policy::MipPolicy::default();
        base_mip.search.lex_hold.optimal_face_tie_resolution = policy::Switch::On;
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("w1"));
        let face_fixings = [(z, domain::Side::Upper, 0)];
        let start = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![
                    number::Rational::zero(),
                    number::Rational::zero(),
                    number::Rational::zero(),
                ],
                objective: number::Rational::zero(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::zero()],
        );

        // First measure work consumed through coordinate 0 on a 1-coordinate twin.
        let mut b_one = problem::builder::Builder::new();
        let ox0 = b_one.add_binary().expect("ox0");
        let oz = b_one.add_binary().expect("oz");
        let _oy0 = b_one.add_binary().expect("oy0");
        b_one
            .add_linear_domain(
                vec![(ox0, 1), (oz, 1)],
                domain::Range::AtMost(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("oc0");
        b_one
            .add_level(
                problem::objective::Sense::Minimize,
                Vec::<(problem::column::Id, i64)>::new(),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("oobj");
        b_one
            .tie(problem::metadata::TieEntry::new(
                problem::metadata::TieCoordinate::new(0),
                ox0,
                2,
            ))
            .expect("ot0");
        b_one
            .tie(problem::metadata::TieEntry::new(
                problem::metadata::TieCoordinate::new(0),
                oz,
                5,
            ))
            .expect("ot1");
        let prob_one = b_one.build().expect("prob_one");

        let mut ticks_one = 0_u64;
        let mut stats_one = clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]);
        let mut metrics_one = metrics::Metrics::new();
        let mut heur_one = heur::scheduler::HeurScheduler::from_heur_policy(&base_mip.heur);
        let (win_one, stop_one) = super::resolve_optimal_face_ties(super::TiePassRequest {
            base_problem: &prob_one,
            exact_holds: &[],
            face_fixings: &[(oz, domain::Side::Upper, 0)],
            current_incumbent: start.clone(),
            mip_policy: &base_mip,
            execution: &execution,
            cancel: None,
            cumulative_sub_ticks: &mut ticks_one,
            cumulative_stats: &mut stats_one,
            metrics_acc: &mut metrics_one,
            heur_acc: &mut heur_one,
        })
        .expect("coord 0 baseline");
        assert_eq!(stop_one, None);
        assert_eq!(win_one.point.values.first(), Some(&number::Rational::one()));
        assert_eq!(win_one.point.values.get(1), Some(&number::Rational::zero()));

        // WorkLimit right at coord 0's completion ticks interrupts before coord 1 finishes,
        // preserving the improved coord-0 incumbent and exact face fixing z == 0.
        let mut limited_mip = base_mip;
        limited_mip.execution.work_limit =
            Some(policy::DetBudget::from_sub_ticks(ticks_one.max(1)));
        let mut cum_ticks = 0_u64;
        let mut cum_stats = clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]);
        let mut metrics_acc = metrics::Metrics::new();
        let mut heur_acc = heur::scheduler::HeurScheduler::from_heur_policy(&limited_mip.heur);
        let (winner, stop) = super::resolve_optimal_face_ties(super::TiePassRequest {
            base_problem: &prob,
            exact_holds: &[],
            face_fixings: &face_fixings,
            current_incumbent: start.clone(),
            mip_policy: &limited_mip,
            execution: &execution,
            cancel: None,
            cumulative_sub_ticks: &mut cum_ticks,
            cumulative_stats: &mut cum_stats,
            metrics_acc: &mut metrics_acc,
            heur_acc: &mut heur_acc,
        })
        .expect("interrupted tie pass");
        assert_eq!(stop, Some(clock::StopReason::WorkLimit));
        assert_eq!(winner.point.values.first(), Some(&number::Rational::one()));
        assert_eq!(winner.point.values.get(1), Some(&number::Rational::zero()));
        assert_eq!(winner.point.values.get(2), Some(&number::Rational::zero()));

        // Pre-cancelled token immediately returns Cancelled without violating face_fixings.
        let cancel = clock::CancelToken::new();
        cancel.cancel();
        let mut cum_ticks_c = 0_u64;
        let mut cum_stats_c = clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]);
        let mut metrics_c = metrics::Metrics::new();
        let mut heur_c = heur::scheduler::HeurScheduler::from_heur_policy(&base_mip.heur);
        let (winner_c, stop_c) = super::resolve_optimal_face_ties(super::TiePassRequest {
            base_problem: &prob,
            exact_holds: &[],
            face_fixings: &face_fixings,
            current_incumbent: start,
            mip_policy: &base_mip,
            execution: &execution,
            cancel: Some(&cancel),
            cumulative_sub_ticks: &mut cum_ticks_c,
            cumulative_stats: &mut cum_stats_c,
            metrics_acc: &mut metrics_c,
            heur_acc: &mut heur_c,
        })
        .expect("cancelled tie pass");
        assert_eq!(stop_c, Some(clock::StopReason::Cancelled));
        assert_eq!(
            winner_c.point.values.first(),
            Some(&number::Rational::zero())
        );
        assert_eq!(
            winner_c.point.values.get(1),
            Some(&number::Rational::zero())
        );
        assert_eq!(
            winner_c.point.values.get(2),
            Some(&number::Rational::zero())
        );
    }
}
