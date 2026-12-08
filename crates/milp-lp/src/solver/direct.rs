//! Direct `scale::ScaledSpec` lowering, steering agreement, and exact solve pipeline.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::{clock, invariant as core_invariant, scale};
use milp_exact::number;
use milp_simplex::engine::{self as simplex_engine, settings as simplex_settings};
use milp_simplex::model::{
    self as simplex_model, builder as simplex_builder, column as simplex_column,
    row as simplex_row, term as simplex_term,
};
use milp_simplex::{bound as simplex_bound, solve as simplex_solve};

use crate::solver;
use crate::solver::{outcome, polish, presolve, row_scale, verify};

#[derive(Clone)]
pub(crate) struct RowMeta {
    pub(crate) id: simplex_row::Id,
    pub(crate) terms: Vec<(u32, i64)>,
    pub(crate) range: simplex_row::Range,
}

impl RowMeta {
    pub(crate) fn as_view(&self, cols: &[verify::ActiveCol]) -> Option<verify::RowView<'_>> {
        verify::make_row_view(self.id, &self.terms, self.range, cols)
    }
}

pub(crate) struct LoweredScaled {
    pub(crate) model: Arc<simplex_model::Model>,
    pub(crate) cols: Vec<verify::ActiveCol>,
    pub(crate) rows: Vec<RowMeta>,
    pub(crate) costs_min: Vec<i64>,
}

pub(crate) fn lower_scaled_spec(
    spec: &scale::ScaledSpec,
) -> Result<LoweredScaled, solver::LpError> {
    let mut sb = simplex_builder::Builder::new();
    let mut cols = Vec::with_capacity(spec.columns.len());
    for col in &spec.columns {
        let bounds = simplex_column::Bounds::new(col.bounds.lower(), col.bounds.upper())
            .map_err(|_| solver::LpError::Overflow)?;
        let steering = simplex_column::Steering::of(
            simplex_column::SideRole::from_steering(col.lower_side.is_free()),
            simplex_column::SideRole::from_steering(col.upper_side.is_free()),
        );
        let id = if steering.any() {
            sb.steered(bounds, steering)
        } else {
            sb.column(bounds)
        }
        .map_err(|_| solver::LpError::Overflow)?;
        cols.push(verify::ActiveCol {
            id,
            lower: col.bounds.lower(),
            upper: col.bounds.upper(),
            free_lower: verify::SideFreedom::from_free(steering.lower.is_steering()),
            free_upper: verify::SideFreedom::from_free(steering.upper.is_steering()),
        });
    }

    let mut rows = Vec::with_capacity(spec.rows.len());
    let mut expected_steering = Vec::with_capacity(spec.rows.len());
    for r in &spec.rows {
        let mut pairs = Vec::with_capacity(r.terms.len());
        let mut indexed = Vec::with_capacity(r.terms.len());
        let (mut act_lo, mut act_hi) = (0_i128, 0_i128);
        let (mut st_lo, mut st_hi) = (false, false);
        for &(col_idx, coeff) in &r.terms {
            let col_u32 = u32::try_from(col_idx)
                .map_err(|_| solver::LpError::TooManyItems { kind: "columns" })?;
            let col_info = cols
                .get(col_idx)
                .ok_or_else(|| solver::LpError::UnknownVar(solver::Var::from_slot(col_u32)))?;
            let val = coeff.get();
            pairs.push((col_info.id, val));
            indexed.push((col_u32, val));

            let at_lo = i128::from(val) * i128::from(col_info.lower);
            let at_hi = i128::from(val) * i128::from(col_info.upper);
            act_lo = act_lo
                .checked_add(at_lo.min(at_hi))
                .ok_or(solver::LpError::Overflow)?;
            act_hi = act_hi
                .checked_add(at_lo.max(at_hi))
                .ok_or(solver::LpError::Overflow)?;
            let (to_lo, to_hi) = if val < 0 {
                (col_info.free_upper.is_free(), col_info.free_lower.is_free())
            } else {
                (col_info.free_lower.is_free(), col_info.free_upper.is_free())
            };
            st_lo |= to_lo;
            st_hi |= to_hi;
        }
        let (own_lo, own_hi) = r.range.bounds();
        expected_steering.push((
            st_lo && own_lo.is_none_or(|own| i128::from(own) < act_lo),
            st_hi && own_hi.is_none_or(|own| i128::from(own) > act_hi),
        ));

        let simplex_terms =
            simplex_term::Terms::from_values(pairs).map_err(|_| solver::LpError::Overflow)?;
        let range = row_scale::domain_range_to_simplex(r.range)?;
        let id = sb
            .row(simplex_terms, range)
            .map_err(row_scale::map_builder_row_err)?;
        rows.push(RowMeta {
            id,
            terms: indexed,
            range,
        });
    }

    let mut costs_min = vec![0_i64; cols.len()];
    let mut obj_pairs = Vec::new();
    if let Some(obj) = spec.objectives.first() {
        for &(col_idx, coeff) in &obj.terms {
            let col_info = cols.get(col_idx).ok_or_else(|| {
                solver::LpError::UnknownVar(solver::Var::from_slot(
                    u32::try_from(col_idx).unwrap_or(u32::MAX),
                ))
            })?;
            let val = coeff.get();
            if let Some(slot) = costs_min.get_mut(col_idx) {
                *slot = val;
            }
            obj_pairs.push((col_info.id, val));
        }
    }
    let obj_terms =
        simplex_term::Terms::from_values(obj_pairs).map_err(|_| solver::LpError::Overflow)?;
    let (sb, _) = sb
        .lp_objective(obj_terms)
        .map_err(|_| solver::LpError::Overflow)?;
    let model = Arc::new(sb.build());

    for (idx, (meta, &(exp_lo, exp_hi))) in rows.iter().zip(&expected_steering).enumerate() {
        let actual = model
            .steering(simplex_bound::Target::Row(meta.id))
            .unwrap_or_default();
        if (actual.lower.is_steering(), actual.upper.is_steering()) != (exp_lo, exp_hi) {
            return Err(solver::LpError::SteeringMismatch { row: idx });
        }
    }

    Ok(LoweredScaled {
        model,
        cols,
        rows,
        costs_min,
    })
}

pub(crate) fn solve_scaled_impl(
    spec: &scale::ScaledSpec,
    options: &solver::LpOptions,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> Result<solver::LpOutcome, solver::LpError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Ok(solver::LpOutcome::simple(solver::LpVerdict::Cancelled, 0));
    }

    let lowered = lower_scaled_spec(spec)?;
    let mut presolved_pivots = 0_u64;
    if options.presolve == solver::PresolveMode::Auto {
        match presolve::try_solve_presolved(spec, &lowered, options, clock, cancel)? {
            presolve::PresolvedRun::Done(outcome) => return Ok(*outcome),
            presolve::PresolvedRun::Fallback(pivs) => presolved_pivots = pivs,
        }
    }

    let num_rows = usize::try_from(lowered.model.rows()).unwrap_or(usize::MAX);
    let eng_settings = polish::build_engine_settings(options, num_rows);
    let mut eng = simplex_engine::Engine::new(Arc::clone(&lowered.model), eng_settings);
    let before = eng.counters();
    let cap = options
        .pivot_limit
        .map_or(solver::PivotLimit::DEFAULT.get(), solver::PivotLimit::get);
    let req =
        simplex_solve::Request::new(simplex_solve::Budget::new(simplex_solve::Pivots::new(cap)));
    let row_views = lowered
        .rows
        .iter()
        .map(|r| r.as_view(&lowered.cols))
        .collect::<Option<Vec<_>>>()
        .ok_or(solver::LpError::Overflow)?;
    let need_duals = if spec.rescale.is_identity() {
        verify::NeedDuals::Yes
    } else {
        verify::NeedDuals::No
    };

    enum DirectStop {
        Infeasible(solver::FarkasProof),
        Optimal(verify::BasisCheck),
        Unsolved {
            verdict: solver::LpVerdict,
            scaled_bound: Option<number::Rational>,
        },
        Cutoff,
    }

    let stop = match eng.solve_with_cancel(req, cancel) {
        Err(_) => {
            let after = eng.counters();
            polish::record_counters(clock, before, after);
            return Err(solver::LpError::Invariant(core_invariant::Error::new(
                &"milp_lp::solver::solve_scaled",
            )));
        }
        Ok(simplex_solve::Outcome::Infeasible(farkas)) => {
            DirectStop::Infeasible(polish::farkas_from_simplex(&farkas))
        }
        Ok(simplex_solve::Outcome::Optimal(view)) => DirectStop::Optimal(verify::evaluate_basis(
            &view,
            &lowered.cols,
            &row_views,
            &lowered.costs_min,
            0,
            need_duals,
            cancel,
        )),
        Ok(simplex_solve::Outcome::Unsolved(u)) => {
            if matches!(
                u.cause,
                simplex_solve::Cause::Numerical(
                    simplex_solve::Trouble::Dual | simplex_solve::Trouble::Vertex
                )
            ) && options.polish == solver::PolishMode::Auto
            {
                DirectStop::Optimal(verify::BasisCheck::InvalidBasis)
            } else {
                let verdict = match u.cause {
                    simplex_solve::Cause::Cancelled => solver::LpVerdict::Cancelled,
                    simplex_solve::Cause::Budget => solver::LpVerdict::PivotLimit,
                    simplex_solve::Cause::Numerical(_) | _ => solver::LpVerdict::Unsolved,
                };
                let scaled_bound = u.bound.map(|b| number::Rational::from_value(b.value()));
                DirectStop::Unsolved {
                    verdict,
                    scaled_bound,
                }
            }
        }
        Ok(simplex_solve::Outcome::Cutoff(_)) => DirectStop::Cutoff,
        Ok(_) => DirectStop::Unsolved {
            verdict: solver::LpVerdict::Unsolved,
            scaled_bound: None,
        },
    };
    let after = eng.counters();
    polish::record_counters(clock, before, after);
    let mut pivots = presolved_pivots.saturating_add(after.pivots);

    match stop {
        DirectStop::Infeasible(farkas) => Ok(solver::LpOutcome {
            proof: solver::FeasibilityProof {
                farkas: Some(farkas),
                ray: None,
            },
            ..solver::LpOutcome::simple(solver::LpVerdict::Infeasible, pivots)
        }),
        DirectStop::Optimal(mut check) => {
            if matches!(check, verify::BasisCheck::InvalidBasis)
                && cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
            {
                return Ok(solver::LpOutcome::simple(
                    solver::LpVerdict::Cancelled,
                    pivots,
                ));
            }
            if matches!(check, verify::BasisCheck::InvalidBasis)
                && options.polish == solver::PolishMode::Auto
            {
                let polished = polish::polish_basis(
                    polish::PolishContext {
                        model: &lowered.model,
                        base_settings: eng_settings,
                        cols: &lowered.cols,
                        rows: &row_views,
                        costs_min: &lowered.costs_min,
                        offset_min: 0,
                        need_duals,
                    },
                    &eng,
                    clock,
                    cancel,
                );
                pivots = pivots.saturating_add(polished.pivots);
                if polished.cancel_state == polish::PolishCancel::Cancelled {
                    return Ok(solver::LpOutcome::simple(
                        solver::LpVerdict::Cancelled,
                        pivots,
                    ));
                }
                check = polished.check;
            }
            match check {
                verify::BasisCheck::Optimal(opt) => {
                    outcome_from_optimal(spec, *opt, need_duals, pivots)
                }
                verify::BasisCheck::UnboundedRay { ray, primals } => outcome_from_ray(
                    RayEvalContext {
                        spec,
                        lowered: &lowered,
                        row_views: &row_views,
                        eng_settings,
                    },
                    ray,
                    primals,
                    pivots,
                    clock,
                    cancel,
                ),
                verify::BasisCheck::InvalidBasis => {
                    let verdict = if clock::CancelToken::flag_cancelled(cancel) {
                        solver::LpVerdict::Cancelled
                    } else {
                        solver::LpVerdict::Unsolved
                    };
                    Ok(solver::LpOutcome::simple(verdict, pivots))
                }
            }
        }
        DirectStop::Unsolved {
            verdict,
            scaled_bound,
        } => {
            let bound = scaled_bound
                .as_ref()
                .map(|sb| unscale_obj(spec, sb))
                .transpose()?;
            Ok(solver::LpOutcome {
                exact: solver::ExactOutcome {
                    bound,
                    ..solver::ExactOutcome::default()
                },
                scaled: solver::ScaledOutcome {
                    bound: scaled_bound,
                    ..solver::ScaledOutcome::default()
                },
                ..solver::LpOutcome::simple(verdict, pivots)
            })
        }
        DirectStop::Cutoff => Ok(solver::LpOutcome::simple(
            solver::LpVerdict::Unsolved,
            pivots,
        )),
    }
}

fn unscale_obj(
    spec: &scale::ScaledSpec,
    scaled_obj: &number::Rational,
) -> Result<number::Rational, solver::LpError> {
    if spec.rescale.objectives().is_empty() {
        Ok(scaled_obj.clone())
    } else {
        Ok(spec.rescale.unscale_objective(0, scaled_obj)?)
    }
}

fn outcome_from_optimal(
    spec: &scale::ScaledSpec,
    opt: verify::VerifiedOptimal,
    need_duals: verify::NeedDuals,
    pivots: u64,
) -> Result<solver::LpOutcome, solver::LpError> {
    let objective = unscale_obj(spec, &opt.objective_min)?;
    let primals = spec.rescale.unscale_primal(&opt.primals)?;
    let (duals, reduced_costs) = if need_duals == verify::NeedDuals::Yes {
        (Some(opt.duals_min), Some(opt.reduced_costs_min))
    } else {
        (None, None)
    };

    Ok(solver::LpOutcome {
        verdict: solver::LpVerdict::Optimal,
        exact: solver::ExactOutcome {
            objective: Some(objective.clone()),
            bound: Some(objective),
            primals: Some(primals),
            duals,
            reduced_costs,
        },
        scaled: solver::ScaledOutcome {
            objective: Some(opt.objective_min.clone()),
            bound: Some(opt.objective_min),
            primals: Some(opt.primals),
        },
        proof: solver::FeasibilityProof::default(),
        pivots,
    })
}

struct RayEvalContext<'a> {
    spec: &'a scale::ScaledSpec,
    lowered: &'a LoweredScaled,
    row_views: &'a [verify::RowView<'a>],
    eng_settings: simplex_settings::Settings,
}

fn outcome_from_ray(
    ctx: RayEvalContext<'_>,
    ray: Vec<(u32, i128)>,
    primals: Option<Vec<number::Rational>>,
    pivots: u64,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> Result<solver::LpOutcome, solver::LpError> {
    outcome::resolve_ray_outcome(
        outcome::RayOutcomeInput {
            model: outcome::ActiveModel {
                active_cols: &ctx.lowered.cols,
                row_views: ctx.row_views,
                col_count: ctx.spec.columns.len(),
                costs_min: Some(&ctx.lowered.costs_min),
            },
            eng_settings: ctx.eng_settings,
            candidate: outcome::RayCandidate {
                rescale: Some(&ctx.spec.rescale),
                ray,
                primals,
                pivots,
            },
        },
        clock,
        cancel,
    )
}
