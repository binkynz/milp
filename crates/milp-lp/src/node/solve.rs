//! Solve execution, outcome classification, and Farkas certification for [`node::NodeLp`].

use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_traits::{One as _, Signed as _};

use milp_core::model::{column as model_col, value as model_value};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, invariant as core_invariant};
use milp_exact::number;
use milp_simplex::bound::{self as simplex_bound, certificate as simplex_cert};
use milp_simplex::engine::settings as simplex_settings;
use milp_simplex::model::row as simplex_row;
use milp_simplex::solve as simplex_solve;

use crate::node::{cuts, manage};
use crate::{node, solver};

impl node::NodeLp {
    /// Solves the node LP relaxation under `request`, recording work into `clock` and polling
    /// `cancel`.
    pub fn solve_with_cancel(
        &mut self,
        request: node::NodeSolveRequest,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> Result<node::NodeOutcome, node::NodeError> {
        let before = self.runtime.engine.counters();
        let simplex_req = simplex_solve::Request::new(simplex_solve::Budget::new(
            simplex_solve::Pivots::new(request.pivot_limit.get()),
        ))
        .with_cutoff(request.cutoff)
        .with_bound(match request.bound_policy {
            node::BoundEvaluationPolicy::Each => simplex_solve::Bound::Each,
            node::BoundEvaluationPolicy::OnDemand => simplex_solve::Bound::Asked,
        });
        let classified = {
            let raw = self
                .runtime
                .engine
                .solve_with_cancel(simplex_req, cancel)
                .map_err(|_| {
                    node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::solve"))
                })?;
            classify_outcome_parts(
                &self.model,
                &self.cuts,
                &self.scope.lineage,
                raw,
                request.collect_reduced_costs,
            )
        };
        let after = self.runtime.engine.counters();
        solver::record_counters(clock, before, after);
        if after.pivots != before.pivots {
            self.runtime.loaded_basis = None;
        }

        classified
    }

    /// Solves the current LP warm-started strictly for steering `f64` primal values
    /// (skipping exact rational bound/certificate evaluation), returning `None` if infeasible
    /// or cancelled without an iterate.
    pub fn solve_steered_primals(
        &mut self,
        pivot_limit: solver::PivotLimit,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Vec<f64>>, node::NodeError> {
        let before = self.runtime.engine.counters();
        let simplex_req = simplex_solve::Request::new(simplex_solve::Budget::new(
            simplex_solve::Pivots::new(pivot_limit.get()),
        ))
        .with_bound(simplex_solve::Bound::Asked);
        let primals_res = match self.runtime.engine.solve_with_cancel(simplex_req, cancel) {
            Err(_) => Err(node::NodeError::Invariant(core_invariant::Error::new(
                &"milp_lp::node::solve_steered",
            ))),
            Ok(simplex_solve::Outcome::Infeasible(_)) => Ok(None),
            Ok(simplex_solve::Outcome::Optimal(view)) => Ok(Some(
                self.model
                    .ids
                    .columns()
                    .iter()
                    .map(|&col_id| view.value(col_id).unwrap_or(0.0))
                    .collect(),
            )),
            Ok(_) => Ok(self.runtime.engine.iterate().map(|iter| {
                self.model
                    .ids
                    .columns()
                    .iter()
                    .map(|&col_id| iter.value(col_id).unwrap_or(0.0))
                    .collect()
            })),
        };
        let after = self.runtime.engine.counters();
        solver::record_counters(clock, before, after);
        if after.pivots != before.pivots {
            self.runtime.loaded_basis = None;
        }

        primals_res
    }
}

fn classify_outcome_parts(
    model: &manage::NodeModel,
    cuts: &cuts::CutTable,
    lineage: &space_node::Lineage,
    raw: simplex_solve::Outcome<'_>,
    collect_rc: node::CollectReducedCosts,
) -> Result<node::NodeOutcome, node::NodeError> {
    let problem = &model.problem;
    let ids = &model.ids;
    let engine_to_problem_row = &model.engine_to_problem_row;
    match raw {
        simplex_solve::Outcome::Optimal(view) => {
            let objective_approx = view.objective();
            let safe_opt = view.safe().map_err(|_| {
                node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::safe"))
            })?;
            let safe_bound = safe_opt.map(|s| number::Rational::from_value(s.value()));
            let safe_value = safe_bound.as_ref().and_then(rational_to_core_value);
            let primals_approx = ids
                .columns()
                .iter()
                .map(|&col_id| view.value(col_id).unwrap_or(0.0))
                .collect();
            let mut reduced_costs = Vec::new();
            if collect_rc == node::CollectReducedCosts::Yes && safe_bound.is_some() {
                for (col_id, col_def) in problem.columns().iter() {
                    if col_def.integrality() != model_col::Integrality::Integer {
                        continue;
                    }
                    let Some(eng_col) = ids.column(col_id) else {
                        continue;
                    };
                    if let Ok(Some(red)) = view.safe_reduced_cost(eng_col) {
                        let rc = number::Rational::from_value(red.value());
                        let br = rc.to_big_rational();
                        let anchored = if br.is_positive() {
                            col_def.lower().finite().is_some()
                        } else if br.is_negative() {
                            col_def.upper().finite().is_some()
                        } else {
                            false
                        };
                        if anchored {
                            reduced_costs.push(node::SafeReducedCost::new(col_id, rc));
                        }
                    }
                }
            }

            Ok(node::NodeOutcome::Optimal {
                objective_approx,
                safe_bound,
                safe_value,
                primals_approx,
                reduced_costs,
            })
        }
        simplex_solve::Outcome::Infeasible(farkas) => {
            let joined =
                joined_farkas_validity(problem, cuts, lineage, &farkas).ok_or_else(|| {
                    node::NodeError::Invariant(core_invariant::Error::new(
                        &"milp_lp::node::farkas_validity",
                    ))
                })?;
            let margin = number::Rational::from_value(farkas.margin());
            let multipliers = farkas
                .multipliers()
                .iter()
                .map(|&(row_id, mult)| {
                    (
                        origin_of(cuts, engine_to_problem_row, row_id),
                        multiplier_to_rational(mult),
                    )
                })
                .collect();

            Ok(node::NodeOutcome::Infeasible {
                farkas: node::NodeFarkas {
                    proof: node::NodeFarkasProof::new(farkas, joined),
                    margin,
                    multipliers,
                },
            })
        }
        simplex_solve::Outcome::Cutoff(safe) => {
            let safe_bound = number::Rational::from_value(safe.value());
            let safe_value = rational_to_core_value(&safe_bound);

            Ok(node::NodeOutcome::Cutoff {
                safe_bound,
                safe_value,
            })
        }
        simplex_solve::Outcome::Unsolved(u) => {
            let cause = match u.cause {
                simplex_solve::Cause::Budget => node::NodeUnsolvedCause::Budget,
                simplex_solve::Cause::Cancelled => node::NodeUnsolvedCause::Cancelled,
                simplex_solve::Cause::Numerical(_) | _ => node::NodeUnsolvedCause::Numerical,
            };
            let safe_bound = u.bound.map(|s| number::Rational::from_value(s.value()));
            let safe_value = safe_bound.as_ref().and_then(rational_to_core_value);

            Ok(node::NodeOutcome::Unsolved {
                cause,
                safe_bound,
                safe_value,
            })
        }
        _ => Ok(node::NodeOutcome::Unsolved {
            cause: node::NodeUnsolvedCause::Numerical,
            safe_bound: None,
            safe_value: None,
        }),
    }
}

fn origin_of(
    cuts: &cuts::CutTable,
    engine_to_problem_row: &std::collections::BTreeMap<simplex_row::Id, milp_core::model::row::Id>,
    row_id: simplex_row::Id,
) -> cuts::NodeRowOrigin {
    if let Some(&prob_id) = engine_to_problem_row.get(&row_id) {
        return cuts::NodeRowOrigin::Problem(prob_id);
    }
    if let Some(rec) = cuts.by_engine_id(row_id) {
        return cuts::NodeRowOrigin::Cut(rec.row_ref);
    }

    cuts::NodeRowOrigin::Unmapped
}

fn joined_farkas_validity(
    problem: &milp_core::model::problem::MipProblem,
    cuts: &cuts::CutTable,
    lineage: &milp_core::space::node::Lineage,
    farkas: &simplex_cert::Farkas,
) -> Option<validity::Validity> {
    let iter = farkas
        .multipliers()
        .iter()
        .filter_map(|&(row_id, _)| cuts.by_engine_id(row_id).map(|rec| rec.validity));

    validity::Validity::joined_along(problem.validity(), iter, lineage)
}

pub(crate) fn build_node_settings(
    options: solver::LpOptions,
    num_rows: usize,
) -> simplex_settings::Settings {
    let scaling = match options.scaling {
        solver::ScalingMode::Equilibrated => simplex_settings::Scaling::Equilibrated,
        solver::ScalingMode::BoxRow => simplex_settings::Scaling::BoxRow,
    };
    let refactor = if num_rows > options.refactor_amortised_rows {
        simplex_settings::Trigger::Amortised
    } else {
        simplex_settings::DualRules::default().refactor
    };

    let mut settings = simplex_settings::Settings::default();
    settings.dual.scaling = scaling;
    settings.dual.refactor = refactor;
    settings
}

pub(crate) fn map_tightened(t: simplex_bound::Tightened) -> solver::Tightened {
    match t {
        simplex_bound::Tightened::Applied => solver::Tightened::Applied,
        simplex_bound::Tightened::Unchanged => solver::Tightened::Unchanged,
        simplex_bound::Tightened::Empty => solver::Tightened::Empty,
    }
}

fn rational_to_core_value(r: &number::Rational) -> Option<model_value::Value> {
    let (num, den) = r.as_ratio_i128()?;
    model_value::Value::ratio(num, den)
}

fn multiplier_to_rational(mult: simplex_bound::Multiplier) -> number::Rational {
    let num = i128::from(mult.numerator());
    let exp = mult.exponent();
    if exp >= 0 {
        let shift = usize::try_from(exp).unwrap_or(0);
        let den = BigInt::one() << shift;
        number::Rational::from_big(num_rational::BigRational::new(BigInt::from(num), den))
    } else {
        let shift = usize::try_from(-exp).unwrap_or(0);
        let factor = BigInt::one() << shift;
        number::Rational::from_big(num_rational::BigRational::from_integer(
            BigInt::from(num) * factor,
        ))
    }
}
