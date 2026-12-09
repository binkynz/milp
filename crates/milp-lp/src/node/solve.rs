//! Solve execution, outcome classification, exact dual basis polish, and Farkas certification
//! for [`node::NodeLp`].

use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::model::{column as model_col, value as model_value};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, invariant as core_invariant};
use milp_exact::{dixon, linear, number};
use milp_simplex::bound::{self as simplex_bound, certificate as simplex_cert};
use milp_simplex::engine::{basis as simplex_basis, settings as simplex_settings};
use milp_simplex::model::{self as simplex_model, row as simplex_row};
use milp_simplex::solve::{self as simplex_solve, solution as simplex_solution};

use crate::node::{cuts, manage, view};
use crate::solver::{verify, verify_dual};
use crate::{node, solver};

const EXACT_DUAL_MARKOWITZ_CAP: u64 = 20_000_000;

impl node::NodeLp {
    /// Computes and certifies an exact rational dual lower bound from the current optimal LP basis.
    ///
    /// Solves the transpose basis system `B^T y_N = c_B` over the rationals using p-adic lifting
    /// with a bounded sparse Markowitz fallback, verifies dual row multiplier signs and reduced-cost
    /// complementarity against non-steering active bounds, and accounts all scan, factorization,
    /// and verification work to `clock`.
    ///
    /// Returns `None` without certifying a bound if `cancel` is signaled, no optimal basis is
    /// currently loaded, an unmapped nonbasic row is encountered, rational reconstruction fails or
    /// exceeds the deterministic work cap, or any exact dual sign/complementarity check fails.
    pub fn exact_dual_polish(
        &mut self,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> Option<number::Rational> {
        if clock::CancelToken::flag_cancelled(cancel) || !self.runtime.engine.is_optimal() {
            return None;
        }

        let engine = &self.runtime.engine;
        let iterate = engine.iterate()?;
        let eng_model = engine.model();
        let col_state = collect_polish_cols(self, &iterate, eng_model)?;
        let row_state = collect_polish_rows(self, &iterate, eng_model)?;

        let scan_ops = u64::try_from(
            col_state
                .cols
                .len()
                .saturating_add(row_state.rows.len())
                .saturating_add(row_state.total_nnz),
        )
        .unwrap_or(u64::MAX)
        .max(1);
        clock.record(clock::CounterFamily::Scan, scan_ops);

        if col_state.basic_cols.len() != row_state.nonbasic_rows.len()
            || clock::CancelToken::flag_cancelled(cancel)
        {
            return None;
        }

        let row_views: Vec<verify::RowView<'_>> = row_state
            .rows
            .iter()
            .map(|row| verify::RowView {
                id: row.id,
                terms: &row.terms,
                range: row.range,
                box_lower: row.box_lower,
                box_upper: row.box_upper,
                free_lower: row.free_lower,
                free_upper: row.free_upper,
            })
            .collect();

        let ctx = verify::EvalContext {
            problem: verify::VerifyProblem {
                cols: &col_state.cols,
                rows: &row_views,
                costs_min: &col_state.costs_min,
                offset_min: 0,
            },
            basis: verify::BasisStatuses {
                col_statuses: &col_state.col_statuses,
                row_statuses: &row_state.row_statuses,
                col_to_basic: &col_state.col_to_basic,
                nonbasic_rows: &row_state.nonbasic_rows,
            },
            need_duals: verify::NeedDuals::No,
        };

        let (y_n_nums, y_den, nb_nnz) =
            solve_dual_basis(&ctx, &col_state.basic_cols, clock, cancel)?;

        let verify_ops = u64::try_from(
            col_state
                .cols
                .len()
                .saturating_add(col_state.basic_cols.len())
                .saturating_add(nb_nnz),
        )
        .unwrap_or(u64::MAX)
        .max(1);
        clock.record(clock::CounterFamily::CorrectionWide, verify_ops);

        verify_dual::verify_duals_and_bound(&ctx, &y_n_nums, &y_den)
    }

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
            node::BoundEvaluationPolicy::Direct => simplex_solve::Bound::Direct,
            node::BoundEvaluationPolicy::OnDemand | node::BoundEvaluationPolicy::SteeringOnly => {
                simplex_solve::Bound::Asked
            }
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
                request.bound_policy,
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
    bound_policy: node::BoundEvaluationPolicy,
    collect_rc: node::CollectReducedCosts,
) -> Result<node::NodeOutcome, node::NodeError> {
    let problem = &model.problem;
    let ids = &model.ids;
    let engine_to_problem_row = &model.engine_to_problem_row;
    match raw {
        simplex_solve::Outcome::Optimal(view) => {
            let objective_approx = view.objective();
            let safe_opt = match bound_policy {
                node::BoundEvaluationPolicy::Each | node::BoundEvaluationPolicy::Direct => {
                    view.safe().map_err(|_| {
                        node::NodeError::Invariant(core_invariant::Error::new(
                            &"milp_lp::node::safe",
                        ))
                    })?
                }
                node::BoundEvaluationPolicy::OnDemand => if collect_rc
                    == node::CollectReducedCosts::Yes
                {
                    view.safe()
                } else {
                    view.safe_direct()
                }
                .map_err(|_| {
                    node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::safe"))
                })?,
                node::BoundEvaluationPolicy::SteeringOnly => None,
            };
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
        simplex_settings::Trigger::UpdateLimit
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

struct PolishCols {
    cols: Vec<verify::ActiveCol>,
    col_statuses: Vec<simplex_basis::Status>,
    col_to_basic: Vec<u32>,
    basic_cols: Vec<u32>,
    costs_min: Vec<i64>,
}

struct PolishRow {
    id: simplex_row::Id,
    terms: Vec<(u32, i64)>,
    range: simplex_row::Range,
    box_lower: i64,
    box_upper: i64,
    free_lower: verify::SideFreedom,
    free_upper: verify::SideFreedom,
}

struct PolishRows {
    rows: Vec<PolishRow>,
    row_statuses: Vec<simplex_basis::Status>,
    nonbasic_rows: Vec<u32>,
    total_nnz: usize,
}

fn resolve_col_terms(
    ids: &manage::EngineIds,
    terms: &[(model_col::Id, i64)],
) -> Option<Vec<(u32, i64)>> {
    let mut resolved = Vec::with_capacity(terms.len());
    for &(prob_col, coeff) in terms {
        let eng_col = ids.column(prob_col)?;
        if coeff != 0 {
            resolved.push((eng_col.get(), coeff));
        }
    }
    resolved.sort_unstable_by_key(|&(slot, _)| slot);

    let mut merged: Vec<(u32, i64)> = Vec::with_capacity(resolved.len());
    for (slot, coeff) in resolved {
        if let Some(last) = merged.last_mut()
            && last.0 == slot
        {
            last.1 = last.1.checked_add(coeff)?;
            if last.1 == 0 {
                merged.pop();
            }
        } else {
            merged.push((slot, coeff));
        }
    }

    Some(merged)
}

fn collect_polish_cols(
    lp: &node::NodeLp,
    iterate: &simplex_solution::Iterate<'_>,
    eng_model: &simplex_model::Model,
) -> Option<PolishCols> {
    let engine = &lp.runtime.engine;
    let obj_id = engine.active_objective();
    let obj_terms = eng_model.costs(obj_id)?;
    let num_cols = usize::try_from(eng_model.columns()).ok()?;

    let mut costs_min = vec![0_i64; num_cols];
    for (eng_col, cost) in obj_terms {
        let idx = usize::try_from(eng_col.get()).ok()?;
        let dst = costs_min.get_mut(idx)?;
        *dst = cost;
    }

    let mut cols = Vec::with_capacity(num_cols);
    let mut col_statuses = Vec::with_capacity(num_cols);
    let mut col_to_basic = vec![u32::MAX; num_cols];
    let mut basic_cols = Vec::new();
    for c_idx in 0..num_cols {
        let c_u32 = u32::try_from(c_idx).ok()?;
        let eng_col = eng_model.column_id(c_u32)?;
        let prob_col = *lp.model.engine_to_problem_col.get(&eng_col)?;
        let sides = lp.col_bound_sides(prob_col)?;
        let status = iterate.status(eng_col)?;
        if status == simplex_basis::Status::Basic {
            let b_slot = u32::try_from(basic_cols.len()).ok()?;
            let dst = col_to_basic.get_mut(c_idx)?;
            *dst = b_slot;
            basic_cols.push(c_u32);
        }
        cols.push(verify::ActiveCol {
            id: eng_col,
            lower: sides.bounds.lower(),
            upper: sides.bounds.upper(),
            free_lower: verify::SideFreedom::from_free(
                sides.lower == view::SideAuthority::Steering,
            ),
            free_upper: verify::SideFreedom::from_free(
                sides.upper == view::SideAuthority::Steering,
            ),
        });
        col_statuses.push(status);
    }

    Some(PolishCols {
        cols,
        col_statuses,
        col_to_basic,
        basic_cols,
        costs_min,
    })
}

fn collect_polish_rows(
    lp: &node::NodeLp,
    iterate: &simplex_solution::Iterate<'_>,
    eng_model: &simplex_model::Model,
) -> Option<PolishRows> {
    let engine = &lp.runtime.engine;
    let num_rows = usize::try_from(eng_model.rows()).ok()?;
    let mut rows = Vec::with_capacity(num_rows);
    let mut row_statuses = Vec::with_capacity(num_rows);
    let mut nonbasic_rows = Vec::new();
    let mut total_nnz = 0_usize;

    for r_idx in 0..num_rows {
        let r_u32 = u32::try_from(r_idx).ok()?;
        let eng_row = eng_model.row_id(r_u32)?;
        let status = iterate.row_status(eng_row)?;
        let deactivated = engine.row_deactivated(eng_row);

        let entry = if let Some(&prob_row) = lp.model.engine_to_problem_row.get(&eng_row) {
            let prob_def = lp.model.problem.rows().get(prob_row)?;
            let terms = resolve_col_terms(&lp.model.ids, prob_def.terms())?;
            let held_deact = lp
                .scope
                .vub_holds
                .held_row(prob_row)
                .is_some_and(|h| h.place == cuts::HoldPlace::Deactivated);
            let bounds = engine.bounds(simplex_bound::Target::Row(eng_row))?;
            let range = simplex_row::Range::between(bounds.lower(), bounds.upper()).ok()?;
            let (free_lower, free_upper) = if deactivated || held_deact {
                (verify::SideFreedom::Free, verify::SideFreedom::Free)
            } else {
                let st = eng_model.steering(simplex_bound::Target::Row(eng_row))?;
                let built = lp.model.built_row_bounds.get(&eng_row);
                (
                    verify::SideFreedom::from_free(
                        st.lower.is_steering() && built.is_none_or(|b| bounds.lower() == b.lower()),
                    ),
                    verify::SideFreedom::from_free(
                        st.upper.is_steering() && built.is_none_or(|b| bounds.upper() == b.upper()),
                    ),
                )
            };
            PolishRow {
                id: eng_row,
                terms,
                range,
                box_lower: bounds.lower(),
                box_upper: bounds.upper(),
                free_lower,
                free_upper,
            }
        } else if let Some(rec) = lp.cuts.by_engine_id(eng_row) {
            let terms = resolve_col_terms(&lp.model.ids, &rec.terms)?;
            let cut_deact = rec.activity == cuts::CutActivity::Deactivated;
            let bounds = engine.bounds(simplex_bound::Target::Row(eng_row))?;
            let range = simplex_row::Range::between(bounds.lower(), bounds.upper()).ok()?;
            let (free_lower, free_upper) = if deactivated || cut_deact {
                (verify::SideFreedom::Free, verify::SideFreedom::Free)
            } else {
                let st = eng_model.steering(simplex_bound::Target::Row(eng_row))?;
                (
                    verify::SideFreedom::from_free(st.lower.is_steering()),
                    verify::SideFreedom::from_free(st.upper.is_steering()),
                )
            };
            PolishRow {
                id: eng_row,
                terms,
                range,
                box_lower: bounds.lower(),
                box_upper: bounds.upper(),
                free_lower,
                free_upper,
            }
        } else {
            if !deactivated || status != simplex_basis::Status::Basic {
                return None;
            }
            PolishRow {
                id: eng_row,
                terms: Vec::new(),
                range: simplex_row::Range::Equal(0),
                box_lower: 0,
                box_upper: 0,
                free_lower: verify::SideFreedom::Free,
                free_upper: verify::SideFreedom::Free,
            }
        };

        total_nnz = total_nnz.saturating_add(entry.terms.len());
        rows.push(entry);
        row_statuses.push(status);
        if status != simplex_basis::Status::Basic {
            nonbasic_rows.push(r_u32);
        }
    }

    Some(PolishRows {
        rows,
        row_statuses,
        nonbasic_rows,
        total_nnz,
    })
}

fn solve_dual_basis(
    ctx: &verify::EvalContext<'_>,
    basic_cols: &[u32],
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> Option<(Vec<BigInt>, BigInt, usize)> {
    let k = basic_cols.len();
    let has_nonzero_basic_cost = basic_cols.iter().any(|&c_slot| {
        usize::try_from(c_slot)
            .ok()
            .and_then(|idx| ctx.problem.costs_min.get(idx).copied())
            .unwrap_or(0)
            != 0
    });
    if k == 0 || !has_nonzero_basic_cost {
        let nb_nnz: usize = ctx
            .basis
            .nonbasic_rows
            .iter()
            .filter_map(|&r_slot| {
                usize::try_from(r_slot)
                    .ok()
                    .and_then(|r_idx| ctx.problem.rows.get(r_idx))
                    .map(|row| row.terms.len())
            })
            .sum();

        return Some((vec![BigInt::zero(); k], BigInt::one(), nb_nnz));
    }

    let mut bt_rows: Vec<Vec<(u32, i64)>> = vec![Vec::new(); k];
    let mut bt_nnz = 0_usize;
    let mut nb_nnz = 0_usize;
    for (n_idx_usize, &r_slot) in ctx.basis.nonbasic_rows.iter().enumerate() {
        let n_idx = u32::try_from(n_idx_usize).ok()?;
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.problem.rows.get(r_idx)?;
        nb_nnz = nb_nnz.saturating_add(row.terms.len());
        for &(c_slot, coeff) in row.terms {
            if coeff == 0 {
                continue;
            }
            let c_idx = usize::try_from(c_slot).ok()?;
            let &b_slot = ctx.basis.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                continue;
            }
            let b_idx = usize::try_from(b_slot).ok()?;
            bt_rows.get_mut(b_idx)?.push((n_idx, coeff));
            bt_nnz = bt_nnz.saturating_add(1);
        }
    }

    let c_b_rhs: Vec<BigInt> = basic_cols
        .iter()
        .map(|&c_slot| {
            let cost = usize::try_from(c_slot)
                .ok()
                .and_then(|idx| ctx.problem.costs_min.get(idx).copied())
                .unwrap_or(0);
            BigInt::from(cost)
        })
        .collect();

    let factor_ops = u64::try_from(k.saturating_add(bt_nnz))
        .unwrap_or(u64::MAX)
        .max(1);
    clock.record(clock::CounterFamily::Factorisation, factor_ops);

    let (mut y_n_nums, mut y_den) = match dixon::solve_i64_scaled(k, &bt_rows, &c_b_rhs) {
        Some(pair) => pair,
        None => {
            if clock::CancelToken::flag_cancelled(cancel) {
                return None;
            }
            let res = linear::solve_i64_scaled(
                k,
                &bt_rows,
                &c_b_rhs,
                linear::Limit::Steps(EXACT_DUAL_MARKOWITZ_CAP),
                cancel,
            )?;
            clock.record(
                clock::CounterFamily::CorrectionWide,
                res.markowitz_ops.max(1),
            );
            res.solution
        }
    };
    verify::normalize_positive_den(&mut y_n_nums, &mut y_den);

    Some((y_n_nums, y_den, nb_nnz))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use milp_core::model::{builder, column, level, problem, row};
    use milp_core::{clock, domain, row_origin};
    use milp_exact::number;

    use crate::{node, solver};

    fn non_dyadic_continuous_problem() -> Arc<problem::MipProblem> {
        let mut b = builder::Builder::new();
        let x0 = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        b.add_row(row::Row::at_most(
            vec![(x0, 4), (x1, 3)],
            7,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        b.add_row(row::Row::at_most(
            vec![(x0, 3), (x1, 4)],
            7,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x0, -150), (x1, -159)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        Arc::new(b.build())
    }

    #[test]
    fn exact_dual_polish_recovers_exact_bound_from_non_dyadic_safe_bound() {
        let problem = non_dyadic_continuous_problem();
        let mut nlp = node::NodeLp::new(problem, solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        let outcome = nlp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        let safe_bound = match outcome {
            node::NodeOutcome::Optimal {
                safe_bound: Some(bound),
                ..
            } => bound,
            other => panic!("expected optimal LP outcome with safe bound, got {other:?}"),
        };

        let exact_target = number::Rational::from(-309);
        assert!(
            safe_bound < exact_target,
            "expected conservative dyadic rounding strictly below -309, got {safe_bound}"
        );

        let before_work = clk.spent_raw();
        let polished = nlp.exact_dual_polish(&mut clk, None).unwrap();
        assert_eq!(polished, exact_target);
        assert!(clk.spent_raw() > before_work);

        let cancel = AtomicBool::new(true);
        assert_eq!(nlp.exact_dual_polish(&mut clk, Some(&cancel)), None);
    }

    #[test]
    fn exact_dual_polish_handles_cuts_deactivation_tightening_and_non_optimal_state() {
        let problem = non_dyadic_continuous_problem();
        let mut nlp =
            node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let cut_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
        assert!(matches!(
            nlp.append_cut(&[(x0, 1), (x1, 1)], 2, problem.validity(), cut_ref)
                .unwrap(),
            node::CutAppended::Applied(_)
        ));
        let _ = nlp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert_eq!(
            nlp.exact_dual_polish(&mut clk, None),
            Some(number::Rational::from(-309))
        );

        nlp.deactivate_cuts(&[cut_ref]).unwrap();
        nlp.forget_deactivated_cuts(&[cut_ref]).unwrap();
        let _ = nlp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert_eq!(
            nlp.exact_dual_polish(&mut clk, None),
            Some(number::Rational::from(-309))
        );

        let mark = nlp.mark();
        assert_eq!(
            nlp.tighten(x1, domain::Side::Upper, 0).unwrap(),
            solver::Tightened::Applied
        );
        assert_eq!(nlp.exact_dual_polish(&mut clk, None), None);
        let _ = nlp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert_eq!(
            nlp.exact_dual_polish(&mut clk, None),
            Some(number::Rational::new(-525, 2).unwrap())
        );

        nlp.undo(mark).unwrap();
        assert_eq!(nlp.exact_dual_polish(&mut clk, None), None);
    }

    #[test]
    fn steering_and_on_demand_policies_defer_safe_bound_while_preserving_infeasible_and_cutoff() {
        let problem = non_dyadic_continuous_problem();
        let mut nlp =
            node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        let req_steering = node::NodeSolveRequest {
            bound_policy: node::BoundEvaluationPolicy::SteeringOnly,
            collect_reduced_costs: node::CollectReducedCosts::Yes,
            ..node::NodeSolveRequest::default()
        };
        let steering = nlp.solve_with_cancel(req_steering, &mut clk, None).unwrap();
        assert!(matches!(
            steering,
            node::NodeOutcome::Optimal {
                safe_bound: None,
                safe_value: None,
                ref primals_approx,
                ref reduced_costs,
                ..
            } if !primals_approx.is_empty() && reduced_costs.is_empty()
        ));

        let mut req_on_demand = node::NodeSolveRequest {
            bound_policy: node::BoundEvaluationPolicy::OnDemand,
            ..node::NodeSolveRequest::default()
        };
        let on_demand = nlp
            .solve_with_cancel(req_on_demand, &mut clk, None)
            .unwrap();
        assert!(matches!(
            on_demand,
            node::NodeOutcome::Optimal {
                safe_bound: Some(_),
                ref reduced_costs,
                ..
            } if reduced_costs.is_empty()
        ));

        req_on_demand.collect_reduced_costs = node::CollectReducedCosts::Yes;
        let with_rc = nlp
            .solve_with_cancel(req_on_demand, &mut clk, None)
            .unwrap();
        assert!(matches!(
            with_rc,
            node::NodeOutcome::Optimal {
                safe_bound: Some(_),
                ..
            }
        ));

        let mut cutoff_builder = builder::Builder::new();
        let vars: Vec<_> = (0..30)
            .map(|_| {
                cutoff_builder
                    .add_column(
                        column::Column::bounded(0, 100_000, column::Integrality::Continuous)
                            .unwrap(),
                    )
                    .unwrap()
            })
            .collect();
        for idx in 0..vars.len() {
            let terms: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(j, &v)| (v, if j == idx { 31 } else { -1 }))
                .collect();
            cutoff_builder
                .add_row(row::Row::at_least(
                    terms,
                    200,
                    row::Origin::Model(row::Tag::new(u32::try_from(idx).unwrap())),
                ))
                .unwrap();
        }
        let obj = cutoff_builder
            .objective(vars.iter().map(|&v| (v, 1)).collect())
            .unwrap();
        cutoff_builder
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let mut cutoff_nlp = node::NodeLp::new(
            Arc::new(cutoff_builder.build()),
            solver::LpOptions::default(),
        )
        .unwrap();
        let req_cutoff = node::NodeSolveRequest {
            bound_policy: node::BoundEvaluationPolicy::SteeringOnly,
            cutoff: Some(5),
            ..node::NodeSolveRequest::default()
        };
        let cutoff = cutoff_nlp
            .solve_with_cancel(req_cutoff, &mut clk, None)
            .unwrap();
        assert!(matches!(cutoff, node::NodeOutcome::Cutoff { .. }));

        let mark = nlp.mark();
        let x0 = column::Id::new(0);
        assert_eq!(
            nlp.tighten(x0, domain::Side::Lower, 5).unwrap(),
            solver::Tightened::Applied
        );
        let req_infeas = node::NodeSolveRequest {
            bound_policy: node::BoundEvaluationPolicy::SteeringOnly,
            ..node::NodeSolveRequest::default()
        };
        let infeas = nlp.solve_with_cancel(req_infeas, &mut clk, None).unwrap();
        assert!(matches!(infeas, node::NodeOutcome::Infeasible { .. }));
        nlp.undo(mark).unwrap();
    }
}
