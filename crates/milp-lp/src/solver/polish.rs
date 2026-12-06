//! Basis polishing, zero-objective feasibility checking, Farkas mapping, and clock accounting.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_traits::One as _;

use milp_core::clock;
use milp_exact::number;
use milp_simplex::engine::settings as simplex_settings;
use milp_simplex::model as simplex_model;
use milp_simplex::model::builder as simplex_builder;
use milp_simplex::{
    basis as simplex_basis, certificate as simplex_cert, column as simplex_column,
    counter as simplex_counter, engine as simplex_engine, outcome as simplex_outcome,
    solve as simplex_solve, term as simplex_term,
};

use crate::solver;
use crate::solver::verify;

const C384_INT_WEIGHT: u64 = 3;
const C384_KERNEL_WEIGHT: u64 = 12;
const C384_FRAC_WEIGHT: u64 = 84;
const CWIDE_PROJECTED_WEIGHT: u64 = 7;
const CWIDE_SHIFTED_WEIGHT: u64 = 13;
const CWIDE_INT_WEIGHT: u64 = 14;
const CWIDE_KERNEL_WEIGHT: u64 = 38;
const CWIDE_FRAC_WEIGHT: u64 = 58;

const POLISH_PRIMAL_TOL: f64 = 1.0e-12;
const POLISH_STRICT_PRIMAL_TOL: f64 = 1.0e-13;
const POLISH_STRICT_DUAL_TOL: f64 = 1.0e-12;
const POLISH_MODERATE_DUAL_TOL: f64 = 1.0e-8;
const POLISH_RELAXED_DUAL_TOL: f64 = 1.0e-7;

#[derive(Clone, Copy)]
pub(crate) struct PolishContext<'a> {
    pub(crate) model: &'a Arc<simplex_model::Model>,
    pub(crate) base_settings: simplex_settings::Settings,
    pub(crate) cols: &'a [verify::ActiveCol],
    pub(crate) rows: &'a [verify::RowView<'a>],
    pub(crate) costs_min: &'a [i64],
    pub(crate) offset_min: i128,
    pub(crate) need_duals: verify::NeedDuals,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PolishCancel {
    Finished,
    Cancelled,
}

pub(crate) struct PolishResult {
    pub(crate) check: verify::BasisCheck,
    pub(crate) pivots: u64,
    pub(crate) cancel_state: PolishCancel,
}

pub(crate) fn build_engine_settings(
    options: &solver::LpOptions,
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

pub(crate) fn record_counters(
    clock: &mut clock::WorkClock,
    before: simplex_counter::Counters,
    after: simplex_counter::Counters,
) {
    let pivots = after.pivots.saturating_sub(before.pivots);
    let solves_touched = after
        .touched
        .solves()
        .saturating_sub(before.touched.solves());
    let chuzr_touched = after
        .touched
        .linear
        .chuzr
        .saturating_sub(before.touched.linear.chuzr);
    let kernel_touched = after
        .touched
        .linear
        .kernel
        .saturating_sub(before.touched.linear.kernel);
    let recomputed_touched = after
        .touched
        .passes
        .recomputed
        .saturating_sub(before.touched.passes.recomputed);
    let touched_total = solves_touched
        .saturating_add(chuzr_touched)
        .saturating_add(kernel_touched)
        .saturating_add(recomputed_touched);
    let obj_touched = after
        .touched
        .passes
        .objective
        .saturating_sub(before.touched.passes.objective);
    let bound_touched = after
        .touched
        .passes
        .bound
        .saturating_sub(before.touched.passes.bound);
    let net_touched = touched_total
        .saturating_sub(obj_touched)
        .saturating_sub(bound_touched);
    let engine_work = net_touched
        .saturating_add(obj_touched)
        .saturating_add(bound_touched.saturating_mul(2))
        .saturating_add(pivots.saturating_mul(clock::SIMPLEX_PIVOT_OPS));
    if engine_work > 0 {
        clock.record(clock::CounterFamily::Engine, engine_work);
    }

    let factor_touched = after
        .touched
        .linear
        .factor
        .saturating_sub(before.touched.linear.factor);
    let elim_touched = after
        .touched
        .passes
        .eliminated
        .saturating_sub(before.touched.passes.eliminated);
    let replace_touched = after
        .touched
        .passes
        .replaced
        .saturating_sub(before.touched.passes.replaced);
    let factor_work = factor_touched
        .saturating_add(elim_touched)
        .saturating_add(replace_touched);
    if factor_work > 0 {
        clock.record(clock::CounterFamily::Factorisation, factor_work);
    }

    let update_work = after
        .touched
        .linear
        .update
        .saturating_sub(before.touched.linear.update);
    if update_work > 0 {
        clock.record(clock::CounterFamily::Update, update_work);
    }

    let c384_int = after
        .touched
        .correction
        .integer
        .saturating_sub(before.touched.correction.integer);
    let c384_kernel = after
        .touched
        .correction
        .kernel
        .saturating_sub(before.touched.correction.kernel);
    let c384_frac = after
        .touched
        .correction
        .fraction
        .saturating_sub(before.touched.correction.fraction);

    let c384 = c384_int
        .saturating_mul(C384_INT_WEIGHT)
        .saturating_add(c384_kernel.saturating_mul(C384_KERNEL_WEIGHT))
        .saturating_add(c384_frac.saturating_mul(C384_FRAC_WEIGHT));
    if c384 > 0 {
        clock.record(clock::CounterFamily::Correction384, c384);
    }

    let cw_verified = after
        .touched
        .root
        .verified
        .saturating_sub(before.touched.root.verified);
    let cw_projected = after
        .touched
        .root
        .projected
        .saturating_sub(before.touched.root.projected);
    let cw_shifted = after
        .touched
        .root
        .shifted
        .saturating_sub(before.touched.root.shifted);
    let cw_int = after
        .touched
        .widened
        .integer
        .saturating_sub(before.touched.widened.integer);
    let cw_kernel = after
        .touched
        .widened
        .kernel
        .saturating_sub(before.touched.widened.kernel);
    let cw_frac = after
        .touched
        .widened
        .fraction
        .saturating_sub(before.touched.widened.fraction);
    let cwide = cw_verified
        .saturating_add(cw_projected.saturating_mul(CWIDE_PROJECTED_WEIGHT))
        .saturating_add(cw_shifted.saturating_mul(CWIDE_SHIFTED_WEIGHT))
        .saturating_add(cw_int.saturating_mul(CWIDE_INT_WEIGHT))
        .saturating_add(cw_kernel.saturating_mul(CWIDE_KERNEL_WEIGHT))
        .saturating_add(cw_frac.saturating_mul(CWIDE_FRAC_WEIGHT));
    if cwide > 0 {
        clock.record(clock::CounterFamily::CorrectionWide, cwide);
    }
}

#[derive(Clone, Copy)]
enum WarmMode {
    Warm,
    Fresh,
}

#[derive(Clone, Copy)]
struct PolishPass {
    perturbation: simplex_settings::Perturbation,
    scaling: Option<simplex_settings::Scaling>,
    primal: f64,
    dual: f64,
    warm: WarmMode,
}

fn run_polish_pass(
    ctx: PolishContext<'_>,
    snap: &simplex_basis::Snapshot,
    pass: PolishPass,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> PolishResult {
    let mut tight = ctx.base_settings;
    tight.perturbation = pass.perturbation;
    if let Some(scaling) = pass.scaling {
        tight.dual.scaling = scaling;
    }
    tight.tolerances.feasibility.primal = pass.primal;
    tight.tolerances.feasibility.dual = pass.dual;
    let mut polish_eng = simplex_engine::Engine::new(Arc::clone(ctx.model), tight);
    if matches!(pass.warm, WarmMode::Warm) && polish_eng.load(snap).is_err() {
        return PolishResult {
            check: verify::BasisCheck::InvalidBasis,
            pivots: 0,
            cancel_state: PolishCancel::Finished,
        };
    }
    let before = polish_eng.counters();
    let req = simplex_solve::Request::new(simplex_solve::Budget::new(simplex_solve::Pivots::new(
        20_000,
    )));
    let res = polish_eng.solve_with_cancel(req, cancel);
    let (check, cancelled) = match res {
        Ok(simplex_outcome::Outcome::Optimal(view)) => {
            let check = verify::evaluate_basis(
                &view,
                ctx.cols,
                ctx.rows,
                ctx.costs_min,
                ctx.offset_min,
                ctx.need_duals,
                cancel,
            );
            let was_cancelled = matches!(check, verify::BasisCheck::InvalidBasis)
                && clock::CancelToken::flag_cancelled(cancel);
            (
                check,
                if was_cancelled {
                    PolishCancel::Cancelled
                } else {
                    PolishCancel::Finished
                },
            )
        }
        Ok(simplex_outcome::Outcome::Unsolved(u))
            if u.cause == simplex_outcome::Cause::Cancelled =>
        {
            (verify::BasisCheck::InvalidBasis, PolishCancel::Cancelled)
        }
        _ => (
            verify::BasisCheck::InvalidBasis,
            if clock::CancelToken::flag_cancelled(cancel) {
                PolishCancel::Cancelled
            } else {
                PolishCancel::Finished
            },
        ),
    };
    let after = polish_eng.counters();
    record_counters(clock, before, after);
    let pivots = after.pivots;

    PolishResult {
        check,
        pivots,
        cancel_state: cancelled,
    }
}

pub(crate) fn polish_basis(
    ctx: PolishContext<'_>,
    eng: &simplex_engine::Engine,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> PolishResult {
    let snap = eng.basis(simplex_basis::Weights::Keep);
    let passes = [
        PolishPass {
            perturbation: simplex_settings::Perturbation::Off,
            scaling: None,
            primal: POLISH_PRIMAL_TOL,
            dual: POLISH_STRICT_DUAL_TOL,
            warm: WarmMode::Warm,
        },
        PolishPass {
            perturbation: simplex_settings::Perturbation::On,
            scaling: None,
            primal: POLISH_STRICT_PRIMAL_TOL,
            dual: POLISH_MODERATE_DUAL_TOL,
            warm: WarmMode::Warm,
        },
        PolishPass {
            perturbation: simplex_settings::Perturbation::On,
            scaling: Some(simplex_settings::Scaling::BoxRow),
            primal: POLISH_PRIMAL_TOL,
            dual: POLISH_MODERATE_DUAL_TOL,
            warm: WarmMode::Warm,
        },
        PolishPass {
            perturbation: simplex_settings::Perturbation::On,
            scaling: None,
            primal: POLISH_PRIMAL_TOL,
            dual: POLISH_RELAXED_DUAL_TOL,
            warm: WarmMode::Fresh,
        },
    ];

    let mut total_pivots = 0_u64;
    for pass in passes {
        if clock::CancelToken::flag_cancelled(cancel) {
            return PolishResult {
                check: verify::BasisCheck::InvalidBasis,
                pivots: total_pivots,
                cancel_state: PolishCancel::Cancelled,
            };
        }
        let res = run_polish_pass(ctx, &snap, pass, clock, cancel);
        total_pivots = total_pivots.saturating_add(res.pivots);
        if res.cancel_state == PolishCancel::Cancelled
            || !matches!(res.check, verify::BasisCheck::InvalidBasis)
        {
            return PolishResult {
                check: res.check,
                pivots: total_pivots,
                cancel_state: res.cancel_state,
            };
        }
    }

    PolishResult {
        check: verify::BasisCheck::InvalidBasis,
        pivots: total_pivots,
        cancel_state: PolishCancel::Finished,
    }
}

pub(crate) enum ZeroObjCheck {
    Feasible(Vec<number::Rational>),
    Infeasible(solver::FarkasProof),
    Cancelled,
    Unknown,
}

pub(crate) struct ZeroObjResult {
    pub(crate) check: ZeroObjCheck,
    pub(crate) pivots: u64,
}

pub(crate) fn check_zero_objective_feasibility(
    cols: &[verify::ActiveCol],
    rows: &[verify::RowView<'_>],
    base_settings: simplex_settings::Settings,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> ZeroObjResult {
    let fail_or_cancel = |pivots: u64| -> ZeroObjResult {
        ZeroObjResult {
            check: if clock::CancelToken::flag_cancelled(cancel) {
                ZeroObjCheck::Cancelled
            } else {
                ZeroObjCheck::Unknown
            },
            pivots,
        }
    };
    if clock::CancelToken::flag_cancelled(cancel) {
        return fail_or_cancel(0);
    }
    let mut sb = simplex_builder::Builder::new();
    let mut new_cols = Vec::with_capacity(cols.len());
    for col in cols {
        let Ok(boxed) = simplex_column::Bounds::new(col.lower, col.upper) else {
            return fail_or_cancel(0);
        };
        let steering = simplex_column::Steering::of(
            simplex_column::SideRole::from_steering(col.free_lower.is_free()),
            simplex_column::SideRole::from_steering(col.free_upper.is_free()),
        );
        let res = if steering.any() {
            sb.steered(boxed, steering)
        } else {
            sb.column(boxed)
        };
        let Ok(id) = res else {
            return fail_or_cancel(0);
        };
        new_cols.push(verify::ActiveCol {
            id,
            lower: col.lower,
            upper: col.upper,
            free_lower: col.free_lower,
            free_upper: col.free_upper,
        });
    }
    let mut new_rows = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(pairs) = row
            .terms
            .iter()
            .map(|&(slot, coeff)| {
                usize::try_from(slot)
                    .ok()
                    .and_then(|i| new_cols.get(i))
                    .map(|c| (c.id, coeff))
            })
            .collect::<Option<Vec<_>>>()
        else {
            return fail_or_cancel(0);
        };
        let Ok(terms) = simplex_term::Terms::from_values(pairs) else {
            return fail_or_cancel(0);
        };
        let Ok(id) = sb.row(terms, row.range) else {
            return fail_or_cancel(0);
        };
        let Some(view) = verify::make_row_view(id, row.terms, row.range, &new_cols) else {
            return fail_or_cancel(0);
        };
        new_rows.push(view);
    }
    let Ok((sb, _)) = sb.objective(simplex_term::Terms::default()) else {
        return fail_or_cancel(0);
    };
    let mut eng = simplex_engine::Engine::new(Arc::new(sb.build()), base_settings);
    let before = eng.counters();
    let req = simplex_solve::Request::new(simplex_solve::Budget::new(simplex_solve::Pivots::new(
        50_000,
    )))
    .with_bound(simplex_solve::Bound::Asked);
    let check = match eng.solve_with_cancel(req, cancel) {
        Ok(simplex_outcome::Outcome::Optimal(view)) => {
            match verify::reconstruct_primals(
                &view,
                &new_cols,
                &new_rows,
                verify::SteeringMode::AllowSteered,
                cancel,
            ) {
                Some(primals) => ZeroObjCheck::Feasible(
                    primals
                        .into_iter()
                        .map(number::Rational::from_big)
                        .collect(),
                ),
                None if clock::CancelToken::flag_cancelled(cancel) => ZeroObjCheck::Cancelled,
                None => ZeroObjCheck::Unknown,
            }
        }
        Ok(simplex_outcome::Outcome::Infeasible(farkas)) => {
            ZeroObjCheck::Infeasible(farkas_from_simplex(&farkas))
        }
        Ok(simplex_outcome::Outcome::Unsolved(u))
            if u.cause == simplex_outcome::Cause::Cancelled =>
        {
            ZeroObjCheck::Cancelled
        }
        _ if clock::CancelToken::flag_cancelled(cancel) => ZeroObjCheck::Cancelled,
        _ => ZeroObjCheck::Unknown,
    };
    let after = eng.counters();
    record_counters(clock, before, after);

    ZeroObjResult {
        check,
        pivots: after.pivots,
    }
}

pub(crate) fn farkas_from_simplex(farkas: &simplex_cert::Farkas) -> solver::FarkasProof {
    let multipliers = farkas
        .multipliers()
        .iter()
        .map(|&(row_id, mult)| {
            let num = i128::from(mult.numerator());
            let exp = mult.exponent();
            let rat = if exp >= 0 {
                let den = BigInt::one() << usize::try_from(exp).unwrap_or(0);
                verify::rational_from_big_pair(&BigInt::from(num), &den)
            } else {
                let factor = BigInt::one() << usize::try_from(-exp).unwrap_or(0);
                verify::rational_from_big_pair(&(BigInt::from(num) * factor), &BigInt::one())
            };
            (solver::Row::from_slot(row_id.get()), rat)
        })
        .collect();
    let margin = number::Rational::from_value(farkas.margin());

    solver::FarkasProof {
        multipliers,
        margin,
    }
}
