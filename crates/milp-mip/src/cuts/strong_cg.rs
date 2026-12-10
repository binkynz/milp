//! Strong Chvátal-Gomory rank-1 cuts with exact modular coefficient strengthening.
//!
//! Derives rank-1 CG inequalities from base rows and tightens integer coefficients in exact
//! `i128` arithmetic via valid Chvátal and complemented MIR scaling.
//!
//! # References
//!
//! - Vašek Chvátal (1973). Edmonds polytopes and a hierarchy of combinatorial problems. Discrete
//!   Mathematics 4(4):305-337.
//! - Adam N. Letchford, Andrea Lodi (2002). Strengthening Chvátal-Gomory cuts and Gomory
//!   fractional cuts. Operations Research Letters 30(2):74-82.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;

use crate::cuts::{cut, exact, separate};

const MAX_DYNAMISM: u128 = 1_000_000;
const DIVISOR_CANDIDATES: [i128; 10] = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20];

struct ShiftedBase<'a> {
    validity: validity::Validity,
    row_premises: &'a [(cut::RowPremise, i128)],
    col_premises: &'a [(cut::ColumnPremise, i128)],
    int_terms: &'a [(column::Id, exact::Shift, i128)],
    shifted_rhs: i128,
    min_eff: f64,
}

/// Separates Strong Chvátal-Gomory rank-1 cuts across problem linear and rank-1 bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let max_base_len = env.control.settings.structural.max_base_len.as_usize();
    let min_eff = env.control.settings.structural.min_efficacy.approximate();
    let mut work = 0_u64;
    let mut cuts = Vec::new();

    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        if base.derivation.len() > max_base_len {
            continue;
        }
        work = work.saturating_add(
            u64::try_from(base.derivation.len())
                .unwrap_or(0)
                .saturating_mul(4),
        );
        if let Some(cut) = separate_base(env, base, min_eff) {
            cuts.push(cut);
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn separate_base(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    min_eff: f64,
) -> Option<cut::Cut> {
    let validity = separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;
    let mut int_terms: Vec<(column::Id, exact::Shift, i128)> = Vec::new();
    let mut shifted_rhs = base.derivation.upper();
    let mut col_premises: Vec<(cut::ColumnPremise, i128)> = Vec::new();
    let mut cand_divs: Vec<i128> = DIVISOR_CANDIDATES.to_vec();

    for (col, coeff) in base.derivation.terms() {
        let cdef = env.model.problem.columns().get(col)?;
        let sides = env.relaxation.col_sides.get(col.slot())?;
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);

        match cdef.integrality() {
            column::Integrality::Continuous => {
                if coeff > 0 {
                    let lo = sides.exact_lower()?;
                    shifted_rhs = shifted_rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
                    col_premises
                        .push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
                } else {
                    let hi = sides.exact_upper()?;
                    let abs_c = coeff.checked_neg()?;
                    shifted_rhs = shifted_rhs.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
                    col_premises
                        .push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), abs_c));
                }
            }
            column::Integrality::Integer => {
                let shift = match (sides.exact_lower(), sides.exact_upper()) {
                    (Some(lo), Some(hi)) => exact::Shift::nearer(lo, hi, val),
                    (Some(lo), None) => exact::Shift::Lower(lo),
                    (None, Some(hi)) => exact::Shift::Upper(hi),
                    (None, None) => return None,
                };
                let (s_coeff, cnst) = shift.apply(coeff)?;
                shifted_rhs = shifted_rhs.checked_sub(cnst)?;
                if s_coeff != 0 {
                    if let Some(abs_c) = s_coeff.checked_abs()
                        && abs_c > 1
                        && abs_c <= 1_000_000
                    {
                        cand_divs.push(abs_c);
                    }
                    int_terms.push((col, shift, s_coeff));
                }
            }
        }
    }

    if int_terms.is_empty() {
        return None;
    }
    cand_divs.sort_unstable();
    cand_divs.dedup();

    let ctx = ShiftedBase {
        validity,
        row_premises: &base.rows,
        col_premises: &col_premises,
        int_terms: &int_terms,
        shifted_rhs,
        min_eff,
    };

    let mut best: Option<(f64, cut::Cut)> = None;
    for div in cand_divs {
        for cand in [
            round_strong_mir(env, &ctx, div),
            round_cg_floor(env, &ctx, div),
        ]
        .into_iter()
        .flatten()
        {
            let eff = cand.efficacy(env.relaxation.point);
            let better = best
                .as_ref()
                .is_none_or(|(b_eff, _)| eff.total_cmp(b_eff) == Ordering::Greater);
            if better {
                best = Some((eff, cand));
            }
        }
    }

    best.map(|(_, c)| c)
}

fn round_cg_floor(
    env: &separate::SeparationEnv<'_>,
    ctx: &ShiftedBase<'_>,
    divisor: i128,
) -> Option<cut::Cut> {
    if divisor <= 1 || ctx.shifted_rhs.rem_euclid(divisor) == 0 {
        return None;
    }
    let mut restored_terms: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut final_rhs = ctx.shifted_rhs.div_euclid(divisor);
    let mut col_premises = ctx.col_premises.to_vec();

    for &(col, shift, s_coeff) in ctx.int_terms {
        let qj = s_coeff.div_euclid(divisor);
        let rj = s_coeff.rem_euclid(divisor);
        if rj > 0 {
            col_premises.push((shift.premise(col), rj));
        }
        if qj == 0 {
            continue;
        }
        let (x_coeff, cnst) = shift.restore(qj)?;
        final_rhs = final_rhs.checked_sub(cnst)?;
        let entry = restored_terms.entry(col).or_insert(0);
        *entry = entry.checked_add(x_coeff)?;
    }

    emit_candidate(env, ctx, restored_terms, final_rhs, col_premises, divisor)
}

fn round_strong_mir(
    env: &separate::SeparationEnv<'_>,
    ctx: &ShiftedBase<'_>,
    divisor: i128,
) -> Option<cut::Cut> {
    let rounding = exact::MirRounding::new(ctx.shifted_rhs, divisor)?;
    let mut final_rhs = rounding.rhs()?;
    let mut restored_terms: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut col_premises = ctx.col_premises.to_vec();

    for &(col, shift, s_coeff) in ctx.int_terms {
        let rounded = rounding.integer_coeff(s_coeff)?;
        let (x_coeff, cnst) = shift.restore(rounded)?;
        final_rhs = final_rhs.checked_sub(cnst)?;
        if rounded != 0 {
            col_premises.push((shift.premise(col), rounded.abs()));
            let entry = restored_terms.entry(col).or_insert(0);
            *entry = entry.checked_add(x_coeff)?;
        } else if s_coeff != 0 {
            let (side, val) = match shift {
                exact::Shift::Lower(lo) => (domain::Side::Lower, lo),
                exact::Shift::Upper(hi) => (domain::Side::Upper, hi),
            };
            if !separate::column_bound_is_global(env.model.problem, col, side, val) {
                col_premises.push((shift.premise(col), s_coeff.abs()));
            }
        }
    }

    emit_candidate(env, ctx, restored_terms, final_rhs, col_premises, divisor)
}

fn emit_candidate(
    env: &separate::SeparationEnv<'_>,
    ctx: &ShiftedBase<'_>,
    restored_terms: BTreeMap<column::Id, i128>,
    final_rhs: i128,
    col_premises: Vec<(cut::ColumnPremise, i128)>,
    divisor: i128,
) -> Option<cut::Cut> {
    let raw_vec: Vec<(column::Id, i128)> = restored_terms.into_iter().collect();
    let deriv = exact::Derivation::new(raw_vec, final_rhs)?;
    let proof = cut::CutProof::combined(
        ctx.validity,
        cut::CombinedProof::new(
            ctx.row_premises.to_vec(),
            col_premises,
            divisor,
            cut::RoundMode::IntegerRounded,
        ),
    );
    let cut = separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::StrongCg,
        env,
        &[],
        proof,
    )?;
    let ok_dyn = cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM);
    let eff = cut.efficacy(env.relaxation.point);

    (ok_dyn && eff.is_finite() && eff >= ctx.min_eff).then_some(cut)
}
