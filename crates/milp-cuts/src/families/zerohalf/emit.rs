//! Screening base inequalities for mod-2 parity and emitting combined `{0, 1/2}` cuts.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_model::kernel::{cut, cut_proof, structure};

use crate::env as separate;
use crate::exact;

#[derive(Default)]
pub(super) struct EmitScratch {
    sum_terms: BTreeMap<column::Id, i128>,
    row_premises: Vec<(cut_proof::RowPremise, i128)>,
    col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
}

pub(super) struct EmitContext<'a> {
    pub(super) all_bases: &'a [separate::BaseInequality],
    pub(super) usable_bases: &'a [&'a separate::BaseInequality],
    pub(super) shifts: &'a BTreeMap<column::Id, (exact::Shift, f64)>,
    pub(super) min_eff: f64,
}

pub(super) fn screen_base_for_mod2<'a>(
    env: &separate::SeparationEnv<'_>,
    base: &'a separate::BaseInequality,
    shifts: &mut BTreeMap<column::Id, (exact::Shift, f64)>,
) -> Option<super::ScreenedBase<'a>> {
    if !structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage) {
        return None;
    }
    let _ = separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;

    let mut activity = 0.0_f64;
    let mut adj_rhs = base.derivation.upper();

    for (col, coeff) in base.derivation.terms() {
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        activity += (coeff as f64) * val;

        let cdef = env.model.problem.columns().get(col)?;
        let sides = env.relaxation.col_sides.get(col.slot())?;

        if cdef.integrality() == column::Integrality::Continuous {
            // Eliminate continuous variables cleanly when sitting at exact lower or upper bounds.
            if coeff > 0
                && let Some(lo) = sides.exact_lower()
                && (val - (lo as f64)).abs() <= super::INT_BOUND_TOL
            {
                adj_rhs = adj_rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
            } else if coeff < 0
                && let Some(hi) = sides.exact_upper()
                && ((hi as f64) - val).abs() <= super::INT_BOUND_TOL
            {
                let abs_c = coeff.checked_neg()?;
                adj_rhs = adj_rhs.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
            } else {
                return None;
            }
            continue;
        }

        if let std::collections::btree_map::Entry::Vacant(slot) = shifts.entry(col) {
            let shift_opt = match (sides.exact_lower(), sides.exact_upper()) {
                (Some(lo), Some(hi)) => Some(exact::Shift::nearer(lo, hi, val)),
                (Some(lo), None) => Some(exact::Shift::Lower(lo)),
                (None, Some(hi)) => Some(exact::Shift::Upper(hi)),
                (None, None) => None,
            };
            if let Some(shift) = shift_opt {
                let dist = match shift {
                    exact::Shift::Lower(lo) => (val - (lo as f64)).max(0.0),
                    exact::Shift::Upper(hi) => ((hi as f64) - val).max(0.0),
                };
                slot.insert((shift, dist));
            }
        }
    }

    let slack = ((base.derivation.upper() as f64) - activity).max(0.0);
    if !slack.is_finite() || slack >= super::SLACK_PRUNE_TOL {
        return None;
    }

    Some(super::ScreenedBase {
        base,
        slack,
        adj_rhs,
    })
}

pub(super) fn emit_combined_half_cut(
    env: &separate::SeparationEnv<'_>,
    ctx: &EmitContext<'_>,
    set: &[usize],
    scratch: &mut EmitScratch,
    work: &mut u64,
) -> Option<cut::Cut> {
    let EmitContext {
        all_bases,
        usable_bases,
        shifts,
        min_eff,
    } = *ctx;
    if set.is_empty() {
        return None;
    }
    scratch.sum_terms.clear();
    scratch.row_premises.clear();
    scratch.col_premises.clear();
    let mut sum_rhs = 0_i128;
    let mut validity = env.scope.validity;

    for &r_idx in set {
        let base = usable_bases.get(r_idx)?;
        validity = separate::join_validity(validity, base.validity, env.scope.lineage)?;
        *work = work.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(0));
        for &(rp, w) in &base.rows {
            if env.is_certified_vipr() && matches!(rp, cut_proof::RowPremise::Cut { .. }) {
                return None;
            }
            scratch.row_premises.push((rp, w));
        }
        sum_rhs = sum_rhs.checked_add(base.derivation.upper())?;
        for (col, coeff) in base.derivation.terms() {
            let entry = scratch.sum_terms.entry(col).or_insert(0);
            *entry = entry.checked_add(coeff)?;
        }
    }

    if scratch.row_premises.is_empty() {
        return None;
    }

    // Relax any surviving continuous or odd-integer residues using exact nearest bound shifts.
    let mut final_terms: Vec<(column::Id, i128)> = Vec::with_capacity(scratch.sum_terms.len());
    let mut final_rhs = sum_rhs;
    for (&col, &coeff) in &scratch.sum_terms {
        if coeff == 0 {
            continue;
        }
        let cdef = env.model.problem.columns().get(col)?;
        let sides = env.relaxation.col_sides.get(col.slot())?;
        if cdef.integrality() == column::Integrality::Continuous {
            if coeff > 0 {
                let lo = sides.exact_lower()?;
                final_rhs = final_rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
                scratch.col_premises.push((
                    cut_proof::ColumnPremise::new(col, domain::Side::Lower, lo),
                    coeff,
                ));
            } else {
                let hi = sides.exact_upper()?;
                let abs_c = coeff.checked_neg()?;
                final_rhs = final_rhs.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
                scratch.col_premises.push((
                    cut_proof::ColumnPremise::new(col, domain::Side::Upper, hi),
                    abs_c,
                ));
            }
            continue;
        }

        if coeff.rem_euclid(2) != 0 {
            let &(shift, _) = shifts.get(&col)?;
            let (adj_coeff, adj_rhs) = match shift {
                exact::Shift::Lower(lo) => {
                    coeff.checked_sub(1).zip(i128::from(lo).checked_neg())?
                }
                exact::Shift::Upper(hi) => coeff.checked_add(1).zip(Some(i128::from(hi)))?,
            };
            final_rhs = final_rhs.checked_add(adj_rhs)?;
            scratch.col_premises.push((shift.premise(col), 1_i128));
            if adj_coeff != 0 {
                final_terms.push((col, adj_coeff / 2));
            }
            continue;
        }

        final_terms.push((col, coeff / 2));
    }

    if final_terms.is_empty() || final_rhs.rem_euclid(2) == 0 {
        return None;
    }

    let rounded_rhs = final_rhs.div_euclid(2);
    let deriv = exact::Derivation::raw_exact(final_terms, rounded_rhs)?;
    let proof = cut_proof::CutProof::combined(
        validity,
        cut_proof::CombinedProof::new(
            std::mem::take(&mut scratch.row_premises),
            std::mem::take(&mut scratch.col_premises),
            2,
            cut_proof::RoundMode::IntegerRounded,
        ),
    );
    let cut_obj = separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::ZeroHalf,
        env,
        all_bases,
        proof,
    )?;

    let ok_dyn = cut_obj.dynamism().is_some_and(|d| d <= super::MAX_DYNAMISM);
    let eff = cut_obj.efficacy(env.relaxation.point);

    (ok_dyn && eff.is_finite() && eff >= min_eff).then_some(cut_obj)
}
