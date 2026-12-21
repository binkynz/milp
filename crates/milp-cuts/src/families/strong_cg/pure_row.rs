//! Pure-integer row representation, VUB/VLB elimination, and exact Letchford-Lodi strengthening.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use crate::env as separate;
use crate::exact;

#[derive(Clone, Debug)]
pub(super) struct PureRow {
    pub(super) integers: Vec<exact::shifted::ShiftedIntVar>,
    upper: i128,
    row_premises: Vec<(cp::RowPremise, i128)>,
    bound_premises: Vec<(cp::ColumnPremise, i128)>,
    validity: validity::Validity,
}

impl PureRow {
    pub(super) fn from_base(
        env: &separate::SeparationEnv<'_>,
        base: &separate::BaseInequality,
    ) -> Option<Self> {
        let mut integers: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut upper = base.derivation.upper();
        let mut row_premises = base.rows.clone();
        let mut bound_premises = Vec::new();
        let mut validity =
            separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;

        for (col, coeff) in base.derivation.terms() {
            let info = env.model.problem.columns().get(col)?;
            let sides = env.relaxation.col_sides.get(col.slot())?;
            match info.integrality() {
                column::Integrality::Integer => {
                    let entry = integers.entry(col).or_insert(0);
                    *entry = entry.checked_add(coeff)?;
                }
                column::Integrality::Continuous => {
                    if coeff < 0
                        && let Some((vub, vub_rows, next_val)) =
                            pick_vub_for_elimination(env, col, validity)
                    {
                        let y_val = env
                            .relaxation
                            .point
                            .get(vub.binary.slot())
                            .copied()
                            .unwrap_or(0.0);
                        let vub_val = (vub.factor as f64) * y_val + (vub.offset as f64);
                        let use_fixed_hi =
                            sides.exact_upper().is_some_and(|hi| (hi as f64) < vub_val);
                        if !use_fixed_hi {
                            let abs_coeff = coeff.abs();
                            for (rp, w) in vub_rows {
                                row_premises.push((rp, abs_coeff.checked_mul(w)?));
                            }
                            if !separate::is_global_binary_column(env.model.problem, vub.binary) {
                                let bin_weight = abs_coeff.checked_mul(vub.factor.abs())?;
                                separate::push_local_binary_premises(
                                    env.model.problem,
                                    vub.binary,
                                    true,
                                    bin_weight,
                                    &mut bound_premises,
                                );
                            }
                            validity = next_val;
                            let entry = integers.entry(vub.binary).or_insert(0);
                            *entry = entry.checked_add(coeff.checked_mul(vub.factor)?)?;
                            upper = upper.checked_sub(coeff.checked_mul(vub.offset)?)?;
                            continue;
                        }
                    } else if coeff > 0
                        && let Some((vlb, vlb_rows, next_val)) =
                            pick_vlb_for_elimination(env, col, validity)
                    {
                        let y_val = env
                            .relaxation
                            .point
                            .get(vlb.binary.slot())
                            .copied()
                            .unwrap_or(0.0);
                        let vlb_val = (vlb.factor as f64) * y_val + (vlb.offset as f64);
                        let use_fixed_lo =
                            sides.exact_lower().is_some_and(|lo| (lo as f64) > vlb_val);
                        if !use_fixed_lo {
                            for (rp, w) in vlb_rows {
                                row_premises.push((rp, coeff.checked_mul(w)?));
                            }
                            if !separate::is_global_binary_column(env.model.problem, vlb.binary) {
                                let bin_weight = coeff.checked_mul(vlb.factor.abs())?;
                                separate::push_local_binary_premises(
                                    env.model.problem,
                                    vlb.binary,
                                    true,
                                    bin_weight,
                                    &mut bound_premises,
                                );
                            }
                            validity = next_val;
                            let entry = integers.entry(vlb.binary).or_insert(0);
                            *entry = entry.checked_add(coeff.checked_mul(vlb.factor)?)?;
                            upper = upper.checked_sub(coeff.checked_mul(vlb.offset)?)?;
                            continue;
                        }
                    }

                    if coeff > 0
                        && let Some(lo) = sides.exact_lower()
                    {
                        let c = coeff.checked_mul(i128::from(lo))?;
                        upper = upper.checked_sub(c)?;
                        bound_premises
                            .push((cp::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
                    } else if coeff < 0
                        && let Some(hi) = sides.exact_upper()
                    {
                        let c = coeff.checked_mul(i128::from(hi))?;
                        upper = upper.checked_sub(c)?;
                        bound_premises.push((
                            cp::ColumnPremise::new(col, domain::Side::Upper, hi),
                            coeff.abs(),
                        ));
                    } else {
                        return None;
                    }
                }
            }
        }

        let int_vars: Vec<exact::shifted::ShiftedIntVar> = integers
            .into_iter()
            .filter(|&(_, c)| c != 0)
            .map(|(col, coeff)| {
                let sides = env.relaxation.col_sides.get(col.slot())?;
                let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
                exact::shifted::ShiftedIntVar::new(
                    col,
                    sides.exact_lower(),
                    sides.exact_upper(),
                    coeff,
                    val,
                )
            })
            .collect::<Option<Vec<_>>>()?;

        if int_vars.is_empty() {
            return None;
        }

        Some(Self {
            integers: int_vars,
            upper,
            row_premises,
            bound_premises,
            validity,
        })
    }

    pub(super) fn step_ops(&self) -> u64 {
        u64::try_from(self.integers.len().div_ceil(4).max(1)).unwrap_or(1)
    }

    pub(super) fn shifted_upper(&self) -> Option<i128> {
        let mut upper = self.upper;
        for v in &self.integers {
            let (_, constant) = v.shift.apply(v.coeff)?;
            upper = upper.checked_sub(constant)?;
        }
        Some(upper)
    }

    pub(super) fn shifted_upper_complemented(
        base_shifted_upper: i128,
        cand: &exact::shifted::ShiftedIntVar,
    ) -> Option<i128> {
        let (_, old_const) = cand.shift.apply(cand.coeff)?;
        let flipped_var = (*cand).complemented()?;
        let (_, new_const) = flipped_var.shift.apply(flipped_var.coeff)?;
        base_shifted_upper
            .checked_add(old_const)?
            .checked_sub(new_const)
    }

    pub(super) fn complemented(&self, target: column::Id) -> Option<Self> {
        let mut changed = false;
        let integers = self
            .integers
            .iter()
            .map(|v| {
                if v.col == target {
                    changed = true;
                    v.complemented()
                } else {
                    Some(*v)
                }
            })
            .collect::<Option<Vec<_>>>()?;

        changed.then(|| Self {
            integers,
            upper: self.upper,
            row_premises: self.row_premises.clone(),
            bound_premises: self.bound_premises.clone(),
            validity: self.validity,
        })
    }

    pub(super) fn strengthen(
        &self,
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        divisor: i128,
    ) -> Option<cut::Cut> {
        if divisor <= 1 {
            return None;
        }
        let min_eff = env.control.settings.strong_cg.min_efficacy.approximate();
        let max_dyn = u128::from(env.control.settings.strong_cg.max_dynamism);

        let mut shifted = Vec::with_capacity(self.integers.len());
        let mut upper = self.upper;
        for v in &self.integers {
            let (s_coeff, constant) = v.shift.apply(v.coeff)?;
            upper = upper.checked_sub(constant)?;
            shifted.push((v, s_coeff));
        }

        let params = super::strengthen_remainder_params(upper, divisor)?;
        let remainder = params.remainder;
        let keep = params.keep;
        let quotient = params.quotient;
        let k = params.k;
        let scale = params.scale;

        let vipr = env.is_certified_vipr();
        let eff_scale = if vipr { 1 } else { scale };
        let mut restored_terms = Vec::with_capacity(shifted.len());
        let mut final_upper = quotient.checked_mul(eff_scale)?;
        let mut col_premises = self.bound_premises.clone();

        for (v, s_coeff) in shifted {
            let qj = s_coeff.div_euclid(divisor);
            let rj = s_coeff.rem_euclid(divisor);
            let pj = if rj > remainder {
                rj.checked_sub(remainder)?
                    .checked_mul(k)?
                    .checked_add(keep.checked_sub(1)?)?
                    .checked_div(keep)?
            } else {
                0
            };
            if vipr && pj != 0 {
                return None;
            }
            let cj = qj.checked_mul(eff_scale)?.checked_add(pj)?;
            let (coeff_x, constant) = v.shift.restore(cj)?;
            final_upper = final_upper.checked_sub(constant)?;
            if coeff_x != 0 {
                restored_terms.push((v.col, coeff_x));
            }
            let (shift_side, shift_val) = match v.shift {
                exact::Shift::Lower(lo) => (domain::Side::Lower, lo),
                exact::Shift::Upper(hi) => (domain::Side::Upper, hi),
            };
            if cj != 0 {
                col_premises.push((v.shift.premise(v.col), cj.abs()));
            } else if s_coeff != 0
                && !separate::column_bound_is_global(
                    env.model.problem,
                    v.col,
                    shift_side,
                    shift_val,
                )
            {
                col_premises.push((v.shift.premise(v.col), s_coeff.abs()));
            }
        }

        let deriv = exact::Derivation::raw_exact(restored_terms, final_upper)?;
        let proof = cp::CutProof::combined(
            self.validity,
            cp::CombinedProof::new(
                self.row_premises.clone(),
                col_premises,
                divisor,
                cp::RoundMode::IntegerRounded,
            ),
        );

        let cut_obj = separate::finalize_cut_with_fallback(
            &deriv,
            cut::SeparatorSlot::StrongCg,
            env,
            bases,
            proof,
        )?;
        let dyn_ok = cut_obj.dynamism().is_some_and(|d| d <= max_dyn);
        let eff = cut_obj.efficacy(env.relaxation.point);

        (dyn_ok && eff.is_finite() && eff > min_eff).then_some(cut_obj)
    }
}

pub(super) type ResolvedVub<'a> = (
    &'a structure::VubEntry,
    Vec<(cp::RowPremise, i128)>,
    validity::Validity,
);

pub(super) fn pick_vub_for_elimination<'a>(
    env: &separate::SeparationEnv<'a>,
    col: column::Id,
    validity: validity::Validity,
) -> Option<ResolvedVub<'a>> {
    for vub in crate::vub::ranked_vubs_of_col(
        env.vubs(),
        col,
        env.relaxation.point,
        env.scope.level,
        env.scope.lineage,
    ) {
        if vub.factor == 0
            || !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, vub.binary)
        {
            continue;
        }
        let Some(joined) = separate::join_validity(validity, vub.validity, env.scope.lineage)
        else {
            continue;
        };
        let (vub_rows, row_val) = match env.derived_vub_premise(*vub) {
            Some(found) => found,
            None if !env.is_certified_vipr() => (Vec::new(), joined),
            None => continue,
        };
        let Some(next_val) = separate::join_validity(joined, row_val, env.scope.lineage) else {
            continue;
        };
        return Some((vub, vub_rows, next_val));
    }

    None
}

pub(super) fn pick_vlb_for_elimination<'a>(
    env: &separate::SeparationEnv<'a>,
    col: column::Id,
    validity: validity::Validity,
) -> Option<ResolvedVub<'a>> {
    let vlbs = env.vlbs()?;
    for vlb in crate::vub::ranked_vlbs_of_col(
        vlbs,
        col,
        env.relaxation.point,
        env.scope.level,
        env.scope.lineage,
    ) {
        if vlb.factor == 0
            || !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, vlb.binary)
        {
            continue;
        }
        let Some(joined) = separate::join_validity(validity, vlb.validity, env.scope.lineage)
        else {
            continue;
        };
        let (vlb_rows, row_val) = match env.derived_vlb_premise(*vlb) {
            Some(found) => found,
            None if !env.is_certified_vipr() => (Vec::new(), joined),
            None => continue,
        };
        let Some(next_val) = separate::join_validity(joined, row_val, env.scope.lineage) else {
            continue;
        };
        return Some((vlb, vlb_rows, next_val));
    }

    None
}
