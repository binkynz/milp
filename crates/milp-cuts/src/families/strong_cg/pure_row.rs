//! Pure-integer row representation, VUB/VLB elimination, and exact Letchford-Lodi strengthening.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use crate::env as separate;
use crate::exact;
use crate::vub;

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
        let problem = env.model.problem;
        let mut integers: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut upper = base.derivation.upper();
        let mut row_premises = base.rows.clone();
        let mut bound_premises = Vec::new();
        let mut validity = env.join_scope(base.validity)?;

        for (col, coeff) in base.derivation.terms() {
            let (kept, kept_coeff, constant) =
                if problem.columns().get(col)?.integrality() == column::Integrality::Integer {
                    (col, coeff, 0)
                } else {
                    let weight = coeff.checked_abs()?;
                    match pick_elimination(env, col, coeff, validity)? {
                        Elimination::Variable(bound) => {
                            let entry = bound.entry;
                            row_premises.extend(separate::scaled_rows(&bound.rows, weight)?);
                            if !separate::is_global_binary_column(problem, entry.binary) {
                                separate::push_local_binary_premises(
                                    problem,
                                    entry.binary,
                                    true,
                                    weight.checked_mul(entry.factor.abs())?,
                                    &mut bound_premises,
                                );
                            }
                            validity = bound.validity;
                            (
                                entry.binary,
                                coeff.checked_mul(entry.factor)?,
                                coeff.checked_mul(entry.offset)?,
                            )
                        }
                        Elimination::Constant(side, bound) => {
                            bound_premises.push((cp::ColumnPremise::new(col, side, bound), weight));
                            (col, 0, coeff.checked_mul(i128::from(bound))?)
                        }
                    }
                };
            let entry = integers.entry(kept).or_insert(0);
            *entry = entry.checked_add(kept_coeff)?;
            upper = upper.checked_sub(constant)?;
        }

        let integers = env.shifted_integers(integers)?;
        (!integers.is_empty()).then_some(Self {
            integers,
            upper,
            row_premises,
            bound_premises,
            validity,
        })
    }

    pub(super) fn step_ops(&self) -> u64 {
        exact::sweep_ops(self.integers.len())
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
        bases: separate::BaseSlices<'_>,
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
            env.scope.guard(self.validity),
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

/// Variable bound that replaces a continuous column, with its proof.
pub(super) struct VariableBound {
    pub(super) entry: structure::VubEntry,
    /// Value of the bound at the relaxation point.
    pub(super) value: f64,
    rows: Vec<(cp::RowPremise, i128)>,
    validity: validity::Validity,
}

/// Bound that removes a continuous column from a row.
pub(super) enum Elimination {
    Variable(VariableBound),
    Constant(domain::Side, i64),
}

/// Bound of `col` minimizing its term, variable unless the constant one is strictly tighter.
pub(super) fn pick_elimination(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    coeff: i128,
    validity: validity::Validity,
) -> Option<Elimination> {
    let sides = env.relaxation.col_sides.get(col.slot())?;
    let (side, constant) = match coeff.cmp(&0) {
        Ordering::Less => (domain::Side::Upper, sides.exact_upper()),
        Ordering::Greater => (domain::Side::Lower, sides.exact_lower()),
        Ordering::Equal => return None,
    };
    if let Some(bound) = pick_variable_bound(env, col, side, validity) {
        let is_beaten = constant.is_some_and(|constant| match side {
            domain::Side::Upper => (constant as f64) < bound.value,
            domain::Side::Lower => (constant as f64) > bound.value,
        });
        if !is_beaten {
            return Some(Elimination::Variable(bound));
        }
    }

    Some(Elimination::Constant(side, constant?))
}

fn pick_variable_bound(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    side: domain::Side,
    validity: validity::Validity,
) -> Option<VariableBound> {
    let (point, level, lineage) = (env.relaxation.point, env.scope.level, env.scope.lineage);
    let ranked = match side {
        domain::Side::Upper => vub::ranked_vubs_of_col(env.vubs(), col, point, level, lineage),
        domain::Side::Lower => vub::ranked_vlbs_of_col(env.vlbs()?, col, point, level, lineage),
    };
    ranked.into_iter().find_map(|&entry| {
        if entry.factor == 0 || !env.is_binary(entry.binary) {
            return None;
        }
        let joined = separate::join_validity(validity, entry.validity, lineage)?;
        let premise = match side {
            domain::Side::Upper => env.derived_vub_premise(entry),
            domain::Side::Lower => env.derived_vlb_premise(entry),
        };
        let (rows, row_validity) = match premise {
            Some(found) => found,
            None if !env.is_certified_vipr() => (Vec::new(), joined),
            None => return None,
        };

        Some(VariableBound {
            entry,
            value: (entry.factor as f64) * env.relaxation.value(entry.binary)
                + (entry.offset as f64),
            rows,
            validity: separate::join_validity(joined, row_validity, lineage)?,
        })
    })
}
