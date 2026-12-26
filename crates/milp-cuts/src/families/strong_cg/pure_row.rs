//! Pure-integer row representation, VUB/VLB elimination, and exact Letchford-Lodi strengthening.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::rc::Rc;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_exact::wide;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use crate::env as separate;
use crate::exact;
use crate::vub;

#[derive(Clone, Debug)]
pub(super) struct PureRow {
    pub(super) integers: Vec<exact::shifted::ShiftedIntVar>,
    upper: i128,
    /// `upper` over the shifted columns, or `None` where it leaves `i128`.
    shifted_upper: Option<i128>,
    premises: Rc<RowPremises>,
    validity: validity::Validity,
}

/// What proves a [`PureRow`], shared by its complemented forms.
#[derive(Debug)]
struct RowPremises {
    rows: Vec<(cp::RowPremise, i128)>,
    bounds: Vec<(cp::ColumnPremise, i128)>,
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
        (!integers.is_empty()).then(|| Self {
            shifted_upper: shifted_upper(&integers, upper),
            integers,
            upper,
            premises: Rc::new(RowPremises {
                rows: row_premises,
                bounds: bound_premises,
            }),
            validity,
        })
    }

    pub(super) fn step_ops(&self) -> u64 {
        exact::sweep_ops(self.integers.len())
    }

    pub(super) const fn shifted_upper(&self) -> Option<i128> {
        self.shifted_upper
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
            shifted_upper: shifted_upper(&integers, self.upper),
            integers,
            upper: self.upper,
            premises: Rc::clone(&self.premises),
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

        let rounding = Rounding::new(self.shifted_upper?, divisor, env.is_certified_vipr())?;
        let mut restored_terms = Vec::with_capacity(self.integers.len());
        let mut final_upper = rounding.upper()?;
        for v in &self.integers {
            let (coeff_x, constant) = v.shift.restore(rounding.coeff(v.shifted_coeff()?)?)?;
            final_upper = final_upper.checked_sub(constant)?;
            if coeff_x != 0 {
                restored_terms.push((v.col, coeff_x));
            }
        }

        let deriv = exact::Derivation::raw_exact(restored_terms, final_upper)?;
        let guard = env.scope.guard(self.validity);
        let accepted = |eff: f64, dynamism: Option<u128>| {
            dynamism.is_some_and(|d| d <= max_dyn) && eff.is_finite() && eff > min_eff
        };
        // Most rows separate too little: those are turned down before their proof is assembled.
        // One that must be coarsened first is judged as built.
        let point = env.relaxation.point;
        if let Some(preview) = deriv.preview(env.model.problem, point)
            && !accepted(preview.efficacy, Some(preview.dynamism))
        {
            return None;
        }

        let proof = cp::CutProof::combined(
            guard,
            cp::CombinedProof::new(
                self.premises.rows.clone(),
                self.premises(env, &rounding)?,
                divisor,
                cp::RoundMode::IntegerRounded,
            ),
        );

        separate::finalize_cut_with_fallback(
            &deriv,
            cut::SeparatorSlot::StrongCg,
            env,
            bases,
            proof,
        )
        .filter(|cut| accepted(cut.efficacy(point), cut.dynamism()))
    }

    /// Column premises of the row's derivation under `rounding`.
    fn premises(
        &self,
        env: &separate::SeparationEnv<'_>,
        rounding: &Rounding,
    ) -> Option<Vec<(cp::ColumnPremise, i128)>> {
        let mut premises = self.premises.bounds.clone();
        for v in &self.integers {
            let shifted = v.shifted_coeff()?;
            let rounded = rounding.coeff(shifted)?;
            let (side, value) = match v.shift {
                exact::Shift::Lower(lo) => (domain::Side::Lower, lo),
                exact::Shift::Upper(hi) => (domain::Side::Upper, hi),
            };
            if rounded != 0 {
                premises.push((v.shift.premise(v.col), rounded.abs()));
            } else if shifted != 0
                && !separate::column_bound_is_global(env.model.problem, v.col, side, value)
            {
                premises.push((v.shift.premise(v.col), shifted.abs()));
            }
        }
        Some(premises)
    }
}

fn shifted_upper(integers: &[exact::shifted::ShiftedIntVar], upper: i128) -> Option<i128> {
    integers.iter().try_fold(upper, |upper, v| {
        let (_, constant) = v.shift.apply(v.coeff)?;
        upper.checked_sub(constant)
    })
}

/// Strengthened Chvátal-Gomory rounding of a row by one divisor.
struct Rounding {
    params: super::RemainderParams,
    divisor: i128,
    /// Steps a remainder is raised by, below [`super::REMAINDER_DENOM`] by its own limit.
    steps: i64,
    /// Factor on every whole quotient: `1` where the certificate allows plain rounding only.
    scale: i64,
    certified: bool,
}

impl Rounding {
    fn new(upper: i128, divisor: i128, certified: bool) -> Option<Self> {
        let params = super::strengthen_remainder_params(upper, divisor)?;
        let scale = if certified { 1 } else { params.scale };
        Some(Self {
            steps: i64::try_from(params.k).ok()?,
            scale: i64::try_from(scale).ok()?,
            params,
            divisor,
            certified,
        })
    }

    fn upper(&self) -> Option<i128> {
        wide::Narrow::product(self.scale, self.params.quotient)
    }

    /// Rounded coefficient of a nonnegative integer whose coefficient is `shifted`.
    fn coeff(&self, shifted: i128) -> Option<i128> {
        let (quotient, left) = floor_div_rem(shifted, self.divisor)?;
        let whole = wide::Narrow::product(self.scale, quotient)?;
        let over = left.checked_sub(self.params.remainder)?;
        if over <= 0 {
            return Some(whole);
        }
        let keep = self.params.keep;
        let raised = wide::Narrow::product(self.steps, over)?.checked_add(keep.checked_sub(1)?)?;
        let (step, _) = floor_div_rem(raised, keep)?;
        if self.certified && step != 0 {
            return None;
        }
        whole.checked_add(step)
    }
}

/// Euclidean quotient and remainder by a positive `divisor`, in one 64-bit division where both fit.
fn floor_div_rem(value: i128, divisor: i128) -> Option<(i128, i128)> {
    if let (Ok(value), Ok(divisor)) = (i64::try_from(value), i64::try_from(divisor)) {
        let quotient = value.checked_div_euclid(divisor)?;
        // No smaller than zero and below `divisor`, so neither step leaves `i64`.
        let left = value.wrapping_sub(quotient.wrapping_mul(divisor));
        return Some((i128::from(quotient), i128::from(left)));
    }
    Some((
        value.checked_div_euclid(divisor)?,
        value.checked_rem_euclid(divisor)?,
    ))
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

#[cfg(test)]
mod tests {
    #[test]
    fn floor_division_is_euclidean_at_every_width() {
        let edges = [0, 1, 7, 1 << 40, i128::from(i64::MAX), 1 << 90, i128::MAX];
        for value in edges.into_iter().flat_map(|v| [v, -v, v - 1, -v - 1]) {
            for divisor in [1, 2, 7, 1 << 40, i128::from(i64::MAX), 1 << 64, i128::MAX] {
                assert_eq!(
                    super::floor_div_rem(value, divisor),
                    Some((value.div_euclid(divisor), value.rem_euclid(divisor))),
                    "{value} / {divisor}"
                );
            }
        }
        assert_eq!(super::floor_div_rem(5, 0), None);
    }
}
