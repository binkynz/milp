//! Strong Chvátal-Gomory cuts with exact Letchford-Lodi superadditive strengthening,
//! continuous VUB/VLB elimination, and bounded complementation search.
//!
//! # References
//!
//! - Vašek Chvátal (1973). Edmonds polytopes and a hierarchy of combinatorial problems. Discrete
//!   Mathematics 4(4):305-337.
//! - Adam N. Letchford, Andrea Lodi (2002). Strengthening Chvátal-Gomory cuts and Gomory
//!   fractional cuts. Operations Research Letters 30(2):74-82.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut, cut_proof as cp, structure};

use crate::cuts::{exact, separate};

const INTERIOR_TOL: f64 = 1e-6;
const MIN_MAX_ABS: i128 = 3;
const REMAINDER_DENOM: i128 = 20;

#[derive(Clone, Copy, Debug)]
struct PureIntVar {
    col: column::Id,
    lower: Option<i64>,
    upper: Option<i64>,
    coeff: i128,
    shift: exact::Shift,
    val: f64,
}

impl PureIntVar {
    fn new(
        col: column::Id,
        lower: Option<i64>,
        upper: Option<i64>,
        coeff: i128,
        val: f64,
    ) -> Option<Self> {
        let shift = match (lower, upper) {
            (Some(lo), Some(hi)) => exact::Shift::nearer(lo, hi, val),
            (Some(lo), None) => exact::Shift::Lower(lo),
            (None, Some(hi)) => exact::Shift::Upper(hi),
            (None, None) => return None,
        };

        Some(Self {
            col,
            lower,
            upper,
            coeff,
            shift,
            val,
        })
    }

    fn interior(&self) -> bool {
        match (self.lower, self.upper) {
            (Some(lo), Some(hi)) => {
                self.val > (lo as f64) + INTERIOR_TOL && self.val < (hi as f64) - INTERIOR_TOL
            }
            (Some(lo), None) => self.val > (lo as f64) + INTERIOR_TOL,
            (None, Some(hi)) => self.val < (hi as f64) - INTERIOR_TOL,
            (None, None) => false,
        }
    }

    const fn complementable(&self) -> bool {
        self.lower.is_some() && self.upper.is_some()
    }

    fn distance(&self) -> f64 {
        match self.shift {
            exact::Shift::Lower(lo) => (self.val - (lo as f64)).max(0.0),
            exact::Shift::Upper(hi) => ((hi as f64) - self.val).max(0.0),
        }
    }

    fn range(&self) -> Option<f64> {
        let lo = self.lower?;
        let hi = self.upper?;
        let span = i128::from(hi) - i128::from(lo);
        (span > 0).then_some(span as f64)
    }

    fn complemented(self) -> Option<Self> {
        let shift = match self.shift {
            exact::Shift::Lower(_) => exact::Shift::Upper(self.upper?),
            exact::Shift::Upper(_) => exact::Shift::Lower(self.lower?),
        };
        Some(Self { shift, ..self })
    }
}

#[derive(Clone, Debug)]
struct PureRow {
    integers: Vec<PureIntVar>,
    upper: i128,
    row_premises: Vec<(cp::RowPremise, i128)>,
    bound_premises: Vec<(cp::ColumnPremise, i128)>,
    validity: validity::Validity,
}

impl PureRow {
    fn from_base(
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

        let int_vars: Vec<PureIntVar> = integers
            .into_iter()
            .filter(|&(_, c)| c != 0)
            .map(|(col, coeff)| {
                let sides = env.relaxation.col_sides.get(col.slot())?;
                let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
                PureIntVar::new(col, sides.exact_lower(), sides.exact_upper(), coeff, val)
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

    fn step_ops(&self) -> u64 {
        u64::try_from(self.integers.len().div_ceil(4).max(1)).unwrap_or(1)
    }

    fn shifted_upper(&self) -> Option<i128> {
        let mut upper = self.upper;
        for v in &self.integers {
            let (_, constant) = v.shift.apply(v.coeff)?;
            upper = upper.checked_sub(constant)?;
        }
        Some(upper)
    }

    fn shifted_upper_complemented(base_shifted_upper: i128, cand: &PureIntVar) -> Option<i128> {
        let (_, old_const) = cand.shift.apply(cand.coeff)?;
        let flipped_var = (*cand).complemented()?;
        let (_, new_const) = flipped_var.shift.apply(flipped_var.coeff)?;
        base_shifted_upper
            .checked_add(old_const)?
            .checked_sub(new_const)
    }

    fn complemented(&self, target: column::Id) -> Option<Self> {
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

    fn strengthen(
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

        let params = strengthen_remainder_params(upper, divisor)?;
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

        let deriv = exact::Derivation::new(restored_terms, final_upper)?;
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

type ResolvedVub<'a> = (
    &'a structure::VubEntry,
    Vec<(cp::RowPremise, i128)>,
    validity::Validity,
);

fn pick_vub_for_elimination<'a>(
    env: &separate::SeparationEnv<'a>,
    col: column::Id,
    validity: validity::Validity,
) -> Option<ResolvedVub<'a>> {
    for vub in separate::ranked_vubs_of_col(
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

fn pick_vlb_for_elimination<'a>(
    env: &separate::SeparationEnv<'a>,
    col: column::Id,
    validity: validity::Validity,
) -> Option<ResolvedVub<'a>> {
    let vlbs = env.vlbs()?;
    for vlb in separate::ranked_vubs_of_col(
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

/// Separates strong Chvátal-Gomory cuts over pure-integer and VUB/VLB-eliminated bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let max_base_len = env.control.settings.structural.max_base_len.as_usize();
    let mut work = 0_u64;
    let mut local_derived: Option<separate::DerivedVubIndex> = None;
    if env.vlbs().is_none() {
        let Some(mut built) = separate::DerivedVubIndex::from_bases_budgeted(
            env.model.problem,
            env.relaxation.col_sides,
            env.scope,
            bases,
            separate::DerivedWorkMeter::new(env.control.budget, &mut work, env.control.cancel),
        ) else {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        };
        if built
            .merge_vub_table_budgeted(
                env.model.problem,
                &env.model.structure.vubs,
                env.control.budget,
                &mut work,
                env.control.cancel,
            )
            .is_none()
        {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        }
        local_derived = Some(built);
    }
    let eff_env = match local_derived.as_ref() {
        Some(vubs) => env.with_derived_vubs(vubs),
        None => *env,
    };
    let env = &eff_env;
    let mut ranked: Vec<(f64, usize, usize, &separate::BaseInequality)> = Vec::new();

    for (idx, base) in bases.iter().enumerate() {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        }
        if work >= env.control.budget {
            break;
        }
        let len = base.derivation.len();
        if len == 0 || len > max_base_len {
            work = work.saturating_add(1);
            continue;
        }
        let Some(base_val) =
            separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)
        else {
            work = work.saturating_add(1);
            continue;
        };
        work = work.saturating_add(u64::try_from(len).unwrap_or(1));
        let mut eliminable = true;
        let mut max_abs = 0_i128;
        let mut activity = 0.0_f64;

        for (col, coeff) in base.derivation.terms() {
            let Some(info) = env.model.problem.columns().get(col) else {
                eliminable = false;
                break;
            };
            let x_val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            match info.integrality() {
                column::Integrality::Integer => {
                    max_abs = max_abs.max(coeff.saturating_abs());
                    activity += (coeff as f64) * x_val;
                }
                column::Integrality::Continuous => {
                    let Some(sides) = env.relaxation.col_sides.get(col.slot()) else {
                        eliminable = false;
                        break;
                    };
                    if coeff < 0
                        && let Some((vub, _, _)) = pick_vub_for_elimination(env, col, base_val)
                    {
                        let y_val = env
                            .relaxation
                            .point
                            .get(vub.binary.slot())
                            .copied()
                            .unwrap_or(0.0);
                        let vub_val = (vub.factor as f64) * y_val + (vub.offset as f64);
                        if let Some(hi) = sides.exact_upper()
                            && (hi as f64) < vub_val
                        {
                            activity += (coeff as f64) * (hi as f64);
                        } else {
                            max_abs =
                                max_abs.max(coeff.saturating_mul(vub.factor).saturating_abs());
                            activity += (coeff as f64) * vub_val;
                        }
                    } else if coeff > 0
                        && let Some((vlb, _, _)) = pick_vlb_for_elimination(env, col, base_val)
                    {
                        let y_val = env
                            .relaxation
                            .point
                            .get(vlb.binary.slot())
                            .copied()
                            .unwrap_or(0.0);
                        let vlb_val = (vlb.factor as f64) * y_val + (vlb.offset as f64);
                        if let Some(lo) = sides.exact_lower()
                            && (lo as f64) > vlb_val
                        {
                            activity += (coeff as f64) * (lo as f64);
                        } else {
                            max_abs =
                                max_abs.max(coeff.saturating_mul(vlb.factor).saturating_abs());
                            activity += (coeff as f64) * vlb_val;
                        }
                    } else if coeff > 0
                        && let Some(lo) = sides.exact_lower()
                    {
                        activity += (coeff as f64) * (lo as f64);
                    } else if coeff < 0
                        && let Some(hi) = sides.exact_upper()
                    {
                        activity += (coeff as f64) * (hi as f64);
                    } else {
                        eliminable = false;
                        break;
                    }
                }
            }
        }
        if !eliminable || max_abs < MIN_MAX_ABS || !activity.is_finite() {
            continue;
        }
        let slack = ((base.derivation.upper() as f64) - activity).max(0.0);
        ranked.push((slack, len, idx, base));
    }

    ranked.sort_by(|l, r| {
        l.0.total_cmp(&r.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });

    let mut cuts = Vec::new();
    for (_, len, _, base) in ranked {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        work = work.saturating_add(u64::try_from(len.div_ceil(4).max(1)).unwrap_or(1));
        if let Some(row) = PureRow::from_base(env, base)
            && let Some(cut_obj) = separate_pure_row(env, bases, &row, &mut work)
        {
            cuts.push(cut_obj);
        }
    }

    if env.is_cancelled() {
        separate::SeparationResult::cancelled(cuts, work)
    } else {
        separate::SeparationResult::completed(cuts, work)
    }
}

struct RemainderParams {
    remainder: i128,
    keep: i128,
    quotient: i128,
    k: i128,
    scale: i128,
}

fn strengthen_remainder_params(upper: i128, divisor: i128) -> Option<RemainderParams> {
    if divisor <= 1 {
        return None;
    }
    let remainder = upper.rem_euclid(divisor);
    if remainder <= 0 {
        return None;
    }
    let keep = divisor.checked_sub(remainder)?;
    if remainder.checked_mul(REMAINDER_DENOM)? < divisor
        || keep.checked_mul(REMAINDER_DENOM)? < divisor
    {
        return None;
    }
    let quotient = upper.div_euclid(divisor);
    let k = divisor.checked_sub(1)?.checked_div(remainder)?;
    if k < 2 {
        return None;
    }
    let scale = k.checked_add(1)?;
    Some(RemainderParams {
        remainder,
        keep,
        quotient,
        k,
        scale,
    })
}

fn has_valid_remainder(upper: i128, divisor: i128) -> bool {
    strengthen_remainder_params(upper, divisor).is_some()
}

struct RescueSeed {
    row: PureRow,
    complemented_col: column::Id,
    divisor: i128,
    cut: cut::Cut,
    efficacy: f64,
}

fn rescue_single_complement(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    row: &PureRow,
    comp_cands: &[&PureIntVar],
    divisors: &[i128],
    work: &mut u64,
) -> Option<RescueSeed> {
    let base_shifted_upper = row.shifted_upper()?;
    let step_ops = row.step_ops();
    for &cand in comp_cands {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        let Some(flipped_upper) = PureRow::shifted_upper_complemented(base_shifted_upper, cand)
        else {
            continue;
        };
        let mut flipped_row: Option<PureRow> = None;
        for &d in divisors {
            if env.is_cancelled() || *work >= env.control.budget {
                break;
            }
            *work = work.saturating_add(1);
            if !has_valid_remainder(flipped_upper, d) {
                continue;
            }
            if env.is_cancelled() || *work >= env.control.budget {
                break;
            }
            *work = work.saturating_add(step_ops);
            let flipped = match flipped_row.as_ref() {
                Some(r) => r,
                None => {
                    let Some(r) = row.complemented(cand.col) else {
                        break;
                    };
                    flipped_row.insert(r)
                }
            };
            if let Some(cand_cut) = flipped.strengthen(env, bases, d) {
                let eff = cand_cut.efficacy(env.relaxation.point);
                return Some(RescueSeed {
                    row: flipped.clone(),
                    complemented_col: cand.col,
                    divisor: d,
                    cut: cand_cut,
                    efficacy: eff,
                });
            }
        }
    }
    None
}

fn separate_pure_row(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
    row: &PureRow,
    work: &mut u64,
) -> Option<cut::Cut> {
    let min_eff = env.control.settings.strong_cg.min_efficacy.approximate();
    let divisors = prioritize_divisors(row);
    if divisors.is_empty() {
        return None;
    }
    let step_ops = row.step_ops();

    let mut best: Option<(i128, cut::Cut, f64)> = None;
    for &d in &divisors {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(step_ops);
        if let Some(cand_cut) = row.strengthen(env, bases, d) {
            let eff = cand_cut.efficacy(env.relaxation.point);
            let better = best.as_ref().is_none_or(|(best_d, _, best_eff)| {
                let ord = eff.total_cmp(best_eff);
                ord == Ordering::Greater || (ord == Ordering::Equal && d < *best_d)
            });
            if better {
                best = Some((d, cand_cut, eff));
            }
        }
    }
    if best.is_none() && (env.is_cancelled() || *work >= env.control.budget) {
        return None;
    }

    let mut comp_cands: Vec<&PureIntVar> = row
        .integers
        .iter()
        .filter(|v| v.complementable() && v.interior())
        .collect();
    comp_cands.sort_by(|l, r| {
        let share = |v: &&PureIntVar| v.range().map_or(0.0, |rng| v.distance() / rng);
        share(r)
            .total_cmp(&share(l))
            .then_with(|| l.col.cmp(&r.col))
    });

    let (best_divisor, mut best_cut, mut best_eff, mut current, rescue_col) = match best {
        Some((d, cut_obj, eff)) => (d, cut_obj, eff, row.clone(), None),
        None => {
            let seed = rescue_single_complement(env, bases, row, &comp_cands, &divisors, work)?;
            (
                seed.divisor,
                seed.cut,
                seed.efficacy,
                seed.row,
                Some(seed.complemented_col),
            )
        }
    };

    for cand in comp_cands {
        if rescue_col == Some(cand.col) {
            continue;
        }
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(step_ops);
        if let Some(flipped) = current.complemented(cand.col)
            && let Some(cand_cut) = flipped.strengthen(env, bases, best_divisor)
        {
            let cand_eff = cand_cut.efficacy(env.relaxation.point);
            if cand_eff > best_eff {
                current = flipped;
                best_cut = cand_cut;
                best_eff = cand_eff;
            }
        }
    }

    (best_eff.cmp_opt(min_eff) == Ordering::Greater).then_some(best_cut)
}

fn prioritize_divisors(row: &PureRow) -> Vec<i128> {
    let mut raw: Vec<i128> = row
        .integers
        .iter()
        .filter(|v| v.interior())
        .map(|v| v.coeff.abs())
        .filter(|&a| a > 1)
        .collect();
    raw.sort_unstable_by(|l, r| r.cmp(l));
    raw.dedup();
    if raw.is_empty() {
        return Vec::new();
    }

    // Order base divisors via breadth-first binary subdivision so extremes and quantiles
    // appear first under tight DetClock budgets without truncating any candidate.
    let mut ordered_raw = Vec::with_capacity(raw.len());
    if let Some(&first) = raw.first() {
        ordered_raw.push(first);
    }
    if raw.len() > 1 {
        if let Some(&last) = raw.last() {
            ordered_raw.push(last);
        }
        let mut queue = VecDeque::new();
        queue.push_back((0_usize, raw.len() - 1));
        while let Some((lo, hi)) = queue.pop_front() {
            let mid = lo + (hi - lo) / 2;
            if mid > lo && mid < hi {
                if let Some(&val) = raw.get(mid) {
                    ordered_raw.push(val);
                }
                queue.push_back((lo, mid));
                queue.push_back((mid, hi));
            }
        }
    }

    let mut expanded = Vec::with_capacity(ordered_raw.len().saturating_mul(4));
    let mut seen: BTreeSet<i128> = BTreeSet::new();
    for mult in [1_i128, 2, 4, 8] {
        for &d in &ordered_raw {
            if let Some(m) = d.checked_mul(mult)
                && seen.insert(m)
            {
                expanded.push(m);
            }
        }
    }
    expanded
}

trait CmpFloatExt {
    fn cmp_opt(self, threshold: f64) -> Ordering;
}

impl CmpFloatExt for f64 {
    fn cmp_opt(self, threshold: f64) -> Ordering {
        if !self.is_finite() {
            Ordering::Less
        } else {
            self.total_cmp(&threshold)
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::{node as space_node, validity};
    use milp_model::kernel::cut_proof as cp;
    use milp_model::kernel::structure;

    use crate::cuts::{exact, separate, strong_cg};

    #[test]
    fn strong_cg_eliminates_continuous_vub_and_separates_valid_cut() {
        // Row: 6*z0 + 6*z1 - x <= 7, VUB: x <= 3*y + 0, y binary, z0,z1 in [0, 3] integer.
        // Eliminating x <= 3*y yields 6*z0 + 6*z1 - 3*y <= 7, strong-CG /3 -> 2*z0 + 2*z1 - y <= 2.
        let mut pb = builder::Builder::new();
        let z0 = pb.add_integer(0, 3).unwrap();
        let z1 = pb.add_integer(0, 3).unwrap();
        let y = pb.add_binary().unwrap();
        let x = pb.add_continuous(0, 3).unwrap();
        pb.add_linear_domain(
            vec![(x, 1), (y, -3)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        pb.add_linear_domain(
            vec![(z0, 6), (z1, 6), (x, -1)],
            domain::Range::AtMost(7),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(z0, -6), (z1, -6), (x, 1), (y, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();

        let mut stores = structure::Structure::new();
        stores.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y,
            factor: 3,
            offset: 0,
            validity: prob.validity(),
        });

        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [7.0_f64 / 6.0, 0.0, 0.0, 0.0];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        );
        let res = strong_cg::separate(&env, &bases);
        assert!(
            !res.cuts.is_empty(),
            "expected strong-CG cut after continuous VUB elimination"
        );

        let mut feasible = Vec::new();
        for vz0 in 0_i128..=3 {
            for vz1 in 0_i128..=3 {
                for vy in 0_i128..=1 {
                    for vx in [0_i128, 3 * vy] {
                        if 6 * vz0 + 6 * vz1 - vx <= 7 {
                            feasible.push(vec![vz0, vz1, vy, vx]);
                        }
                    }
                }
            }
        }
        for c in &res.cuts {
            for pt in &feasible {
                assert!(c.satisfies_exact(pt), "cut violated feasible point {pt:?}");
            }
            let comb = c.proof().as_combined().expect("combined proof");
            assert_eq!(
                comb.rows.len(),
                2,
                "expected both base row and VUB row in StrongCG proof: {:?}",
                comb.rows
            );
        }
    }

    #[test]
    fn strong_cg_joins_node_validity_and_records_local_binary_vub_premises() {
        let mut pb = builder::Builder::new();
        let z0 = pb.add_integer(0, 3).unwrap();
        let z1 = pb.add_integer(0, 3).unwrap();
        let y = pb.add_integer(0, 5).unwrap();
        let x = pb.add_continuous(0, 3).unwrap();
        let r0 = pb
            .add_linear_domain(
                vec![(x, 1), (y, -3)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let r1 = pb
            .add_linear_domain(
                vec![(z0, 6), (z1, 6), (x, -1)],
                domain::Range::AtMost(7),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(z0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let mut stores = structure::Structure::new();
        stores.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y,
            factor: 3,
            offset: 0,
            validity: prob.validity(),
        });

        let int3_sides = exact::BoundSides::new(
            domain::Bounds::new(0, 3).unwrap(),
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let y_local_sides = exact::BoundSides::new(
            domain::Bounds::new(0, 1).unwrap(),
            exact::SideAuthority::Exact,
            exact::SideAuthority::Exact,
        );
        let col_sides = vec![int3_sides, int3_sides, y_local_sides, int3_sides];
        let r0_sides = exact::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 0).unwrap(),
            exact::SideAuthority::Steering,
            exact::SideAuthority::Exact,
        );
        let r1_sides = exact::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 7).unwrap(),
            exact::SideAuthority::Steering,
            exact::SideAuthority::Exact,
        );
        let row_sides = vec![r0_sides, r1_sides];
        let point = [1.25_f64, 0.0_f64, 0.0_f64, 0.0_f64];

        let node_scope = validity::Validity::below(space_node::NodeId::new(0, 9));
        let root_lin = space_node::Lineage::root(space_node::NodeId::new(0, 0));
        let lin = space_node::Lineage::below(&root_lin, space_node::NodeId::new(0, 9));
        let mut scope = separate::SeparationScope::root(node_scope, lvl);
        scope.lineage = Some(&lin);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let r1_only: Vec<_> = bases
            .into_iter()
            .filter(|b| {
                b.rows.iter().any(|(p, _)| {
                    matches!(p, cp::RowPremise::Problem { constraint: cid, .. } if *cid == r1)
                })
            })
            .collect();
        let res = strong_cg::separate(&env, &r1_only);
        assert!(!res.cuts.is_empty());
        for c in &res.cuts {
            assert_eq!(c.proof().validity(), node_scope);
            let comb = c.proof().as_combined().expect("combined proof");
            assert!(
                comb.rows.iter().any(|(p, _)| {
                    matches!(p, cp::RowPremise::Problem { constraint: cid, .. } if *cid == r0)
                }),
                "StrongCG must attach VUB row r0: {:?}",
                comb.rows
            );
            assert!(
                comb.columns.iter().any(|(p, _)| {
                    p.column == y && p.side == domain::Side::Upper && p.value == 1
                }),
                "StrongCG must attach local binary Upper(1) premise on y: {:?}",
                comb.columns
            );
        }
    }

    #[test]
    fn strong_cg_quantile_samples_divisors_across_full_spectrum() {
        let mut pb = builder::Builder::new();
        let mut cols = Vec::new();
        for _ in 0..12 {
            cols.push(pb.add_integer(0, 10).unwrap());
        }
        let terms: Vec<_> = cols
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i + 1) * 3).unwrap()))
            .collect();
        pb.add_linear_domain(
            terms,
            domain::Range::AtMost(4),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let first_col = *cols.first().unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(first_col, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let stores = structure::Structure::new();
        let col_sides = vec![
            exact::BoundSides::new(
                domain::Bounds::new(0, 10).unwrap(),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
            12
        ];
        let row_sides = vec![exact::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 4).unwrap(),
            exact::SideAuthority::Steering,
            exact::SideAuthority::Exact,
        )];
        let mut point = vec![0.01_f64; 12];
        if let Some(first) = point.first_mut() {
            *first = 1.25;
        }
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        );
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let pure = super::PureRow::from_base(&env, bases.first().unwrap()).unwrap();
        let prioritized = super::prioritize_divisors(&pure);
        assert!(prioritized.contains(&3) && prioritized.contains(&36));
        assert!(prioritized.len() >= 12);
        let res = strong_cg::separate(&env, &bases);
        assert!(
            res.cuts.iter().any(|c| c.efficacy(&point) > 0.03),
            "prioritized strong-CG must separate cut across full divisor spectrum: {:?}",
            res.cuts
        );
    }

    #[test]
    fn strong_cg_retains_more_than_25_divisors_and_honors_policy_dynamism() {
        let mut pb = builder::Builder::new();
        let n_vars = 30_usize;
        let mut cols = Vec::with_capacity(n_vars);
        for _ in 0..n_vars {
            cols.push(pb.add_integer(0, 10).unwrap());
        }
        let terms: Vec<_> = cols
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i + 1) * 3).unwrap()))
            .collect();
        pb.add_linear_domain(
            terms,
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let first_col = *cols.first().unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(first_col, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let stores = structure::Structure::new();
        let col_sides = vec![
            exact::BoundSides::new(
                domain::Bounds::new(0, 10).unwrap(),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
            n_vars
        ];
        let row_sides = vec![exact::BoundSides::new(
            domain::Bounds::new(-domain::BOUND_LIMIT, 5).unwrap(),
            exact::SideAuthority::Steering,
            exact::SideAuthority::Exact,
        )];
        let point = vec![0.25_f64; n_vars];
        let mut cfg = crate::cuts::settings::CutSettings::default();
        cfg.strong_cg.max_dynamism = 2_000_000;
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_control(separate::PassControl::new(cfg, 10_000, None));
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let pure = super::PureRow::from_base(&env, bases.first().unwrap()).unwrap();
        let prioritized = super::prioritize_divisors(&pure);
        for i in 0..n_vars {
            let expected = i128::try_from((i + 1) * 3).unwrap();
            assert!(
                prioritized.contains(&expected),
                "missing divisor {expected} without count cliff"
            );
        }

        // Verify policy max_dynamism > 1_000_000 is honored (not silently clamped).
        let mut pb_dyn = builder::Builder::new();
        let z0 = pb_dyn.add_integer(0, 10).unwrap();
        let z1 = pb_dyn.add_integer(0, 10).unwrap();
        pb_dyn
            .add_linear_domain(
                vec![(z0, 3_000_000), (z1, 5)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl_dyn = pb_dyn
            .add_level(
                objective::Sense::Minimize,
                [(z0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob_dyn = pb_dyn.build().unwrap();
        let col_sides_dyn = exact::read_col_bound_sides(&prob_dyn);
        let row_sides_dyn = exact::read_row_bound_sides(&prob_dyn);
        let bases_dyn =
            separate::collect_base_inequalities(&prob_dyn, &row_sides_dyn, prob_dyn.validity());
        let pt_dyn = vec![0.0_f64, 0.6_f64];
        let mut cfg_capped = crate::cuts::settings::CutSettings::default();
        cfg_capped.strong_cg.min_efficacy = milp_core::problem::value::Value::ZERO;
        cfg_capped.strong_cg.max_dynamism = 1_000_000;
        let env_capped = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob_dyn, &stores),
            separate::RelaxationState::new(&col_sides_dyn, &row_sides_dyn, &pt_dyn),
            separate::SeparationScope::root(prob_dyn.validity(), lvl_dyn),
        )
        .with_control(separate::PassControl::new(cfg_capped, 10_000, None));
        assert!(strong_cg::separate(&env_capped, &bases_dyn).cuts.is_empty());

        let mut cfg_dyn = cfg_capped;
        cfg_dyn.strong_cg.max_dynamism = 2_000_000;
        let env_dyn = env_capped.with_control(separate::PassControl::new(cfg_dyn, 10_000, None));
        let res_dyn = strong_cg::separate(&env_dyn, &bases_dyn);
        assert!(
            !res_dyn.cuts.is_empty(),
            "strong_cg.max_dynamism = 2_000_000 must not be clamped to 1_000_000"
        );
    }

    #[test]
    fn strong_cg_complement_rescue_recovers_cut_across_dimension_ladder() {
        let stores = structure::Structure::new();
        for n_z in 1_usize..=4 {
            let mut pb = builder::Builder::new();
            let mut zs = Vec::with_capacity(n_z);
            for _ in 0..n_z {
                zs.push(pb.add_integer(0, 2).unwrap());
            }
            let w = pb.add_binary().unwrap();
            let mut terms: Vec<_> = zs.iter().map(|&z| (z, 3_i64)).collect();
            terms.push((w, 7));
            pb.add_linear_domain(
                terms,
                domain::Range::AtMost(7),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            let first_z = *zs.first().unwrap();
            let lvl = pb
                .add_level(
                    objective::Sense::Minimize,
                    [(first_z, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob = pb.build().unwrap();
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());

            let z_val = 0.91_f64 / (n_z as f64);
            let mut point = vec![z_val; n_z];
            point.push(0.61_f64);

            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &stores),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), lvl),
            );
            let pure = super::PureRow::from_base(&env, bases.first().unwrap()).unwrap();
            let uncomp_upper = pure.shifted_upper().unwrap();
            assert_eq!(uncomp_upper, 0);
            for d in super::prioritize_divisors(&pure) {
                assert!(!super::has_valid_remainder(uncomp_upper, d));
                assert!(pure.strengthen(&env, &bases, d).is_none());
            }

            let res = strong_cg::separate(&env, &bases);
            assert!(
                !res.cuts.is_empty(),
                "complement rescue must recover cut for n_z={n_z}"
            );
            for c in &res.cuts {
                assert!(c.efficacy(&point) > 0.01);
                let comb = c.proof().as_combined().expect("combined proof");
                assert!(
                    comb.columns.iter().any(|(p, _)| {
                        p.column == w && p.side == domain::Side::Lower && p.value == 0
                    }),
                    "expected complemented Lower(0) premise on w: {:?}",
                    comb.columns
                );
                // Verify exact validity over integer grid in [0..=2]^n_z x {0, 1}.
                let total_z_states = 3_usize.pow(u32::try_from(n_z).unwrap());
                for mask in 0..total_z_states {
                    let mut rem = mask;
                    let mut z_sum = 0_i128;
                    let mut pt = Vec::with_capacity(n_z + 1);
                    for _ in 0..n_z {
                        let v = i128::try_from(rem % 3).unwrap();
                        rem /= 3;
                        z_sum += v;
                        pt.push(v);
                    }
                    for vw in [0_i128, 1] {
                        if 3 * z_sum + 7 * vw <= 7 {
                            let mut full = pt.clone();
                            full.push(vw);
                            assert!(c.satisfies_exact(&full), "cut violated feasible {full:?}");
                        }
                    }
                }
            }

            // Tight DetClock budget stops rescue cleanly without exceeding budget + step_ops.
            let tight_env = env.with_control(separate::PassControl::new(
                crate::cuts::settings::CutSettings::default(),
                1,
                None,
            ));
            let tight_res = strong_cg::separate(&tight_env, &bases);
            assert!(tight_res.cuts.is_empty());
        }
    }
}
