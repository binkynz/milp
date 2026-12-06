//! Strong Chvátal-Gomory cuts with exact Letchford-Lodi superadditive strengthening.
//!
//! # References
//!
//! - Adam N. Letchford, Andrea Lodi (2002). Strengthening Chvátal-Gomory cuts and Gomory
//!   fractional cuts. Operations Research Letters 30(2):74-82.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::column as model_col;
use milp_core::space::validity;
use milp_lp::structure;

use crate::{cut, exact, separate};

const MAX_DIVISORS: usize = 8;
const MAX_COMPLEMENTS: usize = 8;
const MIN_EFFICACY: f64 = 1e-2;
const MAX_DYNAMISM: u128 = 1_000_000;
const FRAC_WINDOW_DENOM: i128 = 20;
const SELECTIVE_MIN_MAX_ABS: i128 = 3;

#[derive(Clone, Copy, Debug)]
struct PureIntVar {
    col: model_col::Id,
    lower: Option<i64>,
    upper: Option<i64>,
    coeff: i128,
    shift: separate::Shift,
    val: f64,
}

impl PureIntVar {
    fn new(
        col: model_col::Id,
        lower: Option<i64>,
        upper: Option<i64>,
        coeff: i128,
        val: f64,
    ) -> Option<Self> {
        let shift = match (lower, upper) {
            (Some(lo), Some(hi)) => separate::Shift::nearer(lo, hi, val),
            (Some(lo), None) => separate::Shift::Lower(lo),
            (None, Some(hi)) => separate::Shift::Upper(hi),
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
            (Some(lo), Some(hi)) => self.val > (lo as f64) + 1e-6 && self.val < (hi as f64) - 1e-6,
            (Some(lo), None) => self.val > (lo as f64) + 1e-6,
            (None, Some(hi)) => self.val < (hi as f64) - 1e-6,
            (None, None) => false,
        }
    }

    fn complementable(&self) -> bool {
        self.lower.is_some() && self.upper.is_some()
    }

    fn distance(&self) -> f64 {
        match self.shift {
            separate::Shift::Lower(lo) => (self.val - (lo as f64)).max(0.0),
            separate::Shift::Upper(hi) => ((hi as f64) - self.val).max(0.0),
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
            separate::Shift::Lower(_) => separate::Shift::Upper(self.upper?),
            separate::Shift::Upper(_) => separate::Shift::Lower(self.lower?),
        };
        Some(Self { shift, ..self })
    }
}

#[derive(Clone, Debug)]
struct PureRow {
    integers: Vec<PureIntVar>,
    upper: i128,
    bound_premises: Vec<(cut::ColumnPremise, i128)>,
    validity: validity::Validity,
}

impl PureRow {
    fn from_base(
        env: &separate::SeparationEnv<'_>,
        base: &separate::BaseInequality,
    ) -> Option<Self> {
        let mut integers: BTreeMap<model_col::Id, i128> = BTreeMap::new();
        let mut upper = base.derivation.upper();
        let mut bound_premises = Vec::new();
        let mut validity = base.validity;

        for (col, coeff) in base.derivation.terms() {
            let info = env.model.problem.columns().get(col)?;
            let sides = env.relaxation.col_sides.get(col.slot())?;
            match info.integrality() {
                model_col::Integrality::Integer => {
                    let entry = integers.entry(col).or_insert(0);
                    *entry = entry.checked_add(coeff)?;
                }
                model_col::Integrality::Continuous => {
                    if coeff < 0
                        && let Some(vub) =
                            env.model
                                .structure
                                .vubs
                                .of(col, env.scope.level, env.scope.lineage)
                        && structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage)
                        && separate::is_binary_column(
                            env.model.problem,
                            env.relaxation.col_sides,
                            vub.binary,
                        )
                        && vub.factor > 0
                    {
                        validity =
                            separate::join_validity(validity, vub.validity, env.scope.lineage)?;
                        let entry = integers.entry(vub.binary).or_insert(0);
                        *entry = entry.checked_add(coeff.checked_mul(vub.factor)?)?;
                        upper = upper.checked_sub(coeff.checked_mul(vub.offset)?)?;
                        continue;
                    }
                    if coeff > 0
                        && let Some(lo) = sides.exact_lower()
                    {
                        let c = coeff.checked_mul(i128::from(lo))?;
                        upper = upper.checked_sub(c)?;
                        bound_premises
                            .push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
                    } else if coeff < 0
                        && let Some(hi) = sides.exact_upper()
                    {
                        let c = coeff.checked_mul(i128::from(hi))?;
                        upper = upper.checked_sub(c)?;
                        bound_premises.push((
                            cut::ColumnPremise::new(col, domain::Side::Upper, hi),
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
            bound_premises,
            validity,
        })
    }

    fn complemented(&self, target: model_col::Id) -> Option<Self> {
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
            bound_premises: self.bound_premises.clone(),
            validity: self.validity,
        })
    }

    fn strengthen(
        &self,
        env: &separate::SeparationEnv<'_>,
        base: &separate::BaseInequality,
        divisor: i128,
    ) -> Option<cut::Cut> {
        if divisor <= 1 {
            return None;
        }
        let mut shifted = Vec::with_capacity(self.integers.len());
        let mut upper = self.upper;
        for v in &self.integers {
            let (s_coeff, constant) = v.shift.apply(v.coeff)?;
            upper = upper.checked_sub(constant)?;
            shifted.push((v, s_coeff));
        }

        let remainder = upper.rem_euclid(divisor);
        if remainder <= 0 {
            return None;
        }
        let keep = divisor.checked_sub(remainder)?;
        if remainder.checked_mul(FRAC_WINDOW_DENOM)? < divisor
            || keep.checked_mul(FRAC_WINDOW_DENOM)? < divisor
        {
            return None;
        }
        let quotient = upper.div_euclid(divisor);
        let k = divisor.checked_sub(1)?.checked_div(remainder)?;
        if k < 2 {
            return None;
        }
        let scale = k.checked_add(1)?;

        let mut restored_terms = Vec::with_capacity(shifted.len());
        let mut final_upper = quotient.checked_mul(scale)?;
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
            let cj = qj.checked_mul(scale)?.checked_add(pj)?;
            let (coeff_x, constant) = v.shift.restore(cj)?;
            final_upper = final_upper.checked_sub(constant)?;
            if coeff_x != 0 {
                restored_terms.push((v.col, coeff_x));
            }
            if cj != 0 {
                col_premises.push((v.shift.premise(v.col), cj.abs()));
            }
        }

        let deriv = exact::Derivation::new(restored_terms, final_upper)?;
        let proof = cut::CutProof::combined(
            self.validity,
            cut::CombinedProof::new(
                base.rows.clone(),
                col_premises,
                divisor,
                cut::RoundMode::IntegerRounded,
            ),
        );
        let cut = deriv.into_cut(
            cut::SeparatorSlot::StrongCg,
            env.model.problem,
            env.relaxation.col_sides,
            proof,
        )?;
        let dyn_ok = cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM);
        let eff = cut.efficacy(env.relaxation.point);

        (dyn_ok && eff.is_finite() && eff > MIN_EFFICACY).then_some(cut)
    }
}

/// Separates strong Chvátal-Gomory cuts over pure-integer (or VUB-eliminated) bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    let mut work = 0_u64;
    let mut ranked: Vec<(f64, usize, usize, &separate::BaseInequality)> = Vec::new();

    for (idx, base) in bases.iter().enumerate() {
        let len = base.derivation.len();
        if len == 0 {
            continue;
        }
        let mut pure = true;
        let mut max_abs = 0_i128;
        let mut activity = 0.0_f64;
        for (col, coeff) in base.derivation.terms() {
            if env
                .model
                .problem
                .columns()
                .get(col)
                .is_none_or(|c| c.integrality() != model_col::Integrality::Integer)
            {
                pure = false;
                break;
            }
            max_abs = max_abs.max(coeff.saturating_abs());
            activity +=
                (coeff as f64) * env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        }
        if !pure || max_abs < SELECTIVE_MIN_MAX_ABS || !activity.is_finite() {
            continue;
        }
        work = work.saturating_add(u64::try_from(len).unwrap_or(0));
        let slack = ((base.derivation.upper() as f64) - activity).max(0.0);
        ranked.push((slack, len, idx, base));
    }

    ranked.sort_by(|l, r| {
        l.0.total_cmp(&r.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });

    let mut cuts = Vec::new();
    for (processed, (_, len, _, base)) in ranked.into_iter().enumerate() {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if processed > 0 && work >= env.control.budget {
            break;
        }
        if let Some(row) = PureRow::from_base(env, base)
            && let Some(cut) = separate_pure_row(env, base, &row)
        {
            work = work.saturating_add(u64::try_from(len).unwrap_or(0).saturating_mul(48));
            cuts.push(cut);
        } else {
            work = work.saturating_add(u64::try_from(len).unwrap_or(0));
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn separate_pure_row(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    row: &PureRow,
) -> Option<cut::Cut> {
    let mut divisors: Vec<i128> = row
        .integers
        .iter()
        .filter(|v| v.interior())
        .map(|v| v.coeff.abs())
        .filter(|&a| a > 1)
        .collect();
    divisors.sort_unstable_by(|l, r| r.cmp(l));
    divisors.dedup();

    let (best_divisor, mut best_cut) = divisors
        .into_iter()
        .take(MAX_DIVISORS)
        .flat_map(|d| {
            [1_i128, 2, 4, 8]
                .into_iter()
                .filter_map(move |m| d.checked_mul(m))
        })
        .filter_map(|d| Some((d, row.strengthen(env, base, d)?)))
        .max_by(|l, r| {
            l.1.efficacy(env.relaxation.point)
                .total_cmp(&r.1.efficacy(env.relaxation.point))
                .then_with(|| r.0.cmp(&l.0))
        })?;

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

    let mut current = row.clone();
    for cand in comp_cands.into_iter().take(MAX_COMPLEMENTS) {
        if let Some(flipped) = current.complemented(cand.col)
            && let Some(cand_cut) = flipped.strengthen(env, base, best_divisor)
            && cand_cut.efficacy(env.relaxation.point) > best_cut.efficacy(env.relaxation.point)
        {
            current = flipped;
            best_cut = cand_cut;
        }
    }

    (best_cut
        .efficacy(env.relaxation.point)
        .cmp_opt(MIN_EFFICACY)
        == Ordering::Greater)
        .then_some(best_cut)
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
