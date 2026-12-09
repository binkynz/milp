//! Strong Chvátal-Gomory cuts with exact Letchford-Lodi superadditive strengthening and
//! continuous variable-upper-bound elimination.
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

const INTERIOR_TOL: f64 = 1e-6;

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
            (Some(lo), Some(hi)) => {
                self.val > (lo as f64) + INTERIOR_TOL && self.val < (hi as f64) - INTERIOR_TOL
            }
            (Some(lo), None) => self.val > (lo as f64) + INTERIOR_TOL,
            (None, Some(hi)) => self.val < (hi as f64) - INTERIOR_TOL,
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
    row_premises: Vec<(cut::RowPremise, i128)>,
    bound_premises: Vec<(cut::ColumnPremise, i128)>,
    validity: validity::Validity,
}

impl PureRow {
    fn from_base(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        base: &separate::BaseInequality,
    ) -> Option<Self> {
        let mut integers: BTreeMap<model_col::Id, i128> = BTreeMap::new();
        let mut upper = base.derivation.upper();
        let mut row_premises = base.rows.clone();
        let mut bound_premises = Vec::new();
        let mut validity =
            separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;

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
                        && vub.factor != 0
                        && let Some(joined) =
                            separate::join_validity(validity, vub.validity, env.scope.lineage)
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
                            let mut next_val = joined;
                            let abs_coeff = coeff.abs();
                            if let Some((vub_rows, row_val)) =
                                separate::find_vub_row_premise(env, bases, *vub)
                            {
                                next_val =
                                    separate::join_validity(next_val, row_val, env.scope.lineage)?;
                                for (rp, w) in vub_rows {
                                    row_premises.push((rp, abs_coeff.checked_mul(w)?));
                                }
                            }
                            if !separate::is_global_binary_column(env.model.problem, vub.binary) {
                                let bin_weight = abs_coeff.checked_mul(vub.factor.abs())?;
                                separate::push_local_binary_premises(
                                    env.model.problem,
                                    vub.binary,
                                    false,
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
            row_premises,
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
        let cfg = env.control.settings.strong_cg;
        let frac_window_denom = i128::from(cfg.remainder_denom.get());
        let min_eff = cfg.min_efficacy.approximate();
        let base_max_dyn = u128::from(cfg.max_dynamism.get());
        let is_derived = self
            .row_premises
            .iter()
            .any(|(rp, _)| matches!(rp, cut::RowPremise::Cut { .. }));
        let max_dyn = if is_derived {
            (base_max_dyn / 10).max(1_000)
        } else {
            base_max_dyn
        };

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
        if remainder.checked_mul(frac_window_denom)? < divisor
            || keep.checked_mul(frac_window_denom)? < divisor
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
            let (shift_side, shift_val) = match v.shift {
                separate::Shift::Lower(lo) => (domain::Side::Lower, lo),
                separate::Shift::Upper(hi) => (domain::Side::Upper, hi),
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
        let proof = cut::CutProof::combined(
            self.validity,
            cut::CombinedProof::new(
                self.row_premises.clone(),
                col_premises,
                divisor,
                cut::RoundMode::IntegerRounded,
            ),
        );
        let cut = separate::finalize_cut_with_fallback(
            &deriv,
            cut::SeparatorSlot::StrongCg,
            env,
            bases,
            proof,
        )?;
        let dyn_ok = cut.dynamism().is_some_and(|d| d <= max_dyn);
        let eff = cut.efficacy(env.relaxation.point);

        (dyn_ok && eff.is_finite() && eff > min_eff).then_some(cut)
    }
}

/// Separates strong Chvátal-Gomory cuts over pure-integer (or VUB/bound-eliminated) bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    let min_max_abs = i128::from(env.control.settings.strong_cg.min_max_abs.get());
    let mut work = 0_u64;
    let mut ranked: Vec<(f64, usize, usize, &separate::BaseInequality)> = Vec::new();

    for (idx, base) in bases.iter().enumerate() {
        let len = base.derivation.len();
        if len == 0 {
            continue;
        }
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
                model_col::Integrality::Integer => {
                    max_abs = max_abs.max(coeff.saturating_abs());
                    activity += (coeff as f64) * x_val;
                }
                model_col::Integrality::Continuous => {
                    let Some(sides) = env.relaxation.col_sides.get(col.slot()) else {
                        eliminable = false;
                        break;
                    };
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
                        && vub.factor != 0
                        && separate::join_validity(
                            base.validity,
                            env.scope.validity,
                            env.scope.lineage,
                        )
                        .and_then(|s| separate::join_validity(s, vub.validity, env.scope.lineage))
                        .is_some()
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
        if !eliminable || max_abs < min_max_abs || !activity.is_finite() {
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
        if let Some(row) = PureRow::from_base(env, bases, base)
            && let Some(cut) = separate_pure_row(env, bases, &row)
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
    bases: &[separate::BaseInequality],
    row: &PureRow,
) -> Option<cut::Cut> {
    let cfg = env.control.settings.strong_cg;
    let max_divisors = cfg.max_divisors.as_usize();
    let max_complements = cfg.max_complements.as_usize();
    let min_eff = cfg.min_efficacy.approximate();

    let divisors = sample_quantile_divisors(row, max_divisors);

    let (best_divisor, mut best_cut) = divisors
        .into_iter()
        .filter_map(|d| Some((d, row.strengthen(env, bases, d)?)))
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
    for cand in comp_cands.into_iter().take(max_complements) {
        if let Some(flipped) = current.complemented(cand.col)
            && let Some(cand_cut) = flipped.strengthen(env, bases, best_divisor)
            && cand_cut.efficacy(env.relaxation.point) > best_cut.efficacy(env.relaxation.point)
        {
            current = flipped;
            best_cut = cand_cut;
        }
    }

    (best_cut.efficacy(env.relaxation.point).cmp_opt(min_eff) == Ordering::Greater)
        .then_some(best_cut)
}

fn sample_quantile_divisors(row: &PureRow, max_divisors: usize) -> Vec<i128> {
    if max_divisors == 0 {
        return Vec::new();
    }
    let mut raw: Vec<i128> = row
        .integers
        .iter()
        .filter(|v| v.interior())
        .map(|v| v.coeff.abs())
        .filter(|&a| a > 1)
        .collect();
    raw.sort_unstable_by(|l, r| r.cmp(l));
    raw.dedup();

    let sampled: Vec<i128> = if raw.len() > max_divisors {
        if max_divisors == 1 {
            raw.into_iter().take(1).collect()
        } else {
            let n = raw.len();
            let mut out = Vec::with_capacity(max_divisors);
            for i in 0..max_divisors {
                let idx = (i * (n - 1)) / (max_divisors - 1);
                if let Some(&val) = raw.get(idx) {
                    out.push(val);
                }
            }
            out.dedup();
            out
        }
    } else {
        raw
    };

    let mut expanded = Vec::with_capacity(sampled.len().saturating_mul(4));
    for d in sampled {
        for mult in [1_i128, 2, 4, 8] {
            if let Some(m) = d.checked_mul(mult) {
                expanded.push(m);
            }
        }
    }
    expanded.sort_unstable_by(|l, r| r.cmp(l));
    expanded.dedup();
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
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::structure::tables;
    use milp_lp::{node, solver, structure};

    use crate::{exact, separate};

    #[test]
    fn strong_cg_eliminates_continuous_vub_and_separates_valid_cut() {
        // Row: 6*z0 + 6*z1 - x <= 7, VUB: x <= 3*y + 0, y binary, z0,z1 in [0, 3] integer.
        // Eliminating x <= 3*y yields 6*z0 + 6*z1 - 3*y <= 7, strong-CG /3 -> 2*z0 + 2*z1 - y <= 2.
        let mut pb = builder::Builder::new();
        let z0 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let z1 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let x = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Continuous).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x, 1), (y, -3)],
            0,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(z0, 6), (z1, 6), (x, -1)],
            7,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        let obj = pb
            .objective(vec![(z0, -6), (z1, -6), (x, 1), (y, 1)])
            .unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(pb.build());
        let mut lp = node::NodeLp::new(Arc::clone(&prob), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let _ = lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();

        let mut stores = structure::Structure::new();
        stores
            .vubs
            .insert(tables::VubEntry::new(x, y, 3, 0, prob.validity()));

        let col_sides = exact::read_col_bound_sides(&lp);
        let row_sides = exact::read_row_bound_sides(&lp);
        let point = lp.iterate().unwrap().col_values();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), level::Id::new(0)),
        );
        let res = separate::strong_cg::separate(&env, &bases);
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
        let z0 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let z1 = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = pb
            .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
            .unwrap();
        let x = pb
            .add_column(column::Column::bounded(0, 3, column::Integrality::Continuous).unwrap())
            .unwrap();
        let r0 = pb
            .add_row(row::Row::at_most(
                vec![(x, 1), (y, -3)],
                0,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let r1 = pb
            .add_row(row::Row::at_most(
                vec![(z0, 6), (z1, 6), (x, -1)],
                7,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let prob = Arc::new(pb.build());
        let mut stores = structure::Structure::new();
        stores
            .vubs
            .insert(tables::VubEntry::new(x, y, 3, 0, prob.validity()));

        let int3_sides = milp_lp::node::view::BoundSides::new(
            milp_core::domain::Bounds::new(0, 3).unwrap(),
            milp_lp::node::view::SideAuthority::Exact,
            milp_lp::node::view::SideAuthority::Exact,
        );
        let y_local_sides = milp_lp::node::view::BoundSides::new(
            milp_core::domain::Bounds::new(0, 1).unwrap(),
            milp_lp::node::view::SideAuthority::Exact,
            milp_lp::node::view::SideAuthority::Exact,
        );
        let col_sides = vec![int3_sides, int3_sides, y_local_sides, int3_sides];
        let r0_sides = milp_lp::node::view::BoundSides::new(
            milp_core::domain::Bounds::new(-milp_core::domain::BOUND_LIMIT, 0).unwrap(),
            milp_lp::node::view::SideAuthority::Steering,
            milp_lp::node::view::SideAuthority::Exact,
        );
        let r1_sides = milp_lp::node::view::BoundSides::new(
            milp_core::domain::Bounds::new(-milp_core::domain::BOUND_LIMIT, 7).unwrap(),
            milp_lp::node::view::SideAuthority::Steering,
            milp_lp::node::view::SideAuthority::Exact,
        );
        let row_sides = vec![r0_sides, r1_sides];
        // Point violates 2*z0 + 2*z1 - y <= 2 (1.0 + 1.0 - 0 = 2? try z0=1.25, z1=0, y=0, x=0.5 -> 6*1.25 - 0.5 = 7 <= 7, 2*1.25 = 2.5 > 2).
        let point = [1.25_f64, 0.0_f64, 0.0_f64, 0.0_f64];

        let node_scope =
            milp_core::space::validity::Validity::below(milp_core::space::node::NodeId::new(0, 9));
        let root_lin =
            milp_core::space::node::Lineage::root(milp_core::space::node::NodeId::new(0, 0));
        let lin = milp_core::space::node::Lineage::below(
            &root_lin,
            milp_core::space::node::NodeId::new(0, 9),
        );
        let mut scope = separate::SeparationScope::root(node_scope, level::Id::new(0));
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
                    matches!(p, crate::cut::RowPremise::Problem { row: rid, .. } if *rid == r1)
                })
            })
            .collect();
        let res = separate::strong_cg::separate(&env, &r1_only);
        assert!(!res.cuts.is_empty());
        for c in &res.cuts {
            assert_eq!(c.proof().validity(), node_scope);
            let comb = c.proof().as_combined().expect("combined proof");
            assert!(
                comb.rows.iter().any(|(p, _)| {
                    matches!(p, crate::cut::RowPremise::Problem { row: rid, .. } if *rid == r0)
                }),
                "StrongCG must attach VUB row r0: {:?}",
                comb.rows
            );
            assert!(
                comb.columns.iter().any(|(p, _)| {
                    p.column == y && p.side == milp_core::domain::Side::Upper && p.value == 1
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
            cols.push(
                pb.add_column(
                    column::Column::bounded(0, 10, column::Integrality::Integer).unwrap(),
                )
                .unwrap(),
            );
        }
        // Coeffs 3, 6, 9, ..., 36 (`12` distinct magnitudes) plus rhs = 4 -> divisor 3 gives
        // x0 + 2*x1 + ... + 12*x11 <= 1.
        let terms: Vec<_> = cols
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i + 1) * 3).unwrap()))
            .collect();
        pb.add_row(row::Row::at_most(
            terms,
            4,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let first_col = *cols.first().unwrap();
        let obj = pb.objective(vec![(first_col, 1)]).unwrap();
        let lvl = pb
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let prob = Arc::new(pb.build());
        let stores = milp_lp::structure::Structure::new();
        let col_sides = vec![
            milp_lp::node::view::BoundSides::new(
                milp_core::domain::Bounds::new(0, 10).unwrap(),
                milp_lp::node::view::SideAuthority::Exact,
                milp_lp::node::view::SideAuthority::Exact,
            );
            12
        ];
        let row_sides = vec![milp_lp::node::view::BoundSides::new(
            milp_core::domain::Bounds::new(-milp_core::domain::BOUND_LIMIT, 4).unwrap(),
            milp_lp::node::view::SideAuthority::Steering,
            milp_lp::node::view::SideAuthority::Exact,
        )];
        let mut point = vec![0.01_f64; 12];
        if let Some(first) = point.first_mut() {
            *first = 1.25;
        }
        let mut cfg = crate::settings::CutSettings::default();
        cfg.strong_cg.max_divisors = crate::settings::Count::new(4);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_settings(cfg);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let pure = super::PureRow::from_base(&env, &bases, bases.first().unwrap()).unwrap();
        let sampled = super::sample_quantile_divisors(&pure, 4);
        assert!(sampled.contains(&3) && sampled.contains(&36));
        let res = separate::strong_cg::separate(&env, &bases);
        assert!(
            res.cuts.iter().any(|c| c.efficacy(&point) > 0.03),
            "quantile strong-CG must separate cut across sampled divisors: {:?}",
            res.cuts
        );
    }
}
