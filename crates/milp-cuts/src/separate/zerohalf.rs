//! `{0, 1/2}`-Chvátal-Gomory cuts via `u64`-packed GF(2) parity elimination.
//!
//! # References
//!
//! - Alberto Caprara, Matteo Fischetti (1996). {0,1/2}-Chvátal-Gomory cuts. Mathematical
//!   Programming 74(3):221-235.
//! - Arie M. C. A. Koster, Adrian Zymolka, Manuel Kutschka (2009). Algorithms to separate
//!   {0,1/2}-Chvátal-Gomory cuts. Algorithmica 55(2):375-391.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::model::column as model_col;

use crate::{cut, exact, separate};

const MAX_SETS: usize = 64;
const MIN_EFFICACY: f64 = 1e-4;
const MIN_ELIM_BUDGET: u64 = 4_096;
const SLACK_TOL: f64 = 1e-6;
const SHIFT_DIST_TOL: f64 = 1e-6;
const ELIM_COST_ROW_DIVISOR: u64 = 32;
const MIN_ODD_DEGREE: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RhsParity {
    Even,
    Odd,
}

impl RhsParity {
    fn from_rem(rem: i128) -> Self {
        if rem == 1 { Self::Odd } else { Self::Even }
    }

    fn toggle(&mut self, other: Self) {
        if other == Self::Odd {
            *self = match *self {
                Self::Even => Self::Odd,
                Self::Odd => Self::Even,
            };
        }
    }
}

#[derive(Clone, Debug)]
struct ParityRow {
    col_words: Vec<u64>,
    base_words: Vec<u64>,
    base_count: usize,
    rhs_parity: RhsParity,
    slack: f64,
}

impl ParityRow {
    fn has_col(&self, col_slot: usize) -> bool {
        let word = col_slot / 64;
        let bit = 1_u64 << (col_slot & 63);
        self.col_words.get(word).is_some_and(|&w| (w & bit) != 0)
    }

    fn cols_empty(&self) -> bool {
        self.col_words.iter().all(|&w| w == 0)
    }

    fn xor_with(&mut self, pivot: &Self) {
        for (dst, src) in self.col_words.iter_mut().zip(pivot.col_words.iter()) {
            *dst ^= *src;
        }
        let mut count = 0_usize;
        for (dst, src) in self.base_words.iter_mut().zip(pivot.base_words.iter()) {
            *dst ^= *src;
            count = count.saturating_add(usize::try_from(dst.count_ones()).unwrap_or(0));
        }
        self.base_count = count;
        self.rhs_parity.toggle(pivot.rhs_parity);
    }

    fn extract_base_set(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.base_count);
        for (w_idx, &word_val) in self.base_words.iter().enumerate() {
            let mut w = word_val;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.push(w_idx * 64 + tz);
                w &= w - 1;
            }
        }
        out
    }
}

/// Separates `{0, 1/2}`-Chvátal-Gomory cuts over pure-integer bases using `u64`-packed GF(2) LU.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    let integer_bases: Vec<&separate::BaseInequality> = bases
        .iter()
        .filter(|base| {
            !base.derivation.is_empty()
                && base.derivation.terms().all(|(col, _)| {
                    env.model
                        .problem
                        .columns()
                        .get(col)
                        .is_some_and(|c| c.integrality() == model_col::Integrality::Integer)
                })
        })
        .collect();
    let mut work = integer_bases
        .iter()
        .map(|b| u64::try_from(b.derivation.len()).unwrap_or(0))
        .fold(0_u64, u64::saturating_add);

    let shifts = collect_shifts(env, &integer_bases);
    let mut ranked: Vec<(&separate::BaseInequality, f64)> = integer_bases
        .into_iter()
        .filter(|base| {
            base.derivation
                .terms()
                .all(|(col, coeff)| coeff.rem_euclid(2) == 0 || shifts.contains_key(&col))
        })
        .filter_map(|base| {
            let act: f64 = base
                .derivation
                .terms()
                .map(|(col, coeff)| {
                    (coeff as f64) * env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0)
                })
                .sum();
            let slack = ((base.derivation.upper() as f64) - act).max(0.0);
            (slack.is_finite() && slack < 1.0 - SLACK_TOL).then_some((base, slack))
        })
        .collect();
    ranked.sort_by(|l, r| {
        l.1.total_cmp(&r.1)
            .then_with(|| l.0.derivation.len().cmp(&r.0.derivation.len()))
    });

    let mut odd_deg: BTreeMap<model_col::Id, usize> = BTreeMap::new();
    for &(base, _) in &ranked {
        for (col, coeff) in base.derivation.terms() {
            if coeff.rem_euclid(2) == 1 {
                *odd_deg.entry(col).or_insert(0) += 1;
            }
        }
    }

    let elim_budget = if env.control.budget == u64::MAX {
        u64::MAX
    } else {
        (env.control.budget / 2).max(MIN_ELIM_BUDGET.min(env.control.budget))
    };
    let mut selected_bases: Vec<(&separate::BaseInequality, f64)> = Vec::new();
    let mut active_odd: BTreeSet<model_col::Id> = BTreeSet::new();
    for (base, slack) in ranked {
        let mut new_cols = 0_usize;
        for (col, coeff) in base.derivation.terms() {
            if coeff.rem_euclid(2) == 1
                && !active_odd.contains(&col)
                && odd_deg.get(&col).copied().unwrap_or(0) >= MIN_ODD_DEGREE
                && shifts
                    .get(&col)
                    .is_some_and(|&(_, dist)| dist > SHIFT_DIST_TOL)
            {
                new_cols = new_cols.saturating_add(1);
            }
        }
        let next_rows = u64::try_from(selected_bases.len().saturating_add(1)).unwrap_or(u64::MAX);
        let next_cols =
            u64::try_from(active_odd.len().saturating_add(new_cols)).unwrap_or(u64::MAX);
        let cost = next_rows
            .saturating_mul(next_cols)
            .saturating_mul(1_u64.saturating_add(next_rows / ELIM_COST_ROW_DIVISOR));
        if !selected_bases.is_empty() && cost > elim_budget {
            let cur_cols = u64::try_from(active_odd.len()).unwrap_or(u64::MAX);
            if next_rows
                .saturating_mul(cur_cols)
                .saturating_mul(1_u64.saturating_add(next_rows / ELIM_COST_ROW_DIVISOR))
                > elim_budget
            {
                break;
            }
            continue;
        }
        for (col, coeff) in base.derivation.terms() {
            if coeff.rem_euclid(2) == 1
                && odd_deg.get(&col).copied().unwrap_or(0) >= MIN_ODD_DEGREE
                && shifts
                    .get(&col)
                    .is_some_and(|&(_, dist)| dist > SHIFT_DIST_TOL)
            {
                active_odd.insert(col);
            }
        }
        selected_bases.push((base, slack));
    }

    let odd_cols: Vec<model_col::Id> = active_odd.into_iter().collect();
    let col_slots: BTreeMap<model_col::Id, usize> = odd_cols
        .iter()
        .enumerate()
        .map(|(idx, &col)| (col, idx))
        .collect();
    let col_words_len = odd_cols.len().div_ceil(64);
    let base_words_len = selected_bases.len().div_ceil(64);

    let mut parity_rows = Vec::new();
    let mut usable_bases = Vec::new();
    for (base, slack) in selected_bases {
        let mut excluded_dist = 0.0_f64;
        let mut col_words = vec![0_u64; col_words_len];
        let mut rhs = base.derivation.upper();
        let mut valid = true;
        for (col, coeff) in base.derivation.terms() {
            if coeff.rem_euclid(2) == 0 {
                continue;
            }
            let Some(&(shift, dist)) = shifts.get(&col) else {
                valid = false;
                break;
            };
            let Some((_, constant)) = shift.apply(coeff) else {
                valid = false;
                break;
            };
            let Some(next_rhs) = rhs.checked_sub(constant) else {
                valid = false;
                break;
            };
            rhs = next_rhs;
            if let Some(&slot) = col_slots.get(&col) {
                if let Some(word) = col_words.get_mut(slot / 64) {
                    *word |= 1_u64 << (slot & 63);
                }
            } else {
                excluded_dist += dist;
            }
        }
        if !valid || slack + excluded_dist >= 1.0 - SLACK_TOL {
            continue;
        }
        let base_idx = usable_bases.len();
        usable_bases.push(base);
        let mut base_words = vec![0_u64; base_words_len];
        if let Some(word) = base_words.get_mut(base_idx / 64) {
            *word |= 1_u64 << (base_idx & 63);
        }
        parity_rows.push(ParityRow {
            col_words,
            base_words,
            base_count: 1,
            rhs_parity: RhsParity::from_rem(rhs.rem_euclid(2)),
            slack: slack + excluded_dist,
        });
    }

    // GF(2) Gaussian elimination over active odd variables.
    let mut candidate_sets: Vec<Vec<usize>> = Vec::new();
    let mut seen_sets: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut active_rows = parity_rows;

    // Collect singletons already having empty odd-column set and odd RHS.
    for row in &active_rows {
        if row.cols_empty() && row.rhs_parity == RhsParity::Odd && row.slack < 1.0 - SLACK_TOL {
            let set = row.extract_base_set();
            if seen_sets.insert(set.clone()) {
                candidate_sets.push(set);
            }
        }
    }

    for col_slot in 0..odd_cols.len() {
        if env.is_cancelled() || work >= env.control.budget || candidate_sets.len() >= MAX_SETS {
            break;
        }
        let pivot_pos = active_rows
            .iter()
            .enumerate()
            .filter(|&(_, r)| r.has_col(col_slot))
            .min_by(|(_, l), (_, r)| {
                l.slack
                    .total_cmp(&r.slack)
                    .then_with(|| l.base_count.cmp(&r.base_count))
            })
            .map(|(idx, _)| idx);
        let Some(pivot_pos) = pivot_pos else {
            continue;
        };
        let pivot = active_rows.swap_remove(pivot_pos);
        for row in &mut active_rows {
            if env.is_cancelled() || work >= env.control.budget {
                break;
            }
            if !row.has_col(col_slot) {
                continue;
            }
            work = work.saturating_add(1);
            let new_slack = row.slack + pivot.slack;
            if new_slack >= 1.0 - SLACK_TOL {
                continue;
            }
            row.xor_with(&pivot);
            row.slack = new_slack;
            if row.cols_empty() && row.rhs_parity == RhsParity::Odd {
                let set = row.extract_base_set();
                if seen_sets.insert(set.clone()) {
                    candidate_sets.push(set);
                    if candidate_sets.len() >= MAX_SETS {
                        break;
                    }
                }
            }
        }
    }

    let mut cuts = Vec::new();
    for set in candidate_sets {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        if let Some(cut) = build_zerohalf_cut(env, bases, &usable_bases, &shifts, &set, &mut work) {
            cuts.push(cut);
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn collect_shifts(
    env: &separate::SeparationEnv<'_>,
    bases: &[&separate::BaseInequality],
) -> BTreeMap<model_col::Id, (separate::Shift, f64)> {
    let mut shifts = BTreeMap::new();
    for base in bases {
        for (col, _) in base.derivation.terms() {
            if shifts.contains_key(&col) {
                continue;
            }
            let Some(sides) = env.relaxation.col_sides.get(col.slot()) else {
                continue;
            };
            let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            let shift_opt = match (sides.exact_lower(), sides.exact_upper()) {
                (Some(lo), Some(hi)) => Some(separate::Shift::nearer(lo, hi, val)),
                (Some(lo), None) => Some(separate::Shift::Lower(lo)),
                (None, Some(hi)) => Some(separate::Shift::Upper(hi)),
                (None, None) => None,
            };
            if let Some(shift) = shift_opt {
                let dist = match shift {
                    separate::Shift::Lower(lo) => (val - (lo as f64)).max(0.0),
                    separate::Shift::Upper(hi) => ((hi as f64) - val).max(0.0),
                };
                shifts.insert(col, (shift, dist));
            }
        }
    }

    shifts
}

fn build_zerohalf_cut(
    env: &separate::SeparationEnv<'_>,
    all_bases: &[separate::BaseInequality],
    bases: &[&separate::BaseInequality],
    shifts: &BTreeMap<model_col::Id, (separate::Shift, f64)>,
    set: &[usize],
    work: &mut u64,
) -> Option<cut::Cut> {
    if set.is_empty() {
        return None;
    }
    let mut sum_terms: BTreeMap<model_col::Id, i128> = BTreeMap::new();
    let mut sum_upper = 0_i128;
    let mut row_premises = Vec::new();
    let mut joined_validity = env.scope.validity;

    for &idx in set {
        let base = bases.get(idx)?;
        joined_validity =
            separate::join_validity(joined_validity, base.validity, env.scope.lineage)?;
        *work = work.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(0));
        for (col, coeff) in base.derivation.terms() {
            let entry = sum_terms.entry(col).or_insert(0);
            *entry = entry.checked_add(coeff)?;
        }
        sum_upper = sum_upper.checked_add(base.derivation.upper())?;
        row_premises.extend(base.rows.iter().copied());
    }
    sum_terms.retain(|_, v| *v != 0);

    // Ensure every remaining odd coefficient can be absorbed via its bound shift.
    let mut col_premises = Vec::new();
    let mut final_terms = Vec::with_capacity(sum_terms.len());
    let mut final_upper = sum_upper;
    for (col, coeff) in sum_terms {
        if coeff.rem_euclid(2) == 0 {
            final_terms.push((col, coeff / 2));
            continue;
        }
        let &(shift, _) = shifts.get(&col)?;
        // Add `x~ >= 0` once to align parity before dividing by 2.
        let (adj_coeff, adj_rhs) = match shift {
            separate::Shift::Lower(lo) => coeff.checked_sub(1).zip(i128::from(lo).checked_neg())?,
            separate::Shift::Upper(hi) => coeff.checked_add(1).zip(Some(i128::from(hi)))?,
        };
        final_upper = final_upper.checked_add(adj_rhs)?;
        col_premises.push((shift.premise(col), 1_i128));
        if adj_coeff != 0 {
            final_terms.push((col, adj_coeff / 2));
        }
    }

    if final_upper.rem_euclid(2) != 1 {
        return None;
    }
    let halved_upper = final_upper.div_euclid(2);
    let deriv = exact::Derivation::new(final_terms, halved_upper)?;
    let proof = cut::CutProof::combined(
        joined_validity,
        cut::CombinedProof::new(
            row_premises,
            col_premises,
            2,
            cut::RoundMode::IntegerRounded,
        ),
    );
    let cut = separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::ZeroHalf,
        env,
        all_bases,
        proof,
    )?;
    let eff = cut.efficacy(env.relaxation.point);

    (eff.is_finite() && eff >= MIN_EFFICACY).then_some(cut)
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::node as lp_node;
    use milp_lp::structure;

    use crate::{cut, separate};

    fn run_zerohalf(pb: builder::Builder, point: &[f64]) -> Vec<cut::Cut> {
        let prob = pb.build();
        let col_sides = prob
            .columns()
            .iter()
            .map(|(_, col)| {
                lp_node::view::BoundSides::new(
                    col.bounds(),
                    lp_node::view::SideAuthority::Exact,
                    lp_node::view::SideAuthority::Exact,
                )
            })
            .collect::<Vec<_>>();
        let row_sides = prob
            .rows()
            .iter()
            .map(|(_, row_ref)| {
                let (lo, hi) = row_ref.bounds();
                let lo_auth = if lo.is_some() {
                    lp_node::view::SideAuthority::Exact
                } else {
                    lp_node::view::SideAuthority::Steering
                };
                let hi_auth = if hi.is_some() {
                    lp_node::view::SideAuthority::Exact
                } else {
                    lp_node::view::SideAuthority::Steering
                };
                lp_node::view::BoundSides::new(
                    domain::Bounds::new(
                        lo.unwrap_or(-domain::BOUND_LIMIT),
                        hi.unwrap_or(domain::BOUND_LIMIT),
                    )
                    .unwrap(),
                    lo_auth,
                    hi_auth,
                )
            })
            .collect::<Vec<_>>();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let stores = structure::Structure::new();
        let scope = separate::SeparationScope::root(prob.validity(), level::Id::new(0));
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, point),
            scope,
        );

        super::separate(&env, &bases).cuts
    }

    #[test]
    fn bounded_general_int_midpoint_complements_into_cut() {
        let mut pb = builder::Builder::new();
        let x0 = pb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x0, 1), (x1, 2)],
            5,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();

        let cuts = run_zerohalf(pb, &[3.5, 0.75]);
        let c = cuts.first().expect("expected general-integer midpoint cut");
        assert!(c.efficacy(&[3.5, 0.75]) > 0.1);
        for v0 in 0..=4 {
            for v1 in 0..=4 {
                if v0 + 2 * v1 <= 5 {
                    let act: i64 = c
                        .terms()
                        .iter()
                        .map(|&(id, val)| val * if id == x0 { v0 } else { v1 })
                        .sum();
                    assert!(act <= c.upper());
                }
            }
        }
        assert_eq!(
            c.proof().as_combined().expect("combined").round_mode,
            cut::RoundMode::IntegerRounded
        );
    }

    #[test]
    fn multi_row_gf2_lu_cancels_odd_variable() {
        let mut pb = builder::Builder::new();
        let x0 = pb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = pb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
            .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x0, 1), (x1, 1)],
            3,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        pb.add_row(row::Row::at_most(
            vec![(x0, 1), (x1, -1)],
            0,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();

        let cuts = run_zerohalf(pb, &[1.5, 1.5]);
        assert!(
            cuts.iter().any(|c| c.efficacy(&[1.5, 1.5]) > 0.1),
            "expected multi-row GF(2) elimination cut (x0 <= 1), got: {cuts:?}"
        );
        for v0 in 0..=4 {
            for v1 in 0..=4 {
                if v0 + v1 <= 3 && v0 - v1 <= 0 {
                    for c in &cuts {
                        let act: i64 = c
                            .terms()
                            .iter()
                            .map(|&(id, val)| val * if id == x0 { v0 } else { v1 })
                            .sum();
                        assert!(act <= c.upper());
                    }
                }
            }
        }
    }
}
