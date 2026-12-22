//! Zero-half (`{0, 1/2}`) Chvátal-Gomory cuts via `u64`-packed min-slack GF(2) elimination.
//!
//! Tracks exact row combinations using fixed-width `u64` bitsets over participating base rows and
//! recomputes overlapping row slacks from per-row initial slack values rather than summing slacks
//! blindly across cancelling mod-2 combinations.
//!
//! # References
//!
//! - Alberto Caprara, Matteo Fischetti (1996). `{0, 1/2}`-Chvátal-Gomory cuts. Mathematical
//!   Programming 74(3):221-235.
//! - Arie M. C. A. Koster, Adrian Zymolka, Manuel Kutschka (2009). Algorithms to separate
//!   `{0, 1/2}`-Chvátal-Gomory cuts. Algorithmica 55(2):375-391.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::problem::column;
use milp_model::kernel::structure;
use milp_model::kernel::{cut, cut_proof};

use crate::env as separate;
use crate::exact;

const MAX_DYNAMISM: u128 = 1_000_000;
const MIN_ELIM_BUDGET: u64 = 4_096;
const ELIM_COST_ROW_DIVISOR: u64 = 32;
const SLACK_PRUNE_TOL: f64 = 1.0 - 1e-6;
const INT_BOUND_TOL: f64 = 1e-6;
const SHIFT_DIST_TOL: f64 = 1e-6;
const MIN_ODD_DEGREE: usize = 2;

#[derive(Clone, Debug)]
struct ParityRow {
    col_words: Vec<u64>,
    base_words: Vec<u64>,
    base_count: usize,
    rhs_odd: bool,
    slack: f64,
}

impl ParityRow {
    #[inline]
    fn has_col_bit(&self, word: usize, bit: u64) -> bool {
        self.col_words.get(word).is_some_and(|&w| (w & bit) != 0)
    }

    #[inline]
    fn cols_empty(&self) -> bool {
        self.col_words.iter().all(|&w| w == 0)
    }

    fn try_xor_with(
        &mut self,
        pivot: &Self,
        init_slacks: &[f64],
        scratch_base_words: &mut Vec<u64>,
    ) -> bool {
        let mut overlaps = false;
        let mut base_count = 0_usize;
        scratch_base_words.clear();
        if self.base_words.len() == pivot.base_words.len() {
            scratch_base_words.reserve(self.base_words.len());
            for (&w1, &w2) in self.base_words.iter().zip(pivot.base_words.iter()) {
                overlaps |= (w1 & w2) != 0;
                let xored = w1 ^ w2;
                base_count =
                    base_count.saturating_add(usize::try_from(xored.count_ones()).unwrap_or(0));
                scratch_base_words.push(xored);
            }
        } else {
            let words_len = self.base_words.len().max(pivot.base_words.len());
            scratch_base_words.reserve(words_len);
            for w_idx in 0..words_len {
                let w1 = self.base_words.get(w_idx).copied().unwrap_or(0);
                let w2 = pivot.base_words.get(w_idx).copied().unwrap_or(0);
                overlaps |= (w1 & w2) != 0;
                let xored = w1 ^ w2;
                base_count =
                    base_count.saturating_add(usize::try_from(xored.count_ones()).unwrap_or(0));
                scratch_base_words.push(xored);
            }
        }
        if base_count == 0 {
            return false;
        }
        // When base subsets overlap, XOR cancels shared rows so exact combined slack must sum over
        // surviving `1`-bits in `init_slacks` rather than summing previous row slacks twice.
        let new_slack = if overlaps {
            xor_base_slack(scratch_base_words, init_slacks)
        } else {
            self.slack + pivot.slack
        };
        if !new_slack.is_finite() || new_slack >= SLACK_PRUNE_TOL {
            return false;
        }

        for (dst, src) in self.col_words.iter_mut().zip(pivot.col_words.iter()) {
            *dst ^= *src;
        }
        std::mem::swap(&mut self.base_words, scratch_base_words);
        self.base_count = base_count;
        self.rhs_odd ^= pivot.rhs_odd;
        self.slack = new_slack;

        true
    }

    fn extract_base_set_into(&self, out: &mut Vec<usize>) {
        out.clear();
        out.reserve(self.base_count);
        for (w_idx, &word_val) in self.base_words.iter().enumerate() {
            let mut w = word_val;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.push(w_idx.saturating_mul(64).saturating_add(tz));
                w &= w - 1;
            }
        }
    }
}

fn xor_base_slack(base_words: &[u64], init_slacks: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (w_idx, &word) in base_words.iter().enumerate() {
        let mut rem = word;
        while rem != 0 {
            let bit = rem.trailing_zeros() as usize;
            let row_idx = w_idx.saturating_mul(64).saturating_add(bit);
            if let Some(&s) = init_slacks.get(row_idx) {
                sum += s;
            }
            rem &= rem - 1;
        }
    }

    sum
}

struct ScreenedBase<'a> {
    base: &'a separate::BaseInequality,
    slack: f64,
    adj_rhs: i128,
}

/// Separates violated `{0, 1/2}` Chvátal-Gomory cuts using min-slack GF(2) elimination.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let max_base_len = env.control.settings.structural.max_base_len.as_usize();
    let max_matrix_rows = env.control.settings.structural.zerohalf_max_rows.as_usize();
    let min_eff = env.control.settings.structural.min_efficacy.approximate();

    let mut work = 0_u64;
    let mut shifts: BTreeMap<column::Id, (exact::Shift, f64)> = BTreeMap::new();
    let mut screened: Vec<ScreenedBase<'_>> = Vec::new();

    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        }
        if base.derivation.is_empty() || base.derivation.len() > max_base_len {
            continue;
        }
        work = work.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(0));
        if let Some(sb) = screen_base_for_mod2(env, base, &mut shifts) {
            screened.push(sb);
        }
        if work >= env.control.budget {
            break;
        }
    }

    if screened.is_empty() {
        return separate::SeparationResult::completed(Vec::new(), work);
    }

    screened.sort_by(|l, r| {
        l.slack
            .total_cmp(&r.slack)
            .then_with(|| l.base.derivation.len().cmp(&r.base.derivation.len()))
    });

    let mut odd_deg: BTreeMap<column::Id, usize> = BTreeMap::new();
    for sb in &screened {
        work = work.saturating_add(
            u64::try_from(sb.base.derivation.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        for (col, coeff) in sb.base.derivation.terms() {
            if coeff.rem_euclid(2) != 0 && is_integer_col(env, col) {
                *odd_deg.entry(col).or_insert(0) += 1;
            }
        }
    }

    let elim_budget = if env.control.budget == u64::MAX {
        u64::MAX
    } else {
        (env.control.budget / 2).max(MIN_ELIM_BUDGET.min(env.control.budget))
    };

    let mut selected_bases: Vec<ScreenedBase<'_>> = Vec::new();
    let mut active_odd: BTreeSet<column::Id> = BTreeSet::new();
    for (sb_idx, sb) in screened.into_iter().enumerate() {
        if env.is_cancelled()
            || work >= env.control.budget
            || selected_bases.len() >= max_matrix_rows
        {
            break;
        }
        if sb_idx.is_multiple_of(8) {
            work = work.saturating_add(1);
        }
        let mut new_cols = 0_usize;
        let mut has_unabsorbable_odd = false;
        for (col, coeff) in sb.base.derivation.terms() {
            if coeff.rem_euclid(2) == 0 || !is_integer_col(env, col) {
                continue;
            }
            let deg = odd_deg.get(&col).copied().unwrap_or(0);
            let shift_opt = shifts.get(&col).copied();
            if shift_opt.is_none() && deg < MIN_ODD_DEGREE {
                has_unabsorbable_odd = true;
                break;
            }
            if !active_odd.contains(&col)
                && deg >= MIN_ODD_DEGREE
                && shift_opt.is_none_or(|(_, dist)| dist > SHIFT_DIST_TOL)
            {
                new_cols = new_cols.saturating_add(1);
            }
        }
        if has_unabsorbable_odd {
            continue;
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
        for (col, coeff) in sb.base.derivation.terms() {
            if coeff.rem_euclid(2) != 0 && is_integer_col(env, col) {
                let deg = odd_deg.get(&col).copied().unwrap_or(0);
                if deg >= MIN_ODD_DEGREE
                    && shifts
                        .get(&col)
                        .is_none_or(|&(_, dist)| dist > SHIFT_DIST_TOL)
                {
                    active_odd.insert(col);
                }
            }
        }
        selected_bases.push(sb);
    }

    if selected_bases.is_empty() {
        return separate::SeparationResult::completed(Vec::new(), work);
    }

    let odd_cols: Vec<column::Id> = active_odd.into_iter().collect();
    let col_slots: BTreeMap<column::Id, usize> = odd_cols
        .iter()
        .enumerate()
        .map(|(idx, &col)| (col, idx))
        .collect();
    let col_words_len = odd_cols.len().div_ceil(64);
    let base_words_len = selected_bases.len().div_ceil(64).max(1);

    let mut parity_rows = Vec::new();
    let mut usable_bases: Vec<&separate::BaseInequality> = Vec::new();
    let mut init_slacks: Vec<f64> = Vec::new();

    for sb in selected_bases {
        work = work.saturating_add(
            u64::try_from(sb.base.derivation.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let mut excluded_dist = 0.0_f64;
        let mut col_words = vec![0_u64; col_words_len];
        let mut rhs = sb.adj_rhs;
        let mut valid = true;

        for (col, coeff) in sb.base.derivation.terms() {
            if coeff.rem_euclid(2) == 0 || !is_integer_col(env, col) {
                continue;
            }
            if let Some(&slot) = col_slots.get(&col) {
                if let Some(word) = col_words.get_mut(slot / 64) {
                    *word |= 1_u64 << (slot & 63);
                }
                continue;
            }
            // Excluded odd integer column (`dist <= 1e-6` or `odd_deg < 2`): fold into RHS parity & slack.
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
            excluded_dist += dist;
        }
        let total_slack = sb.slack + excluded_dist;
        if !valid || !total_slack.is_finite() || total_slack >= SLACK_PRUNE_TOL {
            continue;
        }
        let rhs_odd = rhs.rem_euclid(2) != 0;
        if col_words.iter().all(|&w| w == 0) && !rhs_odd {
            continue;
        }
        let base_idx = usable_bases.len();
        usable_bases.push(sb.base);
        init_slacks.push(total_slack);
        let mut base_words = vec![0_u64; base_words_len];
        if let Some(word) = base_words.get_mut(base_idx / 64) {
            *word |= 1_u64 << (base_idx & 63);
        }
        parity_rows.push(ParityRow {
            col_words,
            base_words,
            base_count: 1,
            rhs_odd,
            slack: total_slack,
        });
    }

    // Min-slack GF(2) column-pivot elimination collecting violated combinations under DetClock.
    let mut candidate_sets: Vec<(f64, Vec<usize>)> = Vec::new();
    let mut seen_sets: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut active_rows = parity_rows;
    let mut scratch_base_words = Vec::with_capacity(base_words_len);
    let mut scratch_set = Vec::new();

    for (r_idx, row) in active_rows.iter().enumerate() {
        if env.is_cancelled() || work >= env.control.budget {
            break;
        }
        if r_idx.is_multiple_of(8) {
            work = work.saturating_add(1);
        }
        if row.cols_empty() && row.rhs_odd && row.slack < SLACK_PRUNE_TOL {
            row.extract_base_set_into(&mut scratch_set);
            if !seen_sets.contains(scratch_set.as_slice()) {
                let set = scratch_set.clone();
                seen_sets.insert(set.clone());
                candidate_sets.push((row.slack, set));
            }
        }
    }

    for col_slot in 0..odd_cols.len() {
        if env.is_cancelled() || work >= env.control.budget {
            break;
        }
        let col_word = col_slot / 64;
        let col_bit = 1_u64 << (col_slot & 63);
        let pivot_pos = active_rows
            .iter()
            .enumerate()
            .filter(|&(_, r)| r.has_col_bit(col_word, col_bit))
            .min_by(|(_, l), (_, r)| {
                l.slack
                    .total_cmp(&r.slack)
                    .then_with(|| l.base_count.cmp(&r.base_count))
                    .then_with(|| l.base_words.cmp(&r.base_words))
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
            if !row.has_col_bit(col_word, col_bit) {
                continue;
            }
            let xor_ops = u64::try_from(
                row.col_words
                    .len()
                    .saturating_add(row.base_words.len())
                    .max(1),
            )
            .unwrap_or(1);
            work = work.saturating_add(xor_ops);
            if !row.try_xor_with(&pivot, &init_slacks, &mut scratch_base_words) {
                continue;
            }
            if row.cols_empty() && row.rhs_odd {
                row.extract_base_set_into(&mut scratch_set);
                if !seen_sets.contains(scratch_set.as_slice()) {
                    let set = scratch_set.clone();
                    seen_sets.insert(set.clone());
                    candidate_sets.push((row.slack, set));
                }
            }
        }
    }

    candidate_sets.sort_by(|l, r| {
        l.0.total_cmp(&r.0)
            .then_with(|| l.1.len().cmp(&r.1.len()))
            .then_with(|| l.1.cmp(&r.1))
    });

    let mut cuts = Vec::new();
    for (_, set) in candidate_sets {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        if let Some(cut_obj) =
            emit_combined_half_cut(env, bases, &usable_bases, &shifts, &set, min_eff, &mut work)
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

fn is_integer_col(env: &separate::SeparationEnv<'_>, col: column::Id) -> bool {
    env.model
        .problem
        .columns()
        .get(col)
        .is_some_and(|c| c.integrality() == column::Integrality::Integer)
}

fn screen_base_for_mod2<'a>(
    env: &separate::SeparationEnv<'_>,
    base: &'a separate::BaseInequality,
    shifts: &mut BTreeMap<column::Id, (exact::Shift, f64)>,
) -> Option<ScreenedBase<'a>> {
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
                && (val - (lo as f64)).abs() <= INT_BOUND_TOL
            {
                adj_rhs = adj_rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
            } else if coeff < 0
                && let Some(hi) = sides.exact_upper()
                && ((hi as f64) - val).abs() <= INT_BOUND_TOL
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
    if !slack.is_finite() || slack >= SLACK_PRUNE_TOL {
        return None;
    }

    Some(ScreenedBase {
        base,
        slack,
        adj_rhs,
    })
}

fn emit_combined_half_cut(
    env: &separate::SeparationEnv<'_>,
    all_bases: &[separate::BaseInequality],
    usable_bases: &[&separate::BaseInequality],
    shifts: &BTreeMap<column::Id, (exact::Shift, f64)>,
    set: &[usize],
    min_eff: f64,
    work: &mut u64,
) -> Option<cut::Cut> {
    if set.is_empty() {
        return None;
    }
    let mut sum_terms: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut sum_rhs = 0_i128;
    let mut row_premises: Vec<(cut_proof::RowPremise, i128)> = Vec::new();
    let mut col_premises: Vec<(cut_proof::ColumnPremise, i128)> = Vec::new();
    let mut validity = env.scope.validity;

    for &r_idx in set {
        let base = usable_bases.get(r_idx)?;
        validity = separate::join_validity(validity, base.validity, env.scope.lineage)?;
        *work = work.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(0));
        for &(rp, w) in &base.rows {
            if env.is_certified_vipr() && matches!(rp, cut_proof::RowPremise::Cut { .. }) {
                return None;
            }
            row_premises.push((rp, w));
        }
        sum_rhs = sum_rhs.checked_add(base.derivation.upper())?;
        for (col, coeff) in base.derivation.terms() {
            let entry = sum_terms.entry(col).or_insert(0);
            *entry = entry.checked_add(coeff)?;
        }
    }

    if row_premises.is_empty() {
        return None;
    }

    // Relax any surviving continuous or odd-integer residues using exact nearest bound shifts.
    let mut final_terms: Vec<(column::Id, i128)> = Vec::with_capacity(sum_terms.len());
    let mut final_rhs = sum_rhs;
    for (col, coeff) in sum_terms {
        if coeff == 0 {
            continue;
        }
        let cdef = env.model.problem.columns().get(col)?;
        let sides = env.relaxation.col_sides.get(col.slot())?;
        if cdef.integrality() == column::Integrality::Continuous {
            if coeff > 0 {
                let lo = sides.exact_lower()?;
                final_rhs = final_rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
                col_premises.push((
                    cut_proof::ColumnPremise::new(col, domain::Side::Lower, lo),
                    coeff,
                ));
            } else {
                let hi = sides.exact_upper()?;
                let abs_c = coeff.checked_neg()?;
                final_rhs = final_rhs.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
                col_premises.push((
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
            col_premises.push((shift.premise(col), 1_i128));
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
            row_premises,
            col_premises,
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

    let ok_dyn = cut_obj.dynamism().is_some_and(|d| d <= MAX_DYNAMISM);
    let eff = cut_obj.efficacy(env.relaxation.point);

    (ok_dyn && eff.is_finite() && eff >= min_eff).then_some(cut_obj)
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::structure;
    use milp_model::kernel::{cut, cut_proof};

    use crate::env as separate;
    use crate::exact;
    use crate::families::zerohalf;

    fn run_zerohalf(mut pb: builder::Builder, point: &[f64]) -> Vec<cut::Cut> {
        let first_col = pb.add_binary().expect("dummy obj col");
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(first_col, 0)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("lvl");
        let prob = pb.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let stores = structure::Structure::new();
        let scope = separate::SeparationScope::root(prob.validity(), lvl);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, point),
            scope,
        );

        zerohalf::separate(&env, &bases).cuts
    }

    #[test]
    fn bounded_general_int_midpoint_complements_into_cut() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_integer(0, 4).unwrap();
        let x1 = pb.add_integer(0, 4).unwrap();
        pb.add_linear_domain(
            vec![(x0, 1), (x1, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();

        let cuts = run_zerohalf(pb, &[3.5, 0.75, 0.0]);
        let c = cuts.first().expect("expected general-integer midpoint cut");
        assert!(c.efficacy(&[3.5, 0.75, 0.0]) > 0.1);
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
            c.proof().as_combined().expect("combined").round,
            cut_proof::RoundMode::IntegerRounded
        );
    }

    #[test]
    fn multi_row_gf2_lu_cancels_odd_variable() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_integer(0, 4).unwrap();
        let x1 = pb.add_integer(0, 4).unwrap();
        pb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        pb.add_linear_domain(
            vec![(x0, 1), (x1, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();

        let cuts = run_zerohalf(pb, &[1.5, 1.5, 0.0]);
        assert!(
            cuts.iter().any(|c| c.efficacy(&[1.5, 1.5, 0.0]) > 0.1),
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

    #[test]
    fn zerohalf_handles_high_slack_row_above_045_and_bound_pinned_odd_columns() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_binary().unwrap();
        let x1 = pb.add_binary().unwrap();
        let x2 = pb.add_binary().unwrap();
        // x0 + x1 + x2 <= 1? No: x0 + x1 + x2 <= 2 with x0=0.6, x1=0.6, x2=0.0 (slack = 0.8 < 1.0 - 1e-6,
        // x2 pinned at 0, odd_deg(x0)=1, odd_deg(x1)=1 -> wait, x0+x1 <= 1 has slack 0; test two rows):
        // Row 0: x0 + x1 + x2 <= 1 at [0.25, 0.25, 0.0] (slack = 0.5 > 0.45, x2 pinned at 0).
        // Row 1: x0 - x1 <= 0 at [0.25, 0.25, 0.0] (slack = 0.0).
        // Combined: 2*x0 + x2 <= 1 -> x0 <= 0? Wait: if x2=0, (1,1,0) violates row 0; (0,0,0) ok; (0,1,0) ok.
        // Better: Row 0: x0 + x1 + x2 <= 1 at [0.2, 0.2, 0.0] (slack = 0.6 > 0.45)
        // Row 1: x0 + x1 - x2 <= 1? No, Row 1: x0 - x1 <= 0 -> 2*x0 + x2 <= 1, x2 >= 0 -> 2*x0 <= 1 -> x0 <= 0!
        // Check feasible points: x0=1 requires x1>=1 (from row 1), so x0+x1+x2 >= 2 > 1! So x0 <= 0 is VALID!
        // And at x0 = 0.2, x0 <= 0 is violated with slack 0.6 > 0.45!
        pb.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        pb.add_linear_domain(
            vec![(x0, 1), (x1, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();

        let cuts = run_zerohalf(pb, &[0.2, 0.2, 0.0, 0.0]);
        assert!(
            cuts.iter().any(|c| c.efficacy(&[0.2, 0.2, 0.0, 0.0]) > 0.1),
            "expected cut with slack 0.6 > 0.45 and pinned x2, got: {cuts:?}"
        );
    }

    #[test]
    fn zerohalf_separates_beyond_256_rows_and_64_sets_when_budget_allows() {
        use crate::settings;

        // Build 140 disjoint violated 2-row pairs (280 rows > 256) yielding 140 cuts (> 64).
        let mut pb = builder::Builder::new();
        let mut point = Vec::new();
        let mut first_col = None;
        for i in 0..140_u32 {
            let a = pb.add_integer(0, 4).unwrap();
            let b = pb.add_integer(0, 4).unwrap();
            if first_col.is_none() {
                first_col = Some(a);
            }
            pb.add_linear_domain(
                vec![(a, 1), (b, 1)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(i * 2)),
            )
            .unwrap();
            pb.add_linear_domain(
                vec![(a, 1), (b, -1)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(i * 2 + 1)),
            )
            .unwrap();
            point.push(1.5);
            point.push(1.5);
        }
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(first_col.expect("col"), 0)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let stores = structure::Structure::new();
        let mut cfg = settings::CutSettings::default();
        cfg.structural.zerohalf_max_rows = milp_model::policy::PositiveCount::const_new(512);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_control(separate::PassControl::new(cfg, 1_000_000, None));

        let res = zerohalf::separate(&env, &bases);
        assert!(
            res.cuts.len() > 64,
            "expected > 64 cuts across 280 rows when zerohalf_max_rows = 512, got {}",
            res.cuts.len()
        );
    }

    #[test]
    fn zerohalf_preserves_pre_gcd_scale_divisor_four_on_4x0_4x1_le_5() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_integer(0, 5).expect("x0");
        let x1 = pb.add_integer(0, 5).expect("x1");
        pb.add_linear_domain(
            vec![(x0, 4), (x1, 4)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
        let lvl = pb
            .add_level(
                objective::Sense::Maximize,
                [(x0, 1), (x1, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
        let prob = pb.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let stores = structure::Structure::new();
        let point = [1.25_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_certified(milp_model::policy::CertifiedMode::Vipr);

        let res = zerohalf::separate(&env, &bases);
        let cut_obj = res.cuts.first().expect("expected zerohalf cut");
        assert_eq!(cut_obj.terms(), &[(x0, 1), (x1, 1)]);
        assert_eq!(cut_obj.upper(), 1);
        match &cut_obj.proof().evidence {
            cut_proof::ProofEvidence::Combined(comb) => {
                assert_eq!(
                    comb.divisor, 4,
                    "pre-GCD scale 2 times GCD factor 2 must produce divisor 4, got {}",
                    comb.divisor
                );
                assert_eq!(comb.round, cut_proof::RoundMode::IntegerRounded);
            }
            other => panic!("expected CombinedProof, got {other:?}"),
        }
    }
}
