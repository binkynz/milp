//! Zero-half (`{0, 1/2}`) Chvátal-Gomory cuts via Gaussian mod-2 elimination.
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

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;

use crate::cuts::{cut, exact, separate};

const MAX_DYNAMISM: u128 = 1_000_000;
const MAX_ACTIVE_BASE_ROWS: usize = 256;
const SLACK_PRUNE_TOL: f64 = 0.45;
const INT_BOUND_TOL: f64 = 1e-6;

#[derive(Clone, Debug)]
struct Mod2Row {
    cols: Vec<usize>,
    base_words: Vec<u64>,
    rhs_odd: bool,
    slack: f64,
}

impl Mod2Row {
    fn first_col(&self) -> Option<usize> {
        self.cols.first().copied()
    }

    fn xor_with(&self, other: &Self, init_slacks: &[f64]) -> Option<Self> {
        let mut cols = Vec::with_capacity(self.cols.len() + other.cols.len());
        let mut i = 0_usize;
        let mut j = 0_usize;
        while i < self.cols.len() && j < other.cols.len() {
            let Some(&a) = self.cols.get(i) else {
                break;
            };
            let Some(&b) = other.cols.get(j) else {
                break;
            };
            match a.cmp(&b) {
                Ordering::Less => {
                    cols.push(a);
                    i = i.saturating_add(1);
                }
                Ordering::Greater => {
                    cols.push(b);
                    j = j.saturating_add(1);
                }
                Ordering::Equal => {
                    i = i.saturating_add(1);
                    j = j.saturating_add(1);
                }
            }
        }
        cols.extend_from_slice(self.cols.get(i..).unwrap_or(&[]));
        cols.extend_from_slice(other.cols.get(j..).unwrap_or(&[]));

        let words_len = self.base_words.len().max(other.base_words.len());
        let mut base_words = Vec::with_capacity(words_len);
        let mut overlaps = false;
        for w_idx in 0..words_len {
            let w1 = self.base_words.get(w_idx).copied().unwrap_or(0);
            let w2 = other.base_words.get(w_idx).copied().unwrap_or(0);
            if (w1 & w2) != 0 {
                overlaps = true;
            }
            base_words.push(w1 ^ w2);
        }

        let rhs_odd = self.rhs_odd ^ other.rhs_odd;
        if base_words.iter().all(|&w| w == 0) {
            return None;
        }
        // When base subsets overlap, XOR cancels shared rows so exact combined slack must sum over
        // surviving `1`-bits in `init_slacks` rather than summing previous row slacks twice.
        let slack = if overlaps {
            xor_base_slack(&base_words, init_slacks)
        } else {
            self.slack + other.slack
        };
        if !slack.is_finite() || slack > SLACK_PRUNE_TOL {
            return None;
        }

        Some(Self {
            cols,
            base_words,
            rhs_odd,
            slack,
        })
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

struct PreparedBase<'a> {
    base: &'a separate::BaseInequality,
    slack: f64,
    odd_cols: Vec<usize>,
    rhs_odd: bool,
}

/// Separates violated `{0, 1/2}` Chvátal-Gomory cuts using Gaussian mod-2 elimination.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let max_base_len = env.control.settings.structural.max_base_len.as_usize();
    let max_matrix_rows = env
        .control
        .settings
        .structural
        .zerohalf_max_rows
        .as_usize()
        .min(MAX_ACTIVE_BASE_ROWS);
    let min_eff = env.control.settings.structural.min_efficacy.approximate();

    let mut work = 0_u64;
    let mut col_to_dense: BTreeMap<column::Id, usize> = BTreeMap::new();
    let mut dense_to_col: Vec<column::Id> = Vec::new();
    let mut prepared: Vec<PreparedBase<'_>> = Vec::new();

    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        }
        if base.derivation.len() > max_base_len {
            continue;
        }
        work = work.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(0));
        if let Some(prep) = prepare_mod2_base(env, base, &mut col_to_dense, &mut dense_to_col) {
            prepared.push(prep);
        }
        if work >= env.control.budget {
            break;
        }
    }

    if prepared.is_empty() {
        return separate::SeparationResult::completed(Vec::new(), work);
    }

    prepared.sort_by(|l, r| {
        l.slack
            .total_cmp(&r.slack)
            .then_with(|| l.odd_cols.len().cmp(&r.odd_cols.len()))
    });
    prepared.truncate(max_matrix_rows);

    let n_rows = prepared.len();
    let n_words = n_rows.div_ceil(64).max(1);
    let init_slacks: Vec<f64> = prepared.iter().map(|p| p.slack).collect();

    let mut cuts = Vec::new();
    let mut pivots: BTreeMap<usize, Mod2Row> = BTreeMap::new();

    for (r_idx, prep) in prepared.iter().enumerate() {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }

        let mut base_words = vec![0_u64; n_words];
        if let Some(word) = base_words.get_mut(r_idx / 64) {
            *word |= 1_u64 << (r_idx % 64);
        }

        let mut cur = Mod2Row {
            cols: prep.odd_cols.clone(),
            base_words,
            rhs_odd: prep.rhs_odd,
            slack: prep.slack,
        };

        // Emit directly when all integer coefficients are already even with odd RHS (`cols.is_empty()`).
        if cur.cols.is_empty() && cur.rhs_odd {
            if let Some(cut) = emit_combined_half_cut(env, &prepared, &cur.base_words, min_eff) {
                cuts.push(cut);
            }
            continue;
        }

        while let Some(pivot_col) = cur.first_col() {
            let Some(piv_row) = pivots.get(&pivot_col) else {
                pivots.insert(pivot_col, cur);
                cur = Mod2Row {
                    cols: Vec::new(),
                    base_words: Vec::new(),
                    rhs_odd: false,
                    slack: 0.0,
                };
                break;
            };
            work = work.saturating_add(4);
            let Some(next) = cur.xor_with(piv_row, &init_slacks) else {
                cur = Mod2Row {
                    cols: Vec::new(),
                    base_words: Vec::new(),
                    rhs_odd: false,
                    slack: 0.0,
                };
                break;
            };
            cur = next;
        }

        if cur.cols.is_empty()
            && cur.rhs_odd
            && !cur.base_words.is_empty()
            && let Some(cut) = emit_combined_half_cut(env, &prepared, &cur.base_words, min_eff)
        {
            cuts.push(cut);
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn prepare_mod2_base<'a>(
    env: &separate::SeparationEnv<'_>,
    base: &'a separate::BaseInequality,
    col_to_dense: &mut BTreeMap<column::Id, usize>,
    dense_to_col: &mut Vec<column::Id>,
) -> Option<PreparedBase<'a>> {
    if !crate::kernel::structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage) {
        return None;
    }
    let _ = separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;

    let mut activity = 0.0_f64;
    let mut adj_rhs = base.derivation.upper();
    let mut odd_cols = Vec::new();
    let mut cont_bound_ok = true;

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
                cont_bound_ok = false;
                break;
            }
            continue;
        }

        // Integer column: only track odd-coefficient integer columns whose value is fractional.
        if coeff.rem_euclid(2) != 0 {
            let dense_idx = match col_to_dense.get(&col).copied() {
                Some(idx) => idx,
                None => {
                    let idx = dense_to_col.len();
                    dense_to_col.push(col);
                    col_to_dense.insert(col, idx);
                    idx
                }
            };
            odd_cols.push(dense_idx);
        }
    }

    if !cont_bound_ok {
        return None;
    }
    let slack = ((base.derivation.upper() as f64) - activity).max(0.0);
    if !slack.is_finite() || slack > SLACK_PRUNE_TOL {
        return None;
    }

    odd_cols.sort_unstable();
    odd_cols.dedup();
    let rhs_odd = adj_rhs.rem_euclid(2) != 0;
    if odd_cols.is_empty() && !rhs_odd {
        return None;
    }

    Some(PreparedBase {
        base,
        slack,
        odd_cols,
        rhs_odd,
    })
}

fn emit_combined_half_cut(
    env: &separate::SeparationEnv<'_>,
    prepared: &[PreparedBase<'_>],
    base_words: &[u64],
    min_eff: f64,
) -> Option<cut::Cut> {
    let mut sum_terms: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut sum_rhs = 0_i128;
    let mut row_premises: Vec<(cut::RowPremise, i128)> = Vec::new();
    let mut col_premises: Vec<(cut::ColumnPremise, i128)> = Vec::new();
    let mut validity = env.scope.validity;

    for (w_idx, &word) in base_words.iter().enumerate() {
        let mut rem = word;
        while rem != 0 {
            let bit = rem.trailing_zeros() as usize;
            let r_idx = w_idx.saturating_mul(64).saturating_add(bit);
            rem &= rem - 1;

            let prep = prepared.get(r_idx)?;
            validity = separate::join_validity(validity, prep.base.validity, env.scope.lineage)?;
            for &(rp, w) in &prep.base.rows {
                row_premises.push((rp, w));
            }
            sum_rhs = sum_rhs.checked_add(prep.base.derivation.upper())?;
            for (col, coeff) in prep.base.derivation.terms() {
                let entry = sum_terms.entry(col).or_insert(0);
                *entry = entry.checked_add(coeff)?;
            }
        }
    }

    if row_premises.is_empty() {
        return None;
    }

    // Relax any surviving continuous or odd-integer residues using exact bounds.
    let mut final_terms: Vec<(column::Id, i128)> = Vec::new();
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
                col_premises.push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
            } else {
                let hi = sides.exact_upper()?;
                let abs_c = coeff.checked_neg()?;
                final_rhs = final_rhs.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
                col_premises.push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), abs_c));
            }
            continue;
        }

        if coeff.rem_euclid(2) != 0 {
            if coeff > 0 {
                if let Some(lo) = sides.exact_lower() {
                    final_rhs = final_rhs.checked_sub(i128::from(lo))?;
                    col_premises.push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), 1));
                    let even_c = coeff.checked_sub(1)?;
                    if even_c != 0 {
                        final_terms.push((col, even_c / 2));
                    }
                    continue;
                }
            } else if let Some(hi) = sides.exact_upper() {
                final_rhs = final_rhs.checked_add(i128::from(hi))?;
                col_premises.push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), 1));
                let even_c = coeff.checked_add(1)?;
                if even_c != 0 {
                    final_terms.push((col, even_c / 2));
                }
                continue;
            }
            return None;
        }

        final_terms.push((col, coeff / 2));
    }

    if final_terms.is_empty() || final_rhs.rem_euclid(2) == 0 {
        return None;
    }

    let rounded_rhs = final_rhs.div_euclid(2);
    let deriv = exact::Derivation::new(final_terms, rounded_rhs)?;
    let proof = cut::CutProof::combined(
        validity,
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
        &[],
        proof,
    )?;

    let ok_dyn = cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM);
    let eff = cut.efficacy(env.relaxation.point);

    (ok_dyn && eff.is_finite() && eff >= min_eff).then_some(cut)
}
