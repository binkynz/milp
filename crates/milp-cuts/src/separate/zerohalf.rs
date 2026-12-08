//! `{0, 1/2}`-Chvátal-Gomory cuts via GF(2) parity elimination.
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
    cols: BTreeSet<usize>,
    bases: BTreeSet<usize>,
    rhs_parity: RhsParity,
    slack: f64,
}

/// Separates `{0, 1/2}`-Chvátal-Gomory cuts over pure-integer bases.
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

    let mut parity_rows = Vec::new();
    let mut usable_bases = Vec::new();
    for (base, slack) in selected_bases {
        let mut excluded_dist = 0.0_f64;
        let mut cols = BTreeSet::new();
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
                cols.insert(slot);
            } else {
                excluded_dist += dist;
            }
        }
        if !valid || slack + excluded_dist >= 1.0 - SLACK_TOL {
            continue;
        }
        let base_idx = usable_bases.len();
        usable_bases.push(base);
        let mut bases_set = BTreeSet::new();
        bases_set.insert(base_idx);
        parity_rows.push(ParityRow {
            cols,
            bases: bases_set,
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
        if row.cols.is_empty() && row.rhs_parity == RhsParity::Odd && row.slack < 1.0 - SLACK_TOL {
            let set: Vec<usize> = row.bases.iter().copied().collect();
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
            .filter(|&(_, r)| r.cols.contains(&col_slot))
            .min_by(|(_, l), (_, r)| {
                l.slack
                    .total_cmp(&r.slack)
                    .then_with(|| l.bases.len().cmp(&r.bases.len()))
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
            if !row.cols.contains(&col_slot) {
                continue;
            }
            work = work.saturating_add(1);
            let new_slack = row.slack + pivot.slack;
            if new_slack >= 1.0 - SLACK_TOL {
                continue;
            }
            xor_sets(&mut row.cols, &pivot.cols);
            xor_sets(&mut row.bases, &pivot.bases);
            row.rhs_parity.toggle(pivot.rhs_parity);
            row.slack = new_slack;
            if row.cols.is_empty() && row.rhs_parity == RhsParity::Odd {
                let set: Vec<usize> = row.bases.iter().copied().collect();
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
        if let Some(cut) = build_zerohalf_cut(env, &usable_bases, &shifts, &set, &mut work) {
            cuts.push(cut);
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn xor_sets(dst: &mut BTreeSet<usize>, src: &BTreeSet<usize>) {
    for &item in src {
        if !dst.remove(&item) {
            dst.insert(item);
        }
    }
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
        // Shift parity so `(coeff - 1) * x + ...` or `(coeff + 1) * x` becomes even!
        // Specifically: add `x~ >= 0` once:
        // - Lower(lo): `x - lo >= 0 => -x <= -lo`, adding `1 * (-x <= -lo)` adjusts coeff by -1 and upper by -lo.
        // - Upper(hi): `hi - x >= 0 => x <= hi`, adding `1 * (x <= hi)` adjusts coeff by +1 and upper by +hi.
        let (adj_coeff, adj_rhs) = match shift {
            separate::Shift::Lower(lo) => (coeff.checked_sub(1)?, i128::from(lo).checked_neg()?),
            separate::Shift::Upper(hi) => (coeff.checked_add(1)?, i128::from(hi)),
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
    let cut = deriv.into_cut(
        cut::SeparatorSlot::ZeroHalf,
        env.model.problem,
        env.relaxation.col_sides,
        proof,
    )?;
    let eff = cut.efficacy(env.relaxation.point);

    (eff.is_finite() && eff >= MIN_EFFICACY).then_some(cut)
}
