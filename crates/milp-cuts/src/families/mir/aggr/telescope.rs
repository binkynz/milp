//! Chain telescoping step and pure-integer conservation base recording.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_exact::integer;

use super::chain::{
    ChainCandidateMap, ChainIndex, ChainState, EndpointSub, RowTightness, StartSeed,
    is_linking_col, matching_bound_for_coeff,
};
use super::{CONSERVATION_SLACK_CAP, MAX_CHAIN_COEFF, MAX_CONSERVATION_DYNAMISM, MAX_STEP_MULT};
use crate::{env as separate, exact};

pub(super) fn telescope_from_start(
    env: &separate::SeparationEnv<'_>,
    idx: &ChainIndex<'_>,
    seed: StartSeed,
    work: &mut u64,
    budget: u64,
    candidates: &mut ChainCandidateMap,
) {
    let Some(start_base) = idx.bases.get(seed.base_idx) else {
        return;
    };
    let mut cur_terms: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut cur_conts: BTreeMap<column::Id, i128> = BTreeMap::new();
    for (col, coeff) in start_base.derivation.terms() {
        cur_terms.insert(col, coeff);
        if is_linking_col(env, idx.nonzero_obj, col) {
            cur_conts.insert(col, coeff);
        }
    }
    *work = work.saturating_add(
        u64::try_from(cur_terms.len())
            .unwrap_or(1)
            .div_ceil(4)
            .max(1),
    );
    let mut cur_upper = start_base.derivation.upper();
    let mut cur_rows = start_base.rows.clone();
    let mut cur_val = start_base.validity;
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    visited.insert(seed.eq_idx);
    let mut link_col = seed.link_col;

    loop {
        if *work >= budget || env.is_cancelled() {
            break;
        }
        let Some(occ) = idx.cont_occ.get(&link_col) else {
            break;
        };
        let Some(&next_occ) = occ.iter().find(|o| !visited.contains(&o.eq_idx)) else {
            break;
        };
        if idx.eq_tight.get(next_occ.eq_idx).copied() != Some(RowTightness::Tight) {
            break;
        }
        visited.insert(next_occ.eq_idx);

        let c_cur = cur_conts.get(&link_col).copied().unwrap_or(0);
        if c_cur == 0 || next_occ.coeff_in_upper == 0 {
            break;
        }
        let Some(next_pair) = idx.eq_pairs.get(next_occ.eq_idx) else {
            break;
        };
        let use_upper = (c_cur > 0) != (next_occ.coeff_in_upper > 0);
        let (next_base_idx, c_next) = if use_upper {
            (next_pair.upper_idx, next_occ.coeff_in_upper)
        } else {
            let Some(neg) = next_occ.coeff_in_upper.checked_neg() else {
                break;
            };
            (next_pair.lower_idx, neg)
        };
        let Some(next_base) = idx.bases.get(next_base_idx) else {
            break;
        };
        let Some(joined_val) =
            separate::join_validity(cur_val, next_base.validity, env.scope.lineage)
        else {
            break;
        };

        let g = integer::gcd_u128(c_cur.unsigned_abs(), c_next.unsigned_abs());
        let Ok(g_i128) = i128::try_from(g) else {
            break;
        };
        if g_i128 <= 0 {
            break;
        }
        let Some(f_cur) = c_next.checked_abs().map(|v| v / g_i128) else {
            break;
        };
        let Some(f_next) = c_cur.checked_abs().map(|v| v / g_i128) else {
            break;
        };
        if f_cur <= 0 || f_next <= 0 || f_cur > MAX_STEP_MULT || f_next > MAX_STEP_MULT {
            break;
        }

        if f_cur != 1 {
            *work = work.saturating_add(
                u64::try_from(cur_terms.len().saturating_add(cur_rows.len()))
                    .unwrap_or(1)
                    .div_ceil(4)
                    .max(1),
            );
            let Some(scaled_upper) = cur_upper.checked_mul(f_cur) else {
                break;
            };
            cur_upper = scaled_upper;
            let mut overflowed = false;
            for v in cur_terms.values_mut() {
                if let Some(nv) = v.checked_mul(f_cur)
                    && nv.saturating_abs() <= MAX_CHAIN_COEFF
                {
                    *v = nv;
                } else {
                    overflowed = true;
                    break;
                }
            }
            if overflowed {
                break;
            }
            for v in cur_conts.values_mut() {
                if let Some(nv) = v.checked_mul(f_cur) {
                    *v = nv;
                } else {
                    overflowed = true;
                    break;
                }
            }
            if overflowed {
                break;
            }
            for (_, w) in &mut cur_rows {
                if let Some(nw) = w.checked_mul(f_cur) {
                    *w = nw;
                } else {
                    overflowed = true;
                    break;
                }
            }
            if overflowed {
                break;
            }
        }

        *work = work.saturating_add(
            u64::try_from(
                next_base
                    .derivation
                    .len()
                    .saturating_add(next_base.rows.len()),
            )
            .unwrap_or(1)
            .div_ceil(4)
            .max(1),
        );
        let Some(next_rhs_scaled) = next_base.derivation.upper().checked_mul(f_next) else {
            break;
        };
        let Some(next_upper) = cur_upper.checked_add(next_rhs_scaled) else {
            break;
        };
        cur_upper = next_upper;

        let mut combine_ok = true;
        for &(rp, w) in &next_base.rows {
            if let Some(nw) = w.checked_mul(f_next) {
                cur_rows.push((rp, nw));
            } else {
                combine_ok = false;
                break;
            }
        }
        if !combine_ok {
            break;
        }
        for (col, coeff) in next_base.derivation.terms() {
            let Some(delta) = coeff.checked_mul(f_next) else {
                combine_ok = false;
                break;
            };
            let Some(next_c) = cur_terms.get(&col).copied().unwrap_or(0).checked_add(delta) else {
                combine_ok = false;
                break;
            };
            if next_c.saturating_abs() > MAX_CHAIN_COEFF {
                combine_ok = false;
                break;
            }
            let is_cont = is_linking_col(env, idx.nonzero_obj, col);
            if next_c == 0 {
                cur_terms.remove(&col);
                if is_cont {
                    cur_conts.remove(&col);
                }
            } else {
                cur_terms.insert(col, next_c);
                if is_cont {
                    cur_conts.insert(col, next_c);
                }
            }
        }
        if !combine_ok || cur_conts.contains_key(&link_col) {
            break;
        }
        cur_val = joined_val;

        if cur_conts.is_empty() {
            let _ = try_record_conservation_base(
                env,
                ChainState {
                    terms: &cur_terms,
                    upper: cur_upper,
                    rows: &cur_rows,
                    validity: cur_val,
                },
                [None, None],
                work,
                candidates,
            );
            break;
        }

        let start_col_opt = seed.endpoint.map(|(c, _, _)| c);
        let mut start_sub: Option<EndpointSub> = None;
        let mut other_conts: Vec<(column::Id, i128)> = Vec::with_capacity(cur_conts.len());
        for (&c, &v) in &cur_conts {
            if Some(c) == start_col_opt
                && let Some((_, side_s, bound_s)) = seed.endpoint
            {
                let sign_ok = (v > 0 && side_s == domain::Side::Lower)
                    || (v < 0 && side_s == domain::Side::Upper);
                if !sign_ok {
                    // Start endpoint re-appeared with an incompatible sign; cannot substitute tightly.
                    return;
                }
                start_sub = Some(EndpointSub {
                    col: c,
                    coeff: v,
                    side: side_s,
                    bound: bound_s,
                });
            } else {
                other_conts.push((c, v));
            }
        }

        match other_conts.as_slice() {
            [] => {
                if start_sub.is_some() {
                    let _ = try_record_conservation_base(
                        env,
                        ChainState {
                            terms: &cur_terms,
                            upper: cur_upper,
                            rows: &cur_rows,
                            validity: cur_val,
                        },
                        [start_sub, None],
                        work,
                        candidates,
                    );
                }
                break;
            }
            [(z_k, c_k)] => {
                if let Some((side_k, bound_k)) = matching_bound_for_coeff(env, *z_k, *c_k) {
                    let end_sub = EndpointSub {
                        col: *z_k,
                        coeff: *c_k,
                        side: side_k,
                        bound: bound_k,
                    };
                    if try_record_conservation_base(
                        env,
                        ChainState {
                            terms: &cur_terms,
                            upper: cur_upper,
                            rows: &cur_rows,
                            validity: cur_val,
                        },
                        [start_sub, Some(end_sub)],
                        work,
                        candidates,
                    ) {
                        break;
                    }
                }
                if idx.cont_occ.get(z_k).is_some_and(|occ| occ.len() == 2) {
                    link_col = *z_k;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
}

fn try_record_conservation_base(
    env: &separate::SeparationEnv<'_>,
    state: ChainState<'_>,
    subs: [Option<EndpointSub>; 2],
    work: &mut u64,
    candidates: &mut ChainCandidateMap,
) -> bool {
    let mut upper = state.upper;
    let mut validity = state.validity;
    let rows = state.rows;
    let cur_terms = state.terms;
    for sub in subs.into_iter().flatten() {
        let Some(delta) = sub.coeff.checked_mul(i128::from(sub.bound)) else {
            return false;
        };
        let Some(next_upper) = upper.checked_sub(delta) else {
            return false;
        };
        upper = next_upper;
        if !separate::column_bound_is_global(env.model.problem, sub.col, sub.side, sub.bound) {
            let Some(joined) =
                separate::join_validity(validity, env.scope.validity, env.scope.lineage)
            else {
                return false;
            };
            validity = joined;
        }
    }

    if i64::try_from(upper).is_err() {
        return false;
    }

    let mut terms: Vec<(column::Id, i128)> = Vec::with_capacity(cur_terms.len());
    let mut min_abs = u128::MAX;
    let mut max_abs = 0_u128;
    let mut act = 0.0_f64;

    for (&col, &coeff) in cur_terms {
        if subs.iter().flatten().any(|sub| sub.col == col) {
            continue;
        }
        if coeff == 0 || i64::try_from(coeff).is_err() {
            return false;
        }
        let mag = coeff.unsigned_abs();
        min_abs = min_abs.min(mag);
        max_abs = max_abs.max(mag);
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        act += (coeff as f64) * val;
        terms.push((col, coeff));
    }
    *work = work.saturating_add(u64::try_from(terms.len()).unwrap_or(1).div_ceil(4).max(1));

    if terms.len() < 2 || min_abs == 0 || (max_abs / min_abs) > MAX_CONSERVATION_DYNAMISM {
        return false;
    }
    let slack = ((upper as f64) - act).max(0.0);
    if !slack.is_finite() || slack >= CONSERVATION_SLACK_CAP {
        return false;
    }
    let key = (terms.clone(), upper);
    let Some(deriv) = exact::Derivation::raw_exact(terms, upper) else {
        return false;
    };
    let row_len = rows.len();
    let cand = separate::BaseInequality::new(deriv, rows.to_vec(), validity);
    match candidates.get_mut(&key) {
        Some(existing) => {
            let new_global = matches!(validity.region(), validity::Region::Global);
            let old_global = matches!(existing.2.validity.region(), validity::Region::Global);
            let better = (new_global && !old_global)
                || (new_global == old_global
                    && (slack.total_cmp(&existing.0) == Ordering::Less
                        || (slack.total_cmp(&existing.0) == Ordering::Equal
                            && row_len < existing.1)));
            if better {
                *existing = (slack, row_len, cand);
            }
        }
        None => {
            candidates.insert(key, (slack, row_len, cand));
        }
    }

    true
}
