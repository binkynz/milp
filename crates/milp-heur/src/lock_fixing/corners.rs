//! Box-corner seed evaluation for lock-based fixing heuristics.

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, structure, trail};

use crate::{row_eval, verify};

pub(super) fn evaluate_five_box_corners(
    km: &model::Model,
    st: &structure::Structure,
    obj_coeffs: &[i64],
    boxes: &[trail::ColBox],
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<i64> {
    let ncols = km.num_cols();
    let mut corner_lower = Vec::with_capacity(ncols);
    let mut corner_upper = Vec::with_capacity(ncols);
    let mut corner_mid = Vec::with_capacity(ncols);
    let corner_obj_min = seed_vals_from_boxes(km, st, obj_coeffs, boxes);
    let mut corner_obj_max = Vec::with_capacity(ncols);
    // The objective-guided seed corner touches one entry per column.
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(corner_obj_min.len().max(1)).unwrap_or(u64::MAX),
    );

    let mut col_ops = 0_usize;
    for (c, spec) in km.columns().iter().enumerate() {
        if (c & 63) == 0 && frame.is_expired() {
            return corner_obj_min;
        }
        col_ops = col_ops.saturating_add(1);
        if col_ops >= 64 {
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(col_ops.saturating_mul(4)).unwrap_or(u64::MAX),
            );
            col_ops = 0;
        }
        let Some(cbox) = boxes.get(c) else {
            corner_lower.push(0);
            corner_upper.push(0);
            corner_mid.push(0);
            corner_obj_max.push(0);
            continue;
        };
        let zero_clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0);
        let lo_val = cbox.lower.finite().unwrap_or(zero_clamped);
        let hi_val = cbox.upper.finite().unwrap_or(zero_clamped);
        let mid_val = match (cbox.lower.finite(), cbox.upper.finite()) {
            (Some(lo), Some(hi)) => ((i128::from(lo) + i128::from(hi)) / 2) as i64,
            _ => zero_clamped,
        };
        let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
        let locks = st.locks.get(spec.id);
        let obj_max_val = if obj_c > 0 || (obj_c == 0 && locks.down < locks.up) {
            hi_val
        } else if obj_c < 0 || locks.up < locks.down {
            lo_val
        } else {
            zero_clamped
        };
        corner_lower.push(lo_val);
        corner_upper.push(hi_val);
        corner_mid.push(mid_val);
        corner_obj_max.push(obj_max_val);
    }
    if col_ops > 0 {
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(col_ops.saturating_mul(4)).unwrap_or(u64::MAX),
        );
    }

    let mut unique: Vec<Vec<i64>> = Vec::with_capacity(5);
    let mut compared = 0_usize;
    for cand in [
        corner_obj_min,
        corner_lower,
        corner_upper,
        corner_mid,
        corner_obj_max,
    ] {
        compared = compared.saturating_add(unique.len());
        if !unique.contains(&cand) {
            unique.push(cand);
        }
    }
    // Each dedup comparison walks up to `ncols` entries.
    if compared > 0 {
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(compared.saturating_mul(ncols)).unwrap_or(u64::MAX),
        );
    }
    if unique.len() <= 1 || frame.is_expired() {
        return unique.into_iter().next().unwrap_or_default();
    }

    let k = unique.len();
    let cols = km.columns();
    let mut unwidened_viols = vec![0_usize; k];
    let mut widened_viols = vec![0_usize; k];
    let has_cont = verify::has_continuous_columns(km);
    let mut scanned_ops = 0_usize;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let terms = km.linear_terms(r);
        scanned_ops = scanned_ops.saturating_add(terms.len().max(1));
        let mut acts = [0_i128; 5];
        let mut ovf = [false; 5];
        let mut int_acts = [0_i128; 5];
        let mut int_ovf = [false; 5];
        let mut cont_min: Option<i128> = Some(0);
        let mut cont_max: Option<i128> = Some(0);

        for term in terms {
            if term.coeff == 0 {
                continue;
            }
            let slot = term.column.slot();
            let Some(spec) = cols.get(slot) else {
                continue;
            };
            let c = i128::from(term.coeff);
            let is_int = !has_cont || spec.integrality == problem::column::Integrality::Integer;
            for idx in 0..k {
                let v = unique
                    .get(idx)
                    .and_then(|vec| vec.get(slot))
                    .copied()
                    .unwrap_or(0);
                if let Some(a_ref) = acts.get_mut(idx)
                    && let Some(o_ref) = ovf.get_mut(idx)
                    && !*o_ref
                {
                    if let Some(prod) = c.checked_mul(i128::from(v))
                        && let Some(next) = a_ref.checked_add(prod)
                    {
                        *a_ref = next;
                    } else {
                        *o_ref = true;
                    }
                }
                if is_int
                    && let Some(ia_ref) = int_acts.get_mut(idx)
                    && let Some(io_ref) = int_ovf.get_mut(idx)
                    && !*io_ref
                {
                    if let Some(prod) = c.checked_mul(i128::from(v))
                        && let Some(next) = ia_ref.checked_add(prod)
                    {
                        *ia_ref = next;
                    } else {
                        *io_ref = true;
                    }
                }
            }
            if !is_int {
                let ep = |b: domain::Endpoint| match b {
                    domain::Endpoint::Finite(v) => c.checked_mul(i128::from(v)),
                    domain::Endpoint::Free => None,
                };
                let (t_lo, t_hi) = if c > 0 {
                    (ep(spec.lower), ep(spec.upper))
                } else {
                    (ep(spec.upper), ep(spec.lower))
                };
                cont_min = match (cont_min, t_lo) {
                    (Some(a), Some(b)) => a.checked_add(b),
                    _ => None,
                };
                cont_max = match (cont_max, t_hi) {
                    (Some(a), Some(b)) => a.checked_add(b),
                    _ => None,
                };
            }
        }

        let (lo, hi) = row.range.bounds();
        let exact_range = (lo.map(i128::from), hi.map(i128::from));
        let widened_lo = match (lo, cont_max) {
            (Some(l), Some(cm)) => Some(i128::from(l).saturating_sub(cm)),
            _ => None,
        };
        let widened_hi = match (hi, cont_min) {
            (Some(h), Some(cm)) => Some(i128::from(h).saturating_sub(cm)),
            _ => None,
        };
        for idx in 0..k {
            let is_ovf = ovf.get(idx).copied().unwrap_or(true);
            let act = acts.get(idx).copied().unwrap_or(0);
            if (is_ovf || row_eval::range_exact_violation_i128(exact_range, act) > 0)
                && let Some(vc) = unwidened_viols.get_mut(idx)
            {
                *vc = vc.saturating_add(1);
            }
            if has_cont {
                let is_iovf = int_ovf.get(idx).copied().unwrap_or(true);
                let iact = int_acts.get(idx).copied().unwrap_or(0);
                if (is_iovf
                    || row_eval::range_exact_violation_i128((widened_lo, widened_hi), iact) > 0)
                    && let Some(vc) = widened_viols.get_mut(idx)
                {
                    *vc = vc.saturating_add(1);
                }
            }
        }
        if scanned_ops >= 256 {
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(scanned_ops.max(1)).unwrap_or(u64::MAX),
            );
            scanned_ops = 0;
        }
    }

    for (card_slot, card) in km.cardinalities().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let members = km.cardinality_columns(card_slot);
        scanned_ops = scanned_ops.saturating_add(members.len().max(1));
        if scanned_ops >= 256 {
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(scanned_ops.max(1)).unwrap_or(u64::MAX),
            );
            scanned_ops = 0;
        }
        let mut ones = [0_i128; 5];
        for cid in members {
            let slot = cid.slot();
            for idx in 0..k {
                let v = unique
                    .get(idx)
                    .and_then(|vec| vec.get(slot))
                    .copied()
                    .unwrap_or(0);
                if let Some(o_ref) = ones.get_mut(idx) {
                    *o_ref = o_ref.saturating_add(i128::from(v));
                }
            }
        }
        let rhs = i128::from(card.rhs);
        for idx in 0..k {
            let sum = ones.get(idx).copied().unwrap_or(0);
            let broken = match card.sense {
                problem::constraint::CardinalitySense::AtMost => sum > rhs,
                problem::constraint::CardinalitySense::AtLeast => sum < rhs,
                problem::constraint::CardinalitySense::Equal => sum != rhs,
            };
            if broken {
                if let Some(vc) = unwidened_viols.get_mut(idx) {
                    *vc = vc.saturating_add(1);
                }
                if has_cont && let Some(vc) = widened_viols.get_mut(idx) {
                    *vc = vc.saturating_add(1);
                }
            }
        }
    }

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(scanned_ops.max(1)).unwrap_or(u64::MAX),
    );

    let mut best_idx = 0_usize;
    let mut best_key: Option<(usize, usize, i128, usize)> = None;
    for (idx, vals) in unique.iter().enumerate() {
        let uv = unwidened_viols.get(idx).copied().unwrap_or(usize::MAX);
        let wv = if has_cont {
            widened_viols.get(idx).copied().unwrap_or(usize::MAX)
        } else {
            uv
        };
        let obj: i128 = obj_coeffs
            .iter()
            .zip(vals.iter())
            .fold(0_i128, |acc, (&c, &v)| {
                acc.saturating_add(i128::from(c).saturating_mul(i128::from(v)))
            });
        let key = (uv.min(wv), uv, obj, idx);
        if best_key.is_none_or(|bk| key < bk) {
            best_key = Some(key);
            best_idx = idx;
        }
    }

    unique.swap_remove(best_idx)
}

pub(super) fn seed_vals_from_boxes(
    km: &model::Model,
    st: &structure::Structure,
    obj_coeffs: &[i64],
    boxes: &[trail::ColBox],
) -> Vec<i64> {
    let mut vals = vec![0_i64; km.num_cols()];
    for (c, spec) in km.columns().iter().enumerate() {
        let Some(cbox) = boxes.get(c) else {
            continue;
        };
        let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
        if let Some(target) = vals.get_mut(c) {
            *target = verify::initial_integer_seed_in_box(cbox, obj_c, st.locks.get(spec.id));
        }
    }

    vals
}
