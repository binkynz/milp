//! Box-corner seed evaluation for lock-based fixing heuristics.

use milp_core::{clock, domain, problem, util};
use milp_model::kernel::{model, structure, trail};

use crate::{row_eval, verify};

/// Most corners compared at once.
const MAX_CORNERS: usize = 5;

/// Scan operations charged at once while counting violations.
const SCAN_CHUNK: usize = 256;

/// The five corners of `boxes`: objective-guided, lower, upper, midpoint, and worst objective. Only
/// the objective-guided one when `frame` expires.
fn box_corners(
    km: &model::Model,
    st: &structure::Structure,
    obj_coeffs: &[i64],
    boxes: &[trail::ColBox],
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<Vec<i64>> {
    let ncols = km.num_cols();
    let mut corner_lower = Vec::with_capacity(ncols);
    let mut corner_upper = Vec::with_capacity(ncols);
    let mut corner_mid = Vec::with_capacity(ncols);
    let corner_obj_min = seed_vals_from_boxes(km, st, obj_coeffs, boxes);
    let mut corner_obj_max = Vec::with_capacity(ncols);
    // The objective-guided seed corner touches one entry per column.
    frame.record(
        clock::CounterFamily::Scan,
        util::sat_u64(corner_obj_min.len().max(1)),
    );

    let mut col_ops = 0_usize;
    for (c, spec) in km.columns().iter().enumerate() {
        if (c & 63) == 0 && frame.is_expired() {
            return vec![corner_obj_min];
        }
        col_ops = col_ops.saturating_add(1);
        if col_ops >= 64 {
            frame.record(
                clock::CounterFamily::Scan,
                util::sat_u64(col_ops.saturating_mul(4)),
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
            util::sat_u64(col_ops.saturating_mul(4)),
        );
    }

    vec![
        corner_obj_min,
        corner_lower,
        corner_upper,
        corner_mid,
        corner_obj_max,
    ]
}

/// Drops repeated corners, charging one entry walk per comparison.
fn unique_corners(
    corners: Vec<Vec<i64>>,
    ncols: usize,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<Vec<i64>> {
    let mut unique: Vec<Vec<i64>> = Vec::with_capacity(5);
    let mut compared = 0_usize;
    for cand in corners {
        compared = compared.saturating_add(unique.len());
        if !unique.contains(&cand) {
            unique.push(cand);
        }
    }
    // Each dedup comparison walks up to `ncols` entries.
    if compared > 0 {
        frame.record(
            clock::CounterFamily::Scan,
            util::sat_u64(compared.saturating_mul(ncols)),
        );
    }

    unique
}

/// Broken rows of each corner, exactly and with continuous columns widened to their bounds.
struct CornerViolations {
    exact: Vec<usize>,
    /// Empty on pure-integer models.
    widened: Vec<usize>,
}

/// Activities of one row at every corner; `None` after an overflow.
type CornerSums = [Option<i128>; MAX_CORNERS];

/// Adds `coeff` times column `slot` of each corner to its sum.
fn add_corner_terms(sums: &mut CornerSums, corners: &[Vec<i64>], slot: usize, coeff: i128) {
    for (sum, vals) in sums.iter_mut().zip(corners) {
        let val = i128::from(vals.get(slot).copied().unwrap_or(0));
        *sum = sum.and_then(|acc| acc.checked_add(coeff.checked_mul(val)?));
    }
}

/// Counts one more broken row for every corner whose sum lies outside `range`.
fn count_broken(counts: &mut [usize], sums: &CornerSums, range: (Option<i128>, Option<i128>)) {
    for (count, sum) in counts.iter_mut().zip(sums) {
        if sum.is_none_or(|act| row_eval::range_exact_violation_i128(range, act) > 0) {
            *count = count.saturating_add(1);
        }
    }
}

/// Smallest and largest contribution of a term over its column's model bounds.
fn term_bounds(spec: &model::ColumnSpec, coeff: i128) -> (Option<i128>, Option<i128>) {
    let ep = |b: domain::Endpoint| b.finite().and_then(|v| coeff.checked_mul(i128::from(v)));
    if coeff > 0 {
        (ep(spec.lower), ep(spec.upper))
    } else {
        (ep(spec.upper), ep(spec.lower))
    }
}

/// Adds two sums, `None` when either is unbounded or the result overflows.
fn add_bounded(a: Option<i128>, b: Option<i128>) -> Option<i128> {
    a?.checked_add(b?)
}

/// Counts the linear rows each corner breaks, leaving the scans not charged yet in `scanned_ops`.
fn count_linear_violations(
    km: &model::Model,
    corners: &[Vec<i64>],
    viols: &mut CornerViolations,
    scanned_ops: &mut usize,
    frame: &mut clock::ClockFrame<'_>,
) {
    let cols = km.columns();
    let has_cont = verify::has_continuous_columns(km);
    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let terms = km.linear_terms(r);
        *scanned_ops = scanned_ops.saturating_add(terms.len().max(1));
        let mut acts: CornerSums = [Some(0); MAX_CORNERS];
        let mut int_acts: CornerSums = [Some(0); MAX_CORNERS];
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
            add_corner_terms(&mut acts, corners, slot, c);
            if !has_cont {
                continue;
            }
            if spec.integrality == problem::column::Integrality::Integer {
                add_corner_terms(&mut int_acts, corners, slot, c);
            } else {
                let (t_lo, t_hi) = term_bounds(spec, c);
                cont_min = add_bounded(cont_min, t_lo);
                cont_max = add_bounded(cont_max, t_hi);
            }
        }

        let (lo, hi) = row.range.bounds();
        let (lo, hi) = (lo.map(i128::from), hi.map(i128::from));
        count_broken(&mut viols.exact, &acts, (lo, hi));
        let widen = |rhs: Option<i128>, cont: Option<i128>| Some(rhs?.saturating_sub(cont?));
        let widened = (widen(lo, cont_max), widen(hi, cont_min));
        count_broken(&mut viols.widened, &int_acts, widened);
        charge_full_chunk(scanned_ops, frame);
    }
}

/// Counts the cardinalities each corner breaks, continuing the batch in `scanned_ops`.
fn count_cardinality_violations(
    km: &model::Model,
    corners: &[Vec<i64>],
    viols: &mut CornerViolations,
    scanned_ops: &mut usize,
    frame: &mut clock::ClockFrame<'_>,
) {
    for (card_slot, card) in km.cardinalities().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let members = km.cardinality_columns(card_slot);
        *scanned_ops = scanned_ops.saturating_add(members.len().max(1));
        charge_full_chunk(scanned_ops, frame);
        let rhs = i128::from(card.rhs);
        for (idx, vals) in corners.iter().enumerate() {
            let sum = members.iter().fold(0_i128, |acc, cid| {
                acc.saturating_add(i128::from(vals.get(cid.slot()).copied().unwrap_or(0)))
            });
            let broken = match card.sense {
                problem::constraint::CardinalitySense::AtMost => sum > rhs,
                problem::constraint::CardinalitySense::AtLeast => sum < rhs,
                problem::constraint::CardinalitySense::Equal => sum != rhs,
            };
            if broken {
                for counts in [&mut viols.exact, &mut viols.widened] {
                    if let Some(count) = counts.get_mut(idx) {
                        *count = count.saturating_add(1);
                    }
                }
            }
        }
    }
}

/// Charges the scans in `ops` once they fill a chunk.
fn charge_full_chunk(ops: &mut usize, frame: &mut clock::ClockFrame<'_>) {
    if *ops >= SCAN_CHUNK {
        frame.record(clock::CounterFamily::Scan, util::sat_u64(*ops));
        *ops = 0;
    }
}

/// Corner of `boxes` that breaks the fewest rows, cheapest first among ties.
pub(super) fn evaluate_five_box_corners(
    km: &model::Model,
    st: &structure::Structure,
    obj_coeffs: &[i64],
    boxes: &[trail::ColBox],
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<i64> {
    let corners = box_corners(km, st, obj_coeffs, boxes, frame);
    let mut unique = unique_corners(corners, km.num_cols(), frame);
    if unique.len() <= 1 || frame.is_expired() {
        return unique.into_iter().next().unwrap_or_default();
    }

    let has_cont = verify::has_continuous_columns(km);
    let mut viols = CornerViolations {
        exact: vec![0; unique.len()],
        widened: vec![0; if has_cont { unique.len() } else { 0 }],
    };
    let mut scanned_ops = 0_usize;
    count_linear_violations(km, &unique, &mut viols, &mut scanned_ops, frame);
    count_cardinality_violations(km, &unique, &mut viols, &mut scanned_ops, frame);
    frame.record(
        clock::CounterFamily::Scan,
        util::sat_u64(scanned_ops.max(1)),
    );

    let mut best_idx = 0_usize;
    let mut best_key: Option<(usize, usize, i128, usize)> = None;
    for (idx, vals) in unique.iter().enumerate() {
        let uv = viols.exact.get(idx).copied().unwrap_or(usize::MAX);
        let wv = viols.widened.get(idx).copied().unwrap_or(uv);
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
