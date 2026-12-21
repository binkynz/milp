//! Mixed-integer column collection, indicator neighborhood expansion, and seed selection.

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, structure, trail};

use super::rows;
use super::scoring;
use crate::{row_eval, verify};

pub(super) fn collect_mixed_int_columns(
    km: &model::Model,
    scores: &rows::JumpScores,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<usize> {
    let cols = km.columns();
    let ncols = cols.len();
    // Flag-table allocation plus the final flag sweep (or integer fallback sweep).
    scoring::charge_dense_scan(frame, ncols.saturating_mul(2));
    let mut in_mixed = vec![false; ncols];
    let mut scan_ops = 0_usize;

    for (r, _) in km.linear_rows().iter().enumerate() {
        if scoring::charge_scan_backlog(frame, &mut scan_ops) {
            break;
        }
        let terms = km.linear_terms(r);
        // `any` plus the flagging loop: two reads per term.
        scan_ops = scan_ops.saturating_add(terms.len().max(1).saturating_mul(2));
        let has_cont = terms.iter().any(|t| {
            t.coeff != 0
                && cols
                    .get(t.column.slot())
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Continuous)
        });
        if !has_cont {
            continue;
        }
        for t in terms {
            let s = t.column.slot();
            if t.coeff != 0
                && scores.is_movable(s)
                && cols
                    .get(s)
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
                && let Some(flag) = in_mixed.get_mut(s)
            {
                *flag = true;
            }
        }
    }
    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        if scoring::charge_scan_backlog(frame, &mut scan_ops) {
            break;
        }
        let terms = km.indicator_terms(ind_slot);
        scan_ops = scan_ops.saturating_add(terms.len().max(1).saturating_mul(2));
        let has_cont = terms.iter().any(|t| {
            t.coeff != 0
                && cols
                    .get(t.column.slot())
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Continuous)
        });
        if !has_cont {
            continue;
        }
        let ls = ind.literal.slot();
        if scores.is_movable(ls)
            && cols
                .get(ls)
                .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
            && let Some(flag) = in_mixed.get_mut(ls)
        {
            *flag = true;
        }
        for t in terms {
            let s = t.column.slot();
            if t.coeff != 0
                && scores.is_movable(s)
                && cols
                    .get(s)
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
                && let Some(flag) = in_mixed.get_mut(s)
            {
                *flag = true;
            }
        }
    }
    scoring::charge_dense_scan(frame, scan_ops);

    let mut out: Vec<usize> = in_mixed
        .iter()
        .enumerate()
        .filter_map(|(c, &flag)| flag.then_some(c))
        .collect();
    if out.is_empty() {
        for (c, spec) in cols.iter().enumerate() {
            if spec.integrality == problem::column::Integrality::Integer && scores.is_movable(c) {
                out.push(c);
            }
        }
    }

    out
}

pub(super) fn gather_ind_neighbors(
    km: &model::Model,
    ind_slot: usize,
    exclude_col: usize,
    scores: &rows::JumpScores,
    visited: &mut rows::StampSet,
    out: &mut Vec<usize>,
) -> u64 {
    let mut ops = 0_u64;
    if let Some(ind) = km.indicators().get(ind_slot) {
        ops = ops.saturating_add(1);
        let lc = ind.literal.slot();
        if lc != exclude_col && scores.is_movable(lc) && visited.insert(lc) {
            out.push(lc);
        }
        for t in km.indicator_terms(ind_slot) {
            ops = ops.saturating_add(1);
            let c = t.column.slot();
            if c != exclude_col && scores.is_movable(c) && visited.insert(c) {
                out.push(c);
            }
        }
    }

    ops
}

pub(super) fn choose_best_seed(
    km: &model::Model,
    st: &structure::Structure,
    boxes: &[trail::ColBox],
    obj_coeffs: &[i64],
    relaxed: &[f64],
    has_relaxation: bool,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<i64> {
    let ncols = km.num_cols();
    let mut seed_primary = vec![0_i64; ncols];
    let mut seed_zero = vec![0_i64; ncols];
    let mut seed_cost = vec![0_i64; ncols];

    let mut col_ops = 0_u64;
    for (c, spec) in km.columns().iter().enumerate() {
        col_ops += 1;
        if col_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, 4);
            col_ops = 0;
            if frame.is_expired() {
                return seed_primary;
            }
        }
        let Some(cbox) = boxes.get(c) else {
            continue;
        };
        let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
        let locks = st.locks.get(spec.id);
        let p_val = if has_relaxation {
            let rx = relaxed.get(c).copied().unwrap_or(0.0);
            verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
        } else {
            verify::initial_integer_seed_in_box(cbox, obj_c, locks)
        };
        let z_base = verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0);
        let z_val = if obj_c == 0 && locks.up == 0 && locks.down > 0 {
            cbox.upper.finite().unwrap_or(z_base)
        } else if obj_c == 0 && locks.down == 0 && locks.up > 0 {
            cbox.lower.finite().unwrap_or(z_base)
        } else {
            z_base
        };
        let c_raw = if obj_c > 0 || (obj_c == 0 && locks.down == 0 && locks.up > 0) {
            cbox.lower.finite().unwrap_or(z_val)
        } else if obj_c < 0 || (obj_c == 0 && locks.up == 0 && locks.down > 0) {
            cbox.upper.finite().unwrap_or(z_val)
        } else {
            z_val
        };
        let c_val = verify::clamp_i64_to_box(cbox.lower, cbox.upper, c_raw);

        if let Some(dst) = seed_primary.get_mut(c) {
            *dst = p_val;
        }
        if let Some(dst) = seed_zero.get_mut(c) {
            *dst = z_val;
        }
        if let Some(dst) = seed_cost.get_mut(c) {
            *dst = c_val;
        }
    }
    let rem_col = col_ops.div_ceil(16);
    if rem_col > 0 {
        frame.record(clock::CounterFamily::Scan, rem_col);
    }

    if seed_primary == seed_zero && seed_zero == seed_cost {
        return seed_primary;
    }

    let cols = km.columns();
    let mut viols = [0_usize; 3];
    let mut term_ops = 0_u64;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            return seed_primary;
        }
        let terms = km.linear_terms(r);
        term_ops = term_ops.saturating_add(u64::try_from(terms.len().max(1)).unwrap_or(1));
        if term_ops >= 512 {
            frame.record(clock::CounterFamily::Scan, term_ops.div_ceil(8));
            term_ops = 0;
            if frame.is_expired() {
                return seed_primary;
            }
        }
        let mut acts = [0_i128; 3];
        let mut cont_min: Option<i128> = Some(0);
        let mut cont_max: Option<i128> = Some(0);
        let mut ovf = [false; 3];

        for term in terms {
            if term.coeff == 0 {
                continue;
            }
            let slot = term.column.slot();
            let Some(spec) = cols.get(slot) else {
                continue;
            };
            let c = i128::from(term.coeff);
            if spec.integrality == problem::column::Integrality::Integer {
                let vs = [
                    seed_primary.get(slot).copied().unwrap_or(0),
                    seed_zero.get(slot).copied().unwrap_or(0),
                    seed_cost.get(slot).copied().unwrap_or(0),
                ];
                for ((act_ref, ovf_ref), v) in acts.iter_mut().zip(ovf.iter_mut()).zip(vs) {
                    if !*ovf_ref {
                        if let Some(p) = c.checked_mul(i128::from(v))
                            && let Some(next) = act_ref.checked_add(p)
                        {
                            *act_ref = next;
                        } else {
                            *ovf_ref = true;
                        }
                    }
                }
            } else {
                let ep = |b: domain::Endpoint| match b {
                    domain::Endpoint::Finite(v) => c.checked_mul(i128::from(v)),
                    domain::Endpoint::Free => None,
                };
                let (b_lo, b_hi) = boxes
                    .get(slot)
                    .map_or((spec.lower, spec.upper), |b| (b.lower, b.upper));
                let (t_lo, t_hi) = if c > 0 {
                    (ep(b_lo), ep(b_hi))
                } else {
                    (ep(b_hi), ep(b_lo))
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
        let eff_lo = match (lo, cont_max) {
            (Some(l), Some(cm)) => Some(i128::from(l).saturating_sub(cm)),
            _ => None,
        };
        let eff_hi = match (hi, cont_min) {
            (Some(h), Some(cm)) => Some(i128::from(h).saturating_sub(cm)),
            _ => None,
        };
        for ((v_count, act), is_ovf) in viols.iter_mut().zip(acts).zip(ovf) {
            if is_ovf || row_eval::range_exact_violation_i128((eff_lo, eff_hi), act) > 0 {
                *v_count = v_count.saturating_add(1);
            }
        }
    }

    if term_ops > 0 {
        frame.record(clock::CounterFamily::Scan, term_ops.div_ceil(8).max(1));
    }
    if frame.is_expired() {
        return seed_primary;
    }

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.saturating_mul(3).div_ceil(16).max(1)).unwrap_or(1),
    );
    let obj_p = scoring::evaluate_i64_obj(obj_coeffs, &seed_primary);
    let obj_z = scoring::evaluate_i64_obj(obj_coeffs, &seed_zero);
    let obj_c = scoring::evaluate_i64_obj(obj_coeffs, &seed_cost);

    let candidates = [
        (viols[0], usize::from(!has_relaxation), obj_p, seed_primary),
        (viols[1], 1_usize, obj_z, seed_zero),
        (viols[2], usize::from(has_relaxation), obj_c, seed_cost),
    ];
    candidates
        .into_iter()
        .min_by_key(|&(v, pref, o, _)| (v, pref, o))
        .map_or_else(Vec::new, |(_, _, _, s)| s)
}

pub(super) struct LpFreeSeedCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) boxes: &'a [trail::ColBox],
    pub(super) obj_coeffs: &'a [i64],
    pub(super) seed_vals: &'a [i64],
    pub(super) pre_lp_seed: Option<&'a [i64]>,
    pub(super) rem_search: u64,
}

pub(super) fn select_lp_free_seed(
    ctx: &LpFreeSeedCtx<'_>,
    clock: &mut clock::DetClock,
) -> Option<Vec<i64>> {
    let ncols = ctx.boxes.len();
    let clamped_pre = ctx.pre_lp_seed.filter(|s| s.len() == ncols).map(|pre| {
        pre.iter()
            .zip(ctx.boxes.iter())
            .map(|(&v, b)| verify::clamp_i64_to_box(b.lower, b.upper, v))
            .collect::<Vec<i64>>()
    });
    if let Some(pre) = clamped_pre.filter(|p| p != ctx.seed_vals) {
        super::charge_clock_dense_scan(clock, ncols);
        return Some(pre);
    }
    let unrelaxed = verify::relaxation_values(ctx.km, None);
    let mut sframe = clock.push_frame_sub_ticks(ctx.rem_search.max(1));
    sframe.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
    );
    let lp_free = choose_best_seed(
        ctx.km,
        ctx.st,
        ctx.boxes,
        ctx.obj_coeffs,
        &unrelaxed,
        false,
        &mut sframe,
    );
    let _ = sframe.finish();
    if clock.is_frame_expired() || lp_free == ctx.seed_vals {
        return None;
    }
    Some(lp_free)
}

pub(super) fn collect_eq_zeros(
    km: &model::Model,
    vals: &[i64],
    inc: &row_eval::IncrementalRows,
    frame: &mut clock::ClockFrame<'_>,
) -> rows::EqZeroTable {
    let mut entries: Vec<(usize, i64)> = Vec::new();
    let mut rows: Vec<(usize, usize, usize)> = Vec::new();
    let cols = km.columns();
    // Range/violation test on every linear row, including the rows skipped below.
    scoring::charge_dense_scan(frame, km.num_linear());

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let (r_lo, r_hi) = row.range.bounds();
        let Some(rhs) = r_lo else {
            continue;
        };
        if r_hi != Some(rhs) || inc.linear_row_violation(r) != 0 {
            continue;
        }
        let terms = km.linear_terms(r);
        let start = entries.len();
        let mut scan_ops = 0_u64;
        for term in terms {
            scan_ops += 1;
            if scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                scan_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            let c = term.column.slot();
            let Some(spec) = cols.get(c) else {
                continue;
            };
            if spec.integrality != problem::column::Integrality::Integer || term.coeff == 0 {
                continue;
            }
            if vals.get(c).copied().unwrap_or(0) == 0 {
                entries.push((c, term.coeff));
            }
        }
        if scan_ops > 0 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
        }
        let len = entries.len().saturating_sub(start);
        if len >= 2 {
            rows.push((r, start, len));
        } else {
            entries.truncate(start);
        }
    }

    rows::EqZeroTable { entries, rows }
}
