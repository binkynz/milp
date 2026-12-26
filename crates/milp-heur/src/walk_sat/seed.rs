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

/// Start values of one column: from the relaxation or the locks, near zero, and at the cheaper
/// bound.
fn column_seeds(
    cbox: &trail::ColBox,
    obj_c: i64,
    locks: structure::LockCounts,
    relaxed: Option<f64>,
) -> [i64; 3] {
    let primary = match relaxed {
        Some(rx) => verify::round_f64_in_box(cbox.lower, cbox.upper, rx),
        None => verify::initial_integer_seed_in_box(cbox, obj_c, locks),
    };
    let (lower, upper) = (cbox.lower.finite(), cbox.upper.finite());
    let only_up_free = locks.up == 0 && locks.down > 0;
    let only_down_free = locks.down == 0 && locks.up > 0;
    let z_base = verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0);
    let zero = if obj_c == 0 && only_up_free {
        upper.unwrap_or(z_base)
    } else if obj_c == 0 && only_down_free {
        lower.unwrap_or(z_base)
    } else {
        z_base
    };
    let cost = if obj_c > 0 || (obj_c == 0 && only_down_free) {
        lower.unwrap_or(zero)
    } else if obj_c < 0 || (obj_c == 0 && only_up_free) {
        upper.unwrap_or(zero)
    } else {
        zero
    };

    [
        primary,
        zero,
        verify::clamp_i64_to_box(cbox.lower, cbox.upper, cost),
    ]
}

/// Which of the three seeds violate linear row `r` whatever the continuous columns take in their
/// boxes. An activity that overflows counts as violated.
fn row_violations(
    km: &model::Model,
    boxes: &[trail::ColBox],
    seeds: &[Vec<i64>; 3],
    r: usize,
    range: domain::Range,
) -> [bool; 3] {
    let mut acts = [Some(0_i128); 3];
    let mut cont_min: Option<i128> = Some(0);
    let mut cont_max: Option<i128> = Some(0);
    for term in km.linear_terms(r) {
        if term.coeff == 0 {
            continue;
        }
        let slot = term.column.slot();
        let Some(spec) = km.columns().get(slot) else {
            continue;
        };
        let c = i128::from(term.coeff);
        if spec.integrality == problem::column::Integrality::Integer {
            for (act, seed) in acts.iter_mut().zip(seeds) {
                let v = i128::from(seed.get(slot).copied().unwrap_or(0));
                *act = act.and_then(|a| a.checked_add(c.checked_mul(v)?));
            }
            continue;
        }

        let ep = |b: domain::Endpoint| c.checked_mul(i128::from(b.finite()?));
        let (b_lo, b_hi) = boxes
            .get(slot)
            .map_or((spec.lower, spec.upper), |b| (b.lower, b.upper));
        let (t_lo, t_hi) = if c > 0 {
            (ep(b_lo), ep(b_hi))
        } else {
            (ep(b_hi), ep(b_lo))
        };
        cont_min = cont_min.zip(t_lo).and_then(|(a, b)| a.checked_add(b));
        cont_max = cont_max.zip(t_hi).and_then(|(a, b)| a.checked_add(b));
    }

    let (lo, hi) = range.bounds();
    let slack = |side: Option<i64>, cont: Option<i128>| {
        side.zip(cont)
            .map(|(s, cm)| i128::from(s).saturating_sub(cm))
    };
    let eff_range = (slack(lo, cont_max), slack(hi, cont_min));
    acts.map(|act| act.is_none_or(|a| row_eval::range_exact_violation_i128(eff_range, a) > 0))
}

/// Violated linear rows of each seed; `None` when the frame expires.
fn count_violations(
    km: &model::Model,
    boxes: &[trail::ColBox],
    seeds: &[Vec<i64>; 3],
    frame: &mut clock::ClockFrame<'_>,
) -> Option<[usize; 3]> {
    let mut viols = [0_usize; 3];
    let mut term_ops = 0_u64;
    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            return None;
        }
        let len = km.linear_terms(r).len().max(1);
        term_ops = term_ops.saturating_add(u64::try_from(len).unwrap_or(1));
        if term_ops >= 512 {
            frame.record(clock::CounterFamily::Scan, term_ops.div_ceil(8));
            term_ops = 0;
            if frame.is_expired() {
                return None;
            }
        }
        let violated = row_violations(km, boxes, seeds, r, row.range);
        for (count, is_violated) in viols.iter_mut().zip(violated) {
            *count = count.saturating_add(usize::from(is_violated));
        }
    }
    if term_ops > 0 {
        frame.record(clock::CounterFamily::Scan, term_ops.div_ceil(8).max(1));
    }

    (!frame.is_expired()).then_some(viols)
}

/// The seed that violates the fewest linear rows, ties to the preferred one and then the cheaper.
/// A frame that expires first leaves the relaxation or lock seed, possibly partly filled.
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
    let mut seeds = [vec![0_i64; ncols], vec![0_i64; ncols], vec![0_i64; ncols]];
    let mut col_ops = 0_u64;
    for (c, spec) in km.columns().iter().enumerate() {
        col_ops += 1;
        if col_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, 4);
            col_ops = 0;
            if frame.is_expired() {
                let [primary, ..] = seeds;
                return primary;
            }
        }
        let Some(cbox) = boxes.get(c) else {
            continue;
        };
        let values = column_seeds(
            cbox,
            obj_coeffs.get(c).copied().unwrap_or(0),
            st.locks.get(spec.id),
            has_relaxation.then(|| relaxed.get(c).copied().unwrap_or(0.0)),
        );
        for (seed, value) in seeds.iter_mut().zip(values) {
            if let Some(dst) = seed.get_mut(c) {
                *dst = value;
            }
        }
    }
    let rem_col = col_ops.div_ceil(16);
    if rem_col > 0 {
        frame.record(clock::CounterFamily::Scan, rem_col);
    }

    let all_equal = seeds.iter().zip(seeds.iter().skip(1)).all(|(a, b)| a == b);
    let viols = if all_equal {
        None
    } else {
        count_violations(km, boxes, &seeds, frame)
    };
    let Some(viols) = viols else {
        let [primary, ..] = seeds;
        return primary;
    };

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.saturating_mul(3).div_ceil(16).max(1)).unwrap_or(1),
    );
    let preference = [usize::from(!has_relaxation), 1, usize::from(has_relaxation)];
    viols
        .into_iter()
        .zip(preference)
        .zip(seeds)
        .min_by_key(|((viol, pref), seed)| {
            (*viol, *pref, scoring::evaluate_i64_obj(obj_coeffs, seed))
        })
        .map_or_else(Vec::new, |(_, seed)| seed)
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
