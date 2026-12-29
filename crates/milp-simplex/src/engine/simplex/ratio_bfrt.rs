//! Linear-time deterministic median-of-3 quickselect partitioning for dual BFRT ratio tests.

use milp_core::util::f64_min;

use super::ratio::DualCandidate;

/// Linear-time deterministic median-of-3 quickselect partitioning isolating the active BFRT
/// prefix `0..active_end` while preserving the exact suffix `relaxed_floor` minimum over the
/// discarded tail `active_end..`.
pub(super) fn partition_dual_bfrt(
    cands: &mut [DualCandidate],
    threshold: usize,
    excess: f64,
    primal_tol: f64,
) -> (usize, f64) {
    let mut lo = 0_usize;
    let mut hi = cands.len();
    let mut rem_slope = excess;
    let mut tail_floor = f64::INFINITY;
    while hi.saturating_sub(lo) > threshold {
        let mid_idx = lo + (hi - lo) / 2;
        let (Some(a), Some(b), Some(c)) = (
            cands.get(lo).map(|x| x.ratio),
            cands.get(mid_idx).map(|x| x.ratio),
            cands.get(hi - 1).map(|x| x.ratio),
        ) else {
            break;
        };
        let pivot = if a.total_cmp(&b).is_le() {
            if b.total_cmp(&c).is_le() {
                b
            } else if a.total_cmp(&c).is_le() {
                c
            } else {
                a
            }
        } else if a.total_cmp(&c).is_le() {
            a
        } else if b.total_cmp(&c).is_le() {
            c
        } else {
            b
        };
        let Some(slice) = cands.get_mut(lo..hi) else {
            break;
        };
        let (mut lt, mut i, mut gt) = (0_usize, 0_usize, slice.len());
        while i < gt {
            let Some(item) = slice.get(i) else {
                break;
            };
            let cmp = item.ratio.total_cmp(&pivot);
            if cmp.is_lt() {
                slice.swap(lt, i);
                lt += 1;
                i += 1;
            } else if cmp.is_gt() {
                gt -= 1;
                slice.swap(i, gt);
            } else {
                i += 1;
            }
        }
        let eq_end = lo + gt;
        let left_end = lo + lt;
        let mut left_slope = 0.0_f64;
        for cand in cands.iter().take(left_end).skip(lo) {
            left_slope = cand.width.map_or(f64::INFINITY, |w| {
                if left_slope.is_infinite() {
                    f64::INFINITY
                } else {
                    left_slope + w * cand.oriented.abs()
                }
            });
        }
        if (rem_slope - left_slope).total_cmp(&primal_tol).is_le() {
            for cand in cands.iter().take(hi).skip(left_end) {
                tail_floor = f64_min(tail_floor, cand.relaxed_floor);
            }
            hi = left_end;
            continue;
        }
        let mut band_slope = left_slope;
        for cand in cands.iter().take(eq_end).skip(left_end) {
            band_slope = cand.width.map_or(f64::INFINITY, |w| {
                if band_slope.is_infinite() {
                    f64::INFINITY
                } else {
                    band_slope + w * cand.oriented.abs()
                }
            });
        }
        if (rem_slope - band_slope).total_cmp(&primal_tol).is_le() {
            for cand in cands.iter().take(hi).skip(eq_end) {
                tail_floor = f64_min(tail_floor, cand.relaxed_floor);
            }
            return (eq_end, tail_floor);
        }
        rem_slope -= band_slope;
        lo = eq_end;
    }
    (hi, tail_floor)
}
