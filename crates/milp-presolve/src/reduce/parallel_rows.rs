//! Parallel row normalization, side interval merging, and replay support.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, problem, util};
use milp_exact::integer;

use crate::{math, record, replay, working};

type RowTermSignature = Vec<(u32, i64)>;

#[derive(Clone, Copy)]
struct ParallelRowEntry {
    row_idx: usize,
    flip_sign: bool,
    scale_abs: i128,
}

/// Detects parallel rows having proportional normalized terms, merges their side intervals
/// `max(lo)`..`min(hi)` cleanly, and retires redundant absorbed rows.
pub(crate) fn merge_parallel_rows(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut buckets: BTreeMap<RowTermSignature, Vec<ParallelRowEntry>> = BTreeMap::new();

    for (r_idx, row) in ws.form.rows.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !replay::ops::is_open_linear_row(row) || row.terms.is_empty() {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            util::sat_u64(row.terms.len()),
        );
        if let Some((sig, entry)) = normalized_row_signature(&row.terms, r_idx) {
            buckets.entry(sig).or_default().push(entry);
        }
    }

    let mut progress = false;
    for group in buckets.into_values() {
        if group.len() < 2 {
            continue;
        }
        let Some(&keeper) = group.first() else {
            continue;
        };
        let keeper_idx = keeper.row_idx;
        let keep_flip = keeper.flip_sign;
        let keep_scale = keeper.scale_abs;
        let keeper_id = ws.form.rows.get(keeper_idx).and_then(|r| r.orig_id);

        for &other in group.iter().skip(1) {
            let other_idx = other.row_idx;
            let other_flip = other.flip_sign;
            let other_scale = other.scale_abs;
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            // Rewrite `other` sides in keeper's sign/scale coordinates safely using LCM or cross multiplication:
            let (Some(k_row), Some(o_row)) = (
                ws.form.rows.get(keeper_idx).cloned(),
                ws.form.rows.get(other_idx).cloned(),
            ) else {
                continue;
            };
            if !replay::ops::is_open_linear_row(&k_row) || !replay::ops::is_open_linear_row(&o_row)
            {
                continue;
            }
            let same_sign = keep_flip == other_flip;
            let Some((scaled_lo, scaled_hi)) = rescale_parallel_sides(
                o_row.lower,
                o_row.upper,
                same_sign,
                keep_scale,
                other_scale,
            ) else {
                continue;
            };
            progress |= absorb_parallel_row(
                ws,
                (keeper_idx, keeper_id),
                (other_idx, o_row.orig_id),
                (scaled_lo, scaled_hi),
                working::RecordLog::Emit,
            )?;
        }
    }

    Ok(progress)
}

pub(super) fn rescale_parallel_sides(
    lower: Option<i128>,
    upper: Option<i128>,
    same_sign: bool,
    keep_scale: i128,
    other_scale: i128,
) -> Option<(Option<i128>, Option<i128>)> {
    let (o_lo, o_hi) = if same_sign {
        (lower, upper)
    } else {
        let neg_lo = match upper {
            Some(u) => Some(u.checked_neg()?),
            None => None,
        };
        let neg_hi = match lower {
            Some(l) => Some(l.checked_neg()?),
            None => None,
        };
        (neg_lo, neg_hi)
    };
    if other_scale == keep_scale {
        return Some((o_lo, o_hi));
    }
    let scale_side = |side: Option<i128>| -> Option<Option<i128>> {
        match side {
            None => Some(None),
            Some(v) => {
                let prod = v.checked_mul(keep_scale)?;
                if prod.checked_rem(other_scale)? != 0 {
                    return None;
                }
                Some(Some(prod.checked_div(other_scale)?))
            }
        }
    };
    Some((scale_side(o_lo)?, scale_side(o_hi)?))
}

fn resolve_row_ref(
    ws: &working::Working,
    r_idx: usize,
    orig_id: Option<problem::constraint::Id>,
) -> Option<record::RowRef> {
    orig_id.map(record::RowRef::Original).or_else(|| {
        ws.form
            .row_to_synthetic
            .get(&r_idx)
            .copied()
            .map(record::RowRef::Synthetic)
    })
}

fn absorb_parallel_row(
    ws: &mut working::Working,
    (keeper_idx, keeper_id): (usize, Option<problem::constraint::Id>),
    (other_idx, other_id): (usize, Option<problem::constraint::Id>),
    (o_lo, o_hi): (Option<i128>, Option<i128>),
    log: working::RecordLog,
) -> Result<bool, record::Contradiction> {
    let k_ref = resolve_row_ref(ws, keeper_idx, keeper_id);
    let o_ref = resolve_row_ref(ws, other_idx, other_id);
    let conflict_ref = keeper_id
        .or(other_id)
        .map(record::RowRef::Original)
        .or(k_ref)
        .or(o_ref)
        .or_else(|| ws.row_ref(keeper_idx))
        .or_else(|| ws.row_ref(other_idx))
        .unwrap_or(record::RowRef::Synthetic(u32::MAX));
    let Some(k_row) = ws.form.rows.get_mut(keeper_idx) else {
        return Ok(false);
    };
    let next_lo = match (k_row.lower, o_lo) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let next_hi = match (k_row.upper, o_hi) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    if let (Some(l), Some(u)) = (next_lo, next_hi)
        && l > u
    {
        let c = record::Contradiction::Row {
            row: conflict_ref,
            least: l,
            most: u,
        };
        ws.record_contradiction(c.clone());
        return Err(c);
    }
    if next_lo.is_some_and(|v| !math::side_fits(v)) || next_hi.is_some_and(|v| !math::side_fits(v))
    {
        return Ok(false);
    }
    k_row.lower = next_lo;
    k_row.upper = next_hi;

    if ws.retire_row(other_idx) {
        ws.log.counts.rows_removed = ws.log.counts.rows_removed.saturating_add(1);
    }
    if matches!(log, working::RecordLog::Emit) {
        match (k_ref, o_ref) {
            (Some(record::RowRef::Original(into)), Some(record::RowRef::Original(absorbed))) => {
                ws.log
                    .records
                    .push(record::Record::RowMerged { into, absorbed });
            }
            (Some(into), Some(absorbed)) => {
                ws.log
                    .records
                    .push(record::Record::SyntheticRowMerged { into, absorbed });
            }
            _ => {}
        }
    }
    ws.mark_row_dirty(keeper_idx);

    Ok(true)
}

pub(crate) fn replay_merge_parallel_rows(
    ws: &mut working::Working,
    keeper_idx: usize,
    other_idx: usize,
) -> Result<bool, record::Contradiction> {
    let (Some(k_row), Some(o_row)) = (
        ws.form.rows.get(keeper_idx).cloned(),
        ws.form.rows.get(other_idx).cloned(),
    ) else {
        return Ok(false);
    };
    if !replay::ops::is_open_linear_row(&k_row) || !replay::ops::is_open_linear_row(&o_row) {
        return Ok(false);
    }
    let (Some((k_sig, k_ent)), Some((o_sig, o_ent))) = (
        normalized_row_signature(&k_row.terms, keeper_idx),
        normalized_row_signature(&o_row.terms, other_idx),
    ) else {
        return Ok(false);
    };
    if k_sig != o_sig {
        return Ok(false);
    }
    let same_sign = k_ent.flip_sign == o_ent.flip_sign;
    let Some((scaled_lo, scaled_hi)) = rescale_parallel_sides(
        o_row.lower,
        o_row.upper,
        same_sign,
        k_ent.scale_abs,
        o_ent.scale_abs,
    ) else {
        return Ok(false);
    };
    absorb_parallel_row(
        ws,
        (keeper_idx, None),
        (other_idx, None),
        (scaled_lo, scaled_hi),
        working::RecordLog::Suppress,
    )
}

/// Folds the fixed terms that keep two rows from being parallel, leaving shared proportional
/// terms in place even when they are fixed.
///
/// Presolve folds fixed columns without logging it, so a merge may predate later fixings that
/// replay already sees. Folding every fixed column would go past the merged state: it can empty
/// both rows, or drop a term that a later substitution record still refers to.
pub(crate) fn fold_terms_blocking_merge(
    ws: &mut working::Working,
    keeper_idx: usize,
    other_idx: usize,
) {
    let (Some(k_row), Some(o_row)) = (ws.form.rows.get(keeper_idx), ws.form.rows.get(other_idx))
    else {
        return;
    };
    let other_coeffs: BTreeMap<u32, i64> = o_row.terms.iter().copied().collect();
    let mut by_ratio: BTreeMap<(i128, i128), BTreeSet<u32>> = BTreeMap::new();
    let mut free_ratio = None;
    for &(slot, a) in &k_row.terms {
        let Some(&b) = other_coeffs.get(&slot) else {
            continue;
        };
        let g = i128::from(integer::gcd_u64(a.unsigned_abs(), b.unsigned_abs()));
        if a == 0 || b == 0 || g == 0 {
            continue;
        }
        let g = if b < 0 { -g } else { g };
        let ratio = (i128::from(a) / g, i128::from(b) / g);
        if ws.fixed_value(slot).is_none() {
            free_ratio = Some(ratio);
        }
        by_ratio.entry(ratio).or_default().insert(slot);
    }
    // A free shared column forces the ratio; otherwise keep the widest proportional support.
    let kept = match free_ratio {
        Some(ratio) => by_ratio.remove(&ratio),
        None => by_ratio.into_values().rev().max_by_key(BTreeSet::len),
    };
    let Some(kept) = kept else {
        return;
    };
    for r_idx in [keeper_idx, other_idx] {
        // An unrepresentable fold leaves the row unchanged, and the merge is then rejected.
        let _ = ws.fold_fixed_row_terms_where(r_idx, |slot| !kept.contains(&slot));
    }
}

fn normalized_row_signature(
    terms: &[(u32, i64)],
    row_idx: usize,
) -> Option<(RowTermSignature, ParallelRowEntry)> {
    let first = terms.first()?;
    let flip = first.1 < 0;
    let mut g = 0_u64;
    for &(_, a) in terms {
        g = integer::gcd_u64(g, a.unsigned_abs());
    }
    if g == 0 {
        return None;
    }
    let g_i128 = i128::from(g);
    let mut sig = Vec::with_capacity(terms.len());
    for &(slot, a) in terms {
        let signed = if flip { -i128::from(a) } else { i128::from(a) };
        let reduced = i64::try_from(signed / g_i128).ok()?;
        sig.push((slot, reduced));
    }

    Some((
        sig,
        ParallelRowEntry {
            row_idx,
            flip_sign: flip,
            scale_abs: g_i128,
        },
    ))
}
