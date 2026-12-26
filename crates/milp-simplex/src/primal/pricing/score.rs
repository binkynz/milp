//! Candidate scoring, contiguous chunked scan, and bounded shortlist ranking for pricing.

use milp_core::index::Key as _;

use crate::basis::{price, unscaled};
use crate::primal::{ratio, weights};
use crate::sparse::bitmap;
use crate::state::{self, domain, partition};
use crate::{session, slot};

pub(super) struct ScoreTable<'a> {
    pub(super) state: &'a state::State,
    pub(super) sides: &'a [i8],
    pub(super) reduced: &'a [f64],
    pub(super) weights: &'a [f64],
    pub(super) primals: &'a [f64],
    pub(super) domain: &'a domain::Domain,
    pub(super) fixed: (&'a bitmap::Bitmap, u32),
    pub(super) retry_guard: Option<unscaled::RetryDualGuard<'a>>,
}

impl<'a> ScoreTable<'a> {
    pub(super) fn of(env: &super::PickEnv<'a>, weights: &'a [f64]) -> ScoreTable<'a> {
        let domain = env.state.domain();
        ScoreTable {
            state: env.state,
            sides: env.state.partition().side_slice(),
            reduced: env.state.price().reduced_slice(),
            weights,
            primals: env.state.primal().values(),
            domain,
            fixed: domain.fixed_bitmap(),
            retry_guard: env.retry_guard,
        }
    }

    // Whether every variable has a side, a reduced cost and a value.
    pub(super) fn covers(&self, vars: u32) -> bool {
        let vars = vars as usize;
        self.sides.len() >= vars && self.reduced.len() >= vars && self.primals.len() >= vars
    }
}

// The best candidate priced so far, and the top few to price again first next time.
pub(super) struct Ranking {
    pub(super) best: Option<(super::Entering, f64)>,
    pub(super) items: [slot::Var; super::SHORTLIST_CAP],
    pub(super) scores: [f64; super::SHORTLIST_CAP],
    pub(super) len: usize,
}

impl Ranking {
    pub(super) fn new() -> Ranking {
        Ranking {
            best: None,
            items: [slot::Var::from_slot(0); super::SHORTLIST_CAP],
            scores: [0.0; super::SHORTLIST_CAP],
            len: 0,
        }
    }

    #[inline]
    pub(super) fn offer(&mut self, cand: super::Entering, score: f64) {
        let var = cand.var;
        update_best(&mut self.best, cand, score);
        insert_ranked(&mut self.items, &mut self.scores, &mut self.len, var, score);
    }
}

pub(super) fn score_candidate(
    var: slot::Var,
    table: &ScoreTable<'_>,
    dual_tol: f64,
) -> Result<Option<(super::Entering, f64)>, session::InvariantError> {
    let missing = session::InvariantError {
        at: &"primal_pricing::score_candidate",
    };
    let slot = var.slot();
    let side_tag = *table.sides.get(slot).ok_or(missing)?;
    if side_tag == 0 {
        return Ok(None);
    }
    let (fixed, fixed_count) = table.fixed;
    if fixed_count > 0 && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)) {
        return Ok(None);
    }
    let d = *table.reduced.get(slot).ok_or(missing)?;
    if !d.is_finite() {
        return Err(missing);
    }
    let x = *table.primals.get(slot).ok_or(missing)?;
    let (status, sign, viol) = if table.domain.is_free_interior(var, x) {
        if d < 0.0 {
            (partition::Status::Lower, ratio::MovementSign::Increase, -d)
        } else if d > 0.0 {
            (partition::Status::Upper, ratio::MovementSign::Decrease, d)
        } else {
            return Ok(None);
        }
    } else {
        let (status, sign) = if side_tag > 0 {
            (partition::Status::Lower, ratio::MovementSign::Increase)
        } else {
            (partition::Status::Upper, ratio::MovementSign::Decrease)
        };
        (status, sign, -f64::from(side_tag) * d)
    };
    if viol <= dual_tol {
        let Some(guard) = table.retry_guard else {
            return Ok(None);
        };
        let col_tol = guard.effective_tolerance(var, dual_tol);
        if viol <= col_tol || !guard.is_acting(table.state, var, viol)? {
            return Ok(None);
        }
    }
    let weight = table
        .weights
        .get(slot)
        .copied()
        .unwrap_or(weights::WEIGHT_FLOOR)
        .max(weights::WEIGHT_FLOOR);
    let score = (viol * viol) / weight;
    Ok(Some((
        super::Entering {
            var,
            side: status,
            sign,
            reduced: d,
        },
        score,
    )))
}

pub(super) fn update_best(
    best: &mut Option<(super::Entering, f64)>,
    cand: super::Entering,
    score: f64,
) {
    let replace = match best {
        None => true,
        Some((prev, prev_score)) => score
            .total_cmp(prev_score)
            .then_with(|| prev.var.cmp(&cand.var))
            .is_gt(),
    };
    if replace {
        *best = Some((cand, score));
    }
}

pub(super) fn scan_contiguous_chunk8(
    start: usize,
    (sides, reduced, weights): (&[i8], &[f64], &[f64]),
    dual_tol: f64,
    best: &mut Option<(super::Entering, f64)>,
    (refreshed, refreshed_scores, refreshed_len): (
        &mut [slot::Var; super::SHORTLIST_CAP],
        &mut [f64; super::SHORTLIST_CAP],
        &mut usize,
    ),
) -> Result<(), session::InvariantError> {
    let missing = session::InvariantError {
        at: &"primal_pricing::scan_contiguous_chunk8",
    };
    let (side_chunks, side_rem) = sides.as_chunks::<8>();
    let (d_chunks, d_rem) = reduced.as_chunks::<8>();
    let (w_chunks, w_rem) = weights.as_chunks::<8>();
    let mut base = u32::try_from(start).map_err(|_| missing)?;

    let make_entering = |slot_u32: u32, side_tag: i8, d: f64| {
        let var = slot::Var::from_slot(slot_u32);
        let (status, sign) = if side_tag > 0 {
            (partition::Status::Lower, ratio::MovementSign::Increase)
        } else {
            (partition::Status::Upper, ratio::MovementSign::Decrease)
        };
        super::Entering {
            var,
            side: status,
            sign,
            reduced: d,
        }
    };

    let mut chunk_scores = [0.0_f64; 8];
    let mut chunk_vars = [slot::Var::from_slot(0); 8];
    for ((sc, dc), wc) in side_chunks.iter().zip(d_chunks).zip(w_chunks) {
        let mut active_mask = 0_u8;
        for (lane, ((&s, &d), &w)) in sc.iter().zip(dc).zip(wc).enumerate() {
            let lane_u32 = u32::try_from(lane).unwrap_or(0);
            let var = slot::Var::from_slot(base.saturating_add(lane_u32));
            if s == 0 {
                if let (Some(dst_s), Some(dst_v)) =
                    (chunk_scores.get_mut(lane), chunk_vars.get_mut(lane))
                {
                    *dst_s = f64::NEG_INFINITY;
                    *dst_v = var;
                }
                continue;
            }
            if !d.is_finite() {
                return Err(missing);
            }
            let viol = -f64::from(s) * d;
            let active = viol > dual_tol;
            active_mask |= u8::from(active) << lane;
            if let (Some(dst_s), Some(dst_v)) =
                (chunk_scores.get_mut(lane), chunk_vars.get_mut(lane))
            {
                *dst_s = if active {
                    (viol * viol) / w.max(weights::WEIGHT_FLOOR)
                } else {
                    f64::NEG_INFINITY
                };
                *dst_v = var;
            }
        }
        if active_mask != 0 {
            let mut m = active_mask;
            while m != 0 {
                let lane = usize::from(u8::try_from(m.trailing_zeros()).unwrap_or(0));
                m &= m - 1;
                let s = *chunk_scores.get(lane).ok_or(missing)?;
                let v = *chunk_vars.get(lane).ok_or(missing)?;
                insert_ranked(refreshed, refreshed_scores, refreshed_len, v, s);
            }
            if let Some((win_score, win_var)) =
                price::select_best_chunked8(&chunk_scores, &chunk_vars)
            {
                let base_usize = usize::try_from(base).map_err(|_| missing)?;
                let lane = win_var.slot().saturating_sub(base_usize);
                if lane < 8 && (active_mask & (1_u8 << lane)) != 0 {
                    let s = *sc.get(lane).ok_or(missing)?;
                    let d = *dc.get(lane).ok_or(missing)?;
                    update_best(
                        best,
                        make_entering(u32::try_from(win_var.slot()).map_err(|_| missing)?, s, d),
                        win_score,
                    );
                }
            }
        }
        base = base.saturating_add(8);
    }
    for (offset, ((&s, &d), &w)) in (0_u32..).zip(side_rem.iter().zip(d_rem).zip(w_rem)) {
        if s == 0 {
            continue;
        }
        if !d.is_finite() {
            return Err(missing);
        }
        let viol = -f64::from(s) * d;
        if viol > dual_tol {
            let slot_u32 = base.saturating_add(offset);
            let score = (viol * viol) / w.max(weights::WEIGHT_FLOOR);
            let cand = make_entering(slot_u32, s, d);
            update_best(best, cand, score);
            insert_ranked(refreshed, refreshed_scores, refreshed_len, cand.var, score);
        }
    }
    Ok(())
}

pub(super) fn insert_ranked(
    items: &mut [slot::Var; super::SHORTLIST_CAP],
    scores: &mut [f64; super::SHORTLIST_CAP],
    len: &mut usize,
    var: slot::Var,
    score: f64,
) {
    if items.iter().take(*len).any(|&v| v == var) {
        return;
    }
    if *len < super::SHORTLIST_CAP {
        if let (Some(dst_v), Some(dst_s)) = (items.get_mut(*len), scores.get_mut(*len)) {
            *dst_v = var;
            *dst_s = score;
            *len += 1;
        }
    } else if let Some((worst_idx, _)) =
        scores
            .iter()
            .take(*len)
            .enumerate()
            .min_by(|(ia, a), (ib, b)| {
                a.total_cmp(b).then_with(|| {
                    let va = items.get(*ib).copied().unwrap_or(var);
                    let vb = items.get(*ia).copied().unwrap_or(var);
                    va.cmp(&vb)
                })
            })
    {
        let worst_s = scores.get(worst_idx).copied().unwrap_or(0.0);
        let worst_v = items.get(worst_idx).copied().unwrap_or(var);
        if score
            .total_cmp(&worst_s)
            .then_with(|| worst_v.cmp(&var))
            .is_gt()
            && let (Some(dst_v), Some(dst_s)) =
                (items.get_mut(worst_idx), scores.get_mut(worst_idx))
        {
            *dst_v = var;
            *dst_s = score;
        }
    }
}
