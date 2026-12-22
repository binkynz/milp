//! Initial jump-score seeding over violated rows and movable columns for a walk pass.

use milp_core::clock;
use milp_model::kernel::{model, trail};

use super::super::{rows, scoring};
use crate::row_eval;

pub(super) struct SeedScoresView<'a> {
    pub(super) km: &'a model::Model,
    pub(super) active_slot: usize,
    pub(super) boxes: &'a [trail::ColBox],
    pub(super) obj_coeffs: &'a [i64],
    pub(super) seed_vals: &'a [i64],
    pub(super) lin_weights: &'a [u64],
    pub(super) cutoff: Option<rows::CutoffRow>,
}

/// Seeds a landing score for every movable column before the walk loop begins.
///
/// Incremental score updates skip columns without a landing, so columns first
/// relanded only when their rows break would never re-enter the pool. Columns
/// of violated rows are seeded first because they hold every initially positive
/// score.
pub(super) fn seed_jump_scores(
    view: &SeedScoresView<'_>,
    inc: &row_eval::IncrementalRows,
    scores: &mut rows::JumpScores,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) {
    let km = view.km;
    let ncols = km.num_cols();
    let init_view = rows::ScoreView {
        km,
        inc,
        lin_weights: view.lin_weights,
        obj_coeffs: view.obj_coeffs,
        cutoff: view.cutoff,
    };
    let mut seed_visited = rows::StampSet::new(ncols);
    seed_visited.reset();
    let mut seed_work = 0_u64;
    let seed_col = |c: usize,
                    scores: &mut rows::JumpScores,
                    seed_visited: &mut rows::StampSet,
                    seed_work: &mut u64,
                    f: &mut clock::ClockFrame<'_>| {
        if f.is_expired() {
            return;
        }
        if scores.is_movable(c)
            && seed_visited.insert(c)
            && let Some(cbox) = view.boxes.get(c)
        {
            let cur_v = view.seed_vals.get(c).copied().unwrap_or(0);
            *seed_work = seed_work.saturating_add(scores.reland(&init_view, c, cur_v, cbox));
            if *seed_work >= 64 {
                f.record(clock::CounterFamily::Polish, *seed_work);
                *seed_work = 0;
            }
        }
    };
    for &r in inc.violated_linear_rows() {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        for term in km.linear_terms(r) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                term.column.slot(),
                scores,
                &mut seed_visited,
                &mut seed_work,
                frame,
            );
        }
    }
    for &ind_slot in inc.violated_indicator_rows() {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if let Some(ind) = km.indicators().get(ind_slot) {
            seed_col(
                ind.literal.slot(),
                scores,
                &mut seed_visited,
                &mut seed_work,
                frame,
            );
        }
        for term in km.indicator_terms(ind_slot) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                term.column.slot(),
                scores,
                &mut seed_visited,
                &mut seed_work,
                frame,
            );
        }
    }
    for &card_slot in inc.violated_cardinality_rows() {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        for cid in km.cardinality_columns(card_slot) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(cid.slot(), scores, &mut seed_visited, &mut seed_work, frame);
        }
    }
    if view.cutoff.is_some_and(rows::CutoffRow::is_violated) {
        for t in km.level_terms(view.active_slot) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                t.column.slot(),
                scores,
                &mut seed_visited,
                &mut seed_work,
                frame,
            );
        }
    }
    scoring::charge_dense_scan(frame, ncols);
    for c in 0..ncols {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        seed_col(c, scores, &mut seed_visited, &mut seed_work, frame);
    }
    if seed_work > 0 {
        frame.record(clock::CounterFamily::Polish, seed_work);
    }
}
