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

/// Lands each movable column once.
struct Seeder<'a> {
    view: &'a SeedScoresView<'a>,
    score_view: rows::ScoreView<'a>,
    scores: &'a mut rows::JumpScores,
    visited: rows::StampSet,
    cancel: Option<&'a clock::CancelToken>,
    /// Scoring work not charged yet.
    work: u64,
}

impl Seeder<'_> {
    fn stopped(&self, frame: &clock::ClockFrame<'_>) -> bool {
        frame.is_expired() || clock::CancelToken::any_cancelled(self.cancel)
    }

    fn seed(&mut self, col: usize, frame: &mut clock::ClockFrame<'_>) {
        if !frame.is_expired()
            && self.scores.is_movable(col)
            && self.visited.insert(col)
            && let Some(cbox) = self.view.boxes.get(col)
        {
            let cur_v = self.view.seed_vals.get(col).copied().unwrap_or(0);
            self.work =
                self.work
                    .saturating_add(self.scores.reland(&self.score_view, col, cur_v, cbox));
            if self.work >= 64 {
                self.flush(frame);
            }
        }
    }

    fn seed_all(
        &mut self,
        cols: impl IntoIterator<Item = usize>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        for col in cols {
            if self.stopped(frame) {
                break;
            }
            self.seed(col, frame);
        }
    }

    fn flush(&mut self, frame: &mut clock::ClockFrame<'_>) {
        if self.work > 0 {
            frame.record(clock::CounterFamily::Polish, self.work);
            self.work = 0;
        }
    }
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
    let mut visited = rows::StampSet::new(ncols);
    visited.reset();
    let mut seeder = Seeder {
        view,
        score_view: rows::ScoreView {
            km,
            inc,
            lin_weights: view.lin_weights,
            obj_coeffs: view.obj_coeffs,
            cutoff: view.cutoff,
        },
        scores,
        visited,
        cancel,
        work: 0,
    };

    for &r in inc.violated_linear_rows() {
        if seeder.stopped(frame) {
            break;
        }
        seeder.seed_all(km.linear_terms(r).iter().map(|t| t.column.slot()), frame);
    }
    for &ind_slot in inc.violated_indicator_rows() {
        if seeder.stopped(frame) {
            break;
        }
        if let Some(ind) = km.indicators().get(ind_slot) {
            seeder.seed(ind.literal.slot(), frame);
        }
        let terms = km.indicator_terms(ind_slot);
        seeder.seed_all(terms.iter().map(|t| t.column.slot()), frame);
    }
    for &card_slot in inc.violated_cardinality_rows() {
        if seeder.stopped(frame) {
            break;
        }
        let cols = km.cardinality_columns(card_slot);
        seeder.seed_all(cols.iter().map(|c| c.slot()), frame);
    }
    if view.cutoff.is_some_and(rows::CutoffRow::is_violated) {
        let terms = km.level_terms(view.active_slot);
        seeder.seed_all(terms.iter().map(|t| t.column.slot()), frame);
    }
    scoring::charge_dense_scan(frame, ncols);
    seeder.seed_all(0..ncols, frame);
    seeder.flush(frame);
}
