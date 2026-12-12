//! Accuracy of the solver's online tree-size estimate, recorded from epoch progress events.
//!
//! Each `EpochCommitted` event carries the estimated tree progress and, once the tree has measured
//! work, the estimated remaining tree work `R`. At work `w` the implied total is `w + R`.
//! When the tree closes, its true total `W*` is the last commit's work if that commit closed the
//! tree (`ppm == 1_000_000`), or the final proof work (`final_work.max(last.work)`) when a proof
//! prunes the open nodes after the last commit. The error is the work-weighted mean of
//! `|log2((w + R) / W*)|`, each prediction holding until the next commit (or until `W*` for the
//! last commit when proof closes afterward). A perfect estimator scores `0`; a factor-two miss
//! throughout scores `1`. Open trees have no ground truth and report no error. Single-objective
//! runs only.

use milp::outcome;

/// Progress reported when a tree is fully closed, in parts per million.
const CLOSED_PPM: u32 = 1_000_000;

/// Tree-estimate summary of one run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeEstimate {
    /// Final estimated tree progress in `[0, 1]` (`None` when no tree epoch was committed).
    pub progress_final: Option<f64>,
    /// Work-weighted mean `|log2(predicted / actual total work)|` (`None` unless the tree closed
    /// after at least one prediction).
    pub error: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    work: u64,
    ppm: u32,
    remaining: Option<u64>,
}

/// [`outcome::Observer`] collecting one sample per committed epoch.
#[derive(Clone, Debug, Default)]
pub struct TreeRecorder {
    samples: Vec<Sample>,
}

impl TreeRecorder {
    /// Starts with no samples.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }

    /// Summarizes the run, taking the final closed weight `final_ppm` and final clock work
    /// `final_work` from the solve outcome.
    #[must_use]
    pub fn finish(&self, final_ppm: u32, final_work: u64) -> TreeEstimate {
        let progress_final =
            (!self.samples.is_empty()).then(|| f64::from(final_ppm) / f64::from(CLOSED_PPM));
        TreeEstimate {
            progress_final,
            error: self.error(final_ppm, final_work),
        }
    }

    fn error(&self, final_ppm: u32, final_work: u64) -> Option<f64> {
        let last = self.samples.last()?;
        if final_ppm != CLOSED_PPM {
            return None;
        }
        let actual_work = if last.ppm == CLOSED_PPM {
            last.work
        } else {
            final_work.max(last.work)
        };
        if actual_work == 0 {
            return None;
        }
        let actual = actual_work as f64;
        let mut area = 0.0;
        let mut span = 0_u64;
        for (cur, next) in self.samples.iter().zip(self.samples.iter().skip(1)) {
            let Some(remaining) = cur.remaining else {
                continue;
            };
            let dw = next.work.saturating_sub(cur.work);
            if dw == 0 {
                continue;
            }
            let predicted = cur.work.saturating_add(remaining).max(1) as f64;
            area += (predicted / actual).log2().abs() * dw as f64;
            span = span.saturating_add(dw);
        }
        if last.ppm != CLOSED_PPM
            && let Some(remaining) = last.remaining
        {
            let dw = actual_work.saturating_sub(last.work);
            if dw > 0 {
                let predicted = last.work.saturating_add(remaining).max(1) as f64;
                area += (predicted / actual).log2().abs() * dw as f64;
                span = span.saturating_add(dw);
            }
        }
        (span > 0).then(|| area / span as f64)
    }
}

impl outcome::Observer for TreeRecorder {
    fn on_event(&mut self, event: &outcome::ProgressEvent) {
        if let outcome::ProgressEvent::EpochCommitted {
            level,
            work_units,
            tree_progress_ppm,
            tree_remaining_work_units,
            ..
        } = event
            && level.index() == 0
        {
            self.samples.push(Sample {
                work: *work_units,
                ppm: *tree_progress_ppm,
                remaining: *tree_remaining_work_units,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use milp::outcome;

    use crate::estimate;

    fn first_level() -> milp::model::LevelId {
        let mut m = milp::model::Model::new();
        let x = m.bin_var().unwrap();
        m.minimize(x).unwrap()
    }

    fn commit(rec: &mut estimate::TreeRecorder, work: u64, ppm: u32, remaining: Option<u64>) {
        outcome::Observer::on_event(
            rec,
            &outcome::ProgressEvent::EpochCommitted {
                level: first_level(),
                epoch: 0,
                nodes_explored: 0,
                dual_bound: None,
                work_units: work,
                tree_progress_ppm: ppm,
                tree_remaining_work_units: remaining,
            },
        );
    }

    /// Feeds `epochs` evenly spaced commits of a tree closing at `total`, each predicting the
    /// total as `factor * total`.
    fn ladder(epochs: u64, total: u64, factor: f64) -> estimate::TreeEstimate {
        let mut rec = estimate::TreeRecorder::new();
        for i in 1..=epochs {
            let work = total * i / epochs;
            let ppm = u32::try_from(1_000_000 * i / epochs).unwrap_or(u32::MAX);
            let predicted = (factor * total as f64) as u64;
            commit(&mut rec, work, ppm, Some(predicted.saturating_sub(work)));
        }
        rec.finish(1_000_000, total)
    }

    #[test]
    fn no_epoch_reports_nothing() {
        let rec = estimate::TreeRecorder::new();
        assert_eq!(
            rec.finish(0, 0),
            estimate::TreeEstimate {
                progress_final: None,
                error: None
            }
        );
    }

    #[test]
    fn exact_and_doubled_predictions_score_zero_and_one_across_sizes() {
        for epochs in [2_u64, 3, 10, 100, 1000] {
            for total in [1_000_u64, 1_000_000, 1_000_000_000] {
                let exact = ladder(epochs, total, 1.0);
                assert_eq!(exact.progress_final, Some(1.0));
                assert!(exact.error.is_some_and(|e| e < 1e-6), "{epochs} {total}");
                let doubled = ladder(epochs, total, 2.0);
                assert!(
                    doubled.error.is_some_and(|e| (e - 1.0).abs() < 1e-6),
                    "{epochs} {total} {doubled:?}"
                );
                let halved = ladder(epochs, total, 0.5);
                assert!(
                    halved.error.is_some_and(|e| e <= 1.0 + 1e-6),
                    "{epochs} {total} {halved:?}"
                );
            }
        }
    }

    #[test]
    fn open_tree_or_missing_rate_has_no_error() {
        let mut open = estimate::TreeRecorder::new();
        commit(&mut open, 10, 100_000, Some(90));
        commit(&mut open, 20, 200_000, Some(80));
        let est = open.finish(200_000, 100);
        assert_eq!(est.progress_final, Some(0.2));
        assert_eq!(est.error, None);

        let mut no_rate = estimate::TreeRecorder::new();
        commit(&mut no_rate, 10, 500_000, None);
        commit(&mut no_rate, 20, 1_000_000, Some(0));
        assert_eq!(no_rate.finish(1_000_000, 20).error, None);
    }

    #[test]
    fn proof_closing_open_nodes_scores_against_the_last_commit_across_sizes() {
        for epochs in [2_u64, 10, 100] {
            let mut rec = estimate::TreeRecorder::new();
            // Partial weights, each predicting the tree ends at the last commit, `100 * epochs`.
            for i in 1..=epochs {
                let ppm = u32::try_from(500_000 * i / epochs).unwrap_or(u32::MAX);
                commit(&mut rec, 100 * i, ppm, Some(100 * (epochs - i)));
            }
            let open = rec.finish(500_000, 100 * epochs);
            assert_eq!(open.error, None, "{epochs}");
            let proven = rec.finish(1_000_000, 100 * epochs);
            assert_eq!(proven.progress_final, Some(1.0));
            assert!(
                proven.error.is_some_and(|e| e < 1e-9),
                "{epochs} {proven:?}"
            );
        }
    }

    #[test]
    fn post_commit_proof_work_is_included_in_actual_and_final_interval() {
        // Single epoch at work 100 predicting total 400 (remaining=300); proof closes at 400.
        let mut single = estimate::TreeRecorder::new();
        commit(&mut single, 100, 250_000, Some(300));
        let est = single.finish(1_000_000, 400);
        assert_eq!(est.progress_final, Some(1.0));
        assert!(est.error.is_some_and(|e| e < 1e-12), "{est:?}");

        // Two epochs at 100 and 200, proof closes at 400:
        // [100, 200] predicts 800 (log2 = 1.0, weight 100), [200, 400] predicts 400 (log2 = 0.0, weight 200).
        // Weighted mean = 100 / 300 = 1/3.
        let mut two = estimate::TreeRecorder::new();
        commit(&mut two, 100, 250_000, Some(700));
        commit(&mut two, 200, 500_000, Some(200));
        let est_two = two.finish(1_000_000, 400);
        assert!(
            est_two
                .error
                .is_some_and(|e| (e - (1.0 / 3.0)).abs() < 1e-12),
            "{est_two:?}"
        );

        // Open run never scores error even if `final_work` exceeds last commit.
        let open_two = two.finish(500_000, 400);
        assert_eq!(open_two.progress_final, Some(0.5));
        assert_eq!(open_two.error, None);
    }

    #[test]
    fn predictions_are_weighted_by_the_work_they_cover() {
        let mut rec = estimate::TreeRecorder::new();
        commit(&mut rec, 0, 0, Some(400));
        commit(&mut rec, 300, 500_000, Some(100));
        commit(&mut rec, 400, 1_000_000, Some(0));
        let err = rec.finish(1_000_000, 400).error.unwrap_or(f64::NAN);
        assert!((err - 0.0).abs() < 1e-12, "{err}");

        let mut skew = estimate::TreeRecorder::new();
        commit(&mut skew, 0, 0, Some(800));
        commit(&mut skew, 300, 500_000, Some(100));
        commit(&mut skew, 400, 1_000_000, Some(0));
        let err = skew.finish(1_000_000, 400).error.unwrap_or(f64::NAN);
        assert!((err - 0.75).abs() < 1e-12, "{err}");
    }

    #[test]
    fn closed_block_with_open_final_ppm_has_no_error_and_ignores_secondary_levels() {
        let mut open_multiblock = estimate::TreeRecorder::new();
        commit(&mut open_multiblock, 100, 500_000, Some(100));
        commit(&mut open_multiblock, 200, 1_000_000, Some(0));
        let est = open_multiblock.finish(0, 200);
        assert_eq!(est.progress_final, Some(0.0));
        assert_eq!(est.error, None);

        let mut m = milp::model::Model::new();
        let x = m.bin_var().unwrap();
        let y = m.bin_var().unwrap();
        let l0 = m.minimize(x).unwrap();
        let l1 = m
            .add_level(
                milp::model::Sense::Minimize,
                y,
                milp::model::HoldRule::Exact,
            )
            .unwrap();
        let _ = m.build().unwrap();

        let mut multi = estimate::TreeRecorder::new();
        outcome::Observer::on_event(
            &mut multi,
            &outcome::ProgressEvent::EpochCommitted {
                level: l0,
                epoch: 1,
                nodes_explored: 1,
                dual_bound: None,
                work_units: 100,
                tree_progress_ppm: 500_000,
                tree_remaining_work_units: Some(100),
            },
        );
        outcome::Observer::on_event(
            &mut multi,
            &outcome::ProgressEvent::EpochCommitted {
                level: l0,
                epoch: 2,
                nodes_explored: 2,
                dual_bound: None,
                work_units: 200,
                tree_progress_ppm: 1_000_000,
                tree_remaining_work_units: Some(0),
            },
        );
        outcome::Observer::on_event(
            &mut multi,
            &outcome::ProgressEvent::EpochCommitted {
                level: l1,
                epoch: 1,
                nodes_explored: 1,
                dual_bound: None,
                work_units: 300,
                tree_progress_ppm: 250_000,
                tree_remaining_work_units: Some(900),
            },
        );
        let summary = multi.finish(1_000_000, 200);
        assert_eq!(summary.progress_final, Some(1.0));
        assert!(summary.error.is_some_and(|e| e < 1e-12), "{summary:?}");
    }
}
