//! Round outcome accounting, tail-off detection, cooldown stepping, and worker merging.

use milp_core::util;
use milp_exact::number;
use milp_model::kernel::cut;
use milp_model::policy;

/// Relative or gap-relative dual gain a tail-off root round must exceed to count as progress; smaller
/// gains count toward stagnation.
const MIN_PROGRESS_REL_GAIN: f64 = 1e-4;

impl super::CutLoopController {
    /// Evaluates one completed separation round and decides whether to continue or cleanly transition
    /// into branching with `cuts_active == false`.
    pub fn record_round(
        &mut self,
        cuts_applied: usize,
        nnz_applied: usize,
        work_spent: u64,
        new_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
        cancelled: bool,
    ) -> super::CutLoopDecision {
        self.record_round_with_roi_work(
            cuts_applied,
            nnz_applied,
            (work_spent, work_spent),
            new_bound,
            incumbent_bound,
            cancelled,
        )
    }

    /// Separation and full ROI work accounted on a single cutting-plane round.
    #[must_use]
    pub fn record_round_with_roi_work(
        &mut self,
        cuts_applied: usize,
        nnz_applied: usize,
        work: (u64, u64),
        new_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
        cancelled: bool,
    ) -> super::CutLoopDecision {
        let (sep_work, roi_work) = work;
        if cancelled {
            return super::CutLoopDecision::Stop(self.finish(super::StopReason::Cancelled));
        }
        if !self.state.cuts_active {
            return super::CutLoopDecision::Stop(self.finish(super::StopReason::Disabled));
        }

        self.state.counters.rounds_completed =
            self.state.counters.rounds_completed.saturating_add(1);
        self.state.totals.cuts = self.state.totals.cuts.saturating_add(cuts_applied);
        self.state.totals.nnz = self.state.totals.nnz.saturating_add(nnz_applied);
        self.state.totals.work_spent = self.state.totals.work_spent.saturating_add(sep_work);

        let lp_resolve_work = roi_work.saturating_sub(sep_work);
        if lp_resolve_work > 0 {
            self.ledger.cumulative_lp_work = self
                .ledger
                .cumulative_lp_work
                .saturating_add(lp_resolve_work);
            self.ledger.lp_work_rolling = if self.ledger.lp_work_rolling == 0 {
                lp_resolve_work
            } else {
                self.ledger
                    .lp_work_rolling
                    .saturating_mul(3)
                    .saturating_add(lp_resolve_work)
                    / 4
            };
        }

        if cuts_applied == 0 {
            self.ledger.remaining_total_work =
                self.ledger.remaining_total_work.saturating_sub(sep_work);
            self.state.counters.zero_rounds = self.state.counters.zero_rounds.saturating_add(1);
            return super::CutLoopDecision::Stop(self.finish(super::StopReason::NoCutsFound));
        }
        self.state.counters.zero_rounds = 0;

        let tail_eval = self.evaluate_tail_off(roi_work, new_bound, incumbent_bound);
        self.update_funding(tail_eval.tail_off);
        self.attribute_dual_gain(tail_eval.rel_gain);
        self.step_family_cooldowns(tail_eval.rel_gain);
        self.ledger.remaining_total_work =
            self.ledger.remaining_total_work.saturating_sub(sep_work);
        if let Some(b) = new_bound {
            self.state.last_bound = Some(b.clone());
        }
        if self.ledger.remaining_total_work == 0 {
            return super::CutLoopDecision::Stop(self.finish(super::StopReason::BudgetExhausted));
        }

        // A flat bound after a starved round shows missing work, not missing cuts.
        if self.scheduling.budget_hold != super::BudgetHold::Starved
            && let Some(reason) = self.stall_reason(&tail_eval, lp_resolve_work)
        {
            return super::CutLoopDecision::Stop(self.finish(reason));
        }

        if self.state.counters.rounds_completed >= self.effective_max_rounds() {
            return super::CutLoopDecision::Stop(self.finish(super::StopReason::MaxRounds));
        }

        super::CutLoopDecision::Continue {
            next_budget: self.next_round_budget(),
        }
    }

    /// Why a round evaluated as `tail_eval` ends the loop, or `None` while it may go on.
    fn stall_reason(
        &mut self,
        tail_eval: &TailOffEval,
        lp_resolve_work: u64,
    ) -> Option<super::StopReason> {
        let dom_lp_share = dominated_cut_work(self.ledger.cumulative_lp_work);
        let cut_dominated = self.shape.mode == super::ContextMode::Root
            && self.state.counters.rounds_completed >= 2
            && tail_eval.tail_off
            && !tail_eval.strict_positive_gain
            && self.state.totals.work_spent > dom_lp_share;
        if cut_dominated {
            return Some(super::StopReason::BudgetExhausted);
        }

        // Every later re-solve pays for the nonzeros of long cuts, so a dense round that tails off
        // gets no further stall allowance.
        if self.shape.mode == super::ContextMode::Root
            && tail_eval.tail_off
            && self.scheduling.last_round_dense
        {
            return Some(super::StopReason::TailOff);
        }

        // Re-solves that together cost another root LP without clearing tail-off end the loop.
        let resolve_stall_cap = self.ledger.root_lp_work.max(super::TINY_WORK_FLOOR);
        if !tail_eval.tail_off {
            self.state.counters.stagnant_rounds = 0;
            self.ledger.stagnant_lp_resolve_work = 0;
        } else if self.shape.mode == super::ContextMode::Root && tail_eval.strict_positive_gain {
            self.state.counters.stagnant_rounds = 0;
            self.ledger.stagnant_lp_resolve_work = self
                .ledger
                .stagnant_lp_resolve_work
                .saturating_add(lp_resolve_work);
            if self.ledger.stagnant_lp_resolve_work >= resolve_stall_cap {
                return Some(super::StopReason::TailOff);
            }
        } else {
            self.ledger.stagnant_lp_resolve_work = self
                .ledger
                .stagnant_lp_resolve_work
                .saturating_add(lp_resolve_work);
            self.state.counters.stagnant_rounds =
                self.state.counters.stagnant_rounds.saturating_add(1);
            if self.state.counters.stagnant_rounds
                >= self.cfg.policy.tail_off.stagnation_rounds.get()
                || (self.shape.mode == super::ContextMode::Root
                    && self.ledger.stagnant_lp_resolve_work >= resolve_stall_cap)
            {
                return Some(super::StopReason::TailOff);
            }
        }

        None
    }

    /// Merges synchronized worker round summaries into `dst` at a deterministic epoch barrier.
    ///
    /// Aggregates total cuts, nonzeros, and work across workers and advances `dst.counters.zero_rounds` by
    /// **at most 1** per round/epoch rather than summing worker round counts.
    pub fn merge_workers(
        dst: &mut super::CutSchedulerState,
        workers: &[super::WorkerRoundSummary],
    ) {
        let mut total_cuts = 0_usize;
        let mut total_nnz = 0_usize;
        let mut total_work = 0_u64;
        let mut any_rounds = false;

        for w in workers {
            total_cuts = total_cuts.saturating_add(w.cuts_applied);
            total_nnz = total_nnz.saturating_add(w.nnz_applied);
            total_work = total_work.saturating_add(w.work_spent);
            if w.rounds_completed > 0 {
                any_rounds = true;
            }
        }

        if !any_rounds {
            return;
        }

        dst.counters.rounds_completed = dst.counters.rounds_completed.saturating_add(1);
        dst.totals.cuts = dst.totals.cuts.saturating_add(total_cuts);
        dst.totals.nnz = dst.totals.nnz.saturating_add(total_nnz);
        dst.totals.work_spent = dst.totals.work_spent.saturating_add(total_work);
        if total_cuts == 0 {
            dst.counters.zero_rounds = dst.counters.zero_rounds.saturating_add(1);
        } else {
            dst.counters.zero_rounds = 0;
        }
    }

    fn step_family_cooldowns(&mut self, rel_gain: f64) {
        let wake_early = rel_gain.is_finite() && rel_gain >= super::WAKE_REL_GAIN;
        for slot in cut::SeparatorSlot::ALL {
            let idx = slot.bit() as usize;
            let ran = self
                .scheduling
                .last_round_ran
                .get(idx)
                .copied()
                .unwrap_or(false);
            if let Some(cell) = self.scheduling.last_round_ran.get_mut(idx) {
                *cell = false;
            }
            if ran {
                continue;
            }
            if let Some(track) = self.state.family_track_mut(slot) {
                if track.zero_streak >= super::RETIRE_ZERO_ROUNDS {
                    continue;
                }
                if track.cooldown_left > 0 {
                    track.cooldown_left = if wake_early || track.cooldown_left <= 1 {
                        0
                    } else {
                        track.cooldown_left.saturating_sub(1)
                    };
                }
            }
        }
    }

    /// Families that yielded in a round clearing tail-off stay funded; a tail-off round unfunds
    /// them.
    fn update_funding(&mut self, tail_off: bool) {
        for slot in cut::SeparatorSlot::ALL {
            let yielded = self.state.family_track(slot).last_round_applied > 0;
            if !yielded {
                continue;
            }
            self.scheduling.funded_families = if tail_off {
                self.scheduling.funded_families.without(slot)
            } else {
                self.scheduling.funded_families.with(slot)
            };
        }
    }

    fn attribute_dual_gain(&mut self, rel_gain: f64) {
        if !rel_gain.is_finite() || rel_gain <= 0.0 {
            return;
        }
        let total_applied: u64 = cut::SeparatorSlot::ALL
            .into_iter()
            .map(|slot| self.state.family_track(slot).last_round_applied)
            .fold(0_u64, u64::saturating_add);
        if total_applied == 0 {
            return;
        }
        let total_score =
            util::f64_to_u64_clamped((rel_gain * 100_000.0).round().clamp(0.0, 1_000_000.0));
        if total_score == 0 {
            return;
        }
        for slot in cut::SeparatorSlot::ALL {
            if let Some(track) = self.state.family_track_mut(slot)
                && track.last_round_applied > 0
            {
                let share = u128::from(total_score)
                    .saturating_mul(u128::from(track.last_round_applied))
                    / u128::from(total_applied);
                track.dual_gain = track
                    .dual_gain
                    .saturating_add(u64::try_from(share).unwrap_or(u64::MAX));
            }
        }
    }

    /// Evaluates smooth work-normalized relative gain checks across both Root and TreeNode modes
    /// aligned with `stagnation_rounds`, distinguishing noise-level gains (`<= 1e-4`) from
    /// sub-threshold progress.
    fn evaluate_tail_off(
        &self,
        work_spent: u64,
        new_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
    ) -> TailOffEval {
        let (Some(prev), Some(curr)) = (&self.state.last_bound, new_bound) else {
            return TailOffEval {
                tail_off: false,
                rel_gain: 0.0,
                strict_positive_gain: false,
            };
        };
        let prev_f = prev.to_f64_lossy();
        let curr_f = curr.to_f64_lossy();
        let gain = curr_f - prev_f;
        if !gain.is_finite() || gain <= 0.0 {
            return TailOffEval {
                tail_off: true,
                rel_gain: 0.0,
                strict_positive_gain: false,
            };
        }
        let prev_scale = prev_f.abs().max(1.0);
        let base_rel = gain / prev_scale;
        let rel_gain = match incumbent_bound {
            Some(inc) => {
                let inc_f = inc.to_f64_lossy();
                let gap = (inc_f - prev_f).abs();
                if gap > 1e-9 && inc_f > prev_f {
                    base_rel.max(gain / gap)
                } else {
                    base_rel
                }
            }
            None => base_rel,
        };
        let strict_positive_gain = rel_gain > MIN_PROGRESS_REL_GAIN;
        let base_req = f64::from(self.cfg.policy.tail_off.rel_ppm.get()) * 1e-6;
        let work_ratio = if self.ledger.root_lp_work > 0 {
            ((work_spent as f64) / (self.ledger.root_lp_work as f64)).clamp(0.25, 4.0)
        } else {
            1.0
        };
        let roi_scale =
            f64::from(u32::try_from(self.shape.roi_factor_ppm).unwrap_or(500_000)) / 1_000_000.0;
        let threshold = if self.cfg.policy.tail_off.mode.is_scale_aware() {
            base_req * (roi_scale * work_ratio.sqrt()).clamp(0.25, 1.5)
        } else {
            base_req
        };

        TailOffEval {
            tail_off: rel_gain < threshold,
            rel_gain,
            strict_positive_gain,
        }
    }

    fn finish(&mut self, reason: super::StopReason) -> super::BranchTransition {
        self.state.cuts_active = false;
        super::BranchTransition {
            cuts_active: false,
            reason,
            rounds_completed: self.state.counters.rounds_completed,
            total_cuts_applied: self.state.totals.cuts,
        }
    }
}

struct TailOffEval {
    tail_off: bool,
    rel_gain: f64,
    strict_positive_gain: bool,
}

pub(super) fn compute_total_cut_work(
    policy: policy::CutsPolicy,
    mode: super::ContextMode,
    root_lp_work: u64,
    roi_factor_ppm: u64,
) -> u64 {
    let floor_work = policy.budget.work_cap_floor.sub_ticks();
    match mode {
        super::ContextMode::Root => {
            let mult = u64::from(policy.budget.work_cap_multiple.get());
            let lp_scaled = root_lp_work
                .saturating_mul(mult)
                .max(super::TINY_WORK_FLOOR);
            let raw = if floor_work == 0 {
                lp_scaled
            } else {
                let root_floor = root_lp_work
                    .saturating_mul(4)
                    .clamp(super::TINY_WORK_FLOOR, floor_work);
                lp_scaled.max(root_floor)
            };
            let scaled = u64::try_from(
                u128::from(raw).saturating_mul(u128::from(roi_factor_ppm)) / 1_000_000,
            )
            .unwrap_or(raw);

            scaled.max(super::TINY_WORK_FLOOR)
        }
        super::ContextMode::TreeNode { .. } => {
            let mult_work =
                root_lp_work.saturating_mul(u64::from(policy.budget.work_cap_multiple.get()));
            let scaled_mult = mult_work.saturating_mul(roi_factor_ppm) / 1_000_000;

            scaled_mult
                .max(floor_work)
                .max(super::MIN_FAMILY_FLOOR_WORK)
        }
    }
}

/// Smooth continuously decreasing ROI factor in ppm (`1_000_000 * pivot / (pivot + rows)` clamped
/// above `MIN_ROI_PPM`), eliminating abrupt step cliffs across 500 / 1_500 / 3_000+ rows.
#[must_use]
pub fn smooth_row_roi_ppm(row_count: usize) -> u64 {
    let rows = u128::try_from(row_count).unwrap_or(u128::MAX);
    let num = super::SMOOTH_ROI_PIVOT_ROWS.saturating_mul(1_000_000);
    let den = super::SMOOTH_ROI_PIVOT_ROWS.saturating_add(rows).max(1);
    let scaled = u64::try_from(num / den).unwrap_or(super::MIN_ROI_PPM);

    scaled.clamp(super::MIN_ROI_PPM, 1_000_000)
}

/// Cut work past which a zero-gain root round ends the loop: twice the calibrated cut-to-LP rate
/// of the LP work spent so far.
fn dominated_cut_work(cumulative_lp_work: u64) -> u64 {
    lp_cut_equivalent(cumulative_lp_work, 2).max(super::TINY_WORK_FLOOR)
}

/// Cut work matching `lp_work` at `multiple` times the calibrated cut-to-LP rate, widened so large
/// work totals keep scaling instead of saturating before the division.
pub(super) fn lp_cut_equivalent(lp_work: u64, multiple: u64) -> u64 {
    let scaled = u128::from(lp_work).saturating_mul(u128::from(
        super::CUT_TO_LP_RATE_NUM.saturating_mul(multiple),
    )) / u128::from(super::CUT_TO_LP_RATE_DEN);

    u64::try_from(scaled).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    #[test]
    fn cut_rates_keep_scaling_past_the_u64_product_range() {
        let big = u64::MAX / 2;
        for multiple in [1_u64, 2] {
            let expected = u64::try_from(
                u128::from(big) * u128::from(crate::control::CUT_TO_LP_RATE_NUM * multiple)
                    / u128::from(crate::control::CUT_TO_LP_RATE_DEN),
            )
            .expect("fits in u64");
            assert_eq!(super::lp_cut_equivalent(big, multiple), expected);
        }
        assert_eq!(
            super::dominated_cut_work(big),
            super::lp_cut_equivalent(big, 2)
        );
    }
}
