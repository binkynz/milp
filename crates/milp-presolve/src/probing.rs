//! Generalized binary & indicator switch probing eliminating arbitrary candidate cliffs.
//!
//! Ranks all unfixed binary candidates deterministically across native indicator
//! triggers, cardinality switches, clique hubs, and high-impact linear rows without
//! arbitrary fanout or row-length cutoffs. Meters smoothly with [`clock::DetClock`], harvests common
//! feasible tightenings and binary equivalences across both branches, and triggers
//! generalized `O(k log k)` cardinality covering refutations (`K >= 1`).
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

mod harvest;

use milp_core::{clock, problem, space};
use milp_model::kernel;
use milp_model::policy;

use super::{cover, disjunctive, math, pacer, probing_rank, record, working};

const MIN_WARMUP_PROBES: u64 = 24;
const MIN_WARMUP_WORK_UNITS: u64 = 1_024;
const MIN_REDUCTIONS_PER_K_WU: u64 = 2;

/// Runs ranked probing and conditional covering refutations scaled by `effort_factor` and `probing_roi`.
pub(crate) fn run_with_policy(
    ws: &mut working::Working,
    implications: &mut kernel::structure::ImplicationTable,
    acceptance: space::Acceptance,
    effort_factor: u64,
    probing_roi: policy::Switch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(false);
    }

    let live_nnz = ws.total_live_nnz();
    let unfixed_bins = ws.count_unfixed_binaries();
    let total_budget_wu = math::probing_work_budget_wu(live_nnz, unfixed_bins, effort_factor);
    let eff_nnz = math::effective_presolve_nnz(live_nnz);
    let eff = effort_factor.max(1);
    let slice_wu = eff_nnz.saturating_mul(2).saturating_mul(eff) / 16;
    let slice_cap_sub = clock::DetClock::work_units_to_sub_ticks(slice_wu)
        .max(clock::DetClock::work_units_to_sub_ticks(2_048));
    let cover_cap_sub =
        clock::DetClock::work_units_to_sub_ticks((total_budget_wu / 2).max(slice_wu));
    let tail_wu = (total_budget_wu / 4).max(eff_nnz.saturating_mul(eff) / 16);
    let total_probe_sub = slice_cap_sub
        .saturating_mul(2)
        .saturating_add(cover_cap_sub)
        .saturating_add(clock::DetClock::work_units_to_sub_ticks(tail_wu));
    let mut probe_frame = clock.push_frame_sub_ticks(total_probe_sub);
    let clock = probe_frame.clock_mut();
    let mut engine = disjunctive::SparseBranchEngine::new(ws, clock);

    // Rank all unfixed binary columns deterministically, partitioning explicit indicator
    // triggers and linear big-M switches before general high-impact candidates so conditional
    // mode switches trigger refutations before large global cover enumeration.
    let (ind_triggers, rest_candidates) =
        probing_rank::rank_binary_probe_candidates_metered(ws, cancel, Some(clock));
    let root_val = kernel::structure::global_validity();
    let cond_cover_base =
        eff_nnz
            .saturating_mul(2_048)
            .max(clock::DetClock::work_units_to_sub_ticks(
                math::PROBING_ADDITIVE_FLOOR_WU,
            ));
    let mut loop_state = ProbeLoopState::new(cond_cover_base);
    let slice_opts = ProbeLoopOpts {
        acceptance,
        root_val,
        probing_roi,
        cancel,
    };

    if !ind_triggers.is_empty() {
        let mut slice_frame = clock.push_frame_sub_ticks(slice_cap_sub);
        let _reductions = probe_candidate_slice(
            ws,
            &mut engine,
            implications,
            &ind_triggers,
            slice_opts,
            &mut loop_state,
            slice_frame.clock_mut(),
        )?;
        let _ = slice_frame.finish();
    }
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(loop_state.progress);
    }

    // Generalized conditional cardinality covering refutations (sum y_s <= K, K >= 1).
    let groups = cover::extract::extract_covering_groups(ws, clock);
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(loop_state.progress);
    }
    if !groups.is_empty() {
        let mut cover_frame = clock.push_frame_sub_ticks(cover_cap_sub);
        let any_cover_progress = cover::refute::run_cardinality_covering_refutations(
            ws,
            implications,
            &groups,
            &mut loop_state.cost,
            probing_roi,
            cancel,
            cover_frame.clock_mut(),
        )?;
        let _ = cover_frame.finish();
        if any_cover_progress {
            loop_state.progress = true;
            loop_state.mark_cond_prober_dirty();
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(loop_state.progress);
            }
            engine.refresh_base(ws, clock);
        }
    }
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(loop_state.progress);
    }

    if !rest_candidates.is_empty() {
        let mut slice_frame = clock.push_frame_sub_ticks(slice_cap_sub);
        let _reductions = probe_candidate_slice(
            ws,
            &mut engine,
            implications,
            &rest_candidates,
            slice_opts,
            &mut loop_state,
            slice_frame.clock_mut(),
        )?;
        let _ = slice_frame.finish();
    }

    Ok(loop_state.progress)
}

#[derive(Clone, Copy)]
struct ProbeLoopOpts<'a> {
    acceptance: space::Acceptance,
    root_val: milp_core::space::validity::Validity,
    probing_roi: policy::Switch,
    cancel: Option<&'a clock::CancelToken>,
}

struct ProbeLoopState {
    cond_cover_base: u64,
    cond_cover_rem: u64,
    cond_cover_fruitless_streak: u32,
    progress: bool,
    cost: cover::ProbeCost,
    harvest: harvest::HarvestState,
    cond_prober: Option<cover::prober::SwitchProber>,
}

impl ProbeLoopState {
    fn new(cond_cover_base: u64) -> Self {
        Self {
            cond_cover_base,
            cond_cover_rem: cond_cover_base,
            cond_cover_fruitless_streak: 0,
            progress: false,
            cost: cover::ProbeCost::default(),
            harvest: harvest::HarvestState::default(),
            cond_prober: None,
        }
    }

    fn mark_cond_prober_dirty(&mut self) {
        if let Some(sp) = self.cond_prober.as_mut() {
            sp.mark_dirty();
        }
    }
}

/// Probes `candidates` in order until the slice is interrupted or stops paying off, and counts the
/// reductions found.
fn probe_candidate_slice(
    ws: &mut working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &mut kernel::structure::ImplicationTable,
    candidates: &[u32],
    opts: ProbeLoopOpts<'_>,
    state: &mut ProbeLoopState,
    clock: &mut clock::DetClock,
) -> Result<u64, record::Contradiction> {
    let cancel = opts.cancel;
    let slice_start_sub = clock.spent_sub_ticks();
    let mut slice_probes = 0_u64;
    let mut slice = SliceProber {
        ws,
        engine,
        implications,
        opts,
        state,
        fruitless_rem: cover::fruitless_allowance(clock),
        reductions: 0,
    };

    for &col_slot in candidates {
        if pacer::interrupted(cancel, clock) {
            return Ok(slice.reductions);
        }
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(
            clock.spent_sub_ticks().saturating_sub(slice_start_sub),
        );
        if opts.probing_roi.is_on()
            && slice_probes >= MIN_WARMUP_PROBES
            && spent_wu >= MIN_WARMUP_WORK_UNITS
            && slice.reductions.saturating_mul(1_000)
                < spent_wu.saturating_mul(MIN_REDUCTIONS_PER_K_WU)
        {
            break;
        }
        if !slice.ws.is_binary(col_slot) {
            continue;
        }
        if !opts.probing_roi.is_on() || slice.reductions > 0 {
            slice.fruitless_rem = u64::MAX;
        }
        if slice.fruitless_rem == 0 || !slice.state.cost.fits(1, clock) {
            return Ok(slice.reductions);
        }
        let probed = &mut slice.ws.log.counts.columns_probed;
        *probed = probed.saturating_add(1);
        slice_probes = slice_probes.saturating_add(1);

        let probe_start = clock.spent_sub_ticks();
        let low = slice.probe_branch(col_slot, 0, clock)?;
        let high = slice.probe_branch(col_slot, 1, clock)?;
        if !slice.settle(col_slot, low, high, clock)? {
            return Ok(slice.reductions);
        }
        // A finished candidate, harvest and refresh included, is the unit `fits` projects.
        let spent = clock.spent_sub_ticks().saturating_sub(probe_start);
        slice.state.cost.record(spent);
    }
    Ok(slice.reductions)
}

/// Working references and running totals of one candidate slice.
struct SliceProber<'a> {
    ws: &'a mut working::Working,
    engine: &'a mut disjunctive::SparseBranchEngine,
    implications: &'a mut kernel::structure::ImplicationTable,
    opts: ProbeLoopOpts<'a>,
    state: &'a mut ProbeLoopState,
    /// Work left for branches before the first reduction of the slice.
    fruitless_rem: u64,
    reductions: u64,
}

impl SliceProber<'_> {
    /// Propagates `col_slot = value` and checks the covering groups it reveals.
    fn probe_branch(
        &mut self,
        col_slot: u32,
        value: i64,
        clock: &mut clock::DetClock,
    ) -> Result<disjunctive::BranchOutcome, record::Contradiction> {
        let start = clock.spent_sub_ticks();
        let mut outcome = {
            let mut frame = clock.push_frame_sub_ticks(self.fruitless_rem);
            self.engine.probe_branch(
                self.ws,
                self.implications,
                col_slot,
                value,
                self.opts.cancel,
                frame.clock_mut(),
            )
        };
        let spent = clock.spent_sub_ticks().saturating_sub(start);
        self.fruitless_rem = self.fruitless_rem.saturating_sub(spent);
        self.refute_branch((col_slot, value), &mut outcome, clock)?;
        Ok(outcome)
    }

    /// Applies what both branches of `col_slot` prove; `false` when either was interrupted.
    fn settle(
        &mut self,
        col_slot: u32,
        low: disjunctive::BranchOutcome,
        high: disjunctive::BranchOutcome,
        clock: &mut clock::DetClock,
    ) -> Result<bool, record::Contradiction> {
        let (fixed_val, witness, changes) = match (low, high) {
            (disjunctive::BranchOutcome::Interrupted, _)
            | (_, disjunctive::BranchOutcome::Interrupted) => return Ok(false),
            (
                disjunctive::BranchOutcome::Infeasible { witness: w0 },
                disjunctive::BranchOutcome::Infeasible { witness: w1 },
            ) => {
                return Err(self.ws.reject(record::Contradiction::ProbeBothInfeasible {
                    column: problem::column::Id::new(col_slot),
                    low_witness: w0,
                    high_witness: w1,
                }));
            }
            (
                disjunctive::BranchOutcome::Infeasible { witness },
                disjunctive::BranchOutcome::Feasible { changes },
            ) => (1, witness, changes),
            (
                disjunctive::BranchOutcome::Feasible { changes },
                disjunctive::BranchOutcome::Infeasible { witness },
            ) => (0, witness, changes),
            (
                disjunctive::BranchOutcome::Feasible { changes: c0 },
                disjunctive::BranchOutcome::Feasible { changes: c1 },
            ) => {
                self.harvest_feasible(col_slot, &c0, &c1, clock)?;
                return Ok(true);
            }
        };
        let fix_out = harvest::apply_implied_branch_fixing(
            self.ws,
            col_slot,
            fixed_val,
            1 - fixed_val,
            witness,
            &changes,
        )?;
        if fix_out.reductions > 0 {
            self.note_reductions(fix_out.reductions);
            self.engine
                .refresh_changed_cols(self.ws, &fix_out.changed_cols, clock);
        }
        Ok(true)
    }

    /// Records both feasible branches as implications and applies what they have in common.
    fn harvest_feasible(
        &mut self,
        col_slot: u32,
        c0: &[disjunctive::BranchChange],
        c1: &[disjunctive::BranchChange],
        clock: &mut clock::DetClock,
    ) -> Result<(), record::Contradiction> {
        for (value, changes) in [(0, c0), (1, c1)] {
            harvest::record_feasible_probe(
                self.ws,
                self.implications,
                col_slot,
                value,
                changes,
                self.opts.root_val,
            );
        }
        let harvest_out = harvest::harvest_common_and_equiv(
            self.ws,
            col_slot,
            c0,
            c1,
            self.opts.acceptance,
            &mut self.state.harvest,
            clock,
        )?;
        if harvest_out.reductions > 0 {
            self.note_reductions(harvest_out.reductions);
            self.engine.refresh_incremental(
                self.ws,
                &harvest_out.changed_cols,
                &harvest_out.rewritten_cols,
                clock,
            );
        }
        Ok(())
    }

    fn note_reductions(&mut self, reductions: u64) {
        self.reductions = self.reductions.saturating_add(reductions);
        self.state.progress = true;
        self.state.mark_cond_prober_dirty();
    }

    /// Turns a feasible branch infeasible when a covering group it reveals has no solution.
    fn refute_branch(
        &mut self,
        (col_slot, probe_val): (u32, i64),
        outcome: &mut disjunctive::BranchOutcome,
        clock: &mut clock::DetClock,
    ) -> Result<(), record::Contradiction> {
        let disjunctive::BranchOutcome::Feasible { ref changes } = *outcome else {
            return Ok(());
        };
        let state = &mut *self.state;
        if state.cond_cover_rem == 0
            || !changes
                .iter()
                .any(|ch| ch.col != col_slot && ch.lower == ch.upper)
        {
            return Ok(());
        }
        let before = clock.spent_sub_ticks();
        let witness = {
            let mut ref_frame = clock.push_frame_sub_ticks(state.cond_cover_rem);
            cover::conditional::check_conditional_covering_refutation_with_prober(
                self.ws,
                self.engine,
                self.implications,
                cover::conditional::ProbeRefutationContext {
                    probe_col: col_slot,
                    probe_val,
                    changes,
                },
                &mut state.cond_prober,
                self.opts.cancel,
                ref_frame.clock_mut(),
            )?
        };
        let spent = clock.spent_sub_ticks().saturating_sub(before);
        if let Some(wit) = witness {
            state.cond_cover_fruitless_streak = 0;
            state.cond_cover_rem = state.cond_cover_rem.max(state.cond_cover_base / 2);
            *outcome = disjunctive::BranchOutcome::Infeasible { witness: wit };
        } else {
            state.cond_cover_rem = state.cond_cover_rem.saturating_sub(spent);
            state.cond_cover_fruitless_streak = state.cond_cover_fruitless_streak.saturating_add(1);
            if state.cond_cover_fruitless_streak >= 3 {
                state.cond_cover_rem /= 2;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests;
