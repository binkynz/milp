//! Multi-round exact MILP presolve orchestrator coordinating fixpoint tightening, clique and
//! implication reasoning, probing, substitutions, and column-stage reductions.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.

use milp_core::clock;
use milp_core::invariant;
use milp_core::model::{column, level, problem, row};
use milp_core::space::acceptor;
use milp_core::space::hold;
use milp_lp::structure as lp_structure;

use crate::clique;
use crate::clique::graph as clique_graph;
use crate::clique::pass as clique_pass;
use crate::emit;
use crate::outcome;
use crate::pass;
use crate::pass::{
    coefficient, dominated, dual_fix, indicator, parallel, parallel_row, probe as pass_probe,
    substitute,
};
use crate::record;
use crate::replay;
use crate::scheduler;
use crate::settings;
use crate::structure;
use crate::working;
use crate::working::row as working_row;

/// Empty [`hold::HoldLowering`] implementation used when presolving models without active holds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct NoHold;

impl NoHold {
    /// Creates a [`NoHold`] handle.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl hold::HoldLowering for NoHold {
    fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        (Vec::new(), Vec::new())
    }
}

/// Exact multi-round MILP presolve driver.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Presolve;

impl Presolve {
    /// Creates a [`Presolve`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Presolves `problem` under `settings`, honoring `lowering` holds and `acceptance` semantics,
    /// using an internal worker clock.
    #[must_use]
    pub fn run(
        problem: &problem::MipProblem,
        settings: settings::Settings,
        lowering: &impl hold::HoldLowering,
        acceptance: acceptor::Acceptance,
    ) -> outcome::Outcome {
        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);

        Self::run_scheduled(problem, settings, lowering, acceptance, &mut sched)
    }

    /// Presolves `problem` under `settings`, driven by caller-owned [`scheduler::PresolveScheduler`].
    #[must_use]
    pub fn run_scheduled(
        problem: &problem::MipProblem,
        settings: settings::Settings,
        lowering: &impl hold::HoldLowering,
        acceptance: acceptor::Acceptance,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
    ) -> outcome::Outcome {
        Self::run_scheduled_with_kept(problem, settings, lowering, acceptance, scheduler, &[])
    }

    /// Presolves `problem` under `settings`, preserving `kept_columns` (such as symmetry-support
    /// columns across root restarts) against elimination.
    #[must_use]
    pub fn run_scheduled_with_kept(
        problem: &problem::MipProblem,
        settings: settings::Settings,
        lowering: &impl hold::HoldLowering,
        acceptance: acceptor::Acceptance,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        kept_columns: &[column::Id],
    ) -> outcome::Outcome {
        let caps = match settings.mode {
            settings::PresolveMode::Off => {
                let mut counts = outcome::Counts::new();
                counts.work.entries = scheduler.elapsed_raw();
                return outcome::Outcome::Unchanged(counts);
            }
            settings::PresolveMode::On(caps) => caps,
        };

        let mut working = working::Working::from_problem_with_kept(problem, lowering, kept_columns);
        let cancel = scheduler.cancel_token();
        let nonzeros = u64::try_from(
            problem
                .rows()
                .iter()
                .map(|(_, r)| r.terms().len())
                .sum::<usize>(),
        )
        .unwrap_or(u64::MAX);
        let entry_cap = caps
            .entries(nonzeros)
            .max(settings.yield_settings.entry_floor.get());
        let enforce_yield = settings.yield_settings.gate == settings::YieldGateMode::On;
        if enforce_yield {
            let ys = settings.yield_settings;
            scheduler.init_pass_gates(
                nonzeros,
                [
                    ys.spec_for(scheduler::PassKind::PrimalFixpoint),
                    ys.spec_for(scheduler::PassKind::EmptyColumns),
                    ys.spec_for(scheduler::PassKind::RowGcd),
                    ys.spec_for(scheduler::PassKind::ImpliedIntegers),
                    ys.spec_for(scheduler::PassKind::Indicators),
                    ys.spec_for(scheduler::PassKind::CoefficientStrengthen),
                    ys.spec_for(scheduler::PassKind::ParallelRows),
                    ys.spec_for(scheduler::PassKind::CliqueExtract),
                    ys.spec_for(scheduler::PassKind::ImplicationGraph),
                    ys.spec_for(scheduler::PassKind::Probe),
                    ys.spec_for(scheduler::PassKind::Scc),
                    ys.spec_for(scheduler::PassKind::DoubletonSubstitute),
                    ys.spec_for(scheduler::PassKind::ColumnStage),
                ],
            );
        }
        let mut probe_report = pass_probe::ProbeReport::default();
        let mut rounds_done = 0_u32;
        let max_rounds = caps.rounds.get();
        let fixpoint_cap = settings.yield_settings.fixpoint_rounds.get();
        let mut hit_work_limit = false;
        let mut clique_rebuilds = 0_u32;
        let max_clique_rebuilds = settings.incremental.clique_rebuild_rounds.get();
        let coeff_sweeps = settings.incremental.coeff_tighten_sweeps.get();
        let prescreen_max_abs = settings.incremental.prescreen_bits.max_abs();

        for round in 0..max_rounds {
            let round_enforce = enforce_yield && round > 0;
            if !scheduler.poll().is_continue() {
                if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                    && has_journaled_reductions(&working)
                {
                    hit_work_limit = true;
                    break;
                }
                return stopped_outcome(problem, &working, rounds_done, scheduler);
            }
            if round > 0 && working.journal.log.work >= entry_cap {
                break;
            }
            rounds_done = rounds_done.saturating_add(1);
            let records_before = working.journal.log.records.len();
            let live_nnz_before = live_nonzeros(&working);
            let live_cols_before = live_columns(&working);

            // 1. Clean + Activity propagation fixpoint (capped iterations per round).
            if let Err(c) = Self::run_fixpoint(&mut working, scheduler, fixpoint_cap) {
                return infeasible_outcome(problem, &working, c, rounds_done);
            }
            if !scheduler.poll().is_continue() {
                if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                    && has_journaled_reductions(&working)
                {
                    hit_work_limit = true;
                    break;
                }
                return stopped_outcome(problem, &working, rounds_done, scheduler);
            }

            // 2. Empty column elimination + GCD scaling + Implied integers.
            if scheduler.begin_pass(scheduler::PassKind::EmptyColumns, round_enforce) {
                let res = pass::Empty::run(&mut working, acceptance, scheduler, cancel);
                let throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }
            if scheduler.begin_pass(scheduler::PassKind::RowGcd, round_enforce) {
                let res = pass::Gcd::run(&mut working, prescreen_max_abs, scheduler, cancel);
                let throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }
            if scheduler.begin_pass(scheduler::PassKind::ImpliedIntegers, round_enforce) {
                let res = pass::ImpliedInt::run(&mut working, prescreen_max_abs, scheduler, cancel);
                let throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }

            let trigger_state = pass::ScanTrigger::scan(&working::Primal::new(&working));

            // 3. Indicator resolution, complementary binary-pair tightening, coefficient tightening, and parallel rows.
            if (!working.matrix.indicators.is_empty()
                || (settings.strengthen == settings::StrengthenMode::On
                    && trigger_state.binaries == pass::BinaryPresence::Present))
                && scheduler.begin_pass(scheduler::PassKind::Indicators, round_enforce)
            {
                let res = indicator::run(&mut working, settings.strengthen, scheduler, cancel);
                let throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }

            let trigger_state = pass::ScanTrigger::scan(&working::Primal::new(&working));
            if settings.strengthen == settings::StrengthenMode::On
                && trigger_state.binaries == pass::BinaryPresence::Present
                && scheduler.begin_pass(scheduler::PassKind::CoefficientStrengthen, round_enforce)
            {
                let res = coefficient::run(&mut working, coeff_sweeps, scheduler, cancel);
                let throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }
            if trigger_state.live_rows == pass::LiveRowPresence::Present
                && scheduler.begin_pass(scheduler::PassKind::ParallelRows, round_enforce)
            {
                let res = parallel_row::run(&mut working, scheduler, cancel);
                let throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }

            // 4. Clique extraction, subsumption, clique tightening, and probing + SCC.
            if settings.strengthen == settings::StrengthenMode::On
                && trigger_state.binaries == pass::BinaryPresence::Present
                && working.journal.dirty.binary_dirty == working::BinaryDirty::Dirty
                && clique_rebuilds < max_clique_rebuilds
                && (!round_enforce
                    || scheduler.pass_allows_more(scheduler::PassKind::CliqueExtract)
                    || scheduler.pass_allows_more(scheduler::PassKind::ImplicationGraph)
                    || scheduler.pass_allows_more(scheduler::PassKind::Probe)
                    || scheduler.pass_allows_more(scheduler::PassKind::Scc))
            {
                working.journal.dirty.binary_dirty = working::BinaryDirty::Clean;
                clique_rebuilds = clique_rebuilds.saturating_add(1);
                let col_view = working.column_view();
                struct LiveRowSlice {
                    id: row::Id,
                    terms: Vec<(u32, i64)>,
                    lower: Option<i128>,
                    upper: Option<i128>,
                    placement: clique::RowPlacement,
                }

                let live_slices: Vec<LiveRowSlice> = working
                    .matrix
                    .rows
                    .iter()
                    .enumerate()
                    .filter(|&(_, listed)| listed.liveness() == working_row::Liveness::Live)
                    .map(|(r_i, listed)| {
                        let r_slot = u32::try_from(r_i).unwrap_or(0);
                        LiveRowSlice {
                            id: row::Id::new(r_slot),
                            terms: listed.terms().to_vec(),
                            lower: listed.lower(),
                            upper: listed.upper(),
                            placement: if listed.guard() == working_row::Guard::Protected {
                                clique::RowPlacement::Aside
                            } else {
                                clique::RowPlacement::Active
                            },
                        }
                    })
                    .collect();
                let iter_slices = || {
                    live_slices.iter().map(|slice| clique::RowSlice {
                        id: slice.id,
                        terms: &slice.terms,
                        lower: slice.lower,
                        upper: slice.upper,
                        placement: slice.placement,
                    })
                };
                let extract_start = scheduler.elapsed_raw();
                let Some(clique_table) = clique::CliqueTable::extract(
                    iter_slices(),
                    col_view,
                    settings.yield_settings.clique_limit.get(),
                    Some(scheduler),
                    cancel,
                ) else {
                    if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                        && has_journaled_reductions(&working)
                    {
                        hit_work_limit = true;
                        break;
                    }
                    return stopped_outcome(problem, &working, rounds_done, scheduler);
                };
                let extract_ticks = scheduler.elapsed_raw().saturating_sub(extract_start);
                if scheduler.begin_pass(scheduler::PassKind::CliqueExtract, round_enforce) {
                    let sub_res = clique_pass::CliquePass::remove_subsumed(
                        &mut working,
                        &clique_table,
                        scheduler,
                        cancel,
                    );
                    let sub_throttled = scheduler.is_pass_throttled();
                    match sub_res {
                        Err(c) => {
                            scheduler.end_pass();
                            return infeasible_outcome(problem, &working, c, rounds_done);
                        }
                        Ok(false) => {
                            scheduler.end_pass();
                            if !sub_throttled || !scheduler.poll().is_continue() {
                                if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                    && has_journaled_reductions(&working)
                                {
                                    hit_work_limit = true;
                                    break;
                                }
                                return stopped_outcome(problem, &working, rounds_done, scheduler);
                            }
                        }
                        Ok(true) => {
                            let tight_res = clique_pass::CliquePass::tighten_bounds(
                                &mut working,
                                &clique_table,
                                coeff_sweeps,
                                scheduler,
                                cancel,
                            );
                            let tight_throttled = scheduler.is_pass_throttled();
                            scheduler.end_pass();
                            match tight_res {
                                Err(c) => {
                                    return infeasible_outcome(problem, &working, c, rounds_done);
                                }
                                Ok(false) => {
                                    if !tight_throttled || !scheduler.poll().is_continue() {
                                        if scheduler.poll().cause()
                                            == Some(scheduler::StopCause::WorkLimit)
                                            && has_journaled_reductions(&working)
                                        {
                                            hit_work_limit = true;
                                            break;
                                        }
                                        return stopped_outcome(
                                            problem,
                                            &working,
                                            rounds_done,
                                            scheduler,
                                        );
                                    }
                                }
                                Ok(true) => {}
                            }
                        }
                    }
                    scheduler.charge_pass(scheduler::PassKind::CliqueExtract, extract_ticks);
                }

                if !round_enforce
                    || scheduler.pass_allows_more(scheduler::PassKind::Probe)
                    || scheduler.pass_allows_more(scheduler::PassKind::Scc)
                {
                    let mut impls =
                        clique_graph::ImplicationGraph::new(working.columns.boxes.len());
                    let impl_start = scheduler.elapsed_raw();
                    if !impls.populate_from(
                        iter_slices(),
                        &clique_table,
                        working.column_view(),
                        Some(scheduler),
                        cancel,
                    ) {
                        if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                            && has_journaled_reductions(&working)
                        {
                            hit_work_limit = true;
                            break;
                        }
                        return stopped_outcome(problem, &working, rounds_done, scheduler);
                    }
                    let impl_ticks = scheduler.elapsed_raw().saturating_sub(impl_start);
                    scheduler.charge_pass(scheduler::PassKind::ImplicationGraph, impl_ticks);

                    if scheduler.begin_pass(scheduler::PassKind::Probe, round_enforce) {
                        let res = pass_probe::Probe::run(
                            &mut working,
                            &mut impls,
                            &mut probe_report,
                            scheduler,
                            cancel,
                        );
                        let throttled = scheduler.is_pass_throttled();
                        scheduler.end_pass();
                        match res {
                            Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                            Ok(false) => {
                                if !throttled || !scheduler.poll().is_continue() {
                                    if scheduler.poll().cause()
                                        == Some(scheduler::StopCause::WorkLimit)
                                        && has_journaled_reductions(&working)
                                    {
                                        hit_work_limit = true;
                                        break;
                                    }
                                    return stopped_outcome(
                                        problem,
                                        &working,
                                        rounds_done,
                                        scheduler,
                                    );
                                }
                            }
                            Ok(true) => {}
                        }
                    }
                    if scheduler.begin_pass(scheduler::PassKind::Scc, round_enforce) {
                        let res = clique_pass::CliquePass::harvest_scc(
                            &mut working,
                            &impls,
                            scheduler,
                            cancel,
                        );
                        let throttled = scheduler.is_pass_throttled();
                        scheduler.end_pass();
                        match res {
                            Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                            Ok(false) => {
                                if !throttled || !scheduler.poll().is_continue() {
                                    if scheduler.poll().cause()
                                        == Some(scheduler::StopCause::WorkLimit)
                                        && has_journaled_reductions(&working)
                                    {
                                        hit_work_limit = true;
                                        break;
                                    }
                                    return stopped_outcome(
                                        problem,
                                        &working,
                                        rounds_done,
                                        scheduler,
                                    );
                                }
                            }
                            Ok(true) => {}
                        }
                    }
                }
            }

            // 5. Substitutions + column-stage reductions + final clean pass.
            if trigger_state.live_rows == pass::LiveRowPresence::Present
                && scheduler.begin_pass(scheduler::PassKind::DoubletonSubstitute, round_enforce)
            {
                let res = substitute::run(&mut working, acceptance, scheduler, cancel);
                let throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }

            let col_stage_enforce = enforce_yield && round > 0;
            if (!col_stage_enforce || scheduler.pass_allows_more(scheduler::PassKind::ColumnStage))
                && scheduler.begin_pass(scheduler::PassKind::ColumnStage, col_stage_enforce)
            {
                let par_res = parallel::run(
                    &mut working,
                    problem,
                    settings::ColumnStageMode::On(settings::ColumnReach::DEFAULT),
                    acceptance,
                    scheduler,
                    cancel,
                );
                let par_throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match par_res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !par_throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }
            if (!col_stage_enforce || scheduler.pass_allows_more(scheduler::PassKind::ColumnStage))
                && scheduler.begin_pass(scheduler::PassKind::ColumnStage, col_stage_enforce)
            {
                let dom_res = dominated::run(
                    &mut working,
                    settings::ColumnStageMode::On(settings::ColumnReach::DEFAULT),
                    acceptance,
                    scheduler,
                    cancel,
                );
                let dom_throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match dom_res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !dom_throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }
            let dual_mode = match acceptance {
                acceptor::Acceptance::Every => settings::DualFixMode::On,
                acceptor::Acceptance::Refusing | _ => settings::DualFixMode::Off,
            };
            if (!col_stage_enforce || scheduler.pass_allows_more(scheduler::PassKind::ColumnStage))
                && scheduler.begin_pass(scheduler::PassKind::ColumnStage, col_stage_enforce)
            {
                let dual_res =
                    dual_fix::run(&mut working, dual_mode, acceptance, scheduler, cancel);
                let dual_throttled = scheduler.is_pass_throttled();
                scheduler.end_pass();
                match dual_res {
                    Err(c) => return infeasible_outcome(problem, &working, c, rounds_done),
                    Ok(false) => {
                        if !dual_throttled || !scheduler.poll().is_continue() {
                            if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                                && has_journaled_reductions(&working)
                            {
                                hit_work_limit = true;
                                break;
                            }
                            return stopped_outcome(problem, &working, rounds_done, scheduler);
                        }
                    }
                    Ok(true) => {}
                }
            }

            if let Err(c) = Self::run_fixpoint(&mut working, scheduler, fixpoint_cap) {
                return infeasible_outcome(problem, &working, c, rounds_done);
            }
            if !scheduler.poll().is_continue() {
                if scheduler.poll().cause() == Some(scheduler::StopCause::WorkLimit)
                    && has_journaled_reductions(&working)
                {
                    hit_work_limit = true;
                    break;
                }
                return stopped_outcome(problem, &working, rounds_done, scheduler);
            }

            let new_records = working
                .journal
                .log
                .records
                .len()
                .saturating_sub(records_before);
            if new_records == 0 {
                break;
            }
            if enforce_yield && rounds_done >= settings.yield_settings.min_rounds_before_least.get()
            {
                let live_nnz_after = live_nonzeros(&working);
                let live_cols_after = live_columns(&working);
                let removed_nnz = live_nnz_before.saturating_sub(live_nnz_after);
                let removed_cols = live_cols_before.saturating_sub(live_cols_after);
                if !caps.enough(removed_nnz, live_nnz_before)
                    && !caps.enough(removed_cols, live_cols_before)
                {
                    break;
                }
            }
        }

        // Emit reduced problem + Postsolve + Structure (falling back to empty Structure on WorkLimit).
        let (reduced, postsolve) = emit::run(&working, problem);
        let populated = if hit_work_limit || !scheduler.poll().is_continue() {
            if scheduler.poll().cause() == Some(scheduler::StopCause::Cancelled)
                || !has_journaled_reductions(&working)
            {
                return stopped_outcome(problem, &working, rounds_done, scheduler);
            }
            lp_structure::Structure::new()
        } else if let Some(st) = structure::extract(
            &reduced,
            &probe_report.observations,
            &postsolve,
            settings.structure,
            scheduler,
        ) {
            st
        } else if scheduler.poll().cause() == Some(scheduler::StopCause::Cancelled)
            || !has_journaled_reductions(&working)
        {
            return stopped_outcome(problem, &working, rounds_done, scheduler);
        } else {
            lp_structure::Structure::new()
        };
        let mut counts = tally_counts(problem, &working, rounds_done);
        counts.totals.rows =
            u64::try_from(problem.rows().len().saturating_sub(reduced.rows().len()))
                .unwrap_or(u64::MAX);
        counts.totals.columns = u64::try_from(
            problem
                .columns()
                .len()
                .saturating_sub(reduced.columns().len()),
        )
        .unwrap_or(u64::MAX);
        let orig_nnz: usize = problem.rows().iter().map(|(_, r)| r.terms().len()).sum();
        let red_nnz: usize = reduced.rows().iter().map(|(_, r)| r.terms().len()).sum();
        counts.totals.nonzeros =
            u64::try_from(orig_nnz.saturating_sub(red_nnz)).unwrap_or(u64::MAX);

        if working.journal.log.records.is_empty()
            && working.matrix.substitutions.is_empty()
            && populated.cliques.records().is_empty()
            && populated.implications.records().is_empty()
            && populated.vubs.iter().next().is_none()
            && populated.gub_links.records().is_empty()
        {
            return outcome::Outcome::Unchanged(counts);
        }

        match outcome::Reduced::new(reduced, postsolve, counts, problem.families(), populated) {
            Some(res) => outcome::Outcome::Reduced(res),
            None => outcome::Outcome::Unchanged(counts),
        }
    }

    fn run_fixpoint(
        working: &mut working::Working,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        fixpoint_cap: u32,
    ) -> Result<(), outcome::Contradiction> {
        let cancel = scheduler.cancel_token();
        for _ in 0..fixpoint_cap {
            working.consume_rewritten();
            if working.journal.dirty.is_rows_empty() {
                break;
            }
            let dirty = working.journal.dirty.take_rows_sorted();
            if !pass::Clean::run(working, &dirty, scheduler, cancel)? {
                break;
            }
            if !pass::Activity::run(working, &dirty, scheduler, cancel)? {
                break;
            }
        }

        Ok(())
    }
}

fn has_journaled_reductions(working: &working::Working) -> bool {
    !working.journal.log.records.is_empty() || !working.matrix.substitutions.is_empty()
}

fn live_nonzeros(working: &working::Working) -> u64 {
    working
        .matrix
        .rows
        .iter()
        .filter(|r| r.liveness() == working_row::Liveness::Live)
        .map(|r| u64::try_from(r.terms().len()).unwrap_or(u64::MAX))
        .fold(0_u64, u64::saturating_add)
}

fn live_columns(working: &working::Working) -> u64 {
    let count = (0..working.columns.boxes.len())
        .filter(|&idx| {
            let Ok(col_slot) = u32::try_from(idx) else {
                return false;
            };
            if working.is_eliminated(col_slot) {
                return false;
            }
            let (Some(b), Some(o)) = (
                working.columns.boxes.get(idx),
                working.columns.opens.get(idx),
            ) else {
                return false;
            };
            !(o.both_bounded() && b.is_fixed())
        })
        .count();

    u64::try_from(count).unwrap_or(u64::MAX)
}

fn stopped_outcome(
    problem: &problem::MipProblem,
    working: &working::Working,
    rounds: u32,
    scheduler: &scheduler::PresolveScheduler<'_>,
) -> outcome::Outcome {
    let cause = scheduler
        .poll()
        .cause()
        .unwrap_or(scheduler::StopCause::WorkLimit);
    let mut counts = tally_counts(problem, working, rounds);
    counts.work.entries = counts.work.entries.max(scheduler.elapsed_raw());

    outcome::Outcome::Stopped(outcome::Stopped::new(cause, counts))
}

fn infeasible_outcome(
    problem: &problem::MipProblem,
    working: &working::Working,
    contradiction: outcome::Contradiction,
    rounds: u32,
) -> outcome::Outcome {
    let records = working.journal.log.records.clone();
    let chain = replay::chain(problem, &records, &contradiction);
    let counts = tally_counts(problem, working, rounds);

    outcome::Outcome::Infeasible(outcome::Infeasible::new(
        records,
        chain,
        contradiction,
        counts,
    ))
}

pub(crate) fn tally_counts(
    _problem: &problem::MipProblem,
    working: &working::Working,
    rounds: u32,
) -> outcome::Counts {
    let mut counts = outcome::Counts::new();
    counts.work.rounds = rounds;
    counts.work.entries = working.journal.log.work;
    for rec in &working.journal.log.records {
        match rec {
            record::Record::Tightened { .. }
            | record::Record::CliqueTightened { .. }
            | record::Record::ComplementaryTightened { .. } => {
                counts.columns.tightened = counts.columns.tightened.saturating_add(1);
            }
            record::Record::ProbedTightened { .. } => {
                counts.columns.tightened = counts.columns.tightened.saturating_add(1);
                counts.structure.probed_tightened =
                    counts.structure.probed_tightened.saturating_add(1);
            }
            record::Record::RowScaled { .. } => {
                counts.structure.scaled = counts.structure.scaled.saturating_add(1);
            }
            record::Record::CoefficientTightened { .. }
            | record::Record::CliqueCoefficientTightened { .. }
            | record::Record::ProbedCoefficientTightened { .. } => {
                counts.structure.coefficients = counts.structure.coefficients.saturating_add(1);
            }
            record::Record::RowMerged { .. } => {
                counts.structure.parallel_rows = counts.structure.parallel_rows.saturating_add(1);
            }
            record::Record::ImpliedInteger { .. } => {
                counts.columns.implied_integers = counts.columns.implied_integers.saturating_add(1);
            }
            record::Record::Substituted { .. }
            | record::Record::ScaledSubstituted { .. }
            | record::Record::SlackFolded { .. }
            | record::Record::BoundSubstituted { .. } => {
                counts.columns.substituted = counts.columns.substituted.saturating_add(1);
            }
            record::Record::ProbedSubstituted { .. } => {
                counts.structure.equivalences = counts.structure.equivalences.saturating_add(1);
                counts.columns.substituted = counts.columns.substituted.saturating_add(1);
            }
            record::Record::CliqueSubsumedRemoved { .. } => {
                counts.structure.clique_removed = counts.structure.clique_removed.saturating_add(1);
            }
            record::Record::SideDropped { .. } | record::Record::CliqueSideDropped { .. } => {
                counts.structure.sides_dropped = counts.structure.sides_dropped.saturating_add(1);
            }
            record::Record::Merged { .. } => {
                counts.columns.merged = counts.columns.merged.saturating_add(1);
            }
            record::Record::Fixed { fixing, .. } => {
                counts.columns.fixed = counts.columns.fixed.saturating_add(1);
                match fixing {
                    record::Fixing::Probed => {
                        counts.structure.probed_fixed =
                            counts.structure.probed_fixed.saturating_add(1);
                    }
                    record::Fixing::Dominated => {
                        counts.columns.dominated = counts.columns.dominated.saturating_add(1);
                    }
                    record::Fixing::Dual => {
                        counts.columns.dual_fixed = counts.columns.dual_fixed.saturating_add(1);
                    }
                    record::Fixing::Forced | record::Fixing::Chosen => {}
                }
            }
            record::Record::RowRemoved { .. }
            | record::Record::CliqueRowRemoved { .. }
            | record::Record::Joined { .. } => {}
            record::Record::ComplementaryBranchEliminated { .. } => {
                counts.columns.fixed = counts.columns.fixed.saturating_add(1);
            }
        }
    }

    counts
}
