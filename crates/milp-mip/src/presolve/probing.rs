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

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, domain, problem, space};

use super::{cover, disjunctive, math, record, reduce, working};
use crate::{kernel, policy};

const ROI_WEIGHT_FIXING: u128 = 100;
const ROI_WEIGHT_AGG: u128 = 80;
const ROI_WEIGHT_COEFF: u128 = 60;
const ROI_WEIGHT_BOUND: u128 = 60;
const ROI_WEIGHT_CLIQUE: u128 = 1;
const MAX_NONBIN_OBS_CREDIT_PER_PROBE: usize = 1;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ProbeCandidateKey {
    ind_impact_inv: usize,
    big_m_impact_inv: usize,
    total_impact_inv: usize,
    card_count_inv: usize,
    col_slot: u32,
}

/// Runs generalized ranked probing + cardinality covering refutations over `ws`.
///
/// Returns `Ok(true)` if any fixing, tightening, binary equivalence, or refutation occurred.
pub fn run(
    ws: &mut working::Working,
    implications: &mut kernel::structure::ImplicationTable,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    run_with_policy(
        ws,
        implications,
        acceptance,
        16,
        policy::Switch::On,
        cancel,
        clock,
    )
}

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
    let slice_cap_wu = (total_budget_wu * 2 / 3).max(2_048);
    let rest_cap_wu = (total_budget_wu / 2).max(1_536);
    let cover_cap_wu = (total_budget_wu / 2).max(2_048);
    let slice_cap_sub = clock::DetClock::work_units_to_sub_ticks(slice_cap_wu);
    let rest_cap_sub = clock::DetClock::work_units_to_sub_ticks(rest_cap_wu);
    let cover_cap_sub = clock::DetClock::work_units_to_sub_ticks(cover_cap_wu);
    let total_probe_sub = slice_cap_sub
        .saturating_add(rest_cap_sub)
        .saturating_add(cover_cap_sub)
        .saturating_add(clock::DetClock::work_units_to_sub_ticks(
            (total_budget_wu / 4).max(1_024),
        ));
    let mut probe_frame = clock.push_frame_sub_ticks(total_probe_sub);
    let clock = probe_frame.clock_mut();
    let mut engine = disjunctive::SparseBranchEngine::new(ws, clock);

    // Rank all unfixed binary columns deterministically, partitioning explicit indicator
    // triggers and linear big-M switches before general high-impact candidates so conditional
    // mode switches trigger refutations before large global cover enumeration.
    let (ind_triggers, rest_candidates) =
        rank_binary_probe_candidates_metered(ws, cancel, Some(clock));
    let root_val = kernel::structure::global_validity();
    let cond_cover_base =
        clock::DetClock::work_units_to_sub_ticks(total_budget_wu.saturating_mul(2));
    let eff_nnz = math::effective_presolve_nnz(live_nnz);
    let eff_bins = if unfixed_bins == 0 {
        0
    } else {
        math::effective_presolve_nnz(unfixed_bins)
    };
    let slice_roi_base_wu = (eff_nnz / 32)
        .saturating_add(eff_bins / 16)
        .saturating_add(1_024);
    let mut loop_state = ProbeLoopState {
        cond_cover_base,
        cond_cover_rem: cond_cover_base,
        cond_cover_fruitless_streak: 0,
        progress: false,
        cost: cover::ProbeCost::default(),
    };
    let slice_opts = ProbeLoopOpts {
        acceptance,
        root_val,
        probing_roi,
        slice_roi_base_wu,
        cancel,
    };

    if !ind_triggers.is_empty() {
        let mut slice_frame = clock.push_frame_sub_ticks(slice_cap_sub);
        probe_candidate_slice(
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
    let groups = cover::extract_covering_groups(ws);
    if !groups.is_empty() {
        let mut cover_frame = clock.push_frame_sub_ticks(cover_cap_sub);
        let any_cover_progress = cover::run_cardinality_covering_refutations(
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
        let mut slice_frame = clock.push_frame_sub_ticks(rest_cap_sub);
        probe_candidate_slice(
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
    slice_roi_base_wu: u64,
    cancel: Option<&'a clock::CancelToken>,
}

struct ProbeLoopState {
    cond_cover_base: u64,
    cond_cover_rem: u64,
    cond_cover_fruitless_streak: u32,
    progress: bool,
    cost: cover::ProbeCost,
}

fn probe_candidate_slice(
    ws: &mut working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &mut kernel::structure::ImplicationTable,
    candidates: &[u32],
    opts: ProbeLoopOpts<'_>,
    state: &mut ProbeLoopState,
    clock: &mut clock::DetClock,
) -> Result<(), record::Contradiction> {
    let cancel = opts.cancel;
    let slice_start_sub = clock.spent_sub_ticks();
    let mut slice_probes = 0_u64;
    let mut slice_yield_score = 0_u128;
    let mut strong_yield_credit = 0_u64;
    let adaptive_roi = opts.probing_roi.is_on();

    for &col_slot in candidates {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(());
        }
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(
            clock.spent_sub_ticks().saturating_sub(slice_start_sub),
        );
        let roi_base = opts.slice_roi_base_wu.saturating_add(if adaptive_roi {
            strong_yield_credit
        } else {
            0
        });
        if !math::roi_budget_allows(
            spent_wu,
            roi_base,
            slice_probes,
            slice_yield_score,
            adaptive_roi,
        ) {
            break;
        }
        if !ws.is_binary(col_slot) {
            continue;
        }
        if !state.cost.fits(1, clock) {
            return Ok(());
        }
        ws.counts.columns_probed = ws.counts.columns_probed.saturating_add(1);
        slice_probes = slice_probes.saturating_add(1);

        let probe_start = clock.spent_sub_ticks();
        let mut out_0 = engine.probe_branch(ws, implications, col_slot, 0, cancel, clock);
        maybe_refute_branch(
            &mut RefuteEnv {
                ws,
                engine,
                implications,
                cancel,
                clock,
            },
            (col_slot, 0),
            &mut out_0,
            state,
        )?;
        let mut out_1 = engine.probe_branch(ws, implications, col_slot, 1, cancel, clock);
        maybe_refute_branch(
            &mut RefuteEnv {
                ws,
                engine,
                implications,
                cancel,
                clock,
            },
            (col_slot, 1),
            &mut out_1,
            state,
        )?;

        match (out_0, out_1) {
            (disjunctive::BranchOutcome::Interrupted, _)
            | (_, disjunctive::BranchOutcome::Interrupted) => return Ok(()),
            (
                disjunctive::BranchOutcome::Infeasible { witness: w0 },
                disjunctive::BranchOutcome::Infeasible { witness: w1 },
            ) => {
                let c = record::Contradiction::ProbeBothInfeasible {
                    column: problem::column::Id::new(col_slot),
                    low_witness: w0,
                    high_witness: w1,
                };
                ws.record_contradiction(c.clone());
                return Err(c);
            }
            (
                disjunctive::BranchOutcome::Infeasible { witness },
                disjunctive::BranchOutcome::Feasible { changes },
            ) => {
                let prev_fixings = ws.counts.probing_fixings;
                if apply_implied_branch_fixing(ws, col_slot, 1, 0, witness, &changes)? {
                    let gained = ws
                        .counts
                        .probing_fixings
                        .saturating_sub(prev_fixings)
                        .max(1);
                    let gained_u128 = u128::try_from(gained).unwrap_or(1);
                    slice_yield_score = slice_yield_score
                        .saturating_add(gained_u128.saturating_mul(ROI_WEIGHT_FIXING));
                    strong_yield_credit = strong_yield_credit
                        .saturating_add(u64::try_from(gained).unwrap_or(1).saturating_mul(1_024));
                    state.progress = true;
                    engine.refresh_base(ws, clock);
                }
            }
            (
                disjunctive::BranchOutcome::Feasible { changes },
                disjunctive::BranchOutcome::Infeasible { witness },
            ) => {
                let prev_fixings = ws.counts.probing_fixings;
                if apply_implied_branch_fixing(ws, col_slot, 0, 1, witness, &changes)? {
                    let gained = ws
                        .counts
                        .probing_fixings
                        .saturating_sub(prev_fixings)
                        .max(1);
                    let gained_u128 = u128::try_from(gained).unwrap_or(1);
                    slice_yield_score = slice_yield_score
                        .saturating_add(gained_u128.saturating_mul(ROI_WEIGHT_FIXING));
                    strong_yield_credit = strong_yield_credit
                        .saturating_add(u64::try_from(gained).unwrap_or(1).saturating_mul(1_024));
                    state.progress = true;
                    engine.refresh_base(ws, clock);
                }
            }
            (
                disjunctive::BranchOutcome::Feasible { changes: c0 },
                disjunctive::BranchOutcome::Feasible { changes: c1 },
            ) => {
                let (nonbin0, bin_edge0, _obs_0) =
                    record_feasible_probe(ws, implications, col_slot, 0, &c0, opts.root_val);
                let (nonbin1, bin_edge1, _obs_1) =
                    record_feasible_probe(ws, implications, col_slot, 1, &c1, opts.root_val);
                let obs_credit = nonbin0
                    .saturating_add(nonbin1)
                    .min(MAX_NONBIN_OBS_CREDIT_PER_PROBE);
                let bin_edge_credit = bin_edge0.saturating_add(bin_edge1).min(1);
                slice_yield_score = slice_yield_score
                    .saturating_add(u128::try_from(obs_credit).unwrap_or(0))
                    .saturating_add(
                        u128::try_from(bin_edge_credit)
                            .unwrap_or(0)
                            .saturating_mul(ROI_WEIGHT_CLIQUE),
                    );

                let prev_fixings = ws.counts.probing_fixings;
                let prev_subs = ws.substitutions.len();
                let prev_coeffs = ws.counts.coeffs_tightened;
                let harvested =
                    harvest_common_and_equiv(ws, col_slot, &c0, &c1, opts.acceptance, clock)?;
                let lifted = lift_probed_row_coefficients(
                    ws,
                    col_slot,
                    &c0,
                    &c1,
                    opts.acceptance,
                    cancel,
                    clock,
                );
                let cancelled_rows = if lifted || harvested {
                    cross_row_cancel_probed(ws, col_slot, opts.acceptance, cancel, clock)?
                } else {
                    false
                };
                if harvested || lifted || cancelled_rows {
                    let fix_gain = ws.counts.probing_fixings.saturating_sub(prev_fixings);
                    let agg_gain = ws.substitutions.len().saturating_sub(prev_subs);
                    let coeff_gain = ws.counts.coeffs_tightened.saturating_sub(prev_coeffs);
                    let fix_u128 = u128::try_from(fix_gain).unwrap_or(0);
                    let agg_u128 = u128::try_from(agg_gain).unwrap_or(0);
                    let coeff_u128 = u128::try_from(coeff_gain).unwrap_or(0);
                    let total_strong = fix_gain
                        .saturating_add(agg_gain)
                        .saturating_add(coeff_gain)
                        .max(1);
                    let bound_credit = if fix_gain == 0 && agg_gain == 0 && coeff_gain == 0 {
                        ROI_WEIGHT_BOUND
                    } else {
                        0
                    };
                    slice_yield_score = slice_yield_score
                        .saturating_add(fix_u128.saturating_mul(ROI_WEIGHT_FIXING))
                        .saturating_add(agg_u128.saturating_mul(ROI_WEIGHT_AGG))
                        .saturating_add(coeff_u128.saturating_mul(ROI_WEIGHT_COEFF))
                        .saturating_add(bound_credit);
                    strong_yield_credit = strong_yield_credit.saturating_add(
                        u64::try_from(total_strong).unwrap_or(1).saturating_mul(512),
                    );
                    state.progress = true;
                    engine.refresh_base(ws, clock);
                }
            }
        }
        // A finished candidate, harvest and refresh included, is the unit `fits` projects.
        state
            .cost
            .record(clock.spent_sub_ticks().saturating_sub(probe_start));
    }

    Ok(())
}

struct RefuteEnv<'a> {
    ws: &'a working::Working,
    engine: &'a mut disjunctive::SparseBranchEngine,
    implications: &'a kernel::structure::ImplicationTable,
    cancel: Option<&'a clock::CancelToken>,
    clock: &'a mut clock::DetClock,
}

fn maybe_refute_branch(
    env: &mut RefuteEnv<'_>,
    (col_slot, probe_val): (u32, i64),
    outcome: &mut disjunctive::BranchOutcome,
    state: &mut ProbeLoopState,
) -> Result<(), record::Contradiction> {
    let disjunctive::BranchOutcome::Feasible { ref changes } = *outcome else {
        return Ok(());
    };
    if state.cond_cover_rem == 0
        || !changes
            .iter()
            .any(|ch| ch.col != col_slot && ch.lower == ch.upper)
    {
        return Ok(());
    }
    let before = env.clock.spent_sub_ticks();
    let witness = {
        let mut ref_frame = env.clock.push_frame_sub_ticks(state.cond_cover_rem);
        cover::check_conditional_covering_refutation(
            env.ws,
            env.engine,
            env.implications,
            cover::ProbeRefutationContext {
                probe_col: col_slot,
                probe_val,
                changes,
            },
            env.cancel,
            ref_frame.clock_mut(),
        )?
    };
    let spent = env.clock.spent_sub_ticks().saturating_sub(before);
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

fn apply_implied_branch_fixing(
    ws: &mut working::Working,
    col_slot: u32,
    fixed_val: i64,
    infeasible_val: i64,
    witness: Option<problem::constraint::Id>,
    changes: &[disjunctive::BranchChange],
) -> Result<bool, record::Contradiction> {
    ws.probe_observations.push(record::ProbeObservation {
        column: col_slot,
        value: infeasible_val,
        verdict: record::ProbeVerdict::Infeasible,
        implied: Vec::new(),
    });
    let mut updated = false;
    match ws.fix_column(col_slot, fixed_val, record::Fixing::Probed, witness) {
        working::BoundUpdate::Infeasible => {
            return Err(ws
                .contradiction
                .clone()
                .unwrap_or(record::Contradiction::Column {
                    column: problem::column::Id::new(col_slot),
                    row: witness,
                }));
        }
        working::BoundUpdate::Updated => {
            ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
            updated = true;
        }
        working::BoundUpdate::Unchanged => {}
    }
    for ch in changes {
        if ch.col == col_slot {
            continue;
        }
        for (side, val) in [
            (domain::Side::Lower, ch.lower),
            (domain::Side::Upper, ch.upper),
        ] {
            match ws.tighten_bound(ch.col, side, val, record::Fixing::Probed, witness) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(ch.col),
                            row: witness,
                        },
                    ));
                }
                working::BoundUpdate::Updated => {
                    updated = true;
                }
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    Ok(updated)
}

#[cfg(test)]
fn rank_binary_probe_candidates(ws: &working::Working) -> (Vec<u32>, Vec<u32>) {
    rank_binary_probe_candidates_metered(ws, None, None)
}

fn rank_binary_probe_candidates_metered(
    ws: &working::Working,
    cancel: Option<&clock::CancelToken>,
    mut clock: Option<&mut clock::DetClock>,
) -> (Vec<u32>, Vec<u32>) {
    let big_m_scores = detect_linear_big_m_switches(ws, cancel, clock.as_deref_mut());
    let num_cols = ws.boxes.len();
    let mut live_row_deg = vec![0_usize; num_cols];
    for slot in 0..num_cols {
        if clock::CancelToken::any_cancelled(cancel)
            || clock
                .as_deref()
                .is_some_and(clock::DetClock::is_frame_expired)
        {
            break;
        }
        if let Some(rs) = ws.row_inc.get(slot) {
            if let Some(clk) = clock.as_deref_mut()
                && !rs.is_empty()
            {
                let wu = u64::try_from(rs.len().div_ceil(8)).unwrap_or(1);
                clk.record(clock::CounterFamily::Propagation, wu);
            }
            let mut deg = 0_usize;
            let mut weighted_deg = 0_usize;
            for &r in rs {
                let Some(rw) = ws.rows.get(r) else {
                    continue;
                };
                if !rw.live {
                    continue;
                }
                deg = deg.saturating_add(1);
                let is_eq = rw.lower.is_some() && rw.lower == rw.upper;
                let short_bonus = if rw.terms.len() <= 4 {
                    2_usize
                } else if rw.terms.len() <= 8 {
                    1_usize
                } else {
                    0_usize
                };
                weighted_deg = weighted_deg
                    .saturating_add(1)
                    .saturating_add(if is_eq { 2 } else { 0 })
                    .saturating_add(short_bonus);
            }
            if let Some(dst) = live_row_deg.get_mut(slot) {
                *dst = weighted_deg.max(deg);
            }
        }
    }

    let mut keyed = Vec::new();
    for slot in 0..num_cols {
        if clock::CancelToken::any_cancelled(cancel)
            || clock
                .as_deref()
                .is_some_and(clock::DetClock::is_frame_expired)
        {
            break;
        }
        let Ok(col_slot) = u32::try_from(slot) else {
            break;
        };
        if !ws.is_binary(col_slot) || ws.eliminated.get(slot).copied().unwrap_or(true) {
            continue;
        }
        if let Some(clk) = clock.as_deref_mut()
            && slot.is_multiple_of(8)
        {
            clk.record(clock::CounterFamily::Propagation, 1);
        }
        let mut ind_impact = 0_usize;
        if let Some(ind_list) = ws.ind_lit_inc.get(slot) {
            for &i_idx in ind_list {
                let Some(ind) = ws.indicators.get(i_idx) else {
                    continue;
                };
                if !ind.live {
                    continue;
                }
                if let Some(clk) = clock.as_deref_mut() {
                    let wu = u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1);
                    clk.record(clock::CounterFamily::Propagation, wu);
                }
                let coupled_deg: usize = ind
                    .terms
                    .iter()
                    .map(|&(t_col, _)| live_row_deg.get(t_col as usize).copied().unwrap_or(0))
                    .sum();
                ind_impact = ind_impact.saturating_add(1).saturating_add(
                    ind.terms
                        .len()
                        .saturating_mul(1usize.saturating_add(coupled_deg)),
                );
            }
        }
        let big_m_impact = big_m_scores.get(slot).copied().unwrap_or(0);
        let card_cnt = ws.card_inc.get(slot).map_or(0, |v| {
            v.iter()
                .filter(|&&k| ws.cardinalities.get(k).is_some_and(|c| c.live))
                .count()
        });
        let row_cnt = live_row_deg.get(slot).copied().unwrap_or(0);
        let pay_cnt = ws.ind_pay_inc.get(slot).map_or(0, |v| {
            v.iter()
                .filter(|&&i| ws.indicators.get(i).is_some_and(|ind| ind.live))
                .count()
        });
        let total_impact = ind_impact
            .saturating_add(big_m_impact.saturating_mul(2))
            .saturating_add(card_cnt.saturating_mul(4))
            .saturating_add(row_cnt)
            .saturating_add(pay_cnt.saturating_mul(2));
        if total_impact == 0 {
            continue;
        }

        keyed.push(ProbeCandidateKey {
            ind_impact_inv: usize::MAX.saturating_sub(ind_impact),
            big_m_impact_inv: usize::MAX.saturating_sub(big_m_impact),
            total_impact_inv: usize::MAX.saturating_sub(total_impact),
            card_count_inv: usize::MAX.saturating_sub(card_cnt),
            col_slot,
        });
    }
    if let Some(clk) = clock
        && !keyed.is_empty()
    {
        let wu = u64::try_from(keyed.len().div_ceil(8)).unwrap_or(1);
        clk.record(clock::CounterFamily::Propagation, wu);
    }
    keyed.sort_unstable();
    let ind_triggers = keyed
        .iter()
        .filter(|k| k.ind_impact_inv < usize::MAX || k.big_m_impact_inv < usize::MAX)
        .map(|k| k.col_slot)
        .collect();
    let rest_candidates = keyed
        .into_iter()
        .filter(|k| k.ind_impact_inv == usize::MAX && k.big_m_impact_inv == usize::MAX)
        .map(|k| k.col_slot)
        .collect();

    (ind_triggers, rest_candidates)
}

fn detect_linear_big_m_switches(
    ws: &working::Working,
    cancel: Option<&clock::CancelToken>,
    mut clock: Option<&mut clock::DetClock>,
) -> Vec<usize> {
    let mut scores = vec![0_usize; ws.boxes.len()];
    for row in &ws.rows {
        if clock::CancelToken::any_cancelled(cancel)
            || clock
                .as_deref()
                .is_some_and(clock::DetClock::is_frame_expired)
        {
            break;
        }
        if !row.live || row.terms.len() < 2 || row.lower.is_some() == row.upper.is_some() {
            continue;
        }
        if let Some(clk) = clock.as_deref_mut() {
            let wu = u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1);
            clk.record(clock::CounterFamily::Propagation, wu);
        }
        let Some((cand_slot, weight)) = detect_row_big_m_switch(ws, row) else {
            continue;
        };
        if let Ok(idx) = usize::try_from(cand_slot)
            && let Some(dst) = scores.get_mut(idx)
        {
            *dst = dst.saturating_add(weight);
        }
    }

    scores
}

fn detect_row_big_m_switch(
    ws: &working::Working,
    row: &working::WorkingRow,
) -> Option<(u32, usize)> {
    let mut total_unfixed = 0_usize;
    let mut all_unit_span = true;
    let mut has_non_binary = false;
    let mut top1_bin_slot = 0_u32;
    let mut top1_bin_abs = 0_u128;
    let mut second_bin_abs = 0_u128;
    let mut pos_unit_count = 0_usize;
    let mut pos_unit_slot = 0_u32;
    let mut neg_unit_count = 0_usize;
    let mut neg_unit_slot = 0_u32;

    for &(slot, coeff) in &row.terms {
        if coeff == 0 {
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let (&b, &o) = (ws.boxes.get(idx)?, ws.opens.get(idx)?);
        if o.both_bounded() && b.is_fixed() {
            continue;
        }
        if ws.eliminated.get(idx).copied().unwrap_or(true) {
            return None;
        }
        total_unfixed = total_unfixed.saturating_add(1);
        let is_unit = math::RowMath::is_unit_span_integer(idx, &ws.boxes, &ws.opens, &ws.kinds);
        if !is_unit {
            all_unit_span = false;
        }
        let is_bin = ws.is_binary(slot);
        if !is_bin {
            has_non_binary = true;
        }
        let mag = i128::from(coeff).unsigned_abs();
        if is_bin {
            if mag > top1_bin_abs {
                second_bin_abs = top1_bin_abs;
                top1_bin_abs = mag;
                top1_bin_slot = slot;
            } else if mag > second_bin_abs {
                second_bin_abs = mag;
            }
        }
        if is_unit {
            if coeff > 0 {
                pos_unit_count = pos_unit_count.saturating_add(1);
                pos_unit_slot = slot;
            } else {
                neg_unit_count = neg_unit_count.saturating_add(1);
                neg_unit_slot = slot;
            }
        }
    }

    if total_unfixed < 3 && !(total_unfixed == 2 && has_non_binary) {
        return None;
    }

    let unique_opposite_sign = all_unit_span
        && ((neg_unit_count == 1 && pos_unit_count >= 2 && ws.is_binary(neg_unit_slot))
            || (pos_unit_count == 1 && neg_unit_count >= 2 && ws.is_binary(pos_unit_slot)));
    let cand_slot = if top1_bin_abs > second_bin_abs {
        top1_bin_slot
    } else if all_unit_span
        && neg_unit_count == 1
        && pos_unit_count >= 2
        && ws.is_binary(neg_unit_slot)
    {
        neg_unit_slot
    } else if all_unit_span
        && pos_unit_count == 1
        && neg_unit_count >= 2
        && ws.is_binary(pos_unit_slot)
    {
        pos_unit_slot
    } else {
        return None;
    };

    let (rest_span, cand_coeff, cand_hits) =
        span_without_candidate(&row.terms, cand_slot, &ws.boxes, &ws.opens)?;
    if cand_hits != 1 {
        return None;
    }

    let span_0 = rest_span;
    let span_1 = math::Span {
        least: rest_span.least.checked_add(cand_coeff)?,
        most: rest_span.most.checked_add(cand_coeff)?,
        open_least: rest_span.open_least,
        open_most: rest_span.open_most,
    };
    let full_span = math::Span {
        least: rest_span.least.checked_add(cand_coeff.min(0))?,
        most: rest_span.most.checked_add(cand_coeff.max(0))?,
        open_least: rest_span.open_least,
        open_most: rest_span.open_most,
    };
    if full_span.always_satisfied(row.lower, row.upper) {
        return None;
    }

    let red_0 = span_0.always_satisfied(row.lower, row.upper);
    let red_1 = span_1.always_satisfied(row.lower, row.upper);
    if red_0 == red_1 {
        return None;
    }

    let active_val = if red_0 { 1_i128 } else { 0_i128 };
    let is_switch = has_non_binary
        || unique_opposite_sign
        || top1_bin_abs >= second_bin_abs.saturating_mul(2)
        || (all_unit_span
            && residual_unit_amo(
                ws, &row.terms, cand_slot, cand_coeff, active_val, row.lower, row.upper,
            ));
    if !is_switch {
        return None;
    }

    Some((cand_slot, total_unfixed))
}

fn span_without_candidate(
    terms: &[(u32, i64)],
    cand_slot: u32,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
) -> Option<(math::Span, i128, usize)> {
    let mut least = 0_i128;
    let mut most = 0_i128;
    let mut open_least = 0_usize;
    let mut open_most = 0_usize;
    let mut cand_coeff = 0_i128;
    let mut cand_hits = 0_usize;

    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        let coeff = i128::from(a);
        if slot == cand_slot {
            cand_coeff = cand_coeff.checked_add(coeff)?;
            cand_hits = cand_hits.saturating_add(1);
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let bounds = *boxes.get(idx)?;
        let open = *opens.get(idx)?;
        if a > 0 {
            if open.lower_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
            }
            if open.upper_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
            }
        } else {
            if open.upper_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
            }
            if open.lower_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
            }
        }
    }

    Some((
        math::Span {
            least,
            most,
            open_least,
            open_most,
        },
        cand_coeff,
        cand_hits,
    ))
}

fn residual_unit_amo(
    ws: &working::Working,
    terms: &[(u32, i64)],
    cand_slot: u32,
    cand_coeff: i128,
    active_val: i128,
    lower: Option<i128>,
    upper: Option<i128>,
) -> bool {
    let cand_shift = cand_coeff.saturating_mul(active_val);
    let mut min_sum = 0_i128;
    let mut max_sum = 0_i128;
    let mut count = 0_usize;
    let mut min1 = u128::MAX;
    let mut min2 = u128::MAX;

    for &(slot, a) in terms {
        if a == 0 || slot == cand_slot {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            return false;
        };
        let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
            return false;
        };
        let coeff = i128::from(a);
        if o.both_bounded() && b.is_fixed() {
            let fixed = coeff.saturating_mul(i128::from(b.lower()));
            min_sum = min_sum.saturating_add(fixed);
            max_sum = max_sum.saturating_add(fixed);
            continue;
        }
        if !math::RowMath::is_unit_span_integer(idx, &ws.boxes, &ws.opens, &ws.kinds) {
            return false;
        }
        let (c_lo, c_hi) = if coeff > 0 {
            (
                coeff.saturating_mul(i128::from(b.lower())),
                coeff.saturating_mul(i128::from(b.upper())),
            )
        } else {
            (
                coeff.saturating_mul(i128::from(b.upper())),
                coeff.saturating_mul(i128::from(b.lower())),
            )
        };
        min_sum = min_sum.saturating_add(c_lo);
        max_sum = max_sum.saturating_add(c_hi);
        let mag = coeff.unsigned_abs();
        if mag < min1 {
            min2 = min1;
            min1 = mag;
        } else if mag < min2 {
            min2 = mag;
        }
        count = count.saturating_add(1);
    }

    if count < 2 {
        return false;
    }
    let min_pair = min1.saturating_add(min2);
    if let Some(hi) = upper
        && let Some(rhs) = hi.checked_sub(cand_shift)
        && let Some(slack) = rhs.checked_sub(min_sum)
        && slack >= 0
    {
        return min_pair > slack.unsigned_abs();
    }
    if let Some(lo) = lower
        && let Some(lhs) = lo.checked_sub(cand_shift)
        && let Some(slack) = max_sum.checked_sub(lhs)
        && slack >= 0
    {
        return min_pair > slack.unsigned_abs();
    }

    false
}

fn record_feasible_probe(
    ws: &mut working::Working,
    implications: &mut kernel::structure::ImplicationTable,
    col_slot: u32,
    val: i64,
    changes: &[disjunctive::BranchChange],
    validity: milp_core::space::validity::Validity,
) -> (usize, usize, bool) {
    let mut learned = Vec::new();
    let mut pending_edges = Vec::new();
    let mut nonbin_count = 0_usize;
    let mut bin_count = 0_usize;
    let trigger = kernel::trail::Literal::from_indicator(
        problem::column::Id::new(col_slot),
        if val == 1 {
            problem::constraint::ActiveOn::One
        } else {
            problem::constraint::ActiveOn::Zero
        },
    );
    for ch in changes {
        if ch.col == col_slot {
            continue;
        }
        let Some(&orig) = ws.boxes.get(ch.col as usize) else {
            continue;
        };
        let Some(&open) = ws.opens.get(ch.col as usize) else {
            continue;
        };
        let is_bin_target = ws.is_binary(ch.col);
        if open.lower_open || ch.lower > orig.lower() {
            learned.push((ch.col, domain::Side::Lower, ch.lower));
            if is_bin_target {
                bin_count = bin_count.saturating_add(1);
            } else {
                nonbin_count = nonbin_count.saturating_add(1);
            }
            pending_edges.push(kernel::structure::ImplicationEdge {
                trigger,
                implied: kernel::trail::Literal::lower(problem::column::Id::new(ch.col), ch.lower),
                support: None,
                validity,
            });
        }
        if open.upper_open || ch.upper < orig.upper() {
            learned.push((ch.col, domain::Side::Upper, ch.upper));
            if is_bin_target {
                bin_count = bin_count.saturating_add(1);
            } else {
                nonbin_count = nonbin_count.saturating_add(1);
            }
            pending_edges.push(kernel::structure::ImplicationEdge {
                trigger,
                implied: kernel::trail::Literal::upper(problem::column::Id::new(ch.col), ch.upper),
                support: None,
                validity,
            });
        }
    }
    if learned.is_empty()
        || ws.probe_observations.iter().any(|obs| {
            obs.column == col_slot
                && obs.value == val
                && obs.verdict == record::ProbeVerdict::Feasible
                && obs.implied == learned
        })
    {
        return (nonbin_count, 0, false);
    }

    for edge in pending_edges {
        implications.insert(edge);
    }
    ws.probe_observations.push(record::ProbeObservation {
        column: col_slot,
        value: val,
        verdict: record::ProbeVerdict::Feasible,
        implied: learned,
    });

    (nonbin_count, bin_count, true)
}

fn harvest_common_and_equiv(
    ws: &mut working::Working,
    probe_col: u32,
    c0: &[disjunctive::BranchChange],
    c1: &[disjunctive::BranchChange],
    acceptance: space::Acceptance,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut map0: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    for ch in c0 {
        map0.insert(ch.col, (ch.lower, ch.upper));
    }

    let mut progress = false;
    for ch1 in c1 {
        if ch1.col == probe_col {
            continue;
        }
        let Some(&(lo0, hi0)) = map0.get(&ch1.col) else {
            continue;
        };
        // Common tightening valid in BOTH feasible branches: [min(lo0, lo1), max(hi0, hi1)].
        let common_lo = lo0.min(ch1.lower);
        let common_hi = hi0.max(ch1.upper);

        match ws.tighten_bound(
            ch1.col,
            domain::Side::Lower,
            common_lo,
            record::Fixing::Probed,
            None,
        ) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(ch1.col),
                        row: None,
                    }));
            }
            working::BoundUpdate::Updated => {
                ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                progress = true;
            }
            working::BoundUpdate::Unchanged => {}
        }
        match ws.tighten_bound(
            ch1.col,
            domain::Side::Upper,
            common_hi,
            record::Fixing::Probed,
            None,
        ) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(ch1.col),
                        row: None,
                    }));
            }
            working::BoundUpdate::Updated => {
                ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                progress = true;
            }
            working::BoundUpdate::Unchanged => {}
        }

        if matches!(acceptance, space::Acceptance::Refusing)
            || lo0 != hi0
            || ch1.lower != ch1.upper
            || lo0 == ch1.lower
        {
            continue;
        }

        // Binary equivalence harvesting (`x_target == probe_col` or `1 - probe_col`).
        if ws.is_binary(ch1.col) {
            if ch1.col > probe_col
                && ws.col_guards.get(ch1.col as usize).copied() == Some(working::Guard::Open)
            {
                let same = lo0 == 0 && ch1.lower == 1;
                let (probe_coeff, rhs_val) = if same {
                    (-1_i64, 0_i128)
                } else {
                    (1_i64, 1_i128)
                };
                let eq_row = working::WorkingRow {
                    terms: vec![(probe_col, probe_coeff), (ch1.col, 1)],
                    lower: Some(rhs_val),
                    upper: Some(rhs_val),
                    live: true,
                    guard: working::Guard::Open,
                    origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                    orig_id: None,
                    shadow_of_indicator: None,
                };
                ws.push_linear_row(eq_row);
                ws.records.push(record::Record::BinaryEquivalent {
                    target: problem::column::Id::new(ch1.col),
                    source: problem::column::Id::new(probe_col),
                    relation: if same {
                        record::Relation::Equal
                    } else {
                        record::Relation::Complement
                    },
                });
                progress = true;
            }
            continue;
        }

        // Non-binary affine probing aggregation: `x_target = at_zero + (at_one - at_zero) * probe_col`.
        if apply_probing_aggregation(ws, ch1.col, probe_col, lo0, ch1.lower, clock) {
            progress = true;
        }
    }

    Ok(progress)
}

fn apply_probing_aggregation(
    ws: &mut working::Working,
    target_col: u32,
    probe_col: u32,
    at_zero: i64,
    at_one: i64,
    clock: &mut clock::DetClock,
) -> bool {
    let Ok(t_idx) = usize::try_from(target_col) else {
        return false;
    };
    if ws.eliminated.get(t_idx).copied().unwrap_or(true)
        || ws.col_guards.get(t_idx).copied() != Some(working::Guard::Open)
        || ws.level_cols.get(t_idx).copied().unwrap_or(false)
        || reduce::has_live_indicator_or_card(ws, t_idx)
    {
        return false;
    }
    let Some(delta) = at_one.checked_sub(at_zero) else {
        return false;
    };
    if delta == 0 || !domain::Coefficient::admits(i128::from(delta)) {
        return false;
    }
    let formula = working::Formula {
        column: target_col,
        denom: 1,
        rhs: i128::from(at_zero),
        terms: vec![(probe_col, delta)],
    };

    let inc_rows = ws.row_inc.get(t_idx).cloned().unwrap_or_default();
    let mut pending_rewrites = Vec::new();
    for r_idx in inc_rows {
        let Some(row) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
            return false;
        }
        let Some(&(_, a_piv)) = row.terms.iter().find(|&&(s, _)| s == target_col) else {
            continue;
        };
        let a_piv_i = i128::from(a_piv);
        let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
        for &(s, c) in &row.terms {
            if s != target_col {
                acc.insert(s, i128::from(c));
            }
        }
        let Some(probe_add) = i128::from(delta).checked_mul(a_piv_i) else {
            return false;
        };
        let entry = acc.entry(probe_col).or_insert(0);
        let Some(next_probe_coeff) = entry.checked_add(probe_add) else {
            return false;
        };
        *entry = next_probe_coeff;

        let mut new_terms = Vec::with_capacity(acc.len());
        for (s, val) in acc {
            if val == 0 {
                continue;
            }
            let Ok(c64) = i64::try_from(val) else {
                return false;
            };
            if !domain::Coefficient::admits(i128::from(c64)) {
                return false;
            }
            new_terms.push((s, c64));
        }

        let Some(shift) = formula.rhs.checked_mul(a_piv_i) else {
            return false;
        };
        let new_lo = match row.lower {
            Some(l) => {
                let Some(nl) = l.checked_sub(shift) else {
                    return false;
                };
                if !math::side_fits(nl) {
                    return false;
                }
                Some(nl)
            }
            None => None,
        };
        let new_hi = match row.upper {
            Some(u) => {
                let Some(nu) = u.checked_sub(shift) else {
                    return false;
                };
                if !math::side_fits(nu) {
                    return false;
                }
                Some(nu)
            }
            None => None,
        };
        pending_rewrites.push((r_idx, new_terms, new_lo, new_hi));
    }

    let mut pending_obj_updates = Vec::new();
    for (o_idx, obj) in ws.objectives.iter().enumerate() {
        if let Some(&c_piv) = obj.terms.get(&target_col)
            && c_piv != 0
        {
            let Some(const_delta) = formula.rhs.checked_mul(c_piv) else {
                return false;
            };
            if obj.constant.checked_add(const_delta).is_none() {
                return false;
            }
            let Some(probe_add) = i128::from(delta).checked_mul(c_piv) else {
                return false;
            };
            let cur_probe = obj.terms.get(&probe_col).copied().unwrap_or(0);
            if cur_probe.checked_add(probe_add).is_none() {
                return false;
            }
            pending_obj_updates.push((o_idx, probe_add, const_delta));
        }
    }

    for (r_idx, new_terms, new_lo, new_hi) in pending_rewrites {
        if let Some(row_mut) = ws.rows.get_mut(r_idx) {
            row_mut.lower = new_lo;
            row_mut.upper = new_hi;
        }
        ws.replace_row_terms(r_idx, new_terms);
    }
    for (o_idx, probe_add, const_delta) in pending_obj_updates {
        if let Some(obj) = ws.objectives.get_mut(o_idx) {
            let _ = obj.terms.remove(&target_col);
            if let Some(next_const) = obj.constant.checked_add(const_delta) {
                obj.constant = next_const;
            }
            let entry = obj.terms.entry(probe_col).or_insert(0);
            if let Some(next_val) = entry.checked_add(probe_add) {
                *entry = next_val;
            }
            if *entry == 0 {
                let _ = obj.terms.remove(&probe_col);
            }
        }
    }

    if let Some(elim) = ws.eliminated.get_mut(t_idx) {
        *elim = true;
        ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
    }
    ws.records.push(record::Record::ProbingAggregated {
        column: problem::column::Id::new(target_col),
        binary: problem::column::Id::new(probe_col),
        at_zero,
        at_one,
    });
    ws.transforms
        .push(working::Transform::Substitute(formula.clone()));
    ws.substitutions.push(formula);

    true
}

fn branch_rest_span(
    terms: &[(u32, i64)],
    probe_col: u32,
    ws: &working::Working,
    branch_map: &BTreeMap<u32, (i64, i64)>,
) -> Option<(i128, i128, u32, u32)> {
    let mut least = 0_i128;
    let mut most = 0_i128;
    let mut open_least = 0_u32;
    let mut open_most = 0_u32;

    for &(s, a) in terms {
        if a == 0 || s == probe_col {
            continue;
        }
        let idx = usize::try_from(s).ok()?;
        let (&b, &o) = (ws.boxes.get(idx)?, ws.opens.get(idx)?);
        let (lo, hi, lo_open, hi_open) = if let Some(&(blo, bhi)) = branch_map.get(&s) {
            (blo, bhi, false, false)
        } else {
            (b.lower(), b.upper(), o.lower_open, o.upper_open)
        };
        let a_i = i128::from(a);
        if a > 0 {
            if lo_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(a_i.checked_mul(i128::from(lo))?)?;
            }
            if hi_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(a_i.checked_mul(i128::from(hi))?)?;
            }
        } else {
            if hi_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(a_i.checked_mul(i128::from(hi))?)?;
            }
            if lo_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(a_i.checked_mul(i128::from(lo))?)?;
            }
        }
    }

    Some((least, most, open_least, open_most))
}

/// Savelsbergh residual-activity coefficient lifting on inequalities incident to `probe_col`.
fn lift_probed_row_coefficients(
    ws: &mut working::Working,
    probe_col: u32,
    c0: &[disjunctive::BranchChange],
    c1: &[disjunctive::BranchChange],
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return false;
    }
    let Some(inc) = ws.row_inc.get(probe_col as usize).cloned() else {
        return false;
    };
    let mut map0: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    for ch in c0 {
        map0.insert(ch.col, (ch.lower, ch.upper));
    }
    let mut map1: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    for ch in c1 {
        map1.insert(ch.col, (ch.lower, ch.upper));
    }

    let mut progress = false;
    for r_idx in inc {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let Some(row) = ws.rows.get(r_idx).cloned() else {
            continue;
        };
        if !row.live || row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some()
        {
            continue;
        }
        if row.lower.is_some() && row.upper.is_some() {
            continue;
        }
        let Some(&(_, a_y)) = row.terms.iter().find(|&&(s, _)| s == probe_col) else {
            continue;
        };
        if a_y == 0 {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );

        let a_y_i = i128::from(a_y);
        let abs_ay = a_y_i.abs();
        let mut new_a: Option<i64> = None;
        let mut new_lo = row.lower;
        let mut new_hi = row.upper;

        if let (None, Some(u)) = (row.lower, row.upper) {
            if a_y > 0
                && let Some((_, most0, _, open_most0)) =
                    branch_rest_span(&row.terms, probe_col, ws, &map0)
                && open_most0 == 0
                && let Some(slack) = u.checked_sub(most0)
                && slack > 0
            {
                let lift = slack.min(abs_ay);
                if let (Some(na), Some(nu)) = (a_y_i.checked_sub(lift), u.checked_sub(lift))
                    && math::side_fits(nu)
                    && let Ok(na64) = i64::try_from(na)
                    && (na64 == 0 || domain::Coefficient::admits(na))
                {
                    new_a = Some(na64);
                    new_hi = Some(nu);
                }
            } else if a_y < 0
                && let Some((_, most1, _, open_most1)) =
                    branch_rest_span(&row.terms, probe_col, ws, &map1)
                && open_most1 == 0
                && let Some(u_minus_ay) = u.checked_sub(a_y_i)
                && let Some(slack) = u_minus_ay.checked_sub(most1)
                && slack > 0
            {
                let lift = slack.min(abs_ay);
                if let Some(na) = a_y_i.checked_add(lift)
                    && let Ok(na64) = i64::try_from(na)
                    && (na64 == 0 || domain::Coefficient::admits(na))
                {
                    new_a = Some(na64);
                }
            }
        } else if let (Some(l), None) = (row.lower, row.upper) {
            if a_y < 0
                && let Some((least0, _, open_least0, _)) =
                    branch_rest_span(&row.terms, probe_col, ws, &map0)
                && open_least0 == 0
                && let Some(slack) = least0.checked_sub(l)
                && slack > 0
            {
                let lift = slack.min(abs_ay);
                if let (Some(na), Some(nl)) = (a_y_i.checked_add(lift), l.checked_add(lift))
                    && math::side_fits(nl)
                    && let Ok(na64) = i64::try_from(na)
                    && (na64 == 0 || domain::Coefficient::admits(na))
                {
                    new_a = Some(na64);
                    new_lo = Some(nl);
                }
            } else if a_y > 0
                && let Some((least1, _, open_least1, _)) =
                    branch_rest_span(&row.terms, probe_col, ws, &map1)
                && open_least1 == 0
                && let Some(l_minus_ay) = l.checked_sub(a_y_i)
                && let Some(slack) = least1.checked_sub(l_minus_ay)
                && slack > 0
            {
                let lift = slack.min(abs_ay);
                if let Some(na) = a_y_i.checked_sub(lift)
                    && let Ok(na64) = i64::try_from(na)
                    && (na64 == 0 || domain::Coefficient::admits(na))
                {
                    new_a = Some(na64);
                }
            }
        }

        let Some(na64) = new_a else {
            continue;
        };
        if na64 == a_y {
            continue;
        }
        let mut next_terms = Vec::with_capacity(row.terms.len());
        for &(s, c) in &row.terms {
            if s == probe_col {
                if na64 != 0 {
                    next_terms.push((s, na64));
                }
            } else {
                next_terms.push((s, c));
            }
        }
        if let Some(row_mut) = ws.rows.get_mut(r_idx) {
            row_mut.lower = new_lo;
            row_mut.upper = new_hi;
        }
        ws.replace_row_terms(r_idx, next_terms);
        ws.counts.coeffs_tightened = ws.counts.coeffs_tightened.saturating_add(1);
        if let Some(row_id) = row.orig_id {
            ws.records.push(record::Record::CoefficientTightened {
                row: row_id,
                column: problem::column::Id::new(probe_col),
                coeff: na64,
            });
        }
        progress = true;
    }

    progress
}

/// Applies net-nnz-reducing cross-row elimination between equalities and rows incident to `probe_col`.
///
/// Tracks `used_as_source` and `rewritten_targets` disjointly and reads live rows directly from
/// `ws.rows` so no equality pair can mutually cancel via stale snapshots or emit out-of-sync logs.
fn cross_row_cancel_probed(
    ws: &mut working::Working,
    probe_col: u32,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let Some(inc) = ws.row_inc.get(probe_col as usize).cloned() else {
        return Ok(false);
    };
    let mut eq_source_candidates: Vec<(usize, usize)> = Vec::new();
    for &r_eq_idx in &inc {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let Some(row) = ws.rows.get(r_eq_idx) else {
            continue;
        };
        if !row.live
            || row.guard == working::Guard::Protected
            || row.shadow_of_indicator.is_some()
            || row.terms.len() < 2
        {
            continue;
        }
        let (Some(lo), Some(hi)) = (row.lower, row.upper) else {
            continue;
        };
        if lo == hi
            && row
                .terms
                .iter()
                .any(|&(s, coeff)| s == probe_col && coeff != 0)
        {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            eq_source_candidates.push((row.terms.len(), r_eq_idx));
        }
    }
    if eq_source_candidates.is_empty() {
        return Ok(false);
    }
    // Evaluate shortest equalities first deterministically without any length cutoff.
    eq_source_candidates.sort_unstable();

    let mut used_as_source: BTreeSet<usize> = BTreeSet::new();
    let mut rewritten_targets: BTreeSet<usize> = BTreeSet::new();
    let mut progress = false;
    for &r_other_idx in &inc {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if used_as_source.contains(&r_other_idx) {
            continue;
        }
        let Some(r_other) = ws.rows.get(r_other_idx).cloned() else {
            continue;
        };
        if !r_other.live
            || r_other.guard == working::Guard::Protected
            || r_other.shadow_of_indicator.is_some()
            || r_other.terms.len() < 3
        {
            continue;
        }
        let Some(&(_, a_other)) = r_other
            .terms
            .iter()
            .find(|&&(s, coeff)| s == probe_col && coeff != 0)
        else {
            continue;
        };

        let mut best: Option<(
            usize,
            usize,
            Option<problem::constraint::Id>,
            math::CrossRowCancel,
        )> = None;
        for &(_, src_idx) in &eq_source_candidates {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                break;
            }
            if src_idx == r_other_idx || rewritten_targets.contains(&src_idx) {
                continue;
            }
            let Some(src_row) = ws.rows.get(src_idx) else {
                continue;
            };
            if !src_row.live
                || src_row.guard == working::Guard::Protected
                || src_row.shadow_of_indicator.is_some()
                || src_row.terms.len() < 2
            {
                continue;
            }
            let (Some(rhs_eq), Some(hi_eq)) = (src_row.lower, src_row.upper) else {
                continue;
            };
            if rhs_eq != hi_eq {
                continue;
            }
            let Some(&(_, a_eq)) = src_row
                .terms
                .iter()
                .find(|&&(s, coeff)| s == probe_col && coeff != 0)
            else {
                continue;
            };
            let current_best_len = best
                .as_ref()
                .map_or(r_other.terms.len(), |(_, _, _, rw)| rw.terms.len());
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(
                    r_other
                        .terms
                        .len()
                        .saturating_add(src_row.terms.len())
                        .div_ceil(8)
                        .max(1),
                )
                .unwrap_or(1),
            );
            let Some(cancelled) = math::cancel_column_with_equality(
                &r_other.terms,
                r_other.lower,
                r_other.upper,
                a_other,
                &src_row.terms,
                rhs_eq,
                a_eq,
            ) else {
                continue;
            };
            if cancelled.terms.len() < current_best_len {
                best = Some((src_row.terms.len(), src_idx, src_row.orig_id, cancelled));
            }
        }

        if let Some((_, best_src_idx, src_orig_id, rewrite)) = best {
            let is_empty = rewrite.terms.is_empty();
            let empty_infeasible = rewrite.is_empty_infeasible();
            if let Some(row_mut) = ws.rows.get_mut(r_other_idx) {
                row_mut.lower = rewrite.lower;
                row_mut.upper = rewrite.upper;
            }
            ws.replace_row_terms(r_other_idx, rewrite.terms);
            used_as_source.insert(best_src_idx);
            rewritten_targets.insert(r_other_idx);
            if let (Some(row_id), Some(source_id)) = (r_other.orig_id, src_orig_id) {
                ws.records.push(record::Record::CrossRowSimplified {
                    row: row_id,
                    source: source_id,
                    column: problem::column::Id::new(probe_col),
                });
            }
            if empty_infeasible {
                let c = record::Contradiction::Row {
                    row: r_other.orig_id.unwrap_or_else(|| {
                        problem::constraint::Id::new(u32::try_from(r_other_idx).unwrap_or(0))
                    }),
                    least: 0,
                    most: 0,
                };
                ws.record_contradiction(c.clone());
                return Err(c);
            }
            if is_empty {
                ws.retire_row(r_other_idx);
            }
            progress = true;
        }
    }

    Ok(progress)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};

    use crate::policy;
    use crate::presolve::{self, record};

    fn build_conditional_cover_problem(
        items: usize,
        groups: usize,
        k_cap: usize,
        perm_mode: usize,
    ) -> problem::Problem {
        let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
        for g in 0..groups {
            let mut covered = Vec::new();
            for p in 0..items {
                let miss_a = (g.saturating_mul(3).saturating_add(1)) % items;
                let miss_b = (g.saturating_mul(5).saturating_add(7)) % items;
                let is_planted = g < k_cap;
                let skip = if is_planted {
                    p % k_cap != g && (p == miss_a || p == miss_b)
                } else {
                    p == miss_a || p == miss_b
                };
                if !skip {
                    covered.push(p);
                }
            }
            group_covers.push(covered);
        }

        // Total columns: u_0..u_G, v, v_off, excess, t_max, plus all x_{g,p}.
        let mut x_specs = Vec::new();
        for (g, cov) in group_covers.iter().enumerate() {
            for &p in cov {
                x_specs.push((g, p));
            }
        }
        let n_base = groups + 4;
        let total = n_base + x_specs.len();
        let mut order: Vec<usize> = (0..total).collect();
        match perm_mode {
            1 => order.reverse(),
            2 => {
                // Deterministic interleaved permutation mixing u_g, x_{g,p}, and v_col.
                order.sort_by_key(|&i| (i.wrapping_mul(2_654_435_761)) % 1_000_003);
            }
            _ => {}
        }

        let mut b = problem::builder::Builder::new();
        let mut raw_cols = Vec::with_capacity(total);
        // Pre-allocate with placeholder types then remap via logical index:
        // easier: create columns in permuted logical order directly.
        let mut logical_to_col = vec![problem::column::Id::new(0); total];
        for &log_idx in &order {
            let cid = if log_idx == groups + 2 {
                b.add_integer(0, i64::try_from(groups.saturating_sub(1)).unwrap_or(1))
                    .expect("excess")
            } else if log_idx == groups + 3 {
                b.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                    .expect("tmax")
            } else {
                b.add_binary().expect("bin")
            };
            if let Some(slot) = logical_to_col.get_mut(log_idx) {
                *slot = cid;
            }
            raw_cols.push(cid);
        }
        let _ = raw_cols;

        let u_cols: Vec<_> = (0..groups)
            .filter_map(|g| logical_to_col.get(g).copied())
            .collect();
        let v_col = logical_to_col.get(groups).copied().expect("v");
        let v_off = logical_to_col.get(groups + 1).copied().expect("v_off");
        let excess = logical_to_col.get(groups + 2).copied().expect("excess");
        let t_max = logical_to_col.get(groups + 3).copied().expect("tmax");

        let tag = problem::constraint::Tag::new(0);
        b.add_linear(
            [(v_col, 1_i64), (v_off, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("v_sum");

        let mut excess_terms: Vec<_> = u_cols.iter().map(|&u| (u, 1_i64)).collect();
        excess_terms.push((excess, -1_i64));
        b.add_linear(
            excess_terms,
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("cond_card");

        b.add_indicator(
            v_off,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(excess, 1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("ind");

        b.add_linear(
            u_cols.iter().map(|&u| (u, 1_i64)),
            problem::scalar::LinearRange::le(i64::try_from(k_cap).unwrap_or(2)),
            problem::constraint::Origin::Model(tag),
        )
        .expect("u_cap");

        let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
        let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> =
            vec![vec![(t_max, -1_i64)]; groups];
        let mut cost_terms = Vec::new();

        for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
            let x_col = logical_to_col.get(n_base + x_idx).copied().expect("x");
            let u_g = u_cols.get(g).copied().expect("u_g");
            b.add_linear(
                [(x_col, 1_i64), (u_g, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub");
            if let Some(ir) = item_rows.get_mut(p) {
                ir.push((x_col, 1_i64));
            }
            if let Some(er) = epi_rows.get_mut(g) {
                let dur = i64::try_from(((g + p) % 17) + 4).unwrap_or(5);
                er.push((x_col, dur));
            }
            let cost = i64::try_from(((g * 3 + p) % 6) + 1).unwrap_or(1);
            cost_terms.push((x_col, cost));
        }

        if perm_mode == 1 {
            item_rows.reverse();
            epi_rows.reverse();
        }
        for er in epi_rows {
            b.add_linear(
                er,
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("epi");
        }
        for ir in item_rows {
            b.add_linear(
                ir,
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("item");
        }

        b.add_level(
            problem::objective::Sense::Minimize,
            [(v_col, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l0");
        b.add_level(
            problem::objective::Sense::Minimize,
            cost_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(t_max, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l2");

        b.build().expect("prob")
    }

    #[test]
    fn conditional_covering_refutes_v_zero_across_scaling_ladder_and_permutations() {
        for &(items, groups, k_cap) in &[(30_usize, 15_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
            for perm_mode in [0_usize, 1, 2] {
                let prob = build_conditional_cover_problem(items, groups, k_cap, perm_mode);
                let mut clk1 =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let out1 = presolve::Presolve::run(
                    &prob,
                    policy::PresolvePolicy::default(),
                    space::Acceptance::Every,
                    None,
                    None,
                    &mut clk1,
                )
                .expect("presolve ok");
                let mut clk2 =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let out2 = presolve::Presolve::run(
                    &prob,
                    policy::PresolvePolicy::default(),
                    space::Acceptance::Every,
                    None,
                    None,
                    &mut clk2,
                )
                .expect("presolve repeat ok");

                let (record::Outcome::Reduced(red1), record::Outcome::Reduced(red2)) = (out1, out2)
                else {
                    panic!("expected Reduced for ({items}x{groups}, K={k_cap}, perm={perm_mode})");
                };

                let ws2 = crate::presolve::working::Working::from_problem(
                    &prob,
                    None,
                    &mut clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::default(),
                    ),
                )
                .expect("ws2");
                let imp2 = crate::kernel::structure::ImplicationTable::new();
                let mut c2 =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let mut eng2 = crate::presolve::disjunctive::SparseBranchEngine::new(&ws2, &mut c2);
                let (inds, _) = super::rank_binary_probe_candidates(&ws2);
                let mut cond_cover_wu = 0_u64;
                for &ic in &inds {
                    let out1 = eng2.probe_branch(&ws2, &imp2, ic, 1, None, &mut c2);
                    if let crate::presolve::disjunctive::BranchOutcome::Feasible { ref changes } =
                        out1
                    {
                        let t1 = c2.spent_sub_ticks();
                        let ref_res =
                            crate::presolve::cover::check_conditional_covering_refutation(
                                &ws2,
                                &mut eng2,
                                &imp2,
                                crate::presolve::cover::ProbeRefutationContext {
                                    probe_col: ic,
                                    probe_val: 1,
                                    changes,
                                },
                                None,
                                &mut c2,
                            )
                            .expect("cover ok");
                        cond_cover_wu = clock::DetClock::sub_ticks_to_work_units(
                            c2.spent_sub_ticks().saturating_sub(t1),
                        );
                        assert!(ref_res.is_some());
                    }
                }
                assert!(
                    cond_cover_wu < 50_000,
                    "expected conditional covering < 50k WU for ({items}x{groups}, K={k_cap}, perm={perm_mode}), got {cond_cover_wu} WU"
                );
                assert!(
                    red1.counts.probing_fixings >= 1,
                    "expected probing fixing for ({items}x{groups}, K={k_cap}, perm={perm_mode})"
                );
                let objs = red1.problem.objectives();
                let l0_empty = objs.levels().next().is_some_and(|(_, lvl)| {
                    lvl.offset() == 1
                        && objs
                            .objective(lvl.objective())
                            .is_some_and(|obj| obj.terms().is_empty())
                });
                assert!(
                    l0_empty,
                    "expected v_col fixed to 1 for ({items}x{groups}, K={k_cap}, perm={perm_mode})"
                );
                assert_eq!(red1.counts.work_sub_ticks, red2.counts.work_sub_ticks);
                assert_eq!(red1.counts.probing_fixings, red2.counts.probing_fixings);
            }
        }
    }

    #[test]
    fn unyielding_indicator_probing_yields_promptly_without_burning_full_slice() {
        // Build 120 independent non-conflicting indicator triggers (scaled cleanly with nnz)
        // so probing probes the top ranked batch with zero tightenings and yields smoothly
        // well below `slice_cap_sub` instead of exhausting the entire probing slice.
        let mut b = problem::builder::Builder::new();
        let n_ind = 120_usize;
        let mut lits = Vec::with_capacity(n_ind);
        let mut pays = Vec::with_capacity(n_ind);
        let mut obj_terms = Vec::with_capacity(n_ind * 2);
        let tag = problem::constraint::Tag::new(0);
        for _ in 0..n_ind {
            let lit = b.add_binary().expect("lit");
            let pay = b.add_integer(0, 10).expect("pay");
            let aux = b.add_integer(0, 10).expect("aux");
            b.add_indicator(
                lit,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                [(pay, 1_i64), (aux, 1_i64)],
                problem::scalar::LinearRange::ge(2_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("ind");
            b.add_linear(
                [(pay, 1_i64), (aux, -1_i64)],
                problem::scalar::LinearRange::le(5_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("lin");
            obj_terms.push((lit, 1_i64));
            obj_terms.push((pay, 2_i64));
            lits.push(lit);
            pays.push(pay);
        }
        // Couple triggers weakly in one linear row so probing visits active indicator paths.
        let couple: Vec<_> = lits.iter().map(|&c| (c, 1_i64)).collect();
        b.add_linear(
            couple,
            problem::scalar::LinearRange::le(60_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("couple");
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut imp = crate::kernel::structure::ImplicationTable::new();
        let before_wu = clock::DetClock::sub_ticks_to_work_units(clk.spent_sub_ticks());
        let progressed = super::run(&mut ws, &mut imp, space::Acceptance::Every, None, &mut clk)
            .expect("probing ok");
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(clk.spent_sub_ticks())
            .saturating_sub(before_wu);

        assert!(!progressed);
        // Probing must stop smoothly on the unyielding yield gate rather than exhausting all 120
        // triggers or burning the full slice budget.
        assert!(
            ws.counts.columns_probed < n_ind,
            "expected early yield stop before probing all {n_ind} unyielding triggers, probed {}",
            ws.counts.columns_probed
        );
        assert!(
            spent_wu < 16_384,
            "expected unyielding probing to stop promptly (< 16_384 WU), spent {spent_wu} WU"
        );
    }

    #[test]
    fn linear_big_m_switches_prioritized_without_native_indicators() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let sw_cont = b.add_binary().expect("sw_cont");
        let sw_amo = b.add_binary().expect("sw_amo");
        let pay = b.add_continuous(0, 100).expect("pay");
        let u0 = b.add_binary().expect("u0");
        let u1 = b.add_binary().expect("u1");
        let plain0 = b.add_binary().expect("plain0");
        let plain1 = b.add_binary().expect("plain1");

        // Linearized big-M over continuous payload (`pay <= 100 * sw_cont`).
        b.add_linear(
            [(pay, 1_i64), (sw_cont, -100_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("vub");
        // Linearized big-M over unit-span binaries (`u0 + u1 <= 1 + 2 * (1 - sw_amo)`).
        b.add_linear(
            [(u0, 1_i64), (u1, 1_i64), (sw_amo, 2_i64)],
            problem::scalar::LinearRange::le(3_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("amo_big_m");
        // High-degree plain binary rows with no big-M switch.
        for _ in 0..4 {
            b.add_linear(
                [(plain0, 1_i64), (plain1, 1_i64)],
                problem::scalar::LinearRange::le(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("plain");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            [(sw_cont, 1_i64), (sw_amo, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        assert!(ws.indicators.is_empty());

        let (priority, rest) = super::rank_binary_probe_candidates(&ws);
        assert!(
            priority.contains(&0),
            "expected continuous-payload big-M switch in priority slice"
        );
        assert!(
            priority.contains(&1),
            "expected AMO big-M switch in priority slice"
        );
        assert!(
            rest.contains(&5) && rest.contains(&6),
            "expected plain binaries in rest slice"
        );
    }

    #[test]
    fn unyielding_cover_refutation_aborts_after_one_fruitless_chunk() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let mut all_vars = Vec::new();
        // Create 12 independent non-conflicting AtMost(1) binary triples (`3` vars each -> 2 chunks of 8).
        for _ in 0..12 {
            let x0 = b.add_binary().expect("x0");
            let x1 = b.add_binary().expect("x1");
            let x2 = b.add_binary().expect("x2");
            b.add_cardinality(
                [x0, x1, x2],
                problem::constraint::CardinalitySense::AtMost,
                1,
                problem::constraint::Origin::Model(tag),
            )
            .expect("card");
            all_vars.push((x0, 1_i64));
            all_vars.push((x1, 1_i64));
            all_vars.push((x2, 1_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            all_vars,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut imp = crate::kernel::structure::ImplicationTable::new();
        let groups = crate::presolve::cover::extract_covering_groups(&ws);
        assert_eq!(groups.len(), 12);

        let before_wu = clock::DetClock::sub_ticks_to_work_units(clk.spent_sub_ticks());
        let progressed = super::run(&mut ws, &mut imp, space::Acceptance::Every, None, &mut clk)
            .expect("probing ok");
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(clk.spent_sub_ticks())
            .saturating_sub(before_wu);

        assert!(!progressed);
        assert!(
            spent_wu < 8_192,
            "expected cover early abort well under 8_192 WU, spent {spent_wu}"
        );
    }

    #[test]
    fn one_sided_implications_record_observations_until_marginal_yield_exit() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let n_bins = 140_usize;
        let mut obj = Vec::new();
        for _ in 0..n_bins {
            let y = b.add_binary().expect("y");
            let x0 = b.add_continuous(0, 100).expect("x0");
            let x1 = b.add_continuous(0, 100).expect("x1");
            for x in [x0, x1] {
                b.add_linear(
                    [(x, 1_i64), (y, -90_i64)],
                    problem::scalar::LinearRange::le(10_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("vub");
                obj.push((x, 1_i64));
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut imp = crate::kernel::structure::ImplicationTable::new();
        let progressed = super::run(&mut ws, &mut imp, space::Acceptance::Every, None, &mut clk)
            .expect("probing ok");
        assert!(!progressed);
        assert!(
            ws.counts.columns_probed >= 24,
            "expected at least 24 warmup-equivalent probes before ROI stop, got {}",
            ws.counts.columns_probed
        );
        assert!(
            ws.counts.columns_probed < n_bins,
            "expected marginal-yield exit before probing all {n_bins} binaries, got {}",
            ws.counts.columns_probed
        );
        assert_eq!(ws.probe_observations.len(), ws.counts.columns_probed);
    }

    #[test]
    fn marginal_yield_exit_stops_fruitless_probing_even_with_one_sided_observations() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let n_bins = 300_usize;
        let payload_per_bin = 8_usize;
        let mut obj = Vec::new();
        for _ in 0..n_bins {
            let y = b.add_binary().expect("y");
            for _ in 0..payload_per_bin {
                let x = b.add_continuous(0, 100).expect("x");
                b.add_linear(
                    [(x, 1_i64), (y, -90_i64)],
                    problem::scalar::LinearRange::le(10_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("vub");
                obj.push((x, 1_i64));
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut imp = crate::kernel::structure::ImplicationTable::new();
        let before_wu = clock::DetClock::sub_ticks_to_work_units(clk.spent_sub_ticks());
        let progressed = super::run(&mut ws, &mut imp, space::Acceptance::Every, None, &mut clk)
            .expect("probing ok");
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(clk.spent_sub_ticks())
            .saturating_sub(before_wu);

        assert!(!progressed);
        assert!(
            ws.counts.columns_probed < n_bins / 2,
            "expected marginal-yield exit before probing half of {n_bins} binaries, probed {}",
            ws.counts.columns_probed
        );
        assert!(
            spent_wu < 8_192,
            "expected fruitless probing with one-sided observations to stop promptly (< 8_192 WU), spent {spent_wu} WU"
        );
    }

    #[test]
    fn probing_continues_beyond_512_columns_while_roi_and_budget_hold() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let n_bins = 560_usize;
        let mut obj = Vec::with_capacity(n_bins * 2);
        for _ in 0..n_bins {
            let y = b.add_binary().expect("y");
            let x = b.add_continuous(0, 10).expect("x");
            // When y = 0 => x <= 0; when y = 1 => x <= 0 (implied common bound x == 0).
            b.add_linear(
                [(x, 1_i64), (y, -10_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub0");
            b.add_linear(
                [(x, 1_i64), (y, 10_i64)],
                problem::scalar::LinearRange::le(10_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub1");
            obj.push((x, 1_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut imp = crate::kernel::structure::ImplicationTable::new();
        let mut frame =
            clk.push_frame_sub_ticks(clock::DetClock::work_units_to_sub_ticks(5_000_000));
        let fclk = frame.clock_mut();
        let mut engine = super::disjunctive::SparseBranchEngine::new(&ws, fclk);
        let (inds, rest) = super::rank_binary_probe_candidates_metered(&ws, None, Some(fclk));
        let all_candidates: Vec<u32> = inds.into_iter().chain(rest).collect();
        let mut state = super::ProbeLoopState {
            cond_cover_base: 4_194_304,
            cond_cover_rem: 4_194_304,
            cond_cover_fruitless_streak: 0,
            progress: false,
            cost: super::cover::ProbeCost::default(),
        };
        let opts = super::ProbeLoopOpts {
            acceptance: space::Acceptance::Every,
            root_val: crate::kernel::structure::global_validity(),
            probing_roi: policy::Switch::On,
            slice_roi_base_wu: 4_096,
            cancel: None,
        };
        super::probe_candidate_slice(
            &mut ws,
            &mut engine,
            &mut imp,
            &all_candidates,
            opts,
            &mut state,
            fclk,
        )
        .expect("probing slice ok");

        assert!(state.progress);
        assert_eq!(
            ws.counts.columns_probed, n_bins,
            "expected all {n_bins} binary columns to be probed without 512-column cliff"
        );
    }

    /// Common-bound VUB pairs on `n_bins` switches; every probe costs about the same.
    fn common_bound_model(n_bins: usize) -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let mut obj = Vec::with_capacity(n_bins);
        for _ in 0..n_bins {
            let y = b.add_binary().expect("y");
            let x = b.add_continuous(0, 10).expect("x");
            b.add_linear(
                [(x, 1_i64), (y, -10_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub0");
            b.add_linear(
                [(x, 1_i64), (y, 10_i64)],
                problem::scalar::LinearRange::le(10_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub1");
            obj.push((x, 1_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        b.build().expect("prob")
    }

    /// Probes every candidate of `prob` inside a frame of `frame_sub` sub-ticks; returns the
    /// columns probed, the work spent and whether the frame expired.
    fn probe_slice_in_frame(prob: &problem::Problem, frame_sub: u64) -> (usize, u64, bool) {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(prob, None, &mut clk).expect("ws");
        let mut imp = crate::kernel::structure::ImplicationTable::new();
        let mut engine = super::disjunctive::SparseBranchEngine::new(&ws, &mut clk);
        let (inds, rest) = super::rank_binary_probe_candidates_metered(&ws, None, Some(&mut clk));
        let candidates: Vec<u32> = inds.into_iter().chain(rest).collect();
        let mut state = super::ProbeLoopState {
            cond_cover_base: 4_194_304,
            cond_cover_rem: 4_194_304,
            cond_cover_fruitless_streak: 0,
            progress: false,
            cost: super::cover::ProbeCost::default(),
        };
        let opts = super::ProbeLoopOpts {
            acceptance: space::Acceptance::Every,
            root_val: crate::kernel::structure::global_validity(),
            probing_roi: policy::Switch::On,
            slice_roi_base_wu: 4_096,
            cancel: None,
        };
        let mut frame = clk.push_frame_sub_ticks(frame_sub);
        let start = frame.elapsed_sub_ticks();
        super::probe_candidate_slice(
            &mut ws,
            &mut engine,
            &mut imp,
            &candidates,
            opts,
            &mut state,
            frame.clock_mut(),
        )
        .expect("probing slice ok");
        let spent = frame.elapsed_sub_ticks().saturating_sub(start);
        (ws.counts.columns_probed, spent, frame.is_expired())
    }

    /// Under a frame that fits a quarter of the probes, the measured probe cost stops the slice
    /// before a probe that cannot finish: some but not all binaries are probed, the frame never
    /// expires mid-probe, and no further probe would have fit, across a size ladder.
    #[test]
    fn probe_cost_stops_the_slice_short_of_the_binaries_under_a_tight_frame() {
        for n_bins in [64_usize, 256, 1_024] {
            let prob = common_bound_model(n_bins);
            let (all, full_spent, _) = probe_slice_in_frame(&prob, u64::MAX / 4);
            assert!(all >= 16, "n={n_bins}: probed {all} unconstrained");
            let per_probe = full_spent / u64::try_from(all).expect("n");
            // A quarter of the probes plus half of one: the last half cannot fit a probe.
            let cap = full_spent / 4 + per_probe / 2;
            let (probed, spent, expired) = probe_slice_in_frame(&prob, cap);
            assert!(
                probed > 0 && probed < all,
                "n={n_bins}: probed {probed} of {all}"
            );
            assert!(!expired, "n={n_bins}: a probe overran the frame");
            assert!(
                spent.saturating_add(per_probe) > cap,
                "n={n_bins}: stopped at {spent} with a probe still fitting {cap}"
            );
        }
    }

    #[test]
    fn rank_binary_probe_candidates_meters_work_onto_det_clock() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let mut ys = Vec::new();
        let mut obj = Vec::new();
        for _ in 0..16 {
            let y = b.add_binary().expect("y");
            let x = b.add_continuous(0, 10).expect("x");
            b.add_linear(
                [(x, 1_i64), (y, -5_i64)],
                problem::scalar::LinearRange::le(5_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("row");
            ys.push(y);
            obj.push((x, 1_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let before = clk.spent_sub_ticks();
        let (inds, rest) = super::rank_binary_probe_candidates_metered(&ws, None, Some(&mut clk));
        assert!(clk.spent_sub_ticks() > before);
        assert_eq!(inds.len() + rest.len(), ys.len());
    }

    #[test]
    fn covering_refutation_still_runs_when_indicator_trigger_slice_exhausts_budget() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let n_sw = 120_usize;
        let mut obj = Vec::new();
        for _ in 0..n_sw {
            let sw = b.add_binary().expect("sw");
            let x = b.add_continuous(0, 10).expect("x");
            b.add_linear(
                [(x, 1_i64), (sw, -10_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub0");
            b.add_linear(
                [(x, 1_i64), (sw, 10_i64)],
                problem::scalar::LinearRange::le(10_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub1");
            obj.push((x, 1_i64));
        }
        let y0 = b.add_binary().expect("y0");
        let y1 = b.add_binary().expect("y1");
        let y2 = b.add_binary().expect("y2");
        let z0 = b.add_binary().expect("z0");
        let z1 = b.add_binary().expect("z1");
        let z2 = b.add_binary().expect("z2");
        b.add_cardinality(
            [y0, y1, y2],
            problem::constraint::CardinalitySense::AtMost,
            1,
            problem::constraint::Origin::Model(tag),
        )
        .expect("y_card");
        for (y, z) in [(y0, z0), (y1, z1), (y2, z2)] {
            b.add_linear(
                [(y, 1_i64), (z, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("yz");
        }
        b.add_linear(
            [(z0, 1_i64), (z1, 1_i64), (z2, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("z_pack");
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut imp = crate::kernel::structure::ImplicationTable::new();
        let res = super::run(&mut ws, &mut imp, space::Acceptance::Every, None, &mut clk);
        assert!(
            res.is_err(),
            "expected covering refutation to prove infeasibility even after trigger slice exhaustion"
        );
        assert!(
            ws.counts.columns_probed < n_sw,
            "expected trigger slice to exhaust its sub-frame before probing all {n_sw} switches"
        );
    }

    #[test]
    fn cross_row_simplification_handles_long_equalities_and_replays() {
        // Construct a >= 10-term equality (exceeding the legacy length-8 cap) and an inequality
        // carrying a large probing scale multiplier (`25 > 16`) on a shared probed column.
        let mut b = problem::builder::Builder::new();
        let y = b.add_binary().expect("y");
        let probed = b.add_integer(0, 1).expect("probed");
        let shared: Vec<_> = (0..10_usize)
            .map(|_| b.add_binary().expect("shared"))
            .collect();
        let mut eq_terms = vec![(probed, 1_i64)];
        let mut ineq_terms = vec![(y, 1_i64), (probed, 25_i64)];
        for &s in &shared {
            eq_terms.push((s, 1_i64));
            ineq_terms.push((s, 25_i64));
        }
        b.add_linear(
            eq_terms,
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq");
        b.add_linear(
            ineq_terms,
            problem::scalar::LinearRange::le(26_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("ineq");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let probed_slot = u32::try_from(probed.slot()).expect("slot");
        let changed = super::cross_row_cancel_probed(
            &mut ws,
            probed_slot,
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .expect("cross_row_cancel");
        assert!(changed, "expected long equality cross-row cancellation");
        assert!(
            ws.records
                .iter()
                .any(|r| matches!(r, record::Record::CrossRowSimplified { .. })),
            "expected Record::CrossRowSimplified emitted"
        );
        let mut rclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        crate::presolve::replay::verify_replay(&prob, &ws.records, None, &mut rclk)
            .expect("replay must accept CrossRowSimplified");
    }

    #[test]
    fn cross_row_cancel_never_mutually_cancels_or_breaks_sequential_replay() {
        // Construct two equalities sharing `p` (`E1: 2p + 2x1 + x2 + x3 == 3`,
        // `E2: 2p + 2x1 + 3x2 + 3x3 == 5`) plus `E0: 2p + 2x1 + 5x2 + 5x3 == 7`.
        // Simplifying any target locks its source so mutual cancellation cannot erase rank and
        // every emitted CrossRowSimplified record replays cleanly in sequence.
        let mut b = problem::builder::Builder::new();
        let p = b.add_integer(0, 1).expect("p");
        let x1 = b.add_integer(0, 10).expect("x1");
        let x2 = b.add_integer(0, 10).expect("x2");
        let x3 = b.add_integer(0, 10).expect("x3");
        b.add_linear(
            vec![(p, 2_i64), (x1, 2), (x2, 5), (x3, 5)],
            problem::scalar::LinearRange::eq(7_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("e0");
        b.add_linear(
            vec![(p, 2_i64), (x1, 2), (x2, 1), (x3, 1)],
            problem::scalar::LinearRange::eq(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("e1");
        b.add_linear(
            vec![(p, 2_i64), (x1, 2), (x2, 3), (x3, 3)],
            problem::scalar::LinearRange::eq(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("e2");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let p_slot = u32::try_from(p.slot()).expect("slot");
        let changed = super::cross_row_cancel_probed(
            &mut ws,
            p_slot,
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .expect("consistent cross_row_cancel");
        assert!(changed, "expected non-mutual cancellation on E0..E2");

        // At least one equality retaining `p` MUST remain intact (never mutual rank loss).
        let live_eq_with_p = ws
            .rows
            .iter()
            .filter(|r| {
                r.live && r.lower == r.upper && r.terms.iter().any(|&(s, c)| s == p_slot && c != 0)
            })
            .count();
        assert!(
            live_eq_with_p >= 1,
            "at least one equality containing p must stay untouched (rank preserved)"
        );

        let mut rclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let report = crate::presolve::replay::verify_replay(&prob, &ws.records, None, &mut rclk)
            .expect("sequential CrossRowSimplified replay must succeed");
        assert_eq!(report.records_checked, ws.records.len());

        // Verify replay rejects a fabricated stale CrossRowSimplified whose source lacks `p`.
        let mut bad_records = ws.records.clone();
        bad_records.push(record::Record::CrossRowSimplified {
            row: problem::constraint::Id::new(0),
            source: problem::constraint::Id::new(1),
            column: p,
        });
        let mut bad_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let bad_res =
            crate::presolve::replay::verify_replay(&prob, &bad_records, None, &mut bad_clk);
        assert!(
            matches!(
                bad_res,
                Err(crate::presolve::replay::ReplayError::InvalidRecord { .. })
            ),
            "replay must fail with InvalidRecord when row or source no longer contains column"
        );
    }

    #[test]
    fn cross_row_empty_contradiction_and_emit_preserve_infeasibility() {
        // Part A: `cross_row_cancel_probed` detects 0-term contradiction `0 in [2, 2]`.
        let mut b = problem::builder::Builder::new();
        let p = b.add_integer(0, 1).expect("p");
        let x1 = b.add_integer(0, 5).expect("x1");
        let x2 = b.add_integer(0, 5).expect("x2");
        b.add_linear(
            vec![(p, 1_i64), (x1, 1), (x2, 1)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("e_eq");
        b.add_linear(
            vec![(p, 1_i64), (x1, 1), (x2, 1)],
            problem::scalar::LinearRange::ge(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("e_ge");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(p, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let p_slot = u32::try_from(p.slot()).expect("slot");
        let err = super::cross_row_cancel_probed(
            &mut ws,
            p_slot,
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .expect_err("expected empty-row contradiction from 0 >= 2");
        let mut rclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let rep = crate::presolve::replay::verify_replay(&prob, &ws.records, Some(&err), &mut rclk)
            .expect("replay must confirm empty-row contradiction");
        assert!(rep.contradiction_confirmed);

        // Part B: Direct `emit_reduced` / `first_empty_row_contradiction` never drop empty
        // infeasible rows when column fixings precede cleanup.
        let mut b2 = problem::builder::Builder::new();
        let z = b2.add_integer(0, 2).expect("z");
        b2.add_linear(
            vec![(z, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r");
        b2.add_level(
            problem::objective::Sense::Minimize,
            vec![(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob2 = b2.build().expect("prob2");
        let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws2 =
            crate::presolve::working::Working::from_problem(&prob2, None, &mut clk2).expect("ws2");
        let z_slot = u32::try_from(z.slot()).expect("slot");
        let upd = ws2.fix_column(z_slot, 0, record::Fixing::Dual, None);
        assert_eq!(upd, crate::presolve::working::BoundUpdate::Updated);
        assert!(
            crate::presolve::emit::first_empty_row_contradiction(&ws2)
                .expect("empty check")
                .is_some(),
            "first_empty_row_contradiction must detect folded infeasible empty row"
        );
        let emitted =
            crate::presolve::emit::emit_reduced(&ws2, &prob2, None, &mut clk2).expect("emit");
        assert_eq!(
            emitted.problem.constraints().len(),
            1,
            "emit_reduced must never drop an infeasible empty row"
        );
    }
}
