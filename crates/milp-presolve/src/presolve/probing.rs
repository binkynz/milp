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
use milp_model::kernel;
use milp_model::policy;

use super::{cover, disjunctive, math, probing_rank, record, reduce, working};

const MIN_WARMUP_PROBES: u64 = 24;
const MIN_WARMUP_WORK_UNITS: u64 = 1_024;
const MIN_REDUCTIONS_PER_K_WU: u64 = 2;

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
    let eff_nnz = math::effective_presolve_nnz(live_nnz);
    let eff = effort_factor.max(1);
    let slice_wu = eff_nnz.saturating_mul(2).saturating_mul(eff) / 16;
    let slice_cap_sub = clock::DetClock::work_units_to_sub_ticks(slice_wu)
        .max(clock::DetClock::work_units_to_sub_ticks(2_048));
    let cover_cap_sub =
        clock::DetClock::work_units_to_sub_ticks((total_budget_wu / 2).max(slice_wu).max(1_024));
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
    let cond_cover_base = eff_nnz.saturating_mul(2_048).max(4_194_304);
    let mut loop_state = ProbeLoopState::new(cond_cover_base);
    let slice_opts = ProbeLoopOpts {
        acceptance,
        root_val,
        probing_roi,
        cancel,
    };

    if !ind_triggers.is_empty() {
        let mut slice_frame = clock.push_frame_sub_ticks(slice_cap_sub);
        let _slice_red = probe_candidate_slice(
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
        let mut slice_frame = clock.push_frame_sub_ticks(slice_cap_sub);
        let _slice_red = probe_candidate_slice(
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
    emitted_equiv_pairs: BTreeSet<(u32, u32)>,
}

impl ProbeLoopState {
    fn new(cond_cover_base: u64) -> Self {
        Self {
            cond_cover_base,
            cond_cover_rem: cond_cover_base,
            cond_cover_fruitless_streak: 0,
            progress: false,
            cost: cover::ProbeCost::default(),
            emitted_equiv_pairs: BTreeSet::new(),
        }
    }
}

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
    let mut slice_reductions = 0_u64;

    for &col_slot in candidates {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(slice_reductions);
        }
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(
            clock.spent_sub_ticks().saturating_sub(slice_start_sub),
        );
        if opts.probing_roi.is_on()
            && slice_probes >= MIN_WARMUP_PROBES
            && spent_wu >= MIN_WARMUP_WORK_UNITS
            && slice_reductions.saturating_mul(1_000)
                < spent_wu.saturating_mul(MIN_REDUCTIONS_PER_K_WU)
        {
            break;
        }
        if !ws.is_binary(col_slot) {
            continue;
        }
        if !state.cost.fits(1, clock) {
            return Ok(slice_reductions);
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
            | (_, disjunctive::BranchOutcome::Interrupted) => return Ok(slice_reductions),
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
                let fix_out = apply_implied_branch_fixing(ws, col_slot, 1, 0, witness, &changes)?;
                if fix_out.reductions > 0 {
                    slice_reductions = slice_reductions.saturating_add(fix_out.reductions);
                    state.progress = true;
                    engine.refresh_changed_cols(ws, &fix_out.changed_cols, clock);
                }
            }
            (
                disjunctive::BranchOutcome::Feasible { changes },
                disjunctive::BranchOutcome::Infeasible { witness },
            ) => {
                let fix_out = apply_implied_branch_fixing(ws, col_slot, 0, 1, witness, &changes)?;
                if fix_out.reductions > 0 {
                    slice_reductions = slice_reductions.saturating_add(fix_out.reductions);
                    state.progress = true;
                    engine.refresh_changed_cols(ws, &fix_out.changed_cols, clock);
                }
            }
            (
                disjunctive::BranchOutcome::Feasible { changes: c0 },
                disjunctive::BranchOutcome::Feasible { changes: c1 },
            ) => {
                let _obs0 =
                    record_feasible_probe(ws, implications, col_slot, 0, &c0, opts.root_val);
                let _obs1 =
                    record_feasible_probe(ws, implications, col_slot, 1, &c1, opts.root_val);

                let harvest_out = harvest_common_and_equiv(
                    ws,
                    col_slot,
                    &c0,
                    &c1,
                    opts.acceptance,
                    &mut state.emitted_equiv_pairs,
                    clock,
                )?;
                if harvest_out.reductions > 0 {
                    slice_reductions = slice_reductions.saturating_add(harvest_out.reductions);
                    state.progress = true;
                    engine.refresh_incremental(
                        ws,
                        &harvest_out.changed_cols,
                        &harvest_out.rewritten_cols,
                        clock,
                    );
                }
            }
        }
        // A finished candidate, harvest and refresh included, is the unit `fits` projects.
        state
            .cost
            .record(clock.spent_sub_ticks().saturating_sub(probe_start));
    }

    Ok(slice_reductions)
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

struct BranchFixOutcome {
    reductions: u64,
    changed_cols: Vec<u32>,
}

struct HarvestOutcome {
    reductions: u64,
    changed_cols: Vec<u32>,
    rewritten_cols: Vec<u32>,
}

fn apply_implied_branch_fixing(
    ws: &mut working::Working,
    col_slot: u32,
    fixed_val: i64,
    infeasible_val: i64,
    witness: Option<problem::constraint::Id>,
    changes: &[disjunctive::BranchChange],
) -> Result<BranchFixOutcome, record::Contradiction> {
    ws.probe_observations.push(record::ProbeObservation {
        column: col_slot,
        value: infeasible_val,
        verdict: record::ProbeVerdict::Infeasible,
        implied: Vec::new(),
    });
    let mut reductions = 0_u64;
    let mut changed_cols = Vec::new();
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
            reductions = reductions.saturating_add(1);
            changed_cols.push(col_slot);
        }
        working::BoundUpdate::Unchanged => {}
    }
    for ch in changes {
        if ch.col == col_slot {
            continue;
        }
        let mut col_changed = false;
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
                    reductions = reductions.saturating_add(1);
                    col_changed = true;
                }
                working::BoundUpdate::Unchanged => {}
            }
        }
        if col_changed {
            changed_cols.push(ch.col);
        }
    }

    Ok(BranchFixOutcome {
        reductions,
        changed_cols,
    })
}

fn record_feasible_probe(
    ws: &mut working::Working,
    implications: &mut kernel::structure::ImplicationTable,
    col_slot: u32,
    val: i64,
    changes: &[disjunctive::BranchChange],
    validity: milp_core::space::validity::Validity,
) -> bool {
    let mut learned = Vec::new();
    let mut pending_edges = Vec::new();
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
        if open.lower_open || ch.lower > orig.lower() {
            learned.push((ch.col, domain::Side::Lower, ch.lower));
            pending_edges.push(kernel::structure::ImplicationEdge {
                trigger,
                implied: kernel::trail::Literal::lower(problem::column::Id::new(ch.col), ch.lower),
                support: None,
                validity,
            });
        }
        if open.upper_open || ch.upper < orig.upper() {
            learned.push((ch.col, domain::Side::Upper, ch.upper));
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
        return false;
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

    true
}

fn harvest_common_and_equiv(
    ws: &mut working::Working,
    probe_col: u32,
    c0: &[disjunctive::BranchChange],
    c1: &[disjunctive::BranchChange],
    acceptance: space::Acceptance,
    emitted_equiv_pairs: &mut BTreeSet<(u32, u32)>,
    clock: &mut clock::DetClock,
) -> Result<HarvestOutcome, record::Contradiction> {
    let mut map0: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    for ch in c0 {
        map0.insert(ch.col, (ch.lower, ch.upper));
    }

    let mut reductions = 0_u64;
    let mut changed_cols = Vec::new();
    let mut rewritten_cols = Vec::new();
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

        let mut col_changed = false;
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
                reductions = reductions.saturating_add(1);
                col_changed = true;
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
                reductions = reductions.saturating_add(1);
                col_changed = true;
            }
            working::BoundUpdate::Unchanged => {}
        }
        if col_changed {
            changed_cols.push(ch1.col);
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
            let ch1_open =
                ws.col_guards.get(ch1.col as usize).copied() == Some(working::Guard::Open);
            let probe_open =
                ws.col_guards.get(probe_col as usize).copied() == Some(working::Guard::Open);
            let pair = (probe_col.min(ch1.col), probe_col.max(ch1.col));
            if ch1.col != probe_col && (ch1_open || probe_open) && emitted_equiv_pairs.insert(pair)
            {
                let (target_col, source_col) = if ch1_open {
                    (ch1.col, probe_col)
                } else {
                    (probe_col, ch1.col)
                };
                let same = lo0 == 0 && ch1.lower == 1;
                let (source_coeff, rhs_val) = if same {
                    (-1_i64, 0_i128)
                } else {
                    (1_i64, 1_i128)
                };
                let terms = if target_col < source_col {
                    vec![(target_col, 1_i64), (source_col, source_coeff)]
                } else {
                    vec![(source_col, source_coeff), (target_col, 1_i64)]
                };
                let eq_row = working::WorkingRow {
                    terms,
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
                    target: problem::column::Id::new(target_col),
                    source: problem::column::Id::new(source_col),
                    relation: if same {
                        record::Relation::Equal
                    } else {
                        record::Relation::Complement
                    },
                });
                reductions = reductions.saturating_add(1);
            }
            continue;
        }

        // Non-binary affine probing aggregation: `x_target = at_zero + (at_one - at_zero) * probe_col`.
        if apply_probing_aggregation(ws, ch1.col, probe_col, lo0, ch1.lower, clock) {
            reductions = reductions.saturating_add(1);
            rewritten_cols.push(ch1.col);
        }
    }

    Ok(HarvestOutcome {
        reductions,
        changed_cols,
        rewritten_cols,
    })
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

    if !ws.substitute_affine_column_with_objectives(
        target_col,
        probe_col,
        at_zero,
        delta,
        working::OpenGuardPolicy::EnforceOpen,
        clock,
    ) {
        return false;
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};
    use milp_model::policy;

    use crate::presolve::{self, record};

    fn rank_binary_probe_candidates(ws: &super::working::Working) -> (Vec<u32>, Vec<u32>) {
        super::probing_rank::rank_binary_probe_candidates_metered(ws, None, None)
    }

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
                let imp2 = milp_model::kernel::structure::ImplicationTable::new();
                let mut c2 =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let mut eng2 = crate::presolve::disjunctive::SparseBranchEngine::new(&ws2, &mut c2);
                let (inds, _) = rank_binary_probe_candidates(&ws2);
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
        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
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

        let (priority, rest) = rank_binary_probe_candidates(&ws);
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
        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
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
        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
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
        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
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
        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
        let mut frame =
            clk.push_frame_sub_ticks(clock::DetClock::work_units_to_sub_ticks(5_000_000));
        let fclk = frame.clock_mut();
        let mut engine = super::disjunctive::SparseBranchEngine::new(&ws, fclk);
        let (inds, rest) =
            super::probing_rank::rank_binary_probe_candidates_metered(&ws, None, Some(fclk));
        let all_candidates: Vec<u32> = inds.into_iter().chain(rest).collect();
        let mut state = super::ProbeLoopState::new(4_194_304);
        let opts = super::ProbeLoopOpts {
            acceptance: space::Acceptance::Every,
            root_val: milp_model::kernel::structure::global_validity(),
            probing_roi: policy::Switch::On,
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
        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
        let mut engine = super::disjunctive::SparseBranchEngine::new(&ws, &mut clk);
        let (inds, rest) =
            super::probing_rank::rank_binary_probe_candidates_metered(&ws, None, Some(&mut clk));
        let candidates: Vec<u32> = inds.into_iter().chain(rest).collect();
        let mut state = super::ProbeLoopState::new(4_194_304);
        let opts = super::ProbeLoopOpts {
            acceptance: space::Acceptance::Every,
            root_val: milp_model::kernel::structure::global_validity(),
            probing_roi: policy::Switch::On,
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
        let (inds, rest) =
            super::probing_rank::rank_binary_probe_candidates_metered(&ws, None, Some(&mut clk));
        assert!(clk.spent_sub_ticks() > before);
        assert_eq!(inds.len() + rest.len(), ys.len());
    }

    #[test]
    fn covering_refutation_still_runs_when_indicator_trigger_slice_exhausts_budget() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let n_sw = 120_usize;
        let mut obj = Vec::new();
        let mut shared_x = Vec::with_capacity(n_sw);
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
            shared_x.push((x, 1_i64));
            obj.push((x, 1_i64));
        }
        // Coupling row scanned on each switch's `x` tightening so the trigger slice hits
        // `slice_cap_sub` cleanly via O(deg) propagation rather than relying on O(nnz) refresh.
        b.add_linear(
            shared_x,
            problem::scalar::LinearRange::le(10_000_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("shared_x");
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
        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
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
    fn empty_infeasible_row_and_emit_preserve_infeasibility() {
        // Direct `emit_reduced` / `first_empty_row_contradiction` never drop empty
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

    #[test]
    fn slice_reductions_count_all_implied_tightenings_and_binary_equivalences() {
        for k in [1_usize, 4, 8] {
            // 1) Infeasible y = 1 branch + k implied two-sided integer tightenings on y = 0.
            let mut b1 = problem::builder::Builder::new();
            let tag = problem::constraint::Tag::new(0);
            let y = b1.add_binary().expect("y");
            let a = b1.add_binary().expect("a");
            let b_var = b1.add_binary().expect("b_var");
            b1.add_linear(
                [(y, 1_i64), (a, 1_i64)],
                problem::scalar::LinearRange::le(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("ya");
            b1.add_linear(
                [(y, 1_i64), (b_var, 1_i64)],
                problem::scalar::LinearRange::le(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("yb");
            b1.add_linear(
                [(a, 1_i64), (b_var, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("ab");

            let mut obj1 = vec![(y, 1_i64)];
            for _ in 0..k {
                let x = b1.add_integer(0, 10).expect("x");
                // x + 10*y <= 4 => when y = 0, x <= 4.
                b1.add_linear(
                    [(x, 1_i64), (y, 10_i64)],
                    problem::scalar::LinearRange::le(4_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("x_ub");
                // x + 3*y >= 3 => when y = 0, x >= 3.
                b1.add_linear(
                    [(x, 1_i64), (y, 3_i64)],
                    problem::scalar::LinearRange::ge(3_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("x_lb");
                obj1.push((x, 1_i64));
            }
            b1.add_level(
                problem::objective::Sense::Minimize,
                obj1,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("lvl1");
            let prob1 = b1.build().expect("prob1");

            let mut clk1 =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws1 = crate::presolve::working::Working::from_problem(&prob1, None, &mut clk1)
                .expect("ws1");
            let mut imp1 = milp_model::kernel::structure::ImplicationTable::new();
            let mut eng1 = super::disjunctive::SparseBranchEngine::new(&ws1, &mut clk1);
            let mut state1 = super::ProbeLoopState::new(4_194_304);
            let opts1 = super::ProbeLoopOpts {
                acceptance: space::Acceptance::Every,
                root_val: milp_model::kernel::structure::global_validity(),
                probing_roi: policy::Switch::On,
                cancel: None,
            };
            let y_slot = u32::try_from(y.slot()).expect("y_slot");
            let red1 = super::probe_candidate_slice(
                &mut ws1,
                &mut eng1,
                &mut imp1,
                &[y_slot],
                opts1,
                &mut state1,
                &mut clk1,
            )
            .expect("slice1");
            assert_eq!(
                red1,
                u64::try_from(1 + 2 * k).expect("k"),
                "expected 1 fixing + 2*{k} implied bound tightenings in slice_reductions"
            );

            // 2) Binary equivalence harvesting: y == z_0 .. z_{k-1}.
            let mut b2 = problem::builder::Builder::new();
            let y2 = b2.add_binary().expect("y2");
            let mut obj2 = vec![(y2, 1_i64)];
            for _ in 0..k {
                let z = b2.add_binary().expect("z");
                b2.add_linear(
                    [(z, 1_i64), (y2, -1_i64)],
                    problem::scalar::LinearRange::le(0_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("zy_le");
                b2.add_linear(
                    [(y2, 1_i64), (z, -1_i64)],
                    problem::scalar::LinearRange::le(0_i64),
                    problem::constraint::Origin::Model(tag),
                )
                .expect("yz_le");
                obj2.push((z, 1_i64));
            }
            b2.add_level(
                problem::objective::Sense::Minimize,
                obj2,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("lvl2");
            let prob2 = b2.build().expect("prob2");

            let mut clk2 =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws2 = crate::presolve::working::Working::from_problem(&prob2, None, &mut clk2)
                .expect("ws2");
            let mut imp2 = milp_model::kernel::structure::ImplicationTable::new();
            let mut eng2 = super::disjunctive::SparseBranchEngine::new(&ws2, &mut clk2);
            let mut state2 = super::ProbeLoopState::new(4_194_304);
            let y2_slot = u32::try_from(y2.slot()).expect("y2_slot");
            let red2 = super::probe_candidate_slice(
                &mut ws2,
                &mut eng2,
                &mut imp2,
                &[y2_slot],
                opts1,
                &mut state2,
                &mut clk2,
            )
            .expect("slice2");
            let equiv_count = ws2
                .records
                .iter()
                .filter(|r| matches!(r, record::Record::BinaryEquivalent { .. }))
                .count();
            assert_eq!(equiv_count, k);
            assert_eq!(
                red2,
                u64::try_from(k).expect("k"),
                "expected {k} BinaryEquivalent deductions counted in slice_reductions"
            );
        }
    }

    #[test]
    fn roi_gate_continues_when_binary_equivalences_cover_work_budget() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let y0 = b.add_binary().expect("y0");
        let mut obj = vec![(y0, 1_i64)];
        // 24 binary equivalences to y0 -> slice_reductions = 24, supporting up to 12,000 WU.
        for _ in 0..24 {
            let z = b.add_binary().expect("z");
            b.add_linear(
                [(z, 1_i64), (y0, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("zy_le");
            b.add_linear(
                [(y0, 1_i64), (z, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("yz_le");
            obj.push((z, 1_i64));
        }
        // Plus 40 unyielding switches probed after y0.
        let mut unyielding = Vec::new();
        for _ in 0..40 {
            let u = b.add_binary().expect("u");
            let x = b.add_continuous(0, 100).expect("x");
            b.add_linear(
                [(x, 1_i64), (u, -90_i64)],
                problem::scalar::LinearRange::le(10_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("ux");
            unyielding.push(u);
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
        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
        let mut eng = super::disjunctive::SparseBranchEngine::new(&ws, &mut clk);
        let mut state = super::ProbeLoopState::new(4_194_304);
        let opts = super::ProbeLoopOpts {
            acceptance: space::Acceptance::Every,
            root_val: milp_model::kernel::structure::global_validity(),
            probing_roi: policy::Switch::On,
            cancel: None,
        };
        let mut candidates = vec![u32::try_from(y0.slot()).expect("y0_slot")];
        for u in unyielding {
            candidates.push(u32::try_from(u.slot()).expect("u_slot"));
        }
        let red = super::probe_candidate_slice(
            &mut ws,
            &mut eng,
            &mut imp,
            &candidates,
            opts,
            &mut state,
            &mut clk,
        )
        .expect("slice ok");
        assert_eq!(red, 24);
        assert!(
            ws.counts.columns_probed > 24,
            "expected ROI gate to continue past 24 probes when 24 BinaryEquivalent deductions cover work budget, probed {}",
            ws.counts.columns_probed
        );
    }

    #[test]
    fn harvest_binary_equiv_one_way_if_trigger_with_lower_open_col() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        // `x` (slot 0, Open) is added before indicator trigger `t` (slot 1, Protected) and
        // indicator payloads `z1`, `z2` (Protected). Two one-way `If` triggers on `t` jointly
        // force `x = 1` when `t = 1`, while `x = 0` (`z1 + z2 <= 1`) cannot refute either `If`
        // individually, so probing `x` alone cannot deduce `t == x`.
        let x = b.add_binary().expect("x");
        let t = b.add_binary().expect("t");
        let z1 = b.add_binary().expect("z1");
        let z2 = b.add_binary().expect("z2");
        let w = b.add_binary().expect("w");
        b.add_indicator(
            t,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(z1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("ind1");
        b.add_indicator(
            t,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(z2, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("ind2");
        b.add_linear(
            [(z1, 1_i64), (z2, 1_i64), (x, -1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("z12_le_x");
        b.add_linear(
            [(x, 1_i64), (t, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("x_le_t");
        b.add_linear(
            [(x, 1_i64), (w, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("xw_ge");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x, 2_i64), (t, 3_i64), (z1, 1_i64), (z2, 1_i64), (w, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Mark `t`, `z1`, `z2` Protected so `x` (slot 0 < t slot 1) is the sole Open equiv col.
        for col in [t, z1, z2] {
            if let Some(g) = ws.col_guards.get_mut(col.slot()) {
                *g = super::working::Guard::Protected;
            }
        }

        // Probing `x` alone cannot deduce `x == t` because `x = 0` leaves each `If` feasible.
        {
            let mut clk_x =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws_only_x =
                crate::presolve::working::Working::from_problem(&prob, None, &mut clk_x)
                    .expect("ws_x");
            for col in [t, z1, z2] {
                if let Some(g) = ws_only_x.col_guards.get_mut(col.slot()) {
                    *g = super::working::Guard::Protected;
                }
            }
            let mut imp_x = milp_model::kernel::structure::ImplicationTable::new();
            let mut eng_x = super::disjunctive::SparseBranchEngine::new(&ws_only_x, &mut clk_x);
            let mut state_x = super::ProbeLoopState::new(4_194_304);
            let opts_x = super::ProbeLoopOpts {
                acceptance: space::Acceptance::Every,
                root_val: milp_model::kernel::structure::global_validity(),
                probing_roi: policy::Switch::On,
                cancel: None,
            };
            let x_slot = u32::try_from(x.slot()).expect("x_slot");
            let red_x = super::probe_candidate_slice(
                &mut ws_only_x,
                &mut eng_x,
                &mut imp_x,
                &[x_slot],
                opts_x,
                &mut state_x,
                &mut clk_x,
            )
            .expect("x slice ok");
            assert_eq!(red_x, 0, "one-way If prevents probing x from deducing t");
        }

        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
        let progressed = super::run(&mut ws, &mut imp, space::Acceptance::Every, None, &mut clk)
            .expect("probing ok");
        assert!(progressed);

        let equivs: Vec<_> = ws
            .records
            .iter()
            .filter_map(|r| match r {
                record::Record::BinaryEquivalent {
                    target,
                    source,
                    relation,
                } => Some((*target, *source, *relation)),
                _ => None,
            })
            .collect();
        assert_eq!(
            equivs,
            vec![(x, t, record::Relation::Equal)],
            "expected one BinaryEquivalent targeting Open column x (< t): {equivs:?}"
        );
        let syn_r_idx = ws.synthetic_row_map.first().copied().expect("syn row");
        let syn_row = ws.rows.get(syn_r_idx).expect("row");
        assert_eq!(
            syn_row.terms,
            vec![
                (u32::try_from(x.slot()).expect("x"), 1),
                (u32::try_from(t.slot()).expect("t"), -1),
            ],
            "synthesized row must keep canonical sorted column order"
        );

        let agg_prog = crate::presolve::aggregate::substitute_equalities_with_policy(
            &mut ws,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk,
        )
        .expect("aggregate ok");
        assert!(agg_prog);
        assert!(
            ws.records.iter().any(|r| matches!(
                r,
                record::Record::SyntheticSubstituted { column, .. } if *column == x
            )),
            "expected Open column x to be substituted via synthesized row"
        );

        let mut rclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        crate::presolve::replay::verify_replay(&prob, &ws.records, None, &mut rclk)
            .expect("replay ok");

        let emitted = crate::presolve::emit::emit_reduced(&ws, &prob, None, &mut clk)
            .expect("emit reduced ok");
        let fates = emitted.postsolve.column_fates().expect("fates");
        let kept_slot = |col: problem::column::Id| match fates.get(col.slot()) {
            Some(crate::presolve::postsolve::Fate::Kept(rc)) => rc.slot(),
            other => panic!("expected {col:?} kept, got {other:?}"),
        };
        let t_red = kept_slot(t);
        let z1_red = kept_slot(z1);
        let z2_red = kept_slot(z2);
        let w_red = kept_slot(w);
        for tv in [0_i64, 1_i64] {
            let mut red_vals = vec![0_i64; emitted.problem.columns().len()];
            if let Some(slot) = red_vals.get_mut(t_red) {
                *slot = tv;
            }
            if let Some(slot) = red_vals.get_mut(z1_red) {
                *slot = tv;
            }
            if let Some(slot) = red_vals.get_mut(z2_red) {
                *slot = tv;
            }
            if let Some(slot) = red_vals.get_mut(w_red) {
                *slot = 1;
            }
            let orig_pt = emitted
                .postsolve
                .try_uncrush(&space::Point::new(red_vals))
                .expect("uncrush ok");
            assert_eq!(orig_pt.values().get(x.slot()).copied(), Some(tv));
        }
    }

    #[test]
    fn harvest_binary_equiv_open_probe_with_protected_ch1_and_deduplication() {
        for open_first in [true, false] {
            let mut b = problem::builder::Builder::new();
            let tag = problem::constraint::Tag::new(0);
            let (x, p) = if open_first {
                let x = b.add_binary().expect("x");
                let p = b.add_binary().expect("p");
                (x, p)
            } else {
                let p = b.add_binary().expect("p");
                let x = b.add_binary().expect("x");
                (x, p)
            };
            let q = b.add_binary().expect("q");
            // Protect `p` via a cardinality constraint (`p + q <= 1`), leaving `x` Open.
            b.add_cardinality(
                [p, q],
                problem::constraint::CardinalitySense::AtMost,
                1,
                problem::constraint::Origin::Model(tag),
            )
            .expect("card");
            // Complement relation: `x + p <= 1` and `x + p >= 1` (`x == 1 - p`).
            b.add_linear(
                [(x, 1_i64), (p, 1_i64)],
                problem::scalar::LinearRange::le(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("xp_le");
            b.add_linear(
                [(x, 1_i64), (p, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("xp_ge");
            b.add_level(
                problem::objective::Sense::Minimize,
                vec![(x, 1_i64), (p, 2_i64), (q, 1_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("lvl");
            let prob = b.build().expect("prob");

            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws =
                crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
            if let Some(g) = ws.col_guards.get_mut(p.slot()) {
                *g = super::working::Guard::Protected;
            }
            let mut imp = milp_model::kernel::structure::ImplicationTable::new();
            let mut eng = super::disjunctive::SparseBranchEngine::new(&ws, &mut clk);
            let mut state = super::ProbeLoopState::new(4_194_304);
            let opts = super::ProbeLoopOpts {
                acceptance: space::Acceptance::Every,
                root_val: milp_model::kernel::structure::global_validity(),
                probing_roi: policy::Switch::On,
                cancel: None,
            };
            let x_slot = u32::try_from(x.slot()).expect("x_slot");
            let p_slot = u32::try_from(p.slot()).expect("p_slot");
            // Probe Open `x` first, then Protected `p`: must emit exactly once with target = `x`.
            let red = super::probe_candidate_slice(
                &mut ws,
                &mut eng,
                &mut imp,
                &[x_slot, p_slot],
                opts,
                &mut state,
                &mut clk,
            )
            .expect("slice ok");
            assert_eq!(red, 1);

            let equivs: Vec<_> = ws
                .records
                .iter()
                .filter_map(|r| match r {
                    record::Record::BinaryEquivalent {
                        target,
                        source,
                        relation,
                    } => Some((*target, *source, *relation)),
                    _ => None,
                })
                .collect();
            assert_eq!(
                equivs,
                vec![(x, p, record::Relation::Complement)],
                "open_first={open_first}: target must always be Open column x and deduplicated"
            );
            let syn_r_idx = ws.synthetic_row_map.first().copied().expect("syn row");
            let syn_row = ws.rows.get(syn_r_idx).expect("row");
            let expected_terms = if x_slot < p_slot {
                vec![(x_slot, 1), (p_slot, 1)]
            } else {
                vec![(p_slot, 1), (x_slot, 1)]
            };
            assert_eq!(syn_row.terms, expected_terms);

            let mut rclk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            crate::presolve::replay::verify_replay(&prob, &ws.records, None, &mut rclk)
                .expect("replay ok");

            let agg_prog = crate::presolve::aggregate::substitute_equalities_with_policy(
                &mut ws,
                space::Acceptance::Every,
                policy::PerMille::const_clamped(500),
                policy::PositiveU64::const_new(1_000_000),
                None,
                &mut clk,
            )
            .expect("aggregate ok");
            assert!(agg_prog);
            let emitted = crate::presolve::emit::emit_reduced(&ws, &prob, None, &mut clk)
                .expect("emit reduced ok");
            let fates = emitted.postsolve.column_fates().expect("fates");
            let p_red = match fates.get(p.slot()) {
                Some(crate::presolve::postsolve::Fate::Kept(rc)) => rc.slot(),
                other => panic!("expected p kept, got {other:?}"),
            };
            for pv in [0_i64, 1_i64] {
                let mut red_vals = vec![0_i64; emitted.problem.columns().len()];
                if let Some(slot) = red_vals.get_mut(p_red) {
                    *slot = pv;
                }
                let orig_pt = emitted
                    .postsolve
                    .try_uncrush(&space::Point::new(red_vals))
                    .expect("uncrush ok");
                assert_eq!(orig_pt.values().get(x.slot()).copied(), Some(1 - pv));
            }
        }
    }

    #[test]
    fn harvest_binary_equiv_deduplicates_open_reverse_order_and_skips_protected_pairs() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let a = b.add_binary().expect("a");
        let b_var = b.add_binary().expect("b_var");
        let p0 = b.add_binary().expect("p0");
        let p1 = b.add_binary().expect("p1");
        b.add_linear(
            [(a, 1_i64), (b_var, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("ab_le");
        b.add_linear(
            [(b_var, 1_i64), (a, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("ba_le");
        b.add_cardinality(
            [p0, p1],
            problem::constraint::CardinalitySense::AtMost,
            2,
            problem::constraint::Origin::Model(tag),
        )
        .expect("card");
        b.add_linear(
            [(p0, 1_i64), (p1, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("p01_le");
        b.add_linear(
            [(p1, 1_i64), (p0, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("p10_le");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(a, 1_i64), (b_var, 1_i64), (p0, 1_i64), (p1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws =
            crate::presolve::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        if let Some(g) = ws.col_guards.get_mut(p0.slot()) {
            *g = super::working::Guard::Protected;
        }
        if let Some(g) = ws.col_guards.get_mut(p1.slot()) {
            *g = super::working::Guard::Protected;
        }
        let mut imp = milp_model::kernel::structure::ImplicationTable::new();
        let mut eng = super::disjunctive::SparseBranchEngine::new(&ws, &mut clk);
        let mut state = super::ProbeLoopState::new(4_194_304);
        let opts = super::ProbeLoopOpts {
            acceptance: space::Acceptance::Every,
            root_val: milp_model::kernel::structure::global_validity(),
            probing_roi: policy::Switch::On,
            cancel: None,
        };
        let a_slot = u32::try_from(a.slot()).expect("a_slot");
        let b_slot = u32::try_from(b_var.slot()).expect("b_slot");
        let p0_slot = u32::try_from(p0.slot()).expect("p0_slot");
        let p1_slot = u32::try_from(p1.slot()).expect("p1_slot");
        let red = super::probe_candidate_slice(
            &mut ws,
            &mut eng,
            &mut imp,
            &[b_slot, a_slot, p0_slot, p1_slot],
            opts,
            &mut state,
            &mut clk,
        )
        .expect("slice ok");
        assert_eq!(red, 1);

        let equivs: Vec<_> = ws
            .records
            .iter()
            .filter_map(|r| match r {
                record::Record::BinaryEquivalent {
                    target,
                    source,
                    relation,
                } => Some((*target, *source, *relation)),
                _ => None,
            })
            .collect();
        assert_eq!(equivs, vec![(a, b_var, record::Relation::Equal)]);

        let mut rclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        crate::presolve::replay::verify_replay(&prob, &ws.records, None, &mut rclk)
            .expect("replay ok");
    }
}
