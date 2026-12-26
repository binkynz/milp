//! Weighted-violation WalkSAT / Feasibility Jump and objective-cutoff local
//! search (`FeasibilityJump` and `CutoffJump`) with incremental piecewise-linear
//! jump scoring and coupled equality two-opt swaps.
//!
//! Combines breakout constraint-weight learning, single-pass piecewise-linear
//! optimal jump landings maintained incrementally in a dense `good_cols` pool,
//! multi-corner seed selection, and lazy equality-preserving two-opt escapes.
//! Follows Selman, Kautz, and Cohen (1994), *Noise Strategies for Improving
//! Local Search*, AAAI, and Luteberget and Sartor (2023), *Feasibility Jump:
//! An LP-free Lagrangian MIP Heuristic*, Mathematical Programming Computation
//! 15:365-388, with our changes for native widened continuous bounds,
//! indicator/cardinality dispatch, and multi-seed initialization.

use std::collections::BTreeSet;

use milp_core::{clock, space};
use milp_model::kernel::{model, structure, trail};
use milp_model::policy;

use crate::{self as heur, row_eval, verify};

mod breakout;
mod escape;
mod guard;
mod moves;
mod pass;
mod polish;
mod rows;
mod scoring;
mod seed;
#[cfg(test)]
mod tests;

pub(super) const JUMP_LARGEST_VIOL: i128 = 1_i128 << 50;
pub(super) const JUMP_LARGEST_COEFF: i128 = 1_i128 << 40;
pub(super) const JUMP_WEIGHT_CAP: u64 = 1_u64 << 20;
pub(super) const JUMP_SAMPLE_SIZE: usize = 35;
/// Default number of sweeps without progress that ends one walk pass (see [`rows::IdleRule`]).
pub(super) const JUMP_IDLE_SWEEPS: u64 = 4;
/// Default plateau breakout patience (steps multiplier `2 * patience`) per walk pass.
pub(super) const JUMP_BREAKOUT_PATIENCE: usize = 16;

/// Operating regime governing [`run_walk_sat_inner`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkSatMode {
    /// Pure feasibility search minimizing Lagrangian-weighted row violations.
    Feasibility,
    /// Incumbent-improving cutoff search penalizing solutions above target objective.
    Cutoff {
        /// Integerized primary objective cutoff target to beat cleanly.
        target_objective: i64,
    },
}

/// Whether relaxed feasibility walk reserves part of its budget for LP-free fallback passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RelaxedPassReserve {
    /// Allow the opening LP-guided pass to consume the unspent search budget.
    #[default]
    Full,
    /// Cap the opening LP-guided pass at one third so LP-free root discovery can follow.
    ReserveLpFree,
}

pub(crate) struct WalkSatSuiteOpts<'a> {
    pub(crate) cfg: WalkSatConfig,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
    pub(crate) pre_lp_seed: Option<&'a [i64]>,
}

/// Configuration parameters controlling [`run_walk_sat_inner`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkSatConfig {
    /// Feasibility vs. objective-cutoff operating mode.
    pub mode: WalkSatMode,
    /// Optional local rule frame budget used to reserve continuous LP completion headroom.
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    /// Optional reference LP solve cost in sub-ticks for scaling continuous LP completion caps.
    pub(crate) lp_cost_hint_sub_ticks: Option<u64>,
    /// Budget-sharing rule between LP-guided Pass 0 and LP-free Pass 1 in relaxed mode.
    pub(crate) relaxed_reserve: RelaxedPassReserve,
}

impl WalkSatConfig {
    #[must_use]
    pub(crate) const fn with_frame_budget(mut self, sub_ticks: Option<u64>) -> Self {
        self.frame_budget_sub_ticks = sub_ticks;
        self
    }

    #[must_use]
    pub(crate) const fn with_lp_cost_hint(mut self, sub_ticks: Option<u64>) -> Self {
        self.lp_cost_hint_sub_ticks = sub_ticks;
        self
    }

    #[must_use]
    pub(crate) const fn with_relaxed_reserve(mut self, reserve: RelaxedPassReserve) -> Self {
        self.relaxed_reserve = reserve;
        self
    }
}

impl Default for WalkSatConfig {
    fn default() -> Self {
        Self {
            mode: WalkSatMode::Feasibility,
            frame_budget_sub_ticks: None,
            lp_cost_hint_sub_ticks: None,
            relaxed_reserve: RelaxedPassReserve::Full,
        }
    }
}

#[derive(Clone, Copy)]
struct WalkProblem<'a> {
    km: &'a model::Model,
    active_slot: usize,
    boxes: &'a [trail::ColBox],
    obj_coeffs: &'a [i64],
    guard: &'a guard::GuardGraph,
}

struct WalkPenalty {
    lin_weights: Vec<u64>,
    cutoff: Option<rows::CutoffRow>,
    scores: rows::JumpScores,
}

struct WalkScratch {
    eq_zeros: Option<rows::EqZeroTable>,
    hub_cover: rows::HubCover,
    visited: rows::StampSet,
    skipped_ind_card: Vec<usize>,
    skipped_cut: Vec<usize>,
    ind_card_neighbors: Vec<usize>,
}

struct WalkSatState<'a> {
    prob: WalkProblem<'a>,
    vals: Vec<i64>,
    inc: row_eval::IncrementalRows,
    penalty: WalkPenalty,
    scratch: WalkScratch,
}

pub(super) enum WalkSatSeed<'a> {
    Relaxation(Option<&'a space::Relaxed>),
    Explicit(Vec<i64>),
}

pub(crate) fn run_walk_sat_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: WalkSatSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    run_walk_sat_inner(
        km,
        st_opt,
        WalkSatSeed::Relaxation(relaxation),
        lp_policy,
        opts,
        cancel,
        clock,
    )
}

pub(crate) fn run_walk_sat_from_seed_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    explicit_seed: Vec<i64>,
    lp_policy: &policy::LpBridgePolicy,
    opts: WalkSatSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    run_walk_sat_inner(
        km,
        st_opt,
        WalkSatSeed::Explicit(explicit_seed),
        lp_policy,
        opts,
        cancel,
        clock,
    )
}

pub(super) fn run_walk_sat_inner(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    seed: WalkSatSeed<'_>,
    lp_policy: &policy::LpBridgePolicy,
    opts: WalkSatSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let cfg = opts.cfg;
    let frame_start = clock.spent_sub_ticks();
    let mode = cfg.mode;
    let rule = match mode {
        WalkSatMode::Feasibility => Some(heur::RuleFamily::FeasibilityJump),
        WalkSatMode::Cutoff { .. } => Some(heur::RuleFamily::CutoffJump),
    };
    let target = verify::completion_stage::CompletionTarget::new(
        heur::CandidateSource::Rounding,
        rule,
        opts.defer_completion,
        opts.active_slot,
    );
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(verify::completion_stage::RuleOutcome::None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let boxes: Vec<trail::ColBox> = km
        .columns()
        .iter()
        .enumerate()
        .map(|(c, s)| {
            opts.local_boxes
                .and_then(|lb| lb.get(c))
                .copied()
                .unwrap_or(trail::ColBox {
                    lower: s.lower,
                    upper: s.upper,
                    integrality: s.integrality,
                })
        })
        .collect();
    if boxes.iter().any(|b| {
        matches!(
            (b.lower.finite(), b.upper.finite()),
            (Some(lo), Some(hi)) if lo > hi
        )
    }) {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let is_mixed = verify::has_continuous_columns(km);
    let in_loop_completion = if is_mixed && !opts.defer_completion {
        Some(pass::InLoopCompletion {
            lp_policy,
            source: target.source,
            rule: target.rule,
            active_slot: opts.active_slot,
        })
    } else {
        None
    };
    let completion_reserve = if opts.defer_completion {
        None
    } else {
        walk_completion_reserve_sub(km, lp_policy, cfg)
    };
    let search_cap_sub_ticks = match (
        cfg.frame_budget_sub_ticks.filter(|&b| b > 0),
        completion_reserve,
    ) {
        (Some(total), Some(reserve)) => Some(total.saturating_sub(reserve).max(1)),
        (total, _) => total,
    };
    let has_completion_reserve = completion_reserve.is_some() || opts.defer_completion;

    let has_lp_relaxation = matches!(seed, WalkSatSeed::Relaxation(Some(_)));
    let seed_vals = match seed {
        WalkSatSeed::Explicit(explicit) if explicit.len() == ncols => explicit
            .into_iter()
            .zip(boxes.iter())
            .map(|(v, b)| verify::clamp_i64_to_box(b.lower, b.upper, v))
            .collect(),
        WalkSatSeed::Explicit(_) => {
            let relaxed = verify::relaxation_values(km, None);
            let mut sframe = clock.push_frame_sub_ticks(
                pass::remaining_search_budget(search_cap_sub_ticks, frame_start, clock)
                    .unwrap_or(u64::MAX / 4)
                    .max(1),
            );
            sframe.record(
                clock::CounterFamily::Scan,
                u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
            );
            let chosen =
                seed::choose_best_seed(km, st, &boxes, &obj_coeffs, &relaxed, false, &mut sframe);
            let _ = sframe.finish();
            chosen
        }
        WalkSatSeed::Relaxation(relaxation) => {
            let relaxed = verify::relaxation_values(km, relaxation);
            let mut sframe = clock.push_frame_sub_ticks(
                pass::remaining_search_budget(search_cap_sub_ticks, frame_start, clock)
                    .unwrap_or(u64::MAX / 4)
                    .max(1),
            );
            sframe.record(
                clock::CounterFamily::Scan,
                u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
            );
            let chosen = seed::choose_best_seed(
                km,
                st,
                &boxes,
                &obj_coeffs,
                &relaxed,
                relaxation.is_some(),
                &mut sframe,
            );
            let _ = sframe.finish();
            chosen
        }
    };

    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let is_mixed_feas = is_mixed && matches!(mode, WalkSatMode::Feasibility);
    let is_feas = matches!(mode, WalkSatMode::Feasibility);
    let relaxed_schedule: &[(
        row_eval::RowFilterMode,
        PassSeed,
        u64,
        pass::FailedCompletion,
    )] = if is_mixed_feas {
        &[
            (
                row_eval::RowFilterMode::WidenedContinuous,
                PassSeed::Walk,
                0,
                pass::FailedCompletion::EndPass,
            ),
            (
                row_eval::RowFilterMode::WidenedContinuous,
                PassSeed::LpFree,
                0x0001_0001,
                pass::FailedCompletion::EndPass,
            ),
            (
                row_eval::RowFilterMode::AllColumns,
                PassSeed::Zero,
                0x0002_0002,
                pass::FailedCompletion::Perturb,
            ),
            (
                row_eval::RowFilterMode::PureIntegerRows,
                PassSeed::Walk,
                0x0003_0003,
                pass::FailedCompletion::Perturb,
            ),
        ]
    } else {
        &[
            (
                row_eval::RowFilterMode::WidenedContinuous,
                PassSeed::Walk,
                0,
                pass::FailedCompletion::Perturb,
            ),
            (
                row_eval::RowFilterMode::WidenedContinuous,
                PassSeed::LpFree,
                0x0001_0001,
                pass::FailedCompletion::Perturb,
            ),
        ]
    };
    let lp_free_schedule: &[(
        row_eval::RowFilterMode,
        PassSeed,
        u64,
        pass::FailedCompletion,
    )] = if is_mixed_feas {
        &[
            (
                row_eval::RowFilterMode::WidenedContinuous,
                PassSeed::Walk,
                0,
                pass::FailedCompletion::EndPass,
            ),
            (
                row_eval::RowFilterMode::AllColumns,
                PassSeed::Zero,
                0x0002_0002,
                pass::FailedCompletion::Perturb,
            ),
            (
                row_eval::RowFilterMode::PureIntegerRows,
                PassSeed::Walk,
                0x0003_0003,
                pass::FailedCompletion::Perturb,
            ),
        ]
    } else {
        &[(
            row_eval::RowFilterMode::WidenedContinuous,
            PassSeed::Walk,
            0,
            pass::FailedCompletion::Perturb,
        )]
    };
    // Each pass gets the unspent search budget and ends on its idle rule; the first candidate
    // stops the schedule. Under `RelaxedPassReserve::ReserveLpFree`, Pass 0 is capped at one
    // third so the LP-free fallback (including any partial `pre_lp_seed`) still receives two-thirds
    // if the LP-guided pass fails or stagnates.
    let schedule = if is_feas && has_lp_relaxation {
        relaxed_schedule
    } else {
        lp_free_schedule
    };

    let mut pending_skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    let mut memo = guard::RunMemo::default();
    for (pass_idx, &(row_mode, pass_seed, rng_salt, on_failed_completion)) in
        schedule.iter().enumerate()
    {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let rem_search =
            match pass::remaining_search_budget(search_cap_sub_ticks, frame_start, clock) {
                Some(0) => break,
                Some(rem) => rem,
                None => u64::MAX / 4,
            };
        let pass_cap_sub_ticks = if pass_idx == 0
            && is_feas
            && has_lp_relaxation
            && cfg.relaxed_reserve == RelaxedPassReserve::ReserveLpFree
        {
            search_cap_sub_ticks.map_or(rem_search, |cap| rem_search.min((cap / 3).max(1)))
        } else {
            rem_search
        };
        let pass_vals = match pass_seed {
            PassSeed::Walk => seed_vals.clone(),
            PassSeed::LpFree => {
                let Some(lp_free) = seed::select_lp_free_seed(
                    &seed::LpFreeSeedCtx {
                        km,
                        st,
                        boxes: &boxes,
                        obj_coeffs: &obj_coeffs,
                        seed_vals: &seed_vals,
                        pre_lp_seed: opts.pre_lp_seed,
                        rem_search,
                    },
                    clock,
                ) else {
                    continue;
                };
                lp_free
            }
            PassSeed::Zero => {
                charge_clock_dense_scan(clock, ncols);
                boxes
                    .iter()
                    .map(|b| verify::clamp_i64_to_box(b.lower, b.upper, 0))
                    .collect()
            }
        };
        let ctx = pass::WalkPassContext {
            km,
            st,
            active_slot: opts.active_slot,
            boxes: &boxes,
            obj_coeffs: &obj_coeffs,
            cfg,
            row_mode,
            pass_cap_sub_ticks,
            has_completion_reserve,
            rng_salt,
            on_failed_completion,
        };
        let ended = pass::run_walk_sat_pass_with_completion(
            &ctx,
            pass_vals,
            in_loop_completion,
            &mut memo,
            cancel,
            clock,
        )?;
        // A pass cut short still hands over the point it holds, and one that holds none leaves the
        // rest of the search budget to the later passes.
        match ended.into_partial().unwrap_or(pass::WalkPassOutcome::None) {
            pass::WalkPassOutcome::Candidate(cand) => {
                return Ok(verify::completion_stage::RuleOutcome::Candidate(cand));
            }
            pass::WalkPassOutcome::Skeleton(vals)
                if first_try(km, &vals, &mut memo.tried_int_hashes, clock) =>
            {
                let res = pass::complete_walk_skeleton_outcome(
                    km, &vals, lp_policy, target, cancel, clock,
                )?;
                if let Some(cand) = pass::record_skeleton_outcome(
                    km,
                    vals,
                    target,
                    res,
                    &mut memo,
                    &mut pending_skeletons,
                    clock,
                ) {
                    return Ok(verify::completion_stage::RuleOutcome::Candidate(cand));
                }
            }
            pass::WalkPassOutcome::Skeleton(_) | pass::WalkPassOutcome::None => {}
        }
        if !pending_skeletons.is_empty() {
            if is_mixed_feas {
                verify::completion_stage::skeleton::rank_skeletons_by_int_obj(
                    km,
                    opts.active_slot,
                    &mut pending_skeletons,
                    clock,
                );
            }
            return Ok(verify::completion_stage::RuleOutcome::PendingSkeletons(
                pending_skeletons,
            ));
        }
    }

    if pending_skeletons.is_empty()
        && is_feas
        && !clock.is_frame_expired()
        && !clock::CancelToken::any_cancelled(cancel)
        && let Some(b_cap) = pass::remaining_search_budget(search_cap_sub_ticks, frame_start, clock)
            .map_or(Some(u64::MAX / 4), |r| (r > 0).then_some(r))
        && let Some(repaired) = {
            breakout::run_breakout_repair(
                &breakout::BreakoutTarget {
                    km,
                    boxes: &boxes,
                    obj_coeffs: &obj_coeffs,
                    idle_sweeps: JUMP_IDLE_SWEEPS,
                    cancel,
                },
                &seed_vals,
                b_cap,
                clock,
            )
        }
        && first_try(km, &repaired, &mut memo.tried_int_hashes, clock)
    {
        let res =
            pass::complete_walk_skeleton_outcome(km, &repaired, lp_policy, target, cancel, clock)?;
        if let Some(cand) = pass::record_skeleton_outcome(
            km,
            repaired,
            target,
            res,
            &mut memo,
            &mut pending_skeletons,
            clock,
        ) {
            return Ok(verify::completion_stage::RuleOutcome::Candidate(cand));
        }
    }

    if pending_skeletons.is_empty() && !memo.deferred_skeletons.is_empty() {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(memo.deferred_skeletons.len()).unwrap_or(1),
        );
        // `deferred_skeletons` is already bounded and hash-deduplicated on insertion.
        for (skel_hash, vals) in memo.deferred_skeletons.drain(..) {
            if !memo.tried_int_hashes.contains(&skel_hash) {
                pending_skeletons.push(verify::PendingSkeleton {
                    values: vals,
                    source: target.source,
                    rule: target.rule,
                    active_slot: opts.active_slot,
                });
            }
        }
    }

    if !pending_skeletons.is_empty() {
        if is_mixed_feas {
            verify::completion_stage::skeleton::rank_skeletons_by_int_obj(
                km,
                opts.active_slot,
                &mut pending_skeletons,
                clock,
            );
        }
        return Ok(verify::completion_stage::RuleOutcome::PendingSkeletons(
            pending_skeletons,
        ));
    }

    Ok(verify::completion_stage::RuleOutcome::None)
}

/// Records the integer assignment of `vals` and reports whether it is new to this run.
pub(super) fn first_try(
    km: &model::Model,
    vals: &[i64],
    tried_int_hashes: &mut BTreeSet<u64>,
    clock: &mut clock::DetClock,
) -> bool {
    charge_clock_dense_scan(clock, vals.len());
    tried_int_hashes.insert(verify::check::hash_int_columns(km, vals))
}

/// Start point of one walk pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PassSeed {
    /// The call's seed (explicit, relaxation-rounded, or box/lock seed).
    Walk,
    /// LP-free box/lock/cost seed fallback when an LP-steered pass fails to find feasibility.
    LpFree,
    /// Every column at the value of its box closest to zero.
    Zero,
}

/// One completion, at most half the frame.
const WALK_RESERVE: clock::ReservePolicy = clock::ReservePolicy::NEED.at_most_one_in(2);

/// Work held back for the final LP completion of a mixed-integer walk: one priced completion,
/// at most half the frame. Pure-integer models and unbudgeted calls hold nothing back.
pub(super) fn walk_completion_reserve_sub(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    cfg: WalkSatConfig,
) -> Option<u64> {
    let total = cfg.frame_budget_sub_ticks.filter(|&b| b > 0)?;
    if !verify::has_continuous_columns(km) {
        return None;
    }
    let one_completion = pass::walk_sat_completion_cap_sub(
        km.total_nnz(),
        km.num_cols(),
        lp_policy.node_work_cap.sub_ticks(),
        cfg.lp_cost_hint_sub_ticks,
    );

    Some(
        WALK_RESERVE
            .reserve_for_verify(total, one_completion)
            .max(1),
    )
}

/// Charges one dense pass over `len` entries directly on `clock` (see [`scoring::charge_dense_scan`]).
pub(super) fn charge_clock_dense_scan(clock: &mut clock::DetClock, len: usize) {
    clock.record_scan(len.div_ceil(8).max(1));
}
