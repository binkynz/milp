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

use crate::verify::completion_stage::{
    CompletionTarget, RuleOutcome, prepare_completion_context, skeleton,
};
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
) -> Result<RuleOutcome, heur::HeurError> {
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
) -> Result<RuleOutcome, heur::HeurError> {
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

/// One pass of a walk run.
#[derive(Clone, Copy)]
struct PassPlan {
    row_mode: row_eval::RowFilterMode,
    seed: PassSeed,
    rng_salt: u64,
    on_failed_completion: pass::FailedCompletion,
}

/// Passes of a run, in order. Each gets the unspent search budget and ends on its idle rule; the
/// first candidate stops the schedule.
fn pass_schedule(is_mixed_feas: bool, starts_from_lp: bool) -> Vec<PassPlan> {
    // Later passes of a mixed run model the continuous columns more exactly.
    let on_failed_completion = if is_mixed_feas {
        pass::FailedCompletion::EndPass
    } else {
        pass::FailedCompletion::Perturb
    };
    let mut plans = vec![PassPlan {
        row_mode: row_eval::RowFilterMode::WidenedContinuous,
        seed: PassSeed::Walk,
        rng_salt: 0,
        on_failed_completion,
    }];
    if starts_from_lp {
        plans.push(PassPlan {
            row_mode: row_eval::RowFilterMode::WidenedContinuous,
            seed: PassSeed::LpFree,
            rng_salt: 0x0001_0001,
            on_failed_completion,
        });
    }
    if is_mixed_feas {
        plans.push(PassPlan {
            row_mode: row_eval::RowFilterMode::AllColumns,
            seed: PassSeed::Zero,
            rng_salt: 0x0002_0002,
            on_failed_completion: pass::FailedCompletion::Perturb,
        });
        plans.push(PassPlan {
            row_mode: row_eval::RowFilterMode::PureIntegerRows,
            seed: PassSeed::Walk,
            rng_salt: 0x0003_0003,
            on_failed_completion: pass::FailedCompletion::Perturb,
        });
    }

    plans
}

/// The boxes the walk moves in; `None` when some box is empty.
fn walk_boxes(
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
) -> Option<Vec<trail::ColBox>> {
    let boxes: Vec<trail::ColBox> = km
        .columns()
        .iter()
        .enumerate()
        .map(|(c, s)| {
            local_boxes
                .and_then(|lb| lb.get(c))
                .copied()
                .unwrap_or(trail::ColBox {
                    lower: s.lower,
                    upper: s.upper,
                    integrality: s.integrality,
                })
        })
        .collect();
    let crossed = boxes.iter().any(|b| {
        matches!(
            (b.lower.finite(), b.upper.finite()),
            (Some(lo), Some(hi)) if lo > hi
        )
    });

    (!crossed).then_some(boxes)
}

/// What the passes of one walk run share.
struct WalkRun<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    lp_policy: &'a policy::LpBridgePolicy,
    opts: &'a WalkSatSuiteOpts<'a>,
    target: CompletionTarget,
    cancel: Option<&'a clock::CancelToken>,
    boxes: Vec<trail::ColBox>,
    obj_coeffs: Vec<i64>,
    is_mixed: bool,
    frame_start: u64,
    search_cap_sub_ticks: Option<u64>,
    has_completion_reserve: bool,
    memo: guard::RunMemo,
    pending: Vec<verify::PendingSkeleton>,
}

pub(super) fn run_walk_sat_inner(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    seed: WalkSatSeed<'_>,
    lp_policy: &policy::LpBridgePolicy,
    opts: WalkSatSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<RuleOutcome, heur::HeurError> {
    let frame_start = clock.spent_sub_ticks();
    let rule = match opts.cfg.mode {
        WalkSatMode::Feasibility => heur::RuleFamily::FeasibilityJump,
        WalkSatMode::Cutoff { .. } => heur::RuleFamily::CutoffJump,
    };
    let target = CompletionTarget::new(
        heur::CandidateSource::Rounding,
        Some(rule),
        opts.defer_completion,
        opts.active_slot,
    );
    let Some(Some(ready)) =
        prepare_completion_context(km, st_opt, target, cancel, clock).into_partial()
    else {
        return Ok(RuleOutcome::None);
    };
    let Some(boxes) = walk_boxes(km, opts.local_boxes) else {
        return Ok(RuleOutcome::None);
    };

    let completion_reserve = if opts.defer_completion {
        None
    } else {
        walk_completion_reserve_sub(km, lp_policy, opts.cfg)
    };
    let search_cap_sub_ticks = match (
        opts.cfg.frame_budget_sub_ticks.filter(|&b| b > 0),
        completion_reserve,
    ) {
        (Some(total), Some(reserve)) => Some(total.saturating_sub(reserve).max(1)),
        (total, _) => total,
    };
    let run = WalkRun {
        km,
        st: &ready.st,
        lp_policy,
        opts: &opts,
        target,
        cancel,
        boxes,
        obj_coeffs: verify::objective_coeffs_i64_at(km, opts.active_slot),
        is_mixed: verify::has_continuous_columns(km),
        frame_start,
        search_cap_sub_ticks,
        has_completion_reserve: completion_reserve.is_some() || opts.defer_completion,
        memo: guard::RunMemo::default(),
        pending: Vec::new(),
    };

    run.search(seed, clock)
}

impl WalkRun<'_> {
    fn stopped(&self, clock: &clock::DetClock) -> bool {
        clock.is_frame_expired() || clock::CancelToken::any_cancelled(self.cancel)
    }

    fn is_feasibility(&self) -> bool {
        self.opts.cfg.mode == WalkSatMode::Feasibility
    }

    /// Search work left before the completion reserve, `None` when it is spent.
    fn search_left(&self, clock: &clock::DetClock) -> Option<u64> {
        let left =
            pass::remaining_search_budget(self.search_cap_sub_ticks, self.frame_start, clock)
                .unwrap_or(u64::MAX / 4);

        (left > 0).then_some(left)
    }

    /// Runs the scheduled passes, then a breakout repair of the seed, then hands over whatever
    /// skeletons wait for a completion.
    fn search(
        mut self,
        seed: WalkSatSeed<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<RuleOutcome, heur::HeurError> {
        let has_lp_relaxation = matches!(seed, WalkSatSeed::Relaxation(Some(_)));
        let seed_vals = self.start_values(seed, clock);
        if self.stopped(clock) {
            return Ok(RuleOutcome::None);
        }

        let is_feas = self.is_feasibility();
        let starts_from_lp = is_feas && has_lp_relaxation;
        let plans = pass_schedule(self.is_mixed && is_feas, starts_from_lp);
        for (pass_idx, plan) in plans.iter().enumerate() {
            if self.stopped(clock) {
                break;
            }
            let Some(rem_search) = self.search_left(clock) else {
                break;
            };
            // Under `RelaxedPassReserve::ReserveLpFree`, Pass 0 is capped at one third so the
            // LP-free fallback (including any partial `pre_lp_seed`) still receives two-thirds if
            // the LP-guided pass fails or stagnates.
            let reserves_lp_free = pass_idx == 0
                && starts_from_lp
                && self.opts.cfg.relaxed_reserve == RelaxedPassReserve::ReserveLpFree;
            let pass_cap = match self.search_cap_sub_ticks {
                Some(cap) if reserves_lp_free => rem_search.min((cap / 3).max(1)),
                _ => rem_search,
            };
            let Some(pass_vals) = self.pass_values(plan.seed, &seed_vals, rem_search, clock) else {
                continue;
            };
            if let Some(cand) = self.run_pass(plan, pass_vals, pass_cap, clock)? {
                return Ok(RuleOutcome::Candidate(cand));
            }
            if !self.pending.is_empty() {
                return Ok(self.into_pending(clock));
            }
        }

        if is_feas
            && !self.stopped(clock)
            && let Some(cap) = self.search_left(clock)
            && let Some(repaired) = self.repair_seed(&seed_vals, cap, clock)
            && let Some(cand) = self.settle_skeleton(repaired, clock)?
        {
            return Ok(RuleOutcome::Candidate(cand));
        }
        self.promote_deferred(clock);

        Ok(self.into_pending(clock))
    }

    /// Integer values the run starts from: an explicit seed that fits the model, else the best of
    /// the relaxation, lock and box seeds.
    fn start_values(&self, seed: WalkSatSeed<'_>, clock: &mut clock::DetClock) -> Vec<i64> {
        let ncols = self.km.num_cols();
        let relaxation = match seed {
            WalkSatSeed::Explicit(explicit) if explicit.len() == ncols => {
                return explicit
                    .into_iter()
                    .zip(self.boxes.iter())
                    .map(|(v, b)| verify::clamp_i64_to_box(b.lower, b.upper, v))
                    .collect();
            }
            WalkSatSeed::Explicit(_) => None,
            WalkSatSeed::Relaxation(relaxation) => relaxation,
        };
        let relaxed = verify::relaxation_values(self.km, relaxation);
        let cap = pass::remaining_search_budget(self.search_cap_sub_ticks, self.frame_start, clock)
            .unwrap_or(u64::MAX / 4)
            .max(1);
        let mut sframe = clock.push_frame_sub_ticks(cap);
        sframe.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
        );

        seed::choose_best_seed(
            self.km,
            self.st,
            &self.boxes,
            &self.obj_coeffs,
            &relaxed,
            relaxation.is_some(),
            &mut sframe,
        )
    }

    /// Start point of one pass; `None` when no LP-free seed differs from the run's seed.
    fn pass_values(
        &self,
        seed: PassSeed,
        seed_vals: &[i64],
        rem_search: u64,
        clock: &mut clock::DetClock,
    ) -> Option<Vec<i64>> {
        match seed {
            PassSeed::Walk => Some(seed_vals.to_vec()),
            PassSeed::LpFree => seed::select_lp_free_seed(
                &seed::LpFreeSeedCtx {
                    km: self.km,
                    st: self.st,
                    boxes: &self.boxes,
                    obj_coeffs: &self.obj_coeffs,
                    seed_vals,
                    pre_lp_seed: self.opts.pre_lp_seed,
                    rem_search,
                },
                clock,
            ),
            PassSeed::Zero => {
                charge_clock_dense_scan(clock, self.km.num_cols());
                Some(
                    self.boxes
                        .iter()
                        .map(|b| verify::clamp_i64_to_box(b.lower, b.upper, 0))
                        .collect(),
                )
            }
        }
    }

    fn run_pass(
        &mut self,
        plan: &PassPlan,
        pass_vals: Vec<i64>,
        pass_cap_sub_ticks: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
        let in_loop_completion =
            (self.is_mixed && !self.opts.defer_completion).then_some(pass::InLoopCompletion {
                lp_policy: self.lp_policy,
                source: self.target.source,
                rule: self.target.rule,
                active_slot: self.opts.active_slot,
            });
        let ctx = pass::WalkPassContext {
            km: self.km,
            st: self.st,
            active_slot: self.opts.active_slot,
            boxes: &self.boxes,
            obj_coeffs: &self.obj_coeffs,
            cfg: self.opts.cfg,
            row_mode: plan.row_mode,
            pass_cap_sub_ticks,
            has_completion_reserve: self.has_completion_reserve,
            rng_salt: plan.rng_salt,
            on_failed_completion: plan.on_failed_completion,
        };
        let ended = pass::run_walk_sat_pass_with_completion(
            &ctx,
            pass_vals,
            in_loop_completion,
            &mut self.memo,
            self.cancel,
            clock,
        )?;
        // A pass cut short still hands over the point it holds, and one that holds none leaves the
        // rest of the search budget to the later passes.
        match ended.into_partial().unwrap_or(pass::WalkPassOutcome::None) {
            pass::WalkPassOutcome::Candidate(cand) => Ok(Some(cand)),
            pass::WalkPassOutcome::Skeleton(vals) => self.settle_skeleton(vals, clock),
            pass::WalkPassOutcome::None => Ok(None),
        }
    }

    /// Completes `vals`, or adds it to the pending skeletons, unless the run already tried it.
    fn settle_skeleton(
        &mut self,
        vals: Vec<i64>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
        if !first_try(self.km, &vals, &mut self.memo.tried_int_hashes, clock) {
            return Ok(None);
        }
        let res = pass::complete_walk_skeleton_outcome(
            self.km,
            &vals,
            self.lp_policy,
            self.target,
            self.cancel,
            clock,
        )?;

        Ok(pass::record_skeleton_outcome(
            self.km,
            vals,
            self.target,
            res,
            &mut self.memo,
            &mut self.pending,
            clock,
        ))
    }

    fn repair_seed(
        &self,
        seed_vals: &[i64],
        cap_sub_ticks: u64,
        clock: &mut clock::DetClock,
    ) -> Option<Vec<i64>> {
        breakout::run_breakout_repair(
            &breakout::BreakoutTarget {
                km: self.km,
                boxes: &self.boxes,
                obj_coeffs: &self.obj_coeffs,
                idle_sweeps: JUMP_IDLE_SWEEPS,
                cancel: self.cancel,
            },
            seed_vals,
            cap_sub_ticks,
            clock,
        )
    }

    /// Queues the skeletons whose inline completion ran out of budget, when nothing else waits.
    fn promote_deferred(&mut self, clock: &mut clock::DetClock) {
        if !self.pending.is_empty() || self.memo.deferred_skeletons.is_empty() {
            return;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(self.memo.deferred_skeletons.len()).unwrap_or(1),
        );
        // `deferred_skeletons` is already bounded and hash-deduplicated on insertion.
        for (skel_hash, values) in self.memo.deferred_skeletons.drain(..) {
            if !self.memo.tried_int_hashes.contains(&skel_hash) {
                self.pending.push(verify::PendingSkeleton {
                    values,
                    source: self.target.source,
                    rule: self.target.rule,
                    active_slot: self.target.active_slot,
                });
            }
        }
    }

    fn into_pending(mut self, clock: &mut clock::DetClock) -> RuleOutcome {
        if self.pending.is_empty() {
            return RuleOutcome::None;
        }
        if self.is_mixed && self.is_feasibility() {
            skeleton::rank_skeletons_by_int_obj(
                self.km,
                self.target.active_slot,
                &mut self.pending,
                clock,
            );
        }

        RuleOutcome::PendingSkeletons(self.pending)
    }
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
