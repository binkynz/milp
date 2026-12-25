//! Sparse `O(deg)` multi-start shift-and-propagate constructive heuristic.
//!
//! Replaces quadratic column rescanning and arbitrary NNZ cutoffs with a
//! `BinaryHeap` + lazy invalidation queue, strided `WidthSyncCursor`,
//! exact integer-row violation evaluation via [`row_eval::IncrementalRows`],
//! and bounded multi-pass breakpoint coordinate shifts metered by
//! [`clock::DetClock`]. Follow Achterberg (2007), *Constraint Integer
//! Programming*, PhD thesis, TU Berlin.

mod local_step;
mod prop_pass;
mod start;

use std::sync::Arc;

use milp_core::{clock, problem, space};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use crate as heur;
use crate::adapter_budget;
use crate::row_eval;
use crate::verify;

const DEFAULT_MAX_STARTS: usize = 8;
const DEFAULT_REPAIR_PASSES: usize = 4;
const DEFAULT_WIDTH_SYNC_STRIDE: usize = 64;

/// Tuning parameters for shift-and-propagate search.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShiftConfig {
    /// Optional local rule frame budget used to reserve continuous LP completion headroom.
    pub(crate) frame_budget_sub_ticks: Option<u64>,
}

impl ShiftConfig {
    #[must_use]
    pub(crate) const fn with_frame_budget(mut self, sub_ticks: Option<u64>) -> Self {
        self.frame_budget_sub_ticks = sub_ticks;
        self
    }
}

pub(crate) struct ShiftSuiteOpts<'a> {
    pub(crate) cfg: ShiftConfig,
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

/// Runs the shift starts and keeps the best verified point, else the skeletons to complete.
///
/// [`clock::Budgeted::Complete`] means that every start ran to its end inside its slice; a run cut
/// short hands over what it found. An LP completion undecided under its own cap counts as no
/// solution.
pub(crate) fn run_shift_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: ShiftSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<clock::Budgeted<verify::completion_stage::RuleOutcome>, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(adapter_budget::cut_short(cancel, None));
    }

    let cfg = opts.cfg;
    let frame_start = clock.spent_sub_ticks();
    let mixed_split = (!opts.defer_completion)
        .then(|| {
            adapter_budget::split_mixed_integer_frame_budget(
                km,
                lp_policy,
                cfg.frame_budget_sub_ticks,
            )
        })
        .flatten();
    let rule = Some(heur::RuleFamily::Shift);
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
                return Ok(adapter_budget::cut_short(cancel, None));
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(clock::Budgeted::Complete(
            verify::completion_stage::RuleOutcome::None,
        ));
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
    );
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(adapter_budget::cut_short(cancel, None));
    }

    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let relaxed_vec = verify::relaxation_values(km, relaxation);
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot)
            .saturating_add(u64::try_from(ncols.div_ceil(8).max(1)).unwrap_or(1)),
    );
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let (mut prop, base_trail, initial_prop_ok) = if let Some((cloned_prop, cloned_trail)) =
        verify::completion_stage::setup::try_clone_root_propagation(
            opts.root_prop,
            km,
            opts.local_boxes,
            opts.active_slot,
            clock,
        ) {
        (cloned_prop, cloned_trail, true)
    } else {
        if !verify::completion_stage::setup::setup_fits_frame(
            clock,
            verify::completion_stage::setup::propagation_setup_ops(
                km,
                opts.shared_model,
                opts.local_boxes,
            ),
        ) {
            return Ok(adapter_budget::cut_short(cancel, None));
        }
        let km_arc =
            verify::completion_stage::setup::shared_or_cloned_model(km, opts.shared_model, clock);
        let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
        clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
        let Some(mut fresh_trail) =
            verify::completion_stage::setup::trail_from_model_and_boxes(km, opts.local_boxes)?
        else {
            return Ok(clock::Budgeted::Complete(
                verify::completion_stage::RuleOutcome::None,
            ));
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, opts.local_boxes),
        );

        let init_prop_cap =
            verify::completion_stage::setup::initial_propagation_cap_sub_ticks(clock, km);
        let mut ok = true;
        {
            let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
            let init_out =
                fresh_prop.propagate(&mut fresh_trail, st, level_id, None, pframe.clock_mut());
            let _ = pframe.finish();
            match init_out {
                propagation::PropagateOutcome::Consistent { .. } => {}
                propagation::PropagateOutcome::BudgetExpired { .. } => {
                    let Some((rebuilt_prop, rebuilt_trail)) =
                        verify::completion_stage::setup::rebuild_fresh_propagation(
                            km,
                            &km_arc,
                            opts.local_boxes,
                            clock,
                        )?
                    else {
                        return Ok(adapter_budget::cut_short(cancel, None));
                    };
                    fresh_prop = rebuilt_prop;
                    fresh_trail = rebuilt_trail;
                    ok = false;
                }
                propagation::PropagateOutcome::Conflict { .. } => {
                    return Ok(clock::Budgeted::Complete(
                        verify::completion_stage::RuleOutcome::None,
                    ));
                }
                propagation::PropagateOutcome::Invariant(err) => return Err(err.into()),
            }
        }
        (fresh_prop, fresh_trail, ok)
    };
    let base_prop_mark = prop.mark();

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_linear().div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut best: Option<heur::PrimalCandidate> = None;
    let mut best_partial: Option<(usize, Vec<i64>)> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    let mut scratch = start::ShiftScratch::new(ncols, &base_trail);
    let eval_boxes = base_trail.boxes();
    let has_continuous = verify::has_continuous_columns(km);
    let has_relaxation = relaxation.is_some();
    let starts = DEFAULT_MAX_STARTS;
    // Set once a budget or cancellation keeps some start from running to its end.
    let mut interrupted = !initial_prop_ok;

    for start_idx in 0..starts {
        let search_rem = mixed_split.map(|(cap, _)| {
            cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
        });
        if clock.is_frame_expired()
            || search_rem == Some(0)
            || clock::CancelToken::any_cancelled(cancel)
        {
            interrupted = true;
            break;
        }
        let avail = match (search_rem, clock.frame_budget_remaining_sub_ticks()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let slice = avail.map_or(u64::MAX / 4, |a| {
            start::start_slice_sub_ticks(a, start_idx, starts, relaxation)
        });
        let mut frame = clock.push_frame_sub_ticks(slice);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
        );
        start::seed_start_values(
            &start::SeedCtx {
                km,
                st,
                base_trail: &base_trail,
                obj_coeffs: &obj_coeffs,
                relaxed_vec: &relaxed_vec,
                has_relaxation,
                start_idx,
            },
            &mut scratch.vals,
            &mut frame,
        );

        // True shift-and-propagate: iterative variable fixing + domain
        // propagation with reversible trail backtracking bounded by `DetClock`.
        scratch.active_trail.rollback_to(scratch.active_base_mark);
        frame.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, opts.local_boxes),
        );
        prop.rollback_to(base_prop_mark);
        prop.record_pending_work(frame.clock_mut());
        if initial_prop_ok && !frame.is_expired() && !clock::CancelToken::any_cancelled(cancel) {
            let mut prop_ctx = prop_pass::ShiftPropCtx {
                km,
                st,
                level_id,
                obj_coeffs: &obj_coeffs,
                relaxed: &relaxed_vec,
                confidence_order: has_relaxation && matches!(start_idx, 0 | 5),
            };
            let _ = prop_pass::run_prop_fixing_pass(
                &mut prop_ctx,
                &mut scratch.active_trail,
                &mut prop,
                &mut scratch.vals,
                &mut scratch.prop_scratch,
                cancel,
                &mut frame,
            )?;
        }

        let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &scratch.vals, &mut frame)
        else {
            interrupted = true;
            let _ = frame.finish();
            // A start whose slice ran out leaves the rest of the rule frame to later starts.
            if start_idx.saturating_add(1) < starts
                && !clock.is_frame_expired()
                && !clock::CancelToken::any_cancelled(cancel)
            {
                continue;
            }
            if !clock::CancelToken::any_cancelled(cancel) {
                let emitted = verify::completion_stage::skeleton::complete_current_or_partial_i64(
                    km,
                    &scratch.vals,
                    best_partial.as_ref().map(|(_, p)| p.as_slice()),
                    lp_policy,
                    target,
                    cancel,
                    clock,
                )?;
                record_shift_outcome(emitted, &mut best, &mut skeletons, clock);
            }
            break;
        };

        start::run_repair_loop(
            &start::RepairCtx {
                km,
                base_trail: &base_trail,
                eval_boxes,
                obj_coeffs: &obj_coeffs,
                repair_passes: DEFAULT_REPAIR_PASSES,
                width_sync_stride: DEFAULT_WIDTH_SYNC_STRIDE,
            },
            &mut inc,
            &mut scratch,
            cancel,
            &mut frame,
        );

        let inc_viol = inc.total_violated();
        start::update_best_partial(&mut best_partial, inc_viol, &scratch.vals);

        let int_viols = if has_continuous {
            None
        } else {
            verify::check::count_pure_int_violations_metered(km, &scratch.vals, frame.clock_mut())
        };
        let search_frame_expired = frame.is_expired();
        interrupted |= search_frame_expired;
        let _ = frame.finish();

        if clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if clock.is_frame_expired() {
            let emitted = verify::completion_stage::skeleton::complete_current_or_partial_i64(
                km,
                &scratch.vals,
                best_partial.as_ref().map(|(_, p)| p.as_slice()),
                lp_policy,
                target,
                cancel,
                clock,
            )?;
            record_shift_outcome(emitted, &mut best, &mut skeletons, clock);
            break;
        }
        // The slice may end while a repaired point is still being improved: it stands as it is.
        if !has_continuous
            && inc_viol > 0
            && (search_frame_expired || int_viols.is_none_or(|v| v > 0))
        {
            continue;
        }

        match verify::completion_stage::skeleton::complete_or_defer_i64(
            km,
            &scratch.vals,
            lp_policy,
            target,
            cancel,
            clock,
        )? {
            verify::completion_stage::RuleOutcome::Candidate(cand) => {
                let better = best
                    .as_ref()
                    .is_none_or(|prev| cand.objective < prev.objective);
                if better {
                    best = Some(cand);
                }
            }
            verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                for skel in list {
                    verify::completion_stage::skeleton::push_unique_skeleton(
                        &mut skeletons,
                        skel,
                        clock,
                    );
                }
            }
            verify::completion_stage::RuleOutcome::None => {}
        }
    }

    if best.is_none()
        && skeletons.is_empty()
        && !clock::CancelToken::any_cancelled(cancel)
        && let Some((_, ref partial_vals)) = best_partial
    {
        let emitted = verify::completion_stage::skeleton::complete_or_defer_i64(
            km,
            partial_vals,
            lp_policy,
            target,
            cancel,
            clock,
        )?;
        record_shift_outcome(emitted, &mut best, &mut skeletons, clock);
    }

    interrupted |= clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel);

    Ok(
        verify::completion_stage::RuleOutcome::from_found(best, skeletons)
            .budgeted(interrupted, cancel),
    )
}

fn record_shift_outcome(
    outcome: verify::completion_stage::RuleOutcome,
    best: &mut Option<heur::PrimalCandidate>,
    skeletons: &mut Vec<verify::PendingSkeleton>,
    clock: &mut clock::DetClock,
) {
    match outcome {
        verify::completion_stage::RuleOutcome::Candidate(cand) => {
            let better = best
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective);
            if better {
                *best = Some(cand);
            }
        }
        verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
            for skel in list {
                verify::completion_stage::skeleton::push_unique_skeleton(skeletons, skel, clock);
            }
        }
        verify::completion_stage::RuleOutcome::None => {}
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};
    use milp_model::kernel::{model, structure};
    use milp_model::policy;

    use crate::budget_contract_tests;

    fn run_shift(
        km: &model::Model,
        st_opt: Option<&structure::Structure>,
        relaxation: Option<&space::Relaxed>,
        lp_policy: &policy::LpBridgePolicy,
        cfg: super::ShiftConfig,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<crate::PrimalCandidate>, crate::HeurError> {
        let opts = super::ShiftSuiteOpts {
            cfg,
            shared_model: None,
            root_prop: None,
            local_boxes: None,
            defer_completion: false,
            active_slot: 0,
        };
        let ended =
            super::run_shift_in_suite(km, st_opt, relaxation, lp_policy, opts, cancel, clock)?;
        match ended.into_partial() {
            Some(crate::verify::completion_stage::RuleOutcome::Candidate(c)) => Ok(Some(c)),
            _ => Ok(None),
        }
    }

    fn build_sparse_knapsack_shift(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let mut cols = Vec::with_capacity(n);
        for _ in 0..n {
            cols.push(b.add_integer(0, 4).expect("int"));
        }
        let mut obj_terms = Vec::with_capacity(n);
        for (i, &c) in cols.iter().enumerate() {
            obj_terms.push((c, if i % 2 == 0 { 1_i64 } else { 2_i64 }));
            if i + 1 < n {
                let Some(&c_next) = cols.get(i + 1) else {
                    continue;
                };
                b.add_linear(
                    [(c, 1_i64), (c_next, 1_i64)],
                    problem::scalar::LinearRange::between(3_i64, 6_i64).expect("range"),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        u32::try_from(i).unwrap_or(0),
                    )),
                )
                .expect("pair row");
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    #[test]
    fn shift_solves_sparse_integer_chain_and_scales_linearly() {
        let lp_pol = policy::LpBridgePolicy::default();
        let cfg = super::ShiftConfig::default();

        let mut work = Vec::new();
        for &n in &[100_usize, 1_000_usize, 10_000_usize] {
            let km = build_sparse_knapsack_shift(n);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000_000));
            let cand =
                run_shift(&km, None, None, &lp_pol, cfg, None, frame.clock_mut()).expect("ok");
            let spent = frame.finish();
            assert!(cand.is_some(), "shift must find solution for n={n}");
            work.push(spent.max(1));
        }

        let w100 = work.first().copied().unwrap_or(1);
        let w10k = work.get(2).copied().unwrap_or(1);
        assert!(
            w10k <= w100.saturating_mul(250),
            "shift work should scale linearly: w100={w100}, w10k={w10k}"
        );
    }

    #[test]
    fn shift_aborts_promptly_on_tight_budget() {
        let km = build_sparse_knapsack_shift(2_000);
        let lp_pol = policy::LpBridgePolicy::default();
        let cfg = super::ShiftConfig::default();
        let mut setup_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(4));
        let res =
            run_shift(&km, Some(&st), None, &lp_pol, cfg, None, frame.clock_mut()).expect("ok");
        let spent = frame.finish();
        assert!(res.is_none());
        assert!(spent <= 5_000, "tight budget overspent: {spent}");
    }

    /// The rounded LP point satisfies every row, so it is a solution however early the frame
    /// ends inside the fixing pass that follows it.
    #[test]
    fn shift_keeps_a_feasible_point_when_the_frame_expires_mid_pass() {
        let n = 400_usize;
        let km = build_sparse_knapsack_shift(n);
        let relaxed = space::Relaxed::new(vec![2.0; n]);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut setup_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut setup_clk);
        let run = |budget: u64| {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut frame = clk.push_frame_sub_ticks(budget);
            let cfg = super::ShiftConfig::default().with_frame_budget(Some(budget));
            let found = run_shift(
                &km,
                Some(&st),
                Some(&relaxed),
                &lp_pol,
                cfg,
                None,
                frame.clock_mut(),
            )
            .expect("run")
            .is_some();
            (found, frame.is_expired())
        };
        // 512 work units cover the setup and the start point, but not the fixing pass.
        let runs: Vec<_> = (0..9)
            .map(|k| run(clock::DetClock::work_units_to_sub_ticks(512_u64 << k)))
            .collect();
        assert_eq!(runs.first(), Some(&(true, true)), "{runs:?}");
        assert!(runs.iter().all(|&(found, _)| found), "{runs:?}");
    }

    #[test]
    fn shift_reserves_completion_budget_on_mixed_integer_model() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let budget = clock::DetClock::work_units_to_sub_ticks(24_576);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let res = run_shift(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::ShiftConfig::default().with_frame_budget(Some(budget)),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            res.is_some(),
            "shift with frame budget reserve must complete continuous columns"
        );
    }

    #[test]
    fn shift_deferred_completion_emits_skeleton_and_propagates_implications() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let budget = clock::DetClock::work_units_to_sub_ticks(16_384);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let out = super::run_shift_in_suite(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::ShiftSuiteOpts {
                cfg: super::ShiftConfig::default().with_frame_budget(Some(budget)),
                shared_model: None,
                root_prop: None,
                local_boxes: None,
                defer_completion: true,
                active_slot: 0,
            },
            None,
            frame.clock_mut(),
        )
        .expect("shift ok");
        let _ = frame.finish();
        assert!(matches!(
            out.into_partial(),
            Some(crate::verify::completion_stage::RuleOutcome::PendingSkeletons(_))
        ));
    }

    /// `x + 2 * sum(z) = 2k + 1` with `x` first in the fixing order: fixing `x = 0` is
    /// refuted by bound propagation only after every `z` is fixed, so the pass must revise
    /// its first choice point rather than thrash over the late ones.
    fn build_parity_chain(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let mut terms = vec![(x, 1_i64)];
        for _ in 0..n {
            terms.push((b.add_binary().expect("z"), 2_i64));
        }
        let rhs = i64::try_from(n).unwrap_or(0) + 1;
        b.add_linear(
            terms.clone(),
            problem::scalar::LinearRange::between(rhs, rhs).expect("range"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("parity row");
        b.add_level(
            problem::objective::Sense::Minimize,
            terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");
        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    #[test]
    fn shift_revises_early_decision_across_parity_ladder() {
        let lp_pol = policy::LpBridgePolicy::default();
        for &n in &[8_usize, 64, 512] {
            let km = build_parity_chain(n);
            let mut setup_clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st =
                milp_model::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);
            let budget = clock::DetClock::work_units_to_sub_ticks(
                u64::try_from(n).unwrap_or(1).saturating_mul(4_096),
            );
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
            let cand = run_shift(
                &km,
                Some(&st),
                None,
                &lp_pol,
                super::ShiftConfig::default().with_frame_budget(Some(budget)),
                None,
                frame.clock_mut(),
            )
            .expect("ok");
            let _ = frame.finish();
            assert!(cand.is_some(), "parity chain must be solved for n={n}");
        }
    }

    #[test]
    fn lp_confidence_start_keeps_the_remainder_across_budget_ladder() {
        let relaxed = milp_core::space::Relaxed::new(vec![0.5; 4]);
        for avail in [1_u64, 1_000, 1_000_000, u64::MAX / 8] {
            for starts in [1_usize, 2, 8] {
                assert_eq!(
                    super::start::start_slice_sub_ticks(avail, 0, starts, Some(&relaxed)),
                    avail
                );
                let even = (avail / u64::try_from(starts).unwrap_or(1)).max(1);
                assert_eq!(
                    super::start::start_slice_sub_ticks(avail, 0, starts, None),
                    even
                );
                if starts > 1 {
                    // Later starts split what the LP-confidence start left.
                    let left = u64::try_from(starts - 1).unwrap_or(1);
                    assert_eq!(
                        super::start::start_slice_sub_ticks(avail, 1, starts, Some(&relaxed)),
                        (avail / left).max(1)
                    );
                }
            }
        }
    }

    #[test]
    fn dirty_col_tracker_deduplicates_within_epoch_and_survives_wraparound() {
        let mut tracker = super::local_step::DirtyColTracker::new(4);
        assert!(tracker.push(1));
        assert!(!tracker.push(1));
        assert!(tracker.push(3));
        assert!(!tracker.push(3));
        assert_eq!(tracker.cols, vec![1, 3]);

        tracker.epoch = u32::MAX;
        tracker.clear_and_advance();
        assert_eq!(tracker.epoch, 1);
        assert!(tracker.cols.is_empty());
        assert!(tracker.push(1));
        assert!(tracker.push(2));
        assert!(!tracker.push(1));
        assert_eq!(tracker.cols, vec![1, 2]);
    }

    #[test]
    fn best_integer_step_skips_overflowed_and_inactive_rows_and_matches_reference() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0_i64, 100_i64).expect("x");
        let y0 = b.add_integer(0_i64, 1_i64).expect("y0");
        let y1 = b.add_integer(0_i64, 1_i64).expect("y1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");

        // Row 0: normal pure-linear row on `x` (`x >= 37`).
        b.add_linear(
            [(x, 1_i64)],
            problem::scalar::LinearRange::ge(37_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("normal row");
        // Row 1: overflowed linear row with a stale partial `acts[1] = -73` and range `0..=10`;
        // without the overflow guard it emits spurious breakpoints `78` and `88`.
        b.add_linear(
            [(y0, 1_i64), (y1, 1_i64), (x, 1_i64)],
            problem::scalar::LinearRange::between(0_i64, 10_i64).expect("ovf range"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("overflow row");
        // Row 2: mixed integer/continuous row (inactive under `PureIntegerRows`).
        b.add_linear(
            [(x, 1_i64), (z, 1_i64)],
            problem::scalar::LinearRange::between(61_i64, 61_i64).expect("mixed range"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("mixed row");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let vals = vec![5_i64, 0, 0, 0];
        let obj_coeffs = vec![1_i64, 0, 0, 0];
        let cbox = milp_model::kernel::trail::ColBox {
            lower: milp_core::domain::Endpoint::Finite(0),
            upper: milp_core::domain::Endpoint::Finite(100),
            integrality: problem::column::Integrality::Integer,
        };

        // Case 1: overflowed row 1 under `WidenedContinuous` with non-zero partial activity.
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let mut inc =
            crate::row_eval::IncrementalRows::from_model_widened_continuous(&km, &vals, &mut frame)
                .expect("inc");
        if let Some(flag) = inc.linear.overflowed.get_mut(1) {
            *flag = true;
        }
        if let Some(slot) = inc.linear.acts.get_mut(1) {
            *slot = -73;
        }
        assert!(inc.linear.overflowed.get(1).copied().unwrap_or(false));
        assert!(inc.linear_activity(1).is_none());

        let mut cands = Vec::new();
        let mut row_cache = Vec::new();
        let view = super::local_step::IntegerStepView {
            km: &km,
            inc: &inc,
            obj_coeffs: &obj_coeffs,
        };
        let step = super::local_step::best_integer_step_for_col(
            &view,
            0,
            5,
            &cbox,
            &mut cands,
            &mut row_cache,
            &mut frame,
        );
        // Only the 2 non-overflowed rows (row 0 and row 2) enter `row_cache`, and no
        // spurious breakpoint from stale `acts[1] = -73` (`78` or `88`) leaks.
        assert_eq!(row_cache.len(), 2);
        assert!(!cands.contains(&78));
        assert!(!cands.contains(&88));
        assert!(step.is_some());
        // Verify cached delta matches `delta_weighted_violation` across candidates and extremes.
        for &cand in cands.iter().chain(&[0_i64, 37, 51, 61, 100]) {
            let cached =
                super::local_step::eval_cached_linear_delta(&row_cache, i128::from(cand) - 5);
            let ref_delta = inc.delta_weighted_violation(&km, 0, 5, cand, &[]);
            assert_eq!(cached, ref_delta, "delta mismatch for cand={cand}");
        }

        // Changing the stale activity on the overflowed row must leave candidates,
        // Polish charges, and chosen step bit-identical.
        let base_cands = cands.clone();
        let base_step = step;
        let pol_before = frame.clock_mut().stats().get(clock::CounterFamily::Polish);
        let mut cands_again = Vec::new();
        let mut row_cache_again = Vec::new();
        if let Some(slot) = inc.linear.acts.get_mut(1) {
            *slot = 59;
        }
        let view_again = super::local_step::IntegerStepView {
            km: &km,
            inc: &inc,
            obj_coeffs: &obj_coeffs,
        };
        let step_again = super::local_step::best_integer_step_for_col(
            &view_again,
            0,
            5,
            &cbox,
            &mut cands_again,
            &mut row_cache_again,
            &mut frame,
        );
        let pol_after_1 = frame.clock_mut().stats().get(clock::CounterFamily::Polish);
        if let Some(slot) = inc.linear.acts.get_mut(1) {
            *slot = -73;
        }
        let view_third = super::local_step::IntegerStepView {
            km: &km,
            inc: &inc,
            obj_coeffs: &obj_coeffs,
        };
        let _ = super::local_step::best_integer_step_for_col(
            &view_third,
            0,
            5,
            &cbox,
            &mut cands,
            &mut row_cache,
            &mut frame,
        );
        let pol_after_2 = frame.clock_mut().stats().get(clock::CounterFamily::Polish);
        assert_eq!(cands_again, base_cands);
        assert_eq!(row_cache_again.len(), 2);
        assert_eq!(step_again, base_step);
        assert_eq!(pol_after_1 - pol_before, pol_after_2 - pol_after_1);

        // Case 2: `PureIntegerRows` marks row 2 inactive; its breakpoint (`61`) must not leak.
        let inc_pure = crate::row_eval::IncrementalRows::from_model_with_mode(
            &km,
            &vals,
            crate::row_eval::RowFilterMode::PureIntegerRows,
            &mut frame,
        )
        .expect("inc pure");
        assert!(!inc_pure.is_linear_active(2));
        let mut cands_pure = Vec::new();
        let mut row_cache_pure = Vec::new();
        let view_pure = super::local_step::IntegerStepView {
            km: &km,
            inc: &inc_pure,
            obj_coeffs: &obj_coeffs,
        };
        let _ = super::local_step::best_integer_step_for_col(
            &view_pure,
            0,
            5,
            &cbox,
            &mut cands_pure,
            &mut row_cache_pure,
            &mut frame,
        );
        assert!(!cands_pure.contains(&61));
        assert!(row_cache_pure.is_empty());

        // Case 3: `i128` addition overflow inside `eval_cached_linear_delta` matches reference.
        if let Some(slot) = inc.linear.overflowed.get_mut(0) {
            *slot = false;
        }
        if let Some(slot) = inc.linear.acts.get_mut(0) {
            *slot = i128::MAX - 2;
        }
        let mut ovf_cands = Vec::new();
        let mut ovf_cache = Vec::new();
        let view_ovf = super::local_step::IntegerStepView {
            km: &km,
            inc: &inc,
            obj_coeffs: &obj_coeffs,
        };
        let _ = super::local_step::best_integer_step_for_col(
            &view_ovf,
            0,
            5,
            &cbox,
            &mut ovf_cands,
            &mut ovf_cache,
            &mut frame,
        );
        assert_eq!(
            super::local_step::eval_cached_linear_delta(&ovf_cache, 10),
            inc.delta_weighted_violation(&km, 0, 5, 15, &[])
        );
        let _ = frame.finish();
    }

    #[test]
    fn budget_sweep_never_drops_or_invents_a_shift_point() {
        for (prob, relaxed) in [
            (budget_contract_tests::pure_integer_problem(), None),
            (
                budget_contract_tests::mixed_integer_problem(),
                Some(space::Relaxed::new(vec![0.5; 7])),
            ),
        ] {
            let km = model::Model::from_problem(&prob).expect("km");
            let mut setup =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut setup);
            let run = |frame: &mut clock::ClockFrame<'_>, cfg: super::ShiftConfig| {
                let opts = super::ShiftSuiteOpts {
                    cfg,
                    shared_model: None,
                    root_prop: None,
                    local_boxes: None,
                    defer_completion: false,
                    active_slot: 0,
                };
                super::run_shift_in_suite(
                    &km,
                    Some(&st),
                    relaxed.as_ref(),
                    &policy::LpBridgePolicy::default(),
                    opts,
                    None,
                    frame.clock_mut(),
                )
                .expect("shift")
            };
            budget_contract_tests::check_stop_and_budget_caps(
                &prob,
                |frame| run(frame, super::ShiftConfig::default()),
                |frame, budget| {
                    let cfg = super::ShiftConfig::default().with_frame_budget(Some(budget));
                    run(frame, cfg)
                },
            );
        }
    }
}
