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

use std::collections::BinaryHeap;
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

pub(crate) fn run_shift_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: ShiftSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::completion_stage::RuleOutcome::None);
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
                return Ok(verify::completion_stage::RuleOutcome::None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
    );
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::completion_stage::RuleOutcome::None);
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
            return Ok(verify::completion_stage::RuleOutcome::None);
        }
        let km_arc =
            verify::completion_stage::setup::shared_or_cloned_model(km, opts.shared_model, clock);
        let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
        clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
        let Some(mut fresh_trail) =
            verify::completion_stage::setup::trail_from_model_and_boxes(km, opts.local_boxes)?
        else {
            return Ok(verify::completion_stage::RuleOutcome::None);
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
                    if !verify::completion_stage::setup::setup_fits_frame(
                        clock,
                        verify::completion_stage::setup::propagation_setup_ops(
                            km,
                            Some(&km_arc),
                            opts.local_boxes,
                        ),
                    ) {
                        return Ok(verify::completion_stage::RuleOutcome::None);
                    }
                    let Some(fresh) = verify::completion_stage::setup::trail_from_model_and_boxes(
                        km,
                        opts.local_boxes,
                    )?
                    else {
                        return Ok(verify::completion_stage::RuleOutcome::None);
                    };
                    clock.record(
                        clock::CounterFamily::Scan,
                        verify::trail_setup_ops(km, opts.local_boxes),
                    );
                    fresh_trail = fresh;
                    fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
                    clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
                    ok = false;
                }
                propagation::PropagateOutcome::Conflict { .. } => {
                    return Ok(verify::completion_stage::RuleOutcome::None);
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
    let mut cand_buf: Vec<i64> = Vec::with_capacity(8);
    let starts = DEFAULT_MAX_STARTS;

    for start_idx in 0..starts {
        let search_rem = mixed_split.map(|(cap, _)| {
            cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
        });
        if clock.is_frame_expired()
            || search_rem == Some(0)
            || clock::CancelToken::any_cancelled(cancel)
        {
            break;
        }
        let avail = match (search_rem, clock.frame_budget_remaining_sub_ticks()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let slice = avail.map_or(u64::MAX / 4, |a| {
            start_slice_sub_ticks(a, start_idx, starts, relaxation)
        });
        let mut frame = clock.push_frame_sub_ticks(slice);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
        );
        let mut vals = vec![0_i64; ncols];

        for (c, spec) in km.columns().iter().enumerate() {
            if frame.is_expired() {
                break;
            }
            let cbox = base_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
            let locks = st.locks.get(spec.id);
            let init_v = match start_idx {
                0 => {
                    let rx = relaxed_vec.get(c).copied().unwrap_or(0.0);
                    verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
                }
                1 => verify::initial_integer_seed_in_box(&cbox, obj_c, locks),
                2 => verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0),
                3 => {
                    if let Some(hi) = cbox.upper.finite() {
                        hi
                    } else {
                        verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0)
                    }
                }
                4 => {
                    if let Some(lo) = cbox.lower.finite() {
                        lo
                    } else {
                        verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0)
                    }
                }
                5 => {
                    if relaxation.is_some() {
                        let rx = relaxed_vec.get(c).copied().unwrap_or(0.0);
                        verify::round_f64_in_box(cbox.lower, cbox.upper, rx.floor())
                    } else if locks.down <= locks.up {
                        cbox.lower
                            .finite()
                            .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0))
                    } else {
                        cbox.upper
                            .finite()
                            .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0))
                    }
                }
                6 => {
                    if relaxation.is_some() {
                        let rx = relaxed_vec.get(c).copied().unwrap_or(0.0);
                        verify::round_f64_in_box(cbox.lower, cbox.upper, rx.ceil())
                    } else if obj_c >= 0 {
                        cbox.lower
                            .finite()
                            .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0))
                    } else {
                        cbox.upper
                            .finite()
                            .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0))
                    }
                }
                _ => match (cbox.lower.finite(), cbox.upper.finite()) {
                    (Some(lo), Some(hi)) => {
                        lo.checked_add_unsigned(hi.abs_diff(lo) / 2).unwrap_or(lo)
                    }
                    _ => verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0),
                },
            };
            if let Some(target_v) = vals.get_mut(c) {
                *target_v = init_v;
            }
        }

        // True shift-and-propagate: iterative variable fixing + domain
        // propagation with reversible trail backtracking bounded by `DetClock`.
        let mut active_trail = base_trail.clone();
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
                confidence_order: relaxation.is_some() && matches!(start_idx, 0 | 5),
            };
            let _ = prop_pass::run_prop_fixing_pass(
                &mut prop_ctx,
                &mut active_trail,
                &mut prop,
                &mut vals,
                cancel,
                &mut frame,
            )?;
        }
        let eval_boxes = base_trail.boxes();

        let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
        else {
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
                    &vals,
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

        let mut col_stamps = vec![0_u64; ncols];
        let mut heap: BinaryHeap<local_step::ShiftQueueItem> = BinaryHeap::new();
        let mut dirty = local_step::DirtyColTracker::new(ncols);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.saturating_mul(2).div_ceil(8).max(1)).unwrap_or(1),
        );
        let width_sync_stride = DEFAULT_WIDTH_SYNC_STRIDE;
        let mut sync_cursor = local_step::WidthSyncCursor::new(width_sync_stride);

        if !inc.is_all_satisfied() {
            let step_view = local_step::IntegerStepView {
                km,
                inc: &inc,
                obj_coeffs: &obj_coeffs,
            };
            for (c, cbox) in eval_boxes.iter().enumerate() {
                if frame.is_expired() {
                    break;
                }
                frame.record(clock::CounterFamily::Polish, 1);
                let cur_v = vals.get(c).copied().unwrap_or(0);
                if let Some((improv, neg_obj, next_v)) = local_step::best_integer_step_for_col(
                    &step_view,
                    c,
                    cur_v,
                    cbox,
                    &mut cand_buf,
                    &mut frame,
                ) {
                    heap.push(local_step::ShiftQueueItem {
                        score_improvement: improv,
                        neg_obj_gain: neg_obj,
                        rev_col: ncols.saturating_sub(c),
                        stamp: 0,
                        col: c,
                        next_val: next_v,
                    });
                }
            }

            let max_moves = ncols.saturating_mul(DEFAULT_REPAIR_PASSES).max(16);
            let width_stride = DEFAULT_WIDTH_SYNC_STRIDE;
            for move_idx in 0..max_moves {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                if move_idx % width_stride == 0 {
                    let mut buf = local_step::SyncBuffers {
                        vals: &mut vals,
                        inc: &mut inc,
                        col_stamps: &mut col_stamps,
                        dirty: &mut dirty,
                    };
                    sync_cursor.sync_chunk(km, &base_trail, &mut buf, &mut frame);
                }
                let step_view = local_step::IntegerStepView {
                    km,
                    inc: &inc,
                    obj_coeffs: &obj_coeffs,
                };
                for &dc in &dirty.cols {
                    if frame.is_expired() {
                        break;
                    }
                    let eval_work = km.columns().get(dc).map_or(1, |spec| {
                        let deg = km
                            .col_linear_entries(spec.id)
                            .len()
                            .saturating_add(km.literal_indicator_slots(spec.id).len())
                            .saturating_add(km.col_indicator_payload_entries(spec.id).len())
                            .saturating_add(km.col_cardinality_slots(spec.id).len());
                        u64::try_from(deg.max(1)).unwrap_or(1)
                    });
                    frame.record(clock::CounterFamily::Polish, eval_work);
                    if let (Some(&cur_v), Some(cbox), Some(&stamp)) =
                        (vals.get(dc), eval_boxes.get(dc), col_stamps.get(dc))
                        && let Some((improv, neg_obj, next_v)) =
                            local_step::best_integer_step_for_col(
                                &step_view,
                                dc,
                                cur_v,
                                cbox,
                                &mut cand_buf,
                                &mut frame,
                            )
                    {
                        heap.push(local_step::ShiftQueueItem {
                            score_improvement: improv,
                            neg_obj_gain: neg_obj,
                            rev_col: ncols.saturating_sub(dc),
                            stamp,
                            col: dc,
                            next_val: next_v,
                        });
                    }
                }
                dirty.clear_and_advance();

                let Some(top) = heap.pop() else {
                    break;
                };
                frame.record(clock::CounterFamily::Polish, 1);
                if top.stamp != col_stamps.get(top.col).copied().unwrap_or(u64::MAX) {
                    continue;
                }
                let cur_v = vals.get(top.col).copied().unwrap_or(0);
                if top.next_val == cur_v {
                    continue;
                }
                if let Some(slot_ref) = vals.get_mut(top.col) {
                    *slot_ref = top.next_val;
                }
                inc.update_column(km, top.col, cur_v, top.next_val, &vals, &mut frame);
                local_step::bump_neighbors(km, top.col, &mut col_stamps, &mut dirty, &mut frame);
            }
        }

        let inc_viol = inc.total_violated();
        if best_partial.as_ref().is_none_or(|(bv, _)| inc_viol < *bv) {
            best_partial = Some((inc_viol, vals.clone()));
        }

        let int_viols = if verify::has_continuous_columns(km) {
            None
        } else {
            verify::check::count_pure_int_violations_metered(km, &vals, frame.clock_mut())
        };
        let search_frame_expired = frame.is_expired();
        let _ = frame.finish();

        if clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if clock.is_frame_expired() {
            let emitted = verify::completion_stage::skeleton::complete_current_or_partial_i64(
                km,
                &vals,
                best_partial.as_ref().map(|(_, p)| p.as_slice()),
                lp_policy,
                target,
                cancel,
                clock,
            )?;
            record_shift_outcome(emitted, &mut best, &mut skeletons, clock);
            break;
        }
        if !verify::has_continuous_columns(km)
            && (search_frame_expired || int_viols.is_none_or(|v| v > 0))
        {
            continue;
        }

        match verify::completion_stage::skeleton::complete_or_defer_i64(
            km, &vals, lp_policy, target, cancel, clock,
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

    if let Some(cand) = best {
        Ok(verify::completion_stage::RuleOutcome::Candidate(cand))
    } else if !skeletons.is_empty() {
        Ok(verify::completion_stage::RuleOutcome::PendingSkeletons(
            skeletons,
        ))
    } else {
        Ok(verify::completion_stage::RuleOutcome::None)
    }
}

/// Slice of `avail` for start `start_idx`. With an LP point the first start follows it in
/// confidence order and keeps the whole remainder: its discrepancy revisions are where the LP
/// point pays off, while the uninformed seeds repeat the pre-LP run. Without one, every start
/// takes an even share of what is left. Unused work flows forward either way.
fn start_slice_sub_ticks(
    avail: u64,
    start_idx: usize,
    starts: usize,
    relaxation: Option<&space::Relaxed>,
) -> u64 {
    if start_idx == 0 && relaxation.is_some() {
        return avail.max(1);
    }
    let starts_left = u64::try_from(starts.saturating_sub(start_idx).max(1)).unwrap_or(1);

    (avail / starts_left).max(1)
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
        match super::run_shift_in_suite(km, st_opt, relaxation, lp_policy, opts, cancel, clock)? {
            crate::verify::completion_stage::RuleOutcome::Candidate(c) => Ok(Some(c)),
            crate::verify::completion_stage::RuleOutcome::PendingSkeletons(_)
            | crate::verify::completion_stage::RuleOutcome::None => Ok(None),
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
            out,
            crate::verify::completion_stage::RuleOutcome::PendingSkeletons(_)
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
                    super::start_slice_sub_ticks(avail, 0, starts, Some(&relaxed)),
                    avail
                );
                let even = (avail / u64::try_from(starts).unwrap_or(1)).max(1);
                assert_eq!(super::start_slice_sub_ticks(avail, 0, starts, None), even);
                if starts > 1 {
                    // Later starts split what the LP-confidence start left.
                    let left = u64::try_from(starts - 1).unwrap_or(1);
                    assert_eq!(
                        super::start_slice_sub_ticks(avail, 1, starts, Some(&relaxed)),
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
}
