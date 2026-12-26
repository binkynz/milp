//! Exact completion staging and single-coordinate violated-row local repair for the Feasibility Pump.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use milp_core::{clock, problem};
use milp_model::kernel::{model, trail};
use milp_model::policy;

use crate as heur;
use crate::{adapter, adapter_budget, interval_sweep, row_eval, verify};

#[derive(Default)]
pub(super) struct PumpCompletionState {
    pub(super) tried: BTreeSet<u64>,
    pub(super) best_near: Option<(usize, Vec<i64>)>,
}

impl PumpCompletionState {
    pub(super) fn record_near(&mut self, viol: usize, vals: &[i64]) {
        if viol > 0 && self.best_near.as_ref().is_none_or(|(bv, _)| viol < *bv) {
            self.best_near = Some((viol, vals.to_vec()));
        }
    }
}

pub(super) struct PumpVerifyCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) lp_policy: &'a policy::LpBridgePolicy,
    pub(super) comp_target: verify::completion_stage::CompletionTarget,
    pub(super) lp_cost_hint_sub_ticks: Option<u64>,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) fn pump_completion_cap_sub(
    nnz: usize,
    policy_cap_sub: u64,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    adapter::context::inline_completion_cap_sub(nnz, nnz, policy_cap_sub, lp_cost_hint_sub_ticks)
}

pub(super) enum PumpCompletionOutcome {
    Candidate(heur::PrimalCandidate),
    PendingSkeletons(Vec<verify::PendingSkeleton>),
    InfeasibleOrSkipped,
    NotTried,
}

pub(super) fn try_complete_pump_point(
    ctx: &PumpVerifyCtx<'_>,
    vals: &[i64],
    state: &mut PumpCompletionState,
    clock: &mut clock::DetClock,
) -> Result<PumpCompletionOutcome, heur::HeurError> {
    // Finishes on an expired frame, so a point found with the last of the budget is still tried.
    if !verify::check::found_point_satisfies_integer_rows(ctx.km, vals, clock) {
        return Ok(PumpCompletionOutcome::NotTried);
    }
    if !verify::has_continuous_columns(ctx.km) || ctx.comp_target.defer_completion {
        return Ok(
            match verify::completion_stage::skeleton::complete_or_defer_i64(
                ctx.km,
                vals,
                ctx.lp_policy,
                ctx.comp_target,
                ctx.cancel,
                clock,
            )? {
                verify::completion_stage::RuleOutcome::Candidate(cand) => {
                    PumpCompletionOutcome::Candidate(cand)
                }
                verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                    PumpCompletionOutcome::PendingSkeletons(list)
                }
                verify::completion_stage::RuleOutcome::None => {
                    PumpCompletionOutcome::InfeasibleOrSkipped
                }
            },
        );
    }

    let skel_hash = verify::check::hash_int_columns(ctx.km, vals);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ctx.km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    if state.tried.contains(&skel_hash) {
        return Ok(PumpCompletionOutcome::InfeasibleOrSkipped);
    }
    if clock.is_frame_expired() {
        return Ok(PumpCompletionOutcome::NotTried);
    }

    let skel_sub = pump_completion_cap_sub(
        ctx.km.total_nnz(),
        ctx.lp_policy.node_work_cap.sub_ticks(),
        ctx.lp_cost_hint_sub_ticks,
    );

    let mut comp_frame = clock.push_frame_sub_ticks(skel_sub);
    let res = verify::complete_and_verify_outcome(
        ctx.km,
        vals,
        ctx.lp_policy,
        verify::completion_stage::CompletionTarget {
            defer_completion: false,
            work_cap_override_sub_ticks: Some(skel_sub),
            ..ctx.comp_target
        },
        ctx.cancel,
        comp_frame.clock_mut(),
    );
    let cut_off = comp_frame.is_expired() || clock::CancelToken::any_cancelled(ctx.cancel);
    let _ = comp_frame.finish();

    Ok(match res? {
        verify::CompletionOutcome::Candidate(cand) => PumpCompletionOutcome::Candidate(cand),
        verify::CompletionOutcome::Infeasible if !cut_off => {
            state.tried.insert(skel_hash);
            PumpCompletionOutcome::InfeasibleOrSkipped
        }
        // Stopped before a verdict: the skeleton may still have a completion.
        verify::CompletionOutcome::Infeasible | verify::CompletionOutcome::Undecided => {
            PumpCompletionOutcome::NotTried
        }
    })
}

/// Replaces `cols` with the sorted columns of the rows that `inc` violates.
fn collect_violated_columns(
    km: &model::Model,
    inc: &row_eval::IncrementalRows,
    cols: &mut Vec<usize>,
    frame: &mut clock::ClockFrame<'_>,
) {
    cols.clear();
    let mut scan = adapter_budget::BatchedScan::new(16);
    for &row in inc.violated_linear_rows() {
        if frame.is_expired() {
            break;
        }
        let terms = km.linear_terms(row);
        scan.add(terms.len(), frame.clock_mut());
        cols.extend(terms.iter().map(|t| t.column.slot()));
    }
    for &ind_slot in inc.violated_indicator_rows() {
        if frame.is_expired() {
            break;
        }
        if let Some(ind) = km.indicators().get(ind_slot) {
            cols.push(ind.literal.slot());
        }
        let terms = km.indicator_terms(ind_slot);
        scan.add(terms.len().saturating_add(1), frame.clock_mut());
        cols.extend(terms.iter().map(|t| t.column.slot()));
    }
    for &card_slot in inc.violated_cardinality_rows() {
        if frame.is_expired() {
            break;
        }
        let ccols = km.cardinality_columns(card_slot);
        scan.add(ccols.len(), frame.clock_mut());
        cols.extend(ccols.iter().map(|c| c.slot()));
    }
    scan.flush(frame.clock_mut());
    cols.sort_unstable();
    cols.dedup();
}

/// An integer column with room to move, and the values worth trying for it.
struct StepColumn<'a> {
    col: usize,
    id: problem::column::Id,
    cbox: &'a trail::ColBox,
    cur: i64,
    cands: &'a mut Vec<i64>,
}

impl StepColumn<'_> {
    /// Adds `raw`, clamped into the box, unless it is the current value or already listed.
    fn push(&mut self, raw: i64) {
        let clamped = verify::clamp_i64_to_box(self.cbox.lower, self.cbox.upper, raw);
        if clamped != self.cur && !self.cands.contains(&clamped) {
            self.cands.push(clamped);
        }
    }

    /// Adds the ends of the interval that satisfies every row, the cheaper end first.
    fn push_interval(&mut self, (lo, hi): (i64, i64), obj_c: i64) {
        let preferred = match obj_c.cmp(&0) {
            Ordering::Greater => lo,
            Ordering::Less => hi,
            Ordering::Equal if self.cur < lo => lo,
            Ordering::Equal if self.cur > hi => hi,
            Ordering::Equal => self.cur,
        };
        for v in [preferred, lo, hi] {
            self.push(v);
        }
    }

    /// Adds the steps around the exact step that puts each row of the column on one of its sides.
    fn push_row_steps(
        &mut self,
        km: &model::Model,
        inc: &row_eval::IncrementalRows,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        for entry in km.col_linear_entries(self.id) {
            if frame.is_expired() {
                break;
            }
            frame.record(clock::CounterFamily::Scan, 1);
            let Some(act) = inc.linear_activity(entry.row_slot) else {
                continue;
            };
            let coeff = i128::from(entry.coeff);
            if coeff == 0 {
                continue;
            }
            let (r_lo, r_hi) = inc.linear_range(entry.row_slot);
            for rhs in [r_lo, r_hi].into_iter().flatten() {
                let Some(steps) = rhs
                    .checked_sub(act)
                    .and_then(|slack| steps_around(slack, coeff))
                else {
                    continue;
                };
                for delta in steps {
                    if let Ok(d_i64) = i64::try_from(delta) {
                        self.push(self.cur.saturating_add(d_i64));
                    }
                }
            }
        }
    }
}

/// Integer steps on both sides of `slack / coeff`.
fn steps_around(slack: i128, coeff: i128) -> Option<[i128; 2]> {
    let step_floor = slack.checked_div_euclid(coeff)?;
    let step_ceil = if slack.checked_rem_euclid(coeff)? == 0 {
        step_floor
    } else {
        let step_dir = if coeff > 0 { 1_i128 } else { -1_i128 };
        step_floor.checked_add(step_dir).unwrap_or(step_floor)
    };

    Some([step_floor, step_ceil])
}

/// Best single-column steps of one repair round, ties to the lowest column.
#[derive(Default)]
struct BestSteps {
    /// Violation decrease, objective decrease, column and value.
    improving: Option<(i128, i128, usize, i64)>,
    /// Objective decrease, column and value of a step that keeps the violation.
    sideways: Option<(i128, usize, i64)>,
}

impl BestSteps {
    fn offer_improving(&mut self, score: (i128, i128), col: usize, value: i64) {
        let take = self
            .improving
            .is_none_or(|(bv, bo, bc, _)| score > (bv, bo) || (score == (bv, bo) && col < bc));
        if take {
            self.improving = Some((score.0, score.1, col, value));
        }
    }

    fn offer_sideways(&mut self, gain: i128, col: usize, value: i64) {
        let take = self
            .sideways
            .is_none_or(|(bo, bc, _)| gain > bo || (gain == bo && col < bc));
        if take {
            self.sideways = Some((gain, col, value));
        }
    }

    /// The column to move, its next value, and whether the step is sideways.
    fn choose(self) -> Option<(usize, i64, bool)> {
        self.improving
            .map(|(_, _, col, value)| (col, value, false))
            .or_else(|| self.sideways.map(|(_, col, value)| (col, value, true)))
    }
}

/// The point under repair with what its steps are scored on.
struct RepairView<'a> {
    km: &'a model::Model,
    boxes: &'a [trail::ColBox],
    vals: &'a [i64],
    inc: &'a row_eval::IncrementalRows,
    obj_coeffs: &'a [i64],
}

impl RepairView<'_> {
    /// Scores every candidate step of `cols`. A column in `sideways_used` moves only to improve.
    fn best_steps(
        &self,
        cols: &[usize],
        sideways_used: &BTreeSet<usize>,
        cands: &mut Vec<i64>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> BestSteps {
        let mut best = BestSteps::default();
        for &col in cols {
            if frame.is_expired() {
                break;
            }
            let Some(spec) = self.km.columns().get(col) else {
                continue;
            };
            if spec.integrality != problem::column::Integrality::Integer {
                continue;
            }
            let Some(cbox) = self.boxes.get(col) else {
                continue;
            };
            let (blo, bhi) = verify::box_bounds_i64(cbox);
            if blo >= bhi {
                continue;
            }
            let cur = self.vals.get(col).copied().unwrap_or(0);
            frame.record(clock::CounterFamily::Polish, 1);
            cands.clear();
            let step = StepColumn {
                col,
                id: spec.id,
                cbox,
                cur,
                cands,
            };
            self.fill_steps(step, (blo, bhi), frame);

            let deg_work =
                u64::try_from(self.km.col_linear_entries(spec.id).len().div_ceil(4).max(1))
                    .unwrap_or(1);
            for &cand in cands.iter() {
                if frame.is_expired() {
                    break;
                }
                frame.record(clock::CounterFamily::Polish, deg_work);
                let dv = self
                    .inc
                    .delta_weighted_violation(self.km, col, cur, cand, &[]);
                let do_cost =
                    row_eval::IncrementalRows::delta_objective(self.obj_coeffs, col, cur, cand);
                if dv < 0 {
                    best.offer_improving((-dv, -do_cost), col, cand);
                } else if dv == 0 && !sideways_used.contains(&col) {
                    best.offer_sideways(-do_cost, col, cand);
                }
            }
        }

        best
    }

    /// Lists the values to try: the box ends, the neighbors, zero, then what the rows ask for.
    fn fill_steps(
        &self,
        mut step: StepColumn<'_>,
        (blo, bhi): (i64, i64),
        frame: &mut clock::ClockFrame<'_>,
    ) {
        let cur = step.cur;
        for raw in [blo, bhi, cur.saturating_sub(1), cur.saturating_add(1), 0] {
            step.push(raw);
        }
        if let Some(interval) = interval_sweep::feasible_linear_interval_for_col(
            self.km, step.col, cur, step.cbox, self.inc, frame,
        ) {
            let obj_c = self.obj_coeffs.get(step.col).copied().unwrap_or(0);
            step.push_interval(interval, obj_c);
        } else {
            step.push_row_steps(self.km, self.inc, frame);
        }
    }
}

/// Moves one column of a violated row at a time while that lowers the violation, or keeps it and
/// the column has not moved sideways before.
pub(super) fn quick_violated_local_repair(
    km: &model::Model,
    boxes: &[trail::ColBox],
    vals: &mut [i64],
    inc: &mut row_eval::IncrementalRows,
    obj_coeffs: &[i64],
    frame: &mut clock::ClockFrame<'_>,
) {
    let mut sideways_used: BTreeSet<usize> = BTreeSet::new();
    let mut cand_cols: Vec<usize> = Vec::new();
    let mut step_cands: Vec<i64> = Vec::new();

    while !frame.is_expired() && !inc.is_all_satisfied() {
        collect_violated_columns(km, inc, &mut cand_cols, frame);
        if cand_cols.is_empty() || frame.is_expired() {
            break;
        }
        let view = RepairView {
            km,
            boxes,
            vals,
            inc,
            obj_coeffs,
        };
        let best = view.best_steps(&cand_cols, &sideways_used, &mut step_cands, frame);
        if frame.is_expired() {
            break;
        }
        let Some((col, next_v, is_sideways)) = best.choose() else {
            break;
        };
        if is_sideways {
            let _ = sideways_used.insert(col);
        }
        let cur_v = vals.get(col).copied().unwrap_or(0);
        if let Some(slot_ref) = vals.get_mut(col) {
            *slot_ref = next_v;
        }
        inc.update_column(km, col, cur_v, next_v, vals, frame);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_core::{clock, problem};
    use milp_model::kernel::model;
    use milp_model::policy;

    use crate::verify;

    /// `x0 + x1 >= 1`, `z >= 2 x0`, `z <= ub`: `x0 = 1` completes exactly when `ub >= 2`.
    fn mixed_model(ub: i64) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        let w = b.add_continuous(0_i64, 10_i64).expect("w");
        let origin = |tag| problem::constraint::Origin::Model(problem::constraint::Tag::new(tag));
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            origin(0),
        )
        .expect("cover");
        b.add_linear(
            [(z, 1_i64), (w, 1_i64), (x0, -2_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            origin(1),
        )
        .expect("lb");
        b.add_linear(
            [(z, 1_i64), (w, 1_i64)],
            problem::scalar::LinearRange::le(ub),
            origin(2),
        )
        .expect("ub");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64), (w, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        model::Model::from_problem(&b.build().expect("prob")).expect("km")
    }

    fn complete(
        km: &model::Model,
        cap_sub_ticks: Option<u64>,
        cancel: Option<&clock::CancelToken>,
    ) -> (super::PumpCompletionOutcome, BTreeSet<u64>) {
        let mut lp_policy = policy::LpBridgePolicy::default();
        if let Some(cap) = cap_sub_ticks {
            lp_policy.node_work_cap = policy::DetBudget::from_sub_ticks(cap);
        }
        let ctx = super::PumpVerifyCtx {
            km,
            lp_policy: &lp_policy,
            comp_target: verify::completion_stage::CompletionTarget::new(
                crate::CandidateSource::FeasibilityPump,
                Some(crate::RuleFamily::FeasibilityPump),
                false,
                0,
            ),
            lp_cost_hint_sub_ticks: None,
            cancel,
        };
        let mut state = super::PumpCompletionState {
            tried: BTreeSet::new(),
            best_near: None,
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let out = super::try_complete_pump_point(&ctx, &[1, 0, 0, 0], &mut state, &mut clk)
            .expect("complete");
        (out, state.tried)
    }

    #[test]
    fn only_a_settled_infeasible_completion_blacklists_the_skeleton() {
        let feasible = mixed_model(10);
        let (out, tried) = complete(&feasible, None, None);
        assert!(matches!(out, super::PumpCompletionOutcome::Candidate(_)));
        assert!(tried.is_empty());

        // Cut off by its work cap: the skeleton does complete, so it must stay open.
        let (out, tried) = complete(&feasible, Some(1), None);
        assert!(matches!(out, super::PumpCompletionOutcome::NotTried));
        assert!(tried.is_empty());

        let cancel = clock::CancelToken::new();
        cancel.cancel();
        let (out, tried) = complete(&feasible, None, Some(&cancel));
        assert!(matches!(out, super::PumpCompletionOutcome::NotTried));
        assert!(tried.is_empty());

        let (out, tried) = complete(&mixed_model(1), None, None);
        assert!(matches!(
            out,
            super::PumpCompletionOutcome::InfeasibleOrSkipped
        ));
        assert_eq!(tried.len(), 1);
    }
}
