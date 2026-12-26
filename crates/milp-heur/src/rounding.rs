//! Lock-, activity-, and propagation-guided LP and trivial pre-LP rounding
//! heuristics.
//!
//! Covers fast nearest/lock/objective rounding with domain propagation along
//! fractional integer coordinates, falling back to coordinate interval sweep
//! repair and continuous exact LP completion before accepting any candidate.

mod mode_loop;

use std::sync::Arc;

use milp_core::{clock, problem, space, util};
use milp_model::kernel::{model, structure, trail};
use milp_model::policy;

use crate as heur;
use crate::verify::completion_stage::{
    CompletionTarget, Findings, RuleOutcome, prepare_completion_context, setup, skeleton,
};
use crate::{adapter_budget, interval_sweep, verify};

/// Number of deterministic rounding polarity strategies explored when budget holds.
pub const ROUNDING_MODES: usize = 3;

pub(crate) struct RoundingSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) stage: heur::ExecutionStage,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

impl<'a> RoundingSuiteOpts<'a> {
    const fn base_request(
        &self,
        km: &'a model::Model,
        st: &'a structure::Structure,
        init_prop_cap: u64,
    ) -> setup::BaseRequest<'a> {
        setup::BaseRequest {
            km,
            st,
            shared_model: self.shared_model,
            root_prop: self.root_prop,
            local_boxes: self.local_boxes,
            active_slot: self.active_slot,
            built_trail: None,
            first_run: setup::FirstRun::CappedKeepPropagator(init_prop_cap),
        }
    }

    fn target(&self) -> CompletionTarget {
        let source = if self.stage == heur::ExecutionStage::PreLp {
            heur::CandidateSource::PreLpTrivial
        } else {
            heur::CandidateSource::Rounding
        };

        CompletionTarget::new(
            source,
            Some(heur::RuleFamily::Rounding),
            self.defer_completion,
            self.active_slot,
        )
    }

    fn frame_budget(
        &self,
        km: &model::Model,
        lp_policy: &policy::LpBridgePolicy,
        clock: &clock::DetClock,
    ) -> adapter_budget::FrameBudget {
        adapter_budget::FrameBudget {
            start_sub_ticks: clock.spent_sub_ticks(),
            total_sub_ticks: self.frame_budget_sub_ticks,
            split: adapter_budget::split_inline_frame_budget(
                km,
                lp_policy,
                self.frame_budget_sub_ticks,
                self.defer_completion,
            ),
        }
    }
}

/// Orders integer columns least-fractional first with stronger lock-imbalance tie-break.
fn fractional_order(
    km: &model::Model,
    st: &structure::Structure,
    relaxed: &[f64],
    clock: &mut clock::DetClock,
) -> Vec<(u64, usize)> {
    let mut order: Vec<(u64, usize)> = km
        .columns()
        .iter()
        .enumerate()
        .filter(|(_, s)| s.integrality == problem::column::Integrality::Integer)
        .map(|(col, spec)| {
            let rx = relaxed.get(col).copied().unwrap_or(0.0);
            let frac = if rx.is_finite() {
                (rx - rx.round()).abs()
            } else {
                0.5
            };
            let frac_q =
                ((frac.clamp(0.0, 1.0) * 1_000_000.0).round() as u64).min(u64::from(u32::MAX));
            let locks = st.locks.get(spec.id);
            let lock_diff = locks.up.abs_diff(locks.down);
            let key = (frac_q << 32) | u64::from(u32::MAX - lock_diff);
            (key, col)
        })
        .collect();
    order.sort_unstable();
    // One op per column filtered and keyed, plus `len * ceil(log2 len)` sort comparisons.
    let order_len = util::sat_u64(order.len());
    clock.record(
        clock::CounterFamily::Scan,
        util::sat_u64(km.num_cols()).saturating_add(
            order_len.saturating_mul(u64::from(usize::BITS - order.len().leading_zeros())),
        ),
    );

    order
}

/// Work caps of one rounding run, scaled to the model and the search share of its frame.
struct RoundingCaps {
    /// First propagation of the root boxes.
    init_prop: u64,
    /// Propagation of all modes together.
    mode_prop: u64,
    /// Interval sweep of one mode, so that it cannot exhaust the rounding budget and block LP
    /// completion or subsequent rounding strategies.
    sweep: u64,
}

impl RoundingCaps {
    fn new(
        km: &model::Model,
        lp_policy: &policy::LpBridgePolicy,
        search_budget: Option<u64>,
    ) -> Self {
        let work_cap = |work_units: u64, min_work_units: u64, policy_div: u64, frame_div: u64| {
            let policy_cap = (lp_policy.node_work_cap.sub_ticks() / policy_div).max(1);
            let frame_cap = search_budget.map_or(policy_cap, |b| (b / frame_div).max(1));
            clock::DetClock::work_units_to_sub_ticks(work_units)
                .max(clock::DetClock::work_units_to_sub_ticks(min_work_units))
                .min(policy_cap)
                .min(frame_cap)
                .max(1)
        };
        let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
        let policy_prop_cap = (lp_policy.node_work_cap.sub_ticks() / 3).max(1);
        Self {
            init_prop: work_cap(nnz.saturating_mul(4), 128, 8, 4),
            mode_prop: mode_loop::rounding_prop_budget_sub_ticks(
                km.num_cols(),
                km.total_nnz(),
                search_budget,
                lp_policy.node_work_cap.sub_ticks(),
            )
            .min(policy_prop_cap),
            sweep: work_cap(nnz.saturating_mul(2), 512, 6, 3),
        }
    }
}

/// Repairs `vals` inside `boxes` by a coordinate interval sweep of at most `cap_sub_ticks`.
/// Returns `true` when every row holds, with continuous columns widened to their boxes.
fn sweep_rounded_point(
    ctx: &mode_loop::RoundingModeCtx<'_>,
    boxes: &[trail::ColBox],
    vals: &mut [i64],
    cap_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> bool {
    let mut frame = clock.push_frame_sub_ticks(cap_sub_ticks);
    interval_sweep::sweep_widened(ctx.km, boxes, vals, ctx.obj_coeffs, 2, &mut frame)
        .is_some_and(|inc| inc.is_all_satisfied())
}

pub(crate) fn run_rounding_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: RoundingSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<RuleOutcome, heur::HeurError> {
    let budget = opts.frame_budget(km, lp_policy, clock);
    let target = opts.target();
    let Some(Some(ready)) =
        prepare_completion_context(km, st_opt, target, cancel, clock).into_partial()
    else {
        return Ok(RuleOutcome::None);
    };
    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let relaxed = verify::relaxation_values(km, relaxation);
    // Dense objective vector plus one relaxation lookup per column.
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot)
            .saturating_add(util::sat_u64(ready.ncols)),
    );
    let mut found = Findings::default();

    // Fast path: check already-integral LP relaxation directly before model propagation.
    if relaxation.is_some() {
        let outcome = mode_loop::try_direct_integral_lp(
            km,
            &relaxed,
            opts.local_boxes,
            lp_policy,
            target,
            cancel,
            clock,
        )?;
        found.record(outcome, clock);
    }

    let search_budget = budget
        .split
        .map(|(search_cap, _)| search_cap)
        .or(opts.frame_budget_sub_ticks);
    let caps = RoundingCaps::new(km, lp_policy, search_budget);
    let setup::BaseState::Ready(mut base) =
        setup::base_propagation(opts.base_request(km, &ready.st, caps.init_prop), clock)?
    else {
        return Ok(found.into_outcome());
    };
    let order = fractional_order(km, &ready.st, &relaxed, clock);
    let mut run = mode_loop::RoundingModeCtx {
        km,
        st: &ready.st,
        level_id: ready.level_id,
        relaxed: &relaxed,
        obj_coeffs: &obj_coeffs,
        order: &order,
        mode: 0,
        prop_budget_sub_ticks: caps.mode_prop,
        initial_prop_ok: base.settled,
    };
    let root_prop_mark = base.prop.mark();
    let mut vals = vec![0_i64; ready.ncols];

    for mode in 0..ROUNDING_MODES {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let search_rem = budget.search_left(clock);
        if search_rem == Some(0) {
            break;
        }
        run.mode = mode;
        run.initial_prop_ok = base.settled && run.prop_budget_sub_ticks > 0;
        base.prop.rollback_to(root_prop_mark);
        base.prop.record_pending_work(clock);
        vals.fill(0);
        // Trail copy plus the dense value vector fill.
        clock.record(
            clock::CounterFamily::Scan,
            setup::trail_clone_ops(&base.trail).saturating_add(util::sat_u64(ready.ncols)),
        );

        let mut frame = clock.push_frame_sub_ticks(search_rem.unwrap_or(u64::MAX / 4));
        let rounded = round_and_sweep(
            &mut run,
            &mut base,
            &mut vals,
            caps.sweep,
            cancel,
            frame.clock_mut(),
        )?;
        let mode_expired = frame.is_expired();
        drop(frame);

        if let Some(all_satisfied) = rounded
            && can_emit(
                km,
                &vals,
                all_satisfied,
                opts.defer_completion,
                cancel,
                clock,
            )
        {
            let outcome =
                skeleton::complete_or_defer_i64(km, &vals, lp_policy, target, cancel, clock)?;
            found.record(outcome, clock);
        }
        if mode_expired || clock.is_frame_expired() {
            break;
        }
    }

    Ok(found.into_outcome())
}

/// Rounds every column in the current mode and repairs the point. Returns whether all its rows
/// hold, or `None` when rounding did not finish.
fn round_and_sweep(
    run: &mut mode_loop::RoundingModeCtx<'_>,
    base: &mut setup::Base,
    vals: &mut [i64],
    sweep_cap: u64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<bool>, heur::HeurError> {
    let mut trail = base.trail.clone();
    let started = clock.spent_sub_ticks();
    let rounded =
        mode_loop::round_mode_columns(run, &mut trail, &mut base.prop, vals, cancel, clock)?;
    run.prop_budget_sub_ticks = run
        .prop_budget_sub_ticks
        .saturating_sub(clock.spent_sub_ticks().saturating_sub(started));

    Ok(rounded.then(|| sweep_rounded_point(run, trail.boxes(), vals, sweep_cap, clock)))
}

/// Whether a rounded point is worth certifying or completing: its rows hold, or on a mixed model
/// at least the pure-integer ones do. No inline LP completion starts on a spent frame.
fn can_emit(
    km: &model::Model,
    vals: &[i64],
    all_satisfied: bool,
    defer_completion: bool,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let mixed = verify::has_continuous_columns(km);
    if mixed && !defer_completion && clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(cancel)
    {
        return false;
    }

    all_satisfied || (mixed && verify::pure_integer_rows_satisfied(km, vals, clock))
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space, util};
    use milp_exact::number;
    use milp_model::kernel::model;
    use milp_model::policy;

    use crate as heur;

    fn run_rounding(
        km: &model::Model,
        st_opt: Option<&milp_model::kernel::structure::Structure>,
        relaxation: Option<&space::Relaxed>,
        lp_policy: &policy::LpBridgePolicy,
        stage: heur::ExecutionStage,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
        let opts = super::RoundingSuiteOpts {
            shared_model: None,
            root_prop: None,
            stage,
            local_boxes: None,
            frame_budget_sub_ticks: None,
            defer_completion: false,
            active_slot: 0,
        };
        match super::run_rounding_in_suite(km, st_opt, relaxation, lp_policy, opts, cancel, clock)?
        {
            crate::verify::completion_stage::RuleOutcome::Candidate(c) => Ok(Some(c)),
            crate::verify::completion_stage::RuleOutcome::PendingSkeletons(_)
            | crate::verify::completion_stage::RuleOutcome::None => Ok(None),
        }
    }

    #[test]
    fn rounding_recovers_feasible_knapsack_from_fractional_lp() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (x2, 4_i64)],
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 4_i64), (x1, 5_i64), (x2, 6_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let rel = space::Relaxed::new(vec![0.4, 0.7, 0.55]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = run_rounding(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Root,
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn rounding_advances_past_mode_zero_to_find_feasible_solution() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("both");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, -1_i64), (x1, -1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        // Both values below 0.5 cause nearest rounding in mode 0 to yield (0, 0), so mode 1/2
        // directional lock/objective rounding + repair must still recover (1, 1).
        let rel = space::Relaxed::new(vec![0.49, 0.49]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = run_rounding(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Root,
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn rounding_completes_column_loop_on_prop_budget_expired_for_epigraph_model() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let big_cap = wu(2_000_000);
        assert_eq!(
            super::mode_loop::rounding_prop_budget_sub_ticks(10, 20, Some(big_cap), big_cap),
            wu(4_096)
        );
        assert_eq!(
            super::mode_loop::rounding_prop_budget_sub_ticks(1_000, 2_000, Some(big_cap), big_cap),
            wu(16_000)
        );
        assert_eq!(
            super::mode_loop::rounding_prop_budget_sub_ticks(
                10_000,
                200_000,
                Some(big_cap),
                big_cap
            ),
            wu(200_000)
        );
        assert_eq!(
            super::mode_loop::rounding_prop_budget_sub_ticks(
                10_000,
                500_000,
                Some(big_cap),
                big_cap
            ),
            wu(500_000)
        );
        assert_eq!(
            super::mode_loop::rounding_prop_budget_sub_ticks(
                10_000,
                500_000,
                Some(wu(40_000)),
                big_cap
            ),
            wu(10_000)
        );

        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let z = b.add_continuous(0_i64, 100_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 3_i64), (x1, 4_i64), (x2, 5_i64), (z, -1_i64)],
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
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        let km_arc = std::sync::Arc::new(km.clone());
        let mut prop = milp_model::kernel::propagation::Propagation::new(km_arc);
        let mut cur_trail = milp_model::kernel::trail::Trail::from_model(&km);
        let relaxed = [0.8_f64, 0.9_f64, 0.1_f64, 0.0_f64];
        let obj_coeffs = [0_i64, 0_i64, 0_i64, 1_i64];
        let order = [(0_u64, 0_usize), (1, 1), (2, 2)];
        let mut vals = vec![0_i64; 4];

        // Force BudgetExpired on the first propagated column (prop_budget_sub_ticks = 1),
        // and verify the column loop STILL assigns all remaining columns to their primary
        // rounded values (x0=1, x1=1, x2=0) and completes the epigraph continuous variable.
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let ctx = super::mode_loop::RoundingModeCtx {
            km: &km,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            relaxed: &relaxed,
            obj_coeffs: &obj_coeffs,
            order: &order,
            mode: 0,
            prop_budget_sub_ticks: 1,
            initial_prop_ok: true,
        };
        let completed = super::mode_loop::round_mode_columns(
            &ctx,
            &mut cur_trail,
            &mut prop,
            &mut vals,
            None,
            frame.clock_mut(),
        )
        .expect("round_mode_columns ok");
        assert!(completed);
        assert_eq!(vals.get(0..3), Some(&[1_i64, 1_i64, 0_i64][..]));

        let cand = crate::verify::complete_and_verify_i64(
            &km,
            &vals,
            &policy::LpBridgePolicy::default(),
            heur::CandidateSource::Rounding,
            Some(heur::RuleFamily::Rounding),
            None,
            frame.clock_mut(),
        )
        .expect("verify ok");
        let _ = frame.finish();
        assert!(cand.is_some());
    }

    #[test]
    fn tree_rounding_reserves_budget_for_continuous_lp_completion_inside_tight_frame() {
        let mut b = problem::builder::Builder::new();
        let mut xs = Vec::new();
        for _ in 0..32 {
            xs.push(b.add_binary().expect("x"));
        }
        let z = b.add_continuous(0_i64, 1_000_i64).expect("z");
        let cover_terms: Vec<(problem::column::Id, i64)> = xs.iter().map(|&x| (x, 1_i64)).collect();
        b.add_linear(
            cover_terms,
            problem::scalar::LinearRange::ge(8_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        let mut epi_terms: Vec<(problem::column::Id, i64)> =
            xs.iter().map(|&x| (x, 2_i64)).collect();
        epi_terms.push((z, -1_i64));
        b.add_linear(
            epi_terms,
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
        let mut rel_vals = vec![0.45_f64; 32];
        rel_vals.push(0.0);
        let rel = space::Relaxed::new(rel_vals);

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        // Tight 12-tick Tree-stage frame (`first_call_min_surplus`): rounding must stop
        // propagation early and still complete the epigraph continuous column.
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(12));
        let cand = run_rounding(
            &km,
            Some(&st),
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Tree,
            None,
            frame.clock_mut(),
        )
        .expect("ok")
        .expect("recovered candidate inside 12-tick tree frame");
        let _ = frame.finish();
        assert!(cand.objective >= number::Rational::from(16_i64));
    }

    #[test]
    fn rounding_mode_zero_respects_locks_and_emits_deferred_skeleton() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 1_i64), (z, -1_i64)],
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
        let cbox = milp_model::kernel::trail::ColBox {
            lower: milp_core::domain::Endpoint::Finite(0),
            upper: milp_core::domain::Endpoint::Finite(1),
            integrality: problem::column::Integrality::Integer,
        };
        // Only down-locked (`down=1, up=0`): mode 0 must round up to 1 even at 0.3.
        let picked = super::mode_loop::pick_rounding_target(
            &cbox,
            0.3,
            1,
            milp_model::kernel::structure::LockCounts { down: 1, up: 0 },
            0,
        );
        assert_eq!(picked, 1);

        let rel = space::Relaxed::new(vec![0.4, 0.4, 0.4]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let budget = clock::DetClock::work_units_to_sub_ticks(8_192);
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let out = super::run_rounding_in_suite(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            super::RoundingSuiteOpts {
                shared_model: None,
                root_prop: None,
                stage: heur::ExecutionStage::Root,
                local_boxes: None,
                frame_budget_sub_ticks: Some(budget),
                defer_completion: true,
                active_slot: 0,
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::verify::completion_stage::RuleOutcome::PendingSkeletons(_)
        ));
    }

    #[test]
    fn rounding_conflict_falls_back_to_opposite_fractional_neighbor() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 10).expect("x");
        let y = b.add_integer(0, 10).expect("y");
        // x + y >= 10 with y <= 5 forces x >= 5; rounding x=4.3 -> 4 conflicts and must
        // fall back to ceil(4.3) = 5 rather than collapsing to lo = 0.
        b.add_linear(
            [(x, 1_i64), (y, 1_i64)],
            problem::scalar::LinearRange::ge(10_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("ge10");
        b.add_linear(
            [(y, 1_i64)],
            problem::scalar::LinearRange::le(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("y_le5");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64), (y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let rel = space::Relaxed::new(vec![4.3, 4.9]);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let cand = run_rounding(
            &km,
            None,
            Some(&rel),
            &policy::LpBridgePolicy::default(),
            heur::ExecutionStage::Root,
            None,
            frame.clock_mut(),
        )
        .expect("ok")
        .expect("rounding must recover x=5, y=5");
        let _ = frame.finish();
        assert_eq!(
            cand.values.first().cloned(),
            Some(number::Rational::from(5_i64))
        );
        assert_eq!(
            cand.values.get(1).cloned(),
            Some(number::Rational::from(5_i64))
        );
    }

    #[test]
    fn round_mode_columns_flushes_pending_rollback_work_on_conflict() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_binary().expect("z");
        let u = b.add_binary().expect("u");
        let v = b.add_binary().expect("v");
        // x = 0 forces y = 1, z = 1 (violates y + z <= 1).
        b.add_linear(
            [(x, 1_i64), (y, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("xy");
        b.add_linear(
            [(x, 1_i64), (z, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("xz");
        b.add_linear(
            [(y, 1_i64), (z, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("yz");
        // x = 1 forces u = 0, v = 0 (violates u + v >= 1).
        b.add_linear(
            [(x, 1_i64), (u, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
        )
        .expect("xu");
        b.add_linear(
            [(x, 1_i64), (v, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(4)),
        )
        .expect("xv");
        b.add_linear(
            [(u, 1_i64), (v, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(5)),
        )
        .expect("uv");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        let mut prop =
            milp_model::kernel::propagation::Propagation::new(std::sync::Arc::new(km.clone()));
        let mut cur_trail = milp_model::kernel::trail::Trail::from_model(&km);
        let _ = prop.propagate(
            &mut cur_trail,
            &st,
            problem::objective::LevelId::new(0),
            None,
            &mut clk,
        );
        for col in [x, y, z, u, v] {
            let cbox = cur_trail.box_of(col).expect("box");
            assert_eq!(cbox.lower, milp_core::domain::Endpoint::Finite(0));
            assert_eq!(cbox.upper, milp_core::domain::Endpoint::Finite(1));
        }
        let relaxed = [0.2_f64, 0.5_f64, 0.5_f64, 0.5_f64, 0.5_f64];
        let obj_coeffs = [1_i64, 0_i64, 0_i64, 0_i64, 0_i64];
        let order = [(0_u64, 0_usize)];
        let mut vals = vec![0_i64; 5];

        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000));
        let prop_before = frame
            .clock_mut()
            .family_count(clock::CounterFamily::Propagation);
        let ctx = super::mode_loop::RoundingModeCtx {
            km: &km,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            relaxed: &relaxed,
            obj_coeffs: &obj_coeffs,
            order: &order,
            mode: 0,
            prop_budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(100_000),
            initial_prop_ok: true,
        };
        let completed = super::mode_loop::round_mode_columns(
            &ctx,
            &mut cur_trail,
            &mut prop,
            &mut vals,
            None,
            frame.clock_mut(),
        )
        .expect("round_mode_columns ok");
        assert!(completed);

        let prop_after = frame
            .clock_mut()
            .family_count(clock::CounterFamily::Propagation);
        assert!(
            prop_after > prop_before,
            "expected propagation conflict trials to run (before={prop_before}, after={prop_after})"
        );
        for col in [x, y, z, u, v] {
            let cbox = cur_trail.box_of(col).expect("rolled back box");
            assert_eq!(cbox.lower, milp_core::domain::Endpoint::Finite(0));
            assert_eq!(cbox.upper, milp_core::domain::Endpoint::Finite(1));
        }
        let scan_after = frame.clock_mut().family_count(clock::CounterFamily::Scan);
        prop.record_pending_work(frame.clock_mut());
        assert_eq!(
            frame
                .clock_mut()
                .family_count(clock::CounterFamily::Propagation),
            prop_after,
            "conflict rollback must not leave uncharged propagation ops pending"
        );
        assert_eq!(
            frame.clock_mut().family_count(clock::CounterFamily::Scan),
            scan_after,
            "conflict rollback must not leave uncharged scan ops pending"
        );
        let _ = frame.finish();
    }

    #[test]
    fn rounding_flushes_sync_root_boxes_idle_after_initial_budget_expired() {
        let mut b = problem::builder::Builder::new();
        let n = 16_usize;
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        let mut tag = 0_u32;
        let mut mk = || {
            let out = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag));
            tag = tag.saturating_add(1);
            out
        };
        if let Some(&first) = xs.first() {
            b.add_linear(
                [(first, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                mk(),
            )
            .expect("seed");
        }
        for pair in xs.windows(2) {
            if let [a, c] = *pair {
                b.add_linear(
                    [(a, -1_i64), (c, 1_i64)],
                    problem::scalar::LinearRange::ge(0_i64),
                    mk(),
                )
                .expect("chain");
            }
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let km_arc = std::sync::Arc::new(km.clone());
        let mut setup_clk = clock::DetClock::new(
            clock::WorkerId::new(0),
            clock::FamilyWeights::unit_sub_ticks(),
        );
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);

        // Compute exact non-sync scan ops through order sorting before entering the mode loop.
        let ncols_u64 = util::sat_u64(km.num_cols());
        let obj_ops = crate::verify::objective_coeffs_ops(&km, 0).saturating_add(ncols_u64);
        let prop_setup_ops = milp_model::kernel::propagation::Propagation::setup_ops_for(&km);
        let trail_setup_ops = crate::verify::trail_setup_ops(&km, None);
        let order_len = util::sat_u64(km.num_cols());
        let order_sort_ops = ncols_u64.saturating_add(
            order_len.saturating_mul(u64::from(usize::BITS - km.num_cols().leading_zeros())),
        );
        let pre_sync_setup_scan = obj_ops
            .saturating_add(prop_setup_ops)
            .saturating_add(trail_setup_ops);
        let non_sync_scan = pre_sync_setup_scan
            .saturating_add(trail_setup_ops)
            .saturating_add(order_sort_ops);

        // Give enough frame budget to pass setup_fits_frame, expire initial prop.propagate,
        // and guarantee the outer clock frame is expired before mode 0 reaches line 230.
        let budget = pre_sync_setup_scan.saturating_add(4);
        let mut clk = clock::DetClock::new(
            clock::WorkerId::new(0),
            clock::FamilyWeights::unit_sub_ticks(),
        );
        let mut frame = clk.push_frame_sub_ticks(budget);
        let out = super::run_rounding_in_suite(
            &km,
            Some(&st),
            None,
            &policy::LpBridgePolicy::default(),
            super::RoundingSuiteOpts {
                shared_model: Some(&km_arc),
                root_prop: None,
                stage: heur::ExecutionStage::Root,
                local_boxes: None,
                frame_budget_sub_ticks: Some(budget),
                defer_completion: true,
                active_slot: 0,
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        assert!(frame.is_expired());
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::verify::completion_stage::RuleOutcome::None
        ));
        let scan_total = clk.family_count(clock::CounterFamily::Scan);
        let expected_min = non_sync_scan.saturating_add(ncols_u64);
        assert!(
            scan_total >= expected_min,
            "sync_root_boxes_idle scan ops were dropped before mode loop exit: scan_total={scan_total}, expected>={expected_min}"
        );
    }
}
