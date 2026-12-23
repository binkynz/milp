//! Eight-arm LP-guided diving heuristic with [`crate::scheduler::HeurScheduler`] arm scoring,
//! `SteeringOnly` relaxation solving, and backtrack propagation LP sync.
//!
//! Covers all eight canonical diving rules (`Fractional`, `Coefficient`,
//! `VectorLength`, `Linesearch`, `Guided`, `BasisRoom`, `Conflict`, `Pseudocost`),
//! keeping depth/pivot caps smooth with model dimension, fixing `BasisRoom`
//! headroom scoring, and feeding propagated implications into the incremental LP
//! relaxation along alternate backtrack branches.
//!
//! Follows Berthold (2006), *Primal Heuristics for Mixed Integer Programs*,
//! Diploma thesis, TU Berlin, and Hendel (2022), *Adaptive Large Neighborhood
//! Search for Mixed Integer Programming*, Mathematical Programming Computation.

use std::sync::Arc;

use milp_core::{clock, space};
use milp_model::kernel::{model, pseudocost, structure, trail};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use crate as heur;
use crate::verify;

/// Fewest LP re-solves a dive plans for; also the tree scheduler's smallest useful dive.
pub(crate) const MIN_USEFUL_LP_STEPS: usize = 4;

/// Steps a dive plans its fixing batches over: `dive_max_depth`, or `64` when unset.
#[must_use]
pub fn planning_depth(heur_policy: &policy::HeurPolicy) -> usize {
    heur_policy
        .dive_and_pump
        .dive_max_depth
        .map_or(64_usize, policy::PositiveCount::as_usize)
}

/// LP steps of the smallest useful dive: `MIN_USEFUL_LP_STEPS` bounded by [`planning_depth`].
#[must_use]
pub fn min_useful_lp_steps(heur_policy: &policy::HeurPolicy) -> u64 {
    u64::try_from(MIN_USEFUL_LP_STEPS.min(planning_depth(heur_policy).max(1))).unwrap_or(1)
}

/// Tuning parameters controlling [`run_dive`] frame budget and LP cost hints.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiveConfig {
    /// Optional local rule frame budget used to reserve continuous LP completion headroom.
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    /// Optional reference LP solve cost in sub-ticks for scaling dive LP budgets.
    pub(crate) lp_cost_hint_sub_ticks: Option<u64>,
}

impl DiveConfig {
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
}

/// Optional root LP reference and pseudocost snapshot passed to [`run_dive_with_hints`].
#[non_exhaustive]
#[derive(Clone, Copy, Default)]
pub struct DiveHints<'a> {
    /// Optional root LP relaxation coordinates used to orient `DiveArm::Linesearch`.
    pub root_point: Option<&'a [f64]>,
    /// Optional shared branching pseudocost view seeding initial dive pseudocosts.
    pub pseudocosts: Option<&'a dyn pseudocost::PseudocostView>,
}

impl std::fmt::Debug for DiveHints<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiveHints")
            .field("root_point", &self.root_point)
            .field("pseudocosts", &self.pseudocosts.is_some())
            .finish()
    }
}

impl<'a> DiveHints<'a> {
    /// Creates empty dive hints.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            root_point: None,
            pseudocosts: None,
        }
    }

    /// Attaches a root LP reference vector for `DiveArm::Linesearch`.
    #[must_use]
    pub const fn with_root_point(mut self, root_point: Option<&'a [f64]>) -> Self {
        self.root_point = root_point;
        self
    }

    /// Attaches a [`pseudocost::PseudocostView`] snapshot for initial dive pseudocosts.
    #[must_use]
    pub const fn with_pseudocosts(
        mut self,
        pseudocosts: Option<&'a dyn pseudocost::PseudocostView>,
    ) -> Self {
        self.pseudocosts = pseudocosts;
        self
    }
}

/// Bundled request parameters for [`run_dive`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct DiveRequest<'a> {
    /// Target diving arm rule (`Fractional`, ..., `Pseudocost`).
    pub arm: milp_model::kernel::dive::DiveArm,
    /// Optional root/node LP relaxation vector in working column order.
    pub relaxation: Option<&'a space::Relaxed>,
    /// Optional best incumbent coordinate vector for `Linesearch` and `Guided` arms.
    pub incumbent_f64: Option<&'a [f64]>,
    /// Heuristic suite policy governing depth and LP bound exactness.
    pub heur_policy: &'a policy::HeurPolicy,
    /// LP bridge policy controlling simplex tolerances and budgets.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Optional warm LP basis matching `km` to accelerate dive re-optimization.
    pub warm_basis: Option<&'a basis::BasisState>,
    /// Optional shared lowered LP model avoiding redundant simplex lowering.
    pub lowered: Option<&'a Arc<direct::LoweredModel>>,
    /// Backtrack and batch configuration.
    pub cfg: DiveConfig,
}

pub(crate) struct DiveSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) hints: DiveHints<'a>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

/// Runs a single LP-guided dive under `req.arm`, bounded smoothly by
/// `req.heur_policy.dive_and_pump` and `clock`'s active frame budget.
pub fn run_dive(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    run_dive_with_hints(km, st_opt, req, DiveHints::default(), cancel, clock)
}

/// Runs a single LP-guided dive under `req.arm` with optional `root_point` and
/// [`pseudocost::PseudocostView`] hints, bounded smoothly by `req.heur_policy` and
/// `clock`'s active frame budget.
pub fn run_dive_with_hints(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    hints: DiveHints<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = DiveSuiteOpts {
        shared_model: None,
        root_prop: None,
        hints,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
    };
    match run_dive_in_suite(km, st_opt, req, opts, cancel, clock)? {
        verify::completion_stage::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::completion_stage::RuleOutcome::PendingSkeletons(_)
        | verify::completion_stage::RuleOutcome::None => Ok(None),
    }
}

/// Runs a single LP-guided dive reusing a caller-owned `Arc<model::Model>` without
/// cloning the working model for propagation.
pub fn run_dive_shared(
    km: &Arc<model::Model>,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    hints: DiveHints<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = DiveSuiteOpts {
        shared_model: Some(km),
        root_prop: None,
        hints,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
    };
    match run_dive_in_suite(km, st_opt, req, opts, cancel, clock)? {
        verify::completion_stage::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::completion_stage::RuleOutcome::PendingSkeletons(_)
        | verify::completion_stage::RuleOutcome::None => Ok(None),
    }
}

pub(crate) fn run_dive_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    opts: DiveSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    run_dive_with_live_lp(km, st_opt, req, opts, None, cancel, clock)
}

pub(crate) fn run_dive_with_live_lp(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    opts: DiveSuiteOpts<'_>,
    live_lp: Option<&mut session::LpSession>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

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

    if km.num_cols() == 0 {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    if let Some(live) = live_lp {
        let live_mark = live.mark();
        let live_hold = live.hold();
        let res = session_loop::run_dive_with_session(
            km,
            st,
            req,
            opts,
            session_loop::DiveLpHandle {
                session: live,
                ownership: session_loop::DiveLpOwnership::Live,
            },
            cancel,
            clock,
        );
        let (undo_res, resume_res) = (live.undo(live_mark), live.resume(&live_hold));
        return res.and_then(|out| undo_res.and(resume_res).map(|()| out).map_err(Into::into));
    }

    let mut owned = match req.lowered {
        Some(lowered) => session::LpSession::from_lowered(Arc::clone(lowered), *req.lp_policy),
        None => session::LpSession::from_kernel_model(km, *req.lp_policy)?,
    };
    session_loop::run_dive_with_session(
        km,
        st,
        req,
        opts,
        session_loop::DiveLpHandle {
            session: &mut owned,
            ownership: session_loop::DiveLpOwnership::Owned,
        },
        cancel,
        clock,
    )
}

mod branch;
mod session_loop;
mod tail;

pub use self::branch::{DiveArmContext, DiveCandidateState, score_dive_arm};

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, util};
    use milp_exact::number;
    use milp_model::kernel::{model, pseudocost, structure, trail};
    use milp_model::policy;

    use super::branch;
    use super::tail;
    use crate as heur;
    use crate::dive_hints;

    #[test]
    fn all_eight_dive_arms_execute_cleanly_on_mixed_knapsack() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let cont = b.add_continuous(0_i64, 5_i64).expect("cont");

        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (x2, 4_i64), (cont, 1_i64)],
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("pack");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 3_i64), (x1, 4_i64), (x2, 5_i64), (cont, 10_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();

        let mut solved_any = false;
        for arm in milp_model::kernel::dive::DiveArm::ALL {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
            let res = super::run_dive(
                &km,
                None,
                super::DiveRequest {
                    arm,
                    relaxation: None,
                    incumbent_f64: None,
                    heur_policy: &heur_pol,
                    lp_policy: &lp_pol,
                    warm_basis: None,
                    lowered: None,
                    cfg: super::DiveConfig::default(),
                },
                None,
                frame.clock_mut(),
            )
            .expect("ok");
            let _ = frame.finish();
            if res.is_some() {
                solved_any = true;
            }
        }
        assert!(solved_any);
    }

    #[test]
    fn dive_hints_seed_pseudocosts_and_orient_linesearch_ray() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 5_i64), (x2, 9_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cur_trail = trail::Trail::from_model(&km);

        struct TestPseudocosts(
            std::collections::BTreeMap<problem::column::Id, pseudocost::PseudocostSnapshot>,
        );
        impl pseudocost::PseudocostView for TestPseudocosts {
            fn entry_snapshot(
                &self,
                col: problem::column::Id,
            ) -> Option<pseudocost::PseudocostSnapshot> {
                self.0.get(&col).copied()
            }
        }
        let mut pc_map = std::collections::BTreeMap::new();
        pc_map.insert(
            x0,
            pseudocost::PseudocostSnapshot::new(500_000, 2_000_000, 1, 1),
        );
        pc_map.insert(x1, pseudocost::PseudocostSnapshot::new(0, 4_000_000, 0, 1));
        let pc_table = TestPseudocosts(pc_map);

        let (up_pc, down_pc) = dive_hints::seed_dive_pseudocosts(&km, Some(&pc_table), &mut clk);
        assert!((up_pc.first().copied().unwrap_or(0.0) - 2.0).abs() <= 1e-9);
        assert!((down_pc.first().copied().unwrap_or(0.0) - 0.5).abs() <= 1e-9);
        assert!((up_pc.get(1).copied().unwrap_or(0.0) - 4.0).abs() <= 1e-9);
        // Unobserved x2 keeps unit prior.
        assert!((up_pc.get(2).copied().unwrap_or(0.0) - 1.0).abs() <= 1e-9);

        // Without incumbent or root_point, Linesearch falls back to fractionality (not constant 1.0).
        let primal = [0.4, 0.1, 0.3];
        let obj_coeffs = [1.0, 5.0, 9.0];
        let mut open = branch::open_integer_columns(&km, &cur_trail, &mut clk);
        let mut no_ray_choices = branch::collect_branch_candidates(
            &branch::BranchScoreInput {
                km: &km,
                st: &st,
                arm: milp_model::kernel::dive::DiveArm::Linesearch,
                cur_trail: &cur_trail,
                primal: &primal,
                root_point: None,
                incumbent: None,
                obj_coeffs: &obj_coeffs,
                up_pc: &up_pc,
                down_pc: &down_pc,
                has_seeded_pseudocosts: true,
            },
            &mut open,
            &mut clk,
        );
        branch::order_top_choices(&mut no_ray_choices, 1);
        assert_eq!(no_ray_choices.first().map(|c| c.col), Some(1));

        // With root_point moving x0 up (0.1 -> 0.8), x0 has smaller ray step than x2 (0.25 -> 0.3).
        let root_p = [0.1, 0.1, 0.25];
        let primal_ray = [0.8, 0.1, 0.3];
        let mut ray_choices = branch::collect_branch_candidates(
            &branch::BranchScoreInput {
                km: &km,
                st: &st,
                arm: milp_model::kernel::dive::DiveArm::Linesearch,
                cur_trail: &cur_trail,
                primal: &primal_ray,
                root_point: Some(&root_p),
                incumbent: None,
                obj_coeffs: &obj_coeffs,
                up_pc: &up_pc,
                down_pc: &down_pc,
                has_seeded_pseudocosts: true,
            },
            &mut open,
            &mut clk,
        );
        branch::order_top_choices(&mut ray_choices, 1);
        assert_eq!(
            ray_choices
                .first()
                .map(|c| (c.col, c.primary_side, c.primary_val)),
            Some((0, domain::Side::Lower, 1))
        );

        // Verify run_dive_with_hints solves cleanly with both hints attached.
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
        let res = super::run_dive_with_hints(
            &km,
            Some(&st),
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Linesearch,
                relaxation: None,
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            super::DiveHints::new()
                .with_root_point(Some(&root_p))
                .with_pseudocosts(Some(&pc_table)),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn dive_batch_scaling_solves_large_fractional_model_within_depth_cap() {
        let n = 160_usize;
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        for pair in vars.chunks_exact(2) {
            if let (Some(&x0), Some(&x1)) = (pair.first(), pair.get(1)) {
                b.add_linear(
                    [(x0, 1_i64), (x1, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("pair");
            }
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i % 3) + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.dive_and_pump.dive_max_depth = Some(policy::PositiveCount::const_new(16));
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let rel = milp_core::space::Relaxed::new(vec![0.5; n]);
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn dive_reserves_completion_budget_on_mixed_integer_model() {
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
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let budget = clock::DetClock::work_units_to_sub_ticks(32_768);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let rel = milp_core::space::Relaxed::new(vec![0.5, 0.5, 1.5]);
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default().with_frame_budget(Some(budget)),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            res.is_some(),
            "dive with frame budget reserve must complete continuous columns"
        );
    }

    #[test]
    fn dive_general_integer_tightens_one_bound_and_reaches_outside_floor_ceil() {
        // x in [0, 10] integer, y in [0, 10] continuous.
        // Constraints: x + y >= 6, y <= 4, x <= 2 -> only feasible integer is x = 2, y = 4?
        // Better: make LP relaxation sit at x = 5.4 while x must be <= 2:
        // x + 2*y >= 10, x - 3*y <= -6 -> at LP: x = 18/5 = 3.6, y = 3.2; if obj min -x + 10*y:
        // Let's construct directly with relaxation seed [5.4, 1.0] where x in [0, 10],
        // 2*x + z <= 10 (z >= 0) -> x <= 5; and 3*x + z >= 12 -> wait: x=2, z=6 => 2*2+6=10, 3*2+6=12.
        // Force x <= 2 via: x <= 2 + 10*b, b in {0,1}, and b == 0 forced by b <= 0? Too trivial.
        // Force via LP relaxation seed x = 5.4 with row x + 2*z >= 10 and x - z <= 0 and z <= 2:
        // x <= z <= 2, x + 2z >= 10 infeasible. Use x + 2*z >= 6, x <= z, z <= 2 -> x=2, z=2.
        // With LP seed [5.4, 2.0] and relaxation: Some(&rel), Dive's first step from cur_primal=[5.4, 2.0]
        // rounds down: Upper = 5 (NOT Lower = 5, Upper = 5!), solves LP -> x = 2.0, z = 2.0!
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 10).expect("x");
        let z = b.add_continuous(0, 2).expect("z");
        b.add_linear(
            [(x, 1_i64), (z, 2_i64)],
            problem::scalar::LinearRange::ge(6_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("ge");
        b.add_linear(
            [(x, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("le");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, -1_i64), (z, 10_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
        let rel = milp_core::space::Relaxed::new(vec![5.4, 2.0]);
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok")
        .expect("must find x=2 outside [5, 6]");
        let _ = frame.finish();
        assert_eq!(res.values.first(), Some(&number::Rational::from(2_i64)));
    }

    #[test]
    fn dive_cutoff_from_incumbent_prunes_non_improving_dive() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 3_i64), (x1, 5_i64)],
            10_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        // Optimal linear part is 3 (at [1, 0], total obj = 13 with offset 10).
        // Cutoff is in simplex linear units (without offset): 3 - 1 = 2.
        let inc = [1.0, 0.0];
        let mut cutoff_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        assert_eq!(
            branch::cutoff_from_incumbent(&km, 0, &inc, &mut cutoff_clk),
            Some(2)
        );

        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(500_000));
        // With incumbent [1.0, 0.0], root LP >= 3 > cutoff 2, so LP solve cuts off immediately.
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                relaxation: None,
                incumbent_f64: Some(&inc),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_none());
    }

    #[test]
    fn dive_cutoff_preserves_lex_ties_and_handles_continuous_objectives() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let cont = b.add_continuous(0_i64, 10_i64).expect("cont");
        b.add_linear(
            [(x0, 1_i64), (cont, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 4_i64), (cont, 2_i64)],
            5_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj1");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        // Level 0 has Position::First and a continuous variable: ties are preserved, and
        // `Model::from_problem` normalizes (4, 2) by GCD 2 to (2, 1), so at [0.0, 2.25]
        // the simplex objective is 2*0 + 1*2.25 = 2.25 and rounds up to ceil(2.25) = 3.
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        assert_eq!(
            branch::cutoff_from_incumbent(&km, 0, &[0.0, 2.25], &mut clk),
            Some(3)
        );
        assert_eq!(
            branch::cutoff_from_incumbent(&km, 0, &[0.0], &mut clk),
            None
        );
    }

    #[test]
    fn conflict_arm_rounds_half_up() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("bin");
        b.add_linear(
            [(x, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cur_trail = trail::Trail::from_model(&km);

        for (value, side) in [
            (0.25, domain::Side::Upper),
            (0.5, domain::Side::Lower),
            (0.75, domain::Side::Lower),
        ] {
            let choices = branch::collect_branch_candidates(
                &branch::BranchScoreInput {
                    km: &km,
                    st: &st,
                    arm: milp_model::kernel::dive::DiveArm::Conflict,
                    cur_trail: &cur_trail,
                    primal: &[value],
                    root_point: None,
                    incumbent: None,
                    obj_coeffs: &[0.0],
                    up_pc: &[1.0],
                    down_pc: &[1.0],
                    has_seeded_pseudocosts: false,
                },
                &mut vec![0],
                &mut clk,
            );
            let sides: Vec<_> = choices.iter().map(|c| c.primary_side).collect();
            assert_eq!(sides, [side], "x = {value}");
        }
    }

    #[test]
    fn collect_branch_candidates_charges_scan_per_column_and_candidate_instead_of_polish() {
        let n = 64_usize;
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(8_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cur_trail = trail::Trail::from_model(&km);
        let primal = vec![0.5; n];
        let obj_coeffs = vec![1.0; n];
        let up_pc = vec![1.0; n];
        let down_pc = vec![1.0; n];

        let mut open = branch::open_integer_columns(&km, &cur_trail, &mut clk);
        let before_polish = clk.family_count(clock::CounterFamily::Polish);
        let before_scan = clk.family_count(clock::CounterFamily::Scan);
        let choices = branch::collect_branch_candidates(
            &branch::BranchScoreInput {
                km: &km,
                st: &st,
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                cur_trail: &cur_trail,
                primal: &primal,
                root_point: None,
                incumbent: Some(&primal),
                obj_coeffs: &obj_coeffs,
                up_pc: &up_pc,
                down_pc: &down_pc,
                has_seeded_pseudocosts: false,
            },
            &mut open,
            &mut clk,
        );
        assert_eq!(choices.len(), n);
        assert_eq!(
            clk.family_count(clock::CounterFamily::Polish),
            before_polish
        );
        assert_eq!(
            clk.family_count(clock::CounterFamily::Scan) - before_scan,
            util::sat_u64(n.saturating_add(choices.len()))
        );
    }

    #[test]
    fn collect_branch_candidates_charges_only_columns_still_open_across_scaling_ladder() {
        for n in [16_usize, 64, 256] {
            let mut b = problem::builder::Builder::new();
            let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
            b.add_linear(
                vars.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("cov");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            let mut cur_trail = trail::Trail::from_model(&km);
            let primal = vec![0.5; n];
            let ones = vec![1.0; n];
            let mut open = branch::open_integer_columns(&km, &cur_trail, &mut clk);
            assert_eq!(open.len(), n);

            // Fix the first three quarters, as a dive committing decisions would.
            let fixed = n / 4 * 3;
            for spec in km.columns().iter().take(fixed) {
                let outcome = cur_trail.push_decision(trail::Literal {
                    column: spec.id,
                    side: domain::Side::Upper,
                    value: 0,
                });
                assert_eq!(outcome, Ok(trail::TightenOutcome::Tightened));
            }
            let inp = branch::BranchScoreInput {
                km: &km,
                st: &st,
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                cur_trail: &cur_trail,
                primal: &primal,
                root_point: None,
                incumbent: None,
                obj_coeffs: &ones,
                up_pc: &ones,
                down_pc: &ones,
                has_seeded_pseudocosts: false,
            };
            let scan = |c: &clock::DetClock| c.family_count(clock::CounterFamily::Scan);

            // The first step after the fixes still inspects the stale list once and compacts it.
            let before = scan(&clk);
            let first = branch::collect_branch_candidates(&inp, &mut open, &mut clk);
            assert_eq!(first.len(), n - fixed);
            assert_eq!(open.len(), n - fixed);
            let n_u64 = util::sat_u64(n);
            let open_u64 = util::sat_u64(n - fixed);
            assert_eq!(scan(&clk) - before, n_u64 + open_u64);

            // Later steps pay for the open columns only, never the full column count.
            let before = scan(&clk);
            let second = branch::collect_branch_candidates(&inp, &mut open, &mut clk);
            assert_eq!(second.len(), n - fixed);
            assert_eq!(scan(&clk) - before, 2 * open_u64);
        }
    }

    #[test]
    fn dive_batches_fractional_fixes_above_32_even_when_incumbent_present() {
        let n = 48_usize;
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        for pair in vars.chunks_exact(2) {
            if let (Some(&x0), Some(&x1)) = (pair.first(), pair.get(1)) {
                b.add_linear(
                    [(x0, 1_i64), (x1, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("pair");
            }
        }
        let obj: Vec<_> = vars.iter().map(|&c| (c, 1_i64)).collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.dive_and_pump.dive_max_depth = Some(policy::PositiveCount::const_new(12));
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let rel = milp_core::space::Relaxed::new(vec![0.5; n]);
        let inc = vec![1.0; n];
        let res = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: Some(&inc),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            None,
            frame.clock_mut(),
        )
        .expect("dive ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }

    #[test]
    fn tail_complete_propagated_rounding_backtracks_on_empty_domain() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        // x0 = 1 forces x1 <= 0 and x1 >= 1 (empty domain), so rounding x0=0.8 -> 1
        // must backtrack to x0=0 via tail_propagated_round.
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("pack");
        b.add_linear(
            [(x1, 1_i64), (x0, -1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("impl");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (x2, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cur_trail = trail::Trail::from_model(&km);
        let mut prop =
            milp_model::kernel::propagation::Propagation::new(std::sync::Arc::new(km.clone()));
        let lp_pol = policy::LpBridgePolicy::default();
        let primal = [0.8_f64, 0.3_f64, 0.6_f64];
        let obj_i64 = [1_i64, 1_i64, 2_i64];
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let mut inp = tail::TailCompleteInput {
            km: &km,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            cur_trail: &cur_trail,
            prop: &mut prop,
            primal: &primal,
            obj_i64: &obj_i64,
            lp_policy: &lp_pol,
            target: crate::verify::completion_stage::CompletionTarget::new(
                crate::CandidateSource::Diving,
                Some(heur::RuleFamily::Dive(
                    milp_model::kernel::dive::DiveArm::Fractional,
                )),
                false,
                0,
            ),
            sweep_cap: None,
            cancel: None,
        };
        let out = tail::tail_complete(&mut inp, frame.clock_mut()).expect("tail_complete ok");
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::verify::completion_stage::RuleOutcome::Candidate(_)
        ));
    }

    #[test]
    fn dive_deferred_completion_emits_skeleton_with_tail_headroom_and_active_slot() {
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
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64), (x1, 3_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl1");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let budget = clock::DetClock::work_units_to_sub_ticks(8_192);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let rel = milp_core::space::Relaxed::new(vec![0.4, 0.7, 1.5]);
        let out = super::run_dive_in_suite(
            &km,
            None,
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default().with_frame_budget(Some(budget)),
            },
            super::DiveSuiteOpts {
                shared_model: None,
                root_prop: None,
                hints: super::DiveHints::default(),
                local_boxes: None,
                defer_completion: true,
                active_slot: 1,
            },
            None,
            frame.clock_mut(),
        )
        .expect("dive_in_suite ok");
        let _ = frame.finish();
        let crate::verify::completion_stage::RuleOutcome::PendingSkeletons(skels) = out else {
            panic!("expected PendingSkeletons under defer_completion=true, got {out:?}");
        };
        let first = skels.first().expect("skeleton");
        assert_eq!(first.active_slot, 1);
    }

    #[test]
    fn live_lp_dive_restores_bounds_and_basis_state_via_mark_undo_and_hold() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64), (x1, 3_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl1");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let lp_pol = policy::LpBridgePolicy::default();
        let heur_pol = policy::HeurPolicy::default();
        let mut live_lp = milp_model::lp_bridge::session::LpSession::from_kernel_model(&km, lp_pol)
            .expect("live_lp");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let root_req = milp_model::lp_bridge::session::LpRequest::from_policy(&lp_pol)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
        let root_out = live_lp
            .solve(root_req, None, frame.clock_mut())
            .expect("root solve ok");
        assert!(matches!(
            root_out,
            milp_model::lp_bridge::session::LpOutcome::Optimal { .. }
        ));
        let orig_primal = live_lp.primal_iterate().expect("primal");
        let orig_bounds: Vec<_> = [x0, x1, z]
            .iter()
            .map(|&cid| live_lp.column_bounds(cid))
            .collect();

        let out = super::run_dive_with_live_lp(
            &km,
            None,
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                relaxation: None,
                incumbent_f64: None,
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default()
                    .with_frame_budget(Some(clock::DetClock::work_units_to_sub_ticks(65_536)))
                    .with_lp_cost_hint(Some(clock::DetClock::work_units_to_sub_ticks(4_096))),
            },
            super::DiveSuiteOpts {
                shared_model: None,
                root_prop: None,
                hints: super::DiveHints::default(),
                local_boxes: None,
                defer_completion: false,
                active_slot: 1,
            },
            Some(&mut live_lp),
            None,
            frame.clock_mut(),
        )
        .expect("live_lp dive ok");
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::verify::completion_stage::RuleOutcome::Candidate(_)
        ));

        // Verify live_lp bounds and active objective slot 0 were restored cleanly.
        let after_bounds: Vec<_> = [x0, x1, z]
            .iter()
            .map(|&cid| live_lp.column_bounds(cid))
            .collect();
        assert_eq!(after_bounds, orig_bounds);
        assert_eq!(live_lp.primal_iterate(), Some(orig_primal));
        let mut re_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let re_out = live_lp
            .solve(root_req, None, &mut re_clk)
            .expect("re-solve on restored live_lp ok");
        assert!(matches!(
            re_out,
            milp_model::lp_bridge::session::LpOutcome::Optimal { .. }
        ));
    }

    #[test]
    fn dive_config_default_honors_some_dive_max_depth_and_allows_none() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..12).map(|_| b.add_binary().expect("bin")).collect();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        for group in vars.chunks_exact(4) {
            for i in 0..4 {
                for j in (i + 1)..4 {
                    if let (Some(&u), Some(&v)) = (group.get(i), group.get(j)) {
                        b.add_linear(
                            vec![(u, 1_i64), (v, 1_i64)],
                            problem::scalar::LinearRange::le(1_i64),
                            tag,
                        )
                        .expect("clique");
                    }
                }
            }
        }
        let obj: Vec<_> = vars.iter().map(|&c| (c, -1_i64)).collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let rel = milp_core::space::Relaxed::new(vec![0.5; 12]);
        let lp_pol = policy::LpBridgePolicy::default();

        let mut bounded_pol = policy::HeurPolicy::default();
        bounded_pol.dive_and_pump.dive_max_depth = Some(policy::PositiveCount::const_new(1));
        let mut clk_bounded =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame_bounded = clk_bounded.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let _ = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &bounded_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            None,
            frame_bounded.clock_mut(),
        )
        .expect("bounded dive ok");
        let _ = frame_bounded.finish();
        let bounded_engine_ops = clk_bounded.family_count(clock::CounterFamily::Engine);

        let mut unbounded_pol = policy::HeurPolicy::default();
        unbounded_pol.dive_and_pump.dive_max_depth = None;
        let mut clk_unbounded =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame_unbounded =
            clk_unbounded.push_frame(clock::QuantizedCap::from_ticks(1_000_000));
        let cand = super::run_dive(
            &km,
            None,
            super::DiveRequest {
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                relaxation: Some(&rel),
                incumbent_f64: None,
                heur_policy: &unbounded_pol,
                lp_policy: &lp_pol,
                warm_basis: None,
                lowered: None,
                cfg: super::DiveConfig::default(),
            },
            None,
            frame_unbounded.clock_mut(),
        )
        .expect("unbounded dive ok");
        let _ = frame_unbounded.finish();
        assert!(cand.is_some());
        assert!(
            clk_unbounded.family_count(clock::CounterFamily::Engine) > bounded_engine_ops,
            "dive_max_depth=None must progress deeper than dive_max_depth=Some(1)"
        );
    }
}
