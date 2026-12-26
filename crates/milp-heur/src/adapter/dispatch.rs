//! Per-rule execution dispatch helpers backing [`super::RuleAdapter`].

use milp_core::{clock, domain};
use milp_model::kernel::structure;
use milp_model::policy;

use super::context;
use crate as heur;
use crate::neighborhood::incumbent::{self, sphere};
use crate::verify::completion_stage::RuleOutcome;
use crate::{
    dep_graph, dive, interval_sweep, lock_fixing, neighborhood, polish, pool, pump, rapid_clique,
    rounding, set_cover, shift, submip, verify, walk_sat,
};

pub(super) struct DispatchArgs<'a, 'b> {
    pub(super) rule: heur::RuleFamily,
    pub(super) lp_policy: &'a policy::LpBridgePolicy,
    pub(super) st: &'a structure::Structure,
    pub(super) pool: &'a pool::CandidatePool,
    pub(super) input: &'b heur::HeurRunInput<'a>,
    pub(super) artifacts: context::SharedLpArtifacts<'a>,
    pub(super) sub_ctx: neighborhood::SubMipContext<'b>,
    pub(super) inc_f64: Option<&'b [f64]>,
    pub(super) ctrl: context::RunControl<'a>,
    pub(super) frame_budget: Option<u64>,
}

pub(super) struct DispatchOutput {
    pub(super) candidate: Option<heur::PrimalCandidate>,
    pub(super) skeletons: Vec<verify::PendingSkeleton>,
    pub(super) lock_fixing_partial: Option<context::LockFixingPartialFixing>,
    pub(super) submip_reach: submip::SubMipReach,
}

/// Share of a discovery `Rens` budget that first dives on the warm relaxation LP: a sub-MIP pays
/// for a cold root LP before it can find a point, the dive only for warm re-solves.
const PLUNGE_PER_MILLE: u64 = 750;
/// Arm of that dive: columns with few locks and most room to their bounds first, each rounded to
/// its lock-safe side. The root schedule dives `Coefficient` from the same relaxation, so the
/// plunge takes another path.
const PLUNGE_ARM: milp_model::kernel::dive::DiveArm = milp_model::kernel::dive::DiveArm::BasisRoom;

struct DiveRuleSpec<'a> {
    arm: milp_model::kernel::dive::DiveArm,
    st: &'a structure::Structure,
    lp_policy: &'a policy::LpBridgePolicy,
    incumbent_f64: Option<&'a [f64]>,
    frame_budget: Option<u64>,
    cancel: Option<&'a clock::CancelToken>,
}

fn run_dive_rule(
    input: &heur::HeurRunInput<'_>,
    spec: DiveRuleSpec<'_>,
    artifacts: context::SharedLpArtifacts<'_>,
    clock: &mut clock::DetClock,
) -> Result<RuleOutcome, heur::HeurError> {
    dive::run_dive_with_live_lp(
        input.model,
        Some(spec.st),
        dive::DiveRequest {
            arm: spec.arm,
            relaxation: input.relaxation,
            incumbent_f64: spec.incumbent_f64,
            heur_policy: input.policy,
            lp_policy: spec.lp_policy,
            warm_basis: artifacts.lp.warm_basis,
            lowered: artifacts.lp.lowered,
            cfg: dive::DiveConfig::default()
                .with_frame_budget(spec.frame_budget)
                .with_lp_cost_hint(artifacts.hints.lp_cost_hint_sub_ticks),
        },
        dive::DiveSuiteOpts {
            shared_model: artifacts.lp.shared_model,
            root_prop: artifacts.lp.root_prop,
            hints: dive::DiveHints::new()
                .with_root_point(artifacts.lp.root_point)
                .with_pseudocosts(artifacts.lp.pseudocosts),
            local_boxes: artifacts.hints.local_boxes,
            defer_completion: artifacts.defer_completion,
            active_slot: artifacts.active_slot,
        },
        artifacts.live_lp,
        spec.cancel,
        clock,
    )
}

impl DispatchOutput {
    fn from_candidate(candidate: Option<heur::PrimalCandidate>) -> Self {
        Self {
            candidate,
            skeletons: Vec::new(),
            lock_fixing_partial: None,
            submip_reach: submip::SubMipReach::NotRun,
        }
    }

    fn from_rule(outcome: RuleOutcome) -> Self {
        let mut out = Self::from_candidate(None);
        match outcome {
            RuleOutcome::Candidate(cand) => out.candidate = Some(cand),
            RuleOutcome::PendingSkeletons(list) => out.skeletons = list,
            RuleOutcome::None => {}
        }

        out
    }

    /// Unpacks a rule run that may have been cut short, keeping whatever it found by then: each
    /// candidate is verified and each skeleton completes under its own budget.
    fn from_budgeted(outcome: clock::Budgeted<RuleOutcome>) -> Self {
        Self::from_rule(outcome.into_partial().unwrap_or(RuleOutcome::None))
    }

    fn from_submip(run: submip::SubMipOutcome) -> Self {
        let mut submip_reach = submip::SubMipReach::NotRun;
        let candidate = run.into_parts(&mut submip_reach);

        Self {
            submip_reach,
            ..Self::from_candidate(candidate)
        }
    }
}

pub(super) fn dispatch_rule(
    args: DispatchArgs<'_, '_>,
    clock: &mut clock::DetClock,
) -> Result<DispatchOutput, heur::HeurError> {
    match args.rule {
        heur::RuleFamily::Rounding => args.run_rounding(clock),
        heur::RuleFamily::LockFixing => args.run_lock_fixing(clock),
        heur::RuleFamily::Shift => args.run_shift(clock),
        heur::RuleFamily::DepGraph => args.run_dep_graph(clock),
        heur::RuleFamily::RapidClique => args.run_rapid_clique(clock),
        heur::RuleFamily::IntervalSweep => args.run_interval_sweep(clock),
        heur::RuleFamily::SetCover => args.run_set_cover(clock),
        heur::RuleFamily::FeasibilityJump => args.run_feasibility_jump(clock),
        heur::RuleFamily::CutoffJump => args.run_cutoff_jump(clock),
        heur::RuleFamily::FeasibilityPump => args.run_pump(clock),
        heur::RuleFamily::Dive(arm) => args.run_dive(arm, clock),
        heur::RuleFamily::Rens => args.run_rens(clock),
        heur::RuleFamily::Rins
        | heur::RuleFamily::Crossover
        | heur::RuleFamily::Dins
        | heur::RuleFamily::LocalBranching
        | heur::RuleFamily::Proximity => args.run_incumbent_neighborhood(clock),
        heur::RuleFamily::Polish => args.run_polish(clock),
    }
}

/// What a rule run returns to the suite.
type Dispatched = Result<DispatchOutput, heur::HeurError>;

impl DispatchArgs<'_, '_> {
    fn run_rounding(self, clock: &mut clock::DetClock) -> Dispatched {
        rounding::run_rounding_in_suite(
            self.input.model,
            Some(self.st),
            self.input.relaxation,
            self.lp_policy,
            rounding::RoundingSuiteOpts {
                shared_model: self.artifacts.lp.shared_model,
                root_prop: self.artifacts.lp.root_prop,
                stage: self.input.stage,
                local_boxes: self.artifacts.hints.local_boxes,
                frame_budget_sub_ticks: self.frame_budget,
                defer_completion: self.artifacts.defer_completion,
                active_slot: self.artifacts.active_slot,
            },
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_rule)
    }

    fn run_lock_fixing(self, clock: &mut clock::DetClock) -> Dispatched {
        let run = lock_fixing::run_lock_fixing_in_suite(
            self.input.model,
            Some(self.st),
            self.lp_policy,
            lock_fixing::LockFixingSuiteOpts {
                shared_model: self.artifacts.lp.shared_model,
                root_prop: self.artifacts.lp.root_prop,
                local_boxes: self.artifacts.hints.local_boxes,
                frame_budget_sub_ticks: self.frame_budget,
                defer_completion: self.artifacts.defer_completion,
                active_slot: self.artifacts.active_slot,
            },
            self.ctrl.cancel,
            clock,
        )?;
        let mut out = DispatchOutput::from_candidate(run.candidate);
        if out.candidate.is_some() {
            return Ok(out);
        }
        out.skeletons = run.skeletons;
        let fixes_half =
            run.free_integers > 0 && run.fixed.len().saturating_mul(2) >= run.free_integers;
        if run.partial.is_some() || fixes_half {
            out.lock_fixing_partial = Some(context::LockFixingPartialFixing {
                seed: run.partial,
                fixed: run.fixed,
                free_integers: run.free_integers,
            });
        }

        Ok(out)
    }

    fn run_shift(self, clock: &mut clock::DetClock) -> Dispatched {
        shift::run_shift_in_suite(
            self.input.model,
            Some(self.st),
            self.input.relaxation,
            self.lp_policy,
            shift::ShiftSuiteOpts {
                cfg: shift::ShiftConfig::default().with_frame_budget(self.frame_budget),
                shared_model: self.artifacts.lp.shared_model,
                root_prop: self.artifacts.lp.root_prop,
                local_boxes: self.artifacts.hints.local_boxes,
                defer_completion: self.artifacts.defer_completion,
                active_slot: self.artifacts.active_slot,
            },
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_budgeted)
    }

    fn run_dep_graph(self, clock: &mut clock::DetClock) -> Dispatched {
        dep_graph::run_dep_graph_in_suite(
            self.input.model,
            Some(self.st),
            self.lp_policy,
            dep_graph::DepGraphSuiteOpts {
                shared_model: self.artifacts.lp.shared_model,
                root_prop: self.artifacts.lp.root_prop,
                local_boxes: self.artifacts.hints.local_boxes,
                defer_completion: self.artifacts.defer_completion,
                active_slot: self.artifacts.active_slot,
            },
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_budgeted)
    }

    fn run_rapid_clique(self, clock: &mut clock::DetClock) -> Dispatched {
        rapid_clique::run_rapid_clique_in_suite(
            self.input.model,
            Some(self.st),
            self.lp_policy,
            rapid_clique::RapidCliqueSuiteOpts {
                shared_model: self.artifacts.lp.shared_model,
                root_prop: self.artifacts.lp.root_prop,
                local_boxes: self.artifacts.hints.local_boxes,
                defer_completion: self.artifacts.defer_completion,
                active_slot: self.artifacts.active_slot,
            },
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_rule)
    }

    fn run_interval_sweep(self, clock: &mut clock::DetClock) -> Dispatched {
        interval_sweep::run_interval_sweep_in_suite(
            self.input.model,
            Some(self.st),
            self.input.relaxation,
            self.lp_policy,
            interval_sweep::IntervalSweepSuiteOpts {
                shared_model: self.artifacts.lp.shared_model,
                root_prop: self.artifacts.lp.root_prop,
                active_slot: self.artifacts.active_slot,
            },
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_candidate)
    }

    fn run_set_cover(self, clock: &mut clock::DetClock) -> Dispatched {
        set_cover::run_set_cover_in_suite(
            self.input.model,
            Some(self.st),
            self.input.relaxation,
            self.lp_policy,
            set_cover::SetCoverSuiteOpts {
                shared_model: self.artifacts.lp.shared_model,
                local_boxes: self.artifacts.hints.local_boxes,
                defer_completion: self.artifacts.defer_completion,
                active_slot: self.artifacts.active_slot,
                row_duals: self.artifacts.lp.root_row_duals,
            },
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_rule)
    }

    /// Walk options for `cfg` with the frame budget and LP cost hint of this call.
    fn walk_opts(&self, cfg: walk_sat::WalkSatConfig) -> walk_sat::WalkSatSuiteOpts<'_> {
        walk_sat::WalkSatSuiteOpts {
            cfg: cfg
                .with_frame_budget(self.frame_budget)
                .with_lp_cost_hint(self.artifacts.hints.lp_cost_hint_sub_ticks),
            local_boxes: self.artifacts.hints.local_boxes,
            defer_completion: self.artifacts.defer_completion,
            active_slot: self.artifacts.active_slot,
            pre_lp_seed: None,
        }
    }

    fn run_feasibility_jump(self, clock: &mut clock::DetClock) -> Dispatched {
        let input = self.input;
        let reserve = if input.stage == heur::ExecutionStage::Root && input.incumbent.is_none() {
            walk_sat::RelaxedPassReserve::ReserveLpFree
        } else {
            walk_sat::RelaxedPassReserve::Full
        };
        let seed = self.artifacts.hints.pre_lp_seed;
        let opts = walk_sat::WalkSatSuiteOpts {
            pre_lp_seed: seed,
            ..self.walk_opts(walk_sat::WalkSatConfig::default().with_relaxed_reserve(reserve))
        };
        if input.relaxation.is_none()
            && let Some(seed) = seed
        {
            return walk_sat::run_walk_sat_from_seed_in_suite(
                input.model,
                Some(self.st),
                seed.to_vec(),
                self.lp_policy,
                opts,
                self.ctrl.cancel,
                clock,
            )
            .map(DispatchOutput::from_rule);
        }

        walk_sat::run_walk_sat_in_suite(
            input.model,
            Some(self.st),
            input.relaxation,
            self.lp_policy,
            opts,
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_rule)
    }

    fn run_cutoff_jump(self, clock: &mut clock::DetClock) -> Dispatched {
        let mode = walk_sat::WalkSatMode::Cutoff {
            target_objective: self.cutoff_target(),
        };
        walk_sat::run_walk_sat_in_suite(
            self.input.model,
            Some(self.st),
            self.input.relaxation,
            self.lp_policy,
            self.walk_opts(walk_sat::WalkSatConfig {
                mode,
                ..Default::default()
            }),
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_rule)
    }

    /// Objective without its offset one step below the incumbent's; zero without an incumbent.
    fn cutoff_target(&self) -> i64 {
        let slot = self.artifacts.active_slot;
        let level = self.input.model.levels().get(slot);
        let offset = level.map_or(0.0, |l| l.offset as f64);
        let step = if level.is_some_and(|l| l.grid.is_some()) {
            1.0
        } else {
            1e-4
        };

        self.input
            .incumbent
            .map(|inc| verify::evaluate_level_objective_exact(self.input.model, slot, inc))
            .and_then(|value| verify::rational_to_f64(&value))
            .map_or(0, |value| {
                verify::round_f64_in_box(
                    domain::Endpoint::Finite(i64::MIN / 4),
                    domain::Endpoint::Finite(i64::MAX / 4),
                    (value - offset - step).floor(),
                )
            })
    }

    fn run_pump(self, clock: &mut clock::DetClock) -> Dispatched {
        pump::run_feasibility_pump_with_live_lp(
            self.input.model,
            Some(self.st),
            pump::PumpRequest {
                relaxation: self.input.relaxation,
                heur_policy: self.input.policy,
                lp_policy: self.lp_policy,
                warm_basis: self.artifacts.lp.warm_basis,
                lowered: self.artifacts.lp.lowered,
                cfg: pump::PumpConfig::default()
                    .with_frame_budget(self.frame_budget)
                    .with_lp_cost_hint(self.artifacts.hints.lp_cost_hint_sub_ticks),
            },
            pump::PumpSuiteOpts {
                shared_model: self.artifacts.lp.shared_model,
                root_prop: self.artifacts.lp.root_prop,
                local_boxes: self.artifacts.hints.local_boxes,
                defer_completion: self.artifacts.defer_completion,
                active_slot: self.artifacts.active_slot,
            },
            self.artifacts.live_lp,
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_budgeted)
    }

    fn run_dive(
        self,
        arm: milp_model::kernel::dive::DiveArm,
        clock: &mut clock::DetClock,
    ) -> Dispatched {
        let spec = DiveRuleSpec {
            arm,
            st: self.st,
            lp_policy: self.lp_policy,
            incumbent_f64: self.inc_f64,
            frame_budget: self.frame_budget,
            cancel: self.ctrl.cancel,
        };
        run_dive_rule(self.input, spec, self.artifacts, clock).map(DispatchOutput::from_rule)
    }

    /// Runs the RENS sub-MIP, after a plunge dive while no incumbent is known. A plunge that finds
    /// a candidate or deferred integer skeletons replaces the cold sub-MIP, and `submip_reach`
    /// then stays `NotRun`.
    fn run_rens(self, clock: &mut clock::DetClock) -> Dispatched {
        let Some(relaxation) = self.input.relaxation else {
            return Ok(DispatchOutput::from_candidate(None));
        };
        let plunge_cap = self
            .frame_budget
            .filter(|_| self.artifacts.incumbent_state.is_absent())
            .map_or(0, |b| b.saturating_mul(PLUNGE_PER_MILLE) / 1_000);
        if plunge_cap > 0 {
            let spec = DiveRuleSpec {
                arm: PLUNGE_ARM,
                st: self.st,
                lp_policy: self.lp_policy,
                incumbent_f64: None,
                frame_budget: Some(plunge_cap),
                cancel: self.ctrl.cancel,
            };
            let artifacts = context::SharedLpArtifacts {
                live_lp: None,
                ..self.artifacts
            };
            let mut plunge = clock.push_frame_sub_ticks(plunge_cap);
            let outcome = run_dive_rule(self.input, spec, artifacts, plunge.clock_mut())?;
            let _ = plunge.finish();
            let found = DispatchOutput::from_rule(outcome);
            if found.candidate.is_some() || !found.skeletons.is_empty() {
                return Ok(found);
            }
        }

        neighborhood::rens::run_rens_with_context(
            self.input.model,
            relaxation,
            self.sub_ctx,
            self.ctrl.cancel,
            clock,
        )
        .map(DispatchOutput::from_submip)
    }

    /// Runs the sub-MIP of a rule that searches around known solutions, if its inputs are present.
    fn run_incumbent_neighborhood(self, clock: &mut clock::DetClock) -> Dispatched {
        let km = self.input.model;
        let (relaxation, incumbent) = (self.input.relaxation, self.input.incumbent);
        let (sub_ctx, cancel) = (self.sub_ctx, self.ctrl.cancel);
        let run = match (self.rule, relaxation, incumbent) {
            (heur::RuleFamily::Rins, Some(rel), Some(inc)) => {
                incumbent::run_rins_with_context(km, rel, inc, sub_ctx, cancel, clock)?
            }
            (heur::RuleFamily::Crossover, _, Some(inc)) => {
                let Some(partner) = self.pool.diverse_partner(km) else {
                    return Ok(DispatchOutput::from_candidate(None));
                };
                let partner = partner.candidate.values.as_slice();
                incumbent::run_crossover_with_context(km, inc, partner, sub_ctx, cancel, clock)?
            }
            (heur::RuleFamily::Dins, Some(rel), _) => {
                sphere::run_dins_with_context(km, rel, self.pool, sub_ctx, cancel, clock)?
            }
            (heur::RuleFamily::LocalBranching, _, Some(inc)) => {
                let radius = sphere::LocalBranchingRadius::PolicyAuto(relaxation);
                sphere::run_local_branching_with_context(km, inc, radius, sub_ctx, cancel, clock)?
            }
            (heur::RuleFamily::Proximity, _, Some(inc)) => {
                sphere::run_proximity_with_context(km, inc, sub_ctx, cancel, clock)?
            }
            _ => return Ok(DispatchOutput::from_candidate(None)),
        };

        Ok(DispatchOutput::from_submip(run))
    }

    fn run_polish(self, clock: &mut clock::DetClock) -> Dispatched {
        let (candidate, _) = polish::run_polish_detailed(
            self.input.model,
            polish::PolishRequest {
                pool: self.pool,
                incumbent: self.input.incumbent,
                heur_policy: self.sub_ctx.heur_policy,
                lp_policy: self.lp_policy,
                cfg: polish::PolishConfig {
                    active_slot: self.artifacts.active_slot,
                    ..polish::PolishConfig::default()
                },
                sub_presolver: self.ctrl.sub_presolver,
                sub_solver: self.ctrl.sub_solver,
            },
            self.ctrl.cancel,
            clock,
        )?;

        Ok(DispatchOutput::from_candidate(candidate))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use milp_core::{clock, problem, space};
    use milp_model::kernel::{model, regime, structure};
    use milp_model::policy;

    use crate::{self as heur, adapter::context, neighborhood, pool, submip};

    struct CountingSubRunner {
        calls: AtomicUsize,
    }

    impl submip::SubSolveRunner for CountingSubRunner {
        fn solve_submip(
            &self,
            _req: submip::SubSolveRequest<'_>,
            _cancel: Option<&clock::CancelToken>,
            _clock: &mut clock::DetClock,
        ) -> Result<submip::SubMipOutcome, heur::HeurError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(submip::SubMipOutcome::default())
        }
    }

    #[test]
    fn discovery_rens_returns_deferred_dive_skeletons_without_launching_submip() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let rel = space::Relaxed::new(vec![0.5, 0.5, 0.0]);
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let cand_pool = pool::CandidatePool::new(4);
        let runner = CountingSubRunner {
            calls: AtomicUsize::new(0),
        };
        let budget_sub = clock::DetClock::work_units_to_sub_ticks(2_000_000);
        let budget = policy::DetBudget::from_sub_ticks(budget_sub);
        let input = heur::HeurRunInput::new(
            heur::ExecutionStage::Root,
            &km,
            Some(&rel),
            None,
            &heur_pol,
            budget,
        );
        let mut artifacts = context::SharedLpArtifacts::empty(regime::IncumbentState::Absent);
        artifacts.defer_completion = true;
        let sub_ctx = neighborhood::SubMipContext {
            shared_model: None,
            root_prop: None,
            structure: Some(&st),
            warm_basis: None,
            local_boxes: None,
            active_slot: 0,
            heur_policy: &heur_pol,
            lp_policy: &lp_pol,
            incumbent_state: regime::IncumbentState::Absent,
            sub_presolver: None,
            sub_solver: Some(&runner),
        };

        let out = super::dispatch_rule(
            super::DispatchArgs {
                rule: heur::RuleFamily::Rens,
                lp_policy: &lp_pol,
                st: &st,
                pool: &cand_pool,
                input: &input,
                artifacts,
                sub_ctx,
                inc_f64: None,
                ctrl: context::RunControl {
                    cancel: None,
                    sub_presolver: None,
                    sub_solver: Some(&runner),
                },
                frame_budget: Some(budget_sub),
            },
            &mut clk,
        )
        .expect("dispatch ok");

        assert!(out.candidate.is_none());
        assert!(!out.skeletons.is_empty());
        assert_eq!(out.submip_reach, submip::SubMipReach::NotRun);
        assert_eq!(runner.calls.load(Ordering::Relaxed), 0);
    }
}
