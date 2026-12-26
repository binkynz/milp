//! Round loop, trivial block solve, and final emission of one presolve run.

use milp_core::{clock, problem, space};
use milp_model::{ablation, policy};

use super::{clique, component, emit, math, pacer, record, rule, working};

/// Smallest work budget of the first round, in sub-ticks.
const MIN_FIRST_ROUND_SUB_TICKS: u64 = 16_777_216;
/// Smallest work budget of every later round, in sub-ticks.
const MIN_LATER_ROUND_SUB_TICKS: u64 = 4_194_304;

/// Why the round loop ended before its pacing did.
enum Halt {
    Stopped(clock::StopReason),
    Infeasible(record::Contradiction),
    Fault(record::PresolveError),
}

impl From<record::PresolveError> for Halt {
    fn from(fault: record::PresolveError) -> Self {
        Self::Fault(fault)
    }
}

/// Settings shared by every pass of one run.
#[derive(Clone, Copy)]
pub(super) struct Settings<'a> {
    pub(super) problem: &'a problem::Problem,
    pub(super) policy: policy::PresolvePolicy,
    pub(super) acceptance: space::Acceptance,
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) ablation: &'a ablation::AblationOverrides,
}

impl<'a> Settings<'a> {
    fn effort(self) -> u32 {
        self.policy.budget.effort_factor.get()
    }

    fn context<'c>(
        self,
        cliques: &'c mut Option<clique::CliqueAnalysis>,
        decomposition: Option<&'c component::Decomposition>,
    ) -> rule::RuleContext<'c>
    where
        'a: 'c,
    {
        rule::RuleContext {
            problem: self.problem,
            policy: self.policy,
            acceptance: self.acceptance,
            cancel: self.cancel,
            clique_state: cliques,
            decomposition,
        }
    }

    /// Halts when the run is cancelled or the innermost frame of `clock` expired.
    fn check_interrupted(self, clock: &clock::DetClock) -> Result<(), Halt> {
        if pacer::interrupted(self.cancel, clock) {
            return Err(Halt::Stopped(super::stop_reason_now(self.cancel)));
        }
        Ok(())
    }
}

/// Working model of one run, and the rules and gates applied to it.
pub(super) struct Driver<'a> {
    settings: Settings<'a>,
    registry: rule::PresolveRuleRegistry,
    ws: working::Working,
    cliques: Option<clique::CliqueAnalysis>,
    gates: rule::PassGates,
    modified: bool,
}

impl<'a> Driver<'a> {
    pub(super) fn new(settings: Settings<'a>, ws: working::Working) -> Self {
        Self {
            settings,
            registry: rule::PresolveRuleRegistry::standard(),
            ws,
            cliques: None,
            gates: rule::PassGates::default(),
            modified: false,
        }
    }

    /// Runs every round, solves trivial blocks, and emits the outcome.
    pub(super) fn run(
        mut self,
        clock: &mut clock::DetClock,
    ) -> Result<record::Outcome, record::PresolveError> {
        let effort_base = math::presolve_work_base(self.ws.total_live_nnz().max(1));
        // Scale default `effort_factor = 16` to `16 * effort_base` WorkUnits (`16,384 WU` floor)
        // for round 0, decaying smoothly toward a `4,096 WU` floor on subsequent rounds.
        let budget = effort_base
            .saturating_mul(u64::from(self.settings.effort()))
            .saturating_mul(1_024)
            .max(MIN_FIRST_ROUND_SUB_TICKS);
        let stopped = match self.run_rounds(effort_base, budget, clock) {
            Ok(()) => None,
            Err(Halt::Stopped(reason)) => Some(reason),
            Err(Halt::Infeasible(c)) => return Ok(self.infeasible(c, clock)),
            Err(Halt::Fault(fault)) => return Err(fault),
        };

        let blocks = component::decompose(&self.ws, clock);
        if stopped.is_none()
            && self.settings.policy.trivial_block_solve.is_on()
            && !pacer::interrupted(self.settings.cancel, clock)
            && let Some(c) = self.solve_trivial_blocks(&blocks, budget, clock)?
        {
            return Ok(self.infeasible(c, clock));
        }
        self.finish(stopped, blocks.components.len(), clock)
    }

    fn infeasible(&self, c: record::Contradiction, clock: &clock::DetClock) -> record::Outcome {
        super::infeasible_outcome(&self.ws, c, clock.spent_sub_ticks())
    }

    fn run_rounds(
        &mut self,
        effort_base: u64,
        first_budget: u64,
        clock: &mut clock::DetClock,
    ) -> Result<(), Halt> {
        let policy = self.settings.policy;
        let mut budget = first_budget;
        let mut pace =
            pacer::PresolvePacer::new(pacer::PacerConfig::from_policy(policy, effort_base));
        for round_idx in 0..policy.budget.rounds.as_usize() {
            if clock::CancelToken::any_cancelled(self.settings.cancel) {
                return Err(Halt::Stopped(clock::StopReason::Cancelled));
            }
            if round_idx > 0 {
                budget = budget
                    .saturating_mul(u64::from(policy.budget.effort_decay_per_mille.get()))
                    .saturating_div(1_000)
                    .max(MIN_LATER_ROUND_SUB_TICKS);
            }
            let mut frame = clock.push_frame_sub_ticks(budget);
            let before =
                pacer::RoundSnapshot::capture(&self.ws, self.cliques.as_ref(), frame.view());
            let expensive = pace.expensive_passes_enabled();
            self.run_round(round_idx, budget, expensive, frame.clock_mut())?;

            let rounds = self.ws.log.counts.rounds.saturating_add(1);
            self.ws.log.counts.rounds = rounds;
            let after =
                pacer::RoundSnapshot::capture(&self.ws, self.cliques.as_ref(), frame.view());
            let progress = pace.finish_round(rounds, before, after);
            self.modified |= progress.modified_model();
            if matches!(progress.decision, pacer::PaceDecision::Stop(_)) {
                break;
            }
        }
        Ok(())
    }

    fn run_round(
        &mut self,
        round_idx: usize,
        budget: u64,
        expensive: bool,
        clock: &mut clock::DetClock,
    ) -> Result<(), Halt> {
        let settings = self.settings;
        // Clean + activity + cardinality fixpoint.
        self.clean(budget, clock)?;
        let nnz = self.ws.total_live_nnz().max(1);
        let pass = |nnz: usize, mult: u64| rule::GatedPass {
            ablation: settings.ablation,
            round_idx,
            cap: super::presolve_pass_sub_ticks(nnz, mult, settings.effort()),
        };

        // Native six-phase indicator pass (gated by yield/triggers after round 0).
        self.run_gated(ablation::PresolveRuleId::Indicator, pass(nnz, 6), clock)?;
        settings.check_interrupted(clock)?;

        // Linear matrix reductions: coefficient tightening, parallel rows, and fast columns.
        if settings.policy.strengthen.is_on() {
            self.run_gated(ablation::PresolveRuleId::TightenCoeff, pass(nnz, 5), clock)?;
        }
        self.run_gated(ablation::PresolveRuleId::ParallelRows, pass(nnz, 5), clock)?;
        self.reduce_columns(pass(nnz, 5), clock)?;
        settings.check_interrupted(clock)?;

        // Clique/GUB/implication graph -> probing -> Tarjan SCC equivalence harvesting. Rerunning
        // the fast column reductions substitutes what it found in the same round.
        if settings.policy.structure.is_on()
            && expensive
            && (round_idx == 0 || self.ws.dirty.binary_dirty)
        {
            let progressed = self.run_structure(round_idx, clock)?;
            settings.check_interrupted(clock)?;
            if progressed {
                self.reduce_columns(pass(self.ws.total_live_nnz().max(1), 5), clock)?;
            }
        }

        // Fold any newly fixed values/rows cleanly.
        self.clean(budget, clock)
    }

    fn clean(&mut self, budget: u64, clock: &mut clock::DetClock) -> Result<(), Halt> {
        let status = self.registry.run_step(
            ablation::PresolveRuleId::Clean,
            &mut self.ws,
            &mut self.settings.context(&mut self.cliques, None),
            self.settings.ablation,
            budget,
            clock,
        )?;
        match status {
            Some(rule::RuleStatus::Stopped) => {
                Err(Halt::Stopped(super::stop_reason_now(self.settings.cancel)))
            }
            Some(rule::RuleStatus::Infeasible(c)) => Err(Halt::Infeasible(c)),
            Some(rule::RuleStatus::Completed { .. }) | None => Ok(()),
        }
    }

    /// Runs gated rule `id`; a rule that stops early leaves the round going.
    fn run_gated(
        &mut self,
        id: ablation::PresolveRuleId,
        pass: rule::GatedPass<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<(), Halt> {
        let status = self.registry.run_gated_step(
            id,
            &mut self.ws,
            &mut self.settings.context(&mut self.cliques, None),
            &mut self.gates,
            pass,
            clock,
        )?;
        match status {
            Some(rule::RuleStatus::Infeasible(c)) => Err(Halt::Infeasible(c)),
            Some(rule::RuleStatus::Completed { .. } | rule::RuleStatus::Stopped) | None => Ok(()),
        }
    }

    fn reduce_columns(
        &mut self,
        pass: rule::GatedPass<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<(), Halt> {
        for id in [
            ablation::PresolveRuleId::SubstEq,
            ablation::PresolveRuleId::ParallelCols,
            ablation::PresolveRuleId::DualFix,
        ] {
            self.run_gated(id, pass, clock)?;
            if pacer::interrupted(self.settings.cancel, clock) {
                break;
            }
        }
        Ok(())
    }

    /// Runs the clique, probing, and equivalence passes and returns whether they progressed.
    fn run_structure(
        &mut self,
        round_idx: usize,
        clock: &mut clock::DetClock,
    ) -> Result<bool, Halt> {
        let (progressed, conflict) = rule::run_structure_phase(
            &self.registry,
            &mut self.ws,
            &mut self.settings.context(&mut self.cliques, None),
            self.settings.ablation,
            (round_idx, self.settings.effort()),
            &mut self.gates,
            clock,
        )?;
        conflict.map_or(Ok(progressed), |c| Err(Halt::Infeasible(c)))
    }

    /// Solves connected components small enough to need no LP.
    fn solve_trivial_blocks(
        &mut self,
        blocks: &component::Decomposition,
        budget: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Option<record::Contradiction>, record::PresolveError> {
        let status = self.registry.run_step(
            ablation::PresolveRuleId::TrivialComponents,
            &mut self.ws,
            &mut self.settings.context(&mut self.cliques, Some(blocks)),
            self.settings.ablation,
            budget,
            clock,
        )?;
        match status {
            Some(rule::RuleStatus::Infeasible(c)) => return Ok(Some(c)),
            Some(rule::RuleStatus::Completed { progressed }) => self.modified |= progressed,
            Some(rule::RuleStatus::Stopped) | None => {}
        }
        Ok(None)
    }

    /// Emits the reduced model, or the original one when nothing changed.
    fn finish(
        mut self,
        stopped: Option<clock::StopReason>,
        total_components: usize,
        clock: &mut clock::DetClock,
    ) -> Result<record::Outcome, record::PresolveError> {
        self.ws.log.counts.work_sub_ticks = clock.spent_sub_ticks();
        if let Some(c) = emit::fold::first_empty_row_contradiction(&self.ws)? {
            return Ok(self.infeasible(c, clock));
        }
        let Self {
            settings: Settings {
                problem, policy, ..
            },
            ws,
            cliques,
            modified,
            ..
        } = self;
        let unchanged = !modified
            && if stopped.is_some() {
                policy.partial_crush_no_rollback.is_off()
            } else {
                ws.log.reductions() == 0 && !ws.xform.has_transforms()
            };
        if unchanged {
            return super::unchanged_outcome(problem, ws.log.counts, clock);
        }
        let emitted = emit::emit_reduced(&ws, problem, cliques.as_ref(), clock)?;
        let reduced = record::Reduced {
            problem: emitted.problem,
            postsolve: emitted.postsolve,
            structure: emitted.structure,
            probe_observations: emitted.probe_observations,
            records: ws.log.records,
            counts: ws.log.counts,
            components: record::ComponentReport {
                total_components,
                solved_trivial: ws.log.counts.trivial_blocks_solved,
            },
        };
        Ok(match stopped {
            Some(reason) => record::Outcome::Stopped(Box::new(record::Stopped {
                reason,
                partial: reduced,
            })),
            None => record::Outcome::Reduced(Box::new(reduced)),
        })
    }
}
