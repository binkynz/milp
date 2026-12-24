//! Composable [`PresolveRule`] trait, yield accounting, and [`milp_model::kernel::enum_table::EnumTable`]-backed registry.
//!
//! Dispatches every primal presolve pass through a single canonical trait keyed by
//! [`milp_model::ablation::PresolveRuleId`], honoring [`milp_model::ablation::AblationOverrides`] for both
//! per-rule enablement and deterministic integer effort scaling.

mod builtins;

use milp_core::{clock, problem, space};
use milp_model::ablation;
use milp_model::kernel::enum_table;
use milp_model::policy;

use super::clique;
use super::component;
use super::record;
use super::working;

/// Relative computational cost tier of a [`PresolveRule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CostClass {
    /// Linear-time or localized cleanup and dual-bound passes.
    Cheap,
    /// Structural merges, indicator normalization, equality substitution, or tiny-block solving.
    Medium,
    /// Global graph extraction, GUB linking, probing, or implication SCC harvesting.
    Expensive,
}

/// Execution status returned by one [`PresolveRule`] invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuleStatus {
    /// Pass finished normally within its deterministic frame.
    Completed {
        /// `true` when the rule reported forward progress.
        progressed: bool,
    },
    /// Pass halted early due to cancellation or deterministic frame expiration.
    Stopped,
    /// Pass proved exact primal infeasibility with a witness.
    Infeasible(record::Contradiction),
}

/// Delta accounting emitted by one [`PresolveRule`] execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReductionYield {
    /// Execution status (`Completed`, `Stopped`, or `Infeasible`).
    pub status: RuleStatus,
    /// Additional columns removed during this invocation.
    pub cols_removed: usize,
    /// Additional constraints retired or merged.
    pub rows_removed: usize,
    /// Additional non-fixing bound tightenings.
    pub bounds_tightened: usize,
    /// Additional coefficient tightenings.
    pub coeffs_tightened: usize,
    /// Additional native indicators simplified or retired.
    pub indicators_reduced: usize,
    /// Additional native cardinalities tightened or retired.
    pub cardinalities_reduced: usize,
    /// Additional probing fixings or covering refutations.
    pub probing_fixings: usize,
    /// Additional cliques extracted.
    pub cliques_extracted: usize,
    /// Additional disconnected trivial blocks solved directly.
    pub trivial_blocks_solved: usize,
    /// Additional reduction log records appended.
    pub records_added: usize,
}

impl ReductionYield {
    /// Creates an unchanged completed yield with zero deltas.
    #[must_use]
    pub const fn unchanged() -> Self {
        Self {
            status: RuleStatus::Completed { progressed: false },
            cols_removed: 0,
            rows_removed: 0,
            bounds_tightened: 0,
            coeffs_tightened: 0,
            indicators_reduced: 0,
            cardinalities_reduced: 0,
            probing_fixings: 0,
            cliques_extracted: 0,
            trivial_blocks_solved: 0,
            records_added: 0,
        }
    }

    /// Returns `true` if the rule reported progress or changed any reduction counter.
    #[must_use]
    pub const fn progressed(&self) -> bool {
        match self.status {
            RuleStatus::Completed { progressed } => {
                progressed
                    || self.cols_removed > 0
                    || self.rows_removed > 0
                    || self.bounds_tightened > 0
                    || self.coeffs_tightened > 0
                    || self.indicators_reduced > 0
                    || self.cardinalities_reduced > 0
                    || self.probing_fixings > 0
                    || self.cliques_extracted > 0
                    || self.trivial_blocks_solved > 0
                    || self.records_added > 0
            }
            RuleStatus::Stopped | RuleStatus::Infeasible(_) => false,
        }
    }
}

/// Borrowed execution context supplied to each [`PresolveRule`] invocation.
pub struct RuleContext<'a> {
    /// Original immutable problem reference.
    pub problem: &'a problem::Problem,
    /// Active presolve policy configuration.
    pub policy: policy::PresolvePolicy,
    /// Acceptance mode restricting dual/primal reductions.
    pub acceptance: space::Acceptance,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a clock::CancelToken>,
    /// Shared clique, GUB, and implication state persisted across structural passes.
    pub clique_state: &'a mut Option<clique::CliqueAnalysis>,
    /// Optional precomputed connected-component decomposition for trivial block solving.
    pub decomposition: Option<&'a component::Decomposition>,
}

/// Canonical trait implemented by every primal presolve pass.
pub trait PresolveRule: Sync {
    /// Dense canonical identifier matching [`PresolveRuleRegistry`].
    fn id(&self) -> ablation::PresolveRuleId;

    /// Relative computational cost tier of this pass.
    fn cost_class(&self) -> CostClass;

    /// Channels of `working::Working` this pass reads.
    ///
    /// A completed pass that yielded nothing is skipped until one of them moves, so a channel left
    /// out is a missed rerun. There is no default: every rule must state its inputs.
    fn input_mask(&self) -> working::InputMask;

    /// Executes the pass over `working` under `ctx` and deterministic `clock`.
    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<ReductionYield, record::PresolveError>;
}

/// Rerun gate of one rule across presolve rounds.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PassGate {
    /// Input revisions when the rule last completed without yield; `None` while it has not run or
    /// its last run yielded.
    settled: Option<working::RevisionStamp>,
}

impl PassGate {
    /// A deterministic pass re-run on unchanged input repeats its last outcome, so it runs
    /// again only after it yielded or one of its `inputs` moved since it finished.
    pub(super) fn should_run(
        &self,
        round_idx: usize,
        inputs: working::InputMask,
        now: &working::RevisionStamp,
    ) -> bool {
        round_idx == 0
            || self
                .settled
                .is_none_or(|settled| now.changed_since(&settled, inputs))
    }

    /// Records a completed run that left the workspace at `now`.
    pub(super) fn record(&mut self, progressed: bool, now: working::RevisionStamp) {
        self.settled = (!progressed).then_some(now);
    }
}

/// One [`PassGate`] for every registered rule.
pub(super) type PassGates =
    enum_table::EnumTable<ablation::PresolveRuleId, PassGate, { ablation::PresolveRuleId::COUNT }>;

/// Round position and budget of one gated pass.
#[derive(Clone, Copy)]
pub(super) struct GatedPass<'a> {
    pub(super) ablation: &'a ablation::AblationOverrides,
    pub(super) round_idx: usize,
    pub(super) cap: u64,
}

/// Total [`enum_table::EnumTable`]-backed registry mapping every [`ablation::PresolveRuleId`] to its live pass.
pub struct PresolveRuleRegistry {
    rules: enum_table::EnumTable<
        ablation::PresolveRuleId,
        &'static dyn PresolveRule,
        { ablation::PresolveRuleId::COUNT },
    >,
}

impl Default for PresolveRuleRegistry {
    fn default() -> Self {
        Self::standard()
    }
}

impl PresolveRuleRegistry {
    /// Returns the canonical registry in [`ablation::PresolveRuleId`] dense index order.
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            rules: enum_table::EnumTable::new([
                &builtins::CLEAN_RULE,
                &builtins::INDICATOR_RULE,
                &builtins::TIGHTEN_COEFF_RULE,
                &builtins::PARALLEL_ROWS_RULE,
                &builtins::SUBST_EQ_RULE,
                &builtins::PARALLEL_COLS_RULE,
                &builtins::DUAL_FIX_RULE,
                &builtins::CLIQUE_RULE,
                &builtins::LINK_GUBS_RULE,
                &builtins::PROBING_RULE,
                &builtins::IMPLICATION_SCC_RULE,
                &builtins::TRIVIAL_COMPONENTS_RULE,
            ]),
        }
    }

    /// Looks up the live [`PresolveRule`] bound to `id`.
    pub fn get(
        &self,
        id: ablation::PresolveRuleId,
    ) -> Result<&'static dyn PresolveRule, record::PresolveError> {
        self.rules
            .get(id)
            .copied()
            .map_err(record::PresolveError::Invariant)
    }

    /// Iterates over all registered rules in canonical [`ablation::PresolveRuleId`] order.
    pub fn iter(&self) -> impl Iterator<Item = &'static dyn PresolveRule> + '_ {
        self.rules.iter().copied()
    }

    /// Dispatches rule `id` through its trait object while honoring `ablation`.
    ///
    /// Returns `Ok(None)` when `ablation` disables `id` (or scales its budget to zero).
    pub fn run_rule(
        &self,
        id: ablation::PresolveRuleId,
        working: &mut working::Working,
        ctx: &mut RuleContext<'_>,
        ablation: &ablation::AblationOverrides,
        base_sub_ticks: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Option<ReductionYield>, record::PresolveError> {
        self.run_rule_with_expiry(id, working, ctx, ablation, base_sub_ticks, clock)
            .map(|opt| opt.map(|(yld, _)| yld))
    }

    /// Runs `id` and reports whether the rule's execution frame expired before finishing.
    fn run_rule_with_expiry(
        &self,
        id: ablation::PresolveRuleId,
        working: &mut working::Working,
        ctx: &mut RuleContext<'_>,
        ablation: &ablation::AblationOverrides,
        base_sub_ticks: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Option<(ReductionYield, bool)>, record::PresolveError> {
        let component_id = ablation::ComponentId::Presolve(id);
        if !ablation.is_enabled(component_id) {
            return Ok(None);
        }
        let cap = ablation.apply_to_budget(component_id, base_sub_ticks);
        if cap == 0 {
            return Ok(None);
        }
        let rule = self.get(id)?;
        let mut frame = clock.push_frame_sub_ticks(cap);
        let outcome = rule.run(working, ctx, frame.clock_mut());
        let expired = frame.is_expired();
        let _elapsed = frame.finish();
        outcome.map(|yld| Some((yld, expired)))
    }

    /// Runs `id` and extracts its [`RuleStatus`] for round orchestration.
    pub(super) fn run_step(
        &self,
        id: ablation::PresolveRuleId,
        working: &mut working::Working,
        ctx: &mut RuleContext<'_>,
        ablation: &ablation::AblationOverrides,
        base_sub_ticks: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Option<RuleStatus>, record::PresolveError> {
        self.run_rule(id, working, ctx, ablation, base_sub_ticks, clock)
            .map(|opt| opt.map(|yld| yld.status))
    }

    /// Runs `id` unless its gate in `gates` holds it back, recording a completed run.
    ///
    /// Does not mark the gate settled when cancellation occurred or either the inner or outer
    /// clock frame expired before the rule finished.
    ///
    /// Returns `Ok(None)` when the gate or `pass.ablation` skips the rule.
    pub(super) fn run_gated_step(
        &self,
        id: ablation::PresolveRuleId,
        working: &mut working::Working,
        ctx: &mut RuleContext<'_>,
        gates: &mut PassGates,
        pass: GatedPass<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<RuleStatus>, record::PresolveError> {
        let gate = gates
            .get_mut(id)
            .map_err(record::PresolveError::Invariant)?;
        let inputs = self.get(id)?.input_mask();
        if !gate.should_run(pass.round_idx, inputs, &working.input_revisions()) {
            return Ok(None);
        }
        let Some((yld, inner_expired)) =
            self.run_rule_with_expiry(id, working, ctx, pass.ablation, pass.cap, clock)?
        else {
            return Ok(None);
        };
        let status = yld.status;
        if let RuleStatus::Completed { progressed } = status {
            let complete = !clock::CancelToken::any_cancelled(ctx.cancel)
                && !inner_expired
                && !clock.is_frame_expired();
            if progressed || complete {
                gate.record(progressed, working.input_revisions());
            }
        }
        Ok(Some(status))
    }
}

/// Runs the structural clique/GUB/probing/SCC sequence for one presolve round.
pub(super) fn run_structure_phase(
    registry: &PresolveRuleRegistry,
    ws: &mut working::Working,
    ctx: &mut RuleContext<'_>,
    ablation: &ablation::AblationOverrides,
    round_and_effort: (usize, u32),
    gates: &mut PassGates,
    clock: &mut clock::DetClock,
) -> Result<(bool, Option<record::Contradiction>), record::PresolveError> {
    builtins::run_structure_phase(registry, ws, ctx, ablation, round_and_effort, gates, clock)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::{clock, domain, problem, space};
    use milp_model::{ablation, policy};

    use crate::working;

    type Column = (bool, i64, i64, i64);
    type Row = (Vec<(usize, i64)>, u8, i64);

    fn problem(cols: &[Column], rows: &[Row], indicator: Row, card: usize) -> problem::Problem {
        let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let mut cost = Vec::new();
        let mut binaries = Vec::new();
        let ids: Vec<_> = cols
            .iter()
            .map(|&(integer, lo, span, c)| {
                let id = if integer {
                    b.add_integer(lo, lo + span).unwrap()
                } else {
                    b.add_continuous(lo, lo + span).unwrap()
                };
                if integer && (lo, span) == (0, 1) {
                    binaries.push(id);
                }
                cost.push((id, c));
                id
            })
            .collect();
        let range = |sense: u8, rhs| match sense % 3 {
            0 => domain::Range::AtMost(rhs),
            1 => domain::Range::AtLeast(rhs),
            _ => domain::Range::Equal(rhs),
        };
        let terms = |raw: &[(usize, i64)]| {
            let mut dense = vec![0_i64; ids.len()];
            for &(at, a) in raw {
                if let Some(slot) = dense.get_mut(at % ids.len()) {
                    *slot = a;
                }
            }
            let pairs = ids.iter().copied().zip(dense);
            pairs.filter(|&(_, a)| a != 0).collect::<Vec<_>>()
        };
        for (at, (raw, sense, rhs)) in (0_u32..).zip(rows) {
            let row = terms(raw);
            // The builder refuses a row no point in the boxes meets; the model goes without it.
            if !row.is_empty() {
                let _refused = b.add_linear_domain(row, range(*sense, *rhs), origin(at));
            }
        }
        let payload = terms(&indicator.0);
        if let Some(&trigger) = binaries.first()
            && !payload.is_empty()
            && payload.iter().all(|&(id, _)| id != trigger)
        {
            let _refused = b.add_indicator_domain(
                trigger,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                payload,
                range(indicator.1, indicator.2),
                origin(100),
            );
        }
        if card >= 2 && binaries.len() >= card {
            binaries.truncate(card);
            let sense = problem::constraint::CardinalitySense::AtMost;
            b.add_cardinality(binaries, sense, 1, origin(101)).unwrap();
        }
        b.objective(cost).unwrap();
        b.build().unwrap()
    }

    /// Two columns told apart only by one row: dropping that row's side changes nothing for the
    /// column merge, so its gate stays shut, while retiring the row makes them parallel.
    #[test]
    fn parallel_columns_wait_for_coefficients_and_ignore_sides() {
        let cols = [(true, 0, 3, 1), (true, 0, 3, 1)];
        let rows = [(vec![(0, 1), (1, 1)], 1, 2), (vec![(0, 2), (1, 1)], 0, 8)];
        let prob = problem(&cols, &rows, (Vec::new(), 0, 0), 0);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let mut cliques = None;
        let mut ctx = super::RuleContext {
            problem: &prob,
            policy: policy::PresolvePolicy::default(),
            acceptance: space::Acceptance::Every,
            cancel: None,
            clique_state: &mut cliques,
            decomposition: None,
        };
        let mut gates = super::PassGates::default();
        let ablation = ablation::AblationOverrides::default();
        let mut step = |round_idx, ws: &mut working::Working| {
            let pass = super::GatedPass {
                ablation: &ablation,
                round_idx,
                cap: u64::MAX / 4,
            };
            let id = ablation::PresolveRuleId::ParallelCols;
            super::PresolveRuleRegistry::standard()
                .run_gated_step(id, ws, &mut ctx, &mut gates, pass, &mut clk)
                .unwrap()
        };
        let idle = Some(super::RuleStatus::Completed { progressed: false });
        let merged = Some(super::RuleStatus::Completed { progressed: true });
        assert_eq!(step(0, &mut ws), idle);
        *ws.form.row_sides_mut(1).unwrap().upper = None;
        assert_eq!(step(1, &mut ws), None, "a side is not an input");
        assert!(ws.retire_row(1));
        assert_eq!(step(2, &mut ws), merged);
    }

    proptest! {
        /// A rule its gate holds back would find nothing: run it anyway, after every other rule
        /// has had the chance to change something its mask leaves out.
        #[test]
        fn a_gated_rule_would_yield_nothing(
            cols in prop::collection::vec(
                prop_oneof![
                    3 => (Just(true), Just(0_i64), Just(1_i64), -2..=2_i64),
                    2 => (any::<bool>(), -2..=1_i64, 0..=4_i64, -2..=2_i64),
                ],
                2..8,
            ),
            rows in prop::collection::vec(
                (prop::collection::vec((0..8_usize, -4..=4_i64), 1..5), 0..3_u8, -4..=8_i64),
                1..7,
            ),
            indicator in
                (prop::collection::vec((0..8_usize, -3..=3_i64), 0..3), 0..3_u8, -2..=4_i64),
            card in 0..4_usize,
        ) {
            let prob = problem(&cols, &rows, indicator, card);
            let registry = super::PresolveRuleRegistry::standard();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let mut cliques = None;
            let mut ctx = super::RuleContext {
                problem: &prob,
                policy: policy::PresolvePolicy::default(),
                acceptance: space::Acceptance::Every,
                cancel: None,
                clique_state: &mut cliques,
                decomposition: None,
            };
            let mut gates = super::PassGates::default();
            let ablation = ablation::AblationOverrides::default();
            for round in 0..5 {
                for id in ablation::PresolveRuleId::ALL {
                    let inputs = registry.get(id).unwrap().input_mask();
                    let gate = gates.get_mut(id).unwrap();
                    let held = !gate.should_run(round, inputs, &ws.input_revisions());
                    let status = registry
                        .run_step(id, &mut ws, &mut ctx, &ablation, u64::MAX / 4, &mut clk)
                        .unwrap();
                    let Some(super::RuleStatus::Completed { progressed }) = status else {
                        prop_assert!(!held, "{id:?} was held back from {status:?}");
                        return Ok(());
                    };
                    prop_assert!(!(held && progressed), "{id:?} was held back from progress");
                    gate.record(progressed, ws.input_revisions());
                }
            }
        }
    }

    #[test]
    fn gated_step_does_not_settle_when_cancelled_or_expired() {
        let cols = [(true, 0, 3, 1), (true, 0, 3, 1)];
        let rows = [(vec![(0, 1), (1, 1)], 1, 2), (vec![(0, 2), (1, 1)], 0, 8)];
        let prob = problem(&cols, &rows, (Vec::new(), 0, 0), 0);
        let id = ablation::PresolveRuleId::ParallelCols;
        let ablation = ablation::AblationOverrides::default();
        let registry = super::PresolveRuleRegistry::standard();
        let idle = Some(super::RuleStatus::Completed { progressed: false });

        // Cancelled token: must NOT settle the gate.
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let mut cliques = None;
        let cancel = clock::CancelToken::new();
        cancel.cancel();
        let mut ctx = super::RuleContext {
            problem: &prob,
            policy: policy::PresolvePolicy::default(),
            acceptance: space::Acceptance::Every,
            cancel: Some(&cancel),
            clique_state: &mut cliques,
            decomposition: None,
        };
        let mut gates = super::PassGates::default();
        let pass = super::GatedPass {
            ablation: &ablation,
            round_idx: 0,
            cap: u64::MAX / 4,
        };
        assert_eq!(
            registry
                .run_gated_step(id, &mut ws, &mut ctx, &mut gates, pass, &mut clk)
                .unwrap(),
            idle
        );
        assert!(gates.get(id).unwrap().settled.is_none());

        // Inner frame expired: must NOT settle the gate.
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let mut cliques = None;
        let mut ctx = super::RuleContext {
            problem: &prob,
            policy: policy::PresolvePolicy::default(),
            acceptance: space::Acceptance::Every,
            cancel: None,
            clique_state: &mut cliques,
            decomposition: None,
        };
        let mut gates = super::PassGates::default();
        let pass = super::GatedPass {
            ablation: &ablation,
            round_idx: 0,
            cap: 1,
        };
        assert_eq!(
            registry
                .run_gated_step(id, &mut ws, &mut ctx, &mut gates, pass, &mut clk)
                .unwrap(),
            idle
        );
        assert!(gates.get(id).unwrap().settled.is_none());

        // Normal completion: settles the gate and skips the next round on unchanged inputs.
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let mut cliques = None;
        let mut ctx = super::RuleContext {
            problem: &prob,
            policy: policy::PresolvePolicy::default(),
            acceptance: space::Acceptance::Every,
            cancel: None,
            clique_state: &mut cliques,
            decomposition: None,
        };
        let mut gates = super::PassGates::default();
        let pass0 = super::GatedPass {
            ablation: &ablation,
            round_idx: 0,
            cap: u64::MAX / 4,
        };
        assert_eq!(
            registry
                .run_gated_step(id, &mut ws, &mut ctx, &mut gates, pass0, &mut clk)
                .unwrap(),
            idle
        );
        assert!(gates.get(id).unwrap().settled.is_some());
        let pass1 = super::GatedPass {
            ablation: &ablation,
            round_idx: 1,
            cap: u64::MAX / 4,
        };
        assert_eq!(
            registry
                .run_gated_step(id, &mut ws, &mut ctx, &mut gates, pass1, &mut clk)
                .unwrap(),
            None
        );
    }

    #[test]
    fn registry_covers_every_presolve_rule_id_bijectively() {
        let registry = super::PresolveRuleRegistry::standard();
        let ids: Vec<_> = registry.iter().map(|rule| rule.id()).collect();
        assert_eq!(ids.as_slice(), ablation::PresolveRuleId::ALL.as_slice());
        for id in ablation::PresolveRuleId::ALL {
            let rule = registry.get(id).expect("rule registered");
            assert_eq!(rule.id(), id);
        }
        let mut ablation = ablation::AblationOverrides::default();
        ablation.disable(ablation::ComponentId::Presolve(
            ablation::PresolveRuleId::DualFix,
        ));
        assert!(!ablation.is_enabled(ablation::ComponentId::Presolve(
            ablation::PresolveRuleId::DualFix
        )));
    }
}
