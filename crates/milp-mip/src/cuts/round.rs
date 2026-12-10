//! Cutting-plane round orchestrator executing the canonical 9-family separation pipeline,
//! delta-synced pool replay, deterministic floor budgeting, and smooth ROI handoff.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::problem::objective;
use milp_core::space::node as space_node;
use milp_exact::number;

use crate::cuts::{
    cglp, clique, cut, flow, gomory, implied, knapsack, mir, pool, pool_select, scheduler,
    separate, settings, strong_cg, zerohalf,
};
use crate::lp_bridge::session;
use crate::policy;

/// Canonical execution order across all nine cutting-plane families.
pub const SEPARATION_ORDER: [cut::SeparatorSlot; 9] = [
    cut::SeparatorSlot::Knapsack,
    cut::SeparatorSlot::Mir,
    cut::SeparatorSlot::Clique,
    cut::SeparatorSlot::ZeroHalf,
    cut::SeparatorSlot::Flow,
    cut::SeparatorSlot::StrongCg,
    cut::SeparatorSlot::Gomory,
    cut::SeparatorSlot::Implied,
    cut::SeparatorSlot::Cglp,
];

/// Separation pass result detailing accepted cuts, pooled handles, deterministic work, and
/// per-family diagnostic counts.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutRoundOutcome {
    /// Newly separated cuts accepted by efficacy, dynamism, orthogonality, and budget filters.
    pub accepted: Vec<cut::Cut>,
    /// Generation-stamped pool handles for newly inserted accepted cuts.
    pub pool_refs: Vec<pool::StampedRowRef>,
    /// Pre-existing pool cuts violated at the current LP point (`>= min_violation`).
    pub pool_hits: Vec<pool::StampedRowRef>,
    /// Total deterministic work ticks consumed across all active families.
    pub work_spent: u64,
    /// Per-family generated-cut counts (before cross-family pool selection).
    pub generated_by_family: BTreeMap<cut::SeparatorSlot, usize>,
    /// Per-family deterministic work charged on `DetClock`.
    pub work_by_family: BTreeMap<cut::SeparatorSlot, u64>,
    /// Separation execution status (`Completed` or `Cancelled`).
    pub status: separate::SeparationStatus,
}

/// Relaxation state and scope inputs bundled for [`CutRound::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct CutRoundInput<'a> {
    /// Model problem and structure tables.
    pub model: separate::ModelContext<'a>,
    /// Current LP primal iterate, exact bound authorities, and optional incumbent reference.
    pub relaxation: separate::RelaxationState<'a>,
    /// Level and search-tree lineage scope.
    pub scope: separate::SeparationScope<'a>,
    /// Round cut, nonzero, and deterministic work limits.
    pub budget: scheduler::RoundBudget,
    /// Active family bitmask and settings.
    pub settings: settings::CutSettings,
    /// Cooperative cancellation flag.
    pub cancel: Option<&'a clock::CancelToken>,
}

impl<'a> CutRoundInput<'a> {
    /// Creates a [`CutRoundInput`] for one cutting-plane separation round.
    #[must_use]
    pub const fn new(
        model: separate::ModelContext<'a>,
        relaxation: separate::RelaxationState<'a>,
        scope: separate::SeparationScope<'a>,
        budget: scheduler::RoundBudget,
        settings: settings::CutSettings,
    ) -> Self {
        Self {
            model,
            relaxation,
            scope,
            budget,
            settings,
            cancel: None,
        }
    }

    /// Attaches a cooperative cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a clock::CancelToken>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Optional live LP session handle paired with [`gomory::TableauRowMapping`] for exact
/// Gomory separation inside a round.
pub struct TableauInput<'a, 'b> {
    /// Live LP session holding the settled basis and tableau.
    pub session: &'a mut session::LpSession,
    /// Mapping from appended dynamic cut row handles back to active pool cuts.
    pub mapping: &'a gomory::TableauRowMapping<'b>,
}

/// Orchestrates one deterministic cutting-plane separation round over `CutPool`.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutRound {
    policy: policy::CutsPolicy,
}

impl CutRound {
    /// Constructs a [`CutRound`] from [`policy::CutsPolicy`].
    #[must_use]
    pub const fn new(policy: policy::CutsPolicy) -> Self {
        Self { policy }
    }

    /// Returns the configured [`policy::CutsPolicy`].
    #[must_use]
    pub const fn policy(&self) -> policy::CutsPolicy {
        self.policy
    }

    /// Runs active families in [`SEPARATION_ORDER`] with deterministic family floor budgets,
    /// rejects any rank-1 candidate cut-bases missing proofs, filters via [`pool_select`],
    /// inserts accepted cuts into `cut_pool`, and records work onto `clock`.
    pub fn run(
        &self,
        input: CutRoundInput<'_>,
        active_cuts: &[separate::ActiveCutSnapshot<'_>],
        tableau: Option<TableauInput<'_, '_>>,
        cut_pool: &mut pool::CutPool,
        clock: &mut clock::DetClock,
    ) -> CutRoundOutcome {
        let min_pool_viol = input.settings.structural.min_violation.approximate();
        let pool_hits: Vec<pool::StampedRowRef> = cut_pool
            .collect_violated(
                input.relaxation.point,
                input.scope.level,
                input.scope.lineage,
                min_pool_viol,
            )
            .into_iter()
            .take(input.budget.cuts_remaining)
            .map(|(sref, _)| sref)
            .collect();

        if self.policy.enabled.is_off()
            || input.settings.policy.enabled.is_off()
            || input.budget.exhausted()
            || clock::CancelToken::any_cancelled(input.cancel)
        {
            let status = if clock::CancelToken::any_cancelled(input.cancel) {
                separate::SeparationStatus::Cancelled
            } else {
                separate::SeparationStatus::Completed
            };
            return CutRoundOutcome {
                accepted: Vec::new(),
                pool_refs: Vec::new(),
                pool_hits,
                work_spent: 0,
                generated_by_family: BTreeMap::new(),
                work_by_family: BTreeMap::new(),
                status,
            };
        }

        let context_mode = match input.scope.lineage {
            Some(lin) => scheduler::ContextMode::TreeNode {
                depth: u32::try_from(lin.len().saturating_sub(1)).unwrap_or(u32::MAX),
            },
            None => scheduler::ContextMode::Root,
        };
        let mut bases = separate::collect_base_inequalities(
            input.model.problem,
            input.relaxation.row_sides,
            input.model.problem.validity(),
        );
        // Only proven rank-1 active cuts enter multi-row base separation; `None` proofs are rejected.
        let cut_bases = separate::collect_cut_bases(active_cuts, input.scope);
        bases.extend(cut_bases);

        let controller = scheduler::CutLoopController::new(
            self.policy,
            context_mode,
            input.model.problem.constraints().linear_count().max(1),
            input.model.problem.columns().len().max(1),
            input.budget.work_remaining,
            None,
        );
        let budgets = controller
            .allocate_family_budgets(input.settings.families, input.budget.work_remaining);
        let cut_rate = u64::from(clock.weights().rate(clock::CounterFamily::Cut)).max(1);

        let mut raw_candidates = Vec::new();
        let mut generated_by_family: BTreeMap<cut::SeparatorSlot, usize> = BTreeMap::new();
        let mut work_by_family: BTreeMap<cut::SeparatorSlot, u64> = BTreeMap::new();
        let mut work_spent = 0_u64;
        let mut status = separate::SeparationStatus::Completed;
        let mut tableau_opt = tableau;

        for slot in SEPARATION_ORDER {
            if clock::CancelToken::any_cancelled(input.cancel) {
                status = separate::SeparationStatus::Cancelled;
                break;
            }
            if clock.is_frame_expired() {
                break;
            }
            if !input.settings.families.contains(slot) {
                continue;
            }
            let remaining_global = input.budget.work_remaining.saturating_sub(work_spent);
            if remaining_global == 0 {
                break;
            }
            let fam_sub_budget = budgets
                .get(&slot)
                .copied()
                .unwrap_or(scheduler::MIN_FAMILY_FLOOR_WORK)
                .min(remaining_global);
            if fam_sub_budget == 0 {
                continue;
            }
            let fam_budget = if fam_sub_budget >= cut_rate {
                fam_sub_budget / cut_rate
            } else if work_spent == 0 {
                1
            } else {
                0
            };
            if fam_budget == 0 {
                continue;
            }
            let env = separate::SeparationEnv::new(input.model, input.relaxation, input.scope)
                .with_control(separate::PassControl::new(
                    input.settings,
                    fam_budget,
                    input.cancel,
                ));

            let res = match slot {
                cut::SeparatorSlot::Knapsack => knapsack::separate(&env, &bases),
                cut::SeparatorSlot::Mir => mir::separate(&env, &bases),
                cut::SeparatorSlot::Clique => clique::separate(&env, &bases),
                cut::SeparatorSlot::ZeroHalf => zerohalf::separate(&env, &bases),
                cut::SeparatorSlot::Flow => flow::separate(&env, &bases),
                cut::SeparatorSlot::StrongCg => strong_cg::separate(&env, &bases),
                cut::SeparatorSlot::Gomory => {
                    if let Some(tab) = tableau_opt.as_mut() {
                        gomory::separate_session(tab.session, tab.mapping, &env)
                    } else {
                        separate::SeparationResult::completed(Vec::new(), 0)
                    }
                }
                cut::SeparatorSlot::Implied => implied::separate(&env, &bases),
                cut::SeparatorSlot::Cglp => cglp::separate(&env, &bases),
            };

            let w = res.work;
            clock.record(clock::CounterFamily::Cut, w);
            let w_sub = clock.weights().charge_for(clock::CounterFamily::Cut, w);
            work_spent = work_spent.saturating_add(w_sub);
            work_by_family.insert(slot, w_sub);
            generated_by_family.insert(slot, res.cuts.len());
            raw_candidates.extend(res.cuts);
            if res.status == separate::SeparationStatus::Cancelled {
                status = separate::SeparationStatus::Cancelled;
                break;
            }
        }

        let selected = pool_select::select_cuts(
            &pool_select::SelectionRequest::new(
                input.model.problem,
                input.relaxation.col_sides,
                input.relaxation.point,
                input.relaxation.incumbent_point,
                &input.settings,
                input.budget.cuts_remaining,
                input.budget.nnz_remaining,
            ),
            raw_candidates,
        );

        let mut pool_refs = Vec::with_capacity(selected.accepted.len());
        for c in &selected.accepted {
            if let Some(sref) = cut_pool.insert(c.clone()) {
                pool_refs.push(sref);
            }
        }

        CutRoundOutcome {
            accepted: selected.accepted,
            pool_refs,
            pool_hits,
            work_spent,
            generated_by_family,
            work_by_family,
            status,
        }
    }
}

/// Evaluates whether a [`scheduler::CutLoopController`] step should proceed after LP re-optimization.
#[must_use]
pub fn advance_loop(
    controller: &mut scheduler::CutLoopController,
    outcome: &CutRoundOutcome,
    new_bound: Option<&number::Rational>,
    incumbent_bound: Option<&number::Rational>,
) -> scheduler::CutLoopDecision {
    let nnz: usize = outcome.accepted.iter().map(cut::Cut::support).sum();
    let applied = outcome
        .accepted
        .len()
        .saturating_add(outcome.pool_hits.len());
    let cancelled = outcome.status == separate::SeparationStatus::Cancelled;

    controller.record_round(
        applied,
        nnz,
        outcome.work_spent,
        new_bound,
        incumbent_bound,
        cancelled,
    )
}

/// Reconciles active worker LP cut handles against global `cut_pool` validity at `(level, lineage)`
/// using P0-safe generation verification.
#[must_use]
pub fn sync_worker_pool_cuts(
    cut_pool: &pool::CutPool,
    worker_cuts: &mut Vec<pool::WorkerCutRecord>,
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> pool::WorkerSyncDelta {
    let desired = cut_pool.valid_stamped_refs(level, lineage);

    cut_pool.sync_worker_delta(worker_cuts, &desired)
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};

    use crate::cuts::{exact, pool, round, scheduler, separate, settings};
    use crate::kernel::{model, structure};
    use crate::policy;

    #[test]
    fn cut_round_converts_sub_tick_budget_to_raw_cut_units() {
        let mut b = builder::Builder::new();
        let xs: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear_domain(
            xs.iter().map(|&c| (c, 3)).collect(),
            domain::Range::AtLeast(7),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("lin");
        b.add_level(
            objective::Sense::Minimize,
            xs.iter().map(|&c| (c, 2)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let km = model::Model::from_problem(&prob).expect("km");
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let point = vec![0.45_f64; xs.len()];
        let cuts_pol = policy::CutsPolicy::default();
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);
        let mut cut_pool = pool::CutPool::with_capacity(64);

        let sub_tick_cap = 320_000_u64;
        let t0 = det.spent_sub_ticks();
        let out = round::CutRound::new(cuts_pol).run(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                scheduler::RoundBudget::new(16, 512, sub_tick_cap),
                cut_settings,
            ),
            &[],
            None,
            &mut cut_pool,
            &mut det,
        );
        let clock_spent = det.spent_sub_ticks().saturating_sub(t0);
        assert_eq!(clock_spent, out.work_spent);
        let sum_fam: u64 = out.work_by_family.values().sum();
        assert_eq!(sum_fam, out.work_spent);
        let cut_rate = u64::from(det.weights().rate(clock::CounterFamily::Cut));
        // Each family checks budget inside `separate`; sub-tick overrun must stay small relative to raw cap.
        assert!(
            clock_spent <= sub_tick_cap.saturating_add(cut_rate.saturating_mul(64)),
            "sub-tick overrun: spent={clock_spent}, cap={sub_tick_cap}, rate={cut_rate}"
        );
    }
}
