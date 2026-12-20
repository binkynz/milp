//! Cutting-plane round orchestrator executing the canonical 9-family separation pipeline,
//! delta-synced pool replay, deterministic floor budgeting, and smooth ROI handoff.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.

mod prep;

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::problem::{self, column, objective};
use milp_core::space::node as space_node;
use milp_model::ablation;
use milp_model::kernel::cut;
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use self::prep::{
    base_collect_ops, base_copy_ops, build_derived_vub_index, charge_round_work,
    collect_cut_bases_metered, is_unfixed_binary, len2_cut_signature, prioritize_bases_by_slack,
    project_facility_bases, side_sweep_ops,
};
use crate::control as scheduler;
use crate::env as separate;
use crate::exact;
use crate::families::gomory;
use crate::families::mir::aggr as mir_aggr;
use crate::pool;
use crate::pool::select as pool_select;
use crate::separator;
use crate::settings;

/// Canonical execution order across all nine cutting-plane families.
pub const SEPARATION_ORDER: [cut::SeparatorSlot; 9] = [
    cut::SeparatorSlot::Gomory,
    cut::SeparatorSlot::Knapsack,
    cut::SeparatorSlot::Mir,
    cut::SeparatorSlot::Clique,
    cut::SeparatorSlot::ZeroHalf,
    cut::SeparatorSlot::Flow,
    cut::SeparatorSlot::StrongCg,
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
    /// Total deterministic work sub-ticks consumed across pool scan, preparation, separation, and selection.
    pub work_spent: u64,
    /// Per-family generated-cut counts (before cross-family pool selection).
    pub generated_by_family: BTreeMap<cut::SeparatorSlot, usize>,
    /// Per-family deterministic work charged on `DetClock`.
    pub work_by_family: BTreeMap<cut::SeparatorSlot, u64>,
    /// Bitmask of configured families skipped due to structural formulation filters (not budget).
    pub structural_skipped_mask: u32,
    /// Separation execution status (`Completed` or `Cancelled`).
    pub status: separate::SeparationStatus,
    /// Hard separator or sink invariant error encountered during the round, if any.
    pub error: Option<separator::CutError>,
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
    /// Certification mode controlling whether un-provable or relaxed steps are skipped.
    pub certified: policy::CertifiedMode,
    /// Baseline problem nonzero count for affine active/pool NNZ guarding.
    pub orig_nnz: usize,
    /// Current total nonzeros across active LP dynamic cuts.
    pub active_lp_nnz: usize,
    /// Optional per-family disable flags and integer effort multipliers.
    pub ablation: Option<&'a ablation::AblationOverrides>,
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
            certified: policy::CertifiedMode::Off,
            orig_nnz: 0,
            active_lp_nnz: 0,
            ablation: None,
        }
    }

    /// Attaches a cooperative cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a clock::CancelToken>) -> Self {
        self.cancel = cancel;
        self
    }

    /// Sets the proof-checking / certificate emission mode for this round.
    #[must_use]
    pub const fn with_certified(mut self, certified: policy::CertifiedMode) -> Self {
        self.certified = certified;
        self
    }

    /// Attaches baseline problem nonzeros and current active LP dynamic-cut nonzeros for
    /// continuous affine+floor pool and active-LP NNZ guarding.
    #[must_use]
    pub const fn with_lp_footprint(mut self, orig_nnz: usize, active_lp_nnz: usize) -> Self {
        self.orig_nnz = orig_nnz;
        self.active_lp_nnz = active_lp_nnz;
        self
    }

    /// Attaches optional per-family ablation and effort-scaling overrides.
    #[must_use]
    pub const fn with_ablation(
        mut self,
        ablation: Option<&'a ablation::AblationOverrides>,
    ) -> Self {
        self.ablation = ablation;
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

    /// Runs active families in [`SEPARATION_ORDER`] using an ad-hoc controller,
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
        let context_mode = match input.scope.lineage {
            Some(lin) => scheduler::ContextMode::TreeNode {
                depth: u32::try_from(lin.len().saturating_sub(1)).unwrap_or(u32::MAX),
            },
            None => scheduler::ContextMode::Root,
        };
        let mut controller = scheduler::CutLoopController::new(
            self.policy,
            context_mode,
            input.model.problem.constraints().linear_count().max(1),
            input.model.problem.columns().len().max(1),
            input.budget.work_remaining,
            None,
        );
        if matches!(context_mode, scheduler::ContextMode::TreeNode { .. })
            && cut_pool.total_accepted() > 0
        {
            controller.seed_from_pool_history(cut_pool.accepted_by_slot());
        }

        self.run_with_controller(
            input,
            active_cuts,
            tableau,
            cut_pool,
            &mut controller,
            clock,
        )
    }

    /// Runs active families in [`SEPARATION_ORDER`] using an ad-hoc controller and explicit
    /// per-family [`ablation::AblationOverrides`].
    ///
    /// For persistent cross-round state with ablation, attach overrides via
    /// [`CutRoundInput::with_ablation`] and call [`Self::run_with_controller`].
    pub fn run_with_ablation(
        &self,
        input: CutRoundInput<'_>,
        active_cuts: &[separate::ActiveCutSnapshot<'_>],
        tableau: Option<TableauInput<'_, '_>>,
        cut_pool: &mut pool::CutPool,
        overrides: &ablation::AblationOverrides,
        clock: &mut clock::DetClock,
    ) -> CutRoundOutcome {
        self.run(
            input.with_ablation(Some(overrides)),
            active_cuts,
            tableau,
            cut_pool,
            clock,
        )
    }

    /// Runs active families in [`SEPARATION_ORDER`] with persistent cross-round `controller` yields
    /// and updates `controller` with per-family observations from the round.
    pub fn run_with_controller(
        &self,
        input: CutRoundInput<'_>,
        active_cuts: &[separate::ActiveCutSnapshot<'_>],
        tableau: Option<TableauInput<'_, '_>>,
        cut_pool: &mut pool::CutPool,
        controller: &mut scheduler::CutLoopController,
        clock: &mut clock::DetClock,
    ) -> CutRoundOutcome {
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
                pool_hits: Vec::new(),
                work_spent: 0,
                generated_by_family: BTreeMap::new(),
                work_by_family: BTreeMap::new(),
                structural_skipped_mask: 0,
                status,
                error: None,
            };
        }

        let mut work_spent = 0_u64;
        let scan_rate = u64::from(clock.weights().rate(clock::CounterFamily::Scan)).max(1);
        let probe_sub_budget = if input.scope.lineage.is_some() {
            (input.budget.work_remaining / 16).min(clock::DetClock::work_units_to_sub_ticks(16))
        } else {
            (input.budget.work_remaining / 8).min(clock::DetClock::work_units_to_sub_ticks(128))
        };
        let max_dormant_ops = (probe_sub_budget / scan_rate).max(1);
        let min_pool_viol = input.settings.structural.min_violation.approximate();
        let (pool_hits, pool_scan_ops) = cut_pool.probe_violated_budgeted(
            input.relaxation.point,
            input.scope.level,
            input.scope.lineage,
            min_pool_viol,
            input.budget.cuts_remaining,
            max_dormant_ops,
        );
        charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            pool_scan_ops,
            &mut work_spent,
        );

        let can_cache = input.scope.lineage.is_none();
        let prob_validity = input.model.problem.validity();
        let cut_rate = u64::from(clock.weights().rate(clock::CounterFamily::Cut)).max(1);
        let proj_op_limit = (input.budget.work_remaining / scan_rate / 4).max(64);
        let proj_needed = input
            .settings
            .families
            .contains(cut::SeparatorSlot::Knapsack)
            || input.settings.families.contains(cut::SeparatorSlot::Mir)
            || input.settings.families.contains(cut::SeparatorSlot::Flow);

        let mut local_bases: Vec<separate::BaseInequality> = Vec::new();
        let mut local_derived_vubs: Option<crate::vub::DerivedVubIndex> = None;

        let len2_sig = if can_cache {
            let static_hit = controller.round_cache.problem_validity == Some(prob_validity)
                && controller.round_cache.row_sides.as_slice() == input.relaxation.row_sides;
            charge_round_work(
                clock,
                clock::CounterFamily::Scan,
                side_sweep_ops(input.relaxation.row_sides.len()),
                &mut work_spent,
            );
            if !static_hit {
                let collected = separate::collect_base_inequalities(
                    input.model.problem,
                    input.relaxation.row_sides,
                    prob_validity,
                );
                charge_round_work(
                    clock,
                    clock::CounterFamily::Scan,
                    base_collect_ops(&collected, input.model.problem.constraints().len()),
                    &mut work_spent,
                );
                controller.round_cache.row_sides = input.relaxation.row_sides.to_vec();
                charge_round_work(
                    clock,
                    clock::CounterFamily::Scan,
                    side_sweep_ops(input.relaxation.row_sides.len()),
                    &mut work_spent,
                );
                controller.round_cache.problem_validity = Some(prob_validity);
                controller.round_cache.static_bases = collected;
                controller.round_cache.proj_ran = false;
                controller.round_cache.projected_bases.clear();
                controller.round_cache.combined_bases.clear();
                controller.round_cache.combined_sig = (0, 0);
                controller.round_cache.derived_vub_sig = None;
                controller.round_cache.derived_vubs = None;
                controller.round_cache.cons_presence = None;
            }

            if proj_needed && !clock.is_frame_expired() {
                let proj_hit = controller.round_cache.proj_ran
                    && controller.round_cache.col_sides.as_slice() == input.relaxation.col_sides
                    && controller.round_cache.scope_validity == Some(input.scope.validity);
                charge_round_work(
                    clock,
                    clock::CounterFamily::Scan,
                    side_sweep_ops(input.relaxation.col_sides.len()),
                    &mut work_spent,
                );
                if !proj_hit {
                    let proj_sub_budget = input.budget.work_remaining / 4;
                    let mut proj_frame = clock.push_frame_sub_ticks(proj_sub_budget);
                    let (projected, proj_ops) = project_facility_bases(
                        input.model.problem,
                        input.relaxation.col_sides,
                        &controller.round_cache.static_bases,
                        input.scope,
                        proj_op_limit,
                        input.cancel,
                    );
                    charge_round_work(
                        proj_frame.clock_mut(),
                        clock::CounterFamily::Scan,
                        proj_ops,
                        &mut work_spent,
                    );
                    let _ = proj_frame.finish();
                    if !clock::CancelToken::any_cancelled(input.cancel) {
                        controller.round_cache.col_sides = input.relaxation.col_sides.to_vec();
                        charge_round_work(
                            clock,
                            clock::CounterFamily::Scan,
                            side_sweep_ops(input.relaxation.col_sides.len()),
                            &mut work_spent,
                        );
                        controller.round_cache.scope_validity = Some(input.scope.validity);
                        controller.round_cache.projected_bases = projected;
                        controller.round_cache.proj_ran = true;
                        controller.round_cache.combined_bases.clear();
                        controller.round_cache.combined_sig = (0, 0);
                        controller.round_cache.derived_vub_sig = None;
                        controller.round_cache.derived_vubs = None;
                    }
                }
            }

            if controller.round_cache.combined_bases.is_empty()
                && (!controller.round_cache.static_bases.is_empty()
                    || !controller.round_cache.projected_bases.is_empty())
            {
                let mut combined = Vec::with_capacity(
                    controller
                        .round_cache
                        .static_bases
                        .len()
                        .saturating_add(controller.round_cache.projected_bases.len()),
                );
                combined.extend(controller.round_cache.static_bases.iter().cloned());
                combined.extend(controller.round_cache.projected_bases.iter().cloned());
                controller.round_cache.combined_sig = len2_cut_signature(&combined);
                // Deep copy of every base plus the signature sweep over the two-term bases.
                charge_round_work(
                    clock,
                    clock::CounterFamily::Scan,
                    base_copy_ops(&combined),
                    &mut work_spent,
                );
                controller.round_cache.combined_bases = combined;
            }
            controller.round_cache.combined_sig
        } else {
            let collected = separate::collect_base_inequalities(
                input.model.problem,
                input.relaxation.row_sides,
                prob_validity,
            );
            charge_round_work(
                clock,
                clock::CounterFamily::Scan,
                base_collect_ops(&collected, input.model.problem.constraints().len()),
                &mut work_spent,
            );
            local_bases = collected;
            if proj_needed && !clock.is_frame_expired() {
                let proj_sub_budget = input.budget.work_remaining / 4;
                let mut proj_frame = clock.push_frame_sub_ticks(proj_sub_budget);
                let (projected, proj_ops) = project_facility_bases(
                    input.model.problem,
                    input.relaxation.col_sides,
                    &local_bases,
                    input.scope,
                    proj_op_limit,
                    input.cancel,
                );
                charge_round_work(
                    proj_frame.clock_mut(),
                    clock::CounterFamily::Scan,
                    proj_ops,
                    &mut work_spent,
                );
                let _ = proj_frame.finish();
                local_bases.extend(projected);
            }
            len2_cut_signature(&local_bases)
        };

        let bases_mut: &mut [separate::BaseInequality] = if can_cache {
            controller.round_cache.combined_bases.as_mut_slice()
        } else {
            local_bases.as_mut_slice()
        };
        prioritize_bases_by_slack(bases_mut, input.relaxation.point);
        // Activity sweep over every base term, the comparison sort of the ranked bases, and the
        // in-place permutation; the active-cut list is swept once alongside.
        let slack_scan_ops = base_copy_ops(bases_mut)
            .saturating_add(exact::merge_ops(bases_mut.len()))
            .saturating_add(u64::try_from(active_cuts.len()).unwrap_or(0).div_ceil(4));
        charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            slack_scan_ops,
            &mut work_spent,
        );

        let bases: &[separate::BaseInequality] = if can_cache {
            controller.round_cache.combined_bases.as_slice()
        } else {
            local_bases.as_slice()
        };

        let derived_vub_hit = can_cache
            && controller.round_cache.derived_vub_sig == Some(len2_sig)
            && controller.round_cache.row_sides.as_slice() == input.relaxation.row_sides
            && controller.round_cache.col_sides.as_slice() == input.relaxation.col_sides
            && controller.round_cache.scope_validity == Some(input.scope.validity)
            && controller.round_cache.derived_vubs.is_some();
        if derived_vub_hit {
            charge_round_work(
                clock,
                clock::CounterFamily::Scan,
                side_sweep_ops(
                    input
                        .relaxation
                        .row_sides
                        .len()
                        .saturating_add(input.relaxation.col_sides.len()),
                )
                .max(1),
                &mut work_spent,
            );
        } else if !clock.is_frame_expired() {
            let mut vub_frame = clock.push_frame_sub_ticks(input.budget.work_remaining);
            let built_opt = build_derived_vub_index(
                &input,
                bases,
                scan_rate,
                vub_frame.clock_mut(),
                &mut work_spent,
            );
            let _ = vub_frame.finish();
            if let Some(built) = built_opt {
                if can_cache {
                    controller.round_cache.row_sides = input.relaxation.row_sides.to_vec();
                    controller.round_cache.col_sides = input.relaxation.col_sides.to_vec();
                    charge_round_work(
                        clock,
                        clock::CounterFamily::Scan,
                        side_sweep_ops(
                            input
                                .relaxation
                                .row_sides
                                .len()
                                .saturating_add(input.relaxation.col_sides.len()),
                        ),
                        &mut work_spent,
                    );
                    controller.round_cache.scope_validity = Some(input.scope.validity);
                    controller.round_cache.derived_vub_sig = Some(len2_sig);
                    controller.round_cache.derived_vubs = Some(built);
                } else {
                    local_derived_vubs = Some(built);
                }
            }
        }
        let derived_vubs_ref: Option<&crate::vub::DerivedVubIndex> = if can_cache {
            controller.round_cache.derived_vubs.as_ref()
        } else {
            local_derived_vubs.as_ref()
        };

        let mut generated_by_family: BTreeMap<cut::SeparatorSlot, usize> = BTreeMap::new();
        let mut work_by_family: BTreeMap<cut::SeparatorSlot, u64> = BTreeMap::new();
        let mut status = separate::SeparationStatus::Completed;
        let mut tableau_opt = tableau;
        let mut eff_families = if tableau_opt.is_some() && controller.allows_gomory() {
            input.settings.families
        } else {
            input.settings.families.without(cut::SeparatorSlot::Gomory)
        };
        let total_cols = input.model.problem.columns().len();
        let mut int_cols = 0_usize;
        let mut has_unfixed_int = false;
        let mut has_unfixed_binary = false;
        let mut has_non_binary_unfixed = false;
        for (cid, col) in input.model.problem.columns().iter() {
            let is_int = col.integrality() == problem::column::Integrality::Integer;
            if is_int {
                int_cols = int_cols.saturating_add(1);
            }
            let is_fixed = input
                .relaxation
                .col_sides
                .get(cid.slot())
                .and_then(|s| s.exact_lower().zip(s.exact_upper()))
                .is_some_and(|(lo, hi)| lo == hi);
            if is_fixed {
                continue;
            }
            if is_int {
                has_unfixed_int = true;
            }
            if is_unfixed_binary(input.model.problem, input.relaxation.col_sides, cid) {
                has_unfixed_binary = true;
            } else {
                has_non_binary_unfixed = true;
            }
        }
        let has_vubs = crate::vub::iter_all_vubs(input.model.problem, &input.model.structure.vubs)
            .next()
            .is_some()
            || derived_vubs_ref.is_some_and(|d| d.has_any(input.model.problem));
        let has_implications_or_cliques = !input.model.structure.implications.edges().is_empty()
            || !input.model.structure.cliques.records().is_empty()
            || !input.model.structure.gubs.links().is_empty();
        let mut nonunit_scanned = 0_usize;
        let has_nonunit_int_base = bases.iter().any(|base| {
            nonunit_scanned = nonunit_scanned.saturating_add(base.derivation.len());
            base.derivation.terms().any(|(c, a)| {
                a.abs() >= 2
                    && input
                        .model
                        .problem
                        .columns()
                        .get(c)
                        .is_some_and(|col| col.integrality() == column::Integrality::Integer)
            })
        });

        if int_cols == 0 || !has_unfixed_int {
            eff_families = settings::FamilyMask::new(0);
        } else {
            if !has_unfixed_binary {
                eff_families = eff_families
                    .without(cut::SeparatorSlot::Knapsack)
                    .without(cut::SeparatorSlot::Clique)
                    .without(cut::SeparatorSlot::Flow)
                    .without(cut::SeparatorSlot::Implied);
            } else if !has_non_binary_unfixed && !has_vubs {
                eff_families = eff_families.without(cut::SeparatorSlot::Flow);
            }
            if !has_nonunit_int_base {
                eff_families = eff_families.without(cut::SeparatorSlot::StrongCg);
            }
            if !has_vubs && !has_implications_or_cliques {
                eff_families = eff_families.without(cut::SeparatorSlot::Implied);
            }
        }
        if let Some(overrides) = input.ablation {
            for slot in cut::SeparatorSlot::ALL {
                let comp_id = ablation::ComponentId::Cut(separator::slot_to_family(slot));
                if !overrides.is_enabled(comp_id) {
                    eff_families = eff_families.without(slot);
                }
            }
        }
        // Column classification sweep plus the base-term sweep for a non-unit integer coefficient.
        let col_scan_ops = u64::try_from(total_cols)
            .unwrap_or(0)
            .div_ceil(8)
            .saturating_add(u64::try_from(nonunit_scanned.div_ceil(4)).unwrap_or(u64::MAX));
        charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            col_scan_ops,
            &mut work_spent,
        );
        let int_ratio_ppm = int_cols
            .saturating_mul(1_000_000)
            .checked_div(total_cols)
            .and_then(|v| u64::try_from(v).ok())
            .map_or(0, |v| v.min(1_000_000));
        let initial_budgets = controller.allocate_family_budgets_in_round(
            eff_families,
            eff_families,
            input.budget.work_remaining,
            int_ratio_ppm,
        );
        let cons_needed = input.scope.lineage.is_none()
            && has_non_binary_unfixed
            && controller.round_cache.cons_presence
                != Some(scheduler::ConservationPresence::Absent)
            && (eff_families.contains(cut::SeparatorSlot::Knapsack)
                || eff_families.contains(cut::SeparatorSlot::Mir)
                || eff_families.contains(cut::SeparatorSlot::StrongCg))
            && !clock::CancelToken::any_cancelled(input.cancel)
            && !clock.is_frame_expired();
        let bases_with_conservation = if cons_needed {
            let cons_sub_budget = input.budget.work_remaining / 8;
            let cons_op_budget = cons_sub_budget / scan_rate;
            if cons_op_budget > 0 {
                let mut cons_frame = clock.push_frame_sub_ticks(input.budget.work_remaining);
                let mut cons_env =
                    separate::SeparationEnv::new(input.model, input.relaxation, input.scope)
                        .with_control(separate::PassControl::new(
                            input.settings,
                            cons_op_budget,
                            input.cancel,
                        ))
                        .with_certified(input.certified);
                if let Some(derived) = derived_vubs_ref {
                    cons_env = cons_env.with_derived_vubs(derived);
                }
                let mut cons_ops = 0_u64;
                let cons_res = mir_aggr::collect_conservation_chain_bases(
                    &cons_env,
                    bases,
                    &mut cons_ops,
                    cons_op_budget,
                );
                if can_cache && cons_res.presence.is_some() {
                    controller.round_cache.cons_presence = cons_res.presence;
                }
                charge_round_work(
                    cons_frame.clock_mut(),
                    clock::CounterFamily::Scan,
                    cons_ops,
                    &mut work_spent,
                );
                let out = (!cons_res.bases.is_empty()).then(|| {
                    let copy_ops = base_copy_ops(bases).max(1);
                    charge_round_work(
                        cons_frame.clock_mut(),
                        clock::CounterFamily::Scan,
                        copy_ops,
                        &mut work_spent,
                    );
                    let mut combined =
                        Vec::with_capacity(cons_res.bases.len().saturating_add(bases.len()));
                    combined.extend(cons_res.bases);
                    combined.extend(bases.iter().cloned());
                    combined
                });
                let _ = cons_frame.finish();
                out
            } else {
                None
            }
        } else {
            None
        };

        let mut remaining_families = eff_families;
        let mut starved_families = settings::FamilyMask::new(0);
        let mut sep_work_spent = 0_u64;
        let mut round_budget = separator::CutPassBudget::new(
            input.budget.cuts_remaining,
            input.budget.nnz_remaining,
            input.budget.work_remaining,
        );
        let mut round_error: Option<separator::CutError> = None;
        let sep_table = separator::builtin_separators();
        let mut cand_sink = separator::CandidateSink::new(input.certified)
            .with_limits(input.budget.cuts_remaining, input.budget.nnz_remaining);
        let mut round_frame = clock.push_frame_sub_ticks(input.budget.work_remaining);
        let round_clock = round_frame.clock_mut();

        // Active rank-1 cuts are fed only to ZeroHalf so cut rows never flood MIR/Flow/Implied/Cglp
        // or invalidate the static derived-VUB cache across rounds.
        let bases_with_cuts = if input.scope.lineage.is_none()
            && !matches!(input.certified, policy::CertifiedMode::Vipr)
            && eff_families.contains(cut::SeparatorSlot::ZeroHalf)
            && !active_cuts.is_empty()
            && !clock::CancelToken::any_cancelled(input.cancel)
            && !round_clock.is_frame_expired()
        {
            let cut_base_budget = input.budget.work_remaining.saturating_sub(sep_work_spent) / 4;
            let cut_bases = collect_cut_bases_metered(
                active_cuts,
                input.scope,
                input.relaxation.point,
                cut_base_budget,
                input.cancel,
                round_clock,
                &mut sep_work_spent,
            );
            work_spent = work_spent.saturating_add(sep_work_spent);
            (!cut_bases.is_empty()).then(|| {
                // Deep copy of every base (terms and row premises) ahead of the cut-row bases.
                let copy_ops = base_copy_ops(bases).max(1);
                let mut copy_sub = 0_u64;
                charge_round_work(
                    round_clock,
                    clock::CounterFamily::Scan,
                    copy_ops,
                    &mut copy_sub,
                );
                sep_work_spent = sep_work_spent.saturating_add(copy_sub);
                work_spent = work_spent.saturating_add(copy_sub);
                let mut combined = bases.to_vec();
                combined.extend(cut_bases);
                combined
            })
        } else {
            None
        };

        let structural_skipped_mask = input.settings.families.bits() & !eff_families.bits();
        for slot in controller.separation_order() {
            if clock::CancelToken::any_cancelled(input.cancel) {
                status = separate::SeparationStatus::Cancelled;
                break;
            }
            if round_clock.is_frame_expired() {
                break;
            }
            if !eff_families.contains(slot) {
                continue;
            }
            let remaining_global = round_budget.work_cap();
            if remaining_global == 0
                || round_budget.remaining_cuts() == 0
                || round_budget.remaining_nnz() == 0
            {
                break;
            }
            let budgets = controller.allocate_family_budgets_in_round(
                remaining_families,
                eff_families,
                remaining_global,
                int_ratio_ppm,
            );
            remaining_families = remaining_families.without(slot);
            let initial_share = initial_budgets.get(&slot).copied().unwrap_or(0);
            let redist_cap = match slot {
                cut::SeparatorSlot::Cglp | cut::SeparatorSlot::Implied => initial_share,
                _ => initial_share.saturating_add(initial_share / 4),
            }
            .max(controller.funding_floor(slot));
            let base_fam_sub_budget = budgets
                .get(&slot)
                .copied()
                .unwrap_or(0)
                .min(redist_cap)
                .min(remaining_global);
            let family = separator::slot_to_family(slot);
            let fam_sub_budget = match input.ablation {
                Some(overrides) => overrides
                    .apply_to_budget(ablation::ComponentId::Cut(family), base_fam_sub_budget)
                    .min(remaining_global),
                None => base_fam_sub_budget,
            };
            if fam_sub_budget == 0 {
                continue;
            }
            let fam_budget = if fam_sub_budget >= cut_rate {
                fam_sub_budget / cut_rate
            } else if remaining_global >= cut_rate {
                1
            } else {
                0
            };
            if fam_budget == 0 {
                continue;
            }
            let mut env = separate::SeparationEnv::new(input.model, input.relaxation, input.scope)
                .with_control(separate::PassControl::new(
                    input.settings,
                    fam_budget,
                    input.cancel,
                ))
                .with_certified(input.certified);
            if let Some(derived) = derived_vubs_ref {
                env = env.with_derived_vubs(derived);
            }
            let sep_bases = match slot {
                cut::SeparatorSlot::ZeroHalf => bases_with_cuts.as_deref().unwrap_or(bases),
                cut::SeparatorSlot::Knapsack
                | cut::SeparatorSlot::Mir
                | cut::SeparatorSlot::StrongCg => {
                    bases_with_conservation.as_deref().unwrap_or(bases)
                }
                _ => bases,
            };

            let sep = match sep_table.get(family) {
                Ok(entry) => *entry,
                Err(_) => {
                    round_error = Some(separator::CutError::UnknownFamily {
                        index: family.index(),
                    });
                    break;
                }
            };
            let mut fam_pass_budget = separator::CutPassBudget::new(
                round_budget.remaining_cuts(),
                round_budget.remaining_nnz(),
                fam_sub_budget,
            );
            let mut view =
                separator::SeparatorView::new(&env, sep_bases).with_tableau(tableau_opt.as_mut());
            let sep_out =
                match sep.separate(&mut view, &mut fam_pass_budget, &mut cand_sink, round_clock) {
                    Ok(out) => out,
                    Err(err) => {
                        round_error = Some(err);
                        break;
                    }
                };

            round_budget.consume_work(sep_out.work_sub_ticks);
            round_budget.consume_cuts(sep_out.emitted_cuts, sep_out.emitted_nnz);
            sep_work_spent = sep_work_spent.saturating_add(sep_out.work_sub_ticks);
            work_spent = work_spent.saturating_add(sep_out.work_sub_ticks);
            work_by_family.insert(slot, sep_out.work_sub_ticks);
            if sep_out.emitted_cuts == 0 && sep_out.raw_work >= fam_budget {
                starved_families = starved_families.with(slot);
            }
            generated_by_family.insert(slot, sep_out.emitted_cuts);
            if sep_out.status == separate::SeparationStatus::Cancelled {
                status = separate::SeparationStatus::Cancelled;
                break;
            }
        }
        let raw_candidates = cand_sink.into_cuts();

        let density = controller.density_control();
        let mut sel_settings = input.settings;
        if density.min_efficacy() > sel_settings.knapsack.min_efficacy.approximate() {
            let eff_ppm = (density.min_efficacy() * 1_000_000.0).round() as i128;
            if let Some(val) = problem::value::Value::ratio(eff_ppm.max(1), 1_000_000) {
                sel_settings.knapsack.min_efficacy = val;
            }
        }
        if density.min_efficacy() > sel_settings.structural.min_efficacy.approximate() {
            let eff_ppm = (density.min_efficacy() * 1_000_000.0).round() as i128;
            if let Some(val) = problem::value::Value::ratio(eff_ppm.max(1), 1_000_000) {
                sel_settings.structural.min_efficacy = val;
            }
        }
        if density.max_cosine_scale() < 1.0 {
            let base_ortho = f64::from(sel_settings.policy.min_ortho_per_mille.get()) / 1_000.0;
            let base_sim = 1.0 - base_ortho;
            let min_sim = base_sim.min(0.75);
            let scaled_sim = (base_sim * density.max_cosine_scale()).max(min_sim);
            let new_ortho_pm = ((1.0 - scaled_sim) * 1_000.0).round().clamp(0.0, 1_000.0) as u32;
            sel_settings.policy.min_ortho_per_mille = policy::PerMille::const_clamped(new_ortho_pm);
        }
        let cuts_budget = if input.budget.cuts_remaining == 0 {
            0
        } else {
            let scaled = u64::try_from(input.budget.cuts_remaining)
                .unwrap_or(u64::MAX)
                .saturating_mul(u64::from(density.round_cap_scale_milli()))
                / 1_000;
            usize::try_from(scaled).unwrap_or(usize::MAX).max(1)
        };

        let cand_nnz_ops = raw_candidates
            .iter()
            .map(|c| u64::try_from(c.support()).unwrap_or(1).div_ceil(4).max(1))
            .fold(0_u64, u64::saturating_add);
        let mut sel_req = pool_select::SelectionRequest::new(
            input.model.problem,
            input.relaxation.col_sides,
            input.relaxation.point,
            input.relaxation.incumbent_point,
            &sel_settings,
            cuts_budget,
            input.budget.nnz_remaining,
        )
        .with_level(input.scope.level)
        .with_active_cuts(active_cuts)
        .with_cut_pool(Some(cut_pool))
        .with_pool_dedup_scope(pool_select::PoolDedupScope::ActiveOnly)
        .with_certified(input.certified)
        .with_lineage(input.scope.lineage);
        if input.orig_nnz > 0 || input.active_lp_nnz > 0 {
            sel_req = sel_req.with_active_lp_footprint(input.orig_nnz, input.active_lp_nnz);
        }
        let selected = pool_select::select_cuts(&sel_req, raw_candidates);
        let select_ops = cand_nnz_ops.saturating_add(selected.work_ops);
        charge_round_work(
            round_clock,
            clock::CounterFamily::Scan,
            select_ops,
            &mut work_spent,
        );
        let _ = round_frame.finish();

        for (old_rref, new_cut) in selected.replaced_pool_refs {
            let _ = cut_pool.update_in_place(old_rref, new_cut);
        }

        let mut pool_budget = separator::CutPassBudget::new(
            input.budget.cuts_remaining,
            input.budget.nnz_remaining,
            round_budget.work_cap(),
        );
        let mut pool_sink =
            separator::PoolCutSink::new(cut_pool, &mut pool_budget, selected.accepted.len());
        for c in selected.accepted {
            if let Err(err) =
                <separator::PoolCutSink<'_> as separator::CutSink>::push_cut(&mut pool_sink, c)
            {
                round_error = Some(err);
                break;
            }
        }
        let (accepted, pool_refs, accepted_rrefs) = pool_sink.finish();
        for c in selected.unselected_valid {
            if cut_pool.len() >= cut_pool.capacity() {
                break;
            }
            let _ = cut_pool.insert_dormant(c);
        }
        let nnz_cap = pool_select::pool_nnz_cap(input.orig_nnz);
        if cut_pool.total_nnz() > nnz_cap {
            let purge_ops = cut_pool.purge_dormant_to_nnz_cap(
                nnz_cap,
                Some(input.relaxation.point),
                &accepted_rrefs,
            );
            if purge_ops > 0 {
                charge_round_work(
                    clock,
                    clock::CounterFamily::Scan,
                    purge_ops,
                    &mut work_spent,
                );
            }
        }

        controller.set_starved_families(starved_families);
        controller.observe_round_families(&generated_by_family, &accepted, &work_by_family);

        CutRoundOutcome {
            accepted,
            pool_refs,
            pool_hits,
            work_spent,
            generated_by_family,
            work_by_family,
            structural_skipped_mask,
            status,
            error: round_error,
        }
    }
}

/// Reconciles active worker LP cut handles against global `cut_pool` validity at `(level, lineage)`
/// using generation-verified validity checking.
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

/// Classifies whether an active LP dynamic cut is slack at `(primals, basis_status)`.
#[must_use]
pub fn is_active_cut_slack(
    cut_obj: &cut::Cut,
    primals: &[f64],
    basis_status: Option<basis::BasisStatus>,
) -> bool {
    if basis_status == Some(basis::BasisStatus::Basic) {
        return true;
    }
    let slack = (cut_obj.upper() as f64) - cut_obj.activity(primals);
    slack.is_finite() && slack > 1e-5
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure};
    use milp_model::policy;

    use crate::control as scheduler;
    use crate::control::round;
    use crate::env as separate;
    use crate::exact;
    use crate::pool;
    use crate::settings;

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
        assert!(sum_fam <= out.work_spent);
        assert!(out.work_spent > sum_fam);
        let cut_rate = u64::from(det.weights().rate(clock::CounterFamily::Cut));
        // Each family checks budget inside `separate`; sub-tick overrun must stay small relative to raw cap.
        assert!(
            clock_spent <= sub_tick_cap.saturating_add(cut_rate.saturating_mul(64)),
            "sub-tick overrun: spent={clock_spent}, cap={sub_tick_cap}, rate={cut_rate}"
        );
    }

    #[test]
    fn prioritize_bases_defers_two_var_rows_behind_tight_multi_var_constraints() {
        let mut b = builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        // Two-var tight row (len == 2, slack == 0)
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("pair");
        // Multi-var tight row (len == 4, slack == 0)
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            domain::Range::AtMost(2),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("quad");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let mut bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let point = vec![0.5_f64; 4];

        super::prep::prioritize_bases_by_slack(&mut bases, &point);
        assert_eq!(bases.len(), 2);
        assert_eq!(bases.first().map(|base| base.derivation.len()), Some(4));
        assert_eq!(bases.get(1).map(|base| base.derivation.len()), Some(2));
    }

    #[test]
    fn cut_round_with_controller_caches_derived_vubs_across_rounds_and_prices_scan() {
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_linear_domain(
            vec![(x, 1), (y, -4)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vub");
        b.add_linear_domain(
            vec![(x, 1), (y, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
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
        let point = [0.5_f64, 2.0_f64];
        let cuts_pol = policy::CutsPolicy::default();
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);
        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut ctrl = scheduler::CutLoopController::new(
            cuts_pol,
            scheduler::ContextMode::Root,
            2,
            2,
            clock::DetClock::work_units_to_sub_ticks(8_192),
            None,
        );
        let round_driver = round::CutRound::new(cuts_pol);
        let budget =
            scheduler::RoundBudget::new(16, 256, clock::DetClock::work_units_to_sub_ticks(8_192));

        let out0 = round_driver.run_with_controller(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                budget,
                cut_settings,
            ),
            &[],
            None,
            &mut cut_pool,
            &mut ctrl,
            &mut det,
        );
        assert!(out0.work_spent > 0);
        assert!(!out0.accepted.is_empty());

        let scan_before = det.stats().get(clock::CounterFamily::Scan);
        let _out1 = round_driver.run_with_controller(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                budget,
                cut_settings,
            ),
            &[],
            None,
            &mut cut_pool,
            &mut ctrl,
            &mut det,
        );
        let scan_after = det.stats().get(clock::CounterFamily::Scan);
        assert!(
            scan_after > scan_before,
            "second round must charge Scan ticks for cached DerivedVubIndex lookup and slack scan"
        );
    }

    #[test]
    fn lp_pressure_scales_ortho_cosine_from_075_toward_05625() {
        let mut b = builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2), (x2, 2)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let st = structure::Structure::new();
        let point = [0.6_f64, 0.6_f64, 0.6_f64];
        let cuts_pol = policy::CutsPolicy::default();
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);
        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let root_lp = clock::DetClock::work_units_to_sub_ticks(8_192);
        let mut ctrl = scheduler::CutLoopController::new(
            cuts_pol,
            scheduler::ContextMode::Root,
            1,
            3,
            root_lp,
            None,
        );
        // Push rolling LP resolve work above 4x baseline to engage max LP pressure (0.75 cosine scale).
        let huge_lp = clock::DetClock::work_units_to_sub_ticks(200_000);
        let _ = ctrl.record_round_with_roi_work(1, 3, (1_000, 1_000 + huge_lp), None, None, false);
        assert!((ctrl.density_control().max_cosine_scale() - 0.75).abs() < 1e-9);
        let round_driver = round::CutRound::new(cuts_pol);
        let out = round_driver.run_with_controller(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                scheduler::RoundBudget::new(
                    16,
                    256,
                    clock::DetClock::work_units_to_sub_ticks(8_192),
                ),
                cut_settings,
            ),
            &[],
            None,
            &mut cut_pool,
            &mut ctrl,
            &mut det,
        );
        let _ = r0;
        assert!(!out.accepted.is_empty());
    }

    #[test]
    fn cut_round_merges_structure_vubs_with_derived_vubs_when_non_empty() {
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().expect("y0");
        let y1 = b.add_binary().expect("y1");
        let x = b.add_continuous(0, 100).expect("x");
        // Static structure VUB: x <= 4*y0
        b.add_linear_domain(
            vec![(x, 1), (y0, -4)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vub0");
        // Non-divisible VUB only captured by DerivedVubIndex: 2*x - 3*y1 <= 3 => x <= 2*y1 + 2
        b.add_linear_domain(
            vec![(x, 2), (y1, -3)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("vub1");
        // Main constraint violated unless derived VUB is used: x + y1 >= 3
        b.add_linear_domain(
            vec![(x, 1), (y1, 1)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y0, 1), (y1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut st = structure::Structure::extract_from_model(&km, &mut det);
        assert_eq!(st.vubs.entries_of(x).len(), 2);
        // Strip non-divisible entry from `st.vubs` so only `x <= 4*y0` remains statically,
        // proving `CutRound` still runs `DerivedVubIndex::from_bases` and merges `vub1`.
        let mut partial_vubs = structure::VubTable::new();
        if let Some(first_vub) = st.vubs.entries_of(x).first().copied() {
            partial_vubs.insert(first_vub);
        }
        st.vubs = partial_vubs;
        assert_eq!(st.vubs.entries_of(x).len(), 1);

        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 0.5_f64, 1.5_f64];
        let cuts_pol = policy::CutsPolicy::default();
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);
        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut ctrl = scheduler::CutLoopController::new(
            cuts_pol,
            scheduler::ContextMode::Root,
            3,
            3,
            clock::DetClock::work_units_to_sub_ticks(8_192),
            None,
        );
        let round_driver = round::CutRound::new(cuts_pol);
        let budget =
            scheduler::RoundBudget::new(16, 256, clock::DetClock::work_units_to_sub_ticks(8_192));

        let _out = round_driver.run_with_controller(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                budget,
                cut_settings,
            ),
            &[],
            None,
            &mut cut_pool,
            &mut ctrl,
            &mut det,
        );

        let cached = ctrl
            .round_cache
            .derived_vubs
            .as_ref()
            .expect("derived_vubs cached");
        assert!(
            cached.table.entries_of(x).len() >= 2,
            "expected merged structure + derived VUBs on x, got {}",
            cached.table.entries_of(x).len()
        );
    }

    #[test]
    fn cut_round_feeds_rank_one_cut_bases_only_to_zero_half_and_keeps_pool_refs_aligned() {
        use milp_core::row_origin;
        use milp_model::kernel::{cut, cut_proof as cp};

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        let _r1 = b
            .add_linear_domain(
                vec![(x0, 1), (x1, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r1");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        // Active rank-1 cut `5*x0 + 5*x1 <= 4` has slack 0.20 at `[0.38, 0.38]`.
        // Combined with `_r1` (`x0 + x1 <= 1`, slack 0.24), ZeroHalf yields a rank-2 cut
        // (`3*x0 + 3*x1 <= 2`, simplified to `x0 + x1 <= 0`), whereas Mir must not see it.
        let rank1_proof = cp::CutProof {
            validity: prob.validity(),
            evidence: cp::ProofEvidence::Combined(cp::CombinedProof {
                rows: vec![(cp::RowPremise::problem(r0, domain::Side::Upper, 2, 5), 1)],
                columns: Vec::new(),
                divisor: 1,
                round: cp::RoundMode::Exact,
            }),
        };
        let active_cut = cut::Cut::new(
            cut::SeparatorSlot::Gomory,
            vec![(x0, 5), (x1, 5)],
            4,
            rank1_proof,
        )
        .expect("active_cut");
        let active_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
        let active_snaps = [separate::ActiveCutSnapshot::new(
            active_ref,
            Some(&active_cut),
            Some(active_cut.proof()),
            active_cut.validity(),
        )];

        let point = [0.38_f64, 0.38_f64];
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        // Mir must NOT separate rank-2 cuts from `active_cut`.
        let mut mir_pol = policy::CutsPolicy::default();
        mir_pol.family_bits = 1_u32 << cut::SeparatorSlot::Mir.bit();
        let mut mir_pool = pool::CutPool::with_capacity(16);
        let out_mir = round::CutRound::new(mir_pol).run(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                scheduler::RoundBudget::new(
                    16,
                    256,
                    clock::DetClock::work_units_to_sub_ticks(8_192),
                ),
                settings::CutSettings::from_policy(mir_pol),
            ),
            &active_snaps,
            None,
            &mut mir_pool,
            &mut det,
        );
        assert!(
            !out_mir.accepted.iter().any(|c| !c.proof().is_rank_one()),
            "Mir must not consume active cut bases"
        );

        // ZeroHalf DOES consume capped rank-1 cut bases and separates the rank-2 cut.
        let mut cuts_pol = policy::CutsPolicy::default();
        cuts_pol.family_bits = 1_u32 << cut::SeparatorSlot::ZeroHalf.bit();
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);
        let mut cut_pool = pool::CutPool::with_capacity(16);
        let out = round::CutRound::new(cuts_pol).run(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                scheduler::RoundBudget::new(
                    16,
                    256,
                    clock::DetClock::work_units_to_sub_ticks(8_192),
                ),
                cut_settings,
            ),
            &active_snaps,
            None,
            &mut cut_pool,
            &mut det,
        );
        assert_eq!(out.accepted.len(), out.pool_refs.len());
        assert!(
            out.accepted.iter().any(|c| !c.proof().is_rank_one()),
            "expected ZeroHalf rank-2 cut from rank-1 active cut base"
        );

        // Fill a 1-slot pool before running `CutRound`, verifying strict 1:1 alignment
        // `out_full.accepted.len() == out_full.pool_refs.len()`.
        let mut small_pool = pool::CutPool::with_capacity(1);
        let filler_cut = cut::Cut::new(
            cut::SeparatorSlot::Knapsack,
            vec![(x0, 1)],
            5,
            active_cut.proof().clone(),
        )
        .expect("filler");
        let _filler_ref = small_pool.insert(filler_cut).expect("insert filler");
        let out_full = round::CutRound::new(cuts_pol).run(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                scheduler::RoundBudget::new(
                    16,
                    256,
                    clock::DetClock::work_units_to_sub_ticks(8_192),
                ),
                cut_settings,
            ),
            &active_snaps,
            None,
            &mut small_pool,
            &mut det,
        );
        assert_eq!(out_full.accepted.len(), out_full.pool_refs.len());
        assert!(!out_full.accepted.is_empty());
    }

    #[test]
    fn cut_round_enforces_cross_family_cut_and_nnz_budget() {
        use milp_model::kernel::cut;

        let mut b = builder::Builder::new();
        let xs: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        for w in xs.windows(2) {
            if let [a, c] = w {
                b.add_linear_domain(
                    vec![(*a, 1), (*c, 1)],
                    domain::Range::AtMost(1),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("clique row");
            }
        }
        b.add_linear_domain(
            xs.iter().map(|&c| (c, 3)).collect(),
            domain::Range::AtLeast(7),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("knap");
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
        let point = vec![0.6_f64; xs.len()];
        let mut cuts_pol = policy::CutsPolicy::default();
        cuts_pol.family_bits = (1_u32 << cut::SeparatorSlot::Knapsack.bit())
            | (1_u32 << cut::SeparatorSlot::Mir.bit())
            | (1_u32 << cut::SeparatorSlot::Clique.bit())
            | (1_u32 << cut::SeparatorSlot::StrongCg.bit());
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);
        let mut cut_pool = pool::CutPool::with_capacity(16);
        let out = round::CutRound::new(cuts_pol).run(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                scheduler::RoundBudget::new(
                    1,
                    16,
                    clock::DetClock::work_units_to_sub_ticks(16_384),
                ),
                cut_settings,
            ),
            &[],
            None,
            &mut cut_pool,
            &mut det,
        );
        let total_generated: usize = out.generated_by_family.values().sum();
        assert!(
            total_generated <= 1,
            "shared round budget must cap total emitted candidates across families to 1, got {total_generated}: {:?}",
            out.generated_by_family
        );
        assert!(out.accepted.len() <= 1);
    }
}
