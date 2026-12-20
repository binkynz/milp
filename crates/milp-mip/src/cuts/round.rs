//! Cutting-plane round orchestrator executing the canonical 9-family separation pipeline,
//! delta-synced pool replay, deterministic floor budgeting, and smooth ROI handoff.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::{self, column, objective};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, row_origin};
use milp_exact::number;

use crate::cuts::{
    cglp, clique, exact, flow, gomory, implied, knapsack, mir, mir_aggr, pool, pool_select,
    scheduler, separate, settings, strong_cg, zerohalf,
};
use crate::kernel::{cut, cut_proof as cp};
use crate::lp_bridge::{basis, session};
use crate::policy;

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

const MAX_CUT_BASE_COEFF: i128 = 1_000_000;
const CUT_BASE_SLACK_CAP: f64 = 1.0 - 1e-6;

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
        let mut local_derived_vubs: Option<separate::DerivedVubIndex> = None;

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
            // Unbounded meters keep the index complete; their counts price the bases and VUBs
            // actually visited, recorded right after the build.
            let mut vub_build_ops = 0_u64;
            let mut built = separate::DerivedVubIndex::from_bases_budgeted(
                input.model.problem,
                input.relaxation.col_sides,
                input.scope,
                bases,
                separate::DerivedWorkMeter::new(u64::MAX, &mut vub_build_ops, None),
            )
            .unwrap_or_default();
            let _ = built.merge_vub_table_budgeted(
                input.model.problem,
                &input.model.structure.vubs,
                u64::MAX,
                &mut vub_build_ops,
                None,
            );
            charge_round_work(
                vub_frame.clock_mut(),
                clock::CounterFamily::Scan,
                vub_build_ops
                    .saturating_add(u64::try_from(bases.len()).unwrap_or(0).div_ceil(4))
                    .max(1),
                &mut work_spent,
            );
            if !matches!(input.certified, policy::CertifiedMode::Vipr)
                && !input.model.structure.implications.edges().is_empty()
            {
                let mut imp_work = 0_u64;
                let imp_budget = (input.budget.work_remaining / scan_rate / 2).max(64);
                if let Some(imp_ops) = built.seed_implications(
                    input.model,
                    input.relaxation.col_sides,
                    input.scope,
                    separate::DerivedWorkMeter::new(imp_budget, &mut imp_work, input.cancel),
                ) {
                    charge_round_work(
                        vub_frame.clock_mut(),
                        clock::CounterFamily::Scan,
                        imp_ops,
                        &mut work_spent,
                    );
                }
            }
            let _ = vub_frame.finish();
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
        let derived_vubs_ref: Option<&separate::DerivedVubIndex> = if can_cache {
            controller.round_cache.derived_vubs.as_ref()
        } else {
            local_derived_vubs.as_ref()
        };

        let mut raw_candidates = Vec::new();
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
        let has_vubs = separate::iter_all_vubs(input.model.problem, &input.model.structure.vubs)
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
        let mut round_frame = clock.push_frame_sub_ticks(input.budget.work_remaining);
        let round_clock = round_frame.clock_mut();

        // Active rank-1 cuts are fed only to ZeroHalf so cut rows never flood MIR/Flow/Implied/Cglp
        // or invalidate the static derived-VUB cache across rounds.
        let bases_with_cuts = if input.scope.lineage.is_none()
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
            let remaining_global = input.budget.work_remaining.saturating_sub(sep_work_spent);
            if remaining_global == 0 {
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
            let fam_sub_budget = budgets
                .get(&slot)
                .copied()
                .unwrap_or(0)
                .min(redist_cap)
                .min(remaining_global);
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

            let (res, w_sub) = {
                let mut fam_frame = round_clock.push_frame_sub_ticks(fam_sub_budget);
                let res = match slot {
                    cut::SeparatorSlot::Knapsack => knapsack::separate(&env, sep_bases),
                    cut::SeparatorSlot::Mir => mir::separate(&env, sep_bases),
                    cut::SeparatorSlot::Clique => clique::separate(&env, sep_bases),
                    cut::SeparatorSlot::ZeroHalf => zerohalf::separate(&env, sep_bases),
                    cut::SeparatorSlot::Flow => flow::separate(&env, sep_bases),
                    cut::SeparatorSlot::StrongCg => strong_cg::separate(&env, sep_bases),
                    cut::SeparatorSlot::Gomory => {
                        if let Some(tab) = tableau_opt.as_mut() {
                            gomory::separate_session(tab.session, tab.mapping, &env)
                        } else {
                            separate::SeparationResult::completed(Vec::new(), 0)
                        }
                    }
                    cut::SeparatorSlot::Implied => implied::separate(&env, sep_bases),
                    cut::SeparatorSlot::Cglp => cglp::separate(&env, sep_bases),
                };
                let f_clk = fam_frame.clock_mut();
                let w = res.work;
                f_clk.record(clock::CounterFamily::Cut, w);
                let w_sub = f_clk.weights().charge_for(clock::CounterFamily::Cut, w);
                let _ = fam_frame.finish();
                (res, w_sub)
            };

            sep_work_spent = sep_work_spent.saturating_add(w_sub);
            work_spent = work_spent.saturating_add(w_sub);
            work_by_family.insert(slot, w_sub);
            let res_cuts: Vec<cut::Cut> = if matches!(input.certified, policy::CertifiedMode::Vipr)
            {
                res.cuts
                    .into_iter()
                    .filter(|c| !matches!(c.proof().evidence, cp::ProofEvidence::Relaxed(_)))
                    .collect()
            } else {
                res.cuts
            };
            if res_cuts.is_empty() && res.work >= fam_budget {
                starved_families = starved_families.with(slot);
            }
            generated_by_family.insert(slot, res_cuts.len());
            raw_candidates.extend(res_cuts);
            if res.status == separate::SeparationStatus::Cancelled {
                status = separate::SeparationStatus::Cancelled;
                break;
            }
        }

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
        .with_pool_dedup_scope(pool_select::PoolDedupScope::ActiveOnly);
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

        let mut accepted = Vec::with_capacity(selected.accepted.len());
        let mut pool_refs = Vec::with_capacity(selected.accepted.len());
        let mut accepted_rrefs: BTreeSet<row_origin::RowRef> = BTreeSet::new();
        for c in selected.accepted {
            if let Some(sref) = cut_pool.insert(c.clone()) {
                accepted_rrefs.insert(sref.row_ref);
                pool_refs.push(sref);
                accepted.push(c);
            }
        }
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
pub(crate) fn is_active_cut_slack(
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

fn collect_cut_bases_metered(
    active_cuts: &[separate::ActiveCutSnapshot<'_>],
    scope: separate::SeparationScope<'_>,
    point: &[f64],
    work_budget: u64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
    work_spent: &mut u64,
) -> Vec<separate::BaseInequality> {
    let mut ranked: Vec<(f64, usize, usize, separate::BaseInequality)> = Vec::new();
    for (orig_idx, ac) in active_cuts.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel)
            || clock.is_frame_expired()
            || *work_spent >= work_budget
        {
            break;
        }
        let Some(cut_ref) = ac.cut else {
            continue;
        };
        if cut_ref.terms().is_empty()
            || i128::from(cut_ref.upper()).saturating_abs() > MAX_CUT_BASE_COEFF
        {
            continue;
        }
        let ops = u64::try_from(cut_ref.terms().len())
            .unwrap_or(1)
            .div_ceil(4)
            .max(1);
        charge_round_work(clock, clock::CounterFamily::Scan, ops, work_spent);
        let mut act = 0.0_f64;
        let mut coeff_ok = true;
        for &(col, coeff) in cut_ref.terms() {
            if i128::from(coeff).saturating_abs() > MAX_CUT_BASE_COEFF {
                coeff_ok = false;
                break;
            }
            act += (coeff as f64) * point.get(col.slot()).copied().unwrap_or(0.0);
        }
        if !coeff_ok || !act.is_finite() {
            continue;
        }
        let slack = ((cut_ref.upper() as f64) - act).max(0.0);
        if !slack.is_finite() || slack >= CUT_BASE_SLACK_CAP {
            continue;
        }
        let single = std::slice::from_ref(ac);
        for base in separate::collect_cut_bases(single, scope) {
            ranked.push((slack, base.derivation.len(), orig_idx, base));
        }
    }
    if !ranked.is_empty() {
        let sort_ops = u64::try_from(ranked.len()).unwrap_or(1).div_ceil(4).max(1);
        charge_round_work(clock, clock::CounterFamily::Scan, sort_ops, work_spent);
    }
    ranked.sort_by(|l, r| {
        l.0.total_cmp(&r.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });

    ranked.into_iter().map(|(_, _, _, base)| base).collect()
}

fn len2_cut_signature(cut_bases: &[separate::BaseInequality]) -> (usize, u64) {
    let mut count = 0_usize;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for base in cut_bases {
        if base.derivation.len() != 2 {
            continue;
        }
        count = count.saturating_add(1);
        for (col, coeff) in base.derivation.terms() {
            hash ^= u64::try_from(col.slot()).unwrap_or(0);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
            hash ^= coeff as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash ^= base.derivation.upper() as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }

    (count, hash)
}

#[derive(Clone, Copy)]
struct FacilityVarSub {
    bin: column::Id,
    var_is_binary: bool,
    a_var: i128,
    a_bin: i128,
    rhs: i128,
    row: cp::RowPremise,
    mult: i128,
    validity: validity::Validity,
}

fn is_unfixed_binary(
    prob: &problem::Problem,
    col_sides: &[exact::BoundSides],
    col: column::Id,
) -> bool {
    separate::is_binary_column(prob, col_sides, col)
}

fn prioritize_bases_by_slack(bases: &mut [separate::BaseInequality], point: &[f64]) {
    const TIGHT_SLACK_TOL: f64 = 1e-3;
    const NEAR_SLACK_TOL: f64 = 0.25;

    let mut ranked: Vec<(u8, bool, f64, usize, usize)> = bases
        .iter()
        .enumerate()
        .map(|(idx, base)| {
            let mut act = 0.0_f64;
            for (col, coeff) in base.derivation.terms() {
                let x = point.get(col.slot()).copied().unwrap_or(0.0);
                act += (coeff as f64) * x;
            }
            let upper = base.derivation.upper() as f64;
            let slack = (upper - act).max(0.0);
            let tier = if !slack.is_finite() {
                3_u8
            } else if slack <= TIGHT_SLACK_TOL {
                0_u8
            } else if slack <= NEAR_SLACK_TOL {
                1_u8
            } else {
                2_u8
            };
            let defer_two_var = base.derivation.len() <= 2;
            (tier, defer_two_var, slack, base.derivation.len(), idx)
        })
        .collect();

    ranked.sort_by(|l, r| {
        l.0.cmp(&r.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.total_cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
            .then_with(|| l.4.cmp(&r.4))
    });

    let perm: Vec<usize> = ranked.into_iter().map(|entry| entry.4).collect();
    let mut visited = vec![false; bases.len()];
    for start in 0..perm.len() {
        if visited.get(start).copied().unwrap_or(true) {
            continue;
        }
        let mut cur = start;
        loop {
            if let Some(slot) = visited.get_mut(cur) {
                *slot = true;
            }
            let next = perm.get(cur).copied().unwrap_or(cur);
            if next == start {
                break;
            }
            bases.swap(cur, next);
            cur = next;
        }
    }
}

// Scan ops for collecting base inequalities: every term is converted, copied, canonicalised,
// and (for two-sided rows) negated once per base, plus one dispatch per problem constraint.
fn base_collect_ops(bases: &[separate::BaseInequality], constraint_count: usize) -> u64 {
    bases
        .iter()
        .map(|b| u64::try_from(b.derivation.len().saturating_add(b.rows.len())).unwrap_or(1))
        .fold(
            u64::try_from(constraint_count).unwrap_or(u64::MAX),
            u64::saturating_add,
        )
}

// Scan ops for one plain sweep or copy of `bases`: a quarter op per term (contiguous `i128`
// pairs) and at least one op per base for its own allocation and row premises.
fn base_copy_ops(bases: &[separate::BaseInequality]) -> u64 {
    bases
        .iter()
        .map(|b| {
            u64::try_from(b.derivation.len())
                .unwrap_or(1)
                .div_ceil(4)
                .max(1)
        })
        .fold(0_u64, u64::saturating_add)
}

// Scan ops for comparing or copying `len` bound-side entries, at the per-column sweep rate.
fn side_sweep_ops(len: usize) -> u64 {
    u64::try_from(len.div_ceil(8)).unwrap_or(u64::MAX)
}

#[track_caller]
fn charge_round_work(
    clock: &mut clock::DetClock,
    family: clock::CounterFamily,
    ops: u64,
    work_spent: &mut u64,
) {
    if ops == 0 {
        return;
    }
    clock.record(family, ops);
    *work_spent = work_spent.saturating_add(clock.weights().charge_for(family, ops));
}

fn project_facility_bases(
    prob: &problem::Problem,
    col_sides: &[exact::BoundSides],
    bases: &[separate::BaseInequality],
    scope: separate::SeparationScope<'_>,
    op_limit: u64,
    cancel: Option<&clock::CancelToken>,
) -> (Vec<separate::BaseInequality>, u64) {
    let mut subs_by_var: BTreeMap<column::Id, Vec<FacilityVarSub>> = BTreeMap::new();
    let mut hub_degree: BTreeMap<column::Id, usize> = BTreeMap::new();
    let mut ops = 0_u64;

    for base in bases {
        if clock::CancelToken::any_cancelled(cancel) || ops >= op_limit {
            break;
        }
        ops = ops.saturating_add(1);
        if base.derivation.len() != 2 {
            continue;
        }
        let [(premise, mult)] = base.rows.as_slice() else {
            continue;
        };
        if *mult <= 0 {
            continue;
        }
        let Some(sub_validity) =
            separate::join_validity(base.validity, scope.validity, scope.lineage)
        else {
            continue;
        };
        let mut terms = base.derivation.terms();
        let (Some((c0, a0)), Some((c1, a1)), None) = (terms.next(), terms.next(), terms.next())
        else {
            continue;
        };
        if a0 == 0 || a1 == 0 {
            continue;
        }
        let b0 = is_unfixed_binary(prob, col_sides, c0);
        let b1 = is_unfixed_binary(prob, col_sides, c1);
        let rhs = base.derivation.upper();
        // A two-term base costs its two binary checks plus up to two ordered-map inserts.
        ops = ops.saturating_add(2);

        if b0 != b1 {
            let (var, a_var, bin, a_bin) = if b1 {
                (c0, a0, c1, a1)
            } else {
                (c1, a1, c0, a0)
            };
            subs_by_var.entry(var).or_default().push(FacilityVarSub {
                bin,
                var_is_binary: false,
                a_var,
                a_bin,
                rhs,
                row: *premise,
                mult: *mult,
                validity: sub_validity,
            });
        } else if b0 && b1 && rhs == 0 {
            if a0 > 0 && a1 < 0 {
                *hub_degree.entry(c1).or_insert(0) += 1;
                subs_by_var.entry(c0).or_default().push(FacilityVarSub {
                    bin: c1,
                    var_is_binary: true,
                    a_var: a0,
                    a_bin: a1,
                    rhs,
                    row: *premise,
                    mult: *mult,
                    validity: sub_validity,
                });
            } else if a1 > 0 && a0 < 0 {
                *hub_degree.entry(c0).or_insert(0) += 1;
                subs_by_var.entry(c1).or_default().push(FacilityVarSub {
                    bin: c0,
                    var_is_binary: true,
                    a_var: a1,
                    a_bin: a0,
                    rhs,
                    row: *premise,
                    mult: *mult,
                    validity: sub_validity,
                });
            }
        }
    }

    if subs_by_var.is_empty() || ops >= op_limit {
        return (Vec::new(), ops);
    }

    subs_by_var.retain(|var, list| {
        let var_deg = hub_degree.get(var).copied().unwrap_or(0);
        list.retain(|sub| {
            !sub.var_is_binary
                || (var_deg == 0 && hub_degree.get(&sub.bin).copied().unwrap_or(0) >= 2)
        });
        !list.is_empty()
    });
    if subs_by_var.is_empty() {
        return (Vec::new(), ops);
    }

    let mut seen_keys: BTreeSet<(Vec<(column::Id, i128)>, i128)> = BTreeSet::new();
    for base in bases {
        if clock::CancelToken::any_cancelled(cancel) || ops >= op_limit {
            return (Vec::new(), ops);
        }
        ops = ops.saturating_add(
            u64::try_from(base.derivation.len())
                .unwrap_or(1)
                .div_ceil(4)
                .max(1),
        );
        if base.derivation.len() >= 2
            && base
                .derivation
                .terms()
                .all(|(c, _)| is_unfixed_binary(prob, col_sides, c))
        {
            // The key copy plus the ordered-set insert comparing keys term by term.
            ops = ops.saturating_add(u64::try_from(base.derivation.len()).unwrap_or(u64::MAX));
            let terms: Vec<(column::Id, i128)> = base.derivation.terms().collect();
            seen_keys.insert((terms, base.derivation.upper()));
        }
    }

    let mut projected = Vec::new();
    for base in bases {
        if clock::CancelToken::any_cancelled(cancel) || ops >= op_limit {
            break;
        }
        let len = base.derivation.len();
        if len < 2 {
            continue;
        }
        ops = ops
            .saturating_add(u64::try_from(len.saturating_add(base.rows.len())).unwrap_or(u64::MAX));
        let Some(mut cur_validity) =
            separate::join_validity(base.validity, scope.validity, scope.lineage)
        else {
            continue;
        };

        let mut net_terms: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut upper = base.derivation.upper();
        let mut rows = base.rows.clone();
        let mut substituted = 0_usize;
        let mut eliminated_non_binary = 0_usize;
        let mut failed = false;

        for (col, coeff) in base.derivation.terms() {
            let col_is_bin = is_unfixed_binary(prob, col_sides, col);
            let mut best_sub: Option<(bool, u128, i128, FacilityVarSub)> = None;
            if let Some(cands) = subs_by_var.get(&col) {
                ops = ops.saturating_add(u64::try_from(cands.len()).unwrap_or(u64::MAX));
                for &sub in cands {
                    let sign_matches = (coeff < 0 && sub.a_var > 0) || (coeff > 0 && sub.a_var < 0);
                    if !sign_matches || (col_is_bin && coeff > 0) {
                        continue;
                    }
                    let (Some(abs_coeff), Some(abs_var)) =
                        (coeff.checked_abs(), sub.a_var.checked_abs())
                    else {
                        continue;
                    };
                    if abs_var == 0 || abs_coeff % abs_var != 0 {
                        continue;
                    }
                    let Some(scale) = abs_coeff.checked_div(abs_var) else {
                        continue;
                    };
                    let Some(scaled_bin) = scale.checked_mul(sub.a_bin) else {
                        continue;
                    };
                    let prefer_unit_scale = scale == 1;
                    let mag = scaled_bin.unsigned_abs();
                    let better = best_sub.as_ref().is_none_or(|(b_unit, b_mag, _, b_sub)| {
                        (prefer_unit_scale, *b_mag) > (*b_unit, mag)
                            || (prefer_unit_scale == *b_unit
                                && *b_mag == mag
                                && sub.bin < b_sub.bin)
                    });
                    if better {
                        best_sub = Some((prefer_unit_scale, mag, scale, sub));
                    }
                }
            }

            if let Some((_, _, scale, sub)) = best_sub {
                let Some(next_val) =
                    separate::join_validity(cur_validity, sub.validity, scope.lineage)
                else {
                    failed = true;
                    break;
                };
                let Some(delta_bin) = scale.checked_mul(sub.a_bin) else {
                    failed = true;
                    break;
                };
                let Some(delta_rhs) = scale.checked_mul(sub.rhs) else {
                    failed = true;
                    break;
                };
                let Some(next_upper) = upper.checked_add(delta_rhs) else {
                    failed = true;
                    break;
                };
                let Some(row_mult) = scale.checked_mul(sub.mult) else {
                    failed = true;
                    break;
                };
                let Some(next_bin_coeff) = net_terms
                    .get(&sub.bin)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(delta_bin)
                else {
                    failed = true;
                    break;
                };
                cur_validity = next_val;
                upper = next_upper;
                rows.push((sub.row, row_mult));
                net_terms.insert(sub.bin, next_bin_coeff);
                substituted = substituted.saturating_add(1);
                if !col_is_bin {
                    eliminated_non_binary = eliminated_non_binary.saturating_add(1);
                }
                continue;
            }

            let is_fixed_int = prob
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == column::Integrality::Integer)
                && col_sides
                    .get(col.slot())
                    .and_then(|s| s.exact_lower().zip(s.exact_upper()))
                    .is_some_and(|(lo, hi)| lo == hi);

            if col_is_bin || is_fixed_int {
                let Some(next_coeff) = net_terms.get(&col).copied().unwrap_or(0).checked_add(coeff)
                else {
                    failed = true;
                    break;
                };
                net_terms.insert(col, next_coeff);
            } else {
                failed = true;
                break;
            }
        }

        if failed || (substituted < 2 && eliminated_non_binary == 0) || substituted == 0 {
            continue;
        }
        let terms: Vec<(column::Id, i128)> =
            net_terms.into_iter().filter(|&(_, v)| v != 0).collect();
        let active_bin_terms = terms
            .iter()
            .filter(|&&(c, _)| is_unfixed_binary(prob, col_sides, c))
            .count();
        if terms.len() < 2
            || active_bin_terms < 2
            || upper >= 0
            || !terms.iter().all(|&(_, v)| v < 0)
            || !seen_keys.insert((terms.clone(), upper))
        {
            continue;
        }
        if let Some(deriv) = exact::Derivation::new(terms, upper) {
            projected.push(separate::BaseInequality::new(deriv, rows, cur_validity));
        }
    }

    (projected, ops)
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

        super::prioritize_bases_by_slack(&mut bases, &point);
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

        use crate::kernel::{cut, cut_proof as cp};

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
        let mir_pol = policy::CutsPolicy {
            family_bits: 1_u32 << cut::SeparatorSlot::Mir.bit(),
            ..policy::CutsPolicy::default()
        };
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
        let cuts_pol = policy::CutsPolicy {
            family_bits: 1_u32 << cut::SeparatorSlot::ZeroHalf.bit(),
            ..policy::CutsPolicy::default()
        };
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
}
