//! Cutting-plane round orchestrator executing the canonical 9-family separation pipeline,
//! delta-synced pool replay, deterministic floor budgeting, and smooth ROI handoff.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::clock;
use milp_core::problem::{self, column, objective};
use milp_core::space::{node as space_node, validity};
use milp_exact::number;

use crate::cuts::{
    cglp, clique, cut, exact, flow, gomory, implied, knapsack, mir, pool, pool_select, scheduler,
    separate, settings, strong_cg, zerohalf,
};
use crate::lp_bridge::session;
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

const MAX_FACILITY_INPUT_LEN: usize = 128;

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
            && input.budget.work_remaining <= clock::DetClock::work_units_to_sub_ticks(150_000)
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
        let mut work_spent = 0_u64;
        let pool_scan_ops = cut_pool
            .iter()
            .map(|e| {
                u64::try_from(e.cut.support())
                    .unwrap_or(1)
                    .div_ceil(4)
                    .max(1)
            })
            .fold(0_u64, u64::saturating_add);
        charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            pool_scan_ops,
            &mut work_spent,
        );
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
                work_spent,
                generated_by_family: BTreeMap::new(),
                work_by_family: BTreeMap::new(),
                status,
            };
        }

        let mut bases = separate::collect_base_inequalities(
            input.model.problem,
            input.relaxation.row_sides,
            input.model.problem.validity(),
        );
        let base_collect_ops = bases
            .iter()
            .map(|b| {
                u64::try_from(b.derivation.len())
                    .unwrap_or(1)
                    .div_ceil(4)
                    .max(1)
            })
            .fold(0_u64, u64::saturating_add)
            .max(
                u64::try_from(input.model.problem.constraints().len())
                    .unwrap_or(0)
                    .div_ceil(8),
            );
        charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            base_collect_ops,
            &mut work_spent,
        );
        let cut_rate = u64::from(clock.weights().rate(clock::CounterFamily::Cut)).max(1);
        let proj_op_limit =
            (input.budget.work_remaining.saturating_sub(work_spent) / cut_rate / 4).max(64);
        if input
            .settings
            .families
            .contains(cut::SeparatorSlot::Knapsack)
            || input.settings.families.contains(cut::SeparatorSlot::Mir)
            || input.settings.families.contains(cut::SeparatorSlot::Flow)
        {
            let (projected, proj_ops) = project_facility_bases(
                input.model.problem,
                input.relaxation.col_sides,
                &bases,
                input.scope,
                proj_op_limit,
                input.cancel,
            );
            charge_round_work(clock, clock::CounterFamily::Cut, proj_ops, &mut work_spent);
            bases.extend(projected);
        }
        // Only proven rank-1 active cuts enter multi-row base separation; `None` proofs are rejected.
        let cut_bases = separate::collect_cut_bases(active_cuts, input.scope);
        bases.extend(cut_bases);
        let bases_nnz_ops = bases
            .iter()
            .map(|b| {
                u64::try_from(b.derivation.len())
                    .unwrap_or(1)
                    .div_ceil(4)
                    .max(1)
            })
            .fold(0_u64, u64::saturating_add);
        let slack_scan_ops =
            bases_nnz_ops.saturating_add(u64::try_from(active_cuts.len()).unwrap_or(0).div_ceil(4));
        charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            slack_scan_ops,
            &mut work_spent,
        );
        prioritize_bases_by_slack(&mut bases, input.relaxation.point);
        let derived_vubs =
            if separate::iter_all_vubs(input.model.problem, &input.model.structure.vubs)
                .next()
                .is_none()
            {
                let vub_scan_ops = u64::try_from(bases.len()).unwrap_or(0).div_ceil(4);
                charge_round_work(
                    clock,
                    clock::CounterFamily::Scan,
                    vub_scan_ops,
                    &mut work_spent,
                );
                Some(separate::DerivedVubIndex::from_bases(
                    input.model.problem,
                    input.relaxation.col_sides,
                    input.scope.validity,
                    input.scope.lineage,
                    &bases,
                ))
            } else {
                None
            };

        let mut raw_candidates = Vec::new();
        let mut generated_by_family: BTreeMap<cut::SeparatorSlot, usize> = BTreeMap::new();
        let mut work_by_family: BTreeMap<cut::SeparatorSlot, u64> = BTreeMap::new();
        let mut status = separate::SeparationStatus::Completed;
        let mut tableau_opt = tableau;
        let mut eff_families = if tableau_opt.is_some() {
            input.settings.families
        } else {
            input.settings.families.without(cut::SeparatorSlot::Gomory)
        };
        let total_cols = input.model.problem.columns().len();
        let mut int_cols = 0_usize;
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
            if is_unfixed_binary(input.model.problem, input.relaxation.col_sides, cid) {
                has_unfixed_binary = true;
            } else {
                has_non_binary_unfixed = true;
            }
        }
        let has_vubs = separate::iter_all_vubs(input.model.problem, &input.model.structure.vubs)
            .next()
            .is_some()
            || derived_vubs.as_ref().is_some_and(|d| {
                separate::iter_all_vubs(input.model.problem, &d.table)
                    .next()
                    .is_some()
            });
        let has_implications_or_cliques = !input.model.structure.implications.edges().is_empty()
            || !input.model.structure.cliques.records().is_empty();
        let has_nonunit_int_base = bases.iter().any(|base| {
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

        if int_cols == 0 {
            eff_families = settings::FamilyMask::new(0);
        } else {
            if !has_unfixed_binary {
                eff_families = eff_families
                    .without(cut::SeparatorSlot::Knapsack)
                    .without(cut::SeparatorSlot::Clique)
                    .without(cut::SeparatorSlot::ZeroHalf)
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
        let col_scan_ops = u64::try_from(total_cols).unwrap_or(0).div_ceil(8);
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
        let mut remaining_families = eff_families;

        for slot in SEPARATION_ORDER {
            if clock::CancelToken::any_cancelled(input.cancel) {
                status = separate::SeparationStatus::Cancelled;
                break;
            }
            if clock.is_frame_expired() {
                break;
            }
            if !eff_families.contains(slot) {
                continue;
            }
            let remaining_global = input.budget.work_remaining.saturating_sub(work_spent);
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
                _ => initial_share.saturating_mul(2),
            };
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
                ));
            if let Some(ref derived) = derived_vubs {
                env = env.with_derived_vubs(derived);
            }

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

        let cand_count = u64::try_from(raw_candidates.len()).unwrap_or(0);
        let cand_nnz_ops = raw_candidates
            .iter()
            .map(|c| u64::try_from(c.support()).unwrap_or(1).div_ceil(4).max(1))
            .fold(0_u64, u64::saturating_add);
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
        let ortho_ops = u64::try_from(selected.accepted.len())
            .unwrap_or(0)
            .saturating_mul(cand_count)
            .div_ceil(16);
        let select_ops = cand_nnz_ops
            .saturating_add(cand_count)
            .saturating_add(ortho_ops);
        charge_round_work(
            clock,
            clock::CounterFamily::Cut,
            select_ops,
            &mut work_spent,
        );

        controller.observe_round_families(&generated_by_family, &selected.accepted);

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

#[derive(Clone, Copy)]
struct FacilityVarSub {
    bin: column::Id,
    var_is_binary: bool,
    a_var: i128,
    a_bin: i128,
    rhs: i128,
    row: cut::RowPremise,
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
            && base.derivation.len() <= MAX_FACILITY_INPUT_LEN
            && base
                .derivation
                .terms()
                .all(|(c, _)| is_unfixed_binary(prob, col_sides, c))
        {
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
        if !(2..=MAX_FACILITY_INPUT_LEN).contains(&len) {
            continue;
        }
        ops = ops.saturating_add(u64::try_from(len).unwrap_or(1));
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
        if !(2..=MAX_FACILITY_INPUT_LEN).contains(&terms.len())
            || active_bin_terms < 2
            || upper >= 0
            || !terms.iter().all(|&(_, v)| v < 0)
        {
            continue;
        }
        if !seen_keys.insert((terms.clone(), upper)) {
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
}
