//! Stage-4 root heuristic role ordering, rule mapping, and budget share computation.

use milp_core::clock;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{dive, propagation};
use milp_model::policy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage4PassKind {
    Constructive,
    Jump,
    LnsRens,
    DiveFractional,
    Pump,
    DiveSecondary,
    CrossoverDins,
}

impl Stage4PassKind {
    pub(super) const fn mask_bit(self) -> u8 {
        match self {
            Self::Constructive => 1 << 0,
            Self::Jump => 1 << 1,
            Self::LnsRens => 1 << 2,
            Self::DiveFractional => 1 << 3,
            Self::Pump => 1 << 4,
            Self::DiveSecondary => 1 << 5,
            Self::CrossoverDins => 1 << 6,
        }
    }

    /// Roles that only read the post-constructive snapshot and may run on concurrent workers;
    /// the remaining roles depend on incumbents found earlier in the schedule.
    pub(super) const fn runs_concurrently(self) -> bool {
        matches!(
            self,
            Self::Jump | Self::DiveFractional | Self::Pump | Self::LnsRens
        )
    }

    pub(super) const fn is_lns(self) -> bool {
        matches!(self, Self::LnsRens | Self::CrossoverDins)
    }
}

/// Whether a primal incumbent is known, selecting the rule set of each root role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IncumbentPresence {
    Absent,
    Present,
}

impl IncumbentPresence {
    pub(super) const fn of<T>(incumbent: Option<&T>) -> Self {
        match incumbent {
            Some(_) => Self::Present,
            None => Self::Absent,
        }
    }

    pub(super) const fn is_present(self) -> bool {
        matches!(self, Self::Present)
    }
}

/// One stage-4 role in schedule order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stage4Role {
    pub(super) kind: Stage4PassKind,
    pub(super) needs_lp: bool,
}

/// Canonical stage-4 role order for the incumbent state at stage entry.
pub(super) const fn stage4_role_order(incumbent: IncumbentPresence) -> [Stage4Role; 7] {
    const fn role(kind: Stage4PassKind, needs_lp: bool) -> Stage4Role {
        Stage4Role { kind, needs_lp }
    }
    match incumbent {
        IncumbentPresence::Absent => [
            role(Stage4PassKind::Constructive, false),
            role(Stage4PassKind::DiveFractional, true),
            role(Stage4PassKind::Pump, true),
            role(Stage4PassKind::LnsRens, true),
            role(Stage4PassKind::Jump, false),
            role(Stage4PassKind::DiveSecondary, true),
            role(Stage4PassKind::CrossoverDins, true),
        ],
        IncumbentPresence::Present => [
            role(Stage4PassKind::Constructive, false),
            role(Stage4PassKind::LnsRens, true),
            role(Stage4PassKind::Jump, false),
            role(Stage4PassKind::DiveFractional, true),
            role(Stage4PassKind::Pump, true),
            role(Stage4PassKind::DiveSecondary, true),
            role(Stage4PassKind::CrossoverDins, true),
        ],
    }
}

#[derive(Clone, Copy)]
pub(super) struct Stage4ShareInput<'a> {
    pub(super) roles: &'a policy::RootRolePolicy,
    pub(super) kind: Stage4PassKind,
    pub(super) incumbent: IncumbentPresence,
    pub(super) phase_cap: u64,
    pub(super) w_ref: u64,
    pub(super) lns_cap: u64,
    /// Priced `O(nnz)` setup (propagator and trail build) an LP-guided role pays before its
    /// first step; see [`lp_role_setup_sub_ticks`].
    pub(super) setup_sub: u64,
}

/// Sub-ticks of the fixed setup an LP-guided root role (a dive or the feasibility pump) pays
/// before its first LP step: the root propagator build
/// ([`propagation::Propagation::setup_ops_for`]) and the trail build
/// ([`heur::verify::trail_setup_ops`]), priced as Scan work.
///
/// The role weights and caps of [`policy::RootRolePolicy`] size the search itself (LP steps,
/// rounding, propagation along the dive); the setup is a model-size overhead paid once per call
/// regardless of the share. Adding it on top keeps the search allowance of these roles the same
/// on every model instead of letting a large model's setup consume a fixed share.
pub(crate) fn lp_role_setup_sub_ticks(
    weights: &clock::FamilyWeights,
    km: &milp_model::kernel::model::Model,
) -> u64 {
    weights.charge_for(
        clock::CounterFamily::Scan,
        propagation::Propagation::setup_ops_for(km)
            .saturating_add(heur::verify::trail_setup_ops(km, None)),
    )
}

/// Share of the phase anchor granted to one role, identical on the main thread and on
/// concurrent workers (never divided by the worker count).
pub(super) fn stage4_role_share(input: Stage4ShareInput<'_>) -> u64 {
    let has_incumbent = input.incumbent.is_present();
    let weighted = |weight: policy::PerMille| {
        input
            .phase_cap
            .saturating_mul(u64::from(weight.get()))
            .checked_div(1_000)
            .unwrap_or(0)
    };
    let roles = input.roles;
    match input.kind {
        Stage4PassKind::Constructive => roles
            .constructive
            .share_sub_ticks(input.phase_cap, has_incumbent),
        Stage4PassKind::Jump => roles.jump.share_sub_ticks(input.phase_cap, has_incumbent),
        Stage4PassKind::DiveFractional => roles
            .dive_fractional
            .share_sub_ticks(input.phase_cap, has_incumbent)
            .saturating_add(input.setup_sub),
        Stage4PassKind::Pump => roles
            .pump
            .share_sub_ticks(input.phase_cap, has_incumbent)
            .saturating_add(input.setup_sub),
        Stage4PassKind::DiveSecondary => roles
            .dive_secondary
            .share_sub_ticks(input.phase_cap, has_incumbent)
            .saturating_add(input.setup_sub),
        Stage4PassKind::LnsRens => {
            let base = weighted(roles.lns_weight_per_mille);
            if has_incumbent {
                base.min(stage4_rens_cap(input.phase_cap, input.w_ref, false))
            } else {
                base.saturating_mul(2)
                    .min(stage4_rens_cap(input.phase_cap, input.w_ref, true))
            }
        }
        Stage4PassKind::CrossoverDins => {
            weighted(roles.crossover_weight_per_mille).min(input.lns_cap.saturating_mul(2))
        }
    }
}

pub(super) const JUMP_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::FeasibilityJump];
pub(super) const CUTOFF_JUMP_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::CutoffJump];
pub(super) const PUMP_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::FeasibilityPump];
pub(super) const DIVE_FRACTIONAL_RULES: &[heur::RuleFamily] = &[
    heur::RuleFamily::Shift,
    heur::RuleFamily::Dive(dive::DiveArm::Fractional),
];
pub(super) const DIVE_LINESEARCH_RULES: &[heur::RuleFamily] =
    &[heur::RuleFamily::Dive(dive::DiveArm::Linesearch)];
pub(super) const DIVE_COEFFICIENT_RULES: &[heur::RuleFamily] =
    &[heur::RuleFamily::Dive(dive::DiveArm::Coefficient)];
pub(super) const RENS_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::Rens];
pub(super) const RENS_RINS_PROXIMITY_RULES: &[heur::RuleFamily] = &[
    heur::RuleFamily::Rens,
    heur::RuleFamily::Rins,
    heur::RuleFamily::Proximity,
];
pub(super) const CROSSOVER_DINS_RULES: &[heur::RuleFamily] =
    &[heur::RuleFamily::Crossover, heur::RuleFamily::Dins];
pub(super) const DINS_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::Dins];

/// Rule set of a non-constructive role for the current incumbent state; `None` when the role
/// has nothing to run (crossover/DINS without pooled solutions, or LNS when sub-MIPs are disabled
/// or capped at zero).
pub(super) fn stage4_role_rules(
    kind: Stage4PassKind,
    incumbent: IncumbentPresence,
    pool_len: usize,
    submip: &policy::SubMipPolicy,
) -> Option<&'static [heur::RuleFamily]> {
    if kind.is_lns() && (submip.enabled.is_off() || submip.submip_work_cap.sub_ticks() == 0) {
        return None;
    }
    let has_incumbent = incumbent.is_present();
    match kind {
        Stage4PassKind::Jump => Some(if has_incumbent {
            CUTOFF_JUMP_RULES
        } else {
            JUMP_RULES
        }),
        Stage4PassKind::LnsRens => Some(if has_incumbent {
            RENS_RINS_PROXIMITY_RULES
        } else {
            RENS_RULES
        }),
        Stage4PassKind::DiveFractional => Some(DIVE_FRACTIONAL_RULES),
        Stage4PassKind::Pump => Some(PUMP_RULES),
        Stage4PassKind::DiveSecondary => Some(if has_incumbent {
            DIVE_LINESEARCH_RULES
        } else {
            DIVE_COEFFICIENT_RULES
        }),
        Stage4PassKind::Constructive | Stage4PassKind::CrossoverDins => {
            if pool_len >= 2 {
                Some(CROSSOVER_DINS_RULES)
            } else if pool_len == 1 {
                Some(DINS_RULES)
            } else {
                None
            }
        }
    }
}

/// One concurrently dispatched role with its rule set and share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stage4WorkerRole {
    pub(super) kind: Stage4PassKind,
    pub(super) rules: &'static [heur::RuleFamily],
    pub(super) budget_sub_ticks: u64,
}

impl Stage4WorkerRole {
    /// Whether the role can end with an integer skeleton that still needs its LP completion.
    ///
    /// A sub-MIP or the pump completes inside its own budget. `Rens` without an incumbent first
    /// dives, and the skeleton of that dive is completed after the budget is spent.
    pub(super) fn uses_completion_headroom(&self) -> bool {
        match self.kind {
            Stage4PassKind::LnsRens => self.rules == RENS_RULES,
            Stage4PassKind::Pump | Stage4PassKind::CrossoverDins => false,
            Stage4PassKind::Constructive
            | Stage4PassKind::Jump
            | Stage4PassKind::DiveFractional
            | Stage4PassKind::DiveSecondary => true,
        }
    }
}

pub(super) struct Stage4ConcurrentRoleInput<'a> {
    pub(super) order: &'a [Stage4Role],
    pub(super) roles: &'a policy::RootRolePolicy,
    pub(super) incumbent: IncumbentPresence,
    pub(super) completed_mask: u8,
    pub(super) lns_cap: u64,
    pub(super) pool_len: usize,
    pub(super) phase_cap: u64,
    pub(super) rem_phase: u64,
    /// Remaining phase budget open to the roles behind the lead sub-MIP; at most `rem_phase`.
    pub(super) rem_trailing: u64,
    pub(super) w_ref: u64,
    pub(super) lns_cost: LnsRoleCost<'a>,
    pub(super) setup_sub: u64,
}

/// Root suite scheduler and prior that price one useful sub-MIP call per LNS rule.
#[derive(Clone, Copy)]
pub(super) struct LnsRoleCost<'a> {
    pub(super) sched: &'a scheduler::HeurScheduler,
    pub(super) prior: scheduler::LnsCostPrior,
    pub(super) submip: &'a policy::SubMipPolicy,
}

/// Cheapest useful sub-MIP call among the LNS rules of `rules` (capped at `submip_work_cap`);
/// `0` when none is a sub-MIP or when sub-MIPs are disabled / zero-capped.
pub(super) fn lns_useful_need_sub_ticks(
    sched: &scheduler::HeurScheduler,
    prior: scheduler::LnsCostPrior,
    rules: &[heur::RuleFamily],
    submip: &policy::SubMipPolicy,
) -> u64 {
    if submip.enabled.is_off() || submip.submip_work_cap.sub_ticks() == 0 {
        return 0;
    }
    rules
        .iter()
        .filter(|r| r.lns_class() == heur::LnsClass::Lns)
        .map(|&r| scheduler::capped_lns_useful(sched.lns_useful_cost_sub_ticks(r, prior), submip))
        .min()
        .unwrap_or(0)
}

/// Concurrent roles still pending, in schedule order, each with the share it would receive
/// on the main thread.
pub(super) fn stage4_concurrent_roles(
    input: Stage4ConcurrentRoleInput<'_>,
) -> Vec<Stage4WorkerRole> {
    // Shares are drawn from the remaining phase budget in schedule order, exactly as the
    // sequential loop would if every earlier role spent its full share, so the batch as a
    // whole never exceeds the remaining phase budget.
    let mut rem_phase = input.rem_phase;
    let mut rem_trailing = input.rem_trailing.min(rem_phase);
    let mut out = Vec::new();
    for role in input.order {
        if !role.kind.runs_concurrently() || (input.completed_mask & role.kind.mask_bit()) != 0 {
            continue;
        }
        let Some(rules) = stage4_role_rules(
            role.kind,
            input.incumbent,
            input.pool_len,
            input.lns_cost.submip,
        ) else {
            continue;
        };
        let budget_sub_ticks = stage4_role_share(Stage4ShareInput {
            roles: input.roles,
            kind: role.kind,
            incumbent: input.incumbent,
            phase_cap: input.phase_cap,
            w_ref: input.w_ref,
            lns_cap: input.lns_cap,
            setup_sub: input.setup_sub,
        })
        .min(if role.kind == Stage4PassKind::LnsRens {
            rem_phase
        } else {
            rem_trailing
        });
        let budget_sub_ticks = if role.kind.is_lns() {
            let need = lns_useful_need_sub_ticks(
                input.lns_cost.sched,
                input.lns_cost.prior,
                rules,
                input.lns_cost.submip,
            );
            if need > rem_phase {
                continue;
            }
            budget_sub_ticks.max(need)
        } else {
            budget_sub_ticks
        };
        if budget_sub_ticks > 0 {
            rem_phase = rem_phase.saturating_sub(budget_sub_ticks);
            rem_trailing = rem_trailing.saturating_sub(budget_sub_ticks);
            out.push(Stage4WorkerRole {
                kind: role.kind,
                rules,
                budget_sub_ticks,
            });
        }
    }

    out
}

/// Role indices (into the dispatched role list) executed by `worker`, round-robin.
pub(super) fn stage4_worker_role_indices(
    worker: clock::WorkerId,
    num_workers: usize,
    role_count: usize,
) -> impl Iterator<Item = usize> {
    (worker.index()..role_count).step_by(num_workers.max(1))
}

pub(super) fn stage4_rens_cap(phase_cap: u64, w_ref: u64, no_incumbent: bool) -> u64 {
    if no_incumbent {
        (phase_cap / 2).max(1)
    } else {
        (w_ref / 4).max(1)
    }
}

/// Pass-0 constructive rules chosen by incumbent state: while no incumbent is known the
/// fix-and-propagate, implication-graph, and rapid constructive rules keep running after the
/// root LP. `Rounding` leads and runs only when an LP point exists.
pub(super) const fn stage4_pass0_rules(
    incumbent: IncumbentPresence,
) -> &'static [heur::RuleFamily] {
    const WITHOUT_INCUMBENT: &[heur::RuleFamily] = &[
        heur::RuleFamily::Rounding,
        heur::RuleFamily::LockFixing,
        heur::RuleFamily::DepGraph,
        heur::RuleFamily::RapidClique,
        heur::RuleFamily::SetCover,
    ];
    const WITH_INCUMBENT: &[heur::RuleFamily] =
        &[heur::RuleFamily::Rounding, heur::RuleFamily::SetCover];

    match incumbent {
        IncumbentPresence::Absent => WITHOUT_INCUMBENT,
        IncumbentPresence::Present => WITH_INCUMBENT,
    }
}
