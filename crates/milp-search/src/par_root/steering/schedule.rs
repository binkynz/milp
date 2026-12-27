//! Passes of one single-thread steering episode and the work each may use.

use milp_heur as heur;
use milp_model::kernel::dive;
use milp_model::policy;

use crate::par_root::budgets;

/// One heuristic pass of a steering episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SteeringPass {
    /// Clique rounding guided by the paused LP.
    Clique,
    /// Feasibility jump from the paused LP iterate.
    LpJump,
    /// Feasibility jump from the partial point kept from before the LP.
    BeforeLpSeedJump,
    /// Lock fixing guided by the paused LP; what it cannot finish seeds the next jump.
    LockSeed,
    /// Feasibility jump from the partial point of [`Self::LockSeed`].
    LockSeedJump,
    /// Cheap constructive rules.
    Constructive,
    /// One line-search dive.
    Dive,
}

impl SteeringPass {
    pub(super) const fn rules(self) -> &'static [heur::RuleFamily] {
        match self {
            Self::Clique => &[heur::RuleFamily::RapidClique],
            Self::LpJump | Self::BeforeLpSeedJump | Self::LockSeedJump => {
                &[heur::RuleFamily::FeasibilityJump]
            }
            Self::LockSeed => &[heur::RuleFamily::LockFixing],
            Self::Constructive => &[
                heur::RuleFamily::Shift,
                heur::RuleFamily::SetCover,
                heur::RuleFamily::LockFixing,
            ],
            Self::Dive => &[heur::RuleFamily::Dive(dive::DiveArm::Linesearch)],
        }
    }

    /// Whether the pass starts from the paused LP iterate rather than from a partial point.
    pub(super) const fn reads_lp(self) -> bool {
        !matches!(self, Self::BeforeLpSeedJump | Self::LockSeedJump)
    }

    /// Rules of the pass that pay for a root propagator before their first step.
    pub(super) fn propagating_rules(self) -> usize {
        self.rules()
            .iter()
            .filter(|rule| **rule != heur::RuleFamily::FeasibilityJump)
            .count()
    }

    /// Root role whose policy weight and cap switch the pass on.
    const fn role(self, roles: &policy::RootRolePolicy) -> policy::RootRoleShare {
        match self {
            Self::Clique | Self::LockSeed | Self::Constructive => roles.constructive,
            Self::LpJump | Self::BeforeLpSeedJump | Self::LockSeedJump => roles.jump,
            Self::Dive => roles.dive_secondary,
        }
    }
}

/// Work limits of a steering episode and of its passes, in the order they run.
#[derive(Clone, Copy, Debug)]
pub(super) struct SteeringSchedule {
    /// Passes and the thousandths of the episode's allowance each may use.
    pub(super) passes: [(SteeringPass, u64); 7],
    /// Episode work (in ticks) allowed even when the opening LP stopped almost at once.
    pub(super) warmup_ticks: u64,
    /// Maximum episode work (in ticks), rounded up to its work-limit bucket (for [`STEERING`],
    /// `1_024` rounds to `1_100`, giving a flat cap at `>= 550` LP ticks).
    pub(super) max_ticks: u64,
    /// Episode work allowed per unit of opening LP work.
    pub(super) per_lp_work: u64,
    /// Thousandths of the allowance that all passes together may add to complete integer points
    /// with an LP.
    pub(super) completion_per_mille: u64,
}

/// The LP-steered jump loses its work when cut short, so it gets the largest share. What a pass
/// leaves over goes back to the paused LP.
pub(super) const STEERING: SteeringSchedule = SteeringSchedule {
    passes: [
        (SteeringPass::Clique, 125),
        (SteeringPass::LpJump, 625),
        (SteeringPass::BeforeLpSeedJump, 75),
        (SteeringPass::LockSeed, 50),
        (SteeringPass::LockSeedJump, 75),
        (SteeringPass::Constructive, 25),
        (SteeringPass::Dive, 25),
    ],
    warmup_ticks: budgets::ROUND_LP_BASE_TICKS,
    max_ticks: 1_024,
    per_lp_work: 2,
    completion_per_mille: 500,
};

impl SteeringSchedule {
    /// Work (in sub-ticks) one episode may use after `lp_spent` sub-ticks of root LP work.
    ///
    /// Tying the episode to the LP leaves the paused LP room to resume when steering finds
    /// nothing, and capping it keeps huge opening LPs from spending too much work before the LP
    /// resumes. It reads only work already done, so every work limit that reaches it gets the same
    /// allowance.
    pub(super) fn allowance(&self, lp_spent: u64) -> u64 {
        lp_spent
            .saturating_mul(self.per_lp_work)
            .max(budgets::ticks(self.warmup_ticks))
            .min(budgets::ticks(self.max_ticks))
    }
}

impl SteeringPass {
    /// Whether the policy leaves the role of the pass on.
    pub(super) fn is_on(self, roles: &policy::RootRolePolicy) -> bool {
        let role = self.role(roles);
        role.weight_per_mille.get() > 0 && role.cap_without_incumbent.sub_ticks() > 0
    }
}

#[cfg(test)]
mod tests {
    use milp_model::policy;

    use crate::par_root::budgets;

    const LIMITS: super::SteeringSchedule = super::STEERING;

    #[test]
    fn the_allowance_grows_with_lp_work_between_the_warmup_and_cap() {
        let warmup = budgets::ticks(LIMITS.warmup_ticks);
        let cap = budgets::ticks(LIMITS.max_ticks);
        const { assert!(LIMITS.warmup_ticks <= LIMITS.max_ticks) };
        assert_eq!(LIMITS.allowance(0), warmup);
        assert_eq!(LIMITS.allowance(warmup / LIMITS.per_lp_work), warmup);
        let mid = budgets::ticks(300);
        assert_eq!(LIMITS.allowance(mid), mid * LIMITS.per_lp_work);
        assert!(warmup < LIMITS.allowance(mid) && LIMITS.allowance(mid) < cap);
        // `bucket_ceil(512) = 520` and `bucket_ceil(1_024) = 1_100`, so `2 * 520 < 1_100`.
        let just_below = budgets::ticks(512);
        assert_eq!(
            LIMITS.allowance(just_below),
            just_below * LIMITS.per_lp_work
        );
        assert!(LIMITS.allowance(just_below) < cap);
        for lp_ticks in [600, 1_024, budgets::SINGLE_THREAD_BURST_TICKS, 65_536] {
            let lp_spent = budgets::ticks(lp_ticks);
            assert_eq!(LIMITS.allowance(lp_spent), cap);
        }
        assert_eq!(LIMITS.allowance(u64::MAX), cap);
    }

    #[test]
    fn the_passes_split_one_allowance() {
        let shares: u64 = LIMITS.passes.iter().map(|(_, per_mille)| per_mille).sum();
        assert_eq!(shares, 1_000);
        const { assert!(LIMITS.completion_per_mille <= 1_000) };
    }

    #[test]
    fn a_role_without_weight_or_cap_switches_its_passes_off() {
        let mut roles = policy::RootRolePolicy::default();
        assert!(LIMITS.passes.iter().all(|(pass, _)| pass.is_on(&roles)));
        for off in [(0, 1_000), (140, 0)] {
            roles.jump = policy::RootRoleShare::new(off.0, off.1, 1_000);
            for (pass, _) in LIMITS.passes {
                let jump = pass.rules() == super::SteeringPass::LpJump.rules();
                assert_eq!(pass.is_on(&roles), !jump);
            }
        }
    }
}
