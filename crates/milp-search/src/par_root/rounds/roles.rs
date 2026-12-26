//! Assignment of root roles to the workers of one parallel round.

use milp_model::policy;

use crate as search;

pub(super) fn build_role_plan(
    workers: usize,
    par_pol: &policy::ParRootPolicy,
    allow_aux: bool,
) -> Vec<search::RootTaskRole> {
    let mut roles = Vec::with_capacity(workers);
    let mut dive_assigned = 0_u16;
    let max_dives = par_pol.dive_max_workers.get();

    for idx in 0..workers {
        if idx == 0 {
            roles.push(search::RootTaskRole::CutLoop);
        } else if idx == 1 && allow_aux {
            roles.push(search::RootTaskRole::AuxLp);
        } else if dive_assigned < max_dives {
            dive_assigned = dive_assigned.saturating_add(1);
            roles.push(search::RootTaskRole::DiveWorker);
        } else {
            roles.push(search::RootTaskRole::CutLoop);
        }
    }

    roles
}

#[cfg(test)]
mod tests {
    use milp_model::policy;

    use crate as search;

    type Role = search::RootTaskRole;

    #[test]
    fn a_round_starts_with_the_cut_loop_and_at_most_one_auxiliary_lp() {
        let mut par_policy = policy::ParRootPolicy::default();
        let plan = |par_policy: &_, workers, aux| super::build_role_plan(workers, par_policy, aux);
        assert_eq!(plan(&par_policy, 1, true), [Role::CutLoop]);
        assert_eq!(
            plan(&par_policy, 2, false),
            [Role::CutLoop, Role::DiveWorker]
        );
        assert_eq!(
            plan(&par_policy, 3, true),
            [Role::CutLoop, Role::AuxLp, Role::DiveWorker]
        );

        par_policy.dive_max_workers = policy::WorkerCount::const_clamped(1);
        assert_eq!(
            plan(&par_policy, 3, false),
            [Role::CutLoop, Role::DiveWorker, Role::CutLoop]
        );
    }
}
