//! Fallback variable-bound index construction for separators called without a shared round index.

use super::derive;
use crate::env;

/// Whether a fallback index also records bounds implied by binary-to-bound implications.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImplicationSeeding {
    /// Index base rows and the static variable-bound table only.
    Skip,
    /// Also index implications, unless strict proof certification is active.
    Uncertified,
}

impl<'a> env::SeparationEnv<'a> {
    /// Returns this environment with a variable-bound index attached, building one from `bases`
    /// into `slot` when none is attached yet.
    ///
    /// Work accumulates onto `work` and stops at `budget`. Returns `None` when cancelled.
    #[must_use]
    pub(crate) fn ensure_derived_vubs<'s>(
        &self,
        bases: env::BaseSlices<'_>,
        seeding: ImplicationSeeding,
        budget: u64,
        work: &mut u64,
        slot: &'s mut Option<derive::DerivedVubIndex>,
    ) -> Option<env::SeparationEnv<'s>>
    where
        'a: 's,
    {
        if self.vlbs().is_some() {
            return Some(*self);
        }
        let problem = self.model.problem;
        let cancel = self.control.cancel;
        let mut built = derive::DerivedVubIndex::from_bases_budgeted(
            problem,
            self.relaxation.col_sides,
            self.scope,
            bases,
            derive::DerivedWorkMeter::new(budget, work, cancel),
        )?;
        built.merge_vub_table_budgeted(
            problem,
            &self.model.structure.vubs,
            budget,
            work,
            cancel,
        )?;
        if seeding == ImplicationSeeding::Uncertified
            && !self.is_certified_vipr()
            && !self.model.structure.implications.edges().is_empty()
        {
            built.seed_implications(
                self.model,
                self.relaxation.col_sides,
                self.scope,
                derive::DerivedWorkMeter::new(budget, work, cancel),
            )?;
        }

        Some(self.with_derived_vubs(slot.insert(built)))
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{self, builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{structure, trail};
    use milp_model::policy;

    use crate::vub::ensure;
    use crate::{env, exact, settings, vub};

    // `x <= 10*y` as a row, plus a static bound and an implication on `z` that no row carries.
    fn fixture() -> (problem::Problem, structure::Structure) {
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        let z = b.add_continuous(0, 100).expect("z");
        b.add_linear_domain(
            vec![(x, 1), (y, -10)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            objective::Sense::Maximize,
            [(x, 1), (z, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut st = structure::Structure::new();
        st.vubs.insert(structure::VubEntry {
            variable: z,
            binary: y,
            factor: 30,
            offset: 0,
            validity: prob.validity(),
        });
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(y, domain::Side::Upper, 0),
            implied: trail::Literal::new(z, domain::Side::Upper, 20),
            support: None,
            validity: prob.validity(),
        });
        (prob, st)
    }

    type Tables = (Vec<structure::VubEntry>, Vec<structure::VubEntry>);

    fn tables(prob: &problem::Problem, index: &vub::DerivedVubIndex) -> Tables {
        (
            vub::iter_all_vubs(prob, &index.table).copied().collect(),
            vub::iter_all_vubs(prob, &index.vlb_table)
                .copied()
                .collect(),
        )
    }

    #[test]
    fn fallback_index_matches_the_explicit_build_and_reuses_an_attached_one() {
        let (prob, st) = fixture();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5, 5.0, 20.0];
        let owned = env::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let bases = env::BaseSlices::new(&owned);
        let base_env = env::SeparationEnv::new(
            env::ModelContext::new(&prob, &st),
            env::RelaxationState::new(&col_sides, &row_sides, &point),
            env::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );

        for (seeding, certified, seeded) in [
            (
                ensure::ImplicationSeeding::Skip,
                policy::CertifiedMode::Off,
                false,
            ),
            (
                ensure::ImplicationSeeding::Uncertified,
                policy::CertifiedMode::Off,
                true,
            ),
            (
                ensure::ImplicationSeeding::Uncertified,
                policy::CertifiedMode::Vipr,
                false,
            ),
        ] {
            for budget in [1, 2, 3, u64::MAX] {
                let env = base_env.with_certified(certified);
                let mut want_work = 7;
                let mut want = vub::DerivedVubIndex::from_bases_budgeted(
                    &prob,
                    &col_sides,
                    env.scope,
                    bases,
                    vub::derive::DerivedWorkMeter::new(budget, &mut want_work, None),
                )
                .expect("bases");
                want.merge_vub_table_budgeted(&prob, &st.vubs, budget, &mut want_work, None)
                    .expect("merge");
                if seeded {
                    want.seed_implications(
                        env.model,
                        &col_sides,
                        env.scope,
                        vub::derive::DerivedWorkMeter::new(budget, &mut want_work, None),
                    )
                    .expect("seed");
                }

                let mut work = 7;
                let mut slot = None;
                let attached = env
                    .ensure_derived_vubs(bases, seeding, budget, &mut work, &mut slot)
                    .expect("not cancelled");
                let got = attached.derived_vubs().expect("attached");
                assert_eq!(tables(&prob, got), tables(&prob, &want));
                assert_eq!(work, want_work);

                let mut unused = None;
                let mut extra = 0;
                let again = attached
                    .ensure_derived_vubs(bases, seeding, budget, &mut extra, &mut unused)
                    .expect("not cancelled");
                assert!(std::ptr::eq(again.derived_vubs().expect("kept"), got));
                assert_eq!(extra, 0);
                assert!(unused.is_none());
            }
        }
    }

    #[test]
    fn cancelled_fallback_attaches_nothing() {
        let (prob, st) = fixture();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let owned = env::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let cancel = clock::CancelToken::new();
        cancel.cancel();
        let sep_env = env::SeparationEnv::new(
            env::ModelContext::new(&prob, &st),
            env::RelaxationState::new(&col_sides, &row_sides, &[0.5, 5.0, 20.0]),
            env::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(env::PassControl::new(
            settings::CutSettings::default(),
            u64::MAX,
            Some(&cancel),
        ));
        let mut slot = None;
        let attached = sep_env.ensure_derived_vubs(
            env::BaseSlices::new(&owned),
            ensure::ImplicationSeeding::Skip,
            u64::MAX,
            &mut 0,
            &mut slot,
        );
        assert!(attached.is_none());
        assert!(slot.is_none());
    }
}
