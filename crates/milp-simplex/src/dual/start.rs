//! Basis startup, refactorisation, repricing, and perturbation entry for [`super::Dual`].

use milp_core::clock;

use crate::basis::{self as shared_basis, inverse, maintenance};
use crate::{counter, scale, state};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetTrust {
    /// Standard Dual behavior: distrust the basis whenever `start()` stops on frame expiry.
    DistrustOnExpiry,
    /// Resumable sifting-polish behavior: preserve `Standing::Priced` across fine chunk yields.
    PreservePricedOnExpiry,
}

impl BudgetTrust {
    // Whether a start the budget cut short after `check` leaves the basis distrusted.
    fn distrusts(self, check: maintenance::Check, state: &state::State) -> bool {
        self == BudgetTrust::DistrustOnExpiry
            || check != maintenance::Check::Every
            || state.costs().altered()
    }
}

impl super::Dual {
    pub(crate) fn start(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<super::StartOutcome, crate::session::InvariantError> {
        self.start_inner(
            (basis, state),
            (scaling, counters),
            cancel,
            clock,
            BudgetTrust::DistrustOnExpiry,
        )
    }

    /// Starts dual simplex while preserving completed pricing standing across fine chunk yields
    /// (used by [`sifting::Sifting`](crate::sifting::Sifting) direct dual polish).
    pub(crate) fn start_resumable(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<super::StartOutcome, crate::session::InvariantError> {
        self.start_inner(
            (basis, state),
            (scaling, counters),
            cancel,
            clock,
            BudgetTrust::PreservePricedOnExpiry,
        )
    }

    fn start_inner(
        &mut self,
        (basis, state): (&mut shared_basis::Basis, &mut state::State),
        (scaling, counters): (&scale::Scaling, &mut counter::Counters),
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
        budget_trust: BudgetTrust,
    ) -> Result<super::StartOutcome, crate::session::InvariantError> {
        basis.settle_copied(clock);
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(super::StartOutcome::Cancelled);
        }
        if self.expires(clock) {
            return Ok(super::StartOutcome::Budget);
        }
        let tolerances = basis.tolerances();
        if basis.inverse().status() == inverse::Status::Unfactored {
            let Some(work) = self
                .dual_basis(basis)
                .refactor_start(state, scaling, counters, cancel)?
            else {
                return Ok(super::StartOutcome::Cancelled);
            };
            self.step.budget.charge(work);
            self.flush_touched_to_clock(basis, clock);
            if self.expires(clock) {
                basis.distrust();
                return Ok(super::StartOutcome::Budget);
            }
        }
        if basis.recovery().blocked() || basis.recovery().forbidden() {
            self.pricing.clear_shortlist();
        }
        basis.recovery_mut().begin(state.partition());

        let check = basis.trust().check();
        let tolerance = tolerances.numerical.feasibility.dual;
        let crossed = state.crossed(tolerance)?;
        let priced = check == maintenance::Check::Guarded
            && !crossed
            && (!state.costs().altered()
                || (basis.trust().accept() == maintenance::Accept::Carry
                    && basis.restore_carried(state, scaling)?
                        == shared_basis::verify::Restored::Carried));
        let fresh_objective = check == maintenance::Check::Every
            && basis.trust().standing() == maintenance::Standing::Priced
            && !state.costs().altered()
            && !crossed;
        let repriced = !priced && !fresh_objective;
        if repriced {
            state.restore_costs();
            basis.reprice(state, scaling)?;
            if budget_trust == BudgetTrust::PreservePricedOnExpiry {
                basis.priced();
            }
            self.flush_touched_to_clock(basis, clock);
            if self.expires(clock) {
                if budget_trust.distrusts(check, state) {
                    basis.distrust();
                }
                return Ok(super::StartOutcome::Budget);
            }
        }
        if self.warm_probe == super::WarmProbeMode::FastProbe
            || check == maintenance::Check::Guarded
        {
            self.step.perturbation.defer();
        }
        // A solve about to spread its costs solves for x_B afresh rather than following moves.
        if self.step.perturbation.active() {
            state.lose_moved();
        }

        if repriced && self.check_listed(state, counters, tolerance, clock)? {
            basis.distrust();
            return Ok(super::StartOutcome::Budget);
        }
        self.dual_basis(basis).primal(state, scaling)?;

        #[cfg(debug_assertions)]
        if priced || fresh_objective {
            let _ = state
                .price()
                .ensure_feasible(state.partition(), state.domain(), tolerance)?;
            if priced && basis.trust().accept() == maintenance::Accept::Carry {
                basis.audit(state, scaling)?;
            }
        }
        self.perturb(basis, (state, scaling, counters), clock)?;
        self.flush_touched_to_clock(basis, clock);
        if self.expires(clock) {
            if budget_trust.distrusts(check, state) {
                basis.distrust();
            }
            return Ok(super::StartOutcome::Budget);
        }
        if repriced
            && budget_trust == BudgetTrust::DistrustOnExpiry
            && Self::starts_afresh(basis)
            && !state.costs().altered()
        {
            basis.maintenance.trust.computed();
        }
        Ok(super::StartOutcome::Started)
    }

    // Charges the work so far to the clock; whether its frame has run out.
    fn expires(&mut self, clock: &mut clock::DetClock) -> bool {
        let _ = self.step.budget.poll_clock(clock);
        clock.is_frame_expired()
    }

    // Checks that fresh prices list every nonbasic they leave dual infeasible; whether that ran the
    // frame out.
    fn check_listed(
        &mut self,
        state: &mut state::State,
        counters: &mut counter::Counters,
        tolerance: f64,
        clock: &mut clock::DetClock,
    ) -> Result<bool, crate::session::InvariantError> {
        let pass = state
            .price()
            .ensure_feasible(state.partition(), state.domain(), tolerance)?;
        if pass.count() > 0 {
            clock.record(clock::CounterFamily::Engine, pass.count());
        }
        counters.passed(pass);
        Ok(self.expires(clock))
    }

    // A first or loaded basis on a factor without updates, rather than one a cut extended or a
    // check found trouble with.
    fn starts_afresh(basis: &shared_basis::Basis) -> bool {
        basis.trust().trigger() == maintenance::CheckTrigger::FreshOrLoad
            && basis.inverse().updates() == 0
    }

    // Spreads the costs once x_B is known, which they do not move. A fresh basis that is primal
    // feasible already has no pivot to make, so its spread waits for a stall.
    fn perturb(
        &mut self,
        basis: &mut shared_basis::Basis,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        clock: &mut clock::DetClock,
    ) -> Result<(), crate::session::InvariantError> {
        if !self.step.perturbation.active() {
            return Ok(());
        }
        let tolerances = basis.tolerances();
        let allowance = self
            .lifecycle
            .strictness
            .allowance(tolerances.numerical.feasibility.primal);
        if Self::starts_afresh(basis) && self.dual_basis(basis).feasible(state, allowance)? {
            self.step.perturbation.defer();
            return Ok(());
        }

        let pass = self
            .step
            .perturbation
            .apply(state, scaling, tolerances.perturbation)?;
        if pass.count() > 0 {
            clock.record(clock::CounterFamily::Engine, pass.count());
        }
        counters.passed(pass);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;

    use crate::basis::{self, maintenance};
    use crate::dual::{self, iteration, perturbation, tests as core};
    use crate::state::{self, partition};
    use crate::{counter, policy, scale, slot, solve};

    // Every status, and the bits of x, y and d.
    type Iterate = (Vec<partition::Status>, [Vec<u64>; 3]);

    // What reaches a started solve before its first acceptance.
    type Change<'c> = (&'static str, &'c dyn Fn(&mut Fixture));

    struct Fixture {
        state: state::State,
        scaling: scale::Scaling,
        basis: basis::Basis,
        dual: dual::Dual,
        counters: counter::Counters,
        clock: clock::DetClock,
    }

    impl Fixture {
        // The covering row with `partition` loaded, or its slack basis.
        fn loaded(mode: policy::Perturbation, partition: Option<&partition::Partition>) -> Fixture {
            let (mut state, scaling) = core::covering();
            let settings = policy::SimplexPolicy {
                perturbation: policy::PerturbationPolicy {
                    mode,
                    ..policy::PerturbationPolicy::default()
                },
                ..policy::SimplexPolicy::default()
            };
            let mut basis = basis::Basis::new(&scaling, settings);
            let mut dual = dual::Dual::new(&scaling, settings);
            let mut counters = counter::Counters::default();
            let loaded = partition.unwrap_or(state.partition()).clone();
            state.placement().restore(loaded).unwrap();
            dual.load(&mut basis, &mut state, &scaling, &mut counters, None)
                .unwrap();
            dual.begin(&mut basis, solve::Pivots::new(1_000), None);
            let weights = clock::FamilyWeights::default();
            Fixture {
                state,
                scaling,
                basis,
                dual,
                counters,
                clock: clock::DetClock::new(clock::WorkerId::MAIN, weights),
            }
        }

        fn started(
            mode: policy::Perturbation,
            partition: Option<&partition::Partition>,
        ) -> Fixture {
            let mut fixture = Fixture::loaded(mode, partition);
            assert_eq!(fixture.start(), dual::StartOutcome::Started);
            fixture
        }

        fn start(&mut self) -> dual::StartOutcome {
            self.dual
                .start(
                    &mut self.basis,
                    &mut self.state,
                    &self.scaling,
                    &mut self.counters,
                    None,
                    &mut self.clock,
                )
                .unwrap()
        }

        // What iterating to the optimum touched beyond the prologue.
        fn finish(&mut self) -> counter::Touched {
            self.dual.take_touched(&mut self.basis);
            let exit = self
                .dual
                .iterate(
                    &mut self.basis,
                    &mut self.state,
                    &self.scaling,
                    &mut self.counters,
                    None,
                    &mut self.clock,
                )
                .unwrap();
            assert_eq!(exit, iteration::Exit::Optimal);
            self.dual.take_touched(&mut self.basis)
        }

        fn standing(&self) -> maintenance::Standing {
            self.basis.trust().standing()
        }

        fn iterate(&self) -> Iterate {
            let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            (
                self.state.partition().statuses().map(|(_, s)| s).collect(),
                [
                    bits(self.state.primal().values()),
                    bits(self.state.price().y().values()),
                    bits(self.state.price().reduced_slice()),
                ],
            )
        }

        fn first(&self, wanted: impl Fn(partition::Status) -> bool) -> slot::Var {
            let mut statuses = self.state.partition().statuses();
            let found = statuses
                .find(|&(var, status)| wanted(status) && !self.state.domain().fixed(var).unwrap());
            found.unwrap().0
        }
    }

    fn optimal() -> partition::Partition {
        let mut solved = Fixture::started(policy::Perturbation::Auto, None);
        let _ = solved.finish();
        assert!(solved.counters.pivots > 0);
        solved.state.partition().clone()
    }

    #[test]
    fn an_optimal_loaded_basis_is_accepted_on_the_prologues_iterate() {
        let optimal = optimal();
        for mode in [
            policy::Perturbation::Off,
            policy::Perturbation::Auto,
            policy::Perturbation::On,
        ] {
            let mut full = Fixture::started(mode, Some(&optimal));
            full.basis.distrust();
            let recomputed = full.finish();

            let mut held = Fixture::started(mode, Some(&optimal));
            assert!(!held.state.costs().altered(), "{mode:?}");
            assert_eq!(held.standing(), maintenance::Standing::Computed);
            let checked = held.finish();

            assert_eq!((held.counters.pivots, full.counters.pivots), (0, 0));
            assert_eq!(held.counters.rebuilds.refactors, 1, "{mode:?}");
            assert!(matches!(
                held.standing(),
                maintenance::Standing::Verified(_)
            ));
            // No y, and no x_B either: the only FTRAN left is the factor's test solve.
            assert!(recomputed.linear.by_purpose.btran.dual > 0);
            assert_eq!(checked.linear.by_purpose.btran.dual, 0, "{mode:?}");
            assert!(
                checked.linear.by_purpose.ftran.primal < recomputed.linear.by_purpose.ftran.primal
            );
            assert!(checked.passes.recomputed < recomputed.passes.recomputed);
            assert!(held.basis.inverse().tested());
            assert_eq!(held.iterate(), full.iterate(), "{mode:?}");
        }
    }

    // The spread that waited is still there for a stall to apply.
    #[test]
    fn a_feasible_start_defers_the_spread_and_an_infeasible_one_applies_it() {
        let optimal = optimal();
        let spread = policy::PerturbationPolicy::default();

        let feasible = Fixture::started(policy::Perturbation::On, Some(&optimal));
        assert!(!feasible.state.costs().altered());
        assert!(matches!(
            feasible.dual.step.perturbation.stall(spread),
            perturbation::Stall::Deferred(_)
        ));

        let mut infeasible = Fixture::started(policy::Perturbation::On, None);
        assert!(infeasible.state.costs().altered());
        assert_eq!(infeasible.standing(), maintenance::Standing::Unverified);
        assert!(!matches!(
            infeasible.dual.step.perturbation.stall(spread),
            perturbation::Stall::Deferred(_)
        ));
        let _ = infeasible.finish();
        assert!(infeasible.counters.pivots > 0);
        assert!(!infeasible.state.costs().altered());

        // Pivots carry the iterate away from what the prologue computed.
        let mut unperturbed = Fixture::started(policy::Perturbation::Auto, None);
        assert_eq!(unperturbed.standing(), maintenance::Standing::Computed);
        let touched = unperturbed.finish();
        assert!(unperturbed.counters.pivots > 0);
        assert!(touched.linear.by_purpose.btran.dual > 0);
        assert_eq!(unperturbed.iterate(), infeasible.iterate());
    }

    // Whatever reaches the iterate, the factor or the trust after the prologue sends the
    // acceptance back to computing everything, and to the same optimum.
    #[test]
    fn an_iterate_changed_since_the_prologue_is_recomputed() {
        let optimal = optimal();
        let mut clean = Fixture::started(policy::Perturbation::Auto, Some(&optimal));
        let _ = clean.finish();

        let basic = |status| matches!(status, partition::Status::Basic(_));
        let lower = |status| status == partition::Status::Lower;
        let changes: [Change<'_>; 8] = [
            ("a drifted x_B", &|f| {
                let var = f.first(basic);
                f.state.primal_mut().set(var, 0.5).unwrap();
            }),
            ("a non-finite d", &|f| {
                let var = f.first(lower);
                f.state.set_reduced(var, f64::NEG_INFINITY).unwrap();
            }),
            ("a wrong-signed d", &|f| {
                let var = f.first(lower);
                f.state.set_reduced(var, -1.0).unwrap();
            }),
            ("an altered cost", &|f| {
                let var = f.first(lower);
                f.state.perturb(var, 0.25).unwrap();
            }),
            ("lost moves", &|f| f.state.lose_moved()),
            ("an update", &|f| f.basis.maintenance.trust.updated()),
            ("rewritten buffers", &|f| {
                let recompute = &mut f.basis.maintenance.recompute;
                let _ = recompute
                    .primal_residual(&f.scaling, &f.state, 1.0e-9)
                    .unwrap();
            }),
            ("a corrupt factor", &|f| {
                f.basis.inverse_mut().corrupt(2.0).unwrap();
            }),
        ];
        for (name, change) in changes {
            let mut changed = Fixture::started(policy::Perturbation::Auto, Some(&optimal));
            change(&mut changed);
            let touched = changed.finish();

            assert!(touched.linear.by_purpose.btran.dual > 0, "{name}");
            assert_eq!(changed.counters.pivots, 0, "{name}");
            assert_eq!(changed.iterate(), clean.iterate(), "{name}");
        }
    }

    // The buffers belong to the solve that filled them.
    #[test]
    fn the_prologues_iterate_does_not_outlive_its_solve() {
        let optimal = optimal();
        let mut fixture = Fixture::started(policy::Perturbation::Auto, Some(&optimal));
        let hold = fixture.basis.capture_hold();
        fixture.basis.resume_hold(&hold);
        assert_eq!(fixture.standing(), maintenance::Standing::Unverified);

        let mut fixture = Fixture::started(policy::Perturbation::Auto, Some(&optimal));
        fixture
            .dual
            .begin(&mut fixture.basis, solve::Pivots::new(1_000), None);
        assert_eq!(fixture.standing(), maintenance::Standing::Unverified);
    }

    // A frame that expires anywhere in the prologue leaves nothing to reuse, and the solve that
    // follows ends as one never interrupted.
    #[test]
    fn a_prologue_cut_short_vouches_for_nothing() {
        let optimal = optimal();
        for mode in [policy::Perturbation::Auto, policy::Perturbation::On] {
            for basis in [None, Some(&optimal)] {
                let mut whole = Fixture::started(mode, basis);
                let spent = whole.clock.spent_sub_ticks();
                let _ = whole.finish();

                let mut stopped = 0;
                for cap in (0..=8).map(|eighths| spent * eighths / 8) {
                    let mut cut = Fixture::loaded(mode, basis);
                    let outcome = {
                        let mut frame = cut.clock.push_frame_sub_ticks(cap);
                        cut.dual
                            .start(
                                &mut cut.basis,
                                &mut cut.state,
                                &cut.scaling,
                                &mut cut.counters,
                                None,
                                frame.clock_mut(),
                            )
                            .unwrap()
                    };
                    if outcome == dual::StartOutcome::Budget {
                        stopped += 1;
                        assert_eq!(cut.standing(), maintenance::Standing::Unverified);
                    }
                    cut.dual
                        .begin(&mut cut.basis, solve::Pivots::new(1_000), None);
                    assert_eq!(cut.start(), dual::StartOutcome::Started);
                    let _ = cut.finish();
                    assert_eq!(cut.iterate(), whole.iterate(), "{mode:?} at {cap}");
                }
                assert!(stopped > 0, "{mode:?}");
            }
        }
    }
}
